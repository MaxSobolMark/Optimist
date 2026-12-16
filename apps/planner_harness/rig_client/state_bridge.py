"""How a rig's arm state goes into a policy request and how the served actions come back, per state space.

The served model works in the unified bimanual space: 16D gripper poses for state (per arm, left first: grasp-point
position, quaternion x, y, z, w, and gripper opening) and absolute 20D poses for actions. Its experts read the arms
through UMI proprio features (each arm's own motion, and the other arm's pose in this arm's frame), so what a request
must get right is the rig's own geometry: where the right arm's base sits relative to the left's and where the tool
center is on the gripper. Every request carries gripper poses in the unified layout (`optimist_core.bimanual_arms`),
already in the rig's geometry, so the server holds no calibration; it must list `"bimanual_eef"` in its
`state_inputs` metadata, and a server that does not is refused before the trial.

- `"bimanual_eef"` (`EefBridge`), any two-armed robot that reports its own gripper poses: the request carries them as
  they are. Actions come back as unified 20D poses and go to the robot as eef targets in the same layout, with no
  inverse kinematics here.
- `"joints"` (`JointBridge`), any two-armed robot that takes joint targets: per arm (left first) its joint angles in
  chain order, then its gripper opening. The joints become gripper poses by forward kinematics of the rig's arms
  (`config.RigArms`: the arm's URDF chain, its tool on the tip link and where each base sits), and actions come back
  as joint targets by inverse kinematics of the same arms. A server whose experts output this arm model's joints
  (metadata `action_outputs` `"<arms name>_joints"`, e.g. a YAM joint expert on a YAM pair) also gets the measured
  joints in every request and returns absolute joint targets, which go to the arms as they are.

Either way a chunk becomes a `DecodedChunk`: the robot's targets at the policy's action rate, which the control loop
samples on its own clock (`sample`), and the reason it must not run, if any. A joint chunk must converge in IK, stay
inside the URDF joint limits and keep every step under the joint and gripper caps (`BimanualArms.chunk_problem`);
an eef chunk must be finite with unit quaternions, and the robot's own controller enforces its workspace.
"""

import dataclasses

import numpy as np
from scipy.spatial.transform import Rotation

from apps.planner_harness import config as _config
from optimist.policies import yam_policy as _yam_policy
from optimist_core import array_typing as at
from optimist_core import bimanual_arms as _bimanual_arms
from optimist_core import serial_chain as _serial_chain
from optimist_core import unified_state_action_spaces as _spaces
from optimist_core import yam_inputs as _yam_inputs

STATE_SPACES = ("joints", "bimanual_eef")
# The default per-step caps on a joint chunk, at the policy's 30 Hz action rate: radians for the arm joints, fractions
# of full travel for the grippers.
DEFAULT_MAX_JOINT_STEP = 0.23
DEFAULT_MAX_GRIPPER_STEP = 0.35
# The default per-step Cartesian cap on an eef chunk (metres), below XarmRobot's fatal target-distance fault so an
# outlier chunk is rejected and retried instead of ending the trial.
DEFAULT_MAX_EEF_STEP_M = 0.15
# Effective lever arm (metres) turning gripper angular speed (rad/s) into linear-equivalent speed (m/s) for settling.
_EEF_ANGULAR_LEVER_ARM_M = 0.15
EEF_POSITIONS = (slice(0, 3), slice(8, 11))
EEF_QUATERNIONS = (slice(3, 7), slice(11, 15))
# How far a rig file's arms may put a gripper from where an eef robot reports it before they count as wrong.
ARMS_MATCH_TOLERANCE_M = 0.002
ARMS_MATCH_TOLERANCE_DEG = 1.0


def _align_quaternions(
    targets: at.Float[np.ndarray, "steps 16"],
    reference: at.Float[np.ndarray, "16"] | None = None,
) -> at.Float[np.ndarray, "steps 16"]:
    """Flip quaternion signs so step 0 (when `reference` is given) and each later step stay in the hemisphere of the
    one before it, preventing interpolation through the opposite rotation."""
    if not len(targets):
        return targets
    aligned = targets.copy()
    for quaternion in EEF_QUATERNIONS:
        if reference is not None and float(np.dot(aligned[0, quaternion], reference[quaternion])) < 0.0:
            aligned[0, quaternion] *= -1.0
        for index in range(1, len(aligned)):
            if float(np.dot(aligned[index, quaternion], aligned[index - 1, quaternion])) < 0.0:
                aligned[index, quaternion] *= -1.0
    return aligned


def _quaternion_angle(first: at.Float[np.ndarray, "4"], second: at.Float[np.ndarray, "4"]) -> float:
    """Rotation angle in radians between two quaternions (0 when either has zero norm)."""
    u = np.asarray(first, dtype=np.float64)
    v = np.asarray(second, dtype=np.float64)
    u_norm = float(np.linalg.norm(u))
    v_norm = float(np.linalg.norm(v))
    if u_norm == 0.0 or v_norm == 0.0:
        return 0.0
    u = u / u_norm
    v = v / v_norm
    if float(np.dot(u, v)) < 0.0:
        v = -v
    return float(4.0 * np.arctan2(np.linalg.norm(u - v), np.linalg.norm(u + v)))


@dataclasses.dataclass(frozen=True)
class DecodedChunk:
    """A chunk as the robot's targets, `1 / action_rate_hz` apart, the first commanded as the plan starts.
    `converged` says, per step and arm, whether inverse kinematics reached the pose (always true for eef targets);
    `problem` is why the chunk must not run, or None."""

    targets: at.Float[np.ndarray, "steps d"]
    converged: at.Bool[np.ndarray, "steps 2"]
    problem: str | None


class EefBridge:
    """Any two-armed robot that reports gripper poses: its 16D poses out unchanged, eef targets back."""

    state_space = "bimanual_eef"

    def __init__(self, *, max_position_step_m: float = DEFAULT_MAX_EEF_STEP_M) -> None:
        if max_position_step_m <= 0:
            raise ValueError(f"max_position_step_m must be positive, got {max_position_step_m}.")
        self.max_position_step_m = float(max_position_step_m)

    def request_state(self, states: at.Float[np.ndarray, "*n 16"]) -> at.Float[np.ndarray, "n 16"]:
        """Eef states in the `joints_to_bimanual_eef` layout, oldest first -> the request's rows, unchanged."""
        states = np.atleast_2d(np.asarray(states, dtype=np.float32))
        if states.shape[-1] != _yam_inputs.BIMANUAL_EEF_POSE_DIM:
            raise ValueError(
                f"A bimanual_eef robot reports [{_yam_inputs.BIMANUAL_EEF_POSE_DIM}] states, got {states.shape}."
            )
        return states

    @staticmethod
    def request_fields(current_state: at.Float[np.ndarray, "16"]) -> dict[str, np.ndarray]:
        """What a request carries besides its gripper poses: nothing."""
        del current_state
        return {}

    def decode(
        self, unified_actions: at.Float[np.ndarray, "steps 20"], current_state: at.Float[np.ndarray, "16"]
    ) -> DecodedChunk:
        """Absolute unified 20D actions -> eef targets in the robot layout, with hemisphere-continuous quaternions."""
        actions = np.asarray(unified_actions, dtype=np.float32)
        targets = _spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.apply_inverse_mapping_np(actions).astype(np.float32)
        targets = _align_quaternions(targets, current_state)
        converged = np.ones((len(targets), 2), dtype=bool)
        return DecodedChunk(targets, converged, self.check(targets, converged, current_state))

    def check(
        self,
        targets: at.Float[np.ndarray, "steps 16"],
        converged: at.Bool[np.ndarray, "steps 2"],
        current_state: at.Float[np.ndarray, "16"],
    ) -> str | None:
        """Why `targets` must not run from `current_state`, or None: finite, unit quaternions, and no position jump
        over `max_position_step_m`."""
        del converged
        if not len(targets):
            return "eef chunk has no steps"
        if not np.isfinite(targets).all():
            return "eef targets contain nonfinite values"
        quaternions = np.concatenate([targets[:, q] for q in EEF_QUATERNIONS], axis=0)
        norms = np.linalg.norm(quaternions, axis=-1)
        if (np.abs(norms - 1.0) > 0.05).any():
            return f"eef targets carry non-unit quaternions (norms {norms.min():.3f} to {norms.max():.3f})"
        current = np.asarray(current_state, dtype=np.float32)
        for arm_name, position in zip(("left", "right"), EEF_POSITIONS, strict=True):
            path = np.vstack([current[None, position], targets[:, position]])
            biggest_step = float(np.linalg.norm(np.diff(path, axis=0), axis=1).max())
            if biggest_step > self.max_position_step_m:
                return (
                    f"the {arm_name} arm moves {biggest_step:.3f} m in one step, "
                    f"over the {self.max_position_step_m:g} m cap"
                )
        return None

    def sample(
        self, targets: at.Float[np.ndarray, "steps 16"], plan_time_s: float, action_rate_hz: float
    ) -> at.Float[np.ndarray, "16"]:
        """The target at `plan_time_s` into the plan, interpolated between its steps on the shortest rotation arc."""
        if len(targets) == 0:
            raise ValueError("Cannot sample an empty plan.")
        last_index = len(targets) - 1
        sample_index = plan_time_s * action_rate_hz
        if last_index == 0 or sample_index <= 0:
            target = targets[0].copy()
        elif sample_index >= last_index:
            target = targets[last_index].copy()
        else:
            lower = int(np.floor(sample_index))
            fraction = sample_index - lower
            lo = targets[lower]
            hi = targets[lower + 1].copy()
            for quaternion in EEF_QUATERNIONS:
                if float(np.dot(lo[quaternion], hi[quaternion])) < 0.0:
                    hi[quaternion] *= -1.0
            target = ((1.0 - fraction) * lo + fraction * hi).astype(targets.dtype)
        for quaternion in EEF_QUATERNIONS:
            target[quaternion] /= np.linalg.norm(target[quaternion])
        return target

    def approach_sweep(self, state: at.Float[np.ndarray, "16"], distance_m: float, num_steps: int) -> DecodedChunk:
        """Both grippers moved straight along their approach axes (each gripper frame's x) by `distance_m`, in
        `num_steps` even steps, orientations and openings unchanged; step 0 is `state`."""
        state = np.asarray(state, dtype=np.float32)
        fractions = np.linspace(0.0, 1.0, num_steps, dtype=np.float32)[:, None]
        targets = np.tile(state, (num_steps, 1))
        for position, quaternion in zip(EEF_POSITIONS, EEF_QUATERNIONS, strict=True):
            approach = Rotation.from_quat(state[quaternion]).as_matrix()[:, 0].astype(np.float32)
            targets[:, position] = state[position] + fractions * distance_m * approach
        converged = np.ones((num_steps, 2), dtype=bool)
        return DecodedChunk(targets, converged, self.check(targets, converged, state))

    @staticmethod
    def motion_speed(
        previous: at.Float[np.ndarray, "16"], current: at.Float[np.ndarray, "16"], seconds: float
    ) -> float:
        """How fast the arms moved between two states: the faster gripper's linear or angular-equivalent speed,
        in m/s (`_EEF_ANGULAR_LEVER_ARM_M * rad/s`)."""
        linear = max(float(np.linalg.norm(current[p] - previous[p])) for p in EEF_POSITIONS)
        angular = max(_quaternion_angle(previous[q], current[q]) for q in EEF_QUATERNIONS) * _EEF_ANGULAR_LEVER_ARM_M
        return max(linear, angular) / seconds

    def unified_state(self, state: at.Float[np.ndarray, "16"]) -> at.Float[np.ndarray, "16"]:
        """The robot's current state in the unified 16D state space."""
        return _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(self.request_state(state))[0]

    def decode_states(
        self, unified_states: at.Float[np.ndarray, "steps 16"], current_state: at.Float[np.ndarray, "16"]
    ) -> DecodedChunk:
        """A plan of unified 16D states (a policy that answers gripper poses, not actions) -> eef targets, checked from
        `current_state` on."""
        targets = self.targets_from_unified(unified_states, current_state)
        converged = np.ones((len(targets), 2), dtype=bool)
        return DecodedChunk(targets, converged, self.check(targets, converged, current_state))

    @staticmethod
    def targets_from_unified(
        unified_states: at.Float[np.ndarray, "steps 16"],
        reference: at.Float[np.ndarray, "16"] | None = None,
    ) -> at.Float[np.ndarray, "steps 16"]:
        """Unified 16D states -> eef targets in the robot layout, each quaternion given the sign of the one before it
        (and of `reference` at step 0, when given) so that `sample` never interpolates through the opposite rotation."""
        targets = _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_inverse_mapping_np(
            np.asarray(unified_states, dtype=np.float32)
        ).astype(np.float32)
        return _align_quaternions(targets, reference)


def bimanual_arms(arms: _config.RigArms) -> _bimanual_arms.BimanualArms:
    """The rig file's `arms` as the kinematic model the client solves with."""
    chain = _serial_chain.SerialChain(arms.urdf_path(), arms.base_link, arms.tip_link)
    mounts = {}
    for side, base in (("left", arms.left_base), ("right", arms.right_base)):
        rotation = None if base.rpy is None else Rotation.from_euler("xyz", base.rpy).as_matrix()
        mounts[side] = _bimanual_arms.ArmMount(
            base_position=np.asarray(base.position, dtype=np.float64),
            grasp_point_in_tip=np.asarray(arms.grasp_point_in_tip, dtype=np.float64),
            gripper_axes_in_tip=arms.gripper_axes_in_tip(),
            base_rotation=rotation,
        )
    return _bimanual_arms.BimanualArms(chain, mounts)


class JointBridge:
    """A robot taking joint targets: joints in, gripper poses to the server, joint targets out, all through the rig's
    arms (`bimanual_arms`).

    With `joint_actions` the server's experts output these arms' own joints: every request also carries the measured
    joints, and the reply's absolute joint targets are commanded as they are."""

    state_space = "joints"

    def __init__(
        self,
        arms: _bimanual_arms.BimanualArms,
        *,
        joint_actions: bool = False,
        max_joint_step: float = DEFAULT_MAX_JOINT_STEP,
        max_gripper_step: float = DEFAULT_MAX_GRIPPER_STEP,
    ) -> None:
        self.arms = arms
        self.joint_actions = joint_actions
        self.max_joint_step = max_joint_step
        self.max_gripper_step = max_gripper_step
        self._arm_joints = [index for index in range(arms.joint_dim) if index not in arms.gripper_indices]

    @property
    def joint_dim(self) -> int:
        return self.arms.joint_dim

    def request_state(self, states: at.Float[np.ndarray, "*n j"]) -> at.Float[np.ndarray, "n 16"]:
        """Joints, oldest first -> the request's gripper-pose rows."""
        joints = np.atleast_2d(np.asarray(states, dtype=np.float32))
        if joints.shape[-1] != self.joint_dim:
            raise ValueError(f"These arms report [{self.joint_dim}] joints, got {joints.shape}.")
        return self.arms.gripper_poses(joints)

    def request_fields(self, current_state: at.Float[np.ndarray, " j"]) -> dict[str, np.ndarray]:
        """What a request carries besides its gripper poses: the measured joints, for a joint-action server."""
        if not self.joint_actions:
            return {}
        return {_yam_inputs.REQUEST_JOINTS_KEY: np.asarray(current_state, dtype=np.float32)}

    def decode(
        self, actions: at.Float[np.ndarray, "steps ad"], current_state: at.Float[np.ndarray, " j"]
    ) -> DecodedChunk:
        """The server's actions -> joint targets, checked against the joint limits and step caps from `current_state`
        on: absolute joint targets as they are from a joint-action server, else absolute unified 20D actions by
        inverse kinematics seeded from `current_state`."""
        if self.joint_actions:
            joints = np.asarray(actions, dtype=np.float32)
            if joints.ndim != 2 or joints.shape[-1] != self.joint_dim:
                raise ValueError(f"A joint-action server returns [steps, {self.joint_dim}], got {joints.shape}.")
            converged = np.ones((len(joints), 2), dtype=bool)
            return DecodedChunk(joints, converged, self.check(joints, converged, current_state))
        unified_actions = np.asarray(actions, dtype=np.float32)
        if (
            unified_actions.ndim != 2
            or unified_actions.shape[1] != _spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.target_spec.total_dim
        ):
            raise ValueError(f"Expected [steps, 20] unified actions, got {unified_actions.shape}.")
        gripper_poses = _spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.apply_inverse_mapping_np(unified_actions)
        joints, converged = self.arms.joint_targets(gripper_poses, np.asarray(current_state, np.float32))
        joints = joints.astype(np.float32)
        return DecodedChunk(joints, converged, self.check(joints, converged, current_state))

    def decode_states(
        self, unified_states: at.Float[np.ndarray, "steps 16"], current_state: at.Float[np.ndarray, " j"]
    ) -> DecodedChunk:
        """A plan of unified 16D states (a policy that answers gripper poses, not actions) -> joint targets by inverse
        kinematics seeded from `current_state`, checked like a policy chunk."""
        gripper_poses = _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_inverse_mapping_np(
            np.asarray(unified_states, dtype=np.float32)
        )
        joints, converged = self.arms.joint_targets(gripper_poses, np.asarray(current_state, np.float32))
        joints = joints.astype(np.float32)
        return DecodedChunk(joints, converged, self.check(joints, converged, current_state))

    def check(
        self,
        targets: at.Float[np.ndarray, "steps j"],
        converged: at.Bool[np.ndarray, "steps 2"],
        current_state: at.Float[np.ndarray, " j"],
    ) -> str | None:
        """Why `targets` must not run from `current_state`, or None (`BimanualArms.chunk_problem`)."""
        return self.arms.chunk_problem(targets, converged, current_state, max_joint_step=self.max_joint_step,
                                       max_gripper_step=self.max_gripper_step)  # fmt: skip

    @staticmethod
    def sample(
        targets: at.Float[np.ndarray, "steps j"], plan_time_s: float, action_rate_hz: float
    ) -> at.Float[np.ndarray, " j"]:
        """The joint target at `plan_time_s` into the plan, interpolated between its steps."""
        return _yam_policy.sample_plan(targets, plan_time_s, action_rate_hz)

    def approach_sweep(self, state: at.Float[np.ndarray, " j"], distance_m: float, num_steps: int) -> DecodedChunk:
        """Both grippers moved straight along their approach axes by `distance_m`, in `num_steps` even steps solved
        one from the next, orientations and openings unchanged; step 0 is `state`. Checked like a policy chunk."""
        targets, converged = self.arms.approach_sweep(np.asarray(state, np.float32), distance_m, num_steps)
        return DecodedChunk(targets, converged, self.check(targets, converged, state))

    def motion_speed(
        self, previous: at.Float[np.ndarray, " j"], current: at.Float[np.ndarray, " j"], seconds: float
    ) -> float:
        """How fast the arms moved between two states: the fastest arm joint's speed, in rad/s (grippers excluded)."""
        return float(np.abs(current[self._arm_joints] - previous[self._arm_joints]).max()) / seconds

    def unified_state(self, state: at.Float[np.ndarray, " j"]) -> at.Float[np.ndarray, "16"]:
        """The robot's current joints in the unified 16D state space."""
        return _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(self.request_state(state))[0]


Bridge = EefBridge | JointBridge


def check_arms_match_poses(
    arms: _bimanual_arms.BimanualArms,
    joints: at.Float[np.ndarray, " j"],
    measured: at.Float[np.ndarray, "16"],
) -> None:
    """Raise unless the arms' forward kinematics of an eef robot's measured `joints` puts both grippers where the robot
    reports them (`measured`, 16D gripper poses): a wrong URDF, tool or base in the rig file shows up here."""
    modelled = arms.gripper_poses(np.asarray(joints, dtype=np.float64))
    for arm, position, quaternion in zip(("left", "right"), EEF_POSITIONS, EEF_QUATERNIONS, strict=True):
        distance_m = float(np.linalg.norm(modelled[position] - measured[position]))
        angle_deg = np.degrees(_quaternion_angle(modelled[quaternion], measured[quaternion]))
        if distance_m > ARMS_MATCH_TOLERANCE_M or angle_deg > ARMS_MATCH_TOLERANCE_DEG:
            raise RuntimeError(
                f"The rig file's arms put the {arm} gripper {distance_m * 1000:.1f} mm and {angle_deg:.1f} degrees "
                "from where the robot reports it: check their URDF, tool and bases."
            )


def state_dim(state_space: str, arms: _config.RigArms | None) -> int:
    """How many values a robot's state and targets have: its arms' joint vector, or the 16D gripper poses."""
    if state_space == "joints":
        if arms is None:
            raise ValueError("A robot taking joint targets needs the rig file's arms (or --arms).")
        return bimanual_arms(arms).joint_dim
    return _bimanual_arms.GRIPPER_POSE_DIM


def make_bridge(
    state_space: str,
    metadata: dict,
    arms: _config.RigArms | None = None,
    *,
    max_joint_step: float = DEFAULT_MAX_JOINT_STEP,
    max_gripper_step: float = DEFAULT_MAX_GRIPPER_STEP,
) -> Bridge:
    """The bridge for `state_space`, against a server whose `metadata` must say it reads gripper poses. The step caps
    apply to joint targets only."""
    _yam_policy.check_server_reads_gripper_poses(metadata)
    action_outputs = metadata.get(_yam_policy.ACTION_OUTPUTS_METADATA_KEY)
    joint_actions = action_outputs is not None
    if joint_actions and (state_space != "joints" or arms is None or action_outputs != f"{arms.name}_joints"):
        own = f"{arms.name}_joints" if state_space == "joints" and arms is not None else f"{state_space} targets"
        raise ValueError(f"The server returns {action_outputs!r} actions, which this robot ({own}) cannot take.")
    if state_space == "joints":
        if arms is None:
            raise ValueError(
                "A robot taking joint targets needs the rig file's arms (or --arms): its joints become the gripper "
                "poses the server reads through their kinematics."
            )
        return JointBridge(bimanual_arms(arms), joint_actions=joint_actions, max_joint_step=max_joint_step,
                           max_gripper_step=max_gripper_step)  # fmt: skip
    if state_space == "bimanual_eef":
        return EefBridge()
    raise ValueError(f"Unknown state space {state_space!r} ({' or '.join(STATE_SPACES)}).")
