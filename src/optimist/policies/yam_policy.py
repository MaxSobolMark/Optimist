"""YAM bimanual serving transforms.

The YAM broker publishes three camera frames and a 14D joint vector; the models trained on this
embodiment read a three-camera view and the 20D unified bimanual action space. A client turns its
joints into the 16D bimanual gripper poses of `yam_kinematics.joints_to_bimanual_eef` by forward
kinematics under its own rig's calibration, so a server holds no robot geometry. This module bridges
the two, in both directions:

    live observation      ->  camera view + 16D unified state
    20D unified EEF chunk ->  14D joint targets the broker accepts

`YamMotInputs` hands a joint video+action (MoT) model the assembled composite it reads directly, and reads the
request's gripper poses. It is a `DataTransformFn`, so it plugs into
`policy_config.create_trained_policy(repack_transforms=...)` and runs ahead of the served config's own normalization
and chunk-delta transforms: the rest of the chain is exactly the one the model trained under.

The reverse direction is a plain function rather than an output transform because inverse kinematics
needs the robot's *current* joints as its solver seed and the rig's calibration. The serving output
chain carries only the model's own outputs, so both have to come from whoever is holding the robot:
the rollout client calls `unified_actions_to_joint_targets` per chunk.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import TYPE_CHECKING, Any, get_args

import numpy as np

from optimist_core import array_typing as at
from optimist_core import image_view_config as _image_view_config
from optimist_core import past_samples as _past_samples
from optimist_core import unified_state_action_spaces as _unified_spaces
from optimist_core import video_observation as _video_observation
from optimist_core import yam_inputs as _yam_inputs
from optimist_core import yam_kinematics as _yam_kinematics

if TYPE_CHECKING:
    from optimist.video_prediction.joint.config import JointVideoModelConfig


# Indices into the 14D vector: [left_joint(6), left_grip(1), right_joint(6), right_grip(1)].
_LEFT_ARM_JOINT_SLICE = slice(0, 6)
_RIGHT_ARM_JOINT_SLICE = slice(7, 13)
GRIPPER_INDICES = (6, 13)

STATE_INPUTS_METADATA_KEY = "state_inputs"
MOT_REQUEST_STATE_INPUTS = ("bimanual_eef",)
# A MoT server whose experts output YAM joint targets (`YAM_JOINT_ACTION_SPEC`, the teleoperator's commanded joints:
# arm joints as deltas against the measured joints, grippers absolute) also reads the measured joints, under
# `REQUEST_JOINTS_KEY`, which the deltas are added back onto. It publishes `MOT_JOINT_REQUEST_STATE_INPUTS` and, under
# `ACTION_OUTPUTS_METADATA_KEY`, that its actions are `JOINT_ACTION_OUTPUTS`; a server that publishes no action outputs
# returns unified 20D gripper actions.
MOT_JOINT_REQUEST_STATE_INPUTS = ("bimanual_eef", "joints")
ACTION_OUTPUTS_METADATA_KEY = "action_outputs"
JOINT_ACTION_OUTPUTS = "yam_joints"
# A valid pose for requests that carry shapes rather than a robot's state (warm-up and memory probes): both grasp
# points at the rig frame's origin, gripper axes along the rig axes (identity quaternion), grippers closed.
PLACEHOLDER_BIMANUAL_EEF_POSE: at.Float[np.ndarray, "16"] = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] * 2, dtype=np.float32
)


def check_server_reads_gripper_poses(metadata: Mapping[str, Any]) -> None:
    """Refuse a server whose metadata does not list the gripper poses (`MOT_REQUEST_STATE_INPUTS`) among the
    `state_inputs` it reads: a server that publishes none was built before requests carried poses, and a joint-space
    server reads the joints and calibration a pose client does not send."""
    state_inputs = metadata.get(STATE_INPUTS_METADATA_KEY)
    if not isinstance(state_inputs, list | tuple) or not set(MOT_REQUEST_STATE_INPUTS) <= set(state_inputs):
        raise ValueError(
            f"This client sends {list(MOT_REQUEST_STATE_INPUTS)} gripper poses, but the server's metadata lists "
            f"{STATE_INPUTS_METADATA_KEY}={state_inputs!r}. Serve the model from a revision whose requests carry "
            "gripper poses."
        )


def _segment_fields_this_client_builds(kind: str) -> dict[str, Any]:
    """The request keys and row order of a history segment this client knows how to build."""
    keys = _yam_inputs.HISTORY_SEGMENT_KEYS[kind]
    fields: dict[str, Any] = {"rows": list(keys.rows), "echo_key": keys.echo_key, "is_pad_key": keys.is_pad_key}
    if kind == "action":
        fields["row_order"] = _yam_inputs.ACTION_HISTORY_ROW_ORDER
    return fields


@dataclasses.dataclass(frozen=True)
class ServedExpertHistory:
    """The history a served model's flow expert reads, as its `expert_history_contract` asks this client to send it.

    `state_row_seconds` are the lags of the state history's rows in the order the rows are sent, read off the recorded
    ticks by `state_sampler`; both are None for a model that reads no state history. `action_steps` steps of the
    action history, `action_step_seconds` apart, are sent when it is above zero.
    """

    state_row_seconds: tuple[float, ...] | None = None
    state_sampler: _past_samples.StateHistorySampler | None = None
    action_steps: int = 0
    action_step_seconds: float | None = None

    def __post_init__(self) -> None:
        if (self.state_row_seconds is None) != (self.state_sampler is None):
            raise ValueError("state_row_seconds and state_sampler go together (both or neither).")
        if (self.action_steps == 0) != (self.action_step_seconds is None):
            raise ValueError("A positive action_steps goes with an action_step_seconds, and zero steps without one.")


def expert_history_from_server_metadata(metadata: Mapping[str, Any]) -> ServedExpertHistory:
    """The history the server's `expert_history_contract` asks for; a server this client cannot serve is refused.

    A contract without segments means the model reads no history. A server that publishes no contract is refused,
    because this client could not tell whether it checks the history it is sent. So is a contract of another version,
    a kind of segment this client does not build, and a segment whose keys, row order or lags this client's rows do
    not follow: building the history anyway would feed the model mis-timed or mis-keyed rows.
    """
    contract = metadata.get("expert_history_contract")
    if contract is None:
        raise ValueError(
            "The server publishes no expert_history_contract, so this client cannot tell which history to send. "
            "Serve the model from a revision that publishes it."
        )
    if not isinstance(contract, Mapping):
        raise ValueError(f"The server's expert_history_contract must be a mapping, got {contract!r}.")
    version = contract.get("version")
    if version != _yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION:
        raise ValueError(
            f"The server's expert_history_contract has version={version!r}, but this client supports "
            f"{_yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION}."
        )
    contract_segments = contract.get("segments")
    if not isinstance(contract_segments, list | tuple) or not all(
        isinstance(segment, Mapping) for segment in contract_segments
    ):
        raise ValueError(
            "The server's expert_history_contract must list its segments (an empty list for a model that reads no "
            f"history), got segments={contract_segments!r}."
        )
    segments: dict[str, Mapping[str, Any]] = {}
    for segment in contract_segments:
        kind = segment.get("kind")
        if kind not in ("action", "state") or kind in segments:
            raise ValueError(
                f"The server's expert_history_contract has a segment of kind {kind!r}, which is unknown here or "
                f"repeated (segments so far: {sorted(segments)})."
            )
        for key, expected_value in _segment_fields_this_client_builds(kind).items():
            if segment.get(key) != expected_value:
                raise ValueError(
                    f"The server's {kind} history segment has {key}={segment.get(key)!r}, but this client "
                    f"supports {expected_value!r}."
                )
        segments[kind] = segment
    state_row_seconds, state_sampler, action_steps, action_step_seconds = None, None, 0, None
    if (state := segments.get("state")) is not None:
        state_row_seconds = tuple(float(lag) for lag in state.get("row_seconds_before_now") or ())
        state_sampler = state.get("sampler")
        row_order = state.get("row_order")
        if row_order not in ("most_recent_first", "oldest_first"):
            raise ValueError(f"The server's state history has row_order={row_order!r}, which is unknown here.")
        if not all(math.isfinite(lag) for lag in state_row_seconds):
            raise ValueError(
                f"The server's state history lags must be finite, got {state.get('row_seconds_before_now')!r}. "
                "Serve a model whose state history rows are finite seconds before now."
            )
        expected_order = tuple(sorted(set(state_row_seconds), reverse=row_order == "oldest_first"))
        if not state_row_seconds or state_row_seconds != expected_order:
            raise ValueError(
                "The server's state history row_seconds_before_now must be distinct and follow its "
                f"row_order={row_order!r}, got {state.get('row_seconds_before_now')!r}."
            )
        if state_row_seconds[-1 if row_order == "oldest_first" else 0] <= 0.0:
            raise ValueError(f"The server's state history lags must be positive, got {state_row_seconds}.")
        if state_sampler not in get_args(_past_samples.StateHistorySampler):
            raise ValueError(f"The server's state history names the sampler {state_sampler!r}, which is unknown.")
    if (action := segments.get("action")) is not None:
        action_steps, action_step_seconds = action.get("steps"), action.get("step_seconds")
        steps_are_valid = isinstance(action_steps, int) and action_steps >= 1
        step_is_valid = isinstance(action_step_seconds, int | float) and 0.0 < action_step_seconds < math.inf
        if not (steps_are_valid and step_is_valid):
            raise ValueError(
                "The server's action history needs a positive integer steps and a positive step_seconds, got "
                f"steps={action_steps!r} and step_seconds={action_step_seconds!r}."
            )
        action_step_seconds = float(action_step_seconds)
    return ServedExpertHistory(state_row_seconds, state_sampler, action_steps, action_step_seconds)


def crop_camera_frame(
    frame: at.UInt8[np.ndarray, "image_height image_width 3"],
    tile_shape: tuple[int, int],
    scale: float,
    *,
    bottom_biased: bool,
    geometry: _image_view_config.CropGeometry,
) -> at.UInt8[np.ndarray, "crop_height crop_width 3"]:
    """Crop `frame` to a training camera crop window at its mean placement (see
    `video_observation.mean_camera_crop_window`); `bottom_biased` selects a wrist camera's placement.

    `geometry` is the `CameraCropConfig.geometry` the served model trained under: with "tile_aspect" the window has
    the aspect ratio of the `tile_shape` tile, with "frame_aspect" it keeps the frame's own.
    """
    top, left, crop_height, crop_width = _video_observation.mean_camera_crop_window(
        frame.shape[:2], tile_shape, scale, bottom_biased=bottom_biased, geometry=geometry
    )
    return frame[top : top + crop_height, left : left + crop_width]


def unified_actions_to_joint_targets(
    unified_actions: at.Float[np.ndarray, "action_horizon 20"],
    current_joints: at.Float[np.ndarray, "14"],
    *,
    action_mapping: _unified_spaces.ActionSpaceMapping,
    inverse_kinematics: _yam_kinematics.YamInverseKinematics,
    eef_calibration: _yam_kinematics.YamEefCalibration,
) -> tuple[at.Float[np.ndarray, "action_horizon 14"], at.Bool[np.ndarray, "action_horizon 2"]]:
    """Decode a chunk of unified-space EEF actions into the joint targets the YAM broker accepts.

    `unified_actions` must already be absolute (the served chain's `InverseChunkWiseDeltaActions`
    has added the reference state back) and unnormalized. `eef_calibration` is the calibration of the robot's rig:
    the one its request's gripper poses were computed under (for a joint-space server, the one the request carries).

    Returns the joint targets alongside the solver's per-pose, per-arm
    convergence mask. The mask is not advisory: a pose whose arm did not converge carries whatever
    the solver reached when it gave up, and commanding it would move the arm somewhere the policy
    never asked for. Callers must check it before sending anything.
    """
    unified_actions = np.asarray(unified_actions, dtype=np.float32)
    if unified_actions.ndim != 2 or unified_actions.shape[1] != action_mapping.target_spec.total_dim:
        raise ValueError(
            f"Expected [action_horizon, {action_mapping.target_spec.total_dim}] unified actions, "
            f"got shape {unified_actions.shape}."
        )
    current_joints = np.asarray(current_joints, dtype=np.float32)
    if current_joints.shape != (_yam_inputs.YAM_JOINT_DIM,):
        raise ValueError(
            f"Expected a {_yam_inputs.YAM_JOINT_DIM}D seed joint vector, got shape {current_joints.shape}."
        )

    eef_actions = action_mapping.apply_inverse_mapping_np(unified_actions)
    return _yam_kinematics.bimanual_eef_to_joints(
        eef_actions,
        inverse_kinematics,
        current_joints,
        eef_calibration,
    )


# =============================================================================
# Candidate action chunks: joint-space proposals -> the critic's and video generator's input spaces
# =============================================================================


# =============================================================================
# Deployment-side safety and observation assembly
# =============================================================================
# These live in the package rather than in the rollout script because they stand between a model
# output and a real robot: they need to be importable, tested, and shared by the rollout client and
# the pre-flight check without either owning them.

# Broker camera name -> the observation key `YamMotInputs` reads.
CAMERA_KEYS = {
    "top": "observation/base_0_rgb",
    "left_wrist": "observation/left_wrist_0_rgb",
    "right_wrist": "observation/right_wrist_0_rgb",
}

# Per-camera stacks `[T, H, W, 3]` of the frames captured before the current one, oldest first.
HISTORY_CAMERA_KEYS = {
    "top": "observation/history/base_0_rgb",
    "left_wrist": "observation/history/left_wrist_0_rgb",
    "right_wrist": "observation/history/right_wrist_0_rgb",
}

COMPOSITE_KEY = "observation/composite_rgb"
HISTORY_COMPOSITE_KEY = "observation/history/composite_rgb"

# Default (height, width) for YAM MoT serving; clients must match the served config's dimensions.
YAM_SERVE_COMPOSITE_SIZE = (448, 544)


def parse_camera_remap(spec: str | None) -> dict[str, str]:
    """Parse "--camera-remap"-style text into a physical-role -> broker-name mapping.

    `camera_node` names cameras by USB enumeration order (`configs/camera.yaml`), and the rig's
    three cameras share identical USB serials, so a re-enumeration can silently swap which broker
    name reports which physical camera without anyone touching that config. `spec` says which
    broker name to read for each physical role, as "role=broker_name,role=broker_name,role=broker_name"
    over the three known cameras, e.g. "top=left_wrist,left_wrist=right_wrist,right_wrist=top"
    un-rotates a capture where the enumeration walked one step. `None` or `""` is the identity
    mapping, for a broker with no enumeration problem.
    """
    known = tuple(CAMERA_KEYS)
    if not spec:
        return dict(zip(known, known, strict=True))

    remap: dict[str, str] = {}
    for entry in spec.split(","):
        role, separator, name = entry.partition("=")
        if not separator:
            raise ValueError(f"camera_remap entries must be ROLE=NAME, got {entry!r} in {spec!r}.")
        remap[role.strip()] = name.strip()

    if set(remap) != set(known):
        raise ValueError(f"camera_remap roles must be exactly {sorted(known)}, got {sorted(remap)}.")
    if set(remap.values()) != set(known):
        raise ValueError(f"camera_remap names must be exactly {sorted(known)}, got {sorted(remap.values())}.")
    return remap


def apply_camera_remap(
    images_rgb: dict[str, at.UInt8[np.ndarray, "*frame_axes 3"]],
    remap: dict[str, str],
) -> dict[str, at.UInt8[np.ndarray, "*frame_axes 3"]]:
    """Relabel broker-named frames onto physical roles, per `remap` (physical role -> broker name)."""
    missing = sorted(set(remap.values()) - set(images_rgb))
    if missing:
        raise ValueError(f"camera_remap needs broker frames {missing}, got {sorted(images_rgb)}.")
    return {role: images_rgb[name] for role, name in remap.items()}


def plan_duration_s(num_entries: int, action_rate_hz: float) -> float:
    """Wall-clock span `sample_plan` treats a `num_entries`-long plan as covering.

    A plan holds joint targets at `1/action_rate_hz` spacing starting at `t=0`, so its last entry
    sits at `(num_entries - 1) / action_rate_hz`; that is the point past which `sample_plan` clamps
    rather than interpolates. `num_entries <= 1` covers no span at all.
    """
    return max(num_entries - 1, 0) / action_rate_hz


def sample_plan(
    plan: at.Float[np.ndarray, "action_horizon 14"],
    plan_time_s: float,
    action_rate_hz: float,
) -> at.Float[np.ndarray, "14"]:
    """Command the joint targets `plan` predicts for a continuous instant, not a discrete index.

    `plan` is the IK output at the model's own rate (`action_rate_hz`, its training datasets' fps,
    not the control loop's). Sampling it on a wall clock rather than commanding one entry per
    control tick decouples motion speed from the loop's own rate: a tick fired at any wall-clock
    rate lands on the trajectory at the same wall-clock time a tick fired at any other rate would.
    `plan_time_s` at or past the plan's last entry (see `plan_duration_s`) clamps to that entry
    instead of extrapolating, so a tick that outlives its plan while the next one is in flight holds
    the last commanded pose rather than raising or overshooting.
    """
    if len(plan) == 0:
        raise ValueError("Cannot sample an empty plan.")
    last_index = len(plan) - 1
    if last_index == 0:
        return plan[0].copy()
    sample_index = plan_time_s * action_rate_hz
    if sample_index <= 0:
        return plan[0].copy()
    if sample_index >= last_index:
        return plan[last_index].copy()
    lower = int(np.floor(sample_index))
    upper = lower + 1
    fraction = sample_index - lower
    return ((1.0 - fraction) * plan[lower] + fraction * plan[upper]).astype(plan.dtype)


def check_reset_pose_has_solver_room(
    joints: at.Float[np.ndarray, "14"],
    joint_limits: at.Float[np.ndarray, "6 2"],
    minimum_slack: float = 0.05,
) -> str | None:
    """Return None if every arm joint of a reset target has room to move, else the reason it does not.

    A rollout starts from its reset pose and every inverse kinematics solve is seeded from wherever
    the arm currently is, so a reset target sitting on a joint limit clamps the solver for the whole
    run: it cannot step past the bound, and targets that are otherwise reachable fail.
    """
    for arm_name, arm_slice in (("left", _LEFT_ARM_JOINT_SLICE), ("right", _RIGHT_ARM_JOINT_SLICE)):
        arm = np.asarray(joints, dtype=np.float64)[arm_slice]
        slack_below = arm - joint_limits[:, 0]
        slack_above = joint_limits[:, 1] - arm
        slack = np.minimum(slack_below, slack_above)
        if (slack < minimum_slack).any():
            tightest = int(np.argmin(slack))
            return (
                f"{arm_name} joint {tightest} sits {slack[tightest]:.4f} rad from its limit "
                f"[{joint_limits[tightest, 0]:.4f}, {joint_limits[tightest, 1]:.4f}], "
                f"less than the {minimum_slack:.4f} rad the solver needs to work in"
            )
    return None


def build_observation(
    images_rgb: dict[str, at.UInt8[np.ndarray, "image_height image_width 3"]],
    poses: at.Float[np.ndarray, "16"],
    prompt: str,
    camera_remap: dict[str, str] | None = None,
    history_images_rgb: dict[str, at.UInt8[np.ndarray, "num_history_frames image_height image_width 3"]] | None = None,
    *,
    state_history_poses: at.Float[np.ndarray, "lags 16"] | None = None,
    state_history_lag_seconds: Sequence[float] | None = None,
    state_history_is_pad: at.Bool[np.ndarray, " lags"] | None = None,
) -> dict[str, Any]:
    """Assemble the request `YamMotInputs` consumes, from broker-named camera frames.

    `camera_remap` corrects a broker that reports a physical camera under the wrong name (see
    `parse_camera_remap`); the default is the identity mapping, so callers that already pass
    correctly-labeled frames are unaffected. `history_images_rgb` adds, per broker camera name, the
    stack of frames captured before `images_rgb` (oldest first) under `HISTORY_CAMERA_KEYS`; the
    same remap applies to it. `poses` is the robot's 16D bimanual gripper pose (`yam_kinematics.joints_to_bimanual_eef`
    under the client's rig calibration). `state_history_poses` and `state_history_lag_seconds` (both or neither) add
    the pose history for experts that read one (see `add_state_history`).
    """
    remap = camera_remap if camera_remap is not None else parse_camera_remap(None)
    images_rgb = apply_camera_remap(images_rgb, remap)
    observation: dict[str, Any] = {CAMERA_KEYS[camera]: image for camera, image in images_rgb.items()}
    if history_images_rgb is not None:
        history_images_rgb = apply_camera_remap(history_images_rgb, remap)
        observation.update({HISTORY_CAMERA_KEYS[camera]: stack for camera, stack in history_images_rgb.items()})
    observation["observation/state"] = _checked_poses(poses, "poses", leading_shape=())
    observation["prompt"] = prompt
    add_state_history(observation, state_history_poses, state_history_lag_seconds, state_history_is_pad)
    return observation


def _checked_poses(
    poses: at.Float[np.ndarray, "*b 16"], name: str, *, leading_shape: tuple[int, ...]
) -> at.Float[np.ndarray, "*b 16"]:
    """`poses` as float32, refused unless it is finite gripper poses of `leading_shape` (a client passing joints)."""
    poses = np.asarray(poses, np.float32)
    expected_shape = (*leading_shape, _yam_inputs.BIMANUAL_EEF_POSE_DIM)
    if poses.shape != expected_shape:
        raise ValueError(
            f"{name} must be {_yam_inputs.BIMANUAL_EEF_POSE_DIM}D bimanual gripper poses of shape {expected_shape} "
            f"(`yam_kinematics.joints_to_bimanual_eef` under the rig's calibration), got shape {poses.shape}."
        )
    if not np.all(np.isfinite(poses)):
        raise ValueError(f"{name} has non-finite poses.")
    return poses


def add_state_history(
    observation: dict[str, Any],
    state_history_poses: at.Float[np.ndarray, "lags 16"] | None,
    state_history_lag_seconds: Sequence[float] | None,
    state_history_is_pad: at.Bool[np.ndarray, " lags"] | None,
) -> None:
    """Add the gripper-pose history of a request and the lags it was taken at, which come together or not at all.

    `state_history_is_pad` (True where a lag reaches before the start of the history, so its row repeats the first
    sample) goes with them, since a served model that reads a state history refuses a request without it. The request
    also names the contract version it was built for (see `ValidateHistoryRequest`).
    """
    if (state_history_poses is None) != (state_history_lag_seconds is None):
        raise ValueError("state_history_poses and state_history_lag_seconds must be given together.")
    if state_history_poses is None:
        if state_history_is_pad is not None:
            raise ValueError("state_history_is_pad needs a state history to flag.")
        return
    if state_history_is_pad is None:
        raise ValueError(
            "A state history needs state_history_is_pad: a served model that reads one refuses a request without the "
            "mask of its lags that reach before the history's start."
        )
    observation[_yam_inputs.STATE_HISTORY_KEY] = _checked_poses(
        state_history_poses, "state_history_poses", leading_shape=(len(state_history_lag_seconds),)
    )
    observation[_yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY] = np.asarray(state_history_lag_seconds, np.float64)
    observation[_yam_inputs.STATE_HISTORY_IS_PAD_KEY] = np.asarray(state_history_is_pad, np.bool_)
    observation[_yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY] = _yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION


def add_action_history(
    observation: dict[str, Any],
    reached_poses: at.Float[np.ndarray, "steps 16"],
    commanded_poses: at.Float[np.ndarray, "steps 16"],
    is_pad: at.Bool[np.ndarray, " steps"],
    step_seconds: float,
) -> None:
    """Add the action history of a request (see `ACTION_HISTORY_REACHED_POSES_KEY`) and the step it was built at.

    `step_seconds` is the time between two history steps, which the server compares with its own action grid. The
    request also names the contract version it was built for (see `ValidateHistoryRequest`).
    """
    num_steps = len(is_pad)
    observation[_yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY] = _checked_poses(
        reached_poses, "reached_poses", leading_shape=(num_steps,)
    )
    observation[_yam_inputs.ACTION_HISTORY_COMMANDED_POSES_KEY] = _checked_poses(
        commanded_poses, "commanded_poses", leading_shape=(num_steps,)
    )
    observation[_yam_inputs.ACTION_HISTORY_IS_PAD_KEY] = np.asarray(is_pad, np.bool_)
    observation[_yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY] = float(step_seconds)
    observation[_yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY] = _yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION


def add_placeholder_expert_history(observation: dict[str, Any], model: "JointVideoModelConfig") -> None:
    """Add the history `model` reads to `observation`, every row `PLACEHOLDER_BIMANUAL_EEF_POSE` and none of it
    padding.

    Servers' own warm-up and probe requests carry shapes, not values, so a valid placeholder pose stands in for the
    robot's history. A model that reads no history gets nothing added.
    """
    history = model.expert_history
    if history.state is not None:
        row_lags = history.state.layout.row_lags
        add_state_history(
            observation,
            np.tile(PLACEHOLDER_BIMANUAL_EEF_POSE, (len(row_lags), 1)),
            row_lags,
            np.zeros((len(row_lags),), np.bool_),
        )
    if history.action is not None:
        steps = history.action.steps
        add_action_history(
            observation,
            np.tile(PLACEHOLDER_BIMANUAL_EEF_POSE, (steps, 1)),
            np.tile(PLACEHOLDER_BIMANUAL_EEF_POSE, (steps, 1)),
            np.zeros((steps,), np.bool_),
            1.0 / model.backbone.action_steps_per_second,
        )


def build_composited_observation(
    images_rgb: dict[str, at.UInt8[np.ndarray, "image_height image_width 3"]],
    poses: at.Float[np.ndarray, "16"],
    prompt: str,
    *,
    composite_size: tuple[int, int] = YAM_SERVE_COMPOSITE_SIZE,
    source_frame_size: tuple[int, int] | None = _yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE,
    tile_layout: _video_observation.TileLayout = "fastwam",
    camera_crop_scales: tuple[float, float, float] | None = None,
    camera_crop_geometry: _image_view_config.CropGeometry | None = None,
    camera_crop_windows: dict[str, _video_observation.CropWindow] | None = None,
    camera_remap: dict[str, str] | None = None,
    history_images_rgb: dict[str, at.UInt8[np.ndarray, "num_history_frames image_height image_width 3"]] | None = None,
    state_history_poses: at.Float[np.ndarray, "lags 16"] | None = None,
    state_history_lag_seconds: Sequence[float] | None = None,
    state_history_is_pad: at.Bool[np.ndarray, " lags"] | None = None,
) -> dict[str, Any]:
    """Assemble a YAM MoT request with client-composited RGB frames.

    Camera names, remapping, and history order follow `build_observation`. `composite_size` and
    `source_frame_size` are (height, width) pairs; they and `tile_layout` must match the served
    `YamMotInputs` config, which can only check the size of a composite it receives.
    `source_frame_size=None` skips the initial camera resize. `camera_crop_scales` (top, left wrist,
    right wrist) crops each resized camera frame with `crop_camera_frame` before it is tiled, for a
    model trained on cropped cameras; `camera_crop_geometry`, the geometry the model trained its crops under (the
    server publishes it, see `video_observation.camera_crop_geometry_from_server_metadata`), goes with it.
    `camera_crop_windows` (camera role -> `video_observation.CropWindow`, fractions of the frame) crops each camera to
    a window the operator placed instead of the training window `camera_crop_scales` gives; it also needs
    `camera_crop_geometry`, whose aspect each window must have (`video_observation.validate_crop_window`).
    Composites use `COMPOSITE_KEY` and `HISTORY_COMPOSITE_KEY`,
    with uint8 quantization as in `compose_observation_frame_uint8`. `poses` is the robot's 16D bimanual gripper pose
    (`yam_kinematics.joints_to_bimanual_eef` under the client's rig calibration). `state_history_poses` (row `j`
    taken `state_history_lag_seconds[j]` seconds before `poses`) and `state_history_lag_seconds` go together, for a
    served model that reads a UMI state history.
    `state_history_is_pad` marks the lags that reach before the start of the history (see `add_state_history`).
    """
    if camera_crop_scales is not None and camera_crop_windows is not None:
        raise ValueError("Give camera_crop_scales or camera_crop_windows, not both.")
    crops_given = camera_crop_scales is not None or camera_crop_windows is not None
    if crops_given != (camera_crop_geometry is not None):
        raise ValueError(
            "Camera crops (camera_crop_scales or camera_crop_windows) and camera_crop_geometry go together (both or "
            f"neither), got camera_crop_scales={camera_crop_scales}, camera_crop_windows={camera_crop_windows} and "
            f"camera_crop_geometry={camera_crop_geometry!r}."
        )
    if camera_crop_windows is not None and set(camera_crop_windows) != {"top", "left_wrist", "right_wrist"}:
        raise ValueError(
            f"camera_crop_windows needs top, left_wrist and right_wrist, got {sorted(camera_crop_windows)}."
        )
    remap = camera_remap if camera_remap is not None else parse_camera_remap(None)
    images_rgb = apply_camera_remap(images_rgb, remap)
    composite_height, composite_width = composite_size

    def compose(
        top: at.UInt8[np.ndarray, "top_height top_width 3"],
        left_wrist: at.UInt8[np.ndarray, "left_height left_width 3"],
        right_wrist: at.UInt8[np.ndarray, "right_height right_width 3"],
    ) -> at.UInt8[np.ndarray, "composite_height composite_width 3"]:
        if source_frame_size is not None:
            top, left_wrist, right_wrist = (
                _yam_inputs.resize_frame(frame, *source_frame_size) for frame in (top, left_wrist, right_wrist)
            )
        if camera_crop_windows is not None:
            assert camera_crop_geometry is not None
            tiles = _video_observation.camera_tile_shapes(composite_height, composite_width, tile_layout)
            frames = {"top": top, "left_wrist": left_wrist, "right_wrist": right_wrist}
            for (role, frame), tile in zip(frames.items(), tiles, strict=True):
                window = tuple(camera_crop_windows[role])
                _video_observation.validate_crop_window(window, frame.shape[:2], tile, camera_crop_geometry)
                frames[role] = _video_observation.crop_frame_to_window(frame, window)
            top, left_wrist, right_wrist = frames["top"], frames["left_wrist"], frames["right_wrist"]
        if camera_crop_scales is not None:
            assert camera_crop_geometry is not None
            top_scale, left_scale, right_scale = camera_crop_scales
            top_tile, left_tile, right_tile = _video_observation.camera_tile_shapes(
                composite_height, composite_width, tile_layout
            )
            top = crop_camera_frame(top, top_tile, top_scale, bottom_biased=False, geometry=camera_crop_geometry)
            left_wrist = crop_camera_frame(
                left_wrist, left_tile, left_scale, bottom_biased=True, geometry=camera_crop_geometry
            )
            right_wrist = crop_camera_frame(
                right_wrist, right_tile, right_scale, bottom_biased=True, geometry=camera_crop_geometry
            )
        return _video_observation.compose_observation_frame_uint8(
            top,
            left_wrist,
            right_wrist,
            composite_height=composite_height,
            composite_width=composite_width,
            tile_layout=tile_layout,
        )

    observation: dict[str, Any] = {
        COMPOSITE_KEY: compose(images_rgb["top"], images_rgb["left_wrist"], images_rgb["right_wrist"])
    }
    if history_images_rgb is not None:
        history_images_rgb = apply_camera_remap(history_images_rgb, remap)
        history_lengths = {stack.shape[0] for stack in history_images_rgb.values()}
        if len(history_lengths) != 1:
            raise ValueError(f"Every camera must carry the same number of history frames, got {history_lengths}.")
        (num_history_frames,) = history_lengths
        observation[HISTORY_COMPOSITE_KEY] = np.stack(
            [
                compose(
                    history_images_rgb["top"][index],
                    history_images_rgb["left_wrist"][index],
                    history_images_rgb["right_wrist"][index],
                )
                for index in range(num_history_frames)
            ]
        )
    observation["observation/state"] = _checked_poses(poses, "poses", leading_shape=())
    observation["prompt"] = prompt
    add_state_history(observation, state_history_poses, state_history_lag_seconds, state_history_is_pad)
    return observation
