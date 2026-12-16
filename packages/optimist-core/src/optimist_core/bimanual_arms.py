"""Two arms on one rig: joint vectors <-> the unified bimanual gripper poses, for any serial arm.

The unified bimanual layout is 16 values, per arm (left first) the grasp point's position (3, metres), the gripper
orientation as a quaternion x, y, z, w (4) and the gripper opening (1, 0 closed .. 1 open). The gripper axes are
x along the approach (from the wrist toward the fingertips), y along the line the jaws close on and z completing a
right-handed frame; positions and orientations are in the rig frame, whose origin and axes the arms' mounts define
(the left arm's base for a YAM pair).

A joint vector is, per arm (left first), its chain's joint angles in chain order and then its gripper opening, so a
pair of n-joint arms has 2 (n + 1) values. Each arm's `ArmMount` places its base in the rig frame and its tool on its
tip link: the grasp point in tip-link coordinates and the gripper axes as columns in tip-link coordinates.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from optimist_core import serial_chain as _serial_chain
import optimist_core.array_typing as at

Arm = Literal["left", "right"]
ARMS: tuple[Arm, Arm] = ("left", "right")
GRIPPER_POSE_DIM = 16
# One arm's slices of the 16D gripper-pose layout.
_POSE_POSITIONS = (slice(0, 3), slice(8, 11))
_POSE_QUATERNIONS = (slice(3, 7), slice(11, 15))
_POSE_OPENINGS = (7, 15)


@dataclasses.dataclass(frozen=True)
class ArmMount:
    """Where one arm sits on the rig and where its tool is on the arm.

    `base_position` and `base_rotation` place the chain's base link in the rig frame (`base_rotation` None for the
    rig's own axes). `grasp_point_in_tip` is the point between the closed fingertips in tip-link coordinates (metres).
    `gripper_axes_in_tip` holds the gripper's approach, jaw and up axes as its columns, in tip-link coordinates."""

    base_position: at.Float[np.ndarray, " 3"]
    grasp_point_in_tip: at.Float[np.ndarray, " 3"]
    gripper_axes_in_tip: at.Float[np.ndarray, "3 3"]
    base_rotation: at.Float[np.ndarray, "3 3"] | None = None

    def __post_init__(self) -> None:
        axes = np.asarray(self.gripper_axes_in_tip, dtype=np.float64)
        if axes.shape != (3, 3) or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6) or np.linalg.det(axes) < 0:
            raise ValueError(
                f"gripper_axes_in_tip must be a rotation (orthonormal, right-handed), got {axes.tolist()}."
            )
        if self.base_rotation is not None:
            rotation = np.asarray(self.base_rotation, dtype=np.float64)
            if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
                raise ValueError(f"base_rotation must be a rotation matrix, got {rotation.tolist()}.")


class BimanualArms:
    """Two arms of the same `SerialChain`, mounted by `mounts`: forward kinematics to the unified gripper poses and
    inverse kinematics back, with `ik` (`serial_chain.InverseKinematics` of the chain by default)."""

    def __init__(
        self,
        chain: _serial_chain.SerialChain,
        mounts: dict[Arm, ArmMount],
        ik: _serial_chain.InverseKinematics | None = None,
    ) -> None:
        if set(mounts) != set(ARMS):
            raise ValueError(f"Mounts must name the left and right arms, got {sorted(mounts)}.")
        self.chain = chain
        self.mounts = mounts
        self.ik = ik if ik is not None else _serial_chain.InverseKinematics(chain)
        joints = chain.num_joints
        self.joints_per_arm = joints
        self.joint_dim = 2 * (joints + 1)
        self.arm_slices: dict[Arm, slice] = {"left": slice(0, joints), "right": slice(joints + 1, 2 * joints + 1)}
        self.gripper_indices: tuple[int, int] = (joints, 2 * joints + 1)

    @property
    def joint_limits(self) -> at.Float[np.ndarray, "n 2"]:
        return self.chain.joint_limits

    # ------------------------------------------------------------------ joints -> gripper poses

    def arm_pose(
        self, arm: Arm, tip_position: at.Float[np.ndarray, "*b 3"], tip_quaternion_xyzw: at.Float[np.ndarray, "*b 4"]
    ) -> tuple[at.Float[np.ndarray, "*b 3"], at.Float[np.ndarray, "*b 4"]]:
        """Tip-link poses in the arm's base frame -> its grasp point and gripper orientation in the rig frame."""
        mount = self.mounts[arm]
        leading_shape = tip_position.shape[:-1]
        num_poses = int(np.prod(leading_shape))
        tip_rotation = Rotation.from_quat(tip_quaternion_xyzw.reshape(num_poses, 4))
        position = tip_position.reshape(num_poses, 3) + tip_rotation.apply(mount.grasp_point_in_tip)
        rotation_matrix = Rotation.from_quat(tip_quaternion_xyzw.reshape(num_poses, 4)).as_matrix()
        if mount.base_rotation is not None:
            position = position @ np.asarray(mount.base_rotation).T
            rotation_matrix = np.asarray(mount.base_rotation) @ rotation_matrix
        position = position + mount.base_position
        quaternion = Rotation.from_matrix(rotation_matrix @ mount.gripper_axes_in_tip).as_quat()
        return position.reshape(*leading_shape, 3), quaternion.reshape(*leading_shape, 4)

    def gripper_poses(self, joint_vectors: at.Float[np.ndarray, "*b j"]) -> at.Float[np.ndarray, "*b 16"]:
        """Joint vectors -> the unified 16D gripper poses (openings carried over), in the input's dtype."""
        if joint_vectors.shape[-1] != self.joint_dim:
            raise ValueError(f"The arms take [{self.joint_dim}] joint vectors, got {joint_vectors.shape}.")
        parts = []
        for arm in ARMS:
            tip_position, tip_quaternion = self.chain.fk(joint_vectors[..., self.arm_slices[arm]])
            position, quaternion = self.arm_pose(arm, tip_position, tip_quaternion)
            gripper = self.gripper_indices[ARMS.index(arm)]
            parts += [position, quaternion, joint_vectors[..., gripper : gripper + 1]]
        return np.concatenate(parts, axis=-1).astype(joint_vectors.dtype)

    # ------------------------------------------------------------------ gripper poses -> joints

    def tip_target(
        self, arm: Arm, position: at.Float[np.ndarray, " 3"], quaternion_xyzw: at.Float[np.ndarray, " 4"]
    ) -> tuple[at.Float[np.ndarray, " 3"], at.Float[np.ndarray, " 4"]]:
        """A grasp-point pose in the rig frame -> the tip-link pose in the arm's base frame that puts it there."""
        mount = self.mounts[arm]
        position = np.asarray(position, dtype=np.float64).reshape(1, 3) - mount.base_position
        rotation = Rotation.from_quat(np.asarray(quaternion_xyzw).reshape(1, 4)).as_matrix()
        if mount.base_rotation is not None:
            position = position @ np.asarray(mount.base_rotation)
            rotation = np.asarray(mount.base_rotation).T @ rotation
        tip_quaternion = Rotation.from_matrix(rotation @ mount.gripper_axes_in_tip.T).as_quat()
        offset = Rotation.from_quat(tip_quaternion).apply(mount.grasp_point_in_tip)
        return (position - offset).reshape(3), tip_quaternion.reshape(4)

    def solve_arm(
        self,
        arm: Arm,
        position: at.Float[np.ndarray, " 3"],
        quaternion_xyzw: at.Float[np.ndarray, " 4"],
        seed: at.Float[np.ndarray, " n"],
        restarts: Sequence[at.Float[np.ndarray, " n"]] = (),
    ) -> tuple[at.Float[np.ndarray, " n"], bool]:
        """Joint angles that put `arm`'s grasp point at the pose, from `seed`, then from each of `restarts` until one
        converges. Returns the joints (the last attempt's best iterate when none converges) and whether one did."""
        tip_position, tip_quaternion = self.tip_target(arm, position, quaternion_xyzw)
        solution, converged = self.ik.solve(tip_position, tip_quaternion, seed)
        if not converged:
            # An arm has several branches reaching the same pose and damped least squares only finds the one its
            # seed sits in: retry from the caller's known-good seed, then from fixed spread configurations.
            for restart in restarts:
                solution, converged = self.ik.solve(tip_position, tip_quaternion, restart)
                if converged:
                    break
        return solution, converged

    def joint_targets(
        self, gripper_poses: at.Float[np.ndarray, "poses 16"], seed: at.Float[np.ndarray, " j"]
    ) -> tuple[at.Float[np.ndarray, "poses j"], at.Bool[np.ndarray, "poses 2"]]:
        """Unified gripper poses -> joint vectors, with a per-pose, per-arm convergence mask.

        Solves along the pose axis, seeding each solve from the previous solution, which keeps a commanded
        trajectory on one continuous branch. A failed solve is retried from `seed` and spread seeds and, if it still
        fails, is not allowed to seed the next pose: otherwise one unreachable target degrades every solve after it.
        `seed`'s grippers do not seed IK; each pose's opening is carried over."""
        if gripper_poses.shape[-1] != GRIPPER_POSE_DIM:
            raise ValueError(f"Expected [poses, {GRIPPER_POSE_DIM}] gripper poses, got {gripper_poses.shape}.")
        leading_shape = gripper_poses.shape[:-1]
        num_poses = int(np.prod(leading_shape))
        flat = gripper_poses.reshape(num_poses, GRIPPER_POSE_DIM).astype(np.float64)
        joint_vectors = np.zeros((num_poses, self.joint_dim))
        convergence = np.zeros((num_poses, 2), dtype=bool)
        original_seed = np.asarray(seed, dtype=np.float64).reshape(self.joint_dim)
        current_seed = original_seed.copy()
        restarts = {arm: _serial_chain.restart_seeds(original_seed[self.arm_slices[arm]], self.ik.joint_limits)
                    for arm in ARMS}  # fmt: skip
        for pose_index, pose in enumerate(flat):
            for arm_index, arm in enumerate(ARMS):
                arm_slice = self.arm_slices[arm]
                solution, converged = self.solve_arm(
                    arm, pose[_POSE_POSITIONS[arm_index]], pose[_POSE_QUATERNIONS[arm_index]],
                    current_seed[arm_slice], restarts[arm],
                )  # fmt: skip
                joint_vectors[pose_index, arm_slice] = solution
                joint_vectors[pose_index, self.gripper_indices[arm_index]] = pose[_POSE_OPENINGS[arm_index]]
                convergence[pose_index, arm_index] = converged
                if converged:
                    current_seed[arm_slice] = solution
        return joint_vectors.reshape(*leading_shape, self.joint_dim), convergence.reshape(*leading_shape, 2)

    # ------------------------------------------------------------------ straight moves

    def shift_along_approach(
        self, joints: at.Float[np.ndarray, " j"], distance_m: float
    ) -> tuple[at.Float[np.ndarray, " j"], at.Bool[np.ndarray, " 2"]]:
        """Both arms' joints after moving each gripper `distance_m` along its own approach axis, orientations and
        openings unchanged, each arm solved from its own current joints. Returns float32 joints and one convergence
        flag per arm; a non-converged arm's joints are the solver's best iterate and must not be commanded."""
        if joints.shape != (self.joint_dim,):
            raise ValueError(f"Expected a [{self.joint_dim}] joint vector, got {joints.shape}.")
        shifted = np.asarray(joints, dtype=np.float64).copy()
        converged = np.zeros(2, dtype=bool)
        for arm_index, arm in enumerate(ARMS):
            arm_slice = self.arm_slices[arm]
            position, quaternion_xyzw = self.chain.fk(shifted[arm_slice])
            approach = Rotation.from_quat(quaternion_xyzw).as_matrix() @ self.mounts[arm].gripper_axes_in_tip[:, 0]
            shifted[arm_slice], converged[arm_index] = self.ik.solve(
                position + distance_m * approach, quaternion_xyzw, shifted[arm_slice]
            )
        return shifted.astype(np.float32), converged

    def approach_sweep(
        self, joints: at.Float[np.ndarray, " j"], distance_m: float, num_entries: int
    ) -> tuple[at.Float[np.ndarray, "num_entries j"], at.Bool[np.ndarray, "num_entries 2"]]:
        """A straight, evenly spaced sweep of both grippers along their approach axes, as joint targets: entry 0 is
        `joints` and the last sits `distance_m` ahead, each entry solved from the one before."""
        if num_entries < 2:
            raise ValueError(f"A sweep needs at least 2 entries, got {num_entries}.")
        plan = np.zeros((num_entries, self.joint_dim), dtype=np.float32)
        converged = np.zeros((num_entries, 2), dtype=bool)
        plan[0] = np.asarray(joints, dtype=np.float32)
        converged[0] = True
        step_m = distance_m / (num_entries - 1)
        for index in range(1, num_entries):
            plan[index], converged[index] = self.shift_along_approach(plan[index - 1], step_m)
        return plan, converged

    # ------------------------------------------------------------------ safety

    def hold_to_limits(self, joint_targets: at.Float[np.ndarray, "steps j"]) -> at.Float[np.ndarray, "steps j"]:
        """`joint_targets` with every arm joint past one of its URDF limits held at that limit (grippers untouched)."""
        held = np.array(joint_targets, copy=True)
        for arm in ARMS:
            held[:, self.arm_slices[arm]] = np.clip(held[:, self.arm_slices[arm]], self.joint_limits[:, 0],
                                                    self.joint_limits[:, 1])  # fmt: skip
        return held

    def chunk_problem(
        self,
        joint_targets: at.Float[np.ndarray, "steps j"],
        converged: at.Bool[np.ndarray, "steps 2"],
        current_joints: at.Float[np.ndarray, " j"],
        *,
        max_joint_step: float,
        max_gripper_step: float,
    ) -> str | None:
        """Why a chunk of joint targets must not run from `current_joints`, or None.

        Every pose must have converged in IK, every arm joint stay inside the chain's limits, and no arm joint move
        more than `max_joint_step` (radians) in one step. The arm step check is seeded with the current joints rather
        than the chunk's own first entry, so a jump between where the arm is and where the plan starts is caught as
        well as one inside the plan. A chunk that fails is discarded whole: commanding its safe prefix would leave
        the arm somewhere the policy never chose.

        The grippers carry a 0..1 opening and have their own cap, `max_gripper_step` (a fraction of their travel),
        on every step but the first: a chunk's first gripper target is an absolute one-shot command, routinely
        close to the full range away from the current opening ("open" or "close" as a single instruction), and
        capping it like an in-plan step would reject nearly every real grasp.
        """
        if not np.isfinite(joint_targets).all():
            return "joint targets contain nonfinite values"
        if not np.isfinite(current_joints).all():
            return "measured joints contain nonfinite values"
        if not converged.all():
            num_steps = len(converged)
            unsolved = []
            for arm_index, arm in enumerate(ARMS):
                failed_steps = np.flatnonzero(~converged[:, arm_index])
                if failed_steps.size:
                    unsolved.append(
                        f"the {arm} arm at {failed_steps.size} of {num_steps} steps (first at step {failed_steps[0] + 1})"
                    )
            return "IK found no joint solution for " + " and ".join(unsolved)
        limits = self.joint_limits
        for arm in ARMS:
            arm_targets = joint_targets[:, self.arm_slices[arm]]
            below, above = limits[:, 0] - arm_targets, arm_targets - limits[:, 1]
            excess = np.maximum(below, above)
            if (excess > 1e-9).any():
                step, joint = np.unravel_index(int(np.argmax(excess)), excess.shape)
                side, limit = ("lower", limits[joint, 0]) if below[step, joint] > 0 else ("upper", limits[joint, 1])
                return (f"the {arm} arm's plan leaves its URDF joint limits (joint {joint + 1} at "
                        f"{arm_targets[step, joint]:.3f} rad at step {step + 1}, {side} limit {limit:.3f})")  # fmt: skip
        steps = np.abs(np.diff(np.concatenate([current_joints[None, :], joint_targets], axis=0), axis=0))
        for arm in ARMS:
            largest_arm = float(steps[:, self.arm_slices[arm]].max())
            if largest_arm > max_joint_step:
                return f"the {arm} arm moves {largest_arm:.2f} rad in one step, over the {max_joint_step:.2f} cap"
        gripper_steps_inside_plan = steps[1:, list(self.gripper_indices)]
        for arm, gripper_steps in zip(ARMS, gripper_steps_inside_plan.T, strict=True):
            largest_gripper = float(gripper_steps.max()) if gripper_steps.size else 0.0
            if largest_gripper > max_gripper_step:
                return (
                    f"the {arm} gripper moves {largest_gripper:.2f} of its travel in one step, over the "
                    f"{max_gripper_step:.2f} cap"
                )
        return None
