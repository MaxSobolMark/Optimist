"""Forward and inverse kinematics for any serial arm described by a URDF.

`SerialChain` reads the chain of joints between two links of a URDF (revolute, continuous and fixed joints; a fixed
joint's transform folds into the next moving joint's origin, or into the tip offset after the last one) and maps joint
angles to the tip link's pose in the base link's frame, vectorized over any leading batch shape. `InverseKinematics`
solves the tip pose back to joint angles with damped least squares (Levenberg-Marquardt), seeded from the arm's
current joints so a trajectory stays on one branch.

URDF `rpy` is fixed-axis (extrinsic) roll-pitch-yaw, `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`, which is scipy's
`Rotation.from_euler("xyz", [r, p, y])`.
"""

from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at

_MOVING_JOINT_TYPES = ("revolute", "continuous")


def _parse_origin(joint_elem: ET.Element) -> at.Float[np.ndarray, "4 4"]:
    """A joint's fixed `<origin xyz rpy>` as a homogeneous transform (identity when absent)."""
    transform = np.eye(4)
    origin = joint_elem.find("origin")
    if origin is not None:
        transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    return transform


def _link_of(joint_elem: ET.Element, end: str) -> str:
    """The link a joint's `<parent>` or `<child>` (`end`) names."""
    element = joint_elem.find(end)
    if element is None or element.get("link") is None:
        raise ValueError(f"Joint {joint_elem.get('name')!r} names no {end} link.")
    return str(element.get("link"))


def _parse_axis(joint_elem: ET.Element) -> at.Float[np.ndarray, " 3"]:
    axis = joint_elem.find("axis")
    vector = np.array([1.0, 0.0, 0.0]) if axis is None else np.fromstring(axis.get("xyz", "1 0 0"), sep=" ")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError(f"Joint {joint_elem.get('name')!r} has a zero axis.")
    return vector / norm


def _rotations_about(axis: at.Float[np.ndarray, " 3"], angles: at.Float[np.ndarray, " n"]) -> np.ndarray:
    """[n, 4, 4] rotations by `angles` about the unit `axis`. A coordinate axis is built entry by entry, so a joint
    about z gives exactly the matrix [[c, -s, 0], [s, c, 0], [0, 0, 1]] with no rounding in the fixed entries."""
    cos, sin = np.cos(angles), np.sin(angles)
    rotation = np.zeros((len(angles), 4, 4))
    rotation[:, 3, 3] = 1.0
    coordinate = np.flatnonzero(np.abs(axis) == 1.0)
    if len(coordinate) == 1:
        index = int(coordinate[0])
        first, second = (index + 1) % 3, (index + 2) % 3
        sign = float(axis[index])
        rotation[:, index, index] = 1.0
        rotation[:, first, first] = cos
        rotation[:, second, second] = cos
        rotation[:, first, second] = -sign * sin
        rotation[:, second, first] = sign * sin
        return rotation
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    outer = np.outer(axis, axis)
    rotation[:, :3, :3] = (
        cos[:, None, None] * np.eye(3) + sin[:, None, None] * cross + (1.0 - cos)[:, None, None] * outer
    )
    return rotation


class SerialChain:
    """The joints from `base_link` to `tip_link` of a URDF: joint angles (radians, chain order) -> the tip link's
    pose in the base link's frame."""

    def __init__(self, urdf_path: pathlib.Path | str, base_link: str, tip_link: str) -> None:
        root = ET.parse(urdf_path).getroot()
        joint_into = {_link_of(joint, "child"): joint for joint in root.findall("joint")}
        path = []
        link = tip_link
        while link != base_link:
            if link not in joint_into:
                raise ValueError(f"{urdf_path}: no chain of joints from {base_link!r} to {tip_link!r}.")
            joint = joint_into[link]
            path.append(joint)
            link = _link_of(joint, "parent")
        path.reverse()

        origins, axes, names, limits = [], [], [], []
        pending = np.eye(4)
        for joint in path:
            kind = joint.get("type")
            if kind == "fixed":
                pending = pending @ _parse_origin(joint)
                continue
            if kind not in _MOVING_JOINT_TYPES:
                raise ValueError(f"{urdf_path}: joint {joint.get('name')!r} is {kind}; only revolute, continuous and "
                                 "fixed joints are supported.")  # fmt: skip
            origin = _parse_origin(joint)
            origins.append(origin if np.array_equal(pending, np.eye(4)) else pending @ origin)
            pending = np.eye(4)
            axes.append(_parse_axis(joint))
            names.append(joint.get("name"))
            limit = joint.find("limit")
            if kind == "continuous" or limit is None:
                limits.append((-np.inf, np.inf))
            else:
                limits.append((float(limit.get("lower")), float(limit.get("upper"))))
        if not names:
            raise ValueError(f"{urdf_path}: the chain from {base_link!r} to {tip_link!r} has no moving joint.")
        self.joint_names: tuple[str, ...] = tuple(names)
        self.joint_limits: at.Float[np.ndarray, "n 2"] = np.asarray(limits, dtype=np.float64)
        self._origins: at.Float[np.ndarray, "n 4 4"] = np.stack(origins)
        self._axes: at.Float[np.ndarray, "n 3"] = np.stack(axes)
        # Fixed joints after the last moving one (None when there are none, so the product is not touched).
        self._tip_offset = None if np.array_equal(pending, np.eye(4)) else pending

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def fk(
        self, joint_angles: at.Float[np.ndarray, "*b n"]
    ) -> tuple[at.Float[np.ndarray, "*b 3"], at.Float[np.ndarray, "*b 4"]]:
        """The tip link's position and xyzw quaternion in the base link's frame."""
        if joint_angles.shape[-1] != self.num_joints:
            raise ValueError(f"The chain has {self.num_joints} joints, got angles of shape {joint_angles.shape}.")
        leading_shape = joint_angles.shape[:-1]
        num_poses = int(np.prod(leading_shape))
        angles = joint_angles.reshape(num_poses, self.num_joints).astype(np.float64)
        accumulated = self._origins[0][None] @ _rotations_about(self._axes[0], angles[:, 0])
        for index in range(1, self.num_joints):
            accumulated = accumulated @ (
                self._origins[index][None] @ _rotations_about(self._axes[index], angles[:, index])
            )
        if self._tip_offset is not None:
            accumulated = accumulated @ self._tip_offset
        position = accumulated[:, :3, 3].reshape(*leading_shape, 3)
        quaternion_xyzw = Rotation.from_matrix(accumulated[:, :3, :3]).as_quat().reshape(*leading_shape, 4)
        return position, quaternion_xyzw


class InverseKinematics:
    """Damped-least-squares IK for one `SerialChain`: tip pose -> joint angles.

    The solver uses a central-difference Jacobian, adaptive damping, and joint-limit clipping. Seeding each target
    from the arm's current joints keeps a trajectory on one continuous IK branch. The seed is also a null-space
    attractor (`seed_pull`) near singularities and on redundant arms, where the target pose does not determine one
    joint combination.

    Position tolerance is in metres. Rotation tolerance, maximum joint step, and finite-difference step are in
    radians. The damping bounds control the Levenberg-Marquardt schedule; `seed_pull` is a dimensionless null-space
    gain.
    """

    def __init__(
        self,
        chain: SerialChain,
        *,
        damping: float = 0.05,
        max_iterations: int = 200,
        position_tolerance: float = 1e-4,
        rotation_tolerance: float = 1e-3,
        max_joint_step: float = 0.2,
        finite_difference_step: float = 1e-6,
        damping_retries: int = 12,
        min_damping: float = 1e-4,
        max_damping: float = 10.0,
        seed_pull: float = 0.5,
    ):
        self.chain = chain
        self.joint_limits: at.Float[np.ndarray, "n 2"] = chain.joint_limits
        self._damping = damping
        self._max_iterations = max_iterations
        self._position_tolerance = position_tolerance
        self._rotation_tolerance = rotation_tolerance
        self._max_joint_step = max_joint_step
        self._finite_difference_step = finite_difference_step
        self._damping_retries = damping_retries
        self._min_damping = min_damping
        self._max_damping = max_damping
        self._seed_pull = seed_pull

    def _pose_error(
        self, joints: at.Float[np.ndarray, " n"], target_position: at.Float[np.ndarray, " 3"], target_rotation: Rotation
    ) -> tuple[at.Float[np.ndarray, " 6"], float, float]:
        position, quaternion = self.chain.fk(joints)
        position_error = target_position - position
        rotation_error = (target_rotation * Rotation.from_quat(quaternion).inv()).as_rotvec()
        return (
            np.concatenate([position_error, rotation_error]),
            float(np.linalg.norm(position_error)),
            float(np.linalg.norm(rotation_error)),
        )

    def _jacobian(self, joints: at.Float[np.ndarray, " n"]) -> at.Float[np.ndarray, "6 n"]:
        """Position and world-frame rotation-vector derivatives with respect to the joints."""
        num_joints = self.chain.num_joints
        step = self._finite_difference_step
        perturbations = np.repeat(joints[None], 2 * num_joints, axis=0)
        for index in range(num_joints):
            perturbations[index, index] += step
            perturbations[num_joints + index, index] -= step
        positions, quaternions = self.chain.fk(perturbations)
        rotations = Rotation.from_quat(quaternions)

        jacobian = np.zeros((6, num_joints))
        jacobian[:3] = ((positions[:num_joints] - positions[num_joints:]) / (2.0 * step)).T
        for index in range(num_joints):
            delta_rotation = (rotations[index] * rotations[num_joints + index].inv()).as_rotvec()
            jacobian[3:, index] = delta_rotation / (2.0 * step)
        return jacobian

    def solve(
        self,
        target_position: at.Float[np.ndarray, " 3"],
        target_quaternion_xyzw: at.Float[np.ndarray, " 4"],
        seed_joints: at.Float[np.ndarray, " n"],
    ) -> tuple[at.Float[np.ndarray, " n"], bool]:
        """Solve one tip pose. Returns `(joints, converged)`.

        Levenberg-Marquardt rather than fixed-damping least squares: a step that increases the residual is rejected
        and retried with more damping, which is what lets a seed far from the target converge instead of oscillating
        across a singularity. Damping relaxes again after an accepted step, so the well-conditioned stretches still
        take near-Gauss-Newton strides.

        A non-converged solve still returns its best iterate and a false convergence flag, allowing the caller to
        reject the result without an exception interrupting the trajectory.
        """
        num_joints = self.chain.num_joints
        anchor = np.clip(np.asarray(seed_joints, dtype=np.float64), self.joint_limits[:, 0], self.joint_limits[:, 1])
        joints = anchor.copy()
        target_rotation = Rotation.from_quat(target_quaternion_xyzw)
        damping = self._damping

        for _ in range(self._max_iterations):
            error, position_residual, rotation_residual = self._pose_error(joints, target_position, target_rotation)
            if position_residual < self._position_tolerance and rotation_residual < self._rotation_tolerance:
                return joints, True

            jacobian = self._jacobian(joints)
            accepted = False
            for _ in range(self._damping_retries):
                gram = jacobian @ jacobian.T + (damping**2) * np.eye(6)
                pseudo_inverse = jacobian.T @ np.linalg.inv(gram)
                joint_step = pseudo_inverse @ error
                # Pull the unconstrained directions back toward the seed. At full rank on a 6-joint arm the projector
                # is ~0 and this does nothing; it bites near a singularity (a wrist whose joints share an axis, where
                # the split between them is arbitrary) and in a redundant arm's null space. Without it the solver is
                # free to wander many radians for a millimetre of pose correction, which reaches the same tip pose
                # through a completely different arm configuration and reads as a discontinuity to anything
                # commanding the result.
                null_space = np.eye(num_joints) - pseudo_inverse @ jacobian
                joint_step = joint_step + self._seed_pull * (null_space @ (anchor - joints))
                joint_step = np.clip(joint_step, -self._max_joint_step, self._max_joint_step)
                candidate = np.clip(joints + joint_step, self.joint_limits[:, 0], self.joint_limits[:, 1])
                candidate_error, _, _ = self._pose_error(candidate, target_position, target_rotation)
                if np.linalg.norm(candidate_error) < np.linalg.norm(error):
                    joints = candidate
                    damping = max(damping * 0.7, self._min_damping)
                    accepted = True
                    break
                damping = min(damping * 2.5, self._max_damping)
            if not accepted:
                break

        _, position_residual, rotation_residual = self._pose_error(joints, target_position, target_rotation)
        converged = position_residual < self._position_tolerance and rotation_residual < self._rotation_tolerance
        return joints, converged


def restart_seeds(
    primary_seed: at.Float[np.ndarray, " n"], limits: at.Float[np.ndarray, "n 2"], num_spread: int = 6
) -> list[at.Float[np.ndarray, " n"]]:
    """The primary seed, the range midpoint, and a deterministic spread of restart seeds within `limits` (a joint
    without limits spreads over one turn)."""
    bounded = np.where(np.isfinite(limits), limits, np.array([-np.pi, np.pi]))
    midpoint = bounded.mean(axis=1)
    generator = np.random.default_rng(0)
    spread = generator.uniform(bounded[:, 0], bounded[:, 1], size=(num_spread, limits.shape[0]))
    return [np.asarray(primary_seed, dtype=np.float64), midpoint, *spread]
