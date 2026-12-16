"""Exact forward kinematics for the AgiBot G2 dual-arm grippers.

AgiBot World 2026 records seven arm joints per side. The constants below are the
G2 chains published in AgibotTech/genie_sim's
``G2/G2_omnipicker_fixed_dual.urdf`` at commit
``24dc6bc4ae2accfa096ec02a4b8984c1ba8754bc``. FK is evaluated in the shared
``arm_base_link`` frame and extended through the fixed Omnipicker joints to
``gripper_{l,r}_center_link``, the physical grasp-center frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    import optimist_core.array_typing as at

_LEFT_ORIGIN_XYZ = np.array(
    [
        [0.0, 0.0, 0.069],
        [0.0, 0.0, 0.1745],
        [0.0, 0.0, 0.0],
        [0.018, 0.0, 0.287],
        [-0.018, 0.0, 0.0],
        [0.0, 0.0, 0.314],
        [0.0, 0.0, 0.0],
        [0.095, 0.0, 0.0],
    ],
    dtype=np.float64,
)
_LEFT_ORIGIN_RPY = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.5708, 0.0, 0.0],
        [-1.5708, 0.0, 0.0],
        [1.5708, 0.0, 0.0],
        [-1.5708, 0.0, 0.0],
        [1.5708, 0.0, 0.0],
        [1.5708, 0.0, 1.5708],
        [3.1416, -1.5708, 0.0],
    ],
    dtype=np.float64,
)
_RIGHT_ORIGIN_XYZ = _LEFT_ORIGIN_XYZ.copy()
_RIGHT_ORIGIN_XYZ[0, 2] = -0.069
_RIGHT_ORIGIN_RPY = np.array(
    [
        [np.pi, 0.0, 0.0],
        [np.pi / 2.0, 0.0, 0.0],
        [-np.pi / 2.0, 0.0, 0.0],
        [np.pi / 2.0, 0.0, 0.0],
        [-np.pi / 2.0, 0.0, 0.0],
        [np.pi / 2.0, 0.0, 0.0],
        [np.pi / 2.0, 0.0, np.pi / 2.0],
        [np.pi, -np.pi / 2.0, 0.0],
    ],
    dtype=np.float64,
)

# arm_end_link -> gripper_base_link is +6.1 mm along z; gripper_base_link ->
# gripper_center_link is +130.08 mm along z. Their +90/-90 degree z rotations
# cancel, so the center and arm-end frames have identical orientations.
GRIPPER_CENTER_OFFSET = np.array([0.0, 0.0, 0.13618], dtype=np.float64)

# Columns are the Omnipicker's approach, jaw and up axes in `gripper_{l,r}_center_link`, identical on
# both arms; up = approach x jaw. The fingers open along the center frame's y axis and the hand camera
# sits on its +x side (up). The URDF's finger linkage and camera mesh are rotated a quarter turn about
# the approach axis from the real gripper: the per-frame hand-camera extrinsics AgiBot World records
# (`extrinsic_end_T_hand_{left,right}`) place the camera at +0.08 m along center x, and the hand-camera
# images show the fingers opening along the axis that projects to center y.
GRIPPER_AXES_IN_CENTER_LINK: at.Float[np.ndarray, "3 3"] = np.array(
    [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64
)

LEFT_ARM_JOINTS = slice(0, 7)
RIGHT_ARM_JOINTS = slice(7, 14)


def _origin_transforms(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    transforms = np.broadcast_to(np.eye(4), (xyz.shape[0], 4, 4)).copy()
    transforms[:, :3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transforms[:, :3, 3] = xyz
    return transforms


_LEFT_ORIGINS = _origin_transforms(_LEFT_ORIGIN_XYZ, _LEFT_ORIGIN_RPY)
_RIGHT_ORIGINS = _origin_transforms(_RIGHT_ORIGIN_XYZ, _RIGHT_ORIGIN_RPY)


def forward_kinematics(
    joint_angles: at.Float[np.ndarray, "*batch 7"],
    arm: Literal["left", "right"],
    *,
    gripper_center: bool = True,
) -> tuple[at.Float[np.ndarray, "*batch 3"], at.Float[np.ndarray, "*batch 4"]]:
    """Return an arm-end or physical gripper-center pose in ``arm_base_link``.

    The returned quaternion is active xyzw: its rotation matrix maps vectors from
    the returned body frame into ``arm_base_link``.
    """
    if joint_angles.shape[-1] != 7:
        raise ValueError(f"AgiBot G2 FK expects seven arm joints, got shape {joint_angles.shape}")
    if arm == "left":
        origins = _LEFT_ORIGINS
    elif arm == "right":
        origins = _RIGHT_ORIGINS
    else:
        raise ValueError(f"AgiBot G2 arm must be 'left' or 'right', got {arm!r}")
    leading_shape = joint_angles.shape[:-1]
    num_poses = int(np.prod(leading_shape)) if leading_shape else 1
    angles = np.asarray(joint_angles, dtype=np.float64).reshape(num_poses, 7)

    cosines = np.cos(angles)
    sines = np.sin(angles)
    joint_rotations = np.zeros((num_poses, 7, 4, 4), dtype=np.float64)
    joint_rotations[..., 0, 0] = cosines
    joint_rotations[..., 0, 1] = -sines
    joint_rotations[..., 1, 0] = sines
    joint_rotations[..., 1, 1] = cosines
    joint_rotations[..., 2, 2] = 1.0
    joint_rotations[..., 3, 3] = 1.0

    accumulated = np.broadcast_to(np.eye(4), (num_poses, 4, 4)).copy()
    for joint_index in range(7):
        accumulated = accumulated @ origins[joint_index] @ joint_rotations[:, joint_index]
    accumulated = accumulated @ origins[7]

    position = accumulated[:, :3, 3]
    rotation_matrix = accumulated[:, :3, :3]
    if gripper_center:
        position = position + rotation_matrix @ GRIPPER_CENTER_OFFSET
    quaternion_xyzw = Rotation.from_matrix(rotation_matrix).as_quat()
    output_dtype = np.asarray(joint_angles).dtype
    return (
        position.reshape(*leading_shape, 3).astype(output_dtype),
        quaternion_xyzw.reshape(*leading_shape, 4).astype(output_dtype),
    )


def joints_to_projected_eef(
    joint_positions: at.Float[np.ndarray, "*batch 14"],
    gripper_positions: at.Float[np.ndarray, "*batch 2"],
) -> at.Float[np.ndarray, "*batch 16"]:
    """Map G2 arm joints and grippers to AgiBot's projected 16D EEF layout."""
    if joint_positions.shape[-1] != 14:
        raise ValueError(f"AgiBot G2 FK expects 14 joint positions, got shape {joint_positions.shape}")
    if gripper_positions.shape != (*joint_positions.shape[:-1], 2):
        raise ValueError(
            "AgiBot G2 gripper positions must match the joint leading shape and end in two values, "
            f"got joints {joint_positions.shape}, grippers {gripper_positions.shape}"
        )
    left_position, left_quaternion = forward_kinematics(joint_positions[..., LEFT_ARM_JOINTS], "left")
    right_position, right_quaternion = forward_kinematics(joint_positions[..., RIGHT_ARM_JOINTS], "right")
    return np.concatenate(
        [left_position, right_position, left_quaternion, right_quaternion, gripper_positions], axis=-1
    ).astype(joint_positions.dtype)
