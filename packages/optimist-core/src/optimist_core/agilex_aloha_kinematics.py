"""Exact forward kinematics for the AgileX dual-arm grippers (RoboCOIN Split_aloha and Cobot_Magic).

RoboCOIN records six arm joints per side for these AgileX PiPER-arm robots. The constants below are
the chains published in agilexrobotics/mobile_aloha_sim's
``aloha_new_description/urdf/aloha_new_v00.urdf`` at commit ``f799ae01``, from ``footprint`` to
``f{l,r}_link6``; RoboCOIN's converter computes its ``eef_sim_pose`` columns from the same file, so
link6 here reproduces them. The arms differ only in their mount (``f{l,r}_base_joint``).

The gripper's fingers are prismatic ``f{l,r}_joint7`` (``*_link7``, opening toward link6 -x) and
``f{l,r}_joint8`` (``*_link8``, opening toward link6 +x), sliding 0.04 m each from touching at q = 0.
The model defines no grasp frame, so the grasp point is where the fingers are mounted: the origin of both finger
joints, on the link6 axis (see ``GRASP_POINT_IN_LINK6``).

Positions are metres in ``footprint`` (+x forward, +y left, +z up).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at

Arm = Literal["left", "right"]

# The URDF's rounded quarter turn.
_URDF_HALF_PI = 1.5708

# Fixed origins (xyz, rpy) of the mount and the six revolute joints (each about its local +z).
_MOUNT_XYZ = {"left": (0.23875, 0.3, 0.775), "right": (0.23875, -0.3, 0.775)}
# How far apart (m, along y) the model mounts the two arm bases.
MOUNT_LATERAL_SPACING_M: float = _MOUNT_XYZ["left"][1] - _MOUNT_XYZ["right"][1]
_ARM_ORIGIN_XYZ = (
    (0.0, 0.0, 0.123),
    (0.0, 0.0, 0.0),
    (0.28358, 0.028726, 0.0),
    (-0.24221, 0.068514, 0.0),
    (0.0, 0.0, 0.0),
    (0.0, 0.091, 0.0014165),
)
_ARM_ORIGIN_RPY = (
    (0.0, 0.0, -_URDF_HALF_PI),
    (_URDF_HALF_PI, -0.034907, -_URDF_HALF_PI),
    (0.0, 0.0, 0.06604341),
    (-_URDF_HALF_PI, 0.0, 1.3826),
    (_URDF_HALF_PI, 0.0, 0.0),
    (-_URDF_HALF_PI, -_URDF_HALF_PI, 0.0),
)

# AgileX's own Aloha description (agilexrobotics/mobile_aloha_sim v2.0.0,
# `aloha_new_description/urdf/aloha_tracer2.urdf`, which has the arm chain above) mounts both fingers at
# `f{l,r}_joint7` and `f{l,r}_joint8`, origin xyz="0 0 0.13503" on link6. The model defines no grasp frame, so that
# mount point stands in for it.
GRASP_POINT_IN_LINK6: at.Float[np.ndarray, " 3"] = np.array([0.0, 0.0, 0.13503], dtype=np.float64)

# The PiPER arm's range (rad) for each of `f{l,r}_joint1` to `f{l,r}_joint6`, from the same URDF.
ARM_JOINT_LOWER_LIMITS: at.Float[np.ndarray, " 6"] = np.array([-2.618, 0.0, -2.697, -1.832, -1.22, -3.14])
ARM_JOINT_UPPER_LIMITS: at.Float[np.ndarray, " 6"] = np.array([2.618, 3.14, 0.0, 1.832, 1.22, 3.14])

# Columns are the gripper's approach, jaw and up axes in link6, the same on both arms; up = approach x
# jaw. The fingers open along link6 x. The published model carries no wrist camera, so jaw is taken as
# the opening direction of `*_link8` (link6 +x).
GRIPPER_AXES_IN_LINK6: at.Float[np.ndarray, "3 3"] = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64
)

LEFT_ARM_JOINTS = slice(0, 6)
RIGHT_ARM_JOINTS = slice(6, 12)


def _origin_transforms(xyz, rpy) -> at.Float[np.ndarray, "n 4 4"]:
    xyz = np.asarray(xyz, dtype=np.float64)
    transforms = np.broadcast_to(np.eye(4), (xyz.shape[0], 4, 4)).copy()
    transforms[:, :3, :3] = Rotation.from_euler("xyz", np.asarray(rpy, dtype=np.float64)).as_matrix()
    transforms[:, :3, 3] = xyz
    return transforms


_ARM_ORIGINS = _origin_transforms(_ARM_ORIGIN_XYZ, _ARM_ORIGIN_RPY)


def link6_poses(arm_joints: at.Float[np.ndarray, "*b 6"], arm: Arm) -> at.Float[np.ndarray, "*b 4 4"]:
    """Return `f{l,r}_link6` in `footprint` for one arm's six joint angles (rad)."""
    if arm_joints.shape[-1] != 6:
        raise ValueError(f"AgileX FK expects six arm joints, got shape {arm_joints.shape}")
    leading_shape = arm_joints.shape[:-1]
    num_poses = int(np.prod(leading_shape))
    angles = np.asarray(arm_joints, dtype=np.float64).reshape(num_poses, 6)
    cosines, sines = np.cos(angles), np.sin(angles)
    joint_rotations = np.broadcast_to(np.eye(4), (num_poses, 6, 4, 4)).copy()
    joint_rotations[..., 0, 0] = cosines
    joint_rotations[..., 0, 1] = -sines
    joint_rotations[..., 1, 0] = sines
    joint_rotations[..., 1, 1] = cosines
    accumulated = np.broadcast_to(np.eye(4), (num_poses, 4, 4)).copy()
    accumulated[:, :3, 3] = _MOUNT_XYZ[arm]
    for joint_index in range(6):
        accumulated = accumulated @ _ARM_ORIGINS[joint_index] @ joint_rotations[:, joint_index]
    return accumulated.reshape(*leading_shape, 4, 4)


def gripper_pose(
    arm_joints: at.Float[np.ndarray, "*b 6"], arm: Arm
) -> tuple[at.Float[np.ndarray, "*b 3"], at.Float[np.ndarray, "*b 4"]]:
    """Return one arm's grasp point and gripper-axes orientation (xyzw) in `footprint`.

    The orientation's rotation matrix columns are the gripper's approach, jaw and up axes.
    """
    link6 = link6_poses(arm_joints, arm)
    rotation = link6[..., :3, :3]
    position = link6[..., :3, 3] + rotation @ GRASP_POINT_IN_LINK6
    gripper_rotation = rotation @ GRIPPER_AXES_IN_LINK6
    leading_shape = gripper_rotation.shape[:-2]
    num_poses = int(np.prod(leading_shape))
    quaternion = Rotation.from_matrix(gripper_rotation.reshape(num_poses, 3, 3)).as_quat()
    return position, quaternion.reshape(*leading_shape, 4)
