"""Exact forward kinematics for the AgiBot G1 dual-arm grippers (AgiBot World Beta).

AgiBot World Beta records seven arm joints per side plus the two torso joints (waist pitch and
lift). The constants below are the G1 chains published in AgibotTech/genie_sim's
``source/data_collection/config/robot_cfg/G1/G1_omnipicker_fixed_dual.urdf`` at commit
``24dc6bc4ae2accfa096ec02a4b8984c1ba8754bc``, from ``base_link`` through the torso to
``arm_{l,r}_link7``. AgiBot's recorded ``end`` poses are ``arm_{l,r}_link7`` in the frame of
genie_sim's ``urdf_solver/G1.urdf``, whose arm chain is identical but whose ``base_link`` differs by the
pure vertical translation ``RECORDED_END_POSITION_OFFSET``, so it never enters wrist-frame actions.

G1 carries either the Omnipicker (``G1_omnipicker_fixed_dual.urdf``, grasp center 0.14308 m along
link7 +z) or the 120s (``benchmark/.../G1_120s/G1_120s.urdf``, whose ``gripper_center_link`` sits 0.1 m along
link7 +z; the grasp point used here is 0.209 m, see ``GRASP_POINT_IN_LINK7``).
Both are parallel grippers whose fingers open along link7 ±x.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at

GripperModel = Literal["omnipicker", "120s"]
Arm = Literal["left", "right"]

_HALF_PI = np.pi / 2.0

# Fixed origins (xyz, rpy) of every joint from base_link to arm_{l,r}_link7. Chain joint 0 is the
# prismatic waist lift, chain joint 1 the revolute waist pitch, chain joints 2-3 fixed arm-base mounts,
# and chain joints 4-10 the seven revolute arm joints; every moving joint acts along or about its local +z.
_TORSO_ORIGIN_XYZ = ((0.0, 0.0, 0.6485), (0.131, 0.0, 0.0), (0.0, -0.305, 0.0))
_TORSO_ORIGIN_RPY = ((0.0, 0.0, 0.0), (-_HALF_PI, 0.0, 0.0), (_HALF_PI, 0.0, 0.0))
_ARM_ORIGIN_XYZ = {
    "left": (
        (0.0, 0.025, 0.0),
        (0.0, 0.0, 0.1859),
        (0.0, 0.0, 0.0),
        (0.0, -0.305, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, -0.1975, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, -0.1805, 0.0),
    ),
    "right": (
        (0.0, -0.025, 0.0),
        (0.0, 0.0, 0.188),
        (0.0, 0.0, 0.0),
        (0.0, -0.305, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, -0.1975, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, -0.1805, 0.0),
    ),
}
_ARM_ORIGIN_RPY = {
    "left": (
        (-_HALF_PI, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (-_HALF_PI, 0.0, _HALF_PI),
        (-_HALF_PI, _HALF_PI, np.pi),
        (-_HALF_PI, 0.0, np.pi),
        (-_HALF_PI, 0.0, -np.pi),
        (-_HALF_PI, 0.0, 0.0),
        (_HALF_PI, 0.0, 0.0),
    ),
    "right": (
        (-_HALF_PI, 0.0, np.pi),
        (0.0, 0.0, 0.0),
        (-_HALF_PI, 0.0, -_HALF_PI),
        (-_HALF_PI, -_HALF_PI, np.pi),
        (-_HALF_PI, 0.0, np.pi),
        (-_HALF_PI, 0.0, -np.pi),
        (-_HALF_PI, 0.0, 0.0),
        (_HALF_PI, 0.0, 0.0),
    ),
}

# AgiBot's recorded `end` positions (in genie_sim's `urdf_solver/G1.urdf` base_link) are `link7_poses`
# positions (in the data-collection model's base_link) plus this offset, in metres.
RECORDED_END_POSITION_OFFSET: at.Float[np.ndarray, " 3"] = np.array([0.0, 0.0, -0.3], dtype=np.float64)

# Grasp points in link7, identical on both arms. The Omnipicker's is the simulator's
# `gripper_{l,r}_center_link`. The 120s' simulator center sits at 0.100 m, but the real fingertip pads
# are further out: 0.209 m is the closed-pad centroid at the published mount, measured on the pad faces of
# AgiBot's GenieSim G1_120s visual meshes (0.189 m at maximum opening). The inter-arm audit's contact study
# brackets the pad contact point to [0.179, 0.209] m, so 0.209 m is the bracket's upper edge, with an
# uncertainty of about 0.02 m from the unmeasured flange-to-gripper mount offset.
GRASP_POINT_IN_LINK7: dict[GripperModel, at.Float[np.ndarray, " 3"]] = {
    "omnipicker": np.array([0.0, 0.0, 0.14308], dtype=np.float64),
    "120s": np.array([0.0, 0.0, 0.209], dtype=np.float64),
}

# Columns are the gripper's approach, jaw and up axes in link7, the same on both arms; up = approach x
# jaw. The fingers open along link7 x. The published model carries no hand camera to fix up's sign, which is
# taken as link7 -y. Both arms use the same flange axes even
# though the model mounts the right gripper rolled a half turn, which a symmetric two-finger gripper
# cannot distinguish.
GRIPPER_AXES_IN_LINK7: at.Float[np.ndarray, "3 3"] = np.array(
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64
)

LEFT_ARM_JOINTS = slice(0, 7)
RIGHT_ARM_JOINTS = slice(7, 14)
# Indices into Beta's `waist.position` vector.
_WAIST_PITCH_INDEX = 0
_WAIST_LIFT_INDEX = 1


def _origin_transforms(xyz, rpy) -> at.Float[np.ndarray, "n 4 4"]:
    xyz = np.asarray(xyz, dtype=np.float64)
    transforms = np.broadcast_to(np.eye(4), (xyz.shape[0], 4, 4)).copy()
    transforms[:, :3, :3] = Rotation.from_euler("xyz", np.asarray(rpy, dtype=np.float64)).as_matrix()
    transforms[:, :3, 3] = xyz
    return transforms


_TORSO_ORIGINS = _origin_transforms(_TORSO_ORIGIN_XYZ, _TORSO_ORIGIN_RPY)
_ARM_ORIGINS = {arm: _origin_transforms(_ARM_ORIGIN_XYZ[arm], _ARM_ORIGIN_RPY[arm]) for arm in ("left", "right")}


def _rotations_about_z(angles: at.Float[np.ndarray, " n"]) -> at.Float[np.ndarray, "n 4 4"]:
    transforms = np.broadcast_to(np.eye(4), (angles.shape[0], 4, 4)).copy()
    cosines, sines = np.cos(angles), np.sin(angles)
    transforms[:, 0, 0] = cosines
    transforms[:, 0, 1] = -sines
    transforms[:, 1, 0] = sines
    transforms[:, 1, 1] = cosines
    return transforms


def link7_poses(
    arm_joints: at.Float[np.ndarray, "*b 14"], waist_pitch_lift: at.Float[np.ndarray, "*b 2"], arm: Arm
) -> at.Float[np.ndarray, "*b 4 4"]:
    """Return `arm_{l,r}_link7` in `base_link` of the data-collection model.

    `arm_joints` holds the left then right seven arm joints (rad); `waist_pitch_lift` holds the
    waist pitch (rad) and lift (m), in Beta's `waist.position` order.
    """
    if arm_joints.shape[-1] != 14 or waist_pitch_lift.shape != (*arm_joints.shape[:-1], 2):
        raise ValueError(
            f"G1 FK expects [..., 14] arm joints and [..., 2] waist values, got {arm_joints.shape} and "
            f"{waist_pitch_lift.shape}"
        )
    leading_shape = arm_joints.shape[:-1]
    num_poses = int(np.prod(leading_shape))
    joints = np.asarray(arm_joints, dtype=np.float64).reshape(num_poses, 14)
    waist = np.asarray(waist_pitch_lift, dtype=np.float64).reshape(num_poses, 2)
    arm_slice = LEFT_ARM_JOINTS if arm == "left" else RIGHT_ARM_JOINTS
    arm_angles = joints[:, arm_slice]

    lift = np.broadcast_to(np.eye(4), (num_poses, 4, 4)).copy()
    lift[:, 2, 3] = waist[:, _WAIST_LIFT_INDEX]
    accumulated = _TORSO_ORIGINS[0] @ lift
    accumulated = accumulated @ _TORSO_ORIGINS[1] @ _rotations_about_z(waist[:, _WAIST_PITCH_INDEX])
    accumulated = accumulated @ _TORSO_ORIGINS[2]
    origins = _ARM_ORIGINS[arm]
    accumulated = accumulated @ origins[0]
    for joint_index in range(7):
        accumulated = accumulated @ origins[joint_index + 1] @ _rotations_about_z(arm_angles[:, joint_index])
    return accumulated.reshape(*leading_shape, 4, 4)


def gripper_poses_from_link7(
    link7_positions: at.Float[np.ndarray, "*b 3"],
    link7_quaternions_xyzw: at.Float[np.ndarray, "*b 4"],
    gripper_model: GripperModel,
) -> tuple[at.Float[np.ndarray, "*b 3"], at.Float[np.ndarray, "*b 4"]]:
    """Return the grasp point and gripper-axes orientation (xyzw) of one or more link7 poses.

    The orientation's rotation matrix columns are the gripper's approach, jaw and up axes. AgiBot's recorded
    `end` poses are link7 itself (`link7_poses` reproduces them to micrometres), so they can be passed directly.
    """
    leading_shape = link7_positions.shape[:-1]
    num_poses = int(np.prod(leading_shape)) if leading_shape else 1
    rotation = Rotation.from_quat(np.asarray(link7_quaternions_xyzw, dtype=np.float64).reshape(num_poses, 4))
    positions = np.asarray(link7_positions, dtype=np.float64).reshape(num_poses, 3) + rotation.apply(
        GRASP_POINT_IN_LINK7[gripper_model]
    )
    quaternions = (rotation * Rotation.from_matrix(GRIPPER_AXES_IN_LINK7)).as_quat()
    return positions.reshape(*leading_shape, 3), quaternions.reshape(*leading_shape, 4)


def gripper_poses(
    arm_joints: at.Float[np.ndarray, "*b 14"],
    waist_pitch_lift: at.Float[np.ndarray, "*b 2"],
    gripper_model: GripperModel,
) -> tuple[at.Float[np.ndarray, "*b 2 3"], at.Float[np.ndarray, "*b 2 4"]]:
    """Return each arm's grasp point (m) and gripper-axes orientation in the data-collection model's `base_link`.

    The orientation is an xyzw quaternion whose rotation matrix columns are the gripper's approach,
    jaw and up axes. Index 0 of the arm axis is the left arm.
    """
    positions, quaternions = [], []
    for arm in ("left", "right"):
        link7 = link7_poses(arm_joints, waist_pitch_lift, arm)
        rotation = link7[..., :3, :3]
        positions.append(link7[..., :3, 3] + rotation @ GRASP_POINT_IN_LINK7[gripper_model])
        gripper_rotation = rotation @ GRIPPER_AXES_IN_LINK7
        leading_shape = gripper_rotation.shape[:-2]
        num_poses = int(np.prod(leading_shape))
        quaternions.append(
            Rotation.from_matrix(gripper_rotation.reshape(num_poses, 3, 3)).as_quat().reshape(*leading_shape, 4)
        )
    return np.stack(positions, axis=-2), np.stack(quaternions, axis=-2)
