"""Forward and inverse kinematics for the I2RT YAM 6-DOF arm.

The MolmoAct2-BimanualYAM dataset records proprioception in *joint space*
(6 joint angles + 1 gripper per arm), but the unified bimanual action space is
*end-effector space* (position + quaternion per arm). This module computes the
flange (``link_6``) pose from the 6 joint angles using the published YAM URDF.
Forward projection moves that pose to the gripper's grasp point and axes in the bimanual rig frame.
The default calibration comes from the published YAM and ABC models. Other rigs can set their own arm
spacing or grasp points. ABC episodes can also use the mount inferred from their logged poses.
The deployment path reverses the alignment
and solves joint targets from policy-predicted EEF poses.

The kinematic chain is ``base_link →(joint1)→ link_1 → … →(joint6)→ link_6``; every
joint is revolute about its local +z axis. We parse the URDF's fixed joint origins
once and evaluate FK as a vectorized product of 4x4 homogeneous transforms, so a
whole ``(batch, horizon, 6)`` block of joint angles is mapped to poses in one call.

URDF ``rpy`` is fixed-axis (extrinsic) roll-pitch-yaw, i.e. ``R = Rz(yaw) @ Ry(pitch)
@ Rx(roll)``, which is exactly scipy's ``Rotation.from_euler("xyz", [r, p, y])``.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from optimist_core import bimanual_arms as _bimanual_arms
from optimist_core import serial_chain as _serial_chain
import optimist_core.array_typing as at

# The package ships the kinematic chain. Forward kinematics does not need the meshes.
DEFAULT_YAM_URDF = pathlib.Path(__file__).with_name("yam.urdf")

# Joints in chain order, base -> flange. The end-effector frame is `link_6`.
_CHAIN_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


class YamForwardKinematics(_serial_chain.SerialChain):
    """Vectorized FK for one YAM arm: 6 joint angles -> flange (`link_6`) pose in `base_link`'s frame (`fk`)."""

    def __init__(self, urdf_path: pathlib.Path | str = DEFAULT_YAM_URDF):
        super().__init__(urdf_path, "base_link", "link_6")
        if self.joint_names != _CHAIN_JOINTS:
            raise ValueError(f"{urdf_path}: expected the YAM chain {_CHAIN_JOINTS}, got {self.joint_names}.")


@dataclasses.dataclass(frozen=True)
class YamEefCalibration:
    """The parts of a physical bimanual YAM rig that vary between rigs.

    ``right_base_position`` locates the right arm's ``base_link`` in the left arm's, which is the unified
    world frame; both bases share one orientation. ``grasp_point_in_flange`` is the point between the
    gripper's fingers, in link_6 metres, that the pose positions track (the same gripper on both arms).
    """

    right_base_position: at.Float[np.ndarray, " 3"]
    grasp_point_in_flange: at.Float[np.ndarray, " 3"]


# The dataset's recorded end-effector frame is the gripper grasp point, 0.1347 m along the flange
# (link_6) +z axis — the `grasp_site` in the i2rt YAM MuJoCo model (assets/.../i2rt_yam/yam.xml).
# FK returns the flange, so the grasp offset is added in the flange frame; without it the reported
# EEF is ~13 cm short of the grasp point, and because the offset rotates with the wrist the error is
# non-rigid (it does NOT cancel under chunk-wise-delta). Verified to reproduce the recorded
# `ee_pose` to 0.0 mm on ABC-130k's ground-truth episodes.
_GRASP_SITE_OFFSET = np.array([0.0, 0.0, 0.1347])

# Grasp points by YAM gripper type, in link_6. The linear grippers (linear_4310, and the flexible_4310
# soft tips) close on the flange axis, at ABC's published grasp site. The crank_4310 fingers close
# 4.1 cm to the side of it: the point is the center of their closed contact pads in the finger geometry
# of ABC's published model (amazon-far/abc @ d0832d12, `abc_sim/models/yam_bimanual_empty.xml`).
YamGripperType = Literal["linear", "crank"]
YAM_GRASP_POINT_IN_FLANGE: dict[YamGripperType, at.Float[np.ndarray, " 3"]] = {
    "linear": _GRASP_SITE_OFFSET,
    "crank": np.array([0.0, -0.0408, 0.1380]),
}


# ABC's logged pose is the published MuJoCo `grasp_site`: 0.1347 m along flange +z and rolled
# -90 degrees about that axis. Across the clean subset, solving world_from_base from this pose and
# the recorded joints yields identity rotation, a zero left mount, and exactly two right mounts.
_ABC_LOGGED_GRASP_SITE_ROTATION = Rotation.from_euler("z", -0.5 * np.pi).as_matrix()
_ABC_RIGHT_BASE_Y_METERS = np.array([-0.61, -0.80])

# The YAM gripper axes expressed in link_6 are approach=+z, jaw=+x, up=+y; the columns of a unified orientation.
_YAM_GRIPPER_AXES_IN_FLANGE: at.Float[np.ndarray, "3 3"] = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

# The unified world frame is the left arm's base_link, and the unified gripper orientation's columns are
# the gripper's (approach, jaw, up) axes, `_YAM_GRIPPER_AXES_IN_FLANGE`: the fingers open along link_6 x,
# and up points toward the wrist camera, which ABC's model mounts at +0.095 m along link_6 y. The right
# base_link has the same orientation and sits at the mount of ABC's published bimanual model
# (amazon-far/abc @ d0832d12, `abc_sim/models/yam_bimanual_empty.xml`: both arms upright and parallel,
# 0.62 m apart along y).
_YAM_BIMANUAL_MODEL_RIGHT_BASE: at.Float[np.ndarray, " 3"] = np.array([0.0, -0.62, 0.0])
DEFAULT_EEF_CALIBRATION = YamEefCalibration(
    right_base_position=_YAM_BIMANUAL_MODEL_RIGHT_BASE,
    grasp_point_in_flange=YAM_GRASP_POINT_IN_FLANGE["linear"],
)

# MolmoAct2-BimanualYAM's arms are closer than ABC's simulation model puts them: the dataset authors' dimensioned
# drawing of the rig (allenai/molmoact2 issue #2) puts the two base plates 0.50 m apart, not the 0.62 m that
# `DEFAULT_EEF_CALIBRATION` takes from ABC's model.
MOLMO_YAM_EEF_CALIBRATION = dataclasses.replace(
    DEFAULT_EEF_CALIBRATION, right_base_position=np.array([0.0, -0.50, 0.0])
)


def _apply_grasp_offset(
    flange_position: at.Float[np.ndarray, "*b 3"],
    flange_quaternion_xyzw: at.Float[np.ndarray, "*b 4"],
    grasp_point_in_flange: at.Float[np.ndarray, " 3"],
) -> at.Float[np.ndarray, "*b 3"]:
    """Shift a flange position to the grasp point, given in the flange frame."""
    leading_shape = flange_position.shape[:-1]
    num_poses = int(np.prod(leading_shape))
    offset_world = Rotation.from_quat(flange_quaternion_xyzw.reshape(num_poses, 4)).apply(grasp_point_in_flange)
    return flange_position + offset_world.reshape(*leading_shape, 3)


def infer_abc_eef_calibration(
    joint_vector: at.Float[np.ndarray, " 14"],
    logged_ee_pose: at.Float[np.ndarray, " 32"],
    fk: YamForwardKinematics,
) -> YamEefCalibration:
    """Infer and validate one clean ABC episode's discrete physical rig mount.

    `joint_vector` contains left joints, left gripper, right joints, and right gripper. `logged_ee_pose`
    contains flattened row-major left and right 4x4 grasp-site transforms. The logged transforms
    validate the episode mount and select its 0.61 m or 0.80 m arm separation; every frame is still
    projected from joints through FK using the returned calibration constants.
    """
    joints = np.asarray(joint_vector, dtype=np.float64)
    poses = np.asarray(logged_ee_pose, dtype=np.float64)
    if joints.shape != (14,):
        raise ValueError(f"ABC calibration joints must have shape (14,), got {joints.shape}.")
    if poses.shape != (32,):
        raise ValueError(f"ABC logged ee_pose must have shape (32,), got {poses.shape}.")
    if not np.isfinite(joints).all():
        raise ValueError("ABC calibration joints must contain only finite values.")
    if not np.isfinite(poses).all():
        raise ValueError("ABC logged ee_pose must contain only finite values.")

    identity = np.eye(3)
    mount_rotations = []
    mount_translations = []
    for joint_slice, pose_slice in ((_LEFT_ARM_JOINTS, slice(0, 16)), (_RIGHT_ARM_JOINTS, slice(16, 32))):
        logged_transform = poses[pose_slice].reshape(4, 4)
        if not np.allclose(logged_transform[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6):
            raise ValueError(f"ABC logged ee_pose has an invalid homogeneous last row: {logged_transform[3]}.")
        logged_rotation = logged_transform[:3, :3]
        if not np.allclose(logged_rotation.T @ logged_rotation, identity, atol=1e-5) or not np.isclose(
            np.linalg.det(logged_rotation), 1.0, atol=1e-5
        ):
            raise ValueError("ABC logged ee_pose must contain proper rotation matrices.")
        flange_position, flange_quaternion = fk.fk(joints[joint_slice])
        flange_rotation = Rotation.from_quat(flange_quaternion).as_matrix()
        grasp_position = flange_position + flange_rotation @ _GRASP_SITE_OFFSET
        grasp_rotation = flange_rotation @ _ABC_LOGGED_GRASP_SITE_ROTATION
        mount_rotation = logged_transform[:3, :3] @ grasp_rotation.T
        mount_translation = logged_transform[:3, 3] - mount_rotation @ grasp_position
        mount_rotations.append(mount_rotation)
        mount_translations.append(mount_translation)

    rotation_errors_degrees = [
        np.degrees(Rotation.from_matrix(mount_rotation).magnitude()) for mount_rotation in mount_rotations
    ]
    if max(rotation_errors_degrees) > 0.01:
        raise ValueError(
            "ABC logged ee_pose is inconsistent with the published YAM grasp-site orientation: "
            f"base rotation errors are {rotation_errors_degrees} degrees."
        )

    left_translation, right_translation = mount_translations
    if np.linalg.norm(left_translation) > 1e-3:
        raise ValueError(
            "ABC logged ee_pose is inconsistent with the zero left-arm mount: "
            f"inferred translation is {left_translation.tolist()} m."
        )
    if np.linalg.norm(right_translation[[0, 2]]) > 1e-3:
        raise ValueError(
            "ABC logged ee_pose has a non-lateral right-arm mount: "
            f"inferred translation is {right_translation.tolist()} m."
        )
    right_base_y = float(_ABC_RIGHT_BASE_Y_METERS[np.argmin(np.abs(_ABC_RIGHT_BASE_Y_METERS - right_translation[1]))])
    if abs(right_translation[1] - right_base_y) > 1e-3:
        raise ValueError(
            "ABC right-arm mount is neither of the calibrated clean-subset rigs: "
            f"inferred y={right_translation[1]:.6f} m."
        )

    return dataclasses.replace(DEFAULT_EEF_CALIBRATION, right_base_position=np.array([0.0, right_base_y, 0.0]))


def _base_position(calibration: YamEefCalibration, side: Literal["left", "right"]) -> at.Float[np.ndarray, " 3"]:
    """Return one arm's base_link position in the unified world frame."""
    return np.zeros(3) if side == "left" else calibration.right_base_position


def _canonicalize(
    position: at.Float[np.ndarray, "*b 3"],
    quaternion_xyzw: at.Float[np.ndarray, "*b 4"],
    base_position: at.Float[np.ndarray, " 3"],
) -> tuple[at.Float[np.ndarray, "*b 3"], at.Float[np.ndarray, "*b 4"]]:
    """Move one arm's grasp pose from its base_link into the unified world frame and gripper axes."""
    leading_shape = position.shape[:-1]
    num_poses = int(np.prod(leading_shape))
    position_canonical = position.reshape(num_poses, 3) + base_position
    rotation_matrix = Rotation.from_quat(quaternion_xyzw.reshape(num_poses, 4)).as_matrix()
    quaternion_canonical = Rotation.from_matrix(rotation_matrix @ _YAM_GRIPPER_AXES_IN_FLANGE).as_quat()
    return position_canonical.reshape(*leading_shape, 3), quaternion_canonical.reshape(*leading_shape, 4)


# Layout of the raw 14D YAM joint vector (action and observation.state share it).
_LEFT_ARM_JOINTS = slice(0, 6)
_LEFT_GRIPPER = 6
_RIGHT_ARM_JOINTS = slice(7, 13)
_RIGHT_GRIPPER = 13

# Layout of the 16D bimanual EEF vector this module emits (matches
# YAM_EEF_*_SPEC in unified_state_action_spaces): per arm pos(3) + quat_xyzw(4) + gripper(1),
# left arm then right arm.
YAM_EEF_DIM = 16


def yam_pair(
    calibration: YamEefCalibration,
    fk: YamForwardKinematics,
    ik: YamInverseKinematics | None = None,
) -> _bimanual_arms.BimanualArms:
    """The YAM pair of a rig with `calibration`: left base at the origin, right base at `right_base_position`, both
    on the rig's axes, the grasp point at `grasp_point_in_flange` and the YAM gripper axes on each flange."""
    mounts = {
        side: _bimanual_arms.ArmMount(
            base_position=_base_position(calibration, side),
            grasp_point_in_tip=np.asarray(calibration.grasp_point_in_flange, dtype=np.float64),
            gripper_axes_in_tip=_YAM_GRIPPER_AXES_IN_FLANGE,
        )
        for side in _bimanual_arms.ARMS
    }
    return _bimanual_arms.BimanualArms(fk, mounts, ik if ik is not None else YamInverseKinematics(fk))


def joints_to_bimanual_eef(
    joint_vectors: at.Float[np.ndarray, "*b 14"],
    fk: YamForwardKinematics,
    calibration: YamEefCalibration,
) -> at.Float[np.ndarray, "*b 16"]:
    """Project raw YAM joint vectors to the bimanual EEF layout.

    Args:
        joint_vectors: Raw YAM joint-space action/state, ordered left arm, left gripper, right arm,
            right gripper.
        fk: a `YamForwardKinematics` instance (shared across both arms).
        calibration: Physical-rig alignment, e.g. `DEFAULT_EEF_CALIBRATION`.

    Returns:
        Left position, xyzw quaternion, and gripper followed by the corresponding right-arm values.
    """
    assert joint_vectors.shape[-1] == 14
    return yam_pair(calibration, fk).gripper_poses(joint_vectors)


# =============================================================================
# Canonical EEF -> joints (deployment direction)
# =============================================================================
# `joints_to_bimanual_eef` is the projection the datasets are built with. Commanding a policy that
# predicts in that EEF space needs the reverse mapping, because the arm accepts joint targets: undo the
# per-arm alignment and the grasp offset to recover a flange pose, then solve the 6-DOF arm for it.


def parse_joint_limits(urdf_path: pathlib.Path | str = DEFAULT_YAM_URDF) -> at.Float[np.ndarray, "6 2"]:
    """Return the `(lower, upper)` joint-angle limits in radians and chain order.

    The URDF lists joints in a different order than the chain, so they are looked up along the chain -- read
    positionally, joint 4's limits land on joint 1 and the home pose appears to violate them.
    """
    return YamForwardKinematics(urdf_path).joint_limits


class YamInverseKinematics(_serial_chain.InverseKinematics):
    """Damped-least-squares IK for one YAM arm: flange pose -> 6 joint angles (`serial_chain.InverseKinematics`,
    whose seed pull keeps the wrist, where joints 4 and 6 share an axis, near the seed)."""

    def __init__(self, fk: YamForwardKinematics, **solver_settings: float):
        super().__init__(fk, **solver_settings)


def bimanual_eef_to_joints(
    eef_vectors: at.Float[np.ndarray, "poses 16"],
    ik: YamInverseKinematics,
    seed_joints: at.Float[np.ndarray, " 14"],
    calibration: YamEefCalibration,
) -> tuple[at.Float[np.ndarray, "poses 14"], at.Bool[np.ndarray, "poses 2"]]:
    """Map canonical bimanual EEF targets, aligned with `calibration`, to joint commands.

    Solves sequentially along the pose axis, seeding each solve from the previous solution, which
    is what keeps a commanded trajectory on one continuous branch. A failed solve is retried from
    `seed_joints` and, if it still fails, is not allowed to seed the next pose: otherwise one
    unreachable target degrades every solve after it, turning a single bad pose into a bad tail.
    Returns the joints and a per-pose, per-arm convergence mask so a caller can refuse to command a
    pose the solver could not reach. `seed_joints` uses the raw bimanual joint layout; its gripper
    values do not seed IK.
    """
    assert eef_vectors.shape[-1] == YAM_EEF_DIM
    return yam_pair(calibration, ik.chain, ik).joint_targets(eef_vectors, seed_joints)
