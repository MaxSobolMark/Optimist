"""Tests for YAM forward kinematics and the flange->canonical EEF projection.

The FK is load-bearing: it maps the MolmoAct2-BimanualYAM dataset's joint-space
proprioception into the unified bimanual EEF space, so a silent error here would
corrupt every YAM state/action. The central check (`test_fk_matches_independent_chain`)
re-derives FK by a deliberately separate code path -- composing per-pose scipy
`Rotation` objects instead of the module's vectorized stack of 4x4 matrices -- so
any indexing/broadcast/reshape/order bug surfaces as a divergence. The remaining
tests pin the URDF conventions, output shapes, the 16D layout, and the grasp points
and gripper axes that the published YAM and ABC models define.
"""

import dataclasses
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.yam_kinematics as yam_kinematics


def _independent_fk(origins: list[np.ndarray], joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference FK for a single 6-vector: T = prod_i origin_i @ Rz(theta_i).

    Built from scipy `Rotation` objects one pose at a time -- the opposite of the
    module's vectorized matrix stacking -- so the two agreeing rules out vectorization,
    indexing, and chain-order bugs rather than just confirming internal consistency.
    """
    transform = np.eye(4)
    for joint_index in range(6):
        rotation_about_z = np.eye(4)
        rotation_about_z[:3, :3] = Rotation.from_euler("z", joint_angles[joint_index]).as_matrix()
        transform = transform @ origins[joint_index] @ rotation_about_z
    position = transform[:3, 3]
    quaternion_xyzw = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return position, quaternion_xyzw


def _parse_chain_origins() -> list[np.ndarray]:
    """Re-parse the URDF fixed origins independently of the module under test."""
    root = ET.parse(yam_kinematics.DEFAULT_YAM_URDF).getroot()
    joints_by_name = {joint.get("name"): joint for joint in root.findall("joint")}
    origins = []
    for name in yam_kinematics._CHAIN_JOINTS:
        origin = joints_by_name[name].find("origin")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        origins.append(transform)
    return origins


def test_urdf_rpy_is_extrinsic_xyz():
    # URDF rpy is fixed-axis (extrinsic) roll-pitch-yaw, i.e. R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    # The module relies on scipy's lowercase "xyz" (extrinsic) matching this exactly.
    rng = np.random.default_rng(0)
    for _ in range(3):
        roll, pitch, yaw = rng.uniform(-np.pi, np.pi, 3)
        scipy_extrinsic = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
        fixed_axis = (
            Rotation.from_euler("z", yaw).as_matrix()
            @ Rotation.from_euler("y", pitch).as_matrix()
            @ Rotation.from_euler("x", roll).as_matrix()
        )
        np.testing.assert_allclose(scipy_extrinsic, fixed_axis, atol=1e-12)


def test_kinematic_chain_is_base_to_link6():
    # The joints appear in reverse order in the URDF file; verify the parent/child links
    # actually form base_link -> link_1 -> ... -> link_6 in _CHAIN_JOINTS order.
    root = ET.parse(yam_kinematics.DEFAULT_YAM_URDF).getroot()
    joints_by_name = {joint.get("name"): joint for joint in root.findall("joint")}
    expected_parent = "base_link"
    for name in yam_kinematics._CHAIN_JOINTS:
        joint = joints_by_name[name]
        assert joint.find("parent").get("link") == expected_parent
        assert joint.find("axis").get("xyz") == "0 0 1"
        expected_parent = joint.find("child").get("link")
    assert expected_parent == "link_6"


def test_fk_matches_independent_chain():
    fk = yam_kinematics.YamForwardKinematics()
    origins = _parse_chain_origins()
    rng = np.random.default_rng(1)
    joint_angle_batch = rng.uniform(-np.pi, np.pi, (64, 6))
    positions, quaternions_xyzw = fk.fk(joint_angle_batch)
    for joint_angles, position, quaternion_xyzw in zip(joint_angle_batch, positions, quaternions_xyzw, strict=True):
        reference_position, reference_quaternion = _independent_fk(origins, joint_angles)
        np.testing.assert_allclose(position, reference_position, atol=1e-10)
        # Compare orientations as rotations to absorb the quaternion double-cover (q == -q).
        rotation_error = (
            Rotation.from_quat(quaternion_xyzw) * Rotation.from_quat(reference_quaternion).inv()
        ).magnitude()
        assert rotation_error < 1e-10


def test_fk_outputs_are_valid_poses():
    fk = yam_kinematics.YamForwardKinematics()
    rng = np.random.default_rng(2)
    joint_angles = rng.uniform(-np.pi, np.pi, (256, 6))
    position, quaternion_xyzw = fk.fk(joint_angles)
    np.testing.assert_allclose(np.linalg.norm(quaternion_xyzw, axis=-1), 1.0, atol=1e-12)
    # Flange can never be farther from the base than the summed link translations (~0.84 m).
    assert np.linalg.norm(position, axis=-1).max() < 0.84


@pytest.mark.parametrize("leading_shape", [(), (4,), (3, 5), (2, 7)])
def test_fk_preserves_leading_shape(leading_shape):
    fk = yam_kinematics.YamForwardKinematics()
    rng = np.random.default_rng(3)
    joint_angles = rng.uniform(-1.0, 1.0, (*leading_shape, 6))
    position, quaternion_xyzw = fk.fk(joint_angles)
    assert position.shape == (*leading_shape, 3)
    assert quaternion_xyzw.shape == (*leading_shape, 4)
    # A reshaped flat call must yield identical poses element-for-element.
    flat_position, flat_quaternion = fk.fk(joint_angles.reshape(-1, 6))
    np.testing.assert_allclose(position.reshape(-1, 3), flat_position)
    np.testing.assert_allclose(quaternion_xyzw.reshape(-1, 4), flat_quaternion)


def test_joints_to_bimanual_eef_layout():
    fk = yam_kinematics.YamForwardKinematics()
    calibration = yam_kinematics.DEFAULT_EEF_CALIBRATION
    rng = np.random.default_rng(4)
    joint_vectors = rng.uniform(-1.0, 1.0, (16, 14)).astype(np.float32)
    bimanual_eef = yam_kinematics.joints_to_bimanual_eef(joint_vectors, fk, calibration)

    assert bimanual_eef.shape == (16, yam_kinematics.YAM_EEF_DIM)
    assert bimanual_eef.dtype == np.float32
    # Grippers pass through untouched: left at out[7] <- in[6], right at out[15] <- in[13].
    np.testing.assert_allclose(bimanual_eef[:, 7], joint_vectors[:, 6])
    np.testing.assert_allclose(bimanual_eef[:, 15], joint_vectors[:, 13])


def test_joints_to_bimanual_eef_arms_are_independent():
    # The left output block must depend only on the left joints (indices 0:7) and vice versa.
    fk = yam_kinematics.YamForwardKinematics()
    calibration = yam_kinematics.DEFAULT_EEF_CALIBRATION
    rng = np.random.default_rng(5)
    joint_vectors = rng.uniform(-1.0, 1.0, (16, 14)).astype(np.float32)
    bimanual_eef = yam_kinematics.joints_to_bimanual_eef(joint_vectors, fk, calibration)

    perturbed = joint_vectors.copy()
    perturbed[:, 7:14] = rng.uniform(-1.0, 1.0, (16, 7))
    perturbed_eef = yam_kinematics.joints_to_bimanual_eef(perturbed, fk, calibration)

    np.testing.assert_allclose(bimanual_eef[:, 0:8], perturbed_eef[:, 0:8])
    assert not np.allclose(bimanual_eef[:, 8:16], perturbed_eef[:, 8:16])


_TEST_JOINTS = np.array([0.17, 1.11, 0.82, -0.63, 0.31, -0.22, 0.42, -0.08, 1.24, 0.91, -0.47, -0.28, 0.19, 0.73])


def _assert_grasp_points_with_flange_gripper_axes(
    eef: np.ndarray,
    joints: np.ndarray,
    right_base_y: float,
    fk: yam_kinematics.YamForwardKinematics,
    grasp_offset: float = 0.1347,
) -> None:
    """Check each arm's pose against the published models: the grasp point `grasp_offset` m along flange
    +z (0.1347 for the linear gripper), shifted by the arm's mount, and orientation columns
    (approach, jaw, up) = flange (+z, +x, +y)."""
    for joint_slice, position_slice, quaternion_slice, mount in (
        (slice(0, 6), slice(0, 3), slice(3, 7), np.zeros(3)),
        (slice(7, 13), slice(8, 11), slice(11, 15), np.array([0.0, right_base_y, 0.0])),
    ):
        flange_position, flange_quaternion = fk.fk(joints[joint_slice])
        flange_rotation = Rotation.from_quat(flange_quaternion).as_matrix()
        approach, jaw, up = Rotation.from_quat(eef[quaternion_slice]).as_matrix().T
        np.testing.assert_allclose(approach, flange_rotation[:, 2], atol=1e-6)
        np.testing.assert_allclose(jaw, flange_rotation[:, 0], atol=1e-6)
        np.testing.assert_allclose(up, flange_rotation[:, 1], atol=1e-6)
        np.testing.assert_allclose(
            eef[position_slice], flange_position + grasp_offset * flange_rotation[:, 2] + mount, atol=1e-6
        )


def test_default_poses_are_grasp_points_with_flange_gripper_axes():
    fk = yam_kinematics.YamForwardKinematics()
    eef = yam_kinematics.joints_to_bimanual_eef(_TEST_JOINTS, fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)

    # ABC's published bimanual model mounts the right arm 0.62 m to the left arm's right.
    _assert_grasp_points_with_flange_gripper_axes(eef, _TEST_JOINTS, -0.62, fk)


@pytest.mark.parametrize(
    ("calibration", "right_base_y", "grasp_offset"),
    [
        (yam_kinematics.MOLMO_YAM_EEF_CALIBRATION, -0.50, 0.1347),
        (
            yam_kinematics.YamEefCalibration(
                right_base_position=np.array([0.0, -0.54, 0.0]),
                grasp_point_in_flange=np.array([0.0, 0.0, 0.14]),
            ),
            -0.54,
            0.14,
        ),
    ],
    ids=["molmo", "custom"],
)
def test_rig_calibrations_place_grasp_points_at_their_arm_spacing_and_grasp_offset(
    calibration, right_base_y, grasp_offset
):
    fk = yam_kinematics.YamForwardKinematics()
    default_eef = yam_kinematics.joints_to_bimanual_eef(_TEST_JOINTS, fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)
    rig_eef = yam_kinematics.joints_to_bimanual_eef(_TEST_JOINTS, fk, calibration)

    _assert_grasp_points_with_flange_gripper_axes(rig_eef, _TEST_JOINTS, right_base_y, fk, grasp_offset)
    # Orientations and grippers do not depend on the rig.
    orientations_and_grippers = np.r_[3:8, 11:16]
    np.testing.assert_allclose(rig_eef[orientations_and_grippers], default_eef[orientations_and_grippers], atol=1e-6)


def test_stock_rig_calibrations_use_the_shared_linear_grasp_point():
    # Per-episode gripper types replace a rig's grasp point with a stock gripper's, which is only sound for a rig
    # that already grasps at one of them.
    for stock_calibration in (yam_kinematics.DEFAULT_EEF_CALIBRATION, yam_kinematics.MOLMO_YAM_EEF_CALIBRATION):
        np.testing.assert_array_equal(
            stock_calibration.grasp_point_in_flange, yam_kinematics.YAM_GRASP_POINT_IN_FLANGE["linear"]
        )


_PINNED_FLANGE_JOINTS = np.array([0.17, 1.11, 0.82, -0.63, 0.31, -0.22])


def test_flange_pose_of_a_fixed_configuration_is_pinned():
    # Forward kinematics reads only the URDF's fixed joint origins, so editing a joint limit must not move the flange.
    position, quaternion_xyzw = yam_kinematics.YamForwardKinematics().fk(_PINNED_FLANGE_JOINTS)

    np.testing.assert_allclose(position, np.array([0.2183855165, 0.0265644265, 0.2422832909]), atol=1e-8)
    reference = Rotation.from_quat(np.array([0.5621487616, 0.7502162868, 0.111702523, 0.3296768708]))
    assert (Rotation.from_quat(quaternion_xyzw) * reference.inv()).magnitude() < 1e-8


def test_joint_limits_follow_the_chain_order_with_i2rts_joint_4_lower_limit():
    # i2rt's YAM and YAM Pro allow joint 4 down to -1.69297; the exported URDF's -1.5708 would clip IK short of it.
    expected_limits = np.array(
        [[-2.61799, 3.13], [0.0, 3.65], [0.0, 3.13], [-1.69297, 1.5708], [-1.5708, 1.5708], [-2.0944, 2.0944]]
    )

    np.testing.assert_allclose(yam_kinematics.parse_joint_limits(), expected_limits, atol=1e-9)


def test_joint_limits_do_not_enter_forward_kinematics(tmp_path):
    original_urdf_text = yam_kinematics.DEFAULT_YAM_URDF.read_text()
    assert 'lower="-1.69297"' in original_urdf_text
    old_limit_urdf = tmp_path / "yam_old_joint_4_limit.urdf"
    old_limit_urdf.write_text(original_urdf_text.replace('lower="-1.69297"', 'lower="-1.5708"'))
    assert yam_kinematics.parse_joint_limits(old_limit_urdf)[3, 0] == pytest.approx(-1.5708)

    rng = np.random.default_rng(6)
    joint_angles = rng.uniform(-1.5, 1.5, (32, 6))
    position, quaternion_xyzw = yam_kinematics.YamForwardKinematics().fk(joint_angles)
    old_limit_position, old_limit_quaternion_xyzw = yam_kinematics.YamForwardKinematics(old_limit_urdf).fk(joint_angles)

    np.testing.assert_array_equal(position, old_limit_position)
    np.testing.assert_array_equal(quaternion_xyzw, old_limit_quaternion_xyzw)


def test_right_gripper_faces_forward_left_down_with_its_camera_up_at_an_abc_start_pose():
    # ABC episode 35214 starts with the right gripper facing forward-left-down and its wrist camera on
    # top. A swapped or sign-flipped gripper axis, or a mis-rotated world frame, breaks one of these.
    joints = np.array(
        [
            0.013924,
            1.210994,
            1.072518,
            -0.780308,
            0.355726,
            0.280575,
            0.992075,
            0.060464,
            1.185817,
            0.847829,
            -0.450332,
            -0.302701,
            -0.321012,
            0.999704,
        ]
    )
    fk = yam_kinematics.YamForwardKinematics()
    eef = yam_kinematics.joints_to_bimanual_eef(joints, fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)
    approach, _, up = Rotation.from_quat(eef[11:15]).as_matrix().T

    assert approach[0] > 0.5  # forward
    assert approach[1] > 0.25  # left
    assert approach[2] < -0.5  # down
    assert up[2] > 0.5


def _abc_logged_ee_pose(joints: np.ndarray, right_base_y: float) -> np.ndarray:
    """Construct the logged MuJoCo grasp-site transforms for one known ABC rig."""
    fk = yam_kinematics.YamForwardKinematics()
    transforms = []
    for joint_slice, mount_translation in (
        (slice(0, 6), np.zeros(3)),
        (slice(7, 13), np.array([0.0, right_base_y, 0.0])),
    ):
        flange_position, flange_quaternion = fk.fk(joints[joint_slice])
        flange_rotation = Rotation.from_quat(flange_quaternion).as_matrix()
        transform = np.eye(4)
        transform[:3, :3] = flange_rotation @ yam_kinematics._ABC_LOGGED_GRASP_SITE_ROTATION
        transform[:3, 3] = flange_position + flange_rotation @ yam_kinematics._GRASP_SITE_OFFSET + mount_translation
        transforms.append(transform.reshape(16))
    return np.concatenate(transforms)


@pytest.mark.parametrize("right_base_y", [-0.61, -0.80])
def test_abc_calibration_oracle_recovers_exact_mount_and_gripper_axes(right_base_y):
    fk = yam_kinematics.YamForwardKinematics()
    calibration = yam_kinematics.infer_abc_eef_calibration(
        _TEST_JOINTS, _abc_logged_ee_pose(_TEST_JOINTS, right_base_y), fk
    )

    np.testing.assert_array_equal(calibration.right_base_position, np.array([0.0, right_base_y, 0.0]))
    # The logged pose selects only the right arm's mount; the gripper is the default one.
    np.testing.assert_array_equal(
        calibration.grasp_point_in_flange, yam_kinematics.DEFAULT_EEF_CALIBRATION.grasp_point_in_flange
    )

    eef = yam_kinematics.joints_to_bimanual_eef(_TEST_JOINTS, fk, calibration)
    _assert_grasp_points_with_flange_gripper_axes(eef, _TEST_JOINTS, right_base_y, fk)


def test_abc_calibration_oracle_rejects_unknown_mount():
    fk = yam_kinematics.YamForwardKinematics()
    joints = np.zeros(14)
    with pytest.raises(ValueError, match="neither of the calibrated clean-subset rigs"):
        yam_kinematics.infer_abc_eef_calibration(joints, _abc_logged_ee_pose(joints, -0.70), fk)


@pytest.mark.parametrize("invalid_input", ["joints", "logged_pose"])
def test_abc_calibration_oracle_rejects_non_finite_inputs(invalid_input):
    fk = yam_kinematics.YamForwardKinematics()
    joints = np.zeros(14)
    logged_pose = _abc_logged_ee_pose(joints, -0.61)
    if invalid_input == "joints":
        joints[0] = np.nan
    else:
        logged_pose[0] = np.inf

    with pytest.raises(ValueError, match="finite values"):
        yam_kinematics.infer_abc_eef_calibration(joints, logged_pose, fk)


def test_abc_calibration_oracle_rejects_improper_rotations():
    fk = yam_kinematics.YamForwardKinematics()
    joints = np.zeros(14)
    logged_pose = _abc_logged_ee_pose(joints, -0.61)
    logged_pose.reshape(2, 4, 4)[0, :3, 0] *= -1.0

    with pytest.raises(ValueError, match="proper rotation matrices"):
        yam_kinematics.infer_abc_eef_calibration(joints, logged_pose, fk)


class TestInverseKinematics:
    """The deployment direction: a policy predicts EEF poses, the arm takes joint targets."""

    @staticmethod
    def _fk_ik():
        fk = yam_kinematics.YamForwardKinematics()
        return fk, yam_kinematics.YamInverseKinematics(fk)

    @staticmethod
    def _eef_error(reference: np.ndarray, recovered: np.ndarray) -> float:
        """Largest positional discrepancy over both arms, in metres.

        Compared in EEF space rather than joint space on purpose: a 6-DOF arm can reach one pose from
        several configurations, so a different-but-equivalent solution is a correct answer.
        """
        return max(
            float(np.abs(recovered[..., 0:3] - reference[..., 0:3]).max()),
            float(np.abs(recovered[..., 8:11] - reference[..., 8:11]).max()),
        )

    def test_home_pose_round_trips_exactly(self):
        """Seeding IK at the home pose recovers that pose exactly."""
        fk, ik = self._fk_ik()
        home = np.array([0.0, 1.134464, 1.396263, -1.570796, 0.0, 0.0, 0.0] * 2)
        eef = yam_kinematics.joints_to_bimanual_eef(home[None], fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)
        recovered, converged = yam_kinematics.bimanual_eef_to_joints(
            eef, ik, home, yam_kinematics.DEFAULT_EEF_CALIBRATION
        )
        assert converged.all()
        assert (
            self._eef_error(
                eef, yam_kinematics.joints_to_bimanual_eef(recovered, fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)
            )
            < 1e-5
        )

    def test_random_configurations_round_trip(self):
        fk, ik = self._fk_ik()
        limits = yam_kinematics.parse_joint_limits()
        lower, upper = limits[:, 0], limits[:, 1]
        margin = 0.15 * (upper - lower)
        generator = np.random.default_rng(0)
        left = generator.uniform(lower + margin, upper - margin, size=(12, 6))
        right = generator.uniform(lower + margin, upper - margin, size=(12, 6))
        gripper = generator.uniform(0.0, 0.85, size=(12, 1))
        joints = np.concatenate([left, gripper, right, gripper], axis=1)

        eef = yam_kinematics.joints_to_bimanual_eef(joints, fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)
        seed = np.array([0.0, 1.134464, 1.396263, -1.570796, 0.0, 0.0, 0.0] * 2)
        recovered, converged = yam_kinematics.bimanual_eef_to_joints(
            eef, ik, seed, yam_kinematics.DEFAULT_EEF_CALIBRATION
        )
        assert converged.all()
        assert (
            self._eef_error(
                eef, yam_kinematics.joints_to_bimanual_eef(recovered, fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)
            )
            < 1e-3
        )

    def test_unreachable_pose_does_not_degrade_later_solves(self):
        """One bad target must not poison the seed chain and take the rest of the trajectory with it."""
        fk, ik = self._fk_ik()
        home = np.array([0.0, 1.134464, 1.396263, -1.570796, 0.0, 0.0, 0.0] * 2)
        reachable = yam_kinematics.joints_to_bimanual_eef(home[None], fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)[0]
        unreachable = reachable.copy()
        # Two metres out is far outside the arm's envelope, so this pose has no solution at all.
        unreachable[0:3] += 2.0
        sequence = np.stack([reachable, unreachable, reachable])

        recovered, converged = yam_kinematics.bimanual_eef_to_joints(
            sequence, ik, home, yam_kinematics.DEFAULT_EEF_CALIBRATION
        )
        assert not converged[1].all(), "the unreachable pose should be reported as unconverged"
        assert converged[0].all(), "the solve before the unreachable pose must converge"
        assert converged[2].all(), "the solve after the unreachable pose must converge"
        recovered_eef = yam_kinematics.joints_to_bimanual_eef(recovered, fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)
        assert self._eef_error(reachable[None], recovered_eef[2][None]) < 1e-3

    def test_gripper_passes_through_untouched(self):
        fk, ik = self._fk_ik()
        joints = np.array(
            [0.0, 1.134464, 1.396263, -1.570796, 0.0, 0.0, 0.31, 0.0, 1.134464, 1.396263, -1.570796, 0.0, 0.0, 0.72]
        )
        eef = yam_kinematics.joints_to_bimanual_eef(joints[None], fk, yam_kinematics.DEFAULT_EEF_CALIBRATION)
        recovered, _ = yam_kinematics.bimanual_eef_to_joints(eef, ik, joints, yam_kinematics.DEFAULT_EEF_CALIBRATION)
        assert recovered[0, 6] == pytest.approx(0.31)
        assert recovered[0, 13] == pytest.approx(0.72)

    def test_failed_solves_restart_from_the_corresponding_arm_seed(self):
        class RecordingInverseKinematics:
            def __init__(self):
                self.chain = yam_kinematics.YamForwardKinematics()
                self.joint_limits = np.tile(np.array([[-np.pi, np.pi]]), (6, 1))
                self.seed_calls = []

            def solve(self, target_position, target_quaternion_xyzw, seed_joints):
                del target_position, target_quaternion_xyzw
                self.seed_calls.append(np.asarray(seed_joints).copy())
                return np.asarray(seed_joints).copy(), len(self.seed_calls) % 2 == 0

        eef = np.zeros((1, yam_kinematics.YAM_EEF_DIM))
        eef[0, 6] = 1.0
        eef[0, 14] = 1.0
        seed_joints = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, 0.0])
        inverse_kinematics = RecordingInverseKinematics()

        _, converged = yam_kinematics.bimanual_eef_to_joints(
            eef, inverse_kinematics, seed_joints, yam_kinematics.DEFAULT_EEF_CALIBRATION
        )

        assert converged.all()
        assert len(inverse_kinematics.seed_calls) == 4
        np.testing.assert_array_equal(inverse_kinematics.seed_calls[1], seed_joints[:6])
        np.testing.assert_array_equal(inverse_kinematics.seed_calls[3], seed_joints[7:13])

    def test_round_trip_recovers_the_full_pose(self):
        fk, ik = self._fk_ik()
        calibration = yam_kinematics.DEFAULT_EEF_CALIBRATION
        eef = yam_kinematics.joints_to_bimanual_eef(_TEST_JOINTS[None], fk, calibration)

        recovered, converged = yam_kinematics.bimanual_eef_to_joints(eef, ik, _TEST_JOINTS, calibration)

        assert converged.all()
        recovered_eef = yam_kinematics.joints_to_bimanual_eef(recovered, fk, calibration)
        np.testing.assert_allclose(recovered_eef, eef, atol=1e-5)


def test_crank_calibration_tracks_the_off_axis_grasp_point():
    fk = yam_kinematics.YamForwardKinematics()
    crank = dataclasses.replace(
        yam_kinematics.DEFAULT_EEF_CALIBRATION,
        grasp_point_in_flange=yam_kinematics.YAM_GRASP_POINT_IN_FLANGE["crank"],
    )

    eef = yam_kinematics.joints_to_bimanual_eef(_TEST_JOINTS, fk, crank)

    flange_position, flange_quaternion = fk.fk(_TEST_JOINTS[0:6])
    expected = flange_position + Rotation.from_quat(flange_quaternion).apply([0.0, -0.0408, 0.1380])
    np.testing.assert_allclose(eef[0:3], expected, atol=1e-6)
    ik = yam_kinematics.YamInverseKinematics(fk)
    recovered, converged = yam_kinematics.bimanual_eef_to_joints(eef[None], ik, _TEST_JOINTS, crank)
    assert converged.all()
    np.testing.assert_allclose(yam_kinematics.joints_to_bimanual_eef(recovered, fk, crank), eef[None], atol=1e-5)
