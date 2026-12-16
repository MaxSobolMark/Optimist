import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.agilex_aloha_kinematics as agilex

# Measured joints and RoboCOIN's `eef_sim_pose_state` (link6 position and extrinsic xyz Euler angles)
# from frame 500 of one episode of each robot type.
_RECORDED_FRAMES = (
    (
        "left",
        [-0.1459629834, 1.981058836, -1.5646615028, -0.5705492496, 0.8659440279, -0.1565244049],
        [0.6580432057, 0.2017230541, 1.0063419342],
        [2.9165301323, 0.5786746144, 1.807091713],
    ),
    (
        "right",
        [0.2555576563, 1.7514488697, -1.1477001905, -0.2294813395, 0.560757935, 0.0684692636],
        [0.5906499624, -0.2180142403, 0.9848455191],
        [2.6483347416, 0.1670249254, 1.8796882629],
    ),
    (
        "left",
        [-0.2367211133, 1.7102184296, -1.2423235178, -0.5870927572, 0.7841277719, 0.1364330053],
        [0.5787878036, 0.1825582087, 1.0252162218],
        [2.7309558392, 0.4901639819, 1.4304838181],
    ),
    (
        "right",
        [0.4927881062, 2.2544152737, -1.7975453138, -0.0178107787, 1.0135570765, 0.1157787815],
        [0.6501913071, -0.079024151, 0.9330652356],
        [2.9533667564, -0.0050384738, 1.9562753439],
    ),
)


@pytest.mark.parametrize(("arm", "joints", "position", "euler_xyz"), _RECORDED_FRAMES)
def test_link6_reproduces_recorded_robocoin_eef_sim_pose(arm, joints, position, euler_xyz):
    link6 = agilex.link6_poses(np.asarray(joints), arm)

    np.testing.assert_allclose(link6[:3, 3], position, atol=1e-5)
    rotation_error = (Rotation.from_matrix(link6[:3, :3]).inv() * Rotation.from_euler("xyz", euler_xyz)).magnitude()
    assert np.degrees(rotation_error) < 0.001


def test_gripper_axes_are_exact_right_handed_link6_axes():
    approach, jaw, up = agilex.GRIPPER_AXES_IN_LINK6.T

    assert set(np.abs(agilex.GRIPPER_AXES_IN_LINK6).ravel().tolist()) == {0.0, 1.0}
    np.testing.assert_array_equal(approach, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(jaw, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(np.cross(approach, jaw), up)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_gripper_pose_sits_at_the_grasp_point_along_approach(arm):
    joints = np.random.default_rng(1).uniform(-1.0, 1.0, size=(5, 6))

    position, quaternion = agilex.gripper_pose(joints, arm)

    link6 = agilex.link6_poses(joints, arm)
    gripper_rotation = Rotation.from_quat(quaternion).as_matrix()
    np.testing.assert_allclose(gripper_rotation, link6[:, :3, :3] @ agilex.GRIPPER_AXES_IN_LINK6, atol=1e-12)
    np.testing.assert_allclose(
        position, link6[:, :3, 3] + agilex.GRASP_POINT_IN_LINK6[2] * gripper_rotation[:, :, 0], atol=1e-12
    )
