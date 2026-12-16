import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.agibot_g1_kinematics as g1

# Measured joints and AgiBot's recorded `end` poses (link7) from AgiBot World Beta task 327
# (`data/chunk-000/file-000.parquet`, frames 0, 4000 and 9000).
_RECORDED_FRAMES = (
    {
        "joints": [
            -1.6366529465,
            0.7841681242,
            0.6118842363,
            -0.7063934207,
            1.0493557453,
            1.4407767057,
            0.7258327603,
            1.7751187086,
            -0.9912995696,
            -1.538095355,
            0.635755837,
            -0.1952654868,
            -1.1426085234,
            -0.9816323519,
        ],
        "waist": [0.6980000138, 0.309999913],
        "positions": [[0.7549013495, 0.3294422328, 0.6825860739], [0.7731631994, -0.2031266391, 0.6267449856]],
        "quaternions": [
            [0.1390455663, 0.8271456957, -0.4589776099, 0.2929776013],
            [-0.7964250445, -0.1285144091, -0.2465852201, 0.5370166898],
        ],
    },
    {
        "joints": [
            -1.5096381903,
            0.7646661401,
            0.4476187825,
            -0.8661434054,
            1.1096358299,
            1.3683884144,
            0.6405412555,
            1.9429067373,
            -0.6890497804,
            -1.8105232716,
            1.1204003096,
            -0.1194877252,
            -1.117131114,
            -0.8770158291,
        ],
        "waist": [0.6980000138, 0.3100000024],
        "positions": [[0.7477280498, 0.3295634091, 0.6831709146], [0.688970089, -0.2352271378, 0.6700324416]],
        "quaternions": [
            [0.1167736277, 0.8226732612, -0.4551736712, 0.3199836016],
            [-0.8031259179, -0.1443914473, -0.1476236582, 0.5588802695],
        ],
    },
    {
        "joints": [
            -1.4413251877,
            0.7263209224,
            0.4447469711,
            -0.9625698924,
            1.0661438704,
            1.2763431072,
            0.6000038981,
            2.144213438,
            -0.6329508424,
            -1.8927675486,
            1.0985298157,
            -0.3481653035,
            -1.1789611578,
            -0.2994052768,
        ],
        "waist": [0.6980000138, 0.3100000024],
        "positions": [[0.7416633964, 0.3315653205, 0.6821588874], [0.696162343, -0.2815307975, 0.6931123734]],
        "quaternions": [
            [0.0942385793, 0.8215076923, -0.4519887567, 0.3345897794],
            [0.8784373999, -0.0086722896, 0.0294294078, -0.4768715203],
        ],
    },
)


@pytest.mark.parametrize("frame", _RECORDED_FRAMES)
@pytest.mark.parametrize(("arm_index", "arm"), [(0, "left"), (1, "right")])
def test_link7_reproduces_recorded_beta_end_poses(frame, arm_index, arm):
    link7 = g1.link7_poses(np.asarray(frame["joints"]), np.asarray(frame["waist"]), arm)

    np.testing.assert_allclose(link7[:3, 3] + g1.RECORDED_END_POSITION_OFFSET, frame["positions"][arm_index], atol=1e-5)
    recorded_rotation = Rotation.from_quat(frame["quaternions"][arm_index])
    rotation_error = (Rotation.from_matrix(link7[:3, :3]).inv() * recorded_rotation).magnitude()
    assert np.degrees(rotation_error) < 0.005


def test_gripper_axes_are_exact_right_handed_link7_axes():
    axes = g1.GRIPPER_AXES_IN_LINK7
    approach, jaw, up = axes.T

    assert set(np.abs(axes).ravel().tolist()) == {0.0, 1.0}
    np.testing.assert_array_equal(approach, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(np.cross(approach, jaw), up)


def test_120s_grasp_point_is_a_fingertip_contact_point_not_the_simulator_gripper_center():
    grasp_point = g1.GRASP_POINT_IN_LINK7["120s"]

    np.testing.assert_array_equal(grasp_point[:2], [0.0, 0.0])
    contact_study_bracket_lower_edge, contact_study_bracket_upper_edge = 0.179, 0.209
    assert contact_study_bracket_lower_edge <= grasp_point[2] <= contact_study_bracket_upper_edge


@pytest.mark.parametrize("gripper_model", ["omnipicker", "120s"])
def test_gripper_poses_sit_at_the_grasp_point_along_approach(gripper_model):
    rng = np.random.default_rng(0)
    joints = rng.uniform(-1.0, 1.0, size=(4, 14))
    waist = np.stack([rng.uniform(0.0, 1.0, 4), rng.uniform(0.0, 0.5, 4)], axis=-1)

    positions, quaternions = g1.gripper_poses(joints, waist, gripper_model)

    assert positions.shape == (4, 2, 3)
    assert quaternions.shape == (4, 2, 4)
    for arm_index, arm in enumerate(("left", "right")):
        link7 = g1.link7_poses(joints, waist, arm)
        approach = Rotation.from_quat(quaternions[:, arm_index]).as_matrix()[:, :, 0]
        offset = np.linalg.norm(g1.GRASP_POINT_IN_LINK7[gripper_model])
        np.testing.assert_allclose(positions[:, arm_index], link7[:, :3, 3] + offset * approach, atol=1e-12)


def test_gripper_poses_from_link7_match_joint_forward_kinematics():
    rng = np.random.default_rng(2)
    joints = rng.uniform(-1.0, 1.0, size=(5, 14))
    waist = np.stack([rng.uniform(0.0, 1.0, 5), rng.uniform(0.0, 0.5, 5)], axis=-1)
    positions, quaternions = g1.gripper_poses(joints, waist, "120s")

    for arm_index, arm in enumerate(("left", "right")):
        link7 = g1.link7_poses(joints, waist, arm)
        from_link7_positions, from_link7_quaternions = g1.gripper_poses_from_link7(
            link7[:, :3, 3], Rotation.from_matrix(link7[:, :3, :3]).as_quat(), "120s"
        )
        np.testing.assert_allclose(from_link7_positions, positions[:, arm_index], atol=1e-12)
        np.testing.assert_allclose(
            Rotation.from_quat(from_link7_quaternions).as_matrix(),
            Rotation.from_quat(quaternions[:, arm_index]).as_matrix(),
            atol=1e-12,
        )
