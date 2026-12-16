import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from apps.dataset_exploration_webapp import robot_actions
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_core.yam_kinematics as yam_kinematics


def test_mapped_grasp_pose_applies_the_dataset_mapping_to_one_arm():
    position = np.array((0.1, 0.2, 0.3))
    rotation = Rotation.from_euler("xyz", (0.1, -0.4, 0.7))

    mapped_position, mapped_axes = robot_actions._mapped_grasp_pose(
        state_action_spaces.AGIBOT_STATE_TO_BIMANUAL_EEF_16D, "right", position, rotation.as_quat()
    )

    # AgiBot World's G2 poses are in `arm_base_link`, whose (x, y, z) are REP-103's (x, -z, y).
    frame = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))
    np.testing.assert_allclose(mapped_position, frame @ position, atol=1e-6)
    np.testing.assert_allclose(
        mapped_axes,
        frame @ rotation.as_matrix() @ robot_actions.agibot_g2_kinematics.GRIPPER_AXES_IN_CENTER_LINK,
        atol=1e-6,
    )


def test_robot_rig_rejects_inputs_for_another_robot_and_unknown_kinds():
    with pytest.raises(ValueError, match="waist_pitch_lift"):
        robot_actions.robot_rig("molmo_yam", "source", waist_pitch_lift=np.zeros(2))
    with pytest.raises(ValueError, match="yam_calibration"):
        robot_actions.robot_rig("fineart", "source", yam_calibration=yam_kinematics.DEFAULT_EEF_CALIBRATION)
    with pytest.raises(ValueError, match="unknown dataset kind"):
        robot_actions.robot_rig("no_such_dataset", "source")


def test_robot_rig_needs_the_episode_inputs_of_abc_and_agibot_beta():
    with pytest.raises(ValueError, match="calibration"):
        robot_actions.robot_rig("abc_130k", "source")
    with pytest.raises(ValueError, match="waist"):
        robot_actions.robot_rig("agibot_beta", "source")
    with pytest.raises(ValueError, match="pitch, lift"):
        robot_actions.robot_rig("agibot_beta", "source", waist_pitch_lift=np.zeros(3))


def test_yam_arm_spec_follows_the_calibration_grasp_point():
    crank = dataclasses.replace(
        yam_kinematics.DEFAULT_EEF_CALIBRATION, grasp_point_in_flange=yam_kinematics.YAM_GRASP_POINT_IN_FLANGE["crank"]
    )
    assert robot_actions._yam_arm_spec(yam_kinematics.DEFAULT_EEF_CALIBRATION) == "yam_linear"
    assert robot_actions._yam_arm_spec(crank) == "yam_crank"
    with pytest.raises(ValueError, match="grasp point"):
        robot_actions._yam_arm_spec(dataclasses.replace(crank, grasp_point_in_flange=np.zeros(3)))


_RIG_CASES = [
    ("robocoin", "Cobot_Magic_cut_banana", {}),
    ("agibot_world", "agibot/ImitationLearning/task", {}),
    ("agibot_world_2026", "agibot/PhysicalReasoning/task", {}),
    ("molmo_yam", "molmo_yam", {}),
    ("worldengine", "worldengine", {}),
    (
        "abc_130k",
        "abc_130k",
        {
            "yam_calibration": yam_kinematics.YamEefCalibration(
                right_base_position=np.array((0.0, -0.8, 0.0)),
                grasp_point_in_flange=yam_kinematics.YAM_GRASP_POINT_IN_FLANGE["crank"],
            )
        },
    ),
    ("agibot_beta", "AgiBotWorld-Beta-task", {"waist_pitch_lift": np.array((0.4, 0.2))}),
    ("robomind2", "robomind2/franka/RoboMIND2_Franka_task", {}),
    ("robomind2", "robomind2/agilex_mobile/RoboMIND2_AgileXMobile_task", {}),
    ("realsource", "realsource/RealSource_task", {}),
    ("fineart", "fineart/FineART", {}),
]


@pytest.mark.manual
@pytest.mark.parametrize(("dataset_kind", "source_name", "inputs"), _RIG_CASES)
def test_every_rig_reproduces_its_dataset_projection(dataset_kind, source_name, inputs):
    """Fetches every arm model (RealSource's needs a Hugging Face account that accepted its license). `robot_rig`
    itself checks each placement at a second pose; this checks it over random joints."""
    rig = robot_actions.robot_rig(dataset_kind, source_name, **inputs)
    assert set(rig.arms) == set(robot_actions.SIDES)
    projections = {
        side: robot_actions._describe_rig(dataset_kind, source_name, **inputs).arms[side][1]
        for side in robot_actions.SIDES
    }
    rng = np.random.default_rng(0)
    for side, placement in rig.arms.items():
        arm = robot_actions.arm_model(placement.arm_spec)
        base = placement.base_transform
        for joints in rng.uniform(
            np.maximum(arm.lower, -np.pi), np.minimum(arm.upper, np.pi), (10, arm.num_arm_joints)
        ):
            position, axes = arm.grasp_pose(joints)
            expected_position, expected_axes = projections[side](joints)
            # Menagerie's YAM differs from the vendored URDF `yam_kinematics` reads by up to ~10 um.
            np.testing.assert_allclose(base[:3, :3] @ position + base[:3, 3], expected_position, atol=1e-4)
            np.testing.assert_allclose(base[:3, :3] @ axes, expected_axes, atol=1e-4)


@pytest.mark.manual
def test_rig_placements_put_the_arms_where_the_loaders_do():
    """Fetches the arm models."""
    yam = robot_actions.robot_rig("molmo_yam", "molmo_yam")
    np.testing.assert_allclose(yam.arms["right"].base_transform[:3, 3], (0.0, -0.62, 0.0), atol=1e-5)
    np.testing.assert_allclose(yam.arms["left"].base_transform, np.eye(4), atol=1e-5)
    agilex = robot_actions.robot_rig("robocoin", "Cobot_Magic_cut_banana")
    np.testing.assert_allclose(agilex.arms["left"].base_transform[:3, 3], (0.23875, 0.3, 0.775), atol=1e-6)
    franka = robot_actions.robot_rig("robomind2", "robomind2/franka/RoboMIND2_Franka_task")
    assert franka.estimated_placement
    assert robot_actions.robot_rig("agibot_beta", "task", waist_pitch_lift=np.zeros(2)).schematic
