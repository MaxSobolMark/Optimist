import dataclasses
import threading

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from apps.planner_harness import config as _config
from apps.planner_harness.rig_client import fake_policy
from apps.planner_harness.rig_client import policy as _policy
from apps.planner_harness.rig_client import robot as _robot
from apps.planner_harness.rig_client import state_bridge
from optimist.policies import yam_policy
from optimist.policies import yam_policy_testing as _yam_policy_testing
from optimist_core import unified_state_action_spaces as _spaces
from optimist_core import yam_inputs
from optimist_core import yam_kinematics as _kinematics


def yam_arms(right_base_position=(0.0, -0.762, 0.0), grasp_point_in_tip=(0.0, 0.0, 0.215)) -> _config.RigArms:
    """A YAM pair's rig-file arms, with the right base and grasp point given."""
    return _config.RigArms.from_json({
        "name": "yam", "urdf": "third_party/i2rt_yam/yam.urdf", "base_link": "base_link", "tip_link": "link_6",
        "grasp_point_in_tip": list(grasp_point_in_tip), "approach_in_tip": [0, 0, 1], "jaw_in_tip": [1, 0, 0],
        "left_base": {"position": [0, 0, 0]}, "right_base": {"position": list(right_base_position)},
    })  # fmt: skip


# A rig geometry unlike any YAM preset (bases 0.762 m apart, a 0.215 m tool center, as on an xArm pair).
RIG = yam_arms()


def test_an_eef_request_carries_the_robots_own_poses_unchanged():
    bridge = state_bridge.make_bridge("bimanual_eef", fake_policy.metadata())
    home = _robot.FakeRobot().observe().state.astype(np.float32)
    rows = bridge.request_state(home[None])
    # The server applies the unified mapping itself: nothing is reordered, moved or replaced by a YAM's geometry here.
    np.testing.assert_array_equal(rows, home[None])
    np.testing.assert_array_equal(
        bridge.unified_state(home), _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(home[None])[0]
    )


def test_a_held_chunk_comes_back_as_the_robots_own_targets():
    bridge = state_bridge.make_bridge("bimanual_eef", fake_policy.metadata())
    home = _robot.FakeRobot().observe().state
    request = {"observation/state": bridge.request_state(home[None])[0]}
    held = fake_policy.FakePolicy()._hold(fake_policy.FakePolicy()._unified_state(request))
    chunk = bridge.decode(held, home)
    assert chunk.problem is None
    targets = chunk.targets
    assert targets.shape == (fake_policy.ACTION_HORIZON, _robot.EEF_DIM)
    np.testing.assert_allclose(targets[0, [0, 1, 2, 7, 8, 9, 10, 15]], home[[0, 1, 2, 7, 8, 9, 10, 15]], atol=1e-5)
    np.testing.assert_allclose(np.abs(targets[0, 3:7] @ home[3:7]), 1.0, atol=1e-6)


@pytest.mark.parametrize("state_space", ["bimanual_eef", "joints"])
def test_a_server_that_does_not_read_gripper_poses_is_refused(state_space):
    metadata = {key: value for key, value in fake_policy.metadata().items() if key != "state_inputs"}
    with pytest.raises(ValueError, match="gripper poses"):
        state_bridge.make_bridge(state_space, metadata, RIG)


def test_a_joint_robot_must_give_its_arms():
    with pytest.raises(ValueError, match="needs the rig file's arms"):
        state_bridge.make_bridge("joints", fake_policy.metadata(), None)


def test_a_yam_pair_sends_gripper_poses_and_inverts_actions_under_its_own_arms():
    bridge = state_bridge.make_bridge("joints", fake_policy.metadata(), RIG)
    calibration = _kinematics.YamEefCalibration(
        right_base_position=np.array(RIG.right_base.position), grasp_point_in_flange=np.array(RIG.grasp_point_in_tip)
    )
    joints = _yam_policy_testing.INTERIOR_JOINTS
    rows = bridge.request_state(joints)
    fk = _kinematics.YamForwardKinematics()
    np.testing.assert_array_equal(rows, _kinematics.joints_to_bimanual_eef(joints[None], fk, calibration))
    calibrated_rows = _kinematics.joints_to_bimanual_eef(joints[None], fk, _yam_policy_testing.RIG_EEF_CALIBRATION)
    assert not np.allclose(rows[0, 8:11], calibrated_rows[0, 8:11], atol=1e-3), "the rig's arm spacing must show"

    request = {"observation/state": rows[0]}
    held = fake_policy.FakePolicy()._hold(fake_policy.FakePolicy()._unified_state(request))
    chunk = bridge.decode(held[:5], joints)
    assert chunk.problem is None
    np.testing.assert_allclose(chunk.targets, np.repeat(joints[None], 5, axis=0), atol=1e-2)


def _joint_action_metadata() -> dict:
    return {
        **fake_policy.metadata(),
        "state_inputs": list(yam_policy.MOT_JOINT_REQUEST_STATE_INPUTS),
        yam_policy.ACTION_OUTPUTS_METADATA_KEY: yam_policy.JOINT_ACTION_OUTPUTS,
    }


def test_a_joint_action_server_gets_the_measured_joints_and_its_targets_run_without_inverse_kinematics():
    bridge = state_bridge.make_bridge("joints", _joint_action_metadata(), RIG)
    joints = _yam_policy_testing.INTERIOR_JOINTS
    targets = np.repeat(joints[None], 5, axis=0) + 0.01

    fields = bridge.request_fields(joints)
    chunk = bridge.decode(targets, joints)

    np.testing.assert_array_equal(fields[yam_inputs.REQUEST_JOINTS_KEY], joints.astype(np.float32))
    assert chunk.problem is None
    np.testing.assert_array_equal(chunk.targets, targets.astype(np.float32))
    assert state_bridge.make_bridge("joints", fake_policy.metadata(), RIG).request_fields(joints) == {}


def test_joint_targets_are_held_to_the_same_step_caps():
    bridge = state_bridge.make_bridge("joints", _joint_action_metadata(), RIG, max_joint_step=0.05)
    joints = _yam_policy_testing.INTERIOR_JOINTS
    jumped = np.repeat(joints[None], 3, axis=0)
    jumped[:, 0] += 0.2

    assert "step" in bridge.decode(jumped, joints).problem


def test_a_joint_action_server_drives_only_the_arms_whose_joints_it_outputs():
    with pytest.raises(ValueError, match="cannot take"):
        state_bridge.make_bridge("bimanual_eef", _joint_action_metadata())
    other_arms = {**_joint_action_metadata(), yam_policy.ACTION_OUTPUTS_METADATA_KEY: "xarm7_joints"}
    with pytest.raises(ValueError, match="cannot take"):
        state_bridge.make_bridge("joints", other_arms, RIG)
    unnamed = dataclasses.replace(RIG, name="")
    with pytest.raises(ValueError, match="cannot take"):
        state_bridge.make_bridge("joints", _joint_action_metadata(), unnamed)


def test_a_yam_chunk_that_jumps_away_from_the_arms_is_refused():
    bridge = state_bridge.make_bridge("joints", fake_policy.metadata(), RIG, max_joint_step=0.05)
    joints = _yam_policy_testing.INTERIOR_JOINTS
    request = {"observation/state": bridge.request_state(joints)[0]}
    held = fake_policy.FakePolicy()._hold(fake_policy.FakePolicy()._unified_state(request))[:5]
    moved = joints.copy()
    moved[0] += 0.2
    chunk = bridge.decode(held, joints)
    assert chunk.problem is None
    problem = bridge.check(chunk.targets, chunk.converged, moved)
    assert problem == "the left arm moves 0.20 rad in one step, over the 0.05 cap"


@pytest.mark.parametrize("state_space", ["bimanual_eef", "joints"])
def test_an_approach_sweep_moves_both_grippers_straight_ahead(state_space):
    bridge = state_bridge.make_bridge(state_space, fake_policy.metadata(), RIG)
    state = _robot.FakeRobot().observe().state if state_space == "bimanual_eef" else _yam_policy_testing.INTERIOR_JOINTS
    sweep = bridge.approach_sweep(state, 0.05, 11)
    assert sweep.problem is None
    np.testing.assert_allclose(sweep.targets[0], state, atol=1e-5)
    start, end = bridge.unified_state(sweep.targets[0]), bridge.unified_state(sweep.targets[-1])
    for arm in (slice(0, 3), slice(3, 6)):
        np.testing.assert_allclose(np.linalg.norm(end[arm] - start[arm]), 0.05, atol=2e-3)
    np.testing.assert_allclose(end[6:], start[6:], atol=1e-3)


def test_an_eef_plan_is_sampled_with_unit_quaternions():
    bridge = state_bridge.EefBridge()
    home = _robot.FakeRobot().observe().state.astype(np.float32)
    turned = home.copy()
    turned[3:7] = [0.0, 0.0, 0.0, 1.0]
    target = bridge.sample(np.stack([home, turned]), 0.5 / 30.0, 30.0)
    np.testing.assert_allclose(np.linalg.norm(target[3:7]), 1.0, atol=1e-6)
    assert bridge.motion_speed(home, home, 0.1) == 0.0


def test_arms_and_state_space_are_validated():
    with pytest.raises(ValueError, match="three finite numbers"):
        yam_arms(right_base_position=(0.0, -0.75))
    with pytest.raises(ValueError, match="orthogonal unit vectors"):
        _config.RigArms.from_json({**RIG.to_json(), "jaw_in_tip": [0, 0, 1]})
    with pytest.raises(ValueError, match="state space"):
        state_bridge.make_bridge("cartesian", fake_policy.metadata(), RIG)


def test_following_a_plan_commands_it_until_stopped():
    fake = _robot.FakeRobot()
    bridge = state_bridge.EefBridge()
    targets = np.repeat(fake.observe().state[None], 4, axis=0)
    assert _robot.follow_plan(fake, targets, 30.0, threading.Event(), sample=bridge.sample, control_hz=200.0) == 4
    assert fake.commands >= 4
    stop = threading.Event()
    stop.set()
    assert _robot.follow_plan(fake, targets, 30.0, stop, sample=bridge.sample) == 1
    with pytest.raises(ValueError, match="eef targets"):
        fake.command(np.zeros(14))


def test_best_of_n_runs_the_highest_valued_candidate():
    actions = np.zeros((3, 4, 20), np.float32)
    assert _policy.pick_by_value(_policy.Candidates(actions, np.array([0.1, 0.7, 0.3], np.float32), "s")) == 1
    assert _policy.pick_by_value(_policy.Candidates(actions[:1], None, "s")) == 0
    with pytest.raises(RuntimeError, match="returned no values"):
        _policy.pick_by_value(_policy.Candidates(actions, None, "s"))


def test_eef_targets_from_unified_states_keep_each_quaternion_on_the_side_of_the_one_before():
    state = np.zeros(16, dtype=np.float32)
    state[[6, 10]] = 1.0
    flipped = state.copy()
    flipped[6:14] *= -1

    targets = state_bridge.EefBridge.targets_from_unified(np.stack([state, flipped, state]))

    np.testing.assert_allclose(targets[1], targets[0], atol=1e-6)
    np.testing.assert_allclose(targets[2], targets[0], atol=1e-6)


def test_eef_decode_and_sample_avoid_quaternion_sign_flip_spikes():
    bridge = state_bridge.EefBridge()
    # A smooth rotation across 180 deg around z, where Rotation.as_quat() flips sign between adjacent steps.
    angles = np.deg2rad([175.0, 179.0, 181.0, 185.0])
    home = _robot.FakeRobot().observe().state.astype(np.float32)
    eef_poses = np.repeat(home[None], len(angles), axis=0)
    for index, angle in enumerate(angles):
        eef_poses[index, 3:7] = Rotation.from_euler("z", angle).as_quat()
    unified_states = _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(eef_poses)
    unified_actions = np.zeros((len(angles), 20), dtype=np.float32)
    unified_actions[:, 0:3] = unified_states[:, 0:3]
    unified_actions[:, 3:6] = unified_states[:, 3:6]
    for index in range(len(angles)):
        rot_l = Rotation.from_quat(unified_states[index, 6:10]).as_matrix()
        rot_r = Rotation.from_quat(unified_states[index, 10:14]).as_matrix()
        unified_actions[index, 6:12] = np.concatenate([rot_l[:, 0], rot_l[:, 1]])
        unified_actions[index, 12:18] = np.concatenate([rot_r[:, 0], rot_r[:, 1]])
    unified_actions[:, 18:20] = unified_states[:, 14:16]

    chunk = bridge.decode(unified_actions, eef_poses[0])
    assert chunk.problem is None
    # Every adjacent pair stays in one hemisphere (no sign flip across the 180 deg boundary).
    for index in range(1, len(chunk.targets)):
        assert float(np.dot(chunk.targets[index, 3:7], chunk.targets[index - 1, 3:7])) > 0.99
    # Sampling at the midpoint stays smooth (2 deg away from step 1, not 180 deg or NaN).
    mid = bridge.sample(chunk.targets, 1.5 / 30.0, 30.0)
    assert np.isfinite(mid).all()
    angle_rad = 2.0 * np.arccos(min(abs(float(np.dot(mid[3:7], chunk.targets[1, 3:7]))), 1.0))
    assert np.rad2deg(angle_rad) == pytest.approx(1.0, abs=0.2)

    # Even manually sign-flipped adjacent targets sample on the shortest arc at fraction = 0.5 without NaN.
    flipped = np.stack([home, home.copy()])
    flipped[1, 3:7] *= -1.0
    sampled = bridge.sample(flipped, 0.5 / 30.0, 30.0)
    assert np.isfinite(sampled).all()
    np.testing.assert_allclose(np.abs(np.dot(sampled[3:7], home[3:7])), 1.0, atol=1e-6)


def test_eef_motion_speed_detects_in_place_wrist_rotation():
    bridge = state_bridge.EefBridge()
    home = _robot.FakeRobot().observe().state.astype(np.float32)
    flipped = home.copy()
    flipped[3:7] *= -1.0
    assert bridge.motion_speed(home, flipped, 0.1) == 0.0

    rotated = home.copy()
    rotated[3:7] = (Rotation.from_quat(home[3:7]) * Rotation.from_euler("x", np.deg2rad(15.0))).as_quat()
    speed = bridge.motion_speed(home, rotated, 0.1)
    assert speed == pytest.approx(state_bridge._EEF_ANGULAR_LEVER_ARM_M * np.deg2rad(15.0) / 0.1, rel=1e-4)
    assert speed > 0.02


def test_eef_check_rejects_a_cartesian_jump():
    bridge = state_bridge.EefBridge(max_position_step_m=0.10)
    home = _robot.FakeRobot().observe().state.astype(np.float32)
    converged = np.ones((3, 2), dtype=bool)
    far_start = np.repeat(home[None], 3, axis=0)
    far_start[:, 0] += 0.15
    assert "left arm moves 0.150 m" in bridge.check(far_start, converged, home)

    mid_jump = np.repeat(home[None], 3, axis=0)
    mid_jump[2, 8] += 0.12
    assert "right arm moves 0.120 m" in bridge.check(mid_jump, converged, home)


def test_a_joint_bridge_decodes_chunks_exactly_as_the_yam_kinematics_do():
    """The generic arms are the YAM's own kinematics: a policy chunk decodes to the same joints, bit for bit."""
    arms = yam_arms((0.0, -0.75, 0.0), (0.0, 0.0, 0.136))
    bridge = state_bridge.make_bridge("joints", fake_policy.metadata(), arms)
    joints = _yam_policy_testing.INTERIOR_JOINTS
    rng = np.random.default_rng(0)
    poses = bridge.request_state(joints)
    request = {"observation/state": poses[0]}
    held = fake_policy.FakePolicy()._hold(fake_policy.FakePolicy()._unified_state(request))[:12]
    drift = np.zeros_like(held)
    drift[:, [0, 1, 2, 10, 11, 12]] = np.cumsum(rng.normal(0, 0.003, (len(held), 6)), axis=0)
    actions = (held + drift).astype(np.float32)
    chunk = bridge.decode(actions, joints)
    ik = _kinematics.YamInverseKinematics(_kinematics.YamForwardKinematics())
    expected, converged = _kinematics.bimanual_eef_to_joints(
        _spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.apply_inverse_mapping_np(actions), ik, joints,
        _yam_policy_testing.RIG_EEF_CALIBRATION,
    )  # fmt: skip
    np.testing.assert_array_equal(chunk.targets, expected.astype(np.float32))
    np.testing.assert_array_equal(chunk.converged, converged)


def test_a_rig_files_arms_must_match_the_poses_an_eef_robot_reports():
    arms = state_bridge.bimanual_arms(RIG)
    joints = _yam_policy_testing.INTERIOR_JOINTS.astype(np.float64)
    poses = arms.gripper_poses(joints)
    state_bridge.check_arms_match_poses(arms, joints, poses)
    shifted = poses.copy()
    shifted[8] += 0.01
    with pytest.raises(RuntimeError, match=r"right gripper 10\.0 mm"):
        state_bridge.check_arms_match_poses(arms, joints, shifted)
