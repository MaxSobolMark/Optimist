import json
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.agilex_aloha_kinematics as agilex_kinematics
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.robomind2_lerobot_dataset as robomind2


def test_gap_mask_drops_every_start_whose_window_touches_a_gap():
    # A sample at frame f reads frames f - 3 ... f + 5; the gap covers frames 10 and 11.
    keep = robomind2.gap_start_mask([30], [[(10, 12)]], window=(-3, 5))

    np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(5, 15))


def test_gap_mask_covers_episodes_back_to_back():
    keep = robomind2.gap_start_mask([6, 6], [[], [(0, 1)]], window=(0, 2))

    np.testing.assert_array_equal(keep, [True] * 6 + [False] + [True] * 5)


def test_agilex_projection_follows_the_robocoin_arm_model_and_opens_grippers_by_range():
    joints = np.random.default_rng(0).uniform(-0.5, 0.5, size=(4, 12))
    native = np.concatenate([joints[:, :6], np.full((4, 1), 0.0325), joints[:, 6:], np.full((4, 1), 0.07)], axis=1)

    projected = robomind2.project_to_unified_16d(native, "agilex")

    arms: tuple[tuple[agilex_kinematics.Arm, slice, slice], ...] = (
        ("left", slice(0, 6), slice(0, 7)),
        ("right", slice(6, 12), slice(8, 15)),
    )
    for side, joint_slice, pose_slice in arms:
        position, quaternion = agilex_kinematics.gripper_pose(joints[:, joint_slice], side)
        np.testing.assert_allclose(projected[:, pose_slice][:, :3], position, atol=1e-5)
        np.testing.assert_allclose(np.abs(np.sum(projected[:, pose_slice][:, 3:] * quaternion, axis=1)), 1.0, atol=1e-5)
    np.testing.assert_allclose(projected[:, 7], 0.5, atol=1e-6)
    np.testing.assert_allclose(projected[:, 15], 1.0)  # Past the open end, clipped.


def test_projection_keeps_leading_dimensions():
    native = np.zeros((2, 3, 14))

    assert robomind2.project_to_unified_16d(native, "agilex").shape == (2, 3, 16)


@pytest.mark.parametrize(
    ("name", "setup"),
    [
        ("RoboMIND2_AgileX_close_fridge_door", "agilex"),
        ("RoboMIND2_AgileXMobile_grab_box", "agilex_mobile"),
        ("RoboMIND2_Franka_place_cookie_box_on_tray_29.9fps", "franka"),
    ],
)
def test_setup_comes_from_the_dataset_name(name, setup):
    assert robomind2.setup_of(name) == setup


def test_unknown_dataset_names_are_rejected():
    with pytest.raises(ValueError, match=r"not a RoboMIND 2\.0 dataset"):
        robomind2.setup_of("Cobot_Magic_fold_towel")


@pytest.mark.manual
def test_franka_projection_places_each_arm_at_its_base_and_inverts_the_gripper():
    """Fetches the Panda model from MuJoCo Menagerie."""
    joints = np.tile([0.0, 0.0, 0.0, -1.57, 0.0, 1.57, 0.785], (2, 1))
    native = np.concatenate([joints, [[0.0], [1.0]], joints, [[0.0], [1.0]]], axis=1)

    projected = robomind2.project_to_unified_16d(native, "franka")

    np.testing.assert_allclose(projected[:, 0:3] - projected[:, 8:11], [[0.0, 1.0, 0.0]] * 2, atol=1e-6)
    np.testing.assert_allclose(projected[:, 7], [1.0, 0.0])  # 0 is open, 1 is closed.
    approach = Rotation.from_quat(projected[0, 3:7]).as_matrix()[:, 0]
    assert approach[2] < -0.9  # At this home pose the gripper points down.


def _still_base(num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """A standing base whose live streams carry sensor noise well under the thresholds."""
    noise = np.random.default_rng(0).normal(scale=1e-4, size=(num_frames, 2))
    pose = np.tile([1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0], (num_frames, 1))
    pose[:, :2] += noise
    velocity = np.zeros((num_frames, 6))
    velocity[:, 0] = noise[:, 0]
    return pose, velocity


def test_base_motion_mask_keeps_every_start_while_the_base_is_still():
    pose, velocity = _still_base(40)

    assert robomind2.base_motion_start_mask(pose, velocity, window=(-3, 5)).all()


def test_base_motion_mask_drops_windows_that_see_a_velocity_burst():
    pose, velocity = _still_base(40)
    velocity[20:23, 0] = 0.3

    keep = robomind2.base_motion_start_mask(pose, velocity, window=(-3, 5))

    np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(15, 26))


def test_base_motion_mask_drops_driving_with_a_stale_zero_velocity():
    pose, velocity = _still_base(40)
    pose[25:, 0] += np.linspace(0.0, 0.5, 15)  # Drives 0.5 m while the velocity stream reads zero.

    keep = robomind2.base_motion_start_mask(pose, velocity, window=(0, 4))

    assert keep[:22].all()
    assert not keep[22:36].any()  # Later starts' windows run past the episode, which the base class excludes.


def test_base_motion_mask_drops_turning_in_place():
    pose, velocity = _still_base(40)
    yaw = np.r_[np.zeros(20), np.linspace(0.0, 0.5, 20)]
    pose[:, 3:] = Rotation.from_euler("z", yaw[:, None]).as_quat()

    keep = robomind2.base_motion_start_mask(pose, velocity, window=(0, 4))

    assert keep[:17].all()  # The turn starts after frame 20, which start 16's window ends on.
    assert not keep[17:36].any()


def test_base_motion_mask_ignores_quaternion_sign_flips():
    pose, velocity = _still_base(40)
    pose[::2, 3:] *= -1.0

    assert robomind2.base_motion_start_mask(pose, velocity, window=(-3, 5)).all()


def test_base_motion_mask_ignores_a_stale_velocity():
    pose, _ = _still_base(40)
    stale_velocity = np.tile([0.332, 0.0, 0.0, 0.0, 0.0, -1.95], (40, 1))

    assert robomind2.base_motion_start_mask(pose, stale_velocity, window=(-3, 5)).all()


def test_base_motion_mask_drops_an_episode_without_a_live_stream():
    pose = np.tile([1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0], (40, 1))
    velocity = np.zeros((40, 6))

    assert not robomind2.base_motion_start_mask(pose, velocity, window=(-3, 5)).any()


# =============================================================================
# State history
# =============================================================================


def _history_dataset(
    *, rl_mode: bool, lags: tuple[float, ...] = (0.1, 0.2), fps: float = 30.0
) -> robomind2.RoboMind2LeRobotDataset:
    dataset = object.__new__(robomind2.RoboMind2LeRobotDataset)
    dataset._setups = ["agilex"]
    dataset._action_chunk_size = 2
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._image_views = ()
    dataset._dataset_fps = [fps]
    dataset._state_history_lag_seconds = lags
    return dataset


def _agilex_episode(num_rows: int) -> np.ndarray:
    """Distinct readings per row in the converted layout: left joints, left gripper, right joints, right gripper."""
    joints = np.random.default_rng(0).uniform(-0.5, 0.5, size=(num_rows, 12))
    left_gripper = np.linspace(0.0, 0.065, num_rows)[:, None]
    right_gripper = np.linspace(0.065, 0.0, num_rows)[:, None]
    return np.concatenate([joints[:, :6], left_gripper, joints[:, 6:], right_gripper], axis=1)


@pytest.mark.parametrize("current_frame", [6, 2], ids=["inside_the_episode", "before_the_episode_start"])
@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_state_history_rows_are_the_projected_states_at_each_lag(rl_mode, current_frame):
    dataset = _history_dataset(rl_mode=rl_mode)
    native = _agilex_episode(12)
    # The gather reads the frames 6 and 3 before the start frame (a frame before the episode repeats its first one),
    # the start frame and, in RL mode, the frame one action chunk later.
    most_recent_lag_frame, oldest_lag_frame = max(0, current_frame - 3), max(0, current_frame - 6)
    window_frames = [oldest_lag_frame, most_recent_lag_frame, current_frame]
    if rl_mode:
        window_frames.append(current_frame + 2)
    num_action_rows = 4 if rl_mode else 2

    transition = dataset._extract_state_and_actions(
        {"observation.state": native[window_frames], "action": native[current_frame : current_frame + num_action_rows]},
        0,
    )

    projected = robomind2.project_to_unified_16d(native, "agilex")
    np.testing.assert_allclose(
        transition.state_history, projected[[most_recent_lag_frame, oldest_lag_frame]], atol=1e-6
    )
    np.testing.assert_allclose(transition.current_state, projected[current_frame], atol=1e-6)
    np.testing.assert_allclose(transition.current_actions, projected[current_frame : current_frame + 2], atol=1e-6)
    if rl_mode:
        np.testing.assert_allclose(transition.next_state, projected[current_frame + 2], atol=1e-6)


@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_state_history_rows_lead_an_achieved_action_window(rl_mode):
    dataset = _history_dataset(rl_mode=rl_mode)
    dataset._achieved_actions = True
    native = _agilex_episode(14)
    current_frame = 6
    num_action_steps = 4 if rl_mode else 2
    # The state window reaches one frame past the action steps: an achieved action is the state reached a frame later.
    state_window_frames = [0, 3, *range(current_frame, current_frame + num_action_steps + 1)]

    transition = dataset._extract_state_and_actions(
        {
            "observation.state": native[state_window_frames],
            "action": native[current_frame : current_frame + num_action_steps],
        },
        0,
    )

    projected = robomind2.project_to_unified_16d(native, "agilex")
    np.testing.assert_allclose(transition.state_history, projected[[3, 0]], atol=1e-6)
    np.testing.assert_allclose(transition.current_state, projected[current_frame], atol=1e-6)
    np.testing.assert_allclose(transition.current_actions, projected[current_frame + 1 : current_frame + 3], atol=1e-6)
    if rl_mode:
        np.testing.assert_allclose(transition.next_state, projected[current_frame + 2], atol=1e-6)


def test_start_filters_read_the_state_history_window():
    dataset = _history_dataset(rl_mode=False, lags=(0.1, 0.5))
    handle = types.SimpleNamespace(delta_timestamps=dataset._state_action_delta_timestamps(30.0))

    window = dataset._read_window(handle, 0)

    assert window == (-15, 1)
    # A start whose history reaches into the gap at frames 10 and 11 is dropped, not just one whose action window does.
    keep = robomind2.gap_start_mask([60], [[(10, 12)]], window)
    np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(9, 27))


def test_state_history_lags_reach_the_base_loader(monkeypatch):
    received: dict[str, object] = {}

    def record_base_arguments(self, **kwargs):
        del self
        received.update(kwargs)

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="x", repo_id="RoboMIND2_AgileX_close_fridge_door", weight=1.0)

    robomind2.RoboMind2LeRobotDataset([spec], action_chunk_size=10)
    assert received["state_history_lag_seconds"] == ()
    robomind2.RoboMind2LeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1, 0.2))
    assert received["state_history_lag_seconds"] == (0.1, 0.2)
    assert received["state_history_lag_rounding"] == "exact"
    robomind2.RoboMind2LeRobotDataset([spec], action_chunk_size=10, state_history_lag_rounding="nearest_frame")
    assert received["state_history_lag_rounding"] == "nearest_frame"


def test_state_history_lags_off_a_datasets_frame_grid_raise_naming_the_dataset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 29.9, "features": {}, "codebase_version": "v2.1"}))
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="robomind2/franka/place_cookie_box_on_tray",
        repo_id="RoboMIND2_Franka_place_cookie_box_on_tray_29.9fps",
        weight=1.0,
        root=str(tmp_path),
    )

    with pytest.raises(
        ValueError, match=r"unavailable for RoboMIND2_Franka_place_cookie_box_on_tray_29\.9fps: .*not whole frames"
    ):
        robomind2.RoboMind2LeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1,))
