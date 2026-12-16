import json
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_data.hy_embodied_lerobot_dataset as hy_embodied
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


def _gripper(position, tracked_in_world: np.ndarray, travel_mm: float) -> np.ndarray:
    return np.concatenate([position, Rotation.from_matrix(tracked_in_world).as_quat(), [travel_mm]])


# A gripper pointing straight down: its approach (+z) along world -z, its left (+x) along world +y, its up (+y) along
# world +x.
_POINTING_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]).T


def test_projection_reads_the_tracked_axes_and_turns_travel_into_an_open_fraction():
    state = np.concatenate(
        [_gripper([0.4, 0.2, -0.45], _POINTING_DOWN, 0.0), _gripper([0.4, -0.2, -0.45], _POINTING_DOWN, 67.5)]
    )

    unified = hy_embodied.project_to_unified_16d(state[None])[0]

    grasp_offset = _POINTING_DOWN @ hy_embodied.GRASP_POINT_IN_TRACKED_FRAME
    np.testing.assert_allclose(unified[:3], np.array([0.4, 0.2, -0.45]) + grasp_offset, atol=1e-6)
    np.testing.assert_allclose(unified[8:11], np.array([0.4, -0.2, -0.45]) + grasp_offset, atol=1e-6)
    axes = Rotation.from_quat(unified[3:7]).as_matrix()
    np.testing.assert_allclose(axes[:, 0], [0.0, 0.0, -1.0], atol=1e-6)  # approach: the tracked +z, down
    np.testing.assert_allclose(axes[:, 1], [0.0, 1.0, 0.0], atol=1e-6)  # jaw: the tracked +x
    np.testing.assert_allclose(axes[:, 2], [1.0, 0.0, 0.0], atol=1e-6)  # up: the tracked +y
    assert unified[7] == pytest.approx(1.0)  # no travel: fully open
    assert unified[15] == pytest.approx(0.25)


def test_the_gripper_axes_are_a_rotation():
    axes = hy_embodied.GRIPPER_AXES_IN_TRACKED_FRAME
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
    assert np.linalg.det(axes) == pytest.approx(1.0)


def test_a_placeholder_row_projects_to_nan_and_its_windows_are_left_out():
    rows = 10
    state = np.tile(
        np.concatenate(
            [_gripper([0.4, 0.2, -0.45], _POINTING_DOWN, 10), _gripper([0.4, -0.2, -0.45], _POINTING_DOWN, 10)]
        ),
        (rows, 1),
    )
    state[0] = 0.0
    unreadable = np.zeros((rows, 3), dtype=bool)

    usable = hy_embodied.usable_frame_mask(state, unreadable)

    assert np.isnan(hy_embodied.project_to_unified_16d(state[:1])).all()
    assert usable.tolist() == [False] + [True] * (rows - 1)
    assert hy_embodied.window_start_mask(usable, -2, 3).tolist() == [False, False, False] + [True] * (rows - 3)


def test_an_unreadable_camera_frame_leaves_out_every_window_that_reads_it():
    rows = 12
    state = np.tile(
        np.concatenate(
            [_gripper([0.4, 0.2, -0.45], _POINTING_DOWN, 10), _gripper([0.4, -0.2, -0.45], _POINTING_DOWN, 10)]
        ),
        (rows, 1),
    )
    unreadable = np.zeros((rows, 3), dtype=bool)
    unreadable[6, 2] = True

    keep = hy_embodied.window_start_mask(hy_embodied.usable_frame_mask(state, unreadable), -1, 2)

    assert keep.tolist() == [index not in (4, 5, 6, 7) for index in range(rows)]


def test_discovery_finds_each_finalized_table(tmp_path):
    for table in ("table_000", "table_001"):
        meta = tmp_path / table / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(json.dumps({"total_episodes": 10}))
        (meta / "episodes.jsonl").write_text(
            "".join(json.dumps({"episode_index": i, "length": 5}) + "\n" for i in range(10))
        )
    (tmp_path / "_conversion").mkdir()

    specs = hy_embodied.discover_hy_embodied_specs(str(tmp_path))

    assert [spec.repo_id for spec in specs] == ["table_000", "table_001"]
    assert [spec.name for spec in specs] == ["hy_embodied/table_000", "hy_embodied/table_001"]


def test_discovery_refuses_an_unfinalized_table(tmp_path):
    (tmp_path / "table_000" / "data").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no finalized meta"):
        hy_embodied.discover_hy_embodied_specs(str(tmp_path))


def _still_state(rows: int) -> np.ndarray:
    return np.tile(
        np.concatenate(
            [_gripper([0.4, 0.2, -0.45], _POINTING_DOWN, 10), _gripper([0.4, -0.2, -0.45], _POINTING_DOWN, 10)]
        ),
        (rows, 1),
    )


def test_a_pose_jump_makes_the_frames_on_both_sides_unusable():
    state = _still_state(8)
    state[5:, 0] += 0.08  # the left gripper jumps 8 cm between rows 4 and 5 and stays there
    usable = hy_embodied.usable_frame_mask(state, np.zeros((8, 3), dtype=bool))
    assert usable.tolist() == [True, True, True, True, False, False, True, True]


def test_a_sudden_turn_makes_the_frames_on_both_sides_unusable():
    state = _still_state(6)
    turned = Rotation.from_matrix(_POINTING_DOWN) * Rotation.from_euler("z", 45, degrees=True)
    state[3:, 11:15] = turned.as_quat()  # the right gripper turns 45 degrees in one row
    usable = hy_embodied.usable_frame_mask(state, np.zeros((6, 3), dtype=bool))
    assert usable.tolist() == [True, True, False, False, True, True]


def test_ordinary_motion_is_not_a_jump():
    state = _still_state(30)
    state[:, 0] += np.arange(30) * 0.01  # 1 cm per row = 0.3 m/s
    assert hy_embodied.usable_frame_mask(state, np.zeros((30, 3), dtype=bool)).all()


def test_stalled_episodes_are_those_with_a_camera_repeating_more_than_half_its_frames(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    episodes = [
        {
            "episode_index": 0,
            "length": 100,
            "repeated_frames": {"cam_high": 10, "cam_left_wrist": 8, "cam_right_wrist": 9},
        },
        {
            "episode_index": 1,
            "length": 100,
            "repeated_frames": {"cam_high": 10, "cam_left_wrist": 63, "cam_right_wrist": 9},
        },
        {
            "episode_index": 2,
            "length": 100,
            "repeated_frames": {"cam_high": 50, "cam_left_wrist": 8, "cam_right_wrist": 9},
        },
    ]
    (meta / "episodes.jsonl").write_text("".join(json.dumps(episode) + "\n" for episode in episodes))
    assert hy_embodied.stalled_episodes(str(tmp_path)) == frozenset({1})


# =============================================================================
# State history
# =============================================================================

_WHOLE_FRAME_FPS = 30.0


def _history_dataset(
    *, rl_mode: bool, achieved_actions: bool = False, lags: tuple[float, ...] = (0.1, 0.2)
) -> hy_embodied.HyEmbodiedLeRobotDataset:
    dataset = object.__new__(hy_embodied.HyEmbodiedLeRobotDataset)
    dataset._action_chunk_size = 2
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = achieved_actions
    dataset._action_fps = None
    dataset._image_views = ()
    dataset._dataset_fps = [_WHOLE_FRAME_FPS]
    dataset._state_history_lag_seconds = lags
    dataset._window_offsets_by_fps = {}
    return dataset


def _tracked_episode(num_rows: int) -> np.ndarray:
    """Both grippers turning and moving by a different amount each row, with changing travel."""
    rows = []
    for row in range(num_rows):
        left = _gripper([0.4 + 0.01 * row, 0.2, -0.45], Rotation.from_euler("z", 0.1 * row).as_matrix(), 5.0 * row)
        right = _gripper([0.4, -0.2 - 0.01 * row, -0.45], Rotation.from_euler("x", 0.05 * row).as_matrix(), 80.0)
        rows.append(np.concatenate([left, right]))
    return np.stack(rows)


@pytest.mark.parametrize("current_frame", [6, 2], ids=["inside_the_episode", "before_the_episode_start"])
@pytest.mark.parametrize("achieved_actions", [False, True], ids=["commanded", "achieved"])
@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_state_history_rows_are_the_projected_states_at_each_lag(rl_mode, achieved_actions, current_frame):
    dataset = _history_dataset(rl_mode=rl_mode, achieved_actions=achieved_actions)
    native = _tracked_episode(12)
    # The column is read at one sorted union of the state window's and the action window's offsets; a frame before
    # the episode repeats its first one.
    union = dataset._state_action_delta_timestamps(_WHOLE_FRAME_FPS)[hy_embodied.STATE_COLUMN]
    frames = np.clip(current_frame + np.round(np.asarray(union) * _WHOLE_FRAME_FPS).astype(int), 0, 11)

    transition = dataset._extract_state_and_actions({hy_embodied.STATE_COLUMN: native[frames]}, 0)

    projected = hy_embodied.project_to_unified_16d(native)
    most_recent_lag_frame, oldest_lag_frame = max(0, current_frame - 3), max(0, current_frame - 6)
    np.testing.assert_allclose(
        transition.state_history, projected[[most_recent_lag_frame, oldest_lag_frame]], atol=1e-6
    )
    np.testing.assert_allclose(transition.current_state, projected[current_frame], atol=1e-6)
    # An action is the next frame's pose.
    np.testing.assert_allclose(transition.current_actions, projected[current_frame + 1 : current_frame + 3], atol=1e-6)
    if rl_mode:
        np.testing.assert_allclose(transition.next_state, projected[current_frame + 2], atol=1e-6)
        np.testing.assert_allclose(transition.next_actions, projected[current_frame + 3 : current_frame + 5], atol=1e-6)


def test_start_filters_read_the_state_history_window():
    dataset = _history_dataset(rl_mode=False, lags=(0.1, 0.5))
    dataset._state_action_delta_timestamps(_WHOLE_FRAME_FPS)

    oldest_offset, newest_offset = dataset._read_window(None, 0)

    assert (oldest_offset, newest_offset) == (-15, 2)
    # A start whose history reaches the placeholder pose at frame 30 is dropped, and one whose history reaches before
    # the episode is kept: it repeats the first frame, which is usable.
    usable = np.ones(60, dtype=bool)
    usable[30] = False
    keep = hy_embodied.window_start_mask(usable, oldest_offset, newest_offset)
    np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(28, 46))
    assert keep[:5].all()


def test_state_history_lags_reach_the_base_loader(monkeypatch):
    received: dict[str, object] = {}

    def record_base_arguments(self, **kwargs):
        del self
        received.update(kwargs)

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="hy_embodied/table_001", repo_id="table_001", weight=1.0)

    hy_embodied.HyEmbodiedLeRobotDataset([spec], action_chunk_size=10)
    assert received["state_history_lag_seconds"] == ()
    hy_embodied.HyEmbodiedLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1, 0.2))
    assert received["state_history_lag_seconds"] == (0.1, 0.2)
    assert received["state_history_lag_rounding"] == "exact"
    hy_embodied.HyEmbodiedLeRobotDataset([spec], action_chunk_size=10, state_history_lag_rounding="nearest_frame")
    assert received["state_history_lag_rounding"] == "nearest_frame"


def test_state_history_lags_off_a_tables_frame_grid_raise_naming_the_dataset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 25, "features": {}, "codebase_version": "v2.1"}))
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="hy_embodied/table_001", repo_id="table_001", weight=1.0, root=str(tmp_path)
    )

    with pytest.raises(ValueError, match=r"unavailable for table_001: .*not whole frames at 25\.0 fps"):
        hy_embodied.HyEmbodiedLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1,))


_COMMANDED_GRIPPER_GROUPS = ("left_gripper", "right_gripper")


def test_commanded_action_groups_reach_the_base_loader(monkeypatch):
    received: dict[str, object] = {}

    def record_base_arguments(self, **kwargs):
        del self
        received.update(kwargs)

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="hy_embodied/table_001", repo_id="table_001", weight=1.0)

    hy_embodied.HyEmbodiedLeRobotDataset(
        [spec], action_chunk_size=10, achieved_actions=True, commanded_action_groups=_COMMANDED_GRIPPER_GROUPS
    )

    assert received["commanded_action_groups"] == _COMMANDED_GRIPPER_GROUPS


@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_a_commanded_gripper_is_the_next_frames_measured_opening_the_achieved_chunk_holds(rl_mode):
    dataset = _history_dataset(rl_mode=rl_mode, achieved_actions=True)
    dataset._commanded_action_groups = _COMMANDED_GRIPPER_GROUPS
    native = _tracked_episode(12)
    current_frame = 6
    union = dataset._state_action_delta_timestamps(_WHOLE_FRAME_FPS)[hy_embodied.STATE_COLUMN]
    frames = np.clip(current_frame + np.round(np.asarray(union) * _WHOLE_FRAME_FPS).astype(int), 0, 11)

    transition = dataset._extract_state_and_actions({hy_embodied.STATE_COLUMN: native[frames]}, 0)

    projected = hy_embodied.project_to_unified_16d(native)
    next_poses = projected[current_frame + 1 : current_frame + 3]
    assert transition.current_actions.shape == (2, 32)
    np.testing.assert_allclose(transition.current_actions[:, :16], next_poses, atol=1e-6)
    np.testing.assert_allclose(transition.current_actions[:, 16:], next_poses, atol=1e-6)


def test_a_whole_episodes_commanded_grippers_are_its_achieved_openings_but_for_its_first_frame():
    dataset = _history_dataset(rl_mode=False, achieved_actions=True)
    dataset._commanded_action_groups = _COMMANDED_GRIPPER_GROUPS
    dataset._datasets = [
        lerobot_rl_dataset.LeRobotDatasetSpec(name="hy_embodied/table_001", repo_id="table_001", weight=1.0)
    ]
    native = _tracked_episode(12)

    _, chunk_source = dataset._convert_episode_chunk_source(
        {hy_embodied.STATE_COLUMN: native}, 0, video_delay_frames=hy_embodied.VIDEO_DELAY_FRAMES
    )

    achieved, commanded = chunk_source[:, :16], chunk_source[:, 16:]
    np.testing.assert_allclose(commanded[1:], achieved[1:], atol=1e-6)
    # The first frame's window clamps to the episode's first row: its command is the second row's.
    projected = hy_embodied.project_to_unified_16d(native)
    np.testing.assert_allclose(achieved[0], projected[0], atol=1e-6)
    np.testing.assert_allclose(commanded[0], projected[1], atol=1e-6)


@pytest.mark.parametrize("achieved", [False, True])
@pytest.mark.parametrize(("delay", "expected_pad"), [(0, [True, True]), (1, [False, True])])
def test_transition_timing_masks_only_clamped_next_poses_on_the_final_frame(achieved, delay, expected_pad):
    ds = _history_dataset(rl_mode=False, achieved_actions=achieved, lags=())
    ds._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec("hy_embodied", "table_001", 1.0)]
    ds._episode_boundaries = [np.array([[0, 12]])]
    ds._handles = [types.SimpleNamespace(video_delay_frames=np.array([delay]))]
    ds._action_chunk_mapping = None
    ds._unified_state_mapping = None
    native = _tracked_episode(12)
    offsets = ds._state_action_delta_timestamps(_WHOLE_FRAME_FPS)[hy_embodied.STATE_COLUMN]
    rows = np.minimum(11 - delay + np.rint(np.asarray(offsets) * _WHOLE_FRAME_FPS).astype(int), 11)
    frame, _ = ds._transition_fields({hy_embodied.STATE_COLUMN: native[rows]}, 0, 11)
    np.testing.assert_array_equal(frame["action_is_pad"], expected_pad)
    np.testing.assert_allclose(frame["actions"], hy_embodied.project_to_unified_16d(native[[11, 11]]), atol=1e-6)


def test_transition_timing_hy_command_shift_is_one_native_row_before_resampling():
    ds = _history_dataset(rl_mode=False, lags=())
    ds._episode_boundaries = [np.array([[0, 12]])]
    ds._handles = [types.SimpleNamespace(video_delay_frames=np.array([1]))]
    ds._action_fps = 60.0
    # From displayed frame 10, the row-9 state and row-10 command leave one native interval
    # for commands (two model steps), versus two intervals for achieved poses (four steps).
    assert ds._last_real_action_offset(0, 10, 30.0) == 2
    ds._achieved_actions = True
    assert ds._last_real_action_offset(0, 10, 30.0) == 3
