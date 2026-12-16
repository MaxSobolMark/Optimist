import json
import types

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

import optimist_data.human_1m_lerobot_dataset as human_1m
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

_BATCH = "batch_0123456789abcdef0123456789abcdef"


def _write_shard(root, subtasks: pd.DataFrame, tasks: dict[str, int]):
    meta = root / "meta"
    (meta / "chunk_000").mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 30}))
    subtasks.to_parquet(meta / "chunk_000" / "subtasks.parquet")
    # The release stores the task text as the table's index.
    pd.DataFrame({"task_index": list(tasks.values())}, index=pd.Index(list(tasks), name="task")).to_parquet(
        meta / "chunk_000" / "tasks.parquet"
    )


def _still_pose(num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((num_frames, 3)), np.tile(Rotation.identity().as_quat(), (num_frames, 1))


def test_a_still_head_camera_keeps_every_start():
    position, rotation = _still_pose(60)
    assert human_1m.head_still_start_mask(position, rotation, window=(-5, 10)).all()


def test_head_motion_under_the_thresholds_is_kept():
    position, rotation = _still_pose(60)
    position[:, 0] = np.linspace(0.0, 0.04, 60)
    rotation = Rotation.from_rotvec(np.outer(np.radians(np.linspace(0.0, 4.0, 60)), [0.0, 1.0, 0.0])).as_quat()
    assert human_1m.head_still_start_mask(position, rotation, window=(-5, 10)).all()


def test_a_head_position_step_drops_every_start_whose_window_reads_it():
    position, rotation = _still_pose(100)
    position[50:, 2] = 0.06
    keep = human_1m.head_still_start_mask(position, rotation, window=(-5, 10))
    # A start at frame f reads [f - 5, f + 10]; the step between frames 49 and 50 is in every window from 40 to 54.
    assert keep[:40].all()
    assert not keep[40:55].any()
    assert keep[55:].all()


def test_a_head_turn_drops_every_start_whose_window_reads_it():
    position, _ = _still_pose(100)
    degrees = np.zeros(100)
    degrees[50:] = 6.0
    rotation = (
        Rotation.from_euler("x", 30.0, degrees=True)
        * Rotation.from_rotvec(np.outer(np.radians(degrees), [0.0, 0.0, 1.0]))
    ).as_quat()
    keep = human_1m.head_still_start_mask(position, rotation, window=(0, 10))
    assert keep[:40].all()
    assert not keep[40:50].any()
    assert keep[50:].all()


def test_slow_drift_past_the_threshold_drops_only_long_enough_windows():
    position, rotation = _still_pose(200)
    # 1 mm per frame: a window of 40 frames spans 4 cm, one of 60 frames 6 cm.
    position[:, 1] = np.arange(200) * 0.001
    assert human_1m.head_still_start_mask(position, rotation, window=(0, 40))[:150].all()
    assert not human_1m.head_still_start_mask(position, rotation, window=(0, 60))[:130].any()


def test_a_frame_without_a_pose_drops_every_start_whose_window_reads_it():
    position, rotation = _still_pose(60)
    rotation[30] = 0.0
    position[45] = np.nan
    keep = human_1m.head_still_start_mask(position, rotation, window=(-2, 3))
    expected = np.ones(60, dtype=bool)
    expected[27:33] = False
    expected[42:48] = False
    np.testing.assert_array_equal(keep, expected)


def test_timed_steps_are_per_episode_in_time_order_without_idle_segments(tmp_path):
    subtasks = pd.DataFrame(
        {
            "subtask": ["Place the cup.", "[idle]", "Pick up the cup.", "Wipe the table."],
            "subtask_index": [1, 2, 0, 3],
            "episode_index": [4, 4, 4, 7],
            "timestamp_start": [2.0, 1.5, 0.0, 0.0],
            "timestamp_end": [3.0, 2.0, 1.5, 9.0],
            "source_id": [None, None, None, None],
        }
    )
    _write_shard(tmp_path, subtasks, {"The person moves a cup.": 0})
    steps = human_1m.timed_steps_by_episode(str(tmp_path))
    assert steps == {
        4: [(0.0, 1.5, "Pick up the cup."), (2.0, 3.0, "Place the cup.")],
        7: [(0.0, 9.0, "Wipe the table.")],
    }


def test_task_texts_are_read_from_the_table_index(tmp_path):
    subtasks = pd.DataFrame(
        {"subtask": ["a"], "subtask_index": [0], "episode_index": [0], "timestamp_start": [0.0], "timestamp_end": [1.0]}
    )
    _write_shard(tmp_path, subtasks, {"The person folds a towel.": 0, "The person stacks cups.": 1})
    assert human_1m.task_texts(str(tmp_path)) == {0: "The person folds a towel.", 1: "The person stacks cups."}


def test_discovery_finds_one_dataset_per_shard_and_weights_them_equally(tmp_path):
    for batch, shard in [(_BATCH, "shard_00"), (_BATCH, "shard_01"), ("batch_ffff", "shard_00")]:
        (tmp_path / batch / shard / "meta").mkdir(parents=True)
        (tmp_path / batch / shard / "meta" / "info.json").write_text("{}")
    (tmp_path / "release_meta").mkdir()
    specs = human_1m.discover_human_1m_specs(str(tmp_path))
    assert [spec.repo_id for spec in specs] == [f"{_BATCH}__shard_00", f"{_BATCH}__shard_01", "batch_ffff__shard_00"]
    assert [spec.root for spec in specs] == [
        str(tmp_path / _BATCH / "shard_00"),
        str(tmp_path / _BATCH / "shard_01"),
        str(tmp_path / "batch_ffff" / "shard_00"),
    ]
    np.testing.assert_allclose([spec.weight for spec in specs], 1 / 3)


def test_discovery_fails_on_a_shard_without_metadata(tmp_path):
    (tmp_path / _BATCH / "shard_00").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=r"meta/info\.json"):
        human_1m.discover_human_1m_specs(str(tmp_path))


# =============================================================================
# State history
# =============================================================================


def _history_dataset(*, rl_mode: bool) -> human_1m.Human1mLeRobotDataset:
    dataset = object.__new__(human_1m.Human1mLeRobotDataset)
    dataset._action_chunk_size = 2
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._image_views = ()
    dataset._dataset_fps = [30.0]
    dataset._state_history_lag_seconds = (0.1, 0.2)
    dataset._window_lengths_by_fps = {}
    return dataset


@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_state_history_rows_are_blank_like_the_state(rl_mode):
    dataset = _history_dataset(rl_mode=rl_mode)

    delta_timestamps = dataset._state_action_delta_timestamps(30.0)
    transition = dataset._extract_state_and_actions({}, 0)

    # The release has no state or action column: only the head position is fetched, over the action window.
    assert list(delta_timestamps) == [human_1m.HEAD_POSITION_COLUMN]
    assert transition.state_history.shape == (2, human_1m.UNIFIED_DIM)
    assert np.isnan(transition.state_history).all()
    assert transition.current_state.shape == (human_1m.UNIFIED_DIM,)
    assert transition.current_actions.shape == (2, human_1m.UNIFIED_DIM)
    if rl_mode:
        assert transition.next_state.shape == (human_1m.UNIFIED_DIM,)


def test_state_history_leaves_the_start_filter_window_unchanged():
    dataset = _history_dataset(rl_mode=False)
    handle = types.SimpleNamespace(delta_timestamps=dataset._state_action_delta_timestamps(30.0))

    assert dataset._read_window(handle, 0) == (0, 1)


def test_state_history_lags_reach_the_base_loader(monkeypatch):
    received: dict[str, object] = {}

    def record_base_arguments(self, **kwargs):
        del self
        received.update(kwargs)

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="human_1m/shard", repo_id=f"{_BATCH}__shard_0001", weight=1.0)

    human_1m.Human1mLeRobotDataset([spec], action_chunk_size=10)
    assert received["state_history_lag_seconds"] == ()
    human_1m.Human1mLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1, 0.2))
    assert received["state_history_lag_seconds"] == (0.1, 0.2)
    assert received["state_history_lag_rounding"] == "exact"
    human_1m.Human1mLeRobotDataset([spec], action_chunk_size=10, state_history_lag_rounding="nearest_frame")
    assert received["state_history_lag_rounding"] == "nearest_frame"


def test_state_history_lags_off_a_datasets_frame_grid_raise_naming_the_dataset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 25, "features": {}, "codebase_version": "v3.0"}))
    repo_id = f"{_BATCH}__shard_0001"
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="human_1m/shard", repo_id=repo_id, weight=1.0, root=str(tmp_path))

    with pytest.raises(ValueError, match=rf"unavailable for {repo_id}: .*not whole frames at 25\.0 fps"):
        human_1m.Human1mLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1,))
