import json
import types

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.data_configs import openneodata_umi as openneodata_umi_config
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.openneodata_umi_lerobot_dataset as openneodata_umi


def _write_copy(
    root,
    tasks_by_episode: dict[int, list[str]],
    *,
    release_episodes: bool = True,
    frozen_camera_episodes: tuple[int, ...] | None = (),
) -> None:
    meta = root / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 30, "total_episodes": len(tasks_by_episode)}))
    if frozen_camera_episodes is not None:
        (meta / openneodata_umi.FROZEN_CAMERA_EPISODES_FILE).write_text(
            json.dumps({"rule": "test", "episodes": list(frozen_camera_episodes)})
        )
    if release_episodes:
        (meta / openneodata_umi.RELEASE_EPISODES_DIR / "chunk-000").mkdir(parents=True)
    # Two metadata files, the second holding the earlier episodes, as packed v3.0 metadata may.
    indices = sorted(tasks_by_episode)
    halves = (indices[len(indices) // 2 :], indices[: len(indices) // 2])
    for file_index, half in enumerate(halves):
        pd.DataFrame({"episode_index": half, "tasks": [tasks_by_episode[i] for i in half]}).to_parquet(
            meta / "episodes" / "chunk-000" / f"file-{file_index:03d}.parquet"
        )


def test_discovery_reads_the_copy_as_one_dataset(tmp_path):
    _write_copy(tmp_path, {0: ["fold pants"], 1: ["stack the box"]})
    (spec,) = openneodata_umi.discover_openneodata_umi_specs(str(tmp_path))
    assert spec.repo_id == openneodata_umi.DATASET_NAME
    assert spec.root == str(tmp_path)
    assert spec.keep_episode_indices == (0, 1)
    assert spec.weight == pytest.approx(1.0)


def test_train_and_validation_splits_partition_the_episodes(tmp_path):
    _write_copy(tmp_path, {i: ["fold pants"] for i in range(200)})
    (train,) = openneodata_umi.discover_openneodata_umi_specs(str(tmp_path), split="train")
    (val,) = openneodata_umi.discover_openneodata_umi_specs(str(tmp_path), split="val")
    assert train.keep_episode_indices
    assert val.keep_episode_indices
    assert not set(train.keep_episode_indices) & set(val.keep_episode_indices)
    assert sorted(train.keep_episode_indices + val.keep_episode_indices) == list(range(200))


def test_frozen_camera_episodes_are_left_out_of_every_split(tmp_path):
    frozen = (3, 50, 120, 199)
    _write_copy(tmp_path, {i: ["fold pants"] for i in range(200)}, frozen_camera_episodes=frozen)
    (everything,) = openneodata_umi.discover_openneodata_umi_specs(str(tmp_path))
    (train,) = openneodata_umi.discover_openneodata_umi_specs(str(tmp_path), split="train")
    (val,) = openneodata_umi.discover_openneodata_umi_specs(str(tmp_path), split="val")
    kept = [i for i in range(200) if i not in frozen]
    assert list(everything.keep_episode_indices) == kept
    assert sorted(train.keep_episode_indices + val.keep_episode_indices) == kept


def test_discovery_refuses_a_copy_without_its_frozen_camera_list(tmp_path):
    _write_copy(tmp_path, {0: ["fold pants"]}, frozen_camera_episodes=None)
    with pytest.raises(FileNotFoundError, match="frozen-camera"):
        openneodata_umi.discover_openneodata_umi_specs(str(tmp_path))


def test_discovery_refuses_frozen_camera_episodes_the_copy_does_not_have(tmp_path):
    _write_copy(tmp_path, {0: ["fold pants"], 1: ["stack the box"]}, frozen_camera_episodes=(2,))
    with pytest.raises(ValueError, match="outside"):
        openneodata_umi.discover_openneodata_umi_specs(str(tmp_path))


def test_discovery_refuses_a_copy_whose_data_file_pointers_were_not_corrected(tmp_path):
    _write_copy(tmp_path, {0: ["fold pants"]}, release_episodes=False)
    with pytest.raises(FileNotFoundError, match="data-file pointers"):
        openneodata_umi.discover_openneodata_umi_specs(str(tmp_path))


def test_discovery_fails_without_metadata(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"meta/info\.json"):
        openneodata_umi.discover_openneodata_umi_specs(str(tmp_path))


def test_episode_tasks_are_in_episode_order_across_metadata_files(tmp_path):
    _write_copy(tmp_path, {0: ["fold pants"], 1: ["stack the box"], 2: ["bag the fruit"], 3: ["clip chips"]})
    assert openneodata_umi.episode_tasks(str(tmp_path)) == [
        "fold pants",
        "stack the box",
        "bag the fruit",
        "clip chips",
    ]


def test_an_episode_with_several_tasks_fails(tmp_path):
    _write_copy(tmp_path, {0: ["fold pants"], 1: ["stack the box", "bag the fruit"]})
    with pytest.raises(ValueError, match="2 tasks"):
        openneodata_umi.episode_tasks(str(tmp_path))


def test_the_data_config_is_video_only():
    factory = openneodata_umi_config.OpenNeoDataUmiLeRobotDataConfig(discover_root="gs://bucket/openneodata_umi")
    assert factory.keeps_windows_without_actions()
    assert not factory.has_estimated_arm_placement()
    assert openneodata_umi_config.CAMERA_LAYOUT[1:] == openneodata_umi.CAMERA_KEYS


def _native_rows(
    left_positions: np.ndarray, right_positions: np.ndarray, left_yaws: np.ndarray, openings: tuple[float, float]
) -> np.ndarray:
    """Recorded rows: each hand at its positions, the left hand turned by `left_yaws` about z, constant openings."""
    num_frames = len(left_positions)
    rows = np.zeros((num_frames, 20))
    for offset, positions, yaws, opening in (
        (0, left_positions, left_yaws, openings[0]),
        (10, right_positions, np.zeros(num_frames), openings[1]),
    ):
        frame_from_hand = Rotation.from_euler("z", yaws[:, None]).as_matrix()
        rows[:, offset : offset + 3] = positions
        rows[:, offset + 3 : offset + 6] = frame_from_hand[:, :, 0]
        rows[:, offset + 6 : offset + 9] = frame_from_hand[:, :, 1]
        rows[:, offset + 9] = opening
    return rows


def test_projection_keeps_only_the_open_fractions_left_hand_first():
    rows = _native_rows(np.ones((3, 3)), np.ones((3, 3)), np.zeros(3), (0.0375, 0.09))
    unified = openneodata_umi.project_to_unified_16d(rows[None])
    assert unified.shape == (1, 3, 16)
    np.testing.assert_allclose(unified[..., 7], 0.5)
    np.testing.assert_allclose(unified[..., 15], 1.0)
    assert np.isnan(np.delete(unified, [7, 15], axis=-1)).all()


def test_hands_in_own_frames_reads_the_rotation_columns():
    rows = _native_rows(np.full((2, 3), 0.2), np.zeros((2, 3)), np.array([0.0, np.pi / 2]), (0.0, 0.075))
    poses = openneodata_umi.hands_in_own_frames(rows)
    np.testing.assert_allclose(poses[:, 0:3], 0.2)
    np.testing.assert_allclose(np.abs(poses[0, 3:7]), [0, 0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(np.abs(poses[1, 3:7]), [0, 0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-6)
    np.testing.assert_allclose(poses[:, [7, 15]], [[0.0, 1.0], [0.0, 1.0]])


def test_static_clip_filter_measures_each_hand_in_its_own_frame():
    """Still for 60 frames, then the left hand slides 30 frames, still for 60, then it turns 30 frames, still for 60."""
    num_frames, chunk_frames = 240, 30
    left_positions = np.zeros((num_frames, 3))
    left_positions[60:90, 0] = np.linspace(0.0, 0.1, 30)
    left_positions[90:, 0] = 0.1
    left_yaws = np.zeros(num_frames)
    left_yaws[150:180] = np.linspace(0.0, 1.0, 30)
    left_yaws[180:] = 1.0
    rows = _native_rows(left_positions, np.zeros((num_frames, 3)), left_yaws, (0.03, 0.03))

    loader = openneodata_umi.OpenNeoDataUmiLeRobotDataset.__new__(openneodata_umi.OpenNeoDataUmiLeRobotDataset)
    loader._static_clip_filter = lerobot_rl_dataset.StaticClipFilter()
    loader._preselected_start_frames_by_dataset = None
    loader._action_chunk_mapping = state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D
    loader._action_chunk_size = chunk_frames
    loader._episode_boundaries = [np.array([[0, num_frames]])]
    handle = types.SimpleNamespace(hf_dataset=_OneEpisodeParquet(rows))
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="openneodata_umi", repo_id=openneodata_umi.DATASET_NAME, weight=1.0
    )

    keep = loader._build_static_clip_keep_mask(handle, spec, 0)

    # A start is kept when its chunk (start to start + 29) holds motion: the slide moves frames 61-89 and the turn
    # 151-179 (each first row equals the one before it).
    expected = np.zeros(num_frames, dtype=bool)
    expected[61 - chunk_frames + 1 : 89] = True
    expected[151 - chunk_frames + 1 : 179] = True
    np.testing.assert_array_equal(keep, expected)


class _OneEpisodeParquet:
    """A stand-in for the lazy parquet dataset of one episode whose `action` column is `rows`."""

    def __init__(self, rows: np.ndarray):
        self._rows = rows

    def __len__(self) -> int:
        return len(self._rows)

    def read_episode_columns_uncached(self, episode_position: int, columns: list[str]) -> dict:
        assert episode_position == 0
        assert columns == ["action"]
        return {"action": list(self._rows)}


# =============================================================================
# State history
# =============================================================================

_OPEN_FPS = 30.0


def _history_dataset(
    *, rl_mode: bool, lags: tuple[float, ...] = (0.1, 0.2)
) -> openneodata_umi.OpenNeoDataUmiLeRobotDataset:
    dataset = object.__new__(openneodata_umi.OpenNeoDataUmiLeRobotDataset)
    dataset._action_chunk_size = 2
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._dataset_fps = [_OPEN_FPS]
    dataset._state_history_lag_seconds = lags
    return dataset


@pytest.mark.parametrize("current_frame", [6, 2], ids=["inside_the_episode", "before_the_episode_start"])
@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_state_history_rows_keep_the_open_fractions_at_each_lag(rl_mode, current_frame):
    dataset = _history_dataset(rl_mode=rl_mode)
    num_rows = 12
    native = _native_rows(np.zeros((num_rows, 3)), np.zeros((num_rows, 3)), np.zeros(num_rows), (0.0, 0.0))
    native[:, 9] = np.linspace(0.0, 0.075, num_rows)
    native[:, 19] = np.linspace(0.075, 0.0, num_rows)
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

    projected = openneodata_umi.project_to_unified_16d(native)
    np.testing.assert_array_equal(transition.state_history, projected[[most_recent_lag_frame, oldest_lag_frame]])
    np.testing.assert_array_equal(transition.current_state, projected[current_frame])
    if rl_mode:
        np.testing.assert_array_equal(transition.next_state, projected[current_frame + 2])
    # Only each hand's opening is known; the poses stay NaN in the history rows as in the current state.
    assert np.isnan(np.delete(transition.state_history, [7, 15], axis=1)).all()


def test_state_history_lags_reach_the_base_loader(monkeypatch):
    received: dict[str, object] = {}

    def record_base_arguments(self, **kwargs):
        del self
        received.update(kwargs)

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="openneodata_umi", repo_id=openneodata_umi.DATASET_NAME, weight=1.0
    )

    openneodata_umi.OpenNeoDataUmiLeRobotDataset([spec], action_chunk_size=10)
    assert received["state_history_lag_seconds"] == ()
    openneodata_umi.OpenNeoDataUmiLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1, 0.2))
    assert received["state_history_lag_seconds"] == (0.1, 0.2)
    assert received["state_history_lag_rounding"] == "exact"
    openneodata_umi.OpenNeoDataUmiLeRobotDataset(
        [spec], action_chunk_size=10, state_history_lag_rounding="nearest_frame"
    )
    assert received["state_history_lag_rounding"] == "nearest_frame"


def test_state_history_lags_off_a_datasets_frame_grid_raise_naming_the_dataset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 25, "features": {}, "codebase_version": "v3.0"}))
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="openneodata_umi", repo_id=openneodata_umi.DATASET_NAME, weight=1.0, root=str(tmp_path)
    )

    with pytest.raises(ValueError, match=r"unavailable for OpenNeoData-UMI: .*not whole frames at 25\.0 fps"):
        openneodata_umi.OpenNeoDataUmiLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1,))


def _instruction_filter_loader(num_kept_episodes: int) -> openneodata_umi.OpenNeoDataUmiLeRobotDataset:
    """A loader over four-frame episodes whose instruction filter drops `fold pants`, with the first `num_kept_episodes`
    episodes kept, as `max_num_demos` keeps them."""
    dataset = openneodata_umi.OpenNeoDataUmiLeRobotDataset.__new__(openneodata_umi.OpenNeoDataUmiLeRobotDataset)
    dataset._skip_subtask_instructions = ("fold pants",)
    dataset._keep_subtask_instructions = ()
    episode_starts = 4 * np.arange(num_kept_episodes)
    dataset._episode_boundaries = [np.stack([episode_starts, episode_starts + 4], axis=1)]
    return dataset


def _three_episode_handle() -> types.SimpleNamespace:
    return types.SimpleNamespace(meta=types.SimpleNamespace(episodes=dict.fromkeys(range(3))), hf_dataset=range(3 * 4))


def test_the_instruction_filter_of_a_truncated_dataset_reads_the_tasks_of_the_episodes_it_kept(tmp_path):
    _write_copy(tmp_path, {0: ["fold pants"], 1: ["stack the box"], 2: ["fold pants"]})
    dataset = _instruction_filter_loader(num_kept_episodes=2)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="openneodata_umi", repo_id=openneodata_umi.DATASET_NAME, weight=1.0, root=str(tmp_path)
    )

    keep = dataset._filter_global_index(_three_episode_handle(), spec, 0)

    np.testing.assert_array_equal(keep, np.repeat([False, True, False], 4))


def test_the_episode_tasks_must_cover_every_episode_of_the_dataset(tmp_path):
    _write_copy(tmp_path, {0: ["fold pants"], 1: ["stack the box"]})
    dataset = _instruction_filter_loader(num_kept_episodes=2)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="openneodata_umi", repo_id=openneodata_umi.DATASET_NAME, weight=1.0, root=str(tmp_path)
    )

    with pytest.raises(ValueError, match="2 episode tasks for 3 episodes"):
        dataset._filter_global_index(_three_episode_handle(), spec, 0)
