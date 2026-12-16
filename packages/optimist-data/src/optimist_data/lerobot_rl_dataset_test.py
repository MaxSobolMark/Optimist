"""Tests for BaseLeRobotRlDataset helpers.

Covers image-view composition, RL-field chunk aggregation, and image decoding
normalization without instantiating a real LeRobot dataset.
"""

from collections.abc import Sequence
import dataclasses
import errno
from fractions import Fraction
import gc
import json
import math
import os
import pathlib
import pickle
import re
import types
from typing import Any, ClassVar, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from optimist_core import image_view_config
from optimist_core import text_embedding_lookup
from optimist_core import unified_state_action_spaces as unified_spaces
import optimist_core.array_typing as at
import optimist_core.prompt_style as prompt_style
import optimist_core.yam_kinematics as yam_kinematics
from optimist_data import abc_lerobot_dataset
from optimist_data import argus_step_tables
from optimist_data import data_config as _data_config
from optimist_data import fineart_lerobot_dataset
from optimist_data import hifi_umi_lerobot_dataset
from optimist_data import human_1m_lerobot_dataset
from optimist_data import hy_embodied_lerobot_dataset
from optimist_data import lerobot_composite_video
from optimist_data import lerobot_loader as _lerobot_loader
from optimist_data import lerobot_rl_dataset_testing as loader_testing
from optimist_data import lerobot_shared_array
from optimist_data import lerobot_training_dataset as _training_dataset
from optimist_data import realsource_lerobot_dataset
from optimist_data import robomind2_lerobot_dataset
from optimist_data.lerobot_dataset_gcs_utils import AspectPreservingDecodeSize
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.molmo_yam_lerobot_dataset as molmo_yam_lerobot_dataset


def test_video_conditioning_actions_extend_fetch_without_changing_rl_action_chunks():
    dataset = object.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._action_chunk_size = 30
    dataset._video_conditioning_action_horizon = 90
    dataset._rl_mode = True
    dataset._achieved_actions = False

    offsets = dataset._state_action_delta_timestamps(30.0)["action"]
    assert len(offsets) == 90
    transition = dataset._extract_state_and_actions(
        {
            "observation.state": np.zeros((2, 2), dtype=np.float32),
            "action": np.arange(180, dtype=np.float32).reshape(90, 2),
        },
        ds_idx=0,
    )
    assert transition.current_actions.shape == (30, 2)
    assert transition.next_actions.shape == (30, 2)
    assert transition.video_conditioning_actions.shape == (90, 2)


def _achieved_actions_dataset(
    *, rl_mode: bool, action_chunk_size: int = 3, action_fps: float | None = None
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    dataset = object.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._action_chunk_size = action_chunk_size
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = True
    dataset._action_fps = action_fps
    dataset._dataset_fps = [10.0]
    dataset._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec(name="d", repo_id="d", weight=1.0)]
    dataset._commanded_action_groups = ()
    dataset._unified_action_space_mapping = None
    dataset._unified_state_mapping = None
    return dataset


_TWO_LINEAR_DIMS = unified_spaces.StateActionSpaceSpec(
    total_dim=2, dimensions=(unified_spaces.DimensionSpec("pos", 0, 2, "linear", chunk_delta=True),)
)


def test_action_fps_resamples_native_windows_onto_the_action_step_grid():
    """A 10 fps dataset delivered at 15 action steps per second: the achieved chunk must hold the
    states interpolated at 1/15 s, 2/15 s, 3/15 s rather than the native frames."""
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=15.0)
    mapping = types.SimpleNamespace(source_spec=_TWO_LINEAR_DIMS)
    dataset._unified_action_space_mapping = mapping
    dataset._unified_state_mapping = mapping

    delta_timestamps = dataset._state_action_delta_timestamps(10.0)
    # The commanded-action grid ends at 2/15 s; the achieved-state grid ends at 3/15 s = 0.2 s.
    # Both are covered by native frames 0, 1, 2.
    assert delta_timestamps["action"] == [i / 10.0 for i in range(3)]
    assert delta_timestamps["observation.state"] == [i / 10.0 for i in range(3)]

    # State value == time in seconds, so interpolation is checkable by eye.
    state = (np.arange(3, dtype=np.float32) / 10.0)[:, None].repeat(2, axis=1)
    transition = dataset._extract_state_and_actions(
        {"observation.state": state, "action": np.zeros((3, 2), dtype=np.float32)}, ds_idx=0
    )
    np.testing.assert_allclose(transition.current_state, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(transition.current_actions[:, 0], [1 / 15.0, 2 / 15.0, 3 / 15.0], atol=1e-6)
    # Episode-tail padding is counted in delivered steps: 2 native frames left at 10 fps are 3 steps at 15 Hz.
    assert dataset._action_steps_until(2, 10.0) == 3


def test_action_fps_matching_the_dataset_rate_is_a_no_op():
    dataset = _achieved_actions_dataset(rl_mode=True, action_fps=10.0)
    delta_timestamps = dataset._state_action_delta_timestamps(10.0)
    assert delta_timestamps["action"] == [i / 10.0 for i in range(6)]
    assert delta_timestamps["observation.state"] == [i / 10.0 for i in range(7)]


def test_samples_report_the_rate_of_their_action_steps():
    """The model times the video-conditioning actions by the sample's fps, so a 60 fps dataset
    resampled to 30 action steps per second must report 30."""
    assert _achieved_actions_dataset(rl_mode=False, action_fps=30.0)._action_step_rate(60.0) == 30.0
    assert _achieved_actions_dataset(rl_mode=False, action_fps=30.0)._action_step_rate(30.0) == 30.0
    assert _achieved_actions_dataset(rl_mode=False, action_fps=None)._action_step_rate(60.0) == 60.0


def test_action_fps_resampling_requires_both_unified_mappings():
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=15.0)
    with pytest.raises(ValueError, match="unified_state_mapping"):
        dataset._extract_state_and_actions(
            {"observation.state": np.zeros((3, 2), dtype=np.float32), "action": np.zeros((3, 2), dtype=np.float32)},
            ds_idx=0,
        )


def _norm_stats_stub_with_raw_episode(
    dataset: lerobot_rl_dataset.BaseLeRobotRlDataset,
    raw_episode: dict[str, np.ndarray],
    native_fps: float,
    *,
    spec: lerobot_rl_dataset.LeRobotDatasetSpec | None = None,
    video_delay_frames: int | None = None,
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    """Attach one native episode, as the columns its parquet holds, to a `__new__`-stubbed dataset.

    The episode is read through the uncached parquet path, as the norm-stats iterator reads it. `video_delay_frames`
    is the one episode's video delay.
    """

    def read_episode_columns(_index, _columns):
        return raw_episode

    num_native_frames = next(iter(raw_episode.values())).shape[0]
    dataset._datasets = [spec or lerobot_rl_dataset.LeRobotDatasetSpec(name="gcs", repo_id="org/gcs", weight=1.0)]
    dataset._handles = [
        types.SimpleNamespace(
            video_delay_frames=None if video_delay_frames is None else np.array([video_delay_frames]),
            hf_dataset=types.SimpleNamespace(
                files=["gs://bucket/data/chunk-000/episode_000000.parquet"],
                read_episode_columns=read_episode_columns,
                read_episode_columns_uncached=read_episode_columns,
            ),
        )
    ]
    dataset._episode_boundaries = [np.array([[0, num_native_frames]], dtype=np.int64)]
    dataset._dataset_fps = [native_fps]
    return dataset


def _norm_stats_stub_with_episode(
    dataset: lerobot_rl_dataset.BaseLeRobotRlDataset, state: np.ndarray, action: np.ndarray, native_fps: float
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    """`_norm_stats_stub_with_raw_episode` for an episode whose columns are the state and the action."""
    return _norm_stats_stub_with_raw_episode(dataset, {"observation.state": state, "action": action}, native_fps)


def training_chunk_sources(
    dataset: lerobot_rl_dataset.BaseLeRobotRlDataset,
    raw_episode: dict[str, np.ndarray],
    start_frames: Sequence[int],
    *,
    video_delay_frames: int = 0,
) -> np.ndarray:
    """The chunk sources of `[len(start_frames), action_horizon, chunk_source_dim]` the per-frame path delivers.

    Each frame's windows are gathered as LeRobot gathers them: the rows at the delta timestamps the loader requests
    (with the commanded gripper delay), counted from the frame's row moved back by the episode's video delay, and
    clamped to the episode.
    """
    spec = dataset._datasets[0]
    native_fps = dataset._dataset_fps[0]
    delta_timestamps = dataset._delay_commanded_gripper(
        dataset._state_action_delta_timestamps(native_fps), spec, native_fps
    )
    num_native_frames = next(iter(raw_episode.values())).shape[0]
    chunk_sources = []
    for start_frame in start_frames:
        window = {}
        for column, offsets in delta_timestamps.items():
            rows = start_frame - video_delay_frames + np.round(np.asarray(offsets) * native_fps).astype(np.int64)
            window[column] = raw_episode[column][np.clip(rows, 0, num_native_frames - 1)]
        chunk_sources.append(dataset._extract_state_and_actions(window, ds_idx=0).current_actions)
    return np.stack(chunk_sources)


def _linear_mapping_stub() -> types.SimpleNamespace:
    return types.SimpleNamespace(source_spec=_TWO_LINEAR_DIMS)


_NATIVE_SECONDS = np.arange(5, dtype=np.float32) / 10.0
_GRID_SECONDS = np.arange(7, dtype=np.float32) / 15.0


def test_norm_stats_resample_each_episode_onto_the_action_fps_grid():
    """Five 10 fps frames span 0.4 s, which is seven steps at 15 action steps per second."""
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=15.0)
    dataset._achieved_actions = False
    dataset._unified_action_space_mapping = dataset._unified_state_mapping = _linear_mapping_stub()
    state = _NATIVE_SECONDS[:, None].repeat(2, axis=1)
    action = state + 10.0
    _norm_stats_stub_with_episode(dataset, state, action, 10.0)

    [(grid_state, grid_actions)] = list(dataset.iter_episodes_for_norm_stats_one_leaf(0))

    np.testing.assert_allclose(grid_state[:, 0], _GRID_SECONDS, atol=1e-6)
    np.testing.assert_allclose(grid_actions[:, 0], 10.0 + _GRID_SECONDS, atol=1e-6)


@pytest.mark.parametrize("commanded_action_groups", [(), ("gripper",)])
def test_norm_stats_achieved_rows_are_the_state_one_action_step_ahead(commanded_action_groups):
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=15.0)
    dataset._commanded_action_groups = commanded_action_groups
    dataset._unified_action_space_mapping = dataset._unified_state_mapping = _linear_mapping_stub()
    state = _NATIVE_SECONDS[:, None].repeat(2, axis=1)
    _norm_stats_stub_with_episode(dataset, state, state + 10.0, 10.0)

    [(grid_state, chunk_source)] = list(dataset.iter_episodes_for_norm_stats_one_leaf(0))

    np.testing.assert_allclose(grid_state[:, 0], _GRID_SECONDS, atol=1e-6)
    # The successor of the last grid step lies past the episode end and is held at the final native state.
    successor_seconds = np.minimum(np.arange(1, 8, dtype=np.float32) / 15.0, _NATIVE_SECONDS[-1])
    np.testing.assert_allclose(chunk_source[:, :2], successor_seconds[:, None].repeat(2, axis=1), atol=1e-6)
    if commanded_action_groups:
        assert chunk_source.shape == (7, 4)
        np.testing.assert_allclose(chunk_source[:, 2], 10.0 + _GRID_SECONDS, atol=1e-6)
    else:
        assert chunk_source.shape == (7, 2)


def test_norm_stats_resampling_reads_the_keep_mask_at_the_nearest_native_frame():
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=15.0)
    dataset._achieved_actions = False
    dataset._unified_action_space_mapping = dataset._unified_state_mapping = _linear_mapping_stub()
    state = _NATIVE_SECONDS[:, None].repeat(2, axis=1)
    _norm_stats_stub_with_episode(dataset, state, state, 10.0)
    keep_native_frames = np.array([True, False, True, True, False])
    dataset._filter_global_index = lambda _handle, _spec, _ds_idx: keep_native_frames

    [(grid_state, _)] = list(dataset.iter_episodes_for_norm_stats_one_leaf(0))

    # Grid steps 0..6 sit nearest native frames 0, 1, 1, 2, 3, 3, 4.
    np.testing.assert_allclose(grid_state[:, 0], _GRID_SECONDS[[0, 3, 4, 5]], atol=1e-6)


def test_norm_stats_at_the_native_rate_are_untouched_by_action_fps():
    state = np.arange(10, dtype=np.float32).reshape(5, 2)
    action = state + 100.0
    for action_fps in (None, 10.0):
        dataset = _achieved_actions_dataset(rl_mode=False, action_fps=action_fps)
        dataset._achieved_actions = False
        _norm_stats_stub_with_episode(dataset, state, action, 10.0)
        [(episode_state, episode_actions)] = list(dataset.iter_episodes_for_norm_stats_one_leaf(0))
        np.testing.assert_array_equal(episode_state, state)
        np.testing.assert_array_equal(episode_actions, action)


def test_norm_stats_resampling_requires_both_unified_mappings():
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=15.0)
    zeros = np.zeros((5, 2), dtype=np.float32)
    _norm_stats_stub_with_episode(dataset, zeros, zeros, 10.0)
    with pytest.raises(ValueError, match="unified_state_mapping"):
        list(dataset.iter_episodes_for_norm_stats_one_leaf(0))


def test_achieved_actions_window_the_state_and_build_chunks_from_reached_poses():
    dataset = _achieved_actions_dataset(rl_mode=True)

    delta_timestamps = dataset._state_action_delta_timestamps(10.0)
    assert delta_timestamps["action"] == [i / 10.0 for i in range(6)]
    assert delta_timestamps["observation.state"] == [i / 10.0 for i in range(7)]

    state = np.arange(14, dtype=np.float32).reshape(7, 2)
    commanded = -np.ones((6, 2), dtype=np.float32)
    transition = dataset._extract_state_and_actions({"observation.state": state, "action": commanded}, ds_idx=0)
    np.testing.assert_array_equal(transition.current_state, state[0])
    np.testing.assert_array_equal(transition.next_state, state[3])
    np.testing.assert_array_equal(transition.current_actions, state[1:4])
    np.testing.assert_array_equal(transition.next_actions, state[4:7])
    assert transition.video_conditioning_actions is None


def test_achieved_actions_bc_mode_windows_one_chunk_plus_the_current_frame():
    dataset = _achieved_actions_dataset(rl_mode=False)

    delta_timestamps = dataset._state_action_delta_timestamps(10.0)
    assert delta_timestamps["action"] == [i / 10.0 for i in range(3)]
    assert delta_timestamps["observation.state"] == [i / 10.0 for i in range(4)]

    state = np.arange(8, dtype=np.float32).reshape(4, 2)
    transition = dataset._extract_state_and_actions(
        {"observation.state": state, "action": np.zeros((3, 2), dtype=np.float32)}, ds_idx=0
    )
    np.testing.assert_array_equal(transition.current_state, state[0])
    assert transition.next_state is None
    np.testing.assert_array_equal(transition.current_actions, state[1:4])
    assert transition.next_actions is None


def test_achieved_actions_reject_subclass_next_state_index():
    dataset = _achieved_actions_dataset(rl_mode=True)
    state = np.zeros((7, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="next_state_index"):
        dataset._transition_from_projected_windows(
            state, np.zeros((6, 2), dtype=np.float32), ds_idx=0, next_state_index=3
        )


def test_achieved_actions_norm_stats_source_is_the_next_frame_state():
    dataset = _achieved_actions_dataset(rl_mode=True)
    state = np.arange(10, dtype=np.float32).reshape(5, 2)
    commanded = -np.ones((5, 2), dtype=np.float32)
    converted_state, chunk_source = dataset._convert_episode_chunk_source(
        {"observation.state": state, "action": commanded}, ds_idx=0, video_delay_frames=0
    )
    np.testing.assert_array_equal(converted_state, state)
    np.testing.assert_array_equal(chunk_source[:4], state[1:])
    np.testing.assert_array_equal(chunk_source[4], state[4])


def test_commanded_action_groups_append_the_commanded_row_to_each_reached_pose():
    dataset = _achieved_actions_dataset(rl_mode=True)
    dataset._commanded_action_groups = ("gripper",)
    state = np.arange(14, dtype=np.float32).reshape(7, 2)
    commanded = -np.arange(12, dtype=np.float32).reshape(6, 2)
    transition = dataset._extract_state_and_actions({"observation.state": state, "action": commanded}, ds_idx=0)
    np.testing.assert_array_equal(transition.current_state, state[0])
    np.testing.assert_array_equal(transition.next_state, state[3])
    np.testing.assert_array_equal(transition.current_actions, np.concatenate([state[1:4], commanded[0:3]], axis=-1))
    np.testing.assert_array_equal(transition.next_actions, np.concatenate([state[4:7], commanded[3:6]], axis=-1))


def test_commanded_action_groups_norm_stats_source_matches_the_per_frame_layout():
    dataset = _achieved_actions_dataset(rl_mode=True)
    dataset._commanded_action_groups = ("gripper",)
    state = np.arange(10, dtype=np.float32).reshape(5, 2)
    commanded = -np.arange(10, dtype=np.float32).reshape(5, 2)
    _, chunk_source = dataset._convert_episode_chunk_source(
        {"observation.state": state, "action": commanded}, ds_idx=0, video_delay_frames=0
    )
    np.testing.assert_array_equal(chunk_source[:4], np.concatenate([state[1:], commanded[:4]], axis=-1))
    np.testing.assert_array_equal(chunk_source[4], np.concatenate([state[4], commanded[4]]))


def test_commanded_gripper_delay_reads_the_command_whole_rows_earlier_in_both_read_paths():
    dataset = _achieved_actions_dataset(rl_mode=False)
    dataset._commanded_action_groups = ("gripper",)
    # 0.17 s at 10 fps rounds to 2 rows.
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="d", repo_id="d", weight=1.0, commanded_action_delay_s=0.17)
    dataset._datasets = [spec]
    state = np.arange(12, dtype=np.float32).reshape(6, 2)
    commanded = -np.arange(12, dtype=np.float32).reshape(6, 2)

    offsets = dataset._delay_commanded_gripper({"observation.state": [0.0, 0.1], "action": [0.0, 0.1]}, spec, 10.0)
    _, chunk_source = dataset._convert_episode_chunk_source(
        {"observation.state": state, "action": commanded}, ds_idx=0, video_delay_frames=0
    )

    np.testing.assert_allclose(offsets["action"], [-0.2, -0.1])
    assert offsets["observation.state"] == [0.0, 0.1]
    # Frames within the delay of the episode start take its first command.
    np.testing.assert_array_equal(chunk_source[:, 2:], commanded[[0, 0, 0, 1, 2, 3]])
    np.testing.assert_array_equal(chunk_source[:5, :2], state[1:])


def test_commanded_gripper_delay_reads_later_when_negative_and_needs_commanded_groups():
    dataset = _achieved_actions_dataset(rl_mode=False)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="d", repo_id="d", weight=1.0, commanded_action_delay_s=-0.1)
    with pytest.raises(ValueError, match="commanded_action_groups"):
        dataset._delay_commanded_gripper({"action": [0.0]}, spec, 10.0)
    dataset._commanded_action_groups = ("gripper",)
    np.testing.assert_allclose(dataset._delay_commanded_gripper({"action": [0.0]}, spec, 10.0)["action"], [0.1])
    with pytest.raises(ValueError, match="not read"):
        dataset._delay_commanded_gripper({"observation.state": [0.0]}, spec, 10.0)


def test_a_loaders_built_in_commanded_gripper_delay_applies_to_specs_that_set_none_and_needs_no_commanded_groups():
    dataset = _achieved_actions_dataset(rl_mode=False)
    dataset._builtin_commanded_action_delay_s = 0.2
    unset = lerobot_rl_dataset.LeRobotDatasetSpec(name="d", repo_id="d", weight=1.0)
    undelayed = lerobot_rl_dataset.LeRobotDatasetSpec(name="d", repo_id="d", weight=1.0, commanded_action_delay_s=0.0)
    own = lerobot_rl_dataset.LeRobotDatasetSpec(name="d", repo_id="d", weight=1.0, commanded_action_delay_s=0.1)

    np.testing.assert_allclose(dataset._delay_commanded_gripper({"action": [0.0]}, unset, 10.0)["action"], [-0.2])
    np.testing.assert_allclose(dataset._delay_commanded_gripper({"action": [0.0]}, undelayed, 10.0)["action"], [0.0])
    with pytest.raises(ValueError, match="commanded_action_groups"):
        dataset._delay_commanded_gripper({"action": [0.0]}, own, 10.0)


def test_video_delay_reads_whole_episodes_from_the_rows_each_frame_shows():
    dataset = _achieved_actions_dataset(rl_mode=False)
    dataset._commanded_action_groups = ("gripper",)
    state = np.arange(12, dtype=np.float32).reshape(6, 2)
    commanded = -np.arange(12, dtype=np.float32).reshape(6, 2)
    delay = 2

    converted_state, chunk_source = dataset._convert_episode_chunk_source(
        {"observation.state": state, "action": commanded}, ds_idx=0, video_delay_frames=delay
    )

    # Per frame, the gather reads row `t - delay + k` clamped to the episode; the whole-episode read must agree.
    for frame in range(6):
        rows = np.clip(np.arange(frame - delay, frame - delay + 4), 0, 5)
        transition = dataset._extract_state_and_actions(
            {"observation.state": state[rows], "action": commanded[rows[:3]]}, ds_idx=0
        )
        np.testing.assert_array_equal(converted_state[frame], transition.current_state)
        np.testing.assert_array_equal(chunk_source[frame], transition.current_actions[0])


def test_video_delay_reads_whole_commanded_episodes_from_the_rows_each_frame_shows():
    dataset = _achieved_actions_dataset(rl_mode=False)
    state = np.arange(12, dtype=np.float32).reshape(6, 2)
    commanded = -np.arange(12, dtype=np.float32).reshape(6, 2)

    converted_state, converted_action = dataset._convert_episode_delayed(
        {"observation.state": state, "action": commanded}, ds_idx=0, video_delay_frames=2
    )

    # Frame `t` shows the rows of frame `t - 2`, clamped to the episode start.
    rows = [0, 0, 0, 1, 2, 3]
    np.testing.assert_array_equal(converted_state, state[rows])
    np.testing.assert_array_equal(converted_action, commanded[rows])


@pytest.mark.parametrize("video_delay_frames", [0, 2])
@pytest.mark.parametrize("delay_seconds", [0.0, 0.17, 0.4, -0.1])
def test_norm_stats_resampled_chunks_equal_the_training_chunks_under_a_commanded_gripper_delay(
    delay_seconds, video_delay_frames
):
    """A 10 fps leaf at 15 action steps per second, its command delayed by 0, 2 (0.17 s rounds to two rows), 4 and -1
    rows: the norm-stats episode holds the chunks that training reads from the same rows."""
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="d", repo_id="d", weight=1.0, commanded_action_delay_s=delay_seconds
    )
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=15.0)
    dataset._commanded_action_groups = ("gripper",)
    dataset._unified_action_space_mapping = dataset._unified_state_mapping = _linear_mapping_stub()
    rng = np.random.default_rng(0)
    raw_episode = {
        "observation.state": rng.normal(size=(20, 2)).astype(np.float32),
        "action": rng.normal(size=(20, 2)).astype(np.float32),
    }
    _norm_stats_stub_with_raw_episode(dataset, raw_episode, 10.0, spec=spec, video_delay_frames=video_delay_frames)

    [(_, norm_stats_chunk_source)] = list(dataset.iter_episodes_for_norm_stats_one_leaf(0))

    # Every second native frame lies on the action-step grid, frame `2 m` at step `3 m`.
    start_frames = np.arange(0, 16, 2)
    training_chunks = training_chunk_sources(dataset, raw_episode, start_frames, video_delay_frames=video_delay_frames)
    for start_frame, training_chunk in zip(start_frames, training_chunks, strict=True):
        grid_step = start_frame * 3 // 2
        np.testing.assert_allclose(norm_stats_chunk_source[grid_step : grid_step + 3], training_chunk, atol=1e-6)


def test_action_history_holds_the_poses_reached_before_the_current_one():
    """Two history rows at the dataset rate: the windows start three frames early, and the history is built by the
    chunk's rule for steps -3 and -2 (the poses reached at -2 and -1 plus the commanded rows at -3 and -2)."""
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=10.0)
    dataset._commanded_action_groups = ("gripper",)
    dataset._action_history_steps = 2

    delta_timestamps = dataset._state_action_delta_timestamps(10.0)
    np.testing.assert_allclose(delta_timestamps["action"], [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2])
    np.testing.assert_allclose(delta_timestamps["observation.state"], [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])

    # Row `i` of each window sits at step `i - 3`.
    state = np.arange(14, dtype=np.float32).reshape(7, 2)
    commanded = -np.arange(12, dtype=np.float32).reshape(6, 2)
    transition = dataset._extract_state_and_actions({"observation.state": state, "action": commanded}, ds_idx=0)
    np.testing.assert_array_equal(transition.current_state, state[3])
    np.testing.assert_array_equal(transition.current_actions, np.concatenate([state[4:7], commanded[3:6]], axis=-1))
    np.testing.assert_array_equal(transition.action_history, np.concatenate([state[1:3], commanded[0:2]], axis=-1))


def test_action_history_leaves_the_rl_mode_successor_untouched():
    dataset = _achieved_actions_dataset(rl_mode=True, action_fps=10.0)
    dataset._action_history_steps = 2

    # Row `i` of each window sits at step `i - 3`; RL mode fetches two chunks plus the successor state.
    state = np.arange(20, dtype=np.float32).reshape(10, 2)
    transition = dataset._extract_state_and_actions(
        {"observation.state": state, "action": np.zeros((9, 2), dtype=np.float32)}, ds_idx=0
    )
    np.testing.assert_array_equal(transition.current_state, state[3])
    np.testing.assert_array_equal(transition.next_state, state[6])
    np.testing.assert_array_equal(transition.current_actions, state[4:7])
    np.testing.assert_array_equal(transition.next_actions, state[7:10])
    np.testing.assert_array_equal(transition.action_history, state[1:3])


def test_action_history_resamples_onto_the_past_action_steps():
    """A 10 fps dataset delivered at 15 steps per second with three history rows: the windows start at the native
    frame before -4/15 s, and the history holds the states reached at -3/15, -2/15 and -1/15 s."""
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=15.0)
    mapping = types.SimpleNamespace(source_spec=_TWO_LINEAR_DIMS)
    dataset._unified_action_space_mapping = mapping
    dataset._unified_state_mapping = mapping
    dataset._action_history_steps = 3

    delta_timestamps = dataset._state_action_delta_timestamps(10.0)
    np.testing.assert_allclose(delta_timestamps["observation.state"], [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2])

    # State value == time in seconds, so interpolation is checkable by eye.
    times = np.asarray(delta_timestamps["observation.state"], dtype=np.float32)
    state = times[:, None].repeat(2, axis=1)
    action = np.zeros((len(delta_timestamps["action"]), 2), dtype=np.float32)
    transition = dataset._extract_state_and_actions({"observation.state": state, "action": action}, ds_idx=0)
    np.testing.assert_allclose(transition.current_state, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(transition.current_actions[:, 0], [1 / 15.0, 2 / 15.0, 3 / 15.0], atol=1e-6)
    np.testing.assert_allclose(transition.action_history[:, 0], [-3 / 15.0, -2 / 15.0, -1 / 15.0], atol=1e-6)


def _two_episode_history_dataset(video_delay_frames: np.ndarray | None) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    """A 30 fps loader with a 4-step action history over two 50-frame episodes with the given per-episode delays."""
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=30.0)
    dataset._action_history_steps = 4
    dataset._episode_boundaries = [np.asarray([[0, 50], [50, 100]])]
    dataset._handles = [types.SimpleNamespace(video_delay_frames=video_delay_frames)]
    return dataset


def test_action_history_pads_the_rows_before_the_episode_start():
    dataset = _two_episode_history_dataset(None)
    # Two frames into the second episode at 30 fps: the rows built from steps -5..-2 read frames 47..50.
    np.testing.assert_array_equal(dataset._action_history_is_pad(0, 52, 30.0), [True, True, True, False])
    # A 60 fps dataset delivered at 30 steps per second reaches two native frames per step: frames 46, 48, 50, 52.
    np.testing.assert_array_equal(dataset._action_history_is_pad(0, 56, 60.0), [True, True, False, False])
    np.testing.assert_array_equal(dataset._action_history_is_pad(0, 90, 30.0), [False] * 4)


def test_action_history_pad_follows_the_video_delay_of_the_frames_episode():
    undelayed = _two_episode_history_dataset(None)
    delayed = _two_episode_history_dataset(np.array([0, 3]))

    # Frame 55 of the delayed second episode reads the rows of frame 52, so its history is padded as frame 52's is.
    np.testing.assert_array_equal(delayed._action_history_is_pad(0, 55, 30.0), [True, True, True, False])
    np.testing.assert_array_equal(
        delayed._action_history_is_pad(0, 55, 30.0), undelayed._action_history_is_pad(0, 52, 30.0)
    )
    # Frame 54 reads the rows of frame 51 and all four history rows precede the episode; undelayed, one is real.
    np.testing.assert_array_equal(delayed._action_history_is_pad(0, 54, 30.0), [True] * 4)
    np.testing.assert_array_equal(undelayed._action_history_is_pad(0, 54, 30.0), [True, False, False, False])
    # Far enough into the delayed episode the history is real, and the first episode has no delay.
    np.testing.assert_array_equal(delayed._action_history_is_pad(0, 58, 30.0), [False] * 4)
    np.testing.assert_array_equal(delayed._action_history_is_pad(0, 2, 30.0), [True, True, True, False])


def test_action_history_pad_follows_a_negative_video_delay():
    undelayed = _two_episode_history_dataset(None)
    # A video that runs one frame ahead of its rows (RoboCOIN measures -30 ms, one frame at 30 fps) reads later rows.
    early = _two_episode_history_dataset(np.array([0, -1]))

    # Frame 51 of the early second episode reads the rows of frame 52, so its history is padded as frame 52's is.
    np.testing.assert_array_equal(early._action_history_is_pad(0, 51, 30.0), [True, True, True, False])
    np.testing.assert_array_equal(
        early._action_history_is_pad(0, 51, 30.0), undelayed._action_history_is_pad(0, 52, 30.0)
    )
    # Frame 52 reads the rows of frame 53; undelayed, frame 52 pads one more row.
    np.testing.assert_array_equal(early._action_history_is_pad(0, 52, 30.0), [True, True, False, False])
    np.testing.assert_array_equal(undelayed._action_history_is_pad(0, 52, 30.0), [True, True, True, False])


def _state_and_action_history_dataset() -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    """A 10 fps loader with a state history at lags of 1 and 3 frames and a 3-step action history."""
    dataset = _achieved_actions_dataset(rl_mode=False, action_fps=10.0)
    dataset._commanded_action_groups = ("gripper",)
    dataset._action_history_steps = 3
    dataset._state_history_lag_seconds = (0.1, 0.3)
    return dataset


def test_state_history_rows_lead_the_state_window_that_an_action_history_starts_early():
    dataset = _state_and_action_history_dataset()

    delta_timestamps = dataset._state_action_delta_timestamps(10.0)

    np.testing.assert_allclose(delta_timestamps["action"], [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2])
    # The state history comes first, oldest first, even where its offsets repeat the early window's.
    np.testing.assert_allclose(
        delta_timestamps["observation.state"], [-0.3, -0.1, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
    )


def test_both_histories_are_split_off_a_window_in_their_own_row_order():
    dataset = _state_and_action_history_dataset()
    state_history_rows = np.array([[-30.0, -30.5], [-10.0, -10.5]], dtype=np.float32)
    # Row `i` sits at offset `(i - 4) / 10` s.
    window_state = np.arange(16, dtype=np.float32).reshape(8, 2)
    commanded = -1.0 - np.arange(14, dtype=np.float32).reshape(7, 2)

    transition = dataset._extract_state_and_actions(
        {"observation.state": np.concatenate([state_history_rows, window_state]), "action": commanded}, ds_idx=0
    )

    np.testing.assert_array_equal(transition.state_history, state_history_rows[::-1])
    np.testing.assert_array_equal(transition.current_state, window_state[4])
    np.testing.assert_array_equal(
        transition.current_actions, np.concatenate([window_state[5:8], commanded[4:7]], axis=-1)
    )
    np.testing.assert_array_equal(
        transition.action_history, np.concatenate([window_state[1:4], commanded[0:3]], axis=-1)
    )


def test_both_histories_reject_a_window_without_the_state_history_rows():
    dataset = _state_and_action_history_dataset()

    with pytest.raises(ValueError, match="2 history rows plus 8 window rows"):
        dataset._extract_state_and_actions(
            {
                "observation.state": np.zeros((8, 2), dtype=np.float32),
                "action": np.zeros((7, 2), dtype=np.float32),
            },
            ds_idx=0,
        )


def test_merging_extra_offsets_keeps_the_state_history_rows_in_place():
    dataset = _state_and_action_history_dataset()
    state_offsets = dataset._state_window_offsets(10.0)

    assert dataset._merge_delta_offsets("observation.state", state_offsets, state_offsets, 10.0) == state_offsets
    assert dataset._merge_delta_offsets("observation.state", [], state_offsets, 10.0) == state_offsets
    assert dataset._merge_delta_offsets("action", [0.0, 0.1], [0.1, 0.2], 10.0) == [0.0, 0.1, 0.2]
    dataset._state_history_lag_seconds = ()
    assert dataset._merge_delta_offsets("observation.state", [0.1, 0.0], [0.2, 0.1], 10.0) == [0.0, 0.1, 0.2]


class _SuccessorPlanDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    def _transition_successor_mask(self, ds_idx, local_indices):
        mask = super()._transition_successor_mask(ds_idx, local_indices)
        return mask & (local_indices != 4)


def test_sampled_successor_frame_plan_uses_filtered_starts_and_subclass_semantics():
    dataset = object.__new__(_SuccessorPlanDataset)
    dataset._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec("stub", "stub/repo", 1.0)]
    dataset._action_chunk_size = 3
    dataset._episode_boundaries = [np.array([[0, 8], [8, 16]], dtype=np.int64)]
    dataset._global_index = np.array([[0, 0], [0, 4], [0, 7], [0, 8], [0, 12], [0, 15]], dtype=np.int32)

    plan = dataset.sampled_successor_frame_plan()

    assert plan.num_sampled_start_frames == 6
    np.testing.assert_array_equal(plan.episode_boundaries, [[0, 8], [8, 16]])
    np.testing.assert_array_equal(plan.successor_frame_indices, [3, 11, 15])
    np.testing.assert_array_equal(plan.frame_indices_by_episode[0], [3])
    np.testing.assert_array_equal(plan.frame_indices_by_episode[1], [11, 15])


def _stub_policy_observation_dataset(
    frame: dict[str, object], image_views: tuple[image_view_config.ImageViewConfig, ...] = ()
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    dataset = object.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec("stub", "stub/repo", 1.0)]
    dataset._image_views = image_views

    def assemble_frame_at(ds_idx, local_idx, *, trajectory_mode=False):
        assert ds_idx == 0
        assert local_idx == 17
        assert trajectory_mode
        return frame

    dataset.assemble_frame_at = assemble_frame_at
    return dataset


def test_assemble_policy_observation_projects_cameras_using_deterministic_frame_assembly():
    state = np.array([1.0, 2.0], dtype=np.float32)
    cam_0 = np.zeros((4, 4, 3), dtype=np.uint8)
    cam_1 = np.ones((4, 4, 3), dtype=np.uint8)
    dataset = _stub_policy_observation_dataset(
        {
            "observation": {"state": state, "cam_0": cam_0, "cam_1": cam_1},
            "prompt": "first allowed subtask",
            "dataset_id": "stub",
        }
    )

    observation = dataset.assemble_policy_observation_at(17)

    assert observation["prompt"] == "first allowed subtask"
    assert observation["dataset_id"] == "stub"
    np.testing.assert_array_equal(observation["state"], state)
    assert set(observation["image"]) == {"cam_0", "cam_1"}
    np.testing.assert_array_equal(observation["image"]["cam_0"], cam_0)
    np.testing.assert_array_equal(observation["image"]["cam_1"], cam_1)


def test_assemble_policy_observation_forwards_configured_video_view():
    observation_view = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("top", "left", "right"),
        composite_height=8,
        composite_width=8,
        offsets=(0.0,),
        normalize_to="unit",
    )
    observation_video = np.zeros((3, 1, 8, 8), dtype=np.float32)
    dataset = _stub_policy_observation_dataset(
        {
            "observation": {"state": np.zeros(2, dtype=np.float32)},
            "prompt": "move",
            "dataset_id": "stub",
            "observation_video": observation_video,
        },
        (observation_view,),
    )

    observation = dataset.assemble_policy_observation_at(17)

    assert observation["image"] == {}
    np.testing.assert_array_equal(observation["observation_video"], observation_video)


def _composite_view(
    *,
    offsets: tuple[float, ...] = (0.0,),
    normalize_to: Literal["unit", "minus_one_one"] = "unit",
) -> image_view_config.ImageViewConfig:
    return image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("top", "left", "right"),
        composite_height=16,
        composite_width=16,
        offsets=offsets,
        normalize_to=normalize_to,
    )


@pytest.mark.parametrize(
    ("is_v3", "expected_indices"),
    [(False, [2, 4]), (True, [5, 7])],
)
def test_query_composite_videos_uses_episode_frame_index(is_v3, expected_indices, monkeypatch):
    requested_indices = []

    class _Decoder:
        metadata = types.SimpleNamespace(average_fps=10.0, num_frames=10)

        def get_frames_at(self, *, indices):
            requested_indices.append(indices)
            return types.SimpleNamespace(data=torch.zeros((len(indices), 3, 16, 16), dtype=torch.uint8))

    view = _composite_view(offsets=(0.0, 0.2))
    reader = lerobot_composite_video.CompositeVideoReader(image_views=(view,))
    handle = types.SimpleNamespace(
        meta=types.SimpleNamespace(
            is_v3=is_v3,
            episodes={
                7: {
                    "length": 5,
                    "videos/observation.images.top/chunk_index": 0,
                    "videos/observation.images.top/file_index": 0,
                    "videos/observation.images.top/from_timestamp": 0.3,
                }
            },
        )
    )
    monkeypatch.setattr(
        lerobot_composite_video.CompositeVideoReader,
        "_open_decoder",
        lambda _self, _path, _spec: _Decoder(),
    )
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="source",
        repo_id="org/source",
        weight=1.0,
        composite_videos_dir="/composites",
    )

    reader.query(
        spec,
        handle,
        10.0,
        1000,
        {"episode_index": 7, "frame_index": 2, "timestamp": 99.9},
        {view.output_key: view.camera_layout},
    )

    assert requested_indices == [expected_indices]


def test_norm_stats_reads_native_gcs_parquet_without_local_exists_check():
    state = np.arange(6, dtype=np.float32).reshape(2, 3)
    action = np.arange(8, dtype=np.float32).reshape(2, 4)
    read_calls = []

    def read_episode_columns(episode_index, columns):
        read_calls.append((episode_index, columns))
        return {"observation.state": state, "action": action}

    dataset = lerobot_rl_dataset.BaseLeRobotRlDataset.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec(name="gcs", repo_id="org/gcs", weight=1.0)]
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._dataset_fps = [30.0]
    dataset._handles = [
        types.SimpleNamespace(
            video_delay_frames=None,
            episode_data_index={"from": torch.tensor([0]), "to": torch.tensor([2])},
            hf_dataset=types.SimpleNamespace(
                files=["gs://bucket/data/chunk-000/episode_000000.parquet"],
                read_episode_columns=read_episode_columns,
                read_episode_columns_uncached=read_episode_columns,
            ),
        )
    ]
    dataset._episode_boundaries = [np.array([[0, 2]], dtype=np.int64)]

    episodes = list(dataset.iter_episodes_for_norm_stats_one_leaf(0))

    assert read_calls == [(0, ["observation.state", "action"])]
    assert len(episodes) == 1
    np.testing.assert_array_equal(episodes[0][0], state)
    np.testing.assert_array_equal(episodes[0][1], action)


@pytest.mark.parametrize("mapped", [False, True])
def test_standalone_norm_stats_match_unified_training_space(mapped):
    native = np.zeros((2, 16), dtype=np.float32)
    native[:, :3] = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    native[:, 8:11] = [[-0.1, -0.2, 0.3], [-0.4, -0.5, 0.6]]
    # The xArm loader projects its rotations to xyzw and keeps grippers in device units.
    native[:, [6, 14]] = 1.0
    openings = np.array([[0.0, 1.0], [0.25, 0.75]], dtype=np.float32)
    native[:, [7, 15]] = 80.0 + openings * (843.0 - 80.0)
    dataset = lerobot_rl_dataset.BaseLeRobotRlDataset.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec(name="gcs", repo_id="org/gcs", weight=1.0)]
    dataset._handles = [
        types.SimpleNamespace(
            video_delay_frames=None,
            hf_dataset=types.SimpleNamespace(
                files=["gs://bucket/data/chunk-000/episode_000000.parquet"],
                read_episode_columns=lambda _index, _columns: {"observation.state": native, "action": native},
                read_episode_columns_uncached=lambda _index, _columns: {"observation.state": native, "action": native},
            ),
        )
    ]
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._dataset_fps = [30.0]
    dataset._episode_boundaries = [np.array([[0, 2]], dtype=np.int64)]
    dataset._unified_state_mapping = unified_spaces.XARM_REAL_STATE_TO_BIMANUAL_EEF_16D if mapped else None
    dataset._unified_action_space_mapping = unified_spaces.XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D if mapped else None
    dataset._action_chunk_mapping = dataset._unified_action_space_mapping
    [(state, actions)] = list(dataset.iter_episodes_for_norm_stats())
    if mapped:
        assert actions.shape == (2, 20)
        np.testing.assert_allclose(state[:, :6], native[:, [0, 1, 2, 8, 9, 10]])
        np.testing.assert_allclose(actions[:, :6], state[:, :6])
        np.testing.assert_array_equal(state[:, 14:16], openings)
        np.testing.assert_array_equal(actions[:, 18:20], openings)
        for action_start, state_start in ((6, 6), (12, 10)):
            np.testing.assert_allclose(
                actions[:, action_start : action_start + 6],
                unified_spaces.quat_xyzw_to_rot6d_np(state[:, state_start : state_start + 4]),
                atol=1e-6,
            )
    else:
        np.testing.assert_array_equal(state, native)
        np.testing.assert_array_equal(actions, native)
    [(leaf_state, leaf_actions)] = list(dataset.iter_episodes_for_norm_stats_one_leaf(0))
    np.testing.assert_array_equal(leaf_state, native)
    np.testing.assert_array_equal(leaf_actions, native)


def test_molmo_shifted_terminal_boundary_prevents_post_success_bootstrap():
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._episode_boundaries = [np.array([[0, 300]], dtype=np.int64)]
    dataset._dataset_fps = [30.0]
    dataset._terminal_offset_seconds = 4.0
    dataset._episode_terminal_frames = [None]
    dataset._terminal_frame_by_ds = [None]
    dataset._action_chunk_size = 30

    assert dataset.transition_has_successor(0, 149)
    assert not dataset.transition_has_successor(0, 150)


def test_molmo_shifted_terminal_boundary_emits_terminal_reward_without_truncation():
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._episode_boundaries = [np.array([[0, 300]], dtype=np.int64)]
    dataset._dataset_fps = [30.0]
    dataset._terminal_offset_seconds = 4.0
    dataset._episode_terminal_frames = [None]
    dataset._terminal_frame_by_ds = [None]
    dataset._action_chunk_size = 30
    dataset._discount = 1.0
    dataset._reward_scale = 1.0
    dataset._reward_bias = 0.0
    dataset._uses_fabricated_sparse_reward = [True]

    reward, termination, truncation = dataset._compute_rl_fields({}, local_idx=150, ds_idx=0)

    assert reward == 1.0
    assert termination
    assert not truncation


def _molmo_dataset_with_episode_terminal_frames(
    terminal_by_episode_index: dict[int, tuple[int, int]],
) -> molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset:
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._episode_boundaries = [np.array([[0, 100], [100, 300]], dtype=np.int64)]
    dataset._dataset_fps = [30.0]
    dataset._terminal_offset_seconds = 4.0
    dataset._episode_terminal_frames = [terminal_by_episode_index]
    dataset._terminal_frame_by_ds = [None]
    dataset._handles = [types.SimpleNamespace(meta=types.SimpleNamespace(episodes={7: {}, 9: {}}))]
    dataset._action_chunk_size = 30
    dataset._discount = 1.0
    dataset._reward_scale = 1.0
    dataset._reward_bias = 0.0
    dataset._uses_fabricated_sparse_reward = [True]
    dataset._skip_subtask_instructions = frozenset()
    dataset._keep_subtask_instructions = frozenset()
    return dataset


def test_molmo_episode_terminal_frames_override_the_uniform_offset():
    dataset = _molmo_dataset_with_episode_terminal_frames({7: (60, 100), 9: (150, 200)})
    handle = types.SimpleNamespace(hf_dataset=[None] * 300)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)

    rewards, dones = dataset._reward_and_done_per_frame(handle, ds_idx=0)
    keep = dataset._filter_global_index(handle, spec, ds_idx=0)

    np.testing.assert_array_equal(np.flatnonzero(rewards), [60, 250])
    np.testing.assert_array_equal(np.flatnonzero(dones), [60, 250])
    np.testing.assert_array_equal(np.flatnonzero(~keep), np.r_[61:100, 251:300])
    assert dataset.transition_has_successor(0, 30)
    assert not dataset.transition_has_successor(0, 31)
    np.testing.assert_array_equal(dataset._transition_end_indices(0, np.array([0, 99, 100, 299])), [61, 61, 251, 251])
    reward, termination, truncation = dataset._compute_rl_fields({}, local_idx=221, ds_idx=0)
    assert reward == 1.0
    assert termination
    assert not truncation


def test_molmo_episode_terminal_frame_minus_one_excludes_the_episode():
    dataset = _molmo_dataset_with_episode_terminal_frames({7: (-1, 100), 9: (150, 200)})
    handle = types.SimpleNamespace(hf_dataset=[None] * 300)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)

    rewards, dones = dataset._reward_and_done_per_frame(handle, ds_idx=0)
    keep = dataset._filter_global_index(handle, spec, ds_idx=0)

    np.testing.assert_array_equal(np.flatnonzero(rewards), [250])
    np.testing.assert_array_equal(np.flatnonzero(dones), [250])
    assert not keep[:100].any()
    assert keep[100:251].all()
    assert not dataset.transition_has_successor(0, 0)


def test_molmo_episode_terminal_frames_reject_length_mismatch_and_missing_episodes():
    with pytest.raises(ValueError, match="lists 99 frames"):
        _molmo_dataset_with_episode_terminal_frames({7: (60, 99), 9: (150, 200)})._terminal_frames(0)
    with pytest.raises(ValueError, match="no entry for episode 9"):
        _molmo_dataset_with_episode_terminal_frames({7: (60, 100)})._terminal_frames(0)
    with pytest.raises(ValueError, match="outside its 200 frames"):
        _molmo_dataset_with_episode_terminal_frames({7: (60, 100), 9: (200, 200)})._terminal_frames(0)
    with pytest.raises(ValueError, match="outside its 100 frames"):
        _molmo_dataset_with_episode_terminal_frames({7: (-2, 100), 9: (150, 200)})._terminal_frames(0)


def test_molmo_abc_mount_calibration_is_cached_per_episode(monkeypatch):
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._calibrate_mount_from_ee_pose = True
    dataset._calibrates_per_episode = True
    dataset._gripper_type_by_episode = None
    dataset._eef_calibration_by_episode = {}
    dataset._forward_kinematics = object()
    inferred = []

    def infer(joints, ee_pose, fk):
        inferred.append((joints.copy(), ee_pose.copy(), fk))
        return types.SimpleNamespace(episode_marker=float(joints[0]))

    monkeypatch.setattr(molmo_yam_lerobot_dataset.yam_kinematics, "infer_abc_eef_calibration", infer)
    first_frame = {
        "episode_index": 17,
        "observation.state": np.arange(28, dtype=np.float32).reshape(2, 14),
        "observation.ee_pose": np.arange(32, dtype=np.float32),
    }

    first = dataset._calibration_for_frame(first_frame, ds_idx=3)
    cached = dataset._calibration_for_frame(
        {
            "episode_index": 17,
            "observation.state": np.full((2, 14), 99.0, dtype=np.float32),
            "observation.ee_pose": np.full(32, 99.0, dtype=np.float32),
        },
        ds_idx=3,
    )
    second_episode = dataset._calibration_for_frame(
        {
            "episode_index": 18,
            "observation.state": np.full((2, 14), 7.0, dtype=np.float32),
            "observation.ee_pose": np.full(32, 8.0, dtype=np.float32),
        },
        ds_idx=3,
    )

    assert first is cached
    assert first.episode_marker == 0.0
    assert second_episode.episode_marker == 7.0
    assert len(inferred) == 2
    np.testing.assert_array_equal(inferred[0][0], np.arange(14, dtype=np.float32))
    np.testing.assert_array_equal(inferred[0][1], np.arange(32, dtype=np.float32))


def test_molmo_abc_mount_calibration_reads_the_current_frame_under_an_action_history(monkeypatch):
    # The logged ee_pose is the current frame's, while two history rows start the state window three frames early.
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._calibrate_mount_from_ee_pose = True
    dataset._calibrates_per_episode = True
    dataset._gripper_type_by_episode = None
    dataset._eef_calibration_by_episode = {}
    dataset._forward_kinematics = object()
    dataset._action_history_steps = 2
    dataset._action_fps = None
    dataset._dataset_fps = [30.0]
    inferred_joints = []

    def infer(joints, ee_pose, fk):
        del ee_pose, fk
        inferred_joints.append(joints.copy())
        return object()

    monkeypatch.setattr(molmo_yam_lerobot_dataset.yam_kinematics, "infer_abc_eef_calibration", infer)
    state = np.arange(84, dtype=np.float32).reshape(6, 14)
    dataset._calibration_for_frame(
        {"episode_index": 3, "observation.state": state, "observation.ee_pose": np.zeros(32, dtype=np.float32)},
        ds_idx=0,
    )
    np.testing.assert_array_equal(inferred_joints[0], state[3])


def test_molmo_abc_mount_calibration_reads_the_current_frame_under_state_and_action_histories(monkeypatch):
    # The window leads with two state-history rows, then the three rows that an action history of two steps starts
    # the windows early by, so the current frame is its sixth row.
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._calibrate_mount_from_ee_pose = True
    dataset._calibrates_per_episode = True
    dataset._gripper_type_by_episode = None
    dataset._eef_calibration_by_episode = {}
    dataset._forward_kinematics = object()
    dataset._state_history_lag_seconds = (0.1, 0.2)
    dataset._action_history_steps = 2
    dataset._action_fps = None
    dataset._dataset_fps = [30.0]
    inferred_joints = []

    def infer(joints, ee_pose, fk):
        del ee_pose, fk
        inferred_joints.append(joints.copy())
        return object()

    monkeypatch.setattr(molmo_yam_lerobot_dataset.yam_kinematics, "infer_abc_eef_calibration", infer)
    state = np.arange(112, dtype=np.float32).reshape(8, 14)
    dataset._calibration_for_frame(
        {"episode_index": 3, "observation.state": state, "observation.ee_pose": np.zeros(32, dtype=np.float32)},
        ds_idx=0,
    )
    np.testing.assert_array_equal(inferred_joints[0], state[5])


def test_molmo_abc_norm_stats_projects_state_and_action_with_one_episode_calibration(monkeypatch):
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._calibrate_mount_from_ee_pose = True
    dataset._calibrates_per_episode = True
    dataset._gripper_type_by_episode = None
    dataset._forward_kinematics = object()
    calibration = object()
    projected = []

    monkeypatch.setattr(
        molmo_yam_lerobot_dataset.yam_kinematics,
        "infer_abc_eef_calibration",
        lambda joints, ee_pose, fk: calibration,
    )
    dataset._project_joints = lambda values, used_calibration: projected.append(used_calibration) or values + 1.0
    raw_episode = {
        "observation.state": np.zeros((3, 14), dtype=np.float32),
        "action": np.ones((3, 14), dtype=np.float32),
        "observation.ee_pose": np.zeros((3, 32), dtype=np.float32),
    }

    state, action = dataset._convert_episode(raw_episode, ds_idx=4)

    assert projected == [calibration, calibration]
    np.testing.assert_array_equal(state, np.ones((3, 14), dtype=np.float32))
    np.testing.assert_array_equal(action, np.full((3, 14), 2.0, dtype=np.float32))
    assert dataset._norm_stats_extra_columns() == ("observation.ee_pose",)


# Per loader, the right base's y offset from the left arm's and the grasp point's distance along the flange:
_YAM_LOADER_RIGS = [
    (molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset, -0.50, 0.1347),
    (abc_lerobot_dataset.AbcLeRobotDataset, -0.62, 0.1347),
]


def _yam_loader_without_per_episode_calibration(dataset_class) -> molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset:
    dataset = object.__new__(dataset_class)
    dataset._apply_forward_kinematics = True
    dataset._forward_kinematics = yam_kinematics.YamForwardKinematics()
    dataset._calibrate_mount_from_ee_pose = False
    dataset._gripper_type_by_episode = None
    return dataset


@pytest.mark.parametrize(("dataset_class", "right_base_y", "grasp_offset"), _YAM_LOADER_RIGS)
def test_yam_loaders_project_joints_with_their_rigs_calibration(dataset_class, right_base_y, grasp_offset):
    dataset = _yam_loader_without_per_episode_calibration(dataset_class)
    joints = np.array(
        [0.17, 1.11, 0.82, -0.63, 0.31, -0.22, 0.42, -0.08, 1.24, 0.91, -0.47, -0.28, 0.19, 0.73], dtype=np.float32
    )
    rig = yam_kinematics.YamEefCalibration(
        right_base_position=np.array([0.0, right_base_y, 0.0]),
        grasp_point_in_flange=np.array([0.0, 0.0, grasp_offset]),
    )

    projected = dataset._project_joints(joints)

    np.testing.assert_allclose(
        projected, yam_kinematics.joints_to_bimanual_eef(joints, dataset._forward_kinematics, rig), atol=1e-6
    )


@pytest.mark.parametrize(("dataset_class", "right_base_y", "grasp_offset"), _YAM_LOADER_RIGS)
def test_yam_loaders_keep_their_rigs_arm_spacing_when_gripper_types_set_the_grasp_point(
    dataset_class, right_base_y, grasp_offset
):
    dataset = _yam_loader_without_per_episode_calibration(dataset_class)
    dataset._gripper_type_by_episode = {7: "crank"}

    calibration = dataset._episode_calibration({"episode_index": np.array([7])})

    np.testing.assert_array_equal(calibration.right_base_position, np.array([0.0, right_base_y, 0.0]))
    np.testing.assert_array_equal(calibration.grasp_point_in_flange, yam_kinematics.YAM_GRASP_POINT_IN_FLANGE["crank"])


def test_per_episode_gripper_types_cannot_replace_a_custom_grasp_point():
    dataset = _yam_loader_without_per_episode_calibration(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._default_eef_calibration = dataclasses.replace(
        yam_kinematics.MOLMO_YAM_EEF_CALIBRATION, grasp_point_in_flange=np.array([0.0, 0.0, 0.14])
    )
    dataset._gripper_type_by_episode = {7: "linear"}

    with pytest.raises(ValueError, match="custom grasp point"):
        dataset._episode_calibration({"episode_index": np.array([7])})


def test_molmo_rig_calibration_moves_only_the_right_base_to_the_given_spacing():
    default = molmo_yam_lerobot_dataset.yam_kinematics.MOLMO_YAM_EEF_CALIBRATION

    wider = molmo_yam_lerobot_dataset.rig_calibration(default, 0.782)

    assert molmo_yam_lerobot_dataset.rig_calibration(default, None) is default
    np.testing.assert_allclose(wider.right_base_position, (0.0, -0.782, 0.0))
    np.testing.assert_array_equal(wider.grasp_point_in_flange, default.grasp_point_in_flange)


def test_molmo_loader_projects_with_its_rig_calibration():
    yam_kinematics = molmo_yam_lerobot_dataset.yam_kinematics
    forward_kinematics = yam_kinematics.YamForwardKinematics()
    default = yam_kinematics.MOLMO_YAM_EEF_CALIBRATION
    wider = molmo_yam_lerobot_dataset.rig_calibration(default, 0.782)
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._apply_forward_kinematics = True
    dataset._forward_kinematics = forward_kinematics
    dataset._rig_calibration = wider
    dataset._calibrate_mount_from_ee_pose = False
    dataset._gripper_type_by_episode = None
    joints = np.random.default_rng(0).uniform(-0.5, 0.5, size=(3, 14)).astype(np.float32)

    projected = dataset._project_joints(joints)
    default_projected = yam_kinematics.joints_to_bimanual_eef(joints, forward_kinematics, default)

    base_shift = wider.right_base_position - default.right_base_position
    np.testing.assert_allclose(projected[:, :8], default_projected[:, :8], atol=1e-6)
    np.testing.assert_allclose(projected[:, 8:11] - default_projected[:, 8:11], np.tile(base_shift, (3, 1)), atol=1e-5)
    np.testing.assert_allclose(projected[:, 11:], default_projected[:, 11:], atol=1e-6)
    assert dataset._episode_calibration({}) is wider


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"right_base_spacing_m": 0.782}, "requires apply_forward_kinematics"),
        ({"right_base_spacing_m": -0.1, "apply_forward_kinematics": True}, "must be positive"),
        (
            {"right_base_spacing_m": 0.782, "apply_forward_kinematics": True, "calibrate_mount_from_ee_pose": True},
            "both set the rig's mount",
        ),
    ],
)
def test_molmo_loader_rejects_a_right_base_spacing_it_cannot_apply(kwargs, message):
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)

    with pytest.raises(ValueError, match=message):
        molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset([spec], action_chunk_size=10, **kwargs)


def test_molmo_joint_space_actions_project_only_the_state_and_reference_the_current_joints():
    dataset = _yam_loader_without_per_episode_calibration(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._calibrates_per_episode = False
    dataset._joint_space_actions = True
    sliced_windows = []

    def slice_windows(state, action, *, ds_idx):
        sliced_windows.append((state, action, ds_idx))
        return lerobot_rl_dataset.ExtractedTransition(
            current_state=state[-1], next_state=None, current_actions=action, next_actions=None
        )

    dataset._transition_from_projected_windows = slice_windows
    rng = np.random.default_rng(0)
    # Two state-history rows, then the current frame.
    measured_joints = rng.uniform(-0.5, 0.5, size=(3, 14)).astype(np.float32)
    commanded_joints = rng.uniform(-0.5, 0.5, size=(5, 14)).astype(np.float32)

    transition = dataset._extract_state_and_actions(
        {"observation.state": measured_joints, "action": commanded_joints}, ds_idx=2
    )

    projected = yam_kinematics.joints_to_bimanual_eef(
        measured_joints, dataset._forward_kinematics, yam_kinematics.MOLMO_YAM_EEF_CALIBRATION
    )
    np.testing.assert_allclose(transition.current_state, projected[-1], atol=1e-6)
    np.testing.assert_array_equal(transition.current_actions, commanded_joints)
    np.testing.assert_array_equal(transition.chunk_delta_reference, measured_joints[-1])
    assert [ds_idx for _, _, ds_idx in sliced_windows] == [2, 2]


def test_molmo_joint_space_actions_norm_stats_stream_the_joints_as_the_state():
    dataset = _yam_loader_without_per_episode_calibration(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._calibrates_per_episode = False
    dataset._joint_space_actions = True
    dataset._unified_state_mapping = unified_spaces.YAM_JOINT_STATE_IDENTITY
    dataset._action_chunk_mapping = unified_spaces.YAM_JOINT_ACTION_IDENTITY
    measured_joints = np.full((3, 14), 0.25, dtype=np.float32)
    commanded_joints = np.full((3, 14), 0.5, dtype=np.float32)

    state, action = dataset._convert_episode(
        {"observation.state": measured_joints, "action": commanded_joints}, ds_idx=0
    )

    np.testing.assert_array_equal(state, measured_joints)
    np.testing.assert_array_equal(action, commanded_joints)
    assert dataset.norm_stats_state_mapping is unified_spaces.YAM_JOINT_ACTION_IDENTITY


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "requires apply_forward_kinematics"),
        ({"apply_forward_kinematics": True, "rl_mode": True}, "successor chunk"),
        ({"apply_forward_kinematics": True, "achieved_actions": True}, "achieved actions"),
        ({"apply_forward_kinematics": True, "action_fps": 15.0}, "action_fps"),
    ],
)
def test_molmo_loader_rejects_joint_space_actions_it_cannot_reference(kwargs, message):
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)

    with pytest.raises(ValueError, match=message):
        molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset(
            [spec], action_chunk_size=10, joint_space_actions=True, **kwargs
        )


def test_molmo_training_and_trajectory_filters_match_for_annotated_prompts():
    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._episode_boundaries = [np.array([[0, 5], [5, 10]], dtype=np.int64)]
    dataset._dataset_fps = [1.0]
    dataset._terminal_offset_seconds = 2.0
    dataset._episode_terminal_frames = [None]
    dataset._terminal_frame_by_ds = [None]
    dataset._skip_subtask_instructions = frozenset({"skip"})
    dataset._keep_subtask_instructions = frozenset()
    dataset._annotated_prompts = [{10: "skip", 20: "keep"}]
    dataset._prompt_overrides = {}
    dataset._episode_field_indices_by_ds = [None]
    dataset._blocked_task_indices_by_ds = [None]
    dataset._trajectory_task_indices_cache = None
    handle = types.SimpleNamespace(
        hf_dataset=[None] * 10,
        meta=types.SimpleNamespace(episodes={10: {}, 20: {}}),
    )
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)

    keep = dataset._filter_global_index(handle, spec, ds_idx=0)

    np.testing.assert_array_equal(keep, [False] * 5 + [True, True, True, False, False])
    assert not dataset._should_include_in_trajectory(ds_idx=0, local_idx=1)
    assert dataset._should_include_in_trajectory(ds_idx=0, local_idx=6)
    assert not dataset._should_include_in_trajectory(ds_idx=0, local_idx=8)


def test_molmo_training_and_trajectory_filters_match_for_base_prompts():
    class _HfDataset:
        def __len__(self):
            return 3

        def read_episode_columns(self, episode_position, columns):
            assert episode_position == 0
            assert columns == ["task_index"]
            return {"task_index": np.array([0, 1, 0], dtype=np.int64)}

        read_episode_columns_uncached = read_episode_columns

    dataset = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    dataset._episode_boundaries = [np.array([[0, 3]], dtype=np.int64)]
    dataset._dataset_fps = [1.0]
    dataset._terminal_offset_seconds = 0.0
    dataset._episode_terminal_frames = [None]
    dataset._terminal_frame_by_ds = [None]
    dataset._skip_subtask_instructions = frozenset({"skip"})
    dataset._keep_subtask_instructions = frozenset()
    dataset._annotated_prompts = [None]
    dataset._prompt_overrides = {}
    dataset._episode_field_indices_by_ds = [None]
    dataset._blocked_task_indices_by_ds = [None]
    dataset._trajectory_task_indices_cache = None
    handle = types.SimpleNamespace(
        hf_dataset=_HfDataset(),
        meta=types.SimpleNamespace(tasks={0: "keep", 1: "skip"}),
    )
    dataset._handles = [handle]
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)

    keep = dataset._filter_global_index(handle, spec, ds_idx=0)

    np.testing.assert_array_equal(keep, [True, False, True])
    assert dataset._should_include_in_trajectory(ds_idx=0, local_idx=0)
    assert not dataset._should_include_in_trajectory(ds_idx=0, local_idx=1)


def test_read_sorted_episode_indices_maps_positional_rank_to_field(tmp_path):
    """A gappy episode_index (ABC-130k style) yields the sorted field-index list used as the rank→field map.

    Positional rank ``r`` (the space of ``keep_episode_indices``) backs the
    parquet named for field index ``result[r]``. For a contiguous dataset this is the identity; here the
    gaps make it non-trivial, so the loader must resolve each kept episode to the file it actually reads.
    """
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    # Out-of-order, gappy field indices (some episodes failed to convert).
    field_indices = [7, 0, 82598, 3]
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps({"episode_index": field_index, "length": 10}) for field_index in field_indices)
    )

    result = lerobot_rl_dataset.read_sorted_episode_indices(str(tmp_path))

    assert result == [0, 3, 7, 82598]
    # Non-identity mapping: positional rank 2 → field 7, rank 3 → field 82598.
    assert result[2] == 7
    assert result[3] == 82598


def test_read_sorted_episode_indices_reads_v3_parquet_metadata(tmp_path):
    meta_dir = tmp_path / "meta" / "episodes" / "chunk-000"
    meta_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [17, 2, 9],
                "data/chunk_index": [0, 0, 1],
                "data/file_index": [3, 3, 0],
            }
        ),
        meta_dir / "file-000.parquet",
    )

    result = lerobot_rl_dataset.read_sorted_episode_indices(str(tmp_path))

    assert result == [2, 9, 17]


def test_read_sorted_episode_indices_missing_meta_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        lerobot_rl_dataset.read_sorted_episode_indices(str(tmp_path))


def _base_for_unit_tests(
    *, action_chunk_size: int = 4, discount: float = 0.9, reward_scale: float = 1.0, reward_bias: float = 0.0
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    ds = lerobot_rl_dataset.BaseLeRobotRlDataset.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    ds._action_chunk_size = action_chunk_size
    ds._video_conditioning_action_horizon = None
    ds._discount = discount
    ds._reward_scale = reward_scale
    ds._reward_bias = reward_bias
    ds._uses_fabricated_sparse_reward = [False]
    ds._episode_boundaries = [np.array([[0, 1_000_000]], dtype=np.int64)]
    return ds


def test_compose_image_view_shape_and_normalize_minus_one_one():
    # LeRobot delivers per-camera stacks as torch float32 [T, 3, H, W] in [0, 1]
    # (see `_compose_image_view`'s docstring).
    cams = {f"cam_{i}": torch.zeros((3, 3, 32, 32), dtype=torch.float32) for i in range(3)}
    cams["cam_0"][:] = 1.0  # top half should be 1.0 after [-1, 1] normalization
    view_cfg = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("cam_0", "cam_1", "cam_2"),
        composite_height=16,
        composite_width=16,
        offsets=(0.0, 0.1, 0.2),
        normalize_to="minus_one_one",
    )
    out = lerobot_composite_video.compose_image_view(cams, view_cfg)
    assert out.shape == (3, 3, 16, 16)
    # Top half (rows 0..7): cam_0 = 1.0 → 1.0 * 2 - 1 = 1.0
    np.testing.assert_allclose(out[:, :, :8, :].mean(), 1.0, atol=1e-5)
    # Bottom half: cam_1/cam_2 = 0.0 → 0.0 * 2 - 1 = -1.0
    np.testing.assert_allclose(out[:, :, 8:, :].mean(), -1.0, atol=1e-5)


def test_row_tile_layout_gives_every_camera_an_equal_four_by_three_tile():
    cams = {
        name: torch.full((1, 3, 480, 640), fill, dtype=torch.float32)
        for name, fill in (("top", 0.2), ("left", 0.5), ("right", 0.9))
    }
    view_cfg = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("top", "left", "right"),
        composite_height=192,
        composite_width=768,
        offsets=(0.0,),
        normalize_to="unit",
        tile_layout="row",
    )
    composite = lerobot_composite_video.compose_image_view(cams, view_cfg)
    assert composite.shape == (3, 1, 192, 768)

    for camera_index, expected_fill in enumerate((0.2, 0.5, 0.9)):
        tile = composite[:, 0, :, 256 * camera_index : 256 * (camera_index + 1)]
        np.testing.assert_allclose(tile, expected_fill, atol=1 / 255)


def test_row_tile_layout_requires_a_width_divisible_by_three():
    with pytest.raises(ValueError, match="divisible by 3"):
        image_view_config.ImageViewConfig(
            output_key="observation_video",
            camera_layout=("top", "left", "right"),
            composite_height=192,
            composite_width=640,
            offsets=(0.0,),
            tile_layout="row",
        )


@pytest.mark.parametrize(
    ("reader", "edge_window"),
    [
        (human_1m_lerobot_dataset.Human1mLeRobotDataset, (-3, 4)),
        (realsource_lerobot_dataset.RealSourceLeRobotDataset, (-3, 4)),
        (robomind2_lerobot_dataset.RoboMind2LeRobotDataset, (-3, 4)),
        (hifi_umi_lerobot_dataset.HifiUmiLeRobotDataset, (-2, 3)),
        (hy_embodied_lerobot_dataset.HyEmbodiedLeRobotDataset, (-2, 3)),
    ],
)
@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_read_window_preserves_frame_boundary_membership(reader, edge_window, fps):
    dataset = object.__new__(reader)
    dataset._dataset_fps = [fps]
    dataset._image_views = ()
    # Half a microframe beyond an integer distinguishes readers with rounding tolerance.
    for excess, expected in [(0.0, (-2, 3)), (5e-7, edge_window), (2e-6, (-3, 4))]:
        offsets = [(-2 - excess) / fps, (3 + excess) / fps]
        if reader is hy_embodied_lerobot_dataset.HyEmbodiedLeRobotDataset:
            dataset._window_offsets_by_fps = {fps: (offsets, [], [])}
            handle = types.SimpleNamespace(delta_timestamps={"unrelated": [-5.0, 5.0]})
        else:
            handle = types.SimpleNamespace(delta_timestamps={"state": offsets[:1], "action": offsets[1:]})
        assert dataset._read_window(handle, 0) == expected


@pytest.mark.parametrize("include_images", [True, False])
@pytest.mark.parametrize(
    "dataset_class",
    [
        robomind2_lerobot_dataset.RoboMind2LeRobotDataset,
        realsource_lerobot_dataset.RealSourceLeRobotDataset,
        fineart_lerobot_dataset.FineArtLeRobotDataset,
        hifi_umi_lerobot_dataset.HifiUmiLeRobotDataset,
        human_1m_lerobot_dataset.Human1mLeRobotDataset,
        hy_embodied_lerobot_dataset.HyEmbodiedLeRobotDataset,
    ],
)
def test_start_filter_window_covers_the_image_views_without_decoding_images(dataset_class, include_images):
    """The eligibility precompute builds loaders without images; its start filters must still see the frames the
    image views read in training."""
    fps = 30.0
    action_offsets = [index / fps for index in range(31)]
    dataset = object.__new__(dataset_class)
    dataset._action_chunk_size = 30
    dataset._rl_mode = False
    dataset._include_images = include_images
    dataset._dataset_fps = [fps]
    dataset._image_views = tuple(
        image_view_config.ImageViewConfig(
            output_key=output_key,
            camera_layout=("cam_0", "cam_1", "cam_2"),
            composite_height=16,
            composite_width=16,
            offsets=offsets,
        )
        for output_key, offsets in (("observation_video", (-1.5, -0.75, 0.0)), ("prediction_video", (1.5, 3.0)))
    )
    handle = types.SimpleNamespace(delta_timestamps={"action": action_offsets})

    if dataset_class is hy_embodied_lerobot_dataset.HyEmbodiedLeRobotDataset:
        dataset._window_offsets_by_fps = {fps: (action_offsets.copy(), [], [])}
    if dataset_class is fineart_lerobot_dataset.FineArtLeRobotDataset:
        assert dataset._image_lookback_frames(0) == 45
    else:
        assert dataset._read_window(handle, 0) == (-45, 90)


def test_image_views_require_same_camera_set():
    ds = _base_for_unit_tests()
    ds._image_views = (
        image_view_config.ImageViewConfig(
            output_key="observation_video",
            camera_layout=("cam_0", "cam_1", "cam_2"),
            composite_height=16,
            composite_width=16,
            offsets=(0.0,),
            normalize_to="unit",
        ),
        image_view_config.ImageViewConfig(
            output_key="prediction_video",
            camera_layout=("cam_0", "cam_1", "cam_3"),
            composite_height=16,
            composite_width=16,
            offsets=(0.25,),
            normalize_to="unit",
        ),
    )
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)

    with pytest.raises(ValueError, match="must use the same camera set"):
        ds._image_view_camera_layout(spec)


def test_compute_rl_fields_scalar_dense_rewards_with_termination_mask():
    ds = _base_for_unit_tests(action_chunk_size=4, discount=1.0, reward_scale=1.0, reward_bias=0.0)
    raw = {
        "reward": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "termination": np.array([False, True, False, False], dtype=bool),
        "truncation": np.array([False, False, False, False], dtype=bool),
    }
    chunk_r, term, trunc = ds._compute_rl_fields(raw, 0, 0)
    # Sum up to termination step: 0 + 1 = 1. Post-termination masked out.
    assert chunk_r == 1.0
    assert term is True
    assert trunc is False


def test_compute_rl_fields_discount_weights_applied():
    ds = _base_for_unit_tests(action_chunk_size=3, discount=0.5, reward_scale=1.0, reward_bias=0.0)
    raw = {
        "reward": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        "termination": np.array([False, False, False], dtype=bool),
        "truncation": np.array([False, False, False], dtype=bool),
    }
    chunk_r, _, _ = ds._compute_rl_fields(raw, 0, 0)
    # 1 * 1 + 1 * 0.5 + 1 * 0.25 = 1.75
    np.testing.assert_allclose(chunk_r, 1.75, atol=1e-6)


def test_compute_rl_fields_missing_columns_defaults_to_zero():
    ds = _base_for_unit_tests(action_chunk_size=3, discount=0.5, reward_bias=-1.0)
    raw: dict = {}
    chunk_r, term, trunc = ds._compute_rl_fields(raw, 0, 0)
    # reward = 0*scale + bias * (1 + 0.5 + 0.25) = -1.75
    np.testing.assert_allclose(chunk_r, -1.75, atol=1e-6)
    assert term is False
    assert trunc is False


def test_compute_rl_fields_fabricated_reward_matches_mc_terminal_semantics():
    ds = _base_for_unit_tests(action_chunk_size=3, discount=0.5)
    ds._uses_fabricated_sparse_reward = [True]
    ds._episode_boundaries = [np.array([[0, 5]], dtype=np.int64)]

    chunk_r, term, trunc = ds._compute_rl_fields({}, local_idx=2, ds_idx=0)

    np.testing.assert_allclose(chunk_r, 0.5**2)
    assert term
    assert not trunc


def test_dataset_preflight_rejects_nonterminal_episode_boundary():
    ds = _base_for_unit_tests(action_chunk_size=3)
    ds._episode_boundaries = [np.array([[0, 3]], dtype=np.int64)]
    ds._uses_fabricated_sparse_reward = [False]

    def _reward_and_done(handle, ds_idx):
        del handle, ds_idx
        return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=bool)

    ds._reward_and_done_per_frame = _reward_and_done
    handle = types.SimpleNamespace(features={})
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)

    with pytest.raises(ValueError, match="reach a boundary without a terminal label"):
        ds._validate_no_truncated_transitions(handle, spec, 0, np.array([0], dtype=np.int64))


def test_assemble_frame_marks_truncated_value_target_invalid():
    h = 2
    raw = {
        "observation.state": np.zeros((2, 4), dtype=np.float32),
        "action": np.zeros((2 * h, 2), dtype=np.float32),
        "task": "stub task",
    }
    ds = _stub_dataset(
        rl_mode=True,
        action_chunk_size=h,
        episode_starts=[0],
        episode_ends=[3],
    )
    ds._datasets[0].mask_value_loss_on_truncation = True

    frame = ds._assemble_frame(raw, ds_idx=0, local_idx=2)

    assert frame["truncation"]
    assert not bool(frame["value_target_valid"])


# ---------------------------------------------------------------------------
# Frame assembly on a stubbed dataset
# ---------------------------------------------------------------------------


class _IdentityActionSpaceMapping(unified_spaces.ActionSpaceMapping):
    """Identity stand-in for a unified action-space mapping.

    These tests use matching source/unified dims, so the mapping is a no-op. Subclasses `ActionSpaceMapping` (skipping its dataclass init, which needs real specs) only so
    the stubbed attribute keeps its declared type.
    """

    def __init__(self) -> None:
        pass

    def apply_mapping_np(self, actions: np.ndarray) -> np.ndarray:
        return actions


def _stub_dataset(
    *,
    rl_mode: bool,
    action_chunk_size: int,
    episode_starts: list[int],
    episode_ends: list[int],
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    """Build a `__new__`-stubbed dataset with just enough state for `_assemble_frame`."""
    ds = lerobot_rl_dataset.BaseLeRobotRlDataset.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    ds._action_chunk_size = action_chunk_size
    ds._video_conditioning_action_horizon = None
    ds._discount = 1.0
    ds._reward_scale = 1.0
    ds._reward_bias = 0.0
    ds._rl_mode = rl_mode
    ds._achieved_actions = False
    ds._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub/repo", weight=1.0)]
    ds._dataset_fps = [30.0]
    ds._unified_action_space_mapping = _IdentityActionSpaceMapping()
    ds._action_chunk_mapping = _IdentityActionSpaceMapping()
    ds._unified_state_mapping = None
    ds._unified_action_mask = None
    ds._include_images = False
    ds._image_views = ()
    ds._image_obs_keys = ()
    ds._mc_returns = [None]
    ds._episode_boundaries = [np.stack([np.asarray(episode_starts), np.asarray(episode_ends)], axis=1).astype(np.int64)]
    ds._uses_fabricated_sparse_reward = [False]
    ds._handles = [types.SimpleNamespace(video_delay_frames=None)]
    return ds


@pytest.mark.parametrize("remaining", [1, 3, 4, 6, 7])
def test_episode_tail_padding_cannot_leak_actions_into_a_successor_or_video(remaining):
    """The current, successor and longer video windows all share the same source rows."""
    dataset = _stub_dataset(rl_mode=True, action_chunk_size=3, episode_starts=[0], episode_ends=[12])
    dataset._video_conditioning_action_horizon = 8
    raw_actions = np.arange(16, dtype=np.float32).reshape(8, 2)
    original = raw_actions.copy()
    raw_actions[remaining:] = -1000
    raw_actions.setflags(write=False)
    sample = dataset._assemble_frame(
        {"observation.state": np.zeros((2, 2), dtype=np.float32), "action": raw_actions, "task": "move"},
        ds_idx=0,
        local_idx=12 - remaining,
    )
    expected = np.pad(original[:remaining], ((0, 8 - remaining), (0, 0)), mode="edge")
    np.testing.assert_array_equal(sample["actions"], expected[:3])
    np.testing.assert_array_equal(sample["next_actions"], expected[3:6])
    np.testing.assert_array_equal(sample["video_conditioning_actions"], expected)
    np.testing.assert_array_equal(sample["action_is_pad"], np.arange(3) >= remaining)


def test_delayed_achieved_actions_pad_on_the_resampled_grid_at_episode_end():
    class Handle:
        video_delay_frames = np.array([2])

        def __getitem__(self, index):
            assert index == 11
            # The last video frame shows row 9. The native gather clamps every row after 11.
            rows = np.minimum(np.arange(9, 17, dtype=np.float32), 11)
            return {
                "observation.state": np.repeat(rows[:, None], 2, axis=1),
                "action": np.full((7, 2), -1.0, dtype=np.float32),
                "task": "reach",
            }

    dataset = _stub_dataset(rl_mode=True, action_chunk_size=3, episode_starts=[0], episode_ends=[12])
    dataset._handles = [Handle()]
    dataset._global_index = np.array([[0, 11]])
    dataset._dataset_fps = [10.0]
    dataset._action_fps = 12.0
    dataset._achieved_actions = True
    dataset._video_conditioning_action_horizon = 8
    dataset._unified_action_space_mapping = _linear_mapping_stub()
    dataset._unified_state_mapping = types.SimpleNamespace(
        source_spec=_TWO_LINEAR_DIMS, target_spec=_TWO_LINEAR_DIMS, apply_mapping_np=lambda state: state
    )

    sample = dataset[0]

    # Two 12 Hz steps fit before the final 10 Hz row. The third would interpolate into the clamped region.
    reached = [9 + 10 / 12, 9 + 20 / 12]
    expected = np.repeat(np.pad(reached, (0, 6), mode="edge")[:, None], 2, axis=1)
    assert sample["fps"] == 12.0
    np.testing.assert_array_equal(sample["observation"]["state"], [9, 9])
    np.testing.assert_array_equal(sample["next_observation"]["state"], [9, 9])
    np.testing.assert_array_equal(sample["action_is_pad"], [False, False, True])
    np.testing.assert_allclose(sample["actions"], expected[:3], rtol=1e-6)
    np.testing.assert_allclose(sample["next_actions"], expected[3:6], rtol=1e-6)
    np.testing.assert_allclose(sample["video_conditioning_actions"], expected, rtol=1e-6)
    assert sample["truncation"]
    assert not sample["termination"]


_CROP_CAMERAS = ("top", "left", "right")
_CROP_VIEW = image_view_config.ImageViewConfig(
    output_key="observation_video",
    camera_layout=_CROP_CAMERAS,
    composite_height=48,
    composite_width=192,
    offsets=(0.0,),
    tile_layout="row",
)


def _cropping_stub_dataset(
    camera_crop: image_view_config.CameraCropConfig | None,
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    ds = _stub_dataset(
        rl_mode=False,
        action_chunk_size=2,
        episode_starts=[0],
        episode_ends=[10],
    )
    ds._include_images = True
    ds._image_views = (_CROP_VIEW,)
    ds._camera_crop = camera_crop
    ds._composite_videos = lerobot_composite_video.CompositeVideoReader(image_views=(_CROP_VIEW,))
    return ds


def _crop_frame() -> dict[str, Any]:
    generator = torch.Generator().manual_seed(0)
    return {
        "observation.state": np.zeros((1, 4), dtype=np.float32),
        "action": np.zeros((2, 2), dtype=np.float32),
        "task": "stub task",
        **{f"observation.images.{camera}": torch.rand(1, 3, 60, 80, generator=generator) for camera in _CROP_CAMERAS},
    }


def _observation_video(
    ds: lerobot_rl_dataset.BaseLeRobotRlDataset, local_idx: int, *, trajectory_mode: bool = False
) -> np.ndarray:
    frame = ds._assemble_frame(_crop_frame(), ds_idx=0, local_idx=local_idx, trajectory_mode=trajectory_mode)
    return frame["observation_video"]


def test_camera_crop_uses_one_worker_draw_before_prompt_sampling(monkeypatch):
    config = image_view_config.CameraCropConfig(seed=3)
    dataset = _cropping_stub_dataset(config)
    raw = _crop_frame()
    reference = np.random.RandomState(42)
    visit_seed = int(reference.randint(np.iinfo(np.int64).max, dtype=np.int64))
    windows = lerobot_composite_video.sample_camera_crop_windows(config, "stub", 4, visit_seed)
    cameras = {camera: raw[f"observation.images.{camera}"] for camera in _CROP_CAMERAS}
    expected = lerobot_composite_video.compose_image_view(cameras, _CROP_VIEW, windows)

    monkeypatch.setattr(np.random, "randint", np.random.RandomState(42).randint)
    monkeypatch.setattr(dataset, "_resolve_prompt", lambda *_args: str(np.random.randint(1_000_000)))
    frame = dataset._assemble_frame(raw, ds_idx=0, local_idx=4)

    np.testing.assert_array_equal(frame["observation_video"], expected)
    assert frame["prompt"] == str(reference.randint(1_000_000))
    assert np.random.randint(1_000_000) == reference.randint(1_000_000)


def test_assemble_frame_crops_a_frame_anew_on_every_visit():
    cropping = _cropping_stub_dataset(image_view_config.CameraCropConfig(seed=3))

    np.random.seed(0)
    first_visit = _observation_video(cropping, local_idx=4)
    second_visit = _observation_video(cropping, local_idx=4)
    np.random.seed(0)
    replayed_first_visit = _observation_video(cropping, local_idx=4)

    assert not np.allclose(second_visit, first_visit)
    np.testing.assert_array_equal(replayed_first_visit, first_visit)
    assert not np.allclose(_observation_video(_cropping_stub_dataset(None), local_idx=4), first_visit)


def test_assemble_frame_crops_every_trajectory_frame_with_the_mean_window():
    cropping = _cropping_stub_dataset(image_view_config.CameraCropConfig())

    np.random.seed(0)
    first_frame = _observation_video(cropping, local_idx=4, trajectory_mode=True)
    np.random.seed(1)
    later_frame = _observation_video(cropping, local_idx=5, trajectory_mode=True)

    np.testing.assert_array_equal(later_frame, first_frame)
    assert not np.allclose(first_frame, _observation_video(_cropping_stub_dataset(None), local_idx=4))


def test_camera_crop_rejects_precomposed_specs():
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="precomposed", repo_id="stub/repo", weight=1.0, composite_videos_dir="/composites"
    )

    with pytest.raises(ValueError, match="read precomposed composite videos"):
        lerobot_rl_dataset.BaseLeRobotRlDataset(
            datasets=(spec,),
            action_chunk_size=1,
            image_views=(_CROP_VIEW,),
            camera_crop=image_view_config.CameraCropConfig(),
        )


def test_camera_crop_requires_image_views():
    with pytest.raises(ValueError, match="no image_views are configured"):
        lerobot_rl_dataset.BaseLeRobotRlDataset(
            datasets=(lerobot_rl_dataset.LeRobotDatasetSpec(name="per_camera", repo_id="stub/repo", weight=1.0),),
            action_chunk_size=1,
            camera_crop=image_view_config.CameraCropConfig(),
        )


def test_camera_crop_rejects_a_fixed_target_image_size():
    with pytest.raises(ValueError, match="target_image_size must be None"):
        lerobot_rl_dataset.BaseLeRobotRlDataset(
            datasets=(lerobot_rl_dataset.LeRobotDatasetSpec(name="per_camera", repo_id="stub/repo", weight=1.0),),
            action_chunk_size=1,
            image_views=(_CROP_VIEW,),
            camera_crop=image_view_config.CameraCropConfig(),
            target_image_size=(224, 224),
        )


def test_cropped_cameras_decode_at_their_display_aspect_and_their_slots_size(monkeypatch):
    camera_crop = image_view_config.CameraCropConfig(scale_ranges=((0.5, 1.0), (0.8, 1.0), (0.8, 1.0)))
    ds = _cropping_stub_dataset(camera_crop)
    ds._target_image_size = None
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="per_camera", repo_id="stub/repo", weight=1.0, root="/tmp/x")
    opened: dict = {}
    monkeypatch.setattr(_training_dataset, "FastLeRobotDataset", lambda **kwargs: opened.update(kwargs))

    ds._open_lerobot(spec)

    # 48x192 row tiles are 48x64: the top camera's tile-aspect box needs twice that, the wrists' 1.25x.
    assert opened["decode_resize_hw"] == {
        "observation.images.top": AspectPreservingDecodeSize(min_box_shape=(96, 128)),
        "observation.images.left": AspectPreservingDecodeSize(min_box_shape=(60, 80)),
        "observation.images.right": AspectPreservingDecodeSize(min_box_shape=(60, 80)),
    }
    assert opened["episode_display_shapes"] is None
    assert opened["select_video_keys"] == tuple(f"observation.images.{camera}" for camera in _CROP_CAMERAS)


def test_assemble_frame_skips_the_frame_aspect_camera_crop_in_trajectory_mode():
    cropping = _cropping_stub_dataset(image_view_config.CameraCropConfig(geometry="frame_aspect"))

    np.testing.assert_array_equal(
        _observation_video(cropping, local_idx=4, trajectory_mode=True),
        _observation_video(_cropping_stub_dataset(None), local_idx=4),
    )


def test_frame_aspect_cropped_cameras_decode_squeezed_to_their_slots_size(monkeypatch):
    camera_crop = image_view_config.CameraCropConfig(
        scale_ranges=((0.5, 1.0), (0.8, 1.0), (0.8, 1.0)), geometry="frame_aspect"
    )
    ds = _cropping_stub_dataset(camera_crop)
    ds._target_image_size = None
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="per_camera", repo_id="stub/repo", weight=1.0, root="/tmp/x")
    opened: dict = {}
    monkeypatch.setattr(_training_dataset, "FastLeRobotDataset", lambda **kwargs: opened.update(kwargs))

    ds._open_lerobot(spec)

    # 48x192 row tiles are 48x64: the top camera decodes at twice that, the wrists at 1.25x.
    assert opened["decode_resize_hw"] == {
        "observation.images.top": (96, 128),
        "observation.images.left": (60, 80),
        "observation.images.right": (60, 80),
    }
    assert opened["decode_resize_hw"] == {
        f"observation.images.{camera}": camera_crop.min_box_shape(slot, _CROP_VIEW.tile_shapes[slot])
        for slot, camera in enumerate(_CROP_CAMERAS)
    }
    assert opened["episode_display_shapes"] is None


# ---------------------------------------------------------------------------
# Motionless-clip filter (static_clip_episode_keep)
# ---------------------------------------------------------------------------


_STATIC_CLIP_SPEC = unified_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC


def _still_episode_actions(num_frames: int) -> np.ndarray:
    """A held-still episode in the unified 20D action space."""
    actions = np.zeros((num_frames, 20), dtype=np.float32)
    actions[:, 0:3] = (0.4, 0.1, 0.2)
    actions[:, 3:6] = (0.4, -0.1, 0.2)
    identity_6d = unified_spaces.quat_xyzw_to_rot6d_np(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    actions[:, 6:12] = identity_6d
    actions[:, 12:18] = identity_6d
    actions[:, 18:20] = 0.5
    return actions


class TestStaticClipEpisodeKeep:
    """Which start frames survive the motionless-chunk filter."""

    _CHUNK_FRAMES = 4
    _FILTER = lerobot_rl_dataset.StaticClipFilter()

    def _keep(self, actions: np.ndarray) -> np.ndarray:
        return lerobot_rl_dataset.static_clip_episode_keep(actions, _STATIC_CLIP_SPEC, self._FILTER, self._CHUNK_FRAMES)

    def test_held_still_episode_drops_every_start(self):
        assert not self._keep(_still_episode_actions(12)).any()

    def test_position_move_keeps_only_the_starts_whose_chunk_contains_it(self):
        actions = _still_episode_actions(12)
        actions[6:, 0] += 0.1
        # A start is kept when its chunk *spans* the move: starts 3..5 for a 4-frame chunk. A chunk
        # beginning at frame 6 sees only post-move frames, so it is motionless.
        np.testing.assert_array_equal(np.flatnonzero(self._keep(actions)), np.arange(3, 6))

    def test_gripper_change_alone_is_motion(self):
        actions = _still_episode_actions(12)
        actions[6:, 18] += 0.05
        np.testing.assert_array_equal(np.flatnonzero(self._keep(actions)), np.arange(3, 6))

    def test_orientation_change_alone_is_motion(self):
        actions = _still_episode_actions(12)
        from scipy.spatial.transform import Rotation

        actions[6:, 6:12] = unified_spaces.quat_xyzw_to_rot6d_np(
            Rotation.from_rotvec([0.0, 0.0, 0.1]).as_quat().astype(np.float32)
        )
        np.testing.assert_array_equal(np.flatnonzero(self._keep(actions)), np.arange(3, 6))

    def test_sub_threshold_jitter_is_not_motion(self):
        actions = _still_episode_actions(12)
        actions[6:, 0] += 0.0005
        assert not self._keep(actions).any()

    def test_non_orthonormal_6d_encoding_of_same_rotation_is_not_motion(self):
        actions = _still_episode_actions(12)
        actions[6:, 6:9] *= 2.0
        actions[6:, 9:12] += 0.5 * actions[6:, 6:9]
        assert not self._keep(actions).any()

    def test_final_start_is_motionless_because_its_chunk_clamps(self):
        num_frames = 12
        actions = _still_episode_actions(num_frames)
        actions[:, 0] += 0.1 * np.arange(num_frames)
        # Every chunk moves except the last start's, which clamps to the final frame throughout.
        keep = self._keep(actions)
        assert keep[: num_frames - 1].all()
        assert not keep[num_frames - 1]


@pytest.mark.parametrize(("joint_move", "kept"), [(0.03, True), (0.01, False)])
def test_static_clip_filter_bounds_arm_joint_blocks_by_the_joint_angle_threshold(joint_move, kept):
    spec = unified_spaces.YAM_JOINT_ACTION_SPEC
    actions = np.full((12, spec.total_dim), 0.5, dtype=np.float32)
    actions[6:, 9] += joint_move

    keep = lerobot_rl_dataset.static_clip_episode_keep(
        actions, spec, lerobot_rl_dataset.StaticClipFilter(), chunk_frames=4
    )

    np.testing.assert_array_equal(np.flatnonzero(keep), np.arange(3, 6) if kept else np.arange(0))


def test_yam_joint_identity_reads_the_commanded_action_column_unchanged():
    rng = np.random.default_rng(0)
    measured = rng.uniform(-1.0, 1.0, size=(3, 14)).astype(np.float32)
    commanded = measured + 0.05
    dataset = lerobot_rl_dataset.BaseLeRobotRlDataset.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec(name="yam", repo_id="org/yam", weight=1.0)]
    columns = {"observation.state": measured, "action": commanded}
    dataset._handles = [
        types.SimpleNamespace(
            video_delay_frames=None,
            hf_dataset=types.SimpleNamespace(
                files=["gs://bucket/data/chunk-000/episode_000000.parquet"],
                read_episode_columns=lambda _index, _columns: columns,
                read_episode_columns_uncached=lambda _index, _columns: columns,
            ),
        )
    ]
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._dataset_fps = [30.0]
    dataset._episode_boundaries = [np.array([[0, 3]], dtype=np.int64)]
    dataset._unified_state_mapping = unified_spaces.YAM_JOINT_STATE_IDENTITY
    dataset._unified_action_space_mapping = unified_spaces.YAM_JOINT_ACTION_IDENTITY
    dataset._action_chunk_mapping = dataset._unified_action_space_mapping

    [(state, actions)] = list(dataset.iter_episodes_for_norm_stats())

    np.testing.assert_array_equal(state, measured)
    np.testing.assert_array_equal(actions, commanded)


@pytest.mark.parametrize(
    ("threshold_kwargs", "message"),
    [
        ({"position_threshold_meters": -0.001}, "position_threshold_meters"),
        ({"gripper_threshold": 0.0}, "gripper_threshold"),
    ],
)
def test_static_clip_filter_rejects_nonpositive_thresholds(threshold_kwargs, message):
    with pytest.raises(ValueError, match=message):
        lerobot_rl_dataset.StaticClipFilter(**threshold_kwargs)


def test_static_clip_filter_ignores_unmapped_zero_filled_rotation_groups():
    actions = np.zeros((4, _STATIC_CLIP_SPEC.total_dim), dtype=np.float32)

    keep = lerobot_rl_dataset.static_clip_episode_keep(
        actions,
        _STATIC_CLIP_SPEC,
        lerobot_rl_dataset.StaticClipFilter(),
        chunk_frames=2,
        mapped_target_spans={(0, 3)},
    )

    assert not keep.any()


def test_static_clip_mask_matches_full_dataset_length_when_episode_boundaries_are_truncated():
    actions = _still_episode_actions(2)

    class _HfDataset:
        files: ClassVar[list[str]] = ["gs://bucket/episode-0.parquet"]

        def __len__(self):
            return 4

        def read_episode_columns(self, episode_index, columns):
            assert episode_index == 0
            assert columns == ["observation.state", "action"]
            return {"observation.state": actions, "action": actions}

        read_episode_columns_uncached = read_episode_columns

    mapping = types.SimpleNamespace(
        target_spec=_STATIC_CLIP_SPEC,
        dimension_mapping={
            dimension.name: (dimension.start_idx, dimension.end_idx) for dimension in _STATIC_CLIP_SPEC.dimensions
        },
        apply_mapping_np=lambda values: values,
    )
    dataset = object.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._static_clip_filter = lerobot_rl_dataset.StaticClipFilter()
    dataset._preselected_start_frames_by_dataset = None
    dataset._unified_action_space_mapping = mapping
    dataset._action_chunk_mapping = mapping
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._dataset_fps = [30.0]
    dataset._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec("stub", "stub/repo", 1.0)]
    dataset._handles = [types.SimpleNamespace(hf_dataset=_HfDataset(), video_delay_frames=None)]
    dataset._episode_boundaries = [np.array([[0, 2]], dtype=np.int64)]
    dataset._action_chunk_size = 2

    keep = dataset._build_static_clip_keep_mask(dataset._handles[0], dataset._datasets[0], 0)

    np.testing.assert_array_equal(keep, [False, False, True, True])


# ---------------------------------------------------------------------------
# Frame selection (_select_sampleable_frames)
# ---------------------------------------------------------------------------


class TestSelectSampleableFrames:
    """Episode, mask and stride filtering of the frames one dataset spec may sample."""

    # Two episodes: [0, 3) and [3, 6).
    _BOUNDARIES = np.array([[0, 3], [3, 6]], dtype=np.int64)

    def test_keeps_all_frames_without_filters(self):
        frames = lerobot_rl_dataset._select_sampleable_frames(
            self._BOUNDARIES,
            keep_episode_indices=None,
            keep_mask=None,
            start_stride=1,
            repo_id="stub/repo",
        )
        assert frames.tolist() == [0, 1, 2, 3, 4, 5]

    def test_keep_mask_drops_frames(self):
        keep_mask = np.array([True, True, True, False, False, False])
        frames = lerobot_rl_dataset._select_sampleable_frames(
            self._BOUNDARIES,
            keep_episode_indices=None,
            keep_mask=keep_mask,
            start_stride=1,
            repo_id="stub/repo",
        )
        assert frames.tolist() == [0, 1, 2]

    def test_keep_episode_indices_selects_episodes(self):
        frames = lerobot_rl_dataset._select_sampleable_frames(
            self._BOUNDARIES,
            keep_episode_indices={0},
            keep_mask=None,
            start_stride=1,
            repo_id="stub/repo",
        )
        assert frames.tolist() == [0, 1, 2]

    def test_mask_keeps_the_episode_relative_stride_across_skipped_episodes(self):
        # Episode 0 belongs to another host, episode 1 is too long, and episode 2 loses its first eligible frame.
        keep = np.ones(17, dtype=bool)
        keep[9] = False
        frames = lerobot_rl_dataset._select_sampleable_frames(
            np.array([[0, 3], [3, 9], [9, 14], [14, 17]], dtype=np.int64),
            keep_episode_indices={1, 2, 3},
            keep_mask=keep,
            start_stride=2,
            repo_id="stub/repo",
            max_episode_frames=5,
        )
        np.testing.assert_array_equal(frames, [11, 13, 14, 16])

    def test_stride_restricts_starts_to_grid(self):
        # stride 2 keeps episode-relative offsets 0 and 2 of each episode.
        frames = lerobot_rl_dataset._select_sampleable_frames(
            self._BOUNDARIES,
            keep_episode_indices=None,
            keep_mask=None,
            start_stride=2,
            repo_id="stub/repo",
        )
        # ep0 [0,3): offsets 0,2 → frames 0, 2. ep1 [3,6): offsets 0,2 → frames 3, 5.
        assert frames.tolist() == [0, 2, 3, 5]


class _SharedArrayStubDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    _shared_pickle_numeric_array_attrs: ClassVar[tuple[str, ...]] = ("_mc_returns", "_camera_motion_keep_by_ds")
    _shared_pickle_prompt_list_attrs: ClassVar[tuple[str, ...]] = ("_prompt_per_frame_by_ds",)


def _stub_shared_array_dataset() -> _SharedArrayStubDataset:
    ds = _SharedArrayStubDataset.__new__(_SharedArrayStubDataset)
    ds._handles = []
    ds._datasets = []
    ds._image_views = ()
    ds._composite_videos = lerobot_composite_video.CompositeVideoReader(image_views=())
    ds._shared_arrays = lerobot_shared_array.SharedArrayBacking()
    ds._worker_handles = None
    ds._global_index = np.array([[0, 1], [0, 4]], dtype=np.int32)
    ds._mc_returns = [np.arange(10, dtype=np.float32), None]
    ds._camera_motion_keep_by_ds = [None, np.array([True, False, True, True])]
    ds._prompt_per_frame_by_ds = [["pick", "pick", "place", ""] * 3, ["only one prompt"]]
    return ds


class TestSharedArrayPickle:
    def test_persistent_path_survives_dataset_exit_and_is_reused_by_pickle(self, tmp_path):
        ds = _stub_shared_array_dataset()
        backing_path = tmp_path / "persistent" / "arrays.bin"
        ds.set_persistent_shared_array_path(str(backing_path))

        clone = pickle.loads(pickle.dumps(ds))

        assert pathlib.Path(ds._shared_arrays.path) == backing_path
        assert backing_path.is_file()
        np.testing.assert_array_equal(np.asarray(clone._global_index), ds._global_index)

    def test_configured_directory_holds_the_single_worker_shared_mmap(self, tmp_path):
        ds = _stub_shared_array_dataset()
        ds._shared_arrays.directory = str(tmp_path / "boot-cache")

        clone = pickle.loads(pickle.dumps(ds))
        backing_path = pathlib.Path(ds._shared_arrays.path)

        assert backing_path.parent == tmp_path / "boot-cache"
        assert backing_path.is_file()
        np.testing.assert_array_equal(np.asarray(clone._global_index), ds._global_index)

    def test_configured_directory_preserves_minimum_free_space(self, tmp_path):
        ds = _stub_shared_array_dataset()
        ds._shared_arrays.directory = str(tmp_path)
        stats = os.statvfs(tmp_path)
        ds._shared_arrays.minimum_free_bytes = (stats.f_blocks + 1) * stats.f_frsize

        with pytest.raises(OSError, match="Shared-array backing needs") as error:
            ds.__getstate__()

        assert error.value.errno == errno.ENOSPC
        assert not list(tmp_path.glob("optimist_shared_arrays_*.bin"))

    def test_failed_persistent_materialization_preserves_existing_backing(self, tmp_path, monkeypatch):
        ds = _stub_shared_array_dataset()
        backing_path = tmp_path / "persistent" / "arrays.bin"
        backing_path.parent.mkdir()
        backing_path.write_bytes(b"previous-valid-cache")
        ds.set_persistent_shared_array_path(str(backing_path))
        checks = 0

        def fail_after_staging_write(_self, _directory, _additional_bytes):
            nonlocal checks
            checks += 1
            if checks == 2:
                raise OSError(errno.ENOSPC, "simulated post-write capacity loss")

        monkeypatch.setattr(lerobot_shared_array.SharedArrayBacking, "_require_free_space", fail_after_staging_write)

        with pytest.raises(OSError, match="simulated post-write capacity loss"):
            ds.__getstate__()

        assert backing_path.read_bytes() == b"previous-valid-cache"
        assert not list(backing_path.parent.glob("*.partial"))

    def test_worker_state_keeps_only_owned_episode_routing(self):
        ds = _stub_shared_array_dataset()
        episodes = {
            episode_index: {
                "length": 10 + episode_index,
                "data/chunk_index": 0,
                "data/file_index": episode_index,
            }
            for episode_index in range(5)
        }
        meta = types.SimpleNamespace(is_v3=True, episodes=episodes, video_keys=[])
        hf_dataset = types.SimpleNamespace(files=[f"episode-{episode_index}.parquet" for episode_index in range(5)])
        ds._handles = [types.SimpleNamespace(meta=meta, hf_dataset=hf_dataset)]
        ds._datasets = [
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name="test",
                repo_id="test/repo",
                weight=1.0,
                keep_episode_indices=(1, 4),
            )
        ]

        state = ds.__getstate__()
        worker_handle = state["_handles"][0]

        assert worker_handle.hf_dataset.files == ["", "episode-1.parquet", "", "", "episode-4.parquet"]
        assert worker_handle.meta.episodes == {1: {"length": 11}, 4: {"length": 14}}
        assert state["_datasets"][0].keep_episode_indices is None
        assert ds._handles[0].hf_dataset.files == [f"episode-{episode_index}.parquet" for episode_index in range(5)]
        assert len(ds._handles[0].meta.episodes) == 5

    def test_round_trip_preserves_values_and_none_entries(self):
        ds = _stub_shared_array_dataset()
        original_mc = [None if a is None else a.copy() for a in ds._mc_returns]
        original_keep = [None if a is None else a.copy() for a in ds._camera_motion_keep_by_ds]
        original_prompts = [list(p) for p in ds._prompt_per_frame_by_ds]
        original_global_index = ds._global_index.copy()

        clone = pickle.loads(pickle.dumps(ds))

        for got, want in zip(clone._mc_returns, original_mc, strict=True):
            assert (got is None) == (want is None)
            if want is not None:
                np.testing.assert_array_equal(np.asarray(got), want)
                assert got.dtype == want.dtype
        for got, want in zip(clone._camera_motion_keep_by_ds, original_keep, strict=True):
            assert (got is None) == (want is None)
            if want is not None:
                np.testing.assert_array_equal(np.asarray(got), want)
        for got, want in zip(clone._prompt_per_frame_by_ds, original_prompts, strict=True):
            assert len(got) == len(want)
            # list() exercises _DedupedPromptList.__iter__; indexing exercises __getitem__.
            assert list(got) == want
            assert got[len(want) - 1] == want[-1]
        np.testing.assert_array_equal(clone._global_index, original_global_index)

    def test_empty_shared_arrays_round_trip_through_zero_length_backing(self):
        ds = _stub_shared_array_dataset()
        ds._global_index = np.empty((0, 2), dtype=np.int32)
        ds._mc_returns = [None, None]
        ds._camera_motion_keep_by_ds = [None, None]
        ds._prompt_per_frame_by_ds = [[], []]

        clone = pickle.loads(pickle.dumps(ds))

        assert clone._global_index.shape == (0, 2)
        assert not clone._global_index.flags.writeable
        assert list(clone._prompt_per_frame_by_ds[0]) == []

    def test_pickle_state_drops_shared_attrs_and_carries_descriptor(self):
        ds = _stub_shared_array_dataset()
        state = ds.__getstate__()
        assert state["_global_index"] is None
        assert state["_mc_returns"] is None
        assert state["_camera_motion_keep_by_ds"] is None
        assert state["_prompt_per_frame_by_ds"] is None
        assert state["_shared_arrays"].store is not None
        # The main-process attributes were rewritten in place as views into the shared file,
        # so parent and workers read the same backing pages.
        assert ds._mc_returns[0] is not None
        np.testing.assert_array_equal(np.asarray(ds._mc_returns[0]), np.arange(10, dtype=np.float32))
        assert ds._prompt_per_frame_by_ds[0][2] == "place"

    def test_the_preselected_start_frames_stay_with_the_parent_and_never_reach_a_worker_pickle(self):
        ds = _stub_shared_array_dataset()
        ds._preselected_start_frames_by_dataset = {0: [1, 2, 3], 1: [4]}

        assert "_preselected_start_frames_by_dataset" not in ds.__getstate__()
        clone = pickle.loads(pickle.dumps(ds))

        assert ds._preselected_start_frames_by_dataset == {0: [1, 2, 3], 1: [4]}
        assert "_preselected_start_frames_by_dataset" not in vars(clone)
        np.testing.assert_array_equal(clone._global_index, ds._global_index)

    def test_a_dataset_cache_written_with_the_preselected_start_frames_loads_without_them(self):
        ds = _stub_shared_array_dataset()
        legacy_state = ds.__getstate__()
        legacy_state["_preselected_start_frames_by_dataset"] = {0: [1, 2, 3], 1: [4]}

        loaded = _SharedArrayStubDataset.__new__(_SharedArrayStubDataset)
        loaded.__setstate__(legacy_state)

        assert "_preselected_start_frames_by_dataset" not in vars(loaded)
        np.testing.assert_array_equal(loaded._global_index, ds._global_index)
        np.testing.assert_array_equal(loaded._mc_returns[0], np.arange(10, dtype=np.float32))
        assert "_preselected_start_frames_by_dataset" not in loaded.__getstate__()

    def test_a_dataset_cache_written_without_the_preselected_start_frames_still_loads(self):
        ds = _stub_shared_array_dataset()
        state = ds.__getstate__()
        assert "_preselected_start_frames_by_dataset" not in state

        loaded = _SharedArrayStubDataset.__new__(_SharedArrayStubDataset)
        loaded.__setstate__(state)

        np.testing.assert_array_equal(loaded._global_index, ds._global_index)

    def test_second_pickle_reuses_backing_file(self):
        ds = _stub_shared_array_dataset()
        first = ds.__getstate__()["_shared_arrays"].store
        second = ds.__getstate__()["_shared_arrays"].store
        assert first is second
        assert os.path.exists(first.path)

    def test_backing_file_removed_when_dataset_is_collected(self):
        ds = _stub_shared_array_dataset()
        path = ds.__getstate__()["_shared_arrays"].path
        assert os.path.exists(path)
        del ds
        gc.collect()
        assert not os.path.exists(path)


class TestVectorizedMcReturns:
    def _reference_scalar_scan(
        self,
        transformed_rewards: at.Float[np.ndarray, " frames"],
        dones: at.Bool[np.ndarray, " frames"],
        boundaries: at.Int[np.ndarray, "episodes 2"],
        discount: float,
    ) -> at.Float[np.ndarray, " frames"]:
        mc_returns = np.zeros(transformed_rewards.shape[0], dtype=np.float32)
        for ep_start, ep_end in boundaries:
            running_return = 0.0
            for frame_idx in range(int(ep_end) - 1, int(ep_start) - 1, -1):
                not_done = 1.0 - float(dones[frame_idx])
                running_return = float(transformed_rewards[frame_idx]) + discount * not_done * running_return
                mc_returns[frame_idx] = running_return
        return mc_returns

    def test_matches_scalar_scan_bitwise(self):
        rng = np.random.default_rng(0)
        boundaries = np.array([[0, 7], [7, 8], [8, 20], [20, 25]])
        num_frames = 25
        rewards = rng.normal(size=num_frames).astype(np.float32)
        dones = rng.random(num_frames) < 0.2
        ds = _base_for_unit_tests(discount=0.998)
        ds._episode_boundaries = [boundaries]
        got = ds._mc_returns_from_reward_done(rewards, dones, 0)
        want = self._reference_scalar_scan(rewards, dones, boundaries, 0.998)
        np.testing.assert_array_equal(got, want)
        assert got.dtype == np.float32

    def test_mid_episode_done_resets_return(self):
        boundaries = np.array([[0, 6]])
        rewards = np.ones(6, dtype=np.float32)
        dones = np.zeros(6, dtype=bool)
        dones[2] = True
        ds = _base_for_unit_tests(discount=0.5)
        ds._episode_boundaries = [boundaries]
        got = ds._mc_returns_from_reward_done(rewards, dones, 0)
        want = self._reference_scalar_scan(rewards, dones, boundaries, 0.5)
        np.testing.assert_array_equal(got, want)
        # The done at frame 2 stops the accumulation: G[2] = r[2] exactly.
        assert got[2] == np.float32(1.0)

    def test_empty_boundaries_returns_zeros(self):
        ds = _base_for_unit_tests()
        ds._episode_boundaries = [np.empty((0, 2), dtype=np.int64)]
        got = ds._mc_returns_from_reward_done(np.ones(4, dtype=np.float32), np.zeros(4, dtype=bool), 0)
        np.testing.assert_array_equal(got, np.zeros(4, dtype=np.float32))


# ---------------------------------------------------------------------------
# Shared-camera view assembly (per-camera gather-order alignment)
# ---------------------------------------------------------------------------


def _stub_shared_camera_dataset(
    image_views: tuple[image_view_config.ImageViewConfig, ...],
    *,
    action_chunk_size: int,
    fps: float,
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    """Build the minimal non-RL dataset state needed to assemble image views."""
    dataset = lerobot_rl_dataset.BaseLeRobotRlDataset.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._action_chunk_size = action_chunk_size
    dataset._video_conditioning_action_horizon = None
    dataset._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec(name="shared_cam", repo_id="shared/cam", weight=1.0)]
    dataset._dataset_fps = [fps]
    dataset._episode_boundaries = [np.array([[0, 100]], dtype=np.int64)]
    dataset._handles = [types.SimpleNamespace(video_delay_frames=None)]
    dataset._image_views = image_views
    dataset._rl_mode = False
    dataset._achieved_actions = False
    dataset._include_images = True
    dataset._camera_crop = None
    dataset._composite_videos = lerobot_composite_video.CompositeVideoReader(image_views=image_views)
    dataset._unified_action_space_mapping = None
    dataset._action_chunk_mapping = None
    dataset._unified_state_mapping = None
    dataset._unified_action_mask = None
    dataset._mc_returns = [None]
    return dataset


class TestSharedCameraViewAssembly:
    """Shared cameras gather the union of every configured view's offsets."""

    _FPS = 10.0
    _TILE = 4
    _OBS_OFFSETS: tuple[float, ...] = (0.0,)
    _PRED_OFFSETS: tuple[float, ...] = tuple(round((i + 1) / 2.0, 4) for i in range(8))
    _NUM_GATHER = 9

    def _views(self) -> tuple[image_view_config.ImageViewConfig, image_view_config.ImageViewConfig]:
        observation_view = image_view_config.ImageViewConfig(
            output_key="observation_video",
            camera_layout=("cam", "cam", "cam"),
            composite_height=self._TILE,
            composite_width=self._TILE,
            offsets=self._OBS_OFFSETS,
            normalize_to="unit",
        )
        prediction_view = image_view_config.ImageViewConfig(
            output_key="prediction_video",
            camera_layout=("cam", "cam", "cam"),
            composite_height=self._TILE,
            composite_width=self._TILE,
            offsets=self._PRED_OFFSETS,
            normalize_to="unit",
        )
        return observation_view, prediction_view

    def _raw_frame(self, *, pad_last: bool) -> dict:
        # Each constant-valued frame identifies its position in the union gather.
        stack = torch.stack(
            [torch.full((3, self._TILE, self._TILE), float(k), dtype=torch.float32) for k in range(self._NUM_GATHER)]
        )
        is_pad = np.zeros(self._NUM_GATHER, dtype=bool)
        if pad_last:
            is_pad[-1] = True
        return {
            "observation.state": np.zeros((1, 4), dtype=np.float32),
            "action": np.zeros((8, 2), dtype=np.float32),
            "observation.images.cam": stack,
            "observation.images.cam_is_pad": is_pad,
            "task": "test task",
        }

    def test_prediction_view_picks_union_positions_not_view_local(self):
        observation_view, prediction_view = self._views()
        dataset = _stub_shared_camera_dataset(
            (observation_view, prediction_view),
            action_chunk_size=8,
            fps=self._FPS,
        )
        frame = dataset._assemble_frame(self._raw_frame(pad_last=False), ds_idx=0, local_idx=0)

        prediction_video = frame["prediction_video"]
        assert prediction_video.shape == (3, len(self._PRED_OFFSETS), self._TILE, self._TILE)
        decoded_positions = [prediction_video[0, offset_index, 0, 0] for offset_index in range(len(self._PRED_OFFSETS))]
        np.testing.assert_allclose(decoded_positions, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], atol=1e-5)

        observation_video = frame["observation_video"]
        np.testing.assert_allclose(observation_video[0, 0, 0, 0], 0.0, atol=1e-5)

    def test_prediction_view_is_pad_aligned_at_episode_tail(self):
        observation_view, prediction_view = self._views()
        dataset = _stub_shared_camera_dataset(
            (observation_view, prediction_view),
            action_chunk_size=8,
            fps=self._FPS,
        )
        frame = dataset._assemble_frame(self._raw_frame(pad_last=True), ds_idx=0, local_idx=0)

        padding_mask = frame["prediction_video_is_pad"]
        assert padding_mask.shape == (len(self._PRED_OFFSETS),)
        assert bool(padding_mask[-1])
        assert not bool(padding_mask[0])

    def test_action_padding_is_calculated_outside_rl_mode(self):
        observation_view, prediction_view = self._views()
        dataset = _stub_shared_camera_dataset(
            (observation_view, prediction_view),
            action_chunk_size=8,
            fps=self._FPS,
        )
        frame = dataset._assemble_frame(self._raw_frame(pad_last=False), ds_idx=0, local_idx=98)

        np.testing.assert_array_equal(
            frame["action_is_pad"],
            [False, False, True, True, True, True, True, True],
        )

    def test_achieved_action_padding_ends_one_frame_before_the_episode_end(self):
        observation_view, prediction_view = self._views()
        dataset = _stub_shared_camera_dataset(
            (observation_view, prediction_view),
            action_chunk_size=8,
            fps=self._FPS,
        )
        dataset._achieved_actions = True
        raw_frame = self._raw_frame(pad_last=False)
        raw_frame["observation.state"] = np.zeros((9, 4), dtype=np.float32)

        frame = dataset._assemble_frame(raw_frame, ds_idx=0, local_idx=98)
        np.testing.assert_array_equal(frame["action_is_pad"], [False, True, True, True, True, True, True, True])

        frame = dataset._assemble_frame(raw_frame, ds_idx=0, local_idx=99)
        assert frame["action_is_pad"].all()

    def test_camera_gather_offsets_unions_shared_camera(self):
        observation_view, prediction_view = self._views()
        dataset = _stub_shared_camera_dataset(
            (observation_view, prediction_view),
            action_chunk_size=8,
            fps=self._FPS,
        )
        gather_offsets = dataset._image_view_offsets(self._FPS)
        np.testing.assert_allclose(
            gather_offsets,
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
            rtol=0,
            atol=0,
        )


def _schedule_dataset(num_episodes: int, episode_length: int, eligible_episodes: set[int]):
    """A dataset stubbed down to what `_build_validation_schedule` reads."""
    dataset = object.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._handles = [None]
    dataset._episode_boundaries = [
        np.array([(i * episode_length, (i + 1) * episode_length) for i in range(num_episodes)], dtype=np.int64)
    ]
    dataset._datasets = [
        lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id="stub", weight=1.0, root="/nonexistent")
    ]
    dataset._is_val_only_repo = lambda repo_id: False
    dataset._should_include_in_trajectory = lambda ds_idx, local_idx: local_idx // episode_length in eligible_episodes
    return dataset


def test_validation_schedule_only_picks_episodes_that_yield_a_start():
    # Even striding over all six episodes would pick 0 and 3, both of which are filtered out, so the
    # schedule would come back non-empty but yield nothing downstream.
    dataset = _schedule_dataset(num_episodes=6, episode_length=10, eligible_episodes={4, 5})

    schedule = dataset._build_validation_schedule(2)

    assert [(ep_start, ep_end) for _, ep_start, ep_end in schedule] == [(40, 50), (50, 60)]


def test_validation_schedule_spreads_across_eligible_episodes():
    dataset = _schedule_dataset(num_episodes=8, episode_length=10, eligible_episodes={0, 2, 4, 6})

    schedule = dataset._build_validation_schedule(2)

    assert [ep_start for _, ep_start, _ in schedule] == [0, 40]


def test_single_validation_start_uses_first_eligible_retained_frame():
    dataset = _schedule_dataset(num_episodes=1, episode_length=10, eligible_episodes={0})
    dataset._should_include_in_trajectory = lambda ds_idx, local_idx: local_idx in {2, 5, 8}

    positions = list(dataset._iter_validation_positions(max_trajectories=1, max_starts_per_trajectory=1))

    assert len(positions) == 1
    assert positions[0].local_idx == 2
    assert positions[0].frame_in_episode == 2


def test_validation_schedule_is_empty_when_every_episode_is_filtered_out():
    dataset = _schedule_dataset(num_episodes=4, episode_length=10, eligible_episodes=set())

    assert dataset._build_validation_schedule(2) == []


# ---------------------------------------------------------------------------
# Validation iterators (`iter_trajectories`, `iter_validation_samples`)
# ---------------------------------------------------------------------------


class _FakeLerobotHandle:
    """Stand-in for a LeRobot dataset handle: `handle[local_idx]` returns the minimal
    frame dict the non-image, non-RL branch of `_assemble_frame` needs (mirrors
    `_stub_dataset`'s raw-frame convention). Nothing else of the real
    handle is used by `iter_trajectories` / `_iter_validation_positions` /
    `assemble_frame_at`."""

    video_delay_frames = None

    def __init__(self, action_chunk_size: int):
        self._action_chunk_size = action_chunk_size

    def __getitem__(self, local_idx: int) -> dict:
        del local_idx
        return {
            "observation.state": np.zeros((1, 4), dtype=np.float32),
            "action": np.zeros((self._action_chunk_size, 2), dtype=np.float32),
            "task": "stub task",
        }


def _stub_iterable_dataset(
    *,
    repo_id: str,
    episode_boundaries: np.ndarray,
    action_chunk_size: int = 2,
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    """`__new__`-stubbed dataset with just enough state for `iter_trajectories`,
    `_iter_validation_positions`, `iter_validation_samples`, and `__getitem__` — the
    non-image, non-RL branch of `_assemble_frame`."""
    ds = lerobot_rl_dataset.BaseLeRobotRlDataset.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    ds._action_chunk_size = action_chunk_size
    ds._rl_mode = False
    ds._achieved_actions = False
    ds._include_images = False
    ds._image_views = ()
    ds._video_conditioning_action_horizon = None
    ds._unified_action_space_mapping = None
    ds._action_chunk_mapping = None
    ds._unified_state_mapping = None
    ds._unified_action_mask = None
    ds._mc_returns = [None]
    ds._datasets = [lerobot_rl_dataset.LeRobotDatasetSpec(name="stub", repo_id=repo_id, weight=1.0)]
    ds._dataset_fps = [10.0]
    ds._dataset_chunks_size = [1000]
    ds._episode_boundaries = [episode_boundaries]
    ds._handles = [_FakeLerobotHandle(action_chunk_size)]
    ds._composite_videos = lerobot_composite_video.CompositeVideoReader(image_views=())
    return ds


def test_video_delay_pads_only_actions_past_the_last_recorded_row():
    ds = _stub_iterable_dataset(
        repo_id="stub/repo",
        episode_boundaries=np.array([[0, 10]], dtype=np.int64),
        action_chunk_size=4,
    )

    assert ds.assemble_frame_at(0, 8)["action_is_pad"].tolist() == [False, False, True, True]

    # Frame 8 shows the rows of frame 5, whose four actions are all recorded; frame 9 shows those of frame 6.
    ds._handles[0].video_delay_frames = np.array([3])

    assert ds.assemble_frame_at(0, 8)["action_is_pad"].tolist() == [False, False, False, False]
    assert ds.assemble_frame_at(0, 9)["action_is_pad"].tolist() == [False, False, False, False]


class TestValidationIterators:
    """The validation iterators read raw frames: every frame of each episode, and no `video_latents`."""

    _REPO_ID = "stub/repo"
    _EPISODE_BOUNDARIES = np.array([[0, 12], [12, 21]], dtype=np.int64)

    def test_iter_trajectories_yields_every_frame_and_no_video_latents(self):
        ds = _stub_iterable_dataset(repo_id=self._REPO_ID, episode_boundaries=self._EPISODE_BOUNDARIES)

        trajectories = list(ds.iter_trajectories())
        assert len(trajectories) == 2
        assert trajectories[0]["actions"].shape[0] == 12  # every frame of ep0 [0, 12)
        assert trajectories[1]["actions"].shape[0] == 9  # every frame of ep1 [12, 21)
        assert "video_latents" not in trajectories[0]
        assert "video_latents" not in trajectories[1]

    def test_iter_validation_samples_carry_no_video_latents(self):
        ds = _stub_iterable_dataset(repo_id=self._REPO_ID, episode_boundaries=self._EPISODE_BOUNDARIES)

        samples = list(ds.iter_validation_samples(max_starts_per_trajectory=2))
        assert samples
        for sample in samples:
            assert "video_latents" not in sample


# =============================================================================
# Subtask-instruction filters
# =============================================================================


def _instruction_filter_stub(*, skip=(), keep=()):
    # The filters are pure functions of the two sets, so bypass the heavy dataset __init__.
    stub = object.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    stub._skip_subtask_instructions = frozenset(skip)
    stub._keep_subtask_instructions = frozenset(keep)
    return stub


def test_instruction_allowlist_drops_everything_outside_it():
    stub = _instruction_filter_stub(keep=("Lock the lock.", "Insert the plug into the socket."))
    assert stub._instruction_filter_active
    assert not stub._drops_instruction("Lock the lock.")
    assert stub._drops_instruction("Rotate the waist.")
    # Exact match only: near-misses in case or punctuation are dropped like any other task.
    assert stub._drops_instruction("lock the lock.")
    assert stub._drops_instruction("Lock the lock")


def test_instruction_blocklist_wins_over_the_allowlist():
    stub = _instruction_filter_stub(skip=("End",), keep=("End", "Lock the lock."))
    assert stub._drops_instruction("End")
    assert not stub._drops_instruction("Lock the lock.")


def test_no_instruction_filters_keeps_every_instruction():
    stub = _instruction_filter_stub()
    assert not stub._instruction_filter_active
    assert not stub._drops_instruction("anything at all")
    block_only = _instruction_filter_stub(skip=("End",))
    assert block_only._instruction_filter_active
    assert not block_only._drops_instruction("Lock the lock.")
    assert block_only._drops_instruction("End")


def _latent_prompt_stub(**fields: Any) -> types.SimpleNamespace:
    """A stand-in loader with `fields` and the `BaseLeRobotRlDataset` methods `_latent_prompts` relies on."""
    loader = types.SimpleNamespace(
        **{
            "_argus_step_prompts": None,
            "_flora_step_prompts": None,
            "_flora_step_probability": 1.0,
            "_now_next_prompts": False,
            "_now_next_step_rule": "toward_next_step",
            "_now_next_prompts_include_next": True,
            "_drops_instruction": lambda prompt: False,
            **fields,
        }
    )
    for method in ("_episode_for_frame", "_step_prompts_by_preference", "_now_next_prompt", "_usable_step"):
        setattr(loader, method, types.MethodType(getattr(lerobot_rl_dataset.BaseLeRobotRlDataset, method), loader))
    return loader


def test_latent_prompts_take_each_latents_majority_usable_prompt():
    episode_prompts = {**dict.fromkeys(range(10, 14), "a"), 14: "b", 15: "b", 16: "b", 17: "", 18: "End", 19: "End"}
    loader = _latent_prompt_stub(
        # The single-frame first latent lands before the episode and is clamped to its first frame.
        _latent_prompt_frame_offsets=((-0.5,), (0.0, 0.1, 0.2), (0.3, 0.4, 0.5), (0.6, 0.7), (0.1, 0.4)),
        _episode_boundaries=[np.asarray([[0, 10], [10, 20]])],
        _dataset_fps=[10.0],
        _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: [episode_prompts[f] for f in frames.tolist()],
        _drops_instruction=lambda prompt: prompt == "End",
        _argus_step_prompts=None,
    )

    prompts = lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, {"prompt": "a"}, {}, 0, 12)

    # Empty and dropped prompts are unusable, so the fourth latent keeps the third's; ties go to the later prompt.
    assert prompts == ("a", "a", "b", "b", "b")


# =============================================================================
# State history
# =============================================================================

_HISTORY_LAGS = (0.1, 0.2, 0.5)
_HISTORY_LAG_FRAMES = (3, 6, 15)


def _assert_samples_equal(actual: dict, expected: dict, path: str = "") -> None:
    """Compare samples key by key; floats go through the forward kinematics in the achieved-action case, whose
    result may differ in the last bit between a window with and without history rows."""
    assert actual.keys() == expected.keys(), path
    for key, expected_value in expected.items():
        if isinstance(expected_value, dict):
            _assert_samples_equal(actual[key], expected_value, f"{path}{key}/")
        elif np.issubdtype(np.asarray(expected_value).dtype, np.floating):
            np.testing.assert_allclose(actual[key], expected_value, rtol=1e-5, atol=1e-6, err_msg=f"{path}{key}")
        else:
            np.testing.assert_array_equal(actual[key], expected_value, err_msg=f"{path}{key}")


def _state_window_stub(
    *,
    rl_mode: bool,
    achieved_actions: bool = False,
    lags: tuple[float, ...] = (),
    lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = "exact",
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    dataset = object.__new__(lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._action_chunk_size = 3
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = achieved_actions
    dataset._action_fps = None
    dataset._state_history_lag_seconds = lags
    dataset._state_history_lag_rounding = lag_rounding
    return dataset


@pytest.mark.parametrize("episode_indices", [None, (0, 2, 5)], ids=["contiguous", "gapped_episode_indices"])
def test_state_history_rows_are_the_native_frames_at_each_lag_and_repeat_the_episode_start(tmp_path, episode_indices):
    loader_testing.write_history_tree(tmp_path, (80, 100, 60), episode_indices=episode_indices)
    reference = loader_testing.open_history_tree(tmp_path)
    dataset = loader_testing.open_history_tree(tmp_path, lags=_HISTORY_LAGS)

    for episode_start_row, episode_end_row in dataset._episode_boundaries[0]:
        episode_start = int(episode_start_row)
        # The longest lag is 15 frames, so offsets 2, 3 and 14 to 16 straddle the clamp at the episode start.
        for offset_in_episode in (0, 2, 3, 14, 15, 16, 40):
            local_idx = episode_start + offset_in_episode
            expected = np.stack(
                [
                    reference.assemble_frame_at(0, max(episode_start, local_idx - lag_frames))["observation"]["state"]
                    for lag_frames in _HISTORY_LAG_FRAMES
                ]
            )
            observation = dataset.assemble_frame_at(0, local_idx)["observation"]
            assert observation["state_history"].dtype == np.float32
            np.testing.assert_array_equal(observation["state_history"], expected)
            # A lag landing exactly on the episode's first frame (offset 3 for the 3-frame lag) reads real history.
            expected_is_pad = [offset_in_episode - lag_frames < 0 for lag_frames in _HISTORY_LAG_FRAMES]
            assert observation["state_history_is_pad"].dtype == np.bool_
            np.testing.assert_array_equal(observation["state_history_is_pad"], expected_is_pad)
        last_frame = int(episode_end_row) - 1
        np.testing.assert_array_equal(
            dataset.assemble_frame_at(0, last_frame)["observation"]["state_history"][0],
            reference.assemble_frame_at(0, last_frame - 3)["observation"]["state"],
        )


def test_a_chronological_state_history_is_the_by_lag_history_and_its_pad_mask_reversed(tmp_path):
    loader_testing.write_history_tree(tmp_path, (80, 100, 60))
    by_lag = loader_testing.open_history_tree(tmp_path, lags=_HISTORY_LAGS)
    chronological = loader_testing.open_history_tree(
        tmp_path, lags=_HISTORY_LAGS, state_history_row_order="oldest_first"
    )

    for episode_start_row, _ in by_lag._episode_boundaries[0]:
        for offset_in_episode in (0, 2, 3, 14, 15, 16, 40):
            local_idx = int(episode_start_row) + offset_in_episode
            expected = by_lag.assemble_frame_at(0, local_idx)["observation"]
            actual = chronological.assemble_frame_at(0, local_idx)["observation"]
            np.testing.assert_array_equal(actual["state_history"], expected["state_history"][::-1])
            np.testing.assert_array_equal(actual["state_history_is_pad"], expected["state_history_is_pad"][::-1])
            np.testing.assert_array_equal(actual["state"], expected["state"])
    assert chronological._state_history_offsets(30.0) == by_lag._state_history_offsets(30.0)


def test_a_state_history_row_order_the_loader_does_not_know_is_refused(tmp_path):
    loader_testing.write_history_tree(tmp_path, (80,))

    with pytest.raises(ValueError, match="state_history_row_order"):
        loader_testing.open_history_tree(tmp_path, lags=_HISTORY_LAGS, state_history_row_order="newest_first")


@pytest.mark.parametrize("rl_mode", [True, False], ids=["rl", "bc"])
@pytest.mark.parametrize("achieved_actions", [False, True], ids=["commanded", "achieved"])
def test_state_history_leaves_the_rest_of_the_sample_unchanged(tmp_path, rl_mode, achieved_actions):
    loader_testing.write_history_tree(tmp_path, (80, 100))
    kwargs = {"video_conditioning_action_horizon": 2 * loader_testing.HISTORY_CHUNK}
    if achieved_actions:
        kwargs.update(
            achieved_actions=True,
            apply_forward_kinematics=True,
            unified_state_mapping=unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
            unified_action_space_mapping=unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
        )
    reference = loader_testing.open_history_tree(tmp_path, rl_mode=rl_mode, **kwargs)
    dataset = loader_testing.open_history_tree(tmp_path, lags=_HISTORY_LAGS, rl_mode=rl_mode, **kwargs)

    np.testing.assert_array_equal(dataset.global_index, reference.global_index)
    for local_idx in (0, 7, 40, 79, 80, 120, 179):
        sample = dataset.assemble_frame_at(0, local_idx)
        history = sample["observation"].pop("state_history")
        assert history.shape == (len(_HISTORY_LAGS), sample["observation"]["state"].shape[0])
        assert sample["observation"].pop("state_history_is_pad").shape == (len(_HISTORY_LAGS),)
        _assert_samples_equal(sample, reference.assemble_frame_at(0, local_idx))
    if rl_mode:
        np.testing.assert_array_equal(dataset._mc_returns[0], reference._mc_returns[0])
        assert "next_observation" in sample
        assert "mc_return" in sample


_HISTORY_VIDEO_DELAY_FRAMES = 6


class _MolmoYamDatasetWithVideoDelay(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset):
    """A MolmoYAM loader whose second episode's videos show the rows recorded 6 frames (0.2 s) earlier."""

    def _video_delay_seconds(self, spec):
        del spec
        return lambda episode_index: (
            _HISTORY_VIDEO_DELAY_FRAMES / loader_testing.HISTORY_NATIVE_FPS if episode_index == 1 else 0.0
        )


def test_state_history_pad_follows_the_video_delay_of_the_frames_episode(tmp_path):
    loader_testing.write_history_tree(tmp_path, (80, 100, 60))
    reference = loader_testing.open_history_tree(tmp_path)
    undelayed = loader_testing.open_history_tree(tmp_path, lags=_HISTORY_LAGS)
    delayed = loader_testing.open_history_tree(
        tmp_path, lags=_HISTORY_LAGS, dataset_class=_MolmoYamDatasetWithVideoDelay
    )
    assert [delayed._video_delay_frames(0, position) for position in range(3)] == [0, _HISTORY_VIDEO_DELAY_FRAMES, 0]

    for episode_position, (episode_start_row, _) in enumerate(delayed._episode_boundaries[0]):
        episode_start = int(episode_start_row)
        delay_frames = delayed._video_delay_frames(0, episode_position)
        # Behind the 6-frame delay the lags of 3, 6 and 15 frames reach the episode start at offsets 9, 12 and 21,
        # so 8 to 9, 11 to 12 and 20 to 21 straddle each boundary.
        for offset_in_episode in (0, 5, 6, 8, 9, 11, 12, 20, 21, 40):
            local_idx = episode_start + offset_in_episode
            first_row = local_idx - delay_frames
            observation = delayed.assemble_frame_at(0, local_idx)["observation"]

            expected_history = np.stack(
                [
                    reference.assemble_frame_at(0, max(episode_start, first_row - lag_frames))["observation"]["state"]
                    for lag_frames in _HISTORY_LAG_FRAMES
                ]
            )
            np.testing.assert_array_equal(observation["state_history"], expected_history)
            np.testing.assert_array_equal(
                observation["state_history_is_pad"],
                [first_row - lag_frames < episode_start for lag_frames in _HISTORY_LAG_FRAMES],
            )
            if first_row >= episode_start:
                # A delayed frame carries the history and mask of the undelayed frame whose rows it shows.
                undelayed_observation = undelayed.assemble_frame_at(0, first_row)["observation"]
                np.testing.assert_array_equal(observation["state_history"], undelayed_observation["state_history"])
                np.testing.assert_array_equal(
                    observation["state_history_is_pad"], undelayed_observation["state_history_is_pad"]
                )


def test_a_chronological_state_history_behind_a_video_delay_is_the_by_lag_one_reversed(tmp_path):
    loader_testing.write_history_tree(tmp_path, (80, 100, 60))
    by_lag = loader_testing.open_history_tree(
        tmp_path, lags=_HISTORY_LAGS, dataset_class=_MolmoYamDatasetWithVideoDelay
    )
    chronological = loader_testing.open_history_tree(
        tmp_path,
        lags=_HISTORY_LAGS,
        dataset_class=_MolmoYamDatasetWithVideoDelay,
        state_history_row_order="oldest_first",
    )
    delays = [chronological._video_delay_frames(0, position) for position in range(3)]
    assert delays == [0, _HISTORY_VIDEO_DELAY_FRAMES, 0]

    for episode_start_row, _ in chronological._episode_boundaries[0]:
        for offset_in_episode in (0, 5, 6, 8, 9, 11, 12, 20, 21, 40):
            local_idx = int(episode_start_row) + offset_in_episode
            expected = by_lag.assemble_frame_at(0, local_idx)["observation"]
            actual = chronological.assemble_frame_at(0, local_idx)["observation"]
            np.testing.assert_array_equal(actual["state_history"], expected["state_history"][::-1])
            np.testing.assert_array_equal(actual["state_history_is_pad"], expected["state_history_is_pad"][::-1])
            np.testing.assert_array_equal(actual["state"], expected["state"])


def test_state_history_pad_counts_its_lags_back_from_the_delayed_row():
    dataset = _state_window_stub(rl_mode=False, lags=(0.1, 0.3))
    dataset._episode_boundaries = [np.asarray([[0, 50], [50, 100]])]
    dataset._handles = [types.SimpleNamespace(video_delay_frames=np.array([0, 3]))]

    # The lags are 1 and 3 frames at 10 fps, most recent first. Frame 55 of the delayed episode shows the rows of
    # frame 52, whose lagged rows are 51 and 49.
    for local_idx, expected in {
        0: [True, True],
        1: [False, True],
        52: [True, True],
        53: [True, True],
        54: [False, True],
        55: [False, True],
        56: [False, False],
    }.items():
        np.testing.assert_array_equal(
            dataset._state_history_is_pad(0, local_idx, 10.0), expected, err_msg=f"frame {local_idx}"
        )
    # Without the delay, frame 54 keeps both lagged rows.
    dataset._handles = [types.SimpleNamespace(video_delay_frames=None)]
    np.testing.assert_array_equal(dataset._state_history_is_pad(0, 54, 10.0), [False, False])

    # A video one frame ahead of its rows (a negative delay) reads later rows: frame 51 shows the rows of frame 52,
    # whose 3-frame lag reaches row 49 before the episode, while frame 52 shows frame 53's, whose lag lands on row 50.
    dataset._handles = [types.SimpleNamespace(video_delay_frames=np.array([0, -1]))]
    for local_idx, expected in {50: [False, True], 51: [False, True], 52: [False, False]}.items():
        np.testing.assert_array_equal(
            dataset._state_history_is_pad(0, local_idx, 10.0), expected, err_msg=f"frame {local_idx}"
        )


def test_bc_mode_fetches_its_current_frame_through_the_window_alongside_the_history(tmp_path):
    loader_testing.write_history_tree(tmp_path, (80, 100))
    dataset = loader_testing.open_history_tree(tmp_path, lags=_HISTORY_LAGS, rl_mode=False)

    assert dataset._handles[0].delta_timestamps["observation.state"] == [-15 / 30, -6 / 30, -3 / 30, 0.0]
    sample = dataset.assemble_frame_at(0, 50)
    assert sample["observation"]["state_history"].shape == (3, 14)
    np.testing.assert_array_equal(
        sample["observation"]["state_history"][0],
        loader_testing.open_history_tree(tmp_path, rl_mode=False).assemble_frame_at(0, 47)["observation"]["state"],
    )


@pytest.mark.parametrize(
    ("rl_mode", "achieved_actions", "window"),
    [
        (False, False, []),
        (True, False, [0.0, 3 / 10.0]),
        (False, True, [i / 10.0 for i in range(4)]),
        (True, True, [i / 10.0 for i in range(7)]),
    ],
    ids=["bc", "rl", "bc_achieved", "rl_achieved"],
)
def test_state_window_offsets_lead_with_the_history_and_are_untouched_without_it(rl_mode, achieved_actions, window):
    dataset = _state_window_stub(rl_mode=rl_mode, achieved_actions=achieved_actions)
    assert dataset._state_window_offsets(10.0) == window
    assert dataset._state_history_offsets(10.0) == []

    dataset._state_history_lag_seconds = (0.1, 0.3)
    # BC mode only fetches a state window when it has history to deliver with the current frame.
    assert dataset._state_window_offsets(10.0) == [-3 / 10.0, -1 / 10.0, *(window or [0.0])]


def test_state_history_frames_at_the_native_rate():
    dataset = _state_window_stub(rl_mode=True, lags=(0.1, 0.2, 0.5))
    assert dataset._state_history_frames(30.0) == (3, 6, 15)
    assert dataset._state_history_frames(60.0) == (6, 12, 30)
    assert dataset._state_history_offsets(30.0) == [-15 / 30.0, -6 / 30.0, -3 / 30.0]


@pytest.mark.parametrize(
    ("loader", "expected_class", "overrides"),
    [
        ("robocoin", "RoboCOINLeRobotDataset", {}),
        ("agibot_world", "AgiBotWorldLeRobotDataset", {}),
        ("agibot_beta", "AgiBotBetaLeRobotDataset", {}),
        ("molmo_yam", "MolmoYamLeRobotDataset", {}),
        ("molmo_yam", "AbcLeRobotDataset", {"abc_subtask_prompts": True}),
        ("xarm", "XarmRealLeRobotDataset", {}),
        ("robomind2", "RoboMind2LeRobotDataset", {}),
        ("realsource", "RealSourceLeRobotDataset", {}),
        ("fineart", "FineArtLeRobotDataset", {}),
        ("hifi_umi", "HifiUmiLeRobotDataset", {}),
        ("human_1m", "Human1mLeRobotDataset", {}),
        ("hy_embodied", "HyEmbodiedLeRobotDataset", {}),
        ("openneodata_umi", "OpenNeoDataUmiLeRobotDataset", {}),
        ("openneodata_single", "OpenNeoDataSingleArmLeRobotDataset", {}),
        ("droid", "DroidLeRobotDataset", {"achieved_actions": True}),
    ],
)
def test_lerobot_loader_dispatch_forwards_settings_to_the_base_dataset(monkeypatch, loader, expected_class, overrides):
    """Exercise each real constructor, stopping before the base dataset opens files."""
    base_args = {}

    def record_base_arguments(self, **kwargs):
        base_args.update(kwargs)
        self._handles = []
        self._action_chunk_mapping = None

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)
    config = _data_config.DataConfig(
        lerobot_dataset_class=loader,
        lerobot_datasets=(),
        video_conditioning_action_horizon=90,
        state_history_lag_seconds=(0.1, 0.2),
        state_history_lag_rounding="nearest_frame",
        state_history_row_order="oldest_first",
        skip_subtask_instructions=("skip",),
        keep_subtask_instructions=("keep",),
        **overrides,
    )
    dataset = _lerobot_loader.create_lerobot_rl_dataset(
        config, action_horizon=30, include_images=False, verify_composite_paths=False
    )

    assert type(dataset).__name__ == expected_class
    assert base_args["action_chunk_size"] == 30
    assert base_args["verify_composite_paths"] is False
    assert base_args["video_conditioning_action_horizon"] == 90
    assert base_args["state_history_lag_seconds"] == (0.1, 0.2)
    assert base_args["state_history_lag_rounding"] == "nearest_frame"
    assert base_args["state_history_row_order"] == "oldest_first"
    if loader == "xarm":
        assert not base_args.get("skip_subtask_instructions")
        assert not base_args.get("keep_subtask_instructions")
    else:
        assert base_args["skip_subtask_instructions"] == ("skip",)
        assert base_args["keep_subtask_instructions"] == ("keep",)


def test_a_chronological_state_history_stub_returns_the_fetched_rows_unreversed():
    dataset = _state_window_stub(rl_mode=False, lags=(0.1, 0.3))
    dataset._state_history_row_order = "oldest_first"
    window = np.arange(5, dtype=np.float32)[:, None]

    current_window, history = dataset._split_state_history(window, 0, 3)

    np.testing.assert_array_equal(history, window[:2])
    np.testing.assert_array_equal(current_window, window[2:])


def test_tenth_of_a_second_lags_are_whole_frames_at_30_and_60_fps():
    """Lags written as `j / 10` accumulate float error that must stay inside the whole-frame tolerance."""
    dataset = _state_window_stub(rl_mode=True, lags=tuple(j / 10 for j in range(1, 16)))
    assert dataset._state_history_frames(30.0) == tuple(3 * j for j in range(1, 16))
    assert dataset._state_history_frames(60.0) == tuple(6 * j for j in range(1, 16))


def test_state_history_lags_off_the_frame_grid_raise():
    dataset = _state_window_stub(rl_mode=True, lags=(0.1,))
    expected_message = "state_history_lag_seconds (0.1,) are not whole frames at 25.0 fps: 0.1 s is 2.5 frames."
    with pytest.raises(ValueError, match=rf"^{re.escape(expected_message)}$"):
        dataset._state_history_frames(25.0)
    with pytest.raises(ValueError, match=r"not whole frames at 25\.0 fps"):
        dataset._state_window_offsets(25.0)


def test_state_history_lags_that_collapse_onto_one_frame_raise():
    with pytest.raises(ValueError, match="distinct positive frame lags"):
        _state_window_stub(rl_mode=True, lags=(1e-9,))._state_history_frames(30.0)


_TENTH_SECOND_LAGS = tuple(j / 10 for j in range(1, 16))


@pytest.mark.parametrize(
    ("fps", "expected_frames"),
    [
        (25.0, (3, 5, 8, 10, 13, 15, 18, 20, 23, 25, 28, 30, 33, 35, 38)),
        (30000 / 1001, tuple(3 * j for j in range(1, 16))),
        (15.0, (2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 23)),
        (30.0, tuple(3 * j for j in range(1, 16))),
    ],
    ids=["25fps_half_frames", "ntsc_30fps", "15fps_half_frames", "30fps_whole_frames"],
)
def test_nearest_frame_rounding_snaps_each_lag_to_the_nearest_frame_with_halves_rounding_up(fps, expected_frames):
    dataset = _state_window_stub(rl_mode=True, lags=_TENTH_SECOND_LAGS, lag_rounding="nearest_frame")

    assert dataset._state_history_frames(fps) == expected_frames
    assert dataset._state_history_offsets(fps) == [-frames / fps for frames in reversed(expected_frames)]
    for lag, frames in zip(_TENTH_SECOND_LAGS, expected_frames, strict=True):
        assert abs(frames / fps - lag) <= 0.5 / fps + 1e-9


def test_exact_rounding_rejects_the_lags_that_nearest_frame_rounding_accepts():
    dataset = _state_window_stub(rl_mode=True, lags=_TENTH_SECOND_LAGS)
    assert dataset._state_history_lag_rounding == "exact"

    with pytest.raises(ValueError, match=r"not whole frames at 25\.0 fps"):
        dataset._state_history_frames(25.0)
    with pytest.raises(ValueError, match=r"not whole frames at 29\.97"):
        dataset._state_history_frames(30000 / 1001)


def test_nearest_frame_rounding_keeps_lags_that_are_already_whole_frames():
    for lag_rounding in ("exact", "nearest_frame"):
        dataset = _state_window_stub(rl_mode=True, lags=(0.1, 0.2, 0.5), lag_rounding=lag_rounding)
        assert dataset._state_history_frames(30.0) == (3, 6, 15)
        assert dataset._state_history_frames(60.0) == (6, 12, 30)


def test_nearest_frame_rounding_rounds_a_lag_of_exactly_half_a_frame_up():
    dataset = _state_window_stub(rl_mode=True, lags=(0.02,), lag_rounding="nearest_frame")

    assert dataset._state_history_frames(25.0) == (1,)


@pytest.mark.parametrize(
    ("lags", "fps"),
    [
        ((0.1, 0.2), 5.0),
        ((0.1, 0.12), 25.0),
        ((0.01,), 30.0),
    ],
    ids=["two_lags_share_a_frame", "adjacent_lags_share_a_frame", "lag_snaps_to_the_current_frame"],
)
def test_nearest_frame_rounding_raises_when_lags_do_not_stay_distinct_and_positive(lags, fps):
    dataset = _state_window_stub(rl_mode=True, lags=lags, lag_rounding="nearest_frame")

    with pytest.raises(ValueError, match=rf"distinct positive frame lags at {fps} fps with .*nearest_frame"):
        dataset._state_history_frames(fps)


def test_an_unknown_state_history_lag_rounding_raises_at_construction(tmp_path):
    with pytest.raises(ValueError, match=r"state_history_lag_rounding must be one of .*'round'"):
        loader_testing.open_history_tree(tmp_path, lags=(0.1,), state_history_lag_rounding="round")


def test_nearest_frame_rounding_reads_the_history_at_the_nearest_native_frames(tmp_path):
    loader_testing.write_history_tree(tmp_path, (80, 100), native_fps=25)
    reference = loader_testing.open_history_tree(tmp_path)
    lags = (0.1, 0.3)
    lag_frames = (3, 8)

    with pytest.raises(ValueError, match=r"unavailable for history: .*not whole frames at 25\.0 fps"):
        loader_testing.open_history_tree(tmp_path, lags=lags)
    dataset = loader_testing.open_history_tree(tmp_path, lags=lags, state_history_lag_rounding="nearest_frame")

    assert dataset._handles[0].delta_timestamps["observation.state"][:2] == [-8 / 25, -3 / 25]
    for episode_start_row, _ in dataset._episode_boundaries[0]:
        episode_start = int(episode_start_row)
        for offset_in_episode in (0, 4, 8, 30):
            local_idx = episode_start + offset_in_episode
            observation = dataset.assemble_frame_at(0, local_idx)["observation"]
            expected = np.stack(
                [
                    reference.assemble_frame_at(0, max(episode_start, local_idx - frames))["observation"]["state"]
                    for frames in lag_frames
                ]
            )
            np.testing.assert_array_equal(observation["state_history"], expected)
            np.testing.assert_array_equal(
                observation["state_history_is_pad"], [offset_in_episode - frames < 0 for frames in lag_frames]
            )


@pytest.mark.parametrize(
    ("fps_numerator", "fps_denominator"),
    [(10, 1), (15, 1), (24, 1), (24000, 1001), (25, 1), (30000, 1001), (30, 1), (50, 1), (60, 1), (120, 1)],
)
def test_nearest_frame_rounding_agrees_with_exact_rational_rounding_of_every_tenth_of_a_second_lag(
    fps_numerator, fps_denominator
):
    fps = fps_numerator / fps_denominator
    dataset = _state_window_stub(rl_mode=True, lags=_TENTH_SECOND_LAGS, lag_rounding="nearest_frame")
    exact_frames = tuple(
        math.floor(Fraction(step, 10) * Fraction(fps_numerator, fps_denominator) + Fraction(1, 2))
        for step in range(1, 16)
    )

    assert dataset._state_history_frames(fps) == exact_frames
    assert dataset._state_history_offsets(fps) == [-frames / fps for frames in reversed(exact_frames)]


@pytest.mark.parametrize(
    ("lag_in_frames", "expected_frames"),
    [(2.4, 2), (2.5 - 0.5e-6, 3), (2.5, 3), (2.5 + 2e-6, 3), (2.5 - 2e-6, 2), (2.6, 3)],
    ids=["below_half", "just_inside_the_tolerance", "half", "above_half", "just_outside_the_tolerance", "far_above"],
)
def test_nearest_frame_rounding_sends_half_a_frame_up_within_a_millionth_of_a_frame_and_not_beyond(
    lag_in_frames, expected_frames
):
    fps = 30.0
    dataset = _state_window_stub(rl_mode=True, lags=(lag_in_frames / fps,), lag_rounding="nearest_frame")

    assert dataset._state_history_frames(fps) == (expected_frames,)


@pytest.mark.parametrize(
    ("lag_in_frames", "is_whole_frames"),
    [(3.0, True), (3.0 + 0.5e-6, True), (3.0 - 0.5e-6, True), (3.0 + 2e-6, False), (3.0 - 2e-6, False)],
    ids=["whole", "just_above", "just_below", "above_by_more_than_the_tolerance", "below_by_more_than_the_tolerance"],
)
def test_exact_rounding_accepts_a_lag_within_a_millionth_of_a_frame_and_refuses_one_further_off(
    lag_in_frames, is_whole_frames
):
    fps = 30.0
    dataset = _state_window_stub(rl_mode=True, lags=(lag_in_frames / fps,), lag_rounding="exact")

    if is_whole_frames:
        assert dataset._state_history_frames(fps) == (3,)
    else:
        with pytest.raises(ValueError, match="not whole frames"):
            dataset._state_history_frames(fps)


@pytest.mark.parametrize(("lag_seconds", "lag_frames"), [(0.07, 2), (0.1, 3), (0.2, 6)])
def test_state_history_pad_counts_the_rounded_frame_of_each_lag_at_29_97_fps(lag_seconds, lag_frames):
    """A lag of 70 ms at 29.97 fps is 2.1 frames, which the loader reads as 2 whole frames: the frame 2 into its episode
    has a real row there, where a client that places the lag in continuous time is 3 ms before its first tick."""
    fps = 30000 / 1001
    dataset = _state_window_stub(rl_mode=False, lags=(lag_seconds,), lag_rounding="nearest_frame")
    dataset._episode_boundaries = [np.asarray([[0, 100]])]
    dataset._handles = [types.SimpleNamespace(video_delay_frames=None)]

    assert dataset._state_history_frames(fps) == (lag_frames,)
    for local_idx in (lag_frames - 1, lag_frames, lag_frames + 1):
        np.testing.assert_array_equal(dataset._state_history_is_pad(0, local_idx, fps), [local_idx < lag_frames])


def test_legacy_fifteen_lag_state_history_is_read_at_whole_frames_of_a_30_fps_tree(tmp_path):
    episode_lengths = (80, 100, 60)
    loader_testing.write_history_tree(tmp_path, episode_lengths)
    dataset = loader_testing.open_history_tree(tmp_path, lags=_TENTH_SECOND_LAGS)
    lag_frames = tuple(3 * step for step in range(1, 16))
    assert dataset._state_history_frames(30.0) == lag_frames
    episode_starts = np.cumsum((0, *episode_lengths[:-1])).tolist()

    for episode_start, joints in zip(episode_starts, loader_testing.history_tree_joints(episode_lengths), strict=True):
        for offset_in_episode in (0, 3, 20, 44, 45, 46, 50):
            observation = dataset.assemble_frame_at(0, episode_start + offset_in_episode)["observation"]
            expected = np.stack([joints[max(0, offset_in_episode - frames)] for frames in lag_frames])
            assert observation["state_history"].shape == (15, 14)
            np.testing.assert_array_equal(observation["state"], joints[offset_in_episode])
            np.testing.assert_array_equal(observation["state_history"], expected)
            np.testing.assert_array_equal(
                observation["state_history_is_pad"], [offset_in_episode - frames < 0 for frames in lag_frames]
            )


@pytest.mark.parametrize(
    ("lags", "message"),
    [
        ((0.0,), "positive and finite"),
        ((-0.1,), "positive and finite"),
        ((float("nan"),), "positive and finite"),
        ((float("inf"),), "positive and finite"),
        ((0.2, 0.1), "strictly increasing"),
        ((0.1, 0.1), "strictly increasing"),
    ],
)
def test_state_history_lags_must_be_positive_and_strictly_increasing(tmp_path, lags, message):
    with pytest.raises(ValueError, match=message):
        loader_testing.open_history_tree(tmp_path, lags=lags)


def test_state_history_lags_off_the_frame_grid_raise_at_construction(tmp_path):
    loader_testing.write_history_tree(tmp_path, (60, 70), native_fps=25)

    loader_testing.open_history_tree(tmp_path, lags=(0.2,))
    with pytest.raises(ValueError, match=r"unavailable for history: .*not whole frames at 25\.0 fps"):
        loader_testing.open_history_tree(tmp_path, lags=(0.1,))


def test_state_history_lags_off_the_frame_grid_raise_even_when_the_leaf_keeps_no_frames(tmp_path):
    loader_testing.write_history_tree(tmp_path, (60, 70), native_fps=25)

    # The control builds, so the raise below comes from the lags rather than from the empty leaf.
    assert len(loader_testing.open_history_tree(tmp_path, lags=(0.2,), keep_episode_indices=()).global_index) == 0
    with pytest.raises(ValueError, match=r"unavailable for history: .*not whole frames at 25\.0 fps"):
        loader_testing.open_history_tree(tmp_path, lags=(0.1,), keep_episode_indices=())


def test_assembling_a_frame_without_the_history_the_loader_was_asked_for_raises(tmp_path, monkeypatch):
    loader_testing.write_history_tree(tmp_path, (80,))
    dataset = loader_testing.open_history_tree(tmp_path, lags=_HISTORY_LAGS)
    extract = dataset._extract_state_and_actions
    monkeypatch.setattr(
        dataset, "_extract_state_and_actions", lambda frame, ds_idx: extract(frame, ds_idx)._replace(state_history=None)
    )

    with pytest.raises(ValueError, match="returned no state_history"):
        dataset.assemble_frame_at(0, 40)


def test_projected_state_windows_must_match_the_requested_history_window():
    dataset = _state_window_stub(rl_mode=True, lags=(0.1, 0.2))
    dataset._dataset_fps = [10.0]
    action = np.zeros((6, 2), dtype=np.float32)

    transition = dataset._transition_from_projected_windows(
        np.arange(8, dtype=np.float32).reshape(4, 2), action, ds_idx=0
    )
    np.testing.assert_array_equal(transition.current_state, [4.0, 5.0])
    np.testing.assert_array_equal(transition.next_state, [6.0, 7.0])
    np.testing.assert_array_equal(transition.state_history, [[2.0, 3.0], [0.0, 1.0]])
    for wrong_window in (np.zeros((3, 2), dtype=np.float32), np.zeros((5, 2), dtype=np.float32), np.zeros(2)):
        with pytest.raises(ValueError, match="Expected a state window of 2 history rows"):
            dataset._transition_from_projected_windows(wrong_window, action, ds_idx=0)


def test_argus_steps_prompt_the_latents_of_the_episodes_they_label():
    # Episode 0 (frames 0-4) has steps "reach" over frames 0-1 and "grasp" over 2-3; episode 1 has none.
    steps = argus_step_tables.EpisodeStepPrompts(
        episode_keys=np.array([0]),
        episode_step_slices=np.array([[0, 2]]),
        step_start_frame=np.array([0, 2], dtype=np.int32),
        step_end_frame=np.array([2, 4], dtype=np.int32),
        step_text_utf8=np.frombuffer(b"reachgrasp", dtype=np.uint8),
        step_text_offsets=np.array([0, 5, 10]),
    )
    loader = _latent_prompt_stub(
        _latent_prompt_frame_offsets=((0.0,), (2.0,), (3.0,)),
        _episode_boundaries=[np.array([[0, 5], [5, 9]])],
        _dataset_fps=[1.0],
        _argus_step_prompts=steps,
        _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: ["task"] * len(frames),
        _drops_instruction=lambda prompt: False,
    )
    verbatim_key = text_embedding_lookup.VERBATIM_PROMPTS_KEY

    labelled = {"prompt": "task"}
    labelled_prompts = lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, labelled, {}, 0, 1)
    unlabelled = {"prompt": "task"}
    unlabelled_prompts = lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, unlabelled, {}, 0, 6)

    # The frame after the last step reads the previous latent's step; the sample's prompt stays the dataset's.
    assert labelled_prompts == ("reach", "grasp", "grasp")
    assert labelled == {"prompt": "task", verbatim_key: True}
    assert unlabelled_prompts == ("task", "task", "task")
    assert unlabelled == {"prompt": "task", verbatim_key: False}


def test_argus_step_captions_prompt_the_samples_of_the_episodes_they_label():
    steps = argus_step_tables.EpisodeStepPrompts(
        episode_keys=np.array([0]),
        episode_step_slices=np.array([[0, 2]]),
        step_start_frame=np.array([2, 3], dtype=np.int32),
        step_end_frame=np.array([3, 4], dtype=np.int32),
        step_text_utf8=np.frombuffer(b"reachgrasp", dtype=np.uint8),
        step_text_offsets=np.array([0, 5, 10]),
        episode_caption_utf8=np.frombuffer(b"Fold shorts", dtype=np.uint8),
        episode_caption_offsets=np.array([0, 11]),
    )
    loader = _latent_prompt_stub(
        _latent_prompt_frame_offsets=((0.0,), (2.0,), (3.0,)),
        _episode_boundaries=[np.array([[0, 5], [5, 9]])],
        _dataset_fps=[1.0],
        _argus_step_prompts=steps,
        _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: ["subtask"] * len(frames),
        _drops_instruction=lambda prompt: False,
    )

    labelled = {"prompt": "subtask"}
    labelled_prompts = lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, labelled, {}, 0, 0)
    unlabelled = {"prompt": "subtask"}
    unlabelled_prompts = lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, unlabelled, {}, 0, 6)

    # The first latent's frame lies before the first step, so it takes the sample's prompt: the episode's caption.
    assert labelled_prompts == ("Fold shorts", "reach", "grasp")
    assert labelled["prompt"] == "Fold shorts"
    assert unlabelled_prompts == ("subtask", "subtask", "subtask")
    assert unlabelled["prompt"] == "subtask"


def _step_prompts(
    episode_keys: list[int],
    steps_per_episode: list[list[tuple[int, int, str]]],
    *,
    goals_per_step: list[list[tuple[str, str]]] | None = None,
    relabel_probability: list[float] | None = None,
) -> argus_step_tables.EpisodeStepPrompts:
    """Packed step prompts of the episodes `episode_keys`, each with its `(start, end, text)` steps; with
    `goals_per_step`, every step's relabelled `(kind, text)` goals and its `relabel_probability`."""
    counts = np.array([len(steps) for steps in steps_per_episode])
    ends = np.cumsum(counts)
    flat_steps = [step for steps in steps_per_episode for step in steps]
    texts = [text.encode() for _, _, text in flat_steps]
    goal_fields: dict[str, Any] = {}
    if goals_per_step is not None:
        assert relabel_probability is not None
        flat_goals = [goal for goals in goals_per_step for goal in goals]
        kinds = tuple(sorted({kind for kind, _ in flat_goals}))
        goal_texts = [text.encode() for _, text in flat_goals]
        goal_fields = {
            "goal_kinds": kinds,
            "step_goal_offsets": np.concatenate([[0], np.cumsum([len(goals) for goals in goals_per_step])]),
            "step_relabel_probability": np.array(relabel_probability, dtype=np.float32),
            "goal_kind_index": np.array([kinds.index(kind) for kind, _ in flat_goals], dtype=np.int8),
            "goal_text_utf8": np.frombuffer(b"".join(goal_texts), dtype=np.uint8),
            "goal_text_offsets": np.concatenate([[0], np.cumsum([len(text) for text in goal_texts])]),
        }
    return argus_step_tables.EpisodeStepPrompts(
        episode_keys=np.array(episode_keys),
        episode_step_slices=np.stack([ends - counts, ends], axis=1),
        step_start_frame=np.array([start for start, _, _ in flat_steps], dtype=np.int32),
        step_end_frame=np.array([end for _, end, _ in flat_steps], dtype=np.int32),
        step_text_utf8=np.frombuffer(b"".join(texts), dtype=np.uint8),
        step_text_offsets=np.concatenate([[0], np.cumsum([len(text) for text in texts])]),
        **goal_fields,
    )


def test_flora_steps_are_drawn_with_their_probability_where_argus_also_labels():
    # Both tables label episode 0; only Argus labels episode 1 (key 1, frames 5-9).
    flora = _step_prompts([0], [[(0, 5, "flora step")]])
    argus = _step_prompts([0, 1], [[(0, 5, "argus step")], [(0, 4, "argus only")]])

    def first_latent_prompt(flora_probability: float, local_idx: int, *, trajectory_mode: bool = False) -> str:
        loader = _latent_prompt_stub(
            _latent_prompt_frame_offsets=((0.0,),),
            _episode_boundaries=[np.array([[0, 5], [5, 10]])],
            _dataset_fps=[1.0],
            _argus_step_prompts=argus,
            _flora_step_prompts=flora,
            _flora_step_probability=flora_probability,
            _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: ["task"] * len(frames),
            _drops_instruction=lambda prompt: False,
        )
        return lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(
            loader, {"prompt": "task"}, {}, 0, local_idx, trajectory_mode=trajectory_mode
        )[0]

    assert first_latent_prompt(1.0, 1) == "flora step"
    assert first_latent_prompt(0.0, 1) == "argus step"
    assert first_latent_prompt(1.0, 6) == "argus only"
    np.random.seed(0)
    draws = [first_latent_prompt(0.8, 1) for _ in range(2000)]
    assert 0.77 < draws.count("flora step") / len(draws) < 0.83
    # Validation (trajectory mode) always reads the table drawn more often.
    assert {first_latent_prompt(0.8, 1, trajectory_mode=True) for _ in range(50)} == {"flora step"}
    assert {first_latent_prompt(0.2, 1, trajectory_mode=True) for _ in range(50)} == {"argus step"}


def test_now_next_prompts_give_every_latent_the_step_worked_toward_and_the_next():
    # Episode 0 (frames 0-19): "reach." over 0-4, a gap over 5-6, "grasp" over 7-11, "End" over 12-13 (dropped by
    # the instruction filters), "lift" over 14-17, then nothing. Episode 1 (frames 20-24) has no steps.
    steps = _step_prompts([0], [[(0, 5, "reach."), (7, 12, "grasp"), (12, 14, "End"), (14, 18, "lift")]])
    loader = _latent_prompt_stub(
        _latent_prompt_frame_offsets=((0.0,), (1.0,), (2.0,)),
        _episode_boundaries=[np.array([[0, 20], [20, 25]])],
        _dataset_fps=[1.0],
        _flora_step_prompts=steps,
        _now_next_prompts=True,
        _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: ["task"] * len(frames),
        _drops_instruction=lambda prompt: prompt == "End",
    )
    verbatim_key = text_embedding_lookup.VERBATIM_PROMPTS_KEY

    def sample(local_idx: int) -> tuple[tuple[str, ...], dict[str, Any]]:
        frame = {"prompt": "task"}
        return lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, frame, {}, 0, local_idx), frame

    # Between steps and on a dropped step, the sample works toward the next step.
    expected_by_start = {
        2: "Now: reach. Next: grasp.",
        5: "Now: grasp. Next: lift.",
        8: "Now: grasp. Next: lift.",
        12: "Now: lift.",
        15: "Now: lift.",
    }
    for local_idx, expected in expected_by_start.items():
        prompts, frame = sample(local_idx)
        assert prompts == (expected,) * 3
        assert frame == {"prompt": expected, verbatim_key: True}
    # After the last step and in an episode without steps, there is no step to work toward, so the sample keeps its
    # own prompt.
    for local_idx in (19, 22):
        prompts, frame = sample(local_idx)
        assert prompts == ("task",) * 3
        assert frame == {"prompt": "task", verbatim_key: False}


def test_now_prompts_without_next_name_the_current_step_alone():
    steps = _step_prompts([0], [[(0, 5, "reach."), (7, 12, "grasp")]])
    loader = _latent_prompt_stub(
        _latent_prompt_frame_offsets=((0.0,), (1.0,)),
        _episode_boundaries=[np.array([[0, 20]])],
        _dataset_fps=[1.0],
        _flora_step_prompts=steps,
        _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: ["task"] * len(frames),
    )
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_now_next_prompts(loader, without_next=True)
    for local_idx, expected in ((2, "Now: reach."), (8, "Now: grasp.")):
        frame = {"prompt": "task"}
        prompts = lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, frame, {}, 0, local_idx)
        assert prompts == (expected,) * 2
        assert frame["prompt"] == expected


def test_the_loaders_now_next_text_is_the_formatter_the_serving_client_writes_with():
    spread = "Spread the red T-shirt flat on the table with both hands."
    place = "place the plastic bottle in the bin with the right hand."
    fold = "Fold the sleeve"
    steps = _step_prompts([0], [[(0, 5, spread), (5, 10, place), (10, 15, fold)]])
    loader = _latent_prompt_stub()
    now_and_next_by_frame = {2: (spread, place), 7: (place, fold), 12: (fold, None)}

    for frame, (now, following) in now_and_next_by_frame.items():
        text = lerobot_rl_dataset.BaseLeRobotRlDataset._now_next_prompt(loader, steps, 0, 0, frame)
        assert text == prompt_style.now_next_prompt(now, following), frame
    assert lerobot_rl_dataset.BaseLeRobotRlDataset._now_next_prompt(loader, steps, 0, 0, 7) == (
        "Now: place the plastic bottle in the bin with the right hand. Next: Fold the sleeve."
    )
    assert lerobot_rl_dataset.BaseLeRobotRlDataset._now_next_prompt(loader, steps, 0, 0, 12) == "Now: Fold the sleeve."


def test_now_next_prompts_fall_back_to_the_other_table_after_the_drawn_tables_last_step():
    # Flora has a gap over frames 3-5 of episode 0, where Argus has a step; Argus has none over frames 7-9.
    flora = _step_prompts([0], [[(0, 3, "flora reach"), (6, 10, "flora grasp")]])
    argus = _step_prompts([0], [[(0, 6, "argus reach"), (6, 7, "argus close")]])

    def sample(flora_probability: float, local_idx: int) -> str:
        loader = _latent_prompt_stub(
            _latent_prompt_frame_offsets=((0.0,),),
            _episode_boundaries=[np.array([[0, 10]])],
            _dataset_fps=[1.0],
            _flora_step_prompts=flora,
            _argus_step_prompts=argus,
            _flora_step_probability=flora_probability,
            _now_next_prompts=True,
            _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: ["task"] * len(frames),
            _drops_instruction=lambda prompt: False,
        )
        return lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, {"prompt": "task"}, {}, 0, local_idx)[0]

    assert sample(1.0, 1) == "Now: flora reach. Next: flora grasp."
    assert sample(1.0, 4) == "Now: flora grasp."
    assert sample(0.0, 4) == "Now: argus reach. Next: argus close."
    assert sample(0.0, 8) == "Now: flora grasp."


def _gap_frame_steps() -> argus_step_tables.EpisodeStepPrompts:
    """Episode 0 (frames 0-14): "reach." over 2-4, a gap over 5-6, "grasp" over 7-9, "End" (dropped by the instruction
    filters) over 10-11, "lift" over 12, then nothing."""
    return _step_prompts([0], [[(2, 5, "reach."), (7, 10, "grasp"), (10, 12, "End"), (12, 13, "lift")]])


def _gap_frame_prompt(start: int, **loader_fields: Any) -> str:
    loader = _latent_prompt_stub(
        _latent_prompt_frame_offsets=((0.0,),),
        _episode_boundaries=[np.array([[0, 15]])],
        _dataset_fps=[1.0],
        _flora_step_prompts=_gap_frame_steps(),
        _now_next_prompts=True,
        _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: ["task"] * len(frames),
        _drops_instruction=lambda prompt: prompt == "End",
        **loader_fields,
    )
    return lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, {"prompt": "task"}, {}, 0, start)[0]


def test_covering_step_only_prompts_name_a_step_only_where_a_usable_step_covers_the_frame():
    """The covering-step rule of the now/next prompt style: a frame before the first step, between
    steps or in a dropped step has no current step, so its sample keeps its own prompt."""
    expected_by_start = {
        0: "task",  # before the first step
        3: "Now: reach. Next: grasp.",
        5: "task",  # between steps
        6: "task",
        8: "Now: grasp. Next: lift.",
        10: "task",  # in the dropped step
        11: "task",
        12: "Now: lift.",
        13: "task",  # after the last step
        14: "task",
    }
    for start, expected in expected_by_start.items():
        assert _gap_frame_prompt(start, _now_next_step_rule="covering_step_only") == expected, start


def test_toward_next_step_prompts_name_the_next_step_for_frames_outside_every_usable_step():
    expected_by_start = {
        0: "Now: reach. Next: grasp.",
        3: "Now: reach. Next: grasp.",
        5: "Now: grasp. Next: lift.",
        6: "Now: grasp. Next: lift.",
        8: "Now: grasp. Next: lift.",
        10: "Now: lift.",
        11: "Now: lift.",
        12: "Now: lift.",
        13: "task",
        14: "task",
    }
    for start, expected in expected_by_start.items():
        assert _gap_frame_prompt(start) == expected, start
        assert _gap_frame_prompt(start, _now_next_step_rule="toward_next_step") == expected, start


def test_covering_step_only_prompts_fall_back_to_the_other_table_where_the_drawn_one_has_no_current_step():
    # Flora has a gap over frames 3-5 where Argus has a step, and no step before frame 1.
    flora = _step_prompts([0], [[(1, 3, "flora reach"), (6, 10, "flora grasp")]])
    argus = _step_prompts([0], [[(0, 6, "argus reach"), (6, 7, "argus close")]])

    def sample(rule: str, local_idx: int) -> str:
        loader = _latent_prompt_stub(
            _latent_prompt_frame_offsets=((0.0,),),
            _episode_boundaries=[np.array([[0, 10]])],
            _dataset_fps=[1.0],
            _flora_step_prompts=flora,
            _argus_step_prompts=argus,
            _flora_step_probability=1.0,
            _now_next_prompts=True,
            _now_next_step_rule=rule,
            _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: ["task"] * len(frames),
            _drops_instruction=lambda prompt: False,
        )
        return lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(loader, {"prompt": "task"}, {}, 0, local_idx)[0]

    assert sample("covering_step_only", 0) == "Now: argus reach. Next: argus close."
    assert sample("covering_step_only", 4) == "Now: argus reach. Next: argus close."
    assert sample("covering_step_only", 8) == "Now: flora grasp."
    assert sample("toward_next_step", 4) == "Now: flora grasp."
    assert sample("toward_next_step", 0) == "Now: flora reach. Next: flora grasp."


def test_use_now_next_prompts_defaults_to_the_next_step_rule_and_validates_a_given_one():
    loader = _latent_prompt_stub(_latent_prompt_frame_offsets=((0.0,),))

    lerobot_rl_dataset.BaseLeRobotRlDataset.use_now_next_prompts(loader)
    assert loader._now_next_step_rule == "toward_next_step"
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_now_next_prompts(loader, "covering_step_only")
    assert loader._now_next_step_rule == "covering_step_only"
    with pytest.raises(ValueError, match="step_rule must be one of"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_now_next_prompts(loader, "sometimes")


def test_unscored_action_mask_clears_only_the_named_groups():
    mapping = unified_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D
    groups_by_name = {group.name: group for group in mapping.target_spec.dimensions}

    action_mask = lerobot_rl_dataset.unscored_action_mask(mapping, ("left_gripper", "right_gripper"))

    expected = mapping.get_action_mask().astype(bool)
    for name in ("left_gripper", "right_gripper"):
        expected[groups_by_name[name].start_idx : groups_by_name[name].end_idx] = False
    np.testing.assert_array_equal(action_mask, expected)
    assert action_mask.sum() == mapping.get_action_mask().sum() - 2
    np.testing.assert_array_equal(lerobot_rl_dataset.unscored_action_mask(mapping, ()), mapping.get_action_mask())


def test_unscored_action_mask_rejects_unknown_groups():
    with pytest.raises(ValueError, match="not groups of the unified action space"):
        lerobot_rl_dataset.unscored_action_mask(
            unified_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D, ("gripper",)
        )


def test_require_gripper_openings_rejects_only_non_finite_openings():
    state_space = unified_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D.target_spec
    gripper_dimensions = [dimension for dimension in state_space.dimensions if dimension.name.endswith("_gripper")]
    assert len(gripper_dimensions) == 2
    state = np.zeros((3, state_space.total_dim), dtype=np.float32)
    lerobot_rl_dataset.require_gripper_openings(state, state_space, sample="repo frame 7")

    # Poses are not openings: a non-finite one passes.
    state[1, 0] = np.nan
    lerobot_rl_dataset.require_gripper_openings(state, state_space, sample="repo frame 7")

    state[2, gripper_dimensions[1].start_idx] = np.nan
    with pytest.raises(ValueError, match="repo frame 7: the state's right_gripper opening is not finite"):
        lerobot_rl_dataset.require_gripper_openings(state, state_space, sample="repo frame 7")


def test_only_loaders_that_keep_windows_without_gripper_values_may_lack_openings():
    def loader(loader_class, **attributes):
        dataset = loader_class.__new__(loader_class)
        for name, value in attributes.items():
            setattr(dataset, name, value)
        return dataset

    assert not loader(lerobot_rl_dataset.BaseLeRobotRlDataset)._may_lack_gripper_openings()
    assert not loader(hifi_umi_lerobot_dataset.HifiUmiLeRobotDataset)._may_lack_gripper_openings()
    assert loader(human_1m_lerobot_dataset.Human1mLeRobotDataset)._may_lack_gripper_openings()


def _right_arm_only(mapping: unified_spaces.ActionSpaceMapping) -> unified_spaces.ActionSpaceMapping:
    """`mapping` restricted to the source groups it maps into the right arm, as for a single-arm robot."""
    right = mapping.target_spec.arm_dimension_mask("right")
    kept = {name: span for name, span in mapping.dimension_mapping.items() if right[span[0] : span[1]].all()}
    source_dims = tuple(dim for dim in mapping.source_spec.dimensions if dim.name in kept)
    offsets = np.cumsum([0, *(dim.dim for dim in source_dims)])
    source_spec = unified_spaces.StateActionSpaceSpec(
        total_dim=int(offsets[-1]),
        dimensions=tuple(
            dataclasses.replace(dim, start_idx=int(start), end_idx=int(start) + dim.dim)
            for dim, start in zip(source_dims, offsets[:-1], strict=True)
        ),
    )
    return unified_spaces.ActionSpaceMapping(
        source_spec=source_spec, target_spec=mapping.target_spec, dimension_mapping=kept
    )


def _arm_presence_stub(state_mapping, action_mapping):
    return types.SimpleNamespace(
        _unified_state_mapping=state_mapping,
        _action_chunk_mapping=action_mapping,
        _unified_action_mask=lerobot_rl_dataset.unscored_action_mask(action_mapping, ()),
    )


def test_configure_arm_presence_rejects_a_mapping_that_populates_the_absent_arm():
    stub = _arm_presence_stub(
        unified_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D,
        unified_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D,
    )
    with pytest.raises(ValueError, match="populates the absent left arm"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.configure_arm_presence(stub, ("left",), emits_arm_present=True)


def test_absent_arms_get_the_placeholder_and_samples_their_presence_flags():
    stub = _arm_presence_stub(
        _right_arm_only(unified_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D),
        _right_arm_only(unified_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D),
    )
    lerobot_rl_dataset.BaseLeRobotRlDataset.configure_arm_presence(stub, ("left",), emits_arm_present=True)
    assert stub._absent_arms == ("left",)
    assert stub._emits_arm_present

    actions = np.full((4, 20), 0.5, dtype=np.float32)
    filled = lerobot_rl_dataset.BaseLeRobotRlDataset._fill_absent_arms(
        stub, actions, unified_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC
    )

    left = unified_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC.arm_dimension_mask("left")
    np.testing.assert_array_equal(filled[:, ~left], 0.5)
    np.testing.assert_array_equal(filled[:, [6, 7, 8, 9, 10, 11]], np.tile([1, 0, 0, 0, 1, 0], (4, 1)))
    assert filled.dtype == np.float32


def test_flora_step_returns_count_down_to_each_step_end_and_mask_frames_without_one():
    # Episode 0 (frames 0-9): "reach" over 0-2, a gap over 3-4, "grasp" over 5-7, then nothing. Episode 1 (frames
    # 10-14) has no Flora steps.
    steps = _step_prompts([0], [[(0, 3, "reach"), (5, 8, "grasp")]])
    loader = _latent_prompt_stub(
        _episode_boundaries=[np.array([[0, 10], [10, 15]])],
        _flora_step_prompts=steps,
        _rl_mode=True,
        _discount=0.5,
        _reward_scale=1.0,
        _reward_bias=0.0,
        _mc_returns=[np.zeros(15, dtype=np.float32)],
        _datasets=[types.SimpleNamespace(name="dataset")],
        _dataset_fps=[lerobot_rl_dataset.FLORA_RETURN_DISCOUNT_FPS],
    )
    loader._mc_returns_from_reward_done = types.MethodType(
        lerobot_rl_dataset.BaseLeRobotRlDataset._mc_returns_from_reward_done, loader
    )
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_step_returns(loader)

    # Each step's last frame (2 and 7) is a success; the gap frames 3-4 count down to the end of "grasp".
    expected = [0.25, 0.5, 1.0, 0.0625, 0.125, 0.25, 0.5, 1.0]
    np.testing.assert_allclose(loader._mc_returns[0][:8], expected)
    assert np.isnan(loader._mc_returns[0][8:]).all()
    assert loader._flora_step_returns

    def sample(local_idx: int) -> dict[str, Any]:
        # The dataset's own targets, which Flora's replace.
        frame = {"mc_return": np.float32(9.0), "value_target_valid": np.ones((), dtype=bool)}
        lerobot_rl_dataset.BaseLeRobotRlDataset._apply_flora_step_return(loader, frame, 0, local_idx)
        return frame

    assert sample(4)["mc_return"] == np.float32(0.125)
    assert sample(4)["value_target_valid"]
    for local_idx in (8, 12):
        assert sample(local_idx)["mc_return"] == 0.0
        assert not sample(local_idx)["value_target_valid"]


def test_flora_step_returns_skip_steps_the_instruction_filters_drop():
    # "reach" over frames 0-2, a dropped "End" over 3-4, "grasp" over 5-7: frames 3-4 count down to the end of
    # "grasp", the step their now/next prompt names, and a trailing dropped step has no target.
    steps = _step_prompts([0], [[(0, 3, "reach"), (3, 5, "End"), (5, 8, "grasp"), (8, 10, "End")]])
    loader = _latent_prompt_stub(
        _episode_boundaries=[np.array([[0, 10]])],
        _flora_step_prompts=steps,
        _rl_mode=True,
        _discount=0.5,
        _reward_scale=1.0,
        _reward_bias=0.0,
        _mc_returns=[None],
        _datasets=[types.SimpleNamespace(name="dataset")],
        _dataset_fps=[lerobot_rl_dataset.FLORA_RETURN_DISCOUNT_FPS],
        _drops_instruction=lambda prompt: prompt == "End",
    )
    loader._mc_returns_from_reward_done = types.MethodType(
        lerobot_rl_dataset.BaseLeRobotRlDataset._mc_returns_from_reward_done, loader
    )
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_step_returns(loader)

    np.testing.assert_allclose(loader._mc_returns[0][:8], [0.25, 0.5, 1.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    assert np.isnan(loader._mc_returns[0][8:]).all()
    assert lerobot_rl_dataset.BaseLeRobotRlDataset._now_next_prompt(loader, steps, 0, 0, 3) == "Now: grasp."


def test_flora_step_returns_reject_steps_past_the_episode_end():
    loader = _latent_prompt_stub(
        _episode_boundaries=[np.array([[0, 4]])],
        _flora_step_prompts=_step_prompts([0], [[(0, 6, "reach")]]),
        _rl_mode=True,
        _discount=0.5,
        _reward_scale=1.0,
        _reward_bias=0.0,
        _mc_returns=[None],
        _datasets=[types.SimpleNamespace(name="dataset")],
        _dataset_fps=[30.0],
    )
    with pytest.raises(ValueError, match="past the end"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_step_returns(loader)


def test_flora_step_returns_discount_per_second_whatever_the_frame_rate():
    # One step over rows 0-5 at half the reference rate: each row carries two reference rows' worth of discount.
    loader = _latent_prompt_stub(
        _episode_boundaries=[np.array([[0, 6]])],
        _flora_step_prompts=_step_prompts([0], [[(0, 6, "reach")]]),
        _rl_mode=True,
        _discount=0.5,
        _reward_scale=1.0,
        _reward_bias=0.0,
        _mc_returns=[None],
        _datasets=[types.SimpleNamespace(name="dataset")],
        _dataset_fps=[lerobot_rl_dataset.FLORA_RETURN_DISCOUNT_FPS / 2],
    )
    loader._mc_returns_from_reward_done = types.MethodType(
        lerobot_rl_dataset.BaseLeRobotRlDataset._mc_returns_from_reward_done, loader
    )
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_step_returns(loader)
    np.testing.assert_allclose(loader._mc_returns[0], 0.25 ** np.arange(5, -1, -1))


def test_specs_with_their_own_row_rate_cannot_read_composites():
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="droid_14.2hz", repo_id="stub/repo", weight=1.0, composite_videos_dir="/composites", row_rate_hz=14.2
    )

    with pytest.raises(ValueError, match="own row rate read composite videos"):
        lerobot_rl_dataset.BaseLeRobotRlDataset(datasets=(spec,), action_chunk_size=1, image_views=(_CROP_VIEW,))


def _goal_transition_loader(
    steps: argus_step_tables.EpisodeStepPrompts, *, action_chunk_size: int = 3
) -> types.SimpleNamespace:
    """A stand-in loader over one 12-frame episode whose prediction video ends 3 rows after the start frame and whose
    next state is read `action_chunk_size` rows after it, with Flora step returns in use."""
    fps = lerobot_rl_dataset.FLORA_RETURN_DISCOUNT_FPS
    loader = _latent_prompt_stub(
        _latent_prompt_frame_offsets=((0.0,),),
        _episode_boundaries=[np.array([[0, 12]])],
        _flora_step_prompts=steps,
        _now_next_prompts=True,
        _rl_mode=True,
        _discount=0.5,
        _reward_scale=1.0,
        _reward_bias=0.0,
        _mc_returns=[np.zeros(12, dtype=np.float32)],
        _datasets=[types.SimpleNamespace(name="dataset")],
        _dataset_fps=[fps],
        _image_views=(
            types.SimpleNamespace(output_key="observation_video", offsets=(0.0,)),
            types.SimpleNamespace(output_key="prediction_video", offsets=(1 / fps, 3 / fps)),
        ),
        _action_chunk_size=action_chunk_size,
        _action_fps=None,
        _global_index=np.stack([np.zeros(12, dtype=np.int32), np.arange(12, dtype=np.int32)], axis=1),
    )
    for method in (
        "_mc_returns_from_reward_done",
        "_episode_end_for_frame",
        "_resamples_at",
        "_prediction_view",
        "_action_step_rate",
        "_goal_transition_successor_rows",
        "_has_goal_transition_successor",
        "_apply_flora_step_return",
        "_apply_flora_goal_transition",
    ):
        setattr(loader, method, types.MethodType(getattr(lerobot_rl_dataset.BaseLeRobotRlDataset, method), loader))
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_step_returns(loader)
    return loader


def _goal_transition_sample(
    loader: types.SimpleNamespace, local_idx: int, *, trajectory_mode: bool = False
) -> tuple[dict[str, Any], str | None]:
    """The value fields and prompt of the sample starting at `local_idx`, and its relabelled goal, built in
    `assemble_frame_at`'s order (Flora step return, goal transition, latent prompts) over a frame that holds the
    dataset's own targets, which Flora's replace."""
    frame = {"mc_return": np.float32(9.0), "value_target_valid": np.ones((), dtype=bool), "prompt": "task"}
    loader._apply_flora_step_return(frame, 0, local_idx)
    relabelled_goal = loader._apply_flora_goal_transition(frame, 0, local_idx, trajectory_mode=trajectory_mode)
    lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(
        loader, frame, {}, 0, local_idx, trajectory_mode=trajectory_mode, relabelled_goal=relabelled_goal
    )
    return frame, relabelled_goal


# "reach" over frames 0-2, a gap over 3-4, "grasp" over 5-8, "lift" over 9-11 (the episode's last frames).
_GOAL_TRANSITION_STEPS = [[(0, 3, "reach"), (5, 9, "grasp"), (9, 12, "lift")]]


def test_goal_transitions_under_the_samples_own_prompt_end_at_the_step_end_or_continue_at_the_successor():
    steps = _step_prompts([0], _GOAL_TRANSITION_STEPS, goals_per_step=[[], [], []], relabel_probability=[0, 0, 0])
    loader = _goal_transition_loader(steps)
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)

    # (reward, termination, truncation) by start frame; the successor is 3 rows on and the discount 0.5 per row.
    expected = {
        # The step's last frame (2) comes before the successor (3): its discounted success reward, and a stop.
        0: (0.25, True, False),
        2: (1.0, True, False),
        # From the gap and the start of "grasp", the sample works toward "grasp", whose last frame (8) is at or past
        # the successor.
        3: (0.0, False, False),
        5: (0.0, False, False),
        6: (0.25, True, False),
        # "lift" ends with the episode: a success although no successor frame exists.
        9: (0.25, True, False),
        11: (1.0, True, False),
    }
    for local_idx, (reward, termination, truncation) in expected.items():
        frame, relabelled_goal = _goal_transition_sample(loader, local_idx)
        assert relabelled_goal is None
        assert frame["reward"] == np.float32(reward), local_idx
        assert frame["termination"] is termination, local_idx
        assert frame["truncation"] is truncation, local_idx
        assert frame["value_target_valid"], local_idx
        assert not frame["goal_relabelled"]


def test_goal_transitions_have_no_target_after_the_last_step():
    steps = _step_prompts([0], [[(0, 3, "reach")]], goals_per_step=[[]], relabel_probability=[0])
    loader = _goal_transition_loader(steps)
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)
    frame, relabelled_goal = _goal_transition_sample(loader, 5)
    assert relabelled_goal is None
    assert not frame["value_target_valid"]
    assert frame["reward"] == 0.0
    assert frame["termination"] is False
    assert frame["prompt"] == "task"


def test_relabelled_goals_replace_the_now_step_inside_it_and_continue_without_reward():
    steps = _step_prompts(
        [0],
        _GOAL_TRANSITION_STEPS,
        goals_per_step=[[], [("object", "grasp the cup")], [("scene", "pick up the bowl")]],
        relabel_probability=[0.0, 1.0, 1.0],
    )
    loader = _goal_transition_loader(steps)
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)

    # Frame 6 would end "grasp" under its own prompt; relabelled, the clip does not reach the goal.
    frame, relabelled_goal = _goal_transition_sample(loader, 6)
    assert relabelled_goal == "grasp the cup"
    assert frame["prompt"] == "Now: grasp the cup. Next: lift."
    assert frame["reward"] == 0.0
    assert frame["termination"] is False
    assert frame["truncation"] is False
    assert frame["value_target_valid"]
    assert frame["goal_relabelled"]
    loader._now_next_prompts_include_next = False
    assert _goal_transition_sample(loader, 6)[0]["prompt"] == "Now: grasp the cup."
    loader._now_next_prompts_include_next = True

    # The gap before "grasp" already works toward it, but only frames inside the step are relabelled.
    frame, relabelled_goal = _goal_transition_sample(loader, 4)
    assert relabelled_goal is None
    assert frame["prompt"] == "Now: grasp. Next: lift."
    # "lift" has no successor frame inside the episode, so its samples keep their own prompt.
    frame, relabelled_goal = _goal_transition_sample(loader, 10)
    assert relabelled_goal is None
    assert frame["termination"] is True
    # Trajectory-mode frames read their own prompt.
    frame, relabelled_goal = _goal_transition_sample(loader, 6, trajectory_mode=True)
    assert relabelled_goal is None
    assert frame["reward"] == np.float32(0.25)

    # With probability 0.25, a quarter of the samples inside the step are relabelled.
    loader._flora_step_prompts = dataclasses.replace(
        steps, step_relabel_probability=np.array([0.0, 0.25, 0.0], dtype=np.float32)
    )
    np.random.seed(0)
    relabelled = [_goal_transition_sample(loader, 6)[1] is not None for _ in range(2000)]
    assert 0.2 < np.mean(relabelled) < 0.3


def test_relabelled_goals_draw_the_kind_uniformly_and_then_a_goal_of_that_kind():
    steps = _step_prompts(
        [0],
        [[(0, 9, "grasp")]],
        goals_per_step=[[("object", "a"), ("scene", "b"), ("scene", "c"), ("scene", "d")]],
        relabel_probability=[1.0],
    )
    loader = _goal_transition_loader(steps)
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)
    np.random.seed(0)
    draws = [_goal_transition_sample(loader, 2)[1] for _ in range(3000)]
    shares = {goal: draws.count(goal) / len(draws) for goal in "abcd"}
    assert 0.45 < shares["a"] < 0.55
    for goal in "bcd":
        assert 0.12 < shares[goal] < 0.21


def test_goal_transitions_need_goals_and_a_next_state_at_the_successor():
    steps_without_goals = _step_prompts([0], _GOAL_TRANSITION_STEPS)
    with pytest.raises(ValueError, match="step goals attached"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(_goal_transition_loader(steps_without_goals))

    steps = _step_prompts([0], _GOAL_TRANSITION_STEPS, goals_per_step=[[], [], []], relabel_probability=[0, 0, 0])
    with pytest.raises(ValueError, match="next state is read"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(
            _goal_transition_loader(steps, action_chunk_size=4)
        )
    # A dataset whose frames are all filtered out is not sampled, so its timing is not checked.
    unsampled = _goal_transition_loader(steps, action_chunk_size=4)
    unsampled._global_index = np.zeros((0, 2), dtype=np.int32)
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(unsampled)
    assert unsampled._flora_goal_transitions
    loader = _goal_transition_loader(steps)
    loader._now_next_prompts = False
    with pytest.raises(ValueError, match="now/next prompts"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)
    loader = _goal_transition_loader(steps)
    loader._reward_bias = -1.0
    with pytest.raises(ValueError, match="reward bias"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)
    loader = _goal_transition_loader(steps)
    loader._image_views = loader._image_views[:1]
    with pytest.raises(ValueError, match="exactly one image view"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)
    # Resampled to 30 Hz, a 25 fps dataset reads the next state 0.1 s on, but that is 2.5 of its rows.
    loader = _goal_transition_loader(steps)
    loader._action_fps = lerobot_rl_dataset.FLORA_RETURN_DISCOUNT_FPS
    loader._dataset_fps = [25.0]
    with pytest.raises(ValueError, match="not a whole number of rows"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)


def test_goal_transitions_cannot_combine_with_the_covering_step_only_rule():
    steps = _step_prompts([0], _GOAL_TRANSITION_STEPS, goals_per_step=[[], [], []], relabel_probability=[0, 0, 0])
    loader = _goal_transition_loader(steps)
    loader._now_next_step_rule = "covering_step_only"
    with pytest.raises(ValueError, match="covering_step_only"):
        lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)


def test_excluded_episodes_map_to_their_positions_among_the_sorted_native_indices():
    native_episode_indices = [9, 0, 5, 2]

    positions = lerobot_rl_dataset.excluded_episode_positions(native_episode_indices, {5, 0})

    assert positions == frozenset({0, 2})
    assert lerobot_rl_dataset.excluded_episode_positions(native_episode_indices, ()) == frozenset()


@pytest.mark.parametrize(
    ("fps", "action_fps", "horizon", "rows"),
    [(15.0, 30.0, 30, 15), (30.0, 30.0, 30, 30), (60.0, 30.0, 30, 60), (25.0, 30.0, 3, 2), (15.0, None, 30, 30)],
)
def test_transition_timing_aligns_native_events_state_camera_and_successor_plan(fps, action_fps, horizon, rows):
    # One start bootstraps exactly onto the terminal row. One row later the terminal is inside
    # the reward window. 25 Hz with three 30 Hz steps uses the state's existing round(2.5) rule.
    ds = _stub_dataset(rl_mode=True, action_chunk_size=horizon, episode_starts=[0], episode_ends=[rows + 1])
    ds._dataset_fps = [fps]
    ds._action_fps = action_fps
    ds._global_index = np.array([[0, 0], [0, 1]], dtype=np.int32)
    ds._image_obs_keys = ("top",)
    ds._include_images = True
    ds._discount = 0.9
    features = frozenset({"reward", "is_terminal", "truncation"})
    offsets = ds._build_delta_timestamps(features, fps, ds._datasets[0])
    assert offsets["observation.state"] == offsets["observation.images.top"] == [0.0, rows / fps]
    for key in features:
        assert offsets[key] == [i / fps for i in range(rows)]
    assert ds.transition_has_successor(0, 0)
    assert not ds.transition_has_successor(0, 1)
    np.testing.assert_array_equal(ds.sampled_successor_frame_plan().successor_frame_indices, [rows])

    # The generic discount remains per native row, matching a scan across the unsampled episode.
    rewards = np.zeros(rows + 1, dtype=np.float32)
    rewards[[1, -1]] = [0.5, 1.0]
    terminals = np.arange(rows + 1) == rows
    returns = ds._mc_returns_from_reward_done(rewards, terminals, ds_idx=0)
    reward, done, truncated = ds._compute_rl_fields({"reward": rewards[:-1], "is_terminal": terminals[:-1]}, 0, 0)
    assert not done
    assert not truncated
    np.testing.assert_allclose(reward + 0.9**rows * returns[rows], returns[0], rtol=1e-6)
    reward, done, truncated = ds._compute_rl_fields({"reward": rewards[1:], "is_terminal": terminals[1:]}, 1, 0)
    assert done
    assert not truncated
    np.testing.assert_allclose(reward, returns[1], rtol=1e-6)
    assert ds._compute_rl_fields({"reward": rewards[1:]}, 1, 0)[2]

    ds._uses_fabricated_sparse_reward = [True]
    assert ds._compute_rl_fields({}, 0, 0) == (0.0, False, False)
    reward, done, truncated = ds._compute_rl_fields({}, 1, 0)
    assert done
    assert not truncated
    np.testing.assert_allclose(reward, 0.9 ** (rows - 1), rtol=2e-6)
    ds._validate_no_truncated_transitions(types.SimpleNamespace(features={}), ds._datasets[0], 0, np.array([0, 1]))


def test_transition_timing_rejects_a_nonadvancing_successor():
    ds = _stub_dataset(rl_mode=True, action_chunk_size=1, episode_starts=[0], episode_ends=[5])
    ds._action_fps = 30.0
    with pytest.raises(ValueError, match="does not advance"):
        ds._build_delta_timestamps(frozenset(), 15.0, ds._datasets[0])


@pytest.mark.parametrize(("fps", "rows"), [(15.0, 3), (30.0, 6), (60.0, 12)])
def test_transition_timing_keeps_flora_discount_and_prediction_video_endpoint(fps, rows):
    steps = _step_prompts([0], [[(0, rows, "reach")]], goals_per_step=[[]], relabel_probability=[0])
    loader = _goal_transition_loader(steps, action_chunk_size=6)
    loader._dataset_fps = [fps]
    loader._action_fps = 30.0
    loader._image_views[1].offsets = (1 / fps, 0.2)
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_step_returns(loader)
    lerobot_rl_dataset.BaseLeRobotRlDataset.use_flora_goal_transitions(loader)
    assert loader._goal_transition_successor_rows(0) == rows
    frame, _ = _goal_transition_sample(loader, 0)
    assert frame["termination"]
    assert not frame["truncation"]
    np.testing.assert_allclose(frame["reward"], 0.5 ** ((rows - 1) * 30 / fps), rtol=1e-6)


@pytest.mark.parametrize("action_fps", [None, 30.0])
def test_yam_episode_stats_and_training_frames_use_the_same_action_grid(tmp_path, action_fps):
    lengths = (47, 40, 21)
    loader_testing.write_history_tree(tmp_path, lengths, native_fps=60)
    dataset = loader_testing.open_projected_history_tree(tmp_path, action_fps=action_fps)
    stride = 1 if action_fps is None else 2
    start = 0
    for length, (states, actions) in zip(lengths, dataset.iter_episodes_for_norm_stats(), strict=True):
        offsets = range(0, length, stride)
        assert len(states) == len(actions) == len(offsets)
        for row, offset in enumerate(offsets):
            frame = dataset.assemble_frame_at(0, start + offset)
            assert frame["fps"] == (action_fps or 60)
            np.testing.assert_allclose(states[row], frame["observation"]["state"], atol=1e-5)
            np.testing.assert_allclose(actions[row], frame["actions"][0], atol=1e-5)
        start += length


@pytest.mark.parametrize("commanded_action_groups", [(), ("left_gripper", "right_gripper")])
def test_yam_ninety_step_achieved_action_stats_match_training_chunks(tmp_path, commanded_action_groups):
    from scripts import compute_norm_stats

    loader_testing.write_history_tree(tmp_path, (301,), native_fps=60)
    dataset = loader_testing.open_projected_history_tree(
        tmp_path,
        rl_mode=False,
        action_chunk_size=90,
        achieved_actions=True,
        commanded_action_groups=commanded_action_groups,
    )
    (batch,) = compute_norm_stats.stream_lerobot_norm_stats_batches(
        dataset, action_chunk_size=90, model_action_dim=20, model_state_dim=16
    )
    # 301 frames yield 151 action-grid rows. The last achieved action has no successor.
    assert batch["actions"].shape == (62, 90, 20)
    for start, window in enumerate(batch["actions"]):
        frame = dataset.assemble_frame_at(0, 2 * start)
        real = ~frame["action_is_pad"]
        np.testing.assert_allclose(window[real], frame["actions"][real], atol=1e-5)


def test_yam_commanded_grippers_use_the_command_grid_while_poses_use_achieved_actions(tmp_path):
    loader_testing.write_history_tree(tmp_path, (101,), native_fps=60)

    def actions(**options):
        dataset = loader_testing.open_projected_history_tree(tmp_path, **options)
        ((_, rows),) = dataset.iter_episodes_for_norm_stats()
        return rows

    achieved = actions(achieved_actions=True)
    mixed = actions(achieved_actions=True, commanded_action_groups=("left_gripper", "right_gripper"))
    commanded = actions()
    np.testing.assert_allclose(mixed[:, :18], achieved[:, :18], atol=1e-6)
    np.testing.assert_allclose(mixed[:, 18:], commanded[:, 18:], atol=1e-7)
    assert not np.allclose(achieved[:, 18:], commanded[:, 18:], atol=1e-7)


def test_yam_action_and_video_conditioning_stats_match_both_training_windows(tmp_path):
    from scripts import compute_norm_stats

    loader_testing.write_history_tree(tmp_path, (47,), native_fps=60)
    dataset = loader_testing.open_projected_history_tree(tmp_path, video_conditioning_action_horizon=8)
    (batch,) = compute_norm_stats.stream_lerobot_norm_stats_batches(
        dataset,
        action_chunk_size=loader_testing.HISTORY_CHUNK,
        model_action_dim=20,
        model_state_dim=16,
        video_conditioning_action_horizon=8,
    )
    for key, horizon in (("actions", loader_testing.HISTORY_CHUNK), ("video_conditioning_actions", 8)):
        assert batch[key].shape == (24 - horizon + 1, horizon, 20)
        for start, window in enumerate(batch[key]):
            frame = dataset.assemble_frame_at(0, 2 * start)
            np.testing.assert_allclose(window, frame[key], atol=1e-5)


@pytest.mark.parametrize("action_fps", [30, 60])
def test_yam_static_clip_filter_tracks_the_delivered_training_windows(tmp_path, action_fps):
    loader_testing.write_history_tree(tmp_path, (301,), native_fps=60, joint_amplitude=0.3, hold_until_frame=120)
    clip_filter = lerobot_rl_dataset.StaticClipFilter()
    dataset = loader_testing.open_projected_history_tree(
        tmp_path, rl_mode=False, action_fps=action_fps, static_clip_filter=clip_filter
    )
    kept = np.zeros(301, dtype=bool)
    kept[dataset.global_index[:, 1]] = True
    assert kept.any()
    assert not kept[0]
    if action_fps == 30:
        # Native odd starts land at the half step, rounded up by the filter.
        np.testing.assert_array_equal(kept[1::2], kept[2::2])
    mapping = dataset._action_chunk_mapping
    stride = 60 // action_fps
    for start in range(0, len(kept) - stride * (loader_testing.HISTORY_CHUNK - 1), stride):
        actions = dataset.assemble_frame_at(0, start)["actions"]
        expected = lerobot_rl_dataset.static_clip_episode_keep(
            actions,
            mapping.target_spec,
            clip_filter,
            len(actions),
            mapped_target_spans=set(mapping.dimension_mapping.values()),
        )
        assert kept[start] == expected[0], start


def test_yam_resampled_action_history_reaches_the_base_loader(tmp_path):
    loader_testing.write_history_tree(tmp_path, (47,), native_fps=60)
    with pytest.raises(ValueError, match="requires achieved_actions"):
        loader_testing.open_projected_history_tree(tmp_path, action_history_steps=2)

    dataset = loader_testing.open_projected_history_tree(tmp_path, achieved_actions=True, action_history_steps=2)
    frame = dataset.assemble_frame_at(0, 30)
    assert frame["action_history"].shape == (2, 20)
    assert not frame["action_history_is_pad"].any()


def test_yam_demo_limit_keeps_only_the_leading_episodes_after_resampling(tmp_path):
    loader_testing.write_history_tree(tmp_path, (47, 40, 21), native_fps=60)
    dataset = loader_testing.open_projected_history_tree(tmp_path, max_num_demos=2, use_episode_terminal_frames=True)
    np.testing.assert_array_equal(dataset.episode_boundaries[0], [(0, 47), (47, 87)])
    assert dataset.global_index[:, 1].max() == 86
    assert dataset.assemble_frame_at(0, 86)["termination"]
