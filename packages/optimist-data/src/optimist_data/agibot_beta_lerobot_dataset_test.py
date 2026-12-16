"""Unit tests for the AgiBot-Beta LeRobot loader."""

import dataclasses
import hashlib
import json
import pathlib
import types

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from optimist.training import dataset_testing as _dataset_testing
from optimist_core import agibot_g1_kinematics
from optimist_core import unified_state_action_spaces as unified_spaces
import optimist_core.array_typing as at
from optimist_data import agibot_beta_lerobot_dataset as beta
from optimist_data import lerobot_rl_dataset
from optimist_data import lerobot_rl_dataset_test as _loader_test

# Distinct per-arm link7 poses, so a wrong concat order or an arm swap is detectable.
_END_POSITIONS = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # left, right
_END_QUATERNIONS = Rotation.from_euler("xyz", [[0.3, -0.5, 0.9], [-1.2, 0.4, 0.2]]).as_quat()


def _spec(**fields) -> lerobot_rl_dataset.LeRobotDatasetSpec:
    return lerobot_rl_dataset.LeRobotDatasetSpec(name="b", repo_id="b", weight=1.0, **fields)


def _action_columns():
    return {
        beta._ACTION_END_POSITION: _END_POSITIONS,
        beta._ACTION_END_ORIENTATION: _END_QUATERNIONS,
        beta._ACTION_EFFECTOR: np.array([0.5, 0.25]),
        beta._ACTION_ROBOT_VELOCITY: np.array([100.0, 101.0]),  # 2 dims -> pad to 6
    }


def _assert_grasp_point_poses(assembled: np.ndarray) -> None:
    """`assembled[0:14]` holds each recorded link7 pose moved to the 120s gripper's grasp point and axes."""
    grasp_point_in_link7 = agibot_g1_kinematics.GRASP_POINT_IN_LINK7[beta.BETA_GRIPPER_MODEL]
    for arm_index in range(2):
        link7_rotation = Rotation.from_quat(_END_QUATERNIONS[arm_index])
        expected_position = _END_POSITIONS[arm_index] + link7_rotation.apply(grasp_point_in_link7)
        np.testing.assert_allclose(assembled[3 * arm_index : 3 * arm_index + 3], expected_position, atol=1e-5)
        expected_axes = link7_rotation.as_matrix() @ agibot_g1_kinematics.GRIPPER_AXES_IN_LINK7
        orientation = assembled[6 + 4 * arm_index : 10 + 4 * arm_index]
        np.testing.assert_allclose(Rotation.from_quat(orientation).as_matrix(), expected_axes, atol=1e-5)


def test_assemble_canonical_action_layout_and_velocity_padding():
    # A windowed action read [T, ...] assembles row by row to [T, 22].
    columns = {
        key: np.broadcast_to(value, (2, *np.asarray(value).shape)).copy() for key, value in _action_columns().items()
    }
    columns[beta._ACTION_EFFECTOR][1] = [0.75, 0.125]
    columns[beta._ACTION_ROBOT_VELOCITY][1] = [102.0, 103.0]

    action = beta.assemble_canonical_action(columns)

    assert action.shape == (2, 22)
    assert action.dtype == np.float32
    for row in action:
        _assert_grasp_point_poses(row)
    np.testing.assert_array_equal(action[:, 14:16], [[0.5, 0.25], [0.75, 0.125]])
    # robot.velocity: first 2 slots filled, remaining 4 zero-padded.
    np.testing.assert_array_equal(action[:, 16:22], [[100, 101, 0, 0, 0, 0], [102, 103, 0, 0, 0, 0]])


def _distinct_frame_state_columns(num_frames: int) -> dict[str, np.ndarray]:
    """Clean `[num_frames, 2, k]` state columns whose poses and grippers differ from frame to frame."""
    angles = np.linspace(0.0, 1.0, 2 * num_frames).reshape(num_frames, 2, 1) * np.array([0.4, -0.7, 1.1])
    return {
        beta._STATE_END_POSITION: np.stack([np.full((2, 3), float(t)) for t in range(num_frames)]).astype(np.float32),
        beta._STATE_END_ORIENTATION: Rotation.from_euler("xyz", angles.reshape(2 * num_frames, 3))
        .as_quat()
        .reshape(num_frames, 2, 4)
        .astype(np.float32),
        beta._STATE_EFFECTOR: np.stack([np.full(2, float(t)) for t in range(num_frames)]).astype(np.float32),
    }


def _object_array_column(values: np.ndarray) -> np.ndarray:
    """`[M, 2, k]` values as the `[M, 2]` object array of `[k]` vectors a whole-episode bulk read returns."""
    column = np.empty(values.shape[:2], dtype=object)
    for frame in range(values.shape[0]):
        for arm in range(2):
            column[frame, arm] = values[frame, arm]
    return column


def test_convert_episode_handles_bulk_read_nested_object_columns():
    num_frames = 3
    state_columns = _distinct_frame_state_columns(num_frames)
    action_columns = {
        beta._ACTION_END_POSITION: state_columns[beta._STATE_END_POSITION],
        beta._ACTION_END_ORIENTATION: state_columns[beta._STATE_END_ORIENTATION],
        beta._ACTION_EFFECTOR: state_columns[beta._STATE_EFFECTOR],
        beta._ACTION_ROBOT_VELOCITY: np.arange(2 * num_frames, dtype=np.float32).reshape(num_frames, 2),
    }
    raw_episode = {
        column: _object_array_column(values) if values.ndim == 3 else values
        for column, values in {**state_columns, **action_columns}.items()
    }
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._dataset_fps = [30.0]
    dataset._datasets = [_spec()]

    state, action = dataset._convert_episode(raw_episode, ds_idx=0)

    assert state.shape == (num_frames, 16)
    assert action.shape == (num_frames, 22)
    np.testing.assert_array_equal(state, beta.assemble_canonical_state(state_columns))
    # Every frame is within the gripper delay of the episode start, so all read the first gripper command.
    delayed_columns = {**action_columns, beta._ACTION_EFFECTOR: action_columns[beta._ACTION_EFFECTOR][[0, 0, 0]]}
    np.testing.assert_array_equal(action, beta.assemble_canonical_action(delayed_columns))


def test_episode_action_reads_the_gripper_command_the_gripper_delay_earlier():
    fps, num_frames = 30.0, 60
    delay_frames = round(beta.COMMANDED_GRIPPER_DELAY_SECONDS * fps)
    assert delay_frames == 42
    state_columns = _distinct_frame_state_columns(num_frames)
    commands = np.stack([np.arange(num_frames), 100 + np.arange(num_frames)], axis=-1).astype(np.float32)
    action_columns = {
        beta._ACTION_END_POSITION: state_columns[beta._STATE_END_POSITION],
        beta._ACTION_END_ORIENTATION: state_columns[beta._STATE_END_ORIENTATION],
        beta._ACTION_EFFECTOR: commands,
        beta._ACTION_ROBOT_VELOCITY: np.arange(2 * num_frames, dtype=np.float32).reshape(num_frames, 2),
    }
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._dataset_fps = [fps]
    dataset._datasets = [_spec()]

    _, action = dataset._convert_episode({**state_columns, **action_columns}, ds_idx=0)

    expected_rows = np.maximum(np.arange(num_frames) - delay_frames, 0)
    np.testing.assert_array_equal(action[:, 14:16], commands[expected_rows])
    np.testing.assert_array_equal(action[:, :14], beta.assemble_canonical_action(action_columns)[:, :14])
    np.testing.assert_array_equal(action[:, 16:18], action_columns[beta._ACTION_ROBOT_VELOCITY])


def test_frame_window_reads_the_gripper_command_the_gripper_delay_earlier(monkeypatch):
    fps = 30.0
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    action_offsets = [-2 / fps, -1 / fps, 0.0, 1 / fps]
    monkeypatch.setattr(dataset, "_action_window_offsets", lambda fps: action_offsets)
    monkeypatch.setattr(dataset, "_state_window_offsets", lambda fps: [])

    offsets = dataset._delay_commanded_gripper(dataset._state_action_delta_timestamps(fps), _spec(), fps)

    np.testing.assert_allclose(offsets[beta._ACTION_EFFECTOR], np.array(action_offsets) - 42 / fps)
    for column in beta.ACTION_COLUMNS:
        if column != beta._ACTION_EFFECTOR:
            assert offsets[column] == action_offsets


def test_a_spec_delay_replaces_the_built_in_one_and_moves_only_the_effector_command_window(monkeypatch):
    fps = 30.0
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._achieved_actions = True
    dataset._commanded_action_groups = ("left_gripper", "right_gripper")
    action_offsets = [-2 / fps, -1 / fps, 0.0, 1 / fps]
    monkeypatch.setattr(dataset, "_action_window_offsets", lambda fps: action_offsets)
    monkeypatch.setattr(dataset, "_state_window_offsets", lambda fps: [])

    offsets = dataset._delay_commanded_gripper(
        dataset._state_action_delta_timestamps(fps), _spec(commanded_action_delay_s=0.9), fps
    )
    undelayed = dataset._delay_commanded_gripper(
        dataset._state_action_delta_timestamps(fps), _spec(commanded_action_delay_s=0.0), fps
    )

    delay_rows = 27  # 0.9 s at 30 fps.
    np.testing.assert_allclose(offsets[beta._ACTION_EFFECTOR], np.array(action_offsets) - delay_rows / fps)
    np.testing.assert_allclose(undelayed[beta._ACTION_EFFECTOR], action_offsets)
    for column in beta.ACTION_COLUMNS:
        if column != beta._ACTION_EFFECTOR:
            assert offsets[column] == action_offsets


def test_a_spec_with_its_own_delay_leaves_the_episode_actions_for_the_chunk_source_to_delay():
    num_frames = 6
    state_columns = _distinct_frame_state_columns(num_frames)
    commands = np.stack([np.arange(num_frames), 100 + np.arange(num_frames)], axis=-1).astype(np.float32)
    action_columns = {
        beta._ACTION_END_POSITION: state_columns[beta._STATE_END_POSITION],
        beta._ACTION_END_ORIENTATION: state_columns[beta._STATE_END_ORIENTATION],
        beta._ACTION_EFFECTOR: commands,
        beta._ACTION_ROBOT_VELOCITY: np.arange(2 * num_frames, dtype=np.float32).reshape(num_frames, 2),
    }
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._dataset_fps = [30.0]
    dataset._datasets = [_spec(commanded_action_delay_s=0.9)]

    _, action = dataset._convert_episode({**state_columns, **action_columns}, ds_idx=0)

    np.testing.assert_array_equal(action[:, 14:16], commands)


def _linear_spec(total_dim: int) -> unified_spaces.StateActionSpaceSpec:
    return unified_spaces.StateActionSpaceSpec(
        total_dim=total_dim,
        dimensions=(unified_spaces.DimensionSpec("all", 0, total_dim, "linear", chunk_delta=False),),
    )


@pytest.mark.parametrize(
    "spec_delay_seconds", [None, 0.9, 0.0], ids=["built_in_1.4s", "spec_0.9s_replaces_it", "spec_0s_removes_it"]
)
def test_norm_stats_resampled_chunks_equal_the_training_chunks_under_the_gripper_delay(spec_delay_seconds):
    """A 30 fps episode delivered at 20 action steps per second: the gripper commands of the norm-stats episode are the
    ones training reads, delayed by the loader's built-in delay or by the spec's own."""
    num_frames = 120
    state_columns = _distinct_frame_state_columns(num_frames)
    raw_episode = {
        **state_columns,
        beta._ACTION_END_POSITION: state_columns[beta._STATE_END_POSITION],
        beta._ACTION_END_ORIENTATION: state_columns[beta._STATE_END_ORIENTATION],
        beta._ACTION_EFFECTOR: np.stack([np.arange(num_frames), 100 + np.arange(num_frames)], axis=-1).astype(
            np.float32
        ),
        beta._ACTION_ROBOT_VELOCITY: np.arange(2 * num_frames, dtype=np.float32).reshape(num_frames, 2),
    }
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._action_chunk_size = 3
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = False
    dataset._achieved_actions = True
    dataset._commanded_action_groups = ("left_gripper", "right_gripper")
    dataset._action_fps = 20.0
    dataset._unified_state_mapping = types.SimpleNamespace(source_spec=_linear_spec(16))
    dataset._unified_action_space_mapping = types.SimpleNamespace(source_spec=_linear_spec(22))
    dataset._filter_global_index = lambda _handle, _spec, _ds_idx: None
    spec = _spec() if spec_delay_seconds is None else _spec(commanded_action_delay_s=spec_delay_seconds)
    _loader_test._norm_stats_stub_with_raw_episode(dataset, raw_episode, 30.0, spec=spec)

    [(_, norm_stats_chunk_source)] = list(dataset.iter_episodes_for_norm_stats_one_leaf(0))

    # The chunk source is the reached state followed by the commanded action, of which the unified action space reads
    # the grippers only (a spec's own delay moves the whole commanded row of the norm-stats episode, but training
    # only the gripper column).
    read_columns = [*range(16), 16 + 14, 16 + 15]
    # Every third native frame lies on the action-step grid, frame `3 m` at step `2 m`.
    start_frames = np.arange(0, 100, 3)
    training_chunks = _loader_test.training_chunk_sources(dataset, raw_episode, start_frames)
    for start_frame, training_chunk in zip(start_frames, training_chunks, strict=True):
        grid_step = start_frame * 2 // 3
        np.testing.assert_allclose(
            norm_stats_chunk_source[grid_step : grid_step + 3][:, read_columns],
            training_chunk[:, read_columns],
            atol=1e-5,
        )


def test_discover_skips_dirs_without_meta_and_splits_task_weight_across_parts_and_shards(tmp_path):
    # A sharded task's tree has a meta-less `task_351/` (holding only `videos/`) next to its
    # `task_351_sNN` datasets, plus a `_published/` marker dir; neither may become a spec. A task
    # converted as disjoint parts (`task_362_pNN`) or shards collectively carries one task's weight.
    for task_id in ["task_100", "task_200", "task_362_p00", "task_362_p01", "task_362_p02", "task_36s"]:
        meta_dir = tmp_path / task_id / "meta"
        meta_dir.mkdir(parents=True)
        (meta_dir / "info.json").write_text("{}")
    for shard in range(4):
        meta_dir = tmp_path / f"task_351_s{shard:02d}" / "meta"
        meta_dir.mkdir(parents=True)
        (meta_dir / "info.json").write_text("{}")
    (tmp_path / "task_351" / "videos").mkdir(parents=True)
    (tmp_path / "_published").mkdir()
    (tmp_path / "_published" / "task_351_s00").write_text("")

    specs = beta.discover_agibot_beta_specs(str(tmp_path), split="all")
    weights = {spec.repo_id: spec.weight for spec in specs}

    assert sorted(weights) == [
        "agibot_beta_task_100",
        "agibot_beta_task_200",
        *(f"agibot_beta_task_351_s{shard:02d}" for shard in range(4)),
        *(f"agibot_beta_task_362_p{part:02d}" for part in range(3)),
        "agibot_beta_task_36s",
    ]
    # Five whole tasks: task_100, task_200, task_351 (4 shards), task_362 (3 parts), and task_36s, whose
    # trailing `s` is not a shard suffix.
    np.testing.assert_allclose(sum(weights.values()), 1.0)
    for task_id in ("task_100", "task_200", "task_36s"):
        np.testing.assert_allclose(weights[f"agibot_beta_{task_id}"], 0.2)
    np.testing.assert_allclose([weights[f"agibot_beta_task_351_s{shard:02d}"] for shard in range(4)], 0.05)
    np.testing.assert_allclose([weights[f"agibot_beta_task_362_p{part:02d}"] for part in range(3)], 0.2 / 3)


def _still_filter():
    return beta.AgiBotBetaCameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        waist_position_range_threshold=0.05,
        window_seconds=1.0,
    )


def _still_head(num_frames: int) -> np.ndarray:
    return np.zeros((num_frames, 2), dtype=np.float32)


def _still_base_pose(num_frames: int) -> dict[str, np.ndarray]:
    return {
        "measured_base_position": np.zeros((num_frames, 3), dtype=np.float32),
        "measured_base_orientation": np.tile(np.float32([0.0, 0.0, 0.0, 1.0]), (num_frames, 1)),
    }


def _commanded_camera_motion_keep(base, waist, head, motion_filter, **window):
    """Apply the filter to commanded motion alone: measured joints and base pose held still."""
    return beta.camera_motion_episode_keep(
        base,
        waist,
        head,
        motion_filter,
        **window,
        measured_waist_position=np.zeros_like(waist),
        measured_head_position=np.zeros_like(head),
        **_still_base_pose(len(waist)),
    )


def _measured_camera_motion_keep(motion_filter, *, num_frames=12, window_frames=2, **measured):
    """Apply the filter to measured motion alone: every command held at zero."""
    still = np.zeros((num_frames, 2), dtype=np.float32)
    measured = {
        "measured_waist_position": still,
        "measured_head_position": still,
        **_still_base_pose(num_frames),
        **measured,
    }
    return beta.camera_motion_episode_keep(still, still, still, motion_filter, window_frames=window_frames, **measured)


def test_camera_motion_measured_base_travel_drops_windows_with_zero_command():
    base_position = np.zeros((12, 3), dtype=np.float32)
    # The base moves 5 cm along x between frames 7 and 8 while the commanded velocity stays zero.
    base_position[8:, 0] = 0.05

    keep = _measured_camera_motion_keep(_still_filter(), measured_base_position=base_position)

    np.testing.assert_array_equal(keep, [True] * 6 + [False, False] + [True] * 4)


def test_camera_motion_measured_base_turn_drops_windows_with_zero_command():
    # A 0.05 rad turn about the vertical axis between frames 7 and 8, as xyzw quaternions.
    yaw = np.zeros(12)
    yaw[8:] = 0.05
    orientation = np.stack([np.zeros(12), np.zeros(12), np.sin(yaw / 2), np.cos(yaw / 2)], axis=1).astype(np.float32)

    keep = _measured_camera_motion_keep(_still_filter(), measured_base_orientation=orientation)

    np.testing.assert_array_equal(keep, [True] * 6 + [False, False] + [True] * 4)


def test_camera_motion_measured_joints_drop_windows_with_still_commands():
    measured_waist = np.zeros((12, 2), dtype=np.float32)
    measured_waist[8:, 0] = 0.1
    measured_head = np.zeros((12, 2), dtype=np.float32)
    measured_head[3:, 1] = 0.1

    waist_keep = _measured_camera_motion_keep(_still_filter(), measured_waist_position=measured_waist)
    head_keep = _measured_camera_motion_keep(_still_filter(), measured_head_position=measured_head)

    np.testing.assert_array_equal(np.flatnonzero(~waist_keep), [6, 7])
    np.testing.assert_array_equal(np.flatnonzero(~head_keep), [1, 2])


def test_camera_motion_whole_episode_filter_drops_any_motion():
    motion_filter = dataclasses.replace(_still_filter(), drop_episode_on_any_camera_motion=True)
    base_position = np.zeros((12, 3), dtype=np.float32)
    base_position[11, 1] = 0.05
    measured_keep = _measured_camera_motion_keep(motion_filter, measured_base_position=base_position)

    base = np.zeros((20, 2), dtype=np.float32)
    base[-1, 0] = 0.1
    waist = np.zeros((20, 2), dtype=np.float32)
    commanded_keep = _commanded_camera_motion_keep(base, waist, _still_head(len(waist)), motion_filter, window_frames=2)

    assert not measured_keep.any()
    assert not commanded_keep.any()


# The range check is per joint (max over every torso or head dim), so a step in any single commanded
# joint drops exactly the starts whose 3-frame horizon crosses it.
@pytest.mark.parametrize(("moving_part", "joint"), [("head", 1), ("waist", 0), ("waist", 1)])
def test_camera_motion_keep_drops_commanded_joint_motion_within_window(moving_part, joint):
    num_frames = 12
    base = np.zeros((num_frames, 2), dtype=np.float32)
    joints = {"waist": np.zeros((num_frames, 2), dtype=np.float32), "head": _still_head(num_frames)}
    joints[moving_part][8:, joint] = 0.1

    keep = _commanded_camera_motion_keep(base, joints["waist"], joints["head"], _still_filter(), window_frames=3)

    np.testing.assert_array_equal(np.flatnonzero(~keep), [5, 6, 7])


def test_camera_motion_keep_all_static_keeps_everything():
    # A held-still base, torso, and head: every start frame is a valid (egomotion-free) start.
    num_frames = 20
    base = np.zeros((num_frames, 2), dtype=np.float32)
    waist = np.full((num_frames, 2), 0.7, dtype=np.float32)
    keep = _commanded_camera_motion_keep(base, waist, _still_head(len(waist)), _still_filter(), window_frames=4)
    assert keep.all()


def test_camera_motion_keep_drops_base_motion_within_window():
    # A single base-motion frame at t=10 drops exactly the start frames whose 4-frame horizon
    # reaches it, i.e. [6, 10] (t + window >= 10 and t <= 10).
    num_frames = 20
    base = np.zeros((num_frames, 2), dtype=np.float32)
    base[10, 0] = 1.0
    waist = np.zeros((num_frames, 2), dtype=np.float32)
    keep = _commanded_camera_motion_keep(base, waist, _still_head(len(waist)), _still_filter(), window_frames=4)
    dropped = np.where(~keep)[0]
    np.testing.assert_array_equal(dropped, np.arange(6, 11))


def test_camera_motion_filter_reads_gcs_parquet():
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._camera_motion_filter = _still_filter()
    dataset._preselected_start_frames_by_dataset = None
    dataset._dataset_fps = [1.0]
    dataset._episode_boundaries = [np.array([[0, 4]], dtype=np.int64)]
    base_velocity = np.zeros((4, 2), dtype=np.float32)
    base_velocity[1, 0] = 0.1
    still_joints = np.zeros((4, 2), dtype=np.float32)
    # The measured base moves 0.5 m along x at frame 3, after the command has returned to zero.
    base_position = np.zeros((4, 3), dtype=np.float32)
    base_position[3, 0] = 0.5

    class _HfDataset:
        files = ("gs://bucket/episode.parquet",)

        @staticmethod
        def read_episode_columns(episode_index, columns):
            assert episode_index == 0
            assert columns == list(beta._CAMERA_MOTION_COLUMNS)
            return {
                beta._ACTION_ROBOT_VELOCITY: base_velocity,
                beta._ACTION_WAIST_POSITION: still_joints,
                beta._ACTION_HEAD_POSITION: still_joints,
                beta._STATE_WAIST_POSITION: still_joints,
                beta._STATE_HEAD_POSITION: still_joints,
                beta._STATE_ROBOT_POSITION: base_position,
                beta._STATE_ROBOT_ORIENTATION: np.tile(np.float32([0.0, 0.0, 0.0, 1.0]), (4, 1)),
            }

    handle = type("Handle", (), {"hf_dataset": _HfDataset()})()
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="beta", repo_id="beta", weight=1.0, root=None)

    keep = dataset._build_camera_motion_keep_mask(handle, spec, ds_idx=0)

    assert keep is not None
    np.testing.assert_array_equal(keep, [False, False, False, True])


def test_subtask_segments_fill_prompts_and_mark_their_last_frame_terminal():
    # Two episodes packed into one global frame axis: ep0 = frames [0,10), ep1 = [10,25).
    boundaries = np.array([[0, 10], [10, 25]])
    action_config_by_episode = {
        0: [
            {"start_frame": 0, "end_frame": 4, "action_text": "pick up the apple", "skill": "Pick"},
            {"start_frame": 6, "end_frame": 10, "action_text": "place the apple", "skill": "Place"},
        ],
        1: [{"start_frame": 2, "end_frame": 8, "action_text": "close the drawer", "skill": "Push"}],
    }
    prompts = beta.subtask_prompt_per_frame(boundaries, action_config_by_episode)
    rewards, dones = beta.subtask_reward_and_done_per_frame(boundaries, action_config_by_episode)

    assert len(prompts) == 25
    assert prompts[0:4] == ["pick up the apple"] * 4
    assert prompts[4:6] == ["", ""]
    assert prompts[6:10] == ["place the apple"] * 4
    # ep1 segment is episode-local: global frames [10+2, 10+8) = [12, 18).
    assert prompts[10:12] == ["", ""]
    assert prompts[12:18] == ["close the drawer"] * 6
    assert prompts[18] == ""
    expected_terminals = np.zeros(25, dtype=bool)
    expected_terminals[[3, 9, 17]] = True
    np.testing.assert_array_equal(dones, expected_terminals)
    np.testing.assert_array_equal(rewards, expected_terminals.astype(np.float32))


def test_subtask_prompt_per_frame_later_segment_wins_on_overlap():
    boundaries = np.array([[0, 10]])
    action_config_by_episode = {
        0: [
            {"start_frame": 0, "end_frame": 8, "action_text": "coarse", "skill": "A"},
            {"start_frame": 4, "end_frame": 8, "action_text": "fine", "skill": "B"},
        ]
    }
    prompts = beta.subtask_prompt_per_frame(boundaries, action_config_by_episode)
    assert prompts[0:4] == ["coarse"] * 4
    assert prompts[4:8] == ["fine"] * 4


def test_subtask_segments_clamp_end_and_skip_empty_or_degenerate_segments():
    boundaries = np.array([[0, 5]])
    action_config_by_episode = {
        0: [
            {"start_frame": 2, "end_frame": 99, "action_text": "reach", "skill": "A"},
            {"start_frame": 0, "end_frame": 2, "action_text": "  ", "skill": "B"},
            {"start_frame": 7, "end_frame": 9, "action_text": "past the end", "skill": "C"},
        ]
    }

    prompts = beta.subtask_prompt_per_frame(boundaries, action_config_by_episode)
    rewards, dones = beta.subtask_reward_and_done_per_frame(boundaries, action_config_by_episode)

    assert prompts == ["", "", "reach", "reach", "reach"]
    np.testing.assert_array_equal(dones, [False, False, False, False, True])
    np.testing.assert_array_equal(rewards, [0.0, 0.0, 0.0, 0.0, 1.0])


def _rl_test_dataset(
    dones: at.Bool[np.ndarray, " frames"],
    episode_boundaries: at.Int[np.ndarray, "episodes 2"],
    *,
    action_chunk_size: int,
    discount: float,
) -> beta.AgiBotBetaLeRobotDataset:
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._action_chunk_size = action_chunk_size
    dataset._discount = discount
    dataset._reward_scale = 1.0
    dataset._reward_bias = 0.0
    dataset._reward_per_frame_by_ds = [dones.astype(np.float32)]
    dataset._done_per_frame_by_ds = [dones]
    dataset._episode_boundaries = [episode_boundaries]
    return dataset


def test_successor_requires_no_subtask_success_inside_window():
    dones = np.zeros(12, dtype=bool)
    dones[[4, 9]] = True
    dataset = _rl_test_dataset(dones, np.array([[0, 12]], dtype=np.int64), action_chunk_size=3, discount=1.0)

    starts = np.arange(12, dtype=np.int64)
    expected = np.array(
        [True, True, False, False, False, True, True, False, False, False, False, False],
        dtype=bool,
    )
    np.testing.assert_array_equal(dataset._transition_successor_mask(0, starts), expected)
    assert [dataset.transition_has_successor(0, int(start)) for start in starts] == expected.tolist()


def test_trajectory_filter_matches_the_start_frame_keep_mask():
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._prompt_per_frame_by_ds = [["reach", "skip", "reach", "", "reach", "reach"]]
    dataset._future_terminal_keep_by_ds = [np.array([True, True, True, True, True, False])]
    dataset._camera_motion_keep_by_ds = [np.array([True, True, False, True, True, True])]
    dataset._skip_subtask_instructions = frozenset({"", "skip"})
    dataset._keep_subtask_instructions = frozenset()
    expected = [True, False, False, False, True, False]

    assert [dataset._should_include_in_trajectory(0, index) for index in range(6)] == expected
    np.testing.assert_array_equal(dataset._filter_global_index(handle=None, spec=None, ds_idx=0), expected)

    # Frames after the episode's final subtask success stay excluded with every other filter off.
    dataset._camera_motion_keep_by_ds = [None]
    dataset._skip_subtask_instructions = frozenset()
    expected = [True, True, True, True, True, False]

    assert [dataset._should_include_in_trajectory(0, index) for index in range(6)] == expected
    np.testing.assert_array_equal(dataset._filter_global_index(handle=None, spec=None, ds_idx=0), expected)


def test_frames_after_the_final_success_are_kept_without_the_terminal_label_filter():
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._prompt_per_frame_by_ds = [["reach", "skip", "reach", "reach"]]
    dataset._future_terminal_keep_by_ds = [None]
    dataset._camera_motion_keep_by_ds = [np.array([True, True, False, True])]
    dataset._skip_subtask_instructions = frozenset({"skip"})
    dataset._keep_subtask_instructions = frozenset()
    expected = [True, False, False, True]

    assert [dataset._should_include_in_trajectory(0, index) for index in range(4)] == expected
    np.testing.assert_array_equal(dataset._filter_global_index(handle=None, spec=None, ds_idx=0), expected)

    dataset._camera_motion_keep_by_ds = [None]
    dataset._skip_subtask_instructions = frozenset()
    assert dataset._filter_global_index(handle=None, spec=None, ds_idx=0) is None


def test_rl_mode_requires_the_terminal_label_filter():
    with pytest.raises(ValueError, match="drop_frames_without_future_terminal_label"):
        beta.AgiBotBetaLeRobotDataset(
            (), action_chunk_size=4, rl_mode=True, drop_frames_without_future_terminal_label=False
        )


def _prompt_test_dataset(num_episode_frames: tuple[int, ...]):
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    episode_ends = np.cumsum(num_episode_frames)
    episode_starts = np.concatenate([[0], episode_ends[:-1]])
    dataset._episode_boundaries = [np.stack([episode_starts, episode_ends], axis=1)]
    return dataset


def _prompt_test_spec(root: str) -> lerobot_rl_dataset.LeRobotDatasetSpec:
    return lerobot_rl_dataset.LeRobotDatasetSpec(name="beta", repo_id="beta", weight=1.0, root=root)


def test_load_action_config_reads_epath_metadata(tmp_path):
    metadata_dir = tmp_path / "meta" / "episodes" / "chunk-000"
    metadata_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "episode_index": [0],
            "action_config": [[{"start_frame": 1, "end_frame": 3, "action_text": "pick up cup", "skill": "Pick"}]],
        }
    ).to_parquet(metadata_dir / "file-000.parquet")

    dataset = _prompt_test_dataset((4,))
    action_config_by_episode = dataset._load_action_config_by_episode(_prompt_test_spec(str(tmp_path)), ds_idx=0)

    assert beta.subtask_prompt_per_frame(dataset._episode_boundaries[0], action_config_by_episode) == [
        "",
        "pick up cup",
        "pick up cup",
        "",
    ]


def test_load_action_config_requires_metadata_files(tmp_path):
    dataset = _prompt_test_dataset((4,))

    with pytest.raises(FileNotFoundError, match="No AgiBot-Beta episode metadata parquet files"):
        dataset._load_action_config_by_episode(_prompt_test_spec(str(tmp_path)), ds_idx=0)


def test_load_action_config_requires_every_episode(tmp_path):
    metadata_dir = tmp_path / "meta" / "episodes" / "chunk-000"
    metadata_dir.mkdir(parents=True)
    pd.DataFrame({"episode_index": [0], "action_config": [[]]}).to_parquet(metadata_dir / "file-000.parquet")
    dataset = _prompt_test_dataset((4, 4))

    with pytest.raises(ValueError, match="missing episode indices \\[1\\]"):
        dataset._load_action_config_by_episode(_prompt_test_spec(str(tmp_path)), ds_idx=0)


def _cache_spec(root, keep_episode_indices=None):
    return lerobot_rl_dataset.LeRobotDatasetSpec(
        name="beta/task_1",
        repo_id="agibot_beta_task_1",
        weight=1.0,
        root=str(root),
        keep_episode_indices=keep_episode_indices,
    )


def test_camera_motion_cache_round_trips(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTIMIST_AGIBOT_BETA_CACHE_DIR", str(tmp_path / "cache"))
    spec = _cache_spec(tmp_path / "data")
    path = beta._camera_motion_cache_path(spec, _still_filter(), window_frames=4, num_frames=9)
    keep = np.array([True, False, True, True, False, True, True, True, False])

    assert beta._try_load_camera_motion_cache(path, num_frames=9) is None
    beta._save_camera_motion_cache(path, keep)

    loaded = beta._try_load_camera_motion_cache(path, num_frames=9)
    assert loaded is not None
    np.testing.assert_array_equal(loaded, keep)


def test_camera_motion_cache_path_tracks_every_input(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTIMIST_AGIBOT_BETA_CACHE_DIR", str(tmp_path / "cache"))
    spec = _cache_spec(tmp_path / "data")
    baseline = beta._camera_motion_cache_path(spec, _still_filter(), window_frames=4, num_frames=9)

    wider_window = beta.AgiBotBetaCameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        waist_position_range_threshold=0.05,
        window_seconds=2.0,
    )
    assert beta._camera_motion_cache_path(spec, wider_window, window_frames=4, num_frames=9) != baseline
    assert beta._camera_motion_cache_path(spec, _still_filter(), window_frames=8, num_frames=9) != baseline
    assert beta._camera_motion_cache_path(spec, _still_filter(), window_frames=4, num_frames=10) != baseline
    assert (
        beta._camera_motion_cache_path(
            _cache_spec(tmp_path / "data", keep_episode_indices=(0, 1)),
            _still_filter(),
            window_frames=4,
            num_frames=9,
        )
        != baseline
    )


def test_camera_motion_cache_misses_on_frame_count_mismatch_or_corrupt_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTIMIST_AGIBOT_BETA_CACHE_DIR", str(tmp_path / "cache"))
    spec = _cache_spec(tmp_path / "data")
    path = beta._camera_motion_cache_path(spec, _still_filter(), window_frames=4, num_frames=9)
    assert path is not None
    beta._save_camera_motion_cache(path, np.ones(9, dtype=bool))

    assert beta._try_load_camera_motion_cache(path, num_frames=8) is None

    pathlib.Path(path).write_bytes(b"not an npz archive")

    assert beta._try_load_camera_motion_cache(path, num_frames=9) is None


def test_camera_motion_cache_is_skipped_for_a_rootless_spec():
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="beta", repo_id="agibot_beta", weight=1.0, root=None)

    assert beta._camera_motion_cache_path(spec, _still_filter(), window_frames=4, num_frames=9) is None
    beta._save_camera_motion_cache(None, np.ones(9, dtype=bool))
    assert beta._try_load_camera_motion_cache(None, num_frames=9) is None


def test_camera_motion_history_frames_drop_starts_after_torso_motion():
    num_frames = 12
    base = np.zeros((num_frames, 2), dtype=np.float32)
    waist = np.zeros((num_frames, 2), dtype=np.float32)
    waist[6:, 1] = 0.3

    without_history = _commanded_camera_motion_keep(
        base, waist, _still_head(len(waist)), _still_filter(), window_frames=1
    )
    with_history = _commanded_camera_motion_keep(
        base, waist, _still_head(len(waist)), _still_filter(), window_frames=1, history_frames=2
    )

    # The torso steps between frames 5 and 6: windows [t, t+1] see it from start 5, and windows
    # [t-2, t+1] keep seeing it until the lookback no longer reaches frame 5.
    np.testing.assert_array_equal(np.flatnonzero(~without_history), [5])
    np.testing.assert_array_equal(np.flatnonzero(~with_history), [5, 6, 7])


# =============================================================================
# Lift and end-effector height glitches
# =============================================================================


def _glitch_filter(**glitch_checks) -> beta.AgiBotBetaCameraMotionFilter:
    return dataclasses.replace(_still_filter(), **glitch_checks)


def test_lift_median_filter_ignores_a_short_commanded_lift_spike():
    num_frames = 30
    base = np.zeros((num_frames, 2), dtype=np.float32)
    waist = np.zeros((num_frames, 2), dtype=np.float32)
    waist[14:16, 1] = 0.3
    head = _still_head(num_frames)

    unfiltered = _commanded_camera_motion_keep(base, waist, head, _still_filter(), window_frames=3)
    filtered = _commanded_camera_motion_keep(
        base, waist, head, _glitch_filter(lift_median_filter_frames=7), window_frames=3
    )

    # Windows [t, t+3] reach the spike at frames 14 and 15 from t = 11 to t = 15.
    np.testing.assert_array_equal(np.flatnonzero(~unfiltered), np.arange(11, 16))
    assert filtered.all()


def test_lift_median_filter_keeps_dropping_the_windows_of_a_smooth_lift_movement():
    num_frames = 30
    base = np.zeros((num_frames, 2), dtype=np.float32)
    waist = np.zeros((num_frames, 2), dtype=np.float32)
    waist[:, 1] = np.linspace(0.0, 0.9, num_frames)
    head = _still_head(num_frames)

    unfiltered = _commanded_camera_motion_keep(base, waist, head, _still_filter(), window_frames=3)
    filtered = _commanded_camera_motion_keep(
        base, waist, head, _glitch_filter(lift_median_filter_frames=15), window_frames=3
    )

    np.testing.assert_array_equal(filtered, unfiltered)
    assert (~filtered).sum() == num_frames - 2


def test_lift_median_filter_leaves_the_torso_pitch_alone():
    num_frames = 30
    base = np.zeros((num_frames, 2), dtype=np.float32)
    waist = np.zeros((num_frames, 2), dtype=np.float32)
    waist[14:16, 0] = 0.3

    keep = _commanded_camera_motion_keep(
        base,
        waist,
        _still_head(num_frames),
        _glitch_filter(lift_median_filter_frames=7),
        window_frames=3,
    )

    np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(11, 16))


def test_lift_median_filter_also_smooths_the_measured_lift():
    measured_waist = np.zeros((20, 2), dtype=np.float32)
    measured_waist[9:11, 1] = 0.3

    unfiltered = _measured_camera_motion_keep(_still_filter(), num_frames=20, measured_waist_position=measured_waist)
    filtered = _measured_camera_motion_keep(
        _glitch_filter(lift_median_filter_frames=7), num_frames=20, measured_waist_position=measured_waist
    )

    np.testing.assert_array_equal(np.flatnonzero(~unfiltered), [7, 8, 9, 10])
    assert filtered.all()


def test_whole_episode_escalation_sees_the_median_filtered_lift():
    num_frames = 30
    base = np.zeros((num_frames, 2), dtype=np.float32)
    waist = np.zeros((num_frames, 2), dtype=np.float32)
    waist[14:16, 1] = 0.3
    head = _still_head(num_frames)

    unfiltered = _commanded_camera_motion_keep(
        base, waist, head, _glitch_filter(drop_episode_on_any_camera_motion=True), window_frames=3
    )
    filtered = _commanded_camera_motion_keep(
        base,
        waist,
        head,
        _glitch_filter(drop_episode_on_any_camera_motion=True, lift_median_filter_frames=7),
        window_frames=3,
    )

    assert not unfiltered.any()
    assert filtered.all()


def _height_spike_keep(
    motion_filter, measured_end_position, commanded_end_position, *, window_frames=3, history_frames=2
) -> np.ndarray:
    num_frames = len(measured_end_position)
    still = np.zeros((num_frames, 2), dtype=np.float32)
    return beta.camera_motion_episode_keep(
        still,
        still,
        still,
        motion_filter,
        window_frames,
        history_frames,
        measured_waist_position=still,
        measured_head_position=still,
        **_still_base_pose(num_frames),
        measured_end_position=measured_end_position,
        commanded_end_position=commanded_end_position,
    )


def _level_end_positions(num_frames: int) -> np.ndarray:
    end_positions = np.zeros((num_frames, 2, 3), dtype=np.float32)
    end_positions[:, :, 2] = 1.0
    return end_positions


@pytest.mark.parametrize("logged", ["measured", "commanded"])
@pytest.mark.parametrize("arm", [0, 1])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_end_height_spike_drops_exactly_the_windows_that_contain_it(logged, arm, sign):
    measured, commanded = _level_end_positions(40), _level_end_positions(40)
    spiked = measured if logged == "measured" else commanded
    spiked[20:23, arm, 2] += sign * 0.05

    keep = _height_spike_keep(_glitch_filter(end_height_spike_threshold_meters=0.03), measured, commanded)

    # Windows [t - 2, t + 3] reach the spike's frames 20 to 22 from t = 17 to t = 24.
    np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(17, 25))


def test_end_height_departure_below_the_threshold_is_kept():
    measured, commanded = _level_end_positions(40), _level_end_positions(40)
    measured[20:22, 0, 2] += 0.02

    keep = _height_spike_keep(_glitch_filter(end_height_spike_threshold_meters=0.03), measured, commanded)

    assert keep.all()


def test_a_smooth_arm_movement_is_no_height_spike():
    measured, commanded = _level_end_positions(40), _level_end_positions(40)
    ramp = 0.02 * np.arange(40, dtype=np.float32)
    measured[:, :, 2] += ramp[:, np.newaxis]
    commanded[:, :, 2] -= ramp[:, np.newaxis]

    keep = _height_spike_keep(_glitch_filter(end_height_spike_threshold_meters=0.03), measured, commanded)

    assert keep.all()


def test_end_height_spikes_are_ignored_unless_the_filter_checks_them():
    measured, commanded = _level_end_positions(40), _level_end_positions(40)
    measured[20:22, 0, 2] += 0.5

    assert _height_spike_keep(_still_filter(), measured, commanded).all()


def test_the_end_height_spike_check_needs_the_logged_end_positions():
    still = np.zeros((12, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="needs both the measured and the commanded end positions"):
        beta.camera_motion_episode_keep(
            still,
            still,
            still,
            _glitch_filter(end_height_spike_threshold_meters=0.03),
            window_frames=2,
            measured_waist_position=still,
            measured_head_position=still,
            **_still_base_pose(12),
            measured_end_position=_level_end_positions(12),
        )


@pytest.mark.parametrize(
    ("glitch_checks", "message"),
    [
        ({"lift_median_filter_frames": 4}, "lift_median_filter_frames must be a positive odd number"),
        ({"lift_median_filter_frames": 0}, "lift_median_filter_frames must be a positive odd number"),
        ({"end_height_spike_median_frames": 6}, "end_height_spike_median_frames must be a positive odd number"),
        ({"end_height_spike_threshold_meters": 0.0}, "end_height_spike_threshold_meters must be positive"),
        ({"end_height_spike_threshold_meters": -0.03}, "end_height_spike_threshold_meters must be positive"),
    ],
)
def test_glitch_check_settings_are_validated(glitch_checks, message):
    with pytest.raises(ValueError, match=message):
        _glitch_filter(**glitch_checks)


def test_the_camera_motion_mask_reads_the_end_positions_only_for_the_height_spike_check():
    num_frames = 4
    base_velocity = np.zeros((num_frames, 2), dtype=np.float32)
    still_joints = np.zeros((num_frames, 2), dtype=np.float32)
    level_end_positions = _level_end_positions(num_frames)
    spiked_end_positions = level_end_positions.copy()
    spiked_end_positions[2, 1, 2] += 0.5
    requested_columns: list[list[str]] = []

    class _HfDataset:
        files = ("gs://bucket/episode.parquet",)

        @staticmethod
        def read_episode_columns(episode_index, columns):
            requested_columns.append(list(columns))
            motion_columns = {
                beta._ACTION_ROBOT_VELOCITY: base_velocity,
                beta._ACTION_WAIST_POSITION: still_joints,
                beta._ACTION_HEAD_POSITION: still_joints,
                beta._STATE_WAIST_POSITION: still_joints,
                beta._STATE_HEAD_POSITION: still_joints,
                beta._STATE_ROBOT_POSITION: np.zeros((num_frames, 3), dtype=np.float32),
                beta._STATE_ROBOT_ORIENTATION: np.tile(np.float32([0.0, 0.0, 0.0, 1.0]), (num_frames, 1)),
            }
            end_columns = {
                beta._STATE_END_POSITION: spiked_end_positions,
                beta._ACTION_END_POSITION: level_end_positions,
            }
            return {name: values for name, values in {**motion_columns, **end_columns}.items() if name in columns}

    def keep_mask(motion_filter):
        dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
        dataset._camera_motion_filter = motion_filter
        dataset._preselected_start_frames_by_dataset = None
        dataset._dataset_fps = [1.0]
        dataset._episode_boundaries = [np.array([[0, num_frames]], dtype=np.int64)]
        handle = type("Handle", (), {"hf_dataset": _HfDataset()})()
        spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="beta", repo_id="beta", weight=1.0, root=None)
        return dataset._build_camera_motion_keep_mask(handle, spec, ds_idx=0)

    plain_keep = keep_mask(_still_filter())
    spike_keep = keep_mask(_glitch_filter(end_height_spike_threshold_meters=0.03, end_height_spike_median_frames=3))

    assert requested_columns == [
        list(beta._CAMERA_MOTION_COLUMNS),
        [*beta._CAMERA_MOTION_COLUMNS, *beta._END_HEIGHT_SPIKE_COLUMNS],
    ]
    np.testing.assert_array_equal(plain_keep, [True] * num_frames)
    # Windows [t, t + 1] reach the spike at frame 2 from t = 1 to t = 2.
    np.testing.assert_array_equal(spike_keep, [True, False, False, True])


@pytest.mark.parametrize(
    "glitch_checks",
    [
        {"lift_median_filter_frames": 15},
        {"end_height_spike_threshold_meters": 0.03},
        {"end_height_spike_threshold_meters": 0.03, "end_height_spike_median_frames": 9},
    ],
)
def test_camera_motion_cache_path_tracks_the_glitch_checks(tmp_path, monkeypatch, glitch_checks):
    monkeypatch.setenv("OPTIMIST_AGIBOT_BETA_CACHE_DIR", str(tmp_path / "cache"))
    spec = _cache_spec(tmp_path / "data")
    baseline = beta._camera_motion_cache_path(spec, _still_filter(), window_frames=4, num_frames=9)

    with_glitch_checks = beta._camera_motion_cache_path(
        spec, _glitch_filter(**glitch_checks), window_frames=4, num_frames=9
    )

    assert with_glitch_checks != baseline


def test_camera_motion_cache_path_of_a_filter_without_glitch_checks_is_the_one_it_always_had(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTIMIST_AGIBOT_BETA_CACHE_DIR", str(tmp_path / "cache"))
    spec = _cache_spec(tmp_path / "data")
    identity_before_the_glitch_checks = {
        "repo_id": spec.repo_id,
        "root": str(tmp_path / "data"),
        "filter": {
            "base_linear_velocity_threshold": 0.005,
            "waist_position_range_threshold": 0.05,
            "window_seconds": 1.0,
            "head_position_range_threshold": 0.05,
            "base_position_range_threshold": 0.02,
            "base_yaw_range_threshold": 0.01,
            "drop_episode_on_any_camera_motion": False,
            "history_seconds": 0.0,
        },
        "window_frames": 4,
        "num_frames": 9,
        "keep_episode_indices": None,
    }
    digest = hashlib.sha1(json.dumps(identity_before_the_glitch_checks, sort_keys=True).encode()).hexdigest()[:24]

    assert beta._camera_motion_cache_path(spec, _still_filter(), window_frames=4, num_frames=9) == str(
        tmp_path / "cache" / f"agibot_beta_camera_motion_{digest}_v4.npz"
    )


# =============================================================================
# Leaving episodes out of discovery
# =============================================================================


def _excluded(data_file_index: int, episode_index: int) -> beta.ExcludedBetaEpisode:
    return beta.ExcludedBetaEpisode(data_file_index=data_file_index, num_frames=100 + episode_index)


def test_discovery_leaves_out_excluded_episodes_by_their_rank_among_the_native_indices(tmp_path):
    _dataset_testing.write_beta_task(tmp_path, "task_1", [0, 1, 5, 6, 9], data_file_indices=[0, 0, 1, 1, 2])
    _dataset_testing.write_beta_task(tmp_path, "task_2", [0, 1, 2])

    specs = beta.discover_agibot_beta_specs(
        str(tmp_path), excluded_episodes={"task_1": {5: _excluded(1, 5), 9: _excluded(2, 9)}}
    )

    assert {spec.repo_id: spec.keep_episode_indices for spec in specs} == {
        "agibot_beta_task_1": (0, 1, 3),
        "agibot_beta_task_2": None,
    }
    np.testing.assert_allclose([spec.weight for spec in specs], [0.5, 0.5])


def test_discovery_draws_the_split_before_it_leaves_episodes_out(tmp_path):
    _dataset_testing.write_beta_task(tmp_path, "task_1", list(range(40)))
    train_episodes = lerobot_rl_dataset.split_episode_indices(40, "train")
    val_episodes = lerobot_rl_dataset.split_episode_indices(40, "val")
    train_episode, val_episode = train_episodes[3], val_episodes[0]
    excluded = {"task_1": {train_episode: _excluded(0, train_episode), val_episode: _excluded(0, val_episode)}}

    (train_spec,) = beta.discover_agibot_beta_specs(str(tmp_path), split="train", excluded_episodes=excluded)
    (val_spec,) = beta.discover_agibot_beta_specs(str(tmp_path), split="val", excluded_episodes=excluded)

    assert train_spec.keep_episode_indices == tuple(index for index in train_episodes if index != train_episode)
    assert val_spec.keep_episode_indices == tuple(index for index in val_episodes if index != val_episode)


def test_discovery_drops_a_dataset_whose_episodes_are_all_excluded(tmp_path):
    _dataset_testing.write_beta_task(tmp_path, "task_1", [0, 1])
    _dataset_testing.write_beta_task(tmp_path, "task_2", [0, 1, 2])

    specs = beta.discover_agibot_beta_specs(
        str(tmp_path), excluded_episodes={"task_1": {0: _excluded(0, 0), 1: _excluded(0, 1)}}
    )

    assert [spec.repo_id for spec in specs] == ["agibot_beta_task_2"]
    np.testing.assert_allclose(specs[0].weight, 1.0)


@pytest.mark.parametrize(
    ("excluded_episodes", "message"),
    [
        ({"task_9": {0: beta.ExcludedBetaEpisode(0, 100)}}, "lists task dirs that .* lacks: \\['task_9'\\]"),
        ({"task_1": {7: beta.ExcludedBetaEpisode(0, 107)}}, "lacks: episode_index \\[7\\]"),
        ({"task_1": {2: beta.ExcludedBetaEpisode(1, 102)}}, "disagrees .* from episode_index \\[2\\]"),
        ({"task_1": {2: beta.ExcludedBetaEpisode(0, 99)}}, "disagrees .* from episode_index \\[2\\]"),
    ],
    ids=["unknown_task_dir", "absent_episode", "other_data_file", "other_length"],
)
def test_discovery_raises_unless_every_excluded_episode_is_found_as_the_table_saw_it(
    tmp_path, excluded_episodes, message
):
    _dataset_testing.write_beta_task(tmp_path, "task_1", [0, 1, 2])

    with pytest.raises(ValueError, match=message):
        beta.discover_agibot_beta_specs(str(tmp_path), excluded_episodes=excluded_episodes)


def test_the_exclusion_table_groups_its_rows_by_task_dir(tmp_path):
    table_path = tmp_path / "excluded.parquet"
    _dataset_testing.write_exclusion_table(
        table_path, [("task_1", 5, 1, 105), ("task_1", 9, 2, 109), ("task_2", 0, 0, 100)]
    )

    assert beta.read_excluded_beta_episodes(str(table_path)) == {
        "task_1": {5: _excluded(1, 5), 9: _excluded(2, 9)},
        "task_2": {0: _excluded(0, 0)},
    }


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "lists no episodes"),
        ([("task_1", 5, 1, 105), ("task_1", 5, 1, 105)], "several rows for one episode"),
        ([("task_1", 5, 1, None)], "missing values"),
    ],
)
def test_the_exclusion_table_refuses_what_cannot_name_one_episode_each(tmp_path, rows, message):
    table_path = tmp_path / "excluded.parquet"
    _dataset_testing.write_exclusion_table(table_path, rows)

    with pytest.raises(ValueError, match=message):
        beta.read_excluded_beta_episodes(str(table_path))


def test_recorded_link7_poses_assemble_to_the_robot_model_gripper_poses():
    rng = np.random.default_rng(0)
    joints = rng.uniform(-1.0, 1.0, size=(3, 14))
    waist = np.stack([rng.uniform(0.0, 1.0, 3), rng.uniform(0.0, 0.5, 3)], axis=-1)
    link7 = np.stack([agibot_g1_kinematics.link7_poses(joints, waist, arm) for arm in ("left", "right")], axis=1)
    columns = {
        beta._STATE_END_POSITION: link7[..., :3, 3],
        beta._STATE_END_ORIENTATION: Rotation.from_matrix(link7[..., :3, :3].reshape(6, 3, 3))
        .as_quat()
        .reshape(3, 2, 4),
        beta._STATE_EFFECTOR: np.array([[35.0, 120.0]] * 3),
    }

    state = beta.assemble_canonical_state(columns)

    assert state.shape == (3, 16)
    assert state.dtype == np.float32
    positions, quaternions = agibot_g1_kinematics.gripper_poses(joints, waist, beta.BETA_GRIPPER_MODEL)
    np.testing.assert_allclose(state[:, 0:6], positions.reshape(3, 6), atol=1e-5)
    unified = Rotation.from_quat(state[:, 6:14].reshape(6, 4)).as_matrix()
    np.testing.assert_allclose(unified, Rotation.from_quat(quaternions.reshape(6, 4)).as_matrix(), atol=1e-5)
    np.testing.assert_array_equal(state[:, 14:16], [[35.0, 120.0]] * 3)


def _history_dataset(*, rl_mode: bool, action_chunk_size: int) -> beta.AgiBotBetaLeRobotDataset:
    dataset = beta.AgiBotBetaLeRobotDataset.__new__(beta.AgiBotBetaLeRobotDataset)
    dataset._action_chunk_size = action_chunk_size
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._dataset_fps = [30.0]
    dataset._state_history_lag_seconds = (0.1, 0.2)
    return dataset


@pytest.mark.parametrize(("rl_mode", "window"), [(True, [0.0, 2 / 30.0]), (False, [0.0])], ids=["rl", "bc"])
def test_structured_state_columns_are_requested_with_the_history_offsets(rl_mode, window):
    dataset = _history_dataset(rl_mode=rl_mode, action_chunk_size=2)

    delta_timestamps = dataset._delay_commanded_gripper(dataset._state_action_delta_timestamps(30.0), _spec(), 30.0)

    for column in beta.STATE_COLUMNS:
        assert delta_timestamps[column] == [-6 / 30.0, -3 / 30.0, *window]
    gripper_delay_seconds = round(beta.COMMANDED_GRIPPER_DELAY_SECONDS * 30.0) / 30.0
    for column in beta.ACTION_COLUMNS:
        delay_seconds = gripper_delay_seconds if column == beta._ACTION_EFFECTOR else 0.0
        assert delta_timestamps[column] == [i / 30.0 - delay_seconds for i in range(4 if rl_mode else 2)]


def test_history_rows_of_the_structured_state_windows_are_assembled_like_the_current_state():
    dataset = _history_dataset(rl_mode=False, action_chunk_size=2)
    state_columns = _distinct_frame_state_columns(3)
    action_columns = {
        key: np.broadcast_to(value, (2, *np.asarray(value).shape)).copy() for key, value in _action_columns().items()
    }

    transition = dataset._extract_state_and_actions({**state_columns, **action_columns}, 0)

    assembled = beta.assemble_canonical_state(state_columns)
    np.testing.assert_array_equal(transition.state_history, assembled[:2][::-1])
    np.testing.assert_array_equal(transition.current_state, assembled[2])
    assert transition.current_actions.shape == (2, 22)
