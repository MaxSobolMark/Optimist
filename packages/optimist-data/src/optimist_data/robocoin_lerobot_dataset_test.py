"""Tests for RoboCOINLeRobotDataset math."""

import dataclasses
import itertools
import json
import os
import types

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.agilex_aloha_kinematics as agilex_aloha_kinematics
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data import shard_eligibility
import optimist_data.camera_layout as camera_layout
from optimist_data.data_config import DataConfig
import optimist_data.data_configs.robocoin as robocoin_data_config
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.robocoin_lerobot_dataset as robocoin_lerobot_dataset


def _dataset_for_unit_tests(
    *,
    use_eef: bool = False,
    rl_mode: bool = True,
    action_chunk_size: int = 4,
    discount: float = 0.9,
    reward_scale: float = 1.0,
    reward_bias: float = 0.0,
) -> robocoin_lerobot_dataset.RoboCOINLeRobotDataset:
    ds = robocoin_lerobot_dataset.RoboCOINLeRobotDataset.__new__(robocoin_lerobot_dataset.RoboCOINLeRobotDataset)
    ds._action_chunk_size = action_chunk_size
    ds._discount = discount
    ds._reward_scale = reward_scale
    ds._reward_bias = reward_bias
    ds._use_eef = use_eef
    ds._rl_mode = rl_mode
    ds._achieved_actions = False
    ds._image_obs_keys = ("cam_0", "cam_1", "cam_2")
    ds._include_images = False
    ds._image_views = ()
    ds._target_image_size = None
    ds._steps_to_subtask_end_by_ds = []
    ds._first_null_index_by_ds = []
    ds._subtask_annotation_by_ds = []
    ds._subtask_index_to_text_by_ds = []
    ds._skip_subtask_instructions = frozenset()
    ds._keep_subtask_instructions = frozenset()
    ds._excluded_subtask_indices_by_ds = {}
    ds._robot_type_by_spec_name = {}
    ds._right_base_offset_y_by_spec_name = {}
    ds._preselected_start_frames_by_dataset = None
    return ds


class _ArrayWithNumpy:
    def __init__(self, values):
        self._values = np.asarray(values)

    def numpy(self):
        return self._values


class _StubHfDataset:
    def __init__(self):
        self.files = (
            "gs://bucket/robocoin/data/chunk-000/episode_000000.parquet",
            "gs://bucket/robocoin/data/chunk-000/episode_000001.parquet",
        )
        self.column_names = ("subtask_annotation",)
        self._episode_annotations = (
            [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
            [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
        )
        self.read_episode_positions = []

    def __len__(self):
        return 4

    def read_episode_columns(self, episode_position, columns):
        assert columns == ["subtask_annotation"]
        self.read_episode_positions.append(episode_position)
        return {"subtask_annotation": self._episode_annotations[episode_position]}


def _stub_handle():
    return types.SimpleNamespace(
        hf_dataset=_StubHfDataset(),
        episode_data_index={
            "from": _ArrayWithNumpy([0, 2]),
            "to": _ArrayWithNumpy([2, 4]),
        },
    )


def test_eef_action_fetch_covers_video_conditioning_horizon():
    ds = _dataset_for_unit_tests(use_eef=True, action_chunk_size=30)
    ds._video_conditioning_action_horizon = 90

    delta_timestamps = ds._extra_delta_timestamps(30.0)
    offsets = delta_timestamps["gripper_open_scale_action"]

    assert len(offsets) == 90
    assert offsets[0] == 0.0
    assert offsets[-1] == 89 / 30
    assert delta_timestamps["gripper_open_scale_state"] == delta_timestamps["observation.state"] == [0.0, 1.0]
    # End-effector poses come from the arm joints, so the recorded poses are never read.
    assert set(delta_timestamps) == {"observation.state", "gripper_open_scale_state", "gripper_open_scale_action"}


@pytest.mark.parametrize(
    ("keep_episode_indices", "expected_owned", "expected_first_null"),
    [
        (None, [0, 1], [1, 1, 1, 1]),
        ((1,), [1], [0, 0, 1, 1]),
        ((), [], [0, 0, 0, 0]),
    ],
)
def test_precompute_uses_spec_ownership_for_remote_parquets(
    monkeypatch,
    keep_episode_indices,
    expected_owned,
    expected_first_null,
):
    ds = _dataset_for_unit_tests()
    ds._build_missing_precompute_cache = True
    handle = _stub_handle()
    spec = robocoin_lerobot_dataset.lerobot_rl_dataset.LeRobotDatasetSpec(
        name="remote",
        repo_id="org/robocoin",
        weight=1.0,
        root="gs://bucket/robocoin",
        keep_episode_indices=keep_episode_indices,
    )
    monkeypatch.setattr(robocoin_lerobot_dataset, "_try_load_precompute_cache", lambda *args: None)
    monkeypatch.setattr(robocoin_lerobot_dataset, "_save_precompute_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(ds, "_load_subtask_text_mapping", lambda _: ({0: "null", 1: "task"}, 0))
    original_exists = os.path.exists

    def reject_remote_path_existence_checks(path):
        if str(path).startswith("gs://"):
            raise AssertionError(f"Remote ownership must not use os.path.exists: {path}")
        return original_exists(path)

    monkeypatch.setattr(os.path, "exists", reject_remote_path_existence_checks)

    ds._per_dataset_precompute(handle, spec, ds_idx=0)

    assert handle.hf_dataset.read_episode_positions == expected_owned
    np.testing.assert_array_equal(ds._first_null_index_by_ds[0], np.asarray(expected_first_null, dtype=np.int32))


def test_precompute_cache_miss_fails_without_reading_dataset(monkeypatch):
    ds = _dataset_for_unit_tests()
    ds._build_missing_precompute_cache = False
    handle = _stub_handle()
    spec = robocoin_lerobot_dataset.lerobot_rl_dataset.LeRobotDatasetSpec(
        name="remote",
        repo_id="org/robocoin",
        weight=1.0,
        root="gs://bucket/robocoin",
        keep_episode_indices=(1,),
    )
    monkeypatch.setenv("OPTIMIST_PRECOMPUTE_CACHE_DIR", "/prepared/robocoin")
    monkeypatch.setattr(robocoin_lerobot_dataset, "_try_load_precompute_cache", lambda *args: None)

    with pytest.raises(FileNotFoundError, match="Training never builds this cache automatically"):
        ds._per_dataset_precompute(handle, spec, ds_idx=0)

    assert handle.hf_dataset.read_episode_positions == []


def test_precompute_cache_requires_explicit_directory(monkeypatch):
    monkeypatch.delenv("OPTIMIST_PRECOMPUTE_CACHE_DIR", raising=False)

    with pytest.raises(RuntimeError, match="requires OPTIMIST_PRECOMPUTE_CACHE_DIR"):
        robocoin_lerobot_dataset._precompute_cache_root()


def test_precompute_cache_reuses_exact_episode_coverage(monkeypatch, tmp_path):
    monkeypatch.setenv("OPTIMIST_PRECOMPUTE_CACHE_DIR", str(tmp_path))
    spec = robocoin_lerobot_dataset.lerobot_rl_dataset.LeRobotDatasetSpec(
        name="remote",
        repo_id="org/robocoin",
        weight=1.0,
        root="gs://bucket/robocoin",
        keep_episode_indices=(1,),
    )
    path = robocoin_lerobot_dataset._precompute_cache_path(spec, (1,))
    assert path is not None
    np.savez(
        path,
        subtask_annotation=np.zeros((4, 5), dtype=np.int32),
        first_null_index=np.zeros(4, dtype=np.int32),
        steps_to_subtask_end=np.zeros((4, 5), dtype=np.int32),
        subtask_text=np.array({0: "null"}, dtype=object),
    )

    assert robocoin_lerobot_dataset._try_load_precompute_cache(spec, (1,), 4) is not None
    assert robocoin_lerobot_dataset._try_load_precompute_cache(spec, (2,), 4) is None


@pytest.mark.parametrize("keep_episode_indices", [(2,), (0, 0), (True,)])
def test_precompute_rejects_invalid_owned_episode_positions(monkeypatch, keep_episode_indices):
    ds = _dataset_for_unit_tests()
    handle = _stub_handle()
    spec = robocoin_lerobot_dataset.lerobot_rl_dataset.LeRobotDatasetSpec(
        name="invalid",
        repo_id="org/robocoin",
        weight=1.0,
        root="gs://bucket/robocoin",
        keep_episode_indices=keep_episode_indices,
    )
    monkeypatch.setattr(robocoin_lerobot_dataset, "_try_load_precompute_cache", lambda *args: None)

    with pytest.raises(ValueError, match=r"episode positions|repeats owned"):
        ds._per_dataset_precompute(handle, spec, ds_idx=0)


def test_closed_form_mc_return_matches_gamma_to_the_k_with_bias_and_scale():
    ds = _dataset_for_unit_tests()
    mc = ds._closed_form_mc_return(np.array([3, 6, 9, 0, 100], dtype=np.int32))
    np.testing.assert_allclose(mc, [0.9**3, 0.9**6, 0.9**9, 1.0, 0.9**100], atol=1e-6)

    biased = _dataset_for_unit_tests(reward_bias=-1.0)
    mc = biased._closed_form_mc_return(np.array([0, 5], dtype=np.int32))
    np.testing.assert_allclose(mc, [0.0, -(1.0 - 0.9**5) / (1.0 - 0.9)], atol=1e-6)


def test_fill_steps_to_subtask_end_handles_transitions():
    # Slot 0 runs subtask A for steps 0..2, then subtask B for steps 3..5; slot 2 runs subtask C for
    # steps 0..3 only, so the remaining-step count is written to whichever slot holds the subtask.
    null_idx = -1
    num_frames = 6
    ann = np.full((num_frames, 5), null_idx, dtype=np.int32)
    ann[0:3, 0] = 10
    ann[3:6, 0] = 20
    ann[0:4, 2] = 42
    out = np.zeros((num_frames, 5), dtype=np.int32)
    robocoin_lerobot_dataset.RoboCOINLeRobotDataset._fill_steps_to_subtask_end_for_episode(
        ann, out, null_subtask_index=null_idx
    )
    np.testing.assert_array_equal(out[0:3, 0], [2, 1, 0])
    np.testing.assert_array_equal(out[3:6, 0], [2, 1, 0])
    np.testing.assert_array_equal(out[:, 2], [3, 2, 1, 0, 0, 0])
    np.testing.assert_array_equal(out[:, [1, 3, 4]], 0)


def test_compute_rl_fields_uses_precomputed_array():
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=0.9)
    # Subtask 0 completes at frame 3 (inside the window starting at 0), subtask 1 at frame 6 (outside).
    steps = np.full((8, 5), 99, dtype=np.int32)
    steps[:, 0] = np.maximum(0, 3 - np.arange(8))
    steps[:, 1] = np.maximum(0, 6 - np.arange(8))
    ds._steps_to_subtask_end_by_ds = [steps]
    ds._first_null_index_by_ds = [np.array([3] * 8, dtype=np.int32)]
    ds._episode_boundaries = [np.array([[0, 8]], dtype=np.int64)]

    chunk_r, chunk_term, chunk_trunc = ds._compute_rl_fields({}, local_idx=0, ds_idx=0)

    assert chunk_r.shape == (5,)
    assert chunk_term.shape == (5,)
    assert isinstance(chunk_trunc, bool)
    np.testing.assert_allclose(chunk_r[0], 0.9**3, atol=1e-6)
    assert chunk_term[0]
    assert not chunk_term[1]
    assert not chunk_trunc


def test_compute_rl_fields_masks_out_post_termination_rewards():
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=1.0, reward_scale=1.0, reward_bias=0.0)
    # Craft a steps array where subtask 0 hits 0 at step 1 and 3 (two completions).
    steps = np.zeros((4, 5), dtype=np.int32)
    steps[0, 0] = 1
    steps[1, 0] = 0  # first completion
    steps[2, 0] = 1
    steps[3, 0] = 0  # second completion — should be masked out after the first done
    ds._steps_to_subtask_end_by_ds = [steps]
    ds._first_null_index_by_ds = [np.array([1] * 4, dtype=np.int32)]
    ds._episode_boundaries = [np.array([[0, 4]], dtype=np.int64)]

    chunk_r, _, _ = ds._compute_rl_fields({}, local_idx=0, ds_idx=0)
    # Only the first reward at step 1 is counted: discounted sum with gamma=1 = 1.0.
    np.testing.assert_allclose(chunk_r[0], 1.0, atol=1e-6)


def test_compute_rl_fields_does_not_cross_episode_boundary():
    ds = _dataset_for_unit_tests(action_chunk_size=4)
    steps = np.full((8, 5), 10, dtype=np.int32)
    steps[4:, 0] = 0
    ds._steps_to_subtask_end_by_ds = [steps]
    ds._first_null_index_by_ds = [np.ones(8, dtype=np.int32)]
    ds._episode_boundaries = [np.array([[0, 4], [4, 8]], dtype=np.int64)]

    chunk_reward, chunk_termination, chunk_truncation = ds._compute_rl_fields({}, local_idx=2, ds_idx=0)

    assert chunk_reward[0] == 0.0
    assert not chunk_termination[0]
    assert chunk_truncation


def test_per_frame_transform_applies_per_spec_reorder():
    ds = _dataset_for_unit_tests(use_eef=False)
    spec = robocoin_lerobot_dataset.lerobot_rl_dataset.LeRobotDatasetSpec(name="t", repo_id="t", weight=1.0)
    ds._datasets = [spec]
    state_perm = np.array([13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int64)
    ds._reorder_by_spec_name = {
        "t": {
            "state": state_perm,
            "action": state_perm,
        }
    }
    columns = {
        "observation.state": np.arange(14, dtype=np.float32),
        "action": np.arange(14, dtype=np.float32),
    }
    state, action = ds._apply_per_frame_transform(columns, ds_idx=0)
    np.testing.assert_array_equal(state, columns["observation.state"][::-1])
    np.testing.assert_array_equal(action, columns["action"][::-1])


def _eef_dataset(robot_type: str) -> robocoin_lerobot_dataset.RoboCOINLeRobotDataset:
    ds = _dataset_for_unit_tests(use_eef=True)
    spec = robocoin_lerobot_dataset.lerobot_rl_dataset.LeRobotDatasetSpec(
        name=f"robocoin/{robot_type}_example", repo_id=f"{robot_type}_example", weight=1.0
    )
    ds._datasets = [spec]
    ds._robot_type_by_spec_name = {spec.name: robot_type}
    reversed_joints = np.arange(13, -1, -1, dtype=np.int64)
    ds._reorder_by_spec_name = {
        spec.name: {
            "state": reversed_joints,
            "action": reversed_joints,
            "gripper_scale_state": np.array([1, 0], dtype=np.int64),
            "gripper_scale_action": np.array([1, 0], dtype=np.int64),
        }
    }
    return ds


_ARM_JOINT_SLOTS = [*range(6), *range(7, 13)]


def _joints_within_limits(rng: np.random.Generator, *leading_shape: int) -> np.ndarray:
    """`[*leading_shape, 14]` joints in `REQUIRED_DIM_NAMES` order: arm joints in the PiPER range, grippers at 0.5."""
    lower = np.tile(agilex_aloha_kinematics.ARM_JOINT_LOWER_LIMITS, 2)
    upper = np.tile(agilex_aloha_kinematics.ARM_JOINT_UPPER_LIMITS, 2)
    joints = np.full((*leading_shape, 14), 0.5, dtype=np.float32)
    joints[..., _ARM_JOINT_SLOTS] = rng.uniform(lower, upper, size=(*leading_shape, 12))
    return joints


def test_per_frame_transform_poses_the_reordered_joints_through_the_agilex_model():
    ds = _eef_dataset("Split_aloha")
    rng = np.random.default_rng(3)
    canonical_state = _joints_within_limits(rng)
    canonical_action = _joints_within_limits(rng, 2)
    columns = {
        # Stored in reverse canonical order; the spec's reorder restores `REQUIRED_DIM_NAMES` order.
        "observation.state": canonical_state[::-1].copy(),
        "action": canonical_action[:, ::-1].copy(),
        "gripper_open_scale_state": np.zeros(2, dtype=np.float32),
        "gripper_open_scale_action": np.zeros((2, 2), dtype=np.float32),
    }

    source_state, source_action = ds._apply_per_frame_transform(columns, ds_idx=0)

    assert source_state.shape == (16,)
    assert source_action.shape == (2, 16)
    assert source_state.dtype == source_action.dtype == np.float32
    for canonical, source in ((canonical_state, source_state), (canonical_action, source_action)):
        for joint_slice, arm, pose_offset in ((slice(0, 6), "left", 0), (slice(7, 13), "right", 8)):
            position, quaternion = agilex_aloha_kinematics.gripper_pose(canonical[..., joint_slice], arm)
            np.testing.assert_allclose(source[..., pose_offset : pose_offset + 3], position, atol=1e-6)
            np.testing.assert_allclose(source[..., pose_offset + 3 : pose_offset + 7], quaternion, atol=1e-6)


def test_per_frame_transform_takes_grippers_from_the_open_scale_columns():
    ds = _eef_dataset("Split_aloha")
    closed, opened = robocoin_lerobot_dataset.GRIPPER_OPEN_SCALE_RANGES["Split_aloha"]
    # The joint-space gripper slots hold raw values far outside [0, 1]; only the open-scale columns count.
    state = np.zeros(14, dtype=np.float32)
    state[[0, 7]] = [11.849, -11.985]
    action = np.zeros((2, 14), dtype=np.float32)
    action[:, 7] = [100.0, 0.0]
    action[:, 0] = [11.853, -10.501]
    columns = {
        "observation.state": state,
        "action": action,
        # Stored right-then-left; the spec's gripper-scale reorder restores left-then-right.
        "gripper_open_scale_state": np.array([0.25 * opened, 0.75 * opened], dtype=np.float32),
        "gripper_open_scale_action": np.array([[opened, closed], [2.0 * opened, closed - 0.1]], dtype=np.float32),
    }

    source_state, source_action = ds._apply_per_frame_transform(columns, ds_idx=0)

    np.testing.assert_allclose(source_state[[7, 15]], [0.75, 0.25], atol=1e-6)
    # Scales beyond the empirical range clip to fully open or closed.
    np.testing.assert_allclose(source_action[:, 7], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(source_action[:, 15], [1.0, 1.0], atol=1e-6)


@pytest.mark.parametrize(("rl_mode", "window"), [(True, [0.0, 1.0]), (False, [0.0])], ids=["rl", "bc"])
def test_state_history_leads_the_state_and_gripper_scale_windows_alike(rl_mode, window):
    ds = _dataset_for_unit_tests(use_eef=True, rl_mode=rl_mode, action_chunk_size=30)
    ds._video_conditioning_action_horizon = None
    ds._state_history_lag_seconds = (0.1, 0.2)

    delta_timestamps = ds._extra_delta_timestamps(30.0)

    expected = [-6 / 30.0, -3 / 30.0, *window]
    assert delta_timestamps["observation.state"] == delta_timestamps["gripper_open_scale_state"] == expected
    # The action windows carry no history.
    assert delta_timestamps["gripper_open_scale_action"] == [i / 30.0 for i in range(30 if not rl_mode else 60)]


def test_gripper_open_scales_land_in_the_state_history_rows_like_in_the_current_state():
    ds = _eef_dataset("Split_aloha")
    ds._rl_mode = False
    ds._action_chunk_size = 2
    ds._video_conditioning_action_horizon = None
    ds._state_history_lag_seconds = (0.1,)
    ds._dataset_fps = [30.0]
    closed, opened = robocoin_lerobot_dataset.GRIPPER_OPEN_SCALE_RANGES["Split_aloha"]
    # Rows are the history frame then the current frame; each stores right-then-left like the single-frame case.
    stored_scales = np.array([[0.25 * opened, 0.75 * opened], [0.5 * opened, 0.1 * opened]], dtype=np.float32)

    transition = ds._extract_state_and_actions(
        {
            "observation.state": np.zeros((2, 14), dtype=np.float32),
            "action": np.zeros((2, 14), dtype=np.float32),
            "gripper_open_scale_state": stored_scales,
            "gripper_open_scale_action": np.zeros((2, 2), dtype=np.float32),
        },
        0,
    )

    def left_right(stored_row: np.ndarray) -> np.ndarray:
        return np.clip((stored_row[::-1] - closed) / (opened - closed), 0.0, 1.0)

    assert transition.state_history.shape == (1, 16)
    np.testing.assert_allclose(transition.state_history[0, [7, 15]], left_right(stored_scales[0]), atol=1e-6)
    np.testing.assert_allclose(transition.current_state[[7, 15]], left_right(stored_scales[1]), atol=1e-6)


def test_grasp_point_poses_map_onto_the_unified_space_unchanged():
    # RoboCOIN's poses are already REP-103 grasp points with gripper-axes orientations, so the
    # unified mappings only reorder them; the action's 6D rotation is the state quaternion's first two columns.
    ds = _eef_dataset("Cobot_Magic")
    rng = np.random.default_rng(4)
    joints = _joints_within_limits(rng, 1)
    columns = {
        "observation.state": joints[0][::-1].copy(),
        "action": joints[:, ::-1].copy(),
        "gripper_open_scale_state": np.full(2, 0.4, dtype=np.float32),
        "gripper_open_scale_action": np.full((1, 2), 0.4, dtype=np.float32),
    }
    source_state, source_action = ds._apply_per_frame_transform(columns, ds_idx=0)

    unified_state = state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(source_state)
    unified_action = state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(source_action)

    for source_offset, state_position, state_orientation, action_position, action_orientation in (
        (0, slice(0, 3), slice(6, 10), slice(0, 3), slice(6, 12)),
        (8, slice(3, 6), slice(10, 14), slice(3, 6), slice(12, 18)),
    ):
        source_position = source_state[source_offset : source_offset + 3]
        source_rotation = Rotation.from_quat(source_state[source_offset + 3 : source_offset + 7]).as_matrix()
        np.testing.assert_allclose(unified_state[state_position], source_position, atol=1e-6)
        np.testing.assert_allclose(unified_action[0, action_position], source_position, atol=1e-6)
        np.testing.assert_allclose(
            Rotation.from_quat(unified_state[state_orientation]).as_matrix(), source_rotation, atol=1e-6
        )
        np.testing.assert_allclose(
            unified_action[0, action_orientation],
            np.concatenate([source_rotation[:, 0], source_rotation[:, 1]]),
            atol=1e-6,
        )


# =============================================================================
# Arm joint range guard
# =============================================================================


def test_arm_joints_inside_the_range_widened_by_the_margin_pass_whatever_the_gripper_slots_hold():
    margin = robocoin_lerobot_dataset.ARM_JOINT_LIMIT_MARGIN_RAD
    lower = np.tile(agilex_aloha_kinematics.ARM_JOINT_LOWER_LIMITS, 2) - margin + 1e-3
    upper = np.tile(agilex_aloha_kinematics.ARM_JOINT_UPPER_LIMITS, 2) + margin - 1e-3
    joint_block = np.zeros((2, 14))
    joint_block[0, _ARM_JOINT_SLOTS] = lower
    joint_block[1, _ARM_JOINT_SLOTS] = upper
    joint_block[:, (6, 13)] = [[1e6, -1e6], [np.nan, np.inf]]

    robocoin_lerobot_dataset.require_arm_joints_within_limits(joint_block, source="test read")


@pytest.mark.parametrize(
    ("slot", "value", "joint_name"),
    [
        (0, 33071.5, "left_arm_joint_1_rad"),
        (9, 3.0, "right_arm_joint_3_rad"),
        (8, -0.31, "right_arm_joint_2_rad"),
        (12, np.nan, "right_arm_joint_6_rad"),
        (4, np.inf, "left_arm_joint_5_rad"),
    ],
)
def test_an_arm_joint_past_the_margin_or_not_finite_raises_naming_the_reading(slot, value, joint_name):
    joint_block = _joints_within_limits(np.random.default_rng(0), 3)
    joint_block[2, slot] = value

    stored_reading = float(joint_block.dtype.type(value))
    with pytest.raises(ValueError, match=rf"test read: {joint_name} reads {stored_reading} rad at row 2 of the read"):
        robocoin_lerobot_dataset.require_arm_joints_within_limits(joint_block, source="test read")


def _corrupt_eef_columns(*, corrupt_signal: str, **location: int) -> dict[str, np.ndarray]:
    """Raw per-frame columns of a 3-row window whose second row has a corrupt left-arm joint in `corrupt_signal`."""
    rng = np.random.default_rng(5)
    joints = {"state": _joints_within_limits(rng, 3), "action": _joints_within_limits(rng, 3)}
    joints[corrupt_signal][1, 2] = 33071.621
    return {
        # Stored in reverse canonical order, as the spec's reorder in `_eef_dataset` expects.
        "observation.state": joints["state"][:, ::-1].copy(),
        "action": joints["action"][:, ::-1].copy(),
        "gripper_open_scale_state": np.zeros((3, 2), dtype=np.float32),
        "gripper_open_scale_action": np.zeros((3, 2), dtype=np.float32),
        **{key: np.array(value) for key, value in location.items()},
    }


@pytest.mark.parametrize("signal", ["state", "action"])
def test_a_corrupt_per_frame_read_raises_naming_repo_episode_and_frame(signal):
    ds = _eef_dataset("Split_aloha")
    columns = _corrupt_eef_columns(corrupt_signal=signal, episode_index=7, frame_index=120)

    expected_message = (
        rf"repo 'Split_aloha_example', episode 7, frame 120, {signal}: "
        r"left_arm_joint_3_rad reads 33071\.62\d* rad at row 1 of the read"
    )
    with pytest.raises(ValueError, match=expected_message):
        ds._apply_per_frame_transform(columns, ds_idx=0)


def test_a_corrupt_whole_episode_read_raises_naming_repo_episode_and_frame_row():
    ds = _eef_dataset("Split_aloha")
    columns = _corrupt_eef_columns(corrupt_signal="action")
    columns["episode_index"] = np.full(3, 9)
    columns["frame_index"] = np.arange(3)

    expected_message = (
        r"repo 'Split_aloha_example', episode 9 \(whole-episode read, rows are frames\), action: "
        r".* at row 1 of the read"
    )
    with pytest.raises(ValueError, match=expected_message):
        ds._apply_per_frame_transform(columns, ds_idx=0)


def test_a_corrupt_read_without_episode_columns_still_raises_naming_the_repo():
    ds = _eef_dataset("Split_aloha")
    columns = _corrupt_eef_columns(corrupt_signal="state")

    with pytest.raises(ValueError, match=r"repo 'Split_aloha_example', state: .* at row 1 of the read"):
        ds._apply_per_frame_transform(columns, ds_idx=0)


def test_whole_episode_reads_carry_the_episode_and_frame_columns_that_locate_corrupt_joints():
    assert {"episode_index", "frame_index"} <= set(_eef_dataset("Cobot_Magic")._norm_stats_extra_columns())


# =============================================================================
# Excluding episodes by their joint readings
# =============================================================================

_JOINT_TABLE_COLUMNS = ["repo", "episode_index", "has_corrupt_joint_frames", "joint_filter_flag"]


def _write_joint_table(path, rows_by_repo: dict[str, dict[int, str]]) -> str:
    """Write a joint-reading scan table with one row per `{repo: {episode_index: joint_filter_flag}}` entry.

    A `CORRUPT_OUT_OF_LIMIT` flag also sets `has_corrupt_joint_frames`, as the scan does.
    """
    rows = [
        (repo, episode_index, flag == "CORRUPT_OUT_OF_LIMIT", flag)
        for repo, flags_by_episode in rows_by_repo.items()
        for episode_index, flag in flags_by_episode.items()
    ]
    pd.DataFrame(rows, columns=_JOINT_TABLE_COLUMNS).to_parquet(path)
    return str(path)


def _write_repo_with_episodes(repo_dir, episode_indices) -> None:
    _write_robocoin_metadata(repo_dir)
    (repo_dir / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": episode_index}) + "\n" for episode_index in episode_indices)
    )


def _table_flags(num_episodes: int, **flagged: tuple[int, ...]) -> dict[int, str]:
    """`{episode_index: joint_filter_flag}` for `num_episodes` episodes; `flagged` maps a flag to its episodes."""
    flags = dict.fromkeys(range(num_episodes), "OK")
    for flag, episodes in flagged.items():
        flags.update(dict.fromkeys(episodes, flag))
    return flags


def test_joint_scans_flag_the_episodes_carrying_any_requested_flag(tmp_path):
    table_path = _write_joint_table(
        tmp_path / "joints.parquet",
        {
            "Cobot_Magic_a": _table_flags(
                6,
                CORRUPT_OUT_OF_LIMIT=(1,),
                DROPOUT_SPIKE_1_2_FRAMES_IN_LIMIT=(2,),
                STEP_JUMP_GT_0P3_RAD_IN_LIMIT=(4,),
            )
        },
    )

    default = robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt",))
    every_flag = robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt", "dropout_spike", "step_jump"))

    assert default["Cobot_Magic_a"].scanned_episodes == frozenset(range(6))
    assert default["Cobot_Magic_a"].flagged_episodes == {1}
    assert every_flag["Cobot_Magic_a"].flagged_episodes == {1, 2, 4}


def test_joint_scans_reject_unknown_flags_no_flags_and_repeated_episodes(tmp_path):
    table_path = _write_joint_table(tmp_path / "joints.parquet", {"Cobot_Magic_a": _table_flags(2)})
    repeated_path = _write_joint_table(tmp_path / "repeated.parquet", {"Cobot_Magic_a": _table_flags(2)})
    repeated_table = pd.read_parquet(repeated_path)
    pd.concat([repeated_table, repeated_table]).to_parquet(repeated_path)

    with pytest.raises(ValueError, match=r"Unknown joint exclusion flags \['wobble'\]"):
        robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt", "wobble"))
    with pytest.raises(ValueError, match="at least one flag"):
        robocoin_lerobot_dataset.read_joint_scans(table_path, ())
    with pytest.raises(ValueError, match="several rows for one episode"):
        robocoin_lerobot_dataset.read_joint_scans(repeated_path, ("corrupt",))


def test_discovery_leaves_out_each_repos_flagged_episodes_and_keeps_the_unflagged_repos_whole(tmp_path):
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_flagged", range(8))
    _write_repo_with_episodes(tmp_path / "data" / "Split_aloha_clean", range(5))
    table_path = _write_joint_table(
        tmp_path / "joints.parquet",
        {
            "Cobot_Magic_flagged": _table_flags(8, CORRUPT_OUT_OF_LIMIT=(0, 5), STEP_JUMP_GT_0P3_RAD_IN_LIMIT=(2,)),
            "Split_aloha_clean": _table_flags(5),
            "Cobot_Magic_not_discovered": _table_flags(3, CORRUPT_OUT_OF_LIMIT=(1,)),
        },
    )

    specs = robocoin_lerobot_dataset.discover_robocoin_specs(
        str(tmp_path / "data"),
        split="all",
        joint_exclusions=robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt",)),
    )

    keep_by_repo = {spec.repo_id: spec.keep_episode_indices for spec in specs}
    assert keep_by_repo == {"Cobot_Magic_flagged": (1, 2, 3, 4, 6, 7), "Split_aloha_clean": None}


def test_a_joint_table_covering_agilex_cobot_magic_repos_still_validates_when_discovery_leaves_them_out(tmp_path):
    for repo, num_episodes in (("Agilex_Cobot_Magic_fold", 4), ("Cobot_Magic_flagged", 6), ("Split_aloha_clean", 3)):
        _write_repo_with_episodes(tmp_path / "data" / repo, range(num_episodes))
    table_path = _write_joint_table(
        tmp_path / "joints.parquet",
        {
            "Agilex_Cobot_Magic_fold": _table_flags(4, CORRUPT_OUT_OF_LIMIT=(1,)),
            "Cobot_Magic_flagged": _table_flags(6, CORRUPT_OUT_OF_LIMIT=(0, 5)),
            "Split_aloha_clean": _table_flags(3),
        },
    )
    joint_exclusions = robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt",))

    without_agilex = robocoin_lerobot_dataset.discover_robocoin_specs(
        str(tmp_path / "data"), split="all", joint_exclusions=joint_exclusions
    )
    with_agilex = robocoin_lerobot_dataset.discover_robocoin_specs(
        str(tmp_path / "data"), split="all", include_agilex_cobot_magic=True, joint_exclusions=joint_exclusions
    )

    assert {spec.repo_id: spec.keep_episode_indices for spec in without_agilex} == {
        "Cobot_Magic_flagged": (1, 2, 3, 4),
        "Split_aloha_clean": None,
    }
    assert {spec.repo_id: spec.keep_episode_indices for spec in with_agilex} == {
        "Agilex_Cobot_Magic_fold": (0, 2, 3),
        "Cobot_Magic_flagged": (1, 2, 3, 4),
        "Split_aloha_clean": None,
    }


def test_joint_exclusions_compose_with_the_split_and_frozen_camera_episodes(tmp_path, monkeypatch):
    monkeypatch.setattr(robocoin_lerobot_dataset, "FROZEN_CAMERA_EPISODES", {"Cobot_Magic_a": ((2, 4),)})
    num_episodes = 200
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_a", range(num_episodes))
    first_validation_episode = min(lerobot_rl_dataset.split_episode_indices(num_episodes, "val"))
    flagged = (3, 7, 11, 30, first_validation_episode)
    table_path = _write_joint_table(
        tmp_path / "joints.parquet", {"Cobot_Magic_a": _table_flags(num_episodes, CORRUPT_OUT_OF_LIMIT=flagged)}
    )
    joint_exclusions = robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt",))

    for split in ("train", "val", "all"):
        (spec,) = robocoin_lerobot_dataset.discover_robocoin_specs(
            str(tmp_path / "data"), split=split, joint_exclusions=joint_exclusions
        )

        expected = set(lerobot_rl_dataset.split_episode_indices(num_episodes, split)) - {2, 3, 4} - set(flagged)
        assert spec.keep_episode_indices == tuple(sorted(expected))


def test_joint_exclusions_name_episodes_by_their_episode_index_not_their_position(tmp_path):
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_gappy", (0, 1, 2, 5, 6))
    table_path = _write_joint_table(
        tmp_path / "joints.parquet",
        {"Cobot_Magic_gappy": {0: "OK", 1: "OK", 2: "OK", 5: "CORRUPT_OUT_OF_LIMIT", 6: "OK"}},
    )

    (spec,) = robocoin_lerobot_dataset.discover_robocoin_specs(
        str(tmp_path / "data"),
        split="all",
        joint_exclusions=robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt",)),
    )

    assert spec.keep_episode_indices == (0, 1, 2, 4)


def test_a_repo_whose_every_episode_is_flagged_is_dropped_and_the_weights_still_sum_to_one(tmp_path):
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_all_corrupt", range(3))
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_fine", range(3))
    _write_repo_with_episodes(tmp_path / "data" / "Split_aloha_fine", range(3))
    table_path = _write_joint_table(
        tmp_path / "joints.parquet",
        {
            "Cobot_Magic_all_corrupt": _table_flags(3, CORRUPT_OUT_OF_LIMIT=(0, 1, 2)),
            "Cobot_Magic_fine": _table_flags(3),
            "Split_aloha_fine": _table_flags(3),
        },
    )

    specs = robocoin_lerobot_dataset.discover_robocoin_specs(
        str(tmp_path / "data"),
        split="all",
        joint_exclusions=robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt",)),
    )

    assert [spec.repo_id for spec in specs] == ["Cobot_Magic_fine", "Split_aloha_fine"]
    assert sum(spec.weight for spec in specs) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("rows_by_repo", "error_pattern"),
    [
        pytest.param(
            {"Cobot_Magic_a": "covered"}, "no rows for RoboCOIN repo 'Split_aloha_b'", id="repo-missing-from-table"
        ),
        pytest.param(
            {"Cobot_Magic_a": "covered", "Split_aloha_b": "short"},
            r"no rows for 2 episodes of RoboCOIN repo 'Split_aloha_b', from episode_index \[3, 4\]",
            id="episodes-missing-from-table",
        ),
        pytest.param(
            {"Cobot_Magic_a": "covered", "Split_aloha_b": "flags-a-missing-episode"},
            r"flags episodes of RoboCOIN repo 'Split_aloha_b' that the dataset lacks: episode_index \[9\]",
            id="flagged-episode-not-in-dataset",
        ),
    ],
)
def test_discovery_requires_the_table_to_cover_every_repo_and_episode_it_keeps(tmp_path, rows_by_repo, error_pattern):
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_a", range(5))
    _write_repo_with_episodes(tmp_path / "data" / "Split_aloha_b", range(5))
    rows_by_name = {
        "covered": _table_flags(5),
        "short": _table_flags(3),
        "flags-a-missing-episode": {**_table_flags(5), 9: "CORRUPT_OUT_OF_LIMIT"},
    }
    table_path = _write_joint_table(
        tmp_path / "joints.parquet", {repo: rows_by_name[name] for repo, name in rows_by_repo.items()}
    )
    joint_exclusions = robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt",))

    with pytest.raises(ValueError, match=error_pattern):
        robocoin_lerobot_dataset.discover_robocoin_specs(
            str(tmp_path / "data"), split="all", joint_exclusions=joint_exclusions
        )


def test_the_config_reads_the_joint_table_only_when_it_resolves_datasets(tmp_path):
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_a", range(4))
    table_path = tmp_path / "joints.parquet"
    factory = robocoin_data_config.RoboCoinLeRobotDataConfig(
        discover_root=str(tmp_path / "data"), joint_exclusion_table_path=str(table_path)
    )

    _write_joint_table(table_path, {"Cobot_Magic_a": _table_flags(4, CORRUPT_OUT_OF_LIMIT=(2,))})
    (spec,) = factory.resolve_datasets()

    assert spec.keep_episode_indices == (0, 1, 3)


def test_the_config_without_a_joint_table_drops_nothing(tmp_path):
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_a", range(4))

    (spec,) = robocoin_data_config.RoboCoinLeRobotDataConfig(discover_root=str(tmp_path / "data")).resolve_datasets()

    assert spec.keep_episode_indices is None


def test_the_config_rejects_a_joint_table_without_flags_or_with_explicit_datasets():
    explicit = (lerobot_rl_dataset.LeRobotDatasetSpec(name="robocoin/x", repo_id="x", weight=1.0, root="/tmp/x"),)

    with pytest.raises(ValueError, match="at least one of joint_exclusion_flags"):
        robocoin_data_config.RoboCoinLeRobotDataConfig(
            discover_root="/tmp/robocoin", joint_exclusion_table_path="/tmp/joints.parquet", joint_exclusion_flags=()
        )
    with pytest.raises(ValueError, match="not explicit `datasets`"):
        robocoin_data_config.RoboCoinLeRobotDataConfig(
            datasets=explicit, joint_exclusion_table_path="/tmp/joints.parquet"
        )


def test_the_shard_eligibility_hash_follows_the_episodes_the_joint_table_flags(tmp_path):
    _write_repo_with_episodes(tmp_path / "data" / "Cobot_Magic_a", range(6))

    def eligibility_hash(flagged_episodes: tuple[int, ...]) -> str:
        table_path = _write_joint_table(
            tmp_path / "joints.parquet", {"Cobot_Magic_a": _table_flags(6, CORRUPT_OUT_OF_LIMIT=flagged_episodes)}
        )
        specs = robocoin_lerobot_dataset.discover_robocoin_specs(
            str(tmp_path / "data"),
            split="all",
            joint_exclusions=robocoin_lerobot_dataset.read_joint_scans(table_path, ("corrupt",)),
        )
        data_config = DataConfig(lerobot_dataset_class="robocoin", lerobot_datasets=specs)
        return shard_eligibility.config_hash(data_config, action_horizon=4)

    assert eligibility_hash((1,)) == eligibility_hash((1,))
    assert eligibility_hash((1,)) != eligibility_hash((2,))
    assert eligibility_hash((1,)) != eligibility_hash((1, 2))
    assert eligibility_hash((1,)) != eligibility_hash(())


def _write_robocoin_metadata(repo_dir) -> None:
    """Write a `meta/info.json` that passes RoboCOIN's discovery filter."""
    names_by_feature = {
        "observation.state": robocoin_lerobot_dataset.REQUIRED_DIM_NAMES,
        "action": robocoin_lerobot_dataset.REQUIRED_DIM_NAMES,
        "gripper_open_scale_state": robocoin_lerobot_dataset.GRIPPER_OPEN_SCALE_DIM_NAMES,
        "gripper_open_scale_action": robocoin_lerobot_dataset.GRIPPER_OPEN_SCALE_DIM_NAMES,
    }
    features = {
        feature: {"dtype": "float32", "shape": [len(names)], "names": list(names)}
        for feature, names in names_by_feature.items()
    }
    for camera in camera_layout.DEFAULT_CAMERA_ORDER:
        features[f"observation.images.{camera}"] = {"dtype": "video", "shape": [480, 640, 3]}
    (repo_dir / "meta").mkdir(parents=True)
    (repo_dir / "meta" / "info.json").write_text(json.dumps({"fps": 30, "features": features}))


def test_discovery_keeps_only_robot_types_with_a_robot_model(tmp_path):
    _write_robocoin_metadata(tmp_path / "Split_aloha_make_tea")
    # The unsupported repo has no metadata, so discovery would raise if it looked at it.
    (tmp_path / "R1_Lite_make_tea").mkdir()

    specs = robocoin_lerobot_dataset.discover_robocoin_specs(str(tmp_path), split="all")

    assert [spec.repo_id for spec in specs] == ["Split_aloha_make_tea"]


def test_agilex_cobot_magic_names_in_either_case_are_one_robot_type_discovered_only_on_request(tmp_path):
    names = ("Agilex_Cobot_Magic_fold_towel", "agilex_cobot_magic_pass_object")
    for name in names:
        assert robocoin_lerobot_dataset.robot_type_from_repo_id(name) == "Agilex_Cobot_Magic"
        _write_robocoin_metadata(tmp_path / name)
    _write_robocoin_metadata(tmp_path / "Cobot_Magic_close_book")

    default = robocoin_lerobot_dataset.discover_robocoin_specs(str(tmp_path), split="all")
    included = robocoin_lerobot_dataset.discover_robocoin_specs(
        str(tmp_path), split="all", include_agilex_cobot_magic=True
    )

    assert [spec.repo_id for spec in default] == ["Cobot_Magic_close_book"]
    assert sorted(spec.repo_id for spec in included) == sorted((*names, "Cobot_Magic_close_book"))
    assert "Agilex_Cobot_Magic" in robocoin_lerobot_dataset.GRIPPER_OPEN_SCALE_RANGES


def test_the_agilex_cobot_magic_dataset_prefixes_name_those_repos_dataset_ids(tmp_path):
    for name in ("Agilex_Cobot_Magic_fold_towel", "agilex_cobot_magic_pass_object", "Cobot_Magic_close_book"):
        _write_robocoin_metadata(tmp_path / name)

    specs = robocoin_lerobot_dataset.discover_robocoin_specs(
        str(tmp_path), split="all", include_agilex_cobot_magic=True
    )

    prefixes = robocoin_data_config.AGILEX_COBOT_MAGIC_DATASET_PREFIXES
    assert {spec.name for spec in specs if spec.name.startswith(prefixes)} == {
        "robocoin/Agilex_Cobot_Magic_fold_towel",
        "robocoin/agilex_cobot_magic_pass_object",
    }


def test_a_repo_with_swapped_wrist_camera_names_reads_each_camera_into_its_arms_tile(tmp_path, monkeypatch):
    monkeypatch.setattr(robocoin_lerobot_dataset, "SWAPPED_WRIST_CAMERA_REPOS", frozenset({"Cobot_Magic_swapped"}))
    for name in ("Cobot_Magic_swapped", "Cobot_Magic_straight"):
        _write_robocoin_metadata(tmp_path / name)
    info = json.loads((tmp_path / "Cobot_Magic_straight" / "meta" / "info.json").read_text())

    straight = robocoin_lerobot_dataset._build_per_dataset_arrays(info, "Cobot_Magic_straight")
    swapped = robocoin_lerobot_dataset._build_per_dataset_arrays(info, "Cobot_Magic_swapped")

    assert straight is not None
    assert swapped is not None
    top, left_wrist, right_wrist = straight["camera_layout"]
    assert swapped["camera_layout"] == (top, right_wrist, left_wrist)


@pytest.mark.parametrize("split", ["all", "train"])
def test_frozen_camera_episodes_are_left_out_of_every_split(tmp_path, monkeypatch, split):
    monkeypatch.setattr(robocoin_lerobot_dataset, "FROZEN_CAMERA_EPISODES", {"Cobot_Magic_frozen": ((2, 4), (9, 9))})
    _write_robocoin_metadata(tmp_path / "Cobot_Magic_frozen")
    info_path = tmp_path / "Cobot_Magic_frozen" / "meta" / "info.json"
    info_path.write_text(json.dumps({**json.loads(info_path.read_text()), "total_episodes": 40}))
    frozen = {2, 3, 4, 9}

    (spec,) = robocoin_lerobot_dataset.discover_robocoin_specs(str(tmp_path), split=split)

    expected = set(lerobot_rl_dataset.split_episode_indices(40, split)) - frozen
    assert spec.keep_episode_indices is not None
    assert set(spec.keep_episode_indices) == expected


def test_unusable_repos_are_skipped_without_reading_their_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(robocoin_lerobot_dataset, "UNUSABLE_REPOS", frozenset({"Cobot_Magic_unusable"}))
    _write_robocoin_metadata(tmp_path / "Cobot_Magic_kept")
    # The unusable repo has no metadata, so discovery would raise if it looked at it.
    (tmp_path / "Cobot_Magic_unusable").mkdir()

    specs = robocoin_lerobot_dataset.discover_robocoin_specs(str(tmp_path), split="all")

    assert [spec.repo_id for spec in specs] == ["Cobot_Magic_kept"]


def test_every_listed_agilex_repo_is_a_supported_robot_type_with_a_measured_delay():
    listed = (
        robocoin_lerobot_dataset.SWAPPED_WRIST_CAMERA_REPOS
        | set(robocoin_lerobot_dataset.FROZEN_CAMERA_EPISODES)
        | robocoin_lerobot_dataset.UNUSABLE_REPOS
    )
    for name in listed:
        assert robocoin_lerobot_dataset.robot_type_from_repo_id(name) in robocoin_lerobot_dataset.ALLOWED_ROBOT_TYPES
    for name in robocoin_lerobot_dataset.SWAPPED_WRIST_CAMERA_REPOS | set(
        robocoin_lerobot_dataset.FROZEN_CAMERA_EPISODES
    ):
        assert name in robocoin_lerobot_dataset.VIDEO_DELAY_MS
        assert name not in robocoin_lerobot_dataset.UNUSABLE_REPOS
    for runs in robocoin_lerobot_dataset.FROZEN_CAMERA_EPISODES.values():
        assert all(0 <= first <= last for first, last in runs)
        assert all(previous[1] < current[0] for previous, current in itertools.pairwise(runs))


def _dataset_with_subtask_blocklist() -> robocoin_lerobot_dataset.RoboCOINLeRobotDataset:
    ds = _dataset_for_unit_tests()
    ds._filter_30fps_only = False
    ds._skip_subtask_instructions = frozenset({"open drawer"})
    ds._keep_subtask_instructions = frozenset()
    ds._subtask_index_to_text_by_ds = [{0: "null", 1: "pick apple", 2: "place apple", 3: "open drawer"}]
    # [num_frames, 5] subtask indices; only slots < first_null are active. Subtask 3
    # ("open drawer") is blocklisted.
    ds._subtask_annotation_by_ds = [
        np.array(
            [
                [1, 0, 0, 0, 0],  # active {1}                  -> keep, sample [0]
                [1, 3, 0, 0, 0],  # active {1, 3}; 3 blocked    -> keep, sample [0] only
                [3, 1, 0, 0, 0],  # active {3, 1}; 3 blocked    -> keep, sample [1] only
                [3, 0, 0, 0, 0],  # active {3} only             -> drop (whole pool blocked)
                [1, 0, 3, 0, 0],  # active {1}; slot-2 inactive -> keep, sample [0]
            ],
            dtype=np.int32,
        )
    ]
    ds._first_null_index_by_ds = [np.array([1, 2, 2, 1, 1], dtype=np.int32)]
    return ds


def test_blocklist_drops_only_frames_whose_entire_pool_is_blocklisted():
    ds = _dataset_with_subtask_blocklist()
    keep = ds._filter_global_index(handle=None, spec=None, ds_idx=0)
    # Only frame 3 (its single active subtask is blocklisted) is dropped.
    np.testing.assert_array_equal(keep, [True, True, True, False, True])


def test_allowed_subtask_positions_excludes_blocklisted_slots():
    ds = _dataset_with_subtask_blocklist()
    assert ds._allowed_subtask_positions(0, 0) == [0]  # {1}
    assert ds._allowed_subtask_positions(0, 1) == [0]  # {1, 3} -> drop slot 1 (open drawer)
    assert ds._allowed_subtask_positions(0, 2) == [1]  # {3, 1} -> drop slot 0 (open drawer)
    assert ds._allowed_subtask_positions(0, 3) == []  # {3} only -> empty pool
    assert ds._allowed_subtask_positions(0, 4) == [0]  # {1}; blocklisted slot is inactive


def test_allowed_subtask_mask_without_blocklist_uses_active_slot_count():
    ds = _dataset_for_unit_tests()
    ds._subtask_annotation_by_ds = [np.zeros((2, 5), dtype=np.int32)]
    ds._first_null_index_by_ds = [np.array([0, 2], dtype=np.int32)]

    np.testing.assert_array_equal(
        ds._has_allowed_subtask_mask(0, np.array([0, 1], dtype=np.int64), frozenset()),
        [False, True],
    )


def test_blocklisted_only_successor_has_no_successor():
    ds = _dataset_with_subtask_blocklist()
    ds._action_chunk_size = 1
    ds._episode_boundaries = [np.array([[0, 5]], dtype=np.int64)]

    assert not ds.transition_has_successor(0, 2)
    assert ds.transition_has_successor(0, 3)
    np.testing.assert_array_equal(
        ds._transition_successor_mask(0, np.array([1, 2, 3], dtype=np.int64)),
        [True, False, True],
    )


def test_policy_prompt_at_uses_first_allowed_subtask():
    ds = _dataset_for_unit_tests()
    ds._skip_subtask_instructions = frozenset({"open drawer"})
    ds._keep_subtask_instructions = frozenset()
    ds._subtask_index_to_text_by_ds = [{0: "null", 1: "pick apple", 2: "place apple", 3: "open drawer"}]
    ds._subtask_annotation_by_ds = [
        np.array([[1, 2, 0, 0, 0], [3, 2, 0, 0, 0], [3, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.int32)
    ]
    ds._first_null_index_by_ds = [np.array([2, 2, 1, 0], dtype=np.int32)]

    assert [ds.policy_prompt_at(index) for index in range(4)] == ["pick apple", "place apple", "", ""]


def test_trajectory_mode_assembles_frame_without_an_active_subtask(monkeypatch):
    ds = _dataset_for_unit_tests(rl_mode=True)
    ds._subtask_index_to_text_by_ds = [{0: "null"}]
    ds._subtask_annotation_by_ds = [np.zeros((1, 5), dtype=np.int32)]
    ds._first_null_index_by_ds = [np.zeros(1, dtype=np.int32)]
    base_frame = {
        "observation": {"cam_0": np.zeros((2, 2, 3), dtype=np.uint8)},
        "reward": np.ones(5, dtype=np.float32),
        "termination": np.zeros(5, dtype=bool),
    }
    monkeypatch.setattr(
        robocoin_lerobot_dataset.lerobot_rl_dataset.BaseLeRobotRlDataset,
        "_assemble_frame",
        lambda *args, **kwargs: base_frame.copy(),
    )

    frame = ds._assemble_frame({}, ds_idx=0, local_idx=0, trajectory_mode=True)

    assert frame["prompt"] == ""
    assert frame["reward"] == np.float32(0.0)
    assert frame["mc_return"] == np.float32(0.0)
    assert frame["termination"] is True
    np.testing.assert_array_equal(frame["observation"]["cam_0"], base_frame["observation"]["cam_0"])


def test_training_mode_rejects_frame_without_an_active_subtask(monkeypatch):
    ds = _dataset_for_unit_tests(rl_mode=False)
    ds._subtask_index_to_text_by_ds = [{0: "null"}]
    ds._subtask_annotation_by_ds = [np.zeros((1, 5), dtype=np.int32)]
    ds._first_null_index_by_ds = [np.zeros(1, dtype=np.int32)]
    monkeypatch.setattr(
        robocoin_lerobot_dataset.lerobot_rl_dataset.BaseLeRobotRlDataset,
        "_assemble_frame",
        lambda *args, **kwargs: {},
    )

    with pytest.raises(AssertionError, match="has no allowed subtask"):
        ds._assemble_frame({}, ds_idx=0, local_idx=0, trajectory_mode=False)


def test_video_delay_holds_from_each_step_until_the_next(monkeypatch):
    monkeypatch.setattr(robocoin_lerobot_dataset, "VIDEO_DELAY_MS", {"Cobot_Magic_x": ((0, 300), (5, 30), (9, 150))})
    ds = _dataset_for_unit_tests()
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="robocoin/Cobot_Magic_x", repo_id="Cobot_Magic_x", weight=1.0)

    delay_seconds = ds._video_delay_seconds(spec)

    assert [delay_seconds(episode) for episode in (0, 4, 5, 8, 9, 400)] == [0.3, 0.3, 0.03, 0.03, 0.15, 0.15]


def test_video_delay_rejects_an_unmeasured_repo(monkeypatch):
    monkeypatch.setattr(robocoin_lerobot_dataset, "VIDEO_DELAY_MS", {})
    ds = _dataset_for_unit_tests()
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="robocoin/Cobot_Magic_x", repo_id="Cobot_Magic_x", weight=1.0)

    with pytest.raises(ValueError, match="no measured video delay"):
        ds._video_delay_seconds(spec)


# =============================================================================
# Discovery failures
# =============================================================================


def test_discovery_rejects_a_repo_whose_symlink_target_is_gone(tmp_path):
    (tmp_path / "Cobot_Magic_move_the_ball").symlink_to(tmp_path / "deleted_target", target_is_directory=True)

    with pytest.raises(FileNotFoundError, match="dangling symlink"):
        robocoin_lerobot_dataset.discover_robocoin_specs(str(tmp_path), split="all")


def test_discovery_rejects_a_repo_directory_without_metadata(tmp_path):
    (tmp_path / "Cobot_Magic_move_the_ball").mkdir()

    with pytest.raises(FileNotFoundError, match=r"meta/info\.json"):
        robocoin_lerobot_dataset.discover_robocoin_specs(str(tmp_path), split="all")


def test_discovery_ignores_a_broken_repo_that_the_name_filters_leave_out(tmp_path):
    (tmp_path / "Cobot_Magic_move_the_ball").symlink_to(tmp_path / "deleted_target", target_is_directory=True)

    specs = robocoin_lerobot_dataset.discover_robocoin_specs(
        str(tmp_path), split="all", exclude_names=("Cobot_Magic_move_the_ball",)
    )

    assert len(specs) == 0


def test_latent_prompts_follow_the_sampled_subtask_then_the_first_allowed_one():
    # Frames 0-1 run subtasks 7 and 8 together, frame 2 only 8, frame 3 only 9, frame 4 none.
    annotation = np.full((5, 5), -1, dtype=np.int32)
    annotation[0, :2] = annotation[1, :2] = (7, 8)
    annotation[2, 0] = 8
    annotation[3, 0] = 9
    loader = types.SimpleNamespace(
        _subtask_annotation_by_ds=[annotation],
        _first_null_index_by_ds=[np.asarray([2, 2, 1, 1, 0])],
        _subtask_index_to_text_by_ds=[{7: "open", 8: "pour", 9: "close"}],
        _excluded_subtask_indices=lambda ds_idx: set(),
    )
    loader._allowed_subtask_positions = types.MethodType(
        robocoin_lerobot_dataset.RoboCOINLeRobotDataset._allowed_subtask_positions, loader
    )
    frame = {robocoin_lerobot_dataset._SAMPLED_SUBTASK_INDEX_KEY: 8}

    prompts = robocoin_lerobot_dataset.RoboCOINLeRobotDataset._prompts_at_frames(loader, 0, np.arange(5), frame, {})

    assert prompts == ["pour", "pour", "pour", "close", ""]
    assert robocoin_lerobot_dataset._SAMPLED_SUBTASK_INDEX_KEY not in frame


# =============================================================================
# Placing the right arm base per episode
# =============================================================================


def _write_placement_table(path, rows_by_repo: dict[str, dict[int, str]], family: str = "Cobot_Magic") -> str:
    """Write a placement table with one row per `{repo: {episode_index: sdk_cohort}}` entry, all of `family`."""
    rows = [
        (repo, episode_index, family, sdk_cohort)
        for repo, cohorts_by_episode in rows_by_repo.items()
        for episode_index, sdk_cohort in cohorts_by_episode.items()
    ]
    pd.DataFrame(rows, columns=["repo", "episode_index", "family", "sdk_cohort"]).to_parquet(path)
    return str(path)


def test_the_cohort_a_placement_moves_the_right_base_4_cm_outward_along_y_only():
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path="unused")

    np.testing.assert_allclose(agilex_aloha_kinematics.MOUNT_LATERAL_SPACING_M, 0.6)
    assert placement.right_base_offset_y() == pytest.approx(-0.04)
    assert robocoin_lerobot_dataset.RightBasePlacement(
        table_path="unused", right_base_spacing_m=0.6
    ).right_base_offset_y() == pytest.approx(0.0)
    with pytest.raises(ValueError, match="right_base_spacing_m must be positive"):
        robocoin_lerobot_dataset.RightBasePlacement(table_path="unused", right_base_spacing_m=0.0)


def test_only_the_placements_cohort_is_moved_and_episodes_are_named_by_their_own_episode_index(tmp_path):
    # Native episode indices with gaps: rank 1 of repo `a` is episode 5, so episode 1 is not in the dataset.
    table_path = _write_placement_table(
        tmp_path / "placement.parquet",
        {
            "Cobot_Magic_a": {3: "A", 5: "B", 9: "A", 1: "A"},
            "Cobot_Magic_b": {0: "C", 1: "NA", 2: "A"},
        },
    )
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path=table_path)

    offsets = robocoin_lerobot_dataset.read_right_base_offsets(
        placement, {"Cobot_Magic_a": [3, 5, 9], "Cobot_Magic_b": [0, 1, 2]}
    )

    assert offsets == {
        "Cobot_Magic_a": {3: pytest.approx(-0.04), 9: pytest.approx(-0.04)},
        "Cobot_Magic_b": {2: pytest.approx(-0.04)},
    }


def test_the_placement_table_must_cover_every_episode_of_every_repo_it_places(tmp_path):
    table_path = _write_placement_table(
        tmp_path / "placement.parquet", {"Cobot_Magic_a": {0: "A", 1: "A", 2: "B"}, "Cobot_Magic_b": {0: "A"}}
    )
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path=table_path)

    with pytest.raises(ValueError, match="no rows for Cobot_Magic repo 'Cobot_Magic_missing'"):
        robocoin_lerobot_dataset.read_right_base_offsets(placement, {"Cobot_Magic_missing": [0]})
    with pytest.raises(ValueError, match=r"no rows for 2 episodes of Cobot_Magic repo .*from episode_index \[3, 4\]"):
        robocoin_lerobot_dataset.read_right_base_offsets(placement, {"Cobot_Magic_a": [0, 1, 2, 3, 4]})


def test_the_placement_table_rejects_a_repo_of_another_family_duplicates_and_missing_cohorts(tmp_path):
    placement = robocoin_lerobot_dataset.RightBasePlacement
    split = _write_placement_table(tmp_path / "split.parquet", {"Cobot_Magic_a": {0: "A"}}, family="Split_aloha")
    with pytest.raises(ValueError, match=r"lists repo 'Cobot_Magic_a' under \['Split_aloha'\], not 'Cobot_Magic'"):
        robocoin_lerobot_dataset.read_right_base_offsets(placement(table_path=split), {"Cobot_Magic_a": [0]})

    repeated = _write_placement_table(tmp_path / "repeated.parquet", {"Cobot_Magic_a": {0: "A"}})
    repeated_table = pd.read_parquet(repeated)
    pd.concat([repeated_table, repeated_table]).to_parquet(repeated)
    with pytest.raises(ValueError, match="several rows for one episode"):
        robocoin_lerobot_dataset.read_right_base_offsets(placement(table_path=repeated), {"Cobot_Magic_a": [0]})

    missing = _write_placement_table(tmp_path / "missing.parquet", {"Cobot_Magic_a": {0: "A"}})
    pd.read_parquet(missing).assign(sdk_cohort=None).to_parquet(missing)
    with pytest.raises(ValueError, match="missing family or sdk_cohort values"):
        robocoin_lerobot_dataset.read_right_base_offsets(placement(table_path=missing), {"Cobot_Magic_a": [0]})


def test_a_right_base_offset_translates_only_the_right_grasp_point_along_y():
    joints = _joints_within_limits(np.random.default_rng(5), 4)
    per_row_offsets = np.array([0.0, -0.04, -0.04, 0.0])

    unmoved = robocoin_lerobot_dataset.RoboCOINLeRobotDataset._grasp_point_poses_from_joints(
        joints, "Cobot_Magic", source="test"
    )
    scalar = robocoin_lerobot_dataset.RoboCOINLeRobotDataset._grasp_point_poses_from_joints(
        joints, "Cobot_Magic", source="test", right_base_offset_y=-0.04
    )
    per_row = robocoin_lerobot_dataset.RoboCOINLeRobotDataset._grasp_point_poses_from_joints(
        joints, "Cobot_Magic", source="test", right_base_offset_y=per_row_offsets
    )

    expected = unmoved.copy()
    expected[:, 9] += -0.04
    np.testing.assert_allclose(scalar, expected, atol=1e-6)
    expected_per_row = unmoved.copy()
    expected_per_row[:, 9] += per_row_offsets
    np.testing.assert_allclose(per_row, expected_per_row, atol=1e-6)
    unmoved_columns = [column for column in range(16) if column != 9]
    np.testing.assert_array_equal(scalar[:, unmoved_columns], unmoved[:, unmoved_columns])


def _placed_dataset(offsets: dict[int, float]) -> robocoin_lerobot_dataset.RoboCOINLeRobotDataset:
    ds = _eef_dataset("Cobot_Magic")
    ds._right_base_offset_y_by_spec_name = {ds._datasets[0].name: offsets}
    return ds


def _placed_columns(episode_index, num_rows: int) -> dict:
    joints = _joints_within_limits(np.random.default_rng(7), num_rows)
    return {
        "observation.state": joints[:, ::-1].copy(),
        "action": joints[:, ::-1].copy(),
        "gripper_open_scale_state": np.zeros((num_rows, 2), dtype=np.float32),
        "gripper_open_scale_action": np.zeros((num_rows, 2), dtype=np.float32),
        "episode_index": episode_index,
    }


@pytest.mark.parametrize(("episode_index", "moved"), [(4, True), (5, False)])
def test_a_read_of_one_episode_is_placed_by_that_episodes_index(episode_index, moved):
    ds = _placed_dataset({4: -0.04})
    placed_state, placed_action = ds._apply_per_frame_transform(_placed_columns(episode_index, 3), ds_idx=0)
    plain_state, plain_action = _eef_dataset("Cobot_Magic")._apply_per_frame_transform(
        _placed_columns(episode_index, 3), ds_idx=0
    )

    for placed, plain in ((placed_state, plain_state), (placed_action, plain_action)):
        np.testing.assert_allclose(placed[:, 9] - plain[:, 9], -0.04 if moved else 0.0, atol=1e-6)
        np.testing.assert_array_equal(np.delete(placed, 9, axis=1), np.delete(plain, 9, axis=1))


def test_a_whole_episode_read_is_placed_row_by_row_from_its_episode_column():
    ds = _placed_dataset({4: -0.04})
    columns = _placed_columns(np.array([4, 4, 5]), 3)

    placed_state, _ = ds._apply_per_frame_transform(columns, ds_idx=0)
    plain_state, _ = _eef_dataset("Cobot_Magic")._apply_per_frame_transform(columns, ds_idx=0)

    np.testing.assert_allclose(placed_state[:, 9] - plain_state[:, 9], [-0.04, -0.04, 0.0], atol=1e-6)


def test_a_read_that_does_not_name_its_episode_cannot_be_placed():
    ds = _placed_dataset({4: -0.04})
    columns = _placed_columns(4, 3)
    del columns["episode_index"]

    with pytest.raises(ValueError, match="a read without `episode_index` cannot be placed"):
        ds._apply_per_frame_transform(columns, ds_idx=0)


def test_a_repo_the_placement_does_not_cover_is_read_without_an_episode_column():
    ds = _eef_dataset("Split_aloha")
    columns = _placed_columns(4, 3)
    del columns["episode_index"]

    ds._apply_per_frame_transform(columns, ds_idx=0)


def _specs_with_native_episodes(tmp_path, episodes_by_repo: dict[str, list[int]]):
    specs = []
    for repo, episodes in episodes_by_repo.items():
        _write_repo_with_episodes(tmp_path / repo, episodes)
        specs.append(
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name=f"robocoin/{repo}", repo_id=repo, weight=1.0, root=str(tmp_path / repo)
            )
        )
    return specs


def _loader_reading_placements(specs) -> robocoin_lerobot_dataset.RoboCOINLeRobotDataset:
    ds = _dataset_for_unit_tests(use_eef=True)
    ds._robot_type_by_spec_name = {
        spec.name: robocoin_lerobot_dataset.robot_type_from_repo_id(spec.repo_id) for spec in specs
    }
    return ds


def test_the_loader_reads_the_placement_of_every_cobot_magic_repo_in_full_and_leaves_other_robots_out(tmp_path):
    specs = _specs_with_native_episodes(
        tmp_path, {"Cobot_Magic_a": [2, 4, 6], "Cobot_Magic_b": [0, 1], "Split_aloha_c": [0, 1]}
    )
    table_path = _write_placement_table(
        tmp_path / "placement.parquet", {"Cobot_Magic_a": {2: "A", 4: "B", 6: "A"}, "Cobot_Magic_b": {0: "NA", 1: "C"}}
    )
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path=table_path)

    offsets = _loader_reading_placements(specs)._read_right_base_offsets(placement, specs, use_eef=True)

    assert offsets == {
        "robocoin/Cobot_Magic_a": {2: pytest.approx(-0.04), 6: pytest.approx(-0.04)},
        "robocoin/Cobot_Magic_b": {},
    }


def test_the_loader_requires_the_table_to_cover_the_episodes_outside_its_split_too(tmp_path):
    specs = _specs_with_native_episodes(tmp_path, {"Cobot_Magic_a": [0, 1, 2]})
    specs = [dataclasses.replace(specs[0], keep_episode_indices=(0, 1))]
    table_path = _write_placement_table(tmp_path / "placement.parquet", {"Cobot_Magic_a": {0: "A", 1: "A"}})
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path=table_path)

    with pytest.raises(ValueError, match=r"no rows for 1 episodes of Cobot_Magic repo .*from episode_index \[2\]"):
        _loader_reading_placements(specs)._read_right_base_offsets(placement, specs, use_eef=True)


def test_a_placement_needs_forward_kinematics_and_a_repo_of_its_robot_type(tmp_path):
    specs = _specs_with_native_episodes(tmp_path, {"Split_aloha_c": [0]})
    table_path = _write_placement_table(tmp_path / "placement.parquet", {"Cobot_Magic_a": {0: "A"}})
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path=table_path)
    loader = _loader_reading_placements(specs)

    with pytest.raises(ValueError, match="only use_eef=True computes"):
        loader._read_right_base_offsets(placement, specs, use_eef=False)
    with pytest.raises(ValueError, match="finds no repo of that type to place"):
        loader._read_right_base_offsets(placement, specs, use_eef=True)


def test_transition_timing_robocoin_checks_subtasks_at_native_successor_row():
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=0.9)
    ds._action_fps = 30.0
    ds._dataset_fps = [60.0]
    ds._episode_boundaries = [np.array([[0, 16]])]
    steps = np.full((16, 5), 99, dtype=np.int32)
    steps[:8, 0] = np.arange(7, -1, -1)
    ds._steps_to_subtask_end_by_ds = [steps]
    ds._first_null_index_by_ds = [(np.arange(16) != 8).astype(np.int32)]
    ds._subtask_annotation_by_ds = [np.zeros((16, 5), dtype=np.int32)]
    ds._subtask_index_to_text_by_ds = [{0: "reach"}]
    assert not ds.transition_has_successor(0, 0)
    np.testing.assert_array_equal(ds._transition_successor_mask(0, np.array([0, 1])), [False, True])
    rewards, terminals, truncated = ds._compute_rl_fields({}, 0, 0)
    assert terminals[0]
    assert not truncated
    np.testing.assert_allclose(rewards[0], 0.9**7, rtol=1e-6)
