"""Tests for AgiBotWorldLeRobotDataset.

The tests are pure-numpy and don't require the actual AgiBot data on disk:
each test instantiates the loader via ``__new__`` and pokes the precomputed
arrays directly, mirroring the pattern in ``robocoin_lerobot_dataset_test.py``.
"""

import dataclasses
import functools
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.agibot_g2_kinematics as agibot_g2_kinematics
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.agibot_world_lerobot_dataset as agibot_lerobot
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

_DUMMY_SPEC = lerobot_rl_dataset.LeRobotDatasetSpec(name="t", repo_id="t", weight=1.0)


def test_g2_fk_matches_recorded_arm_end_pose_for_both_arms():
    joint_positions = np.array(
        [
            0.9268697500228882,
            -0.6526468992233276,
            -1.3477303981781006,
            -1.902339220046997,
            -0.7253243327140808,
            0.5009170174598694,
            -1.2290698289871216,
            -0.5435800552368164,
            -0.680497407913208,
            0.9448195099830627,
            -1.2481592893600464,
            1.0196404457092285,
            -0.16554540395736694,
            1.5010138750076294,
        ],
        dtype=np.float64,
    )
    recorded_positions = np.array(
        [
            [0.3695428669452667, -0.01789560168981552, 0.27038586139678955],
            [0.46513304114341736, -0.009474041871726513, -0.34797394275665283],
        ]
    )
    recorded_quaternions = np.array(
        [
            [-0.6017182469367981, 0.7832581400871277, 0.07442429661750793, 0.13748779892921448],
            [0.010563638992607594, -0.013667668215930462, -0.8613536953926086, 0.5077119469642639],
        ]
    )

    for arm_index, (arm, joint_slice) in enumerate(
        (("left", agibot_g2_kinematics.LEFT_ARM_JOINTS), ("right", agibot_g2_kinematics.RIGHT_ARM_JOINTS))
    ):
        position, quaternion = agibot_g2_kinematics.forward_kinematics(
            joint_positions[joint_slice], arm, gripper_center=False
        )
        np.testing.assert_allclose(position, recorded_positions[arm_index], atol=2e-6)
        np.testing.assert_allclose(
            Rotation.from_quat(quaternion).as_matrix(),
            Rotation.from_quat(recorded_quaternions[arm_index]).as_matrix(),
            atol=2e-6,
        )


def test_g2_mapping_renders_physical_approach_and_up_axes():
    projected_state = np.zeros(16, dtype=np.float64)
    projected_state[6:10] = [-0.6017182469367981, 0.7832581400871277, 0.07442429661750793, 0.13748779892921448]
    projected_state[10:14] = [0.0, 0.0, 0.0, 1.0]
    mapped = state_action_spaces.AGIBOT_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(projected_state)
    rendered = Rotation.from_quat(mapped[6:10]).as_matrix()

    np.testing.assert_allclose(rendered[:, 0], [0.125812, -0.951116, -0.282045], atol=2e-6)
    np.testing.assert_allclose(rendered[:, 2], [-0.238065, -0.304942, 0.922137], atol=2e-6)


# =============================================================================
# Projection — `_build_projection_arrays` + `_apply_projection`
# =============================================================================


def _canonical_state_field_descriptions() -> dict:
    """field_descriptions matching the canonical 193D AgiBot layout."""
    return {
        "state/end/arm_position": {"indices": list(range(58, 64))},
        "state/end/arm_orientation": {"indices": list(range(50, 58))},
        "state/left_effector/position": {"indices": [0]},
        "state/right_effector/position": {"indices": [1]},
    }


def _canonical_action_field_descriptions() -> dict:
    return {
        "action/end/position": {"indices": list(range(2, 8))},
        "action/end/orientation": {"indices": list(range(8, 16))},
        "action/left_effector/position": {"indices": [0]},
        "action/right_effector/position": {"indices": [1]},
        "action/robot/velocity": {"indices": list(range(38, 44))},
    }


# Real leaves declare state/waist/position at raw [85:90] and action/waist/position at raw [33:38]
# (G2 body_joint1..5); the waist block is appended after every other canonical block.
@pytest.mark.parametrize(
    ("field_descriptions", "canonical_fields", "raw_dim", "expected_raw_indices"),
    [
        (
            _canonical_state_field_descriptions(),
            agibot_lerobot.CANONICAL_STATE_FIELDS,
            193,
            [*range(58, 64), *range(50, 58), 0, 1],
        ),
        (
            _canonical_action_field_descriptions(),
            agibot_lerobot.CANONICAL_ACTION_FIELDS,
            44,
            [*range(2, 8), *range(8, 16), 0, 1, *range(38, 44)],
        ),
        (
            {**_canonical_state_field_descriptions(), "state/waist/position": {"indices": list(range(85, 90))}},
            agibot_lerobot.CANONICAL_STATE_FIELDS_WITH_WAIST,
            193,
            [*range(58, 64), *range(50, 58), 0, 1, *range(85, 90)],
        ),
        (
            {**_canonical_action_field_descriptions(), "action/waist/position": {"indices": list(range(33, 38))}},
            agibot_lerobot.CANONICAL_ACTION_FIELDS_WITH_WAIST,
            44,
            [*range(2, 8), *range(8, 16), 0, 1, *range(38, 44), *range(33, 38)],
        ),
    ],
)
def test_projection_gathers_blocks_in_canonical_order(
    field_descriptions, canonical_fields, raw_dim, expected_raw_indices
):
    gather_indices, valid_mask = agibot_lerobot._build_projection_arrays(
        field_descriptions, canonical_fields, leaf_label="t"
    )
    # Offset by one so a gathered raw index 0 is distinguishable from zero padding.
    raw = np.arange(raw_dim, dtype=np.float32) + 1.0

    projected = agibot_lerobot._apply_projection(raw, gather_indices, valid_mask)

    np.testing.assert_array_equal(projected, np.asarray(expected_raw_indices, dtype=np.float32) + 1.0)


def test_project_state_supports_leading_axes():
    s_idx, s_mask = agibot_lerobot._build_projection_arrays(
        _canonical_state_field_descriptions(), agibot_lerobot.CANONICAL_STATE_FIELDS, leaf_label="t"
    )
    raw = np.zeros((5, 7, 193), dtype=np.float32)
    raw[..., 58:64] = 1.0
    projected = agibot_lerobot._apply_projection(raw, s_idx, s_mask)
    assert projected.shape == (5, 7, agibot_lerobot.PROJECTED_STATE_DIM)
    np.testing.assert_array_equal(projected[..., 0:6], 1.0)


def test_projection_zero_pads_missing_fields():
    # A 40D action layout whose robot/velocity declares only the first 2 of 6 base-velocity dims.
    action_fd = {
        "action/end/position": {"indices": list(range(2, 8))},
        "action/end/orientation": {"indices": list(range(8, 16))},
        "action/left_effector/position": {"indices": [0]},
        "action/right_effector/position": {"indices": [1]},
        "action/robot/velocity": {"indices": [38, 39]},
    }
    a_idx, a_mask = agibot_lerobot._build_projection_arrays(
        action_fd, agibot_lerobot.CANONICAL_ACTION_FIELDS, leaf_label="t"
    )

    raw_action = np.arange(40, dtype=np.float32) + 1.0  # all non-zero so we can distinguish padding
    action = agibot_lerobot._apply_projection(raw_action, a_idx, a_mask)
    assert action.shape == (agibot_lerobot.PROJECTED_ACTION_DIM,)
    np.testing.assert_array_equal(action[16:18], np.asarray([39.0, 40.0]))
    # Remaining 4 base-velocity dims zero-padded.
    np.testing.assert_array_equal(action[18:22], np.zeros(4))


def test_build_projection_arrays_rejects_oversized_field():
    bad_fd = {
        "state/end/arm_position": {"indices": list(range(7))},  # 7 > 6
        "state/end/arm_orientation": {"indices": list(range(50, 58))},
        "state/left_effector/position": {"indices": [0]},
        "state/right_effector/position": {"indices": [1]},
    }
    with pytest.raises(ValueError, match="more than the canonical projection"):
        agibot_lerobot._build_projection_arrays(bad_fd, agibot_lerobot.CANONICAL_STATE_FIELDS, leaf_label="oversized")


# =============================================================================
# Prompt fill / segment success marking
# =============================================================================


def test_fill_prompt_range_writes_only_within_episode():
    prompts = [""] * 10
    segment = {"instruction": "pick", "start_frame_index": 1, "end_frame_index": 4}
    agibot_lerobot.AgiBotWorldLeRobotDataset._fill_prompt_range(
        segment, ep_start=2, ep_end=10, prompt_per_frame=prompts, overwrite=True
    )
    # Episode-local [1, 4) maps to global [3, 6).
    assert prompts[0:3] == ["", "", ""]
    assert prompts[3:6] == ["pick", "pick", "pick"]
    assert prompts[6:10] == ["", "", "", ""]


def test_fill_prompt_range_overwrite_semantics():
    prompts = ["existing"] * 6
    segment = {"instruction": "new", "start_frame_index": 0, "end_frame_index": 3}
    agibot_lerobot.AgiBotWorldLeRobotDataset._fill_prompt_range(
        segment, ep_start=0, ep_end=6, prompt_per_frame=prompts, overwrite=False
    )
    # overwrite=False leaves non-empty frames alone.
    assert prompts == ["existing"] * 6

    prompts = [""] * 6
    agibot_lerobot.AgiBotWorldLeRobotDataset._fill_prompt_range(
        segment, ep_start=0, ep_end=6, prompt_per_frame=prompts, overwrite=False
    )
    assert prompts == ["new", "new", "new", "", "", ""]


def test_fill_prompt_range_clamps_to_ep_end():
    prompts = [""] * 8
    segment = {"instruction": "long", "start_frame_index": 0, "end_frame_index": 100}
    agibot_lerobot.AgiBotWorldLeRobotDataset._fill_prompt_range(
        segment, ep_start=2, ep_end=6, prompt_per_frame=prompts, overwrite=True
    )
    # Should only write within [2, 6), not run off the end.
    assert prompts == ["", "", "long", "long", "long", "long", "", ""]


def test_fill_prompt_range_skips_empty_instruction():
    prompts = ["x"] * 4
    segment = {"instruction": "", "start_frame_index": 0, "end_frame_index": 4}
    agibot_lerobot.AgiBotWorldLeRobotDataset._fill_prompt_range(
        segment, ep_start=0, ep_end=4, prompt_per_frame=prompts, overwrite=True
    )
    assert prompts == ["x"] * 4


def test_mark_segment_success_at_in_episode_frame():
    reward = np.zeros(10, dtype=np.float32)
    done = np.zeros(10, dtype=bool)
    segment = {"success_frame_index": 3}
    agibot_lerobot.AgiBotWorldLeRobotDataset._mark_segment_success(
        segment, ep_start=2, ep_end=8, reward_per_frame=reward, done_per_frame=done
    )
    # success_frame_index=3 is episode-local → global index 5.
    expected_reward = np.zeros(10, dtype=np.float32)
    expected_reward[5] = 1.0
    np.testing.assert_array_equal(reward, expected_reward)
    expected_done = np.zeros(10, dtype=bool)
    expected_done[5] = True
    np.testing.assert_array_equal(done, expected_done)


def test_mark_segment_success_clamps_when_past_ep_end():
    reward = np.zeros(10, dtype=np.float32)
    done = np.zeros(10, dtype=bool)
    # Episode = [2, 8); success_frame_index=6 → global 8, must clamp to 7.
    segment = {"success_frame_index": 6}
    agibot_lerobot.AgiBotWorldLeRobotDataset._mark_segment_success(
        segment, ep_start=2, ep_end=8, reward_per_frame=reward, done_per_frame=done
    )
    assert reward[7] == 1.0
    assert done[7]
    assert reward[8] == 0.0
    assert not done[8]


# =============================================================================
# Loader-level helpers (require minimal stub instance)
# =============================================================================


def _dataset_for_unit_tests(
    *,
    action_chunk_size: int = 4,
    discount: float = 0.9,
    reward_scale: float = 1.0,
    reward_bias: float = 0.0,
    rl_mode: bool = True,
) -> agibot_lerobot.AgiBotWorldLeRobotDataset:
    """Construct an AgiBot loader without running __init__ (no real dataset needed)."""
    ds = agibot_lerobot.AgiBotWorldLeRobotDataset.__new__(agibot_lerobot.AgiBotWorldLeRobotDataset)
    ds._action_chunk_size = action_chunk_size
    ds._discount = discount
    ds._reward_scale = reward_scale
    ds._reward_bias = reward_bias
    ds._rl_mode = rl_mode
    ds._achieved_actions = False
    ds._image_obs_keys = agibot_lerobot.AGIBOT_CAMERA_KEYS
    ds._include_images = False
    ds._image_views = ()
    ds._target_image_size = None
    ds._reward_per_frame_by_ds = []
    ds._done_per_frame_by_ds = []
    ds._prompt_per_frame_by_ds = []
    ds._camera_motion_keep_by_ds = []
    ds._future_terminal_keep_by_ds = []
    ds._skip_subtask_instructions = frozenset()
    ds._keep_subtask_instructions = frozenset()
    ds._episode_boundaries = []
    return ds


def test_compute_rl_fields_window_with_single_done():
    # Episode of 8 frames, single termination at t=3, reward 1.0 there.
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=0.9)
    rewards = np.zeros(8, dtype=np.float32)
    dones = np.zeros(8, dtype=bool)
    rewards[3] = 1.0
    dones[3] = True
    ds._reward_per_frame_by_ds = [rewards]
    ds._done_per_frame_by_ds = [dones]
    ds._episode_boundaries = [np.array([[0, 8]], dtype=np.int64)]

    chunk_r, chunk_term, chunk_trunc = ds._compute_rl_fields({}, local_idx=0, ds_idx=0)
    # Window [0, 4): discount weight at t=3 is 0.9^3.
    np.testing.assert_allclose(chunk_r, 0.9**3, atol=1e-6)
    assert chunk_term
    assert not chunk_trunc


def test_compute_rl_fields_masks_post_termination():
    # Two completions in the same window — only the first should count.
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=1.0)
    rewards = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    dones = np.array([False, True, False, True], dtype=bool)
    ds._reward_per_frame_by_ds = [rewards]
    ds._done_per_frame_by_ds = [dones]
    ds._episode_boundaries = [np.array([[0, 4]], dtype=np.int64)]

    chunk_r, chunk_term, _ = ds._compute_rl_fields({}, local_idx=0, ds_idx=0)
    np.testing.assert_allclose(chunk_r, 1.0, atol=1e-6)
    assert chunk_term


@pytest.mark.parametrize("action_chunk_size", [3, 4])
def test_compute_rl_fields_window_reaching_episode_end_without_termination_is_truncation(action_chunk_size):
    # Chunk size 3 ends exactly at the episode end; chunk size 4 runs one frame past it.
    ds = _dataset_for_unit_tests(action_chunk_size=action_chunk_size, discount=1.0)
    ds._reward_per_frame_by_ds = [np.zeros(3, dtype=np.float32)]
    ds._done_per_frame_by_ds = [np.zeros(3, dtype=bool)]
    ds._episode_boundaries = [np.array([[0, 3]], dtype=np.int64)]

    chunk_r, chunk_term, chunk_trunc = ds._compute_rl_fields({}, local_idx=0, ds_idx=0)

    assert chunk_r == 0.0
    assert not chunk_term
    assert chunk_trunc


def test_compute_rl_fields_no_truncation_when_termination_inside():
    # Window extends past ep_end but a termination happens inside the window.
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=1.0)
    rewards = np.zeros(3, dtype=np.float32)
    dones = np.zeros(3, dtype=bool)
    rewards[2] = 1.0
    dones[2] = True
    ds._reward_per_frame_by_ds = [rewards]
    ds._done_per_frame_by_ds = [dones]
    ds._episode_boundaries = [np.array([[0, 3]], dtype=np.int64)]

    _, chunk_term, chunk_trunc = ds._compute_rl_fields({}, local_idx=0, ds_idx=0)
    assert chunk_term
    assert not chunk_trunc


def test_successor_requires_no_segment_success_inside_window():
    # Two default segments in one 12-frame episode; successes at frames 4 and 9.
    ds = _dataset_for_unit_tests(action_chunk_size=3)
    dones = np.zeros(12, dtype=bool)
    dones[[4, 9]] = True
    ds._done_per_frame_by_ds = [dones]
    ds._reward_per_frame_by_ds = [dones.astype(np.float32)]
    ds._episode_boundaries = [np.array([[0, 12]], dtype=np.int64)]

    starts = np.arange(12, dtype=np.int64)
    # Windows [2, 5), [3, 6), [4, 7) contain the success at 4; [7, 10) and [8, 11) contain 9;
    # starts 9-11 reach the episode end.
    expected = np.array(
        [True, True, False, False, False, True, True, False, False, False, False, False],
        dtype=bool,
    )
    np.testing.assert_array_equal(ds._transition_successor_mask(0, starts), expected)
    assert [ds.transition_has_successor(0, int(start)) for start in starts] == expected.tolist()
    for start in starts:
        _, chunk_termination, _ = ds._compute_rl_fields({}, local_idx=int(start), ds_idx=0)
        if start + 3 < 12:
            assert ds.transition_has_successor(0, int(start)) == (not chunk_termination)


def test_precompute_mc_returns_reverse_scan():
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=0.9)
    # Two episodes of length 3 and 2; reward=1 at the last frame of each.
    rewards = np.array([0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    dones = np.array([False, False, True, False, True], dtype=bool)
    ds._reward_per_frame_by_ds = [rewards]
    ds._done_per_frame_by_ds = [dones]
    ds._episode_boundaries = [np.array([[0, 3], [3, 5]], dtype=np.int64)]

    mc = ds._precompute_mc_returns(handle=None, spec=_DUMMY_SPEC, ds_idx=0)
    assert mc is not None
    # Episode 0: mc[2]=1, mc[1]=0.9, mc[0]=0.81.
    # Episode 1: mc[4]=1, mc[3]=0.9.
    np.testing.assert_allclose(mc, np.array([0.81, 0.9, 1.0, 0.9, 1.0], dtype=np.float32), atol=1e-6)


# =============================================================================
# `_is_val_only_repo`: held-out task membership via repo_id parsing
# =============================================================================


# repo_id format from discover_agibot_specs: agibot_{paradigm}_{env}_{task}_{session}. Robocoin-style
# repo_ids (no task_<id> segment) must not accidentally match.
@pytest.mark.parametrize(
    ("repo_id", "expected"),
    [
        ("agibot_RichInteraction_CommercialSpaces_task_4439_510023_510075", True),
        ("agibot_ImitationLearning_Home_task_3705_42_84", True),
        ("agibot_RichInteraction_CommercialSpaces_task_5000_0_50", False),
        ("agibot_ImitationLearning_Home_task_4713_509995_510027", False),
        ("robocoin/Split_aloha_basket_storage_banana", False),
        ("", False),
    ],
)
def test_is_val_only_repo_matches_held_out_task_segment(repo_id, expected):
    ds = _dataset_for_unit_tests()
    ds._val_only_task_ids = frozenset({"task_4439", "task_3705"})
    assert ds._is_val_only_repo(repo_id) == expected


# =============================================================================
# Camera-egomotion filter helpers
# =============================================================================


def test_base_velocity_linear_angular_dims_by_paradigm():
    # 6-DoF ImitationLearning twist: linear = vx,vy,vz; angular = wx,wy,wz.
    assert agibot_lerobot._base_velocity_linear_angular_dims(6) == ([0, 1, 2], [3, 4, 5])
    # 2-DoF RichInteraction: [vx, yaw].
    assert agibot_lerobot._base_velocity_linear_angular_dims(2) == ([0], [1])
    with pytest.raises(ValueError, match="Unexpected action/robot/velocity dim count"):
        agibot_lerobot._base_velocity_linear_angular_dims(4)


def test_any_true_within_window_looks_ahead_and_clamps():
    flags = np.array([False, False, True, False, False, False], dtype=bool)
    # lookahead=2 → start t is flagged if a True falls in [t, t+2]. The True at index 2 covers
    # starts 0, 1, 2; later starts see no future True.
    result = lerobot_rl_dataset.any_true_within_window(flags, lookback_frames=0, lookahead_frames=2)
    np.testing.assert_array_equal(result, [True, True, True, False, False, False])


def test_any_true_within_window_looks_back_over_history():
    flags = np.array([False, False, True, False, False, False], dtype=bool)
    # lookback=2 → start t is flagged if a True falls in [t-2, t+1]: starts 1..4 see index 2.
    result = lerobot_rl_dataset.any_true_within_window(flags, lookback_frames=2, lookahead_frames=1)
    np.testing.assert_array_equal(result, [False, True, True, True, True, False])


def test_window_range_max_minus_min_over_lookahead():
    values = np.array([0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    # lookahead=1 → range over [t, t+1]. Pairs: (0,0)=0, (0,1)=1, (1,1)=0, (1,0)=1, tail (0,)=0.
    result = lerobot_rl_dataset.window_range(values, lookback_frames=0, lookahead_frames=1)
    np.testing.assert_allclose(result, [0.0, 1.0, 0.0, 1.0, 0.0])


def test_window_range_tail_window_clamps_to_end():
    values = np.array([0.0, 0.0, 0.0, 5.0], dtype=np.float64)
    # A large window reaches the array end from every start, so each range spans to the final 5.0.
    result = lerobot_rl_dataset.window_range(values, lookback_frames=0, lookahead_frames=10)
    np.testing.assert_allclose(result, [5.0, 5.0, 5.0, 0.0])


def test_window_range_looks_back_over_history_and_clamps_to_start():
    values = np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # lookback=1 → range over [t-1, t]: only starts 0 and 1 see the 5.0.
    result = lerobot_rl_dataset.window_range(values, lookback_frames=1, lookahead_frames=0)
    np.testing.assert_allclose(result, [0.0, 5.0, 0.0, 0.0])


def _still_base_pose(num_frames: int) -> dict[str, np.ndarray]:
    return {
        "measured_base_position": np.zeros((num_frames, 3), dtype=np.float32),
        "measured_base_orientation": np.tile(np.float32([0.0, 0.0, 0.0, 1.0]), (num_frames, 1)),
    }


def _commanded_camera_motion_keep(base_velocity, waist, head, motion_filter, **window):
    """Apply the filter to commanded motion alone: measured joints and base pose held still."""
    return agibot_lerobot.camera_motion_episode_keep(
        base_velocity,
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
    measured = {
        "measured_waist_position": np.zeros((num_frames, 5), dtype=np.float32),
        "measured_head_position": np.zeros((num_frames, 3), dtype=np.float32),
        **_still_base_pose(num_frames),
        **measured,
    }
    return agibot_lerobot.camera_motion_episode_keep(
        np.zeros((num_frames, 2), dtype=np.float32),
        np.zeros((num_frames, 5), dtype=np.float32),
        np.zeros((num_frames, 3), dtype=np.float32),
        motion_filter,
        window_frames=window_frames,
        **measured,
    )


def _default_camera_motion_filter(**overrides):
    """World filter with fixed commanded thresholds; range bounds keep their defaults unless overridden."""
    return agibot_lerobot.CameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        base_angular_velocity_threshold=0.01,
        head_camera_yaw_range_threshold=0.01,
        window_seconds=3.0,
        **overrides,
    )


def _yaw_quaternions(yaw: np.ndarray) -> np.ndarray:
    """xyzw quaternions of rotations by `yaw` about the vertical axis."""
    zeros = np.zeros_like(yaw)
    return np.stack([zeros, zeros, np.sin(yaw / 2), np.cos(yaw / 2)], axis=1).astype(np.float32)


def test_camera_motion_measured_base_travel_drops_windows_with_zero_command():
    base_position = np.zeros((12, 3), dtype=np.float32)
    # The base moves 5 cm along y between frames 7 and 8 while the commanded velocity stays zero.
    base_position[8:, 1] = 0.05

    keep = _measured_camera_motion_keep(_default_camera_motion_filter(), measured_base_position=base_position)

    np.testing.assert_array_equal(keep, [True] * 6 + [False, False] + [True] * 4)
    ungated_filter = _default_camera_motion_filter(base_position_range_threshold=None)
    assert _measured_camera_motion_keep(ungated_filter, measured_base_position=base_position).all()


def test_camera_motion_measured_base_turn_drops_windows_with_zero_command():
    yaw = np.zeros(12)
    yaw[8:] = 0.05

    keep = _measured_camera_motion_keep(
        _default_camera_motion_filter(), measured_base_orientation=_yaw_quaternions(yaw)
    )

    np.testing.assert_array_equal(keep, [True] * 6 + [False, False] + [True] * 4)


def test_camera_motion_measured_joints_drop_windows_with_still_commands():
    measured_waist = np.zeros((12, 5), dtype=np.float32)
    measured_waist[8:, 1] = 0.03
    measured_head = np.zeros((12, 3), dtype=np.float32)
    measured_head[3:, 2] = 0.03

    waist_keep = _measured_camera_motion_keep(_default_camera_motion_filter(), measured_waist_position=measured_waist)
    head_keep = _measured_camera_motion_keep(_default_camera_motion_filter(), measured_head_position=measured_head)

    np.testing.assert_array_equal(np.flatnonzero(~waist_keep), [6, 7])
    np.testing.assert_array_equal(np.flatnonzero(~head_keep), [1, 2])


def test_camera_motion_base_pose_is_required_while_its_threshold_is_set():
    with pytest.raises(ValueError, match="no measured base position"):
        _measured_camera_motion_keep(_default_camera_motion_filter(), measured_base_position=None)
    with pytest.raises(ValueError, match="no measured base orientation"):
        _measured_camera_motion_keep(_default_camera_motion_filter(), measured_base_orientation=None)

    unbounded_filter = _default_camera_motion_filter(base_position_range_threshold=None, base_yaw_range_threshold=None)
    keep = _measured_camera_motion_keep(unbounded_filter, measured_base_position=None, measured_base_orientation=None)

    assert keep.all()


def test_base_yaw_is_continuous_across_the_branch_cut():
    yaw = np.linspace(np.pi - 0.02, np.pi + 0.02, 9)

    base_yaw = agibot_lerobot.base_yaw(_yaw_quaternions(yaw))

    np.testing.assert_allclose(base_yaw - base_yaw[0], yaw - yaw[0], atol=1e-4)


def test_camera_motion_history_frames_drop_starts_after_base_motion():
    motion_filter = agibot_lerobot.CameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        base_angular_velocity_threshold=0.01,
        head_camera_yaw_range_threshold=0.05,
        window_seconds=1.0,
        history_seconds=0.5,
        drop_episode_on_any_head_rotation=False,
    )
    base_velocity = np.zeros((12, 6), dtype=np.float32)
    base_velocity[4, 0] = 0.1
    waist = np.zeros((12, 5), dtype=np.float32)
    head = np.zeros((12, 3), dtype=np.float32)

    without_history = _commanded_camera_motion_keep(base_velocity, waist, head, motion_filter, window_frames=2)
    with_history = _commanded_camera_motion_keep(
        base_velocity, waist, head, motion_filter, window_frames=2, history_frames=3
    )

    np.testing.assert_array_equal(np.flatnonzero(~without_history), [2, 3, 4])
    np.testing.assert_array_equal(np.flatnonzero(~with_history), [2, 3, 4, 5, 6, 7])


def test_camera_motion_whole_episode_filter_drops_any_base_motion():
    motion_filter = agibot_lerobot.CameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        base_angular_velocity_threshold=0.01,
        head_camera_yaw_range_threshold=0.05,
        window_seconds=3.0,
        drop_episode_on_any_base_motion=True,
    )
    base_velocity = np.zeros((12, 6), dtype=np.float32)
    base_velocity[10, 0] = 0.1
    waist = np.zeros((12, 5), dtype=np.float32)
    head = np.zeros((12, 3), dtype=np.float32)
    commanded_keep = _commanded_camera_motion_keep(base_velocity, waist, head, motion_filter, window_frames=2)

    base_position = np.zeros((12, 3), dtype=np.float32)
    base_position[11, 0] = 0.05
    measured_keep = _measured_camera_motion_keep(
        _default_camera_motion_filter(drop_episode_on_any_base_motion=True), measured_base_position=base_position
    )

    assert not commanded_keep.any()
    assert not measured_keep.any()


def test_camera_motion_head_rotation_drops_violating_windows_or_the_whole_episode():
    motion_filter = agibot_lerobot.CameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        base_angular_velocity_threshold=0.01,
        head_camera_yaw_range_threshold=0.05,
        window_seconds=3.0,
    )
    base_velocity = np.zeros((12, 2), dtype=np.float32)
    waist = np.zeros((12, 5), dtype=np.float32)
    head = np.zeros((12, 3), dtype=np.float32)
    waist[-1, agibot_lerobot._HEAD_CAMERA_YAW_WAIST_JOINT] = 0.1

    default_keep = _commanded_camera_motion_keep(base_velocity, waist, head, motion_filter, window_frames=2)
    whole_episode_filter = dataclasses.replace(motion_filter, drop_episode_on_any_head_rotation=True)
    whole_episode_keep = _commanded_camera_motion_keep(
        base_velocity, waist, head, whole_episode_filter, window_frames=2
    )

    np.testing.assert_array_equal(np.flatnonzero(~default_keep), [9, 10])
    assert not whole_episode_keep.any()


def test_camera_motion_waist_threshold_gates_non_yaw_joints():
    base_velocity = np.zeros((12, 2), dtype=np.float32)
    waist = np.zeros((12, 5), dtype=np.float32)
    head = np.zeros((12, 3), dtype=np.float32)
    # A non-yaw torso joint swivels at frame 8; the yaw joint the head-camera check covers is still.
    waist[8:, 0] = 0.3
    yaw_only_filter = agibot_lerobot.CameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        base_angular_velocity_threshold=0.01,
        head_camera_yaw_range_threshold=0.05,
        window_seconds=3.0,
        waist_position_range_threshold=None,
    )

    assert _commanded_camera_motion_keep(base_velocity, waist, head, yaw_only_filter, window_frames=2).all()

    whole_waist_filter = dataclasses.replace(yaw_only_filter, waist_position_range_threshold=0.05)
    keep = _commanded_camera_motion_keep(base_velocity, waist, head, whole_waist_filter, window_frames=2)

    # Frames 6 and 7 see the move inside their 2-frame lookahead; 8 onward sit past it, in the
    # already-swivelled pose, so their windows are static again.
    np.testing.assert_array_equal(keep, [True] * 6 + [False, False] + [True] * 4)


def test_camera_motion_head_threshold_gates_head_joints():
    base_velocity = np.zeros((12, 2), dtype=np.float32)
    waist = np.zeros((12, 5), dtype=np.float32)
    head = np.zeros((12, 3), dtype=np.float32)
    # The head tilts at frame 8 while the torso and base are still.
    head[8:, 1] = 0.1
    motion_filter = agibot_lerobot.CameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        base_angular_velocity_threshold=0.01,
        head_camera_yaw_range_threshold=0.05,
        window_seconds=3.0,
    )

    keep = _commanded_camera_motion_keep(base_velocity, waist, head, motion_filter, window_frames=2)

    np.testing.assert_array_equal(keep, [True] * 6 + [False, False] + [True] * 4)
    ungated_filter = dataclasses.replace(motion_filter, head_position_range_threshold=None)
    assert _commanded_camera_motion_keep(base_velocity, waist, head, ungated_filter, window_frames=2).all()


def test_camera_motion_filter_reads_gcs_parquet():
    dataset = _dataset_for_unit_tests()
    dataset._camera_motion_filter = agibot_lerobot.CameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        base_angular_velocity_threshold=0.01,
        head_camera_yaw_range_threshold=0.05,
        window_seconds=1.0,
    )
    dataset._preselected_start_frames_by_dataset = None
    dataset._episode_boundaries = [np.array([[0, 4]], dtype=np.int64)]
    episode_action = np.zeros((4, 10), dtype=np.float32)
    episode_action[1, 0] = 0.1
    episode_state = np.zeros((4, 15), dtype=np.float32)
    episode_state[:, 11:15] = [0.0, 0.0, 0.0, 1.0]  # identity xyzw base orientation
    # The measured base moves 0.5 m along x at frame 3, after the command has returned to zero.
    episode_state[3, 8] = 0.5

    class _HfDataset:
        files = ("gs://bucket/episode.parquet",)

        @staticmethod
        def read_episode_columns(episode_index, columns):
            assert episode_index == 0
            assert columns == ["action", "observation.state"]
            return {"action": episode_action, "observation.state": episode_state}

    handle = type("Handle", (), {"hf_dataset": _HfDataset()})()
    action_field_descriptions = {
        "action/robot/velocity": {"indices": [0, 1]},
        "action/waist/position": {"indices": [2, 3, 4, 5, 6]},
        "action/head/position": {"indices": [7, 8, 9]},
    }
    state_field_descriptions = {
        "state/waist/position": {"indices": [0, 1, 2, 3, 4]},
        "state/head/position": {"indices": [5, 6, 7]},
        "state/robot/position": {"indices": [8, 9, 10]},
        "state/robot/orientation": {"indices": [11, 12, 13, 14]},
    }

    build_keep_mask = functools.partial(
        dataset._build_camera_motion_keep_mask,
        handle,
        _DUMMY_SPEC,
        {"fps": 1.0},
        action_field_descriptions,
        state_field_descriptions,
        num_frames=4,
    )

    keep = build_keep_mask()

    assert keep is not None
    np.testing.assert_array_equal(keep, [False, False, False, True])

    # A leaf that declares the base pose with no dimensions cannot be checked, so it is dropped whole.
    state_field_descriptions["state/robot/position"] = {"indices": []}
    state_field_descriptions["state/robot/orientation"] = {"indices": []}
    keep = build_keep_mask()

    assert not keep.any()

    # With the base pose bounds disabled, the same leaf is filtered on every other check.
    dataset._camera_motion_filter = dataclasses.replace(
        dataset._camera_motion_filter, base_position_range_threshold=None, base_yaw_range_threshold=None
    )
    keep = build_keep_mask()

    np.testing.assert_array_equal(keep, [False, False, True, True])


def test_future_terminal_keep_mask_uses_final_terminal_per_episode():
    done = np.array([False, True, False, True, False, False, False, False], dtype=bool)
    episode_boundaries = np.array([[0, 5], [5, 8]], dtype=np.int64)

    np.testing.assert_array_equal(
        agibot_lerobot.future_terminal_keep_mask(done, episode_boundaries),
        [True, True, True, True, False, False, False, False],
    )


def test_trajectory_filter_matches_the_start_frame_keep_mask():
    dataset = _dataset_for_unit_tests()
    dataset._prompt_per_frame_by_ds = [["pick up cup", "", "skip", "moving", "after final terminal"]]
    dataset._camera_motion_keep_by_ds = [np.array([True, True, True, False, True])]
    dataset._future_terminal_keep_by_ds = [np.array([True, True, True, True, False])]
    dataset._skip_subtask_instructions = frozenset({"", "skip"})
    dataset._keep_subtask_instructions = frozenset()
    expected = [True, False, False, False, False]

    assert [dataset._should_include_in_trajectory(0, index) for index in range(5)] == expected
    np.testing.assert_array_equal(dataset._filter_global_index(handle=None, spec=None, ds_idx=0), expected)

    dataset._camera_motion_keep_by_ds = [None]
    dataset._future_terminal_keep_by_ds = [None]
    dataset._skip_subtask_instructions = frozenset()

    assert all(dataset._should_include_in_trajectory(0, index) for index in range(5))
    assert dataset._filter_global_index(handle=None, spec=None, ds_idx=0) is None


def test_zero_to_one_gripper_leaves_convert_to_the_main_encoding():
    leaf = next(iter(agibot_lerobot.ZERO_TO_ONE_GRIPPER_LEAVES))
    grippers = np.array([[0.0, 1.0], [0.5, 0.25]], dtype=np.float32)

    converted = agibot_lerobot._main_gripper_encoding(grippers, leaf)

    np.testing.assert_allclose(converted, [[0.0, -0.91], [-0.455, -0.2275]], atol=1e-6)


def test_main_gripper_encoding_rejects_unlisted_zero_to_one_leaves():
    main = np.array([[-0.91, 0.0]], dtype=np.float32)
    np.testing.assert_array_equal(agibot_lerobot._main_gripper_encoding(main, "agibot/a/b/task_1/0_1"), main)
    with pytest.raises(ValueError, match="outside the"):
        agibot_lerobot._main_gripper_encoding(np.array([[0.0, 1.0]], dtype=np.float32), "agibot/a/b/task_1/0_1")


def test_unequal_state_and_action_windows_still_project_with_state_history(monkeypatch):
    dataset = _dataset_for_unit_tests(action_chunk_size=3, rl_mode=True)
    dataset._video_conditioning_action_horizon = None
    dataset._state_history_lag_seconds = (0.1, 0.2)
    dataset._dataset_fps = [10.0]
    # Two history rows lead the two-row RL state window while the action window is six rows long; the
    # projection acts row by row, so each window keeps its own length.
    monkeypatch.setattr(
        dataset, "_project_state_and_action", lambda raw_state, raw_action, ds_idx: (raw_state, raw_action)
    )
    raw_state = np.arange(8, dtype=np.float32).reshape(4, 2)
    raw_action = -np.arange(12, dtype=np.float32).reshape(6, 2)

    transition = dataset._extract_state_and_actions({"observation.state": raw_state, "action": raw_action}, 0)

    np.testing.assert_array_equal(transition.state_history, [[2.0, 3.0], [0.0, 1.0]])
    np.testing.assert_array_equal(transition.current_state, [4.0, 5.0])
    np.testing.assert_array_equal(transition.next_state, [6.0, 7.0])
    np.testing.assert_array_equal(transition.current_actions, raw_action[:3])
    np.testing.assert_array_equal(transition.next_actions, raw_action[3:])
    assert dataset._state_window_offsets(10.0) == [-2 / 10.0, -1 / 10.0, 0.0, 3 / 10.0]


# =============================================================================
# Discovery of the release's PhysicalReasoning and ReinforcementLearning parts
# =============================================================================


def _write_leaves(root, leaves):
    for leaf in leaves:
        meta = root / leaf / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(json.dumps({"total_episodes": 1}))


_NEW_PART_LEAVES = (
    "PhysicalReasoning/opensourcev4-20261001/task_100347/02",
    "ReinforcementLearning/Home/task_12192/ExpertDemonstration__16831204_16831410",
    "ReinforcementLearning/Industry/task_6671/Untyped__1265487_2874125",
    "ReinforcementLearning/Home/task_12192/HG-DAgger__20857245_20857259",
    "ReinforcementLearning/Home/task_12228/Rollout__20838754_20838881",
)


def test_reinforcement_learning_keeps_only_documented_teleoperation_by_default(tmp_path):
    _write_leaves(tmp_path, _NEW_PART_LEAVES)
    specs = agibot_lerobot.discover_agibot_specs(str(tmp_path), paradigms=agibot_lerobot.AGIBOT_NEW_PARADIGMS)
    assert sorted(spec.name.removeprefix("agibot/") for spec in specs) == sorted(_NEW_PART_LEAVES[:2])


def test_reinforcement_learning_trajectory_types_can_be_chosen(tmp_path):
    _write_leaves(tmp_path, _NEW_PART_LEAVES)
    specs = agibot_lerobot.discover_agibot_specs(
        str(tmp_path), paradigms=("ReinforcementLearning",), rl_trajectory_types=("HG-DAgger", "Rollout")
    )
    assert sorted(spec.name.removeprefix("agibot/") for spec in specs) == sorted(_NEW_PART_LEAVES[3:])
    with pytest.raises(ValueError, match="unknown ReinforcementLearning trajectory types"):
        agibot_lerobot.discover_agibot_specs(
            str(tmp_path), paradigms=("ReinforcementLearning",), rl_trajectory_types=("Demo",)
        )


def test_reinforcement_learning_leaf_names_must_carry_a_known_trajectory_type(tmp_path):
    _write_leaves(tmp_path, ("ReinforcementLearning/Home/task_12192/16831204_16831410",))
    with pytest.raises(ValueError, match="is not `<trajectory type>__<range>`"):
        agibot_lerobot.discover_agibot_specs(str(tmp_path), paradigms=("ReinforcementLearning",))


@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_transition_timing_unlabelled_episode_tail_cannot_take_next_episodes_success(fps):
    # With drop_frames_without_future_terminal_label=False and masked truncations,
    # start 2 is eligible. Only the first row of the following episode has a success.
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=0.9, reward_bias=-0.25)
    ds._action_fps = 30.0
    ds._dataset_fps = [fps]
    ds._episode_boundaries = [np.array([[0, 3], [3, 7]])]
    ds._done_per_frame_by_ds = [np.arange(7) == 3]
    ds._reward_per_frame_by_ds = [ds._done_per_frame_by_ds[0].astype(np.float32)]
    ds._future_terminal_keep_by_ds = [None]
    ds._camera_motion_keep_by_ds = [None]
    assert ds._filter_global_index(None, None, 0) is None
    assert ds._compute_rl_fields({}, local_idx=2, ds_idx=0) == (-0.25, False, True)
    assert ds._compute_rl_fields({}, local_idx=3, ds_idx=0) == (0.75, True, False)


@pytest.mark.parametrize(("fps", "rows"), [(15.0, 2), (30.0, 4), (60.0, 8)])
def test_transition_timing_segment_success_disables_scalar_and_batch_bootstrap(fps, rows):
    ds = _dataset_for_unit_tests(action_chunk_size=4, discount=0.9)
    ds._action_fps = 30.0
    ds._dataset_fps = [fps]
    ds._episode_boundaries = [np.array([[0, 16]])]
    ds._done_per_frame_by_ds = [np.arange(16) == rows]
    ds._reward_per_frame_by_ds = [ds._done_per_frame_by_ds[0].astype(np.float32)]
    assert ds.transition_has_successor(0, 0)
    assert not ds.transition_has_successor(0, 1)
    np.testing.assert_array_equal(ds._transition_successor_mask(0, np.array([0, 1])), [True, False])
    assert ds._compute_rl_fields({}, 0, 0) == (0.0, False, False)
    reward, term, trunc = ds._compute_rl_fields({}, 1, 0)
    np.testing.assert_allclose(reward, 0.9 ** (rows - 1), rtol=1e-6)
    assert term
    assert not trunc
