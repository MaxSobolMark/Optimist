import json
import pathlib
import re
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from optimist.video_prediction.joint import model_testing
from optimist_data.data_configs import hifi_umi as hifi_umi_config
import optimist_data.hifi_umi_lerobot_dataset as hifi_umi
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


def _native_row(right_hand_in_world, left_hand_in_world, right_position, left_position, right_angle, left_angle):
    """One `observation.state` row: per hand position, the first two rows of its rotation matrix and its angle."""
    row = np.zeros(20)
    for offset, rotation, position, angle in (
        (hifi_umi.HAND_OFFSETS["right"], right_hand_in_world, right_position, right_angle),
        (hifi_umi.HAND_OFFSETS["left"], left_hand_in_world, left_position, left_angle),
    ):
        row[offset : offset + 3] = position
        row[offset + 3 : offset + 9] = np.asarray(rotation)[:2].reshape(6)
        row[offset + 9] = angle
    return row


def test_projection_turns_the_release_frame_into_the_shared_frame():
    # A hand whose fingers point forward (-y in the release's frame) with the back of the hand up (-z), so its left
    # (+y in the hand frame) is the operator's left (-x in the release's frame).
    hand_in_world = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]).T
    row = _native_row(hand_in_world, hand_in_world, [0.2, -0.3, 0.4], [-0.2, -0.3, 0.4], 0.0, hifi_umi.OPEN_ANGLE_RAD)

    unified = hifi_umi.project_to_unified_16d(row[None])[0]

    left, right = unified[:8], unified[8:]
    # Left hand first; positions in (forward, left, up).
    np.testing.assert_allclose(left[:3], [0.3, 0.2, -0.4], atol=1e-6)
    np.testing.assert_allclose(right[:3], [0.3, -0.2, -0.4], atol=1e-6)
    axes = Rotation.from_quat(left[3:7]).as_matrix()
    np.testing.assert_allclose(axes[:, 0], [1.0, 0.0, 0.0], atol=1e-6)  # approach: forward
    np.testing.assert_allclose(axes[:, 1], [0.0, 1.0, 0.0], atol=1e-6)  # jaw: opens sideways, along the hand's left
    np.testing.assert_allclose(axes[:, 2], [0.0, 0.0, 1.0], atol=1e-6)  # up: out of the back of the hand
    assert left[7] == 1.0
    assert right[7] == 0.0


def test_open_fraction_is_clipped_to_the_open_angle():
    hand = np.eye(3)
    rows = np.stack([_native_row(hand, hand, np.zeros(3), np.zeros(3), angle, angle) for angle in (-0.01, 0.28, 0.9)])
    np.testing.assert_allclose(hifi_umi.project_to_unified_16d(rows)[:, 7], [0.0, 0.5, 1.0], atol=1e-6)


def test_window_starts_avoid_invalid_rows():
    valid = np.ones(10, dtype=bool)
    valid[5] = False
    keep = hifi_umi.valid_window_start_mask(valid, oldest_offset=-1, newest_offset=2)
    # Start s reads rows s-1 .. s+2 (clamped), so starts 3..6 touch row 5.
    np.testing.assert_array_equal(keep, [True, True, True, False, False, False, False, True, True, True])


def test_discovery_finds_every_part(tmp_path):
    for chunk in ("chunk-0001", "chunk-0000"):
        meta = tmp_path / chunk / "part-0000" / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(json.dumps({"total_episodes": 3}))
    specs = hifi_umi.discover_hifi_umi_specs(str(tmp_path))
    assert [spec.repo_id for spec in specs] == [
        f"{hifi_umi.DATASET_NAME}/chunk-0000/part-0000",
        f"{hifi_umi.DATASET_NAME}/chunk-0001/part-0000",
    ]


def test_a_jump_of_both_hands_marks_the_rows_around_it():
    state = np.zeros((6, 20))
    right, left = hifi_umi.HAND_OFFSETS["right"], hifi_umi.HAND_OFFSETS["left"]
    state[3:, right] += 0.08  # both hands move 8 cm between rows 2 and 3: a head-tracking jump
    state[3:, left] += 0.08
    state[5:, right + 1] += 0.2  # one hand alone moving fast is motion, not a jump
    np.testing.assert_array_equal(hifi_umi.head_tracking_jump_rows(state), [False, False, True, True, False, False])


def _hands_along_x(left_x: np.ndarray, right_x: np.ndarray) -> np.ndarray:
    """Native rows of two hands with identity rotations at the given world x (the operator's right), y = z = 0."""
    hand = np.eye(3)
    return np.stack(
        [
            _native_row(hand, hand, [right, 0.0, 0.0], [left, 0.0, 0.0], 0.0, 0.0)
            for left, right in zip(left_x, right_x, strict=True)
        ]
    )


def test_a_step_of_the_tips_separation_marks_the_rows_around_it():
    left_x = np.full(10, -0.2)
    right_x = np.full(10, 0.2)
    right_x[4:] += 0.08  # the right hand alone steps 8 cm between rows 3 and 4
    left_x[7:] -= 0.06  # the left hand alone steps 6 cm between rows 6 and 7
    left_x[9:] -= 0.04  # a 4 cm step is motion
    state = _hands_along_x(left_x, right_x)

    np.testing.assert_array_equal(
        hifi_umi.relative_jump_rows(state),
        [False, False, False, True, True, False, True, True, False, False],
    )


def test_both_hands_jumping_together_leave_the_separation_unchanged():
    state = _hands_along_x(np.r_[np.full(3, -0.2), np.full(3, -0.12)], np.r_[np.full(3, 0.2), np.full(3, 0.28)])

    assert hifi_umi.head_tracking_jump_rows(state).any()
    assert not hifi_umi.relative_jump_rows(state).any()


def test_hands_filed_swapped_follows_the_share_of_valid_rows_with_the_left_hand_on_the_left():
    num_rows = 20
    all_valid = np.ones(num_rows, dtype=bool)
    normal = _hands_along_x(np.full(num_rows, -0.2), np.full(num_rows, 0.2))
    swapped = _hands_along_x(np.full(num_rows, 0.2), np.full(num_rows, -0.2))
    assert not hifi_umi.hands_filed_swapped(normal, all_valid)
    assert hifi_umi.hands_filed_swapped(swapped, all_valid)

    # The left-filed hand on the left in 1 of 20 rows is a swap; in 5 of 20 rows it is a hand crossing the body.
    for num_rows_on_the_left, is_swapped in ((1, True), (5, False)):
        left_x = np.r_[np.full(num_rows_on_the_left, -0.2), np.full(num_rows - num_rows_on_the_left, 0.2)]
        crossing = _hands_along_x(left_x, np.zeros(num_rows))
        assert hifi_umi.hands_filed_swapped(crossing, all_valid) == is_swapped

    # Only valid rows count: the invalid first half looks normal, the valid second half is swapped.
    mostly_invalid = np.concatenate([normal[: num_rows // 2], swapped[num_rows // 2 :]])
    assert hifi_umi.hands_filed_swapped(mostly_invalid, np.arange(num_rows) >= num_rows // 2)

    assert hifi_umi.hands_filed_swapped(normal, np.zeros(num_rows, dtype=bool))


# =============================================================================
# State history
# =============================================================================

_HIFI_FPS = 25.0


def _history_dataset(*, rl_mode: bool, lags: tuple[float, ...] = (0.2, 0.4)) -> hifi_umi.HifiUmiLeRobotDataset:
    dataset = object.__new__(hifi_umi.HifiUmiLeRobotDataset)
    dataset._action_chunk_size = 2
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._image_views = ()
    dataset._dataset_fps = [_HIFI_FPS]
    dataset._state_history_lag_seconds = lags
    return dataset


def _hand_episode(num_rows: int) -> np.ndarray:
    """Rows with both hands turning and moving by a different amount each row."""
    return np.stack(
        [
            _native_row(
                Rotation.from_euler("z", 0.1 * row).as_matrix(),
                Rotation.from_euler("x", -0.05 * row).as_matrix(),
                [0.1 * row, 0.0, 0.0],
                [0.0, 0.2, 0.01 * row],
                0.03 * row,
                0.02 * row,
            )
            for row in range(num_rows)
        ]
    )


@pytest.mark.parametrize("current_frame", [12, 3], ids=["inside_the_episode", "before_the_episode_start"])
@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_state_history_rows_are_the_projected_states_at_each_lag(rl_mode, current_frame):
    dataset = _history_dataset(rl_mode=rl_mode)
    native = _hand_episode(18)
    # At 25 fps the lags of 0.2 s and 0.4 s are the frames 5 and 10 before the start frame (a frame before the episode
    # repeats its first one); the window also holds the start frame and, in RL mode, the frame one action chunk later.
    most_recent_lag_frame, oldest_lag_frame = max(0, current_frame - 5), max(0, current_frame - 10)
    window_frames = [oldest_lag_frame, most_recent_lag_frame, current_frame]
    if rl_mode:
        window_frames.append(current_frame + 2)
    num_action_rows = 4 if rl_mode else 2

    transition = dataset._extract_state_and_actions(
        {"observation.state": native[window_frames], "action": native[current_frame : current_frame + num_action_rows]},
        0,
    )

    projected = hifi_umi.project_to_unified_16d(native)
    np.testing.assert_allclose(
        transition.state_history, projected[[most_recent_lag_frame, oldest_lag_frame]], atol=1e-6
    )
    np.testing.assert_allclose(transition.current_state, projected[current_frame], atol=1e-6)
    np.testing.assert_allclose(transition.current_actions, projected[current_frame : current_frame + 2], atol=1e-6)
    if rl_mode:
        np.testing.assert_allclose(transition.next_state, projected[current_frame + 2], atol=1e-6)


def test_start_filters_read_the_state_history_window():
    dataset = _history_dataset(rl_mode=False, lags=(0.2, 1.0))
    handle = types.SimpleNamespace(delta_timestamps=dataset._state_action_delta_timestamps(_HIFI_FPS))

    oldest_offset, newest_offset = dataset._read_window(handle, 0)

    assert (oldest_offset, newest_offset) == (-25, 1)
    # A start whose history reaches the invalid row 30 is dropped, and one whose history reaches before the episode is
    # kept: it repeats the first row, which is valid.
    valid = np.ones(60, dtype=bool)
    valid[30] = False
    keep = hifi_umi.valid_window_start_mask(valid, oldest_offset, newest_offset)
    np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(29, 56))
    assert keep[:5].all()


@pytest.mark.parametrize("non_finite_row", [0, 2], ids=["oldest_history_row", "current_row"])
def test_a_non_finite_state_raises_naming_the_part_and_the_episode(non_finite_row):
    dataset = _history_dataset(rl_mode=False)
    repo_id = f"{hifi_umi.DATASET_NAME}/chunk-0003/part-0000"
    dataset._datasets = [
        lerobot_rl_dataset.LeRobotDatasetSpec(name="hifi_umi/chunk-0003/part-0000", repo_id=repo_id, weight=1.0)
    ]
    native = _hand_episode(18)
    window = native[[2, 7, 12]].copy()  # the oldest and the most recent lag, then the start frame
    window[non_finite_row, hifi_umi.HAND_OFFSETS["left"]] = np.nan
    frame = {"observation.state": window, "action": native[12:14], "episode_index": 42}

    with pytest.raises(ValueError, match=re.escape(f"{repo_id} episode 42: rows [{non_finite_row}] of the projected")):
        dataset._extract_state_and_actions(frame, 0)


# =============================================================================
# Gripper axes
# =============================================================================

_LEFT_QUATERNION_START = 3
_RIGHT_QUATERNION_START = 11
_HALF_REVOLUTION_ABOUT_APPROACH = np.diag([1.0, -1.0, -1.0])


def _gripper_axes(unified: np.ndarray, quaternion_start: int) -> np.ndarray:
    """The gripper axes (columns approach, jaw, up) of each row of `unified`, as matrices of shape (rows, 3, 3)."""
    return Rotation.from_quat(np.atleast_2d(unified)[:, quaternion_start : quaternion_start + 4]).as_matrix()


def _assert_turned_half_a_revolution_about_the_approach_axis(vendor: np.ndarray, turned: np.ndarray) -> None:
    """`turned` holds `vendor`'s rows with each gripper's axes turned about its approach axis and nothing else."""
    vendor, turned = np.atleast_2d(vendor), np.atleast_2d(turned)
    for quaternion_start in (_LEFT_QUATERNION_START, _RIGHT_QUATERNION_START):
        vendor_axes = _gripper_axes(vendor, quaternion_start)
        turned_axes = _gripper_axes(turned, quaternion_start)
        np.testing.assert_allclose(turned_axes, vendor_axes @ _HALF_REVOLUTION_ABOUT_APPROACH, atol=1e-6)
        np.testing.assert_allclose(turned_axes[..., 0], vendor_axes[..., 0], atol=1e-6)
        np.testing.assert_allclose(turned_axes[..., 1:], -vendor_axes[..., 1:], atol=1e-6)
    for hand_start in (0, 8):
        np.testing.assert_array_equal(turned[:, hand_start : hand_start + 3], vendor[:, hand_start : hand_start + 3])
        np.testing.assert_array_equal(turned[:, hand_start + 7], vendor[:, hand_start + 7])


def test_the_vendor_gripper_axes_are_the_default_and_keep_the_hand_frame():
    native = _hand_episode(6)

    projected = hifi_umi.project_to_unified_16d(native)

    np.testing.assert_array_equal(hifi_umi.project_to_unified_16d(native, "vendor"), projected)
    for hand_offset, quaternion_start in (
        (hifi_umi.HAND_OFFSETS["left"], _LEFT_QUATERNION_START),
        (hifi_umi.HAND_OFFSETS["right"], _RIGHT_QUATERNION_START),
    ):
        first_row = native[:, hand_offset + 3 : hand_offset + 6]
        second_row = native[:, hand_offset + 6 : hand_offset + 9]
        hand_in_world = np.stack([first_row, second_row, np.cross(first_row, second_row)], axis=1)
        np.testing.assert_allclose(
            _gripper_axes(projected, quaternion_start), hifi_umi.WORLD_TO_SHARED @ hand_in_world, atol=1e-6
        )


def test_the_wrist_camera_gripper_axes_turn_the_vendor_axes_half_a_revolution_about_the_approach_axis():
    native = _hand_episode(6)

    vendor = hifi_umi.project_to_unified_16d(native)
    turned = hifi_umi.project_to_unified_16d(native, "toward_wrist_camera")

    assert not np.allclose(turned[:, 3:7], vendor[:, 3:7])
    _assert_turned_half_a_revolution_about_the_approach_axis(vendor, turned)


@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_the_wrist_camera_gripper_axes_turn_the_current_state_the_history_and_the_actions(rl_mode):
    vendor_dataset = _history_dataset(rl_mode=rl_mode)
    turned_dataset = _history_dataset(rl_mode=rl_mode)
    turned_dataset._gripper_axes = "toward_wrist_camera"
    native = _hand_episode(18)
    current_frame = 12
    window_frames = [2, 7, current_frame, current_frame + 2] if rl_mode else [2, 7, current_frame]
    frame = {
        "observation.state": native[window_frames],
        "action": native[current_frame : current_frame + (4 if rl_mode else 2)],
    }

    vendor = vendor_dataset._extract_state_and_actions(frame, 0)
    turned = turned_dataset._extract_state_and_actions(frame, 0)

    assert vendor.state_history is not None
    assert turned.state_history is not None
    assert turned.state_history.shape == (2, 16)
    for field in ("current_state", "state_history", "current_actions"):
        _assert_turned_half_a_revolution_about_the_approach_axis(getattr(vendor, field), getattr(turned, field))
    if rl_mode:
        _assert_turned_half_a_revolution_about_the_approach_axis(vendor.next_state, turned.next_state)


def test_an_unknown_gripper_axes_convention_raises():
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="hifi_umi/chunk-0000/part-0000", repo_id=f"{hifi_umi.DATASET_NAME}/chunk-0000/part-0000", weight=1.0
    )

    with pytest.raises(ValueError, match=r"gripper_axes must be one of .*got 'sideways'"):
        hifi_umi.project_to_unified_16d(_hand_episode(2), "sideways")
    with pytest.raises(ValueError, match=r"gripper_axes must be one of .*got 'sideways'"):
        hifi_umi.HifiUmiLeRobotDataset([spec], action_chunk_size=10, gripper_axes="sideways")


def test_the_gripper_axes_reach_the_loader_through_the_factory(monkeypatch):
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="hifi_umi/chunk-0000/part-0000",
        repo_id=f"{hifi_umi.DATASET_NAME}/chunk-0000/part-0000",
        weight=1.0,
        root="/data/hifi_umi/chunk-0000/part-0000",
    )

    def data_config_gripper_axes(**factory_fields) -> str:
        factory = hifi_umi_config.HifiUmiLeRobotDataConfig(datasets=(spec,), **factory_fields)
        data_config = factory.create(pathlib.Path("/unused"), model_testing.joint_model_config(), load_norm_stats=False)
        return data_config.hifi_umi_gripper_axes

    assert data_config_gripper_axes() == "vendor"
    assert data_config_gripper_axes(gripper_axes="toward_wrist_camera") == "toward_wrist_camera"

    def skip_base_construction(self, **kwargs):
        del self, kwargs

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", skip_base_construction)
    assert hifi_umi.HifiUmiLeRobotDataset([spec], action_chunk_size=10)._gripper_axes == "vendor"
    turned = hifi_umi.HifiUmiLeRobotDataset([spec], action_chunk_size=10, gripper_axes="toward_wrist_camera")
    assert turned._gripper_axes == "toward_wrist_camera"


# =============================================================================
# Start filter
# =============================================================================


class _EpisodesParquet:
    """A stand-in for the lazy parquet dataset of consecutive episodes, each its native states and valid-frame flags."""

    def __init__(self, episodes: list[tuple[np.ndarray, np.ndarray]]):
        self._episodes = episodes

    def __len__(self) -> int:
        return sum(len(state) for state, _ in self._episodes)

    def read_episode_columns_uncached(self, episode_position: int, columns: list[str]) -> dict[str, np.ndarray]:
        state, valid_frame = self._episodes[episode_position]
        available = {
            "valid.frame": valid_frame,
            "observation.state_valid": np.ones((len(state), 20), dtype=bool),
            "observation.state": state,
            "task_index": np.zeros(len(state), dtype=int),
        }
        return {column: available[column] for column in columns}


def _start_filter(episodes: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """The keep mask of `_filter_global_index` over `episodes`, with a state history of two frames (0.08 s)."""
    dataset = _history_dataset(rl_mode=False, lags=(0.08,))
    dataset._skip_subtask_instructions = ()
    dataset._keep_subtask_instructions = ()
    boundaries = np.cumsum([0, *(len(state) for state, _ in episodes)])
    dataset._episode_boundaries = [np.stack([boundaries[:-1], boundaries[1:]], axis=1)]
    handle = types.SimpleNamespace(
        delta_timestamps=dataset._state_action_delta_timestamps(_HIFI_FPS), hf_dataset=_EpisodesParquet(episodes)
    )
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="hifi_umi/chunk-0000/part-0000",
        repo_id=f"{hifi_umi.DATASET_NAME}/chunk-0000/part-0000",
        weight=1.0,
        root="unused",
    )
    # A start reads the two rows before it, itself and the row after it.
    assert dataset._read_window(handle, 0) == (-2, 1)
    return dataset._filter_global_index(handle, spec, 0)


def test_starts_whose_window_touches_a_relative_pose_jump_are_dropped():
    num_rows = 30
    left_x = np.full(num_rows, -0.2)
    right_x = np.full(num_rows, 0.2)
    right_x[15:] += 0.08  # the right hand alone steps 8 cm between rows 14 and 15, both of which become invalid

    keep = _start_filter([(_hands_along_x(left_x, right_x), np.ones(num_rows, dtype=bool))])

    # Start 13 reaches row 14 with its next row, start 17 reaches row 15 with its oldest history row.
    expected = np.ones(num_rows, dtype=bool)
    expected[13:18] = False
    np.testing.assert_array_equal(keep, expected)


def test_episodes_filed_on_the_wrong_hands_contribute_no_starts():
    num_rows = 20
    all_valid = np.ones(num_rows, dtype=bool)
    normal = _hands_along_x(np.full(num_rows, -0.2), np.full(num_rows, 0.2))
    swapped = _hands_along_x(np.full(num_rows, 0.2), np.full(num_rows, -0.2))

    keep = _start_filter([(normal, all_valid), (swapped, all_valid), (normal, all_valid)])

    np.testing.assert_array_equal(keep, np.repeat([True, False, True], num_rows))


def test_an_episode_whose_left_hand_is_on_the_left_only_part_of_the_time_is_kept():
    num_rows = 30
    # The left-filed hand walks across the body at 2 cm a row: on the left in the first 10 rows (a third), no jump.
    left_x = -0.19 + 0.02 * np.arange(num_rows)

    keep = _start_filter([(_hands_along_x(left_x, np.zeros(num_rows)), np.ones(num_rows, dtype=bool))])

    assert keep.all()


def test_an_episode_without_a_valid_row_contributes_no_starts():
    num_rows = 20
    state = _hands_along_x(np.full(num_rows, -0.2), np.full(num_rows, 0.2))
    no_valid_row = np.zeros(num_rows, dtype=bool)

    assert hifi_umi.hands_filed_swapped(state, no_valid_row)
    assert not _start_filter([(state, no_valid_row)]).any()


def test_state_history_lags_reach_the_base_loader(monkeypatch):
    received: dict[str, object] = {}

    def record_base_arguments(self, **kwargs):
        del self
        received.update(kwargs)

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="hifi_umi/chunk-0000/part-0000", repo_id=f"{hifi_umi.DATASET_NAME}/chunk-0000/part-0000", weight=1.0
    )

    hifi_umi.HifiUmiLeRobotDataset([spec], action_chunk_size=10)
    assert received["state_history_lag_seconds"] == ()
    hifi_umi.HifiUmiLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.2, 0.4))
    assert received["state_history_lag_seconds"] == (0.2, 0.4)
    assert received["state_history_lag_rounding"] == "exact"
    hifi_umi.HifiUmiLeRobotDataset([spec], action_chunk_size=10, state_history_lag_rounding="nearest_frame")
    assert received["state_history_lag_rounding"] == "nearest_frame"


def test_state_history_lags_off_a_datasets_frame_grid_raise_naming_the_dataset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 25, "features": {}, "codebase_version": "v3.0"}))
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="hifi_umi/chunk-0000/part-0000",
        repo_id=f"{hifi_umi.DATASET_NAME}/chunk-0000/part-0000",
        weight=1.0,
        root=str(tmp_path),
    )

    # 0.1 s is two and a half frames at 25 fps, while 0.2 s is five.
    with pytest.raises(
        ValueError, match=r"unavailable for HiFi-UMI-2K/chunk-0000/part-0000: .*not whole frames at 25\.0 fps"
    ):
        hifi_umi.HifiUmiLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1,))
