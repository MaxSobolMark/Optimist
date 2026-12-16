import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_data.fineart_lerobot_dataset as fineart
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


def test_arm_bases_face_each_other_across_the_table_with_the_left_arm_at_plus_y():
    left, right = fineart.ARM_BASES["left"], fineart.ARM_BASES["right"]
    np.testing.assert_allclose(left[:3, 3], (-0.019, 0.41, 0.0), atol=1e-9)
    np.testing.assert_allclose(right[:3, 3], (-0.019, -0.41, 0.0), atol=1e-9)
    # Each base's +x (where the arm reaches at joint 0 = 0) points at the other arm.
    np.testing.assert_allclose(left[:3, 0], (0.0, -1.0, 0.0), atol=1e-9)
    np.testing.assert_allclose(right[:3, 0], (0.0, 1.0, 0.0), atol=1e-9)


def _right_base_in_left_base(arm_bases) -> np.ndarray:
    return np.linalg.inv(arm_bases["left"]) @ arm_bases["right"]


def test_menagerie_bases_are_the_scenes_082_m_apart_facing_each_other():
    right_in_left = _right_base_in_left_base(fineart.ARM_BASES)

    np.testing.assert_allclose(right_in_left[:3, 3], (0.82, 0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(right_in_left[:3, :3], Rotation.from_euler("z", np.pi).as_matrix(), atol=1e-12)


def test_audited_bases_put_the_right_arm_at_the_audited_offset_from_the_left_facing_it():
    left, right = fineart.AUDITED_ARM_BASES["left"], fineart.AUDITED_ARM_BASES["right"]
    right_in_left = _right_base_in_left_base(fineart.AUDITED_ARM_BASES)

    assert fineart.AUDITED_RIGHT_BASE_IN_LEFT_BASE_M == (0.915, 0.0, 0.0)
    np.testing.assert_allclose(right_in_left[:3, 3], fineart.AUDITED_RIGHT_BASE_IN_LEFT_BASE_M, atol=1e-12)
    np.testing.assert_allclose(right_in_left[:3, :3], Rotation.from_euler("z", np.pi).as_matrix(), atol=1e-12)
    assert np.linalg.norm(right[:3, 3] - left[:3, 3]) == pytest.approx(0.915, abs=1e-4)
    np.testing.assert_allclose(left, fineart.ARM_BASES["left"], atol=1e-12)


def test_arm_bases_are_selected_by_placement_and_unknown_placements_are_rejected():
    assert fineart.arm_bases("estimated") is fineart.ARM_BASES
    assert fineart.arm_bases("audited") is fineart.AUDITED_ARM_BASES
    with pytest.raises(ValueError, match="unknown arm placement"):
        fineart.arm_bases("measured")


def _state(left_joints, left_finger, right_joints, right_finger) -> np.ndarray:
    return np.array([*left_joints, left_finger, *right_joints, right_finger], dtype=np.float64)


def test_projection_puts_both_grippers_between_the_arms_and_scales_the_fingers():
    reach = (0.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    unified = fineart.project_to_unified_16d(_state(reach, 0.04, reach, 0.0)[None])[0]
    left_position, left_quaternion, left_open = unified[:3], unified[3:7], unified[7]
    right_position, right_quaternion, right_open = unified[8:11], unified[11:15], unified[15]
    assert 0.0 < left_position[1] < 0.41
    assert -0.41 < right_position[1] < 0.0
    np.testing.assert_allclose(left_position[[0, 2]], right_position[[0, 2]], atol=1e-6)
    np.testing.assert_allclose(left_position[1], -right_position[1], atol=1e-6)
    # The approach axis (first column of the gripper axes) points toward the other arm.
    assert Rotation.from_quat(left_quaternion).as_matrix()[1, 0] < -0.5
    assert Rotation.from_quat(right_quaternion).as_matrix()[1, 0] > 0.5
    assert left_open == pytest.approx(1.0)
    assert right_open == pytest.approx(0.0)


def test_audited_placement_moves_only_the_right_arm_by_the_change_of_its_base():
    reach = (0.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    state = _state(reach, 0.04, reach, 0.0)[None]

    estimated = fineart.project_to_unified_16d(state)[0]
    audited = fineart.project_to_unified_16d(state, "audited")[0]

    base_shift = fineart.AUDITED_ARM_BASES["right"][:3, 3] - fineart.ARM_BASES["right"][:3, 3]
    np.testing.assert_allclose(base_shift, (0.0, -0.095, 0.0), atol=1e-12)
    np.testing.assert_allclose(audited[:8], estimated[:8], atol=1e-6)
    np.testing.assert_allclose(audited[8:11] - estimated[8:11], base_shift, atol=1e-6)
    np.testing.assert_allclose(audited[11:], estimated[11:], atol=1e-6)


def test_finger_openings_past_the_open_value_clip_to_one():
    unified = fineart.project_to_unified_16d(_state((0,) * 6, 0.045, (0,) * 6, -0.001)[None])[0]
    assert unified[7] == pytest.approx(1.0)
    assert unified[15] == pytest.approx(0.0)


def test_projection_keeps_leading_dimensions():
    states = np.zeros((2, 3, 14))
    assert fineart.project_to_unified_16d(states).shape == (2, 3, 16)


def test_joint_glitch_is_a_jump_past_the_limit_in_any_arm_joint():
    state = np.zeros((10, 14))
    state[:, 2] = np.linspace(0.0, 2.0, 10)
    assert not fineart.has_joint_glitch(state)
    state[5, 9] = 0.5
    assert fineart.has_joint_glitch(state)
    fingers_only = np.zeros((10, 14))
    fingers_only[5, [6, 13]] = 0.04
    assert not fineart.has_joint_glitch(fingers_only)


def _write_dataset(root, episodes):
    meta = root / fineart.DATASET_NAME / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"total_episodes": episodes}))
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": index, "length": 10}) + "\n" for index in range(episodes))
    )


def test_discovery_returns_the_dataset_and_its_split(tmp_path):
    _write_dataset(tmp_path, 20)
    (spec,) = fineart.discover_fineart_specs(str(tmp_path))
    assert spec.repo_id == fineart.DATASET_NAME
    assert spec.keep_episode_indices is None
    (train,) = fineart.discover_fineart_specs(str(tmp_path), split="train")
    (val,) = fineart.discover_fineart_specs(str(tmp_path), split="val")
    assert set(train.keep_episode_indices) | set(val.keep_episode_indices) == set(range(20))
    assert not set(train.keep_episode_indices) & set(val.keep_episode_indices)


def test_discovery_raises_without_the_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="no FineART dataset"):
        fineart.discover_fineart_specs(str(tmp_path))


def _spec(repo_id: str = fineart.DATASET_NAME) -> lerobot_rl_dataset.LeRobotDatasetSpec:
    return lerobot_rl_dataset.LeRobotDatasetSpec(name=repo_id, repo_id=repo_id, weight=1.0, root="/unused")


def test_loader_refuses_other_datasets():
    with pytest.raises(ValueError, match="is not the FineART dataset"):
        fineart.FineArtLeRobotDataset([_spec("RealSource_toys")], action_chunk_size=10)


def test_loader_rejects_an_unknown_arm_placement():
    with pytest.raises(ValueError, match="unknown arm placement"):
        fineart.FineArtLeRobotDataset([_spec()], action_chunk_size=10, arm_placement="measured")


def test_starts_whose_images_reach_the_blank_first_frames_are_dropped():
    # One blank frame and images reaching 10 frames back: starts 0..10 would read frame 0.
    keep = fineart.clear_image_start_mask(50, first_clear_frame=1, image_lookback_frames=10)
    assert not keep[:11].any()
    assert keep[11:].all()
    assert fineart.clear_image_start_mask(50, first_clear_frame=0, image_lookback_frames=10).all()
    assert fineart.clear_image_start_mask(5, first_clear_frame=2, image_lookback_frames=10).sum() == 0


def test_only_first_copies_with_agreeing_titles_are_kept():
    assert not fineart.is_dropped_duplicate({"duplicate_of": None, "duplicate_titles_disagree": False}, 3)
    assert fineart.is_dropped_duplicate({"duplicate_of": 1, "duplicate_titles_disagree": False}, 3)
    assert fineart.is_dropped_duplicate({"duplicate_of": 3, "duplicate_titles_disagree": True}, 3)


# =============================================================================
# State history
# =============================================================================


def _history_dataset(
    *, rl_mode: bool, lags: tuple[float, ...] = (0.1, 0.2), fps: float = 30.0
) -> fineart.FineArtLeRobotDataset:
    dataset = object.__new__(fineart.FineArtLeRobotDataset)
    dataset._arm_placement = "estimated"
    dataset._action_chunk_size = 2
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._dataset_fps = [fps]
    dataset._state_history_lag_seconds = lags
    return dataset


def _joint_episode(num_rows: int) -> np.ndarray:
    """Distinct readings per row: six joints then the finger opening, left arm first."""
    native = np.random.default_rng(0).uniform(-0.4, 0.4, size=(num_rows, 14))
    native[:, [fineart.LEFT_FINGER, fineart.RIGHT_FINGER]] = np.linspace(0.0, 0.04, num_rows)[:, None]
    return native


@pytest.mark.parametrize("current_frame", [6, 2], ids=["inside_the_episode", "before_the_episode_start"])
@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_state_history_rows_are_the_projected_states_at_each_lag(rl_mode, current_frame):
    dataset = _history_dataset(rl_mode=rl_mode)
    native = _joint_episode(12)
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

    projected = fineart.project_to_unified_16d(native)
    np.testing.assert_allclose(
        transition.state_history, projected[[most_recent_lag_frame, oldest_lag_frame]], atol=1e-6
    )
    np.testing.assert_allclose(transition.current_state, projected[current_frame], atol=1e-6)
    np.testing.assert_allclose(transition.current_actions, projected[current_frame : current_frame + 2], atol=1e-6)
    if rl_mode:
        np.testing.assert_allclose(transition.next_state, projected[current_frame + 2], atol=1e-6)


def test_state_history_lags_reach_the_base_loader(monkeypatch):
    received: dict[str, object] = {}

    def record_base_arguments(self, **kwargs):
        del self
        received.update(kwargs)

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)

    fineart.FineArtLeRobotDataset([_spec()], action_chunk_size=10)
    assert received["state_history_lag_seconds"] == ()
    fineart.FineArtLeRobotDataset([_spec()], action_chunk_size=10, state_history_lag_seconds=(0.1, 0.2))
    assert received["state_history_lag_seconds"] == (0.1, 0.2)
    assert received["state_history_lag_rounding"] == "exact"
    fineart.FineArtLeRobotDataset([_spec()], action_chunk_size=10, state_history_lag_rounding="nearest_frame")
    assert received["state_history_lag_rounding"] == "nearest_frame"


def test_state_history_lags_off_a_datasets_frame_grid_raise_naming_the_dataset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 25, "features": {}, "codebase_version": "v2.1"}))
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="fineart/FineART", repo_id=fineart.DATASET_NAME, weight=1.0, root=str(tmp_path)
    )

    with pytest.raises(ValueError, match=r"unavailable for FineART: .*not whole frames at 25\.0 fps"):
        fineart.FineArtLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1,))
