import json
import types

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from optimist_data.data_configs.realsource import RealSourceLeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.realsource_lerobot_dataset as realsource


def test_arm_mounts_sit_left_and_right_of_the_platform_and_face_outward():
    left, right = realsource.ARM_BASES["left"], realsource.ARM_BASES["right"]
    np.testing.assert_allclose(left[:3, 3], (0.1103, 0.06217, -0.0060296), atol=1e-6)
    np.testing.assert_allclose(right[:3, 3], (0.1103, -0.06217, -0.0060296), atol=1e-6)
    # Each arm's first joint axis (its base z) tilts 45 degrees outward from horizontal-sideways, mirrored left/right.
    left_axis, right_axis = left[:3, 2], right[:3, 2]
    assert left_axis[1] > 0.5 > -0.5 > right_axis[1]
    np.testing.assert_allclose(left_axis * (1, -1, 1), right_axis, atol=1e-4)


def test_lift_mask_drops_every_start_whose_window_sees_the_lift_move():
    lift = np.zeros(100)
    lift[50:] = 10.0
    keep = realsource.lift_still_start_mask(lift, window=(-5, 10))
    # A start at frame f reads [f - 5, f + 10]; the step between frames 49 and 50 is in every window from 40 to 54.
    assert keep[:40].all()
    assert not keep[40:55].any()
    assert keep[55:].all()


def test_lift_mask_ignores_sub_threshold_noise():
    lift = 30.0 + 0.1 * np.sin(np.arange(200))
    assert realsource.lift_still_start_mask(lift, window=(-46, 91)).all()


def test_head_camera_mask_drops_windows_where_the_image_moves_or_is_unmeasured():
    path = np.zeros((200, 8))
    path[100:, 5] = 40.0
    path[150, :] = np.nan
    keep = realsource.head_camera_still_start_mask(path, window=(-5, 10))
    # A start at frame f reads [f - 5, f + 10]: the jump between frames 99 and 100 is in every window from 90 to 104.
    assert keep[:90].all()
    assert not keep[90:105].any()
    assert keep[105:140].all()
    assert not keep[140:156].any()
    assert keep[156:].all()


def test_head_camera_mask_keeps_tracking_noise():
    path = np.random.default_rng(0).normal(scale=1.0, size=(300, 8))
    assert realsource.head_camera_still_start_mask(path, window=(-46, 91)).all()


def _write_dataset(root, name, episodes):
    (root / name / "meta").mkdir(parents=True)
    (root / name / "meta" / "info.json").write_text(json.dumps({"total_episodes": episodes}))
    (root / name / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": index, "length": 10}) + "\n" for index in range(episodes))
    )


def test_discovery_reads_every_converted_dataset_and_skips_conversion_files(tmp_path):
    _write_dataset(tmp_path, "RealSource_Cups", 4)
    _write_dataset(tmp_path, "RealSource_Toys", 2)
    (tmp_path / "_conversion").mkdir()
    specs = realsource.discover_realsource_specs(str(tmp_path))
    assert [spec.repo_id for spec in specs] == ["RealSource_Cups", "RealSource_Toys"]
    assert sum(spec.weight for spec in specs) == pytest.approx(1.0)


def test_discovery_fails_on_a_dataset_without_metadata(tmp_path):
    (tmp_path / "RealSource_Broken").mkdir()
    with pytest.raises(FileNotFoundError, match=r"info\.json"):
        realsource.discover_realsource_specs(str(tmp_path))


_EXCLUDED_UNIT = "419222302011/408222302023/408222301532"
_OTHER_UNIT = "245022300889/245022301980/245022300408"


def _write_dataset_with_episode_indices(root, name, episode_indices):
    (root / name / "meta").mkdir(parents=True)
    (root / name / "meta" / "info.json").write_text(json.dumps({"total_episodes": len(episode_indices)}))
    (root / name / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": index, "length": 10}) + "\n" for index in episode_indices)
    )


def _write_rig_table(path, units_by_dataset):
    """A rig table with one row per episode, `units_by_dataset` mapping each dataset to its episodes' units in order."""
    rows = [
        {"dataset": dataset, "episode_index": episode_index, "unit": unit}
        for dataset, units in units_by_dataset.items()
        for episode_index, unit in units
    ]
    pd.DataFrame(rows).to_parquet(path)
    return str(path)


def test_the_rig_table_excludes_the_episodes_of_a_unit_named_by_any_of_its_camera_serials(tmp_path):
    table = _write_rig_table(
        tmp_path / "rig.parquet",
        {
            "RealSource_Cups": [(0, _OTHER_UNIT), (1, _EXCLUDED_UNIT), (2, _EXCLUDED_UNIT)],
            "RealSource_Toys": [(0, _OTHER_UNIT)],
        },
    )

    scans = realsource.read_camera_unit_scans(table, ("419222302011",))

    assert scans["RealSource_Cups"].excluded_episodes == {1, 2}
    assert scans["RealSource_Cups"].scanned_episodes == {0, 1, 2}
    assert scans["RealSource_Toys"].excluded_episodes == frozenset()


def test_a_camera_serial_matches_a_whole_serial_and_not_a_prefix_of_one(tmp_path):
    table = _write_rig_table(tmp_path / "rig.parquet", {"RealSource_Cups": [(0, _EXCLUDED_UNIT)]})

    with pytest.raises(ValueError, match="holds the camera serials"):
        realsource.read_camera_unit_scans(table, ("4192223020",))


def test_a_serial_that_no_unit_holds_raises_instead_of_excluding_nothing(tmp_path):
    table = _write_rig_table(tmp_path / "rig.parquet", {"RealSource_Cups": [(0, _OTHER_UNIT)]})

    with pytest.raises(ValueError, match="holds the camera serials"):
        realsource.read_camera_unit_scans(table, ("419222302011",))


def test_discovery_leaves_out_the_excluded_units_episodes_by_their_rank_among_a_gappy_datasets_indices(tmp_path):
    _write_dataset_with_episode_indices(tmp_path, "RealSource_Cups", [0, 1, 5, 6, 9])
    table = _write_rig_table(
        tmp_path / "rig.parquet",
        {
            "RealSource_Cups": [
                (0, _OTHER_UNIT),
                (1, _OTHER_UNIT),
                (5, _EXCLUDED_UNIT),
                (6, _OTHER_UNIT),
                (9, _EXCLUDED_UNIT),
            ]
        },
    )

    scans = realsource.read_camera_unit_scans(table, ("419222302011",))
    (spec,) = realsource.discover_realsource_specs(str(tmp_path), unit_scans=scans)

    assert spec.keep_episode_indices == (0, 1, 3)


def test_discovery_without_a_unit_scan_keeps_every_episode(tmp_path):
    _write_dataset(tmp_path, "RealSource_Cups", 4)

    (spec,) = realsource.discover_realsource_specs(str(tmp_path))

    assert spec.keep_episode_indices is None


def test_the_split_is_drawn_before_the_excluded_episodes_are_removed(tmp_path):
    _write_dataset(tmp_path, "RealSource_Cups", 200)
    table = _write_rig_table(
        tmp_path / "rig.parquet",
        {"RealSource_Cups": [(index, _EXCLUDED_UNIT if index % 5 == 0 else _OTHER_UNIT) for index in range(200)]},
    )
    scans = realsource.read_camera_unit_scans(table, ("419222302011",))

    (train_spec,) = realsource.discover_realsource_specs(str(tmp_path), split="train", unit_scans=scans)
    (val_spec,) = realsource.discover_realsource_specs(str(tmp_path), split="val", unit_scans=scans)

    train_side = set(lerobot_rl_dataset.split_episode_indices(200, "train"))
    val_side = set(lerobot_rl_dataset.split_episode_indices(200, "val"))
    kept = {index for index in range(200) if index % 5 != 0}
    assert set(train_spec.keep_episode_indices) == train_side & kept
    assert set(val_spec.keep_episode_indices) == val_side & kept


def test_a_dataset_whose_episodes_are_all_excluded_is_dropped(tmp_path):
    _write_dataset(tmp_path, "RealSource_Cups", 2)
    _write_dataset(tmp_path, "RealSource_Toys", 2)
    table = _write_rig_table(
        tmp_path / "rig.parquet",
        {
            "RealSource_Cups": [(0, _EXCLUDED_UNIT), (1, _EXCLUDED_UNIT)],
            "RealSource_Toys": [(0, _OTHER_UNIT), (1, _OTHER_UNIT)],
        },
    )
    scans = realsource.read_camera_unit_scans(table, ("419222302011",))

    specs = realsource.discover_realsource_specs(str(tmp_path), unit_scans=scans)

    assert [spec.repo_id for spec in specs] == ["RealSource_Toys"]


@pytest.mark.parametrize(
    ("units_by_dataset", "message"),
    [
        ({"RealSource_Other": [(0, _EXCLUDED_UNIT), (1, _OTHER_UNIT), (2, _OTHER_UNIT)]}, "has no rows for RealSource"),
        ({"RealSource_Cups": [(0, _EXCLUDED_UNIT), (1, _OTHER_UNIT)]}, "lists none of 1 episodes"),
        (
            {"RealSource_Cups": [(0, _EXCLUDED_UNIT), (1, _OTHER_UNIT), (2, _OTHER_UNIT), (7, _EXCLUDED_UNIT)]},
            "excludes episodes of RealSource dataset 'RealSource_Cups' that the dataset lacks",
        ),
    ],
    ids=["dataset_missing_from_the_table", "episode_missing_from_the_table", "excluded_episode_not_in_the_dataset"],
)
def test_discovery_raises_when_the_rig_table_does_not_cover_the_datasets(tmp_path, units_by_dataset, message):
    _write_dataset(tmp_path, "RealSource_Cups", 3)
    table = _write_rig_table(tmp_path / "rig.parquet", units_by_dataset)
    scans = realsource.read_camera_unit_scans(table, ("419222302011",))

    with pytest.raises(ValueError, match=message):
        realsource.discover_realsource_specs(str(tmp_path), unit_scans=scans)


def test_the_data_config_reads_its_rig_table_when_its_specs_are_resolved(tmp_path):
    _write_dataset(tmp_path, "RealSource_Cups", 3)
    table = _write_rig_table(
        tmp_path / "rig.parquet", {"RealSource_Cups": [(0, _OTHER_UNIT), (1, _EXCLUDED_UNIT), (2, _OTHER_UNIT)]}
    )
    config = RealSourceLeRobotDataConfig(
        discover_root=str(tmp_path), episode_unit_table_path=table, excluded_camera_serials=("419222302011",)
    )

    (spec,) = config.resolve_datasets()

    assert spec.keep_episode_indices == (0, 2)


def test_loader_rejects_datasets_of_other_robots():
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="x", repo_id="RoboMIND2_Franka_x", weight=1.0)
    with pytest.raises(ValueError, match="not a RealSource World dataset"):
        realsource.RealSourceLeRobotDataset([spec], action_chunk_size=10)


@pytest.mark.manual
def test_projection_approach_axis_is_link_7_z_and_keeps_the_gripper_fraction():
    """Fetches the RS-02 description (gated: needs a Hugging Face token that accepted the license) and Realman's meshes.

    The projected gripper approach axis must be link 7's z axis in the shared frame, and the gripper open fraction must
    pass through unchanged."""
    rng = np.random.default_rng(0)
    state = np.zeros((4, 71))
    state[:, 0:7] = rng.uniform(-0.8, 0.8, (4, 7))
    state[:, 8:15] = rng.uniform(-0.8, 0.8, (4, 7))
    state[:, [7, 15]] = 0.3
    projected = realsource.project_to_unified_16d(state)
    assert projected.shape == (4, 16)
    np.testing.assert_allclose(projected[:, [7, 15]], 0.3, atol=1e-6)
    for side, offset in (("left", 0), ("right", 8)):
        arm = realsource.arm_model(side)
        base = realsource.ARM_BASES[side]
        for row in range(4):
            arm._set_joints(state[row, offset : offset + 7])
            flange = arm.data.body(arm.spec.grasp_frame.flange_body)
            link7_rotation = base[:3, :3] @ flange.xmat.reshape(3, 3)
            block = projected[row, offset : offset + 7]
            approach = Rotation.from_quat(block[3:7]).as_matrix()[:, 0]
            np.testing.assert_allclose(approach, link7_rotation[:, 2], atol=1e-5)


def test_stale_first_rows_end_after_the_last_early_jump():
    joints = np.zeros((50, 14))
    assert realsource.first_trusted_row(joints) == 0
    joints[3:, 5] = 1.4  # the reading snaps from a held value to the arm's pose between rows 2 and 3
    assert realsource.first_trusted_row(joints) == 3
    assert not realsource.has_joint_glitch(joints, 3)


def test_starts_reaching_back_to_stale_first_rows_are_dropped():
    np.testing.assert_array_equal(
        realsource.trusted_rows_start_mask(8, 2, (-3, 4)), [False, False, False, False, False, True, True, True]
    )
    np.testing.assert_array_equal(realsource.trusted_rows_start_mask(4, 2, (0, 4)), [False, False, True, True])


def test_a_clean_first_row_keeps_starts_whose_window_reaches_before_the_episode():
    assert realsource.trusted_rows_start_mask(8, 0, (-3, 4)).all()


def test_a_jump_after_the_first_rows_is_a_glitch():
    joints = np.zeros((50, 14))
    joints[30:, 2] = 0.5
    assert realsource.first_trusted_row(joints) == 0
    assert realsource.has_joint_glitch(joints, 0)
    smooth = np.linspace(0.0, 2.0, 50)[:, None].repeat(14, axis=1)
    assert not realsource.has_joint_glitch(smooth, 0)


@pytest.mark.parametrize(
    ("episode", "failed"),
    [
        ({"quality_assessments": {"overall_valid": "VALID"}, "success_rating": 5}, False),
        ({"quality_assessments": {"overall_valid": "❌"}, "success_rating": 5}, True),
        ({"quality_assessments": {"overall_valid": "VALID"}, "success_rating": 1}, True),
        ({"quality_assessments": None, "success_rating": None}, False),
    ],
    ids=["valid", "marked_invalid", "rated_one", "unannotated"],
)
def test_labelled_failures(episode, failed):
    assert realsource.is_labelled_failure(episode) is failed


# =============================================================================
# State history
# =============================================================================


def _history_dataset(
    *, rl_mode: bool, lags: tuple[float, ...] = (0.1, 0.2), fps: float = 30.0
) -> realsource.RealSourceLeRobotDataset:
    dataset = object.__new__(realsource.RealSourceLeRobotDataset)
    dataset._action_chunk_size = 2
    dataset._video_conditioning_action_horizon = None
    dataset._rl_mode = rl_mode
    dataset._achieved_actions = False
    dataset._action_fps = None
    dataset._image_views = ()
    dataset._dataset_fps = [fps]
    dataset._state_history_lag_seconds = lags
    return dataset


def _per_row_projection(native: np.ndarray) -> np.ndarray:
    """Stands in for the arm models, which need a gated download: each output row depends on its input row alone."""
    return (np.asarray(native, dtype=np.float64)[..., :16] * 2.0 + 1.0).astype(np.float32)


@pytest.mark.parametrize("current_frame", [6, 2], ids=["inside_the_episode", "before_the_episode_start"])
@pytest.mark.parametrize("rl_mode", [False, True], ids=["bc", "rl"])
def test_state_history_rows_are_the_projected_states_at_each_lag(monkeypatch, rl_mode, current_frame):
    monkeypatch.setattr(realsource, "project_to_unified_16d", _per_row_projection)
    dataset = _history_dataset(rl_mode=rl_mode)
    rng = np.random.default_rng(0)
    native_state, native_action = rng.normal(size=(12, 71)), rng.normal(size=(12, 17))
    # The gather reads the frames 6 and 3 before the start frame (a frame before the episode repeats its first one),
    # the start frame and, in RL mode, the frame one action chunk later.
    most_recent_lag_frame, oldest_lag_frame = max(0, current_frame - 3), max(0, current_frame - 6)
    window_frames = [oldest_lag_frame, most_recent_lag_frame, current_frame]
    if rl_mode:
        window_frames.append(current_frame + 2)
    num_action_rows = 4 if rl_mode else 2

    transition = dataset._extract_state_and_actions(
        {
            "observation.state": native_state[window_frames],
            "action": native_action[current_frame : current_frame + num_action_rows],
        },
        0,
    )

    projected_state = _per_row_projection(native_state)
    np.testing.assert_array_equal(transition.state_history, projected_state[[most_recent_lag_frame, oldest_lag_frame]])
    np.testing.assert_array_equal(transition.current_state, projected_state[current_frame])
    np.testing.assert_array_equal(
        transition.current_actions, _per_row_projection(native_action)[current_frame : current_frame + 2]
    )
    if rl_mode:
        np.testing.assert_array_equal(transition.next_state, projected_state[current_frame + 2])


def test_start_filters_read_the_state_history_window():
    dataset = _history_dataset(rl_mode=False, lags=(0.1, 0.5))
    handle = types.SimpleNamespace(delta_timestamps=dataset._state_action_delta_timestamps(30.0))

    window = dataset._read_window(handle, 0)

    assert window == (-15, 1)
    # History before the episode repeats its first row, which is stale only when the trusted rows start later.
    assert realsource.trusted_rows_start_mask(40, 0, window).all()
    keep = realsource.trusted_rows_start_mask(40, 2, window)
    np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(17))


def test_state_history_lags_reach_the_base_loader(monkeypatch):
    received: dict[str, object] = {}

    def record_base_arguments(self, **kwargs):
        del self
        received.update(kwargs)

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", record_base_arguments)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="x", repo_id="RealSource_toys", weight=1.0)

    realsource.RealSourceLeRobotDataset([spec], action_chunk_size=10)
    assert received["state_history_lag_seconds"] == ()
    realsource.RealSourceLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1, 0.2))
    assert received["state_history_lag_seconds"] == (0.1, 0.2)
    assert received["state_history_lag_rounding"] == "exact"
    realsource.RealSourceLeRobotDataset([spec], action_chunk_size=10, state_history_lag_rounding="nearest_frame")
    assert received["state_history_lag_rounding"] == "nearest_frame"


def test_state_history_lags_off_a_datasets_frame_grid_raise_naming_the_dataset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 25, "features": {}, "codebase_version": "v2.1"}))
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="realsource/RealSource_toys", repo_id="RealSource_toys", weight=1.0, root=str(tmp_path)
    )

    with pytest.raises(ValueError, match=r"unavailable for RealSource_toys: .*not whole frames at 25\.0 fps"):
        realsource.RealSourceLeRobotDataset([spec], action_chunk_size=10, state_history_lag_seconds=(0.1,))
