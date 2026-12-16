import json

import numpy as np
import pandas as pd
import pytest

from optimist.video_prediction.joint import model_testing
import optimist_core.yam_kinematics as yam_kinematics
from optimist_data import molmo_yam_lerobot_dataset
from optimist_data.data_configs.joint import argus_step_table_name
from optimist_data.data_configs.molmo_yam import MolmoYamLeRobotDataConfig
from optimist_data.data_configs.worldengine import AUDITED_RIGHT_BASE_SPACING_M
from optimist_data.data_configs.worldengine import WORLDENGINE_REPO_ID
from optimist_data.data_configs.worldengine import WorldEngineLeRobotDataConfig


def _write_dataset(root, num_episodes: int = 40) -> None:
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "total_episodes": num_episodes}))


def test_worldengine_is_its_own_dataset_read_from_per_camera_videos(tmp_path):
    _write_dataset(tmp_path)

    data_config = WorldEngineLeRobotDataConfig(discover_root=str(tmp_path), apply_forward_kinematics=True).create(
        tmp_path, model_testing.joint_model_config(), load_norm_stats=False
    )

    (spec,) = data_config.lerobot_datasets
    assert (spec.name, spec.repo_id) == (WORLDENGINE_REPO_ID, WORLDENGINE_REPO_ID)
    assert spec.composite_videos_dir is None
    assert data_config.lerobot_dataset_class == "molmo_yam"
    assert data_config.molmo_yam_apply_forward_kinematics
    assert data_config.molmo_yam_terminal_offset_seconds == 0.0
    assert not data_config.molmo_yam_use_episode_terminal_frames


def test_the_train_split_holds_out_episodes_like_the_other_datasets(tmp_path):
    _write_dataset(tmp_path, num_episodes=40)

    train = WorldEngineLeRobotDataConfig(discover_root=str(tmp_path), discover_split="train").resolve_datasets()
    val = WorldEngineLeRobotDataConfig(discover_root=str(tmp_path), discover_split="val").resolve_datasets()

    assert len(train[0].keep_episode_indices) + len(val[0].keep_episode_indices) == 40
    assert not set(train[0].keep_episode_indices) & set(val[0].keep_episode_indices)


def test_worldengine_reads_its_own_step_table(tmp_path):
    worldengine_root, molmo_root = tmp_path / "worldengine", tmp_path / "molmo_yam"
    _write_dataset(worldengine_root)
    _write_dataset(molmo_root)
    model_config = model_testing.joint_model_config()

    worldengine = WorldEngineLeRobotDataConfig(discover_root=str(worldengine_root)).create(
        tmp_path, model_config, load_norm_stats=False
    )
    molmo = MolmoYamLeRobotDataConfig(discover_root=str(molmo_root), composite_videos=False).create(
        tmp_path, model_config, load_norm_stats=False
    )

    assert argus_step_table_name(worldengine) == "worldengine"
    assert argus_step_table_name(molmo) == "molmo_yam"


def _write_episodes(root, native_episode_indices: list[int]) -> None:
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(
        json.dumps({"codebase_version": "v3.0", "total_episodes": len(native_episode_indices)})
    )
    (meta_dir / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": index, "length": 10}) + "\n" for index in native_episode_indices)
    )


def _write_table(path, rows: list[dict]) -> str:
    """The audit's table with the columns the config reads; rows give `v1_episode_index` (None off the YAM-only
    dataset), `v2_episode_index`, `source_robot_type` and `rest_offset_suspect`."""
    pd.DataFrame(rows).astype({"v1_episode_index": "float64"}).to_parquet(path)
    return str(path)


def _table_rows(
    num_episodes: int, *, offset_suspects: tuple[int, ...] = (), arx_episodes: tuple[int, ...] = ()
) -> list[dict]:
    """One row per episode of a dataset numbered like the superset, whose `arx_episodes` are not in the YAM-only one."""
    return [
        {
            "v1_episode_index": None if index in arx_episodes else index,
            "v2_episode_index": index,
            "source_robot_type": "arx" if index in arx_episodes else "yam",
            "rest_offset_suspect": index in offset_suspects,
        }
        for index in range(num_episodes)
    ]


def _audited(tmp_path, table_path: str, **overrides) -> WorldEngineLeRobotDataConfig:
    return WorldEngineLeRobotDataConfig(
        discover_root=str(tmp_path / "dataset"),
        apply_forward_kinematics=True,
        arm_placement="audited",
        arm_geometry_table_path=table_path,
        **overrides,
    )


def test_the_audited_rig_places_the_right_base_77_cm_from_the_left_with_the_default_grasp_point(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(10)))
    table_path = _write_table(tmp_path / "table.parquet", _table_rows(10))

    audited = _audited(tmp_path, table_path).create(tmp_path, model_testing.joint_model_config(), load_norm_stats=False)

    assert AUDITED_RIGHT_BASE_SPACING_M == 0.77
    rig = molmo_yam_lerobot_dataset.rig_calibration(
        yam_kinematics.DEFAULT_EEF_CALIBRATION, audited.molmo_yam_right_base_spacing_m
    )
    np.testing.assert_allclose(rig.right_base_position, (0.0, -0.77, 0.0))
    np.testing.assert_allclose(rig.grasp_point_in_flange, (0.0, 0.0, 0.1347))


def test_worldengine_places_its_arms_by_default_and_audited_spacing_only_when_audited(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(10)))
    table_path = _write_table(tmp_path / "table.parquet", _table_rows(10))
    default_factory = WorldEngineLeRobotDataConfig(discover_root=str(tmp_path / "dataset"))
    audited_factory = _audited(tmp_path, table_path)

    default = default_factory.create(tmp_path, model_testing.joint_model_config(), load_norm_stats=False)
    audited = audited_factory.create(tmp_path, model_testing.joint_model_config(), load_norm_stats=False)

    assert default_factory.has_estimated_arm_placement()
    assert not audited_factory.has_estimated_arm_placement()
    assert default.molmo_yam_right_base_spacing_m is None
    assert audited.molmo_yam_right_base_spacing_m == AUDITED_RIGHT_BASE_SPACING_M


def test_estimated_worldengine_places_its_arms_at_the_yam_model_spacing(tmp_path):
    _write_dataset(tmp_path)

    estimated = WorldEngineLeRobotDataConfig(discover_root=str(tmp_path), apply_forward_kinematics=True).create(
        tmp_path, model_testing.joint_model_config(), load_norm_stats=False
    )

    rig = molmo_yam_lerobot_dataset.rig_calibration(
        yam_kinematics.MOLMO_YAM_EEF_CALIBRATION, estimated.molmo_yam_right_base_spacing_m
    )
    np.testing.assert_allclose(rig.right_base_position, yam_kinematics.DEFAULT_EEF_CALIBRATION.right_base_position)
    np.testing.assert_allclose(rig.grasp_point_in_flange, yam_kinematics.DEFAULT_EEF_CALIBRATION.grasp_point_in_flange)


def test_audited_worldengine_leaves_out_sessions_with_joint_offsets_and_other_robots(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(10)))
    rows = _table_rows(10, offset_suspects=(2, 3), arx_episodes=(5,))
    table_path = _write_table(tmp_path / "table.parquet", rows)

    (spec,) = _audited(tmp_path, table_path, arm_geometry_table_version="v2").resolve_datasets()

    assert spec.keep_episode_indices == (0, 1, 4, 6, 7, 8, 9)


def test_default_worldengine_keeps_every_episode_and_reads_no_table(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(10)))

    (spec,) = WorldEngineLeRobotDataConfig(discover_root=str(tmp_path / "dataset")).resolve_datasets()

    assert spec.keep_episode_indices is None


def test_audited_worldengine_leaves_the_flagged_episodes_out_of_its_split(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(40)))
    table_path = _write_table(tmp_path / "table.parquet", _table_rows(40, offset_suspects=(1, 2, 3, 4, 5, 6, 7, 8)))
    train = WorldEngineLeRobotDataConfig(discover_root=str(tmp_path / "dataset"), discover_split="train")

    (split_spec,) = train.resolve_datasets()
    (audited_spec,) = _audited(tmp_path, table_path, discover_split="train").resolve_datasets()

    assert audited_spec.keep_episode_indices == tuple(
        rank for rank in split_spec.keep_episode_indices if rank not in {1, 2, 3, 4, 5, 6, 7, 8}
    )
    assert len(audited_spec.keep_episode_indices) < len(split_spec.keep_episode_indices)


def test_audited_worldengine_matches_a_gappy_dataset_by_native_episode_index(tmp_path):
    _write_episodes(tmp_path / "dataset", [3, 7, 11, 12])
    rows = [
        {"v1_episode_index": index, "v2_episode_index": index, "source_robot_type": "yam", "rest_offset_suspect": False}
        for index in range(13)
    ]
    rows[7]["rest_offset_suspect"] = True
    table_path = _write_table(tmp_path / "table.parquet", rows)

    (spec,) = _audited(tmp_path, table_path).resolve_datasets()

    assert spec.keep_episode_indices == (0, 2, 3)


def test_audited_worldengine_on_the_superset_dataset_leaves_out_the_other_robots_episodes(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(12)))
    table_path = _write_table(tmp_path / "table.parquet", _table_rows(12, arx_episodes=(10, 11)))

    (spec,) = _audited(tmp_path, table_path, arm_geometry_table_version="v2").resolve_datasets()

    assert spec.keep_episode_indices == tuple(range(10))
    with pytest.raises(ValueError, match="does not cover 2 of the dataset's 12 episodes"):
        _audited(tmp_path, table_path, arm_geometry_table_version="v1").resolve_datasets()


def test_audited_worldengine_refuses_a_table_that_does_not_cover_the_dataset(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(10)))
    table_path = _write_table(tmp_path / "table.parquet", _table_rows(9))

    with pytest.raises(ValueError, match=r"does not cover 1 of the dataset's 10 episodes .*first: \[9\]"):
        _audited(tmp_path, table_path).resolve_datasets()


def test_audited_worldengine_refuses_a_table_that_lists_an_episode_twice(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(3)))
    table_path = _write_table(tmp_path / "table.parquet", [*_table_rows(3), *_table_rows(1)])

    with pytest.raises(ValueError, match="lists an episode more than once"):
        _audited(tmp_path, table_path).resolve_datasets()


def test_audited_worldengine_refuses_a_dataset_without_a_placeable_episode(tmp_path):
    _write_episodes(tmp_path / "dataset", list(range(3)))
    table_path = _write_table(tmp_path / "table.parquet", _table_rows(3, offset_suspects=(0, 1, 2)))

    with pytest.raises(ValueError, match=r"No episode of .* remains"):
        _audited(tmp_path, table_path).resolve_datasets()


def test_audited_placement_needs_the_table_and_forward_kinematics_and_the_table_needs_audited_placement(tmp_path):
    with pytest.raises(ValueError, match="needs arm_geometry_table_path"):
        WorldEngineLeRobotDataConfig(
            discover_root=str(tmp_path), apply_forward_kinematics=True, arm_placement="audited"
        )
    with pytest.raises(ValueError, match="places the arms of the forward-kinematics projection"):
        WorldEngineLeRobotDataConfig(
            discover_root=str(tmp_path), arm_placement="audited", arm_geometry_table_path="table.parquet"
        )
    with pytest.raises(ValueError, match="only applies with arm_placement='audited'"):
        WorldEngineLeRobotDataConfig(discover_root=str(tmp_path), arm_geometry_table_path="table.parquet")
