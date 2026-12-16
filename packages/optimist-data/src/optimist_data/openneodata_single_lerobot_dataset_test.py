import json
import pathlib
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.openneodata_single_lerobot_dataset as single


def _tool_pose(position, base_from_tool, opening):
    return np.concatenate([position, base_from_tool[:, 0], base_from_tool[:, 1], [opening]])


@pytest.mark.parametrize("robot", single.ROBOTS)
def test_tool_poses_become_grasp_points_and_gripper_axes(robot):
    base_from_tool = Rotation.from_euler("xyz", [0.3, -0.2, 1.1]).as_matrix()
    position = np.array([0.5, -0.1, 0.3])
    pose = _tool_pose(position, base_from_tool, opening=single.OPEN_WIDTH_M[robot] / 2)

    out = single.tool_poses_to_single_arm(pose[None], robot)[0]

    expected_point = position + base_from_tool @ np.asarray(single.GRASP_POINT_IN_TOOL[robot])
    np.testing.assert_allclose(out[:3], expected_point, atol=1e-6)
    base_from_gripper = Rotation.from_quat(out[3:7]).as_matrix()
    np.testing.assert_allclose(
        base_from_gripper, base_from_tool @ np.asarray(single.GRIPPER_AXES_IN_TOOL[robot]), atol=1e-6
    )
    np.testing.assert_allclose(out[7], 0.5, atol=1e-6)


@pytest.mark.parametrize("robot", single.ROBOTS)
def test_gripper_axes_are_right_handed_with_approach_along_tool_z(robot):
    axes = np.asarray(single.GRIPPER_AXES_IN_TOOL[robot])
    np.testing.assert_allclose(axes @ axes.T, np.eye(3))
    assert np.isclose(np.linalg.det(axes), 1.0)
    np.testing.assert_array_equal(axes[:, 0], [0.0, 0.0, 1.0])


def test_batched_tool_conversion_preserves_each_trajectory_and_frame():
    poses = np.stack(
        [_tool_pose([i, 0.0, 0.0], Rotation.from_euler("x", i / 5).as_matrix(), i / 100) for i in range(6)]
    ).reshape(2, 3, 10)
    expected = np.stack([single.tool_poses_to_single_arm(row, "ur") for row in poses])
    np.testing.assert_allclose(single.tool_poses_to_single_arm(poses, "ur"), expected, atol=1e-6)


def test_open_fraction_is_clipped_to_the_unit_interval():
    pose = _tool_pose(np.zeros(3), np.eye(3), opening=1.0)

    assert single.tool_poses_to_single_arm(pose[None], "ur")[0, 7] == 1.0


def _write_root(tmp_path: pathlib.Path, robot: str, *, release_copy: bool, command_file: bool) -> None:
    meta = tmp_path / robot / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"total_episodes": 4}))
    if release_copy:
        (meta / single.RELEASE_EPISODES_DIR).mkdir()
    if command_file:
        (meta / single.GRIPPER_COMMAND_EPISODES_FILE).write_text(json.dumps({"rule": "test", "episodes": [0, 2]}))
    (meta / single.TASK_REWRITES_FILE).write_text(
        json.dumps({"rule": "test", "rewrites": {"brush pickup": "Pick up the brush."}})
    )
    (meta / single.EXCLUDED_EPISODES_FILE).write_text(
        json.dumps({"rule": "test", "episodes": {"1": "slow wrist camera"}})
    )


@pytest.mark.parametrize(
    ("release_copy", "command_file", "message"),
    [(False, True, "episodes_release"), (True, False, "gripper_command_episodes")],
    ids=["uncorrected_index", "no_command_list"],
)
def test_discovery_refuses_roots_without_the_copys_corrections(tmp_path, release_copy, command_file, message):
    _write_root(tmp_path, "ur", release_copy=release_copy, command_file=command_file)

    with pytest.raises(FileNotFoundError, match=message):
        single.discover_openneodata_single_specs(str(tmp_path), robots=("ur",))


def test_gripper_actions_count_only_in_episodes_with_real_commands():
    action_mask = lerobot_rl_dataset.unscored_action_mask(
        state_action_spaces.SINGLE_ARM_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D, ()
    )
    gripper_dims = np.zeros(20, dtype=bool)
    gripper_dims[19] = True
    # Built without `__init__`, which would open the datasets; only what the mask reads is set.
    loader = object.__new__(single.OpenNeoDataSingleArmLeRobotDataset)
    loader._unified_action_mask = action_mask
    loader._gripper_command_episodes = [frozenset({0, 2})]
    loader._gripper_dims = gripper_dims
    loader._episode_boundaries = [np.array([[0, 10], [10, 20], [20, 30]])]

    def mask_at(local_idx):
        return loader._sample_action_mask(0, local_idx)

    assert mask_at(5)[19]
    assert not mask_at(15)[19]
    assert mask_at(25)[19]
    np.testing.assert_array_equal(mask_at(15)[:19], action_mask[:19])


def test_discovery_leaves_out_excluded_episodes(tmp_path):
    _write_root(tmp_path, "ur", release_copy=True, command_file=True)

    (spec,) = single.discover_openneodata_single_specs(str(tmp_path), robots=("ur",))

    assert spec.keep_episode_indices == (0, 2, 3)
    assert spec.name == "openneodata_ur"


def test_prompts_use_the_copys_rewrites_and_keep_other_texts():
    # Built without `__init__`, which would open the datasets; only what the prompt reads is set.
    loader = object.__new__(single.OpenNeoDataSingleArmLeRobotDataset)
    loader._task_rewrites = [{"brush pickup": "Pick up the brush."}]

    assert loader._resolve_prompt({"task": "brush pickup"}, 0) == "Pick up the brush."
    assert loader._resolve_prompt({"task": "open the drawer"}, 0) == "open the drawer"


class _LoaderWithoutInstructionFilter(single.OpenNeoDataSingleArmLeRobotDataset):
    _instruction_filter_active = False


def test_starts_whose_window_spans_a_moving_camera_row_are_dropped_and_unmeasured_rows_kept(tmp_path):
    _write_root(tmp_path, "ur", release_copy=True, command_file=True)
    flags = np.zeros(20, dtype=np.uint8)
    flags[7] = 0b01
    flags[14] = 0b10
    np.save(tmp_path / "ur" / "meta" / single.ROW_FLAGS_FILE, flags)
    single.read_row_flags.cache_clear()
    # Built without `__init__`, which would open the datasets; the window spans rows s .. s + 2.
    loader = object.__new__(_LoaderWithoutInstructionFilter)
    loader._dataset_fps = [1.0]
    loader._action_window_offsets = lambda fps: [0.0, 1.0, 2.0]
    loader._state_window_offsets = lambda fps: [0.0]
    loader._image_view_offsets = lambda fps: [0.0]
    spec = types.SimpleNamespace(name="openneodata_ur", root=str(tmp_path / "ur"))
    handle = types.SimpleNamespace(
        hf_dataset=np.zeros(20), episode_data_index={"from": np.array([0, 10]), "to": np.array([10, 20])}
    )

    keep = loader._filter_global_index(handle, spec, 0)

    # Row 7's flag marks the step from row 6, inside the windows of starts 5 and 6 only.
    assert np.flatnonzero(~keep).tolist() == [5, 6]
