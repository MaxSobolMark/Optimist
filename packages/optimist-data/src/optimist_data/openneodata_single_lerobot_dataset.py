"""LeRobot-format loader for the single-arm UR5e and Flexiv Rizon 4s parts of NeoteAI's OpenNeoData.

The release's `ur/` and `flexiv/` parts are copied without their tactile cameras, one LeRobot v3.0 dataset per robot at
30 fps, with cameras `third_view` (a fixed camera facing the arm) and `left_wrist_view` (on the gripper). Every camera
stores exactly one frame per row, so frames are addressed by row position.

As in the release's other parts, `meta/episodes` lists the first episode of every data file under the previous file;
the copy's `meta/episodes` carries corrected pointers and keeps the release's under `meta/episodes_release/`, and
discovery refuses a root without them.

Poses: `observation.eef_pose` is the measured tool pose in the robot base frame (z up, x toward the workspace): the
position (m), the first two columns of the rotation matrix, and the gripper opening (m, 0 closed). On the UR5e the tool
frame is the flange; on the Flexiv it is a tool point the operators set beyond the flange. The loader moves each pose to
the grasp point and turns it into the gripper axes of the unified convention (`OPENNEODATA_*` constants in
`unified_state_action_spaces`), and emits the 8D single-arm layout (`SINGLE_ARM_EEF_QUAT_SPEC`): the arm fills the
unified right slot and the data config declares the left arm absent.

Task texts are the release's, rewritten in the mix's instruction style where `meta/task_rewrites.json` has a rewrite;
episodes listed in `meta/excluded_episodes.json` are left out, and starts whose window spans a row where the
third-person camera moves (`meta/row_flags.npy`) are dropped.

Gripper commands: `action.eef_pose` holds the commanded pose and gripper opening, which lead the measured ones. In some
episodes the recorder stored the next measured opening instead of a command, and one UR5e task stores the command in
other units; `meta/gripper_command_episodes.json` lists the episodes with a real command, and every other episode's
gripper action is left out of the loss (`_sample_action_mask`). The `action` column (joint targets) is not read.
"""

from collections.abc import Sequence
import functools
import io
import json
import logging
import math
import os
from typing import Any, Literal

from etils import epath
import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.openneodata_umi_lerobot_dataset as openneodata_umi

CAMERA_KEYS: tuple[str, str] = ("third_view", "left_wrist_view")
DATASET_NAME = "OpenNeoData-single-arm"
ROBOTS: tuple[str, str] = ("ur", "flexiv")
RELEASE_EPISODES_DIR = openneodata_umi.RELEASE_EPISODES_DIR
# The copy's list of episodes whose `action.eef_pose` gripper is a real command, as `{"rule": ..., "episodes": [...]}`.
GRIPPER_COMMAND_EPISODES_FILE = "gripper_command_episodes.json"
# The copy's rewrites of the release's task texts into the mix's instruction style, as `{"rule": ..., "rewrites":
# {release text: rewrite}}`; texts without an entry keep the release's wording.
TASK_REWRITES_FILE = "task_rewrites.json"
# Episodes left out after the quality scan, as `{"rule": ..., "episodes": {episode index: reason}}`.
EXCLUDED_EPISODES_FILE = "excluded_episodes.json"
# Per-row flags, indexed by the dataset's global row `index`: bit 0 marks a row where the third-person camera moves
# relative to the previous frame (measured on the static background). Starts whose window spans one are dropped.
ROW_FLAGS_FILE = "row_flags.npy"
# A start is dropped when its window spans a row where the third-person camera moves (bit 0). Rows where its motion
# cannot be measured, for lack of a registered background frame before or after them (bit 1), are kept.
DROPPED_ROW_FLAGS = 0b01
STATE_COLUMN = "observation.eef_pose"
ACTION_COLUMN = "action.eef_pose"

# Per robot: the grasp point and gripper axes in the recorded tool frame, and the opening of a fully open gripper (m):
# the 99th percentile of the measured opening, at which the wrist camera shows the jaws wide apart.
GRASP_POINT_IN_TOOL: dict[str, tuple[float, float, float]] = {
    "ur": state_action_spaces.OPENNEODATA_UR5E_GRASP_POINT_IN_TOOL,
    "flexiv": state_action_spaces.OPENNEODATA_FLEXIV_GRASP_POINT_IN_TOOL,
}
GRIPPER_AXES_IN_TOOL: dict[str, state_action_spaces.Matrix3x3] = {
    "ur": state_action_spaces.OPENNEODATA_UR5E_GRIPPER_AXES_IN_TOOL,
    "flexiv": state_action_spaces.OPENNEODATA_FLEXIV_GRIPPER_AXES_IN_TOOL,
}
OPEN_WIDTH_M: dict[str, float] = {"ur": 0.084, "flexiv": 0.098}


def tool_poses_to_single_arm(eef_pose: at.Float[np.ndarray, "*b 10"], robot: str) -> at.Float[np.ndarray, "*b 8"]:
    """Recorded tool poses (position, first two rotation columns, opening) in the 8D single-arm layout: the grasp
    point, the gripper axes as an xyzw quaternion, and the open fraction."""
    eef_pose = np.asarray(eef_pose, dtype=np.float64)
    pose_count = math.prod(eef_pose.shape[:-1])
    first = eef_pose[..., 3:6] / np.linalg.norm(eef_pose[..., 3:6], axis=-1, keepdims=True)
    second = eef_pose[..., 6:9] - np.sum(eef_pose[..., 6:9] * first, axis=-1, keepdims=True) * first
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    base_from_tool = np.stack([first, second, np.cross(first, second)], axis=-1)
    grasp_point = eef_pose[..., :3] + base_from_tool @ np.asarray(GRASP_POINT_IN_TOOL[robot])
    base_from_gripper = base_from_tool @ np.asarray(GRIPPER_AXES_IN_TOOL[robot])
    quaternion = (
        Rotation.from_matrix(base_from_gripper.reshape(pose_count, 3, 3)).as_quat().reshape(*eef_pose.shape[:-1], 4)
    )
    open_fraction = np.clip(eef_pose[..., 9:10] / OPEN_WIDTH_M[robot], 0.0, 1.0)
    return np.concatenate([grasp_point, quaternion, open_fraction], axis=-1).astype(np.float32)


def robot_of_spec(spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> str:
    robot = spec.name.removeprefix("openneodata_")
    if robot not in ROBOTS:
        raise ValueError(f"{spec.name} is not an OpenNeoData single-arm spec ({ROBOTS})")
    return robot


def _read_meta_json(root: str, name: str) -> dict[str, Any]:
    path = epath.Path(os.path.expanduser(root)) / "meta" / name
    if not path.is_file():
        raise FileNotFoundError(f"{root} has no meta/{name}")
    return json.loads(path.read_text())


def read_gripper_command_episodes(root: str) -> frozenset[int]:
    return frozenset(_read_meta_json(root, GRIPPER_COMMAND_EPISODES_FILE)["episodes"])


def read_task_rewrites(root: str) -> dict[str, str]:
    return dict(_read_meta_json(root, TASK_REWRITES_FILE)["rewrites"])


@functools.cache
def read_row_flags(root: str) -> at.UInt8[np.ndarray, " rows"]:
    """The copy's per-row flags (`ROW_FLAGS_FILE`), indexed by the dataset's global row `index`."""
    path = epath.Path(os.path.expanduser(root)) / "meta" / ROW_FLAGS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{root} has no meta/{ROW_FLAGS_FILE}")
    return np.load(io.BytesIO(path.read_bytes()))


def read_excluded_episodes(root: str) -> frozenset[int]:
    return frozenset(int(index) for index in _read_meta_json(root, EXCLUDED_EPISODES_FILE)["episodes"])


def discover_openneodata_single_specs(
    root: str,
    *,
    robots: Sequence[str] = ROBOTS,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """One spec per robot folder `root/<robot>`, with its split's episodes."""
    specs = []
    for robot in robots:
        if robot not in ROBOTS:
            raise ValueError(f"Unknown OpenNeoData single-arm robot {robot!r}; robots are {ROBOTS}")
        robot_root = f"{root.rstrip('/')}/{robot}"
        meta = epath.Path(os.path.expanduser(robot_root)) / "meta"
        if not (meta / "info.json").is_file():
            raise FileNotFoundError(f"{robot_root} has no meta/info.json")
        if not (meta / RELEASE_EPISODES_DIR).is_dir():
            raise FileNotFoundError(
                f"{robot_root} has no meta/{RELEASE_EPISODES_DIR}: its meta/episodes still holds the release's "
                "data-file pointers, which list the first episode of every data file under the previous file."
            )
        read_gripper_command_episodes(robot_root)
        read_task_rewrites(robot_root)
        excluded = read_excluded_episodes(robot_root)
        num_episodes = lerobot_rl_dataset.read_num_episodes(robot_root)
        if num_episodes is None:
            raise FileNotFoundError(f"{robot_root} has no episode metadata")
        if not excluded <= set(range(num_episodes)):
            raise ValueError(f"meta/{EXCLUDED_EPISODES_FILE} lists episodes outside the {num_episodes} of {robot_root}")
        split_indices = (
            range(num_episodes) if split == "all" else lerobot_rl_dataset.split_episode_indices(num_episodes, split)
        )
        keep_indices = tuple(index for index in split_indices if index not in excluded)
        specs.append(
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name=f"openneodata_{robot}",
                # One repository id per robot: each robot folder numbers its episodes from 0, and step tables and
                # rolling-fragment catalogs key episodes by repository id and episode index.
                repo_id=f"{DATASET_NAME}/{robot}",
                weight=weight,
                root=robot_root,
                keep_episode_indices=keep_indices,
            )
        )
    return lerobot_rl_dataset.normalize_spec_weights(specs)


class OpenNeoDataSingleArmLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """OpenNeoData single-arm loader: the third-person and wrist cameras and the arm's grasp-point poses."""

    def __init__(
        self,
        datasets: Sequence[lerobot_rl_dataset.LeRobotDatasetSpec],
        *,
        action_chunk_size: int,
        video_conditioning_action_horizon: int | None = None,
        rl_mode: bool = False,
        discount: float = 0.998,
        reward_scale: float = 1.0,
        reward_bias: float = 0.0,
        include_images: bool = True,
        image_views: Sequence[image_view_config.ImageViewConfig] = (),
        max_num_demos: int | None = None,
        unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        target_image_size: tuple[int, int] | None = None,
        camera_crop: image_view_config.CameraCropConfig | None = None,
        start_stride: int = 1,
        skip_subtask_instructions: tuple[str, ...] = (),
        keep_subtask_instructions: tuple[str, ...] = (),
        max_episode_length_seconds: float | None = None,
        static_clip_filter: lerobot_rl_dataset.StaticClipFilter | None = None,
        achieved_actions: bool = False,
        commanded_action_groups: tuple[str, ...] = (),
        unscored_action_groups: tuple[str, ...] = (),
        action_history_steps: int = 0,
        action_fps: float | None = None,
        compute_mc_returns: bool = True,
        verify_composite_paths: bool = True,
        preselected_start_frames_by_dataset: dict[int, tuple[int, ...]] | None = None,
        shared_array_directory: str | None = None,
        shared_array_minimum_free_bytes: int = 0,
        latent_prompt_frame_offsets: Sequence[Sequence[float]] | None = None,
        state_history_lag_seconds: Sequence[float] = (),
        state_history_lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = "exact",
        state_history_row_order: lerobot_rl_dataset.StateHistoryRowOrder = "most_recent_first",
    ):
        logging.info("OpenNeoDataSingleArmLeRobotDataset: rl_mode=%s, num_datasets=%d", rl_mode, len(datasets))
        for spec in datasets:
            if spec.repo_id != f"{DATASET_NAME}/{robot_of_spec(spec)}":
                raise ValueError(f"{spec.repo_id} is not {DATASET_NAME}/<robot>")
            if spec.root is None:
                raise ValueError(f"{spec.name}: {DATASET_NAME} is read from a root")
        self._robots = [robot_of_spec(spec) for spec in datasets]
        self._gripper_command_episodes = [read_gripper_command_episodes(spec.root) for spec in datasets]
        self._task_rewrites = [read_task_rewrites(spec.root) for spec in datasets]
        super().__init__(
            datasets=datasets,
            action_chunk_size=action_chunk_size,
            video_conditioning_action_horizon=video_conditioning_action_horizon,
            rl_mode=rl_mode,
            discount=discount,
            reward_scale=reward_scale,
            reward_bias=reward_bias,
            image_obs_keys=CAMERA_KEYS,
            include_images=include_images,
            image_views=image_views,
            max_num_demos=max_num_demos,
            unified_action_space_mapping=unified_action_space_mapping,
            unified_state_mapping=unified_state_mapping,
            target_image_size=target_image_size,
            camera_crop=camera_crop,
            start_stride=start_stride,
            skip_subtask_instructions=skip_subtask_instructions,
            keep_subtask_instructions=keep_subtask_instructions,
            max_episode_length_seconds=max_episode_length_seconds,
            static_clip_filter=static_clip_filter,
            achieved_actions=achieved_actions,
            commanded_action_groups=commanded_action_groups,
            unscored_action_groups=unscored_action_groups,
            action_history_steps=action_history_steps,
            action_fps=action_fps,
            compute_mc_returns=compute_mc_returns,
            verify_composite_paths=verify_composite_paths,
            preselected_start_frames_by_dataset=preselected_start_frames_by_dataset,
            shared_array_directory=shared_array_directory,
            shared_array_minimum_free_bytes=shared_array_minimum_free_bytes,
            latent_prompt_frame_offsets=latent_prompt_frame_offsets,
            state_history_lag_seconds=state_history_lag_seconds,
            state_history_lag_rounding=state_history_lag_rounding,
            state_history_row_order=state_history_row_order,
        )
        # `max_num_demos` truncates `_episode_boundaries`; the reader's episode index always covers every episode.
        for ds_idx, handle in enumerate(self._handles):
            if sorted(handle.meta.episodes) != list(range(len(handle.episode_data_index["from"]))):
                raise ValueError(f"{self._datasets[ds_idx].name}: episode indices are not 0..N-1 in order")
        if self._action_chunk_mapping is not None:
            action_spec = self._action_chunk_mapping.target_spec
            gripper = next(group for group in action_spec.dimensions if group.name == "right_gripper")
            self._gripper_dims = np.zeros(action_spec.total_dim, dtype=bool)
            self._gripper_dims[gripper.start_idx : gripper.end_idx] = True

    def _state_action_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        base = super()._state_action_delta_timestamps(fps)
        offsets = {ACTION_COLUMN: base["action"]}
        if "observation.state" in base:
            offsets[STATE_COLUMN] = base["observation.state"]
        return offsets

    def _commanded_gripper_columns(self) -> tuple[str, ...]:
        return (ACTION_COLUMN,)

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        del features
        return () if self._rl_mode or self._achieved_actions else (STATE_COLUMN,)

    def _norm_stats_base_columns(self) -> tuple[str, ...]:
        return (STATE_COLUMN, ACTION_COLUMN)

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        robot = self._robots[ds_idx]
        return (
            tool_poses_to_single_arm(np.array(list(raw_episode[STATE_COLUMN]), dtype=np.float64), robot),
            tool_poses_to_single_arm(np.array(list(raw_episode[ACTION_COLUMN]), dtype=np.float64), robot),
        )

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        robot = self._robots[ds_idx]
        state = tool_poses_to_single_arm(np.asarray(lerobot_frame[STATE_COLUMN]), robot)
        action = tool_poses_to_single_arm(np.asarray(lerobot_frame[ACTION_COLUMN]), robot)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _resolve_prompt(self, lerobot_frame: dict[str, Any], ds_idx: int) -> str:
        """The episode's task text, rewritten in the mix's instruction style where the copy has a rewrite."""
        task = super()._resolve_prompt(lerobot_frame, ds_idx)
        return self._task_rewrites[ds_idx].get(task, task)

    def _sample_action_mask(self, ds_idx: int, local_idx: int) -> at.Bool[np.ndarray, " action_dim"]:
        """The dataset's mask, with the gripper cleared in episodes whose gripper action is not a real command."""
        mask = super()._sample_action_mask(ds_idx, local_idx)
        episode_position, _ = self._episode_for_frame(ds_idx, local_idx)
        if episode_position not in self._gripper_command_episodes[ds_idx]:
            mask[self._gripper_dims] = False
        return mask

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"] | None:
        """Drop every start whose window spans a row where the third-person camera moves (`DROPPED_ROW_FLAGS` of
        `meta/row_flags.npy`), and every start of an episode whose task text the instruction filters drop."""
        assert spec.root is not None
        flags = read_row_flags(spec.root)
        # The reader holds every episode of the copy, so its rows are the dataset's global row indices.
        if len(handle.hf_dataset) != len(flags):
            raise ValueError(f"{spec.name}: {len(handle.hf_dataset)} rows but {len(flags)} row flags")
        episode_starts, episode_ends = handle.episode_data_index["from"], handle.episode_data_index["to"]
        keep = self._starts_clear_of_flagged_rows(
            (flags & DROPPED_ROW_FLAGS) != 0, episode_starts, episode_ends, ds_idx
        )
        if self._instruction_filter_active:
            tasks = openneodata_umi.episode_tasks(spec.root)
            if len(tasks) != len(episode_starts):
                raise ValueError(f"{spec.name}: {len(tasks)} episode tasks for {len(episode_starts)} episodes")
            rewrites = self._task_rewrites[ds_idx]
            for start, end, task in zip(episode_starts, episode_ends, tasks, strict=True):
                if self._drops_instruction(rewrites.get(task, task)):
                    keep[int(start) : int(end)] = False
        logging.info("%s '%s': keeping %d/%d start frames", DATASET_NAME, spec.name, int(keep.sum()), len(keep))
        return keep
