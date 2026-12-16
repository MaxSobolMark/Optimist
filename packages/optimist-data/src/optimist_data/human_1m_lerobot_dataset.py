"""LeRobot-format loader for NVIDIA's Human-1M (people at a studio workbench, filmed from the head and both wrists).

The data is the slice of `nvidia/PhysicalAI-Human-1M-100K` recorded by the vendor whose rig has wrist cameras and whose
episodes carry timed steps: the release's LeRobot v3.0 shards copied unchanged, one dataset per shard at
`<root>/<batch>/<shard>/`, at 30 fps, with cameras `main` (the head camera's left image, 1280x720), `wrist_left` and
`wrist_right` (640x480). The copy adds one file per shard, `meta/tasks.parquet`, a copy of the release's
`meta/chunk_000/tasks.parquet` at the path LeRobot v3.0 readers expect. Every camera stores exactly one frame per row
at a constant 30 fps, so frames are addressed by row position like every other dataset's.

Video only. There is no robot: the release tracks 21 keypoints per hand, which this loader does not read. State and
actions are NaN, the data config reports that (`keeps_windows_without_actions`), and `TrainConfig` then rejects models
that read actions, values or state on it.

Left out (`_filter_global_index`):
  - every start whose read window (every image-view offset) sees the head camera move. The camera is on the person's
    head, so it is never as still as a robot's: a window is dropped when any axis of the camera's position ranges
    over more than `MAX_HEAD_POSITION_RANGE_M` or any component of its rotation over more than
    `MAX_HEAD_ROTATION_RANGE_RAD`, read from the release's own head-camera pose (`observation.state.camera_position`,
    `observation.state.camera_rotation`, in a z-up world frame that starts at the camera's first position). A frame
    without a valid pose drops every window that reads it;
  - episodes with fewer than `MIN_TIMED_STEPS` timed steps (`meta/chunk_*/subtasks.parquet`, not counting "[idle]"):
    their only segment repeats the episode's description;
  - episodes whose task text the instruction filters drop.
"""

from collections.abc import Sequence
import functools
import logging
import os
from typing import Any, Literal

from etils import epath
import numpy as np
import pandas as pd
import pyarrow.fs as pa_fs
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.lerobot_dataset_gcs_utils import iter_bounded_map
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

CAMERA_KEYS: tuple[str, str, str] = ("main", "wrist_left", "wrist_right")
BATCH_PREFIX = "batch_"
SHARD_PREFIX = "shard_"

HEAD_POSITION_COLUMN = "observation.state.camera_position"
HEAD_ROTATION_COLUMN = "observation.state.camera_rotation"
HEAD_POSE_COLUMNS: tuple[str, str] = (HEAD_POSITION_COLUMN, HEAD_ROTATION_COLUMN)

# A start is dropped when the head camera's position ranges over more than this along any world axis in its window.
MAX_HEAD_POSITION_RANGE_M = 0.05
# A start is dropped when any component of the head camera's rotation (as a rotation vector from the episode's first
# frame) ranges over more than this in its window.
MAX_HEAD_ROTATION_RANGE_RAD = float(np.radians(5.0))
# A stored quaternion further than this from unit length is not a pose.
MAX_QUATERNION_NORM_ERROR = 0.01

# Episodes with fewer timed steps than this carry no step text: one segment that repeats the episode's description.
MIN_TIMED_STEPS = 2
IDLE_STEP_TEXTS: tuple[str, ...] = ("[idle]", "idle")

# The unified layout's width per arm pair: [grasp-point position (3), gripper-axes quaternion (4), opening (1)] x 2.
UNIFIED_DIM = 16


def discover_human_1m_specs(
    root: str, *, split: Literal["train", "val", "all"] = "all", weight: float = 1.0
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """One spec per shard under `root` (`<root>/<batch>/<shard>/`); weights are normalized to sum to 1."""
    expanded_root = epath.Path(os.path.expanduser(root))
    if not expanded_root.is_dir():
        raise FileNotFoundError(f"Human-1M root does not exist: {expanded_root}")
    specs = []
    for batch in sorted(expanded_root.iterdir(), key=lambda path: path.name):
        if not batch.name.startswith(BATCH_PREFIX):
            continue
        for shard in sorted(batch.iterdir(), key=lambda path: path.name):
            if not shard.name.startswith(SHARD_PREFIX):
                continue
            if not (shard / "meta" / "info.json").is_file():
                raise FileNotFoundError(f"{shard} has no meta/info.json")
            keep_indices = None
            if split != "all":
                num_episodes = lerobot_rl_dataset.read_num_episodes(str(shard))
                if num_episodes is None:
                    raise FileNotFoundError(f"{shard} has no episode metadata")
                keep_indices = tuple(lerobot_rl_dataset.split_episode_indices(num_episodes, split))
                if not keep_indices:
                    continue
            repo_id = shard_repo_id(batch.name, shard.name)
            specs.append(
                lerobot_rl_dataset.LeRobotDatasetSpec(
                    name=f"human_1m/{repo_id}",
                    repo_id=repo_id,
                    weight=weight,
                    root=str(shard),
                    keep_episode_indices=keep_indices,
                )
            )
    if not specs:
        raise FileNotFoundError(f"no Human-1M shards under {expanded_root}")
    return lerobot_rl_dataset.normalize_spec_weights(specs)


def shard_repo_id(batch_name: str, shard_name: str) -> str:
    """A shard's dataset name, e.g. `batch_056f...__shard_03`; the step table names episodes by it."""
    if not batch_name.startswith(BATCH_PREFIX) or not shard_name.startswith(SHARD_PREFIX):
        raise ValueError(f"not a Human-1M batch and shard: {batch_name}, {shard_name}")
    return f"{batch_name}__{shard_name}"


@functools.cache
def _gcs_filesystem() -> pa_fs.GcsFileSystem:
    return pa_fs.GcsFileSystem()


def read_parquet(path: str | epath.Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """A local or `gs://` parquet file as a DataFrame; with `columns`, only those are fetched."""
    location = str(path)
    selected = list(columns) if columns is not None else None
    if location.startswith("gs://"):
        table = pq.read_table(location.removeprefix("gs://"), columns=selected, filesystem=_gcs_filesystem())
    else:
        table = pq.read_table(location, columns=selected)
    return table.to_pandas()


def read_shard_table(root: str, name: str) -> pd.DataFrame:
    """One of a shard's `meta/chunk_*/<name>.parquet` tables, its pandas index turned into a column."""
    paths = sorted((epath.Path(os.path.expanduser(root)) / "meta").glob(f"chunk_*/{name}.parquet"))
    if len(paths) != 1:
        raise FileNotFoundError(f"{root}: expected one meta/chunk_*/{name}.parquet, found {len(paths)}")
    return read_parquet(paths[0]).reset_index()


def timed_steps_by_episode(root: str) -> dict[int, list[tuple[float, float, str]]]:
    """Each episode's timed steps `(start seconds, end seconds, text)` in time order, without idle segments.

    Times count from the episode's first frame at the nominal frame rate.
    """
    subtasks = read_shard_table(root, "subtasks")
    is_idle = subtasks["subtask"].str.strip().str.lower().isin(IDLE_STEP_TEXTS)
    subtasks = subtasks.loc[~is_idle].sort_values(by=["episode_index", "timestamp_start", "timestamp_end"])
    steps: dict[int, list[tuple[float, float, str]]] = {}
    for episode_index, start, end, text in zip(
        subtasks["episode_index"],
        subtasks["timestamp_start"],
        subtasks["timestamp_end"],
        subtasks["subtask"],
        strict=True,
    ):
        steps.setdefault(int(episode_index), []).append((float(start), float(end), str(text).strip()))
    return steps


def task_texts(root: str) -> dict[int, str]:
    """The shard's episode descriptions by `task_index`."""
    tasks = read_shard_table(root, "tasks")
    return {int(task_index): str(task) for task, task_index in zip(tasks["task"], tasks["task_index"], strict=True)}


def head_still_start_mask(
    position: at.Float[np.ndarray, "frames 3"], rotation: at.Float[np.ndarray, "frames 4"], window: tuple[int, int]
) -> at.Bool[np.ndarray, " frames"]:
    """False for every frame whose window `[frame + window[0], frame + window[1]]` sees the head camera move more than
    the thresholds, or reads a frame without a valid pose."""
    lookback, lookahead = max(0, -window[0]), max(0, window[1])
    position = np.asarray(position, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    valid = np.isfinite(position).all(axis=1) & np.isfinite(rotation).all(axis=1)
    with np.errstate(invalid="ignore"):
        valid &= np.abs(np.linalg.norm(rotation, axis=1) - 1.0) < MAX_QUATERNION_NORM_ERROR
    signals = np.full((len(position), 6), np.nan)
    if valid.any():
        rotations = Rotation.from_quat(rotation[valid])
        signals[valid, :3] = position[valid]
        signals[valid, 3:] = (rotations[0].inv() * rotations).as_rotvec()
    limits = (MAX_HEAD_POSITION_RANGE_M,) * 3 + (MAX_HEAD_ROTATION_RANGE_RAD,) * 3
    keep = np.ones(len(position), dtype=bool)
    for axis, limit in enumerate(limits):
        ranges = lerobot_rl_dataset.window_range(signals[:, axis], lookback_frames=lookback, lookahead_frames=lookahead)
        # A NaN anywhere in a window makes its range NaN, which fails the comparison: a frame without a pose drops
        # the window.
        keep &= ranges <= limit
    return keep


class Human1mLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """Human-1M loader for video training: the three cameras and the episode's text, NaN state and actions, and no
    training example while the head camera moves."""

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
        logging.info("Human1mLeRobotDataset: rl_mode=%s, num_datasets=%d", rl_mode, len(datasets))
        for spec in datasets:
            if not spec.repo_id.startswith(BATCH_PREFIX) or f"__{SHARD_PREFIX}" not in spec.repo_id:
                raise ValueError(f"{spec.repo_id} is not a Human-1M shard name")
        self._window_lengths_by_fps: dict[float, tuple[int, int]] = {}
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

    def _state_action_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        # The release has no state or action column. The head-camera position is read over the action window only so
        # that the window exists; `_extract_state_and_actions` returns NaN rows of the base class's window lengths.
        base = super()._state_action_delta_timestamps(fps)
        self._window_lengths_by_fps[fps] = (len(base.get("observation.state", [])), len(base["action"]))
        return {HEAD_POSITION_COLUMN: base["action"]}

    def _norm_stats_base_columns(self) -> tuple[str, ...]:
        return (HEAD_POSITION_COLUMN,)

    def _may_lack_gripper_openings(self) -> bool:
        """People have no grippers: every sample's state is NaN."""
        return True

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        del ds_idx
        unknown = np.full((len(raw_episode[HEAD_POSITION_COLUMN]), UNIFIED_DIM), np.nan, dtype=np.float32)
        return unknown, unknown.copy()

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        del lerobot_frame
        num_state_rows, num_action_rows = self._window_lengths_by_fps[self._dataset_fps[ds_idx]]
        state_shape = (num_state_rows, UNIFIED_DIM) if num_state_rows > 1 else (UNIFIED_DIM,)
        state = np.full(state_shape, np.nan, dtype=np.float32)
        action = np.full((num_action_rows, UNIFIED_DIM), np.nan, dtype=np.float32)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"]:
        """Drop starts whose read window sees the head camera move, and every start of episodes with fewer than
        `MIN_TIMED_STEPS` timed steps or whose task text the instruction filters drop."""
        if spec.root is None:
            raise ValueError(f"{spec.repo_id}: Human-1M shards are read from a root")
        window = self._read_window(handle, ds_idx)
        steps = timed_steps_by_episode(spec.root)
        tasks = task_texts(spec.root) if self._instruction_filter_active else None
        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        keep = np.zeros(len(handle.hf_dataset), dtype=bool)
        episode_rows: dict[int, tuple[int, int]] = {}
        for index, (start, end) in enumerate(self._episode_boundaries[ds_idx]):
            if keep_episode_indices is not None and index not in keep_episode_indices:
                continue
            if len(steps.get(index, ())) < MIN_TIMED_STEPS:
                continue
            episode_rows[index] = (int(start), int(end))

        data_files = sorted((epath.Path(os.path.expanduser(spec.root)) / "data").glob("chunk-*/file-*.parquet"))
        if not data_files:
            raise FileNotFoundError(f"{spec.root} has no data files")

        def read_file(path: epath.Path) -> pd.DataFrame:
            return read_parquet(path, ["episode_index", "frame_index", "task_index", *HEAD_POSE_COLUMNS])

        # One pose table holds dozens of episodes: reading each table once, instead of once per episode, is what keeps
        # this to seconds per shard.
        seen_episodes: set[int] = set()
        for table in iter_bounded_map(read_file, data_files, max_workers=16, window=32):
            for episode_index, rows in table.groupby("episode_index", sort=False):
                if episode_index not in episode_rows:
                    continue
                start, end = episode_rows[int(episode_index)]
                if len(rows) != end - start or int(episode_index) in seen_episodes:
                    raise ValueError(
                        f"{spec.repo_id} episode {episode_index}: {len(rows)} rows, expected {end - start}"
                    )
                seen_episodes.add(int(episode_index))
                if tasks is not None:
                    (task_index,) = set(rows["task_index"].tolist())
                    if self._drops_instruction(tasks[int(task_index)]):
                        continue
                ordered = rows.sort_values(by="frame_index")
                position = np.stack(ordered[HEAD_POSITION_COLUMN].to_numpy()).astype(np.float64)
                rotation = np.stack(ordered[HEAD_ROTATION_COLUMN].to_numpy()).astype(np.float64)
                keep[start:end] = head_still_start_mask(position, rotation, window)
        missing = sorted(set(episode_rows) - seen_episodes)
        if missing:
            raise ValueError(
                f"{spec.repo_id}: {len(missing)} episodes have no rows in the pose tables, e.g. {missing[:3]}"
            )
        logging.info(
            "Human-1M '%s': keeping %d/%d start frames (window %s)", spec.name, int(keep.sum()), len(keep), window
        )
        return keep
