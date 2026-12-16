"""LeRobot-format loader for the two-hand UMI part of NeoteAI's OpenNeoData (handheld grippers, one wrist camera each).

The release's `umi/` part is copied without its four tactile cameras to one root: a single LeRobot v3.0 dataset of
78,944 episodes at 30 fps, with cameras `left_wrist_view` and `right_wrist_view` (640x480 wide-angle views along each
gripper's jaws). Every camera stores exactly one frame per row, so frames are addressed by row position.

The release's `meta/episodes` lists the first episode of every data file under the previous file; lengths, row spans
and video routing are right. The copy's `meta/episodes` carries corrected data-file pointers (rewritten from the data
files' own `episode_index` columns) and keeps the release's originals under `meta/episodes_release/`; discovery
refuses a root without them, since the shared v3.0 reader routes episodes by those pointers.

`observation.state` and `action` (the next row's state) hold, per hand, left first, the position (m), the first two
columns of the rotation matrix (start frame from hand) and the jaw opening (m, 0 closed). Each hand's pose is recorded
relative to that hand's own pose when the recording started, so the two hands share no frame and neither has a known
gravity direction. The loader therefore hands out NaN poses, with only each hand's open fraction (`OPEN_WIDTH_M`) in
the 16D layout of the unified mappings (per arm `[grasp-point position (3), gripper-axes quaternion (4), open fraction
(1)]`). The data config reports the missing poses (`keeps_windows_without_actions`), and `TrainConfig` then rejects
models that read actions, values or state on it, apart from video models that read the gripper openings and hide
them where a sample has none.

Left out: every episode listed in the copy's `meta/frozen_camera_episodes.json` (discovery), in which a wrist camera
shows fewer than 15 new frames per second over the frames where its hand moves, so its video cannot back 30 Hz
actions; and every start of an episode whose task text the instruction filters drop (`_filter_global_index`). The
motionless-clip filter (`_build_static_clip_keep_mask`) measures each hand's motion in that hand's own start frame,
where displacements and turns are real even though the frame is unknown.
"""

from collections.abc import Sequence
import functools
import json
import logging
import os
from typing import Any, Literal

from etils import epath
import numpy as np
import pyarrow.fs as pa_fs
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.lerobot_dataset_gcs_utils import iter_bounded_map
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

CAMERA_KEYS: tuple[str, str] = ("left_wrist_view", "right_wrist_view")
DATASET_NAME = "OpenNeoData-UMI"
# Where the copy keeps the release's own episode metadata, whose data-file pointers are off by one episode.
RELEASE_EPISODES_DIR = "episodes_release"
# The copy's list of episodes whose wrist cameras fall below 15 new frames per second while their hand moves (moving:
# over 2 mm, 1 degree or 1 mm of jaw opening per row; new: mean gray difference from the previous frame above 0.5 at
# 160x120), as `{"rule": ..., "episodes": [...]}`.
FROZEN_CAMERA_EPISODES_FILE = "frozen_camera_episodes.json"

# The unified layout's width per arm pair: [grasp-point position (3), gripper-axes quaternion (4), opening (1)] x 2.
UNIFIED_DIM = 16
# Offsets of each hand's 10 values in `observation.state` and `action` (20), left hand first.
HAND_OFFSETS: dict[str, int] = {"left": 0, "right": 10}
# The jaw opening of a fully open gripper (m): the 99th percentile of both hands' openings over a 24-episode sample,
# at which the wrist cameras show the jaws wide apart (the largest recorded opening is 0.085 m).
OPEN_WIDTH_M = 0.075


def project_to_unified_16d(native: at.Float[np.ndarray, "*b 20"]) -> at.Float[np.ndarray, "*b 16"]:
    """States or actions in the unified 16D layout, left hand first: NaN poses and each hand's open fraction."""
    native = np.asarray(native, dtype=np.float64)
    unified = np.full((*native.shape[:-1], UNIFIED_DIM), np.nan, dtype=np.float32)
    for arm_index, side in enumerate(("left", "right")):
        opening = native[..., HAND_OFFSETS[side] + 9]
        unified[..., 8 * arm_index + 7] = np.clip(opening / OPEN_WIDTH_M, 0.0, 1.0)
    return unified


def hands_in_own_frames(native: at.Float[np.ndarray, "frames 20"]) -> at.Float[np.ndarray, "frames 16"]:
    """Each hand's pose in that hand's own start frame, in the unified 16D layout, for measuring motion only.

    Positions are the recorded hand origin's, not a grasp point's; the gripper axes are the hand axes. Neither matters
    for how far a hand moves or turns within one episode, which is all this is for.
    """
    native = np.asarray(native, dtype=np.float64)
    blocks = []
    for side in ("left", "right"):
        offset = HAND_OFFSETS[side]
        first_column, second_column = native[:, offset + 3 : offset + 6], native[:, offset + 6 : offset + 9]
        frame_from_hand = np.stack([first_column, second_column, np.cross(first_column, second_column)], axis=2)
        blocks += [
            native[:, offset : offset + 3],
            Rotation.from_matrix(frame_from_hand).as_quat(),
            np.clip(native[:, offset + 9 : offset + 10] / OPEN_WIDTH_M, 0.0, 1.0),
        ]
    return np.concatenate(blocks, axis=1).astype(np.float32)


def discover_openneodata_umi_specs(
    root: str, *, split: Literal["train", "val", "all"] = "all", weight: float = 1.0
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """The copy at `root` as one spec, with its split's episodes less those with a frozen wrist camera."""
    meta = epath.Path(os.path.expanduser(root)) / "meta"
    if not (meta / "info.json").is_file():
        raise FileNotFoundError(f"{root} has no meta/info.json")
    if not (meta / RELEASE_EPISODES_DIR).is_dir():
        raise FileNotFoundError(
            f"{root} has no meta/{RELEASE_EPISODES_DIR}: its meta/episodes still holds the release's data-file pointers, "
            "which list the first episode of every data file under the previous file. Correct them first."
        )
    frozen_camera_path = meta / FROZEN_CAMERA_EPISODES_FILE
    if not frozen_camera_path.is_file():
        raise FileNotFoundError(f"{root} has no meta/{FROZEN_CAMERA_EPISODES_FILE} listing its frozen-camera episodes")
    frozen_camera_episodes = set(json.loads(frozen_camera_path.read_text())["episodes"])
    num_episodes = lerobot_rl_dataset.read_num_episodes(root)
    if num_episodes is None:
        raise FileNotFoundError(f"{root} has no episode metadata")
    if not frozen_camera_episodes <= set(range(num_episodes)):
        raise ValueError(f"meta/{FROZEN_CAMERA_EPISODES_FILE} lists episodes outside the {num_episodes} of {root}")
    split_indices = (
        range(num_episodes) if split == "all" else lerobot_rl_dataset.split_episode_indices(num_episodes, split)
    )
    keep_indices = tuple(index for index in split_indices if index not in frozen_camera_episodes)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="openneodata_umi", repo_id=DATASET_NAME, weight=weight, root=root, keep_episode_indices=keep_indices
    )
    return lerobot_rl_dataset.normalize_spec_weights([spec])


@functools.cache
def _gcs_filesystem() -> pa_fs.GcsFileSystem:
    return pa_fs.GcsFileSystem()


def episode_tasks(root: str) -> list[str]:
    """Each episode's task text, by position in episode order (the release has one task per episode)."""
    files = sorted((epath.Path(os.path.expanduser(root)) / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{root} has no meta/episodes files")
    tasks_by_episode: dict[int, str] = {}
    for path in files:
        location = str(path)
        if location.startswith("gs://"):
            table = pq.read_table(
                location.removeprefix("gs://"), columns=["episode_index", "tasks"], filesystem=_gcs_filesystem()
            )
        else:
            table = pq.read_table(location, columns=["episode_index", "tasks"])
        for episode_index, tasks in zip(table["episode_index"].to_pylist(), table["tasks"].to_pylist(), strict=True):
            if len(tasks) != 1:
                raise ValueError(f"{root} episode {episode_index} has {len(tasks)} tasks, expected one")
            tasks_by_episode[int(episode_index)] = str(tasks[0])
    return [tasks_by_episode[index] for index in sorted(tasks_by_episode)]


class OpenNeoDataUmiLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """OpenNeoData two-hand UMI loader for video training: both wrist cameras, the episode's task text and each hand's
    gripper opening, with NaN poses."""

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
        logging.info("OpenNeoDataUmiLeRobotDataset: rl_mode=%s, num_datasets=%d", rl_mode, len(datasets))
        for spec in datasets:
            if spec.repo_id != DATASET_NAME:
                raise ValueError(f"{spec.repo_id} is not {DATASET_NAME}")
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

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        del features
        return () if self._rl_mode else ("observation.state",)

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        del ds_idx
        return (
            project_to_unified_16d(np.array(list(raw_episode["observation.state"]), dtype=np.float64)),
            project_to_unified_16d(np.array(list(raw_episode["action"]), dtype=np.float64)),
        )

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        state = project_to_unified_16d(np.asarray(lerobot_frame["observation.state"]))
        action = project_to_unified_16d(np.asarray(lerobot_frame["action"]))
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _build_static_clip_keep_mask(
        self,
        handle: Any,
        spec: lerobot_rl_dataset.LeRobotDatasetSpec,
        ds_idx: int,
        *,
        start_keep_mask: at.Bool[np.ndarray, " frames"] | None = None,
    ) -> at.Bool[np.ndarray, " frames"] | None:
        """Drop start frames whose whole action chunk is motionless, measuring each hand in its own start frame
        (`hands_in_own_frames`): the converted actions the base class measures have NaN poses. An episode in which
        `start_keep_mask` keeps no frame is not read."""
        if self._static_clip_filter is None or self._preselected_start_frames_by_dataset is not None:
            return None
        if self._action_chunk_mapping is None:
            raise ValueError(f"StaticClipFilter needs a unified action-space mapping, but '{spec.name}' has none.")
        action_space = self._action_chunk_mapping.target_spec
        mapped_target_spans = set(self._action_chunk_mapping.dimension_mapping.values())
        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        candidates = [
            (int(start), int(end), episode_position)
            for episode_position, (start, end) in enumerate(self._episode_boundaries[ds_idx])
            if (keep_episode_indices is None or episode_position in keep_episode_indices)
            and (start_keep_mask is None or start_keep_mask[int(start) : int(end)].any())
        ]
        keep = np.ones(len(handle.hf_dataset), dtype=bool)

        def read(candidate: tuple[int, int, int]) -> tuple[tuple[int, int, int], dict[str, np.ndarray]]:
            return candidate, handle.hf_dataset.read_episode_columns_uncached(candidate[2], ["action"])

        for (start, end, _), columns in iter_bounded_map(read, candidates, max_workers=32, window=128):
            motion = self._action_chunk_mapping.apply_mapping_np(
                hands_in_own_frames(np.array(list(columns["action"]), dtype=np.float64))
            )
            if motion.shape[0] != end - start:
                raise ValueError(f"{spec.name}: {motion.shape[0]} actions for a {end - start}-frame episode")
            keep[start:end] = lerobot_rl_dataset.static_clip_episode_keep(
                motion,
                action_space,
                self._static_clip_filter,
                self._action_chunk_size,
                mapped_target_spans=mapped_target_spans,
            )
        logging.info(
            "Static-clip filter '%s': dropping %d/%d frames as start frames (motionless action chunk).",
            spec.name,
            int((~keep).sum()),
            len(keep),
        )
        return keep

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"] | None:
        """Drop every start of an episode whose task text the instruction filters drop."""
        if not self._instruction_filter_active:
            return None
        if spec.root is None:
            raise ValueError(f"{spec.repo_id}: {DATASET_NAME} is read from a root")
        tasks = episode_tasks(spec.root)
        boundaries = self._episode_boundaries[ds_idx]
        num_episodes = len(handle.meta.episodes)
        if len(tasks) != num_episodes:
            raise ValueError(f"{spec.repo_id}: {len(tasks)} episode tasks for {num_episodes} episodes")
        keep = np.zeros(len(handle.hf_dataset), dtype=bool)
        # `max_num_demos` keeps a prefix of the episodes in sorted `episode_index` order, which is the order of `tasks`.
        for (start, end), task in zip(boundaries, tasks[: len(boundaries)], strict=True):
            keep[int(start) : int(end)] = not self._drops_instruction(task)
        logging.info("%s '%s': keeping %d/%d start frames", DATASET_NAME, spec.name, int(keep.sum()), len(keep))
        return keep
