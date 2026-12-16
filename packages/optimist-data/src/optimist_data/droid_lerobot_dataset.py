"""LeRobot-format loader for DROID (Franka Panda and FR3 arms with a Robotiq 2F-85), from our converted copy of
NVIDIA's Cosmos3-DROID success split.

The converted copy (`droid_single`) keeps Cosmos3-DROID's data files and videos (640x360) and adds:
- a `head` camera: per episode, whichever of the two tripod-mounted exterior cameras shows the gripper more (by the
  episode's calibration; always exterior camera 1 for the CLVR and RAD labs, whose calibrations are wrong), and the
  `wrist` camera;
- `meta/row_step_times_s.npy`: every row's recorded control-step time (seconds since its episode's first step), from
  DROID's raw `trajectory.h5`; Cosmos stamps rows at 15 fps, but the robot logged them at 13.9-14.3 Hz;
- `meta/row_flags.npy`: rows that follow a recording pause over 0.25 s (bit 0), rows where a camera's capture time does
  not increase (bit 1), and rows of episodes the raw files cannot place (bit 2);
- `control_rate_bin_hz` in `meta/episodes`: each episode's median control rate rounded to 0.1 Hz.

Each sample's instruction is one of the episode's (up to three) crowd-sourced variants, drawn at random, leaving out
"No action" and fragments; episodes without any keep an empty instruction. Episodes in `meta/excluded_episodes.json`
are left out, and start frames outside DROID's published idle trimming (`meta/keep_ranges.parquet`) are dropped.

Discovery makes one spec per rate bin, read at that rate (`LeRobotDatasetSpec.row_rate_hz`), so video frames are timed
to within 0.35% of their recorded times; action windows are resampled from the rows' recorded step times. Start frames
whose window spans a flagged row are dropped, and unplaced episodes are left out.

Poses: `observation.state.cartesian_position` is the measured flange position (m) and extrinsic "xyz" Euler angles in
the robot base frame; `action.cartesian_position` the commanded one. Grippers are Robotiq positions with 0 open and 1
closed; `action.gripper_position` is the command, which leads the measured position. The loader emits the 8D single-arm
layout (`SINGLE_ARM_EEF_QUAT_SPEC`): grasp point, gripper axes as an xyzw quaternion (`DROID_*` constants in
`unified_state_action_spaces`), and the open fraction. The arm fills the unified right slot; the left arm is absent.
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
import pandas as pd
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

CAMERA_KEYS: tuple[str, str] = ("head", "wrist")
DATASET_NAME = "DROID"
ROW_STEP_TIMES_FILE = "row_step_times_s.npy"
ROW_FLAGS_FILE = "row_flags.npy"
RATE_BIN_COLUMN = "control_rate_bin_hz"
STATE_COLUMNS: tuple[str, str] = ("observation.state.cartesian_position", "observation.state.gripper_position")
ACTION_COLUMNS: tuple[str, str] = ("action.cartesian_position", "action.gripper_position")
# Episodes left out after the quality scan, as `{"rule": ..., "episodes": {episode index: reason}}`.
EXCLUDED_EPISODES_FILE = "excluded_episodes.json"
# DROID's published idle trimming per episode (KarlP's keep ranges): `episode_index`, `keep_first_row` and
# `keep_end_row` (exclusive); start frames outside an episode's range are dropped.
KEEP_RANGES_FILE = "keep_ranges.parquet"
# A start frame is dropped when its window spans a row with any of these flags: a recording pause (bit 0), a camera
# clock running backwards (bit 1), an unplaced episode (bit 2), or the head camera moving (bit 3).
DROPPED_ROW_FLAGS = 0b1111
# Separator of an episode's instruction variants in the task text, and the variants left out when sampling one.
INSTRUCTION_SEPARATOR = " | "
NO_ACTION_INSTRUCTION = "no action"
MIN_INSTRUCTION_WORDS = 3


def flange_poses_to_single_arm(
    cartesian_position: at.Float[np.ndarray, "*b 6"],
    gripper_position: at.Float[np.ndarray, "*b 1"] | at.Float[np.ndarray, "*b"],
) -> at.Float[np.ndarray, "*b 8"]:
    """Flange poses (xyz, extrinsic "xyz" Euler angles) and Robotiq positions (0 open) in the 8D single-arm layout.

    The copy stores the one-element gripper position as a scalar per row, so `gripper_position` may also come without
    its trailing axis.
    """
    cartesian_position = np.asarray(cartesian_position, dtype=np.float64)
    pose_count = math.prod(cartesian_position.shape[:-1])
    gripper_position = np.reshape(gripper_position, (*cartesian_position.shape[:-1], 1))
    base_from_flange = Rotation.from_euler("xyz", cartesian_position[..., 3:6].reshape(pose_count, 3)).as_matrix()
    base_from_flange = base_from_flange.reshape(*cartesian_position.shape[:-1], 3, 3)
    grasp_point = cartesian_position[..., :3] + base_from_flange @ np.asarray(
        state_action_spaces.DROID_GRASP_POINT_IN_FLANGE
    )
    base_from_gripper = base_from_flange @ np.asarray(state_action_spaces.DROID_GRIPPER_AXES_IN_FLANGE)
    quaternion = Rotation.from_matrix(base_from_gripper.reshape(pose_count, 3, 3)).as_quat()
    quaternion = quaternion.reshape(*cartesian_position.shape[:-1], 4)
    open_fraction = 1.0 - np.clip(np.asarray(gripper_position, dtype=np.float64), 0.0, 1.0)
    return np.concatenate([grasp_point, quaternion, open_fraction], axis=-1).astype(np.float32)


def _meta_path(root: str, name: str) -> epath.Path:
    return epath.Path(os.path.expanduser(root)) / "meta" / name


@functools.cache
def _row_arrays(root: str) -> tuple[at.Float[np.ndarray, " rows"], at.UInt8[np.ndarray, " rows"]]:
    """The copy's per-row step times and flags, indexed by the dataset's global row `index`."""
    arrays = []
    for name in (ROW_STEP_TIMES_FILE, ROW_FLAGS_FILE):
        path = _meta_path(root, name)
        if not path.is_file():
            raise FileNotFoundError(f"{root} has no meta/{name}; it is not the converted DROID copy")
        arrays.append(np.load(io.BytesIO(path.read_bytes())))
    step_times, flags = arrays
    if step_times.shape != flags.shape:
        raise ValueError(f"{root}: {step_times.shape} row times but {flags.shape} row flags")
    return step_times, flags


def _episode_table(root: str) -> pd.DataFrame:
    files = sorted(_meta_path(root, "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{root} has no meta/episodes files")
    columns = ["episode_index", "dataset_from_index", RATE_BIN_COLUMN]
    table = pd.concat([pd.read_parquet(io.BytesIO(path.read_bytes()), columns=columns) for path in files])
    return table.sort_values("episode_index").reset_index(drop=True)


def usable_instructions(task: str) -> list[str]:
    """An episode's instruction variants less "No action" and fragments of fewer than `MIN_INSTRUCTION_WORDS` words."""
    variants = [variant.strip() for variant in task.split(INSTRUCTION_SEPARATOR)]
    return [
        variant
        for variant in variants
        if variant.lower().rstrip(".") != NO_ACTION_INSTRUCTION and len(variant.split()) >= MIN_INSTRUCTION_WORDS
    ]


def _excluded_episodes(root: str) -> frozenset[int]:
    path = _meta_path(root, EXCLUDED_EPISODES_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"{root} has no meta/{EXCLUDED_EPISODES_FILE}")
    return frozenset(int(index) for index in json.loads(path.read_text())["episodes"])


@functools.cache
def _keep_ranges(root: str) -> dict[int, tuple[int, int]]:
    """Each trimmed episode's (first kept row, end row exclusive), relative to the episode's first row."""
    path = _meta_path(root, KEEP_RANGES_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"{root} has no meta/{KEEP_RANGES_FILE}")
    table = pd.read_parquet(io.BytesIO(path.read_bytes()), columns=["episode_index", "keep_first_row", "keep_end_row"])
    return {
        int(index): (int(first), int(end))
        for index, first, end in zip(table.episode_index, table.keep_first_row, table.keep_end_row, strict=True)
    }


def discover_droid_specs(
    root: str, *, split: Literal["train", "val", "all"] = "all", weight: float = 1.0
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """The converted copy at `root` as one spec per control-rate bin, each read at its bin's rate, with the split's
    placed episodes."""
    _, flags = _row_arrays(root)
    episodes = _episode_table(root)
    num_episodes = len(episodes)
    if episodes.episode_index.tolist() != list(range(num_episodes)):
        raise ValueError(f"{root}: meta/episodes does not list episodes 0..{num_episodes - 1} in order")
    unplaced = {
        int(index)
        for index, start in zip(episodes.episode_index, episodes.dataset_from_index, strict=True)
        if flags[int(start)] & 0b100
    }
    excluded = _excluded_episodes(root)
    _keep_ranges(root)
    split_indices = (
        set(range(num_episodes) if split == "all" else lerobot_rl_dataset.split_episode_indices(num_episodes, split))
        - excluded
    )
    specs = []
    for rate_hz, group in episodes.groupby(RATE_BIN_COLUMN):
        keep = tuple(int(index) for index in group.episode_index if index in split_indices and index not in unplaced)
        if keep:
            specs.append(
                lerobot_rl_dataset.LeRobotDatasetSpec(
                    name=f"droid_{rate_hz:.1f}hz",
                    repo_id=DATASET_NAME,
                    weight=weight * len(keep),
                    root=root,
                    keep_episode_indices=keep,
                    row_rate_hz=float(rate_hz),
                )
            )
    logging.info(
        "DROID: %d placed episodes in %d rate bins (%d unplaced)",
        sum(len(spec.keep_episode_indices or ()) for spec in specs),
        len(specs),
        len(unplaced),
    )
    return lerobot_rl_dataset.normalize_spec_weights(specs)


class DroidLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """DROID loader: the head (chosen exterior) and wrist cameras and the arm's grasp-point poses, timed by the robot's
    recorded control steps."""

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
        logging.info("DroidLeRobotDataset: rl_mode=%s, num_datasets=%d", rl_mode, len(datasets))
        for spec in datasets:
            if spec.repo_id != DATASET_NAME:
                raise ValueError(f"{spec.repo_id} is not {DATASET_NAME}")
            if spec.root is None or spec.row_rate_hz is None:
                raise ValueError(f"{spec.name}: DROID specs come from `discover_droid_specs` (a root and a row rate)")
        if achieved_actions is False:
            raise ValueError("DROID is read with achieved_actions: its chunks are the measured poses it reached.")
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

    def _state_action_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        base = super()._state_action_delta_timestamps(fps)
        offsets = dict.fromkeys(ACTION_COLUMNS, base["action"])
        if "observation.state" in base:
            offsets.update(dict.fromkeys(STATE_COLUMNS, base["observation.state"]))
        return offsets

    def _commanded_gripper_columns(self) -> tuple[str, ...]:
        return ACTION_COLUMNS

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        del features
        return ("index",)

    def _norm_stats_base_columns(self) -> tuple[str, ...]:
        return (*STATE_COLUMNS, *ACTION_COLUMNS)

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        del ds_idx
        columns = {
            column: np.array(list(raw_episode[column]), dtype=np.float64)
            for column in (*STATE_COLUMNS, *ACTION_COLUMNS)
        }
        return (
            flange_poses_to_single_arm(*(columns[column] for column in STATE_COLUMNS)),
            flange_poses_to_single_arm(*(columns[column] for column in ACTION_COLUMNS)),
        )

    def _window_row_times(self, ds_idx: int, row_index: int, num_rows: int) -> at.Float[np.ndarray, " num_rows"]:
        """Recorded times, relative to row `row_index`, of the `num_rows` rows from the windows' first row on.

        The gather clamps rows outside the episode to its first or last row; those rows are timed one row period of
        the spec's rate apart beyond the episode's first or last recorded time, as rows without recorded times are.
        """
        step_times, _ = _row_arrays(self._datasets[ds_idx].root)
        fps = self._dataset_fps[ds_idx]
        episode_position, episode_start = self._episode_for_frame(ds_idx, row_index)
        episode_end = int(self._episode_boundaries[ds_idx][episode_position, 1])
        first_row = row_index - self._num_native_history_frames(fps)
        rows = np.arange(first_row, first_row + num_rows)
        episode_rows = np.clip(rows, episode_start, episode_end - 1)
        times = step_times[episode_rows] + (rows - episode_rows) / fps - step_times[row_index]
        if not np.all(np.isfinite(times)):
            raise ValueError(f"DROID row {row_index}: the window reaches rows without recorded times")
        return times

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        state = flange_poses_to_single_arm(*(np.asarray(lerobot_frame[column]) for column in STATE_COLUMNS))
        action = flange_poses_to_single_arm(*(np.asarray(lerobot_frame[column]) for column in ACTION_COLUMNS))
        num_rows = max(len(state) if state.ndim == 2 else 1, len(action))
        window_row_times = self._window_row_times(ds_idx, int(lerobot_frame["index"]), num_rows)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx, window_row_times=window_row_times)

    def _assemble_frame(
        self, lerobot_frame: dict[str, Any], ds_idx: int, local_idx: int, *, trajectory_mode: bool = False
    ) -> dict:
        """The base frame; `trajectory_mode` pins the instruction variant to the episode's first, so validation reads
        the same prompt on every run."""
        if trajectory_mode:
            variants = usable_instructions(super()._resolve_prompt(lerobot_frame, ds_idx))
            lerobot_frame["droid_prompt"] = variants[0] if variants else ""
        return super()._assemble_frame(lerobot_frame, ds_idx, local_idx, trajectory_mode=trajectory_mode)

    def _resolve_prompt(self, lerobot_frame: dict[str, Any], ds_idx: int) -> str:
        """One of the episode's instruction variants, drawn uniformly per sample (`usable_instructions`) or pinned by
        `_assemble_frame`; "" when the episode has none. The choice is kept on the frame so its per-latent prompts
        agree."""
        if "droid_prompt" not in lerobot_frame:
            variants = usable_instructions(super()._resolve_prompt(lerobot_frame, ds_idx))
            lerobot_frame["droid_prompt"] = variants[np.random.randint(len(variants))] if variants else ""
        return lerobot_frame["droid_prompt"]

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"] | None:
        """Drop every start frame whose window spans a flagged row (a recording pause, a camera clock running
        backwards, an unplaced episode, the head camera moving) or that lies outside its episode's keep range."""
        assert spec.root is not None
        _, flags = _row_arrays(spec.root)
        # The reader holds every episode of the copy, so its rows are the dataset's global row indices.
        if len(handle.hf_dataset) != len(flags):
            raise ValueError(f"{spec.name}: {len(handle.hf_dataset)} rows but {len(flags)} row flags")
        episode_starts = np.asarray(handle.episode_data_index["from"], dtype=np.int64)
        episode_ends = np.asarray(handle.episode_data_index["to"], dtype=np.int64)
        keep = self._starts_clear_of_flagged_rows(
            (flags & DROPPED_ROW_FLAGS) != 0, episode_starts, episode_ends, ds_idx
        )
        # DROID's published idle trimming: starts before an episode's first kept row or from its end row on are
        # dropped (an empty range drops the episode); episodes without a range keep every start.
        for episode_index, (keep_first, keep_end) in _keep_ranges(spec.root).items():
            episode_start, episode_end = int(episode_starts[episode_index]), int(episode_ends[episode_index])
            keep[episode_start : min(episode_start + keep_first, episode_end)] = False
            keep[max(episode_start + keep_end, episode_start) : episode_end] = False
        logging.info(
            "DROID '%s': keeping %d/%d start frames (in the keep range, no flagged rows in the window)",
            spec.name,
            int(keep.sum()),
            len(keep),
        )
        return keep
