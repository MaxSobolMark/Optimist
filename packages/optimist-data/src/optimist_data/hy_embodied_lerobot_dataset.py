"""LeRobot-format loader for Tencent's Hy-Embodied-0.5-VLA-Data (two hand-held fingertip grippers and a fixed top camera).

The data is the release converted by `scripts/convert_hy_embodied_to_lerobot.py`: one LeRobot v2.1 dataset per
release table at `<root>/table_NNN/`, 30 fps, cameras `cam_high` (a fixed camera looking down at the table from
behind the operator), `cam_left_wrist` and `cam_right_wrist` (one on each gripper), all 240x424.

Poses. `observation.state` holds, per gripper (left first), its tracked pose from an optical motion-capture system and
its jaw travel: `[x, y, z, qx, qy, qz, qw, travel]`. Both grippers share one world frame: +x forward, +y left, +z up,
metres, the table about 0.5 m below the origin. In the gripper's own frame the approach direction is +z, +x points
to the gripper's left and +y up, so the gripper axes of "Gripper poses from robot models" in
`unified_state_action_spaces` are approach +z, jaw +x and up +y (`GRIPPER_AXES_IN_TRACKED_FRAME`), and the grasp
point sits at `GRASP_POINT_IN_TRACKED_FRAME` in that frame. The travel is the jaws' closing distance in millimetres,
0 fully open to `FULL_TRAVEL_MM` closed, so the open fraction is `1 - travel / FULL_TRAVEL_MM`. The release's `action`
column is the same travel, sometimes a row stale, so this loader reads neither it nor any command: the action is the
next frame's pose and opening, like every other dataset's achieved actions.

Each gripper is projected into the 16D layout of the unified mappings, per arm `[grasp-point position (3),
gripper-axes quaternion xyzw (4), gripper open fraction (1)]`, left first. Both grippers are placed in one recorded
frame, so their placement is recorded, not estimated.

Timing. The videos show the rows `VIDEO_DELAY_FRAMES` frame late: in the grippers' cameras the jaws move about one
frame (33 ms) after the jaw travel does, on both grippers and through whole episodes (measured on 228 gripper events
of table_021), so each sample's state and actions are read that many rows before its frame.

Left out (`_filter_global_index`): every start whose read window touches a frame where
  - a camera's JPEG did not decode (`observation.unreadable_frame`; the converter shows the previous frame there),
  - either gripper's pose is a placeholder (a quaternion far from unit length; the release opens some episodes with
    one all-zero row),
  - either gripper moves more than `MAX_POSE_STEP_M` or turns more than `MAX_ROTATION_STEP_RAD` to or from that frame
    (one row, 33 ms: a tracking jump, not motion),
every start of an episode in which any camera repeats more than `MAX_REPEATED_FRAME_FRACTION` of its frames (the
recording stalled), and every start on a frame whose task text the instruction filters drop. The top camera never
moves, so there is no camera-motion filter.
"""

from collections.abc import Callable, Sequence
import json
import logging
import os
from typing import Any, Literal

from etils import epath
import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.lerobot_dataset_gcs_utils import iter_bounded_map
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

CAMERA_KEYS: tuple[str, str, str] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
DATASET_NAME = "hy_embodied"
TABLE_PREFIX = "table_"

STATE_COLUMN = "observation.state"
UNREADABLE_FRAME_COLUMN = "observation.unreadable_frame"
WINDOW_COLUMNS: tuple[str, ...] = (STATE_COLUMN,)
# Per gripper in `observation.state`: position, quaternion xyzw, jaw travel.
STATE_WIDTH_PER_GRIPPER = 8
FULL_TRAVEL_MM = 90.0
# A stored quaternion further than this from unit length is a placeholder, not a pose.
MAX_QUATERNION_NORM_ERROR = 0.01
FPS = 30.0
VIDEO_DELAY_FRAMES = 1
# A gripper moving or turning farther than these between two rows (33 ms) is a tracking jump, not motion; hand speeds
# reach ~0.25 m/s (p99), ~1 cm per row.
MAX_POSE_STEP_M = 0.05
MAX_ROTATION_STEP_RAD = float(np.radians(30.0))
# An episode in which a camera repeats more than this share of its frames was recorded through a stall.
MAX_REPEATED_FRAME_FRACTION = 0.5

# Columns are the gripper's approach, jaw and up axes in the tracked frame (Tencent's "local forward, left, up").
GRIPPER_AXES_IN_TRACKED_FRAME: at.Float[np.ndarray, "3 3"] = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
)
# The grasp point (the centre between the finger pads) in the tracked frame, metres. The tracked point is the pinch
# point: fitted on 143 grasps and releases near the table, at tilts varying by 40 degrees, its height above each
# episode's table is most consistent at zero offset (within about 2 cm). The axes above are those of the
# `J_GRIPPER_TCP` frame of the device's URDF (`umi_description.zip`, attached to issue 2 of
# Tencent-Hunyuan/Hy-Embodied-0.5-VLA), whose `LINK_BASE` frame has its forward along +x instead, so the tracked pose is
# taken as the TCP pose. Tencent has not confirmed which of the two frames the tracked pose is.
GRASP_POINT_IN_TRACKED_FRAME: at.Float[np.ndarray, " 3"] = np.zeros(3)


def discover_hy_embodied_specs(
    root: str, *, split: Literal["train", "val", "all"] = "all", weight: float = 1.0
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """One spec per converted table under `root` (`<root>/table_NNN/`); weights are normalized to sum to 1."""
    expanded_root = epath.Path(os.path.expanduser(root))
    if not expanded_root.is_dir():
        raise FileNotFoundError(f"Hy-Embodied root does not exist: {expanded_root}")
    specs = []
    for table in sorted(expanded_root.iterdir(), key=lambda path: path.name):
        if not table.name.startswith(TABLE_PREFIX):
            continue
        if not (table / "meta" / "info.json").is_file() or not (table / "meta" / "episodes.jsonl").is_file():
            raise FileNotFoundError(f"{table} has no finalized meta/")
        keep_indices = None
        if split != "all":
            num_episodes = lerobot_rl_dataset.read_num_episodes(str(table))
            if num_episodes is None:
                raise FileNotFoundError(f"{table} has no episode metadata")
            keep_indices = tuple(lerobot_rl_dataset.split_episode_indices(num_episodes, split))
            if not keep_indices:
                continue
        specs.append(
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name=f"{DATASET_NAME}/{table.name}",
                repo_id=table.name,
                weight=weight,
                root=str(table),
                keep_episode_indices=keep_indices,
            )
        )
    if not specs:
        raise FileNotFoundError(f"no converted Hy-Embodied tables under {expanded_root}")
    return lerobot_rl_dataset.normalize_spec_weights(specs)


def project_to_unified_16d(state: at.Float[np.ndarray, "*b 16"]) -> at.Float[np.ndarray, "*b 16"]:
    """Tracked gripper poses and jaw travels as unified gripper poses, left gripper first.

    Rows whose quaternion is a placeholder come back NaN; the loader never starts a window on them.
    """
    leading_shape = np.shape(state)[:-1]
    count = int(np.prod(leading_shape, dtype=np.int64))
    rows = np.asarray(state, dtype=np.float64).reshape(count, 2 * STATE_WIDTH_PER_GRIPPER)
    blocks = []
    for gripper in range(2):
        values = rows[:, gripper * STATE_WIDTH_PER_GRIPPER : (gripper + 1) * STATE_WIDTH_PER_GRIPPER]
        position, quaternion, travel = values[:, :3], values[:, 3:7], values[:, 7:8]
        valid = np.abs(np.linalg.norm(quaternion, axis=1) - 1.0) <= MAX_QUATERNION_NORM_ERROR
        grasp_point = np.full((count, 3), np.nan)
        gripper_quaternion = np.full((count, 4), np.nan)
        if valid.any():
            tracked_in_world = Rotation.from_quat(quaternion[valid]).as_matrix()
            grasp_point[valid] = position[valid] + tracked_in_world @ GRASP_POINT_IN_TRACKED_FRAME
            gripper_quaternion[valid] = Rotation.from_matrix(tracked_in_world @ GRIPPER_AXES_IN_TRACKED_FRAME).as_quat()
        open_fraction = np.where(valid[:, None], 1.0 - travel / FULL_TRAVEL_MM, np.nan)
        blocks += [grasp_point, gripper_quaternion, open_fraction]
    return np.concatenate(blocks, axis=1).astype(np.float32).reshape(*leading_shape, 16)


def usable_frame_mask(
    state: at.Float[np.ndarray, "frames 16"], unreadable: at.Bool[np.ndarray, "frames cameras"]
) -> at.Bool[np.ndarray, " frames"]:
    """Frames whose every camera decoded and whose grippers both have a real pose that neither jumps to nor from the
    next row."""
    projected = project_to_unified_16d(state)
    usable = np.isfinite(projected).all(axis=1) & ~np.asarray(unreadable, dtype=bool).any(axis=1)
    rows = np.asarray(state, dtype=np.float64)
    for gripper in range(2):
        values = rows[:, gripper * STATE_WIDTH_PER_GRIPPER : (gripper + 1) * STATE_WIDTH_PER_GRIPPER]
        quaternions = values[:, 3:7]
        posed = np.abs(np.linalg.norm(quaternions, axis=1) - 1.0) <= MAX_QUATERNION_NORM_ERROR
        # A placeholder row's position is not a pose either, so the step into or out of it is not a jump; the
        # placeholder itself is already unusable.
        both_posed = posed[:-1] & posed[1:]
        moves = np.zeros(len(rows) - 1)
        turns = np.zeros(len(rows) - 1)
        moves[both_posed] = np.linalg.norm(np.diff(values[:, :3], axis=0)[both_posed], axis=1)
        if both_posed.any():
            first = Rotation.from_quat(quaternions[:-1][both_posed])
            second = Rotation.from_quat(quaternions[1:][both_posed])
            turns[both_posed] = (first.inv() * second).magnitude()
        jumps = (moves > MAX_POSE_STEP_M) | (turns > MAX_ROTATION_STEP_RAD)
        usable[:-1] &= ~jumps
        usable[1:] &= ~jumps
    return usable


def stalled_episodes(root: str) -> frozenset[int]:
    """Episodes of a converted table in which any camera repeats more than `MAX_REPEATED_FRAME_FRACTION` of its frames,
    from the table's `meta/episodes.jsonl`."""
    lines = (epath.Path(os.path.expanduser(root)) / "meta" / "episodes.jsonl").read_text().splitlines()
    stalled = set()
    for episode in map(json.loads, filter(None, lines)):
        if max(episode["repeated_frames"].values()) > MAX_REPEATED_FRAME_FRACTION * episode["length"]:
            stalled.add(int(episode["episode_index"]))
    return frozenset(stalled)


def window_start_mask(
    usable: at.Bool[np.ndarray, " frames"], oldest_offset: int, newest_offset: int
) -> at.Bool[np.ndarray, " frames"]:
    """True for every start whose frames `start + oldest_offset .. start + newest_offset`, clamped to the episode, are
    all usable."""
    num_frames = len(usable)
    starts = np.arange(num_frames)
    first = np.clip(starts + oldest_offset, 0, num_frames - 1)
    last = np.clip(starts + newest_offset, 0, num_frames - 1)
    bad_before = np.concatenate([[0], np.cumsum(~usable)])
    return bad_before[last + 1] - bad_before[first] == 0


def task_texts(root: str) -> dict[int, str]:
    """The release's per-frame task labels by `task_index`, from the table's `meta/tasks.jsonl`."""
    lines = (epath.Path(os.path.expanduser(root)) / "meta" / "tasks.jsonl").read_text().splitlines()
    return {int(task["task_index"]): str(task["task"]) for task in map(json.loads, lines) if task}


class HyEmbodiedLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """Hy-Embodied loader: unified gripper poses from the tracked poses, next-frame poses as actions, and only windows
    whose cameras all decoded and whose grippers have real poses.

    The release records no command, so with `commanded_action_groups` (which a joint mix with commanded grippers hands
    every sub-dataset) the commanded gripper of each step is the next frame's measured opening, the one the achieved
    chunk holds, as for every frame of an episode but its first (whose window clamps to the first row, so its command
    is the second row's opening). Such a target has no lead over the fingers, and stops at an object that the fingers
    close on; a mix that must not train on that marks the dataset's gripper groups unscored
    (`JointLeRobotSubSpec.unscored_action_groups`).
    """

    _commanded_action_offset_frames = 1
    _read_window_tolerance_frames = 1e-6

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
        logging.info("HyEmbodiedLeRobotDataset: rl_mode=%s, num_datasets=%d", rl_mode, len(datasets))
        for spec in datasets:
            if not spec.repo_id.startswith(TABLE_PREFIX):
                raise ValueError(f"{spec.repo_id} is not a converted Hy-Embodied table")
        self._window_offsets_by_fps: dict[float, tuple[list[float], list[float], list[float]]] = {}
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
        # State and action both come from `observation.state`: the state at the base class's state offsets, the action
        # (the next frame's pose) at its action offsets plus one frame. One column takes one offset list, so the column
        # is read at the union and `_extract_state_and_actions` splits it.
        base = super()._state_action_delta_timestamps(fps)
        state_offsets = base.get("observation.state", [0.0])
        action_offsets = [offset + self._commanded_action_offset_frames / fps for offset in base["action"]]
        union = sorted({round(offset, 9) for offset in state_offsets + action_offsets})
        self._window_offsets_by_fps[fps] = (union, state_offsets, action_offsets)
        return dict.fromkeys(WINDOW_COLUMNS, union)

    def _window_rows(self, fps: float) -> tuple[at.Int[np.ndarray, " state"], at.Int[np.ndarray, " action"]]:
        union, state_offsets, action_offsets = self._window_offsets_by_fps[fps]
        union_array = np.asarray(union)

        def rows(offsets: list[float]) -> np.ndarray:
            indices = np.searchsorted(union_array, np.round(offsets, 9))
            assert np.allclose(union_array[indices], offsets, atol=1e-6)
            return indices

        return rows(state_offsets), rows(action_offsets)

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        del features
        return WINDOW_COLUMNS

    def _norm_stats_base_columns(self) -> tuple[str, ...]:
        return WINDOW_COLUMNS

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        del ds_idx
        state = project_to_unified_16d(np.array(list(raw_episode[STATE_COLUMN]), dtype=np.float64))
        next_rows = np.minimum(np.arange(len(state)) + self._commanded_action_offset_frames, len(state) - 1)
        return state, state[next_rows]

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        projected = project_to_unified_16d(np.asarray(lerobot_frame[STATE_COLUMN]))
        state_rows, action_rows = self._window_rows(self._dataset_fps[ds_idx])
        state = projected[state_rows] if len(state_rows) > 1 else projected[state_rows[0]]
        return self._transition_from_projected_windows(state, projected[action_rows], ds_idx=ds_idx)

    def _video_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> Callable[[int], float]:
        del spec
        return lambda episode_index: VIDEO_DELAY_FRAMES / FPS

    def _read_window_offsets(self, handle: Any, fps: float) -> list[float]:
        # Use the union of measured states and next-frame actions before accounting for video delay.
        del handle
        return list(self._window_offsets_by_fps[fps][0])

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"]:
        """Drop every start whose read window touches an undecodable camera frame or a gripper without a real or with a
        jumping pose, every start of a stalled episode, and every start on a frame whose task text the instruction
        filters drop."""
        if spec.root is None:
            raise ValueError(f"{spec.repo_id}: Hy-Embodied is read from a root")
        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        oldest_offset, newest_offset = self._read_window(handle, ds_idx)
        # A sample's state and actions are read `VIDEO_DELAY_FRAMES` rows before its frame.
        oldest_offset -= VIDEO_DELAY_FRAMES
        stalled = stalled_episodes(spec.root)
        keep = np.zeros(len(handle.hf_dataset), dtype=bool)
        candidates = [
            (index, int(start), int(end))
            for index, (start, end) in enumerate(self._episode_boundaries[ds_idx])
            if (keep_episode_indices is None or index in keep_episode_indices) and index not in stalled
        ]
        tasks = task_texts(spec.root) if self._instruction_filter_active else None

        def read(candidate: tuple[int, int, int]) -> tuple[tuple[int, int, int], dict[str, np.ndarray]]:
            columns = [STATE_COLUMN, UNREADABLE_FRAME_COLUMN, "task_index"]
            return candidate, handle.hf_dataset.read_episode_columns_uncached(candidate[0], columns)

        for (index, start, end), raw_columns in iter_bounded_map(read, candidates, max_workers=32, window=128):
            state = np.array(list(raw_columns[STATE_COLUMN]), dtype=np.float64)
            unreadable = np.array(list(raw_columns[UNREADABLE_FRAME_COLUMN]), dtype=bool)
            if len(state) != end - start or len(unreadable) != end - start:
                raise ValueError(f"{spec.repo_id} episode {index}: {len(state)} rows for {end - start} frames")
            episode_keep = window_start_mask(usable_frame_mask(state, unreadable), oldest_offset, newest_offset)
            if tasks is not None:
                task_indices = np.array(list(raw_columns["task_index"]))
                episode_keep &= np.array([not self._drops_instruction(tasks[int(t)]) for t in task_indices])
            keep[start:end] = episode_keep
        logging.info("Hy-Embodied '%s': keeping %d/%d start frames", spec.name, int(keep.sum()), len(keep))
        return keep
