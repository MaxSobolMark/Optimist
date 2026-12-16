"""LeRobot-format loader for Simple AI's HiFi-UMI-2K (two hand-worn grippers tracked from a head-mounted stereo rig).

The release is copied unchanged, without the head rig's right image and the hands' upward cameras, to one root whose
398 parts (`chunk-XXXX/part-0000`) are each a LeRobot v3.0 dataset at 25 fps, with cameras `head_main` (the head rig's
left image), `left_hand_down` and `right_hand_down` (each hand's fisheye looking along the jaws). Each part becomes one
spec.

Poses. `observation.state` holds, per hand, the fingertip frame's position (m), the first two rows of its rotation
matrix (world from hand) and the gripper's opening angle (rad), right hand first. All of a recording's poses share one
gravity-aligned world frame whose axes, measured from reaching, lifting, pushing and pulling motions, are +x the
operator's right, +y backward and +z down; `WORLD_TO_SHARED` turns it into the REP-103 frame of the unified mappings
(+x forward, +y left, +z up). Its origin is wherever the recording started, so positions are comparable within a
recording, not across recordings. The hand frame is Simple AI's (origin at the fingertips, +x along the fingers, +y
left, +z out of the back of the hand); the jaws open sideways, along y (with the hand palm-down the gripper lies flat and
opens left to right in the head video), so the gripper axes of "Gripper poses from robot models" in
`unified_state_action_spaces` are approach +x, jaw +y and up +z (`GRIPPER_AXES_IN_HAND`). The opening
angle is 0 with the jaws shut; the open fraction divides it by `OPEN_ANGLE_RAD`. `action` is the next row's state.

Gripper axes (`gripper_axes`, an open choice). The unified convention puts a gripper's up axis toward its wrist camera,
and the training views are the palm-side `*_hand_down` fisheyes. The vendor's figures of the hand frame put +z out of
the back of the hand, on the side of the marker cube and the `hand_up` camera, which is away from `hand_down`. Read
literally, the vendor frame is the unified one turned half a revolution about the approach axis, so with "vendor" (the
default, `GRIPPER_AXES_IN_HAND`) the relative poses and the projected gravity of this dataset carry the opposite sign in
their jaw and up components to those of the YAM rigs when they share a run, and its actions
are targeted in the same turned frame. "toward_wrist_camera" turns the vendor axes by `diag(1, -1, -1)` to make them
agree. No `hand_down` frame has been checked against the poses, so the evidence is the figures alone and the default
stays the vendor axes until it is. The choice changes the gripper quaternions and nothing else: positions and openings
stay, and so does the angle between two rows' orientations, which the start filters measure, so the eligibility
signature does not depend on it.

Each hand is projected into the 16D layout of the unified mappings, per arm `[grasp-point position (3), gripper-axes
quaternion xyzw (4), gripper open fraction (1)]`, left hand first. Both hands are placed in one frame by the recording,
so the arms' placement is recorded, not estimated.

Left out (`_filter_global_index`):
- every start whose read window, state history included, touches a row the release marks invalid (`valid.frame` false,
  or any `observation.state_valid` entry false), a head-tracking jump (both hands moving more than
  `HEAD_TRACKING_JUMP_M` between two rows: both are located relative to the head, so a jump of the head estimate moves
  them together, 5-16 cm in one frame) or a relative-pose jump (the two tips' separation vector stepping more than
  `RELATIVE_JUMP_M`, which a jump of the head estimate alone leaves unchanged);
- every start of an episode filed on the wrong hands, whose left-filed hand is on the operator's left in fewer than
  `MIN_LEFT_ON_LEFT_SHARE` of its valid rows (`hands_filed_swapped`). The episode is dropped rather than exchanged
  hand for hand, which would also have to exchange the two wrist views;
- every start on a frame whose task text the instruction filters drop.

Relative-pose features read both hands' poses together, so a kept window's projected state must be finite: a non-finite
value raises, naming the part and the episode.
"""

from collections.abc import Sequence
import io
import logging
import os
from typing import Any, Literal, get_args

from etils import epath
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.lerobot_dataset_gcs_utils import iter_bounded_map
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

CAMERA_KEYS: tuple[str, str, str] = ("head_main", "left_hand_down", "right_hand_down")
DATASET_NAME = "HiFi-UMI-2K"
PART_GLOB = "chunk-*/part-*"

# Offsets of each hand's 10 values in `observation.state` and `action` (20), right hand first.
HAND_OFFSETS: dict[str, int] = {"right": 0, "left": 10}
# The opening angle of a fully open gripper (rad): the 99th percentile of both hands' angles, at which the downward
# hand cameras show the jaws wide apart.
OPEN_ANGLE_RAD = 0.56
VALIDITY_COLUMNS: tuple[str, str] = ("valid.frame", "observation.state_valid")
# Both hands moving farther than this between two rows (40 ms) at once is a jump of the head estimate, not motion.
HEAD_TRACKING_JUMP_M = 0.05
# The two tips' separation vector (left tip minus right tip) stepping farther than this between two rows is a jump of
# the hands' relative pose: a shared jump of the head estimate leaves it unchanged, so the head-tracking test misses it,
# and the release's validity flags do not mark it. Measured over 27 of the 398 parts (31,873 episodes, 12.8M frames):
# 277 such steps, in 65 episodes.
RELATIVE_JUMP_M = 0.05
# Below this share of an episode's valid rows with the left-filed hand on the operator's left, the recording filed the
# two devices on the wrong hands throughout: 73 of the 31,873 measured episodes (0.23%). Another 337 sit between 0.1
# and 0.5, which fits real hand crossings, so a crossed left arm stays the left arm.
MIN_LEFT_ON_LEFT_SHARE = 0.1

# Rows are the shared frame's forward, left and up axes in the release's world frame (+x right, +y back, +z down).
WORLD_TO_SHARED: at.Float[np.ndarray, "3 3"] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# Columns are the gripper's approach, jaw and up axes in the hand frame (+x along the fingers, +y left, +z up).
GRIPPER_AXES_IN_HAND: at.Float[np.ndarray, "3 3"] = np.eye(3)
# The same columns with the jaw and up axes reversed (a half revolution about the approach axis), so that up points
# toward the palm-side wrist camera instead of out of the back of the hand.
GRIPPER_AXES_TOWARD_WRIST_CAMERA_IN_HAND: at.Float[np.ndarray, "3 3"] = np.diag([1.0, -1.0, -1.0])
# Which of the two sets of gripper axes the loader emits; see the module docstring.
GripperAxes = Literal["vendor", "toward_wrist_camera"]


def gripper_axes_in_hand(gripper_axes: GripperAxes) -> at.Float[np.ndarray, "3 3"]:
    """The columns (approach, jaw, up) of the gripper axes in the hand frame under the named convention."""
    if gripper_axes == "vendor":
        return GRIPPER_AXES_IN_HAND
    if gripper_axes == "toward_wrist_camera":
        return GRIPPER_AXES_TOWARD_WRIST_CAMERA_IN_HAND
    raise ValueError(f"gripper_axes must be one of {get_args(GripperAxes)}, got {gripper_axes!r}.")


def discover_hifi_umi_specs(
    root: str, *, split: Literal["train", "val", "all"] = "all", weight: float = 1.0
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """One spec per part under `root`, each with its split's episodes."""
    base = epath.Path(os.path.expanduser(root))
    parts = sorted(base.glob(PART_GLOB))
    if not parts:
        raise FileNotFoundError(f"no HiFi-UMI-2K parts under {base}")
    specs = []
    for part in parts:
        if not (part / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"{part} has no meta/info.json")
        keep_indices = None
        if split != "all":
            num_episodes = lerobot_rl_dataset.read_num_episodes(str(part))
            if num_episodes is None:
                raise FileNotFoundError(f"{part} has no episode metadata")
            keep_indices = tuple(lerobot_rl_dataset.split_episode_indices(num_episodes, split))
        name = f"{part.parent.name}/{part.name}"
        specs.append(
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name=f"hifi_umi/{name}",
                repo_id=f"{DATASET_NAME}/{name}",
                weight=weight,
                root=str(part),
                keep_episode_indices=keep_indices,
            )
        )
    return lerobot_rl_dataset.normalize_spec_weights(specs)


def project_to_unified_16d(
    native: at.Float[np.ndarray, "*b 20"], gripper_axes: GripperAxes = "vendor"
) -> at.Float[np.ndarray, "*b 16"]:
    """States or actions as unified gripper poses, left hand first, with the gripper axes of `gripper_axes`."""
    axes_in_hand = gripper_axes_in_hand(gripper_axes)
    native = np.asarray(native, dtype=np.float64)
    leading_shape = native.shape[:-1]
    flat = native.reshape(int(np.prod(leading_shape, dtype=np.int64)), 20)
    blocks = []
    for side in ("left", "right"):
        offset = HAND_OFFSETS[side]
        first_row, second_row = flat[:, offset + 3 : offset + 6], flat[:, offset + 6 : offset + 9]
        hand_in_world = np.stack([first_row, second_row, np.cross(first_row, second_row)], axis=1)
        gripper_axes_in_shared = WORLD_TO_SHARED @ hand_in_world @ axes_in_hand
        blocks += [
            flat[:, offset : offset + 3] @ WORLD_TO_SHARED.T,
            Rotation.from_matrix(gripper_axes_in_shared).as_quat(),
            np.clip(flat[:, offset + 9 : offset + 10] / OPEN_ANGLE_RAD, 0.0, 1.0),
        ]
    return np.concatenate(blocks, axis=1).astype(np.float32).reshape(*leading_shape, 16)


def task_texts(root: str) -> dict[int, str]:
    """The release's task texts by `task_index`, from `meta/tasks.parquet`."""
    # The whole file is read first: pyarrow reports a gs:// file object as closed when it opens it itself.
    tasks = pd.read_parquet(io.BytesIO((epath.Path(os.path.expanduser(root)) / "meta" / "tasks.parquet").read_bytes()))
    return {int(task_index): str(task) for task, task_index in tasks["task_index"].items()}


def _rows_on_either_side(step_is_jump: at.Bool[np.ndarray, " steps"]) -> at.Bool[np.ndarray, " frames"]:
    """The rows (one more than the steps between them) that bound a step flagged as a jump."""
    rows = np.zeros(len(step_is_jump) + 1, dtype=bool)
    rows[:-1] |= step_is_jump
    rows[1:] |= step_is_jump
    return rows


def head_tracking_jump_rows(state: at.Float[np.ndarray, "frames 20"]) -> at.Bool[np.ndarray, " frames"]:
    """Rows on either side of a step in which both hands move more than `HEAD_TRACKING_JUMP_M`."""
    state = np.asarray(state, dtype=np.float64)
    steps = [np.linalg.norm(np.diff(state[:, offset : offset + 3], axis=0), axis=1) for offset in HAND_OFFSETS.values()]
    return _rows_on_either_side((steps[0] > HEAD_TRACKING_JUMP_M) & (steps[1] > HEAD_TRACKING_JUMP_M))


def tip_separation(state: at.Float[np.ndarray, "frames 20"]) -> at.Float[np.ndarray, "frames 3"]:
    """The left tip's position minus the right tip's, in the release's world frame."""
    positions = {side: state[:, offset : offset + 3] for side, offset in HAND_OFFSETS.items()}
    return positions["left"] - positions["right"]


def relative_jump_rows(state: at.Float[np.ndarray, "frames 20"]) -> at.Bool[np.ndarray, " frames"]:
    """Rows on either side of a step in which the two tips' separation vector changes by more than
    `RELATIVE_JUMP_M`."""
    separation_steps = np.diff(tip_separation(np.asarray(state, dtype=np.float64)), axis=0)
    return _rows_on_either_side(np.linalg.norm(separation_steps, axis=1) > RELATIVE_JUMP_M)


def hands_filed_swapped(state: at.Float[np.ndarray, "frames 20"], valid: at.Bool[np.ndarray, " frames"]) -> bool:
    """Whether the recording filed the two devices on the wrong hands.

    That is when the left-filed hand is on the operator's left in fewer than `MIN_LEFT_ON_LEFT_SHARE` of the `valid`
    rows. A recording without a single valid row counts as swapped: nothing in it can be placed.
    """
    if not valid.any():
        return True
    separation_in_shared_frame = tip_separation(np.asarray(state, dtype=np.float64)[valid]) @ WORLD_TO_SHARED.T
    left_is_on_the_left = separation_in_shared_frame[:, 1] > 0.0
    return float(np.mean(left_is_on_the_left)) < MIN_LEFT_ON_LEFT_SHARE


def valid_window_start_mask(
    valid: at.Bool[np.ndarray, " frames"], oldest_offset: int, newest_offset: int
) -> at.Bool[np.ndarray, " frames"]:
    """True for every start whose rows `start + oldest_offset .. start + newest_offset`, clamped to the episode, are
    all valid."""
    num_frames = len(valid)
    starts = np.arange(num_frames)
    first = np.clip(starts + oldest_offset, 0, num_frames - 1)
    last = np.clip(starts + newest_offset, 0, num_frames - 1)
    invalid_before = np.concatenate([[0], np.cumsum(~valid)])
    return invalid_before[last + 1] - invalid_before[first] == 0


class HifiUmiLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """HiFi-UMI-2K loader: unified gripper poses from the hand poses, and only windows of rows the release marks
    valid."""

    _read_window_tolerance_frames = 1e-6

    # A loader assembled without running `__init__` (tests) emits the vendor axes.
    _gripper_axes: GripperAxes = "vendor"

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
        gripper_axes: GripperAxes = "vendor",
    ):
        logging.info("HifiUmiLeRobotDataset: rl_mode=%s, num_datasets=%d", rl_mode, len(datasets))
        for spec in datasets:
            if not spec.repo_id.startswith(f"{DATASET_NAME}/"):
                raise ValueError(f"{spec.repo_id} is not a HiFi-UMI-2K part")
        gripper_axes_in_hand(gripper_axes)
        # Set before the base constructor, whose start-frame filters can project episodes through `_convert_episode`.
        self._gripper_axes = gripper_axes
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

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        del features
        return () if self._rl_mode else ("observation.state",)

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        del ds_idx
        state = project_to_unified_16d(
            np.array(list(raw_episode["observation.state"]), dtype=np.float64), self._gripper_axes
        )
        action = project_to_unified_16d(np.array(list(raw_episode["action"]), dtype=np.float64), self._gripper_axes)
        return state, action

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        state = project_to_unified_16d(np.asarray(lerobot_frame["observation.state"]), self._gripper_axes)
        non_finite_rows = np.flatnonzero(~np.isfinite(np.atleast_2d(state)).all(axis=-1))
        if non_finite_rows.size:
            raise ValueError(
                f"{self._datasets[ds_idx].repo_id} episode {int(lerobot_frame['episode_index'])}: rows "
                f"{non_finite_rows.tolist()} of the projected state window are not finite, and the relative-pose "
                "features of the experts have no handling for that."
            )
        action = project_to_unified_16d(np.asarray(lerobot_frame["action"]), self._gripper_axes)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"]:
        """Drop every start whose read window touches a row the release marks invalid, a head-tracking jump or a
        relative-pose jump, every start of an episode filed on the wrong hands, and every start on a frame whose task
        text the instruction filters drop."""
        if spec.root is None:
            raise ValueError(f"{spec.repo_id}: HiFi-UMI-2K is read from a root")
        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        oldest_offset, newest_offset = self._read_window(handle, ds_idx)
        tasks = task_texts(spec.root) if self._instruction_filter_active else None
        keep = np.zeros(len(handle.hf_dataset), dtype=bool)
        candidates = [
            (index, int(start), int(end))
            for index, (start, end) in enumerate(self._episode_boundaries[ds_idx])
            if keep_episode_indices is None or index in keep_episode_indices
        ]
        columns_read = [*VALIDITY_COLUMNS, "observation.state", "task_index"]

        def read(candidate: tuple[int, int, int]) -> tuple[tuple[int, int, int], dict[str, np.ndarray]]:
            return candidate, handle.hf_dataset.read_episode_columns_uncached(candidate[0], columns_read)

        num_swapped_episodes = 0
        for (_, start, end), columns in iter_bounded_map(read, candidates, max_workers=32, window=128):
            state = np.array(list(columns["observation.state"]), dtype=np.float64)
            every_entry_valid = np.array(list(columns["observation.state_valid"]), dtype=bool).all(axis=1)
            valid_in_release = np.asarray(columns["valid.frame"], dtype=bool).reshape(end - start) & every_entry_valid
            valid = valid_in_release & ~head_tracking_jump_rows(state) & ~relative_jump_rows(state)
            episode_keep = valid_window_start_mask(valid, oldest_offset, newest_offset)
            if hands_filed_swapped(state, valid_in_release):
                episode_keep[:] = False
                num_swapped_episodes += 1
            if tasks is not None:
                task_indices = np.asarray(columns["task_index"]).reshape(end - start)
                episode_keep &= np.array([not self._drops_instruction(tasks[int(t)]) for t in task_indices])
            keep[start:end] = episode_keep
        logging.info(
            "HiFi-UMI-2K '%s': keeping %d/%d start frames, %d episodes filed on the wrong hands dropped",
            spec.name,
            int(keep.sum()),
            len(keep),
            num_swapped_episodes,
        )
        return keep
