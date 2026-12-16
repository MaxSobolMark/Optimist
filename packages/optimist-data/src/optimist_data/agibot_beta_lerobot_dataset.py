"""LeRobot v3.0 loader for AgiBot World Beta (3-camera variant).

AgiBot-Beta is converted to LeRobot v3.0 (many episodes packed per data/video file) with a
*structured* state/action schema: per-part columns such as ``observation.states.end.position``
rather than AgiBot-2026's single flat ``observation.state`` vector + ``field_descriptions``.
This loader assembles Beta's 16D state / 22D source-action layout by concatenating those columns,
then maps it into the model's 16D state / 20D action space. The unified-space
mapping is Beta-specific (``AGIBOT_BETA_*_TO_BIMANUAL_*``), not shared with AgiBot-2026:
Beta is the AgiBot G1 robot and records EEF poses already in the canonical REP-103 world frame
(identity world-frame position/orientation corrections), whereas AgiBot-2026 (G2) needed an axis
swap. Beta's left gripper-body convention and gripper encodings also require distinct corrections.

Canonical assembly:

  State (16D, arms only):  end.position(2x3 -> 6) | end.orientation(2x4 -> 8) |
                           effector[left](1) | effector[right](1)
  Action (22D): end.position(6) | end.orientation(8) | effector[left](1) | effector[right](1) |
                robot.velocity(2 -> zero-pad to 6)

The action's effector commands are the commanded gripper column (`_commanded_gripper_columns`), read
``COMMANDED_GRIPPER_DELAY_SECONDS`` before each frame (see that constant) unless the dataset spec sets its own
`commanded_action_delay_s`.

Conventions: paired columns are shape ``[2, ...]`` with index 0 = left arm, index 1 = right
arm. The gripper ``effector.position`` is encoded differently in state and action. The state
column is a servo position in millimetres where larger values mean a more closed gripper
(~34.6 open to ~122.2 closed), while the action column is normalized to [0, 1] with 0 = open
and 1 = close. The two unified mappings (``AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D`` /
``AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D``) carry the matching per-encoding ``scalar_affine``
so both land on canonical [0, 1], 1 = open. ``head`` / ``joint`` / ``waist`` columns, and the
mobile base's absolute pose
(``robot.position`` / ``robot.orientation``, nuisance world-odometry), lie outside the
end-effector parameterisation and are dropped from the state (as in 2026); the model observes the
base only via the action's ``robot.velocity``. The 2->6 zero-pad of ``robot.velocity`` mirrors
2026's per-leaf padding of the canonical 6 base-velocity slots.

The recorded ``end`` poses are the link7 flanges; the assemblers move them to the gripper's grasp point
and axes with the G1 model's constants (``agibot_g1_kinematics.gripper_poses_from_link7``).

Reading the v3 on-disk format (episode->file routing, in-file frame offsets) is handled in
``lerobot_dataset_gcs_utils`` and is orthogonal to this schema layer.

Rewards / dones
---------------
AgiBot-Beta's parquet has no reward/termination columns. In ``rl_mode`` they are synthesized
from each episode's ``action_config`` subtask segments, mirroring the AgiBot-World loader:

  reward[t] = 1.0 iff `t` is the last frame of a segment with a non-empty ``action_text``
  (``end_frame`` is exclusive and episode-local; clamped to the episode); 0 otherwise.
  done[t]   = (reward[t] == 1.0).

MC returns therefore restart at every subtask boundary.
Frames after an episode's final segment have no future terminal and are not used as start or trajectory frames,
unless BC mode turns off ``drop_frames_without_future_terminal_label``.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
import contextlib
import dataclasses
import hashlib
import io
import json
import logging
import os
import re
import tempfile
from typing import Any, ClassVar, Literal
import zipfile

from etils import epath
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

import optimist_core.agibot_g1_kinematics as _agibot_g1_kinematics
import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.agibot_world_lerobot_dataset import base_yaw
from optimist_data.agibot_world_lerobot_dataset import future_terminal_keep_mask
from optimist_data.agibot_world_lerobot_dataset import segment_chunk_rl_fields
from optimist_data.agibot_world_lerobot_dataset import widest_joint_range
from optimist_data.agibot_world_lerobot_dataset import window_contains_done
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

AGIBOT_BETA_CAMERA_KEYS: tuple[str, str, str] = ("head", "hand_left", "hand_right")

# Structured per-part columns assembled into the canonical layout. Comments give each
# column's per-frame shape (paired arms are [2, per_arm_dim], index 0 = left, 1 = right).
_STATE_END_POSITION = "observation.states.end.position"  # [2, 3]
_STATE_END_ORIENTATION = "observation.states.end.orientation"  # [2, 4]
_STATE_EFFECTOR = "observation.states.effector.position"  # [2] gripper servo position (mm)
STATE_COLUMNS: tuple[str, ...] = (
    _STATE_END_POSITION,
    _STATE_END_ORIENTATION,
    _STATE_EFFECTOR,
)

_ACTION_END_POSITION = "actions.end.position"  # [2, 3]
_ACTION_END_ORIENTATION = "actions.end.orientation"  # [2, 4]
_ACTION_EFFECTOR = "actions.effector.position"  # [2]
_ACTION_ROBOT_VELOCITY = "actions.robot.velocity"  # [2] -> zero-padded to 6
ACTION_COLUMNS: tuple[str, ...] = (
    _ACTION_END_POSITION,
    _ACTION_END_ORIENTATION,
    _ACTION_EFFECTOR,
    _ACTION_ROBOT_VELOCITY,
)

# Canonical action reserves 6 base-velocity slots; Beta records only linear x/y (2).
_ROBOT_VELOCITY_CANONICAL_DIM = 6

# Beta's commanded gripper switches about 1.5 s before the fingers move: over 1,349 command switches in 200 episodes
# the measured gripper (and the video) crossed the midpoint of its travel a median 1.49 s later [1.15, 1.85 s at the
# 10th/90th percentiles], for closing and opening alike, where the other datasets measured the same way lag by
# 30-120 ms. Each frame's gripper action is therefore the command recorded this long (rounded to whole frames) before
# it, so its switches land with the fingers' motion; frames within the delay of the episode start take the episode's
# first command. A spec that sets `commanded_action_delay_s` replaces this delay (the data configs of the joint
# datasets measure their own, see `DataConfigFactory.commanded_action_delay_seconds`).
COMMANDED_GRIPPER_DELAY_SECONDS = 1.4

# Raw torso, head, and base pose columns, read by the camera-motion filter (absent from the canonical
# action and state).
_ACTION_WAIST_POSITION = "actions.waist.position"  # [2] torso pitch (rad) and lift (m)
_ACTION_HEAD_POSITION = "actions.head.position"  # head joint angles (rad)
_STATE_WAIST_POSITION = "observation.states.waist.position"  # [2] measured torso pitch (rad) and lift (m)
_STATE_HEAD_POSITION = "observation.states.head.position"  # measured head joint angles (rad)
_STATE_ROBOT_POSITION = "observation.states.robot.position"  # [3] measured base position (m)
_STATE_ROBOT_ORIENTATION = "observation.states.robot.orientation"  # [4] measured base orientation (xyzw)
# Every column the camera-motion filter reads.
_CAMERA_MOTION_COLUMNS: tuple[str, ...] = (
    _ACTION_ROBOT_VELOCITY,
    _ACTION_WAIST_POSITION,
    _ACTION_HEAD_POSITION,
    _STATE_WAIST_POSITION,
    _STATE_HEAD_POSITION,
    _STATE_ROBOT_POSITION,
    _STATE_ROBOT_ORIENTATION,
)
# The logged end-effector positions the filter's height-spike check reads besides, when it is on.
_END_HEIGHT_SPIKE_COLUMNS: tuple[str, ...] = (_STATE_END_POSITION, _ACTION_END_POSITION)
# The torso's lift is the second column of its position (the first is its pitch).
_WAIST_LIFT_COLUMN = 1
# The z axis of a logged end-effector position, which points up.
_END_HEIGHT_AXIS = 2

# AgiBot's recorded `end` poses are the link7 flange: forward kinematics of the recorded arm and torso joints
# through the published G1 model reproduces them to micrometres (`agibot_g1_kinematics_test`). Each is moved to
# the gripper's grasp point and turned to the gripper's own axes with that model's constants, so no joint
# columns are read (the training repack omits them).

# Every Beta task in the training mix was recorded with AgiBot's black Changingtek gripper, which
# genie_sim models as `G1_120s` (its meshes are `crt_120s`); AgiBot's task sheet lists the remaining
# Beta tasks, which use dexterous hands, separately, and those were never converted.
BETA_GRIPPER_MODEL: _agibot_g1_kinematics.GripperModel = "120s"


# Bump when the cached mask's meaning changes, so stale archives are ignored rather than trusted.
_CAMERA_MOTION_CACHE_VERSION = "v4"


def _camera_motion_cache_root() -> str:
    """Directory holding cached camera-motion keep masks.

    Defaults to host-local storage rather than the pod's shared cache: every host computes the same
    masks, so a shared root would take 64 identical copies of every archive over the network for one
    surviving file.
    """
    return os.path.expanduser(
        os.environ.get("OPTIMIST_AGIBOT_BETA_CACHE_DIR", "~/.cache/optimist/agibot_beta_precompute")
    )


def _camera_motion_cache_path(
    spec: lerobot_rl_dataset.LeRobotDatasetSpec,
    camera_motion_filter: AgiBotBetaCameraMotionFilter,
    *,
    window_frames: int,
    num_frames: int,
) -> str | None:
    """Cache path pinned to every input the mask depends on, or None for a spec with no root."""
    if spec.root is None:
        return None
    identity = {
        "repo_id": spec.repo_id,
        "root": os.path.expanduser(spec.root),
        "filter": camera_motion_filter.identity_fields(),
        "window_frames": window_frames,
        "num_frames": num_frames,
        "keep_episode_indices": None if spec.keep_episode_indices is None else list(spec.keep_episode_indices),
    }
    digest = hashlib.sha1(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    return os.path.join(
        _camera_motion_cache_root(),
        f"agibot_beta_camera_motion_{digest}_{_CAMERA_MOTION_CACHE_VERSION}.npz",
    )


def _try_load_camera_motion_cache(path: str | None, num_frames: int) -> at.Bool[np.ndarray, " frames"] | None:
    """Return the cached mask, or None when the cache is absent, unreadable, or the wrong shape."""
    if path is None or not os.path.exists(path):
        return None
    try:
        with np.load(path) as archive:
            keep = archive["keep"]
    # A truncated or otherwise malformed archive surfaces as ValueError from numpy's own parsing,
    # so a damaged cache degrades to a recompute rather than failing dataset construction.
    except (zipfile.BadZipFile, EOFError, OSError, KeyError, ValueError) as exc:
        logging.warning("AgiBot-Beta camera-motion cache at %s is unreadable (%s); recomputing.", path, exc)
        return None
    if keep.dtype != np.bool_ or keep.shape != (num_frames,):
        return None
    return keep


def _save_camera_motion_cache(path: str | None, keep: at.Bool[np.ndarray, " frames"]) -> None:
    """Publish one complete cache archive."""
    if path is None or os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Every host of a pod computes and writes this same mask, so publish by rename: a concurrent
    # reader sees either no file or a complete one, never a half-written archive.
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), suffix=".tmp", delete=False) as temporary:
        temporary_path = temporary.name
    try:
        with open(temporary_path, "wb") as archive:
            np.savez_compressed(archive, keep=keep)
        os.replace(temporary_path, path)
    except OSError as exc:
        logging.warning("Could not publish AgiBot-Beta camera-motion cache at %s (%s).", path, exc)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary_path)


@dataclasses.dataclass(frozen=True)
class AgiBotBetaCameraMotionFilter:
    """Thresholds for dropping Beta start frames whose predicted horizon contains camera egomotion.

    Beta is the AgiBot G1 robot; its head camera moves via the mobile base, the torso, and the head
    joints. None of these appears in the base-free 20D action space, so a start frame is dropped if,
    anywhere within ``window_seconds`` ahead, any of them moves past its threshold. The commanded
    base velocity (``actions.robot.velocity``, forward and yaw) is compared per component against
    ``base_linear_velocity_threshold``. Commands read zero while the base is still moving in some
    episodes, so the measured base pose is bounded as well: ``base_position_range_threshold`` bounds
    the largest per-axis range (max - min over the window, in metres) of
    ``observation.states.robot.position`` and ``base_yaw_range_threshold`` the range of the yaw (rad)
    from ``observation.states.robot.orientation``. ``waist_position_range_threshold`` and
    ``head_position_range_threshold`` bound the per-joint range of the torso and head joints, applied
    to both the commanded (``actions.*``) and the measured (``observation.states.*``) positions. The
    head's full-episode range stayed below 0.006 rad in the Beta episodes surveyed, so its check
    rarely fires; it catches any episode where the head does move. Other loaders ignore this filter.
    Thresholds and ``window_seconds`` must be non-negative.

    Two opt-in checks handle logged glitches that are not camera motion. In some tasks the torso's lift
    (the second torso joint) jumps 0.1-0.4 m for one to three frames, in the commanded and measured
    positions alike, while the head camera does not move, so the lift's range check would drop every window
    touching the spike. ``lift_median_filter_frames`` (odd; 1 is off) replaces the lift, before its range is
    checked, by its sliding median over that many frames, which removes spikes lasting up to half that many
    frames and keeps a smooth lift movement, so a real torso movement still drops its windows. The same
    glitches appear in the logged end-effector heights, where a spike of a few frames is a corrupted pose.
    ``end_height_spike_threshold_meters`` (``None`` is off) drops every start frame whose window holds a frame at
    which either arm's logged height, measured or commanded, departs from its own sliding median over
    ``end_height_spike_median_frames`` (odd) frames by more than the threshold; a median of seven frames
    ignores a spike of up to three frames and leaves a smooth arm movement alone. The window is the one of the
    camera-motion checks, ``history_seconds`` back and ``window_seconds`` ahead.
    """

    base_linear_velocity_threshold: float
    waist_position_range_threshold: float
    window_seconds: float
    head_position_range_threshold: float = 0.05
    base_position_range_threshold: float = 0.02
    base_yaw_range_threshold: float = 0.01
    # Escalate any threshold-crossing commanded base-velocity frame, or a full-episode base pose,
    # torso, or head joint range over its threshold, to a whole-episode drop.
    drop_episode_on_any_camera_motion: bool = False
    # Extends every check backwards by this many seconds so a history-conditioned model's observed
    # frames are covered as well as the predicted ones.
    history_seconds: float = 0.0
    # Left out of the dataset cache key and of `identity_fields` at their defaults, which switch them off, so
    # filters that do not use them keep their cache entries, start masks and eligibility sidecars.
    lift_median_filter_frames: int = dataclasses.field(default=1, metadata={"dataset_cache_key": "omit_if_default"})
    end_height_spike_threshold_meters: float | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    end_height_spike_median_frames: int = dataclasses.field(
        default=7, metadata={"dataset_cache_key": "omit_if_default"}
    )

    def __post_init__(self) -> None:
        for name in ("lift_median_filter_frames", "end_height_spike_median_frames"):
            median_frames = getattr(self, name)
            if median_frames < 1 or median_frames % 2 == 0:
                raise ValueError(f"{name} must be a positive odd number of frames, got {median_frames}.")
        threshold = self.end_height_spike_threshold_meters
        if threshold is not None and threshold <= 0:
            raise ValueError(f"end_height_spike_threshold_meters must be positive or None, got {threshold}.")

    def identity_fields(self) -> dict[str, Any]:
        """The fields the start-mask cache and the shard-eligibility signature name the filter by.

        A field marked `omit_if_default` is left out while it holds its default, so a filter that leaves the opt-in
        checks off is named as it was before they existed.
        """
        return {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
            if field.metadata.get("dataset_cache_key") != "omit_if_default"
            or getattr(self, field.name) != field.default
        }


def _with_median_filtered_lift(
    waist_position: at.Float[np.ndarray, "frames 2"], median_frames: int
) -> at.Float[np.ndarray, "frames 2"]:
    """`waist_position` with its lift column replaced by its sliding median, the episode's edges repeated."""
    smoothed = waist_position.copy()
    smoothed[:, _WAIST_LIFT_COLUMN] = median_filter(
        waist_position[:, _WAIST_LIFT_COLUMN], size=median_frames, mode="nearest"
    )
    return smoothed


def _end_height_spike_frames(
    end_position: at.Float[np.ndarray, "frames 2 3"], *, threshold_meters: float, median_frames: int
) -> at.Bool[np.ndarray, " frames"]:
    """Frames at which either arm's height departs from its own sliding median by more than the threshold."""
    heights = end_position[:, :, _END_HEIGHT_AXIS]
    smoothed_heights = median_filter(heights, size=(median_frames, 1), mode="nearest")
    return (np.abs(heights - smoothed_heights) > threshold_meters).any(axis=1)


def camera_motion_episode_keep(
    base_velocity: at.Float[np.ndarray, "frames 2"],
    waist_position: at.Float[np.ndarray, "frames 2"],
    head_position: at.Float[np.ndarray, "frames head_joints"],
    camera_motion_filter: AgiBotBetaCameraMotionFilter,
    window_frames: int,
    history_frames: int = 0,
    *,
    measured_waist_position: at.Float[np.ndarray, "frames 2"],
    measured_head_position: at.Float[np.ndarray, "frames head_joints"],
    measured_base_position: at.Float[np.ndarray, "frames 3"],
    measured_base_orientation: at.Float[np.ndarray, "frames 4"],
    measured_end_position: at.Float[np.ndarray, "frames 2 3"] | None = None,
    commanded_end_position: at.Float[np.ndarray, "frames 2 3"] | None = None,
) -> at.Bool[np.ndarray, " frames"]:
    """Return which start frames have no base, torso, or head egomotion in the history and prediction window.

    A frame is dropped (False) if the mobile base's largest absolute commanded velocity component
    exceeds the base threshold anywhere in the window, the measured base position's or yaw's range
    over the window exceeds its threshold, or the commanded or measured torso's or head's
    per-joint range over the window exceeds the waist or head threshold. Each window covers
    ``[t - history_frames, t + window_frames]`` inclusive, clamped to the episode; both extents must be
    non-negative. The second axes of ``base_velocity``, ``waist_position``, and ``head_position``
    contain Beta's forward and yaw base-velocity commands, two torso joint positions, and head joint
    positions, respectively; the ``measured_*`` arrays hold the matching measured joints, the base
    position, and the xyzw base orientation.

    With ``lift_median_filter_frames`` above 1 the torso ranges are taken over the median-filtered lift (the
    whole-episode escalation too). With ``end_height_spike_threshold_meters`` set, a frame whose window holds an
    end-effector height spike is dropped as well, which needs ``measured_end_position`` and
    ``commanded_end_position`` (the arms' logged ``[left, right]`` xyz positions).
    """
    if camera_motion_filter.lift_median_filter_frames > 1:
        median_frames = camera_motion_filter.lift_median_filter_frames
        waist_position = _with_median_filtered_lift(waist_position, median_frames)
        measured_waist_position = _with_median_filtered_lift(measured_waist_position, median_frames)
    peak_base_velocity_component = np.abs(base_velocity).max(axis=1).astype(np.float32)
    frame_base_moving = peak_base_velocity_component > camera_motion_filter.base_linear_velocity_threshold
    window = {"lookback_frames": history_frames, "lookahead_frames": window_frames}
    keep = ~lerobot_rl_dataset.any_true_within_window(frame_base_moving, **window)
    episode_moving = bool(frame_base_moving.any())
    range_checks = (
        (measured_base_position, camera_motion_filter.base_position_range_threshold),
        (base_yaw(measured_base_orientation)[:, np.newaxis], camera_motion_filter.base_yaw_range_threshold),
        (waist_position, camera_motion_filter.waist_position_range_threshold),
        (measured_waist_position, camera_motion_filter.waist_position_range_threshold),
        (head_position, camera_motion_filter.head_position_range_threshold),
        (measured_head_position, camera_motion_filter.head_position_range_threshold),
    )
    for positions, range_threshold in range_checks:
        keep &= widest_joint_range(positions, **window) <= range_threshold
        episode_moving |= float(np.ptp(positions, axis=0).max()) > range_threshold
    if camera_motion_filter.drop_episode_on_any_camera_motion and episode_moving:
        return np.zeros_like(keep)
    spike_threshold_meters = camera_motion_filter.end_height_spike_threshold_meters
    if spike_threshold_meters is not None:
        if measured_end_position is None or commanded_end_position is None:
            raise ValueError(
                "The end-effector height-spike check needs both the measured and the commanded end positions."
            )
        frame_has_spike = np.zeros(keep.shape, dtype=bool)
        for end_position in (measured_end_position, commanded_end_position):
            frame_has_spike |= _end_height_spike_frames(
                end_position,
                threshold_meters=spike_threshold_meters,
                median_frames=camera_motion_filter.end_height_spike_median_frames,
            )
        keep &= ~lerobot_rl_dataset.any_true_within_window(frame_has_spike, **window)
    return keep


def subtask_prompt_per_frame(
    episode_boundaries: at.Int[np.ndarray, "episodes 2"],
    action_config_by_episode: Mapping[int, Sequence[Mapping[str, Any]] | None],
) -> list[str]:
    """Per-frame subtask instruction strings for one task from its per-episode ``action_config``.

    Each row of ``episode_boundaries`` contains the dataset-local start and exclusive end frame indices
    for one episode. The rows are ordered by the dataset's positional episode rank.
    ``action_config_by_episode`` maps each task-local ``episode_index`` to its segment list
    ``[{start_frame, end_frame, action_text, skill}, ...]`` (episode-local frames). Each frame's prompt
    is the ``action_text`` of the segment covering it, empty where no segment covers it. Segments are
    applied in order, so a later overlapping segment wins.
    """
    prompt_per_frame = [""] * int(episode_boundaries[-1, 1])
    for start, end, action_text in _clamped_subtask_segments(episode_boundaries, action_config_by_episode):
        for frame_index in range(start, end):
            prompt_per_frame[frame_index] = action_text
    return prompt_per_frame


def subtask_reward_and_done_per_frame(
    episode_boundaries: at.Int[np.ndarray, "episodes 2"],
    action_config_by_episode: Mapping[int, Sequence[Mapping[str, Any]] | None],
) -> tuple[at.Float[np.ndarray, " frames"], at.Bool[np.ndarray, " frames"]]:
    """Per-frame sparse reward and done arrays marking the last frame of every subtask segment.

    Takes the same inputs as `subtask_prompt_per_frame`. Segments with empty ``action_text`` carry no
    prompt and therefore no success event either; a segment clamped to zero length is skipped.
    """
    num_frames = int(episode_boundaries[-1, 1])
    reward_per_frame = np.zeros(num_frames, dtype=np.float32)
    done_per_frame = np.zeros(num_frames, dtype=bool)
    for start, end, _ in _clamped_subtask_segments(episode_boundaries, action_config_by_episode):
        if end <= start:
            continue
        reward_per_frame[end - 1] = 1.0
        done_per_frame[end - 1] = True
    return reward_per_frame, done_per_frame


def _clamped_subtask_segments(
    episode_boundaries: at.Int[np.ndarray, "episodes 2"],
    action_config_by_episode: Mapping[int, Sequence[Mapping[str, Any]] | None],
) -> list[tuple[int, int, str]]:
    """Dataset-local ``(start, end, action_text)`` ranges for segments with non-empty text.

    Ranges follow annotation order, have exclusive ends, and may be empty after clipping.
    """
    segments: list[tuple[int, int, str]] = []
    for episode_index, (episode_start, episode_end) in enumerate(episode_boundaries):
        action_config = action_config_by_episode.get(episode_index)
        if action_config is None:
            continue
        for segment in action_config:
            action_text = str(segment.get("action_text") or "").strip()
            if not action_text:
                continue
            start = max(int(episode_start) + int(segment["start_frame"]), int(episode_start))
            end = min(int(episode_start) + int(segment["end_frame"]), int(episode_end))
            segments.append((start, end, action_text))
    return segments


def _flatten_pair(arr: np.ndarray, per_arm_dim: int) -> np.ndarray:
    """`[..., 2, per_arm_dim]` -> `[..., 2*per_arm_dim]` (left arm slots then right arm)."""
    return arr.reshape(*arr.shape[:-2], 2 * per_arm_dim)


def _gripper_poses(
    columns: dict[str, Any],
    *,
    end_position_column: str,
    end_orientation_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened `[..., 6]` grasp-point positions and `[..., 8]` gripper-axes xyzw orientations."""
    positions, quaternions = _agibot_g1_kinematics.gripper_poses_from_link7(
        np.asarray(columns[end_position_column]), np.asarray(columns[end_orientation_column]), BETA_GRIPPER_MODEL
    )
    return (
        _flatten_pair(np.asarray(positions, dtype=np.float32), 3),
        _flatten_pair(np.asarray(quaternions, dtype=np.float32), 4),
    )


def assemble_canonical_state(columns: dict[str, Any]) -> at.Float[np.ndarray, "*b 16"]:
    """Concatenate the structured state columns into the canonical 16D arms-only layout.

    Accepts arrays with arbitrary leading dims (one frame's current value, a delta-timestamp
    window `[T, ...]`, or a whole episode `[M, ...]`); concatenation is along the last axis.
    """
    end_position, end_orientation = _gripper_poses(
        columns,
        end_position_column=_STATE_END_POSITION,
        end_orientation_column=_STATE_END_ORIENTATION,
    )
    effector = np.asarray(columns[_STATE_EFFECTOR], dtype=np.float32)
    return np.concatenate(
        [end_position, end_orientation, effector[..., 0:1], effector[..., 1:2]],
        axis=-1,
    )


def assemble_canonical_action(columns: dict[str, Any]) -> at.Float[np.ndarray, "*b 22"]:
    """Concatenate the structured action columns into the canonical 22D layout.

    `robot.velocity` (2 dims) is zero-padded to the canonical 6 base-velocity slots, matching
    AgiBot-2026's per-leaf zero-pad of the same field.
    """
    end_position, end_orientation = _gripper_poses(
        columns,
        end_position_column=_ACTION_END_POSITION,
        end_orientation_column=_ACTION_END_ORIENTATION,
    )
    effector = np.asarray(columns[_ACTION_EFFECTOR], dtype=np.float32)
    robot_velocity = np.asarray(columns[_ACTION_ROBOT_VELOCITY], dtype=np.float32)
    pad_width = [(0, 0)] * (robot_velocity.ndim - 1) + [(0, _ROBOT_VELOCITY_CANONICAL_DIM - robot_velocity.shape[-1])]
    robot_velocity = np.pad(robot_velocity, pad_width)
    return np.concatenate(
        [end_position, end_orientation, effector[..., 0:1], effector[..., 1:2], robot_velocity],
        axis=-1,
    )


def _base_task_id(task_id: str) -> str:
    """Strip a ``_p<NN>`` or ``_s<NN>`` split suffix to recover the logical task id.

    Some tasks are stored as several dataset dirs holding disjoint episode sets: ``<task>_p00 ... _pNN``
    parts in the composite trees (e.g. ``agibot_beta_task_362_p07``) and ``<task>_s00 ... _sNN`` shards
    in the per-camera tree. Grouping specs by this stripped id lets the pieces of one task share a
    single task's weight.
    """
    return re.sub(r"_[ps]\d+$", "", task_id)


@dataclasses.dataclass(frozen=True)
class ExcludedBetaEpisode:
    """An episode to leave out of a Beta task dir, with where the table that lists it saw the episode, for checking."""

    data_file_index: int
    num_frames: int


def read_excluded_beta_episodes(table_path: str) -> dict[str, dict[int, ExcludedBetaEpisode]]:
    """Read the table of episodes to leave out of Beta into `{task dir: {episode_index: ExcludedBetaEpisode}}`.

    The table (parquet, local or `gs://`) has one row per excluded episode with the columns `task_dir`, `episode_index`
    (the task dir's native index), `data_file_index` (of the `data/chunk-000/file-NNN.parquet` holding the episode) and
    `num_frames`. It lists only the excluded episodes, so it says nothing about the others.
    """
    table = pd.read_parquet(
        io.BytesIO(epath.Path(os.path.expanduser(table_path)).read_bytes()),
        columns=["task_dir", "episode_index", "data_file_index", "num_frames"],
    )
    if table.empty:
        raise ValueError(f"The Beta episode exclusion table {table_path} lists no episodes.")
    if table.isna().any().any():
        raise ValueError(f"The Beta episode exclusion table {table_path} has missing values.")
    if table.duplicated(["task_dir", "episode_index"]).any():
        raise ValueError(f"The Beta episode exclusion table {table_path} has several rows for one episode.")
    excluded_episodes: dict[str, dict[int, ExcludedBetaEpisode]] = {}
    for task_dir, episode_index, data_file_index, num_frames in zip(
        table["task_dir"], table["episode_index"], table["data_file_index"], table["num_frames"], strict=True
    ):
        excluded_episodes.setdefault(str(task_dir), {})[int(episode_index)] = ExcludedBetaEpisode(
            data_file_index=int(data_file_index), num_frames=int(num_frames)
        )
    return excluded_episodes


def _read_episode_data_files_and_lengths(task_root: str) -> dict[int, tuple[int, int]]:
    """`{episode_index: (data file index, length in frames)}` for every episode of a v3 task dir."""
    episode_meta_dir = epath.Path(os.path.expanduser(task_root)) / "meta" / "episodes"
    episode_meta_files = sorted(episode_meta_dir.glob("chunk-*/file-*.parquet"))
    if not episode_meta_files:
        raise FileNotFoundError(f"No AgiBot-Beta episode metadata parquet files under {episode_meta_dir}")
    data_files_and_lengths: dict[int, tuple[int, int]] = {}
    for metadata_path in episode_meta_files:
        table = pd.read_parquet(
            io.BytesIO(metadata_path.read_bytes()), columns=["episode_index", "length", "data/file_index"]
        )
        for episode_index, length, data_file_index in zip(
            table["episode_index"], table["length"], table["data/file_index"], strict=True
        ):
            if int(episode_index) in data_files_and_lengths:
                raise ValueError(f"Duplicate episode_index {int(episode_index)} in metadata under {episode_meta_dir}")
            data_files_and_lengths[int(episode_index)] = (int(data_file_index), int(length))
    return data_files_and_lengths


def _excluded_episode_positions(
    task_id: str, task_root: str, excluded_episodes: Mapping[int, ExcludedBetaEpisode]
) -> frozenset[int]:
    """Positions (ranks in the sorted native `episode_index`) of `excluded_episodes` in the task dir at `task_root`.

    Raises unless every excluded episode is in the dataset, in the data file and with the length the table recorded: an
    episode that the dataset numbers differently from the table's source would otherwise leave out another one.
    """
    data_files_and_lengths = _read_episode_data_files_and_lengths(task_root)
    absent_episodes = sorted(excluded_episodes.keys() - data_files_and_lengths.keys())
    if absent_episodes:
        raise ValueError(
            f"The Beta episode exclusion table lists episodes that AgiBot-Beta dataset {task_id!r} lacks: "
            f"episode_index {absent_episodes[:10]} ({len(absent_episodes)} of {len(excluded_episodes)})."
        )
    mismatched_episodes = sorted(
        episode_index
        for episode_index, excluded in excluded_episodes.items()
        if data_files_and_lengths[episode_index] != (excluded.data_file_index, excluded.num_frames)
    )
    if mismatched_episodes:
        first_episode = mismatched_episodes[0]
        raise ValueError(
            f"The Beta episode exclusion table disagrees with AgiBot-Beta dataset {task_id!r} on "
            f"{len(mismatched_episodes)} episodes, from episode_index {mismatched_episodes[:10]}: the table has "
            f"(data file, frames) {excluded_episodes[first_episode]} for episode {first_episode}, the dataset "
            f"{data_files_and_lengths[first_episode]}."
        )
    return lerobot_rl_dataset.excluded_episode_positions(data_files_and_lengths, excluded_episodes)


def discover_agibot_beta_specs(
    root: str,
    *,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
    composite_videos_subdir: str | None = None,
    composite_video_root: str | None = None,
    excluded_episodes: Mapping[str, Mapping[int, ExcludedBetaEpisode]] | None = None,
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """Walk ``<root>/<task_id>/`` v3 task dirs; one ``LeRobotDatasetSpec`` per dir.

    Each ``<task_id>`` directory (e.g. ``task_373``) is a self-contained v3 LeRobot dataset
    holding many episodes. ``split`` carves a deterministic 5% holdout per dataset dir (``"train"`` /
    ``"val"``) or keeps every episode (``"all"``, for norm stats). Spec weights normalize to 1.0;
    the parts or shards of a split task (``<task>_pNN``, ``<task>_sNN``) collectively receive one
    task's weight. Directories without ``meta/info.json`` are skipped (e.g. a ``<task>`` dir holding
    only leftover ``videos/`` next to its ``<task>_sNN`` shards, or a ``_published/`` marker dir).

    ``excluded_episodes`` (`read_excluded_beta_episodes`) leaves the listed episodes out of every split, after the
    split is drawn so the other episodes keep their side of it, and raises unless each listed task dir and episode
    is found with the data file and length the table recorded. A dataset left without episodes is dropped.

    When ``composite_videos_subdir`` is set, each spec reads precomposed mp4s from
    ``<task_dir>/<composite_videos_subdir>/chunk-<NNN>/composite_<H>x<W>/`` instead of decoding
    and stacking the per-camera videos at load time. Default ``None`` keeps the per-camera path.

    ``composite_video_root`` resolves those composites under a *different* root, against the same
    ``<task_id>`` layout. A derived root that re-packs only ``data/`` can therefore keep reading the
    original composite tree instead of duplicating hundreds of GiB of video. Defaults to ``root``.
    """
    # `etils.epath` walks a `gs://` root straight from GCS and a local path from disk, so the
    # same discovery serves local-mirror and `gs://` roots.
    root_path = epath.Path(os.path.expanduser(root))
    if not root_path.is_dir():
        raise FileNotFoundError(f"AgiBot-Beta LeRobot root does not exist: {root_path}")
    if excluded_episodes is not None:
        missing_task_dirs = sorted(
            task_id for task_id in excluded_episodes if not (root_path / task_id / "meta" / "info.json").is_file()
        )
        if missing_task_dirs:
            raise ValueError(
                f"The Beta episode exclusion table lists task dirs that {root_path} lacks: {missing_task_dirs[:10]} "
                f"({len(missing_task_dirs)} of {len(excluded_episodes)})."
            )

    def task_spec(task_dir: epath.Path) -> tuple[str, lerobot_rl_dataset.LeRobotDatasetSpec] | None:
        """``(task_id, spec)`` of one task dir, or None when it is no dataset or the split keeps none of it."""
        task_id = task_dir.name
        if not (task_dir / "meta" / "info.json").is_file():
            return None
        # Preserve the original scheme (e.g. `gs://`) in the returned root string, which
        # downstream code (`parse_gcs_path`, the loader) consumes as a plain path.
        task_root = os.fspath(task_dir)
        excluded_positions: frozenset[int] = frozenset()
        if excluded_episodes is not None and task_id in excluded_episodes:
            excluded_positions = _excluded_episode_positions(task_id, task_root, excluded_episodes[task_id])
        if split == "all" and not excluded_positions:
            keep_indices: tuple[int, ...] | None = None
        else:
            num_episodes = lerobot_rl_dataset.read_num_episodes(task_root)
            assert num_episodes is not None, f"{task_root} lost meta/info.json during discovery"
            indices = [
                index
                for index in lerobot_rl_dataset.split_episode_indices(num_episodes, split)
                if index not in excluded_positions
            ]
            if not indices:
                return None
            keep_indices = tuple(indices)
        return task_id, lerobot_rl_dataset.LeRobotDatasetSpec(
            name=f"agibot_beta/{task_id}",
            repo_id=f"agibot_beta_{task_id}",
            weight=weight,
            root=task_root,
            keep_episode_indices=keep_indices,
            composite_videos_dir=(
                os.path.join(
                    task_root if composite_video_root is None else os.path.join(composite_video_root, task_id),
                    composite_videos_subdir,
                )
                if composite_videos_subdir is not None
                else None
            ),
        )

    task_ids_and_specs = lerobot_rl_dataset.discover_concurrently(task_spec, sorted(root_path.iterdir()))
    # The parts or shards of one split task collectively receive one task's spec weight.
    pieces_per_task = collections.Counter(_base_task_id(task_id) for task_id, _ in task_ids_and_specs)
    return lerobot_rl_dataset.normalize_spec_weights(
        [
            dataclasses.replace(spec, weight=spec.weight / pieces_per_task[_base_task_id(task_id)])
            for task_id, spec in task_ids_and_specs
        ]
    )


class AgiBotBetaLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """AgiBot World Beta (LeRobot v3.0) loader.

    Assembles Beta's 16D arms-only state and 22D source action from structured per-part columns,
    before the configured mapping drops base velocity and converts rotation to the unified 20D
    action space. Per-frame prompts, and in ``rl_mode`` the per-segment rewards and dones, come from
    each episode's ``action_config`` segments (see the module docstring).
    """

    _shared_pickle_numeric_array_attrs: ClassVar[tuple[str, ...]] = (
        "_mc_returns",
        "_camera_motion_keep_by_ds",
        "_reward_per_frame_by_ds",
        "_done_per_frame_by_ds",
        "_future_terminal_keep_by_ds",
    )
    _shared_pickle_prompt_list_attrs: ClassVar[tuple[str, ...]] = ("_prompt_per_frame_by_ds",)

    _builtin_commanded_action_delay_s = COMMANDED_GRIPPER_DELAY_SECONDS

    def __init__(
        self,
        datasets: Sequence[lerobot_rl_dataset.LeRobotDatasetSpec],
        *,
        action_chunk_size: int,
        video_conditioning_action_horizon: int | None = None,
        rl_mode: bool = False,
        discount: float = 0.99,
        reward_scale: float = 1.0,
        reward_bias: float = 0.0,
        include_images: bool = True,
        image_views: Sequence[image_view_config.ImageViewConfig] = (),
        max_num_demos: int | None = None,
        unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        target_image_size: tuple[int, int] | None = None,
        camera_crop: image_view_config.CameraCropConfig | None = None,
        camera_keys: Sequence[str] = AGIBOT_BETA_CAMERA_KEYS,
        start_stride: int = 1,
        max_episode_length_seconds: float | None = None,
        static_clip_filter: lerobot_rl_dataset.StaticClipFilter | None = None,
        achieved_actions: bool = False,
        commanded_action_groups: tuple[str, ...] = (),
        action_history_steps: int = 0,
        action_fps: float | None = None,
        compute_mc_returns: bool = True,
        camera_motion_filter: AgiBotBetaCameraMotionFilter | None = None,
        drop_frames_without_future_terminal_label: bool = True,
        skip_subtask_instructions: tuple[str, ...] = (),
        keep_subtask_instructions: tuple[str, ...] = (),
        verify_composite_paths: bool = True,
        preselected_start_frames_by_dataset: dict[int, tuple[int, ...]] | None = None,
        shared_array_directory: str | None = None,
        shared_array_minimum_free_bytes: int = 0,
        latent_prompt_frame_offsets: Sequence[Sequence[float]] | None = None,
        state_history_lag_seconds: Sequence[float] = (),
        state_history_lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = "exact",
        state_history_row_order: lerobot_rl_dataset.StateHistoryRowOrder = "most_recent_first",
    ):
        logging.info(
            "AgiBotBetaLeRobotDataset: rl_mode=%s, num_datasets=%d, camera_keys=%s",
            rl_mode,
            len(datasets),
            list(camera_keys),
        )
        if rl_mode and not drop_frames_without_future_terminal_label:
            raise ValueError(
                "AgiBot-Beta RL mode needs drop_frames_without_future_terminal_label: MC returns after an episode's "
                "final subtask success are undefined."
            )
        self._camera_motion_filter = camera_motion_filter
        self._drop_frames_without_future_terminal_label = drop_frames_without_future_terminal_label
        self._camera_motion_keep_by_ds: list[at.Bool[np.ndarray, " frames"] | None] = []
        self._prompt_per_frame_by_ds: list[list[str]] = []
        self._reward_per_frame_by_ds: list[at.Float[np.ndarray, " frames"]] = []
        self._done_per_frame_by_ds: list[at.Bool[np.ndarray, " frames"]] = []
        self._future_terminal_keep_by_ds: list[at.Bool[np.ndarray, " frames"] | None] = []
        super().__init__(
            datasets=datasets,
            action_chunk_size=action_chunk_size,
            video_conditioning_action_horizon=video_conditioning_action_horizon,
            rl_mode=rl_mode,
            discount=discount,
            reward_scale=reward_scale,
            reward_bias=reward_bias,
            image_obs_keys=tuple(camera_keys),
            include_images=include_images,
            image_views=image_views,
            max_num_demos=max_num_demos,
            unified_action_space_mapping=unified_action_space_mapping,
            unified_state_mapping=unified_state_mapping,
            target_image_size=target_image_size,
            camera_crop=camera_crop,
            start_stride=start_stride,
            max_episode_length_seconds=max_episode_length_seconds,
            static_clip_filter=static_clip_filter,
            achieved_actions=achieved_actions,
            commanded_action_groups=commanded_action_groups,
            action_history_steps=action_history_steps,
            action_fps=action_fps,
            compute_mc_returns=compute_mc_returns,
            skip_subtask_instructions=skip_subtask_instructions,
            keep_subtask_instructions=keep_subtask_instructions,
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
        # Same windows as the base class, requested on the structured per-part columns. In BC mode the
        # current-frame state comes from the parquet projection (`_extra_parquet_row_columns`).
        offsets_by_column: dict[str, list[float]] = dict.fromkeys(ACTION_COLUMNS, self._action_window_offsets(fps))
        state_offsets = self._state_window_offsets(fps)
        if state_offsets:
            offsets_by_column.update(dict.fromkeys(STATE_COLUMNS, state_offsets))
        return offsets_by_column

    def _commanded_gripper_columns(self) -> tuple[str, ...]:
        return (_ACTION_EFFECTOR,)

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        del features
        return STATE_COLUMNS

    def _norm_stats_base_columns(self) -> tuple[str, ...]:
        return STATE_COLUMNS + ACTION_COLUMNS

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        state = assemble_canonical_state(lerobot_frame)
        action = assemble_canonical_action(lerobot_frame)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        # Whole-episode bulk reads return the nested per-part columns as object arrays (e.g.
        # `end.position` as a `[M, 2]` object array of `[3]`-vectors), which the fixed-shape
        # reshape/concat in the assemblers can't ingest. De-nest each column to a regular float
        # array first. The per-frame path skips this — LeRobot's `__getitem__` already yields
        # clean `[2, k]` tensors.
        columns = {
            column: np.array(raw_episode[column].tolist(), dtype=np.float32)
            for column in (*STATE_COLUMNS, *ACTION_COLUMNS)
        }
        if self._datasets[ds_idx].commanded_action_delay_s is None:
            gripper_delay_frames = round(self._builtin_commanded_action_delay_s * self._dataset_fps[ds_idx])
            num_frames = columns[_ACTION_EFFECTOR].shape[0]
            command_rows = np.maximum(np.arange(num_frames) - gripper_delay_frames, 0)
            columns[_ACTION_EFFECTOR] = columns[_ACTION_EFFECTOR][command_rows]
        return assemble_canonical_state(columns), assemble_canonical_action(columns)

    def _per_dataset_precompute(self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int) -> None:
        episode_boundaries = self._episode_boundaries[ds_idx]
        action_config_by_episode = self._load_action_config_by_episode(spec, ds_idx)
        self._prompt_per_frame_by_ds.append(subtask_prompt_per_frame(episode_boundaries, action_config_by_episode))
        reward_per_frame, done_per_frame = subtask_reward_and_done_per_frame(
            episode_boundaries, action_config_by_episode
        )
        self._reward_per_frame_by_ds.append(reward_per_frame)
        self._done_per_frame_by_ds.append(done_per_frame)
        self._future_terminal_keep_by_ds.append(
            future_terminal_keep_mask(done_per_frame, episode_boundaries)
            if self._drop_frames_without_future_terminal_label
            else None
        )
        self._camera_motion_keep_by_ds.append(self._build_camera_motion_keep_mask(handle, spec, ds_idx))
        logging.info(
            "AgiBot-Beta precompute for '%s': %d frames, %d episodes, %d subtask success events.",
            spec.name,
            int(episode_boundaries[-1, 1]),
            episode_boundaries.shape[0],
            int(done_per_frame.sum()),
        )

    # ------------------------------------------------------------------
    # RL hooks: rewards and dones come from the subtask segments, not parquet columns.
    # ------------------------------------------------------------------

    def _reward_and_done_per_frame(
        self, handle: Any, ds_idx: int
    ) -> tuple[at.Float[np.ndarray, " frames"], at.Bool[np.ndarray, " frames"]]:
        del handle
        return self._reward_per_frame_by_ds[ds_idx], self._done_per_frame_by_ds[ds_idx]

    def _fabricated_terminal_indices_for_validation(self, ds_idx: int) -> None:
        # Terminals come from the subtask segments, so truncation validation must read the
        # synthesized done array instead of assuming one terminal per episode.
        del ds_idx

    def _compute_rl_fields(
        self, lerobot_frame: dict[str, Any], local_idx: int, ds_idx: int
    ) -> tuple[np.float32, bool, bool]:
        del lerobot_frame
        return segment_chunk_rl_fields(
            self._reward_per_frame_by_ds[ds_idx],
            self._done_per_frame_by_ds[ds_idx],
            local_idx,
            episode_end=self._episode_end_for_frame(ds_idx, local_idx),
            chunk_size=self._transition_rows(ds_idx),
            discount=self._discount,
            reward_scale=self._reward_scale,
            reward_bias=self._reward_bias,
        )

    def transition_has_successor(self, ds_idx: int, local_idx: int) -> bool:
        """Whether the transition bootstraps: no subtask success inside its window and a next state exists."""
        if not super().transition_has_successor(ds_idx, local_idx):
            return False
        window_dones = self._done_per_frame_by_ds[ds_idx][local_idx : local_idx + self._transition_rows(ds_idx)]
        return not bool(np.any(window_dones))

    def _transition_successor_mask(
        self, ds_idx: int, local_indices: at.Int[np.ndarray, " transitions"]
    ) -> at.Bool[np.ndarray, " transitions"]:
        successor_mask = super()._transition_successor_mask(ds_idx, local_indices)
        window_has_done = window_contains_done(
            self._done_per_frame_by_ds[ds_idx], local_indices, self._transition_rows(ds_idx)
        )
        return successor_mask & ~window_has_done

    def _assemble_frame(
        self, lerobot_frame: dict[str, Any], ds_idx: int, local_idx: int, *, trajectory_mode: bool = False
    ) -> dict[str, Any]:
        # Override the base `task_index`->`tasks.parquet` prompt (coarse, one per task) with the
        # fine per-frame subtask instruction assembled from `action_config`.
        frame = super()._assemble_frame(lerobot_frame, ds_idx, local_idx, trajectory_mode=trajectory_mode)
        frame["prompt"] = self._prompt_per_frame_by_ds[ds_idx][local_idx]
        return frame

    def _episode_training_prompts(self, ds_idx: int, episode_position: int, episode_field_index: int) -> np.ndarray:
        del episode_field_index
        start, end = self._episode_boundaries[ds_idx][episode_position]
        return np.asarray(self._prompt_per_frame_by_ds[ds_idx][start:end], dtype=object)

    def policy_prompt_at(self, local_idx: int) -> str:
        return self._prompt_per_frame_by_ds[0][local_idx]

    def _prompts_at_frames(
        self,
        ds_idx: int,
        frame_indices: at.Int[np.ndarray, " frames"],
        frame: dict[str, Any],
        lerobot_frame: dict[str, Any],
    ) -> Sequence[str]:
        del frame, lerobot_frame
        prompts = self._prompt_per_frame_by_ds[ds_idx]
        return [prompts[frame_index] for frame_index in frame_indices.tolist()]

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"] | None:
        """Keep mask combining the terminal-label, subtask-instruction, and camera-motion filters.

        Drops starts after their episode's final subtask success (they have no reward target) unless
        `drop_frames_without_future_terminal_label` is off, starts whose subtask prompt `_drops_instruction`
        rejects, and starts whose history or prediction window contains base, torso, or head egomotion.
        Returns None when no filter is active.
        """
        del handle, spec
        keep = self._future_terminal_keep_by_ds[ds_idx]
        if self._instruction_filter_active:
            prompts = self._prompt_per_frame_by_ds[ds_idx]
            prompt_keep = np.array([not self._drops_instruction(prompt) for prompt in prompts], dtype=bool)
            keep = prompt_keep if keep is None else keep & prompt_keep

        camera_motion_keep = self._camera_motion_keep_by_ds[ds_idx]
        if camera_motion_keep is not None:
            keep = camera_motion_keep if keep is None else keep & camera_motion_keep
        return keep

    def _should_include_in_trajectory(self, ds_idx: int, local_idx: int) -> bool:
        future_terminal_keep = self._future_terminal_keep_by_ds[ds_idx]
        if future_terminal_keep is not None and not future_terminal_keep[local_idx]:
            return False
        if self._drops_instruction(self._prompt_per_frame_by_ds[ds_idx][local_idx]):
            return False
        camera_motion_keep = self._camera_motion_keep_by_ds[ds_idx]
        return camera_motion_keep is None or bool(camera_motion_keep[local_idx])

    def _load_action_config_by_episode(
        self, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> dict[int, Sequence[Mapping[str, Any]] | None]:
        """Each episode's ``action_config`` subtask segments, keyed by task-local ``episode_index``.

        Episode metadata remains complete when data parquets are selectively materialized, so every
        episode on the dataset frame axis must be present.
        """
        assert spec.root is not None, f"AgiBot-Beta spec '{spec.name}' has no root; discovery must set one."
        episode_meta_dir = epath.Path(os.path.expanduser(spec.root)) / "meta" / "episodes"
        episode_meta_files = sorted(episode_meta_dir.glob("chunk-*/file-*.parquet"))
        if not episode_meta_files:
            raise FileNotFoundError(f"No AgiBot-Beta episode metadata parquet files under {episode_meta_dir}")

        action_config_by_episode: dict[int, Sequence[Mapping[str, Any]] | None] = {}
        for metadata_path in episode_meta_files:
            table = pd.read_parquet(io.BytesIO(metadata_path.read_bytes()), columns=["episode_index", "action_config"])
            for raw_episode_index, action_config in zip(table["episode_index"], table["action_config"], strict=True):
                episode_index = int(raw_episode_index)
                if episode_index in action_config_by_episode:
                    raise ValueError(f"Duplicate episode_index {episode_index} in metadata under {episode_meta_dir}")
                action_config_by_episode[episode_index] = action_config

        num_episodes = self._episode_boundaries[ds_idx].shape[0]
        missing_episode_indices = sorted(set(range(num_episodes)) - action_config_by_episode.keys())
        if missing_episode_indices:
            raise ValueError(
                f"AgiBot-Beta episode metadata under {episode_meta_dir} is missing episode indices "
                f"{missing_episode_indices[:10]}"
            )
        return action_config_by_episode

    def _build_camera_motion_keep_mask(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"] | None:
        """Keep mask marking which frames are valid start frames under the camera-motion filter.

        Reads the raw commanded base-velocity, torso, and head columns and the measured torso, head,
        and base-pose columns (and the end-effector positions, when the filter checks their height spikes)
        only for episodes owned by this host.
        Unowned episodes retain their default keep value because they cannot enter this host's sample index.
        """
        if self._camera_motion_filter is None or self._preselected_start_frames_by_dataset is not None:
            return None
        columns_to_read = list(_CAMERA_MOTION_COLUMNS)
        reads_end_positions = self._camera_motion_filter.end_height_spike_threshold_meters is not None
        if reads_end_positions:
            columns_to_read.extend(_END_HEIGHT_SPIKE_COLUMNS)

        window_frames = round(self._camera_motion_filter.window_seconds * self._dataset_fps[ds_idx])
        history_frames = round(self._camera_motion_filter.history_seconds * self._dataset_fps[ds_idx])
        boundaries = self._episode_boundaries[ds_idx]
        num_frames = int(boundaries[-1, 1])
        # Building this mask reads the raw motion columns of every episode, which dominates dataset
        # construction on a large repository and is repaid on every launch and every resume.
        cache_path = _camera_motion_cache_path(
            spec, self._camera_motion_filter, window_frames=window_frames, num_frames=num_frames
        )
        cached_keep = _try_load_camera_motion_cache(cache_path, num_frames)
        if cached_keep is not None:
            logging.info(
                "AgiBot-Beta camera-motion filter '%s': dropping %d/%d frames as start frames (cache hit).",
                spec.name,
                int((~cached_keep).sum()),
                num_frames,
            )
            return cached_keep

        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        episode_parquet_paths = handle.hf_dataset.files
        keep = np.ones(num_frames, dtype=bool)
        for episode_index, (episode_start, episode_end) in enumerate(boundaries):
            if keep_episode_indices is not None and episode_index not in keep_episode_indices:
                continue
            parquet_path = episode_parquet_paths[episode_index]
            if not parquet_path.startswith("gs://") and not os.path.exists(parquet_path):
                continue
            raw_columns = handle.hf_dataset.read_episode_columns(episode_index, columns_to_read)
            columns = {name: np.array(values.tolist(), dtype=np.float32) for name, values in raw_columns.items()}
            keep[int(episode_start) : int(episode_end)] = camera_motion_episode_keep(
                columns[_ACTION_ROBOT_VELOCITY],
                columns[_ACTION_WAIST_POSITION],
                columns[_ACTION_HEAD_POSITION],
                self._camera_motion_filter,
                window_frames,
                history_frames,
                measured_waist_position=columns[_STATE_WAIST_POSITION],
                measured_head_position=columns[_STATE_HEAD_POSITION],
                measured_base_position=columns[_STATE_ROBOT_POSITION],
                measured_base_orientation=columns[_STATE_ROBOT_ORIENTATION],
                measured_end_position=columns[_STATE_END_POSITION] if reads_end_positions else None,
                commanded_end_position=columns[_ACTION_END_POSITION] if reads_end_positions else None,
            )

        logging.info(
            "AgiBot-Beta camera-motion filter '%s': dropping %d/%d frames as start frames (base/torso/head egomotion).",
            spec.name,
            int((~keep).sum()),
            keep.shape[0],
        )
        _save_camera_motion_cache(cache_path, keep)
        return keep
