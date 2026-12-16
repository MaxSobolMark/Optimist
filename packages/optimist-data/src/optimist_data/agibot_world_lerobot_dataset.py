# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""LeRobot-format loader for AgiBot World 2026.

AgiBot World ships ~235 LeRobot datasets packed as separate tarballs, organized
on disk as ``<root>/<paradigm>/<environment>/task_<id>/<sessionrange>/`` (e.g.
``ImitationLearning/Home/task_4713/509995_510027``). Each leaf is its own
LeRobot dataset with ``total_tasks=1`` and an environment-descriptor task string
(``"Cinema - Xintiandi."``, ``"Homestay 1 - Imitation Learning."``); the rich
hierarchical annotations from the AgiBot website live in two non-standard
``info.json`` keys:

  - ``instruction_segments[str(ep_idx)]``: list of segments tagged with a
    ``track`` (``"default"`` is per-step, ``"Subtask"`` is the episode-level
    goal), an ``instruction`` text, and three frame indices
    (``start_frame_index``, ``end_frame_index``, ``success_frame_index``).
  - ``key_frame[str(ep_idx)]``: keyframe annotations (currently unused).

State/action projection and kinematics
--------------------------------------
Raw state/action vectors differ across leaves (193/169/162D state, 44/40D
action) because different recording sessions captured different sensor
subsets, but every leaf's ``meta/info.json`` declares each named field's raw
indices under ``features.observation.state.field_descriptions`` and
``features.action.field_descriptions``. The loader uses those per-leaf
indices to gather into a single canonical projection (see
``CANONICAL_STATE_FIELDS`` / ``CANONICAL_ACTION_FIELDS`` below). The recorded
EEF fields describe ``arm_{l,r}_end_link``. The loader gathers every leaf's
14D joint state/action and replaces those poses with G2 FK through the fixed
Omnipicker chain to ``gripper_{l,r}_center_link`` in ``arm_base_link``. FK
quaternions are active xyzw rotations into that frame. Sub-dimensions
absent in a given leaf (e.g. a leaf with ``action/robot/velocity`` declared
``dims=2`` instead of the canonical 6) are zero-padded in the projected output.

  Default projected state (16D, arms only):
    [0:6]   FK gripper-center positions
    [6:14]  FK gripper-center orientations   (two unit quaternions)
    [14]    state/left_effector/position
    [15]    state/right_effector/position

  Default projected action (22D):
    [0:6]   FK gripper-center positions
    [6:14]  FK gripper-center orientations   (two unit quaternions)
    [14]    action/left_effector/position
    [15]    action/right_effector/position
    [16:22] action/robot/velocity            (linear+angular; trailing dims zero-padded if leaf has fewer)

The mobile base appears only in the action, as body-frame velocity. Its absolute
pose (state/robot/position + orientation) is deliberately excluded from the state:
it is world-odometry with an arbitrary per-episode origin/heading, so observing it
would invite overfitting to absolute room coordinates. Per-leaf projection plans
are built once in ``_per_dataset_precompute`` and applied in
``_project_state_and_action``.

Rewards / dones
---------------
AgiBot's parquet has no reward/termination columns, so ``rl_mode=True`` is
served by synthesizing rewards from ``instruction_segments``:

  reward[t] = 1.0 iff `t` is the absolute frame index of some ``track=="default"``
  segment's ``success_frame_index`` (clamped to ep_end-1 when the success
  index lands past the episode boundary); 0 otherwise.
  done[t]   = (reward[t] == 1.0).

MC returns are computed via the base class's reverse-scan recursion against
these synthesized arrays. ``_compute_rl_fields`` reads slices of the same
arrays for the per-chunk reward / termination / truncation triple.

Per-frame prompts
-----------------
Each frame's ``prompt`` is the ``instruction`` of the active ``track=="default"``
segment (the fine-grained step description visible in the inspector). Frames
not covered by any default segment fall back to the active ``Subtask``-track
instruction; if neither is present, the prompt is the empty string.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import json
import logging
import os
import re
from typing import Any, ClassVar, Literal

from etils import epath
import numpy as np

import optimist_core.agibot_g2_kinematics as agibot_g2_kinematics
import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# =============================================================================
# Layout constants
# =============================================================================

AGIBOT_CAMERA_KEYS: tuple[str, str, str] = ("top_head", "hand_left", "hand_right")

AGIBOT_PARADIGMS: tuple[str, ...] = ("ImitationLearning", "RichInteraction")
# AgiBot World parts outside `AGIBOT_PARADIGMS`, which a config opts into through `paradigms`. PhysicalReasoning's
# leaves are `PhysicalReasoning/<upload>/task_<id>/<subset>/`. ReinforcementLearning's are
# `ReinforcementLearning/<env>/task_<id>/<trajectory type>__<session range>/`: the release groups each task's
# archives by trajectory type (`RL_TRAJECTORY_TYPES`; "Untyped" for archives filed directly under the task).
AGIBOT_NEW_PARADIGMS: tuple[str, ...] = ("PhysicalReasoning", "ReinforcementLearning")
RL_PARADIGM: str = "ReinforcementLearning"
RL_TRAJECTORY_TYPES: tuple[str, ...] = ("ExpertDemonstration", "Untyped", "HG-DAgger", "PolicyRollout", "Rollout")
# The trajectories the release documents as human teleoperation. "Untyped" archives (every Industry task's) carry the
# same columns and annotations as expert demonstrations (no `intervened`, empty `take_over`), but the release does not
# say who controlled them. HG-DAgger and PolicyRollout mix policy control with operator take-overs (`intervened`,
# `take_over`), and their gripper commands leave the [-0.91, 0] range of the other parts' main encoding
# (`_main_gripper_encoding`). Rollout holds policy rollouts, and also exact copies of 991 expert-demonstration
# episodes (same `h5_path`, rows and videos), so folder names alone do not establish who was in control.
RL_DEMONSTRATION_TRAJECTORY_TYPES: tuple[str, ...] = ("ExpertDemonstration",)
_RL_SESSION_RE = re.compile(r"^(?P<type>[A-Za-z-]+)__(?P<range>\d+_\d+)$")


def rl_trajectory_type(session_dir_name: str) -> str:
    """The trajectory type a ReinforcementLearning leaf directory (`<type>__<range>`) is filed under."""
    match = _RL_SESSION_RE.match(session_dir_name)
    if match is None or match.group("type") not in RL_TRAJECTORY_TYPES:
        raise ValueError(
            f"ReinforcementLearning leaf {session_dir_name!r} is not `<trajectory type>__<range>` with a "
            f"type in {RL_TRAJECTORY_TYPES}"
        )
    return match.group("type")


# The canonical state excludes nuisance world-odometry; the mobile base is represented only by
# body-frame velocity in the action. Projection plans zero-pad fields with fewer declared indices.
CANONICAL_STATE_FIELDS: tuple[tuple[str, int], ...] = (
    ("state/end/arm_position", 6),
    ("state/end/arm_orientation", 8),
    ("state/left_effector/position", 1),
    ("state/right_effector/position", 1),
)
CANONICAL_ACTION_FIELDS: tuple[tuple[str, int], ...] = (
    ("action/end/position", 6),
    ("action/end/orientation", 8),
    ("action/left_effector/position", 1),
    ("action/right_effector/position", 1),
    ("action/robot/velocity", 6),
)
_G2_STATE_JOINT_FIELDS: tuple[tuple[str, int], ...] = (("state/joint/position", 14),)
_G2_ACTION_JOINT_FIELDS: tuple[tuple[str, int], ...] = (("action/joint/position", 14),)
PROJECTED_STATE_DIM: int = sum(d for _, d in CANONICAL_STATE_FIELDS)
PROJECTED_ACTION_DIM: int = sum(d for _, d in CANONICAL_ACTION_FIELDS)
assert PROJECTED_STATE_DIM == 16
assert PROJECTED_ACTION_DIM == 22

# Optional projection that also gathers the 5-DoF torso (G2 body_joint1..5) onto the end of
# the canonical vector. Enabled per-dataset via `include_waist`; the torso is otherwise dropped.
# State/action waist live in `state/waist/position` / `action/waist/position`.
CANONICAL_STATE_FIELDS_WITH_WAIST: tuple[tuple[str, int], ...] = (*CANONICAL_STATE_FIELDS, ("state/waist/position", 5))
CANONICAL_ACTION_FIELDS_WITH_WAIST: tuple[tuple[str, int], ...] = (
    *CANONICAL_ACTION_FIELDS,
    ("action/waist/position", 5),
)
assert sum(d for _, d in CANONICAL_STATE_FIELDS_WITH_WAIST) == 21
assert sum(d for _, d in CANONICAL_ACTION_FIELDS_WITH_WAIST) == 27


def _build_projection_arrays(
    field_descriptions: dict[str, Any],
    canonical_fields: Sequence[tuple[str, int]],
    *,
    leaf_label: str,
) -> tuple[at.Int[np.ndarray, " projection_dim"], at.Bool[np.ndarray, " projection_dim"]]:
    """Build raw gather indices and a padding mask for a leaf's canonical projection."""
    gather_indices: list[int] = []
    valid_mask_values: list[bool] = []
    for name, expected_dims in canonical_fields:
        field_description = field_descriptions.get(name, {})
        indices = list(field_description.get("indices") or [])
        if len(indices) > expected_dims:
            raise ValueError(
                f"AgiBot leaf {leaf_label}: field_descriptions['{name}'] declares "
                f"{len(indices)} raw indices, more than the canonical "
                f"projection's {expected_dims}-dim slot can absorb."
            )
        for raw_index in indices:
            gather_indices.append(int(raw_index))
            valid_mask_values.append(True)
        for _ in range(expected_dims - len(indices)):
            gather_indices.append(0)
            valid_mask_values.append(False)
    return np.asarray(gather_indices, dtype=np.int64), np.asarray(valid_mask_values, dtype=bool)


def _apply_projection(
    raw_values: at.Num[np.ndarray, "*b raw_dim"],
    gather_indices: at.Int[np.ndarray, " projection_dim"],
    valid_mask: at.Bool[np.ndarray, " projection_dim"],
) -> at.Num[np.ndarray, "*b projection_dim"]:
    """Project the trailing raw-vector axis, zero-padding missing canonical slots."""
    gathered = raw_values[..., gather_indices]
    return gathered * valid_mask.astype(gathered.dtype)


# =============================================================================
# Camera-egomotion filter
# =============================================================================
#
# AgiBot World 2026's `action/robot/velocity` slots split linear-vs-angular by paradigm:
# ImitationLearning leaves declare the full 6-DoF body twist [vx,vy,vz,wx,wy,wz];
# RichInteraction leaves declare only [vx, yaw]. The torso yaw that pans the head camera
# is the 5th `action/waist/position` joint (G2 body_joint5); `action/head/position` holds the
# head's own joints. `state/waist/position` and `state/head/position` hold the measured joints in
# the same order, and `state/robot/position` (m) and `state/robot/orientation` (xyzw quaternion) the
# measured base pose.
_HEAD_CAMERA_YAW_WAIST_JOINT: int = 4  # local index of body_joint5 within the 5-DoF waist block


@dataclasses.dataclass(frozen=True)
class CameraMotionFilter:
    """Thresholds for dropping transitions whose predicted horizon contains camera egomotion.

    A start frame is dropped if, anywhere within `window_seconds` ahead of it, the mobile
    base drives/turns or the torso or head moves the head camera past these thresholds. The
    commanded base appears as body-frame velocity (`action/robot/velocity`), linear in m/s and
    angular in rad/s. Some episodes command zero velocity while the base drives, so the measured
    base pose is bounded as well: `base_position_range_threshold` bounds the largest per-axis range
    (max - min over the window, in metres) of `state/robot/position` and `base_yaw_range_threshold`
    the range of the yaw (rad, see `base_yaw`) from `state/robot/orientation`. A leaf that declares
    no indices for the field an enabled base pose check reads cannot be checked, so every start
    frame in it is dropped.

    Every joint check applies to both the commanded (`action/...`) and the measured (`state/...`)
    joint positions, in rad. `head_camera_yaw_range_threshold` bounds the range of the torso yaw
    joint (AgiBot G2 waist joint 5, `waist/position[4]`), which pans the upper body and the head
    camera with it. `waist_position_range_threshold` and `head_position_range_threshold` add separate
    range checks for every torso joint and every head joint (`head/position`). Setting an optional
    range threshold to `None` disables its check. By default only starts whose windows violate a
    check are dropped; the `drop_episode_on_*` flags drop the whole episode instead (see the field
    comments). `history_seconds` extends every check backwards so the frames a history-conditioned
    model observes are covered as well as the frames it predicts.
    """

    base_linear_velocity_threshold: float
    base_angular_velocity_threshold: float
    head_camera_yaw_range_threshold: float
    window_seconds: float
    history_seconds: float = 0.0

    # Range bounds (rad, max - min over the window) applied independently to all five torso joints
    # and to the head's own joints, which tilt and pan the head camera.
    waist_position_range_threshold: float | None = 0.01
    head_position_range_threshold: float | None = 0.01

    # Range bounds on the measured base pose: position per axis (m) and yaw (rad).
    base_position_range_threshold: float | None = 0.02
    base_yaw_range_threshold: float | None = 0.01

    # Escalate any threshold-crossing base-velocity frame, or a full-episode measured base pose range
    # over its threshold, to a whole-episode drop.
    drop_episode_on_any_base_motion: bool = False
    # Escalate the commanded or measured torso yaw joint's (joint 5's) full-episode range crossing
    # `head_camera_yaw_range_threshold` to a whole-episode drop; the head's own joints never escalate.
    drop_episode_on_any_head_rotation: bool = False


def _base_velocity_linear_angular_dims(num_base_dims: int) -> tuple[list[int], list[int]]:
    """(linear_dims, angular_dims) within a leaf's declared `action/robot/velocity` block."""
    if num_base_dims == 6:
        return [0, 1, 2], [3, 4, 5]
    if num_base_dims == 2:
        return [0], [1]
    raise ValueError(f"Unexpected action/robot/velocity dim count: {num_base_dims}")


def widest_joint_range(
    positions: at.Float[np.ndarray, "frames joints"], *, lookback_frames: int, lookahead_frames: int
) -> at.Float[np.ndarray, " frames"]:
    """Largest per-joint range (max - min) over each frame ``t``'s window.

    The window is ``[t - lookback_frames, t + lookahead_frames]`` inclusive, clamped to the array, as in
    `lerobot_rl_dataset.window_range`.
    """
    return np.stack(
        [
            lerobot_rl_dataset.window_range(
                positions[:, joint], lookback_frames=lookback_frames, lookahead_frames=lookahead_frames
            )
            for joint in range(positions.shape[1])
        ],
        axis=0,
    ).max(axis=0)


def base_yaw(orientation: at.Float[np.ndarray, "frames 4"]) -> at.Float[np.ndarray, " frames"]:
    """Yaw (rad) of xyzw unit quaternions: the ZYX-Euler rotation about the pose frame's z axis.

    Unwrapped along frames, so a turn through +-pi is not measured as a 2*pi range.
    """
    x, y, z, w = orientation.T
    return np.unwrap(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def camera_motion_episode_keep(
    base_velocity: at.Float[np.ndarray, "frames base_dims"],
    waist_position: at.Float[np.ndarray, "frames 5"],
    head_position: at.Float[np.ndarray, "frames head_joints"],
    camera_motion_filter: CameraMotionFilter,
    window_frames: int,
    history_frames: int = 0,
    *,
    measured_waist_position: at.Float[np.ndarray, "frames 5"],
    measured_head_position: at.Float[np.ndarray, "frames head_joints"],
    measured_base_position: at.Float[np.ndarray, "frames 3"] | None,
    measured_base_orientation: at.Float[np.ndarray, "frames 4"] | None,
) -> at.Bool[np.ndarray, " frames"]:
    """Return starts whose window has no commanded or measured base, torso, or head motion over threshold.

    The commanded base axis is either a full body twist ``[vx, vy, vz, wx, wy, wz]`` or the
    RichInteraction layout ``[vx, yaw]``. ``waist_position`` and ``head_position`` hold the leaf's
    commanded ``action/waist/position`` and ``action/head/position`` joints and the ``measured_*``
    arrays the matching ``state/...`` fields; the measured base position (m) and xyzw orientation may
    be ``None`` only when their range threshold is disabled. ``window_frames`` is the maximum future
    offset, so each window covers ``[t - history_frames, t + window_frames]`` inclusively, clamped to
    the episode; both extents must be non-negative. ``drop_episode_on_any_base_motion`` returns all
    False when any commanded base-velocity frame, or the episode's measured base position or yaw
    range, crosses its threshold; ``drop_episode_on_any_head_rotation`` does the same for the
    commanded or measured joint-5 yaw range.
    """
    linear_local, angular_local = _base_velocity_linear_angular_dims(base_velocity.shape[1])
    base_velocity_magnitude = np.abs(base_velocity)
    peak_linear_velocity = base_velocity_magnitude[:, linear_local].max(axis=1)
    peak_angular_velocity = base_velocity_magnitude[:, angular_local].max(axis=1)
    frame_base_moving = (peak_linear_velocity > camera_motion_filter.base_linear_velocity_threshold) | (
        peak_angular_velocity > camera_motion_filter.base_angular_velocity_threshold
    )
    window = {"lookback_frames": history_frames, "lookahead_frames": window_frames}
    keep = ~lerobot_rl_dataset.any_true_within_window(frame_base_moving, **window)
    episode_base_moving = bool(frame_base_moving.any())
    if camera_motion_filter.base_position_range_threshold is not None:
        if measured_base_position is None:
            raise ValueError("base_position_range_threshold is set but no measured base position was given.")
        keep &= (
            widest_joint_range(measured_base_position, **window) <= camera_motion_filter.base_position_range_threshold
        )
        episode_base_moving |= (
            float(np.ptp(measured_base_position, axis=0).max()) > camera_motion_filter.base_position_range_threshold
        )
    if camera_motion_filter.base_yaw_range_threshold is not None:
        if measured_base_orientation is None:
            raise ValueError("base_yaw_range_threshold is set but no measured base orientation was given.")
        measured_base_yaw = base_yaw(measured_base_orientation)
        keep &= (
            lerobot_rl_dataset.window_range(measured_base_yaw, **window)
            <= camera_motion_filter.base_yaw_range_threshold
        )
        episode_base_moving |= float(np.ptp(measured_base_yaw)) > camera_motion_filter.base_yaw_range_threshold

    episode_head_rotating = False
    for waist, head in ((waist_position, head_position), (measured_waist_position, measured_head_position)):
        head_camera_yaw = waist[:, _HEAD_CAMERA_YAW_WAIST_JOINT]
        keep &= (
            lerobot_rl_dataset.window_range(head_camera_yaw, **window)
            <= camera_motion_filter.head_camera_yaw_range_threshold
        )
        episode_head_rotating |= float(np.ptp(head_camera_yaw)) > camera_motion_filter.head_camera_yaw_range_threshold
        if camera_motion_filter.waist_position_range_threshold is not None:
            keep &= widest_joint_range(waist, **window) <= camera_motion_filter.waist_position_range_threshold
        if camera_motion_filter.head_position_range_threshold is not None:
            keep &= widest_joint_range(head, **window) <= camera_motion_filter.head_position_range_threshold
    if camera_motion_filter.drop_episode_on_any_base_motion and episode_base_moving:
        return np.zeros_like(keep)
    if camera_motion_filter.drop_episode_on_any_head_rotation and episode_head_rotating:
        return np.zeros_like(keep)
    return keep


def segment_chunk_rl_fields(
    reward_per_frame: at.Float[np.ndarray, " frames"],
    done_per_frame: at.Bool[np.ndarray, " frames"],
    local_idx: int,
    *,
    episode_end: int,
    chunk_size: int,
    discount: float,
    reward_scale: float,
    reward_bias: float,
) -> tuple[np.float32, bool, bool]:
    """Chunk reward / termination / truncation for a transition under synthesized per-segment rewards.

    Sums the scaled, discounted rewards of the action window starting at ``local_idx``, masking
    everything after the first in-window termination so the chunk return collapses to the prefix
    ending at the first done. The transition terminates if any done falls in the window, and is
    truncated if the window reaches ``episode_end`` without terminating.
    """
    end = min(local_idx + chunk_size, episode_end)
    window_rewards = reward_per_frame[local_idx:end]
    window_dones = done_per_frame[local_idx:end]
    transformed_rewards = window_rewards * reward_scale + reward_bias
    done_values = window_dones.astype(np.float32)
    prior_done_counts = np.concatenate([np.zeros(1, dtype=np.float32), np.cumsum(done_values[:-1])])
    pre_termination_mask = (prior_done_counts == 0).astype(np.float32)
    discount_weights = np.power(discount, np.arange(len(window_rewards), dtype=np.float32))
    chunk_reward = float(np.sum(transformed_rewards * pre_termination_mask * discount_weights))
    chunk_termination = bool(np.any(window_dones))
    chunk_truncation = (local_idx + chunk_size) >= episode_end and not chunk_termination
    return np.float32(chunk_reward), chunk_termination, bool(chunk_truncation)


def window_contains_done(
    done_per_frame: at.Bool[np.ndarray, " frames"],
    local_indices: at.Int[np.ndarray, " transitions"],
    chunk_size: int,
) -> at.Bool[np.ndarray, " transitions"]:
    """Whether the action window starting at each index contains a synthesized terminal."""
    done_counts_before = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(done_per_frame, dtype=np.int64)])
    window_ends = np.minimum(local_indices + chunk_size, done_per_frame.shape[0])
    return (done_counts_before[window_ends] - done_counts_before[local_indices]) > 0


def future_terminal_keep_mask(
    done_per_frame: at.Bool[np.ndarray, " frames"],
    episode_boundaries: at.Int[np.ndarray, "episodes 2"],
) -> at.Bool[np.ndarray, " frames"]:
    """Mark starts that have a synthesized terminal at or after them in the same episode."""
    keep = np.zeros(done_per_frame.shape, dtype=bool)
    for episode_start, episode_end in episode_boundaries:
        terminal_indices = np.flatnonzero(done_per_frame[episode_start:episode_end])
        if terminal_indices.size:
            final_terminal_index = int(episode_start) + int(terminal_indices[-1])
            keep[episode_start : final_terminal_index + 1] = True
    return keep


# =============================================================================
# Discovery
# =============================================================================


def _read_info_json(dataset_dir: str) -> dict[str, Any] | None:
    info_path = epath.Path(os.path.expanduser(dataset_dir)) / "meta" / "info.json"
    if not info_path.is_file():
        return None
    return json.loads(info_path.read_text())


def _sorted_subdir_names(directory: epath.Path) -> list[str]:
    """Sorted names of the immediate subdirectories of `directory`."""
    return sorted(child.name for child in directory.iterdir() if child.is_dir())


#: Task IDs (e.g. ``"task_352"``) that are held out from training entirely.
#: Episodes from leaves matching one of these task IDs flow to the val split
#: even when ``split="train"`` is requested (mirroring RoboCOIN's
#: ``VAL_ONLY_REPOS``). AgiBot World 2026 doesn't ship an official held-out
#: task split, so this set is picked locally to span paradigm/env diversity:
#:   - ``task_3705``: ImitationLearning/CommercialSpaces (44 episodes)
#:   - ``task_4224``: RichInteraction/Home (90 episodes)
#:   - ``task_4439``: RichInteraction/CommercialSpaces (201 episodes)
#: Total ~335 episodes (~3% of training data). The fourth paradigm/env combo
#: (ImitationLearning/Home) has only one task (``task_4713``), so we don't
#: hold any of it out — that would zero its training data entirely.
AGIBOT_VAL_ONLY_TASK_IDS: frozenset[str] = frozenset(
    {
        "task_3705",
        "task_4224",
        "task_4439",
    }
)

# Matches the `task_NNNN` segment of a repo_id constructed in `discover_agibot_specs`.
_TASK_ID_RE = re.compile(r"task_\d+")


def discover_agibot_specs(
    root: str,
    *,
    paradigms: Sequence[str] = AGIBOT_PARADIGMS,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
    task_id_filter: Sequence[str] | None = None,
    val_only_task_ids: frozenset[str] | None = None,
    exclude_val_only_tasks: bool = False,
    composite_root: str | None = None,
    composite_paradigm_suffix: str = "_composite",
    rl_trajectory_types: Sequence[str] = RL_DEMONSTRATION_TRAJECTORY_TYPES,
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """Walk ``<root>/<paradigm>/<env>/task_<id>/<sessionrange>/`` and build specs.

    Each leaf directory (one per sessionrange) is its own LeRobot dataset and
    becomes a single ``LeRobotDatasetSpec``. Specs are returned with weights
    normalized to sum to 1.0.

    Args:
        root: Directory containing the paradigm subdirectories.
        paradigms: Which paradigm subdirs to walk. Default keeps both
            ``ImitationLearning`` and ``RichInteraction``.
        split: ``"train" | "val"`` carves out a deterministic per-leaf 5%
            holdout; ``"all"`` keeps every episode (use for norm-stats).
        weight: Per-spec mixing weight forwarded to every leaf; the total is
            normalized to 1.0 across all kept leaves.
        task_id_filter: When set, only leaves whose ``task_<id>`` parent
            directory name (exact match) is in this set are kept.
        val_only_task_ids: Task IDs to hold out from training entirely (every
            episode flows to val). Defaults to module-level
            ``AGIBOT_VAL_ONLY_TASK_IDS``. Leaves whose ``task_<id>``
            parent matches an entry here are filtered: when ``split="train"``
            they're dropped completely; when ``split="val"`` all their
            episodes are kept (instead of just the per-leaf 5% holdout);
            when ``split="all"`` no effect.
        exclude_val_only_tasks: When True, drop every leaf whose ``task_<id>``
            is in the held-out set. Use with ``split="val"`` to materialize the
            seen tasks' held-out episodes only (the complement of
            ``validate_only_unseen_tasks``).
        composite_root: Optional parent directory containing the per-paradigm
            composite-mp4 trees. When set, each spec's ``composite_videos_dir``
            is populated to
            ``<composite_root>/<paradigm><composite_paradigm_suffix>/<env>/<task>/<session>/videos``
            so the loader reads precomposed mosaics instead of three per-camera
            mp4s. The composites must be encoded at the resolution declared on
            each ``ImageViewConfig``.
        composite_paradigm_suffix: Suffix appended to the paradigm name when
            constructing the composite root for that paradigm (default
            ``"_composite"``, matching the AgiBot GCS layout under
            ``gs://YOUR-EU-DATA/lerobot/``).
        rl_trajectory_types: The ReinforcementLearning trajectory types to keep (``RL_TRAJECTORY_TYPES``); by
            default only the documented teleoperation (``RL_DEMONSTRATION_TRAJECTORY_TYPES``). Raises ValueError
            for an unknown type or a ReinforcementLearning leaf not named ``<trajectory type>__<range>``.
    """
    unknown_types = set(rl_trajectory_types) - set(RL_TRAJECTORY_TYPES)
    if unknown_types:
        raise ValueError(f"unknown ReinforcementLearning trajectory types {sorted(unknown_types)}")
    local_root = os.path.expanduser(root)
    readable_root = epath.Path(local_root)
    if not readable_root.is_dir():
        raise FileNotFoundError(f"AgiBot LeRobot root does not exist: {root}")

    task_filter = set(task_id_filter) if task_id_filter is not None else None
    held_out_tasks: frozenset[str] = AGIBOT_VAL_ONLY_TASK_IDS if val_only_task_ids is None else val_only_task_ids

    def leaf_spec(leaf: tuple[str, str, str, str]) -> lerobot_rl_dataset.LeRobotDatasetSpec | None:
        """Spec of one ``(paradigm, env, task, session_range)`` leaf, or None when it is a
        ReinforcementLearning leaf of an unselected trajectory type, has no ``meta/info.json``, or the
        split keeps none of its episodes."""
        paradigm, env_name, task_dir_name, session_range = leaf
        if paradigm == RL_PARADIGM and rl_trajectory_type(session_range) not in rl_trajectory_types:
            return None
        leaf_dir = os.path.join(local_root, paradigm, env_name, task_dir_name, session_range)
        if _read_info_json(leaf_dir) is None:
            return None

        if split == "all":
            keep_indices: tuple[int, ...] | None = None
        else:
            num_episodes = lerobot_rl_dataset.read_num_episodes(leaf_dir)
            assert num_episodes is not None, f"{leaf_dir} lost meta/info.json during discovery"
            indices = lerobot_rl_dataset.split_episode_indices(
                num_episodes, split, force_val_only=task_dir_name in held_out_tasks
            )
            if not indices:
                return None
            keep_indices = tuple(indices)

        composite_videos_dir: str | None = None
        if composite_root is not None:
            composite_videos_dir = os.path.join(
                os.path.expanduser(composite_root),
                f"{paradigm}{composite_paradigm_suffix}",
                env_name,
                task_dir_name,
                session_range,
                "videos",
            )
        return lerobot_rl_dataset.LeRobotDatasetSpec(
            name=f"agibot/{paradigm}/{env_name}/{task_dir_name}/{session_range}",
            repo_id=f"agibot_{paradigm}_{env_name}_{task_dir_name}_{session_range}",
            weight=weight,
            root=leaf_dir,
            keep_episode_indices=keep_indices,
            composite_videos_dir=composite_videos_dir,
        )

    def task_leaves(task: tuple[str, str, epath.Path]) -> list[tuple[str, str, str, str]] | None:
        """The ``(paradigm, env, task, session_range)`` leaves of one task directory, or None for a file."""
        paradigm, env_name, task_dir = task
        if not task_dir.is_dir():
            return None
        return [(paradigm, env_name, task_dir.name, session_range) for session_range in _sorted_subdir_names(task_dir)]

    selected_tasks = [
        (paradigm, env_name, task_dir)
        for paradigm in paradigms
        if (readable_root / paradigm).is_dir()
        for env_name in _sorted_subdir_names(readable_root / paradigm)
        for task_dir in sorted((readable_root / paradigm / env_name).iterdir())
        if (task_filter is None or task_dir.name in task_filter)
        and not (exclude_val_only_tasks and task_dir.name in held_out_tasks)
    ]
    leaves = [
        leaf
        for leaves_of_task in lerobot_rl_dataset.discover_concurrently(task_leaves, selected_tasks)
        for leaf in leaves_of_task
    ]
    specs = lerobot_rl_dataset.discover_concurrently(leaf_spec, leaves)

    if task_filter is not None:
        found = {s.name.split("/")[-2] for s in specs}
        missing = task_filter - found
        if missing:
            raise FileNotFoundError(
                f"discover_agibot_specs: requested task_ids {sorted(missing)} not found "
                f"under {local_root} for paradigms={tuple(paradigms)}, split={split!r}."
            )

    return lerobot_rl_dataset.normalize_spec_weights(specs)


# =============================================================================
# Dataset
# =============================================================================


# Leaves that record the grippers as [0, 1] with 0 = open and 1 = closed (all of task_3477, found from
# every leaf's per-episode gripper ranges and confirmed in wrist-camera frames). Every other leaf uses
# [-0.91, 0] with 0 = open and -0.91 = closed, which the unified mappings expect.
ZERO_TO_ONE_GRIPPER_LEAVES: frozenset[str] = frozenset(
    {
        "agibot/ImitationLearning/CommercialSpaces/task_3477/248923_250431",
        "agibot/ImitationLearning/CommercialSpaces/task_3477/250434_252697",
        "agibot/ImitationLearning/CommercialSpaces/task_3477/252787_255587",
    }
)
_MAIN_GRIPPER_CLOSED = -0.91
# Largest value a main-encoding leaf may record; any larger value means an unlisted [0, 1] leaf.
_MAIN_GRIPPER_ENCODING_MAX = 0.05


def _main_gripper_encoding(grippers: at.Float[np.ndarray, "*b 2"], leaf: str) -> at.Float[np.ndarray, "*b 2"]:
    """Return a leaf's gripper values in the main [-0.91, 0] encoding, failing on an unrecognised one."""
    if leaf in ZERO_TO_ONE_GRIPPER_LEAVES:
        return grippers * np.float32(_MAIN_GRIPPER_CLOSED)
    if grippers.size and float(np.max(grippers)) > _MAIN_GRIPPER_ENCODING_MAX:
        raise ValueError(
            f"AgiBot World leaf {leaf!r} records gripper values up to {float(np.max(grippers)):.3f}, outside the "
            "[-0.91, 0] encoding; add it to ZERO_TO_ONE_GRIPPER_LEAVES if it uses the [0, 1] encoding."
        )
    return grippers


class AgiBotWorldLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """AgiBot World 2026 LeRobot loader.

    Supports ``rl_mode=False`` (BC) and ``rl_mode=True`` with rewards
    synthesized from ``instruction_segments``. Per-frame prompts come from
    the active ``track="default"`` segment.
    """

    _shared_pickle_numeric_array_attrs: ClassVar[tuple[str, ...]] = (
        "_mc_returns",
        "_reward_per_frame_by_ds",
        "_done_per_frame_by_ds",
        "_camera_motion_keep_by_ds",
        "_future_terminal_keep_by_ds",
    )
    _shared_pickle_prompt_list_attrs: ClassVar[tuple[str, ...]] = ("_prompt_per_frame_by_ds",)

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
        camera_keys: Sequence[str] = AGIBOT_CAMERA_KEYS,
        val_only_task_ids: frozenset[str] | None = None,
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
        include_waist: bool = False,
        camera_motion_filter: CameraMotionFilter | None = None,
        drop_frames_without_future_terminal_label: bool = False,
        verify_composite_paths: bool = True,
        preselected_start_frames_by_dataset: dict[int, tuple[int, ...]] | None = None,
        shared_array_directory: str | None = None,
        shared_array_minimum_free_bytes: int = 0,
        latent_prompt_frame_offsets: Sequence[Sequence[float]] | None = None,
        state_history_lag_seconds: Sequence[float] = (),
        state_history_lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = "exact",
        state_history_row_order: lerobot_rl_dataset.StateHistoryRowOrder = "most_recent_first",
    ):
        self._include_waist = include_waist
        self._camera_motion_filter = camera_motion_filter
        self._drop_frames_without_future_terminal_label = drop_frames_without_future_terminal_label
        self._val_only_task_ids = AGIBOT_VAL_ONLY_TASK_IDS if val_only_task_ids is None else val_only_task_ids
        # Per-spec precomputed arrays, populated by `_per_dataset_precompute`
        # in caller order. List index == ds_idx.
        self._reward_per_frame_by_ds: list[np.ndarray] = []
        self._done_per_frame_by_ds: list[np.ndarray] = []
        self._prompt_per_frame_by_ds: list[list[str]] = []
        # Per-leaf raw-to-canonical projection plans built from each leaf's field descriptions.
        self._state_projection_by_ds: list[
            tuple[at.Int[np.ndarray, " state_dim"], at.Bool[np.ndarray, " state_dim"]]
        ] = []
        self._action_projection_by_ds: list[
            tuple[at.Int[np.ndarray, " action_dim"], at.Bool[np.ndarray, " action_dim"]]
        ] = []
        self._state_joint_projection_by_ds: list[tuple[at.Int[np.ndarray, " 14"], at.Bool[np.ndarray, " 14"]]] = []
        self._action_joint_projection_by_ds: list[tuple[at.Int[np.ndarray, " 14"], at.Bool[np.ndarray, " 14"]]] = []
        # Per-leaf start-frame keep masks combined with the subtask-instruction filters in
        # `_filter_global_index`. Each entry is None when its filter is disabled.
        self._camera_motion_keep_by_ds: list[np.ndarray | None] = []
        self._future_terminal_keep_by_ds: list[at.Bool[np.ndarray, " frames"] | None] = []

        logging.info(
            "AgiBotWorldLeRobotDataset: rl_mode=%s, num_datasets=%d, camera_keys=%s",
            rl_mode,
            len(datasets),
            list(camera_keys),
        )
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

    def _is_val_only_repo(self, repo_id: str) -> bool:
        # `repo_id` is constructed in `discover_agibot_specs` as
        # `agibot_{paradigm}_{env_name}_{task_dir_name}_{session_range}`; extract
        # the `task_NNNN` segment and check membership in the held-out set.
        match = _TASK_ID_RE.search(repo_id)
        return match is not None and match.group(0) in self._val_only_task_ids

    # ------------------------------------------------------------------
    # State / action projection
    # ------------------------------------------------------------------

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        del features
        # `observation.state` is windowed through `delta_timestamps` only when `_state_window_offsets`
        # is non-empty; BC mode would otherwise omit it from the parquet projection and
        # `_extract_state_and_actions` would `KeyError`.
        return ("observation.state",)

    def _convert_episode(
        self, raw_episode: dict[str, Any], ds_idx: int
    ) -> tuple[at.Float[np.ndarray, "frames state_dim"], at.Float[np.ndarray, "frames action_dim"]]:
        raw_state = np.asarray(raw_episode["observation.state"], dtype=np.float32)
        raw_action = np.asarray(raw_episode["action"], dtype=np.float32)
        return self._project_state_and_action(raw_state, raw_action, ds_idx)

    def _project_state_and_action(
        self,
        raw_state: at.Float[np.ndarray, "*s raw_state_dim"],
        raw_action: at.Float[np.ndarray, "*a raw_action_dim"],
        ds_idx: int,
    ) -> tuple[at.Float[np.ndarray, "*s state_dim"], at.Float[np.ndarray, "*a action_dim"]]:
        """Project raw vectors, replacing arm-end telemetry with gripper-center FK.

        FK poses are expressed in ``arm_base_link`` with active xyzw quaternions. Gripper scalars
        and the projected action's base velocity and optional torso suffix are preserved.
        """
        state_gather_indices, state_valid_mask = self._state_projection_by_ds[ds_idx]
        action_gather_indices, action_valid_mask = self._action_projection_by_ds[ds_idx]
        state = _apply_projection(raw_state, state_gather_indices, state_valid_mask)
        action = _apply_projection(raw_action, action_gather_indices, action_valid_mask)
        state_joint_indices, state_joint_mask = self._state_joint_projection_by_ds[ds_idx]
        action_joint_indices, action_joint_mask = self._action_joint_projection_by_ds[ds_idx]
        state_joints = _apply_projection(raw_state, state_joint_indices, state_joint_mask)
        action_joints = _apply_projection(raw_action, action_joint_indices, action_joint_mask)
        leaf = self._datasets[ds_idx].name
        state_grippers = _main_gripper_encoding(state[..., 14:16], leaf)
        action_grippers = _main_gripper_encoding(action[..., 14:16], leaf)
        state_eef = agibot_g2_kinematics.joints_to_projected_eef(state_joints, state_grippers)
        action_eef = agibot_g2_kinematics.joints_to_projected_eef(action_joints, action_grippers)
        return np.concatenate([state_eef, state[..., 16:]], axis=-1), np.concatenate(
            [action_eef, action[..., 16:]], axis=-1
        )

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        raw_state = np.asarray(lerobot_frame["observation.state"], dtype=np.float32)
        raw_action = np.asarray(lerobot_frame["action"], dtype=np.float32)
        state, action = self._project_state_and_action(raw_state, raw_action, ds_idx)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    # ------------------------------------------------------------------
    # Per-dataset precompute: synthesize rewards / dones / per-frame prompts
    # from `instruction_segments`.
    # ------------------------------------------------------------------

    def _per_dataset_precompute(self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int) -> None:
        del ds_idx
        if spec.root is None:
            raise ValueError(
                f"AgiBotWorldLeRobotDataset: spec '{spec.name}' has no `root`; "
                "AgiBot specs must point at a local dataset directory."
            )
        info = _read_info_json(spec.root)
        if info is None:
            raise FileNotFoundError(
                f"AgiBotWorldLeRobotDataset: spec '{spec.name}' has no readable meta/info.json under {spec.root}."
            )
        instruction_segments = info.get("instruction_segments", {})

        # Build this leaf's gather/mask projection plans from its field_descriptions
        # (see CANONICAL_STATE_FIELDS for the per-leaf gather-and-zero-pad scheme).
        state_fields = CANONICAL_STATE_FIELDS_WITH_WAIST if self._include_waist else CANONICAL_STATE_FIELDS
        action_fields = CANONICAL_ACTION_FIELDS_WITH_WAIST if self._include_waist else CANONICAL_ACTION_FIELDS
        state_field_descriptions = info["features"]["observation.state"].get("field_descriptions", {})
        action_field_descriptions = info["features"]["action"].get("field_descriptions", {})
        state_gather_indices, state_valid_mask = _build_projection_arrays(
            state_field_descriptions, state_fields, leaf_label=spec.name
        )
        action_gather_indices, action_valid_mask = _build_projection_arrays(
            action_field_descriptions, action_fields, leaf_label=spec.name
        )
        self._state_projection_by_ds.append((state_gather_indices, state_valid_mask))
        self._action_projection_by_ds.append((action_gather_indices, action_valid_mask))
        state_joint_gather_indices, state_joint_valid_mask = _build_projection_arrays(
            state_field_descriptions, _G2_STATE_JOINT_FIELDS, leaf_label=spec.name
        )
        action_joint_gather_indices, action_joint_valid_mask = _build_projection_arrays(
            action_field_descriptions, _G2_ACTION_JOINT_FIELDS, leaf_label=spec.name
        )
        if not state_joint_valid_mask.all() or not action_joint_valid_mask.all():
            raise ValueError(
                f"AgiBot G2 leaf {spec.name!r} must provide 14D state and action joint positions for exact FK"
            )
        self._state_joint_projection_by_ds.append((state_joint_gather_indices, state_joint_valid_mask))
        self._action_joint_projection_by_ds.append((action_joint_gather_indices, action_joint_valid_mask))

        num_frames = len(handle.hf_dataset)
        episode_starts = handle.episode_data_index["from"].numpy()
        episode_ends = handle.episode_data_index["to"].numpy()

        reward_per_frame = np.zeros(num_frames, dtype=np.float32)
        done_per_frame = np.zeros(num_frames, dtype=bool)
        prompt_per_frame: list[str] = [""] * num_frames

        for episode_index, (episode_start, episode_end) in enumerate(zip(episode_starts, episode_ends, strict=True)):
            episode_segments = instruction_segments.get(str(episode_index), [])
            default_segments = [segment for segment in episode_segments if segment.get("track") == "default"]
            subtask_segments = [segment for segment in episode_segments if segment.get("track") == "Subtask"]

            # Coarse Subtask-track prompt as a fallback for frames not covered
            # by any `default`-track segment.
            for segment in subtask_segments:
                self._fill_prompt_range(
                    segment, int(episode_start), int(episode_end), prompt_per_frame, overwrite=False
                )

            # Fine-grained `default` prompt overrides the Subtask fallback.
            for segment in default_segments:
                self._fill_prompt_range(segment, int(episode_start), int(episode_end), prompt_per_frame, overwrite=True)
                self._mark_segment_success(
                    segment, int(episode_start), int(episode_end), reward_per_frame, done_per_frame
                )

        self._reward_per_frame_by_ds.append(reward_per_frame)
        self._done_per_frame_by_ds.append(done_per_frame)
        self._prompt_per_frame_by_ds.append(prompt_per_frame)
        if self._drop_frames_without_future_terminal_label:
            episode_boundaries = np.stack((episode_starts, episode_ends), axis=1)
            self._future_terminal_keep_by_ds.append(future_terminal_keep_mask(done_per_frame, episode_boundaries))
        else:
            self._future_terminal_keep_by_ds.append(None)
        self._camera_motion_keep_by_ds.append(
            self._build_camera_motion_keep_mask(
                handle, spec, info, action_field_descriptions, state_field_descriptions, num_frames
            )
        )

        num_done = int(done_per_frame.sum())
        logging.info(
            "AgiBot precompute for '%s': %d frames, %d episodes, %d default success events.",
            spec.name,
            num_frames,
            len(episode_starts),
            num_done,
        )

    def _build_camera_motion_keep_mask(
        self,
        handle: Any,
        spec: lerobot_rl_dataset.LeRobotDatasetSpec,
        info: dict[str, Any],
        action_field_descriptions: dict[str, Any],
        state_field_descriptions: dict[str, Any],
        num_frames: int,
    ) -> at.Bool[np.ndarray, " frames"] | None:
        """Keep mask marking which frames are valid start frames for the camera-egomotion filter.

        Reads each episode's raw action and state columns and applies every per-window and
        whole-episode rule in `CameraMotionFilter`. Returns None when no filter is configured or
        start frames were preselected externally, and all False when the leaf declares no indices
        for the base pose field an enabled base pose check reads.

        Only episodes that can actually be sampled are read: this iterates
        `self._episode_boundaries[-1]` (the current leaf's boundaries, already truncated to
        `max_num_demos` by the base class) rather than the full leaf, so a `max_num_demos`-
        capped build (e.g. norm-stats over a subsample) doesn't pay to read every parquet.
        """
        if self._camera_motion_filter is None or self._preselected_start_frames_by_dataset is not None:
            return None

        base_indices = action_field_descriptions["action/robot/velocity"]["indices"]
        waist_indices = action_field_descriptions["action/waist/position"]["indices"]
        head_indices = action_field_descriptions["action/head/position"]["indices"]
        measured_waist_indices = state_field_descriptions["state/waist/position"]["indices"]
        measured_head_indices = state_field_descriptions["state/head/position"]["indices"]
        measured_base_position_indices = state_field_descriptions["state/robot/position"]["indices"]
        measured_base_orientation_indices = state_field_descriptions["state/robot/orientation"]["indices"]
        assert len(waist_indices) == len(measured_waist_indices) == 5
        assert len(head_indices) == len(measured_head_indices)
        # Some leaves declare the base pose fields with no indices.
        assert len(measured_base_position_indices) in (0, 3)
        assert len(measured_base_orientation_indices) in (0, 4)
        missing_required_base_position = (
            self._camera_motion_filter.base_position_range_threshold is not None and not measured_base_position_indices
        )
        missing_required_base_orientation = (
            self._camera_motion_filter.base_yaw_range_threshold is not None and not measured_base_orientation_indices
        )
        if missing_required_base_position or missing_required_base_orientation:
            logging.info(
                "AgiBot camera-motion filter '%s': dropping all %d frames as start frames (the leaf records no "
                "measured base pose to check).",
                spec.name,
                num_frames,
            )
            return np.zeros(num_frames, dtype=bool)
        window_frames = round(self._camera_motion_filter.window_seconds * float(info["fps"]))
        history_frames = round(self._camera_motion_filter.history_seconds * float(info["fps"]))
        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None

        episode_parquet_paths = handle.hf_dataset.files
        keep = np.ones(num_frames, dtype=bool)
        for ep_idx, (ep_start, ep_end) in enumerate(self._episode_boundaries[-1]):
            # Frames outside the selected episode set are never sampled, so their keep
            # value is irrelevant — skip the parquet read for them.
            if keep_episode_indices is not None and ep_idx not in keep_episode_indices:
                continue
            parquet_path = episode_parquet_paths[ep_idx]
            if not parquet_path.startswith("gs://") and not os.path.exists(parquet_path):
                continue
            episode_columns = handle.hf_dataset.read_episode_columns(int(ep_idx), ["action", "observation.state"])
            episode_action = np.asarray(episode_columns["action"], dtype=np.float32)
            episode_state = np.asarray(episode_columns["observation.state"], dtype=np.float32)
            keep[int(ep_start) : int(ep_end)] = camera_motion_episode_keep(
                episode_action[:, base_indices],
                episode_action[:, waist_indices],
                episode_action[:, head_indices],
                self._camera_motion_filter,
                window_frames,
                history_frames,
                measured_waist_position=episode_state[:, measured_waist_indices],
                measured_head_position=episode_state[:, measured_head_indices],
                measured_base_position=(
                    episode_state[:, measured_base_position_indices] if measured_base_position_indices else None
                ),
                measured_base_orientation=(
                    episode_state[:, measured_base_orientation_indices] if measured_base_orientation_indices else None
                ),
            )

        logging.info(
            "AgiBot camera-motion filter '%s': dropping %d/%d frames as start frames (base/torso/head egomotion).",
            spec.name,
            int((~keep).sum()),
            num_frames,
        )
        return keep

    @staticmethod
    def _fill_prompt_range(
        segment: dict[str, Any],
        ep_start: int,
        ep_end: int,
        prompt_per_frame: list[str],
        *,
        overwrite: bool,
    ) -> None:
        instruction = str(segment.get("instruction", ""))
        if not instruction:
            return
        start = max(ep_start + int(segment["start_frame_index"]), ep_start)
        end = min(ep_start + int(segment["end_frame_index"]), ep_end)
        for frame_index in range(start, end):
            if overwrite or not prompt_per_frame[frame_index]:
                prompt_per_frame[frame_index] = instruction

    @staticmethod
    def _mark_segment_success(
        segment: dict[str, Any],
        ep_start: int,
        ep_end: int,
        reward_per_frame: np.ndarray,
        done_per_frame: np.ndarray,
    ) -> None:
        # success_frame_index is episode-local; clamp to the last in-episode
        # frame when the success event lands at (or past) the episode boundary.
        success_in_ep = int(segment["success_frame_index"])
        global_idx = ep_start + success_in_ep
        if global_idx >= ep_end:
            global_idx = ep_end - 1
        reward_per_frame[global_idx] = 1.0
        done_per_frame[global_idx] = True

    # ------------------------------------------------------------------
    # RL hooks: read from precomputed arrays instead of parquet columns.
    # ------------------------------------------------------------------

    def _reward_and_done_per_frame(self, handle: Any, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        # Rewards/dones are synthesized per frame from `instruction_segments` in
        # `_per_dataset_precompute`, not stored as parquet columns.
        del handle
        return self._reward_per_frame_by_ds[ds_idx], self._done_per_frame_by_ds[ds_idx]

    def _fabricated_terminal_indices_for_validation(self, ds_idx: int) -> None:
        # AgiBot terminals come from instruction-segment success annotations rather than the base
        # one-terminal-per-episode fabrication, even though its parquet has no reward column.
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

    # ------------------------------------------------------------------
    # Per-frame prompt override.
    # ------------------------------------------------------------------

    def _assemble_frame(
        self, lerobot_frame: dict[str, Any], ds_idx: int, local_idx: int, *, trajectory_mode: bool = False
    ) -> dict:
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

    # ------------------------------------------------------------------
    # Successor semantics: a synthesized terminal inside the action window ends the transition.
    # ------------------------------------------------------------------

    def transition_has_successor(self, ds_idx: int, local_idx: int) -> bool:
        """Whether the transition bootstraps: no segment success inside its window and a next state exists.

        `_compute_rl_fields` marks any window containing a success frame as terminated, which zeroes
        the TD bootstrap, so such transitions need no next state.
        """
        if not super().transition_has_successor(ds_idx, local_idx):
            return False
        dones = self._done_per_frame_by_ds[ds_idx]
        return not bool(np.any(dones[local_idx : local_idx + self._transition_rows(ds_idx)]))

    def _transition_successor_mask(
        self, ds_idx: int, local_indices: at.Int[np.ndarray, " transitions"]
    ) -> at.Bool[np.ndarray, " transitions"]:
        successor_mask = super()._transition_successor_mask(ds_idx, local_indices)
        window_has_done = window_contains_done(
            self._done_per_frame_by_ds[ds_idx], local_indices, self._transition_rows(ds_idx)
        )
        return successor_mask & ~window_has_done

    def _filter_global_index(self, handle: Any, spec, ds_idx: int) -> at.Bool[np.ndarray, " frames"] | None:
        """Keep mask combining terminal-label, prompt, and camera-egomotion filters.

        Drops starts after their episode's final synthesized terminal, all starts in episodes
        without a terminal, starts whose prompt the instruction filters drop, and starts rejected by the
        configured per-window or whole-episode camera-motion rules. Returns None when no filter is
        active.
        """
        del handle, spec
        keep = self._future_terminal_keep_by_ds[ds_idx]
        if self._instruction_filter_active:
            prompts = self._prompt_per_frame_by_ds[ds_idx]
            prompt_keep = np.array([not self._drops_instruction(prompt) for prompt in prompts], dtype=bool)
            keep = prompt_keep if keep is None else (keep & prompt_keep)

        camera_motion_keep = self._camera_motion_keep_by_ds[ds_idx]
        if camera_motion_keep is not None:
            keep = camera_motion_keep if keep is None else (keep & camera_motion_keep)

        if keep is None:
            return None
        logging.info(
            "AgiBotWorldLeRobotDataset ds=%d: keeping %d/%d frames as start frames.",
            ds_idx,
            int(keep.sum()),
            keep.shape[0],
        )
        return keep

    def _should_include_in_trajectory(self, ds_idx: int, local_idx: int) -> bool:
        future_terminal_keep = self._future_terminal_keep_by_ds[ds_idx]
        if future_terminal_keep is not None and not future_terminal_keep[local_idx]:
            return False
        if self._drops_instruction(self._prompt_per_frame_by_ds[ds_idx][local_idx]):
            return False
        camera_motion_keep = self._camera_motion_keep_by_ds[ds_idx]
        return camera_motion_keep is None or bool(camera_motion_keep[local_idx])
