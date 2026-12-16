"""LeRobot-format RL dataset (random-access, built on LeRobot's `delta_timestamps`).

This loader is a `torch.utils.data.Dataset`. For each global frame index, it
issues a single `LeRobotDataset[idx]` that returns — via `delta_timestamps` —
every temporally-windowed field the pipeline needs: action chunks, next
observation, chunked reward/termination, and per-view image stacks. The
per-frame dict is then assembled into the shape the repack/normalize/model
transform pipeline expects.

Design notes:
- No reservoir shuffle buffer. The standard `DataLoader(shuffle=True)` /
  `DistributedSampler` handles randomization; LeRobot's random access makes
  each read self-contained.
- No `interpolation_config` support. `action_fps` optionally resamples state/action windows
  from each dataset's native rate using the unified mappings' source interpolation rules.
- MC returns are precomputed once at construction (base class) or computed in
  closed form per frame by subclasses (RoboCOIN).
- Yields numpy dicts. JAX training on TPU consumes them directly; no torch
  tensors cross into workers besides LeRobot's internal decoding.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import copy
import dataclasses
import itertools
import json
import logging
import math
import os
import random
from typing import Any, ClassVar, Literal, NamedTuple, get_args

from etils import epath
import numpy as np
import torch
import torch.utils.data

from optimist_core import past_samples as _past_samples
import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.prompt_style as _prompt_style
import optimist_core.text_embedding_lookup as text_embedding_lookup
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.argus_step_tables as argus_step_tables
import optimist_data.lerobot_composite_video as lerobot_composite_video
from optimist_data.lerobot_dataset_gcs_utils import AspectPreservingDecodeSize
from optimist_data.lerobot_dataset_gcs_utils import DecodeSize
from optimist_data.lerobot_dataset_gcs_utils import EpisodeDisplayShapes
from optimist_data.lerobot_dataset_gcs_utils import iter_bounded_map
from optimist_data.lerobot_dataset_gcs_utils import lerobot_major_version
from optimist_data.lerobot_dataset_gcs_utils import read_dataset_info
from optimist_data.lerobot_dataset_gcs_utils import read_v3_episode_indices
import optimist_data.lerobot_shared_array as lerobot_shared_array

# `_iter_converted_episodes` prefetches episode parquet reads on a thread pool; the window caps how
# many fetched episodes wait in memory ahead of the consumer.
_EPISODE_READ_PREFETCH_THREADS = 16
_EPISODE_READ_PREFETCH_WINDOW = 32
_STATIC_CLIP_COMPUTE_THREADS = 12
_DATASET_OPEN_THREADS = 16


@dataclasses.dataclass
class LeRobotDatasetSpec:
    """Specification for a single LeRobot dataset in the mix."""

    name: str
    repo_id: str
    weight: float
    root: str | None = None

    # Positional ranks in the LeRobot dataset's sorted episode list to keep.
    # `None` keeps every episode. Used to carve out train/val splits.
    keep_episode_indices: tuple[int, ...] | None = None

    # Absolute path to this spec's composite-videos directory (precomposed mp4s from
    # `scripts/encode_composite_videos.py`), used verbatim as the parent of
    # `chunk-<NNN>/composite_<H>x<W>/`. When set alongside `ImageViewConfig`s, the loader
    # reads one composite mp4 per sample instead of decoding + composing the per-camera mp4s
    # at runtime, and the composites become mandatory (a missing one is a hard error).
    composite_videos_dir: str | None = None

    # Keep truncated transitions available to non-value objectives while marking their value
    # targets invalid. The default preserves the fail-fast value-training contract.
    mask_value_loss_on_truncation: bool = False

    # The rows' true rate (Hz) when the release stamps them at another rate, as Cosmos3-DROID stamps 14.2 Hz rows at
    # 15 fps. The loader then times rows, action windows and video frames at this rate; frames are still addressed by
    # row. None means the stamped rate (`info.json`'s fps) is right. A spec with its own rate reads per-camera videos,
    # not composites.
    row_rate_hz: float | None = dataclasses.field(default=None, metadata={"dataset_cache_key": "omit_if_default"})

    # How much earlier (s) the commanded gripper is read than its frame, so that every dataset's gripper command leads
    # the fingers' motion in the video by the same time (see `DataConfigFactory.commanded_action_delay_seconds`);
    # negative reads it later. Rounded to whole rows; reads before the episode start or past its end take its first or
    # last command. None leaves the loader's own built-in delay
    # (`BaseLeRobotRlDataset._builtin_commanded_action_delay_s`) in place, which applies whatever the action source; a
    # number replaces it and needs `achieved_actions` with `commanded_action_groups`.
    commanded_action_delay_s: float | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )

    def has_composites(self) -> bool:
        return self.composite_videos_dir is not None


# Where a loader gets the placement of a bimanual dataset's two arm bases when the data records none. "estimated" is
# the loader's own estimate (a robot description or an overhead image); "audited" is a placement the inter-arm
# geometry audit settled: its own measurement, with the uncertainty it states, or the robot's published description or
# setup figure. A factory reports its placement as an estimate unless it selects "audited"
# (`DataConfigFactory.has_estimated_arm_placement`).
ArmPlacement = Literal["estimated", "audited"]

# How `state_history_lag_seconds` map onto a dataset's native frames. "exact" requires every lag to be a whole number
# of frames and raises otherwise; "nearest_frame" snaps each lag to the nearest frame (see
# `BaseLeRobotRlDataset._state_history_frames`).
StateHistoryLagRounding = Literal["exact", "nearest_frame"]

# The order of the rows of `observation/state_history` and `observation/state_history_is_pad`: "most_recent_first" lists
# the lags by ascending seconds before the current frame, "oldest_first" by descending.
StateHistoryRowOrder = Literal["most_recent_first", "oldest_first"]


# Snap continuous-time offsets up to the nearest exact 1/fps multiple. Without snapping, configs
# like 4 Hz over a 30 fps dataset request half-frame timestamps (0.25s = frame 7.5) and lerobot's
# `check_delta_timestamps` rejects them.
def _snap_offsets_to_fps(offsets: Sequence[float], fps: float) -> list[float]:
    return [frame_offset / fps for frame_offset in text_embedding_lookup.offsets_in_whole_frames(offsets, fps)]


# =============================================================================
# Per-dataset train/val split
# =============================================================================
# Shared by every `discover_*_specs` helper so the carve-out is deterministic
# across loaders: every dataset uses the same 5% holdout fraction and the same
# shuffle seed. `max(1, ...)` on the val side ensures very small tasks still
# contribute one held-out episode.

VAL_SPLIT_RATIO = 0.05
SPLIT_SEED = 86


def split_episode_indices(
    num_episodes: int,
    split: Literal["train", "val", "all"],
    *,
    force_val_only: bool = False,
) -> list[int]:
    """Per-dataset deterministic train/val episode split.

    ``force_val_only=True`` pins every episode to the val side (used for repos
    held entirely out of training, e.g. RoboCOIN's ``VAL_ONLY_REPOS``).
    """
    if split == "all" or num_episodes == 0:
        return list(range(num_episodes))
    if force_val_only:
        return list(range(num_episodes)) if split == "val" else []
    val_count = max(1, int(num_episodes * VAL_SPLIT_RATIO))
    train_count = num_episodes - val_count
    indices = list(range(num_episodes))
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(indices)
    if split == "train":
        return sorted(indices[:train_count])
    return sorted(indices[train_count:])


def read_num_episodes(lerobot_dir: str) -> int | None:
    """Episode count from ``meta/episodes.jsonl``, falling back to
    ``meta/info.json:total_episodes``. Returns None if neither file exists.

    ``etils.epath`` reads a ``gs://`` root straight from GCS and a local path
    (e.g. a shard mirror) from disk.
    """
    meta_dir = epath.Path(os.path.expanduser(lerobot_dir)) / "meta"
    episodes_path = meta_dir / "episodes.jsonl"
    if episodes_path.is_file():
        return sum(1 for line in episodes_path.read_text().splitlines() if line.strip())
    info_path = meta_dir / "info.json"
    if info_path.is_file():
        return int(json.loads(info_path.read_text()).get("total_episodes", 0))
    return None


def read_sorted_episode_indices(lerobot_dir: str) -> list[int]:
    """Sorted ``episode_index`` field values from LeRobot v2.1 or v3 metadata.

    This is the canonical positional-rank → field-index map for per-episode sharding: a keep set
    is expressed as 0-based positional ranks (the space of ``keep_episode_indices`` and
    ``shard_keep_indices``). In v2, rank ``r`` backs the per-episode files named for field index
    ``read_sorted_episode_indices(root)[r]``. In v3, the same sorted field index selects packed-file
    routing metadata. Positional ranks and field indices coincide for a contiguous dataset but differ
    for a gappy one (e.g. ABC-130k, where some episodes failed to convert so ``total_episodes`` is
    below ``max_episode_index + 1``). The ordering matches ``load_hf_dataset``'s
    ``sorted(meta.episodes)``. V2 metadata supports ``gs://`` and local paths via ``etils.epath``;
    v3 metadata currently requires a local or mounted path.
    """
    episodes_path = epath.Path(os.path.expanduser(lerobot_dir)) / "meta" / "episodes.jsonl"
    if episodes_path.is_file():
        field_indices = [
            int(json.loads(line)["episode_index"]) for line in episodes_path.read_text().splitlines() if line.strip()
        ]
        return sorted(field_indices)

    try:
        return read_v3_episode_indices(lerobot_dir)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"no v2 or v3 episode metadata under {lerobot_dir} (needed for rank→field episode mapping)"
        ) from error


def excluded_episode_positions(
    native_episode_indices: Iterable[int], excluded_episodes: Iterable[int]
) -> frozenset[int]:
    """The positional ranks (the space of `keep_episode_indices`) of `excluded_episodes` among the sorted
    `native_episode_indices`.

    Every excluded episode must be one of `native_episode_indices`; a table reader checks that first, with the message
    that names its table.
    """
    position_of_episode = {episode: position for position, episode in enumerate(sorted(native_episode_indices))}
    return frozenset(position_of_episode[episode] for episode in excluded_episodes)


# Discovery reads a few small metadata objects per dataset directory, each a round trip on a GCS
# root, so the directories are inspected concurrently.
_DISCOVERY_WORKERS = 32


def discover_concurrently[Item, Result](
    inspect: Callable[[Item], Result | None], items: Iterable[Item]
) -> list[Result]:
    """Run `inspect` on every item concurrently and keep its non-None results in the items' order."""
    return [result for result in iter_bounded_map(inspect, items, max_workers=_DISCOVERY_WORKERS) if result is not None]


def normalize_spec_weights(specs: Sequence[LeRobotDatasetSpec]) -> tuple[LeRobotDatasetSpec, ...]:
    """Scale per-spec ``weight`` hints so they sum to 1.0 (a probability distribution).

    Each ``discover_*_specs`` walk assigns a relative mixing hint to every leaf;
    ``BaseLeRobotRlDataset`` enforces that the kept weights sum to 1.0. Returns an
    empty tuple for an empty input, and leaves an all-zero set untouched.
    """
    if not specs:
        return ()
    total_weight = sum(spec.weight for spec in specs)
    if total_weight > 0:
        specs = [dataclasses.replace(spec, weight=spec.weight / total_weight) for spec in specs]
    return tuple(specs)


# =============================================================================
# Motionless-clip filter
# =============================================================================


def any_true_within_window(
    flags: at.Bool[np.ndarray, " frames"], *, lookback_frames: int, lookahead_frames: int
) -> at.Bool[np.ndarray, " frames"]:
    """Mark frames with any true flag in the inclusive, array-clamped window around them."""
    if lookback_frames < 0 or lookahead_frames < 0:
        raise ValueError(f"Window extents must be non-negative, got {lookback_frames=} {lookahead_frames=}.")
    num_frames = flags.shape[0]
    # prefix_count[i] = number of True flags in flags[:i].
    prefix_count = np.zeros(num_frames + 1, dtype=np.int64)
    prefix_count[1:] = np.cumsum(flags.astype(np.int64))
    window_start = np.maximum(np.arange(num_frames) - lookback_frames, 0)
    window_end = np.minimum(np.arange(num_frames) + lookahead_frames + 1, num_frames)
    return (prefix_count[window_end] - prefix_count[window_start]) > 0


def window_range(
    values: at.Float[np.ndarray, " frames"], *, lookback_frames: int, lookahead_frames: int
) -> at.Float[np.ndarray, " frames"]:
    """Compute each frame's value range (max - min) over the inclusive, array-clamped window around it."""
    if lookback_frames < 0 or lookahead_frames < 0:
        raise ValueError(f"Window extents must be non-negative, got {lookback_frames=} {lookahead_frames=}.")
    if values.shape[0] == 0:
        return values.copy()
    # Repeating the boundary values leaves every clamped window's extremes unchanged, which turns
    # the clamped windows into one fixed-width sliding window over the padded array.
    padded = np.pad(values, (lookback_frames, lookahead_frames), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, lookback_frames + lookahead_frames + 1)
    return windows.max(axis=1) - windows.min(axis=1)


@dataclasses.dataclass(frozen=True)
class StaticClipFilter:
    """Thresholds for dropping start frames whose entire action chunk is motionless.

    A start frame is dropped when every action in its chunk deviates from the chunk's first action
    by strictly less than the applicable threshold: `position_threshold_meters` for each
    end-effector position, `orientation_threshold_radians` for each orientation, the waist joint and every
    joint of an arm's joint block (in a robot's own joint space), and `gripper_threshold` for each gripper. The start is retained when any block reaches or exceeds its
    threshold at any point in the chunk.

    Thresholds apply in the unified action space, so one setting covers every embodiment in a joint
    mix. Action blocks come from the mapping's target spec; a block the filter cannot bound (e.g.
    `base_velocity`, whose units are neither a pose nor an angle) raises rather than passing
    unchecked.
    """

    position_threshold_meters: float = 0.001
    orientation_threshold_radians: float = 0.02
    gripper_threshold: float = 0.004

    def __post_init__(self) -> None:
        for name in ("position_threshold_meters", "orientation_threshold_radians", "gripper_threshold"):
            threshold = getattr(self, name)
            if threshold <= 0:
                raise ValueError(f"StaticClipFilter.{name} must be positive, got {threshold}")


def _quaternion_angle(
    reference: at.Float[np.ndarray, "*b 4"], other: at.Float[np.ndarray, "*b 4"]
) -> at.Float[np.ndarray, "*b"]:
    """Rotation angle in radians between two xyzw quaternion batches.

    Uses the absolute dot product, so the double cover (q and -q are the same rotation) contributes
    no spurious angle.
    """
    cosine_half_angle = np.abs(np.sum(reference * other, axis=-1))
    norms = np.linalg.norm(reference, axis=-1) * np.linalg.norm(other, axis=-1)
    return 2.0 * np.arccos(np.clip(cosine_half_angle / np.maximum(norms, 1e-8), -1.0, 1.0))


def static_clip_episode_keep(
    unified_actions: at.Float[np.ndarray, "frames action_dim"],
    action_space: state_action_spaces.StateActionSpaceSpec,
    static_clip_filter: StaticClipFilter,
    chunk_frames: int,
    *,
    mapped_target_spans: set[tuple[int, int]] | None = None,
) -> at.Bool[np.ndarray, " frames"]:
    """Which start frames of one episode carry any motion within their action chunk.

    Chunks are clamped at the episode end exactly as the loader's `delta_timestamps` gather is, so a
    start near the end repeats the final action instead of running past it — which makes such a
    chunk motionless in its tail by construction.
    """
    num_frames = unified_actions.shape[0]
    chunk_indices = np.minimum(np.arange(num_frames)[:, None] + np.arange(chunk_frames)[None, :], num_frames - 1)

    def chunked(
        frame_values: at.Float[np.ndarray, "frames dims"],
    ) -> tuple[at.Float[np.ndarray, "frames chunk dims"], at.Float[np.ndarray, "frames 1 dims"]]:
        """Each start's chunk of values, and the first chunk row every other row is compared against."""
        chunk = frame_values[chunk_indices]
        return chunk, chunk[:, 0:1, :]

    motionless = np.ones(num_frames, dtype=bool)
    for dimension in action_space.dimensions:
        if mapped_target_spans is not None and (dimension.start_idx, dimension.end_idx) not in mapped_target_spans:
            continue
        frame_values = unified_actions[:, dimension.start_idx : dimension.end_idx]
        if dimension.name.endswith("_eef_position"):
            block, reference = chunked(frame_values)
            deviation = np.linalg.norm(block - reference, axis=-1)
            threshold = static_clip_filter.position_threshold_meters
        elif dimension.interpolation_type == "slerp":
            assert dimension.end_idx - dimension.start_idx == 4
            block, reference = chunked(frame_values)
            deviation = _quaternion_angle(reference, block)
            threshold = static_clip_filter.orientation_threshold_radians
        elif dimension.interpolation_type == "rotation_6d":
            # Convert each frame once, then gather: chunk rows are shifted copies of the same frames,
            # so converting the gathered chunks would redo every frame's matrix-to-quaternion
            # conversion `chunk_frames` times.
            block, reference = chunked(state_action_spaces.rot6d_to_quat_xyzw_np(frame_values))
            deviation = _quaternion_angle(reference, block)
            threshold = static_clip_filter.orientation_threshold_radians
        elif dimension.name.endswith("_gripper"):
            block, reference = chunked(frame_values)
            deviation = np.abs(block - reference).max(axis=-1)
            threshold = static_clip_filter.gripper_threshold
        elif dimension.name == "waist" or dimension.name.endswith("_arm_joints"):
            block, reference = chunked(frame_values)
            deviation = np.abs(block - reference).max(axis=-1)
            threshold = static_clip_filter.orientation_threshold_radians
        else:
            raise ValueError(
                f"StaticClipFilter cannot bound action block {dimension.name!r} "
                f"({dimension.interpolation_type}); it has no pose, angle or gripper interpretation."
            )
        motionless &= (deviation < threshold).all(axis=1)
    return ~motionless


def require_gripper_openings(
    state: at.Float[np.ndarray, "*b state_dim"], state_space: state_action_spaces.StateActionSpaceSpec, *, sample: str
) -> None:
    """Raise unless every gripper opening of `state` (`state_space`'s `*_gripper` dimensions) is finite.

    A video model that hides the gripper input from samples without openings reads a non-finite opening as "none",
    so one that a robot dataset produces by mistake would otherwise train unnoticed.
    """
    for dimension in state_space.dimensions:
        if not dimension.name.endswith("_gripper"):
            continue
        if not np.isfinite(state[..., dimension.start_idx : dimension.end_idx]).all():
            raise ValueError(
                f"{sample}: the state's {dimension.name} opening is not finite, and this dataset does not hand out "
                "samples without gripper openings."
            )


# =============================================================================
# BaseLeRobotRlDataset
# =============================================================================


class _ValidationPosition(NamedTuple):
    """One (trajectory, start) position in the validation schedule.

    Internal output of `_iter_validation_positions`, consumed by
    `iter_validation_samples` while decoding selected frames.
    """

    traj_idx: int
    ds_idx: int
    repo_id: str
    # Positional episode rank in this dataset, or -1 when no boundary starts at ep_start.
    episode_idx: int
    sample_idx: int
    local_idx: int
    frame_in_episode: int
    is_last_sample: bool


def _stack_frame_sequence(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack canonical frame dictionaries along a leading trajectory axis."""
    stacked: dict[str, Any] = {}
    for key, first_value in frames[0].items():
        if isinstance(first_value, Mapping):
            stacked[key] = {
                nested_key: np.stack([np.asarray(frame[key][nested_key]) for frame in frames])
                for nested_key in first_value
            }
        else:
            stacked[key] = np.stack([np.asarray(frame[key]) for frame in frames])
    return stacked


@dataclasses.dataclass(frozen=True)
class SampledSuccessorFramePlan:
    """Successor frames required by the transitions sampled from one repository.

    `episode_boundaries` contains every episode exposed by the loader as a half-open frame range.
    `successor_frame_indices` contains the sorted repository-local successor-state frame indices
    needed by sampled transitions. `frame_indices_by_episode` contains one variable-length slice of
    those indices for each boundary row. `num_sampled_start_frames` counts transition starts after
    all loader filters and start-stride selection.
    """

    episode_boundaries: at.Int[np.ndarray, "episodes 2"]
    successor_frame_indices: at.Int[np.ndarray, " successor_frames"]
    frame_indices_by_episode: tuple[at.Int[np.ndarray, " _"], ...]
    num_sampled_start_frames: int

    @property
    def num_frames(self) -> int:
        """Number of frames spanned by the loader's episode boundaries."""
        return int(self.episode_boundaries[-1, 1]) if self.episode_boundaries.size else 0


def _select_sampleable_frames(
    episode_boundaries: at.Int[np.ndarray, "episodes 2"],
    *,
    keep_episode_indices: set[int] | None,
    keep_mask: at.Bool[np.ndarray, " frames"] | None,
    start_stride: int,
    repo_id: str,
    max_episode_frames: int | None = None,
) -> at.Int[np.ndarray, " sampleable_frames"]:
    """Dataset-local frame indices that may be sampled from one dataset spec.

    Restricts to `keep_episode_indices` (the per-host shard's slice, or None for all of
    them), `keep_mask` (None keeps every frame), the start-stride grid, and (when
    `max_episode_frames` is set) drops episodes longer than that many frames outright.
    """
    # Build the grid per episode before masking. Filtering first would shift the stride
    # every time a frame was excluded. Keep indices in arrays even for very large datasets.
    sampleable: list[at.Int[np.ndarray, " sampleable_frames"]] = []
    num_dropped_too_long = 0
    for episode_position, (episode_start, episode_end) in enumerate(episode_boundaries):
        if keep_episode_indices is not None and episode_position not in keep_episode_indices:
            continue
        start, end = int(episode_start), int(episode_end)
        if max_episode_frames is not None and end - start > max_episode_frames:
            num_dropped_too_long += 1
            continue
        frames = np.arange(start, end, start_stride, dtype=np.int64)
        if keep_mask is not None:
            frames = frames[keep_mask[frames]]
        if frames.size:
            sampleable.append(frames)
    if num_dropped_too_long:
        logging.info(
            "Dropped %d episode(s) from repo '%s' exceeding max length (> %d frames).",
            num_dropped_too_long,
            repo_id,
            max_episode_frames,
        )
    return np.concatenate(sampleable) if sampleable else np.empty(0, dtype=np.int64)


class ExtractedTransition(NamedTuple):
    """One frame's state/action projected into the model's coordinate space.

    Return type of `_extract_state_and_actions` (base class and every subclass
    override). `next_*` are populated only in `rl_mode`; outside it they are None.
    `video_conditioning_actions` is the configured prefix of the current action window and is
    populated independently of `rl_mode`.

    All action fields are in the dataset's native layout; the base assembler maps them into the
    unified space afterwards. With `achieved_actions`, they hold future rows of the *state* window
    (the states the robot reached), so they are in the native state layout rather than the native
    action layout. `chunk_source_dim` is therefore the native action width, or with `achieved_actions`
    the native state width, plus the native action width with `commanded_action_groups`, which
    appends the commanded action row to each state row.

    `state_history` holds the native-layout states at the configured `state_history_lag_seconds`
    before the current frame, in `state_history_row_order`, and is None when no lags are configured.
    `action_history` holds the `action_history_steps` poses reached before the current one (oldest
    first), built exactly like the action chunk, and is None without an action history.

    `chunk_delta_reference` is set by loaders whose actions live in another space than the state (YAM joint-space
    actions with an end-effector state): the current frame in the native action layout, which chunk-wise deltas
    then subtract instead of the state. None otherwise.
    """

    current_state: at.Float[np.ndarray, " state_dim"]
    next_state: at.Float[np.ndarray, " state_dim"] | None
    current_actions: at.Float[np.ndarray, "action_horizon chunk_source_dim"]
    next_actions: at.Float[np.ndarray, "action_horizon chunk_source_dim"] | None
    video_conditioning_actions: at.Float[np.ndarray, "video_action_horizon chunk_source_dim"] | None = None
    state_history: at.Float[np.ndarray, "history_steps state_dim"] | None = None
    # Chunk rows of steps `-action_history_steps - 1 .. -2`, oldest first: the poses reached at steps
    # `-action_history_steps .. -1`, built by the action chunk's rule; None without an action history.
    action_history: at.Float[np.ndarray, "history_steps chunk_source_dim"] | None = None
    chunk_delta_reference: at.Float[np.ndarray, " chunk_source_dim"] | None = None


def _pad_action_tail(
    actions: at.Float[np.ndarray, "steps dim"], last_real_step: int
) -> at.Float[np.ndarray, "steps dim"]:
    """Repeat the last real action without mutating a window shared with another chunk.

    A fully padded window has no such action. Leave its clamped rows intact.
    """
    if 0 <= last_real_step < len(actions) - 1:
        actions = actions.copy()
        actions[last_real_step + 1 :] = actions[last_real_step]
    return actions


def unscored_action_mask(
    action_mapping: state_action_spaces.ActionSpaceMapping, unscored_action_groups: tuple[str, ...]
) -> at.Bool[np.ndarray, " target_dim"]:
    """`action_mapping`'s action mask (the unified dimensions it populates) with `unscored_action_groups` cleared.

    Each sample's `action_mask` marks the dimensions the action loss scores, so clearing a group trains nothing on
    it for this dataset, e.g. the grippers of a dataset that recorded no gripper commands. Raises ValueError for a
    group the unified action space lacks or the mapping does not populate.
    """
    action_mask = action_mapping.get_action_mask()
    groups_by_name = {group.name: group for group in action_mapping.target_spec.dimensions}
    if unknown_groups := sorted(set(unscored_action_groups) - groups_by_name.keys()):
        raise ValueError(
            f"Unscored groups {unknown_groups} are not groups of the unified action space ({sorted(groups_by_name)})."
        )
    for group_name in unscored_action_groups:
        group = groups_by_name[group_name]
        if not action_mask[group.start_idx : group.end_idx].all():
            raise ValueError(f"Unscored group {group_name!r} is not populated by the dataset's action mapping.")
        action_mask[group.start_idx : group.end_idx] = False
    return action_mask


# The frame rate at which `use_flora_step_returns` applies the loader's per-row discount as given.
FLORA_RETURN_DISCOUNT_FPS = 30.0

# Which step a now/next prompt (`use_now_next_prompts`) names for a frame outside every usable step. "toward_next_step"
# names the step the frame works toward, the next to start. "covering_step_only" names none, so the sample falls back to
# the other table's steps and then to its own prompt.
NowNextStepRule = Literal["toward_next_step", "covering_step_only"]
DEFAULT_NOW_NEXT_STEP_RULE: NowNextStepRule = "toward_next_step"


class BaseLeRobotRlDataset(torch.utils.data.Dataset):
    """Random-access LeRobot RL dataset.

    Subclass hooks:
        `_extra_delta_timestamps(fps)` → dict to merge into delta_timestamps
            (fetch extra per-frame windows, e.g., `steps_to_subtask_end`).
        `_reward_and_done_per_frame(handle, ds_idx)` → `([num_frames], [num_frames])`
            raw reward and done mask feeding the MC scan; `None` opts out for
            datasets that compute returns elsewhere. Default reads the reward column,
            or fabricates a sparse terminal reward when there is none.
        `_filter_global_index(handle, spec, ds_idx)` → optional `[num_frames]`
            bool mask of valid frames (e.g., drop pre-subtask null frames,
            drop non-30fps datasets). Default: keep all.
    """

    # Rate the action and state windows are delivered at; see `__init__`. A class-level default so
    # a loader assembled without running `__init__` (tests, precompute stubs) reads native windows.
    _action_fps: float | None = None
    # Native rows ahead of t read to construct action t when the source provides no command.
    _commanded_action_offset_frames: int = 0
    # Some readers tolerate sub-microframe rounding at exact frame boundaries. This affects eligible starts.
    _read_window_tolerance_frames: float = 0.0
    # Unified action groups kept on the commanded action under `achieved_actions`; see `__init__`. Class-level
    # for the same reason, so such a loader builds purely achieved chunks.
    _commanded_action_groups: tuple[str, ...] = ()
    # Seconds earlier than its frame that a dataset whose spec sets no `commanded_action_delay_s` reads the commanded
    # gripper, for loaders whose gripper command has always led the video by that long (`_commanded_gripper_columns`).
    _builtin_commanded_action_delay_s: float = 0.0
    # Steps of the action history; see `__init__`. Class-level for the same reason.
    _action_history_steps: int = 0

    # Names of the large per-frame precompute attributes (lists with one `np.ndarray | None`
    # entry per sub-dataset) served to spawned DataLoader workers through the shared backing
    # file instead of the worker pickle (see `SharedArrayBacking`). `*_prompt_list_attrs` hold
    # one `list[str]` per sub-dataset; they are deduped into a unique-string table plus a shared
    # int32 index array. Subclasses override with their own attributes added.
    _shared_pickle_dataset_wide_array_attrs: ClassVar[tuple[str, ...]] = ("_global_index",)
    _shared_pickle_numeric_array_attrs: ClassVar[tuple[str, ...]] = ("_mc_returns",)
    _shared_pickle_prompt_list_attrs: ClassVar[tuple[str, ...]] = ()
    # Class default for dataset caches pickled without this attribute.
    _latent_prompt_frame_offsets: tuple[tuple[float, ...], ...] | None = None
    # Same reason: a loader assembled without running `__init__` (tests, pickled caches) fetches no state history.
    _state_history_lag_seconds: tuple[float, ...] = ()
    _state_history_lag_rounding: StateHistoryLagRounding = "exact"
    _state_history_row_order: StateHistoryRowOrder = "most_recent_first"
    # Delta-timestamp columns that hold a state window and so lead with the state history rows; see
    # `_merge_delta_offsets`. Subclasses that mirror the state window onto other columns add them.
    _state_window_delta_keys: ClassVar[tuple[str, ...]] = ("observation.state",)
    # Play-by-play steps that replace the dataset's prompts in the episodes they label (see
    # `attach_argus_step_table`).
    _argus_step_prompts: argus_step_tables.EpisodeStepPrompts | None = None
    # Flora's subtask steps, drawn instead of the Argus steps with probability `_flora_step_probability` in episodes
    # both label (see `attach_flora_step_table`).
    _flora_step_prompts: argus_step_tables.EpisodeStepPrompts | None = None
    # Whether `_mc_returns` hold returns toward the end of the current Flora step (see `use_flora_step_returns`).
    _flora_step_returns: bool = False
    _flora_step_probability: float = 1.0
    # Whether samples carry the transition from their start frame to the end of their prediction video, toward the
    # goal their prompt names, some of them relabelled with a goal their clip does not reach (see
    # `use_flora_goal_transitions`).
    _flora_goal_transitions: bool = False
    # Whether every latent reads one prompt naming the current and next steps (see `use_now_next_prompts`).
    _now_next_prompts: bool = False
    _now_next_step_rule: NowNextStepRule = DEFAULT_NOW_NEXT_STEP_RULE
    # Whether those prompts name the step after the current one (see `use_now_next_prompts`).
    _now_next_prompts_include_next: bool = True

    # Arms the dataset records nothing for and whether samples carry `arm_present` (`configure_arm_presence`).
    _absent_arms: tuple[str, ...] = ()
    _emits_arm_present: bool = False

    def __init__(
        self,
        datasets: Sequence[LeRobotDatasetSpec],
        *,
        action_chunk_size: int,
        video_conditioning_action_horizon: int | None = None,
        rl_mode: bool = False,
        discount: float = 0.99,
        reward_scale: float = 1.0,
        reward_bias: float = 0.0,
        image_obs_keys: Sequence[str] = (),
        include_images: bool = True,
        image_views: Sequence[image_view_config.ImageViewConfig] = (),
        camera_crop: image_view_config.CameraCropConfig | None = None,
        max_num_demos: int | None = None,
        unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        target_image_size: tuple[int, int] | None = None,
        start_stride: int = 1,
        skip_subtask_instructions: tuple[str, ...] = (),
        keep_subtask_instructions: tuple[str, ...] = (),
        max_episode_length_seconds: float | None = None,
        static_clip_filter: StaticClipFilter | None = None,
        achieved_actions: bool = False,
        commanded_action_groups: tuple[str, ...] = (),
        unscored_action_groups: tuple[str, ...] = (),
        action_history_steps: int = 0,
        action_fps: float | None = None,
        compute_mc_returns: bool = True,
        verify_composite_paths: bool = True,
        preselected_start_frames_by_dataset: Mapping[int, Sequence[int]] | None = None,
        shared_array_directory: str | None = None,
        shared_array_minimum_free_bytes: int = 0,
        latent_prompt_frame_offsets: Sequence[Sequence[float]] | None = None,
        state_history_lag_seconds: Sequence[float] = (),
        state_history_lag_rounding: StateHistoryLagRounding = "exact",
        state_history_row_order: StateHistoryRowOrder = "most_recent_first",
    ):
        if max_num_demos is not None and max_num_demos <= 0:
            raise ValueError(f"max_num_demos must be a positive integer, got {max_num_demos}")
        # The action history is the `action_history_steps` poses reached before the current one on the chunk's step
        # grid (`action_fps`, or each dataset's own rate), built by the chunk's rule (chunk row for step `k` is the
        # state reached at step `k + 1` plus the commanded groups at step `k`) for steps
        # `-action_history_steps - 1 .. -2`. Step -1 is left out: it reaches the current pose, which every row is
        # later expressed relative to. See `_num_history_window_steps`.
        if action_history_steps < 0:
            raise ValueError(f"action_history_steps must be non-negative, got {action_history_steps}.")
        if action_history_steps and not achieved_actions:
            raise ValueError(
                "action_history_steps extends the achieved-action chunk into the past, so it requires achieved_actions."
            )
        self._action_history_steps = action_history_steps
        if max_episode_length_seconds is not None and max_episode_length_seconds <= 0:
            raise ValueError(f"max_episode_length_seconds must be positive, got {max_episode_length_seconds}")
        if start_stride <= 0:
            raise ValueError(f"start_stride must be positive, got {start_stride}")
        self._shared_arrays = lerobot_shared_array.SharedArrayBacking(
            directory=shared_array_directory,
            minimum_free_bytes=shared_array_minimum_free_bytes,
        )
        if video_conditioning_action_horizon is not None and video_conditioning_action_horizon < action_chunk_size:
            raise ValueError(
                "video_conditioning_action_horizon must be at least action_chunk_size; "
                f"got {video_conditioning_action_horizon} < {action_chunk_size}."
            )
        assert abs(sum(d.weight for d in datasets) - 1.0) < 1e-6, "Dataset weights must sum to 1.0"

        # Exact subtask-instruction strings deciding which transitions reach the global index:
        # `skip` is a blocklist, `keep` an allowlist (empty keeps everything). `_drops_instruction`
        # combines them; subclasses call it from `_filter_global_index` against their own per-frame
        # instruction source (RoboCOIN subtask slots, AgiBot per-frame prompt).
        self._skip_subtask_instructions = frozenset(skip_subtask_instructions)
        self._keep_subtask_instructions = frozenset(keep_subtask_instructions)
        # Episodes longer than this wall-clock duration are dropped entirely from the sample index
        # (converted to a per-dataset frame count via each dataset's fps). None keeps every episode.
        self._max_episode_length_seconds = max_episode_length_seconds
        # Start frames whose whole action chunk is motionless are dropped from the sample index.
        # Applied alongside `_filter_global_index` rather than inside it, so norm-stats iteration —
        # which reuses that hook — keeps describing the unfiltered action space. None disables it.
        self._static_clip_filter = static_clip_filter
        if latent_prompt_frame_offsets is not None and any(not offsets for offsets in latent_prompt_frame_offsets):
            raise ValueError("Every latent must cover at least one frame offset.")
        # Per video latent, the frame offsets (seconds) it covers; each sample then also carries the prompt of
        # every latent (`latent_prompts`). None keeps the start frame's prompt alone.
        self._latent_prompt_frame_offsets = (
            None
            if latent_prompt_frame_offsets is None
            else tuple(tuple(float(offset) for offset in offsets) for offsets in latent_prompt_frame_offsets)
        )
        state_history_lags = tuple(float(lag) for lag in state_history_lag_seconds)
        if any(not (math.isfinite(lag) and lag > 0) for lag in state_history_lags):
            raise ValueError(f"state_history_lag_seconds must all be positive and finite, got {state_history_lags}.")
        if any(later <= earlier for earlier, later in itertools.pairwise(state_history_lags)):
            raise ValueError(f"state_history_lag_seconds must be strictly increasing, got {state_history_lags}.")
        # Seconds before the start frame whose states each sample also carries (`observation/state_history`), in
        # `state_history_row_order`. Empty fetches no history.
        self._state_history_lag_seconds = state_history_lags
        if state_history_row_order not in get_args(StateHistoryRowOrder):
            raise ValueError(
                f"state_history_row_order must be one of {get_args(StateHistoryRowOrder)}, "
                f"got {state_history_row_order!r}."
            )
        self._state_history_row_order = state_history_row_order
        if state_history_lag_rounding not in get_args(StateHistoryLagRounding):
            raise ValueError(
                f"state_history_lag_rounding must be one of {get_args(StateHistoryLagRounding)}, "
                f"got {state_history_lag_rounding!r}."
            )
        self._state_history_lag_rounding = state_history_lag_rounding
        if preselected_start_frames_by_dataset is not None:
            expected_dataset_indices = set(range(len(datasets)))
            if set(preselected_start_frames_by_dataset) != expected_dataset_indices:
                raise ValueError(
                    "Preselected start frames must cover every dataset index exactly; "
                    f"expected {sorted(expected_dataset_indices)}, got {sorted(preselected_start_frames_by_dataset)}."
                )
        self._preselected_start_frames_by_dataset = preselected_start_frames_by_dataset

        # Start-frame subsampling grid: transitions start only at frames
        # `episode_start + start_stride * m`. Defaults to 1 (every frame).
        self._start_stride = start_stride

        self._datasets = list(datasets)
        self._action_chunk_size = action_chunk_size
        self._video_conditioning_action_horizon = video_conditioning_action_horizon
        # Rate the action and state windows are delivered at. A dataset whose fps differs has its
        # windows fetched at the native rate over the same span and resampled (see
        # `_resample_windows_to_action_fps`); None keeps every dataset at its own fps.
        self._action_fps = action_fps
        if action_fps is not None and action_fps <= 0:
            raise ValueError(f"action_fps must be positive when set, got {action_fps}")
        self._rl_mode = rl_mode
        self._discount = discount
        self._reward_scale = reward_scale
        self._reward_bias = reward_bias
        self._include_images = include_images
        self._image_obs_keys = tuple(image_obs_keys) if include_images else ()
        self._image_views = tuple(image_views)
        # Composite-only datasets use this source to reconstruct the positional camera observations
        # expected by a per-camera policy. It is only read when images are included.
        if camera_crop is not None:
            if not self._image_views:
                raise ValueError("camera_crop crops the cameras of image views, but no image_views are configured.")
            precomposed_specs = [spec.name for spec in datasets if spec.has_composites()]
            if precomposed_specs:
                raise ValueError(
                    f"camera_crop crops each camera before tiling, but {len(precomposed_specs)} specs read precomposed "
                    f"composite videos (e.g. {precomposed_specs[:3]}); clear their composite video source so the "
                    "loader decodes per-camera videos."
                )
            if target_image_size is not None:
                raise ValueError(
                    f"camera_crop sizes each camera's decode from its tile and narrowest crop window, so "
                    f"target_image_size must be None, got {target_image_size}."
                )
        self._camera_crop = camera_crop
        self._composite_videos = lerobot_composite_video.CompositeVideoReader(image_views=self._image_views)
        # Composite clip offsets become frame indices at the video's stamped rate, not at a spec's own row rate.
        decodes_composites = include_images and bool(self._composite_videos.views)
        row_rate_composite_specs = [
            spec.name for spec in self._datasets if spec.has_composites() and spec.row_rate_hz is not None
        ]
        if decodes_composites and row_rate_composite_specs:
            raise ValueError(
                f"{len(row_rate_composite_specs)} specs with their own row rate read composite videos (e.g. "
                f"{row_rate_composite_specs[:3]}); clear their composite video source so the loader decodes per-camera "
                "videos."
            )
        self._unified_action_space_mapping = unified_action_space_mapping
        self._unified_state_mapping = unified_state_mapping
        self._target_image_size = target_image_size

        # Action chunks are built from the commanded `action` column, or, with `achieved_actions`,
        # from the measured state at the following frames. With `commanded_action_groups`, each chunk
        # row is the reached state row followed by the commanded action row, and the chunk mapping
        # reads the named unified groups from the action half. The chunk mapping projects whichever
        # native layout the chunks are in into the unified action space.
        if commanded_action_groups and not achieved_actions:
            raise ValueError(
                f"commanded_action_groups={commanded_action_groups} requires achieved_actions: without it every "
                "group is already commanded."
            )
        self._achieved_actions = achieved_actions
        self._commanded_action_groups = commanded_action_groups
        self._action_chunk_mapping = unified_action_space_mapping
        if achieved_actions:
            if unified_action_space_mapping is None or unified_state_mapping is None:
                raise ValueError(
                    "achieved_actions requires both unified_action_space_mapping and unified_state_mapping: "
                    "achieved chunks are measured states re-encoded into the unified action space."
                )
            self._action_chunk_mapping = state_action_spaces.achieved_action_mapping(
                unified_state_mapping, unified_action_space_mapping, commanded_action_groups=commanded_action_groups
            )

        if self._action_chunk_mapping is not None:
            self._unified_action_mask = unscored_action_mask(self._action_chunk_mapping, unscored_action_groups)
        else:
            if unscored_action_groups:
                raise ValueError(
                    f"unscored_action_groups={unscored_action_groups} needs a unified action space mapping to "
                    "name the groups in."
                )
            self._unified_action_mask = None

        # Open each LeRobot dataset with its delta_timestamps.
        self._handles: list[Any] = []
        self._dataset_fps: list[float] = []
        # Per-dataset LeRobot `chunks_size` (episodes per chunk dir); determines
        # the chunk-<NNN> subdir holding each episode's composite mp4. Defaults
        # to 1000 (LeRobot's default) when missing from info.json.
        self._dataset_chunks_size: list[int] = []
        self._episode_boundaries: list[np.ndarray] = []  # per dataset: [num_episodes, 2] (start, end)
        self._mc_returns: list[np.ndarray | None] = []
        # Whether the base reward hook synthesizes a terminal reward because the source has no
        # reward column. Sampled RL fields use the same synthesized semantics as MC returns.
        self._uses_fabricated_sparse_reward: list[bool] = []
        # rows (dataset_idx, local_idx) as one int32 array, assembled from per-spec parts.
        global_index_parts: list[np.ndarray] = []
        self._global_index: np.ndarray = np.empty((0, 2), dtype=np.int32)  # (dataset_idx, local_idx)

        self._worker_handles: list[Any] | None = None

        def owns_starts(ds_idx: int) -> bool:
            return self._preselected_start_frames_by_dataset is None or bool(
                self._preselected_start_frames_by_dataset[ds_idx]
            )

        def open_dataset(ds_idx: int, spec: LeRobotDatasetSpec) -> tuple[float, int, frozenset[str], Any]:
            """The dataset's frame rate, episodes per chunk directory, feature names and LeRobot handle."""
            info = read_dataset_info(spec.repo_id, os.path.expanduser(spec.root) if spec.root else None)
            stamped_fps = float(info["fps"])
            fps = stamped_fps if spec.row_rate_hz is None else spec.row_rate_hz
            chunks_size = int(info.get("chunks_size", 1000))
            features = frozenset(info["features"].keys())
            # v3.0 packs many episodes per file and lays composites out differently
            # (`videos/composite_HxW/chunk-NNN/`) than v2.1 (`videos/chunk-NNN/composite_HxW/`).
            is_v3 = lerobot_major_version(info) >= 3

            # Composites are mandatory once configured — there is no per-camera fallback. Fail at
            # construction (rather than mid-training) if a spec that owns episodes here is missing them.
            # Skip specs this host owns no episodes of: their composites are correctly unstaged.
            spec_owns_episodes = spec.keep_episode_indices != () and owns_starts(ds_idx)
            if (
                verify_composite_paths
                and spec.has_composites()
                and self._composite_videos.views
                and self._include_images
                and spec_owns_episodes
            ):
                self._composite_videos.verify_available(spec, is_v3=is_v3)

            # Checked for every leaf before any frame filtering, so a lag that misses the leaf's frame grid fails
            # at construction even when the leaf later keeps no frames.
            try:
                self._state_history_frames(fps)
            except ValueError as error:
                raise ValueError(f"State history is unavailable for {spec.repo_id}: {error}") from error

            delta_timestamps = self._delay_commanded_gripper(
                self._build_delta_timestamps(features, fps, spec), spec, fps
            )
            if fps != stamped_fps:
                # Offsets are built in recorded seconds at the rows' true rate; the reader addresses rows by their
                # stamps, so each offset of k rows becomes k stamped frame periods.
                delta_timestamps = {
                    key: [offset * fps / stamped_fps for offset in offsets] for key, offsets in delta_timestamps.items()
                }
            handle = self._open_lerobot(
                spec,
                delta_timestamps=delta_timestamps,
                parquet_columns=self._parquet_row_columns(features, delta_timestamps),
            )
            return fps, chunks_size, features, handle

        # Opening a dataset is a handful of sequential metadata reads from its root, about a second in all
        # for a remote root, and one mix can hold hundreds of datasets. They are opened concurrently and
        # consumed in order.
        with concurrent.futures.ThreadPoolExecutor(max_workers=_DATASET_OPEN_THREADS) as executor:
            opened_datasets = list(executor.map(open_dataset, range(len(self._datasets)), self._datasets))

        for ds_idx, (spec, (fps, chunks_size, features, handle)) in enumerate(
            zip(self._datasets, opened_datasets, strict=True)
        ):
            ep_from = handle.episode_data_index["from"].numpy()
            ep_to = handle.episode_data_index["to"].numpy()

            self._dataset_fps.append(fps)
            self._dataset_chunks_size.append(chunks_size)
            self._handles.append(handle)
            self._uses_fabricated_sparse_reward.append(self._reward_column() not in features)

            if max_num_demos is not None:
                ep_from = ep_from[:max_num_demos]
                ep_to = ep_to[:max_num_demos]
            self._episode_boundaries.append(np.stack([ep_from, ep_to], axis=1))
            num_frames_in_dataset = len(handle.hf_dataset)

            self._per_dataset_precompute(handle, spec, ds_idx)

            mc_returns = self._precompute_mc_returns(handle, spec, ds_idx) if compute_mc_returns else None
            self._mc_returns.append(mc_returns)

            if self._preselected_start_frames_by_dataset is None:
                keep_mask = self._filter_global_index(handle, spec, ds_idx)
                static_clip_keep = self._build_static_clip_keep_mask(handle, spec, ds_idx, start_keep_mask=keep_mask)
                if static_clip_keep is not None:
                    keep_mask = static_clip_keep if keep_mask is None else keep_mask & static_clip_keep
                keep_eps = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
                max_episode_frames = (
                    round(self._max_episode_length_seconds * fps)
                    if self._max_episode_length_seconds is not None
                    else None
                )
                valid_frames = _select_sampleable_frames(
                    self._episode_boundaries[-1],
                    keep_episode_indices=keep_eps,
                    keep_mask=keep_mask,
                    start_stride=self._start_stride,
                    max_episode_frames=max_episode_frames,
                    repo_id=spec.repo_id,
                )
            else:
                valid_frames = np.asarray(self._preselected_start_frames_by_dataset[ds_idx], dtype=np.int64)
                if valid_frames.ndim != 1:
                    raise ValueError(f"Preselected start frames for dataset {ds_idx} must be one-dimensional.")
                if valid_frames.size and (valid_frames[0] < 0 or valid_frames[-1] >= num_frames_in_dataset):
                    raise ValueError(f"Preselected start frames for dataset {ds_idx} are out of bounds.")
                if valid_frames.size > 1 and np.any(valid_frames[1:] <= valid_frames[:-1]):
                    raise ValueError(f"Preselected start frames for dataset {ds_idx} must be sorted and unique.")
            if self._rl_mode and not spec.mask_value_loss_on_truncation:
                self._validate_no_truncated_transitions(handle, spec, ds_idx, valid_frames)
            part = np.empty((len(valid_frames), 2), dtype=np.int32)
            part[:, 0] = ds_idx
            part[:, 1] = valid_frames
            global_index_parts.append(part)

        if global_index_parts:
            self._global_index = np.concatenate(global_index_parts)
        logging.info(
            f"BaseLeRobotRlDataset: {len(self._global_index)} frames across "
            f"{len(self._datasets)} LeRobot dataset(s) (rl_mode={rl_mode})."
        )

    # ------------------------------------------------------------------
    # LeRobot handle
    # ------------------------------------------------------------------

    def _open_lerobot(
        self,
        spec: LeRobotDatasetSpec,
        *,
        delta_timestamps: dict | None = None,
        parquet_columns: list[str] | None = None,
    ):
        # Resize during decode so the FFmpeg/swscale pipeline returns frames at the target size rather
        # than native resolution. Under a camera crop, each camera instead decodes at the size its tile and
        # narrowest crop window need: at its display aspect ratio for tile-aspect windows, squeezed to the
        # tile's aspect for frame-aspect windows.
        decode_resize_hw: DecodeSize | dict[str, DecodeSize] | None
        decode_resize_hw = self._target_image_size
        episode_display_shapes = None
        if self._camera_crop is not None and self._include_images:
            camera_min_box_shapes = lerobot_composite_video.cropped_camera_min_box_shapes(
                self._camera_crop,
                ((view_cfg, self._resolve_camera_layout(spec, view_cfg)) for view_cfg in self._image_views),
            )
            if self._camera_crop.geometry == "frame_aspect":
                decode_resize_hw = {
                    f"observation.images.{camera}": min_box_shape
                    for camera, min_box_shape in camera_min_box_shapes.items()
                }
            else:
                decode_resize_hw = {
                    f"observation.images.{camera}": AspectPreservingDecodeSize(min_box_shape)
                    for camera, min_box_shape in camera_min_box_shapes.items()
                }
                episode_display_shapes = self._episode_display_shapes(spec)
        kwargs: dict[str, Any] = {
            "repo_id": spec.repo_id,
            "video_backend": "torchcodec",
            "decode_resize_hw": decode_resize_hw,
            "parquet_columns": parquet_columns,
            "episode_display_shapes": episode_display_shapes,
            "video_delay_seconds": self._video_delay_seconds(spec),
        }
        if spec.root is not None:
            kwargs["root"] = os.path.expanduser(spec.root)
        if delta_timestamps is not None:
            kwargs["delta_timestamps"] = delta_timestamps
        # Restrict the videos lerobot opens at `__getitem__` time to the cameras
        # we actually consume. Datasets like AgiBot declare more video features
        # in `info.json` than we use; upstream `LeRobotDataset` would query the
        # current frame of every declared feature regardless of delta_timestamps,
        # so without this allowlist any deleted-but-still-declared video (e.g.
        # AgiBot's head_depth, dropped to save 97 GB) crashes the data loader.
        if spec.has_composites() and self._include_images:
            # Composites cover every image view (the spec-wide fallback above clears
            # composites if any view's dir is missing), and `assemble_frame_at`
            # overwrites the handle's per-camera frames with the composite decode. So
            # the per-camera source videos are never consumed. Decode zero current-frame streams,
            # matching the per-camera skip `_build_delta_timestamps` already applies.
            kwargs["select_video_keys"] = ()
        elif self._include_images:
            # Per-spec camera triple, matching the keys `_build_delta_timestamps`
            # gathers. Datasets with heterogeneous native camera names across specs
            # (e.g. RoboCOIN's 131-repo mix) resolve different names per spec;
            # mis-naming the allowlist here would drop the real video keys into the
            # parquet gather (KeyError on a non-existent column). The image-view path
            # gathers `_image_view_camera_layout`, so resolve the allowlist the same
            # way rather than from the constructor-wide `_image_obs_keys`, which a
            # dataset reusing another's loader class can legitimately disagree with.
            camera_layout = (
                self._image_view_camera_layout(spec) if self._image_views else self._default_camera_layout(spec)
            )
            kwargs["select_video_keys"] = tuple(f"observation.images.{cam}" for cam in camera_layout)
        else:
            # No images requested at all: restrict to zero video streams so
            # `__getitem__` decodes none. Without this, a dataset that declares a
            # since-deleted video feature (e.g. AgiBot's head_depth) would crash
            # on the unconditional current-frame decode of every declared video.
            kwargs["select_video_keys"] = ()
        from optimist_data.lerobot_training_dataset import FastLeRobotDataset

        return FastLeRobotDataset(**kwargs)

    def _episode_display_shapes(self, spec: LeRobotDatasetSpec) -> EpisodeDisplayShapes | None:
        """Subclass hook: per-episode camera display shapes for `spec`, for datasets whose stored videos do not
        record them. Default: None, each video's display shape is read from its header."""
        del spec
        return None

    def _video_delay_seconds(self, spec: LeRobotDatasetSpec) -> Callable[[int], float] | None:
        """Subclass hook: how late each episode's videos show what its parquet rows record, by episode index.

        A sample's state and action windows then start that many rows before the frame its video shows (see
        `FastLeRobotDataset`). Default: None, the videos are in step with the rows.
        """
        del spec
        return None

    def _video_delay_frames(self, ds_idx: int, episode_position: int) -> int:
        """Frames by which the video of episode `episode_position` in dataset `ds_idx` shows its rows late."""
        delays = self._handles[ds_idx].video_delay_frames
        return 0 if delays is None else int(delays[episode_position])

    # ------------------------------------------------------------------
    # Parquet column projection
    # ------------------------------------------------------------------

    # Columns LeRobot reads internally on every `__getitem__` (independent of
    # what's in `delta_timestamps`): `timestamp` is used to compute video
    # query timestamps, `episode_index` keys delta_timestamps gather,
    # `task_index` is dereferenced by upstream `LeRobotDataset.__getitem__` to
    # populate `item["task"]` from `self.meta.tasks`, and the `task` string is
    # kept for `_assemble_frame` to expose as `frame["prompt"]`. `frame_index`
    # / `index` are cheap to include and protect against upstream LeRobot calls
    # that assume their presence.
    _PARQUET_ROW_ALWAYS_NEEDED: tuple[str, ...] = (
        "timestamp",
        "episode_index",
        "frame_index",
        "index",
        "task",
        "task_index",
    )

    def _parquet_row_columns(
        self,
        features: frozenset[str],
        delta_timestamps: dict[str, list[float]],
    ) -> list[str]:
        """Compute the parquet column projection for `_read_single_row`.

        Every `delta_timestamps` key that targets a parquet column (i.e. not a
        video stream) is included so the post-gather overwrite has the right
        per-window arrays. Subclasses can override `_extra_parquet_row_columns`
        when `_extract_state_and_actions` (or other `_assemble_frame` paths) reads
        columns that aren't already in `delta_timestamps`.
        """
        wanted: set[str] = set(self._PARQUET_ROW_ALWAYS_NEEDED)
        for key in delta_timestamps:
            if not key.startswith("observation.images."):
                wanted.add(key)
        wanted.update(self._extra_parquet_row_columns(features))
        # Intersect with the dataset's actual feature set so pyarrow doesn't
        # error on a requested-but-absent column.
        return sorted(wanted & features)

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        """Subclass hook: extra parquet columns `_assemble_frame` reads beyond
        the always-needed set and the delta_timestamps keys. Default: none.
        """
        del features
        return ()

    # ------------------------------------------------------------------
    # delta_timestamps construction
    # ------------------------------------------------------------------

    def _resolve_camera_layout(
        self, spec: LeRobotDatasetSpec, view_cfg: image_view_config.ImageViewConfig
    ) -> tuple[str, str, str]:
        """Per-dataset camera triple. Subclasses override when datasets in the
        mix expose differently-named cameras for the same composite slots.
        """
        del spec
        return view_cfg.camera_layout

    def _default_camera_layout(self, spec: LeRobotDatasetSpec) -> Sequence[str]:
        """Per-dataset camera names for the no-image-views path. Default: the
        global `image_obs_keys` set at construction time (homogeneous mix).
        Subclasses override when datasets in the mix have heterogeneous native
        camera names for the same positional slots (e.g. RoboCOIN).
        """
        del spec
        return self._image_obs_keys

    def _image_view_camera_layout(self, spec: LeRobotDatasetSpec) -> tuple[str, str, str]:
        """Resolved camera layout shared by every configured image view."""
        reference_view = self._image_views[0]
        reference_layout = self._resolve_camera_layout(spec, reference_view)
        reference_camera_set = frozenset(reference_layout)
        for view_cfg in self._image_views[1:]:
            layout = self._resolve_camera_layout(spec, view_cfg)
            if frozenset(layout) != reference_camera_set:
                raise ValueError(
                    f"All image views for spec '{spec.name}' must use the same camera set; "
                    f"'{reference_view.output_key}' uses {reference_layout}, while "
                    f"'{view_cfg.output_key}' uses {layout}."
                )
        return reference_layout

    def _image_view_offsets(self, fps: float) -> list[float]:
        """Sorted fetch offsets shared by every camera in the image-view layout."""
        offsets: set[float] = set()
        for view_cfg in self._image_views:
            snapped = _snap_offsets_to_fps(view_cfg.offsets, fps)
            offsets.update(snapped)
        return sorted(offsets)

    def _read_window_offsets(self, handle: Any, fps: float) -> list[float]:
        """Non-composite offsets used to decide which starts touch an unusable row."""
        del fps
        return [offset for values in handle.delta_timestamps.values() for offset in values]

    def _read_window(self, handle: Any, ds_idx: int) -> tuple[int, int]:
        """Inclusive native-frame bounds for start filters, including every image view.

        Composite offsets are absent from the handle. Even eligibility scans that skip decoding
        must count the image views so they keep exactly the same starts as training.
        """
        fps = self._dataset_fps[ds_idx]
        offsets = self._read_window_offsets(handle, fps)
        if self._image_views:
            offsets.extend(self._image_view_offsets(fps))
        tolerance = self._read_window_tolerance_frames
        oldest = np.floor(min(offsets, default=0.0) * fps + tolerance)
        newest = np.ceil(max(offsets, default=0.0) * fps - tolerance)
        return int(oldest), int(newest)

    def _build_delta_timestamps(self, features: frozenset[str], fps: float, spec: LeRobotDatasetSpec) -> dict:
        """Assemble the delta_timestamps dict for a single LeRobot dataset.

        Columns we request:
          action (always)         → the fetched action window (`_action_window_offsets`)
          observation.state       → `_state_window_offsets` (RL: current and t+H; achieved
                                    actions: every frame of the action window plus one; any
                                    state history leads the window)
          observation.images.<cam>→ image-view offsets (and +H offsets when RL)
          reward / termination / truncation (RL, if present in the dataset)

        `features` is the dataset's top-level column set, supplied either from
        an open `LeRobotDataset` handle or from a metadata cache.

        Subclasses add more via `_extra_delta_timestamps`.
        """
        dt: dict[str, list[float]] = self._state_action_delta_timestamps(fps)

        if self._rl_mode:
            h = self._transition_rows_at(fps)
            reward_column = self._reward_column()
            if reward_column in features:
                dt[reward_column] = [i / fps for i in range(h)]
            for aliases in self._done_column_groups():
                done_column = next((column for column in aliases if column in features), None)
                if done_column is not None:
                    dt[done_column] = [i / fps for i in range(h)]

        if self._image_views and self._include_images:
            camera_layout = self._image_view_camera_layout(spec)
            if not spec.has_composites():
                # Composites are fetched as one merged stream, so only the per-camera path requests
                # camera columns. Every camera uses the same ordered union of all view offsets.
                image_view_offsets = self._image_view_offsets(fps)
                for cam_short in image_view_config.present_cameras(camera_layout):
                    full_key = f"observation.images.{cam_short}"
                    dt[full_key] = sorted(set(dt.get(full_key, []) + image_view_offsets))
        elif self._include_images and self._rl_mode and not self._image_views:
            # Plain next-frame images (no image-view composition).
            for cam_short in self._default_camera_layout(spec):
                full_key = f"observation.images.{cam_short}"
                dt[full_key] = [0.0, h / fps]

        extra = self._extra_delta_timestamps(fps)
        for key, offsets in extra.items():
            dt[key] = self._merge_delta_offsets(key, dt.get(key, []), offsets, fps)

        return dt

    def _merge_delta_offsets(
        self, key: str, fetched: Sequence[float], extra: Sequence[float], fps: float
    ) -> list[float]:
        """Ascending union of the offsets fetched for `key` and a subclass's `extra` ones.

        A state window (`_state_window_delta_keys`) keeps its leading state-history rows
        (`_state_history_offsets`) in place instead: `_split_state_history` takes them by position, and they may
        coincide with offsets of the window that follows, such as the early start an action history gives it, so
        sorting or deduplicating them in with the window would shift the delivered history.
        """
        if key not in self._state_window_delta_keys or not self._state_history_lag_seconds:
            return sorted(set(fetched).union(extra))
        history_offsets = self._state_history_offsets(fps)
        num_history_rows = len(history_offsets)
        assert list(fetched[:num_history_rows]) == history_offsets or not fetched
        assert list(extra[:num_history_rows]) == history_offsets
        return [*history_offsets, *sorted(set(fetched[num_history_rows:]).union(extra[num_history_rows:]))]

    def _delay_commanded_gripper(
        self, delta_timestamps: dict[str, list[float]], spec: LeRobotDatasetSpec, fps: float
    ) -> dict[str, list[float]]:
        """`delta_timestamps` with the commanded gripper columns read earlier, in whole rows at `fps`, the rows' true
        rate: by `spec.commanded_action_delay_s`, or by the loader's built-in delay when the spec sets none."""
        has_own_delay = spec.commanded_action_delay_s is not None
        delay = spec.commanded_action_delay_s if has_own_delay else self._builtin_commanded_action_delay_s
        if not delay:
            return delta_timestamps
        if has_own_delay and not (self._achieved_actions and self._commanded_action_groups):
            raise ValueError(
                f"{spec.name}: a commanded gripper delay needs achieved_actions with commanded_action_groups, where "
                "the action columns feed only the commanded groups."
            )
        delay_s = round(delay * fps) / fps
        delayed = dict(delta_timestamps)
        for column in self._commanded_gripper_columns():
            if column not in delayed:
                raise ValueError(f"{spec.name}: the commanded gripper column {column!r} is not read")
            delayed[column] = [offset - delay_s for offset in delayed[column]]
        return delayed

    def _commanded_gripper_columns(self) -> tuple[str, ...]:
        """The raw columns whose windows hold the commanded gripper, which `commanded_action_delay_s` reads earlier.

        Default: the flat `action` column. Loaders that read the gripper command from other columns override this.
        """
        return ("action",)

    def _state_action_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        """Delta-timestamp offsets for the raw state/action columns this dataset reads.

        Default requests the flat `action` column over the longest configured action window: one
        training chunk, two chunks in RL mode, or `video_conditioning_action_horizon`. It also
        requests `observation.state` over `_state_window_offsets`. Subclasses whose parquet stores
        state/action under different column names (e.g. AgiBot-Beta's v3 structured per-part
        columns) override this to request those columns over the same offsets;
        `_extract_state_and_actions` must read the matching keys.
        """
        dt: dict[str, list[float]] = {"action": self._action_window_offsets(fps)}
        state_offsets = self._state_window_offsets(fps)
        if state_offsets:
            dt["observation.state"] = state_offsets
        return dt

    def _num_fetched_action_steps(self) -> int:
        """Length of the fetched action window: the longest of one chunk, two chunks in RL mode, and
        the video-conditioning horizon."""
        return max(
            2 * self._action_chunk_size if self._rl_mode else self._action_chunk_size,
            self._video_conditioning_action_horizon or 0,
        )

    def _resamples_at(self, fps: float) -> bool:
        """Whether windows read from a dataset at `fps` are resampled to `action_fps`."""
        return self._action_fps is not None and not math.isclose(self._action_fps, fps)

    def _action_step_rate(self, fps: float) -> float:
        """Steps per second of the action windows delivered from a dataset at `fps`.

        Samples report this as their `fps`: the model reads it to place the video-conditioning
        actions in time, so a resampled window must carry `action_fps`, not the native rate.
        """
        if not self._resamples_at(fps):
            return fps
        assert self._action_fps is not None
        return self._action_fps

    def _transition_rows_at(self, fps: float) -> int:
        """Native rows up to the successor, snapped as for the two-state RL window.

        Reward and done columns cover [start, successor) once per native row. Their discount
        cadence, like the generic MC scan's, stays native. Action chunks stay on the model grid.
        """
        if not self._resamples_at(fps):
            return self._action_chunk_size
        assert self._action_fps is not None
        rows = round(self._action_chunk_size / self._action_fps * fps)
        if rows < 1:
            raise ValueError(
                f"RL horizon of {self._action_chunk_size} steps at {self._action_fps} Hz "
                f"does not advance a native row at {fps} Hz"
            )
        return rows

    def _transition_rows(self, ds_idx: int) -> int:
        if self._action_fps is None:
            return self._action_chunk_size
        return self._transition_rows_at(self._dataset_fps[ds_idx])

    def _num_native_steps_covering(self, num_target_steps: int, fps: float) -> int:
        """Native-rate frames needed to interpolate `num_target_steps` steps at `action_fps`.

        Target step `k` sits at `k / action_fps` seconds; the fetched native frames must reach the
        last target time so no target step extrapolates past the fetched window.
        """
        if not self._resamples_at(fps):
            return num_target_steps
        assert self._action_fps is not None
        last_target_seconds = (num_target_steps - 1) / self._action_fps
        return math.ceil(last_target_seconds * fps - 1e-6) + 1

    def _num_history_window_steps(self) -> int:
        """Action steps before the current frame at which the state and action windows start, 0 without a history.

        The action history's oldest row is the chunk row of step `-action_history_steps - 1`, which (with commanded
        action groups) reads the commanded action at that step, so the windows start one step further back than the
        history is long.
        """
        return self._action_history_steps + 1 if self._action_history_steps else 0

    def _num_native_history_frames(self, fps: float) -> int:
        """Native frames before the current one at which the state and action windows start.

        That is the native frame at or before `_num_history_window_steps / action_fps` seconds earlier, or
        `_num_history_window_steps` frames without resampling.
        """
        num_history_window_steps = self._num_history_window_steps()
        if not self._resamples_at(fps):
            return num_history_window_steps
        assert self._action_fps is not None
        return math.ceil(num_history_window_steps / self._action_fps * fps - 1e-6)

    def _rows_before_episode_start(
        self, ds_idx: int, local_idx: int, native_frame_offsets: at.Int[np.ndarray, " rows"]
    ) -> at.Bool[np.ndarray, " rows"]:
        """True for the rows at `native_frame_offsets` from frame `local_idx`'s own row that precede its episode.

        The windows of a frame start at its own row moved back by the episode's video delay, and the LeRobot gather
        clamps rows before the episode start to its first row (`FastLeRobotDataset._get_query_indices`, which also
        flags them as padding). A row the gather clamped therefore repeats the first row rather than showing history.
        """
        episode_position, episode_start = self._episode_for_frame(ds_idx, local_idx)
        first_row = local_idx - self._video_delay_frames(ds_idx, episode_position)
        return first_row + native_frame_offsets < episode_start

    def _action_history_is_pad(self, ds_idx: int, local_idx: int, fps: float) -> at.Bool[np.ndarray, " history_steps"]:
        """True for the action-history rows of frame `local_idx` whose chunk step precedes its episode start.

        The row built from chunk step `k` holds the state reached at step `k + 1` and, with commanded groups, the
        commanded action at step `k`. The LeRobot gather clamps frames before the episode start to its first frame,
        so a row whose step `k` falls on a native frame before the episode start (see `_rows_before_episode_start`)
        is padding.
        """
        history_steps = np.arange(-self._num_history_window_steps(), -1)
        # Without resampling a step is one native frame.
        earliest_native_frames = np.floor(history_steps * fps / self._action_step_rate(fps) + 1e-6).astype(int)
        return self._rows_before_episode_start(ds_idx, local_idx, earliest_native_frames)

    def _action_window_offsets(self, fps: float) -> list[float]:
        """Offsets at which the raw action columns are fetched: every native frame of the window
        that covers the fetched action steps at `action_fps` (every frame of the window itself when
        the dataset runs at that rate), preceded by the action history's frames."""
        num_history_frames = self._num_native_history_frames(fps)
        num_window_frames = self._num_native_steps_covering(self._num_fetched_action_steps(), fps)
        return [i / fps for i in range(-num_history_frames, num_window_frames)]

    def _state_history_frames(self, fps: float) -> tuple[int, ...]:
        """Native-frame lag of each `state_history_lag_seconds` entry at a dataset running at `fps`.

        History is always read at exact native frames (`-frames / fps` seconds), never interpolated.
        `state_history_lag_rounding` decides what a lag that does not fall on the dataset's frame grid does:

        - "exact" raises, because rounding would silently shift the delivered history.
        - "nearest_frame" snaps the lag to the nearest frame, halves rounding up. The delivered history is then off
          its nominal lag by at most half a frame (20 ms at 25 fps, 33 ms at 15 fps). That is acceptable because the
          lags are conditioning inputs whose nominal times are what the model's token positions use. Raises when
          snapping makes two lags land on the same frame or a lag land on the current frame.

        The 1e-6 frame tolerance absorbs float drift in `lag * fps`, so a lag that is exactly half a frame
        rounds up whatever the drift's sign.
        """
        nearest_frames = _past_samples.nearest_frame_lags(
            self._state_history_lag_seconds,
            fps,
            require_on_grid=self._state_history_lag_rounding == "exact",
            name="state_history_lag_seconds",
        )
        frames: list[int] = []
        for lag, lag_in_frames in zip(self._state_history_lag_seconds, nearest_frames, strict=True):
            if lag_in_frames < 1 or (frames and lag_in_frames <= frames[-1]):
                raise ValueError(
                    f"state_history_lag_seconds {self._state_history_lag_seconds} must map to distinct positive "
                    f"frame lags at {fps} fps with state_history_lag_rounding={self._state_history_lag_rounding!r}, "
                    f"but {lag} s maps to frame {lag_in_frames} after {tuple(frames)}."
                )
            frames.append(lag_in_frames)
        return tuple(frames)

    def _state_history_offsets(self, fps: float) -> list[float]:
        """Delta-timestamp offsets of the state history, oldest first (ascending time).

        Offsets before the episode start clamp to its first frame in LeRobot's query, so early
        samples repeat that frame. Every builder of a state window prepends exactly these values, so the
        union of overlapping windows keeps them as the leading rows.
        """
        return [-lag_frames / fps for lag_frames in reversed(self._state_history_frames(fps))]

    def _state_history_is_pad(self, ds_idx: int, local_idx: int, fps: float) -> at.Bool[np.ndarray, " history_steps"]:
        """True for the state-history lags of frame `local_idx` that reach before its episode start.

        Ordered like the history rows (`_split_state_history`). The rows themselves repeat the episode's first frame
        there (see `_state_history_offsets`), which this mask tells apart from real history.
        """
        lag_frames = np.asarray(self._state_history_frames(fps), dtype=np.int64)
        if self._state_history_row_order == "oldest_first":
            lag_frames = lag_frames[::-1]
        return self._rows_before_episode_start(ds_idx, local_idx, -lag_frames)

    def _state_window_offsets(self, fps: float) -> list[float]:
        """Offsets at which the raw state columns are fetched, empty when none are needed.

        Achieved-action training fetches enough native frames for the action-step grid plus one
        successor state; chunk step `j` uses state at action step `j + 1` after resampling. With
        `action_history_steps`, that window starts `_num_native_history_frames` frames early.
        Otherwise RL mode needs the current state and the state one action horizon later, while
        BC mode reads the current frame from the parquet row projection. With `action_fps` set,
        the RL next-state offset snaps to the native frame nearest `H / action_fps`.

        With `state_history_lag_seconds`, the history offsets lead the window, and BC mode fetches its
        current frame (`0.0`) through the window as well so the history and current frame arrive together.
        """
        history_offsets = self._state_history_offsets(fps)
        if self._achieved_actions:
            num_history_frames = self._num_native_history_frames(fps)
            num_window_frames = self._num_native_steps_covering(self._num_fetched_action_steps() + 1, fps)
            window = [i / fps for i in range(-num_history_frames, num_window_frames)]
        elif self._rl_mode:
            window = [0.0, self._transition_rows_at(fps) / fps]
        else:
            window = [0.0] if history_offsets else []
        return [*history_offsets, *window]

    def _resample_windows_to_action_fps(
        self,
        state: at.Float[np.ndarray, "*state_window state_dim"],
        action: at.Float[np.ndarray, "action_window action_dim"],
        ds_idx: int,
        *,
        window_row_times: at.Float[np.ndarray, " window_rows"] | None = None,
    ) -> tuple[
        at.Float[np.ndarray, "*resampled_state_window state_dim"], at.Float[np.ndarray, "action_steps action_dim"]
    ]:
        """Interpolate native-rate state/action windows onto the `action_fps` step grid.

        Each window was fetched at the dataset's fps over the seconds the target window spans
        (`_num_native_steps_covering`). Interpolation follows the unified mappings' source specs
        (linear positions, slerp quaternions, step grippers), so both mappings are required. The
        achieved-action state window keeps its extra leading row; a two-row RL state window is
        already on native frames and passes through. `window_row_times` gives the fetched rows' recorded times
        (seconds from the current row) in place of their nominal spacing at the dataset's fps.
        """
        if self._action_fps is None or not self._resamples_at(self._dataset_fps[ds_idx]):
            return state, action
        fps = self._dataset_fps[ds_idx]
        if self._unified_action_space_mapping is None or self._unified_state_mapping is None:
            raise ValueError(
                "action_fps resampling interpolates along the unified mappings' source specs, so both "
                "unified_action_space_mapping and unified_state_mapping must be set."
            )

        # Both windows start `_num_native_history_frames` native frames and `_num_history_window_steps`
        # target steps before the current frame.
        num_history_frames = self._num_native_history_frames(fps)
        num_history_window_steps = self._num_history_window_steps()

        def resample(
            window: at.Float[np.ndarray, "native_steps dim"],
            num_target_steps: int,
            spec: state_action_spaces.StateActionSpaceSpec,
        ) -> at.Float[np.ndarray, "target_steps dim"]:
            if window_row_times is None:
                source_times = (np.arange(window.shape[0], dtype=np.float64) - num_history_frames) / fps
            else:
                if len(window_row_times) < window.shape[0]:
                    raise ValueError(f"{len(window_row_times)} row times for a {window.shape[0]}-row window")
                source_times = np.asarray(window_row_times[: window.shape[0]], dtype=np.float64)
            target_times = (np.arange(num_target_steps, dtype=np.float64) - num_history_window_steps) / self._action_fps
            return state_action_spaces.interpolate_trajectory_np(
                window.astype(np.float64), source_times, target_times, spec
            ).astype(np.float32)

        num_action_steps = num_history_window_steps + self._num_fetched_action_steps()
        action = resample(action, num_action_steps, self._unified_action_space_mapping.source_spec)
        if self._achieved_actions:
            state = resample(state, num_action_steps + 1, self._unified_state_mapping.source_spec)
        return state, action

    def _action_steps_until(self, native_frames: int, fps: float) -> int:
        """Convert a count of native frames into whole action steps at the delivered rate."""
        if not self._resamples_at(fps):
            return native_frames
        assert self._action_fps is not None
        return math.floor(native_frames / fps * self._action_fps + 1e-6)

    def _extra_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        del fps
        return {}

    def _extract_state_and_actions(self, lerobot_frame: dict[str, Any], ds_idx: int) -> ExtractedTransition:
        """Project this dataset's raw state and action columns into the model's coordinate space.

        Returns an `ExtractedTransition`; `next_state`/`next_actions` are None
        outside rl_mode.

        Called once per frame. `lerobot_frame` is the per-frame dict returned
        by `LeRobotDataset[local_idx]`; for each column requested in
        `_build_delta_timestamps` it holds the windowed gather (e.g.
        `lerobot_frame["observation.state"]` shape `[T_state, raw_state_dim]`).
        The hook's responsibility is column-space conversion (reorder, dtype,
        quaternion → axis-angle, EEF construction) and slicing the windows into the rows the
        loader horizons need (`_transition_from_projected_windows`). The base assembler owns
        everything downstream: unified-space mapping, episode-boundary clamping, dict packing.

        Default assumes `_state_action_delta_timestamps`'s base offsets: state over
        `_state_window_offsets` and action from zero through the longest configured action window.
        Subclasses with non-standard state windows or column orderings override.

        `ds_idx` lets subclasses index into per-dataset reorder/projection
        tables built at `__init__` time.
        """
        state = np.asarray(lerobot_frame["observation.state"], dtype=np.float32)
        action = np.asarray(lerobot_frame["action"], dtype=np.float32)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _transition_from_projected_windows(
        self,
        state: at.Float[np.ndarray, "*state_window state_dim"],
        action: at.Float[np.ndarray, "action_window action_dim"],
        *,
        ds_idx: int,
        next_state_index: int = 1,
        num_window_state_rows: int | None = None,
        window_row_times: at.Float[np.ndarray, " window_rows"] | None = None,
    ) -> ExtractedTransition:
        """Slice projected state/action windows according to the loader horizons.

        Action windows and achieved-action state windows are resampled onto the action-step grid
        when the dataset fps differs from `action_fps`; ordinary two-row RL state windows pass through.
        With `achieved_actions`, chunk step `j` uses state at action step `j + 1`, and the resampled
        state window includes the extra successor row (see `_state_window_offsets`). The returned
        action chunks then come from state rather than `action`; with `commanded_action_groups`, chunk
        step `j` is the state at action step `j + 1` followed by the commanded action at step `j`.

        With `state_history_lag_seconds`, the leading rows of `state` are the history (oldest first) and
        are split off before anything else, so the horizons and the resampling see the same window as without
        history. `num_window_state_rows` is the row count of the rest of the window, including the rows that
        `action_history_steps` adds at its start, for loaders that request a state window other than
        `_state_window_offsets`; it defaults to that window's length and is only read when history is configured.

        With `action_history_steps`, the windows start `_num_history_window_steps` steps early; their
        leading rows become `action_history`, built by the same rule for steps
        `-action_history_steps - 1 .. -2` (the poses reached at `-action_history_steps .. -1`).

        `window_row_times` (seconds relative to the current row, one per fetched row from the windows' first row on, at
        least as many as the longer window) replaces the rows' nominal spacing when resampling, for datasets whose
        recorder logs rows unevenly.
        """
        if window_row_times is not None and self._state_history_lag_seconds:
            raise ValueError(
                "State history rows are placed at the dataset's nominal row spacing, which `window_row_times` "
                "(unevenly logged rows) contradicts."
            )
        state_history = None
        if self._state_history_lag_seconds:
            state, state_history = self._split_state_history(state, ds_idx, num_window_state_rows)
        state, action = self._resample_windows_to_action_fps(state, action, ds_idx, window_row_times=window_row_times)
        action_history = None
        num_history_steps = self._action_history_steps
        if num_history_steps:
            assert self._achieved_actions
            assert state.ndim == 2
            num_history_window_steps = self._num_history_window_steps()
            action_history = state[1 : num_history_steps + 1]
            if self._commanded_action_groups:
                action_history = np.concatenate([action_history, action[:num_history_steps]], axis=-1)
            state = state[num_history_window_steps:]
            action = action[num_history_window_steps:]
        action_horizon = self._action_chunk_size
        if self._achieved_actions:
            if next_state_index != 1:
                raise ValueError(
                    "achieved_actions defines its own state window and is not supported by loaders that pass "
                    f"next_state_index (got {next_state_index})."
                )
            assert state.ndim == 2
            assert state.shape[0] == self._num_fetched_action_steps() + 1
            reached_states = state[1:]
            if self._commanded_action_groups:
                assert action.shape[0] == reached_states.shape[0]
                chunk_source = np.concatenate([reached_states, action], axis=-1)
            else:
                chunk_source = reached_states
            next_state_row = action_horizon
        else:
            chunk_source = action
            next_state_row = next_state_index
        video_actions = (
            chunk_source[: self._video_conditioning_action_horizon]
            if self._video_conditioning_action_horizon is not None
            else None
        )
        if self._rl_mode:
            return ExtractedTransition(
                current_state=state[0],
                next_state=state[next_state_row],
                current_actions=chunk_source[:action_horizon],
                next_actions=chunk_source[action_horizon : 2 * action_horizon],
                video_conditioning_actions=video_actions,
                state_history=state_history,
                action_history=action_history,
            )
        current_state = state if state.ndim == 1 else state[0]
        return ExtractedTransition(
            current_state=current_state,
            next_state=None,
            current_actions=chunk_source[:action_horizon],
            next_actions=None,
            video_conditioning_actions=video_actions,
            state_history=state_history,
            action_history=action_history,
        )

    def _split_state_history(
        self,
        state: at.Float[np.ndarray, "history_steps_plus_window state_dim"],
        ds_idx: int,
        num_window_state_rows: int | None,
    ) -> tuple[at.Float[np.ndarray, "window state_dim"], at.Float[np.ndarray, "history_steps state_dim"]]:
        """Separate the history rows from the rest of a projected state window.

        Returns the window and the history in `state_history_row_order`: the fetched rows are oldest first, so
        "oldest_first" keeps them and "most_recent_first" reverses them. The row count is checked against
        the requested window so a loader that fetched a different window fails here, not as a shifted history.
        """
        num_history_steps = len(self._state_history_lag_seconds)
        if num_window_state_rows is None:
            num_window_state_rows = len(self._state_window_offsets(self._dataset_fps[ds_idx])) - num_history_steps
        if state.ndim != 2 or state.shape[0] != num_history_steps + num_window_state_rows:
            raise ValueError(
                f"Expected a state window of {num_history_steps} history rows plus {num_window_state_rows} window "
                f"rows, got shape {state.shape}."
            )
        history = state[:num_history_steps]
        if self._state_history_row_order == "most_recent_first":
            history = history[::-1]
        return state[num_history_steps:], np.ascontiguousarray(history)

    # ------------------------------------------------------------------
    # Precompute hooks
    # ------------------------------------------------------------------

    def _per_dataset_precompute(self, handle: Any, spec: LeRobotDatasetSpec, ds_idx: int) -> None:
        """Run subclass-specific per-dataset precompute work.

        Called once per dataset at init time, before `_precompute_mc_returns`
        and `_filter_global_index`. Subclasses populate per-dataset auxiliary
        state here (e.g., RoboCOIN's subtask-timing arrays, derived index
        tables) that those later hooks may rely on. Default: no-op.
        """
        del handle, spec, ds_idx

    def _reward_column(self) -> str:
        """Name of the dataset's per-frame reward column. Default: ``reward``."""
        return "reward"

    def _done_column_groups(self) -> tuple[tuple[str, ...], ...]:
        """Groups of done-column aliases. Within each group the first match in
        the dataset's features wins; across groups the resulting masks are OR'd.
        Default mirrors LeRobot's split termination/truncation columns; loaders
        with a single combined `done` column return one group containing it.
        """
        return (
            ("termination", "is_terminal", "terminal"),
            ("truncation", "is_truncated", "truncated", "is_last"),
        )

    def _reward_and_done_per_frame(self, handle: Any, ds_idx: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Per-frame raw reward and done mask `([num_frames], [num_frames])` feeding the MC scan.

        `_precompute_mc_returns` scales/biases the reward and runs the per-episode reverse scan; this
        hook only supplies the raw arrays. Default behavior keys off the reward column:
          * present -> read it, with done events from `_done_column_groups`;
          * absent  -> fabricate a sparse goal-reaching reward (every demonstration is a successful
            reach): 1.0 and terminal at each episode's last frame, 0 elsewhere.

        Override to supply derived rewards (e.g. AgiBot's instruction-segment rewards), or return
        `None` to skip the scan for datasets that compute MC returns elsewhere (e.g. RoboCOIN's
        closed-form per-frame returns).
        """
        features = set(handle.features.keys()) if hasattr(handle, "features") else set()
        hf = handle.hf_dataset
        num_frames = len(hf)
        reward_col = self._reward_column()
        if reward_col in features:
            rewards = np.asarray(hf[reward_col], dtype=np.float32)
            dones = np.zeros(num_frames, dtype=bool)
            for group in self._done_column_groups():
                col = next((c for c in group if c in features), None)
                if col is not None:
                    dones |= np.asarray(hf[col], dtype=bool)
            return rewards, dones

        rewards = np.zeros(num_frames, dtype=np.float32)
        dones = np.zeros(num_frames, dtype=bool)
        for _, ep_end in self._episode_boundaries[ds_idx]:
            last_frame = int(ep_end) - 1
            rewards[last_frame] = 1.0
            dones[last_frame] = True
        return rewards, dones

    def _precompute_mc_returns(self, handle: Any, spec: LeRobotDatasetSpec, ds_idx: int) -> np.ndarray | None:
        """`[num_frames]` Monte-Carlo returns, or None outside rl_mode / for closed-form datasets.

        Raw reward and done arrays come from `_reward_and_done_per_frame`; this method scales/biases
        the reward and runs the per-episode reverse scan. Subclasses customize the reward source via
        that hook (and the column hooks above). A subclass whose returns have a closed form may instead
        override this method to return the table directly, populating `_mc_returns` (which keeps
        `inspect_episode_annotations` working) without the reward scan.
        """
        del spec
        if not self._rl_mode:
            return None
        reward_and_done = self._reward_and_done_per_frame(handle, ds_idx)
        if reward_and_done is None:
            return None
        raw_rewards, dones = reward_and_done
        transformed_rewards = raw_rewards * self._reward_scale + self._reward_bias
        return self._mc_returns_from_reward_done(transformed_rewards, dones, ds_idx)

    def _mc_returns_from_reward_done(
        self,
        transformed_rewards: at.Float[np.ndarray, " frames"],
        dones: at.Bool[np.ndarray, " frames"],
        ds_idx: int,
        *,
        discount: float | None = None,
    ) -> at.Float[np.ndarray, " frames"]:
        """Monte-Carlo returns from per-frame rewards via a per-episode reverse scan.

        `transformed_rewards` is the per-frame reward after scale/bias; `dones` marks terminals so the
        return resets at each episode boundary (and at any mid-episode done). `discount` is per row, the
        loader's by default.

        The recurrence, scanned backwards from each episode's last frame, is
        `G[t] = r[t] + discount * (1 - done[t]) * G[t+1]`. The Python loop runs over
        offsets-from-episode-end, advancing every episode's running return in one numpy step —
        a per-frame Python loop takes minutes on a multimillion-frame source. The per-element
        arithmetic (float64 accumulator, float32 store) matches the scalar scan, so results are
        bit-equal.
        """
        boundaries = self._episode_boundaries[ds_idx]
        mc_returns = np.zeros(transformed_rewards.shape[0], dtype=np.float32)
        if len(boundaries) == 0:
            return mc_returns
        episode_ends = boundaries[:, 1].astype(np.int64)
        episode_lengths = episode_ends - boundaries[:, 0].astype(np.int64)
        rewards_f64 = transformed_rewards.astype(np.float64)
        not_done_f64 = 1.0 - dones.astype(np.float64)
        running_returns = np.zeros(len(boundaries), dtype=np.float64)
        row_discount = self._discount if discount is None else discount
        for offset_from_end in range(1, int(episode_lengths.max()) + 1):
            active = episode_lengths >= offset_from_end
            frame_indices = episode_ends[active] - offset_from_end
            running_returns[active] = (
                rewards_f64[frame_indices] + row_discount * not_done_f64[frame_indices] * running_returns[active]
            )
            mc_returns[frame_indices] = running_returns[active]
        return mc_returns

    # ------------------------------------------------------------------
    # Fast-path episode iteration for norm-stats (and similar bulk uses).
    #
    # The full `__getitem__` path goes through LeRobot's per-frame fetch with
    # delta_timestamps, parquet random-access, and per-frame transforms. For
    # workloads that only need (state, action) over the whole dataset — norm
    # stats being the canonical example — that's 1-2 orders of magnitude
    # slower than a sequential column read via the dataset's `LazyHfDataset`.
    #
    # The two hooks below let subclasses plug their per-frame coordinate
    # transforms into the fast path without duplicating the iteration logic.
    # Subclasses overriding `_extract_state_and_actions` with non-identity
    # per-frame transforms MUST also override `_convert_episode` to mirror
    # them — norm stats are computed from `_convert_episode`'s output, so any
    # drift produces silently-wrong stats.
    # ------------------------------------------------------------------

    def _norm_stats_base_columns(self) -> tuple[str, ...]:
        """Raw state/action parquet columns `_convert_episode` reads for norm stats.

        Default is the flat `(observation.state, action)` pair. Subclasses whose parquet
        stores state/action under different column names (e.g. AgiBot-Beta's v3 structured
        per-part columns) override this so `iter_episodes_for_norm_stats` reads the right
        columns; `_convert_episode` must assemble from the matching keys.
        """
        return ("observation.state", "action")

    def _norm_stats_extra_columns(self) -> tuple[str, ...]:
        """Subclass hook: extra parquet columns ``_convert_episode`` needs.

        Default: none. Override when conversion needs more than `observation.state`
        and `action` (e.g. RoboCOIN's `gripper_open_scale_*` columns when ``use_eef=True``).
        """
        return ()

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Convert a full-episode raw parquet read into per-frame (state, action) arrays.

        Args:
            raw_episode: dict with ``observation.state`` of shape
                ``[M, raw_state_dim]`` and ``action`` of shape ``[M, raw_action_dim]``.
            ds_idx: index into ``self._datasets`` (for subclasses that maintain
                per-spec reorder tables).

        Returns:
            ``(state_per_frame, action_per_frame)`` of shapes ``[M, state_dim]``
            and ``[M, action_dim]`` in the model's coordinate frame.

        Default: identity (returns the raw columns as float32). Subclasses with
        per-frame coordinate transforms (e.g. quaternion → axis-angle, delta →
        absolute) override this and operate on the entire episode in one numpy
        expression.
        """
        del ds_idx
        return (
            np.asarray(raw_episode["observation.state"], dtype=np.float32),
            np.asarray(raw_episode["action"], dtype=np.float32),
        )

    def _explicit_command_delay_rows(self, ds_idx: int) -> int:
        """Whole rows by which dataset `ds_idx`'s `commanded_action_delay_s` reads its command earlier, 0 when unset.

        A spec that sets none is delayed by the loader's built-in delay instead, which a loader that has one applies in
        `_convert_episode` itself.
        """
        delay_seconds = self._datasets[ds_idx].commanded_action_delay_s
        return round((delay_seconds or 0.0) * self._dataset_fps[ds_idx])

    def _convert_episode_delayed(
        self, raw_episode: dict, ds_idx: int, *, video_delay_frames: int
    ) -> tuple[at.Float[np.ndarray, "frames state_dim"], at.Float[np.ndarray, "frames action_dim"]]:
        """`_convert_episode`, with frame `t` reading the rows of frame `t - video_delay_frames`, and the command of
        a spec with its own `commanded_action_delay_s` read that long earlier still.

        Rows before the episode start clamp to its first row, as the per-frame windows do. The commanded
        counterpart of `_convert_episode_chunk_source`, for callers that resample the episode before building
        the chunk source: the command is delayed here as it is there, so that the resampled episode holds the
        windows training reads.
        """
        state_per_frame, action_per_frame = self._convert_episode(raw_episode, ds_idx)
        num_frames = state_per_frame.shape[0]
        assert num_frames >= 1
        assert action_per_frame.shape[0] == num_frames
        rows = np.arange(num_frames) - video_delay_frames
        current_rows = np.clip(rows, 0, num_frames - 1)
        command_rows = np.clip(rows - self._explicit_command_delay_rows(ds_idx), 0, num_frames - 1)
        return state_per_frame[current_rows], action_per_frame[command_rows]

    def _convert_episode_chunk_source(
        self, raw_episode: dict, ds_idx: int, *, video_delay_frames: int
    ) -> tuple[at.Float[np.ndarray, "frames state_dim"], at.Float[np.ndarray, "frames chunk_source_dim"]]:
        """`_convert_episode`, with the per-frame actions replaced by the achieved chunk source when configured.

        Achieved action `t` is the converted state at frame `t + 1`; the last frame repeats the
        final state, mirroring the per-frame path where window rows past the episode end are
        clamped to the last frame. With `commanded_action_groups`, each achieved row is followed by
        the commanded action of frame `t`, read `commanded_action_delay_s` earlier, the layout the
        per-frame path builds. Frame `t` reads the rows of frame `t - video_delay_frames`, clamped to
        the episode as the per-frame windows are.
        """
        state_per_frame, action_per_frame = self._convert_episode(raw_episode, ds_idx)
        num_frames = state_per_frame.shape[0]
        assert num_frames >= 1
        assert action_per_frame.shape[0] == num_frames
        rows = np.arange(num_frames) - video_delay_frames
        current_rows = np.clip(rows, 0, num_frames - 1)
        if not self._achieved_actions:
            return state_per_frame[current_rows], action_per_frame[current_rows]
        reached_state_per_frame = state_per_frame[np.clip(rows + 1, 0, num_frames - 1)]
        if not self._commanded_action_groups:
            return state_per_frame[current_rows], reached_state_per_frame
        command_rows = np.clip(rows - self._explicit_command_delay_rows(ds_idx), 0, num_frames - 1)
        return state_per_frame[current_rows], np.concatenate(
            [reached_state_per_frame, action_per_frame[command_rows]], axis=-1
        )

    def _may_lack_gripper_openings(self) -> bool:
        """Whether this loader hands out samples whose state has no gripper openings (NaN), which a model must hide.

        False by default, so a non-finite opening stops the run (`require_gripper_openings`).
        """
        return False

    def iter_episodes_for_norm_stats(self):
        """Yield ``(state_per_frame, action_per_frame)`` per kept episode, all leaves.

        Reads parquet columns directly via the dataset's `LazyHfDataset`,
        skipping ``delta_timestamps``, video decoding, torch workers, and the
        per-frame ``__getitem__`` overhead. Respects
        ``spec.keep_episode_indices`` and ``_filter_global_index``.

        Applies the same unified mappings as `__getitem__` after each leaf's native
        projection. Callers needing per-leaf interleaving (e.g. `JointLeRobotDataset`)
        use the unmapped per-leaf iterator and apply their own mappings.

        Yields:
            ``(state_per_frame, action_per_frame)`` numpy arrays of shape
            ``[M, state_dim]`` and ``[M, action_dim]`` for each kept episode.
            ``M`` is the number of kept frames in that episode (≤ episode length), or
            of kept `action_fps` grid steps when the leaf is resampled (see
            `iter_episodes_for_norm_stats_one_leaf`). With `achieved_actions` the
            second array holds the achieved chunk source (see `_convert_episode_chunk_source`).
        """
        state_mapping = self.norm_stats_state_mapping
        for ds_idx in range(len(self._datasets)):
            for native_state, native_actions in self.iter_episodes_for_norm_stats_one_leaf(ds_idx):
                state = state_mapping.apply_mapping_np(native_state) if state_mapping is not None else native_state
                actions = (
                    self._action_chunk_mapping.apply_mapping_np(native_actions)
                    if self._action_chunk_mapping is not None
                    else native_actions
                )
                yield state, actions

    def iter_episodes_for_norm_stats_one_leaf(
        self, ds_idx: int, *, prefetch_window: int = _EPISODE_READ_PREFETCH_WINDOW
    ):
        """Per-leaf variant of `iter_episodes_for_norm_stats`.

        Yields kept-episode `(state, action)` tuples for just one underlying
        LeRobotDatasetSpec, identified by its position in `self._datasets`.
        Exists so multi-sub wrappers (the joint loader) can round-robin across
        leaves for unbiased norm-stats sampling without exhausting one leaf
        entirely before moving to the next; `prefetch_window` is the number of
        episode reads kept in flight ahead of the consumer.

        When `action_fps` differs from the leaf's native fps, each episode is first resampled
        onto the `action_fps` step grid (`_resample_episode_to_action_fps`), so a norm-stats window
        of `N` rows spans the same `N / action_fps` seconds as a training chunk; the keep mask,
        defined per native frame, is read at each grid step's nearest native frame. Otherwise rows
        are native frames.
        """
        handle = self._handles[ds_idx]
        spec = self._datasets[ds_idx]
        keep_mask = self._filter_global_index(handle, spec, ds_idx)
        resample = self._resamples_at(self._dataset_fps[ds_idx])
        for _, start, end, native_state, native_action in self._iter_converted_episodes(
            ds_idx, prefetch_window=prefetch_window, chunk_source=not resample, start_keep_mask=keep_mask
        ):
            mask = keep_mask[start:end] if keep_mask is not None else None
            if resample:
                state, action, nearest_native_frames = self._resample_episode_to_action_fps(
                    native_state, native_action, ds_idx
                )
                if mask is not None:
                    mask = mask[nearest_native_frames]
            else:
                state, action = native_state, native_action
            if mask is not None:
                state = state[mask]
                action = action[mask]
            if action.shape[0] == 0:
                continue
            yield state, action

    def _resample_episode_to_action_fps(
        self,
        state_per_frame: at.Float[np.ndarray, "frames state_dim"],
        action_per_frame: at.Float[np.ndarray, "frames action_dim"],
        ds_idx: int,
    ) -> tuple[
        at.Float[np.ndarray, "action_steps state_dim"],
        at.Float[np.ndarray, "action_steps chunk_source_dim"],
        at.Int[np.ndarray, " action_steps"],
    ]:
        """Interpolate a whole native-rate episode onto the `action_fps` grid used in training.

        `state_per_frame` and `action_per_frame` are the converted per-frame state and commanded
        action (`_convert_episode`), not the chunk source. The grid is anchored at the episode's first
        frame, `k / action_fps` seconds for `k = 0 .. floor((frames - 1) / fps * action_fps)`, so grid
        step `k` is where a training window starting at native frame `k * fps / action_fps` begins.
        Interpolation follows the unified mappings' source specs exactly as
        `_resample_windows_to_action_fps` does, and the chunk source is built after resampling, as in
        `_transition_from_projected_windows`: with `achieved_actions`, step `k` holds the resampled
        state at step `k + 1` (held at the final native frame past the episode end), followed by the
        resampled commanded action when `commanded_action_groups` is set.

        Returns the resampled state, the chunk source, and the native frame nearest each grid step,
        which maps per-native-frame keep masks onto the grid.
        """
        if self._unified_action_space_mapping is None or self._unified_state_mapping is None:
            raise ValueError(
                "action_fps resampling interpolates along the unified mappings' source specs, so both "
                "unified_action_space_mapping and unified_state_mapping must be set."
            )
        assert self._action_fps is not None
        num_native_frames = state_per_frame.shape[0]
        assert num_native_frames >= 1
        assert action_per_frame.shape[0] == num_native_frames
        fps = self._dataset_fps[ds_idx]
        num_action_steps = math.floor((num_native_frames - 1) / fps * self._action_fps + 1e-6) + 1
        source_times = np.arange(num_native_frames, dtype=np.float64) / fps

        def resample(
            trajectory: np.ndarray, spec: state_action_spaces.StateActionSpaceSpec, num_steps: int
        ) -> at.Float[np.ndarray, "steps dim"]:
            target_times = np.arange(num_steps, dtype=np.float64) / self._action_fps
            return state_action_spaces.interpolate_trajectory_np(
                trajectory.astype(np.float64), source_times, target_times, spec
            ).astype(np.float32)

        state_spec = self._unified_state_mapping.source_spec
        action_spec = self._unified_action_space_mapping.source_spec
        if self._achieved_actions:
            successor_inclusive_state = resample(state_per_frame, state_spec, num_action_steps + 1)
            state = successor_inclusive_state[:num_action_steps]
            reached_state = successor_inclusive_state[1:]
            if self._commanded_action_groups:
                chunk_source = np.concatenate(
                    [reached_state, resample(action_per_frame, action_spec, num_action_steps)], axis=-1
                )
            else:
                chunk_source = reached_state
        else:
            state = resample(state_per_frame, state_spec, num_action_steps)
            chunk_source = resample(action_per_frame, action_spec, num_action_steps)
        nearest_native_frames = np.rint(np.arange(num_action_steps) / self._action_fps * fps).astype(np.int64)
        return state, chunk_source, nearest_native_frames

    def iter_episode_actions(
        self, ds_idx: int, *, episode_positions: Collection[int] | None = None
    ) -> Iterator[tuple[int, at.Float[np.ndarray, "frames chunk_source_dim"]]]:
        """Yield `(episode_position, action_per_frame)` for dataset `ds_idx`'s training episodes, every frame of each.

        The episodes are those `keep_episode_indices` keeps whose parquet is present, restricted to
        `episode_positions` when given, in position order; the actions are `read_episode_native`'s.
        """
        for episode_position, _, _, _, action_per_frame in self._iter_converted_episodes(
            ds_idx, episode_positions=episode_positions
        ):
            yield episode_position, action_per_frame

    def _iter_converted_episodes(
        self,
        ds_idx: int,
        *,
        prefetch_window: int = _EPISODE_READ_PREFETCH_WINDOW,
        chunk_source: bool = True,
        episode_positions: Collection[int] | None = None,
        start_keep_mask: at.Bool[np.ndarray, " frames"] | None = None,
    ) -> Iterator[
        tuple[int, int, int, at.Float[np.ndarray, "frames state_dim"], at.Float[np.ndarray, "frames chunk_source_dim"]]
    ]:
        """Yield owned, locally available episodes after dataset-specific projection.

        Only the episodes at `episode_positions` are yielded when it is given.

        With `chunk_source=False` the second array is the converted commanded action
        (`_convert_episode`) even under `achieved_actions`, for callers that resample before
        building the chunk source.

        `start_keep_mask` is the dataset's per-frame mask of kept start frames (`_filter_global_index`). An episode
        in which it keeps no frame is neither read nor converted: callers discard everything derived from it, and a
        loader may exclude an episode precisely because it cannot be projected.

        Episode parquet reads are prefetched `prefetch_window` ahead on a thread pool: bulk
        consumers (the static-clip precompute, norm stats) are otherwise serialized on
        per-episode GCS round-trips. Reads use the uncached parquet path, which is safe for
        concurrent calls. Conversion stays on the caller's thread because subclass
        `_convert_episode_chunk_source` overrides are not required to be thread-safe; yield order
        is unchanged.
        """
        spec = self._datasets[ds_idx]
        handle = self._handles[ds_idx]
        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        requested_positions = set(episode_positions) if episode_positions is not None else None
        columns = [*self._norm_stats_base_columns(), *self._norm_stats_extra_columns()]
        missing = 0
        if start_keep_mask is not None:
            num_episode_frames = max((int(end) for _, end in self._episode_boundaries[ds_idx]), default=0)
            if len(start_keep_mask) < num_episode_frames:
                raise ValueError(
                    f"Spec '{spec.name}': the start keep mask has {len(start_keep_mask)} frames, "
                    f"fewer than the {num_episode_frames} its episodes span."
                )

        def present_episodes() -> Iterator[tuple[int, int, int]]:
            nonlocal missing
            for episode_position, (episode_start, episode_end) in enumerate(self._episode_boundaries[ds_idx]):
                if keep_episode_indices is not None and episode_position not in keep_episode_indices:
                    continue
                if requested_positions is not None and episode_position not in requested_positions:
                    continue
                if start_keep_mask is not None and not start_keep_mask[episode_start:episode_end].any():
                    continue
                parquet_path = handle.hf_dataset.files[episode_position]
                if not parquet_path.startswith("gs://") and not os.path.exists(parquet_path):
                    missing += 1
                    continue
                yield episode_position, int(episode_start), int(episode_end)

        def read_episode(episode: tuple[int, int, int]) -> tuple[tuple[int, int, int], dict[str, np.ndarray]]:
            episode_position, _, _ = episode
            return episode, handle.hf_dataset.read_episode_columns_uncached(episode_position, columns)

        episodes_with_columns = iter_bounded_map(
            read_episode,
            present_episodes(),
            max_workers=min(_EPISODE_READ_PREFETCH_THREADS, prefetch_window),
            window=prefetch_window,
        )
        for (episode_position, episode_start, episode_end), raw_episode in episodes_with_columns:
            video_delay_frames = self._video_delay_frames(ds_idx, episode_position)
            if chunk_source:
                state, action = self._convert_episode_chunk_source(
                    raw_episode, ds_idx, video_delay_frames=video_delay_frames
                )
            else:
                state, action = self._convert_episode_delayed(
                    raw_episode, ds_idx, video_delay_frames=video_delay_frames
                )
            yield episode_position, episode_start, episode_end, state, action
        if missing:
            logging.warning(
                "Spec '%s' is missing %d/%d owned parquets on local disk; bulk episode reads used "
                "the present episodes only.",
                spec.name,
                missing,
                len(self._episode_boundaries[ds_idx]),
            )

    def num_leaves(self) -> int:
        """Number of underlying LeRobotDatasetSpec leaves (one per parquet root)."""
        return len(self._datasets)

    @property
    def unified_action_space_mapping(self) -> state_action_spaces.ActionSpaceMapping | None:
        """Mapping that projects this loader's action chunks into the unified action space, if any:
        the configured `unified_action_space_mapping`, or with `achieved_actions` the derived
        state-to-action mapping (reading `commanded_action_groups` from the appended action row).
        Multi-sub wrappers re-apply it to the norm-stats iterator output outside `__getitem__`."""
        return self._action_chunk_mapping

    @property
    def unified_state_mapping(self) -> state_action_spaces.ActionSpaceMapping | None:
        """Configured unified state mapping, if any. Read-only accessor for
        multi-sub wrappers that re-apply the mapping outside `__getitem__`."""
        return self._unified_state_mapping

    @property
    def norm_stats_state_mapping(self) -> state_action_spaces.ActionSpaceMapping | None:
        """The mapping of the state that `_convert_episode` returns for norm stats into the common space.

        The unified state mapping, except for loaders whose chunk-wise deltas subtract a reference in the action
        layout (`ExtractedTransition.chunk_delta_reference`): their norm-stats state is that reference, mapped like
        the actions.
        """
        return self._unified_state_mapping

    def _filter_global_index(self, handle: Any, spec: LeRobotDatasetSpec, ds_idx: int) -> np.ndarray | None:
        del handle, spec, ds_idx
        return None

    @property
    def _instruction_filter_active(self) -> bool:
        """Whether any subtask-instruction filter is configured.

        Subclasses use this to skip building a per-frame keep mask when neither list is set.
        """
        return bool(self._skip_subtask_instructions or self._keep_subtask_instructions)

    def _drops_instruction(self, instruction: str) -> bool:
        """Whether a frame carrying this subtask instruction is excluded from training.

        Both lists are exact string matches. The blocklist wins where they overlap, and an empty
        allowlist keeps everything.
        """
        if instruction in self._skip_subtask_instructions:
            return True
        allowed = self._keep_subtask_instructions
        return bool(allowed) and instruction not in allowed

    def _build_static_clip_keep_mask(
        self,
        handle: Any,
        spec: LeRobotDatasetSpec,
        ds_idx: int,
        *,
        start_keep_mask: at.Bool[np.ndarray, " frames"] | None = None,
    ) -> at.Bool[np.ndarray, " frames"] | None:
        """Keep mask dropping start frames whose whole action chunk is motionless.

        Reads every owned episode through the no-video norm-stats path, then applies the configured
        unified mapping. Subclasses must therefore keep `_convert_episode` consistent with their
        per-frame action extraction. Unowned episodes keep their default value because they cannot
        enter this host's sample index.

        `start_keep_mask` is the mask of start frames the loader's own filter keeps (`_filter_global_index`). An
        episode in which it keeps no frame is not read, and its frames keep the default value: the caller combines
        this mask with `start_keep_mask`, which has already dropped them.

        A chunk is `action_chunk_size` action steps, so when `action_fps` differs from the leaf's native
        fps each episode is first resampled onto the `action_fps` grid (`_resample_episode_to_action_fps`,
        the chunk source training builds) and motion is judged over `action_chunk_size` grid steps. A native
        start frame takes the decision of its nearest grid step, which is the start itself when it lies on
        the grid. At the native rate, motion is judged over `action_chunk_size` native frames.

        Returns None when the filter is disabled, and when start frames are preselected: the
        rolling-fragment catalog pins its own start set, which the eligibility precompute already
        built with this filter applied.
        """
        if self._static_clip_filter is None or self._preselected_start_frames_by_dataset is not None:
            return None
        if self._action_chunk_mapping is None:
            raise ValueError(
                "StaticClipFilter needs a unified action-space mapping to locate semantic action blocks, "
                f"but dataset '{spec.name}' configures none."
            )

        action_space = self._action_chunk_mapping.target_spec
        mapped_target_spans = set(self._action_chunk_mapping.dimension_mapping.values())
        num_frames = len(handle.hf_dataset)
        keep = np.ones(num_frames, dtype=bool)

        native_fps = self._dataset_fps[ds_idx]
        resample = self._resamples_at(native_fps)

        def episode_actions() -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
            for (
                episode_index,
                episode_start,
                episode_end,
                state_per_frame,
                action_per_frame,
            ) in self._iter_converted_episodes(ds_idx, chunk_source=not resample, start_keep_mask=start_keep_mask):
                episode_length = episode_end - episode_start
                if action_per_frame.shape[0] != episode_length:
                    raise ValueError(
                        f"Converted episode {episode_index} from spec '{spec.name}' has {action_per_frame.shape[0]} "
                        f"actions for a {episode_length}-frame boundary."
                    )
                yield episode_start, episode_end, state_per_frame, action_per_frame

        def compute_episode_keep(episode: tuple[int, int, np.ndarray, np.ndarray]) -> None:
            episode_start, episode_end, state_per_frame, action_per_frame = episode
            if resample:
                assert self._action_fps is not None
                _, chunk_source, _ = self._resample_episode_to_action_fps(state_per_frame, action_per_frame, ds_idx)
                grid_keep = static_clip_episode_keep(
                    self._action_chunk_mapping.apply_mapping_np(chunk_source),
                    action_space,
                    self._static_clip_filter,
                    self._action_chunk_size,
                    mapped_target_spans=mapped_target_spans,
                )
                native_offsets = np.arange(episode_end - episode_start)
                nearest_grid_steps = np.minimum(
                    np.floor(native_offsets / native_fps * self._action_fps + 0.5 + 1e-6).astype(np.int64),
                    grid_keep.shape[0] - 1,
                )
                keep[episode_start:episode_end] = grid_keep[nearest_grid_steps]
                return
            unified_actions = self._action_chunk_mapping.apply_mapping_np(action_per_frame)
            keep[episode_start:episode_end] = static_clip_episode_keep(
                unified_actions,
                action_space,
                self._static_clip_filter,
                self._action_chunk_size,
                mapped_target_spans=mapped_target_spans,
            )

        # Episodes are independent and write disjoint `keep` slices, and the mapping/deviation math
        # is numpy that releases the GIL, so a bounded thread pool overlaps episodes instead of
        # serializing hours of numpy on one core.
        for _ in iter_bounded_map(compute_episode_keep, episode_actions(), max_workers=_STATIC_CLIP_COMPUTE_THREADS):
            pass

        logging.info(
            "Static-clip filter '%s': dropping %d/%d frames as start frames (motionless action chunk).",
            spec.name,
            int((~keep).sum()),
            num_frames,
        )
        return keep

    def set_persistent_shared_array_path(self, path: str) -> None:
        """Use a restart-stable path when the first pickle materializes worker-shared arrays."""
        self._shared_arrays.set_persistent_path(path)

    def __getstate__(self) -> dict[str, Any]:
        total_bytes = self._shared_arrays.materialize(
            self,
            dataset_wide_attrs=self._shared_pickle_dataset_wide_array_attrs,
            numeric_attrs=self._shared_pickle_numeric_array_attrs,
            prompt_attrs=self._shared_pickle_prompt_list_attrs,
        )
        logging.info(
            "%s: moved per-frame precompute arrays (%.2f GB) to shared backing file %s.",
            type(self).__name__,
            total_bytes / 1e9,
            self._shared_arrays.path,
        )
        state = self.__dict__.copy()
        # Only construction reads the preselected start frames. They are Python int objects, gigabytes of heap in
        # every worker and every dataset-cache file, and the key stays absent (not None, which reads as "no
        # selection") so a read after construction fails loudly instead of skipping the selection.
        state.pop("_preselected_start_frames_by_dataset", None)
        # The shared-backed attributes travel via `_shared_arrays`; `__setstate__` re-attaches.
        for attr in (
            *self._shared_pickle_dataset_wide_array_attrs,
            *self._shared_pickle_numeric_array_attrs,
            *self._shared_pickle_prompt_list_attrs,
        ):
            state[attr] = None
        if self._worker_handles is None:
            self._worker_handles = self._compact_worker_handles()
        state["_handles"] = self._worker_handles
        state["_worker_handles"] = None
        state["_datasets"] = [dataclasses.replace(spec, keep_episode_indices=None) for spec in self._datasets]
        return state

    def _compact_worker_handles(self) -> list[Any]:
        """Keep only this host's episode routing metadata in spawned workers.

        Local shards retain global episode indices, but a worker can only sample the episodes
        in ``keep_episode_indices``. Copying routing dictionaries and file paths for every other host multiplies several
        gigabytes of immutable metadata by every DataLoader worker. The parent keeps the complete
        handles for validation and rotation bookkeeping; worker copies retain sparse file routing and
        the v3 metadata fields needed by their owned episodes.
        """
        worker_handles: list[Any] = []
        for handle, spec in zip(self._handles, self._datasets, strict=True):
            keep_positions = spec.keep_episode_indices
            if keep_positions is None:
                worker_handles.append(handle)
                continue

            worker_handle = copy.copy(handle)
            worker_hf_dataset = copy.copy(handle.hf_dataset)
            worker_files = [""] * len(handle.hf_dataset.files)
            for position in keep_positions:
                worker_files[position] = handle.hf_dataset.files[position]
            worker_hf_dataset.files = worker_files
            worker_handle.hf_dataset = worker_hf_dataset

            worker_meta = copy.copy(handle.meta)
            if worker_meta.is_v3:
                episode_indices = sorted(handle.meta.episodes)
                video_keys = set(handle.meta.video_keys)
                for view_config in self._composite_videos.views:
                    first_camera = image_view_config.present_cameras(self._resolve_camera_layout(spec, view_config))[0]
                    video_keys.add(f"observation.images.{first_camera}")

                compact_episodes: dict[int, dict[str, Any]] = {}
                for position in keep_positions:
                    episode_index = episode_indices[position]
                    record = handle.meta.episodes[episode_index]
                    compact_record = {"length": record["length"]}
                    for video_key in video_keys:
                        for field in ("chunk_index", "file_index", "from_timestamp"):
                            key = f"videos/{video_key}/{field}"
                            compact_record[key] = record[key]
                    compact_episodes[episode_index] = compact_record
                worker_meta.episodes = compact_episodes
            else:
                # v2 data/video paths are formulaic and do not consult the episode records at access time.
                worker_meta.episodes = {}
            worker_handle.meta = worker_meta
            worker_handles.append(worker_handle)
        return worker_handles

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # Dataset caches written before `__getstate__` left the preselected start frames out still carry them.
        self.__dict__.pop("_preselected_start_frames_by_dataset", None)
        self._shared_arrays.attach(self)

    # ------------------------------------------------------------------
    # Frame assembly
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._global_index)

    def _episode_for_frame(self, ds_idx: int, local_idx: int) -> tuple[int, int]:
        """Return `(episode_position, episode_start)` for a dataset-local frame; the position indexes
        `self._episode_boundaries[ds_idx]`."""
        boundaries = self._episode_boundaries[ds_idx]  # [num_ep, 2] (start, end)
        episode_position = int(np.searchsorted(boundaries[:, 0], local_idx, side="right") - 1)
        return episode_position, int(boundaries[episode_position, 0])

    def _episode_end_for_frame(self, ds_idx: int, local_idx: int) -> int:
        """Return the (exclusive) episode-end frame index for `local_idx` in dataset `ds_idx`.

        Derived on demand from the per-episode `self._episode_boundaries[ds_idx]` instead of a
        per-frame lookup array. A per-frame array is sized by the process's selected frame count,
        which can grow large; pickling it to each spawned DataLoader worker can overrun
        multiprocessing's single-write limit. `_episode_boundaries` is per-episode (thousands of
        times smaller), so this keeps the pickled dataset small.
        """
        episode_position, _ = self._episode_for_frame(ds_idx, local_idx)
        return int(self._episode_boundaries[ds_idx][episode_position, 1])

    @property
    def dataset_specs(self) -> list[LeRobotDatasetSpec]:
        """Per-dataset specs, indexed by `ds_idx` (public accessor for offline tools)."""
        return self._datasets

    @property
    def dataset_fps(self) -> list[float]:
        """Per-dataset native fps, indexed by `ds_idx`."""
        return self._dataset_fps

    @property
    def episode_boundaries(self) -> list[at.Int[np.ndarray, "episodes 2"]]:
        """Per-dataset episode-boundary arrays, indexed by `ds_idx`."""
        return self._episode_boundaries

    @property
    def global_index(self) -> at.Int[np.ndarray, "frames 2"]:
        """Trajectory-filtered ``(dataset_index, local_frame_index)`` rows.

        Public accessor for offline tools that need to iterate exactly the frames training
        samples (the start-stride grid intersected with trajectory filtering).
        """
        return self._global_index

    def _episode_training_prompts(self, ds_idx: int, episode_position: int, episode_field_index: int) -> np.ndarray:
        handle = self._handles[ds_idx]
        columns = handle.hf_dataset.read_episode_columns(episode_position, ["task_index"])
        return np.asarray(
            [
                self._resolve_prompt(
                    {"task": handle.meta.tasks[int(task)], "episode_index": episode_field_index}, ds_idx
                )
                for task in np.asarray(columns["task_index"])
            ],
            dtype=object,
        )

    def _episode_annotation_arrays(
        self, ds_idx: int, episode_position: int, episode_field_index: int
    ) -> tuple[np.ndarray, at.Float[np.ndarray, "frames slots"] | None]:
        start, end = self._episode_boundaries[ds_idx][episode_position]
        returns = self._mc_returns[ds_idx]
        if returns is None and self._rl_mode:
            raise ValueError("Annotation inspection requires computed Monte Carlo returns.")
        prompts = self._episode_training_prompts(ds_idx, episode_position, episode_field_index)
        return prompts[:, None], None if returns is None else returns[start:end, None]

    def inspect_episode_annotations(
        self, ds_idx: int, episode_position: int, episode_field_index: int
    ) -> tuple[np.ndarray, at.Float[np.ndarray, "frames slots"] | None, frozenset[str], list[dict[str, Any]]]:
        """Return training prompt/MC slots and video sources without decoding or sampling.

        Labels are an object array `[frames, slots]` of prompt strings, with None marking an inactive
        slot. MC targets are aligned with the labels (entries at inactive slots are meaningless), or
        None outside rl_mode, where the loader trains no value target. The caller supplies
        the metadata field index separately from the positional rank, as packed datasets can
        have noncontiguous episode IDs. Returned arrays may share the loader's storage. The
        returned frozenset is the blocklist only; classify prompts with `_drops_instruction` to
        account for the allowlist as well.
        """
        labels, values = self._episode_annotation_arrays(ds_idx, episode_position, episode_field_index)
        spec = self._datasets[ds_idx]
        handle = self._handles[ds_idx]
        videos: list[dict[str, Any]] = []
        if spec.has_composites():
            view = self._image_views[0]
            resolution = f"composite_{view.composite_height}x{view.composite_width}"
            if handle.meta.is_v3:
                record = handle.meta.episodes[episode_field_index]
                camera = self._resolve_camera_layout(spec, view)[0]
                prefix = f"videos/observation.images.{camera}"
                chunk = int(record[f"{prefix}/chunk_index"])
                filename = f"file-{int(record[f'{prefix}/file_index']):03d}.mp4"
                relative = os.path.join(resolution, f"chunk-{chunk:03d}", filename)
                offset = float(record[f"{prefix}/from_timestamp"])
            else:
                chunk = episode_field_index // self._dataset_chunks_size[ds_idx]
                relative = os.path.join(f"chunk-{chunk:03d}", resolution, f"episode_{episode_field_index:06d}.mp4")
                offset = 0.0
            videos.append(
                {"label": "Composite", "path": os.path.join(spec.composite_videos_dir, relative), "offset": offset}
            )
        else:
            camera_layout = (
                self._image_view_camera_layout(spec) if self._image_views else self._default_camera_layout(spec)
            )
            videos.extend(
                {
                    "label": camera.removeprefix("observation.images."),
                    "path": os.path.join(spec.root, handle.meta.get_video_file_path(episode_field_index, camera)),
                    "offset": handle.meta.video_from_timestamp(episode_field_index, camera),
                }
                for camera in (f"observation.images.{key}" for key in image_view_config.present_cameras(camera_layout))
            )
        return labels, values, self._skip_subtask_instructions, videos

    def inspect_episode_tasks(self, ds_idx: int, episode_position: int) -> tuple[str, ...]:
        """Return the episode's LeRobot task names in order of first appearance.

        These are the coarse `meta/tasks` entries the dataset ships with, before any per-episode
        annotation, canonical correction, or subtask expansion the loader applies to build the
        training prompt. Offline tools use them to group episodes by the task they were recorded for.
        """
        handle = self._handles[ds_idx]
        task_indices = np.asarray(
            handle.hf_dataset.read_episode_columns(episode_position, ["task_index"])["task_index"]
        )
        return tuple(str(handle.meta.tasks[int(task)]) for task in dict.fromkeys(task_indices.tolist()))

    def inspect_episode_columns(
        self, ds_idx: int, episode_position: int, columns: Sequence[str]
    ) -> dict[str, np.ndarray]:
        """Raw parquet `columns` of the episode at position `episode_position` of dataset `ds_idx`, one row per
        frame, for offline tools that need signals the training sample leaves out. Rows are not moved by the
        episode's video delay, unlike the sample windows and `read_episode_native`."""
        handle = self._handles[ds_idx]
        data = handle.hf_dataset.read_episode_columns(episode_position, list(columns))
        return {column: np.asarray(data[column]) for column in columns}

    def read_episode_native(self, ds_idx: int, episode_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Whole-episode native `(state, action)` via one parquet read (no per-frame `__getitem__`).

        Returns the `[M, state_dim] / [M, action_dim]` arrays the norm-stats path computes from
        `_convert_episode_chunk_source` at the native rate and before the unified mappings, in the dataset's own
        coordinate frame, with the achieved chunk source (see `_convert_episode_chunk_source`) in place of the
        commanded actions when `achieved_actions` is set. The per-leaf norm-stats iterator
        (`iter_episodes_for_norm_stats_one_leaf`) also leaves the mappings out but resamples onto the `action_fps`
        grid. Public so offline tools can pull a full episode's state/action ~100x faster than looping
        `assemble_frame_at` (which decodes video and gathers a delta window per frame).
        """
        handle = self._handles[ds_idx]
        columns = [*self._norm_stats_base_columns(), *self._norm_stats_extra_columns()]
        raw_episode = handle.hf_dataset.read_episode_columns(episode_idx, columns)
        return self._convert_episode_chunk_source(
            raw_episode, ds_idx, video_delay_frames=self._video_delay_frames(ds_idx, episode_idx)
        )

    def _read_frame(self, ds_idx: int, local_idx: int) -> dict[str, Any]:
        """Gather the native LeRobot windows and any separately stored composite views."""
        spec = self._datasets[ds_idx]
        handle = self._handles[ds_idx]
        lerobot_frame = handle[local_idx]
        if spec.has_composites() and self._include_images and self._image_views:
            camera_layouts = {
                view.output_key: self._resolve_camera_layout(spec, view) for view in self._composite_videos.views
            }
            lerobot_frame.update(
                self._composite_videos.query(
                    spec,
                    handle,
                    self._dataset_fps[ds_idx],
                    self._dataset_chunks_size[ds_idx],
                    lerobot_frame,
                    camera_layouts,
                )
            )
        return lerobot_frame

    def assemble_frame_at(self, ds_idx: int, local_idx: int, *, trajectory_mode: bool = False) -> dict:
        """Assemble the canonical frame dict for `(ds_idx, local_idx)`.

        What `__getitem__` produces: composite or per-camera decode + normalization + padding.
        Public so offline tools get loader-exact frames without reaching into privates.

        `trajectory_mode=True` pins per-frame randomization (e.g. RoboCOIN's subtask
        choice, which selects reward/prompt but not the video) to a deterministic
        slot. Offline tools that only need the video pass True — it yields the same
        video frames as training while avoiding the random subtask draw, which also
        sidesteps frames training would skip via keep_mask. The default (False)
        matches training's per-frame sampling.
        """
        lerobot_frame = self._read_frame(ds_idx, local_idx)
        frame = self._assemble_frame(lerobot_frame, ds_idx, local_idx, trajectory_mode=trajectory_mode)
        if self._flora_step_returns:
            self._apply_flora_step_return(frame, ds_idx, local_idx)
        relabelled_goal = None
        if self._flora_goal_transitions:
            relabelled_goal = self._apply_flora_goal_transition(
                frame, ds_idx, local_idx, trajectory_mode=trajectory_mode
            )
        if self._latent_prompt_frame_offsets is not None:
            frame["latent_prompts"] = self._latent_prompts(
                frame,
                lerobot_frame,
                ds_idx,
                local_idx,
                trajectory_mode=trajectory_mode,
                relabelled_goal=relabelled_goal,
            )
        return frame

    def _starts_clear_of_flagged_rows(
        self,
        flagged: at.Bool[np.ndarray, " frames"],
        episode_starts: at.Int[np.ndarray, " episodes"],
        episode_ends: at.Int[np.ndarray, " episodes"],
        ds_idx: int,
    ) -> at.Bool[np.ndarray, " frames"]:
        """Whether each start frame's window (action, state and image-view offsets, clamped to its episode as the
        gather clamps them) avoids every flagged row. A flag on row r marks the step from row r - 1, so a window
        over rows [s + first, s + last] spans it when s + first < r <= s + last."""
        fps = self._dataset_fps[ds_idx]
        offsets = (
            self._action_window_offsets(fps) + self._state_window_offsets(fps) + self._image_view_offsets(fps) + [0.0]
        )
        first, last = round(min(offsets) * fps), round(max(offsets) * fps)
        episode_starts = np.asarray(episode_starts, dtype=np.int64)
        episode_ends = np.asarray(episode_ends, dtype=np.int64)
        episode_lengths = episode_ends - episode_starts
        flagged_before = np.concatenate([[0], np.cumsum(flagged)])
        starts = np.arange(len(flagged))
        low = np.maximum(starts + first, np.repeat(episode_starts, episode_lengths)) + 1
        high = np.minimum(starts + last, np.repeat(episode_ends, episode_lengths) - 1) + 1
        return flagged_before[high] - flagged_before[low] == 0

    def _sample_action_mask(self, ds_idx: int, local_idx: int) -> at.Bool[np.ndarray, " action_dim"]:
        """The action dimensions the loss scores for frame `local_idx` of dataset `ds_idx`: the dataset's mask
        (`unscored_action_mask`). Loaders whose targets differ per episode clear more dimensions."""
        del ds_idx, local_idx
        assert self._unified_action_mask is not None
        return self._unified_action_mask.copy()

    @property
    def absent_arms(self) -> tuple[str, ...]:
        """The arms this dataset records nothing for (see `configure_arm_presence`)."""
        return self._absent_arms

    def configure_arm_presence(self, absent_arms: tuple[str, ...], *, emits_arm_present: bool) -> None:
        """Declare the arms this dataset records nothing for, e.g. ("left",) for a single-arm robot mapped into the
        right slot, and whether samples carry `arm_present` (one flag per arm of `ARMS`); they always do when an arm
        is absent.

        Absent arms' groups get the placeholder of `fill_absent_arms_np` in the state, the action chunks, the
        video-conditioning actions and the action history; neither unified mapping may populate them, so they are
        cleared in `action_mask`. Raises ValueError for an unknown arm, or, when an arm is absent, if either unified
        mapping is missing or populates it.
        """
        if unknown_arms := sorted(set(absent_arms) - set(state_action_spaces.ARMS)):
            raise ValueError(f"Unknown absent arms {unknown_arms}; arms are {state_action_spaces.ARMS}.")
        if absent_arms:
            if self._action_chunk_mapping is None or self._unified_state_mapping is None:
                raise ValueError("Absent arms need both unified mappings, whose target groups name the arms.")
            assert self._unified_action_mask is not None
            for arm in absent_arms:
                state_dims = self._unified_state_mapping.target_spec.arm_dimension_mask(arm)
                if self._unified_state_mapping.get_action_mask()[state_dims].any():
                    raise ValueError(f"The unified state mapping populates the absent {arm} arm.")
                action_dims = self._action_chunk_mapping.target_spec.arm_dimension_mask(arm)
                if self._unified_action_mask[action_dims].any():
                    raise ValueError(f"The unified action mapping populates the absent {arm} arm.")
        self._absent_arms = tuple(absent_arms)
        self._emits_arm_present = emits_arm_present or bool(absent_arms)

    def _fill_absent_arms(
        self, values: at.Float[np.ndarray, "*b dim"] | None, spec: state_action_spaces.StateActionSpaceSpec
    ) -> at.Float[np.ndarray, "*b dim"] | None:
        """`values` (in the unified space `spec`) with the absent arms' placeholder; None stays None."""
        if values is None:
            return None
        return state_action_spaces.fill_absent_arms_np(values, spec, self._absent_arms)

    def attach_argus_step_table(
        self, table: argus_step_tables.StepTable, *, caption_sample_prompts: bool = False
    ) -> None:
        """Prompt the latents of the episodes `table` labels with their Argus steps (see `argus_step_tables`).

        In such an episode, every frame's prompt is the step covering it ("" between steps), while the sample's own
        `prompt` stays the dataset's, or becomes the episode's task caption in the table with
        `caption_sample_prompts`; the samples carry `text_embedding_lookup.VERBATIM_PROMPTS_KEY` so that prompt
        variants leave them alone. Steps still pass the instruction filters (`_drops_instruction`) like any other
        frame prompt. Only the episodes this loader can sample are kept. Needs per-latent prompts.
        """
        self._argus_step_prompts = self._sampled_episode_step_prompts(table, episode_captions=caption_sample_prompts)

    def attach_flora_step_table(
        self,
        table: argus_step_tables.StepTable,
        *,
        flora_step_probability: float,
        step_goals: argus_step_tables.StepGoals | None = None,
    ) -> None:
        """Prompt the latents of the episodes `table` labels with Flora's subtask steps, as `attach_argus_step_table`
        does with Argus steps (without captions).

        In an episode both tables label, each sample draws Flora's steps with probability `flora_step_probability`
        and the Argus steps otherwise; an episode only one table labels always takes that table's steps.
        `step_goals` are the relabelled goals of `table`'s steps, for `use_flora_goal_transitions`.
        """
        if not 0.0 <= flora_step_probability <= 1.0:
            raise ValueError(f"flora_step_probability must be in [0, 1], got {flora_step_probability}.")
        self._flora_step_prompts = self._sampled_episode_step_prompts(
            table, episode_captions=False, step_goals=step_goals
        )
        self._flora_step_probability = flora_step_probability

    def use_flora_step_returns(self) -> None:
        """Train the value on returns toward the end of the Flora step each frame works toward, in place of the
        dataset's own returns and value masks.

        Each Flora step's last frame is a success: reward 1 and done there, as AgiBot Beta's subtask segments are
        (`subtask_reward_and_done_per_frame`), scaled and biased by the loader's settings. The loader's discount is per
        row at `FLORA_RETURN_DISCOUNT_FPS`, so a dataset at another rate is discounted per row by
        `discount ** (FLORA_RETURN_DISCOUNT_FPS / fps)`: a second before a step's end has the same value everywhere.
        Steps the instruction filters drop (`_usable_step`) are not steps: a frame before the first step, between two
        steps or in a dropped step counts toward the next step's end, the step its now/next prompt names (see
        `EpisodeStepPrompts.now_and_next_steps`). Frames after an episode's last step, and the frames of episodes Flora
        did not label, have no target: their return is stored as NaN and their samples get `value_target_valid=False`,
        which overrides any mask the dataset's own targets set.
        """
        flora = self._flora_step_prompts
        if flora is None:
            raise ValueError("Flora step returns need a Flora step table; call attach_flora_step_table first.")
        if not self._rl_mode:
            raise ValueError("Flora step returns train a value target, which needs rl_mode.")
        for ds_idx, boundaries in enumerate(self._episode_boundaries):
            num_frames = int(boundaries[:, 1].max()) if len(boundaries) else 0
            rewards = np.zeros(num_frames, dtype=np.float32)
            dones = np.zeros(num_frames, dtype=bool)
            has_target = np.zeros(num_frames, dtype=bool)
            for episode_position, (start, end) in enumerate(boundaries.tolist()):
                step_ends = flora.episode_step_end_frames(ds_idx, episode_position, usable=self._usable_step)
                if step_ends is None or len(step_ends) == 0:
                    continue
                last_step_end = int(step_ends.max())
                if last_step_end > end - start:
                    raise ValueError(
                        f"Flora step ending at frame {last_step_end} lies past the end of dataset {ds_idx}'s "
                        f"episode at position {episode_position} ({end - start} frames)."
                    )
                success_frames = start + step_ends - 1
                rewards[success_frames] = 1.0
                dones[success_frames] = True
                has_target[start : start + last_step_end] = True
            returns = self._mc_returns_from_reward_done(
                rewards * self._reward_scale + self._reward_bias,
                dones,
                ds_idx,
                discount=self._discount ** (FLORA_RETURN_DISCOUNT_FPS / self._dataset_fps[ds_idx]),
            )
            returns[~has_target] = np.nan
            self._mc_returns[ds_idx] = returns
            logging.info(
                "%s: Flora step returns for %d of %d frames (%d successes).",
                self._datasets[ds_idx].name,
                int(has_target.sum()),
                num_frames,
                int(dones.sum()),
            )
        self._flora_step_returns = True

    def _apply_flora_step_return(self, frame: dict[str, Any], ds_idx: int, local_idx: int) -> None:
        """Set `frame`'s `mc_return` and `value_target_valid` to its Flora step return (`use_flora_step_returns`); a
        frame without one gets an invalid target and a placeholder return of 0."""
        mc_return_table = self._mc_returns[ds_idx]
        assert mc_return_table is not None
        mc_return = float(mc_return_table[local_idx])
        has_target = np.isfinite(mc_return)
        frame["mc_return"] = np.float32(mc_return if has_target else 0.0)
        frame["value_target_valid"] = np.asarray(has_target, dtype=bool)

    def use_flora_goal_transitions(self) -> None:
        """Give every sample the transition from its start frame to the end of its prediction video, rewarded toward
        the goal its now/next prompt names, and relabel some samples with a goal their clip does not reach. A value
        function trained on these bootstraps from the state at the end of the prediction video.

        A sample's transition runs from its start frame to the successor frame, the last frame of its prediction
        video. Under its own prompt, the goal is the end of the Flora step the start frame works toward (the "Now"
        step): if that step's last frame comes before the successor, the reward is the return of
        `use_flora_step_returns` at the start frame and the transition terminates; otherwise the reward is 0 and the
        transition continues at the successor, under the same prompt. A sample that starts inside a step with
        relabelled goals (`StepGoals`) and whose successor lies in its episode takes one of them as its "Now" text
        with the step's relabel probability, its kind drawn uniformly and then a goal of that kind: the clip does not
        reach it, so the reward is 0 and the transition continues. That holds while the prediction video is no longer
        than the span over which the goals were judged unreached (see `StepGoals`). A trajectory-mode frame is never
        relabelled.

        Samples carry `goal_relabelled`. `value_target_valid` is false where there is no "Now" step: after the
        episode's last step and in an unlabelled episode. Every other sample has a target, because a transition
        whose successor lies past the episode's end reaches its step's last frame first and terminates.

        Needs a Flora step table with relabelled goals and no Argus step table, Flora step returns without a reward
        bias, now/next prompts, a prediction video, and in every sampled dataset a next
        state read at the end of that video, a whole number of rows after the start frame.
        """
        flora = self._flora_step_prompts
        if flora is None or not flora.has_relabelled_goals:
            raise ValueError("Flora goal transitions need a Flora step table with step goals attached.")
        if not self._flora_step_returns or not self._now_next_prompts:
            raise ValueError("Flora goal transitions need Flora step returns and now/next prompts.")
        if self._now_next_step_rule != DEFAULT_NOW_NEXT_STEP_RULE:
            raise ValueError(
                "Flora goal transitions follow the rule that a frame between steps works toward the next one, so they "
                f"cannot combine with now_next_step_rule={self._now_next_step_rule!r}."
            )
        if self._argus_step_prompts is not None:
            raise ValueError("Flora goal transitions read the Flora steps alone; attach no Argus step table.")
        if self._reward_bias != 0.0:
            raise ValueError(
                "Flora goal transitions give a transition that does not reach its goal a reward of 0, which a "
                f"reward bias (here {self._reward_bias}) would make disagree with the Flora step returns."
            )
        successor_seconds = max(self._prediction_view().offsets)
        # A dataset none of whose frames this loader samples (a repository the filters drop whole) is not checked.
        for ds_idx in np.unique(self._global_index[:, 0]).tolist():
            fps = self._dataset_fps[ds_idx]
            next_state_seconds = self._action_chunk_size / self._action_step_rate(fps)
            if abs(next_state_seconds - successor_seconds) > 1e-6:
                raise ValueError(
                    f"{self._datasets[ds_idx].name}: the next state is read {next_state_seconds} s after the start "
                    f"frame, but the prediction video ends {successor_seconds} s after it."
                )
            # Otherwise the successor frame (rounded up to a whole row) and the next state's row could differ.
            if abs(successor_seconds * fps - round(successor_seconds * fps)) > 1e-6:
                raise ValueError(
                    f"{self._datasets[ds_idx].name}: the prediction video ends {successor_seconds} s after the start "
                    f"frame, which is not a whole number of rows at {fps} fps."
                )
        self._flora_goal_transitions = True

    def _prediction_view(self) -> image_view_config.ImageViewConfig:
        """The one image view that carries the prediction video."""
        prediction_views = [view for view in self._image_views if view.output_key == "prediction_video"]
        if len(prediction_views) != 1:
            raise ValueError(
                f"Expected exactly one image view with output_key 'prediction_video', got {len(prediction_views)}. "
                "Give the data config's `image_views` exactly one `ImageViewConfig` with that output key: the goal "
                "transition reads its successor frame from it."
            )
        return prediction_views[0]

    def _goal_transition_successor_rows(self, ds_idx: int) -> int:
        """The number of rows from a sample's start frame to its successor frame, the row the last frame of its
        prediction video is read from."""
        (successor_rows,) = text_embedding_lookup.offsets_in_whole_frames(
            (max(self._prediction_view().offsets),), self._dataset_fps[ds_idx]
        )
        return successor_rows

    def _has_goal_transition_successor(self, ds_idx: int, local_idx: int) -> bool:
        """Whether the successor frame of the sample starting at `local_idx` lies in its episode."""
        return local_idx + self._goal_transition_successor_rows(ds_idx) < self._episode_end_for_frame(ds_idx, local_idx)

    def _apply_flora_goal_transition(
        self, frame: dict[str, Any], ds_idx: int, local_idx: int, *, trajectory_mode: bool
    ) -> str | None:
        """Set `frame`'s `reward`, `termination`, `truncation`, `value_target_valid` and `goal_relabelled` to its
        transition toward the goal of its prompt (`use_flora_goal_transitions`), and return the relabelled goal that
        replaces its "Now" step, or None when it keeps its own. `frame` must already carry its Flora step return
        (`_apply_flora_step_return`), which is the reward of a transition that reaches its step's end. A relabelled
        sample keeps the `mc_return` of its own step, which says nothing about its relabelled goal."""
        flora = self._flora_step_prompts
        assert flora is not None
        assert flora.step_relabel_probability is not None
        episode_position, episode_start = self._episode_for_frame(ds_idx, local_idx)
        frame_in_episode = local_idx - episode_start
        step_rows = flora.now_and_next_step_rows(ds_idx, episode_position, frame_in_episode, usable=self._usable_step)
        now_row = None if step_rows is None else step_rows[0]
        has_successor = self._has_goal_transition_successor(ds_idx, local_idx)
        relabelled_goal = None
        reward = 0.0
        termination = False
        if now_row is not None:
            starts_inside_now_step = frame_in_episode >= int(flora.step_start_frame[now_row])
            may_relabel = not trajectory_mode and has_successor and starts_inside_now_step
            if may_relabel and np.random.random() < float(flora.step_relabel_probability[now_row]):
                goals = flora.relabelled_goals(now_row)
                kinds = sorted({kind for kind, _ in goals})
                drawn_kind = kinds[np.random.randint(len(kinds))]
                goals_of_kind = [text for kind, text in goals if kind == drawn_kind]
                relabelled_goal = goals_of_kind[np.random.randint(len(goals_of_kind))]
            step_last_frame = int(flora.step_end_frame[now_row]) - 1
            reaches_step_end = step_last_frame < frame_in_episode + self._goal_transition_successor_rows(ds_idx)
            if relabelled_goal is None and reaches_step_end:
                # Flora returns restart after each step's last frame, so the return at the start frame is the
                # step's success reward discounted over the rows up to that frame.
                reward = float(frame["mc_return"])
                termination = True
        frame["reward"] = np.float32(reward)
        frame["termination"] = termination
        frame["truncation"] = not termination and not has_successor
        # A step ends inside its episode, so a transition toward one either has a successor or terminates.
        frame["value_target_valid"] = np.asarray(now_row is not None, dtype=bool)
        frame["goal_relabelled"] = np.asarray(relabelled_goal is not None, dtype=bool)
        return relabelled_goal

    def use_now_next_prompts(
        self, step_rule: NowNextStepRule = DEFAULT_NOW_NEXT_STEP_RULE, *, without_next: bool = False
    ) -> None:
        """Give every latent of a sample, and the sample's `prompt`, one text naming the step the sample's start frame
        works toward and the step after it: "Now: <step>. Next: <next step>." (see `_now_next_prompt`). With
        `without_next` the prompt is "Now: <step>." alone: a value function trained on relabelled goals
        (`use_flora_goal_transitions`) could otherwise tell a relabelled prompt from its text, by a "Now" that does not
        lead to its "Next".

        `step_rule` says which step a frame outside every usable step works toward (see `NowNextStepRule`): with
        "toward_next_step" the step covering the frame or else the next to start, with "covering_step_only" the step
        covering it and none before the first step, between steps or in a step the instruction filters drop.

        The steps are those the sample draws (`_step_prompts_by_preference`); when they give the frame no step, the
        other table's steps are tried, and when neither has one, every latent keeps the sample's own prompt. Needs
        per-latent prompts.

        In validation (`trajectory_mode`), where Flora and Argus both label an episode and the Flora probability lies
        strictly between zero and one, `_step_prompts_by_preference` takes the more probable table (Flora's on a tie)
        instead of drawing one at random as training does, so validation reads the same prompts on every run.
        """
        if self._latent_prompt_frame_offsets is None:
            raise ValueError("Now/next prompts fill the per-latent prompts; set latent_prompt_frame_offsets.")
        if step_rule not in get_args(NowNextStepRule):
            raise ValueError(f"step_rule must be one of {get_args(NowNextStepRule)}, got {step_rule!r}.")
        self._now_next_prompts = True
        self._now_next_step_rule = step_rule
        self._now_next_prompts_include_next = not without_next

    def _sampled_episode_step_prompts(
        self,
        table: argus_step_tables.StepTable,
        *,
        episode_captions: bool,
        step_goals: argus_step_tables.StepGoals | None = None,
    ) -> argus_step_tables.EpisodeStepPrompts:
        """`table`'s steps of the episodes this loader can sample, with their `step_goals`. Needs per-latent
        prompts."""
        if self._latent_prompt_frame_offsets is None:
            raise ValueError("Step prompts replace per-latent prompts; set latent_prompt_frame_offsets.")
        episode_positions = []
        for ds_idx in range(len(self._datasets)):
            local_indices = self._global_index[self._global_index[:, 0] == ds_idx, 1]
            starts = self._episode_boundaries[ds_idx][:, 0]
            episode_positions.append(np.searchsorted(starts, local_indices, side="right") - 1)
        return argus_step_tables.episode_step_prompts(
            table,
            repo_ids=[spec.repo_id for spec in self._datasets],
            sorted_episode_indices=[np.asarray(sorted(handle.meta.episodes)) for handle in self._handles],
            episode_boundaries=self._episode_boundaries,
            episode_positions=episode_positions,
            episode_captions=episode_captions,
            step_goals=step_goals,
        )

    def _step_prompts_by_preference(
        self, ds_idx: int, episode_position: int, *, trajectory_mode: bool
    ) -> tuple[argus_step_tables.EpisodeStepPrompts, ...]:
        """The step tables labelling the episode, the one this sample draws first: where both Flora and Argus label
        it, Flora's with probability `_flora_step_probability`; empty if neither does. With `trajectory_mode` there is
        no draw: the table drawn more often comes first (Flora's on a tie), so validation reads the same prompts on
        every run."""
        flora = self._flora_step_prompts
        argus = self._argus_step_prompts
        labelling = tuple(
            steps for steps in (flora, argus) if steps is not None and steps.labels_episode(ds_idx, episode_position)
        )
        if len(labelling) < 2:
            return labelling
        if trajectory_mode:
            draws_argus_first = self._flora_step_probability < 0.5
        else:
            draws_argus_first = np.random.random() >= self._flora_step_probability
        return labelling[::-1] if draws_argus_first else labelling

    def _usable_step(self, text: str) -> bool:
        """Whether a step's text can prompt a sample: steps the instruction filters drop are not steps to now/next
        prompts and Flora returns, which move on to the next step."""
        return not self._drops_instruction(text)

    def _now_next_prompt(
        self,
        step_prompts: argus_step_tables.EpisodeStepPrompts,
        ds_idx: int,
        episode_position: int,
        frame: int,
        *,
        relabelled_goal: str | None = None,
    ) -> str | None:
        """ "Now: <step `frame` works toward>. Next: <following step>." from steps the instruction filters keep. The
        "Next" part is left out for the last step, and always when the loader's prompts name the current step alone
        (`use_now_next_prompts`). None when `_now_next_step_rule` gives `frame` no step: after the last step, and with
        "covering_step_only" also before the first step, between steps and in a dropped one (see
        `EpisodeStepPrompts.now_and_next_steps` and `current_and_next_steps`). `step_prompts` must label the episode. A
        `relabelled_goal` takes the place of the "Now" step."""
        steps_of_frame = (
            step_prompts.current_and_next_steps
            if self._now_next_step_rule == "covering_step_only"
            else step_prompts.now_and_next_steps
        )
        now_and_next = steps_of_frame(ds_idx, episode_position, frame, usable=self._usable_step)
        assert now_and_next is not None
        now, following = now_and_next
        if now is None:
            assert relabelled_goal is None, "a relabelled goal replaces a step"
            return None
        if relabelled_goal is not None:
            now = relabelled_goal
        return _prompt_style.now_next_prompt(now, following if self._now_next_prompts_include_next else None)

    def _latent_prompts(
        self,
        frame: dict[str, Any],
        lerobot_frame: dict[str, Any],
        ds_idx: int,
        local_idx: int,
        *,
        trajectory_mode: bool = False,
        relabelled_goal: str | None = None,
    ) -> tuple[str, ...]:
        """The prompt of every latent in `_latent_prompt_frame_offsets` for the sample starting at `local_idx`.

        A latent takes the prompt most of its usable frames carry (the later one on a tie). Frames are clamped to
        the episode, as the video is. A frame's prompt is unusable when it is empty or the instruction filters
        drop it; a latent without usable frames keeps the previous latent's prompt, and leading latents without
        usable frames take the sample's `prompt`. In an episode with steps (Argus or Flora, the sample's first
        choice of `_step_prompts_by_preference`), the steps are the frame prompts, while the sample's `prompt` keeps
        the dataset's, or takes the episode's caption when the Argus steps carry captions. With now/next prompts
        (`use_now_next_prompts`), every latent and the sample's `prompt` read the first `_now_next_prompt` the
        preferred step tables give, or the sample's own `prompt` when none does; a `relabelled_goal`
        (`use_flora_goal_transitions`) replaces its "Now" step.
        """
        assert self._latent_prompt_frame_offsets is not None
        episode_position, episode_start = self._episode_for_frame(ds_idx, local_idx)
        step_prompts_by_preference = self._step_prompts_by_preference(
            ds_idx, episode_position, trajectory_mode=trajectory_mode
        )
        if self._now_next_prompts:
            now_next_prompt = None
            for step_prompts in step_prompts_by_preference:
                now_next_prompt = self._now_next_prompt(
                    step_prompts, ds_idx, episode_position, local_idx - episode_start, relabelled_goal=relabelled_goal
                )
                if now_next_prompt is not None:
                    break
            frame[text_embedding_lookup.VERBATIM_PROMPTS_KEY] = now_next_prompt is not None
            if now_next_prompt is not None:
                frame["prompt"] = now_next_prompt
            return (frame["prompt"],) * len(self._latent_prompt_frame_offsets)
        episode_end = int(self._episode_boundaries[ds_idx][episode_position, 1])
        latent_frames = [
            [
                min(max(local_idx + frame_offset, episode_start), episode_end - 1)
                for frame_offset in text_embedding_lookup.offsets_in_whole_frames(offsets, self._dataset_fps[ds_idx])
            ]
            for offsets in self._latent_prompt_frame_offsets
        ]
        flat_frames = np.asarray([frame_index for frames in latent_frames for frame_index in frames], dtype=np.int64)
        frame[text_embedding_lookup.VERBATIM_PROMPTS_KEY] = bool(step_prompts_by_preference)
        if not step_prompts_by_preference:
            flat_prompts = list(self._prompts_at_frames(ds_idx, flat_frames, frame, lerobot_frame))
        else:
            drawn_step_prompts = step_prompts_by_preference[0]
            if drawn_step_prompts.has_episode_captions:
                frame["prompt"] = drawn_step_prompts.episode_caption(ds_idx, episode_position)
            frame_step_prompts = drawn_step_prompts.episode_prompts(
                ds_idx, episode_position, flat_frames - episode_start
            )
            assert frame_step_prompts is not None
            flat_prompts = list(frame_step_prompts)
        frame_prompts_per_latent = []
        next_frame = 0
        for frames in latent_frames:
            frame_prompts_per_latent.append(flat_prompts[next_frame : next_frame + len(frames)])
            next_frame += len(frames)
        return text_embedding_lookup.majority_latent_prompts(
            frame_prompts_per_latent, leading_prompt=frame["prompt"], drops_prompt=self._drops_instruction
        )

    def _prompts_at_frames(
        self,
        ds_idx: int,
        frame_indices: at.Int[np.ndarray, " frames"],
        frame: dict[str, Any],
        lerobot_frame: dict[str, Any],
    ) -> Sequence[str]:
        """The training prompt at each of `frame_indices` (dataset-local, inside the sample's episode).

        `frame` is the assembled sample, from which overrides may read and remove private keys; `lerobot_frame`
        is the raw start-frame item. A frame's prompt is the one a sample starting there would carry (the one
        `_episode_training_prompts` reports), except where an override follows the sample's own subtask
        (RoboCOIN). The default suits datasets whose prompt is the episode's task: every frame carries the
        start frame's. Subclasses with per-frame prompts override it.
        """
        del frame
        return [self._resolve_prompt(lerobot_frame, ds_idx)] * len(frame_indices)

    def sampled_successor_frame_plan(self) -> SampledSuccessorFramePlan:
        """Describe successor frames required by this single-repository dataset.

        The plan uses the same filtered transition-start index and subclass-specific successor
        semantics as training. It therefore includes successor frames that fall between sampled
        starts while excluding episode boundaries and embodiment-specific terminal states.
        """
        if len(self._datasets) != 1:
            raise ValueError(
                "sampled_successor_frame_plan requires a dataset containing exactly one repository; "
                f"got {len(self._datasets)}."
            )
        global_index: at.Int[np.ndarray, "sampled_starts 2"] = np.asarray(self._global_index)
        if global_index.size and np.any(global_index[:, 0] != 0):
            raise ValueError("A single-repository dataset contains transition starts for another dataset index.")
        sampled_starts = global_index[:, 1].astype(np.int64, copy=False)
        successor_mask = self._transition_successor_mask(0, sampled_starts)
        successor_indices = np.unique(sampled_starts[successor_mask] + self._transition_rows(0))
        episode_boundaries = np.array(self._episode_boundaries[0], dtype=np.int64, copy=True)
        frame_indices_by_episode = tuple(
            successor_indices[
                np.searchsorted(successor_indices, episode_start, side="left") : np.searchsorted(
                    successor_indices, episode_end, side="left"
                )
            ]
            for episode_start, episode_end in episode_boundaries
        )
        return SampledSuccessorFramePlan(
            episode_boundaries=episode_boundaries,
            successor_frame_indices=successor_indices,
            frame_indices_by_episode=frame_indices_by_episode,
            num_sampled_start_frames=len(sampled_starts),
        )

    def assemble_policy_observation_at(self, local_idx: int) -> dict[str, Any]:
        """Assemble one deterministic raw observation for policy inference.

        This single-repository interface projects the loader frame into the input accepted by
        `Policy`: positional camera images, state, prompt, dataset identity, and each configured
        image view. Subclasses that randomize annotations select their first allowed prompt.
        """
        if len(self._datasets) != 1:
            raise ValueError(
                "assemble_policy_observation_at requires a dataset containing exactly one repository; "
                f"got {len(self._datasets)}."
            )
        frame = self.assemble_frame_at(0, local_idx, trajectory_mode=True)
        observation = frame["observation"]
        policy_observation: dict[str, Any] = {
            "image": {key: value for key, value in observation.items() if key != "state"},
            "state": observation["state"],
            "prompt": frame["prompt"],
            "dataset_id": frame["dataset_id"],
        }
        for image_view in self._image_views:
            policy_observation[image_view.output_key] = frame[image_view.output_key]
        return policy_observation

    def policy_prompt_at(self, local_idx: int) -> str:
        """The deterministic prompt `assemble_policy_observation_at` would attach to `local_idx`.

        The default assembles the whole frame, images included. Subclasses that hold per-frame
        prompt tables override this to answer without decoding video.
        """
        return self.assemble_policy_observation_at(local_idx)["prompt"]

    def __getitem__(self, i: int) -> dict:
        ds_idx, local_idx = (int(index) for index in self._global_index[i])
        return self.assemble_frame_at(ds_idx, local_idx)

    def transition_has_successor(self, ds_idx: int, local_idx: int) -> bool:
        """Whether a successor state exists for the transition starting at `local_idx`.

        The base implementation returns false when the successor row reaches
        the episode boundary. Value-function training rejects boundaries represented as
        truncations rather than terminations.
        """
        ep_end = self._episode_end_for_frame(ds_idx, local_idx)
        return local_idx + self._transition_rows(ds_idx) < ep_end

    def _transition_end_indices(
        self, ds_idx: int, local_indices: at.Int[np.ndarray, " transitions"]
    ) -> at.Int[np.ndarray, " transitions"]:
        """Exclusive episode boundary governing whether each transition has a successor."""
        episode_ends = self._episode_boundaries[ds_idx][:, 1]
        episode_positions = np.searchsorted(episode_ends, local_indices, side="right")
        return episode_ends[episode_positions]

    def _transition_successor_mask(
        self, ds_idx: int, local_indices: at.Int[np.ndarray, " transitions"]
    ) -> at.Bool[np.ndarray, " transitions"]:
        """Whether each transition start has a valid state at one action horizon later."""
        return local_indices + self._transition_rows(ds_idx) < self._transition_end_indices(ds_idx, local_indices)

    def _terminal_frame_index(self, ds_idx: int, local_idx: int) -> int:
        """Frame carrying the fabricated terminal reward for `local_idx`'s episode."""
        return self._episode_end_for_frame(ds_idx, local_idx) - 1

    def _fabricated_terminal_indices_for_validation(self, ds_idx: int) -> at.Int[np.ndarray, " terminals"] | None:
        """Terminal indices known analytically for the base fabricated-reward semantics."""
        if not self._uses_fabricated_sparse_reward[ds_idx]:
            return None
        terminal_indices = [
            self._terminal_frame_index(ds_idx, int(episode_start))
            for episode_start, _ in self._episode_boundaries[ds_idx]
        ]
        return np.asarray(terminal_indices, dtype=np.int64)

    def _validate_no_truncated_transitions(
        self,
        handle: Any,
        spec: LeRobotDatasetSpec,
        ds_idx: int,
        valid_frames: at.Int[np.ndarray, " transitions"],
    ) -> None:
        """Reject raw or episode-boundary truncations before the first training sample is drawn."""
        if valid_frames.size == 0:
            return
        self._validate_no_raw_truncations(handle, spec, ds_idx, valid_frames)

        termination_indices = self._fabricated_terminal_indices_for_validation(ds_idx)
        if termination_indices is None:
            reward_and_done = self._reward_and_done_per_frame(handle, ds_idx)
            if reward_and_done is None:
                raise RuntimeError(
                    f"{type(self).__name__} must override `_validate_no_truncated_transitions` because its "
                    "RL fields are not represented by `_reward_and_done_per_frame`."
                )
            _, terminations = reward_and_done
            termination_indices = np.flatnonzero(terminations)
        num_truncated = 0
        first_truncated_starts: list[int] = []
        for episode_start, episode_end in self._episode_boundaries[ds_idx]:
            left = int(np.searchsorted(valid_frames, episode_start, side="left"))
            right = int(np.searchsorted(valid_frames, episode_end, side="left"))
            episode_frames = valid_frames[left:right]
            no_successor_starts = episode_frames[~self._transition_successor_mask(ds_idx, episode_frames)]
            if no_successor_starts.size == 0:
                continue
            transition_ends = self._transition_end_indices(ds_idx, no_successor_starts)
            window_ends = np.minimum(no_successor_starts + self._transition_rows(ds_idx), transition_ends)
            next_termination_positions = np.searchsorted(termination_indices, no_successor_starts, side="left")
            positions_in_bounds = next_termination_positions < termination_indices.size
            has_termination = np.zeros(no_successor_starts.shape, dtype=bool)
            has_termination[positions_in_bounds] = (
                termination_indices[next_termination_positions[positions_in_bounds]] < window_ends[positions_in_bounds]
            )
            truncated_starts = no_successor_starts[~has_termination]
            num_truncated += int(truncated_starts.size)
            if len(first_truncated_starts) < 10:
                first_truncated_starts.extend(
                    int(index) for index in truncated_starts[: 10 - len(first_truncated_starts)]
                )
        if num_truncated:
            raise ValueError(
                f"Value-function training does not support truncations, but repo '{spec.repo_id}' has "
                f"{num_truncated} sampled transition(s) that reach a boundary without a terminal "
                f"label; first start-frame indices: {first_truncated_starts}."
            )

    def _validate_no_raw_truncations(
        self,
        handle: Any,
        spec: LeRobotDatasetSpec,
        ds_idx: int,
        valid_frames: at.Int[np.ndarray, " transitions"],
    ) -> None:
        """Reject explicit truncation labels in episodes that contribute sampled transitions."""
        features = frozenset(handle.features.keys()) if hasattr(handle, "features") else frozenset()
        truncation_columns = tuple(
            column for column in ("truncation", "is_truncated", "truncated") if column in features
        )
        if truncation_columns:
            for episode_position, (episode_start, episode_end) in enumerate(self._episode_boundaries[ds_idx]):
                left = int(np.searchsorted(valid_frames, episode_start, side="left"))
                right = int(np.searchsorted(valid_frames, episode_end, side="left"))
                if left == right:
                    continue
                episode_columns = handle.hf_dataset.read_episode_columns(episode_position, list(truncation_columns))
                if any(np.any(np.asarray(episode_columns[column], dtype=bool)) for column in truncation_columns):
                    raise ValueError(
                        f"Value-function training does not support truncations, but repo '{spec.repo_id}' "
                        f"episode at position {episode_position} contains a truncated frame."
                    )

    def _last_real_action_offset(self, ds_idx: int, local_idx: int, fps: float) -> int:
        """Last recorded action step relative to this frame, shared by current, next and video chunks."""
        # A shifted source command uses a native-row offset before resampling. Achieved actions
        # instead read one state step ahead on the delivered grid, regardless of the command source.
        episode_position, _ = self._episode_for_frame(ds_idx, local_idx)
        ep_end = int(self._episode_boundaries[ds_idx][episode_position, 1])
        first_row = local_idx - self._video_delay_frames(ds_idx, episode_position)
        rows_left = ep_end - 1 - first_row
        if self._achieved_actions:
            return self._action_steps_until(rows_left, fps) - 1
        return self._action_steps_until(rows_left - self._commanded_action_offset_frames, fps)

    def _transition_fields(
        self, lerobot_frame: dict[str, Any], ds_idx: int, local_idx: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Pad in native coordinates, then project the current, successor and history windows.

        Keep optional fields separate until the frame's common metadata has been inserted.
        """
        h = self._action_chunk_size
        spec = self._datasets[ds_idx]
        fps = self._dataset_fps[ds_idx]

        transition = self._extract_state_and_actions(lerobot_frame, ds_idx)
        if self._state_history_lag_seconds and transition.state_history is None:
            raise ValueError(
                f"{type(self).__name__}._extract_state_and_actions returned no state_history although "
                f"state_history_lag_seconds={self._state_history_lag_seconds} are configured."
            )
        current_state = np.asarray(transition.current_state, dtype=np.float32)
        current_actions = np.asarray(transition.current_actions, dtype=np.float32)
        next_state = None if transition.next_state is None else np.asarray(transition.next_state, dtype=np.float32)
        next_actions = (
            None if transition.next_actions is None else np.asarray(transition.next_actions, dtype=np.float32)
        )
        video_conditioning_actions = (
            None
            if transition.video_conditioning_actions is None
            else np.asarray(transition.video_conditioning_actions, dtype=np.float32)
        )

        last_real_action_offset = self._last_real_action_offset(ds_idx, local_idx, fps)
        current_action_is_pad = np.arange(h) > last_real_action_offset
        if video_conditioning_actions is not None:
            video_conditioning_actions = _pad_action_tail(video_conditioning_actions, last_real_action_offset)

        if self._rl_mode:
            current_actions = _pad_action_tail(current_actions, last_real_action_offset)
            assert next_actions is not None
            if last_real_action_offset < h:
                # The entire successor lies past the episode. Carry the current chunk's last pose forward.
                next_actions = np.broadcast_to(current_actions[-1:], next_actions.shape).copy()
            else:
                next_actions = _pad_action_tail(next_actions, last_real_action_offset - h)
            # A goal transition has a successor whenever the last frame of its prediction video lies in the episode.
            # The loaders that override `transition_has_successor` also deny one by the dataset's own rules (a terminal
            # in the action window, a next state outside RoboCOIN's allowed subtasks), which goal transitions, rewarded
            # by Flora steps instead, must ignore.
            has_successor = (
                self._has_goal_transition_successor(ds_idx, local_idx)
                if self._flora_goal_transitions
                else self.transition_has_successor(ds_idx, local_idx)
            )
            if not has_successor:
                next_state = current_state.copy()

        action_history = action_history_is_pad = None
        if self._action_history_steps:
            assert transition.action_history is not None
            assert self._action_chunk_mapping is not None
            action_history = self._action_chunk_mapping.apply_mapping_np(
                np.asarray(transition.action_history, dtype=np.float32)
            )
            action_history_is_pad = self._action_history_is_pad(ds_idx, local_idx, fps)

        if self._action_chunk_mapping is not None:
            current_actions = self._action_chunk_mapping.apply_mapping_np(current_actions)
            if next_actions is not None:
                next_actions = self._action_chunk_mapping.apply_mapping_np(next_actions)
            if video_conditioning_actions is not None:
                video_conditioning_actions = self._action_chunk_mapping.apply_mapping_np(video_conditioning_actions)

        state_history = (
            None if transition.state_history is None else np.asarray(transition.state_history, dtype=np.float32)
        )
        if self._unified_state_mapping is not None:
            current_state = self._unified_state_mapping.apply_mapping_np(current_state)
            if next_state is not None:
                next_state = self._unified_state_mapping.apply_mapping_np(next_state)
            if state_history is not None:
                state_history = self._unified_state_mapping.apply_mapping_np(state_history)
            if not self._may_lack_gripper_openings():
                require_gripper_openings(
                    current_state, self._unified_state_mapping.target_spec, sample=f"{spec.name} frame {local_idx}"
                )
        if self._absent_arms:
            # `configure_arm_presence` requires both unified mappings once an arm is absent.
            assert self._unified_state_mapping is not None
            assert self._action_chunk_mapping is not None
            state_spec = self._unified_state_mapping.target_spec
            action_spec = self._action_chunk_mapping.target_spec
            current_state = self._fill_absent_arms(current_state, state_spec)
            next_state = self._fill_absent_arms(next_state, state_spec)
            current_actions = self._fill_absent_arms(current_actions, action_spec)
            next_actions = self._fill_absent_arms(next_actions, action_spec)
            video_conditioning_actions = self._fill_absent_arms(video_conditioning_actions, action_spec)
            action_history = self._fill_absent_arms(action_history, action_spec)

        observation: dict[str, Any] = {"state": current_state}
        if transition.chunk_delta_reference is not None:
            if self._action_chunk_mapping is None:
                raise ValueError("A chunk-delta reference is mapped like the actions, so it needs an action mapping.")
            observation["chunk_delta_reference"] = self._action_chunk_mapping.apply_mapping_np(
                np.asarray(transition.chunk_delta_reference, dtype=np.float32)
            )
        if state_history is not None:
            # Unlike the current state, the history does not pass through `_fill_absent_arms`: an absent arm's rows keep
            # the zeros of the unified mapping, orientations included, where the current state holds the identity
            # rotation of the absent-arm placeholder.
            observation["state_history"] = state_history.astype(np.float32, copy=False)
            observation["state_history_is_pad"] = self._state_history_is_pad(ds_idx, local_idx, fps)
        next_observation: dict[str, Any] | None = {"state": next_state} if self._rl_mode else None

        frame: dict[str, Any] = {
            "observation": observation,
            "actions": current_actions,
            "action_is_pad": current_action_is_pad,
            "dataset_id": spec.name,
        }
        optional_fields: dict[str, Any] = {}
        if next_observation is not None:
            optional_fields["next_observation"] = next_observation
        if next_actions is not None:
            optional_fields["next_actions"] = next_actions
        if video_conditioning_actions is not None:
            optional_fields["video_conditioning_actions"] = video_conditioning_actions
        if action_history is not None:
            optional_fields["action_history"] = action_history
            optional_fields["action_history_is_pad"] = action_history_is_pad
        return frame, optional_fields

    def _assemble_images(
        self,
        lerobot_frame: dict[str, Any],
        spec: LeRobotDatasetSpec,
        fps: float,
        local_idx: int,
        observation: dict[str, Any],
        next_observation: dict[str, Any] | None,
        *,
        trajectory_mode: bool,
    ) -> dict[str, Any]:
        """Populate positional camera slots or return the named image views for this frame."""
        if not self._include_images:
            return {}

        # A plain camera stack fills positional slots in resolved layout order on both observations.
        if not self._image_views:
            for cam_idx, cam_short in enumerate(self._default_camera_layout(spec)):
                # `_query_videos` returns float32 [T, C, H, W] in [0, 1],
                # squeezed to [C, H, W] when T == 1.
                arr = lerobot_frame[f"observation.images.{cam_short}"].detach().cpu().numpy()
                if arr.ndim == 3:
                    arr = arr[None]
                stack = np.clip(np.transpose(arr, (0, 2, 3, 1)) * 255.0, 0, 255).astype(np.uint8)
                slot_key = f"cam_{cam_idx}"
                observation[slot_key] = stack[0]
                if next_observation is not None and stack.shape[0] > 1:
                    next_observation[slot_key] = stack[1]
            return {}

        camera_layouts = {view.output_key: self._resolve_camera_layout(spec, view) for view in self._image_views}
        crop_windows = None
        if self._camera_crop is not None and not trajectory_mode:
            # The visit seed comes from the worker's global RNG, which the DataLoader seeds per worker,
            # so a frame gets a new crop on every visit rather than the same one each epoch.
            crop_windows = lerobot_composite_video.sample_camera_crop_windows(
                self._camera_crop,
                spec.name,
                int(local_idx),
                visit_seed=int(np.random.randint(np.iinfo(np.int64).max, dtype=np.int64)),
            )
        elif self._camera_crop is not None and self._camera_crop.geometry == "tile_aspect":
            # A trajectory's frames must share one window, and cameras decoded at their display aspect
            # still need cropping to their tiles. Frame-aspect cameras decode squeezed to their tiles
            # already, so a trajectory skips the crop.
            crop_windows = lerobot_composite_video.mean_camera_crop_windows(self._camera_crop)
        return self._composite_videos.assemble_image_views(
            lerobot_frame,
            fps,
            self._image_view_offsets(fps),
            camera_layouts,
            crop_windows,
        )

    def _assemble_frame(
        self, lerobot_frame: dict[str, Any], ds_idx: int, local_idx: int, *, trajectory_mode: bool = False
    ) -> dict:
        """Translate LeRobot's delta-expanded dict into the loader's canonical shape.

        Output layout:
            observation: {state, cam_0, cam_1, cam_2, ...}
                         plus state_history: [num_lags, state_dim] with `state_history_lag_seconds`
                         (the rows are the states `lag_j` seconds before the start frame, in `state_history_row_order`)
                         and state_history_is_pad: [num_lags] (True where that lag precedes the episode start)
            next_observation: {state, cam_*}     (RL only)
            actions: [H, action_dim]
            action_is_pad: [H]                 (True for repeated episode-tail padding)
            next_actions: [H, action_dim]        (RL only)
            video_conditioning_actions: [video_H, action_dim]  (when configured)
            action_history: [history_steps, action_dim]  (with `action_history_steps`)
            action_history_is_pad: [history_steps]     (True for steps before the episode start)
            reward, mc_return, termination, truncation   (RL only; scalars)
            value_target_valid: bool             (when truncation masking is enabled)
            dataset_id: str
            fps: float32 scalar      (steps per second of the action windows: `action_fps` when
                                      resampled, else the dataset's own fps)
            <image_view.output_key>: [3, T_view, H, W] float32
            next_<image_view.output_key>: same    (RL only, if view has offsets)

        `trajectory_mode=True` signals that the caller (`iter_trajectories`) wants
        per-frame outputs that are consistent across a single trajectory — e.g.,
        no per-frame randomization. The base implementation replaces its only randomization, the
        random camera crop, with each slot's mean window (`mean_camera_crop_windows`); subclasses
        that add their own (like RoboCOIN's subtask sampling) should branch on it too.
        """
        spec = self._datasets[ds_idx]
        fps = self._dataset_fps[ds_idx]
        frame, optional_fields = self._transition_fields(lerobot_frame, ds_idx, local_idx)
        # Crop draws precede any stochastic prompt selection. Named views are merged last.
        image_view_outputs = self._assemble_images(
            lerobot_frame,
            spec,
            fps,
            local_idx,
            frame["observation"],
            optional_fields.get("next_observation"),
            trajectory_mode=trajectory_mode,
        )
        frame["fps"] = np.float32(self._action_step_rate(fps))
        frame.update(optional_fields)

        # RL fields
        if self._rl_mode:
            frame["reward"], frame["termination"], frame["truncation"] = self._compute_rl_fields(
                lerobot_frame, local_idx, ds_idx
            )
            if spec.mask_value_loss_on_truncation:
                frame["value_target_valid"] = np.asarray(not frame["truncation"], dtype=bool)
            mc_table = self._mc_returns[ds_idx]
            if mc_table is not None:
                frame["mc_return"] = np.float32(mc_table[local_idx])

        frame["prompt"] = self._resolve_prompt(lerobot_frame, ds_idx)

        if self._unified_action_mask is not None:
            frame["action_mask"] = self._sample_action_mask(ds_idx, local_idx)
        if self._emits_arm_present:
            frame["arm_present"] = np.asarray([arm not in self._absent_arms for arm in state_action_spaces.ARMS])

        frame.update(image_view_outputs)
        return frame

    def _resolve_prompt(self, lerobot_frame: dict[str, Any], ds_idx: int) -> str:
        """The per-frame language prompt. Defaults to LeRobot's `task_index`->task string;
        subclasses can override (e.g. a per-episode annotation table keyed by episode index).
        Fails fast if the frame carries no task string."""
        del ds_idx
        return lerobot_frame["task"]

    def _compute_rl_fields(
        self, lerobot_frame: dict[str, Any], local_idx: int, ds_idx: int
    ) -> tuple[np.float32, bool, bool]:
        """Chunked reward / termination / truncation from delta-windowed scalar columns.

        Default semantics (dense rewards): sum discounted rewards over the chunk,
        masked after the first termination/truncation; return `termination = any
        termination in chunk`, `truncation = any truncation in chunk`.
        Subclasses can override (e.g., RoboCOIN uses per-subtask reductions).
        """
        h = self._transition_rows(ds_idx)
        if self._uses_fabricated_sparse_reward[ds_idx]:
            rewards = np.zeros(h, dtype=np.float32)
            termination = np.zeros(h, dtype=bool)
            terminal_offset = self._terminal_frame_index(ds_idx, local_idx) - local_idx
            if 0 <= terminal_offset < h:
                rewards[terminal_offset] = 1.0
                termination[terminal_offset] = True
        else:
            rewards = np.asarray(
                lerobot_frame.get(self._reward_column(), np.zeros(h, dtype=np.float32)), dtype=np.float32
            )
            termination_column = next(
                (key for key in ("termination", "is_terminal", "terminal") if key in lerobot_frame), None
            )
            termination = np.asarray(
                lerobot_frame[termination_column] if termination_column is not None else np.zeros(h, dtype=bool),
                dtype=bool,
            )
        truncation_column = next(
            (key for key in ("truncation", "is_truncated", "truncated") if key in lerobot_frame), None
        )
        if truncation_column is not None:
            truncation = np.asarray(lerobot_frame[truncation_column], dtype=bool)
        elif "is_last" in lerobot_frame:
            truncation = np.asarray(lerobot_frame["is_last"], dtype=bool) & ~termination
        else:
            truncation = np.zeros(h, dtype=bool)
        transformed = rewards * self._reward_scale + self._reward_bias

        dones = np.logical_or(termination, truncation)
        cumsum_dones = np.concatenate([[0.0], np.cumsum(dones[:-1].astype(np.float32))])
        mask = (cumsum_dones == 0).astype(np.float32)
        discount_weights = np.power(self._discount, np.arange(h, dtype=np.float32))
        chunk_reward = float(np.sum(transformed * mask * discount_weights))
        chunk_termination = bool(np.any(termination))
        chunk_truncation = bool(np.any(truncation))
        if not self.transition_has_successor(ds_idx, local_idx):
            chunk_truncation = chunk_truncation or not chunk_termination
        return np.float32(chunk_reward), chunk_termination, chunk_truncation

    def _should_include_in_trajectory(self, ds_idx: int, local_idx: int) -> bool:
        """Per-frame trajectory-mode filter, called *before* `_assemble_frame`
        so subclasses can skip frames whose video decode is wasted (e.g. RoboCOIN
        pre-subtask frames whose `prompt` would be the literal `null` sentinel
        and have no embedding). Default: include everything.
        """
        del ds_idx, local_idx
        return True

    # ------------------------------------------------------------------
    # Trajectory-mode helpers (for validation callers)
    # ------------------------------------------------------------------

    def _episode_has_trajectory_start(self, ds_idx: int, ep_start: int, ep_end: int) -> bool:
        """Whether any frame of this episode survives the trajectory-start filters.

        Scans rather than testing the first frame alone because per-frame prompts can vary within an
        episode (AgiBot / RoboCOIN subtask tracks), so an episode whose opening frames are blocked
        may still contribute later ones. Eligible episodes exit on the first frame; the per-episode
        prompt data a full scan touches is cached, so the blocked case stays cheap.
        """
        return any(self._should_include_in_trajectory(ds_idx, local_idx) for local_idx in range(ep_start, ep_end))

    def _build_validation_schedule(self, max_trajectories: int | None = None) -> list[tuple[int, int, int]]:
        """Build the per-episode schedule shared by trajectory- and sample-based validation.

        Round-robins across all configured sub-datasets so validation samples
        cover diverse tasks rather than all coming from `_handles[0]`. Each
        sub-dataset contributes evenly-spaced episodes (one slot per round)
        until `max_trajectories` is reached. Val-only (held-out) repos come
        first in the interleave so a sweep of `max_trajectories >=
        num_val_only_repos` always covers the unseen repos before any
        seen-split episode is emitted.

        Returns: list of `(ds_idx, ep_start, ep_end)` tuples.
        """
        if not self._handles:
            return []

        per_dataset_picks: list[list[tuple[int, int]]] = []
        num_datasets = len(self._handles)
        per_dataset_quota = None if max_trajectories is None else max(1, math.ceil(max_trajectories / num_datasets))
        for ds_idx in range(num_datasets):
            boundaries = self._episode_boundaries[ds_idx]
            # Respect `spec.keep_episode_indices` (the val/train carve-out) so the
            # validation schedule walks only kept episodes. Without this filter
            # the schedule would emit episodes outside the carve, which is fine
            # when every mp4 is on disk but blows up on selective-sync setups
            # (workstation eval) that only stage val episodes' video files.
            spec = self._datasets[ds_idx]
            if spec.keep_episode_indices is not None:
                keep_eps = set(spec.keep_episode_indices)
                boundaries = np.array(
                    [b for ep_idx, b in enumerate(boundaries) if ep_idx in keep_eps],
                    dtype=boundaries.dtype,
                )
            # Remove episodes without an eligible start before striding; otherwise evenly spaced
            # picks can land on filtered episodes and silently yield fewer trajectories than requested.
            eligible = [
                (int(ep_start), int(ep_end))
                for ep_start, ep_end in boundaries
                if self._episode_has_trajectory_start(ds_idx, int(ep_start), int(ep_end))
            ]
            if not eligible:
                per_dataset_picks.append([])
                continue
            if per_dataset_quota is not None:
                stride = max(1, len(eligible) // per_dataset_quota)
                picks = eligible[::stride][:per_dataset_quota]
            else:
                picks = eligible
            per_dataset_picks.append(picks)

        val_only_dataset_idxs = [i for i in range(num_datasets) if self._is_val_only_repo(self._datasets[i].repo_id)]
        seen_dataset_idxs = [i for i in range(num_datasets) if not self._is_val_only_repo(self._datasets[i].repo_id)]
        ordered_dataset_idxs = val_only_dataset_idxs + seen_dataset_idxs

        schedule: list[tuple[int, int, int]] = []
        max_per = max((len(p) for p in per_dataset_picks), default=0)
        for slot in range(max_per):
            for ds_idx in ordered_dataset_idxs:
                picks = per_dataset_picks[ds_idx]
                if slot < len(picks):
                    ep_start, ep_end = picks[slot]
                    schedule.append((ds_idx, int(ep_start), int(ep_end)))
        if max_trajectories is not None:
            schedule = schedule[:max_trajectories]
        return schedule

    def iter_trajectories(
        self,
        max_trajectories: int | None = None,
        *,
        max_trajectory_frames: int | None = None,
        prediction_stride: int = 1,
        long_trajectory_threshold: int | None = None,
        long_trajectory_stride: int | None = None,
    ):
        """Yield per-trajectory dicts by concatenating per-frame outputs.

        Used by value-plot validation which needs every (kept) timestep's value
        prediction vs MC return. For video validation (which only samples a
        handful of starts per trajectory), use `iter_validation_samples`
        instead — it skips decoding image_views for unused frames.

        The optional cap/stride args decimate frames *before* decoding, so a long
        episode never materializes in full host RAM: the episode's included frames
        are first capped to `max_trajectory_frames`, then kept every
        `long_trajectory_stride`-th frame when the capped length exceeds
        `long_trajectory_threshold`, otherwise every `prediction_stride`-th frame.
        With the defaults (no cap, stride 1) every included frame is decoded.
        """
        for ds_idx, ep_start, ep_end in self._build_validation_schedule(max_trajectories):
            included_local_idxs = [
                local_idx
                for local_idx in range(ep_start, ep_end)
                if self._should_include_in_trajectory(ds_idx, local_idx)
            ]
            if not included_local_idxs:
                continue
            capped_len = (
                len(included_local_idxs)
                if max_trajectory_frames is None
                else min(len(included_local_idxs), max_trajectory_frames)
            )
            effective_stride = prediction_stride
            if (
                long_trajectory_threshold is not None
                and long_trajectory_stride is not None
                and capped_len > long_trajectory_threshold
            ):
                effective_stride = long_trajectory_stride
            kept_local_idxs = included_local_idxs[:capped_len][::effective_stride]

            frames = [self.assemble_frame_at(ds_idx, local_idx, trajectory_mode=True) for local_idx in kept_local_idxs]
            if not frames:
                continue

            stacked = _stack_frame_sequence(frames)

            repo_id = self._datasets[ds_idx].repo_id
            stacked["repo_id"] = np.array([repo_id] * len(frames), dtype=object)
            stacked["is_val_only"] = np.full(len(frames), self._is_val_only_repo(repo_id), dtype=bool)
            yield stacked

    def _iter_validation_positions(
        self,
        max_trajectories: int | None,
        max_starts_per_trajectory: int,
        *,
        grid_covered_only: bool = False,
    ) -> Iterator[_ValidationPosition]:
        """Yield the (trajectory, start) positions shared by the two validation iterators.

        For each episode in the schedule, one requested start selects the first eligible retained
        frame; larger requests select uniformly-spaced interior frames. `iter_validation_samples`
        decodes the frame at each position.

        `grid_covered_only=True` restricts the candidate frames to `global_index`, the frames
        training samples.
        """
        grid_by_ds: dict[int, set[int]] | None = None
        if grid_covered_only:
            grid_by_ds = {}
            for grid_ds_idx, grid_local_idx in self._global_index:
                grid_by_ds.setdefault(int(grid_ds_idx), set()).add(int(grid_local_idx))
        for traj_idx, (ds_idx, ep_start, ep_end) in enumerate(self._build_validation_schedule(max_trajectories)):
            included_local_idxs = [
                local_idx
                for local_idx in range(ep_start, ep_end)
                if self._should_include_in_trajectory(ds_idx, local_idx)
                and (grid_by_ds is None or local_idx in grid_by_ds.get(ds_idx, frozenset()))
            ]
            if not included_local_idxs:
                continue
            traj_len = len(included_local_idxs)
            n_starts = min(max_starts_per_trajectory, traj_len)
            if n_starts == 1:
                start_offsets = [0]
            else:
                step = max(1, traj_len // (n_starts + 1))
                start_offsets = [(i + 1) * step for i in range(n_starts)]
            start_offsets = [o for o in start_offsets if 0 <= o < traj_len]
            if not start_offsets:
                continue
            repo_id = self._datasets[ds_idx].repo_id
            # Recover the positional episode rank: `_build_validation_schedule`
            # may have filtered episodes via keep_episode_indices, so the schedule
            # tuple no longer carries it. Match ep_start against the unfiltered
            # boundaries; -1 when none starts there. Consumers join on this ID.
            boundaries = self._episode_boundaries[ds_idx]
            matching = np.where(boundaries[:, 0] == ep_start)[0]
            episode_idx = int(matching[0]) if matching.size else -1
            for sample_idx, offset in enumerate(start_offsets):
                local_idx = included_local_idxs[offset]
                yield _ValidationPosition(
                    traj_idx=traj_idx,
                    ds_idx=ds_idx,
                    repo_id=repo_id,
                    episode_idx=episode_idx,
                    sample_idx=sample_idx,
                    local_idx=local_idx,
                    frame_in_episode=local_idx - ep_start,
                    is_last_sample=sample_idx == len(start_offsets) - 1,
                )

    def iter_validation_samples(
        self,
        max_trajectories: int | None = None,
        max_starts_per_trajectory: int = 3,
        *,
        grid_covered_only: bool = False,
    ):
        """Yield per-(trajectory, start) validation samples for video validation.

        `grid_covered_only=True` restricts starts to `global_index`, the frames training samples.

        Start selection follows `_iter_validation_positions`; only the selected frames are
        assembled. The per-trajectory memory peak drops from `O(traj_len * image_view_size)` (every
        frame's prediction_video composite) to `O(max_starts * image_view_size)` (just the consumed
        slices).

        Each yield is shaped as a 1-frame trajectory (T_traj=1 leading dim)
        so downstream transforms designed for `iter_trajectories` apply
        unchanged. Two additional metadata fields are attached:

          - `_validation_traj_idx`: int array of shape `[1]` — index of the
            trajectory in the schedule (samples from the same trajectory
            share this value).
          - `_validation_is_last_sample`: bool array of shape `[1]` — True
            for the final sample emitted from a given trajectory; lets the
            consumer (`generate_joint_video_validation_logs`) group samples
            back into a single per-trajectory wandb video.
        """
        for pos in self._iter_validation_positions(
            max_trajectories, max_starts_per_trajectory, grid_covered_only=grid_covered_only
        ):
            frame = self.assemble_frame_at(pos.ds_idx, pos.local_idx, trajectory_mode=True)
            stacked = _stack_frame_sequence([frame])
            stacked["repo_id"] = np.array([pos.repo_id], dtype=object)
            stacked["is_val_only"] = np.array([self._is_val_only_repo(pos.repo_id)], dtype=bool)
            stacked["_validation_traj_idx"] = np.array([pos.traj_idx], dtype=np.int64)
            stacked["_validation_episode_idx"] = np.array([pos.episode_idx], dtype=np.int64)
            stacked["_validation_sample_idx"] = np.array([pos.sample_idx], dtype=np.int64)
            stacked["_validation_start_frame"] = np.array([pos.frame_in_episode], dtype=np.int64)
            stacked["_validation_is_last_sample"] = np.array([pos.is_last_sample], dtype=bool)
            yield stacked

    def _is_val_only_repo(self, repo_id: str) -> bool:
        """Return True if this repo is held entirely out of training (validation only).

        Default: False. Subclasses that maintain a `val-only` repo list (e.g.
        RoboCOIN's `VAL_ONLY_REPOS`) override this to drive the `is_val_only`
        per-trajectory tag downstream consumers use to distinguish
        seen-dataset/unseen-episode samples from completely unseen datasets.
        """
        del repo_id
        return False
