"""ABC-130k (LeRobot v2.1) dataset discovery and subtask-annotated loading for cotraining.

ABC-130k is the same bimanual YAM embodiment as MolmoAct2-BimanualYAM — flat 14D joint state/action
and 544x448 FastWAM composites — so it reuses the molmo_yam loader (``lerobot_dataset_class=
"molmo_yam"`` → ``MolmoYamLeRobotDataset``) and the YAM unified-space mappings. Discovery is
ABC-specific: ABC is a v2.1 per-episode tree (``videos/chunk-NNN/composite_<H>x<W>/episode_*.mp4``),
not molmo's v3 packed files, but the base loader's composite read path handles both.

The converter labels every episode 30 fps, but each parquet ``timestamp`` column keeps the real top-camera clock:
some RealSense stations recorded at 60 Hz, and some sessions have long gaps or changed rate. The loader reads an
episode on the 30 fps frame grid unless its spec sets ``row_rate_hz``, so such a mistimed episode would train on
slowed-down or gap-collapsed video. Discovery therefore requires a per-episode timing sidecar written by
``scripts/compute_abc_episode_timing.py`` and raises while a 30 fps spec keeps a mistimed episode. It can drop the
mistimed episodes, keep the 60 Hz ones in a second spec read at 60 Hz, and drop those whose frames were logged in
bursts.

About a third of ABC episodes carry dense human subtask annotations (``action_config`` in
``meta/episodes.jsonl``). ``AbcLeRobotDataset`` uses them as per-frame prompts. In BC mode, frames under
meta labels (``ABC_META_SUBTASK_LABELS``), frames no segment covers, and unannotated episodes keep the
episode's task prompt. In RL mode (``build_subtask_target_table``) a mistake instead takes the prompt of the
subtask it attempts, and the segments also define value and action targets.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import json
import logging
import os
from typing import Any, ClassVar, Literal

from etils import epath
import numpy as np

import optimist_core.array_typing as at
import optimist_core.yam_kinematics as yam_kinematics
from optimist_data.agibot_world_lerobot_dataset import segment_chunk_rl_fields
import optimist_data.lerobot_dataset_gcs_utils as lerobot_dataset_gcs_utils
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.molmo_yam_lerobot_dataset as molmo_yam_lerobot_dataset
from optimist_data.molmo_yam_lerobot_dataset import MolmoYamLeRobotDataset

ABC_REPO_ID = "abc_130k"

# Some ABC recording sessions log frames in bursts: several frames land within a fraction of a frame
# period of each other, then a 100-330 ms stall follows, while the episode's total duration still
# matches the nominal rate. The joint state repeats on every back-to-back frame, so achieved actions
# become a staircase of zero steps and oversized jumps, and in some sessions the video repeats frames
# too. Consecutive frames closer than this fraction of the nominal frame period count as back-to-back.
BACK_TO_BACK_FRAME_PERIOD_FRACTION = 0.25
# Episodes with a larger share of back-to-back intervals count as bursty. Across ABC, steady episodes'
# share decays from zero through a timing-jitter tail that ends near 0.1, while bursty sessions cluster
# around 0.2-0.3 and 0.5-0.6.
MAX_BACK_TO_BACK_INTERVAL_FRACTION = 0.1
# Episodes whose real duration differs from the duration of their frames at the nominal rate
# (`EpisodeTiming.real_duration_mismatch_fraction`) by this fraction or more are mistimed: 60 Hz episodes play at
# half speed when read at 30 fps, and episodes with long gaps or rate changes have no single frame period. Across
# ABC, episodes with steady 30 Hz timing differ by a median 0.7%.
MAX_REAL_DURATION_MISMATCH_FRACTION = 0.03


@dataclasses.dataclass(frozen=True)
class EpisodeTiming:
    """Frame-timing statistics of one episode's parquet ``timestamp`` column (real log times, seconds).

    ``episode_index`` is the raw ``episode_index`` field, not the positional rank. ``back_to_back_interval_fraction``
    is the share of consecutive-frame intervals shorter than ``BACK_TO_BACK_FRAME_PERIOD_FRACTION`` of the nominal
    frame period; ``real_duration_seconds`` is the last timestamp minus the first.
    """

    episode_index: int
    num_frames: int
    median_frame_interval_seconds: float
    back_to_back_interval_fraction: float
    real_duration_seconds: float

    def real_duration_mismatch_fraction(self, fps: float) -> float:
        """Absolute difference between the duration the frames span at ``fps``, ``(num_frames - 1) / fps``, and
        ``real_duration_seconds``, as a fraction of ``real_duration_seconds``; infinite when the real duration is
        not positive."""
        if self.real_duration_seconds <= 0.0:
            return float("inf")
        return abs((self.num_frames - 1) / fps - self.real_duration_seconds) / self.real_duration_seconds

    def duration_matches_rate(self, rate_hz: float) -> bool:
        """Whether the episode's frames span its real duration at ``rate_hz``, within
        ``MAX_REAL_DURATION_MISMATCH_FRACTION``. At the dataset's fps, an episode that does not is mistimed."""
        return self.real_duration_mismatch_fraction(rate_hz) < MAX_REAL_DURATION_MISMATCH_FRACTION

    @property
    def is_bursty(self) -> bool:
        """Whether the episode's frames were logged in bursts (see ``MAX_BACK_TO_BACK_INTERVAL_FRACTION``)."""
        return self.back_to_back_interval_fraction > MAX_BACK_TO_BACK_INTERVAL_FRACTION


def measure_episode_timing(
    episode_index: int, timestamps: at.Float[np.ndarray, " frames"], fps: float
) -> EpisodeTiming:
    """Timing statistics for one episode; ``fps`` is the dataset's nominal rate, which training assumes."""
    if timestamps.ndim != 1 or timestamps.size < 2:
        raise ValueError(
            f"Episode {episode_index}: need a 1-D timestamp array with >= 2 frames, got {timestamps.shape}."
        )
    intervals = np.diff(timestamps.astype(np.float64))
    return EpisodeTiming(
        episode_index=episode_index,
        num_frames=int(timestamps.size),
        median_frame_interval_seconds=float(np.median(intervals)),
        back_to_back_interval_fraction=float(np.mean(intervals < BACK_TO_BACK_FRAME_PERIOD_FRACTION / fps)),
        real_duration_seconds=float(timestamps[-1] - timestamps[0]),
    )


def _read_episode_timings(root: str, episode_timing_path: str) -> tuple[EpisodeTiming, ...]:
    """Every episode's timing from an episode-timing sidecar, in positional (sorted ``episode_index``) order.

    The sidecar holds one ``EpisodeTiming`` JSON line per episode, keyed by the raw ``episode_index``
    field. It must cover exactly the episodes in ``<root>/meta/episodes.jsonl`` with matching lengths, so
    a sidecar from a conversion with different episodes or lengths fails here.
    """
    timing_file = epath.Path(os.path.expanduser(episode_timing_path))
    if not timing_file.is_file():
        raise FileNotFoundError(f"ABC-130k episode timing sidecar not found at {timing_file}.")
    timings: dict[int, EpisodeTiming] = {}
    for line in timing_file.read_text().splitlines():
        if line.strip():
            timing = EpisodeTiming(**json.loads(line))
            timings[timing.episode_index] = timing

    episodes_path = epath.Path(os.path.expanduser(root)) / "meta" / "episodes.jsonl"
    length_by_field: dict[int, int] = {}
    for line in episodes_path.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            length_by_field[int(entry["episode_index"])] = int(entry["length"])
    if set(timings) != set(length_by_field):
        raise ValueError(
            f"Episode timing sidecar {timing_file} does not match {episodes_path}: "
            f"{len(set(length_by_field) - set(timings))} dataset episodes missing, "
            f"{len(set(timings) - set(length_by_field))} unknown episodes."
        )
    mismatched = [field for field, length in length_by_field.items() if timings[field].num_frames != length]
    if mismatched:
        raise ValueError(
            f"Episode timing sidecar {timing_file} disagrees with {episodes_path} on the length of "
            f"{len(mismatched)} episodes (first: episode_index {min(mismatched)})."
        )
    return tuple(timings[field] for field in sorted(length_by_field))


def _read_fps(root: str) -> float:
    return float(json.loads((epath.Path(os.path.expanduser(root)) / "meta" / "info.json").read_text())["fps"])


def _kept_ranks(keep_episode_indices: Sequence[int] | None, timings: Sequence[EpisodeTiming]) -> Sequence[int]:
    """The positional ranks ``keep_episode_indices`` keeps, where None keeps every episode of ``timings``."""
    if keep_episode_indices is None:
        return range(len(timings))
    if keep_episode_indices and not 0 <= min(keep_episode_indices) <= max(keep_episode_indices) < len(timings):
        raise ValueError(
            f"Positional episode ranks {min(keep_episode_indices)}..{max(keep_episode_indices)} fall outside the "
            f"{len(timings)} episodes of the timing sidecar."
        )
    return keep_episode_indices


def _describe_ranks(ranks: Sequence[int]) -> str:
    return f"positional ranks {list(ranks[:5])}{', ...' if len(ranks) > 5 else ''}"


def _excluded_ranks(timings: Sequence[EpisodeTiming], episode_exclusions_path: str) -> tuple[int, ...]:
    """Positional ranks of the episodes an episode-exclusion file, ``{"episodes": {"<episode_index>": "<reason>"}}``,
    names, among the episodes of ``timings`` (one per dataset episode, in positional order).

    The file names raw ``episode_index`` fields, each of which must be one of the dataset's episodes; the reasons are
    not read.
    """
    exclusions_file = epath.Path(os.path.expanduser(episode_exclusions_path))
    if not exclusions_file.is_file():
        raise FileNotFoundError(f"ABC-130k episode exclusions not found at {exclusions_file}.")
    excluded_fields = {int(field) for field in json.loads(exclusions_file.read_text())["episodes"]}
    field_indices = [timing.episode_index for timing in timings]
    if unknown := sorted(excluded_fields - set(field_indices)):
        raise ValueError(
            f"Episode exclusions {exclusions_file} name {len(unknown)} episodes absent from the dataset: {unknown[:5]}."
        )
    return tuple(rank for rank, field in enumerate(field_indices) if field in excluded_fields)


def _raise_if_mistimed_episodes_kept(
    timings: Sequence[EpisodeTiming],
    keep_episode_indices: Sequence[int] | None,
    *,
    fps: float,
    root: str,
    episode_timing_path: str,
) -> None:
    """Raise if any of the positional ranks ``keep_episode_indices`` (None: every episode) is mistimed at ``fps``."""
    kept_mistimed = sorted(
        rank for rank in set(_kept_ranks(keep_episode_indices, timings)) if not timings[rank].duration_matches_rate(fps)
    )
    if kept_mistimed:
        raise ValueError(
            f"{len(kept_mistimed)} of the ABC-130k episodes kept from {root} are mistimed "
            f"({_describe_ranks(kept_mistimed)}): their real duration in the timing sidecar {episode_timing_path} "
            f"differs from their frame count at {fps:g} fps by {MAX_REAL_DURATION_MISMATCH_FRACTION:.0%} or more "
            f"(60 Hz recordings, long gaps, rate changes). The loader reads them on a {fps:g} fps frame grid, so they "
            "would train on slowed-down or gap-collapsed video, actions and value targets. Set "
            "exclude_mistimed_episodes=True."
        )


def check_explicit_spec(
    spec: lerobot_rl_dataset.LeRobotDatasetSpec, episode_timing_path: str, episode_exclusions_path: str | None
) -> None:
    """Raise if an explicitly given ABC-130k spec keeps an episode whose timing does not suit its row rate, or one
    the exclusion file names. The split, ``ee_pose_only``, bursty-timing and allowlist filters of
    ``discover_abc_specs`` are not checked.

    A spec read at the dataset's fps (``row_rate_hz`` None) must keep no mistimed episode. A spec with its own
    ``row_rate_hz`` must read per-camera videos at twice the fps, and keep only episodes whose real duration matches
    that rate. No spec may keep an episode the exclusion file at ``episode_exclusions_path`` names (see
    ``_excluded_ranks``).
    """
    if spec.root is None:
        raise ValueError(f"ABC-130k spec {spec.name!r} has no root to check its episode timing against.")
    timings = _read_episode_timings(spec.root, episode_timing_path)
    fps = _read_fps(spec.root)
    kept_ranks = _kept_ranks(spec.keep_episode_indices, timings)
    if spec.row_rate_hz is None:
        _raise_if_mistimed_episodes_kept(
            timings, kept_ranks, fps=fps, root=spec.root, episode_timing_path=episode_timing_path
        )
    else:
        if spec.row_rate_hz != 2 * fps:
            raise ValueError(f"ABC-130k episodes are read at {fps:g} fps or twice it, not {spec.row_rate_hz:g} Hz.")
        if spec.has_composites():
            raise ValueError(f"ABC-130k spec {spec.name!r} read at {spec.row_rate_hz:g} Hz needs per-camera videos.")
        if off_rate := sorted(
            rank for rank in set(kept_ranks) if not timings[rank].duration_matches_rate(spec.row_rate_hz)
        ):
            raise ValueError(
                f"{len(off_rate)} ABC-130k episodes read at {spec.row_rate_hz:g} Hz were not recorded steadily at "
                f"that rate ({_describe_ranks(off_rate)})."
            )
    excluded_ranks = () if episode_exclusions_path is None else _excluded_ranks(timings, episode_exclusions_path)
    if kept_excluded := sorted(set(excluded_ranks).intersection(kept_ranks)):
        raise ValueError(
            f"{len(kept_excluded)} kept ABC-130k episodes ({_describe_ranks(kept_excluded)}) are excluded by "
            f"{episode_exclusions_path}. Re-resolve the datasets so discovery drops them."
        )


def read_ee_pose_episode_indices(root: str) -> tuple[int, ...]:
    """Positional episode ranks whose ``observation.ee_pose`` is populated, from ``meta/episodes_stats.jsonl``.

    Returns 0-based POSITIONAL ranks (sorted-``episode_index`` order), matching the dataset's
    ``enumerate(episode_boundaries)`` and ``split_episode_indices`` — not the raw ``episode_index`` field,
    which is gappy for ABC so the two numberings differ. ``keep_episode_indices`` is compared positionally,
    so returning field indices would filter the wrong episodes.

    About half of ABC's episodes log the grasp-site pose; the rest leave it all zero. The logged pose is what
    calibrates an episode's arm-base spacing (``yam_kinematics.infer_abc_eef_calibration``), so a non-zero
    ee_pose stat selects, with no video or parquet reads, the episodes whose absolute right-gripper position
    is known. It is neither a camera-type nor a timing split: the unlogged half holds every ZED-X and every
    60 Hz episode, but also about 40,000 RealSense and tens of thousands of steady 30 Hz episodes.
    """
    stats_path = epath.Path(os.path.expanduser(root)) / "meta" / "episodes_stats.jsonl"
    if not stats_path.is_file():
        raise FileNotFoundError(f"cannot restrict to ee_pose episodes: no {stats_path}")
    field_has_ee_pose: dict[int, bool] = {}
    for line in stats_path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        ee_pose = entry["stats"]["observation.ee_pose"]
        populated = any(value != 0.0 for value in ee_pose["max"]) or any(value != 0.0 for value in ee_pose["min"])
        field_has_ee_pose[int(entry["episode_index"])] = populated
    return tuple(rank for rank, field in enumerate(sorted(field_has_ee_pose)) if field_has_ee_pose[field])


def read_subtask_annotated_episode_indices(root: str) -> tuple[int, ...]:
    """Positional episode ranks with at least one non-empty subtask segment, from ``meta/episodes.jsonl``.

    An episode counts as annotated when ``_clipped_episode_segments`` finds a segment of its ``action_config`` inside
    its ``length``, so a meta label alone (a mistake, adjust or reset) is enough, and a segment that the episode's
    length clips away is not. These are exactly the episodes that `build_subtask_target_table` gives a role other
    than ``SubtaskFrameRole.EPISODE``. Returned ranks are positional (sorted ``episode_index`` order), the space of
    ``keep_episode_indices``, so an ``episode_index`` listed twice, which would make the ranks ambiguous, is an error.
    """
    episodes_path = epath.Path(os.path.expanduser(root)) / "meta" / "episodes.jsonl"
    if not episodes_path.is_file():
        raise FileNotFoundError(f"cannot restrict to subtask-annotated episodes: no {episodes_path}")
    entry_by_field: dict[int, Mapping[str, Any]] = {}
    for line in episodes_path.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            field = int(entry["episode_index"])
            if field in entry_by_field:
                raise ValueError(f"{episodes_path} lists episode_index {field} more than once.")
            entry_by_field[field] = entry
    entries_in_rank_order = [entry_by_field[field] for field in sorted(entry_by_field)]
    return tuple(
        rank
        for rank, entry in enumerate(entries_in_rank_order)
        if _clipped_episode_segments(0, int(entry["length"]), entry.get("action_config"), rank)
    )


def read_known_gripper_type_episode_indices(root: str, gripper_types_path: str) -> tuple[int, ...]:
    """Positional episode ranks whose YAM gripper type is known, from a per-episode gripper-type label file.

    The labels are keyed by the raw ``episode_index`` field and must cover exactly the dataset's episodes.
    Returned ranks are positional (sorted field order), the space of ``keep_episode_indices``.
    """
    gripper_types = molmo_yam_lerobot_dataset.read_yam_gripper_types(gripper_types_path)
    field_indices = lerobot_rl_dataset.read_sorted_episode_indices(root)
    if set(gripper_types) != set(field_indices):
        raise ValueError(
            f"Gripper-type labels {gripper_types_path} do not match the episodes of {root}: "
            f"{len(set(field_indices) - set(gripper_types))} dataset episodes missing, "
            f"{len(set(gripper_types) - set(field_indices))} labelled episodes absent from the dataset."
        )
    return tuple(
        rank
        for rank, field in enumerate(field_indices)
        if gripper_types[field] in yam_kinematics.YAM_GRASP_POINT_IN_FLANGE
    )


def read_rig_calibrated_episode_indices(
    root: str, rig_table_path: str, rig_table_statuses: Sequence[str]
) -> tuple[int, ...]:
    """Positional episode ranks that a rig table admits (see ``read_episode_calibration_table``).

    The table is keyed by the raw ``episode_index`` field, which is gappy for ABC and so differs from the positional
    rank (see ``read_ee_pose_episode_indices``); the raw ids come from ``read_sorted_episode_indices``. Every episode
    of the dataset must have a row, whatever its status. Rows of episodes the dataset lacks are ignored, so a table of
    the full dataset serves a subset of it. The episodes the table does not admit are counted by reason and logged.
    Returns ranks only, so discovery excludes those episodes through ``keep_episode_indices`` and every rank keeps
    its frames.
    """
    table = molmo_yam_lerobot_dataset.read_episode_calibration_table(rig_table_path, rig_table_statuses)
    field_indices = np.asarray(lerobot_rl_dataset.read_sorted_episode_indices(root), dtype=np.int64)
    is_admitted = np.isin(field_indices, table.episode_indices)
    not_admitted_field_indices = field_indices[~is_admitted].tolist()
    rowless_field_indices = [field for field in not_admitted_field_indices if field not in table.not_admitted_reasons]
    if rowless_field_indices:
        raise ValueError(
            f"Rig table {rig_table_path} has no row for {len(rowless_field_indices)} of the {len(field_indices)} "
            f"episodes of {root} (first: episode_index {rowless_field_indices[0]})."
        )
    num_table_rows = len(table.episode_indices) + len(table.not_admitted_reasons)
    logging.info(
        "Rig table %s admits %d of the %d episodes of %s; left out by reason: %s; %d table rows are for episodes "
        "the dataset lacks.",
        rig_table_path,
        int(is_admitted.sum()),
        len(field_indices),
        root,
        dict(collections.Counter(table.not_admitted_reasons[field] for field in not_admitted_field_indices)),
        num_table_rows - len(field_indices),
    )
    return tuple(np.flatnonzero(is_admitted).tolist())


# Each loader camera's recording topics, as `scripts/convert_abc_to_lerobot_tpu_stream.py` picks them: a station
# records its top camera on one of the two top topics.
ABC_CAMERA_TOPICS: Mapping[str, tuple[str, ...]] = {
    "top": ("/top-camera", "/top-left-camera"),
    "left": ("/left-wrist-camera",),
    "right": ("/right-wrist-camera",),
}


def read_camera_display_shapes(root: str) -> lerobot_dataset_gcs_utils.EpisodeDisplayShapes:
    """Each episode's recorded camera (height, width), from ``<root>/meta/camera_intrinsics.jsonl``.

    The converter stored every camera at 640x400, whatever its station recorded (640x480, 848x480, 1280x720 or
    1920x1200), so ABC's videos do not carry their cameras' aspect ratios. Every station records its three
    cameras at one size, so a camera missing from an episode's calibration (the left wrist of a few thousand
    640x480 episodes) takes the size its other cameras share. Rows are indexed by the raw ``episode_index``
    field, not the positional rank; episodes absent from the file or without any calibrated camera keep a zero
    shape, which ``EpisodeDisplayShapes.shape`` rejects.
    """
    intrinsics_path = epath.Path(os.path.expanduser(root)) / "meta" / "camera_intrinsics.jsonl"
    station_shape_by_episode: dict[int, tuple[int, int] | None] = {}
    with intrinsics_path.open() as intrinsics_file:
        for line in intrinsics_file:
            if not line.strip():
                continue
            entry = json.loads(line)
            calibration = entry["camera_intrinsics"]
            camera_shapes: dict[str, tuple[int, int]] = {}
            for camera, topics in ABC_CAMERA_TOPICS.items():
                topic = next((topic for topic in topics if topic in calibration), None)
                if topic is not None:
                    camera_shapes[camera] = (int(calibration[topic]["height"]), int(calibration[topic]["width"]))
            distinct_shapes = set(camera_shapes.values())
            if len(distinct_shapes) > 1:
                raise ValueError(
                    f"ABC episode {entry['episode_index']} records its cameras at different sizes {camera_shapes}."
                )
            station_shape_by_episode[int(entry["episode_index"])] = distinct_shapes.pop() if distinct_shapes else None
    shapes: at.Int[np.ndarray, "episode_slots 2"] = np.zeros((max(station_shape_by_episode) + 1, 2), dtype=np.int32)
    for episode_index, station_shape in station_shape_by_episode.items():
        if station_shape is not None:
            shapes[episode_index] = station_shape
    return lerobot_dataset_gcs_utils.EpisodeDisplayShapes(
        {f"observation.images.{camera}": shapes for camera in ABC_CAMERA_TOPICS}
    )


def discover_abc_specs(
    root: str,
    *,
    episode_timing_path: str | None,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
    composite_videos: bool = True,
    ee_pose_only: bool = False,
    subtask_annotated_episodes_only: bool = False,
    exclude_bursty_timing: bool = False,
    exclude_mistimed_episodes: bool = False,
    read_double_rate_episodes: bool = False,
    episode_allowlist_path: str | None = None,
    episode_exclusions_path: str | None = None,
    gripper_types_path: str | None = None,
    rig_table_path: str | None = None,
    rig_table_statuses: Sequence[str] = (),
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """The ``LeRobotDatasetSpec`` of the ABC-130k v2.1 dataset at ``root``, plus one for its double-rate episodes.

    The timing sidecar at ``episode_timing_path`` is read when given: discovery then raises if the episodes left after
    every filter still hold a mistimed one, since the loader would read it at the nominal fps.
    ``episode_timing_path=None`` reads every episode on that grid without checking and so cannot exclude any
    (`AbcLeRobotDataConfig.reads_without_episode_timing`).

    ``split`` carves the shared deterministic 5% holdout (``"train"``/``"val"``) or keeps every episode
    (``"all"``, for norm stats / latent precompute). ``composite_videos=True`` points the spec at the
    composites under ``<root>/videos``; the original ABC tree ships no per-camera mp4s, so only a per-camera
    re-encoded copy can turn it off. ``ee_pose_only`` further restricts to the ee_pose-logged episodes (see
    ``read_ee_pose_episode_indices``), intersected with ``split``. ``subtask_annotated_episodes_only`` likewise
    intersects with the episodes that carry subtask annotations (see ``read_subtask_annotated_episode_indices``),
    leaving none that keeps the episode's task prompt with no subtask boundary. ``exclude_bursty_timing`` and
    ``exclude_mistimed_episodes`` drop the episodes the timing sidecar marks as bursty or mistimed (see
    ``EpisodeTiming.is_bursty`` and ``EpisodeTiming.duration_matches_rate``). ``rig_table_path`` keeps only the
    episodes that the table admits by ``rig_table_statuses`` (see ``read_rig_calibrated_episode_indices``),
    intersected with the other filters. ``episode_allowlist_path`` points to a JSON list of positional episode ranks
    and intersects once more, allowing discovery against a partially materialized episode tree.
    ``episode_exclusions_path`` drops the episodes an exclusion file names (see ``_excluded_ranks``); it needs the
    timing sidecar for the episode count.

    ``read_double_rate_episodes`` keeps the mistimed episodes, among those the other filters keep, whose real
    duration matches their frames at twice the dataset's fps (the 60 Hz stations, whose rows are one per camera
    frame) in a second spec read at that rate (``LeRobotDatasetSpec.row_rate_hz``), so their clips play at their
    recorded speed. It needs ``exclude_mistimed_episodes`` and per-camera videos (``composite_videos=False``). The two
    specs' weights are in proportion to their episode counts. Every filter acts on both rate groups: a group left
    empty gets no spec, and discovery raises only when neither group has an episode left.

    ``gripper_types_path`` is validated to cover every episode (see ``read_known_gripper_type_episode_indices``).
    ``repo_id`` stays ``abc_130k`` (distinct asset_id / norm stats from molmo_yam) even though the loader class is
    shared.
    """
    if read_double_rate_episodes and not exclude_mistimed_episodes:
        raise ValueError("read_double_rate_episodes needs exclude_mistimed_episodes.")
    if read_double_rate_episodes and composite_videos:
        raise ValueError("Episodes read at twice the fps need per-camera videos; set composite_videos=False.")
    expanded = os.path.expanduser(root)
    if not (epath.Path(expanded) / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"ABC-130k LeRobot dataset not found at {expanded} (no meta/info.json)")
    timings = None if episode_timing_path is None else _read_episode_timings(expanded, episode_timing_path)
    fps = _read_fps(expanded)

    if split == "all":
        keep_indices: tuple[int, ...] | None = None
    else:
        num_episodes = lerobot_rl_dataset.read_num_episodes(expanded)
        if num_episodes is None:
            raise ValueError(f"meta/info.json at {expanded} has no total_episodes; cannot carve split {split!r}.")
        keep_indices = tuple(lerobot_rl_dataset.split_episode_indices(num_episodes, split))

    if ee_pose_only:
        ee_present = set(read_ee_pose_episode_indices(expanded))
        if keep_indices is None:
            keep_indices = tuple(sorted(ee_present))
        else:
            keep_indices = tuple(sorted(set(keep_indices) & ee_present))

    if subtask_annotated_episodes_only:
        annotated = set(read_subtask_annotated_episode_indices(expanded))
        if keep_indices is None:
            keep_indices = tuple(sorted(annotated))
        else:
            keep_indices = tuple(sorted(set(keep_indices) & annotated))
        if not keep_indices:
            raise ValueError(
                f"No ABC-130k episodes in split {split!r} carry subtask annotations"
                + (" after the ee_pose filter." if ee_pose_only else ".")
            )

    if (exclude_bursty_timing or exclude_mistimed_episodes) and timings is None:
        raise ValueError("Excluding bursty or mistimed episodes requires episode_timing_path.")
    if exclude_bursty_timing:
        assert timings is not None
        keep_indices = tuple(rank for rank in _kept_ranks(keep_indices, timings) if not timings[rank].is_bursty)
        if not keep_indices:
            raise ValueError(f"No ABC-130k episodes in split {split!r} remain after dropping the bursty ones.")

    if rig_table_path is None:
        if rig_table_statuses:
            raise ValueError("rig_table_statuses requires rig_table_path.")
    else:
        rig_calibrated = set(read_rig_calibrated_episode_indices(expanded, rig_table_path, rig_table_statuses))
        if keep_indices is None:
            keep_indices = tuple(sorted(rig_calibrated))
        else:
            keep_indices = tuple(sorted(set(keep_indices) & rig_calibrated))
        if not keep_indices:
            raise ValueError(
                f"The rig table {rig_table_path} admits none of the ABC-130k episodes in split {split!r} that the "
                "other enabled filters keep."
            )

    if gripper_types_path is not None:
        # Only validated: rolling-fragment plans number ABC frames over every discovered episode, so dropping
        # the episodes of unknown gripper type would shift every later episode's frames.
        read_known_gripper_type_episode_indices(expanded, gripper_types_path)

    if episode_allowlist_path is not None:
        allowlist_file = epath.Path(os.path.expanduser(episode_allowlist_path))
        if not allowlist_file.is_file():
            raise FileNotFoundError(f"ABC-130k episode allowlist not found at {allowlist_file}.")
        allowed = {int(index) for index in json.loads(allowlist_file.read_text())}
        if not allowed:
            raise ValueError(f"ABC-130k episode allowlist at {allowlist_file} is empty.")
        keep_indices = tuple(sorted(allowed if keep_indices is None else set(keep_indices) & allowed))
        if not keep_indices:
            raise ValueError(
                f"ABC-130k episode allowlist at {allowlist_file} has no episodes in split {split!r} after the "
                "enabled ee_pose and bursty-timing filters."
            )

    if episode_exclusions_path is not None:
        if timings is None:
            raise ValueError("Excluding episodes by episode_exclusions_path requires episode_timing_path.")
        excluded = set(_excluded_ranks(timings, episode_exclusions_path))
        keep_indices = tuple(rank for rank in _kept_ranks(keep_indices, timings) if rank not in excluded)
        if not keep_indices:
            raise ValueError(
                f"No ABC-130k episodes in split {split!r} remain after the exclusions in {episode_exclusions_path}."
            )

    double_rate_keep_indices: tuple[int, ...] = ()
    if exclude_mistimed_episodes:
        assert timings is not None
        candidate_ranks = _kept_ranks(keep_indices, timings)
        if read_double_rate_episodes:
            double_rate_keep_indices = tuple(
                rank for rank in candidate_ranks if timings[rank].duration_matches_rate(2 * fps)
            )
        keep_indices = tuple(rank for rank in candidate_ranks if timings[rank].duration_matches_rate(fps))
        if not keep_indices and not double_rate_keep_indices:
            raise ValueError(f"No ABC-130k episodes in split {split!r} remain after dropping the mistimed ones.")
    if timings is not None:
        assert episode_timing_path is not None
        _raise_if_mistimed_episodes_kept(
            timings, keep_indices, fps=fps, root=expanded, episode_timing_path=episode_timing_path
        )

    specs = []
    if keep_indices is None or len(keep_indices) > 0:
        specs.append(
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name=ABC_REPO_ID,
                repo_id=ABC_REPO_ID,
                weight=weight,
                root=expanded,
                keep_episode_indices=keep_indices,
                composite_videos_dir=os.path.join(expanded, "videos") if composite_videos else None,
            )
        )
    if double_rate_keep_indices:
        assert timings is not None
        num_nominal_rate_episodes = len(timings) if keep_indices is None else len(keep_indices)
        # Alone, the double-rate spec takes the whole weight, which the normalization would give it anyway.
        double_rate_weight = weight
        if num_nominal_rate_episodes:
            double_rate_weight = weight * len(double_rate_keep_indices) / num_nominal_rate_episodes
        # The same repository, so step tables and episode indices key these episodes as they key the others.
        specs.append(
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name=f"{ABC_REPO_ID}_double_rate",
                repo_id=ABC_REPO_ID,
                weight=double_rate_weight,
                root=expanded,
                keep_episode_indices=double_rate_keep_indices,
                row_rate_hz=2 * fps,
            )
        )
    if not specs:
        raise ValueError(f"No ABC-130k episodes in split {split!r} remain after the enabled filters.")
    return lerobot_rl_dataset.normalize_spec_weights(specs)


# =============================================================================
# Subtask prompts
# =============================================================================

# ABC annotators mark corrections and resets with these labels instead of instructions.
ABC_META_SUBTASK_LABELS = frozenset({"mistake", "adjust", "reset both arms", "reset both grippers"})
# Treated as a failed attempt at the subtask annotated after it.
ABC_MISTAKE_SUBTASK_LABEL = "mistake"
# Prompt id of frames that keep the episode's task prompt.
EPISODE_PROMPT_ID = -1


class SubtaskFrameRole(enum.IntEnum):
    """How value and action training use a frame under ABC subtask targets (`build_subtask_target_table`)."""

    # Frame of an unannotated episode: the episode's task prompt, trained for actions only.
    EPISODE = 0
    # Frame of an annotated subtask, trained for value and actions.
    SUBTASK = 1
    # Mistake whose next non-mistake segment is a subtask: that subtask's prompt, trained for value only.
    MISTAKE = 2
    # Adjust or reset label, unresolved mistake, or uncovered frame of an annotated episode: never a start
    # frame, and its action steps are padded.
    SKIPPED = 3


# Roles whose frames carry subtask value targets.
VALUE_TRAINED_SUBTASK_ROLES = (SubtaskFrameRole.SUBTASK, SubtaskFrameRole.MISTAKE)
# Roles whose action steps are marked padded in `action_is_pad`.
ACTION_EXCLUDED_SUBTASK_ROLES = (SubtaskFrameRole.MISTAKE, SubtaskFrameRole.SKIPPED)


@dataclasses.dataclass(frozen=True)
class SubtaskPromptTable:
    """Piecewise-constant subtask prompts over one dataset's frame axis.

    Piece `i` covers frames `[piece_starts[i], piece_starts[i + 1])` (the last runs to the end of the
    dataset) and carries a `prompts` index, or `EPISODE_PROMPT_ID` for frames that keep the episode's
    task prompt. `piece_starts` begins at 0 and strictly increases. ABC is one repository of ~446M frames,
    so the table stores pieces rather than per-frame values.
    """

    piece_starts: at.Int[np.ndarray, " pieces"]
    piece_prompt_ids: at.Int[np.ndarray, " pieces"]
    prompts: tuple[str, ...]

    def _piece_indices(self, frames: at.Int[np.ndarray, " frames"]) -> at.Int[np.ndarray, " frames"]:
        return np.searchsorted(self.piece_starts, frames, side="right") - 1

    def _piece_index(self, local_idx: int) -> int:
        return int(np.searchsorted(self.piece_starts, local_idx, side="right") - 1)

    def prompt_ids(self, start: int, end: int) -> at.Int[np.ndarray, " frames"]:
        """Prompt id of every dataset-local frame in `[start, end)`."""
        return self.prompt_ids_at(np.arange(start, end))

    def prompt_ids_at(self, frames: at.Int[np.ndarray, " frames"]) -> at.Int[np.ndarray, " frames"]:
        """Prompt id of each given dataset-local frame."""
        return self.piece_prompt_ids[self._piece_indices(frames)]

    def resolve_prompts(self, prompt_ids: at.Int[np.ndarray, " frames"], episode_prompts: Sequence[str]) -> list[str]:
        """Each frame's prompt: its subtask prompt, or its episode prompt where the id is `EPISODE_PROMPT_ID`."""
        return [
            episode_prompt if prompt_id == EPISODE_PROMPT_ID else self.prompts[prompt_id]
            for episode_prompt, prompt_id in zip(episode_prompts, prompt_ids.tolist(), strict=True)
        ]

    def prompt_id(self, local_idx: int) -> int:
        return int(self.piece_prompt_ids[self._piece_index(local_idx)])

    def piece_ranges(self, num_frames: int) -> list[tuple[int, int, int]]:
        """`(start, end, prompt_id)` of every piece; the last piece ends at `num_frames`."""
        ends = [*self.piece_starts[1:].tolist(), num_frames]
        return [
            (int(start), int(end), int(prompt_id))
            for start, end, prompt_id in zip(self.piece_starts, ends, self.piece_prompt_ids, strict=True)
        ]


@dataclasses.dataclass(frozen=True)
class SubtaskTargetTable(SubtaskPromptTable):
    """Subtask prompts plus each piece's `SubtaskFrameRole` and the frames carrying terminals.

    `terminal_frames` are the sorted dataset-local frames carrying a reward-1 terminal: the last frame of
    every annotated subtask and of every unannotated episode.
    """

    piece_roles: at.Int[np.ndarray, " pieces"]
    terminal_frames: at.Int[np.ndarray, " terminals"]

    def roles(self, start: int, end: int) -> at.Int[np.ndarray, " frames"]:
        """Role of every dataset-local frame in `[start, end)`."""
        return self.piece_roles[self._piece_indices(np.arange(start, end))]

    def role(self, local_idx: int) -> SubtaskFrameRole:
        return SubtaskFrameRole(int(self.piece_roles[self._piece_index(local_idx)]))

    def num_terminals_in(
        self, starts: at.Int[np.ndarray, " windows"], ends: at.Int[np.ndarray, " windows"]
    ) -> at.Int[np.ndarray, " windows"]:
        """Number of terminal frames in each window `[starts[i], ends[i])`."""
        return np.searchsorted(self.terminal_frames, ends, side="left") - np.searchsorted(
            self.terminal_frames, starts, side="left"
        )


def _clipped_episode_segments(
    episode_start: int, episode_end: int, action_config: Sequence[Mapping[str, Any]] | None, episode_position: int
) -> list[tuple[int, int, str]]:
    """Dataset-local `(start, end, text)` of an episode's non-empty segments, clipped to the episode.

    Segment `start_frame` and `end_frame` are episode-local, with `end_frame` exclusive. Segments must be
    ordered and non-overlapping.
    """
    segments: list[tuple[int, int, str]] = []
    previous_end = episode_start
    for segment in action_config or ():
        start = min(max(episode_start + int(segment["start_frame"]), episode_start), episode_end)
        end = min(max(episode_start + int(segment["end_frame"]), start), episode_end)
        if start < previous_end:
            raise ValueError(f"Episode at rank {episode_position} has overlapping or unordered subtask segments.")
        if end == start:
            continue
        segments.append((start, end, str(segment["action_text"]).strip()))
        previous_end = end
    return segments


def build_subtask_target_table(
    episode_boundaries: at.Int[np.ndarray, "episodes 2"],
    action_configs: Sequence[Sequence[Mapping[str, Any]] | None],
    *,
    prompt_override: Callable[[str], str] | None = None,
) -> SubtaskTargetTable:
    """Lay each episode's `action_config` segments onto the dataset frame axis as value and action targets.

    `action_configs[i]` belongs to the episode at positional rank `i` (row `i` of `episode_boundaries`).
    `prompt_override` optionally maps a subtask's annotated text to its corrected prompt. Every annotated
    subtask ends in a terminal. A mistake segment is treated as a failed attempt at the subtask annotated
    after it: it takes that subtask's prompt and counts down to its terminal as one span, through any
    uncovered frames in between, and a run of mistakes resolves to the same subtask. A mistake followed by
    another meta label or by no segment resolves to nothing and is skipped, like the adjust and reset labels
    and the frames no segment covers. Unannotated episodes keep the episode's task prompt with a terminal at
    their last frame.
    """
    if len(action_configs) != len(episode_boundaries):
        raise ValueError(f"Got {len(action_configs)} action configs for {len(episode_boundaries)} episodes.")
    prompt_ids: dict[str, int] = {}
    piece_starts: list[int] = [0]
    piece_prompt_ids: list[int] = [EPISODE_PROMPT_ID]
    piece_roles: list[SubtaskFrameRole] = [SubtaskFrameRole.SKIPPED]
    terminal_frames: list[int] = []

    def add_piece(start: int, prompt_id: int, role: SubtaskFrameRole) -> None:
        if start == piece_starts[-1]:
            piece_prompt_ids[-1], piece_roles[-1] = prompt_id, role
        elif (prompt_id, role) != (piece_prompt_ids[-1], piece_roles[-1]):
            piece_starts.append(start)
            piece_prompt_ids.append(prompt_id)
            piece_roles.append(role)

    def subtask_prompt_id(text: str) -> int:
        prompt = prompt_override(text) if prompt_override is not None else text
        return prompt_ids.setdefault(prompt, len(prompt_ids))

    for episode_position, (boundary, action_config) in enumerate(zip(episode_boundaries, action_configs, strict=True)):
        episode_start, episode_end = int(boundary[0]), int(boundary[1])
        segments = _clipped_episode_segments(episode_start, episode_end, action_config, episode_position)
        if not segments:
            add_piece(episode_start, EPISODE_PROMPT_ID, SubtaskFrameRole.EPISODE)
            if episode_end > episode_start:
                terminal_frames.append(episode_end - 1)
            continue
        # The subtask each mistake attempts: the next segment that is not a mistake, if it is a subtask.
        attempted_subtasks: list[str | None] = []
        next_non_mistake_subtask: str | None = None
        for _, _, text in reversed(segments):
            label = text.lower()
            if label != ABC_MISTAKE_SUBTASK_LABEL:
                next_non_mistake_subtask = None if label in ABC_META_SUBTASK_LABELS else text
            attempted_subtasks.append(next_non_mistake_subtask)
        attempted_subtasks.reverse()

        previous_end = episode_start
        for (start, end, text), attempted_subtask in zip(segments, attempted_subtasks, strict=True):
            if start > previous_end:
                add_piece(previous_end, EPISODE_PROMPT_ID, SubtaskFrameRole.SKIPPED)
            label = text.lower()
            if label == ABC_MISTAKE_SUBTASK_LABEL and attempted_subtask is not None:
                add_piece(start, subtask_prompt_id(attempted_subtask), SubtaskFrameRole.MISTAKE)
            elif label in ABC_META_SUBTASK_LABELS:
                add_piece(start, EPISODE_PROMPT_ID, SubtaskFrameRole.SKIPPED)
            else:
                add_piece(start, subtask_prompt_id(text), SubtaskFrameRole.SUBTASK)
                terminal_frames.append(end - 1)
            previous_end = end
        if previous_end < episode_end:
            add_piece(previous_end, EPISODE_PROMPT_ID, SubtaskFrameRole.SKIPPED)
    return SubtaskTargetTable(
        piece_starts=np.asarray(piece_starts, dtype=np.int64),
        piece_prompt_ids=np.asarray(piece_prompt_ids, dtype=np.int32),
        prompts=tuple(prompt_ids),
        piece_roles=np.asarray(piece_roles, dtype=np.int8),
        terminal_frames=np.asarray(terminal_frames, dtype=np.int64),
    )


def build_subtask_prompt_table(
    episode_boundaries: at.Int[np.ndarray, "episodes 2"],
    action_configs: Sequence[Sequence[Mapping[str, Any]] | None],
    *,
    prompt_override: Callable[[str], str] | None = None,
) -> SubtaskPromptTable:
    """Lay each episode's `action_config` segments onto the dataset frame axis as video prompts.

    Same per-frame prompts and `prompts` tuple as `build_subtask_target_table`, except that mistake frames keep
    the episode's task prompt; every meta label (`ABC_META_SUBTASK_LABELS`), uncovered frame, and unannotated
    episode therefore maps to `EPISODE_PROMPT_ID`.
    """
    target_table = build_subtask_target_table(episode_boundaries, action_configs, prompt_override=prompt_override)
    piece_prompt_ids = np.where(
        target_table.piece_roles == SubtaskFrameRole.MISTAKE,
        np.int32(EPISODE_PROMPT_ID),
        target_table.piece_prompt_ids,
    )
    # Merge adjacent pieces that now share a prompt id.
    starts_new_prompt = np.concatenate([[True], piece_prompt_ids[1:] != piece_prompt_ids[:-1]])
    return SubtaskPromptTable(
        piece_starts=target_table.piece_starts[starts_new_prompt],
        piece_prompt_ids=piece_prompt_ids[starts_new_prompt],
        prompts=target_table.prompts,
    )


class AbcLeRobotDataset(MolmoYamLeRobotDataset):
    """ABC-130k with its human subtask annotations as per-frame prompts.

    Everything except the prompt comes from `MolmoYamLeRobotDataset` for video training (BC mode). The
    subtask-instruction filters drop a frame when either its task prompt (base class filter) or its
    subtask prompt is filtered, so an allowlist must name both.

    In RL mode the annotations also define value and action targets (`build_subtask_target_table`):
    rewards and terminals mark subtask ends, so Monte Carlo returns restart at every subtask; skipped frames
    are never start frames; the action steps taken on mistake or skipped frames are marked padded, so a flow
    loss that honors `action_is_pad` ignores them; and frames of unannotated episodes carry
    `value_target_valid=False`, which needs the specs' `mask_value_loss_on_truncation`.
    """

    # Episodes without a logged ee_pose mount keep the 0.62 m spacing of ABC's published bimanual model, which
    # differs from MolmoAct2's rig; ee_pose-calibrated episodes infer their own mount.
    _default_eef_calibration: ClassVar[yam_kinematics.YamEefCalibration] = yam_kinematics.DEFAULT_EEF_CALIBRATION

    def __init__(self, datasets: Sequence[lerobot_rl_dataset.LeRobotDatasetSpec], *, rl_mode: bool = False, **kwargs):
        if rl_mode and (unmasked := [spec.name for spec in datasets if not spec.mask_value_loss_on_truncation]):
            raise ValueError(
                f"ABC subtask targets keep unannotated episodes out of the value loss through `value_target_valid`, "
                f"which specs {unmasked} do not emit; enable mask_value_loss_on_truncation."
            )
        # Filled per dataset by `_per_dataset_precompute`, which the base constructor calls.
        self._subtask_tables: list[SubtaskPromptTable] = []
        super().__init__(datasets, rl_mode=rl_mode, **kwargs)

    def _episode_display_shapes(
        self, spec: lerobot_rl_dataset.LeRobotDatasetSpec
    ) -> lerobot_dataset_gcs_utils.EpisodeDisplayShapes:
        assert spec.root is not None
        return read_camera_display_shapes(spec.root)

    def _target_table(self, ds_idx: int) -> SubtaskTargetTable:
        table = self._subtask_tables[ds_idx]
        assert isinstance(table, SubtaskTargetTable)
        return table

    def _per_dataset_precompute(self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int) -> None:
        super()._per_dataset_precompute(handle, spec, ds_idx)
        if self._rl_mode and self._resamples_at(self._dataset_fps[ds_idx]):
            raise ValueError(
                f"ABC subtask targets mask action steps by frame, which needs action_fps to match the dataset's "
                f"{self._dataset_fps[ds_idx]} fps."
            )
        episode_boundaries = self._episode_boundaries[ds_idx]
        # `max_num_demos` keeps a prefix of the episodes in positional (sorted field index) order.
        field_indices = sorted(handle.meta.episodes)[: len(episode_boundaries)]
        build_table = build_subtask_target_table if self._rl_mode else build_subtask_prompt_table
        self._subtask_tables.append(
            build_table(
                episode_boundaries,
                [handle.meta.episodes[field_index].get("action_config") for field_index in field_indices],
                prompt_override=self._apply_prompt_override,
            )
        )

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"] | None:
        keep_mask = super()._filter_global_index(handle, spec, ds_idx)
        table = self._subtask_tables[ds_idx]
        dropped_prompt_ids = {
            prompt_id for prompt_id, prompt in enumerate(table.prompts) if self._drops_instruction(prompt)
        }
        if not dropped_prompt_ids and not self._rl_mode:
            return keep_mask
        num_frames = len(handle.hf_dataset)
        if keep_mask is None:
            keep_mask = np.ones(num_frames, dtype=bool)
        piece_ranges = table.piece_ranges(num_frames)
        for start, end, prompt_id in piece_ranges:
            if prompt_id in dropped_prompt_ids:
                keep_mask[start:end] = False
        if self._rl_mode:
            for (start, end, _), role in zip(piece_ranges, self._target_table(ds_idx).piece_roles, strict=True):
                if role == SubtaskFrameRole.SKIPPED:
                    keep_mask[start:end] = False
        return keep_mask

    def _should_include_in_trajectory(self, ds_idx: int, local_idx: int) -> bool:
        if not super()._should_include_in_trajectory(ds_idx, local_idx):
            return False
        if self._rl_mode and self._target_table(ds_idx).role(local_idx) == SubtaskFrameRole.SKIPPED:
            return False
        table = self._subtask_tables[ds_idx]
        prompt_id = table.prompt_id(local_idx)
        return prompt_id == EPISODE_PROMPT_ID or not self._drops_instruction(table.prompts[prompt_id])

    def _reward_and_done_per_frame(
        self, handle: Any, ds_idx: int
    ) -> tuple[at.Float[np.ndarray, " frames"], at.Bool[np.ndarray, " frames"]]:
        if not self._rl_mode:
            return super()._reward_and_done_per_frame(handle, ds_idx)
        num_frames = len(handle.hf_dataset)
        rewards = np.zeros(num_frames, dtype=np.float32)
        dones = np.zeros(num_frames, dtype=bool)
        terminal_frames = self._target_table(ds_idx).terminal_frames
        rewards[terminal_frames] = 1.0
        dones[terminal_frames] = True
        return rewards, dones

    def _compute_rl_fields(
        self, lerobot_frame: dict[str, Any], local_idx: int, ds_idx: int
    ) -> tuple[np.float32, bool, bool]:
        del lerobot_frame
        chunk_size = self._action_chunk_size
        terminal_frames = self._target_table(ds_idx).terminal_frames
        first, last = np.searchsorted(terminal_frames, [local_idx, local_idx + chunk_size], side="left")
        window_dones = np.zeros(chunk_size, dtype=bool)
        window_dones[terminal_frames[first:last] - local_idx] = True
        # Window-relative arrays, with reward 1 exactly at each subtask terminal.
        return segment_chunk_rl_fields(
            window_dones.astype(np.float32),
            window_dones,
            local_idx=0,
            episode_end=self._episode_end_for_frame(ds_idx, local_idx) - local_idx,
            chunk_size=chunk_size,
            discount=self._discount,
            reward_scale=self._reward_scale,
            reward_bias=self._reward_bias,
        )

    def transition_has_successor(self, ds_idx: int, local_idx: int) -> bool:
        """In RL mode, a transition whose action window contains a terminal does not bootstrap."""
        if not super().transition_has_successor(ds_idx, local_idx):
            return False
        if not self._rl_mode:
            return True
        window_start = np.asarray([local_idx])
        return not bool(
            self._target_table(ds_idx).num_terminals_in(window_start, window_start + self._action_chunk_size)[0]
        )

    def _transition_successor_mask(
        self, ds_idx: int, local_indices: at.Int[np.ndarray, " transitions"]
    ) -> at.Bool[np.ndarray, " transitions"]:
        successor_mask = super()._transition_successor_mask(ds_idx, local_indices)
        if not self._rl_mode:
            return successor_mask
        num_terminals = self._target_table(ds_idx).num_terminals_in(
            local_indices, local_indices + self._action_chunk_size
        )
        return successor_mask & (num_terminals == 0)

    def _assemble_frame(
        self, lerobot_frame: dict[str, Any], ds_idx: int, local_idx: int, *, trajectory_mode: bool = False
    ) -> dict[str, Any]:
        frame = super()._assemble_frame(lerobot_frame, ds_idx, local_idx, trajectory_mode=trajectory_mode)
        table = self._subtask_tables[ds_idx]
        prompt_id = table.prompt_id(local_idx)
        if prompt_id != EPISODE_PROMPT_ID:
            frame["prompt"] = table.prompts[prompt_id]
        if self._rl_mode:
            self._apply_subtask_target_masks(frame, ds_idx, local_idx)
        return frame

    def _prompts_at_frames(
        self,
        ds_idx: int,
        frame_indices: at.Int[np.ndarray, " frames"],
        frame: dict[str, Any],
        lerobot_frame: dict[str, Any],
    ) -> Sequence[str]:
        episode_prompts = super()._prompts_at_frames(ds_idx, frame_indices, frame, lerobot_frame)
        table = self._subtask_tables[ds_idx]
        return table.resolve_prompts(table.prompt_ids_at(frame_indices), episode_prompts)

    def _apply_subtask_target_masks(self, frame: dict[str, Any], ds_idx: int, local_idx: int) -> None:
        """Keep value targets only on `VALUE_TRAINED_SUBTASK_ROLES` frames and pad mistake and skipped action steps."""
        target_table = self._target_table(ds_idx)
        frame["value_target_valid"] = np.asarray(
            bool(frame["value_target_valid"]) and target_table.role(local_idx) in VALUE_TRAINED_SUBTASK_ROLES,
            dtype=bool,
        )
        action_is_pad = frame["action_is_pad"]
        step_roles = target_table.roles(local_idx, local_idx + action_is_pad.shape[0])
        frame["action_is_pad"] = action_is_pad | np.isin(step_roles, ACTION_EXCLUDED_SUBTASK_ROLES)

    def _episode_training_prompts(self, ds_idx: int, episode_position: int, episode_field_index: int) -> np.ndarray:
        prompts = super()._episode_training_prompts(ds_idx, episode_position, episode_field_index)
        start, end = self._episode_boundaries[ds_idx][episode_position]
        table = self._subtask_tables[ds_idx]
        return np.asarray(table.resolve_prompts(table.prompt_ids(int(start), int(end)), prompts), dtype=object)
