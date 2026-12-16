"""Resolve a training config into an exact rolling-fragment catalog."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import concurrent.futures
import dataclasses
import json
import logging
import os
from typing import TYPE_CHECKING

from etils import epath
from google.cloud import storage
from jaxtyping import Int64
from jaxtyping import UInt64
import numpy as np

from optimist_core import gcs_download
from optimist_core import image_view_config
from optimist_data import camera_layout
from optimist_data import dataset_shard_inventory
from optimist_data import dataset_shard_plan
from optimist_data import gcs_mirror
from optimist_data import shard_eligibility
from optimist_data.rolling_fragments import mix as _rolling_fragment_mix
from optimist_data.rolling_fragments import parquet as lerobot_parquet_contract
from optimist_data.rolling_fragments import plan as rolling_fragment_plan

if TYPE_CHECKING:
    from optimist_data.lerobot_training_dataset import FastLeRobotDatasetMetadata

logger = logging.getLogger(__name__)


def fragment_source_contract(
    source: dataset_shard_inventory.ResolvedDatasetSource,
    *,
    source_fingerprint: str,
    metadata: FastLeRobotDatasetMetadata | None = None,
) -> rolling_fragment_plan.FragmentSource:
    """Pin one resolved source's parquet projection.

    ``metadata`` is the source's already loaded metadata; it is read from the source root when omitted.
    """
    if source.spec.root is None:
        raise ValueError(f"Rolling-fragment source {source.spec.repo_id!r} has no source root.")
    if metadata is None:
        from optimist_data.lerobot_training_dataset import FastLeRobotDatasetMetadata

        metadata = FastLeRobotDatasetMetadata(
            source.spec.repo_id,
            os.path.expanduser(source.spec.root),
            select_video_keys=(),
        )
    parquet_columns = lerobot_parquet_contract.rolling_fragment_parquet_columns(
        source.data_config.lerobot_dataset_class,
        metadata.info["features"],
        extra_required_columns=source.data_config.lerobot_extra_parquet_columns,
    )
    return rolling_fragment_plan.FragmentSource(
        source_id=source.source_id,
        repo_id=source.spec.repo_id,
        source_fingerprint=source_fingerprint,
        parquet_columns=parquet_columns,
    )


def episode_storage_objects(
    inventory: dataset_shard_plan.DatasetShardInventory,
) -> dict[int, tuple[gcs_download.GcsObjectRef, ...]]:
    """Resolve deduplicated payload objects per positional episode."""
    payload_by_episode: dict[int, list[gcs_download.GcsObjectRef]] = {
        episode_position: [] for episode_position in range(inventory.num_episodes)
    }
    for routed_object in inventory.episode_objects:
        for episode_position in routed_object.required_episode_positions:
            if episode_position not in payload_by_episode:
                raise ValueError(
                    f"Object {routed_object.object_ref.object_name!r} routes to episode {episode_position} outside "
                    f"[0, {inventory.num_episodes})."
                )
            payload_by_episode[episode_position].append(routed_object.object_ref)
    return {
        episode_position: dataset_shard_plan.deduplicate_objects(objects)
        for episode_position, objects in payload_by_episode.items()
    }


def _pinned_object_for_path(
    objects: Sequence[gcs_download.GcsObjectRef],
    path: str,
    *,
    description: str,
) -> gcs_download.GcsObjectRef:
    bucket, object_name = gcs_mirror.parse_gcs_path(path)
    matches = [
        object_ref for object_ref in objects if object_ref.bucket == bucket and object_ref.object_name == object_name
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one pinned {description} for {path!r}, found {len(matches)}.")
    return matches[0]


def _observation_camera_layout(
    source: dataset_shard_inventory.ResolvedDatasetSource,
    view: image_view_config.ImageViewConfig,
) -> tuple[str, str, str]:
    """The view's cameras in tile order; RoboCOIN sources resolve them from their own ``info.json`` features."""
    if source.data_config.lerobot_dataset_class != "robocoin":
        return view.camera_layout
    assert source.spec.root is not None
    info_path = epath.Path(os.path.expanduser(source.spec.root)) / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    resolved_layout = camera_layout.resolve_camera_layout_from_features(info.get("features", {}))
    if resolved_layout is None:
        raise ValueError(f"RoboCOIN source {source.spec.repo_id!r} has no resolvable camera layout in {info_path}.")
    return resolved_layout


def _without_episodes_missing_camera_videos(
    source: dataset_shard_inventory.ResolvedDatasetSource,
    starts: Mapping[int, UInt64[np.ndarray, " starts"]],
    payload_by_episode: Mapping[int, Sequence[gcs_download.GcsObjectRef]],
) -> dict[int, UInt64[np.ndarray, " starts"]]:
    """Return `starts` with the starts emptied for episodes lacking an observation-view camera video.

    An episode keeps its starts only if, for every camera of the observation view, one of its pinned
    payload objects lies under that camera's ``observation.images.<camera>`` directory. Some per-camera
    trees miss a few episodes' camera videos that their composites have (ABC-130k: 218 of 130,917
    episodes have a composite but no per-camera mp4s), so those episodes cannot be decoded per camera.
    They are left out of the catalog, and the count is logged.
    """
    view = next(view for view in source.image_views if view.output_key == "observation_video")
    camera_directories = [
        f"observation.images.{camera}"
        for camera in image_view_config.present_cameras(_observation_camera_layout(source, view))
    ]
    kept: dict[int, UInt64[np.ndarray, " starts"]] = {}
    dropped: list[int] = []
    for episode_position, frame_indices in starts.items():
        object_path_segments = {
            path_segment
            for object_ref in payload_by_episode.get(episode_position, ())
            for path_segment in object_ref.object_name.split("/")
        }
        if len(frame_indices) and not all(directory in object_path_segments for directory in camera_directories):
            dropped.append(episode_position)
            kept[episode_position] = frame_indices[:0]
        else:
            kept[episode_position] = frame_indices
    if dropped:
        logger.warning(
            "Source %r: dropped %d episodes with eligible starts but missing per-camera videos (first: %s).",
            source.spec.repo_id,
            len(dropped),
            dropped[:5],
        )
    return kept


def observation_frame_sources(
    source: dataset_shard_inventory.ResolvedDatasetSource,
    payload_by_episode: Mapping[int, Sequence[gcs_download.GcsObjectRef]],
    *,
    episode_positions: Collection[int] | None = None,
    metadata: FastLeRobotDatasetMetadata | None = None,
) -> dict[int, rolling_fragment_plan.ObservationFrameSource]:
    """Describe, per episode, the videos and parquet the loader reads for the observation view.

    Each entry names the episode's composite mp4 (or, for a source without composites, its recorded
    cameras' mp4s in tile order) and parquet as pinnable GCS objects, and records where
    the episode starts inside each video (in seconds, for v3 videos that pack many
    episodes per file). Fragments stage these videos and the ordinary loader path decodes them, so the
    observation view may span history. Keys are positional episode indices, i.e. the episode's position in
    metadata order after ``max_num_demos`` is applied.

    ``episode_positions`` restricts the result to those positions; None keeps every episode. Pass
    it for an episode-allowlist subset whose excluded episodes were never materialized in the
    bucket, since pinning their objects would fail.

    ``metadata`` is the source's already loaded metadata; it is read from the source root when omitted.
    """
    spec = source.spec
    if spec.root is None:
        raise ValueError(f"Rolling-fragment source {spec.repo_id!r} has no source root.")
    raw_views = source.image_views
    observation_views = (
        raw_views
        if len(raw_views) == 1
        else tuple(view for view in raw_views if view.output_key == "observation_video")
    )
    if len(observation_views) != 1:
        raise ValueError(
            "Rolling-fragment observation routing requires exactly one observation_video view, got "
            f"{[(view.output_key, view.offsets) for view in observation_views]}."
        )
    view = observation_views[0]
    per_camera = spec.composite_videos_dir is None
    root = os.path.expanduser(spec.root)
    if metadata is None:
        from optimist_data.lerobot_training_dataset import FastLeRobotDatasetMetadata

        metadata = FastLeRobotDatasetMetadata(spec.repo_id, root, select_video_keys=())
    episode_field_indices = sorted(metadata.episodes)
    max_num_demos = getattr(source.data_config, "max_num_demos", None)
    if max_num_demos is not None:
        episode_field_indices = episode_field_indices[:max_num_demos]
    view_camera_layout = _observation_camera_layout(source, view)

    routes: dict[int, rolling_fragment_plan.ObservationFrameSource] = {}
    wanted_positions = None if episode_positions is None else frozenset(episode_positions)
    for episode_position, episode_field_index in enumerate(episode_field_indices):
        if wanted_positions is not None and episode_position not in wanted_positions:
            continue
        payload_objects = payload_by_episode[episode_position]
        parquet_path = os.path.join(root, os.fspath(metadata.get_data_file_path(episode_field_index)))
        additional_camera_video_objects: tuple[gcs_download.GcsObjectRef, ...] = ()
        additional_camera_from_timestamps: tuple[float, ...] = ()
        if per_camera:
            cameras = image_view_config.present_cameras(view_camera_layout)
            camera_video_keys = tuple(f"observation.images.{camera}" for camera in cameras)
            camera_video_objects = tuple(
                _pinned_object_for_path(
                    payload_objects,
                    os.path.join(root, os.fspath(metadata.get_video_file_path(episode_field_index, video_key))),
                    description=f"{camera} camera video",
                )
                for camera, video_key in zip(cameras, camera_video_keys, strict=True)
            )
            video_object, additional_camera_video_objects = camera_video_objects[0], camera_video_objects[1:]
            camera_from_timestamps = tuple(
                metadata.video_from_timestamp(episode_field_index, video_key) for video_key in camera_video_keys
            )
            from_timestamp, additional_camera_from_timestamps = camera_from_timestamps[0], camera_from_timestamps[1:]
            episode_length = int(metadata.episodes[episode_field_index]["length"]) if metadata.is_v3 else None
        elif metadata.is_v3:
            if not all(image_view_config.camera_presence(view_camera_layout)):
                raise ValueError(
                    f"Source {spec.repo_id!r} has an absent camera slot {view_camera_layout}; composite routes "
                    "need every camera."
                )
            camera = view_camera_layout[0]
            record = metadata.episodes[episode_field_index]
            chunk_index = int(record[f"videos/observation.images.{camera}/chunk_index"])
            file_index = int(record[f"videos/observation.images.{camera}/file_index"])
            composite_dir = os.path.join(
                os.path.expanduser(spec.composite_videos_dir),
                f"composite_{view.composite_height}x{view.composite_width}",
                f"chunk-{chunk_index:03d}",
            )
            video_object = _pinned_object_for_path(
                payload_objects,
                os.path.join(composite_dir, f"file-{file_index:03d}.mp4"),
                description="composite video",
            )
            from_timestamp = float(record[f"videos/observation.images.{camera}/from_timestamp"])
            episode_length = int(record["length"])
        else:
            chunk_index = episode_field_index // int(metadata.chunks_size)
            composite_dir = os.path.join(
                os.path.expanduser(spec.composite_videos_dir),
                f"chunk-{chunk_index:03d}",
                f"composite_{view.composite_height}x{view.composite_width}",
            )
            video_object = _pinned_object_for_path(
                payload_objects,
                os.path.join(composite_dir, f"episode_{episode_field_index:06d}.mp4"),
                description="composite video",
            )
            from_timestamp = 0.0
            episode_length = None
        routes[episode_position] = rolling_fragment_plan.ObservationFrameSource(
            view_key=view.output_key,
            video_object=video_object,
            parquet_object=_pinned_object_for_path(payload_objects, parquet_path, description="data parquet"),
            episode_field_index=episode_field_index,
            from_timestamp=from_timestamp,
            episode_length=episode_length,
            additional_camera_video_objects=additional_camera_video_objects,
            additional_camera_from_timestamps=additional_camera_from_timestamps,
        )
    return routes


def _empty_top_level_sources(
    source_ids: tuple[dataset_shard_plan.DatasetSourceId, ...],
    transition_counts: dict[dataset_shard_plan.DatasetSourceId, int],
) -> tuple[int, ...]:
    transitions_by_top_level: dict[int, int] = {}
    for source_id in source_ids:
        if not source_id:
            raise ValueError("Resolved dataset source IDs must be non-empty.")
        top_level_index = source_id[0]
        transitions_by_top_level.setdefault(top_level_index, 0)
        transitions_by_top_level[top_level_index] += transition_counts[source_id]
    return tuple(index for index, count in sorted(transitions_by_top_level.items()) if count == 0)


def build_catalog(
    mix: _rolling_fragment_mix.DatasetMix,
    *,
    client: storage.Client | None = None,
    workers: int = 32,
    max_transitions_per_fragment: int = 512,
    max_gap_frames: int = 50,
) -> rolling_fragment_plan.FragmentCatalog:
    """Build an immutable exact-transition catalog for the configured dataset mix."""
    _rolling_fragment_mix.validate_rolling_fragment_frame_contract(mix.factory)
    owns_client = client is None
    if client is None:
        client = gcs_download.pooled_storage_client(workers)
    assert client is not None
    try:
        return _build_catalog(
            mix,
            client=client,
            workers=workers,
            max_transitions_per_fragment=max_transitions_per_fragment,
            max_gap_frames=max_gap_frames,
        )
    finally:
        if owns_client:
            client.close()


def validate_catalog_source_fingerprints(
    mix: _rolling_fragment_mix.DatasetMix,
    catalog: rolling_fragment_plan.FragmentCatalog,
    *,
    client: storage.Client | None = None,
    workers: int = 32,
    top_level_indexes: Collection[int] | None = None,
) -> None:
    """Freshly verify catalog source identities before creating runtime cache state.

    ``top_level_indexes`` restricts the check, on the config and the catalog side alike, to the sources of those
    top-level sub-datasets, so a catalog that predates a newly added sub-dataset can still be verified against the
    config. Each must be a sub-dataset the catalog covers. None checks every source.
    """
    if type(workers) is not int or workers <= 0:
        raise ValueError("workers must be positive.")
    sources = dataset_shard_inventory.resolve_sources(mix)
    catalog_sources = rolling_fragment_plan.source_by_id(catalog)
    if top_level_indexes is not None:
        checked_indexes = frozenset(top_level_indexes)
        catalog_top_level_indexes = {source_id[0] for source_id in catalog_sources}
        if not checked_indexes or not checked_indexes <= catalog_top_level_indexes:
            raise ValueError(
                f"top_level_indexes {sorted(checked_indexes)} must be a non-empty set of the catalog's sub-datasets "
                f"{sorted(catalog_top_level_indexes)}."
            )
        sources = tuple(source for source in sources if source.source_id[0] in checked_indexes)
        catalog_sources = {
            source_id: source for source_id, source in catalog_sources.items() if source_id[0] in checked_indexes
        }
    resolved_source_ids = {source.source_id for source in sources}
    if resolved_source_ids != set(catalog_sources):
        missing = sorted(set(catalog_sources) - resolved_source_ids)
        unknown = sorted(resolved_source_ids - set(catalog_sources))
        raise ValueError(f"Catalog/config source mismatch: missing={missing}, unknown={unknown}.")

    requires_gcs_client = False
    for source in sources:
        for path in (source.spec.root,):
            if path is None:
                continue
            try:
                gcs_mirror.parse_gcs_path(path)
            except ValueError:
                continue
            requires_gcs_client = True
    owns_client = client is None and requires_gcs_client
    if owns_client:
        client = gcs_download.pooled_storage_client(workers)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            fingerprints = tuple(
                executor.map(
                    lambda source: dataset_shard_inventory.eligibility_source_fingerprint(client, source),
                    sources,
                )
            )
    finally:
        if owns_client:
            client.close()

    mismatches = []
    for source, fingerprint in zip(sources, fingerprints, strict=True):
        catalog_source = catalog_sources[source.source_id]
        if catalog_source.repo_id != source.spec.repo_id or catalog_source.source_fingerprint != fingerprint:
            mismatches.append(
                (
                    source.source_id,
                    source.spec.repo_id,
                    fingerprint,
                    catalog_source.repo_id,
                    catalog_source.source_fingerprint,
                )
            )
    if mismatches:
        raise ValueError(f"Rolling-fragment catalog source fingerprints do not match live sources: {mismatches[:10]}.")


@dataclasses.dataclass(frozen=True)
class _SourceCatalogInputs:
    """One resolved source's catalog inputs: what `build_fragment_catalog` takes, plus what upsampling windows are
    matched against (`source_name`, `episode_lengths`)."""

    fragment_source: rolling_fragment_plan.FragmentSource
    # The source's `LeRobotDatasetSpec.name`, which tells apart sources that read the same repo.
    source_name: str
    starts_by_episode: dict[int, UInt64[np.ndarray, " starts"]]
    episode_starts: tuple[int, ...]
    episode_lengths: tuple[int, ...]
    payload_objects_by_episode: dict[int, tuple[gcs_download.GcsObjectRef, ...]]
    observations_by_episode: dict[int, rolling_fragment_plan.ObservationFrameSource]


def _source_catalog_inputs(
    source: dataset_shard_inventory.ResolvedDatasetSource,
    *,
    client: storage.Client,
    action_horizon: int,
) -> _SourceCatalogInputs:
    """Inventory one source, read its eligible starts, and pin the objects its fragments read."""
    inventory = dataset_shard_inventory.inventory_source(client, source, action_horizon=action_horizon)
    assert source.spec.root is not None
    from optimist_data.lerobot_training_dataset import FastLeRobotDatasetMetadata

    metadata = FastLeRobotDatasetMetadata(
        source.spec.repo_id, os.path.expanduser(source.spec.root), select_video_keys=()
    )
    fragment_source = fragment_source_contract(
        source,
        source_fingerprint=inventory.source_fingerprint,
        metadata=metadata,
    )
    episode_ranges = dataset_shard_inventory.positional_episode_frame_ranges(source, metadata=metadata)
    starts = shard_eligibility.read_sampleable_frame_indices(
        source.data_config,
        source.source_id,
        source.spec.repo_id,
        episode_ranges,
        action_horizon=action_horizon,
        source_fingerprint=inventory.source_fingerprint,
    )
    if len(starts) != len(episode_ranges):
        raise ValueError(
            f"Eligibility sidecar for {source.spec.repo_id!r} has {len(starts)} episodes, "
            f"active metadata has {len(episode_ranges)}."
        )
    if len(episode_ranges) > inventory.num_episodes:
        raise ValueError(
            f"Metadata for {source.spec.repo_id!r} has {len(episode_ranges)} episodes, "
            f"more than the inventory's {inventory.num_episodes}."
        )
    for episode_position, frame_indices in starts.items():
        episode_start, episode_stop = episode_ranges[episode_position]
        frames = np.asarray(frame_indices)
        out_of_bounds = frames[(frames < episode_start) | (frames >= episode_stop)].tolist()
        if out_of_bounds:
            raise ValueError(
                f"Eligibility sidecar for {source.spec.repo_id!r} episode {episode_position} contains "
                f"frames outside [{episode_start}, {episode_stop}): {out_of_bounds[:10]}."
            )
    payload_by_episode = episode_storage_objects(inventory)
    if source.spec.composite_videos_dir is None:
        starts = _without_episodes_missing_camera_videos(source, starts, payload_by_episode)
    observations = observation_frame_sources(
        source,
        payload_by_episode,
        # Only episodes contributing transitions need a route; a sparsely materialized
        # allowlist subset has no objects to pin for the excluded episodes.
        episode_positions=rolling_fragment_plan.episodes_with_starts(starts),
        metadata=metadata,
    )
    return _SourceCatalogInputs(
        fragment_source=fragment_source,
        source_name=source.spec.name,
        starts_by_episode=starts,
        episode_starts=tuple(start for start, _ in episode_ranges),
        episode_lengths=tuple(stop - start for start, stop in episode_ranges),
        payload_objects_by_episode=payload_by_episode,
        observations_by_episode=observations,
    )


_UPSAMPLING_WINDOWS_VERSION = 1
_UPSAMPLING_WINDOW_REQUIRED_KEYS = frozenset(
    {"repo_id", "episode_position", "episode_length", "first_start", "last_start"}
)
# `source_name` names the dataset spec when several catalog sources read the same repo (ABC's 30 Hz and 60 Hz
# episodes, DROID's rate bins).
_UPSAMPLING_WINDOW_OPTIONAL_KEYS = frozenset({"source_name"})


def _upsampled_starts(
    upsampling: _rolling_fragment_mix.RollingFragmentUpsampling, prepared_sources: Sequence[_SourceCatalogInputs]
) -> dict[dataset_shard_plan.DatasetSourceId, dict[int, Int64[np.ndarray, " starts"]]]:
    """The eligible starts inside `upsampling`'s windows, by source and positional episode.

    Each window's episode length must equal the live metadata's, which catches windows written against
    a different episode table. Windows on starts the source does not keep select nothing.
    """
    payload = json.loads(epath.Path(upsampling.windows_path).read_text())
    if not isinstance(payload, dict) or payload.get("version") != _UPSAMPLING_WINDOWS_VERSION:
        raise ValueError(f"Unsupported upsampling windows file {upsampling.windows_path}.")
    windows = payload["windows"]
    sources_by_repo: dict[str, list[_SourceCatalogInputs]] = {}
    for inputs in prepared_sources:
        sources_by_repo.setdefault(inputs.fragment_source.repo_id, []).append(inputs)
    ranges_by_source_episode: dict[dataset_shard_plan.DatasetSourceId, dict[int, list[tuple[int, int]]]] = {}
    allowed_keys = _UPSAMPLING_WINDOW_REQUIRED_KEYS | _UPSAMPLING_WINDOW_OPTIONAL_KEYS
    for window in windows:
        if not isinstance(window, dict) or not _UPSAMPLING_WINDOW_REQUIRED_KEYS <= set(window) <= allowed_keys:
            raise ValueError(
                f"Upsampling window must have the keys {sorted(_UPSAMPLING_WINDOW_REQUIRED_KEYS)} and may also have "
                f"{sorted(_UPSAMPLING_WINDOW_OPTIONAL_KEYS)}: {window}."
            )
        if any(type(window[key]) is not int for key in _UPSAMPLING_WINDOW_REQUIRED_KEYS - {"repo_id"}):
            raise ValueError(f"Upsampling window positions and frames must be integers: {window}.")
        repo_sources = sources_by_repo.get(window["repo_id"], [])
        if "source_name" in window:
            repo_sources = [inputs for inputs in repo_sources if inputs.source_name == window["source_name"]]
        if len(repo_sources) != 1:
            raise ValueError(
                f"Upsampling window repo {window['repo_id']!r} matches {len(repo_sources)} catalog sources; "
                f"it must match exactly one (name the source with 'source_name' when several read the repo): {window}."
            )
        inputs = repo_sources[0]
        episode_position = window["episode_position"]
        if not 0 <= episode_position < len(inputs.episode_starts):
            raise ValueError(f"Upsampling window episode is outside {window['repo_id']!r}: {window}.")
        if window["episode_length"] != inputs.episode_lengths[episode_position]:
            raise ValueError(
                f"Upsampling window episode length {window['episode_length']} does not match the live "
                f"{inputs.episode_lengths[episode_position]}: {window}."
            )
        if not 0 <= window["first_start"] <= window["last_start"] < window["episode_length"]:
            raise ValueError(f"Upsampling window start range must lie inside its episode: {window}.")
        episode_start = inputs.episode_starts[episode_position]
        ranges_by_source_episode.setdefault(inputs.fragment_source.source_id, {}).setdefault(
            episode_position, []
        ).append((episode_start + window["first_start"], episode_start + window["last_start"]))
    inputs_by_source_id = {inputs.fragment_source.source_id: inputs for inputs in prepared_sources}
    upsampled: dict[dataset_shard_plan.DatasetSourceId, dict[int, Int64[np.ndarray, " starts"]]] = {}
    for source_id, ranges_by_episode in ranges_by_source_episode.items():
        for episode_position, ranges in ranges_by_episode.items():
            eligible = np.asarray(inputs_by_source_id[source_id].starts_by_episode[episode_position], dtype=np.int64)
            inside = np.zeros(len(eligible), dtype=bool)
            for first, last in ranges:
                inside |= (eligible >= first) & (eligible <= last)
            if inside.any():
                upsampled.setdefault(source_id, {})[episode_position] = eligible[inside]
    for source_id, ranges_by_episode in sorted(ranges_by_source_episode.items()):
        selected = upsampled.get(source_id, {})
        logger.info(
            "Upsampling source %s (%s, repo %s): %d windows in %d episodes select %d eligible starts in %d episodes.",
            source_id,
            inputs_by_source_id[source_id].source_name,
            inputs_by_source_id[source_id].fragment_source.repo_id,
            sum(map(len, ranges_by_episode.values())),
            len(ranges_by_episode),
            sum(map(len, selected.values())),
            len(selected),
        )
    if not upsampled:
        raise ValueError(f"Upsampling windows {upsampling.windows_path} select no eligible starts.")
    return upsampled


def _upsampled_starts_by_copy_index(
    upsampling: _rolling_fragment_mix.RollingFragmentUpsampling
    | tuple[_rolling_fragment_mix.RollingFragmentUpsampling, ...],
    prepared_sources: Sequence[_SourceCatalogInputs],
) -> list[dict[dataset_shard_plan.DatasetSourceId, dict[int, Int64[np.ndarray, " starts"]]]]:
    """The starts each extra copy index holds (entry `k - 1` for copy index `k`).

    Each window set's starts fill copy indices 1 to its `num_extra_copies`, so a start inside several window sets is
    drawn once more than the largest of their `num_extra_copies` per epoch.
    """
    window_sets = (
        (upsampling,) if isinstance(upsampling, _rolling_fragment_mix.RollingFragmentUpsampling) else tuple(upsampling)
    )
    if not window_sets:
        raise ValueError("rolling_fragment_upsampling must name at least one window set.")
    windows_paths = [window_set.windows_path for window_set in window_sets]
    if len(set(windows_paths)) != len(windows_paths):
        raise ValueError(f"Upsampling window sets must use distinct windows files, got {windows_paths}.")
    extra_copies_and_starts_by_window_set = [
        (window_set.num_extra_copies, _upsampled_starts(window_set, prepared_sources)) for window_set in window_sets
    ]
    starts_by_copy_index: list[dict[dataset_shard_plan.DatasetSourceId, dict[int, Int64[np.ndarray, " starts"]]]] = []
    for copy_index in range(1, max(window_set.num_extra_copies for window_set in window_sets) + 1):
        parts: dict[dataset_shard_plan.DatasetSourceId, dict[int, list[Int64[np.ndarray, " starts"]]]] = {}
        for num_extra_copies, starts_by_source in extra_copies_and_starts_by_window_set:
            if num_extra_copies < copy_index:
                continue
            for source_id, starts_by_episode in starts_by_source.items():
                for episode_position, starts in starts_by_episode.items():
                    parts.setdefault(source_id, {}).setdefault(episode_position, []).append(starts)
        starts_by_copy_index.append(
            {
                source_id: {
                    episode_position: np.unique(np.concatenate(episode_parts))
                    for episode_position, episode_parts in parts_by_episode.items()
                }
                for source_id, parts_by_episode in parts.items()
            }
        )
        logger.info(
            "Upsampling copy index %d holds %d starts.",
            copy_index,
            sum(len(starts) for by_episode in starts_by_copy_index[-1].values() for starts in by_episode.values()),
        )
    return starts_by_copy_index


def _dataset_balanced_sources(
    balance: _rolling_fragment_mix.RollingFragmentDatasetBalance, prepared_sources: Sequence[_SourceCatalogInputs]
) -> list[_SourceCatalogInputs]:
    """`prepared_sources` with each top-level sub-dataset's eligible starts thinned as `balance` describes.

    Each start is kept independently with its sub-dataset's rate, drawn from a generator seeded by `balance.seed` and
    the source id, so a rebuild keeps the same starts.
    """
    num_starts_by_sub_dataset: dict[int, int] = {}
    for inputs in prepared_sources:
        sub_dataset_index = inputs.fragment_source.source_id[0]
        num_starts_by_sub_dataset[sub_dataset_index] = num_starts_by_sub_dataset.get(sub_dataset_index, 0) + sum(
            map(len, inputs.starts_by_episode.values())
        )
    if any(count == 0 for count in num_starts_by_sub_dataset.values()):
        raise ValueError(
            f"Dataset balancing needs eligible starts in every sub-dataset, got {num_starts_by_sub_dataset}."
        )
    weights = balance.sub_dataset_weights
    if weights is None:
        weights = (1.0,) * (max(num_starts_by_sub_dataset) + 1)
    elif set(num_starts_by_sub_dataset) != set(range(len(weights))):
        raise ValueError(
            f"Dataset balancing has {len(weights)} sub-dataset weights for sub-datasets "
            f"{sorted(num_starts_by_sub_dataset)}."
        )
    rates = {
        sub_dataset_index: weights[sub_dataset_index] * float(count) ** (balance.exponent - 1.0)
        for sub_dataset_index, count in num_starts_by_sub_dataset.items()
    }
    highest_rate = max(rates.values())
    keep_fraction = {sub_dataset_index: rate / highest_rate for sub_dataset_index, rate in rates.items()}
    total_starts = sum(num_starts_by_sub_dataset.values())
    total_balanced = sum(
        keep_fraction[sub_dataset_index] * count for sub_dataset_index, count in num_starts_by_sub_dataset.items()
    )
    for sub_dataset_index, count in sorted(num_starts_by_sub_dataset.items()):
        logger.info(
            "Dataset balance: sub-dataset %d keeps %.4f of its %d eligible starts (share %.2f%% -> %.2f%%).",
            sub_dataset_index,
            keep_fraction[sub_dataset_index],
            count,
            100.0 * count / total_starts,
            100.0 * keep_fraction[sub_dataset_index] * count / total_balanced,
        )
    balanced = []
    for inputs in prepared_sources:
        fraction = keep_fraction[inputs.fragment_source.source_id[0]]
        rng = np.random.default_rng([balance.seed, *inputs.fragment_source.source_id])
        starts_by_episode = {
            episode_position: starts[rng.random(len(starts)) < fraction]
            for episode_position, starts in sorted(inputs.starts_by_episode.items())
        }
        balanced.append(dataclasses.replace(inputs, starts_by_episode=starts_by_episode))
    return balanced


def _prepare_catalog_sources(
    sources: Sequence[dataset_shard_inventory.ResolvedDatasetSource],
    *,
    client: storage.Client,
    workers: int,
    action_horizon: int,
) -> list[_SourceCatalogInputs]:
    """Inventory `sources` concurrently, in order."""

    def source_inputs(source: dataset_shard_inventory.ResolvedDatasetSource) -> _SourceCatalogInputs:
        return _source_catalog_inputs(source, client=client, action_horizon=action_horizon)

    # Each source is a few dozen sequential object-store round trips, so sources run concurrently.
    prepared_sources: list[_SourceCatalogInputs] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for inputs in executor.map(source_inputs, sources):
            prepared_sources.append(inputs)
            logger.info(
                "Prepared catalog source %d/%d: source_id=%s repo=%s",
                len(prepared_sources),
                len(sources),
                inputs.fragment_source.source_id,
                inputs.fragment_source.repo_id,
            )
    return prepared_sources


def _transitions_by_source(
    catalog: rolling_fragment_plan.FragmentCatalog,
) -> dict[dataset_shard_plan.DatasetSourceId, int]:
    transition_counts_by_source = dict.fromkeys(catalog.source_ids, 0)
    for fragment in catalog.fragments:
        transition_counts_by_source[fragment.source_id] += fragment.num_transitions
    return transition_counts_by_source


def _fragment_catalog_from_prepared_sources(
    prepared_sources: Sequence[_SourceCatalogInputs],
    *,
    max_transitions_per_fragment: int,
    max_gap_frames: int,
    upsampling: _rolling_fragment_mix.RollingFragmentUpsampling
    | tuple[_rolling_fragment_mix.RollingFragmentUpsampling, ...]
    | None,
    dataset_balance: _rolling_fragment_mix.RollingFragmentDatasetBalance | None,
) -> rolling_fragment_plan.FragmentCatalog:
    """The catalog of `prepared_sources`, every top-level sub-dataset of which must hold a transition.

    With `dataset_balance`, each top-level sub-dataset's eligible starts are thinned first, so the balance is
    computed over every sub-dataset of the catalog and cannot be applied to a part of it.
    """
    logger.info("Building fragments for %d sources.", len(prepared_sources))
    if dataset_balance is not None:
        prepared_sources = _dataset_balanced_sources(dataset_balance, prepared_sources)
    inputs_by_source_id = {inputs.fragment_source.source_id: inputs for inputs in prepared_sources}
    catalog = rolling_fragment_plan.build_fragment_catalog(
        [inputs.fragment_source for inputs in prepared_sources],
        {source_id: inputs.starts_by_episode for source_id, inputs in inputs_by_source_id.items()},
        {source_id: inputs.episode_starts for source_id, inputs in inputs_by_source_id.items()},
        observation_by_source_episode={
            source_id: inputs.observations_by_episode for source_id, inputs in inputs_by_source_id.items()
        },
        payload_objects_by_source_episode={
            source_id: inputs.payload_objects_by_episode for source_id, inputs in inputs_by_source_id.items()
        },
        max_transitions_per_fragment=max_transitions_per_fragment,
        max_gap_frames=max_gap_frames,
        extra_copy_starts_by_copy_index=(
            None if upsampling is None else _upsampled_starts_by_copy_index(upsampling, prepared_sources)
        ),
    )
    empty_top_level_sources = _empty_top_level_sources(catalog.source_ids, _transitions_by_source(catalog))
    if empty_top_level_sources:
        raise ValueError(
            "Rolling fragment catalog has zero eligible transitions for configured top-level sub-datasets "
            f"{empty_top_level_sources}."
        )
    return catalog


def _build_catalog(
    mix: _rolling_fragment_mix.DatasetMix,
    *,
    client: storage.Client,
    workers: int,
    max_transitions_per_fragment: int,
    max_gap_frames: int,
) -> rolling_fragment_plan.FragmentCatalog:
    sources = dataset_shard_inventory.resolve_sources(mix)
    prepared_sources = _prepare_catalog_sources(
        sources,
        client=client,
        workers=workers,
        action_horizon=mix.action_horizon,
    )
    return _fragment_catalog_from_prepared_sources(
        prepared_sources,
        max_transitions_per_fragment=max_transitions_per_fragment,
        max_gap_frames=max_gap_frames,
        upsampling=mix.upsampling,
        dataset_balance=mix.dataset_balance,
    )


# Source fields that pin a source's storage. The source ID is the source's address and the parquet
# projection is compared as a subset, so neither is among them.
_EXTENSION_CONTRACT_FIELDS = tuple(
    field.name
    for field in dataclasses.fields(rolling_fragment_plan.FragmentSource)
    if field.name not in ("source_id", "parquet_columns")
)


def _base_catalog_source_differences(
    live_contract: rolling_fragment_plan.FragmentSource, catalog_source: rolling_fragment_plan.FragmentSource
) -> list[str]:
    """How the live contract of a catalog source departs from what the catalog's fragments were built against.

    A live projection may need fewer parquet columns than the catalog staged but never more.
    """
    differences = [
        f"source {catalog_source.source_id} {field_name}: catalog={getattr(catalog_source, field_name)!r}, "
        f"live={getattr(live_contract, field_name)!r}"
        for field_name in _EXTENSION_CONTRACT_FIELDS
        if getattr(live_contract, field_name) != getattr(catalog_source, field_name)
    ]
    unstaged_columns = sorted(set(live_contract.parquet_columns) - set(catalog_source.parquet_columns))
    if unstaged_columns:
        differences.append(
            f"source {catalog_source.source_id} parquet columns the catalog did not stage: {unstaged_columns}"
        )
    return differences


def extend_catalog(
    mix: _rolling_fragment_mix.DatasetMix,
    base_catalog: rolling_fragment_plan.FragmentCatalog,
    *,
    added_top_level_indexes: Sequence[int],
    client: storage.Client | None = None,
    workers: int = 32,
    max_transitions_per_fragment: int = 512,
    max_gap_frames: int = 50,
) -> rolling_fragment_plan.FragmentCatalog:
    """Add the top-level sub-datasets `added_top_level_indexes` of `mix` to `base_catalog`.

    The base catalog's fragments, and so their IDs, are kept as they are, without inventorying the base sources
    again. That is sound only while those sources are what the base catalog pinned, so the base sources are
    re-verified against the live data first: the fingerprints of the objects that decide eligibility and
    the parquet projection. Every difference found is reported together. The settings that
    shaped the base starts (action horizon, start stride, filters) are not recorded in a catalog, so the caller must
    extend with the config the base was built from.

    The config must resolve exactly the base catalog's sources besides those of the added sub-datasets. Each added
    sub-dataset must be new to the catalog, resolve to at least one source and hold at least one transition.
    """
    _rolling_fragment_mix.validate_rolling_fragment_frame_contract(mix.factory)
    if mix.upsampling is not None:
        raise ValueError("Catalog extension builds no upsampled copies, but the config upsamples starts.")
    if mix.dataset_balance is not None:
        raise ValueError(
            "Catalog extension keeps the base catalog's starts, but the config balances sub-datasets, which thins "
            "every sub-dataset's starts by the sizes of all of them."
        )
    current_version = rolling_fragment_plan.FragmentCatalog.version
    if base_catalog.version != current_version:
        raise ValueError(f"Base catalog has version {base_catalog.version}, not the current {current_version}.")
    added_indexes = tuple(added_top_level_indexes)
    if not added_indexes or len(set(added_indexes)) != len(added_indexes):
        raise ValueError(f"added_top_level_indexes must be non-empty and unique, got {added_indexes}.")
    if any(type(index) is not int or index < 0 for index in added_indexes):
        raise ValueError(f"added_top_level_indexes must be non-negative integers, got {added_indexes}.")
    if type(workers) is not int or workers <= 0:
        raise ValueError("workers must be positive.")

    sources = dataset_shard_inventory.resolve_sources(mix)
    base_top_level_indexes = frozenset(source_id[0] for source_id in base_catalog.source_ids)
    if already_in_catalog := sorted(base_top_level_indexes.intersection(added_indexes)):
        raise ValueError(f"Top-level sub-datasets {already_in_catalog} are already in the base catalog.")
    added_sources = tuple(source for source in sources if source.source_id[0] in added_indexes)
    kept_sources = tuple(source for source in sources if source.source_id[0] not in added_indexes)
    if without_sources := sorted(set(added_indexes) - {source.source_id[0] for source in added_sources}):
        raise ValueError(f"Added top-level sub-datasets {without_sources} resolve no sources.")
    catalog_sources = rolling_fragment_plan.source_by_id(base_catalog)
    kept_source_ids = {source.source_id for source in kept_sources}
    if kept_source_ids != set(catalog_sources):
        raise ValueError(
            "Catalog/config source mismatch outside the added sub-datasets: "
            f"missing={sorted(set(catalog_sources) - kept_source_ids)}, "
            f"unknown={sorted(kept_source_ids - set(catalog_sources))}."
        )

    action_horizon = mix.action_horizon
    owns_client = client is None
    if client is None:
        client = gcs_download.pooled_storage_client(workers)
    assert client is not None
    try:
        validate_catalog_source_fingerprints(
            mix, base_catalog, client=client, workers=workers, top_level_indexes=base_top_level_indexes
        )

        def live_contract(
            source: dataset_shard_inventory.ResolvedDatasetSource,
        ) -> rolling_fragment_plan.FragmentSource:
            return fragment_source_contract(
                source,
                source_fingerprint=catalog_sources[source.source_id].source_fingerprint,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            live_contracts = tuple(executor.map(live_contract, kept_sources))
        differences = [
            difference
            for source, contract in zip(kept_sources, live_contracts, strict=True)
            for difference in _base_catalog_source_differences(contract, catalog_sources[source.source_id])
        ]
        if differences:
            raise ValueError(
                f"The live base sources differ from the {len(base_catalog.sources)} sources the base catalog "
                "pinned:\n" + "\n".join(differences)
            )

        added_catalog = _fragment_catalog_from_prepared_sources(
            _prepare_catalog_sources(
                added_sources,
                client=client,
                workers=workers,
                action_horizon=action_horizon,
            ),
            max_transitions_per_fragment=max_transitions_per_fragment,
            max_gap_frames=max_gap_frames,
            upsampling=None,
            dataset_balance=None,
        )
    finally:
        if owns_client:
            client.close()

    extended = rolling_fragment_plan.create_fragment_catalog(
        sorted((*base_catalog.sources, *added_catalog.sources), key=lambda source: source.source_id),
        (*base_catalog.fragments, *added_catalog.fragments),
    )
    _validate_extension_preserves_base(base_catalog, added_catalog, extended)
    return extended


def _validate_extension_preserves_base(
    base_catalog: rolling_fragment_plan.FragmentCatalog,
    added_catalog: rolling_fragment_plan.FragmentCatalog,
    extended: rolling_fragment_plan.FragmentCatalog,
) -> None:
    """Check that `extended` holds every base fragment unchanged, with the base's per-source counts and totals."""
    extended_fragments = rolling_fragment_plan.fragment_by_id(extended)
    changed = [
        fragment.fragment_id
        for fragment in base_catalog.fragments
        if extended_fragments.get(fragment.fragment_id) != fragment
    ]
    if changed:
        raise ValueError(f"The extended catalog lost or altered {len(changed)} base fragments, e.g. {changed[:3]}.")
    if extended.total_transitions != base_catalog.total_transitions + added_catalog.total_transitions:
        raise ValueError(
            f"The extended catalog holds {extended.total_transitions} transitions, not the base's "
            f"{base_catalog.total_transitions} plus the added {added_catalog.total_transitions}."
        )
    extended_counts = _transitions_by_source(extended)
    for source_id, base_count in _transitions_by_source(base_catalog).items():
        if extended_counts[source_id] != base_count:
            raise ValueError(
                f"Source {source_id} has {extended_counts[source_id]} transitions in the extended catalog, "
                f"not the base's {base_count}."
            )
