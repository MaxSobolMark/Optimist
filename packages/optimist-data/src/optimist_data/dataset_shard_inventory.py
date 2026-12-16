"""Resolve configured LeRobot sources into normalized shard inventories."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import concurrent.futures
import dataclasses
import hashlib
import json
import logging
import os
import pathlib
import re
from typing import TYPE_CHECKING, Protocol

from etils import epath
from google.cloud import storage

from optimist_core import gcs_download
from optimist_core import image_view_config
from optimist_data import camera_layout
from optimist_data import data_config as _config_core
from optimist_data import dataset_shard_plan
from optimist_data import gcs_mirror
from optimist_data import lerobot_rl_dataset
from optimist_data import shard_eligibility
from optimist_data.lerobot_dataset_gcs_utils import lerobot_major_version
from optimist_data.lerobot_dataset_gcs_utils import read_v3_episode_file_keys
from optimist_data.rolling_fragments import mix as _rolling_fragment_mix

if TYPE_CHECKING:
    from optimist_data.lerobot_training_dataset import FastLeRobotDatasetMetadata

_V2_EPISODE_FILE_RE = re.compile(r"episode_(\d{6})\.")
_CHUNK_FILE_RE = re.compile(r"chunk-(\d+)/file-(\d+)\.")
_COMPOSITE_VARIANT_RE = re.compile(r"^(composite_\d+x\d+)/chunk-\d+/file-\d+\.")

logger = logging.getLogger(__name__)


class _HashWriter(Protocol):
    def update(self, data: bytes) -> None: ...


@dataclasses.dataclass(frozen=True)
class ResolvedDatasetSource:
    """One configured dataset occurrence and the inputs needed to inventory it.

    ``source_id`` is the occurrence's index path in the resolved config and matches the
    path used by the loader: ``(spec_index,)`` for flat configs and
    ``(sub_config_index, spec_index)`` for joint configs.
    """

    source_id: dataset_shard_plan.DatasetSourceId
    data_config: _config_core.DataConfig
    spec: lerobot_rl_dataset.LeRobotDatasetSpec
    image_views: tuple[image_view_config.ImageViewConfig, ...]


@dataclasses.dataclass(frozen=True)
class _EligibilitySourceInventory:
    """Objects affecting transition eligibility and their canonical source fingerprint."""

    metadata_objects: tuple[gcs_download.GcsObjectRef, ...]
    data_objects: tuple[gcs_download.GcsObjectRef, ...]
    fingerprint: str


def _effective_image_views(data_config: _config_core.DataConfig) -> tuple[image_view_config.ImageViewConfig, ...]:
    """Return the views that determine required video payloads for this data config."""
    return tuple(data_config.image_views)


def positional_episode_frame_ranges(
    source: ResolvedDatasetSource, *, metadata: FastLeRobotDatasetMetadata | None = None
) -> tuple[tuple[int, int], ...]:
    """Return the live loader's contiguous repository-local ranges by positional episode.

    Native episode IDs are sorted, their lengths are accumulated from frame zero, and the result is
    truncated to ``max_num_demos`` when configured. This is the shared v2/v3 coordinate system used
    by eligibility sidecars and runtime global frame indices. ``metadata``, when given, must be loaded
    for ``source.spec.repo_id`` at ``source.spec.root`` (only its ``episodes`` are read); otherwise it
    is loaded here.
    """
    spec = source.spec
    if spec.root is None:
        raise ValueError(f"Spec {spec.repo_id!r} has no source root.")
    if metadata is None:
        from optimist_data.lerobot_training_dataset import FastLeRobotDatasetMetadata

        metadata = FastLeRobotDatasetMetadata(
            spec.repo_id,
            os.path.expanduser(spec.root),
            select_video_keys=(),
        )
    ranges = []
    next_start = 0
    for episode_index in sorted(metadata.episodes):
        length = metadata.episodes[episode_index]["length"]
        if type(length) is not int or length <= 0:
            raise ValueError(f"Episode {episode_index} of {spec.repo_id!r} has invalid length {length!r}.")
        episode_start = next_start
        next_start += length
        ranges.append((episode_start, next_start))
    max_num_demos = getattr(source.data_config, "max_num_demos", None)
    return tuple(ranges if max_num_demos is None else ranges[:max_num_demos])


def _resolved_camera_layout(
    source: ResolvedDatasetSource,
    view: image_view_config.ImageViewConfig,
) -> tuple[str, str, str]:
    """Resolve the camera triple through the same source-specific rule as the live loader."""
    if source.data_config.lerobot_dataset_class != "robocoin":
        return view.camera_layout
    if source.spec.root is None:
        raise ValueError(f"RoboCOIN spec {source.spec.repo_id!r} has no source root.")
    info_path = epath.Path(os.path.expanduser(source.spec.root)) / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    layout = camera_layout.resolve_camera_layout_from_features(info.get("features", {}))
    if layout is None:
        raise ValueError(f"RoboCOIN source {source.spec.repo_id!r} has no resolvable camera layout in {info_path}.")
    return layout


def _recorded_cameras(source: ResolvedDatasetSource, view: image_view_config.ImageViewConfig) -> tuple[str, ...]:
    """The view's cameras that have videos, in tile order: its resolved layout without the absent slots."""
    return image_view_config.present_cameras(_resolved_camera_layout(source, view))


def resolve_sources(mix: _rolling_fragment_mix.DatasetMix) -> tuple[ResolvedDatasetSource, ...]:
    """Resolve the mix's data config into ordered, occurrence-addressed sources."""
    data_config = mix.data_config

    if data_config.lerobot_dataset_class == "joint":
        if data_config.lerobot_sub_data_configs is None:
            raise ValueError(f"Config {mix.name!r}: joint data config has no sub-configs.")
        sources: list[ResolvedDatasetSource] = []
        for sub_index, sub_config in enumerate(data_config.lerobot_sub_data_configs):
            if sub_config.lerobot_datasets is None:
                raise ValueError(f"Config {mix.name!r}: joint sub-config {sub_index} has no datasets.")
            for spec_index, spec in enumerate(sub_config.lerobot_datasets):
                sources.append(
                    ResolvedDatasetSource(
                        source_id=(sub_index, spec_index),
                        data_config=sub_config,
                        spec=spec,
                        image_views=_effective_image_views(sub_config),
                    )
                )
        return tuple(sources)

    if data_config.lerobot_datasets is None:
        raise TypeError(
            f"Config {mix.name!r} resolved no LeRobot datasets; rolling-fragment planning only supports "
            "LeRobot RL data configs."
        )
    return tuple(
        ResolvedDatasetSource(
            source_id=(spec_index,),
            data_config=data_config,
            spec=spec,
            image_views=_effective_image_views(data_config),
        )
        for spec_index, spec in enumerate(data_config.lerobot_datasets)
    )


def _list_objects(client: storage.Client, root: str, suffix: str = "") -> tuple[gcs_download.GcsObjectRef, ...]:
    """List non-directory objects below a configured subtree and pin each listed generation."""
    bucket_name, prefix = gcs_mirror.parse_gcs_path(root)
    full_prefix = "/".join(part for part in (prefix, suffix.strip("/")) if part)
    blobs = client.bucket(bucket_name).list_blobs(prefix=f"{full_prefix.rstrip('/')}/")
    return tuple(gcs_download.GcsObjectRef.from_blob(blob) for blob in blobs if not (blob.name or "").endswith("/"))


def _eligibility_source_inventory(
    client: storage.Client,
    source: ResolvedDatasetSource,
) -> _EligibilitySourceInventory:
    """List and fingerprint source objects that can change transition eligibility."""
    spec = source.spec
    if spec.root is None:
        raise ValueError(f"Spec {spec.repo_id!r} has no source root.")
    metadata_objects = (
        *_list_objects(client, spec.root, "meta"),
        *_list_objects(client, spec.root, "annotations"),
    )
    data_objects = _list_objects(client, spec.root, "data")
    fingerprint_objects = (*metadata_objects, *data_objects)
    canonical_objects = sorted(
        (
            object_ref.bucket,
            object_ref.object_name,
            object_ref.generation,
            object_ref.size_bytes,
        )
        for object_ref in fingerprint_objects
    )
    fingerprint = hashlib.sha256(
        json.dumps(canonical_objects, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()
    return _EligibilitySourceInventory(
        metadata_objects=metadata_objects,
        data_objects=data_objects,
        fingerprint=fingerprint,
    )


def _update_local_file_contents(
    digest: _HashWriter,
    root: pathlib.Path,
    relative_path: pathlib.Path,
) -> None:
    path = root / relative_path
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Eligibility fingerprint requires a regular file, got {path}.")
    digest.update(json.dumps(["contents", relative_path.as_posix(), path.stat().st_size]).encode())
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)


def _local_eligibility_source_fingerprint(source: ResolvedDatasetSource) -> str:
    """Hash local source contents exactly."""
    spec = source.spec
    assert spec.root is not None
    source_root = pathlib.Path(os.path.expanduser(spec.root))
    digest = hashlib.sha256(b"rolling-fragment-local-eligibility-v1\0")
    for subtree_name, required in (("meta", True), ("annotations", False), ("data", True)):
        subtree = source_root / subtree_name
        if not subtree.exists() and not required:
            continue
        if not subtree.is_dir():
            raise FileNotFoundError(f"Eligibility fingerprint requires directory {subtree}.")
        for path in sorted(subtree.rglob("*")):
            if path.is_file():
                _update_local_file_contents(digest, source_root, path.relative_to(source_root))

    return digest.hexdigest()


def eligibility_source_fingerprint(client: storage.Client | None, source: ResolvedDatasetSource) -> str:
    """Hash source inputs by immutable GCS refs or exact local-file identity."""
    if source.spec.root is None:
        raise ValueError(f"Spec {source.spec.repo_id!r} has no source root.")
    if not source.spec.root.startswith("gs://"):
        return _local_eligibility_source_fingerprint(source)
    owns_client = client is None
    if client is None:
        client = gcs_download.pooled_storage_client(8)
    try:
        return _eligibility_source_inventory(client, source).fingerprint
    finally:
        if owns_client:
            client.close()


def _relative_name(root: str, object_name: str) -> str:
    """Validate containment and expose the root-relative name used by layout parsers."""
    _, prefix = gcs_mirror.parse_gcs_path(root)
    relative_prefix = f"{prefix}/" if prefix else ""
    if not object_name.startswith(relative_prefix):
        raise ValueError(f"Object {object_name!r} is not below configured root {root!r}.")
    return object_name[len(relative_prefix) :]


def _chunk_file_key(object_name: str) -> tuple[int, int] | None:
    """Extract the packed-file identity shared by metadata routes and object paths."""
    match = _CHUNK_FILE_RE.search(object_name)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _retained_episode_positions(
    spec: lerobot_rl_dataset.LeRobotDatasetSpec,
    num_episodes: int,
    eligible_episodes: frozenset[int] | None,
) -> tuple[int, ...]:
    """Intersect the spec allowlist and eligibility filter in positional-episode space.

    Retained positions outside the source metadata's episode range are rejected before
    ownership assignment.
    """
    retained = set(range(num_episodes)) if spec.keep_episode_indices is None else set(spec.keep_episode_indices)
    if eligible_episodes is not None:
        retained &= eligible_episodes
    out_of_bounds = sorted(position for position in retained if not 0 <= position < num_episodes)
    if out_of_bounds:
        raise ValueError(
            f"Spec {spec.repo_id!r} retains episode positions outside [0, {num_episodes}): {out_of_bounds[:10]}"
        )
    return tuple(sorted(retained))


def _ownership_groups_v2(
    retained_positions: tuple[int, ...],
    *,
    eligibility_applied: bool,
) -> tuple[dataset_shard_plan.OwnershipGroup, ...]:
    """Construct v2 ownership groups with the established shard-assignment hash inputs.

    Unfiltered ownership is keyed by episode position. Eligibility-filtered ownership
    uses dense retained ranks so sparse filters remain distributed across shards.
    """
    return tuple(
        dataset_shard_plan.OwnershipGroup(
            assignment_index=retained_rank if eligibility_applied else episode_position,
            episode_positions=(episode_position,),
        )
        for retained_rank, episode_position in enumerate(retained_positions)
    )


def _ownership_groups_v3(
    retained_positions: tuple[int, ...],
    ownership_file_key_by_episode_position: Mapping[int, tuple[int, int]],
) -> tuple[dataset_shard_plan.OwnershipGroup, ...]:
    """Keep retained episodes sharing the selected packed file in one ownership group.

    Assigning sorted retained file keys, rather than individual episodes, prevents a
    selected ownership-stream file from being split across materialized fragments.
    """
    missing = set(retained_positions) - ownership_file_key_by_episode_position.keys()
    if missing:
        raise KeyError(f"Missing v3 ownership routing for positional episodes {sorted(missing)[:10]}.")
    retained_positions_by_file_key: dict[tuple[int, int], list[int]] = {}
    for position in retained_positions:
        retained_positions_by_file_key.setdefault(ownership_file_key_by_episode_position[position], []).append(position)
    return tuple(
        dataset_shard_plan.OwnershipGroup(
            assignment_index=assignment_index,
            episode_positions=tuple(retained_positions_by_file_key[file_key]),
        )
        for assignment_index, file_key in enumerate(sorted(retained_positions_by_file_key))
    )


def _videos_of_metadata_episodes(
    video_objects: Sequence[gcs_download.GcsObjectRef], sorted_field_indices: Sequence[int]
) -> tuple[gcs_download.GcsObjectRef, ...]:
    """Drop raw v2 camera videos of episodes absent from ``sorted_field_indices``.

    ``sorted_field_indices`` are the native ``episode_index`` values ``meta/`` lists. Raw camera trees
    can keep the videos of episodes later dropped from ``meta/`` (RoboCOIN's ``Cobot_Magic_close_button``
    has ``episode_000060.mp4`` per camera but no episode 60). The loader never reads them; composites,
    encoded from the metadata, never have them. Raises ValueError for an object name without an
    ``episode_NNNNNN.`` component.
    """
    metadata_episode_indices = frozenset(sorted_field_indices)
    kept = []
    for object_ref in video_objects:
        match = _V2_EPISODE_FILE_RE.search(object_ref.object_name)
        if match is None:
            raise ValueError(f"Unrecognized v2 video object name: {object_ref.object_name!r}")
        if int(match.group(1)) in metadata_episode_indices:
            kept.append(object_ref)
    return tuple(kept)


def _route_v2_objects(
    objects: Iterable[gcs_download.GcsObjectRef],
    sorted_field_indices: Sequence[int],
    *,
    description: str,
) -> tuple[dataset_shard_plan.EpisodeRoutedObject, ...]:
    """Translate v2 filenames' native episode indices into positional episode routes.

    The translation is required for datasets with gaps in native ``episode_index``
    values because shard selections use ranks in the sorted episode list.
    """
    position_by_field_index = {field_index: position for position, field_index in enumerate(sorted_field_indices)}
    routed: list[dataset_shard_plan.EpisodeRoutedObject] = []
    for object_ref in objects:
        match = _V2_EPISODE_FILE_RE.search(object_ref.object_name)
        if match is None:
            raise ValueError(f"Unrecognized v2 {description} object name: {object_ref.object_name!r}")
        field_index = int(match.group(1))
        if field_index not in position_by_field_index:
            raise ValueError(
                f"V2 {description} object {object_ref.object_name!r} names unknown episode_index {field_index}."
            )
        routed.append(
            dataset_shard_plan.EpisodeRoutedObject(
                object_ref=object_ref,
                required_episode_positions=(position_by_field_index[field_index],),
            )
        )
    return tuple(routed)


def _route_packed_objects(
    objects: Iterable[gcs_download.GcsObjectRef],
    file_key_by_episode_position: Mapping[int, tuple[int, int]],
    *,
    description: str,
    keep_episode_indices: Sequence[int] | None = None,
) -> tuple[dataset_shard_plan.EpisodeRoutedObject, ...]:
    """Route each packed object to every episode assigned to its metadata file key.

    Data and video streams may be packed independently, so the planner needs the full
    episode set for each object rather than a single ownership route. A partial mirror may
    omit files used only by episodes outside the explicit selection. Sampling eligibility
    must never hide missing files for episodes inside it.
    """
    episode_positions_by_file_key: dict[tuple[int, int], list[int]] = {}
    for episode_position, file_key in file_key_by_episode_position.items():
        episode_positions_by_file_key.setdefault(file_key, []).append(episode_position)
    episodes_by_file = {
        file_key: tuple(sorted(episode_positions))
        for file_key, episode_positions in episode_positions_by_file_key.items()
    }
    routed: list[dataset_shard_plan.EpisodeRoutedObject] = []
    listed_file_keys: set[tuple[int, int]] = set()
    for object_ref in objects:
        file_key = _chunk_file_key(object_ref.object_name)
        if file_key is None:
            raise ValueError(f"Unrecognized packed {description} object name: {object_ref.object_name!r}")
        if file_key not in episodes_by_file:
            raise ValueError(f"Packed {description} object {object_ref.object_name!r} has no episode routing.")
        listed_file_keys.add(file_key)
        routed.append(
            dataset_shard_plan.EpisodeRoutedObject(
                object_ref=object_ref,
                required_episode_positions=episodes_by_file[file_key],
            )
        )
    if keep_episode_indices is None:
        required_file_keys = set(episodes_by_file)
    else:
        required_file_keys = set()
        for position in keep_episode_indices:
            if type(position) is not int or position < 0 or position not in file_key_by_episode_position:
                raise ValueError(f"Packed {description} has no routing for requested episode position {position!r}.")
            required_file_keys.add(file_key_by_episode_position[position])
    missing_file_keys = required_file_keys - listed_file_keys
    if missing_file_keys:
        raise FileNotFoundError(
            f"Packed {description} is missing objects for file keys {sorted(missing_file_keys)[:10]}."
        )
    return tuple(routed)


def _composite_camera_by_variant(source: ResolvedDatasetSource) -> dict[str, str]:
    """Select the configured camera route mirrored by each required composite geometry.

    V3 composites reuse the first layout camera's packed-file coordinates. Two views
    cannot share one geometry path while requiring different first layout cameras.
    """
    camera_by_variant: dict[str, str] = {}
    for view in source.image_views:
        variant = f"composite_{view.composite_height}x{view.composite_width}"
        camera = _resolved_camera_layout(source, view)[0]
        previous = camera_by_variant.get(variant)
        if previous is not None and previous != camera:
            raise ValueError(
                f"Composite variant {variant!r} for {source.spec.repo_id!r} uses both {previous!r} and {camera!r}."
            )
        camera_by_variant[variant] = camera
    return camera_by_variant


def _objects_in_required_directories(
    objects: Iterable[gcs_download.GcsObjectRef],
    root: str,
    label_by_directory: Mapping[str, str],
    *,
    missing_description: str,
    repo_id: str,
) -> tuple[gcs_download.GcsObjectRef, ...]:
    """Keep the objects whose path below ``root`` has a directory named in ``label_by_directory``.

    Raises FileNotFoundError naming the labels of required directories that no object lies in, as
    ``V2 source <repo_id> has no <missing_description> [labels]``.
    """
    kept = []
    present_labels = set()
    for object_ref in objects:
        directories = label_by_directory.keys() & set(_relative_name(root, object_ref.object_name).split("/"))
        if directories:
            kept.append(object_ref)
            present_labels.update(label_by_directory[directory] for directory in directories)
    missing_labels = sorted(set(label_by_directory.values()) - present_labels)
    if missing_labels:
        raise FileNotFoundError(f"V2 source {repo_id!r} has no {missing_description} {missing_labels}.")
    return tuple(kept)


def _list_video_objects(
    client: storage.Client,
    source: ResolvedDatasetSource,
    *,
    is_v3: bool,
) -> tuple[gcs_download.GcsObjectRef, ...]:
    """List the video objects the source's active views need.

    Composite sources list their required ``composite_<H>x<W>`` variants. Raw-camera sources list the
    configured cameras' videos: v3 by the ``videos/observation.images.<cam>`` prefix, v2 by an
    ``observation.images.<cam>`` directory anywhere below ``videos/``. Raises FileNotFoundError when a
    required camera or composite variant has no objects. This isolates discovery from episode routing.
    """
    spec = source.spec
    if spec.root is None:
        raise ValueError(f"Spec {spec.repo_id!r} has no source root.")
    # Empty configured views retain the legacy all-video discovery path.
    if is_v3 and spec.composite_videos_dir is not None:
        objects = tuple(
            object_ref
            for variant in _composite_camera_by_variant(source)
            for object_ref in _list_objects(client, spec.composite_videos_dir, variant)
        )
    elif is_v3:
        required_cameras = tuple(
            sorted({camera for view in source.image_views for camera in _recorded_cameras(source, view)})
        )
        if required_cameras:
            objects_by_camera = {
                camera: _list_objects(client, spec.root, f"videos/observation.images.{camera}")
                for camera in required_cameras
            }
            missing_cameras = [camera for camera, objects in objects_by_camera.items() if not objects]
            if missing_cameras:
                raise FileNotFoundError(
                    f"V3 source {spec.repo_id!r} has no video objects for configured cameras {missing_cameras}."
                )
            objects = tuple(object_ref for camera in required_cameras for object_ref in objects_by_camera[camera])
        else:
            objects = _list_objects(client, spec.root, "videos")
    elif spec.composite_videos_dir is not None:
        objects = _objects_in_required_directories(
            _list_objects(client, spec.composite_videos_dir),
            spec.composite_videos_dir,
            {variant: variant for variant in _composite_camera_by_variant(source)},
            missing_description="composite objects for variants",
            repo_id=spec.repo_id,
        )
    elif source.image_views:
        required_cameras = tuple(
            sorted({camera for view in source.image_views for camera in _recorded_cameras(source, view)})
        )
        # v2.1 nests each camera directory inside its chunk (`videos/chunk-NNN/observation.images.<cam>/`),
        # so the cameras are matched by path segment below `videos/` rather than by prefix.
        objects = _objects_in_required_directories(
            _list_objects(client, spec.root, "videos"),
            spec.root,
            {f"observation.images.{camera}": camera for camera in required_cameras},
            missing_description="video objects for configured cameras",
            repo_id=spec.repo_id,
        )
    else:
        objects = _list_objects(client, spec.root, "videos")

    if spec.composite_videos_dir is not None and not objects:
        raise FileNotFoundError(
            f"Spec {spec.repo_id!r} requires composites but none exist under {spec.composite_videos_dir}."
        )
    return objects


def _v3_ownership_file_keys(
    source: ResolvedDatasetSource,
    data_file_key_by_episode_position: Mapping[int, tuple[int, int]],
    video_objects: tuple[gcs_download.GcsObjectRef, ...],
) -> Mapping[int, tuple[int, int]]:
    """Return positional episode-to-file keys for the stream that defines v3 ownership.

    Grouping on the first active view's first recorded camera avoids splitting that
    stream's files; independently packed streams are routed separately and may be
    replicated. Without an active view, data routes are used when no videos are listed;
    otherwise the first listed raw-video stream defines ownership.
    """
    canonical_camera = _recorded_cameras(source, source.image_views[0])[0] if source.image_views else None
    if canonical_camera is not None:
        assert source.spec.root is not None
        return read_v3_episode_file_keys(
            os.path.expanduser(source.spec.root),
            kind="video",
            video_camera=canonical_camera,
        )
    if not video_objects:
        return data_file_key_by_episode_position
    if source.spec.composite_videos_dir is not None:
        raise ValueError(f"V3 composite source {source.spec.repo_id!r} has no canonical camera.")
    assert source.spec.root is not None
    first_relative_name = _relative_name(source.spec.root, video_objects[0].object_name)
    video_key = first_relative_name.split("/")[1]
    canonical_camera = video_key.removeprefix("observation.images.")
    return read_v3_episode_file_keys(
        os.path.expanduser(source.spec.root),
        kind="video",
        video_camera=canonical_camera,
    )


def _route_v3_raw_videos(
    source: ResolvedDatasetSource,
    objects: tuple[gcs_download.GcsObjectRef, ...],
) -> tuple[dataset_shard_plan.EpisodeRoutedObject, ...]:
    """Route independently packed v3 raw-camera streams through their metadata maps.

    Files that no episode in ``meta/`` points to are dropped first (`_packed_videos_of_metadata_episodes`).
    """
    spec = source.spec
    if spec.root is None:
        raise ValueError(f"Spec {spec.repo_id!r} has no source root.")
    routed: list[dataset_shard_plan.EpisodeRoutedObject] = []
    objects_by_video_key: dict[str, list[gcs_download.GcsObjectRef]] = {}
    for object_ref in objects:
        relative_name = _relative_name(spec.root, object_ref.object_name)
        parts = relative_name.split("/")
        if len(parts) < 4 or parts[0] != "videos" or _chunk_file_key(relative_name) is None:
            raise ValueError(f"Unrecognized v3 video object name: {object_ref.object_name!r}")
        objects_by_video_key.setdefault(parts[1], []).append(object_ref)
    for video_key, stream_objects in objects_by_video_key.items():
        prefix = "observation.images."
        if not video_key.startswith(prefix):
            raise ValueError(f"Unsupported v3 video stream {video_key!r} in {spec.repo_id!r}.")
        camera = video_key[len(prefix) :]
        file_key_by_episode_position = read_v3_episode_file_keys(
            os.path.expanduser(spec.root), kind="video", video_camera=camera
        )
        referenced_stream_objects = _packed_videos_of_metadata_episodes(stream_objects, file_key_by_episode_position)
        routed.extend(
            _route_packed_objects(
                referenced_stream_objects,
                file_key_by_episode_position,
                description=f"video stream {video_key}",
                keep_episode_indices=spec.keep_episode_indices,
            )
        )
    return tuple(routed)


def _packed_videos_of_metadata_episodes(
    video_objects: Sequence[gcs_download.GcsObjectRef], file_key_by_episode_position: Mapping[int, tuple[int, int]]
) -> tuple[gcs_download.GcsObjectRef, ...]:
    """Drop packed v3 camera files that no episode in ``meta/`` points to.

    The v3 counterpart of `_videos_of_metadata_episodes`. ``file_key_by_episode_position`` is the stream's
    ``(chunk_index, file_index)`` per positional episode. A packed camera stream can keep files that no listed episode
    points to (no episode of DROID's copy points to 235 of the 2,403 files of its head camera stream); the loader never
    reads them. Files the episodes point to but the listing lacks are left for `_route_packed_objects` to reject.
    Raises ValueError for an object name without a ``chunk-NNN/file-NNN.`` component.
    """
    referenced_file_keys = frozenset(file_key_by_episode_position.values())
    kept = []
    for object_ref in video_objects:
        file_key = _chunk_file_key(object_ref.object_name)
        if file_key is None:
            raise ValueError(f"Unrecognized packed video object name: {object_ref.object_name!r}")
        if file_key in referenced_file_keys:
            kept.append(object_ref)
    return tuple(kept)


def _route_v3_composite_videos(
    source: ResolvedDatasetSource,
    objects: tuple[gcs_download.GcsObjectRef, ...],
) -> tuple[dataset_shard_plan.EpisodeRoutedObject, ...]:
    """Route independently packed v3 composite variants through their camera metadata maps."""
    spec = source.spec
    assert spec.root is not None
    assert spec.composite_videos_dir is not None

    camera_by_variant = _composite_camera_by_variant(source)
    if not camera_by_variant:
        raise ValueError(f"Spec {spec.repo_id!r} configures composite videos but has no image-view geometry.")
    objects_by_variant: dict[str, list[gcs_download.GcsObjectRef]] = {}
    for object_ref in objects:
        relative_name = _relative_name(spec.composite_videos_dir, object_ref.object_name)
        match = _COMPOSITE_VARIANT_RE.match(relative_name)
        if match is None:
            raise ValueError(f"Unrecognized v3 composite object name: {object_ref.object_name!r}")
        variant = match.group(1)
        if variant not in camera_by_variant:
            raise ValueError(f"Composite object {object_ref.object_name!r} is not required by the active views.")
        objects_by_variant.setdefault(variant, []).append(object_ref)

    routed: list[dataset_shard_plan.EpisodeRoutedObject] = []
    for variant, camera in camera_by_variant.items():
        stream_objects = objects_by_variant.get(variant, [])
        if not stream_objects:
            raise FileNotFoundError(
                f"Configured composite variant {variant!r} for {spec.repo_id!r} has no GCS objects under "
                f"{spec.composite_videos_dir}."
            )
        file_key_by_episode_position = read_v3_episode_file_keys(
            os.path.expanduser(spec.root), kind="video", video_camera=camera
        )
        routed.extend(
            _route_packed_objects(
                stream_objects,
                file_key_by_episode_position,
                description=f"composite variant {variant}",
                keep_episode_indices=spec.keep_episode_indices,
            )
        )
    return tuple(routed)


def _route_v3_videos(
    source: ResolvedDatasetSource,
    objects: tuple[gcs_download.GcsObjectRef, ...],
) -> tuple[dataset_shard_plan.EpisodeRoutedObject, ...]:
    """Route v3 raw cameras or composites without assuming shared packed-file boundaries."""
    if source.spec.composite_videos_dir is None:
        return _route_v3_raw_videos(source, objects)
    return _route_v3_composite_videos(source, objects)


def _deduplicate_routed_objects(
    objects: Iterable[dataset_shard_plan.EpisodeRoutedObject],
) -> tuple[dataset_shard_plan.EpisodeRoutedObject, ...]:
    """Merge repeated object discoveries while preserving the union of episode routes.

    Overlapping views or streams may identify the same immutable object; emitting one
    route prevents duplicate plan entries without losing any shard that needs it.
    """
    routes_by_object: dict[gcs_download.GcsObjectRef, set[int]] = {}
    for routed_object in objects:
        routes_by_object.setdefault(routed_object.object_ref, set()).update(routed_object.required_episode_positions)
    return tuple(
        dataset_shard_plan.EpisodeRoutedObject(
            object_ref=object_ref,
            required_episode_positions=tuple(sorted(routes_by_object[object_ref])),
        )
        for object_ref in sorted(routes_by_object, key=lambda ref: ref.object_name)
    )


def inventory_source(
    client: storage.Client,
    source: ResolvedDatasetSource,
    *,
    action_horizon: int,
    apply_eligibility: bool = True,
) -> dataset_shard_plan.DatasetShardInventory:
    """Inventory and normalize one resolved dataset source.

    ``action_horizon`` is the loader horizon the eligibility sidecars were computed under.
    ``apply_eligibility=False`` skips the sampling-eligibility sidecar and retains every
    episode selected by the spec. Callers that supply their own trusted transition set,
    such as legacy catalog migration, use this mode.
    """
    spec = source.spec
    if spec.root is None:
        raise ValueError(f"Spec {spec.repo_id!r} has no source root.")
    root = os.path.expanduser(spec.root)
    num_episodes = lerobot_rl_dataset.read_num_episodes(root)
    if num_episodes is None:
        raise FileNotFoundError(f"Spec {spec.repo_id!r} has no readable episode metadata.")
    eligibility_inventory = _eligibility_source_inventory(client, source)
    eligible_episodes = (
        shard_eligibility.eligible_episodes(
            source.data_config,
            source.source_id,
            spec.repo_id,
            positional_episode_frame_ranges(source),
            action_horizon=action_horizon,
            source_fingerprint=eligibility_inventory.fingerprint,
        )
        if apply_eligibility
        else None
    )
    retained_positions = _retained_episode_positions(spec, num_episodes, eligible_episodes)
    info_path = epath.Path(root) / "meta" / "info.json"
    is_v3 = lerobot_major_version(json.loads(info_path.read_text())) >= 3

    metadata_objects = eligibility_inventory.metadata_objects
    data_objects = eligibility_inventory.data_objects
    video_objects = _list_video_objects(client, source, is_v3=is_v3)

    resident_objects: list[gcs_download.GcsObjectRef] = list(metadata_objects)
    routed_objects: list[dataset_shard_plan.EpisodeRoutedObject] = []
    if is_v3:
        data_file_key_by_episode_position = read_v3_episode_file_keys(root, kind="data")
        routed_objects.extend(
            _route_packed_objects(
                data_objects,
                data_file_key_by_episode_position,
                description="data",
                keep_episode_indices=spec.keep_episode_indices,
            )
        )
        if source.image_views and not video_objects:
            raise FileNotFoundError(f"V3 source {spec.repo_id!r} has active image views but no video objects.")
        routed_objects.extend(_route_v3_videos(source, video_objects))
        ownership_file_key_by_episode_position = _v3_ownership_file_keys(
            source,
            data_file_key_by_episode_position,
            video_objects,
        )
        ownership_groups = _ownership_groups_v3(retained_positions, ownership_file_key_by_episode_position)
    else:
        sorted_field_indices = tuple(lerobot_rl_dataset.read_sorted_episode_indices(root))
        if len(sorted_field_indices) != num_episodes:
            raise ValueError(
                f"Spec {spec.repo_id!r} reports {num_episodes} episodes but has "
                f"{len(sorted_field_indices)} sorted episode indices."
            )
        routed_objects.extend(_route_v2_objects(data_objects, sorted_field_indices, description="data"))
        if spec.composite_videos_dir is None:
            video_objects = _videos_of_metadata_episodes(video_objects, sorted_field_indices)
        routed_objects.extend(_route_v2_objects(video_objects, sorted_field_indices, description="video"))
        ownership_groups = _ownership_groups_v2(
            retained_positions,
            eligibility_applied=eligible_episodes is not None,
        )

    return dataset_shard_plan.DatasetShardInventory(
        source_id=source.source_id,
        repo_id=spec.repo_id,
        num_episodes=num_episodes,
        ownership_groups=ownership_groups,
        resident_objects=dataset_shard_plan.deduplicate_objects(resident_objects),
        episode_objects=_deduplicate_routed_objects(routed_objects),
        source_fingerprint=eligibility_inventory.fingerprint,
    )


def build_object_inventory(
    mix: _rolling_fragment_mix.DatasetMix,
    *,
    action_horizon: int,
    client: storage.Client | None = None,
    workers: int = 32,
    apply_eligibility: bool = True,
) -> tuple[dataset_shard_plan.DatasetShardInventory, ...]:
    """Inventory every configured source in resolved-config order.

    The result is one-to-one with :func:`resolve_sources`; each occurrence path matches
    the loader's traversal. Listed object sizes and generations are fixed in the returned
    inventory so candidate shard plans require no further cloud reads. Eligibility is
    applied by default; callers that supply their own trusted transition set may disable it.
    When ``client`` is omitted, this function creates and closes one pooled client; a
    supplied client remains owned by the caller. ``workers`` bounds both that client's
    connection pool and concurrent source inventories.
    """
    if workers <= 0:
        raise ValueError("workers must be positive.")
    sources = resolve_sources(mix)
    owns_client = client is None
    if owns_client:
        client = gcs_download.pooled_storage_client(workers)
    assert client is not None

    def inventory_one(source: ResolvedDatasetSource) -> dataset_shard_plan.DatasetShardInventory:
        return inventory_source(
            client,
            source,
            action_horizon=action_horizon,
            apply_eligibility=apply_eligibility,
        )

    inventories: list[dataset_shard_plan.DatasetShardInventory] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            for inventory in executor.map(inventory_one, sources):
                inventories.append(inventory)
                logger.info(
                    "Inventoried shard source %d/%d: source_id=%s repo=%s",
                    len(inventories),
                    len(sources),
                    inventory.source_id,
                    inventory.repo_id,
                )
    finally:
        if owns_client:
            client.close()
    return tuple(inventories)
