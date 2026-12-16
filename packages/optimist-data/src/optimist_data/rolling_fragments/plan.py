"""Transition-fragment catalog construction, epoch planning, and persistence.

This module owns no downloaded payloads or runtime sampler state. It converts exact eligible
start-frame indices into immutable episode-local fragments, assigns every fragment to one training
process for a deterministic without-replacement epoch, and validates the persisted catalogs, plans,
and host-local runtime bundles.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import contextlib
import dataclasses
import errno
import hashlib
import heapq
import itertools
import json
import math
import operator
import os
import pathlib
import pickle
import time
from typing import BinaryIO
import uuid

from etils import epath
import filelock
from google.cloud import storage
from jaxtyping import Integer
import numpy as np

from optimist_core import gcs_download
from optimist_data import dataset_shard_plan
from optimist_data import gcs_mirror

_CATALOG_VERSION = 7
_EPOCH_PLAN_VERSION = 1
_HOST_RUNTIME_BUNDLE_VERSION = 1
_BINARY_CACHE_VERSION = 6
_STALE_LOCK_MAX_ATTEMPTS = 8
_STALE_LOCK_RETRY_SECONDS = 1.0
_WRITE_BUFFER_CHARACTERS = 64 * 1024 * 1024
_GCS_UPLOAD_CHUNK_BYTES = 256 * 1024 * 1024
_HOST_RUNTIME_BUNDLE_WRITE_THREADS = 16


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


@dataclasses.dataclass(frozen=True)
class FragmentSource:
    """Storage and read contract for one configured dataset occurrence.

    ``parquet_columns`` is the exact physical-column projection read by the configured LeRobot
    dataset. Materialization may therefore share one projected artifact across the source's
    fragments without consulting the runtime dataset.
    """

    source_id: dataset_shard_plan.DatasetSourceId
    repo_id: str
    source_fingerprint: str
    parquet_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.source_id or any(type(index) is not int or index < 0 for index in self.source_id):
            raise ValueError(
                f"Fragment source_id must be a non-empty tuple of non-negative integers: {self.source_id}."
            )
        if not isinstance(self.repo_id, str) or not self.repo_id:
            raise ValueError("Fragment source repo_id must be non-empty.")
        if not _is_sha256(self.source_fingerprint):
            raise ValueError("Fragment source fingerprint must be a lowercase SHA-256 digest.")
        if (
            not self.parquet_columns
            or any(not isinstance(column, str) or not column for column in self.parquet_columns)
            or tuple(sorted(set(self.parquet_columns))) != self.parquet_columns
        ):
            raise ValueError("Fragment source parquet_columns must be non-empty, sorted, and unique strings.")


@dataclasses.dataclass(frozen=True)
class ObservationFrameSource:
    """Pinned inputs needed to reproduce one episode's runtime composite decode.

    ``video_object`` is the episode's composite video, or, for a source tiled from per-camera videos
    at load time, the video of its first recorded camera in tile order, with the other recorded cameras'
    videos in ``additional_camera_video_objects``; an absent camera slot has no video.
    ``episode_field_index`` identifies the episode in the source's LeRobot metadata. Timestamps and
    frame offsets are measured in seconds; ``from_timestamp`` locates the episode in ``video_object``
    and ``additional_camera_from_timestamps`` locates it in each additional camera's video, whose files
    need not be cut at the same episodes. ``episode_length`` is absent for legacy datasets whose videos are stored one file per episode.
    """

    view_key: str
    video_object: gcs_download.GcsObjectRef
    parquet_object: gcs_download.GcsObjectRef
    episode_field_index: int
    from_timestamp: float
    episode_length: int | None
    additional_camera_video_objects: tuple[gcs_download.GcsObjectRef, ...] = ()
    additional_camera_from_timestamps: tuple[float, ...] = ()

    @property
    def video_objects(self) -> tuple[gcs_download.GcsObjectRef, ...]:
        """Every video the loader decodes for the view: the composite, or each recorded camera in tile order."""
        return (self.video_object, *self.additional_camera_video_objects)

    @property
    def video_from_timestamps(self) -> tuple[float, ...]:
        """Where the episode starts in each of ``video_objects``, in seconds."""
        return (self.from_timestamp, *self.additional_camera_from_timestamps)

    def __post_init__(self) -> None:
        if not isinstance(self.view_key, str) or not self.view_key:
            raise ValueError("Observation frame view_key must be non-empty.")
        if not all(isinstance(video_object, gcs_download.GcsObjectRef) for video_object in self.video_objects):
            raise TypeError("Observation frame video objects must be GcsObjectRefs.")
        if not isinstance(self.parquet_object, gcs_download.GcsObjectRef):
            raise TypeError("Observation frame parquet_object must be a GcsObjectRef.")
        if len(set(self.video_objects)) != len(self.video_objects):
            raise ValueError("Observation frame video objects must be distinct.")
        if self.parquet_object in self.video_objects:
            raise ValueError("Observation frame video and parquet objects must be distinct.")
        if type(self.episode_field_index) is not int or self.episode_field_index < 0:
            raise ValueError("Observation frame episode_field_index must be a non-negative integer.")
        if len(self.additional_camera_from_timestamps) != len(self.additional_camera_video_objects):
            raise ValueError(
                f"Observation frame source has {len(self.additional_camera_video_objects)} additional camera "
                f"videos but {len(self.additional_camera_from_timestamps)} start times for them. Catalogs "
                "built before per-camera start times were recorded must be rebuilt."
            )
        for from_timestamp in self.video_from_timestamps:
            if (
                isinstance(from_timestamp, bool)
                or not isinstance(from_timestamp, int | float)
                or not math.isfinite(from_timestamp)
            ):
                raise ValueError("Observation frame from_timestamp must be finite.")
            if from_timestamp < 0:
                raise ValueError("Observation frame from_timestamp must be non-negative.")
        if self.episode_length is not None and (type(self.episode_length) is not int or self.episode_length <= 0):
            raise ValueError("Observation frame episode_length must be a positive integer or None.")


@dataclasses.dataclass(frozen=True)
class TransitionFragment:
    """One immutable, episode-local group of eligible transition starts.

    ``start_frames`` contains source-global frame indices. ``estimated_bytes`` amortizes the shared episode
    payloads for plan assignment. The payload objects include the pinned observation video and parquet
    objects, which the fragment stages for decoding at load time.

    ``copy_index`` 0 holds a source's eligible starts once. A positive ``copy_index`` is an extra copy of
    a subset of them, which upsamples those starts: within one copy index a source repeats no start.
    """

    fragment_id: str
    source_id: dataset_shard_plan.DatasetSourceId
    repo_id: str
    episode_position: int
    episode_start_frame: int
    start_frames: tuple[int, ...]
    estimated_bytes: int
    payload_objects: tuple[gcs_download.GcsObjectRef, ...]
    observation_source: ObservationFrameSource
    copy_index: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.fragment_id, str) or not self.fragment_id:
            raise ValueError("Fragment ID must be non-empty.")
        if type(self.copy_index) is not int or self.copy_index < 0:
            raise ValueError(f"Fragment copy_index must be a non-negative integer, got {self.copy_index!r}.")
        if not self.source_id or any(type(index) is not int or index < 0 for index in self.source_id):
            raise ValueError(
                f"Fragment source_id must be a non-empty tuple of non-negative integers: {self.source_id}."
            )
        if not isinstance(self.repo_id, str) or not self.repo_id:
            raise ValueError("Fragment repo_id must be non-empty.")
        if any(type(value) is not int for value in (self.episode_position, self.episode_start_frame)):
            raise ValueError("Fragment episode position and start frame must be integers.")
        if self.episode_position < 0 or self.episode_start_frame < 0:
            raise ValueError("Fragment episode position and start frame must be non-negative.")
        # Catalogs construct millions of fragments, so these per-start checks run through C-level `map`.
        if not self.start_frames or set(map(type, self.start_frames)) != {int}:
            raise ValueError("Fragment start frames must be non-empty integers.")
        if type(self.start_frames) is not tuple or not all(
            map(operator.lt, self.start_frames, itertools.islice(self.start_frames, 1, None))
        ):
            raise ValueError("Fragment start frames must be non-empty, sorted, and unique.")
        if self.start_frames[0] < self.episode_start_frame:
            raise ValueError("Fragment starts cannot precede the episode start frame.")
        if type(self.estimated_bytes) is not int or self.estimated_bytes < 0:
            raise ValueError("Fragment byte estimate must be a non-negative integer.")
        if not isinstance(self.observation_source, ObservationFrameSource):
            raise TypeError("Fragment observation_source must be an ObservationFrameSource.")
        if any(video_object not in self.payload_objects for video_object in self.observation_source.video_objects):
            raise ValueError("Fragment payload objects must include the observation video objects.")
        if self.observation_source.parquet_object not in self.payload_objects:
            raise ValueError("Fragment payload objects must include the observation parquet object.")

    @property
    def num_transitions(self) -> int:
        return len(self.start_frames)


@dataclasses.dataclass(frozen=True)
class FragmentCatalog:
    """Eligible-transition records under a catalog identity.

    A persisted full catalog is content-addressed. A host-local runtime view retains that parent
    identity while containing only the host's assigned fragments.
    """

    catalog_id: str
    fragments: tuple[TransitionFragment, ...]
    total_transitions: int
    sources: tuple[FragmentSource, ...]
    version: int = _CATALOG_VERSION

    @property
    def source_ids(self) -> tuple[dataset_shard_plan.DatasetSourceId, ...]:
        return tuple(source.source_id for source in self.sources)


@dataclasses.dataclass(frozen=True)
class HostFragmentPlan:
    """Ordered stream for one JAX process; TPU deployment runs one process per host."""

    fragment_ids: tuple[str, ...]
    num_transitions: int
    estimated_bytes: int


@dataclasses.dataclass(frozen=True)
class FragmentEpochPlan:
    """Deterministic assignment whose ``hosts`` entry count equals ``jax.process_count()``.

    The persisted name reflects the supported TPU topology: exactly one JAX process runs per host.
    Runtime code therefore indexes this tuple with ``process_index``.
    """

    plan_id: str
    catalog_id: str
    epoch: int
    seed: int
    hosts: tuple[HostFragmentPlan, ...]
    version: int = _EPOCH_PLAN_VERSION


@dataclasses.dataclass(frozen=True)
class HostRuntimeBundle:
    """Self-contained fragment and plan view needed by one training process.

    The full catalog remains the provenance authority, while this bundle carries only the fragments
    assigned to one host. Fragment IDs and the parent catalog/plan IDs preserve provenance without
    forcing every process to reconstruct the full catalog object graph at startup.
    """

    bundle_id: str
    catalog_id: str
    catalog_total_transitions: int
    plan_id: str
    epoch: int
    seed: int
    num_hosts: int
    process_index: int
    minimum_host_transitions: int
    host_plan: HostFragmentPlan
    sources: tuple[FragmentSource, ...]
    fragments: tuple[TransitionFragment, ...]
    version: int = _HOST_RUNTIME_BUNDLE_VERSION

    @property
    def source_ids(self) -> tuple[dataset_shard_plan.DatasetSourceId, ...]:
        return tuple(source.source_id for source in self.sources)

    @property
    def local_total_transitions(self) -> int:
        return self.host_plan.num_transitions

    def runtime_catalog(self) -> FragmentCatalog:
        """Return the host-local projection under the parent catalog identity."""
        return FragmentCatalog(
            catalog_id=self.catalog_id,
            fragments=self.fragments,
            total_transitions=self.local_total_transitions,
            sources=self.sources,
        )


# Object and source payloads are built field by field because `dataclasses.asdict` deep-copies, which is
# slow at catalog scale. Every field copied verbatim is a scalar or a tuple of
# scalars, and nested records are replaced by their own payloads, so the JSON text, and with it every
# content hash, equals that of the `asdict` form.
_GCS_OBJECT_REF_FIELD_NAMES = tuple(field.name for field in dataclasses.fields(gcs_download.GcsObjectRef))
_FRAGMENT_SOURCE_FIELD_NAMES = tuple(field.name for field in dataclasses.fields(FragmentSource))


def _object_payload(object_ref: gcs_download.GcsObjectRef) -> dict[str, object]:
    return {name: getattr(object_ref, name) for name in _GCS_OBJECT_REF_FIELD_NAMES}


def _observation_source_payload(source: ObservationFrameSource) -> dict[str, object]:
    payload: dict[str, object] = {
        "view_key": source.view_key,
        "video_object": _object_payload(source.video_object),
        "parquet_object": _object_payload(source.parquet_object),
        "episode_field_index": source.episode_field_index,
        "from_timestamp": source.from_timestamp,
        "episode_length": source.episode_length,
    }
    # Omitted for composite sources so their catalogs keep the content hashes they were built with.
    if source.additional_camera_video_objects:
        payload["additional_camera_video_objects"] = [
            _object_payload(object_ref) for object_ref in source.additional_camera_video_objects
        ]
        payload["additional_camera_from_timestamps"] = list(source.additional_camera_from_timestamps)
    return payload


def _source_payload(source: FragmentSource) -> dict[str, object]:
    return {
        **{name: getattr(source, name) for name in _FRAGMENT_SOURCE_FIELD_NAMES},
        "source_id": list(source.source_id),
        "parquet_columns": list(source.parquet_columns),
    }


def _fragment_json_texts(fragments: Iterable[TransitionFragment]) -> Iterator[str]:
    """Canonical JSON of each fragment's persisted form, encoding the parts an episode's fragments share once.

    The persisted form holds every field but a zero `copy_index` (so catalogs without copies keep their
    content hashes), with nested records replaced by their own payloads. A catalog holds tens of millions
    of fragments whose object records make up most of their JSON, so the text is assembled from
    pre-encoded pieces in the encoder's sorted key order instead of encoding a dictionary per fragment.
    `build_fragment_catalog` gives every fragment of an episode the same object instances, and catalog
    order keeps an episode's fragments of one copy index adjacent, so an identity comparison with the
    previous fragment detects the sharing. Equal but distinct instances, as in a catalog loaded from
    JSON, are encoded again.
    """
    encode_string = json.encoder.encode_basestring_ascii
    previous_fragment: TransitionFragment | None = None
    object_fields = ""
    for fragment in fragments:
        if (
            previous_fragment is None
            or fragment.observation_source is not previous_fragment.observation_source
            or fragment.payload_objects is not previous_fragment.payload_objects
        ):
            object_fields = (
                f'"observation_source":{_canonical_json(_observation_source_payload(fragment.observation_source))},'
                f'"payload_objects":{_canonical_json([_object_payload(ref) for ref in fragment.payload_objects])},'
            )
        previous_fragment = fragment
        copy_index_field = f'"copy_index":{fragment.copy_index},' if fragment.copy_index else ""
        yield (
            f"{{{copy_index_field}"
            f'"episode_position":{fragment.episode_position},'
            f'"episode_start_frame":{fragment.episode_start_frame},'
            f'"estimated_bytes":{fragment.estimated_bytes},'
            f'"fragment_id":{encode_string(fragment.fragment_id)},'
            f"{object_fields}"
            f'"repo_id":{encode_string(fragment.repo_id)},'
            f'"source_id":[{",".join(map(str, fragment.source_id))}],'
            f'"start_frames":[{",".join(map(str, fragment.start_frames))}]}}'
        )


def _episode_identity_payload(
    *,
    source_payload: dict[str, object],
    episode_position: int,
    episode_start_frame: int,
    payload_objects: tuple[gcs_download.GcsObjectRef, ...],
    observation_source: ObservationFrameSource,
) -> dict[str, object]:
    """The fragment-identity fields shared by every fragment of one episode."""
    return {
        "version": _CATALOG_VERSION,
        "source": source_payload,
        "episode_position": episode_position,
        "episode_start_frame": episode_start_frame,
        "payload_objects": [_object_payload(object_ref) for object_ref in payload_objects],
        "observation_source": _observation_source_payload(observation_source),
    }


class _EpisodeFragmentIdentities:
    """Content identities of one episode's fragments, encoding the episode's shared fields once.

    Each identity equals `fragment_identity` of the same fragment. The episode's fields make up nearly all
    of that identity's JSON, so they are encoded once and each fragment's text is
    assembled around them in the encoder's sorted key order.
    """

    def __init__(self, episode_payload: dict[str, object]) -> None:
        def fields_text(*keys: str) -> str:
            return _canonical_json({key: episode_payload[key] for key in keys})[1:-1]

        if set(episode_payload) != {
            "episode_position",
            "episode_start_frame",
            "observation_source",
            "payload_objects",
            "source",
            "version",
        }:
            raise ValueError(f"Unexpected episode identity fields {sorted(episode_payload)}.")
        self._fields_before_start_frames = fields_text(
            "episode_position", "episode_start_frame", "observation_source", "payload_objects", "source"
        )
        self._fields_after_start_frames = fields_text("version")

    def fragment_id(self, *, start_frames: Sequence[int], copy_index: int) -> str:
        copy_index_field = f'"copy_index":{copy_index},' if copy_index else ""
        text = (
            f"{{{copy_index_field}{self._fields_before_start_frames},"
            f'"start_frames":[{",".join(map(str, start_frames))}],'
            f"{self._fields_after_start_frames}}}"
        )
        return hashlib.sha256(text.encode()).hexdigest()


def fragment_identity(
    *,
    source: FragmentSource,
    episode_position: int,
    episode_start_frame: int,
    start_frames: tuple[int, ...],
    payload_objects: tuple[gcs_download.GcsObjectRef, ...],
    observation_source: ObservationFrameSource,
    copy_index: int = 0,
) -> str:
    """Return the current-schema content identity for one fragment."""
    return _content_hash(
        {
            **_episode_identity_payload(
                source_payload=_source_payload(source),
                episode_position=episode_position,
                episode_start_frame=episode_start_frame,
                payload_objects=payload_objects,
                observation_source=observation_source,
            ),
            "start_frames": list(start_frames),
            # Omitted for the base copy so fragments without copies keep their identities.
            **({"copy_index": copy_index} if copy_index else {}),
        }
    )


_CANONICAL_JSON_ENCODER = json.JSONEncoder(sort_keys=True, separators=(",", ":"))


def _canonical_json(payload: object) -> str:
    """Compact, key-sorted JSON text, used for every persisted artifact and content hash in this module."""
    return _CANONICAL_JSON_ENCODER.encode(payload)


def _content_hash(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode()).hexdigest()


def _canonical_catalog_json_chunks(
    members: Mapping[str, object], fragments: Sequence[TransitionFragment]
) -> Iterator[str]:
    """Yield `_canonical_json({**members, "fragments": <fragment payloads>})` in pieces, one fragment at a time.

    A catalog's JSON runs to gigabytes, so hashing or writing it piecewise avoids building the
    whole string. The pieces follow the encoder's own layout: sorted keys, then compact separators.
    """
    keys = sorted([*members, "fragments"])
    yield "{"
    for key_index, key in enumerate(keys):
        yield f"{',' if key_index else ''}{_canonical_json(key)}:"
        if key != "fragments":
            yield _canonical_json(members[key])
            continue
        yield "["
        for fragment_index, fragment_text in enumerate(_fragment_json_texts(fragments)):
            yield f"{',' if fragment_index else ''}{fragment_text}"
        yield "]"
    yield "}"


def _catalog_content_hash(sources: Sequence[FragmentSource], fragments: Sequence[TransitionFragment]) -> str:
    """Catalog ID: the content hash of the catalog version, source payloads, and fragment payloads.

    Equals `_content_hash` of the whole `{"version", "sources", "fragments"}` payload, streamed one
    fragment at a time instead of materialized.
    """
    digest = hashlib.sha256()
    members = {"version": _CATALOG_VERSION, "sources": [_source_payload(source) for source in sources]}
    for chunk in _canonical_catalog_json_chunks(members, fragments):
        digest.update(chunk.encode())
    return digest.hexdigest()


def episodes_with_starts(starts_by_episode: Mapping[int, Sequence[int]]) -> set[int]:
    """Positional episodes that contribute at least one transition start."""
    return {episode_position for episode_position, frames in starts_by_episode.items() if len(frames) > 0}


def _fragment_start_groups(
    start_frames: Sequence[int] | Integer[np.ndarray, " starts"],
    *,
    max_transitions: int,
    max_gap_frames: int,
) -> tuple[tuple[int, ...], ...]:
    """Split sorted starts at gaps wider than `max_gap_frames`, then into runs of `max_transitions`.

    Eligibility sidecars hand over one integer array per episode, and a catalog spans hundreds of
    millions of starts, so the checks and the split are vectorized.
    """
    if type(max_transitions) is not int or max_transitions <= 0:
        raise ValueError("max_transitions must be positive.")
    if type(max_gap_frames) is not int or max_gap_frames <= 0:
        raise ValueError("max_gap_frames must be positive.")
    starts: Integer[np.ndarray, " starts"]
    if isinstance(start_frames, np.ndarray):
        if start_frames.ndim != 1 or start_frames.dtype.kind not in "iu":
            raise ValueError("Transition starts must be non-negative integers.")
        starts = start_frames
    else:
        if any(isinstance(start, bool) or not isinstance(start, int | np.integer) for start in start_frames):
            raise ValueError("Transition starts must be non-negative integers.")
        starts = np.asarray(start_frames, dtype=np.int64)
    if starts.size == 0:
        return ()
    if starts.dtype.kind == "i" and starts.min() < 0:
        raise ValueError("Transition starts must be non-negative integers.")
    if np.any(starts[1:] <= starts[:-1]):
        raise ValueError("Transition starts must be sorted and unique.")
    gap_positions = np.flatnonzero(starts[1:] - starts[:-1] > max_gap_frames) + 1
    segment_bounds = [0, *gap_positions.tolist(), len(starts)]
    values = starts.tolist()
    return tuple(
        tuple(values[group_start : min(group_start + max_transitions, segment_stop)])
        for segment_start, segment_stop in itertools.pairwise(segment_bounds)
        for group_start in range(segment_start, segment_stop, max_transitions)
    )


def build_fragment_catalog(
    sources: Sequence[FragmentSource],
    starts_by_source_episode: Mapping[
        dataset_shard_plan.DatasetSourceId,
        Mapping[int, Sequence[int] | Integer[np.ndarray, " starts"]],
    ],
    episode_starts_by_source: Mapping[dataset_shard_plan.DatasetSourceId, Sequence[int]],
    *,
    observation_by_source_episode: Mapping[
        dataset_shard_plan.DatasetSourceId,
        Mapping[int, ObservationFrameSource],
    ],
    payload_objects_by_source_episode: Mapping[
        dataset_shard_plan.DatasetSourceId,
        Mapping[int, Sequence[gcs_download.GcsObjectRef]],
    ]
    | None = None,
    max_transitions_per_fragment: int = 512,
    max_gap_frames: int = 50,
    extra_copy_starts_by_source_episode: Mapping[
        dataset_shard_plan.DatasetSourceId,
        Mapping[int, Sequence[int] | Integer[np.ndarray, " starts"]],
    ]
    | None = None,
    num_extra_copies: int = 0,
    extra_copy_starts_by_copy_index: Sequence[
        Mapping[
            dataset_shard_plan.DatasetSourceId,
            Mapping[int, Sequence[int] | Integer[np.ndarray, " starts"]],
        ]
    ]
    | None = None,
) -> FragmentCatalog:
    """Build exact-coverage fragments from authoritative eligible starts.

    Eligible starts and episode starts are source-global frame indices. The nested observation and
    object maps use positional episode indices. Each fragment's share of its episode's payload bytes
    balances host assignments.

    ``extra_copy_starts_by_source_episode`` names, by source and positional episode, sorted unique
    eligible starts to upsample. Each of copy indices 1 to ``num_extra_copies`` groups them into fragments
    like the base starts, so an epoch draws each of them ``num_extra_copies + 1`` times.

    ``extra_copy_starts_by_copy_index`` instead names the upsampled starts of each copy index separately
    (entry ``k - 1`` for copy index ``k``), so different starts can get different numbers of extra copies. The
    single-set form is the special case of ``num_extra_copies`` identical entries and builds the same catalog.
    """
    if type(num_extra_copies) is not int or num_extra_copies < 0:
        raise ValueError(f"num_extra_copies must be a non-negative integer, got {num_extra_copies!r}.")
    if (extra_copy_starts_by_source_episode is None) != (num_extra_copies == 0):
        raise ValueError("Upsampled starts and a positive num_extra_copies must be given together.")
    if extra_copy_starts_by_copy_index is not None:
        if extra_copy_starts_by_source_episode is not None:
            raise ValueError("Pass upsampled starts either as one set with num_extra_copies or by copy index.")
        if not extra_copy_starts_by_copy_index:
            raise ValueError("extra_copy_starts_by_copy_index must name at least one copy index.")
        copy_index_starts = tuple(extra_copy_starts_by_copy_index)
    elif extra_copy_starts_by_source_episode is not None:
        copy_index_starts = (extra_copy_starts_by_source_episode,) * num_extra_copies
    else:
        copy_index_starts = ()
    source_ids = [source.source_id for source in sources]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError(f"Fragment source IDs must be unique, got {source_ids}.")
    unknown_upsampled_sources = {
        source_id for starts_by_source in copy_index_starts for source_id in starts_by_source
    } - set(source_ids)
    if unknown_upsampled_sources:
        raise ValueError(f"Upsampled starts reference unknown sources {sorted(unknown_upsampled_sources)}.")
    if set(starts_by_source_episode) != set(source_ids):
        raise ValueError("Transition starts must contain exactly one entry for every fragment source.")
    if set(episode_starts_by_source) != set(source_ids):
        raise ValueError("Episode starts must contain exactly one entry for every fragment source.")
    if set(observation_by_source_episode) != set(source_ids):
        raise ValueError("Observation sources must contain exactly one entry for every fragment source.")
    if payload_objects_by_source_episode is not None and set(payload_objects_by_source_episode) != set(source_ids):
        raise ValueError("Payload objects must contain exactly one entry for every fragment source.")
    fragments: list[TransitionFragment] = []
    for source in sources:
        source_payload = _source_payload(source)
        starts_by_episode = starts_by_source_episode[source.source_id]
        episode_starts = episode_starts_by_source[source.source_id]
        if any(type(start) is not int or start < 0 for start in episode_starts):
            raise ValueError(f"Source {source.source_id} episode starts must be non-negative integers.")
        if any(right <= left for left, right in itertools.pairwise(episode_starts)):
            raise ValueError(f"Source {source.source_id} episode starts must be strictly increasing.")
        if set(starts_by_episode) != set(range(len(episode_starts))):
            raise ValueError(
                f"Source {source.source_id} must declare starts for every positional episode "
                f"in [0, {len(episode_starts)})."
            )
        extra_copy_starts_by_copy = [
            starts_by_source.get(source.source_id, {}) for starts_by_source in copy_index_starts
        ]
        if any(not set(extra_copy_starts) <= set(starts_by_episode) for extra_copy_starts in extra_copy_starts_by_copy):
            raise ValueError(f"Source {source.source_id} upsamples starts of episodes it does not have.")
        observation_sources = observation_by_source_episode[source.source_id]
        # Episodes without transition starts need no route: a sparsely materialized allowlist
        # subset has no objects to pin for its excluded episodes.
        missing_observation_routes = episodes_with_starts(starts_by_episode) - set(observation_sources)
        if missing_observation_routes:
            raise ValueError(
                f"Source {source.source_id} must declare an observation source for every positional episode "
                f"with transition starts; missing {sorted(missing_observation_routes)[:10]}."
            )
        for episode_position, episode_start_frame in enumerate(episode_starts):
            starts = starts_by_episode[episode_position]
            episode_stop_frame = (
                episode_starts[episode_position + 1] if episode_position + 1 < len(episode_starts) else None
            )
            episode_payload_objects = (
                ()
                if payload_objects_by_source_episode is None
                else tuple(payload_objects_by_source_episode[source.source_id].get(episode_position, ()))
            )
            start_groups = _fragment_start_groups(
                starts,
                max_transitions=max_transitions_per_fragment,
                max_gap_frames=max_gap_frames,
            )
            copy_start_groups_by_copy_index = []
            for extra_copy_starts in extra_copy_starts_by_copy:
                copy_starts = np.asarray(extra_copy_starts.get(episode_position, ()), dtype=np.int64)
                if copy_starts.size and not np.all(np.isin(copy_starts, np.asarray(starts, dtype=np.int64))):
                    raise ValueError(
                        f"Source {source.source_id} episode {episode_position} upsamples starts that are not eligible."
                    )
                copy_start_groups_by_copy_index.append(
                    _fragment_start_groups(
                        copy_starts, max_transitions=max_transitions_per_fragment, max_gap_frames=max_gap_frames
                    )
                )
            if not start_groups:
                continue
            observation_source = observation_sources[episode_position]
            first_start = start_groups[0][0]
            last_start = start_groups[-1][-1]
            if first_start < episode_start_frame:
                raise ValueError(
                    f"Source {source.source_id} episode {episode_position} contains start {first_start} "
                    f"before episode start {episode_start_frame}."
                )
            if episode_stop_frame is not None and last_start >= episode_stop_frame:
                raise ValueError(
                    f"Source {source.source_id} episode {episode_position} contains start {last_start} "
                    f"at or after the next episode start {episode_stop_frame}."
                )
            episode_identities = _EpisodeFragmentIdentities(
                _episode_identity_payload(
                    source_payload=source_payload,
                    episode_position=episode_position,
                    episode_start_frame=episode_start_frame,
                    payload_objects=episode_payload_objects,
                    observation_source=observation_source,
                )
            )
            groups_by_copy_index = (start_groups, *copy_start_groups_by_copy_index)
            for copy_index, groups in enumerate(groups_by_copy_index):
                if not groups:
                    continue
                # Shared episode payloads are amortized solely as a plan-assignment weight. Runtime
                # cache accounting measures the actual allocated blocks instead.
                amortized_payload_bytes = math.ceil(
                    sum(object_ref.size_bytes for object_ref in episode_payload_objects) / len(groups)
                )
                fragments.extend(
                    TransitionFragment(
                        fragment_id=episode_identities.fragment_id(start_frames=start_group, copy_index=copy_index),
                        source_id=source.source_id,
                        repo_id=source.repo_id,
                        episode_position=episode_position,
                        episode_start_frame=episode_start_frame,
                        start_frames=start_group,
                        estimated_bytes=amortized_payload_bytes,
                        payload_objects=episode_payload_objects,
                        observation_source=observation_source,
                        copy_index=copy_index,
                    )
                    for start_group in groups
                )

    return create_fragment_catalog(sources, fragments, _fragment_ids_are_fresh=True)


def create_fragment_catalog(
    sources: Sequence[FragmentSource],
    fragments: Sequence[TransitionFragment],
    *,
    _fragment_ids_are_fresh: bool = False,
) -> FragmentCatalog:
    """Create a content-addressed current-schema catalog from fully specified fragments.

    ``_fragment_ids_are_fresh`` skips re-deriving each fragment ID; only `build_fragment_catalog`,
    which derives every ID from the fragment's own fields, passes it.
    """
    ordered_fragments = tuple(
        sorted(
            fragments,
            key=lambda fragment: (
                fragment.source_id,
                fragment.copy_index,
                fragment.episode_position,
                fragment.start_frames[0],
            ),
        )
    )
    source_tuple = tuple(sources)
    catalog = FragmentCatalog(
        catalog_id=_catalog_content_hash(source_tuple, ordered_fragments),
        fragments=ordered_fragments,
        total_transitions=sum(fragment.num_transitions for fragment in ordered_fragments),
        sources=source_tuple,
    )
    return _validate_catalog(catalog, verify_content_hash=False, verify_fragment_ids=not _fragment_ids_are_fresh)


def build_epoch_plan(
    catalog: FragmentCatalog,
    *,
    num_hosts: int,
    seed: int,
    epoch: int,
    catalog_is_validated: bool = False,
) -> FragmentEpochPlan:
    """Assign every fragment exactly once, balancing transitions before bytes.

    `catalog_is_validated` skips validating the catalog, for a caller that has just validated it.
    """
    if not catalog_is_validated:
        _validate_catalog(catalog, verify_content_hash=True)
    if not catalog.fragments:
        raise ValueError("Cannot build an epoch plan for a catalog with no fragments.")
    if type(num_hosts) is not int or num_hosts <= 0:
        raise ValueError("num_hosts must be positive.")
    if num_hosts > len(catalog.fragments):
        raise ValueError(
            f"Cannot assign {len(catalog.fragments)} fragments across {num_hosts} hosts without an empty host."
        )
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be non-negative.")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be non-negative.")

    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    order = rng.permutation(len(catalog.fragments))
    host_fragments: list[list[TransitionFragment]] = [[] for _ in range(num_hosts)]
    host_transitions = [0] * num_hosts
    host_bytes = [0] * num_hosts
    host_loads = [(0, 0, host_index) for host_index in range(num_hosts)]
    heapq.heapify(host_loads)
    for fragment_index in order:
        fragment = catalog.fragments[int(fragment_index)]
        host_transition_count, host_byte_count, host_index = heapq.heappop(host_loads)
        host_fragments[host_index].append(fragment)
        host_transition_count += fragment.num_transitions
        host_byte_count += fragment.estimated_bytes
        host_transitions[host_index] = host_transition_count
        host_bytes[host_index] = host_byte_count
        heapq.heappush(host_loads, (host_transition_count, host_byte_count, host_index))

    hosts = []
    for host_index, fragments in enumerate(host_fragments):
        host_order = rng.permutation(len(fragments))
        ordered = tuple(fragments[int(index)].fragment_id for index in host_order)
        hosts.append(
            HostFragmentPlan(
                fragment_ids=ordered,
                num_transitions=host_transitions[host_index],
                estimated_bytes=host_bytes[host_index],
            )
        )
    payload = {
        "version": _EPOCH_PLAN_VERSION,
        "catalog_id": catalog.catalog_id,
        "epoch": epoch,
        "seed": seed,
        "hosts": [dataclasses.asdict(host) for host in hosts],
    }
    plan = FragmentEpochPlan(
        plan_id=_content_hash(payload),
        catalog_id=catalog.catalog_id,
        epoch=epoch,
        seed=seed,
        hosts=tuple(hosts),
    )
    _validate_epoch_plan_contents(catalog, plan)
    return plan


def _host_runtime_bundle_identity_payload(
    *,
    catalog_id: str,
    catalog_total_transitions: int,
    plan_id: str,
    epoch: int,
    seed: int,
    num_hosts: int,
    process_index: int,
    minimum_host_transitions: int,
    host_plan: HostFragmentPlan,
) -> dict[str, object]:
    return {
        "version": _HOST_RUNTIME_BUNDLE_VERSION,
        "catalog_id": catalog_id,
        "catalog_total_transitions": catalog_total_transitions,
        "plan_id": plan_id,
        "epoch": epoch,
        "seed": seed,
        "num_hosts": num_hosts,
        "process_index": process_index,
        "minimum_host_transitions": minimum_host_transitions,
        "host_plan": dataclasses.asdict(host_plan),
    }


def build_host_runtime_bundles(
    catalog: FragmentCatalog,
    plan: FragmentEpochPlan,
    *,
    catalog_and_plan_are_validated: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[HostRuntimeBundle, ...]:
    """Prejoin each host plan with only the fragment records that process consumes.

    `catalog_and_plan_are_validated` skips checking that the plan belongs to the catalog, for a caller that has just
    built the plan from it. ``progress_callback`` receives the completed and total host counts after each validated
    bundle is constructed.
    """
    if not catalog_and_plan_are_validated:
        validate_epoch_plan_for_catalog(catalog, plan)
    fragments_by_id = fragment_by_id(catalog)
    minimum_host_transitions = min(host.num_transitions for host in plan.hosts)
    runtime_bundles = []
    for process_index, host_plan in enumerate(plan.hosts):
        identity_payload = _host_runtime_bundle_identity_payload(
            catalog_id=catalog.catalog_id,
            catalog_total_transitions=catalog.total_transitions,
            plan_id=plan.plan_id,
            epoch=plan.epoch,
            seed=plan.seed,
            num_hosts=len(plan.hosts),
            process_index=process_index,
            minimum_host_transitions=minimum_host_transitions,
            host_plan=host_plan,
        )
        bundle = HostRuntimeBundle(
            bundle_id=_content_hash(identity_payload),
            catalog_id=catalog.catalog_id,
            catalog_total_transitions=catalog.total_transitions,
            plan_id=plan.plan_id,
            epoch=plan.epoch,
            seed=plan.seed,
            num_hosts=len(plan.hosts),
            process_index=process_index,
            minimum_host_transitions=minimum_host_transitions,
            host_plan=host_plan,
            sources=catalog.sources,
            fragments=tuple(fragments_by_id[fragment_id] for fragment_id in host_plan.fragment_ids),
        )
        # The fragments come from the validated catalog, so their IDs need no re-derivation.
        runtime_bundles.append(validate_host_runtime_bundle(bundle, _fragment_ids_are_validated=True))
        if progress_callback is not None:
            progress_callback(process_index + 1, len(plan.hosts))
    return tuple(runtime_bundles)


def validate_host_runtime_bundle(
    bundle: HostRuntimeBundle, *, _fragment_ids_are_validated: bool = False
) -> HostRuntimeBundle:
    if type(bundle.version) is not int or bundle.version != _HOST_RUNTIME_BUNDLE_VERSION:
        raise ValueError(f"Unsupported host runtime bundle version {bundle.version}.")
    if not _is_sha256(bundle.catalog_id) or not _is_sha256(bundle.plan_id) or not _is_sha256(bundle.bundle_id):
        raise ValueError("Host runtime bundle IDs must be lowercase SHA-256 digests.")
    integer_fields = (
        bundle.catalog_total_transitions,
        bundle.epoch,
        bundle.seed,
        bundle.num_hosts,
        bundle.process_index,
        bundle.minimum_host_transitions,
    )
    if any(type(value) is not int for value in integer_fields):
        raise ValueError("Host runtime bundle counts and indices must be integers.")
    if bundle.catalog_total_transitions <= 0 or bundle.num_hosts <= 0 or bundle.minimum_host_transitions <= 0:
        raise ValueError("Host runtime bundle transition and host counts must be positive.")
    if bundle.epoch < 0 or bundle.seed < 0 or not 0 <= bundle.process_index < bundle.num_hosts:
        raise ValueError("Host runtime bundle epoch, seed, or process index is invalid.")
    if not bundle.host_plan.fragment_ids:
        raise ValueError("Host runtime bundle must contain at least one fragment.")
    if tuple(fragment.fragment_id for fragment in bundle.fragments) != bundle.host_plan.fragment_ids:
        raise ValueError("Host runtime bundle fragments do not match its ordered host plan.")
    if bundle.minimum_host_transitions > bundle.host_plan.num_transitions:
        raise ValueError("Host runtime bundle minimum transition count exceeds this host's assignment.")
    if bundle.catalog_total_transitions < bundle.host_plan.num_transitions:
        raise ValueError("Host runtime bundle catalog total is smaller than this host's assignment.")
    local_catalog = bundle.runtime_catalog()
    _validate_catalog(local_catalog, verify_content_hash=False, verify_fragment_ids=not _fragment_ids_are_validated)
    expected_identity_payload = _host_runtime_bundle_identity_payload(
        catalog_id=bundle.catalog_id,
        catalog_total_transitions=bundle.catalog_total_transitions,
        plan_id=bundle.plan_id,
        epoch=bundle.epoch,
        seed=bundle.seed,
        num_hosts=bundle.num_hosts,
        process_index=bundle.process_index,
        minimum_host_transitions=bundle.minimum_host_transitions,
        host_plan=bundle.host_plan,
    )
    expected_bundle_id = _content_hash(expected_identity_payload)
    if bundle.bundle_id != expected_bundle_id:
        raise ValueError(
            f"Host runtime bundle content hash mismatch: stored={bundle.bundle_id}, expected={expected_bundle_id}."
        )
    return bundle


def fragment_by_id(catalog: FragmentCatalog) -> dict[str, TransitionFragment]:
    """Return a validated fragment lookup for runtime cache code."""
    lookup = {fragment.fragment_id: fragment for fragment in catalog.fragments}
    if len(lookup) != len(catalog.fragments):
        raise ValueError("Fragment catalog repeats a fragment ID.")
    return lookup


def source_by_id(catalog: FragmentCatalog) -> dict[dataset_shard_plan.DatasetSourceId, FragmentSource]:
    """Return the authoritative storage contract for each source occurrence."""
    lookup = {source.source_id: source for source in catalog.sources}
    if len(lookup) != len(catalog.sources):
        raise ValueError("Fragment catalog repeats a source ID.")
    return lookup


def start_frames_by_source(
    catalog: FragmentCatalog,
) -> dict[dataset_shard_plan.DatasetSourceId, tuple[int, ...]]:
    """Recover the catalog's exact eligible starts without rerunning dataset filters.

    These are the base-copy starts; upsampling copies repeat a subset of them.
    """
    starts: dict[dataset_shard_plan.DatasetSourceId, list[int]] = {source_id: [] for source_id in catalog.source_ids}
    for fragment in catalog.fragments:
        if fragment.copy_index == 0:
            starts[fragment.source_id].extend(fragment.start_frames)
    result = {source_id: tuple(sorted(source_starts)) for source_id, source_starts in starts.items()}
    base_transitions = sum(fragment.num_transitions for fragment in catalog.fragments if fragment.copy_index == 0)
    if sum(map(len, result.values())) != base_transitions:
        raise ValueError("Fragment catalog source starts do not match its base-copy transition count.")
    if any(len(source_starts) != len(set(source_starts)) for source_starts in result.values()):
        raise ValueError("Fragment catalog repeats a transition start within a source.")
    return result


def samples_per_host(plan: FragmentEpochPlan, *, local_batch_size: int) -> int:
    """Return the synchronized host length: whole batches every host can fill with real samples.

    Rounding down to the least-loaded host leaves that host's remainder of less than one local batch;
    every other host additionally leaves its assignment excess over that minimum. The assignment
    reshuffles this remainder each epoch. Rounding up would require filler samples, keeping a fragment
    pinned for the whole epoch and requiring every future loss term to preserve weighted reduction
    semantics.
    """
    if type(local_batch_size) is not int or local_batch_size <= 0:
        raise ValueError("local_batch_size must be positive.")
    minimum_real_samples = min((host.num_transitions for host in plan.hosts), default=0)
    return (minimum_real_samples // local_batch_size) * local_batch_size


def steps_per_epoch(plan: FragmentEpochPlan, *, local_batch_size: int) -> int:
    """Return the synchronized number of batches every host can fill from its own fragments."""
    return samples_per_host(plan, local_batch_size=local_batch_size) // local_batch_size


def validate_epoch_plan_for_catalog(catalog: FragmentCatalog, plan: FragmentEpochPlan) -> None:
    """Validate exact fragment coverage and per-host totals against `catalog`."""
    _validate_catalog(catalog, verify_content_hash=True)
    _validate_epoch_plan_contents(catalog, plan)


def _validate_epoch_plan_contents(catalog: FragmentCatalog, plan: FragmentEpochPlan) -> None:
    """Validate a plan against an already validated catalog."""
    _validate_epoch_plan(plan)
    if plan.catalog_id != catalog.catalog_id:
        raise ValueError(f"Epoch plan catalog {plan.catalog_id} does not match {catalog.catalog_id}.")
    fragments = fragment_by_id(catalog)
    assigned_fragment_ids = [fragment_id for host in plan.hosts for fragment_id in host.fragment_ids]
    if len(assigned_fragment_ids) != len(set(assigned_fragment_ids)):
        raise ValueError("Epoch plan assigns at least one fragment more than once.")
    if set(assigned_fragment_ids) != set(fragments):
        missing = sorted(set(fragments) - set(assigned_fragment_ids))[:10]
        unknown = sorted(set(assigned_fragment_ids) - set(fragments))[:10]
        raise ValueError(f"Epoch plan fragment coverage mismatch: missing={missing}, unknown={unknown}.")
    for host_index, host in enumerate(plan.hosts):
        expected_transitions = sum(fragments[fragment_id].num_transitions for fragment_id in host.fragment_ids)
        expected_bytes = sum(fragments[fragment_id].estimated_bytes for fragment_id in host.fragment_ids)
        if host.num_transitions != expected_transitions or host.estimated_bytes != expected_bytes:
            raise ValueError(
                f"Epoch plan host {host_index} totals do not match its fragments: "
                f"transitions={host.num_transitions}/{expected_transitions}, "
                f"bytes={host.estimated_bytes}/{expected_bytes}."
            )


@contextlib.contextmanager
def _atomic_writer(path: epath.Path) -> Iterator[BinaryIO]:
    """Open `path` for writing so that it appears only once everything written to it is complete.

    A GCS object is uploaded in place: the client's writer cancels the upload when the body raises,
    and the object only exists once the upload is finalized, whereas a rename would be a server-side
    copy of the whole object. Filesystem paths are written to a temporary sibling and renamed.
    """
    local_path = _local_path(path)
    if local_path is None:
        bucket_name, object_name = gcs_mirror.parse_gcs_path(os.fspath(path))
        blob = storage.Client().bucket(bucket_name).blob(object_name, chunk_size=_GCS_UPLOAD_CHUNK_BYTES)
        with blob.open("wb", ignore_flush=True) as file:
            yield file
        return
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = local_path.with_name(f".{local_path.name}.{uuid.uuid4().hex}.partial")
    try:
        with temporary.open("wb") as file:
            yield file
        os.replace(temporary, local_path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text_atomic(chunks: Iterable[str], path: epath.Path) -> None:
    """Publish the concatenated `chunks` at `path` once all of them are written."""
    with _atomic_writer(path) as file:
        buffered_chunks: list[str] = []
        buffered_characters = 0
        for chunk in chunks:
            buffered_chunks.append(chunk)
            buffered_characters += len(chunk)
            if buffered_characters >= _WRITE_BUFFER_CHARACTERS:
                file.write("".join(buffered_chunks).encode())
                buffered_chunks.clear()
                buffered_characters = 0
        file.write("".join(buffered_chunks).encode())


def _write_json_atomic(payload: object, path: epath.Path) -> None:
    _write_text_atomic((_canonical_json(payload),), path)


def write_catalog(catalog: FragmentCatalog, path: epath.Path, *, catalog_is_validated: bool = False) -> None:
    """Atomically persist a catalog after validating its content identity.

    `catalog_is_validated` skips that validation, for a caller that has just validated the catalog.
    """
    if not catalog_is_validated:
        _validate_catalog(catalog, verify_content_hash=True)
    members = {
        "catalog_id": catalog.catalog_id,
        "total_transitions": catalog.total_transitions,
        "sources": [_source_payload(source) for source in catalog.sources],
        "version": catalog.version,
    }
    _write_text_atomic(_canonical_catalog_json_chunks(members, catalog.fragments), path)
    _write_binary_cache(path, catalog)


def _local_path(path: epath.Path) -> pathlib.Path | None:
    raw_path = os.fspath(path)
    return None if "://" in raw_path else pathlib.Path(raw_path)


def _binary_cache_path(path: pathlib.Path) -> pathlib.Path:
    return path.with_name(f".{path.name}.pickle")


def _source_fingerprint(path: pathlib.Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _write_binary_cache(path: epath.Path, value: FragmentCatalog | FragmentEpochPlan) -> None:
    local_path = _local_path(path)
    if local_path is None:
        return
    cache_path = _binary_cache_path(local_path)
    payload = {
        "version": _BINARY_CACHE_VERSION,
        "source_fingerprint": _source_fingerprint(local_path),
        "value": value,
    }
    temporary = cache_path.with_name(f"{cache_path.name}.{uuid.uuid4().hex}.partial")
    try:
        with temporary.open("wb") as file:
            pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, cache_path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_binary_cache[T](path: pathlib.Path, expected_type: type[T]) -> T | None:
    cache_path = _binary_cache_path(path)
    if not cache_path.is_file():
        return None
    try:
        with cache_path.open("rb") as file:
            payload = pickle.load(file)
    except (AttributeError, EOFError, ImportError, OSError, pickle.PickleError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("version") != _BINARY_CACHE_VERSION
        or payload.get("source_fingerprint") != _source_fingerprint(path)
        or not isinstance(payload.get("value"), expected_type)
    ):
        return None
    return payload["value"]


def _validate_catalog(
    catalog: FragmentCatalog, *, verify_content_hash: bool, verify_fragment_ids: bool = True
) -> FragmentCatalog:
    """Verify catalog structure, with full hashing required before populating the binary cache.

    ``verify_fragment_ids`` re-derives every fragment's content ID; only callers holding fragments
    whose IDs were just computed or already verified may skip it.
    """
    if type(catalog.version) is not int or catalog.version != _CATALOG_VERSION:
        raise ValueError(f"Unsupported fragment catalog version {catalog.version}.")
    if not isinstance(catalog.catalog_id, str) or not catalog.catalog_id:
        raise ValueError("Fragment catalog ID must be a non-empty string.")
    if type(catalog.total_transitions) is not int or catalog.total_transitions < 0:
        raise ValueError("Fragment catalog total transition count must be non-negative.")
    if sum(fragment.num_transitions for fragment in catalog.fragments) != catalog.total_transitions:
        raise ValueError("Fragment catalog total transition count does not match its fragments.")
    seen_fragment_ids: set[str] = set()
    sources = source_by_id(catalog)
    # Starts may repeat only across copy indices, so coverage is checked per (source, copy index).
    previous_fragment_key: tuple[dataset_shard_plan.DatasetSourceId, int, int, int] | None = None
    last_transition_start_by_source_copy: dict[tuple[dataset_shard_plan.DatasetSourceId, int], int] = {}
    fragments_are_canonically_ordered = True
    for fragment in catalog.fragments:
        if fragment.fragment_id in seen_fragment_ids:
            raise ValueError(f"Fragment IDs must be unique, got duplicate {fragment.fragment_id}.")
        seen_fragment_ids.add(fragment.fragment_id)
        fragment_key = (fragment.source_id, fragment.copy_index, fragment.episode_position, fragment.start_frames[0])
        if previous_fragment_key is not None and fragment_key <= previous_fragment_key:
            fragments_are_canonically_ordered = False
        previous_fragment_key = fragment_key
        if fragments_are_canonically_ordered:
            coverage_key = (fragment.source_id, fragment.copy_index)
            previous_transition_start = last_transition_start_by_source_copy.get(coverage_key)
            if previous_transition_start is not None and fragment.start_frames[0] <= previous_transition_start:
                raise ValueError(
                    f"Fragment catalog repeats transitions for source {fragment.source_id} copy "
                    f"{fragment.copy_index} at start {fragment.start_frames[0]}."
                )
            last_transition_start_by_source_copy[coverage_key] = fragment.start_frames[-1]
        source = sources.get(fragment.source_id)
        if source is None:
            raise ValueError(f"Fragment {fragment.fragment_id} references unknown source {fragment.source_id}.")
        if fragment.repo_id != source.repo_id:
            raise ValueError(f"Fragment {fragment.fragment_id} does not match source {source.source_id} metadata.")
        if verify_fragment_ids:
            expected_fragment_id = fragment_identity(
                source=source,
                episode_position=fragment.episode_position,
                episode_start_frame=fragment.episode_start_frame,
                start_frames=fragment.start_frames,
                payload_objects=fragment.payload_objects,
                observation_source=fragment.observation_source,
                copy_index=fragment.copy_index,
            )
            if fragment.fragment_id != expected_fragment_id:
                raise ValueError(
                    f"Fragment content hash mismatch: stored={fragment.fragment_id}, expected={expected_fragment_id}."
                )
    if not fragments_are_canonically_ordered:
        fragment_ranges_by_source_copy: dict[tuple[dataset_shard_plan.DatasetSourceId, int], list[tuple[int, int]]] = {}
        for fragment in catalog.fragments:
            fragment_ranges_by_source_copy.setdefault((fragment.source_id, fragment.copy_index), []).append(
                (fragment.start_frames[0], fragment.start_frames[-1])
            )
        for (source_id, copy_index), fragment_ranges in fragment_ranges_by_source_copy.items():
            previous_transition_start = None
            for first_start, last_start in sorted(fragment_ranges):
                if previous_transition_start is not None and first_start <= previous_transition_start:
                    raise ValueError(
                        f"Fragment catalog repeats transitions for source {source_id} copy {copy_index} at "
                        f"start {first_start}."
                    )
                previous_transition_start = last_start
    if verify_content_hash:
        expected_catalog_id = _catalog_content_hash(catalog.sources, catalog.fragments)
        if catalog.catalog_id != expected_catalog_id:
            raise ValueError(
                f"Fragment catalog content hash mismatch: stored={catalog.catalog_id}, expected={expected_catalog_id}."
            )
    return catalog


def _load_catalog_json(path: epath.Path) -> FragmentCatalog:
    payload = json.loads(path.read_text())
    version = payload.get("version") if isinstance(payload, dict) else None
    if type(version) is not int or version != _CATALOG_VERSION:
        raise ValueError(f"Unsupported fragment catalog version {version}.")
    sources = []
    for source_payload in payload["sources"]:
        raw_source = dict(source_payload)
        raw_source["source_id"] = tuple(raw_source["source_id"])
        raw_source["parquet_columns"] = tuple(raw_source["parquet_columns"])
        sources.append(FragmentSource(**raw_source))
    fragments = []
    for fragment_payload in payload["fragments"]:
        raw_fragment = dict(fragment_payload)
        raw_fragment["source_id"] = tuple(raw_fragment["source_id"])
        raw_fragment["start_frames"] = tuple(raw_fragment["start_frames"])
        raw_fragment["payload_objects"] = tuple(
            gcs_download.GcsObjectRef(**object_ref) for object_ref in raw_fragment["payload_objects"]
        )
        raw_observation_source = dict(raw_fragment["observation_source"])
        raw_observation_source["video_object"] = gcs_download.GcsObjectRef(**raw_observation_source["video_object"])
        raw_observation_source["parquet_object"] = gcs_download.GcsObjectRef(**raw_observation_source["parquet_object"])
        raw_observation_source["additional_camera_video_objects"] = tuple(
            gcs_download.GcsObjectRef(**object_ref)
            for object_ref in raw_observation_source.get("additional_camera_video_objects", ())
        )
        raw_observation_source["additional_camera_from_timestamps"] = tuple(
            raw_observation_source.get("additional_camera_from_timestamps", ())
        )
        raw_fragment["observation_source"] = ObservationFrameSource(**raw_observation_source)
        fragments.append(TransitionFragment(**raw_fragment))
    catalog = FragmentCatalog(
        catalog_id=payload["catalog_id"],
        fragments=tuple(fragments),
        total_transitions=payload["total_transitions"],
        sources=tuple(sources),
        version=version,
    )
    return _validate_catalog(catalog, verify_content_hash=True)


def _load_under_binary_cache_lock[T](local_path: pathlib.Path, load: Callable[[], T]) -> T:
    """Run `load` while holding the binary-cache lock, retrying NFS stale-handle failures.

    `filelock`'s Unix release unlinks the lock file before unlocking it, so on an NFS-shared plan
    directory a contender whose descriptor points at the old inode gets ESTALE from `flock`. Every
    host of a pod hits this at once on a cold cache. Each retry must reopen the lock, and the window
    only opens when the holder releases -- by which point the cache it wrote is visible -- so the
    retry converges on the first attempt in practice. Mirrors `optimist_core.download.maybe_download`.
    """
    lock_path = f"{_binary_cache_path(local_path)}.lock"
    for attempt in range(_STALE_LOCK_MAX_ATTEMPTS):
        try:
            with filelock.FileLock(lock_path):
                return load()
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == _STALE_LOCK_MAX_ATTEMPTS - 1:
                raise
            time.sleep(_STALE_LOCK_RETRY_SECONDS)
    raise AssertionError("unreachable: the final attempt either returns or raises")


def load_catalog(path: epath.Path) -> FragmentCatalog:
    """Load a validated catalog, caching its immutable object graph for fast restarts.

    A current binary cache is tied to the JSON file's size and modification time. Its object graph is
    structurally validated without rehashing the full catalog; JSON loads perform full content-hash
    validation before populating the cache.
    """
    local_path = _local_path(path)
    if local_path is None:
        return _load_catalog_json(path)

    cached = _load_binary_cache(local_path, FragmentCatalog)
    if cached is not None:
        return _validate_catalog(cached, verify_content_hash=False)

    def load() -> FragmentCatalog:
        cached = _load_binary_cache(local_path, FragmentCatalog)
        if cached is not None:
            return _validate_catalog(cached, verify_content_hash=False)
        catalog = _load_catalog_json(path)
        _write_binary_cache(path, catalog)
        return catalog

    return _load_under_binary_cache_lock(local_path, load)


def write_epoch_plan(plan: FragmentEpochPlan, path: epath.Path) -> None:
    _validate_epoch_plan(plan)
    payload = dataclasses.asdict(plan)
    _write_json_atomic(payload, path)
    _write_binary_cache(path, plan)


@dataclasses.dataclass(frozen=True)
class WrittenHostRuntimeBundle:
    """One process's bundle file as `write_host_runtime_bundles` published it."""

    path: epath.Path
    size_bytes: int


def write_host_runtime_bundles(
    bundles: Sequence[HostRuntimeBundle],
    directory: epath.Path,
    *,
    _bundles_are_validated: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[WrittenHostRuntimeBundle, ...]:
    """Write each process bundle atomically, then publish the completeness manifest last.

    ``_bundles_are_validated`` skips validating bundles that `build_host_runtime_bundles` just built from a validated
    catalog and plan. ``progress_callback`` receives the completed and total bundle counts as process bundle files
    are published, in process order; the manifest is written only after the last callback. Returns each written
    file's path and size, in process order.
    """
    if not bundles:
        raise ValueError("At least one host runtime bundle is required.")
    validated_bundles = (
        tuple(bundles) if _bundles_are_validated else tuple(validate_host_runtime_bundle(bundle) for bundle in bundles)
    )
    first_bundle = validated_bundles[0]
    if tuple(bundle.process_index for bundle in validated_bundles) != tuple(range(len(validated_bundles))):
        raise ValueError("Host runtime bundles must be ordered by contiguous process index.")
    if any(
        bundle.catalog_id != first_bundle.catalog_id
        or bundle.plan_id != first_bundle.plan_id
        or bundle.num_hosts != len(validated_bundles)
        for bundle in validated_bundles
    ):
        raise ValueError("Host runtime bundles do not describe one complete catalog and plan.")
    manifest_path = directory / "manifest.json"
    if directory.exists():
        raise FileExistsError(f"Host runtime bundle directory already exists: {directory}.")
    directory.mkdir(parents=True)

    def write_bundle(bundle: HostRuntimeBundle) -> tuple[WrittenHostRuntimeBundle, dict[str, object]]:
        bundle_filename = f"process-{bundle.process_index:05d}.pickle"
        bundle_payload = pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)
        with _atomic_writer(directory / bundle_filename) as file:
            file.write(bundle_payload)
        written_bundle = WrittenHostRuntimeBundle(path=directory / bundle_filename, size_bytes=len(bundle_payload))
        return written_bundle, {
            "process_index": bundle.process_index,
            "filename": bundle_filename,
            "bundle_id": bundle.bundle_id,
            "size_bytes": len(bundle_payload),
            "sha256": hashlib.sha256(bundle_payload).hexdigest(),
        }

    try:
        # Pickling holds the GIL, but uploads overlap with it and with each other.
        with concurrent.futures.ThreadPoolExecutor(max_workers=_HOST_RUNTIME_BUNDLE_WRITE_THREADS) as executor:
            written_bundles = []
            file_entries = []
            for completed_count, (written_bundle, file_entry) in enumerate(
                executor.map(write_bundle, validated_bundles), start=1
            ):
                written_bundles.append(written_bundle)
                file_entries.append(file_entry)
                if progress_callback is not None:
                    progress_callback(completed_count, len(validated_bundles))
        _write_json_atomic(
            {
                "version": _HOST_RUNTIME_BUNDLE_VERSION,
                "catalog_id": first_bundle.catalog_id,
                "catalog_total_transitions": first_bundle.catalog_total_transitions,
                "plan_id": first_bundle.plan_id,
                "epoch": first_bundle.epoch,
                "seed": first_bundle.seed,
                "num_hosts": len(validated_bundles),
                "files": file_entries,
            },
            manifest_path,
        )
    except BaseException:
        for child in directory.iterdir():
            child.unlink(missing_ok=True)
        directory.rmdir()
        raise
    return tuple(written_bundles)


def load_host_runtime_bundle(directory: epath.Path, *, process_index: int) -> HostRuntimeBundle:
    """Load and verify one process's compact runtime bundle without touching the full catalog."""
    if type(process_index) is not int or process_index < 0:
        raise ValueError("process_index must be a non-negative integer.")
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Host runtime bundle manifest does not exist: {manifest_path}.")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get("version") != _HOST_RUNTIME_BUNDLE_VERSION:
        raise ValueError(f"Unsupported host runtime bundle manifest at {manifest_path}.")
    num_hosts = manifest.get("num_hosts")
    if type(num_hosts) is not int or not 0 <= process_index < num_hosts:
        raise IndexError(f"Process index {process_index} is outside the host runtime bundle manifest.")
    file_entries = manifest.get("files")
    if not isinstance(file_entries, list) or len(file_entries) != num_hosts:
        raise ValueError(f"Host runtime bundle manifest is incomplete at {manifest_path}.")
    process_entries = [
        entry for entry in file_entries if isinstance(entry, dict) and entry.get("process_index") == process_index
    ]
    if len(process_entries) != 1:
        raise ValueError(f"Host runtime bundle manifest has no unique entry for process {process_index}.")
    process_entry = process_entries[0]
    bundle_filename = process_entry.get("filename")
    if not isinstance(bundle_filename, str) or bundle_filename != f"process-{process_index:05d}.pickle":
        raise ValueError(f"Host runtime bundle manifest has an invalid filename for process {process_index}.")
    bundle_path = directory / bundle_filename
    bundle_payload = bundle_path.read_bytes()
    if len(bundle_payload) != process_entry.get("size_bytes") or hashlib.sha256(bundle_payload).hexdigest() != (
        process_entry.get("sha256")
    ):
        raise ValueError(f"Host runtime bundle file checksum mismatch: {bundle_path}.")
    try:
        bundle = pickle.loads(bundle_payload)
    except (AttributeError, EOFError, ImportError, pickle.PickleError) as error:
        raise ValueError(f"Could not load host runtime bundle {bundle_path}.") from error
    if not isinstance(bundle, HostRuntimeBundle):
        raise TypeError(f"Host runtime bundle file contains {type(bundle).__name__}, expected HostRuntimeBundle.")
    validate_host_runtime_bundle(bundle)
    expected_manifest_fields = {
        "catalog_id": bundle.catalog_id,
        "catalog_total_transitions": bundle.catalog_total_transitions,
        "plan_id": bundle.plan_id,
        "epoch": bundle.epoch,
        "seed": bundle.seed,
        "num_hosts": bundle.num_hosts,
    }
    mismatches = {
        key: (manifest.get(key), value) for key, value in expected_manifest_fields.items() if manifest.get(key) != value
    }
    if process_entry.get("bundle_id") != bundle.bundle_id:
        mismatches["bundle_id"] = (process_entry.get("bundle_id"), bundle.bundle_id)
    if mismatches:
        raise ValueError(f"Host runtime bundle does not match its manifest: {mismatches}.")
    return bundle


def _validate_epoch_plan(plan: FragmentEpochPlan) -> FragmentEpochPlan:
    if type(plan.version) is not int or plan.version != _EPOCH_PLAN_VERSION:
        raise ValueError(f"Unsupported fragment epoch-plan version {plan.version}.")
    if not isinstance(plan.plan_id, str) or not plan.plan_id:
        raise ValueError("Fragment epoch-plan ID must be a non-empty string.")
    if not isinstance(plan.catalog_id, str) or not plan.catalog_id:
        raise ValueError("Fragment epoch-plan catalog ID must be a non-empty string.")
    if any(type(value) is not int for value in (plan.epoch, plan.seed)):
        raise ValueError("Fragment epoch-plan epoch and seed must be integers.")
    if plan.epoch < 0 or plan.seed < 0:
        raise ValueError("Fragment epoch-plan epoch and seed must be non-negative.")
    if not plan.hosts:
        raise ValueError("Fragment epoch plan must contain at least one host.")
    for host_index, host in enumerate(plan.hosts):
        if any(type(value) is not int for value in (host.num_transitions, host.estimated_bytes)):
            raise ValueError(f"Fragment epoch-plan host {host_index} totals must be integers.")
        if host.num_transitions < 0 or host.estimated_bytes < 0:
            raise ValueError(f"Fragment epoch-plan host {host_index} has negative totals.")
        if any(not isinstance(fragment_id, str) or not fragment_id for fragment_id in host.fragment_ids):
            raise ValueError(f"Fragment epoch-plan host {host_index} has invalid fragment IDs.")
        if len(host.fragment_ids) != len(set(host.fragment_ids)):
            raise ValueError(f"Fragment epoch-plan host {host_index} repeats a fragment ID.")
    expected_plan_id = _content_hash(
        {
            "version": plan.version,
            "catalog_id": plan.catalog_id,
            "epoch": plan.epoch,
            "seed": plan.seed,
            "hosts": [dataclasses.asdict(host) for host in plan.hosts],
        }
    )
    if plan.plan_id != expected_plan_id:
        raise ValueError(
            f"Fragment epoch-plan content hash mismatch: stored={plan.plan_id}, expected={expected_plan_id}."
        )
    return plan


def _load_epoch_plan_json(path: epath.Path) -> FragmentEpochPlan:
    payload = json.loads(path.read_text())
    plan = FragmentEpochPlan(
        plan_id=payload["plan_id"],
        catalog_id=payload["catalog_id"],
        epoch=payload["epoch"],
        seed=payload["seed"],
        hosts=tuple(
            HostFragmentPlan(
                fragment_ids=tuple(host["fragment_ids"]),
                num_transitions=host["num_transitions"],
                estimated_bytes=host["estimated_bytes"],
            )
            for host in payload["hosts"]
        ),
        version=payload["version"],
    )
    return _validate_epoch_plan(plan)


def load_epoch_plan(path: epath.Path) -> FragmentEpochPlan:
    local_path = _local_path(path)
    if local_path is None:
        return _load_epoch_plan_json(path)

    cached = _load_binary_cache(local_path, FragmentEpochPlan)
    if cached is not None:
        return _validate_epoch_plan(cached)

    def load() -> FragmentEpochPlan:
        cached = _load_binary_cache(local_path, FragmentEpochPlan)
        if cached is not None:
            return _validate_epoch_plan(cached)
        plan = _load_epoch_plan_json(path)
        _write_binary_cache(path, plan)
        return plan

    return _load_under_binary_cache_lock(local_path, load)
