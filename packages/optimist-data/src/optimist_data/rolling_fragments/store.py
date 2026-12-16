"""Atomic fragment assembly and shared content-addressed payload caching."""

from collections import Counter
from collections import OrderedDict
from collections.abc import Iterable
import dataclasses
import errno
import hashlib
import json
import logging
import os
import pathlib
import shutil
import threading
import time
import uuid

from google.cloud import storage
import pyarrow.parquet as pq

from optimist_core import gcs_download
from optimist_data.rolling_fragments import cache as rolling_fragment_cache
from optimist_data.rolling_fragments import materializer as rolling_fragment_materializer
from optimist_data.rolling_fragments import plan as rolling_fragment_plan

_PAYLOAD_CACHE_VERSION = 2
_PARQUET_PROJECTION_VERSION = 1
# Bump when `fetch_episode_video_parts` changes which bytes it fetches, so entries written before are refetched.
_EPISODE_VIDEO_VERSION = 1
_SPARSE_COPY_CHUNK_BYTES = 8 * 1024 * 1024
_FRAGMENT_MANIFEST_VERSION = 7
_RAW_VIDEO_CAPACITY_WAIT_TIMEOUT_SECONDS = 300.0


@dataclasses.dataclass(frozen=True)
class RawVideoCacheMetrics:
    """Cumulative raw-video lease-preparation activity and observed wall time.

    Counters are per raw video, so a transition of a per-camera source adds one request per camera
    video. Download counters record selected remote fetches, including attempts that fail after
    selection. ``downloaded_bytes`` counts what was fetched, which for a video that packs many
    episodes is what `fetch_episode_video_parts` fetches for its episode.
    """

    requests: int
    ram_cache_misses: int
    backing_cache_hits: int
    downloads: int
    downloaded_bytes: int
    prepare_seconds: float


@dataclasses.dataclass(frozen=True)
class FragmentMaterializationMetrics:
    """Cumulative measurements for successful ``FragmentStore.materialize`` calls; ``fragments`` includes cache hits."""

    fragments: int = 0
    cache_hits: int = 0
    total_seconds: float = 0.0
    payload_seconds: float = 0.0
    fragment_publish_seconds: float = 0.0


@dataclasses.dataclass(frozen=True)
class _FragmentMaterializationSample:
    cache_hit: bool
    total_seconds: float = 0.0
    payload_seconds: float = 0.0
    fragment_publish_seconds: float = 0.0


def _payload_identity(
    object_ref: gcs_download.GcsObjectRef,
    parquet_columns: tuple[str, ...] | None,
    episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None,
    parquet_episode_index: int | None,
) -> dict[str, object]:
    identity: dict[str, object] = {"source": dataclasses.asdict(object_ref)}
    if parquet_columns is not None:
        identity["parquet_projection"] = {
            "version": _PARQUET_PROJECTION_VERSION,
            "columns": list(parquet_columns),
        }
        if parquet_episode_index is not None:
            # Absent for whole-table projections, so their entries keep their keys.
            identity["parquet_projection"]["episode_index"] = parquet_episode_index
    if episode_video is not None:
        identity["episode_video"] = {"version": _EPISODE_VIDEO_VERSION, **dataclasses.asdict(episode_video)}
    return identity


def _payload_key(
    object_ref: gcs_download.GcsObjectRef,
    parquet_columns: tuple[str, ...] | None = None,
    episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None = None,
    parquet_episode_index: int | None = None,
) -> str:
    payload = json.dumps(
        _payload_identity(object_ref, parquet_columns, episode_video, parquet_episode_index),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclasses.dataclass(frozen=True)
class _RawVideo:
    """One video a raw-video fragment stages: a whole object, or its episode's part of one that packs many."""

    object_ref: gcs_download.GcsObjectRef
    episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None

    @property
    def key(self) -> str:
        return _payload_key(self.object_ref, episode_video=self.episode_video)


def _raw_videos(fragment: rolling_fragment_plan.TransitionFragment) -> tuple[_RawVideo, ...]:
    """The videos the loader decodes for ``fragment``'s episode, in tile order."""
    source = fragment.observation_source
    return tuple(
        _RawVideo(
            object_ref,
            None
            if source.episode_length is None
            else rolling_fragment_materializer.EpisodeVideoSpan(from_timestamp, source.episode_length),
        )
        for object_ref, from_timestamp in zip(source.video_objects, source.video_from_timestamps, strict=True)
    )


def _copy_file_keeping_holes(source: pathlib.Path, destination: pathlib.Path) -> None:
    """Copy ``source`` to ``destination`` without allocating its holes, which `shutil.copyfile` would fill."""
    with source.open("rb") as source_file, destination.open("wb") as destination_file:
        size = os.fstat(source_file.fileno()).st_size
        # Sized first for the reason `EpisodeVideoParts.write` is: XFS fills its preallocation past a growing file's
        # end with zeros when a later write lands beyond it.
        destination_file.truncate(size)
        offset = 0
        while offset < size:
            try:
                data_start = os.lseek(source_file.fileno(), offset, os.SEEK_DATA)
            except OSError as error:
                # ENXIO: only a hole remains between `offset` and the end of the file.
                if error.errno != errno.ENXIO:
                    raise
                break
            data_stop = os.lseek(source_file.fileno(), data_start, os.SEEK_HOLE)
            position = data_start
            while position < data_stop:
                chunk = os.pread(source_file.fileno(), min(_SPARSE_COPY_CHUNK_BYTES, data_stop - position), position)
                if not chunk:
                    raise OSError(f"Unexpected end of {source} at byte {position}.")
                os.pwrite(destination_file.fileno(), chunk, position)
                position += len(chunk)
            offset = data_stop


def _safe_relative_path(name: str) -> pathlib.PurePosixPath:
    path = pathlib.PurePosixPath(name)
    if path == pathlib.PurePosixPath(".") or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Object name is not a safe relative path: {name!r}.")
    return path


def _payload_path(root: pathlib.Path, object_ref: gcs_download.GcsObjectRef) -> pathlib.Path:
    bucket = _safe_relative_path(object_ref.bucket)
    if len(bucket.parts) != 1:
        raise ValueError(f"GCS bucket must be one safe path component: {object_ref.bucket!r}.")
    object_name = _safe_relative_path(object_ref.object_name)
    return root.joinpath("payloads", *bucket.parts, *object_name.parts)


class _SharedObjectCache:
    """Cache immutable source objects, Parquet projections of them, or episodes' parts of packed videos."""

    def __init__(
        self,
        root: pathlib.Path,
        *,
        client: storage.Client | None = None,
        max_connections: int = 8,
    ) -> None:
        if max_connections <= 0:
            raise ValueError("max_connections must be positive.")
        self._root = root
        self._incoming = root / "incoming"
        self._ready = root / "ready"
        self._client = client
        self._max_connections = max_connections
        self._initialize_lock = threading.Lock()
        self._initialized = False
        self._key_locks_guard = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}

    def initialize(self) -> None:
        with self._initialize_lock:
            if self._initialized:
                return
            self._incoming.mkdir(parents=True, exist_ok=True)
            self._ready.mkdir(parents=True, exist_ok=True)
            for path in self._incoming.iterdir():
                if path.name.endswith(".partial"):
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
            self._initialized = True

    def _key_lock(
        self,
        object_ref: gcs_download.GcsObjectRef,
        parquet_columns: tuple[str, ...] | None,
        episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None,
        parquet_episode_index: int | None,
    ) -> threading.Lock:
        key = _payload_key(object_ref, parquet_columns, episode_video, parquet_episode_index)
        with self._key_locks_guard:
            return self._key_locks.setdefault(key, threading.Lock())

    def _ready_path(
        self,
        object_ref: gcs_download.GcsObjectRef,
        parquet_columns: tuple[str, ...] | None,
        episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None,
        parquet_episode_index: int | None,
    ) -> pathlib.Path:
        return self._ready / _payload_key(object_ref, parquet_columns, episode_video, parquet_episode_index)

    def payload_path(
        self,
        object_ref: gcs_download.GcsObjectRef,
        parquet_columns: tuple[str, ...] | None = None,
        *,
        episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None = None,
        parquet_episode_index: int | None = None,
    ) -> pathlib.Path:
        return self._ready_path(object_ref, parquet_columns, episode_video, parquet_episode_index) / "payload"

    def contains(
        self,
        object_ref: gcs_download.GcsObjectRef,
        parquet_columns: tuple[str, ...] | None = None,
        *,
        episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None = None,
        parquet_episode_index: int | None = None,
    ) -> bool:
        return self._matches(
            self._ready_path(object_ref, parquet_columns, episode_video, parquet_episode_index),
            object_ref,
            parquet_columns,
            episode_video,
            parquet_episode_index,
        )

    def _matches(
        self,
        path: pathlib.Path,
        object_ref: gcs_download.GcsObjectRef,
        parquet_columns: tuple[str, ...] | None,
        episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None,
        parquet_episode_index: int | None,
    ) -> bool:
        manifest_path = path / "manifest.json"
        payload_path = path / "payload"
        if not manifest_path.is_file() or not payload_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            return False
        if not isinstance(manifest, dict):
            return False
        return (
            manifest.get("version") == _PAYLOAD_CACHE_VERSION
            and manifest.get("identity")
            == _payload_identity(object_ref, parquet_columns, episode_video, parquet_episode_index)
            and payload_path.stat().st_size == manifest.get("payload_size")
            and self._projection_matches(payload_path, manifest, parquet_columns)
        )

    @staticmethod
    def _projection_matches(
        payload_path: pathlib.Path,
        manifest: dict[str, object],
        parquet_columns: tuple[str, ...] | None,
    ) -> bool:
        if parquet_columns is None:
            return "parquet_num_rows" not in manifest
        try:
            parquet = pq.ParquetFile(payload_path)
        except (OSError, ValueError):
            return False
        return parquet.schema_arrow.names == list(parquet_columns) and parquet.metadata.num_rows == manifest.get(
            "parquet_num_rows"
        )

    def materialize(
        self,
        object_ref: gcs_download.GcsObjectRef,
        *,
        parquet_columns: tuple[str, ...] | None = None,
        episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None = None,
        parquet_episode_index: int | None = None,
        episode_video_parts: rolling_fragment_materializer.EpisodeVideoParts | None = None,
    ) -> pathlib.Path:
        """Return a verified local source object, projected Parquet, or episode video path.

        ``parquet_episode_index`` keeps only that episode's rows of a projected Parquet (see
        `project_parquet_file`).

        An episode video is written from ``episode_video_parts``, the `fetch_episode_video_parts` result for
        ``episode_video``. They are passed in rather than fetched here so that cache space for their size can
        be reserved before they are written.
        """
        if (episode_video is None) != (episode_video_parts is None):
            raise ValueError("An episode video is materialized from the parts fetched for it.")
        if episode_video is not None and parquet_columns is not None:
            raise ValueError("A Parquet projection cannot also be an episode video.")
        if parquet_episode_index is not None and parquet_columns is None:
            raise ValueError("An episode's rows are selected only in a Parquet projection.")
        self.initialize()
        with self._key_lock(object_ref, parquet_columns, episode_video, parquet_episode_index):
            ready_path = self._ready_path(object_ref, parquet_columns, episode_video, parquet_episode_index)
            if self._matches(ready_path, object_ref, parquet_columns, episode_video, parquet_episode_index):
                os.utime(ready_path)
                return ready_path / "payload"
            key = _payload_key(object_ref, parquet_columns, episode_video, parquet_episode_index)
            temporary = self._incoming / f"{key}.{uuid.uuid4().hex}.partial"
            temporary.mkdir(parents=True)
            try:
                parquet_num_rows = None
                if episode_video_parts is not None:
                    episode_video_parts.write(temporary / "payload", size_bytes=object_ref.size_bytes)
                else:
                    download_root = temporary / "download"
                    gcs_download.materialize_objects(
                        (object_ref,),
                        str(download_root),
                        client=self._client,
                        max_connections=self._max_connections,
                    )
                    downloaded = download_root.joinpath(*_safe_relative_path(object_ref.object_name).parts)
                    if downloaded.stat().st_size != object_ref.size_bytes:
                        raise OSError(
                            f"Cached object {object_ref.object_name!r} has {downloaded.stat().st_size} bytes, "
                            f"expected {object_ref.size_bytes}."
                        )
                    if parquet_columns is None:
                        os.replace(downloaded, temporary / "payload")
                    else:
                        parquet_num_rows = rolling_fragment_materializer.project_parquet_file(
                            downloaded,
                            temporary / "payload",
                            parquet_columns,
                            max_output_bytes=rolling_fragment_materializer.parquet_projection_size_limit(
                                object_ref.size_bytes
                            ),
                            episode_index=parquet_episode_index,
                        )
                    shutil.rmtree(download_root)
                manifest = {
                    "version": _PAYLOAD_CACHE_VERSION,
                    "identity": _payload_identity(object_ref, parquet_columns, episode_video, parquet_episode_index),
                    "payload_size": (temporary / "payload").stat().st_size,
                }
                if parquet_num_rows is not None:
                    manifest["parquet_num_rows"] = parquet_num_rows
                (temporary / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
                cache_hit = self._publish_prepared_entry(
                    temporary, ready_path, object_ref, parquet_columns, episode_video, parquet_episode_index
                )
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            if cache_hit:
                return ready_path / "payload"
            if not self._matches(ready_path, object_ref, parquet_columns, episode_video, parquet_episode_index):
                raise RuntimeError(f"Published object cache entry failed verification: {ready_path}.")
            return ready_path / "payload"

    def materialize_from_local(
        self,
        object_ref: gcs_download.GcsObjectRef,
        source_path: pathlib.Path,
        *,
        episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None = None,
    ) -> pathlib.Path:
        """Atomically publish an immutable object or episode video copied from another local cache."""
        self.initialize()
        with self._key_lock(object_ref, None, episode_video, None):
            ready_path = self._ready_path(object_ref, None, episode_video, None)
            if self._matches(ready_path, object_ref, None, episode_video, None):
                os.utime(ready_path)
                return ready_path / "payload"
            if source_path.stat().st_size != object_ref.size_bytes:
                raise OSError(
                    f"Backing object {source_path!s} has {source_path.stat().st_size} bytes, "
                    f"expected {object_ref.size_bytes}."
                )
            key = _payload_key(object_ref, episode_video=episode_video)
            temporary = self._incoming / f"{key}.{uuid.uuid4().hex}.partial"
            temporary.mkdir(parents=True)
            try:
                _copy_file_keeping_holes(source_path, temporary / "payload")
                manifest = {
                    "version": _PAYLOAD_CACHE_VERSION,
                    "identity": _payload_identity(object_ref, None, episode_video, None),
                    "payload_size": object_ref.size_bytes,
                }
                (temporary / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
                cache_hit = self._publish_prepared_entry(temporary, ready_path, object_ref, None, episode_video, None)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            if cache_hit:
                return ready_path / "payload"
            if not self._matches(ready_path, object_ref, None, episode_video, None):
                raise RuntimeError(f"Published local cache copy failed verification: {ready_path}.")
            return ready_path / "payload"

    def _publish_prepared_entry(
        self,
        temporary: pathlib.Path,
        ready_path: pathlib.Path,
        object_ref: gcs_download.GcsObjectRef,
        parquet_columns: tuple[str, ...] | None,
        episode_video: rolling_fragment_materializer.EpisodeVideoSpan | None,
        parquet_episode_index: int | None,
    ) -> bool:
        """Publish the prepared entry and return whether an equivalent entry won the race."""
        if ready_path.exists():
            if self._matches(ready_path, object_ref, parquet_columns, episode_video, parquet_episode_index):
                os.utime(ready_path)
                return True
            shutil.rmtree(ready_path)
        os.replace(temporary, ready_path)
        return False

    @staticmethod
    def _allocated_bytes(path: pathlib.Path) -> int:
        return sum(entry.stat(follow_symlinks=False).st_blocks * 512 for entry in path.rglob("*"))

    def entries(self) -> tuple[tuple[str, int, int], ...]:
        """Return cache key, directory ``st_mtime_ns``, and allocated blocks for reconciliation."""
        if not self._ready.exists():
            return ()
        return tuple(
            (path.name, path.stat().st_mtime_ns, self._allocated_bytes(path)) for path in self._ready.iterdir()
        )

    def allocated_bytes(self, key: str) -> int:
        path = self._ready / key
        return self._allocated_bytes(path) if path.exists() else 0

    def touch(self, key: str) -> None:
        path = self._ready / key
        if path.exists():
            os.utime(path)

    def device_id(self) -> int:
        return self._root.stat().st_dev

    def free_bytes(self) -> int:
        stats = os.statvfs(self._root)
        return stats.f_bavail * stats.f_frsize

    def total_bytes(self) -> int:
        stats = os.statvfs(self._root)
        return stats.f_blocks * stats.f_frsize

    def remove(self, keys: Iterable[str]) -> tuple[str, ...]:
        removed = []
        for key in set(keys):
            path = self._ready / key
            if path.exists():
                shutil.rmtree(path)
                removed.append(key)
        return tuple(sorted(removed))


class FragmentStore:
    """Materialize artifacts under immutable fragment identities and retire their resident contents."""

    def __init__(
        self,
        layout: rolling_fragment_cache.FragmentCacheLayout,
        catalog: rolling_fragment_plan.FragmentCatalog,
        *,
        client: storage.Client | None = None,
        max_connections: int = 8,
        raw_video_cache_bytes: int | None = 0,
        minimum_free_bytes: int = 0,
        raw_video_backing_cache_root: pathlib.Path | None = None,
        raw_video_backing_cache_bytes: int | None = 0,
        raw_video_backing_cache_minimum_free_bytes: int = 0,
    ) -> None:
        self._layout = layout
        self._fragments = rolling_fragment_plan.fragment_by_id(catalog)
        self._parquet_columns_by_source = {source.source_id: source.parquet_columns for source in catalog.sources}
        self._client = client
        self._max_connections = max_connections
        optional_byte_limits = (raw_video_cache_bytes, raw_video_backing_cache_bytes)
        required_byte_limits = (minimum_free_bytes, raw_video_backing_cache_minimum_free_bytes)
        if any(value is not None and (type(value) is not int or value < 0) for value in optional_byte_limits) or any(
            type(value) is not int or value < 0 for value in required_byte_limits
        ):
            raise ValueError("Raw-video cache byte limits must be non-negative integers.")
        backing_cache_has_capacity = raw_video_backing_cache_bytes is None or raw_video_backing_cache_bytes > 0
        if (raw_video_backing_cache_root is not None) != backing_cache_has_capacity:
            raise ValueError("raw_video_backing_cache_root requires positive cache bytes or a floor-only None limit.")
        if raw_video_backing_cache_root is None and raw_video_backing_cache_minimum_free_bytes != 0:
            raise ValueError("raw_video_backing_cache_minimum_free_bytes requires an enabled backing cache.")
        self._raw_video_cache_bytes = raw_video_cache_bytes
        self._minimum_free_bytes = minimum_free_bytes
        self._raw_video_backing_cache_bytes = raw_video_backing_cache_bytes
        self._raw_video_backing_cache_minimum_free_bytes = raw_video_backing_cache_minimum_free_bytes
        self._raw_video_keys = {video.key for fragment in catalog.fragments for video in _raw_videos(fragment)}
        self._payload_refcounts: Counter[str] = Counter()
        self._payload_keys_by_fragment: dict[str, tuple[str, ...]] = {}
        self._materializing_payload_keys: Counter[str] = Counter()
        # Payload keys fetched by `prestage` and protected from collection until the fragment's `materialize`.
        self._prestaged_payload_keys: dict[str, tuple[str, ...]] = {}
        self._cached_payload_keys: set[str] = set()
        self._raw_video_lru: OrderedDict[str, int] = OrderedDict()
        self._raw_video_lru_bytes = 0
        self._backing_video_cached_keys: set[str] = set()
        self._backing_video_lru: OrderedDict[str, int] = OrderedDict()
        self._backing_video_lru_bytes = 0
        self._payload_index_initialized = False
        self._lease_video_keys: dict[str, tuple[str, ...]] = {}
        self._leased_video_key_counts: Counter[str] = Counter()
        self._pending_video_bytes: dict[str, int] = {}
        self._pending_backing_video_bytes: dict[str, int] = {}
        self._video_caches_share_filesystem = False
        self._raw_video_requests = 0
        self._raw_video_ram_cache_misses = 0
        self._raw_video_backing_cache_hits = 0
        self._raw_video_downloads = 0
        self._raw_video_downloaded_bytes = 0
        self._raw_video_prepare_seconds = 0.0
        self._fragment_materialization_metrics = FragmentMaterializationMetrics()
        self._fragment_metrics_lock = threading.Lock()
        self._lock = threading.Lock()
        self._capacity_condition = threading.Condition(self._lock)
        self._payload_cache = _SharedObjectCache(
            layout.root / "payload_cache",
            client=client,
            max_connections=max_connections,
        )
        self._raw_video_backing_cache = (
            None
            if raw_video_backing_cache_root is None
            else _SharedObjectCache(
                raw_video_backing_cache_root,
                client=client,
                max_connections=max_connections,
            )
        )

    @staticmethod
    def _retained_payload_objects(
        fragment: rolling_fragment_plan.TransitionFragment,
    ) -> tuple[gcs_download.GcsObjectRef, ...]:
        video_objects = fragment.observation_source.video_objects
        return tuple(object_ref for object_ref in fragment.payload_objects if object_ref not in video_objects)

    def _raw_video_link_matches(
        self,
        path: pathlib.Path,
        fragment: rolling_fragment_plan.TransitionFragment,
    ) -> bool:
        for video in _raw_videos(fragment):
            link_path = _payload_path(path, video.object_ref)
            expected = self._payload_cache.payload_path(video.object_ref, episode_video=video.episode_video)
            if not link_path.is_symlink() or link_path.resolve(strict=False) != expected.resolve(strict=False):
                return False
        return True

    def _parquet_projection_columns(
        self,
        fragment: rolling_fragment_plan.TransitionFragment,
        object_ref: gcs_download.GcsObjectRef,
    ) -> tuple[str, ...] | None:
        if object_ref == fragment.observation_source.parquet_object:
            return self._parquet_columns_by_source[fragment.source_id]
        return None

    @staticmethod
    def _parquet_episode_index(
        fragment: rolling_fragment_plan.TransitionFragment,
        object_ref: gcs_download.GcsObjectRef,
    ) -> int | None:
        """The episode whose rows the fragment reads from a table that packs many episodes, else None."""
        source = fragment.observation_source
        if object_ref == source.parquet_object and source.episode_length is not None:
            return source.episode_field_index
        return None

    def _payload_keys(self, fragment: rolling_fragment_plan.TransitionFragment) -> tuple[str, ...]:
        return tuple(
            _payload_key(
                object_ref,
                self._parquet_projection_columns(fragment, object_ref),
                parquet_episode_index=self._parquet_episode_index(fragment, object_ref),
            )
            for object_ref in self._retained_payload_objects(fragment)
        )

    def initialize(self) -> None:
        self._layout.initialize()
        self._payload_cache.initialize()
        with self._capacity_condition:
            self._ensure_payload_index()

    def _ensure_payload_index(self) -> None:
        if self._payload_index_initialized:
            return
        self._layout.initialize()
        self._payload_cache.initialize()
        if self._raw_video_backing_cache is not None:
            self._raw_video_backing_cache.initialize()
            self._video_caches_share_filesystem = (
                self._payload_cache.device_id() == self._raw_video_backing_cache.device_id()
            )
        self._rebuild_payload_index()
        self._payload_index_initialized = True

    def _rebuild_payload_index(self) -> None:
        self._payload_refcounts.clear()
        self._payload_keys_by_fragment.clear()
        self._raw_video_lru.clear()
        self._raw_video_lru_bytes = 0
        self._backing_video_lru.clear()
        self._backing_video_lru_bytes = 0
        if self._layout.ready.exists():
            for fragment_path in self._layout.ready.iterdir():
                fragment = self._fragments.get(fragment_path.name)
                if fragment is None or not self._fragment_payloads_match(fragment_path, fragment):
                    continue
                keys = self._payload_keys(fragment)
                self._payload_keys_by_fragment[fragment_path.name] = keys
                self._payload_refcounts.update(keys)

        entries = self._payload_cache.entries()
        self._cached_payload_keys = {key for key, _, _ in entries}
        raw_entries = sorted(
            (
                (key, modified_ns, allocated_bytes)
                for key, modified_ns, allocated_bytes in entries
                if key in self._raw_video_keys and key not in self._payload_refcounts
            ),
            key=lambda entry: entry[1],
        )
        for key, _, allocated_bytes in raw_entries:
            self._raw_video_lru[key] = allocated_bytes
            self._raw_video_lru_bytes += allocated_bytes
        if self._raw_video_backing_cache is not None:
            backing_entries = self._raw_video_backing_cache.entries()
            self._backing_video_cached_keys = {key for key, _, _ in backing_entries}
            for key, _, allocated_bytes in sorted(backing_entries, key=lambda entry: entry[1]):
                if key not in self._raw_video_keys:
                    self._raw_video_backing_cache.remove((key,))
                    self._backing_video_cached_keys.discard(key)
                    continue
                self._backing_video_lru[key] = allocated_bytes
                self._backing_video_lru_bytes += allocated_bytes
        else:
            self._backing_video_cached_keys.clear()
        primary_required_free_bytes = self._primary_required_free_bytes()
        self._collect_unreferenced_payloads(minimum_free_bytes=primary_required_free_bytes)
        self._evict_backing_video_lru(
            lru_bytes=self._raw_video_backing_cache_bytes,
            minimum_free_bytes=(
                primary_required_free_bytes
                if self._video_caches_share_filesystem
                else self._backing_required_free_bytes()
            ),
        )

    def _track_fragment(self, fragment_id: str, payload_keys: tuple[str, ...]) -> None:
        if fragment_id in self._payload_keys_by_fragment:
            self._untrack_fragment(fragment_id)
        self._payload_keys_by_fragment[fragment_id] = payload_keys
        self._payload_refcounts.update(payload_keys)
        for key in payload_keys:
            self._pin_raw_video(key)

    def _untrack_fragment(self, fragment_id: str) -> tuple[str, ...]:
        keys = self._payload_keys_by_fragment.pop(fragment_id, ())
        for key in keys:
            self._payload_refcounts[key] -= 1
            if self._payload_refcounts[key] == 0:
                del self._payload_refcounts[key]
                if key in self._raw_video_keys:
                    self._cache_unpinned_raw_video(key)
        return keys

    def _remove_cached_keys(self, keys: Iterable[str]) -> tuple[str, ...]:
        removed = self._payload_cache.remove(set(keys) - self._materializing_payload_keys.keys())
        self._cached_payload_keys.difference_update(removed)
        for key in removed:
            allocated_bytes = self._raw_video_lru.pop(key, 0)
            self._raw_video_lru_bytes -= allocated_bytes
        return removed

    def _pin_raw_video(self, video_key: str) -> None:
        allocated_bytes = self._raw_video_lru.pop(video_key, 0)
        self._raw_video_lru_bytes -= allocated_bytes
        backing_allocated_bytes = self._backing_video_lru.pop(video_key, 0)
        self._backing_video_lru_bytes -= backing_allocated_bytes

    def _cache_unpinned_raw_video(self, video_key: str) -> None:
        if (
            video_key in self._payload_refcounts
            or video_key in self._leased_video_key_counts
            or video_key in self._pending_video_bytes
        ):
            return
        if video_key in self._cached_payload_keys:
            self._payload_cache.touch(video_key)
            allocated_bytes = self._payload_cache.allocated_bytes(video_key)
            previous_bytes = self._raw_video_lru.pop(video_key, 0)
            self._raw_video_lru_bytes += allocated_bytes - previous_bytes
            self._raw_video_lru[video_key] = allocated_bytes
        if self._raw_video_backing_cache is not None and video_key in self._backing_video_cached_keys:
            self._raw_video_backing_cache.touch(video_key)
            backing_allocated_bytes = self._raw_video_backing_cache.allocated_bytes(video_key)
            previous_backing_bytes = self._backing_video_lru.pop(video_key, 0)
            self._backing_video_lru_bytes += backing_allocated_bytes - previous_backing_bytes
            self._backing_video_lru[video_key] = backing_allocated_bytes

    def _evict_raw_video_lru(self, *, lru_bytes: int | None, minimum_free_bytes: int) -> tuple[str, ...]:
        removed = []
        free_bytes = self._layout.free_bytes()
        while self._raw_video_lru and (
            (lru_bytes is not None and self._raw_video_lru_bytes > lru_bytes) or free_bytes < minimum_free_bytes
        ):
            key, allocated_bytes = self._raw_video_lru.popitem(last=False)
            self._raw_video_lru_bytes -= allocated_bytes
            removed.extend(self._payload_cache.remove((key,)))
            self._cached_payload_keys.discard(key)
            free_bytes = self._layout.free_bytes()
        return tuple(removed)

    def _evict_backing_video_lru(self, *, lru_bytes: int | None, minimum_free_bytes: int) -> tuple[str, ...]:
        if self._raw_video_backing_cache is None:
            return ()
        removed = []
        free_bytes = self._raw_video_backing_cache.free_bytes()
        while self._backing_video_lru and (
            (lru_bytes is not None and self._backing_video_lru_bytes > lru_bytes) or free_bytes < minimum_free_bytes
        ):
            key, allocated_bytes = self._backing_video_lru.popitem(last=False)
            self._backing_video_lru_bytes -= allocated_bytes
            removed.extend(self._raw_video_backing_cache.remove((key,)))
            self._backing_video_cached_keys.discard(key)
            free_bytes = self._raw_video_backing_cache.free_bytes()
        return tuple(removed)

    def _primary_required_free_bytes(self, *, additional_bytes: int = 0) -> int:
        if self._video_caches_share_filesystem:
            return (
                max(self._minimum_free_bytes, self._raw_video_backing_cache_minimum_free_bytes)
                + sum(self._pending_video_bytes.values())
                + sum(self._pending_backing_video_bytes.values())
                + additional_bytes
            )
        return self._minimum_free_bytes + sum(self._pending_video_bytes.values()) + additional_bytes

    def _backing_required_free_bytes(self, *, additional_bytes: int = 0) -> int:
        if self._video_caches_share_filesystem:
            return self._primary_required_free_bytes(additional_bytes=additional_bytes)
        return (
            self._raw_video_backing_cache_minimum_free_bytes
            + sum(self._pending_backing_video_bytes.values())
            + additional_bytes
        )

    def _wait_for_video_capacity(self, *, deadline: float, reason: str) -> None:
        remaining_seconds = deadline - time.monotonic()
        if remaining_seconds <= 0:
            raise TimeoutError(
                f"Timed out after {_RAW_VIDEO_CAPACITY_WAIT_TIMEOUT_SECONDS:g} seconds waiting for {reason}."
            )
        self._capacity_condition.wait(timeout=min(0.1, remaining_seconds))

    def _evict_unpinned_videos_to_limits(self) -> None:
        primary_required_free_bytes = self._primary_required_free_bytes()
        self._evict_raw_video_lru(
            lru_bytes=self._raw_video_cache_bytes,
            minimum_free_bytes=primary_required_free_bytes,
        )
        self._evict_backing_video_lru(
            lru_bytes=self._raw_video_backing_cache_bytes,
            minimum_free_bytes=(
                primary_required_free_bytes
                if self._video_caches_share_filesystem
                else self._backing_required_free_bytes()
            ),
        )

    def _fragment_payloads_match(
        self,
        path: pathlib.Path,
        fragment: rolling_fragment_plan.TransitionFragment,
    ) -> bool:
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            return False
        if not isinstance(manifest, dict):
            return False
        if (
            manifest.get("version") != _FRAGMENT_MANIFEST_VERSION
            or manifest.get("fragment_id") != fragment.fragment_id
            or manifest.get("repo_id") != fragment.repo_id
            or manifest.get("episode_position") != fragment.episode_position
            or manifest.get("episode_start_frame") != fragment.episode_start_frame
            or manifest.get("payload_object_keys") != list(self._payload_keys(fragment))
        ):
            return False
        return self._raw_video_link_matches(path, fragment) and all(
            _payload_path(path, object_ref).exists() for object_ref in self._retained_payload_objects(fragment)
        )

    def is_staged(self, fragment_id: str) -> bool:
        """Whether the fragment's manifest, payload links and raw-video links are all in place."""
        return self._fragment_payloads_match(self._layout.ready_path(fragment_id), self._fragments[fragment_id])

    def _release_materializing_payload_keys(self, payload_keys: Iterable[str]) -> None:
        """Drop one protection per key; the caller holds `_capacity_condition`."""
        for key in payload_keys:
            self._materializing_payload_keys[key] -= 1
            if self._materializing_payload_keys[key] == 0:
                del self._materializing_payload_keys[key]

    def prestage(self, fragment_id: str) -> None:
        """Fetch the shared payloads `materialize(fragment_id)` links, so that it finds them cached.

        The payloads stay protected from collection until that `materialize` call returns, or are released
        if fetching them fails. Safe to call concurrently for different fragments; a fragment already
        prestaged is left as it is.
        """
        with self._capacity_condition:
            self._ensure_payload_index()
            fragment = self._fragments[fragment_id]
            if fragment_id in self._prestaged_payload_keys:
                return
            payload_keys = self._payload_keys(fragment)
            self._prestaged_payload_keys[fragment_id] = payload_keys
            self._materializing_payload_keys.update(payload_keys)
        try:
            for object_ref in self._retained_payload_objects(fragment):
                parquet_columns = self._parquet_projection_columns(fragment, object_ref)
                parquet_episode_index = self._parquet_episode_index(fragment, object_ref)
                self._payload_cache.materialize(
                    object_ref, parquet_columns=parquet_columns, parquet_episode_index=parquet_episode_index
                )
                with self._capacity_condition:
                    self._cached_payload_keys.add(
                        _payload_key(object_ref, parquet_columns, parquet_episode_index=parquet_episode_index)
                    )
        except BaseException:
            with self._capacity_condition:
                self._release_materializing_payload_keys(self._prestaged_payload_keys.pop(fragment_id, ()))
                self._remove_cached_keys(
                    key
                    for key in payload_keys
                    if key not in self._payload_refcounts and key not in self._raw_video_keys
                )
                self._capacity_condition.notify_all()
            raise

    def materialize(self, fragment_id: str) -> None:
        with self._capacity_condition:
            self._ensure_payload_index()
            fragment = self._fragments[fragment_id]
            payload_keys = self._payload_keys(fragment)
            self._materializing_payload_keys.update(payload_keys)
        try:
            sample = self._materialize(fragment_id)
            self._record_materialization(fragment, sample)
        finally:
            with self._capacity_condition:
                self._release_materializing_payload_keys(payload_keys)
                self._release_materializing_payload_keys(self._prestaged_payload_keys.pop(fragment_id, ()))
                self._remove_cached_keys(
                    key
                    for key in payload_keys
                    if key not in self._payload_refcounts and key not in self._raw_video_keys
                )
                self._capacity_condition.notify_all()

    def _record_materialization(
        self,
        fragment: rolling_fragment_plan.TransitionFragment,
        sample: _FragmentMaterializationSample,
    ) -> None:
        with self._fragment_metrics_lock:
            metrics = self._fragment_materialization_metrics
            self._fragment_materialization_metrics = FragmentMaterializationMetrics(
                fragments=metrics.fragments + 1,
                cache_hits=metrics.cache_hits + int(sample.cache_hit),
                total_seconds=metrics.total_seconds + sample.total_seconds,
                payload_seconds=metrics.payload_seconds + sample.payload_seconds,
                fragment_publish_seconds=metrics.fragment_publish_seconds + sample.fragment_publish_seconds,
            )
        logging.info(
            "Rolling fragment materialized fragment=%s repo=%s source=%s cache_hit=%s total=%.3fs payload=%.3fs "
            "fragment_publish=%.3fs",
            fragment.fragment_id,
            fragment.repo_id,
            fragment.source_id,
            sample.cache_hit,
            sample.total_seconds,
            sample.payload_seconds,
            sample.fragment_publish_seconds,
        )

    def _materialize(self, fragment_id: str) -> _FragmentMaterializationSample:
        materialization_started = time.monotonic()
        fragment = self._fragments[fragment_id]
        ready_path = self._layout.ready_path(fragment_id)
        if self._fragment_payloads_match(ready_path, fragment):
            return _FragmentMaterializationSample(
                cache_hit=True,
                total_seconds=time.monotonic() - materialization_started,
            )
        payload_seconds = 0.0
        fragment_publish_seconds = 0.0
        temporary = self._layout.incoming / f"{fragment_id}.{uuid.uuid4().hex}.partial"
        temporary.mkdir(parents=True)
        try:
            stage_started = time.monotonic()
            for object_ref in self._retained_payload_objects(fragment):
                parquet_columns = self._parquet_projection_columns(fragment, object_ref)
                parquet_episode_index = self._parquet_episode_index(fragment, object_ref)
                cached_path = self._payload_cache.materialize(
                    object_ref,
                    parquet_columns=parquet_columns,
                    parquet_episode_index=parquet_episode_index,
                )
                with self._capacity_condition:
                    self._cached_payload_keys.add(
                        _payload_key(object_ref, parquet_columns, parquet_episode_index=parquet_episode_index)
                    )
                link_path = _payload_path(temporary, object_ref)
                link_path.parent.mkdir(parents=True, exist_ok=True)
                link_path.symlink_to(cached_path.resolve())
            payload_seconds = time.monotonic() - stage_started

            for video in _raw_videos(fragment):
                video_link = _payload_path(temporary, video.object_ref)
                video_link.parent.mkdir(parents=True, exist_ok=True)
                video_link.symlink_to(
                    self._payload_cache.payload_path(video.object_ref, episode_video=video.episode_video).resolve()
                )
            sample = _FragmentMaterializationSample(cache_hit=False, payload_seconds=payload_seconds)

            stage_started = time.monotonic()
            manifest = {
                "version": _FRAGMENT_MANIFEST_VERSION,
                "fragment_id": fragment.fragment_id,
                "repo_id": fragment.repo_id,
                "episode_position": fragment.episode_position,
                "episode_start_frame": fragment.episode_start_frame,
                "payload_object_keys": list(self._payload_keys(fragment)),
            }
            (temporary / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
            with self._capacity_condition:
                if ready_path.exists():
                    if self._fragment_payloads_match(ready_path, fragment):
                        shutil.rmtree(temporary)
                        fragment_publish_seconds = time.monotonic() - stage_started
                        return dataclasses.replace(
                            sample,
                            cache_hit=True,
                            total_seconds=time.monotonic() - materialization_started,
                            fragment_publish_seconds=fragment_publish_seconds,
                        )
                    self._untrack_fragment(fragment_id)
                    shutil.rmtree(ready_path)
                os.replace(temporary, ready_path)
                self._track_fragment(fragment_id, tuple(manifest["payload_object_keys"]))
                self._capacity_condition.notify_all()
            fragment_publish_seconds = time.monotonic() - stage_started
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        if not self._fragment_payloads_match(ready_path, fragment):
            raise RuntimeError(f"Published fragment failed verification: {ready_path}.")
        return dataclasses.replace(
            sample,
            total_seconds=time.monotonic() - materialization_started,
            fragment_publish_seconds=fragment_publish_seconds,
        )

    def estimated_staging_bytes(self, fragment_id: str) -> int:
        """Conservative peak reservation for fragment materialization artifacts.

        On-demand raw-video preparation is reserved separately and is excluded.
        """
        fragment = self._fragments[fragment_id]
        payload_bytes = sum(object_ref.size_bytes for object_ref in self._retained_payload_objects(fragment))
        parquet_projection_bytes = rolling_fragment_materializer.parquet_projection_size_limit(
            fragment.observation_source.parquet_object.size_bytes
        )
        return payload_bytes + parquet_projection_bytes

    def collect_unreferenced_payloads(self) -> tuple[str, ...]:
        """Remove unreferenced payload-cache entries and return their cache keys."""
        with self._lock:
            return self._collect_unreferenced_payloads()

    def reserve_fragment_staging(self, required_bytes: int) -> tuple[str, ...]:
        """Evict unpinned raw videos to reserve fragment space and return removed cache keys."""
        if type(required_bytes) is not int or required_bytes < 0:
            raise ValueError("required_bytes must be a non-negative integer.")
        with self._capacity_condition:
            minimum_free_bytes = self._primary_required_free_bytes(additional_bytes=required_bytes)
            removed = list(
                self._evict_raw_video_lru(
                    lru_bytes=self._raw_video_cache_bytes,
                    minimum_free_bytes=minimum_free_bytes,
                )
            )
            if self._video_caches_share_filesystem:
                removed.extend(
                    self._evict_backing_video_lru(
                        lru_bytes=self._raw_video_backing_cache_bytes,
                        minimum_free_bytes=minimum_free_bytes,
                    )
                )
            return tuple(sorted(removed))

    def evict(self, fragment_id: str) -> None:
        with self._capacity_condition:
            self._ensure_payload_index()
            self._layout.evict(fragment_id)
            unreferenced_keys = self._untrack_fragment(fragment_id)
            self._remove_cached_keys(
                key
                for key in unreferenced_keys
                if key not in self._payload_refcounts and key not in self._raw_video_keys
            )
            self._evict_unpinned_videos_to_limits()
            self._capacity_condition.notify_all()

    def prepare_transition(self, issued: rolling_fragment_cache.IssuedTransition) -> None:
        """Pin and materialize the raw source videos before a DataLoader worker receives its lease."""
        fragment = self._fragments[issued.fragment_id]
        prepare_started = time.monotonic()
        videos = _raw_videos(fragment)
        video_keys = tuple(video.key for video in videos)
        lease_registered = False
        completed = False
        capacity_deadline = prepare_started + _RAW_VIDEO_CAPACITY_WAIT_TIMEOUT_SECONDS
        try:
            with self._capacity_condition:
                self._ensure_payload_index()
                if issued.lease_id in self._lease_video_keys:
                    raise ValueError(f"Lease {issued.lease_id} is already prepared.")
                self._lease_video_keys[issued.lease_id] = video_keys
                self._leased_video_key_counts.update(video_keys)
                lease_registered = True
                for video_key in video_keys:
                    self._pin_raw_video(video_key)
            for video in videos:
                self._materialize_raw_video(video, capacity_deadline=capacity_deadline)
            completed = True
        finally:
            with self._capacity_condition:
                if lease_registered and not completed:
                    for video_key in self._unregister_lease(issued.lease_id):
                        self._cache_unpinned_raw_video(video_key)
                    self._evict_unpinned_videos_to_limits()
                self._raw_video_prepare_seconds += time.monotonic() - prepare_started
                self._capacity_condition.notify_all()

    def _materialize_raw_video(self, video: _RawVideo, *, capacity_deadline: float) -> None:
        """Stage one pinned raw video in the RAM cache, from the backing cache or GCS, unless already there.

        An episode's part of a packed video is fetched before cache space is reserved for it, because its
        size is known only once its packets are located. Waiting for cache capacity or for a concurrent copy
        of the same video raises `TimeoutError` once `time.monotonic()` passes ``capacity_deadline``.
        """
        video_object = video.object_ref
        video_key = video.key
        owns_ram_reservation = False
        owns_backing_reservation = False
        try:
            with self._capacity_condition:
                self._raw_video_requests += 1
                while True:
                    if self._payload_cache.contains(video_object, episode_video=video.episode_video):
                        return
                    if video_key not in self._pending_video_bytes:
                        break
                    self._wait_for_video_capacity(
                        deadline=capacity_deadline,
                        reason=f"concurrent materialization of raw video {video_object.object_name!r}",
                    )
                # Claims the video for this caller. Its bytes are reserved below, once they are known.
                self._pending_video_bytes[video_key] = 0
                owns_ram_reservation = True
                self._raw_video_ram_cache_misses += 1
                backing_cache_hit = self._raw_video_backing_cache is not None and (
                    self._raw_video_backing_cache.contains(video_object, episode_video=video.episode_video)
                )
                if backing_cache_hit:
                    self._backing_video_cached_keys.add(video_key)
                    self._raw_video_backing_cache_hits += 1
                else:
                    self._raw_video_downloads += 1
            episode_video_parts = None
            if video.episode_video is None:
                video_bytes = video_object.size_bytes
            elif backing_cache_hit:
                assert self._raw_video_backing_cache is not None
                video_bytes = self._raw_video_backing_cache.allocated_bytes(video_key)
            else:
                episode_video_parts = rolling_fragment_materializer.fetch_episode_video_parts(
                    video_object, video.episode_video, client=self._client
                )
                video_bytes = episode_video_parts.num_bytes
            with self._capacity_condition:
                if not backing_cache_hit:
                    self._raw_video_downloaded_bytes += video_bytes
                while True:
                    required_free_bytes = self._primary_required_free_bytes(additional_bytes=video_bytes)
                    if required_free_bytes > self._payload_cache.total_bytes():
                        raise OSError(
                            f"Raw video {video_object.object_name!r} requires {required_free_bytes} free bytes, "
                            f"but the cache filesystem holds only {self._payload_cache.total_bytes()} bytes."
                        )
                    self._evict_raw_video_lru(
                        lru_bytes=(
                            None
                            if self._raw_video_cache_bytes is None
                            else max(0, self._raw_video_cache_bytes - video_bytes)
                        ),
                        minimum_free_bytes=required_free_bytes,
                    )
                    if self._video_caches_share_filesystem:
                        self._evict_backing_video_lru(
                            lru_bytes=self._raw_video_backing_cache_bytes,
                            minimum_free_bytes=required_free_bytes,
                        )
                    if self._layout.free_bytes() >= required_free_bytes:
                        break
                    self._wait_for_video_capacity(
                        deadline=capacity_deadline,
                        reason=(
                            f"{required_free_bytes} free bytes for raw video {video_object.object_name!r}; "
                            f"{self._layout.free_bytes()} bytes are available"
                        ),
                    )
                self._pending_video_bytes[video_key] = video_bytes
                if (
                    not backing_cache_hit
                    and self._raw_video_backing_cache is not None
                    and (
                        self._raw_video_backing_cache_bytes is None
                        or video_bytes <= self._raw_video_backing_cache_bytes
                    )
                ):
                    required_backing_free_bytes = self._backing_required_free_bytes(additional_bytes=video_bytes)
                    if required_backing_free_bytes <= self._raw_video_backing_cache.total_bytes():
                        if self._video_caches_share_filesystem:
                            self._evict_raw_video_lru(
                                lru_bytes=self._raw_video_cache_bytes,
                                minimum_free_bytes=required_backing_free_bytes,
                            )
                        self._evict_backing_video_lru(
                            lru_bytes=(
                                None
                                if self._raw_video_backing_cache_bytes is None
                                else max(0, self._raw_video_backing_cache_bytes - video_bytes)
                            ),
                            minimum_free_bytes=required_backing_free_bytes,
                        )
                        if self._raw_video_backing_cache.free_bytes() >= required_backing_free_bytes:
                            self._pending_backing_video_bytes[video_key] = video_bytes
                            owns_backing_reservation = True
            if backing_cache_hit or owns_backing_reservation:
                assert self._raw_video_backing_cache is not None
                if owns_backing_reservation:
                    backing_path = self._raw_video_backing_cache.materialize(
                        video_object, episode_video=video.episode_video, episode_video_parts=episode_video_parts
                    )
                    with self._capacity_condition:
                        self._backing_video_cached_keys.add(video_key)
                else:
                    self._raw_video_backing_cache.touch(video_key)
                    backing_path = self._raw_video_backing_cache.payload_path(
                        video_object, episode_video=video.episode_video
                    )
                self._payload_cache.materialize_from_local(
                    video_object, backing_path, episode_video=video.episode_video
                )
            else:
                self._payload_cache.materialize(
                    video_object, episode_video=video.episode_video, episode_video_parts=episode_video_parts
                )
            with self._capacity_condition:
                self._cached_payload_keys.add(video_key)
        finally:
            with self._capacity_condition:
                if owns_ram_reservation:
                    self._pending_video_bytes.pop(video_key, None)
                if owns_backing_reservation:
                    self._pending_backing_video_bytes.pop(video_key, None)
                self._capacity_condition.notify_all()

    def _unregister_lease(self, lease_id: str) -> tuple[str, ...]:
        """Drop `lease_id`'s video pins and return the video keys it held; an unprepared lease held none.

        The caller holds `_capacity_condition` and returns the keys to the LRU caches once unpinned.
        """
        video_keys = self._lease_video_keys.pop(lease_id, ())
        for video_key in video_keys:
            self._leased_video_key_counts[video_key] -= 1
            if self._leased_video_key_counts[video_key] == 0:
                del self._leased_video_key_counts[video_key]
        return video_keys

    def raw_video_cache_metrics(self) -> RawVideoCacheMetrics:
        with self._capacity_condition:
            return RawVideoCacheMetrics(
                requests=self._raw_video_requests,
                ram_cache_misses=self._raw_video_ram_cache_misses,
                backing_cache_hits=self._raw_video_backing_cache_hits,
                downloads=self._raw_video_downloads,
                downloaded_bytes=self._raw_video_downloaded_bytes,
                prepare_seconds=self._raw_video_prepare_seconds,
            )

    def fragment_materialization_metrics(self) -> FragmentMaterializationMetrics:
        with self._fragment_metrics_lock:
            return self._fragment_materialization_metrics

    def release_leases(self, lease_ids: Iterable[str]) -> None:
        """Release raw-video cache pins after the corresponding batch is consumed."""
        with self._capacity_condition:
            released_video_keys = {
                video_key for lease_id in lease_ids for video_key in self._unregister_lease(lease_id)
            }
            for video_key in released_video_keys:
                self._cache_unpinned_raw_video(video_key)
            self._evict_unpinned_videos_to_limits()
            self._capacity_condition.notify_all()

    def _collect_unreferenced_payloads(
        self,
        *,
        minimum_free_bytes: int = 0,
    ) -> tuple[str, ...]:
        unreferenced_keys = (
            self._cached_payload_keys
            - self._payload_refcounts.keys()
            - self._raw_video_keys
            - self._materializing_payload_keys.keys()
        )
        removed = list(self._remove_cached_keys(unreferenced_keys))
        removed.extend(
            self._evict_raw_video_lru(
                lru_bytes=self._raw_video_cache_bytes,
                minimum_free_bytes=minimum_free_bytes,
            )
        )
        return tuple(sorted(removed))
