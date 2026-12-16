"""Storage, decoding and lazy Parquet access for local and staged LeRobot data.

The training readers in `lerobot_training_dataset` use these helpers to defer Parquet and video I/O
until a row is requested. The shared configuration path only needs the metadata and decode contracts.
"""

from __future__ import annotations

import collections
from collections import OrderedDict
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import contextvars
import dataclasses
import errno
import functools
import json
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from etils import epath
import numpy as np
import pyarrow as pa
import pyarrow.fs as _pa_fs
import pyarrow.parquet as _pq

import optimist_core.array_typing as at
import optimist_data.lerobot_asset_provider as lerobot_asset_provider

if TYPE_CHECKING:
    from torchcodec.decoders import VideoDecoder


# Joint training can construct hundreds of dataset leaves in one worker. A process-wide byte cap
# preserves same-file reuse without multiplying a per-instance cache limit by every leaf. Keep the
# cap small enough that many DataLoader processes do not displace the host's shared filesystem cache.
_FILE_TABLE_CACHE_MAX_BYTES = 512 * 1024**2
_FILE_TABLE_CACHE_RELEASE_BYTES = 512 * 1024**2
_PARQUET_FILE_CACHE_MAX_ENTRIES = 32
_VIDEO_DECODER_CACHE_MAX_ENTRIES = 8


def iter_bounded_map[Item, Result](
    fn: Callable[[Item], Result], items: Iterable[Item], *, max_workers: int, window: int | None = None
) -> Iterator[Result]:
    """Run `fn` over `items` on a thread pool and yield the results in the items' order.

    Like `ThreadPoolExecutor.map`, except that at most `window` items are submitted at any time
    (default: two per worker). The stock `map` submits every item up front and holds every finished
    result until the consumer takes it, which for a dataset-wide episode read means the whole
    dataset in memory; this keeps a fixed window of calls in flight and submits the next item only
    as results are consumed. Each call runs under a copy of the caller's context, so context-local
    state such as the active asset provider is visible on the pool threads. Stopping the iteration
    early cancels the calls still queued.
    """
    if window is None:
        window = 2 * max_workers
    if max_workers <= 0 or window <= 0:
        raise ValueError(f"max_workers and window must be positive; got {max_workers} and {window}.")
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    try:
        pending: collections.deque[concurrent.futures.Future[Result]] = collections.deque()
        for item in items:
            if len(pending) >= window:
                yield pending.popleft().result()
            pending.append(pool.submit(contextvars.copy_context().run, fn, item))
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


@dataclasses.dataclass(frozen=True)
class AspectPreservingDecodeSize:
    """Decode a video at its display aspect ratio, at the smallest size whose largest box of `min_box_shape`'s
    aspect spans `min_box_shape` (height, width) pixels (`image_view_config.aspect_preserving_decode_shape`)."""

    min_box_shape: tuple[int, int]


type DecodeSize = tuple[int, int] | AspectPreservingDecodeSize


@dataclasses.dataclass(frozen=True)
class EpisodeDisplayShapes:
    """Each episode's camera (height, width) as displayed, for datasets whose video headers do not record it.

    `shapes_by_video_key` maps a video key to one (height, width) row per LeRobot episode index, from 0 to the
    largest one; a row of zeros marks an episode with no known shape.
    """

    shapes_by_video_key: Mapping[str, at.Int[np.ndarray, "episode_slots 2"]]

    def shape(self, video_key: str, episode_index: int) -> tuple[float, float]:
        shapes = self.shapes_by_video_key[video_key]
        height, width = (int(value) for value in shapes[episode_index])
        if height <= 0 or width <= 0:
            raise KeyError(f"No display shape is known for {video_key!r} in episode {episode_index}.")
        return float(height), float(width)


def video_display_shape(video_path: str) -> tuple[float, float]:
    """(height, width) of a video as displayed: its stored height, and its stored width times its pixel aspect ratio.

    Videos scaled by FFmpeg without `setsar` keep their source's display shape this way, e.g. a 16:9 camera
    stored at 512x384 with a 4:3 pixel aspect ratio. A video whose header leaves the ratio unset (reported as
    0:1, FFmpeg's "unknown") has square pixels.
    """
    from torchcodec.decoders import VideoDecoder

    metadata = VideoDecoder(video_path, seek_mode="approximate").metadata
    pixel_aspect_ratio = metadata.pixel_aspect_ratio or 1
    return float(metadata.height), float(metadata.width * pixel_aspect_ratio)


def _open_video_decoder(
    video_path: str,
    *,
    device: str,
    decode_resize_hw: tuple[int, int] | None,
    num_ffmpeg_threads: int,
) -> VideoDecoder:
    """Construct a TorchCodec decoder without importing TorchCodec during metadata-only use."""
    from torchcodec.decoders import VideoDecoder

    decoder_kwargs: dict[str, Any] = {
        "device": device,
        "seek_mode": "approximate",
        "num_ffmpeg_threads": num_ffmpeg_threads,
    }
    if decode_resize_hw is not None:
        from torchcodec.transforms import Resize

        decoder_kwargs["transforms"] = [Resize(size=decode_resize_hw)]
    return VideoDecoder(video_path, **decoder_kwargs)


class _VideoDecoderCache:
    """Process-local LRU of torchcodec decoders used by LeRobot video reads.

    `num_ffmpeg_threads` applies to decoders opened afterwards. It defaults to one thread; DataLoader
    workers pinned to several CPUs raise it to their CPU count through `set_video_decoder_threads`.
    """

    def __init__(self, max_entries: int) -> None:
        self.max_entries = max_entries
        self.num_ffmpeg_threads = 1
        self.entries: OrderedDict[tuple[str, str, tuple[int, int] | None], VideoDecoder] = OrderedDict()

    def get(
        self,
        video_path: str,
        *,
        device: str,
        decode_resize_hw: tuple[int, int] | None,
    ) -> VideoDecoder:
        key = (video_path, device, decode_resize_hw)
        decoder = self.entries.get(key)
        if decoder is not None:
            self.entries.move_to_end(key)
            return decoder

        decoder = _open_video_decoder(
            video_path,
            device=device,
            decode_resize_hw=decode_resize_hw,
            num_ffmpeg_threads=self.num_ffmpeg_threads,
        )
        self.entries[key] = decoder
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)
        return decoder

    def clear(self) -> None:
        self.entries.clear()


_video_decoder_cache = _VideoDecoderCache(_VIDEO_DECODER_CACHE_MAX_ENTRIES)


def get_video_decoder(
    video_path: str | Path,
    *,
    device: str = "cpu",
    decode_resize_hw: tuple[int, int] | None = None,
) -> VideoDecoder:
    """Return a process-local decoder for one video path and output geometry.

    LeRobot reads many adjacent frames from the same camera files. Reusing each native
    decoder avoids repeatedly allocating codec contexts while preserving separate decoders
    for different devices or decode-time resize transforms.
    """
    return _video_decoder_cache.get(
        str(video_path),
        device=device,
        decode_resize_hw=decode_resize_hw,
    )


def set_video_decoder_threads(num_ffmpeg_threads: int) -> None:
    """Decode this process's LeRobot videos with `num_ffmpeg_threads` FFmpeg threads per decoder.

    Drops cached decoders so that every later read uses the new thread count.
    """
    if num_ffmpeg_threads <= 0:
        raise ValueError(f"num_ffmpeg_threads must be positive, got {num_ffmpeg_threads}.")
    _video_decoder_cache.clear()
    _video_decoder_cache.num_ffmpeg_threads = num_ffmpeg_threads


class _FileTableCache:
    """Process-wide LRU of projected parquet tables, bounded by Arrow buffer bytes."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.tables: OrderedDict[tuple[str, tuple[str, ...] | None], pa.Table] = OrderedDict()
        self.total_bytes = 0
        self.evicted_bytes_since_release = 0

    def get(self, key: tuple[str, tuple[str, ...] | None]) -> pa.Table | None:
        table = self.tables.get(key)
        if table is not None:
            self.tables.move_to_end(key)
        return table

    def put(self, key: tuple[str, tuple[str, ...] | None], table: pa.Table) -> None:
        table_bytes = int(table.nbytes)
        if table_bytes > self.max_bytes:
            return
        previous = self.tables.pop(key, None)
        if previous is not None:
            previous_bytes = int(previous.nbytes)
            self.total_bytes -= previous_bytes
            self.evicted_bytes_since_release += previous_bytes
            del previous
        while self.tables and self.total_bytes + table_bytes > self.max_bytes:
            _, evicted = self.tables.popitem(last=False)
            evicted_bytes = int(evicted.nbytes)
            self.total_bytes -= evicted_bytes
            self.evicted_bytes_since_release += evicted_bytes
            del evicted
        if self.evicted_bytes_since_release >= _FILE_TABLE_CACHE_RELEASE_BYTES:
            pa.default_memory_pool().release_unused()
            self.evicted_bytes_since_release = 0
        self.tables[key] = table
        self.total_bytes += table_bytes

    def clear(self) -> None:
        self.tables.clear()
        self.total_bytes = 0
        self.evicted_bytes_since_release = 0
        pa.default_memory_pool().release_unused()


_file_table_cache = _FileTableCache(_FILE_TABLE_CACHE_MAX_BYTES)


def _clear_file_table_cache() -> None:
    _file_table_cache.clear()


def _arrow_array_to_pylist(array: pa.Array | pa.ChunkedArray) -> list[Any]:
    """Convert chunks separately for legacy extension arrays whose ``to_pylist`` takes no arguments."""
    if isinstance(array, pa.ChunkedArray):
        values: list[Any] = []
        for chunk in array.chunks:
            values.extend(chunk.to_pylist())
        return values
    return array.to_pylist()


def _arrow_rows_to_pylist(array: pa.Array | pa.ChunkedArray, row_indices: Sequence[int]) -> list[Any]:
    """Convert only ``row_indices`` of ``array`` to Python values.

    A v3 parquet packs many episodes into one file, while a single frame's delta-timestamp window
    needs a few dozen rows of it. Converting the whole column and then indexing costs time
    proportional to the file rather than to the request.
    """
    taken = array.take(pa.array(row_indices, type=pa.int64()))
    return _arrow_array_to_pylist(taken)


def is_gcs_path(path: str | Path | epath.Path) -> bool:
    return str(path).startswith("gs://")


@functools.cache
def _gcs_filesystem() -> _pa_fs.GcsFileSystem:
    return _pa_fs.GcsFileSystem()


def _open_gcs_input_file(path: str) -> pa.NativeFile:
    return _gcs_filesystem().open_input_file(path.removeprefix("gs://"))


def _open_parquet_file(path: str) -> tuple[_pq.ParquetFile, pa.PythonFile | None, BinaryIO | pa.NativeFile]:
    """Open a local or GCS parquet reader and return the streams that must remain alive with it."""

    if is_gcs_path(path):
        source = _open_gcs_input_file(path)
        try:
            return _pq.ParquetFile(source), None, source
        except Exception:
            source.close()
            raise

    noatime_flag = getattr(os, "O_NOATIME", 0)
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | noatime_flag
    try:
        fd = os.open(path, flags)
    except OSError as error:
        if noatime_flag == 0 or error.errno not in (errno.EPERM, errno.EINVAL, errno.EOPNOTSUPP):
            raise
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))

    source = os.fdopen(fd, "rb", buffering=0)
    arrow_source = pa.PythonFile(source, mode="r")
    try:
        return _pq.ParquetFile(arrow_source), arrow_source, source
    except Exception:
        arrow_source.close()
        source.close()
        raise


def _close_parquet_file(
    handle: _pq.ParquetFile | None,
    arrow_source: pa.PythonFile | None,
    source: BinaryIO | pa.NativeFile | None,
) -> None:
    """Close the resources returned by `_open_parquet_file`."""

    if handle is not None:
        handle.close()
    if arrow_source is not None:
        arrow_source.close()
    if source is not None:
        source.close()


class _ParquetFileCache:
    """Process-wide LRU of open parquet readers and their backing streams."""

    def __init__(self, max_entries: int) -> None:
        self.max_entries = max_entries
        self.entries: OrderedDict[str, tuple[_pq.ParquetFile, pa.PythonFile | None, BinaryIO | pa.NativeFile]] = (
            OrderedDict()
        )

    def get(self, path: str) -> _pq.ParquetFile:
        entry = self.entries.get(path)
        if entry is not None:
            self.entries.move_to_end(path)
            return entry[0]

        entry = _open_parquet_file(path)
        self.entries[path] = entry
        while len(self.entries) > self.max_entries:
            _, evicted = self.entries.popitem(last=False)
            _close_parquet_file(*evicted)
        return entry[0]

    def clear(self) -> None:
        entries = tuple(self.entries.values())
        self.entries.clear()
        for entry in entries:
            _close_parquet_file(*entry)


_parquet_file_cache = _ParquetFileCache(_PARQUET_FILE_CACHE_MAX_ENTRIES)

# Bulk readers walk a file's episodes one after another on many threads. Where a row group holds several episodes
# (some v3 files hold about a thousand episodes in one row group), keeping the last few decoded tables decodes each
# once, not once per episode.
_DECODED_ROW_GROUPS_CACHE_MAX_ENTRIES = 4
# Source parquet path, decoded row-group indices, and decoded physical columns.
_DecodedRowGroupsKey = tuple[str, tuple[int, ...], tuple[str, ...]]


class _DecodedRowGroupsCache:
    """The most recently decoded row-group tables of bulk episode reads, shared by a process's threads."""

    def __init__(self, max_entries: int) -> None:
        self._max_entries = max_entries
        self._tables: OrderedDict[_DecodedRowGroupsKey, pa.Table] = OrderedDict()
        self._lock = threading.Lock()
        self._decode_locks: dict[_DecodedRowGroupsKey, threading.Lock] = {}

    def get_or_decode(self, key: _DecodedRowGroupsKey, decode: Callable[[], pa.Table]) -> pa.Table:
        """The table cached under `key`, decoded at most once however many threads ask for it together."""
        with self._lock:
            table = self._tables.get(key)
            if table is not None:
                self._tables.move_to_end(key)
                return table
            decode_lock = self._decode_locks.setdefault(key, threading.Lock())
        with decode_lock:
            with self._lock:
                table = self._tables.get(key)
            if table is None:
                table = decode()
                with self._lock:
                    self._tables[key] = table
                    while len(self._tables) > self._max_entries:
                        self._tables.popitem(last=False)
                    self._decode_locks.pop(key, None)
        return table


_decoded_row_groups_cache = _DecodedRowGroupsCache(_DECODED_ROW_GROUPS_CACHE_MAX_ENTRIES)


# =============================================================================
# LazyHfDataset — drop-in `datasets.Dataset` replacement for LeRobot
# =============================================================================
# `LeRobotDataset.load_hf_dataset` calls `datasets.load_dataset("parquet",
# data_files=files)` which scans every parquet's footer to build a unified
# Arrow schema. Random access can instead read the requested parquet on demand.
#
# `LazyHfDataset` mimics the subset of the `datasets.Dataset` API LeRobot
# uses (`__getitem__(int|str)`, `__len__`, `column_names`,
# `features`, `set_transform`, `select`) on top of `pyarrow.parquet`,
# skipping the upfront enumeration entirely. Combined with `FastLeRobotDataset`
# below, it avoids the post-load `check_timestamps_sync` full-column scan.


class LazyHfDataset:
    """Random-access view over a list of LeRobot parquet shards.

    `files[i]` is the parquet for episode index `i` (relative to this view's
    episode set), and `ep_from`/`ep_to` give the global row range for each
    episode. The class only reads parquet content lazily on access — no
    schema is built upfront, no row counts are scanned.
    """

    def __init__(
        self,
        files: list[str],
        ep_from: np.ndarray,
        ep_to: np.ndarray,
        parquet_columns: list[str] | None = None,
        in_file_start_row: np.ndarray | None = None,
    ) -> None:
        if len(files) != len(ep_from) or len(files) != len(ep_to):
            raise ValueError(
                f"len(files)={len(files)} must match len(ep_from)={len(ep_from)} and len(ep_to)={len(ep_to)}"
            )
        self.files = list(files)
        self._ep_from = np.asarray(ep_from, dtype=np.int64)
        self._ep_to = np.asarray(ep_to, dtype=np.int64)
        # Row at which each episode's rows start *inside its parquet file*. For LeRobot v2.1
        # each file holds exactly one episode, so this is all-zeros (a global row maps to the
        # episode-relative row directly). For v3.0 many episodes share a file, so an episode's
        # in-file row is offset by the rows of the earlier episodes in the same file.
        self._in_file_start_row = (
            np.asarray(in_file_start_row, dtype=np.int64)
            if in_file_start_row is not None
            else np.zeros(len(self.files), dtype=np.int64)
        )
        self._num_rows = int(self._ep_to[-1]) if len(self._ep_to) > 0 else 0
        self._transform: Any = None
        # Column projection avoids fetching unused Parquet columns from remote storage.
        self._parquet_columns = list(parquet_columns) if parquet_columns is not None else None
        self._features: Any = None  # Lazy: read on first `.features` access.

    @property
    def parquet_columns(self) -> tuple[str, ...]:
        """Return the explicit column projection, or raise when no projection was configured."""
        if self._parquet_columns is None:
            raise ValueError("Parquet columns are unavailable without an explicit projection.")
        return tuple(self._parquet_columns)

    def _file_table_cache_key(self, path: str) -> tuple[str, tuple[str, ...] | None]:
        """Cache key of the table read from `path`, as the active asset provider resolves it.

        A provider may stage a file that holds only one episode's rows of a packed table, so two episodes of
        one source file can resolve to different local files and must not share a cached table.
        """
        columns = None if self._parquet_columns is None else tuple(self._parquet_columns)
        return lerobot_asset_provider.resolve_path(path), columns

    def _open_pq(self, path: str) -> _pq.ParquetFile:
        path = lerobot_asset_provider.resolve_path(path)
        return _parquet_file_cache.get(path)

    def _read_file_table(self, ep_idx: int) -> pa.Table:
        """Return the (optionally column-projected) pa.Table for the parquet `ep_idx` lives in.

        Caches the result in `_file_table_cache` by path and configured column projection so
        the subsequent delta_timestamps gather in the same `__getitem__` slices columns from
        memory. Episodes sharing a v3 parquet and projection reuse the same table, unless an asset provider
        resolves the parquet to a different file for each of them.
        """
        path = self.files[ep_idx]
        cache_key = self._file_table_cache_key(path)
        cached = _file_table_cache.get(cache_key)
        if cached is not None:
            return cached
        table = self._open_pq(path).read(columns=self._parquet_columns)
        _file_table_cache.put(cache_key, table)
        return table

    def _physical_column(self, logical_column: str) -> str:
        """Parquet column backing a requested column; subclasses alias logical names here."""
        return logical_column

    def read_episode_columns(self, ep_idx: int, columns: list[str]) -> dict[str, np.ndarray]:
        """Read selected parquet columns for one episode as ``{column: [episode_length, ...]}`` numpy arrays.

        Reuses the cached `pq.ParquetFile` handle for `self.files[ep_idx]` and decodes only the
        requested columns of the row groups overlapping the episode.
        """
        return self._read_episode_from(self._open_pq(self.files[ep_idx]), ep_idx, columns)

    def read_episode_columns_uncached(self, ep_idx: int, columns: list[str]) -> dict[str, np.ndarray]:
        """Thread-safe variant of `read_episode_columns` for concurrent bulk readers.

        Opens and closes its own parquet reader instead of going through the process-wide
        `_parquet_file_cache`, whose unlocked LRU can evict-and-close a handle another thread
        is mid-read on. Costs one open per call. Row groups that hold other episodes too are decoded
        once and shared with the reads of those episodes (`_DecodedRowGroupsCache`).
        """
        path = lerobot_asset_provider.resolve_path(self.files[ep_idx])
        handle, arrow_source, source = _open_parquet_file(path)
        try:
            return self._read_episode_from(handle, ep_idx, columns, share_decoded_row_groups=True)
        finally:
            _close_parquet_file(handle, arrow_source, source)

    def _read_episode_from(
        self, handle: _pq.ParquetFile, ep_idx: int, columns: list[str], *, share_decoded_row_groups: bool = False
    ) -> dict[str, np.ndarray]:
        """Decode one episode's rows of the requested columns, keyed by the requested column names.

        Only the requested columns of the row groups overlapping the episode's in-file rows are
        decoded: a v3 parquet packs many episodes, so decoding the whole file per episode would make a
        scan over a file's episodes quadratic in its episode count. With `share_decoded_row_groups`,
        row groups that hold more than this episode are decoded through the process's shared cache,
        which keeps a scan linear when one row group holds many episodes. Raises ValueError for an
        empty episode or one extending past the end of the file.
        """
        physical_columns = [self._physical_column(column) for column in columns]
        episode_start_row = int(self._in_file_start_row[ep_idx])
        episode_length = int(self._ep_to[ep_idx] - self._ep_from[ep_idx])
        episode_end_row = episode_start_row + episode_length
        metadata = handle.metadata
        if episode_length <= 0 or episode_end_row > metadata.num_rows:
            raise ValueError(
                f"Episode {ep_idx} spans rows [{episode_start_row}, {episode_end_row}) of a parquet "
                f"with {metadata.num_rows} rows; it must be non-empty and inside the file: {self.files[ep_idx]}"
            )
        # Row group `g` holds in-file rows [row_group_boundaries[g], row_group_boundaries[g + 1]).
        row_group_boundaries = np.cumsum(
            [0] + [metadata.row_group(index).num_rows for index in range(metadata.num_row_groups)]
        )
        first_row_group = int(np.searchsorted(row_group_boundaries, episode_start_row, side="right")) - 1
        end_row_group = int(np.searchsorted(row_group_boundaries, episode_end_row, side="left"))
        row_groups = list(range(first_row_group, end_row_group))
        num_rows_decoded = int(row_group_boundaries[end_row_group] - row_group_boundaries[first_row_group])
        if share_decoded_row_groups and num_rows_decoded > episode_length:
            table = _decoded_row_groups_cache.get_or_decode(
                (self.files[ep_idx], tuple(row_groups), tuple(physical_columns)),
                lambda: handle.read_row_groups(row_groups, columns=physical_columns),
            )
        else:
            table = handle.read_row_groups(row_groups, columns=physical_columns)
        table = table.slice(episode_start_row - int(row_group_boundaries[first_row_group]), episode_length)
        return {
            column: np.stack(table.column(physical_column).to_numpy())
            for column, physical_column in zip(columns, physical_columns, strict=True)
        }

    def _ep_for_global(self, global_idx: int) -> tuple[int, int]:
        """Map a global row index to `(episode_index, in_file_row)`, where `in_file_row` is
        the row within the episode's parquet file (0-offset for v2.1's one-file-per-episode).
        """
        ep_idx = int(np.searchsorted(self._ep_to, global_idx, side="right"))
        in_file_row = int(self._in_file_start_row[ep_idx]) + (global_idx - int(self._ep_from[ep_idx]))
        return ep_idx, in_file_row

    def apply_transform(self, batch: dict) -> dict:
        if self._transform is not None:
            return self._transform(batch)
        return batch

    def __len__(self) -> int:
        return self._num_rows

    @property
    def column_names(self) -> list[str]:
        return list(self.features.keys()) if self.features is not None else []

    @property
    def features(self):
        if self._features is None and self.files:
            import datasets as _hf_datasets

            # The schema is identical across episodes, so any present parquet works.
            # A source may expose only a subset of its episode files locally; read the
            # first file present on disk instead of assuming episode 0 exists.
            first_present_file = (
                self.files[0]
                if is_gcs_path(self.files[0])
                else next((file for file in self.files if Path(file).exists()), None)
            )
            if first_present_file is None:
                return self._features
            sample = self._open_pq(first_present_file).read()
            self._features = _hf_datasets.Features.from_arrow_schema(sample.schema)
        return self._features

    def set_transform(self, transform) -> None:
        self._transform = transform

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._read_full_column(key)
        return self._read_single_row(int(key))

    def _read_single_row(self, global_idx: int) -> dict:
        ep_idx, in_file_row = self._ep_for_global(global_idx)
        row_table = self._read_file_table(ep_idx).slice(in_file_row, 1)
        batch = {name: _arrow_array_to_pylist(row_table.column(name)) for name in row_table.column_names}
        batch = self.apply_transform(batch)
        return {k: v[0] for k, v in batch.items()}

    def _read_full_column(self, name: str) -> list:
        # Slow path — full-column scan across every parquet. Avoid on hot paths.
        chunks = []
        for path in self.files:
            parquet_file = self._open_pq(path)
            chunks.append(parquet_file.read(columns=[name]).column(name).combine_chunks())
        concatenated = pa.concat_arrays(chunks)
        transformed = self.apply_transform({name: concatenated.to_pylist()})
        return transformed[name]

    def select(self, indices) -> LazyHfDatasetView:
        return LazyHfDatasetView(self, np.asarray(list(indices), dtype=np.int64))

    def read_column_at_indices(self, indices: np.ndarray, key: str) -> list:
        """Read column `key` for a flat list of global row indices.

        Groups indices by their parquet file so each parquet is read once,
        then scatters the per-episode column values back into the requested
        output order.
        """
        if len(indices) == 0:
            return []
        ep_indices = np.searchsorted(self._ep_to, indices, side="right")
        # In-file rows (episode-relative row + the episode's in-file start offset; 0 for v2.1).
        in_file_rows = self._in_file_start_row[ep_indices] + (indices - self._ep_from[ep_indices])
        groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for out_pos, (ep_idx, in_file_row) in enumerate(zip(ep_indices, in_file_rows, strict=True)):
            groups[int(ep_idx)].append((out_pos, int(in_file_row)))
        results: list[Any] = [None] * len(indices)
        for ep_idx, items in groups.items():
            # Hit the in-memory table populated by the same `__getitem__`'s
            # `_read_single_row` when possible; only fall back to a fresh
            # parquet read for cross-file gathers or columns outside the
            # configured projection.
            path = self.files[ep_idx]
            cached = _file_table_cache.get(self._file_table_cache_key(path))
            if cached is not None and key in cached.column_names:
                column = cached.column(key)
            else:
                table = self._open_pq(path).read(columns=[key])
                if table.num_columns == 0:
                    # A delta_timestamps key that isn't a parquet column (e.g. an image/video key that
                    # leaked past the `video_keys` filter into the parquet gather) would otherwise fail
                    # cryptically at `column(0)`; name it and the parquet's columns instead.
                    raise KeyError(
                        f"delta key {key!r} is not a column of {self.files[ep_idx]}; "
                        f"parquet columns={list(self._open_pq(self.files[ep_idx]).schema_arrow.names)}"
                    )
                column = table.column(0)
            requested_values = _arrow_rows_to_pylist(column, [in_file_row for _, in_file_row in items])
            for (out_pos, _), value in zip(items, requested_values, strict=True):
                results[out_pos] = value
        return results


class LazyHfDatasetView:
    """Result of `LazyHfDataset.select(indices)` — supports `[col_name]` reads
    of just the requested rows for one column."""

    def __init__(self, parent: LazyHfDataset, indices: np.ndarray) -> None:
        self._parent = parent
        self._indices = indices

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, key):
        if not isinstance(key, str):
            raise TypeError(f"LazyHfDatasetView.__getitem__ only supports column names; got {type(key)!r}")
        results = self._parent.read_column_at_indices(self._indices, key)
        batch = self._parent.apply_transform({key: results})
        return batch[key]


# =============================================================================
# LeRobot v3.0 metadata readers
# =============================================================================
# v3.0 stores episode/task metadata as parquet (not the v2.1 jsonl) and packs many
# episodes per data/video file. These helpers read the routing fields the loader needs;
# the bulky per-episode `stats/*` columns are skipped (norm stats come from a separate JSON).


def _storage_path(path: str | Path | epath.Path) -> Path | epath.Path:
    return epath.Path(path) if is_gcs_path(path) else Path(path)


def _read_info(root: str | Path | epath.Path) -> dict[str, Any]:
    if not is_gcs_path(root):
        from lerobot.common.datasets.utils import load_info

        return load_info(Path(root))
    info = json.loads((epath.Path(root) / "meta" / "info.json").read_text())
    for feature in info["features"].values():
        feature["shape"] = tuple(feature["shape"])
    return info


def read_v2_tasks_meta(root: str | Path | epath.Path) -> tuple[dict[int, str], dict[str, int]]:
    if not is_gcs_path(root):
        from lerobot.common.datasets.utils import load_tasks

        return load_tasks(Path(root))
    records = [
        json.loads(line)
        for line in (epath.Path(root) / "meta" / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    tasks = {
        int(record["task_index"]): str(record["task"])
        for record in sorted(records, key=lambda record: int(record["task_index"]))
    }
    return tasks, {task: task_index for task_index, task in tasks.items()}


def read_v2_episodes_meta(root: str | Path | epath.Path) -> dict[int, dict[str, Any]]:
    if not is_gcs_path(root):
        from lerobot.common.datasets.utils import load_episodes

        return load_episodes(Path(root))
    records = [
        json.loads(line)
        for line in (epath.Path(root) / "meta" / "episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return {
        int(record["episode_index"]): record
        for record in sorted(records, key=lambda record: int(record["episode_index"]))
    }


def _read_metadata_parquet(path: Path | epath.Path) -> pa.Table:
    handle, arrow_source, source = _open_parquet_file(str(path))
    try:
        return handle.read()
    finally:
        _close_parquet_file(handle, arrow_source, source)


def read_v3_episodes_meta(root: str | Path | epath.Path) -> dict[int, dict[str, Any]]:
    """Read v3 `meta/episodes/chunk-*/file-*.parquet` into `{episode_index: record}`.

    Each record is a superset of v2.1's `{ "length": L }` shape, additionally carrying the
    episode's data-file routing (`data/chunk_index`, `data/file_index`), its global row span
    (`dataset_from_index`, `dataset_to_index`), and per-camera video routing + in-file start
    time (`videos/<key>/{chunk_index,file_index,from_timestamp}`).
    """
    meta_dir = _storage_path(root) / "meta" / "episodes"
    files = sorted(meta_dir.glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No v3 episodes metadata parquet under {meta_dir}")
    episodes: dict[int, dict[str, Any]] = {}
    for parquet_file in files:
        handle, arrow_source, source = _open_parquet_file(str(parquet_file))
        try:
            routing_columns = [
                column
                for column in handle.schema_arrow.names
                if column in ("episode_index", "length", "dataset_from_index", "dataset_to_index")
                or column.startswith(("data/", "videos/"))
            ]
            table = handle.read(columns=routing_columns)
        finally:
            _close_parquet_file(handle, arrow_source, source)
        for row in table.select(routing_columns).to_pylist():
            episodes[int(row["episode_index"])] = row
    return episodes


def read_v3_episode_indices(root: str) -> list[int]:
    """Return the positional-rank to native-episode-index map for a LeRobot v3 dataset.

    List offsets are positional episode ranks and values are the corresponding native
    ``episode_index`` fields, including any gaps. Their sorted order matches
    ``FastLeRobotDataset.load_hf_dataset``'s episode order.
    """
    return sorted(read_v3_episodes_meta(root))


def read_v3_episode_file_keys(
    root: str, *, kind: Literal["video", "data"] = "video", video_camera: str | None = None
) -> dict[int, tuple[int, int]]:
    """Map each positional episode index to its packed file's ``(chunk_index, file_index)``.

    Positional indices are ranks in sorted native ``episode_index`` order. LeRobot's
    keep lists, source inventory, and lazy dataset arrays all use these ranks. Native
    episode indices may contain gaps; they establish rank order and select routing metadata.

    ``kind="video"`` returns the composite video file routing — the route of
    ``videos/observation.images.{video_camera}``, which MUST be the composite's first
    layout camera (``cam0`` in the loader, e.g. ``"top"`` for molmo). The cameras do NOT
    share a common ``(chunk,file)`` across all episodes, so this must match the camera the
    loader keys the composite path off (`_query_composite_videos`), or the downloaded
    composite files won't be the ones the loader reads. ``kind="data"`` returns the
    ``data/`` parquet routing (a different packing — see `read_v3_episodes_meta`).

    Reads ``meta/episodes/chunk-*/file-*.parquet`` from a local path **or** a ``gs://`` URI,
    so source inventory and the trainer compute the identical file-level partition.
    """
    if kind == "video":
        if video_camera is None:
            raise ValueError("kind='video' requires video_camera (the composite's first layout camera).")
        chunk_col = f"videos/observation.images.{video_camera}/chunk_index"
        file_col = f"videos/observation.images.{video_camera}/file_index"
    elif kind == "data":
        chunk_col, file_col = "data/chunk_index", "data/file_index"
    else:
        raise ValueError(f"kind must be 'video' or 'data', got {kind!r}")

    meta_dir = epath.Path(root) / "meta" / "episodes"
    files = sorted(meta_dir.glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No v3 episodes metadata parquet under {meta_dir}")
    file_keys_by_native_episode_index: dict[int, tuple[int, int]] = {}
    for metadata_file_index, parquet_file in enumerate(files):
        handle, arrow_source, source = _open_parquet_file(str(parquet_file))
        try:
            # The meta shards share a schema, so validate the routing columns once, on the first file.
            if metadata_file_index == 0 and (
                chunk_col not in handle.schema_arrow.names or file_col not in handle.schema_arrow.names
            ):
                raise ValueError(f"v3 episodes meta under {meta_dir} lacks {chunk_col!r}/{file_col!r}")
            table = handle.read(columns=["episode_index", chunk_col, file_col])
        finally:
            _close_parquet_file(handle, arrow_source, source)
        for row in table.select(["episode_index", chunk_col, file_col]).to_pylist():
            file_keys_by_native_episode_index[int(row["episode_index"])] = (
                int(row[chunk_col]),
                int(row[file_col]),
            )
    return {
        episode_position: file_keys_by_native_episode_index[native_episode_index]
        for episode_position, native_episode_index in enumerate(sorted(file_keys_by_native_episode_index))
    }


def read_v3_tasks_meta(root: str | Path | epath.Path) -> tuple[dict[int, str], dict[str, int]]:
    """Read v3 `meta/tasks.parquet` into `(tasks_by_index, task_to_index)`.

    The task string is normally in a `task` column. Some HF datasets (e.g.
    MolmoAct2-BimanualYAM) were written with the task string as the pandas
    DataFrame index, so it lands in `__index_level_0__` instead; accept that
    documented serialization variant. Any other layout is a hard error.
    """
    table = _read_metadata_parquet(_storage_path(root) / "meta" / "tasks.parquet")
    task_column = "task" if "task" in table.column_names else "__index_level_0__"
    if task_column not in table.column_names:
        raise KeyError(
            f"meta/tasks.parquet at {root} has no 'task' (or pandas-index) column; columns={table.column_names}"
        )
    rows = table.to_pylist()
    tasks = {int(row["task_index"]): row[task_column] for row in rows}
    return tasks, {task: index for index, task in tasks.items()}


def read_dataset_info(repo_id: str, root: str | Path | None = None) -> dict:
    """Read `meta/info.json` for a LeRobot dataset.

    Lets callers pull `fps` and `features` keys without constructing a full
    `FastLeRobotDatasetMetadata`, which would also read `tasks.jsonl` and
    `episodes.jsonl`.
    """
    if root is None:
        from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

        root = HF_LEROBOT_HOME / repo_id
    return _read_info(root)


def lerobot_major_version(info: dict) -> int:
    """Major LeRobot codebase version (2 or 3) from a ``meta/info.json`` dict.

    The download and load paths must agree on v2 (per-episode) vs v3 (per-file) sharding,
    so both derive it from this one parse.
    """
    return int(str(info["codebase_version"]).removeprefix("v").split(".")[0])


__all__ = [
    "LazyHfDataset",
    "LazyHfDatasetView",
    "get_video_decoder",
    "is_gcs_path",
    "lerobot_major_version",
    "read_dataset_info",
    "read_v2_episodes_meta",
    "read_v2_tasks_meta",
    "read_v3_episode_file_keys",
    "read_v3_episode_indices",
    "read_v3_episodes_meta",
    "read_v3_tasks_meta",
]
