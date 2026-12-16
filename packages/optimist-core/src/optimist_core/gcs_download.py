"""Materialize versioned GCS objects into caller-owned directories.

New transfers fetch the requested object generation. Existing same-sized files are
trusted because the caller owns the destination and its plan lifecycle. This module
does not discover objects, choose shards, or manage cache lifetimes. It also reads byte
ranges of an object generation directly, as bytes or through a seekable file.
"""

import base64
from collections.abc import Collection, Sequence
import concurrent.futures
import dataclasses
import functools
import logging
import os
import pathlib
import time
from typing import Literal

import google.auth
import google.auth.transport.requests
from google.cloud import storage
from google.cloud.storage import transfer_manager
from google.cloud.storage.retry import DEFAULT_RETRY
import google_crc32c
import requests.adapters

_DOWNLOAD_TIMEOUT_SECONDS = 90
_DOWNLOAD_RETRY = DEFAULT_RETRY.with_timeout(1200.0)
_SLICED_DOWNLOAD_THRESHOLD_BYTES = 32 * 1024 * 1024
_SLICE_SIZE_BYTES = 16 * 1024 * 1024
_MAX_SLICE_WORKERS_PER_FILE = 16
_RATE_LIMITED_CHUNK_SIZE_BYTES = 1024 * 1024
_MIN_PROGRESS_LOG_INTERVAL_SECONDS = 30.0
_RANGE_READER_BLOCK_BYTES = 1024 * 1024
_RANGE_READER_MAXIMUM_REQUEST_BLOCKS = 8

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class GcsObjectRef:
    """Reference to one immutable GCS object generation.

    ``bucket`` names the source bucket, ``object_name`` is the GCS object key,
    ``size_bytes`` is the expected materialized length, and ``generation`` identifies
    the exact GCS version. Materialization requires the object key to map to a safe
    relative POSIX path.
    """

    bucket: str
    object_name: str
    size_bytes: int
    generation: int

    def __post_init__(self) -> None:
        if not self.bucket:
            raise ValueError("GCS object bucket must be non-empty.")
        if not self.object_name:
            raise ValueError("GCS object name must be non-empty.")
        if self.size_bytes < 0:
            raise ValueError(f"GCS object size must be non-negative, got {self.size_bytes}.")
        if self.generation <= 0:
            raise ValueError(f"GCS object generation must be positive, got {self.generation}.")

    @classmethod
    def from_blob(cls, blob: storage.Blob) -> "GcsObjectRef":
        if blob.name is None:
            raise ValueError("Listed GCS blob has no object name.")
        if blob.size is None:
            raise ValueError(f"Listed GCS object {blob.name!r} has no size metadata.")
        if blob.generation is None:
            raise ValueError(f"Listed GCS object {blob.name!r} has no generation metadata.")
        return cls(
            bucket=blob.bucket.name,
            object_name=blob.name,
            size_bytes=int(blob.size),
            generation=int(blob.generation),
        )


def pooled_storage_client(pool_size: int) -> storage.Client:
    """Create a GCS client with HTTP adapter capacity scaled to ``pool_size``.

    The caller owns the returned client and must close it.
    """
    if pool_size <= 0:
        raise ValueError("pool_size must be positive.")
    credentials, project = google.auth.default()
    session = google.auth.transport.requests.AuthorizedSession(credentials)
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return storage.Client(project=project, credentials=credentials, _http=session)


def download_byte_ranges(
    object_ref: GcsObjectRef,
    byte_ranges: Sequence[tuple[int, int]],
    *,
    client: storage.Client | None = None,
) -> tuple[bytes, ...]:
    """Download inclusive byte ranges from one immutable GCS generation in request order.

    A supplied client remains caller-owned. When no client is supplied, this
    function creates and closes one for the request.
    """
    ranges = tuple(byte_ranges)
    for start, end in ranges:
        if type(start) is not int or type(end) is not int:
            raise ValueError(f"Byte range bounds must be integers, got [{start!r}, {end!r}].")
        if not 0 <= start <= end < object_ref.size_bytes:
            raise ValueError(
                f"Invalid byte range [{start}, {end}] for {object_ref.object_name!r} with size {object_ref.size_bytes}."
            )
    if not ranges:
        return ()
    owns_client = client is None
    if client is None:
        client = pooled_storage_client(1)
    try:
        blob = client.bucket(object_ref.bucket).blob(object_ref.object_name, generation=object_ref.generation)
        chunks = []
        for start, end in ranges:
            chunk = blob.download_as_bytes(
                start=start,
                end=end,
                if_generation_match=object_ref.generation,
                timeout=_DOWNLOAD_TIMEOUT_SECONDS,
                checksum=None,
                retry=_DOWNLOAD_RETRY,
            )
            expected_size = end - start + 1
            if len(chunk) != expected_size:
                raise OSError(
                    f"Range download for {object_ref.object_name!r} returned {len(chunk)} bytes, "
                    f"expected {expected_size}."
                )
            chunks.append(chunk)
        return tuple(chunks)
    finally:
        if owns_client:
            client.close()


class GcsRangeReader:
    """A read-only seekable file over one immutable GCS object generation that fetches only what is read.

    The object is divided into fixed blocks, and a read fetches the blocks it lacks in ranged requests of at
    most ``_RANGE_READER_MAXIMUM_REQUEST_BLOCKS`` consecutive blocks. A read that continues where the previous
    request ended requests twice as many blocks as that request, so a long sequential read costs few requests
    while a read after a seek fetches only the blocks it covers. Every fetched block is kept until
    `discard_fetched_blocks`, so its memory use is the blocks it has touched. The caller owns ``client``.
    """

    def __init__(self, object_ref: GcsObjectRef, *, client: storage.Client) -> None:
        self._object_ref = object_ref
        self._client = client
        self._num_blocks = -(-object_ref.size_bytes // _RANGE_READER_BLOCK_BYTES)
        self._blocks: dict[int, bytes] = {}
        self._position = 0
        self._stop_block_of_last_request = -1
        self._blocks_in_last_request = 0
        self._num_requests = 0

    @property
    def num_requests(self) -> int:
        """Ranged requests issued since construction, including those whose blocks were discarded."""
        return self._num_requests

    @property
    def fetched_bytes(self) -> int:
        """Bytes of the fetched blocks currently held."""
        return sum(len(block) for block in self._blocks.values())

    def fetched_ranges(self) -> tuple[tuple[int, bytes], ...]:
        """Every fetched block as ``(byte offset, data)``, in offset order."""
        return tuple((block * _RANGE_READER_BLOCK_BYTES, self._blocks[block]) for block in sorted(self._blocks))

    def discard_fetched_blocks(self) -> None:
        """Drop every fetched block; a later read fetches again.

        A demuxer that read through this object can keep it alive in a reference cycle after it is closed,
        and a process holding many long-lived objects seldom runs the full collection that frees such a
        cycle, so the blocks are released here rather than with the reader.
        """
        self._blocks.clear()
        self._stop_block_of_last_request = -1
        self._blocks_in_last_request = 0

    def _fetch_blocks(self, first_block: int, stop_block: int) -> None:
        start = first_block * _RANGE_READER_BLOCK_BYTES
        stop = min(stop_block * _RANGE_READER_BLOCK_BYTES, self._object_ref.size_bytes)
        (data,) = download_byte_ranges(self._object_ref, ((start, stop - 1),), client=self._client)
        self._num_requests += 1
        for block in range(first_block, stop_block):
            offset = (block - first_block) * _RANGE_READER_BLOCK_BYTES
            self._blocks[block] = data[offset : offset + _RANGE_READER_BLOCK_BYTES]
        self._stop_block_of_last_request = stop_block
        self._blocks_in_last_request = stop_block - first_block

    def fetch(self, start: int, stop: int) -> None:
        """Fetch the missing blocks of bytes ``[start, stop)``.

        Each run of consecutive missing blocks is fetched in requests of at most
        ``_RANGE_READER_MAXIMUM_REQUEST_BLOCKS`` blocks.
        """
        if not 0 <= start <= stop <= self._object_ref.size_bytes:
            raise ValueError(
                f"Invalid byte span [{start}, {stop}) for {self._object_ref.object_name!r} with size "
                f"{self._object_ref.size_bytes}."
            )
        block = start // _RANGE_READER_BLOCK_BYTES
        stop_block = -(-stop // _RANGE_READER_BLOCK_BYTES)
        while block < stop_block:
            if block in self._blocks:
                block += 1
                continue
            run_stop = block
            while (
                run_stop < stop_block
                and run_stop not in self._blocks
                and run_stop - block < _RANGE_READER_MAXIMUM_REQUEST_BLOCKS
            ):
                run_stop += 1
            self._fetch_blocks(block, run_stop)
            block = run_stop

    def read(self, size: int = -1) -> bytes:
        remaining = self._object_ref.size_bytes - self._position
        size = remaining if size < 0 else min(size, remaining)
        if size <= 0:
            return b""
        first_block = self._position // _RANGE_READER_BLOCK_BYTES
        stop_block = -(-(self._position + size) // _RANGE_READER_BLOCK_BYTES)
        for block in range(first_block, stop_block):
            if block in self._blocks:
                continue
            read_ahead_blocks = (
                min(2 * self._blocks_in_last_request, _RANGE_READER_MAXIMUM_REQUEST_BLOCKS)
                if block == self._stop_block_of_last_request
                else 1
            )
            request_limit_block = min(max(block + read_ahead_blocks, stop_block), self._num_blocks)
            run_stop = block
            while (
                run_stop < request_limit_block
                and run_stop not in self._blocks
                and run_stop - block < _RANGE_READER_MAXIMUM_REQUEST_BLOCKS
            ):
                run_stop += 1
            self._fetch_blocks(block, run_stop)
        offset = self._position - first_block * _RANGE_READER_BLOCK_BYTES
        self._position += size
        if stop_block - first_block == 1:
            # Demuxers read in pieces far smaller than a block; slicing the block avoids copying it whole.
            return self._blocks[first_block][offset : offset + size]
        data = b"".join(self._blocks[block] for block in range(first_block, stop_block))
        return data[offset : offset + size]

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self._position + offset
        elif whence == os.SEEK_END:
            position = self._object_ref.size_bytes + offset
        else:
            raise ValueError(f"Unsupported whence {whence}.")
        if position < 0:
            raise ValueError(f"Cannot seek to negative position {position}.")
        self._position = position
        return position

    def tell(self) -> int:
        return self._position

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True


def _destination_path(destination_root: str, object_name: str) -> str:
    """Map a bucket-relative object name below ``destination_root`` without traversal."""
    object_path = pathlib.PurePosixPath(object_name)
    if object_path == pathlib.PurePosixPath(".") or object_path.is_absolute() or ".." in object_path.parts:
        raise ValueError(f"GCS object name must be a relative path below the destination root: {object_name!r}")
    root = pathlib.Path(os.path.expanduser(destination_root)).resolve()
    destination = root.joinpath(*object_path.parts).resolve()
    if destination != root and root not in destination.parents:
        raise ValueError(f"GCS object path escapes the destination root: {object_name!r}")
    return str(destination)


def _validate_destinations(objects: Collection[GcsObjectRef], destination_root: str) -> None:
    """Reject object sets whose final or temporary local paths collide."""
    object_by_destination: dict[str, GcsObjectRef] = {}
    for object_ref in objects:
        destination = _destination_path(destination_root, object_ref.object_name)
        previous = object_by_destination.get(destination)
        if previous is not None:
            raise ValueError(
                f"GCS objects {previous.object_name!r} and {object_ref.object_name!r} map to the same "
                f"destination {destination!r}."
            )
        object_by_destination[destination] = object_ref

    destinations = set(object_by_destination)
    for destination, object_ref in object_by_destination.items():
        partial_path = f"{destination}.partial"
        if partial_path in destinations:
            conflicting_object = object_by_destination[partial_path]
            raise ValueError(
                f"GCS object {conflicting_object.object_name!r} collides with the temporary path for "
                f"{object_ref.object_name!r}."
            )


def _download_rate_limited(
    blob: storage.Blob,
    partial_path: str,
    object_ref: GcsObjectRef,
    max_bytes_per_second: int,
) -> None:
    """Download one generation in fixed ranges at the requested average byte rate.

    Each range length is validated. The assembled CRC32C is also verified when the
    object metadata provides one.
    """
    blob.reload()
    checksum = google_crc32c.Checksum()
    started_at = time.perf_counter()
    bytes_written = 0
    with open(partial_path, "wb") as file:
        while bytes_written < object_ref.size_bytes:
            range_end = min(bytes_written + _RATE_LIMITED_CHUNK_SIZE_BYTES, object_ref.size_bytes) - 1
            chunk = blob.download_as_bytes(
                start=bytes_written,
                end=range_end,
                if_generation_match=object_ref.generation,
                timeout=_DOWNLOAD_TIMEOUT_SECONDS,
                checksum=None,
                retry=_DOWNLOAD_RETRY,
            )
            expected_chunk_size = range_end - bytes_written + 1
            if len(chunk) != expected_chunk_size:
                raise OSError(
                    f"Range download for {object_ref.object_name!r} returned {len(chunk)} bytes, "
                    f"expected {expected_chunk_size}."
                )
            file.write(chunk)
            checksum.update(chunk)
            bytes_written += len(chunk)
            sleep_seconds = bytes_written / max_bytes_per_second - (time.perf_counter() - started_at)
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    actual_crc32c = base64.b64encode(checksum.digest()).decode("ascii")
    if blob.crc32c is not None and actual_crc32c != blob.crc32c:
        raise OSError(f"CRC32C mismatch for {object_ref.object_name!r}: expected {blob.crc32c}, got {actual_crc32c}.")


def _flush_file(path: str, *, evict_from_page_cache: bool) -> None:
    """Flush a completed temporary file and optionally evict its cached pages."""
    file_descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(file_descriptor)
        if evict_from_page_cache:
            if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
                raise OSError("Page-cache eviction is not supported on this platform.")
            os.posix_fadvise(file_descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(file_descriptor)


def _download_one(
    object_ref: GcsObjectRef,
    destination_root: str,
    client: storage.Client,
    *,
    slice_workers: int,
    max_bytes_per_second: int | None,
    evict_from_page_cache: bool,
) -> tuple[Literal["skipped", "downloaded"], int]:
    """Materialize one object through a sibling temporary file.

    A same-sized destination is reused. New transfers pin the requested generation,
    validate the resulting size, flush the temporary file, and atomically replace the
    destination. Failures do not replace the destination; a subsequent attempt
    overwrites any temporary file that remains.
    """
    destination = _destination_path(destination_root, object_ref.object_name)
    if os.path.isfile(destination) and os.path.getsize(destination) == object_ref.size_bytes:
        return "skipped", 0

    os.makedirs(os.path.dirname(destination), exist_ok=True)
    partial_path = f"{destination}.partial"
    blob = client.bucket(object_ref.bucket).blob(object_ref.object_name, generation=object_ref.generation)
    if max_bytes_per_second is not None:
        _download_rate_limited(blob, partial_path, object_ref, max_bytes_per_second)
    elif object_ref.size_bytes >= _SLICED_DOWNLOAD_THRESHOLD_BYTES:
        transfer_manager.download_chunks_concurrently(
            blob,
            partial_path,
            chunk_size=_SLICE_SIZE_BYTES,
            max_workers=slice_workers,
            worker_type=transfer_manager.THREAD,
            download_kwargs={
                "if_generation_match": object_ref.generation,
                "timeout": _DOWNLOAD_TIMEOUT_SECONDS,
                "retry": _DOWNLOAD_RETRY,
            },
        )
    else:
        blob.download_to_filename(
            partial_path,
            if_generation_match=object_ref.generation,
            timeout=_DOWNLOAD_TIMEOUT_SECONDS,
            retry=_DOWNLOAD_RETRY,
        )

    actual_size = os.path.getsize(partial_path)
    if actual_size != object_ref.size_bytes:
        raise OSError(
            f"Downloaded GCS object {object_ref.object_name!r} has {actual_size} bytes, "
            f"expected {object_ref.size_bytes}."
        )
    _flush_file(partial_path, evict_from_page_cache=evict_from_page_cache)
    os.replace(partial_path, destination)
    return "downloaded", object_ref.size_bytes


def materialize_objects(
    objects: Collection[GcsObjectRef],
    destination_root: str,
    *,
    client: storage.Client | None = None,
    max_connections: int = 96,
    max_bytes_per_second: int | None = None,
    evict_from_page_cache: bool = False,
) -> None:
    """Materialize GCS object references below ``destination_root``.

    Newly transferred objects are fetched at their exact generations. Existing files
    are reused by size, so callers must exclusively own the destination tree and
    invalidate it when the object plan changes. ``max_connections`` bounds concurrent
    requests across both whole-file and sliced downloads. A bandwidth limit requires
    sequential materialization and therefore applies across every downloaded object.
    Page-cache eviction applies to newly downloaded files and requires
    ``posix_fadvise`` support. The function closes clients it creates and leaves an
    explicitly supplied client open for its caller. A materialization logs at info only after it has run for at
    least ``_MIN_PROGRESS_LOG_INTERVAL_SECONDS`` (progress at that interval, then completion); shorter ones log at
    debug.
    """
    if max_connections <= 0:
        raise ValueError("max_connections must be positive.")
    if max_bytes_per_second is not None:
        if max_bytes_per_second <= 0:
            raise ValueError("max_bytes_per_second must be positive.")
        if max_connections != 1:
            raise ValueError("max_bytes_per_second requires max_connections=1.")
    objects = tuple(objects)
    if not objects:
        logger.debug("GCS materialization to %s has no objects.", destination_root)
        return
    _validate_destinations(objects, destination_root)

    owns_client = client is None
    if client is None:
        client = pooled_storage_client(max_connections)
    try:
        _materialize_objects_with_client(
            objects,
            destination_root,
            client,
            max_connections=max_connections,
            max_bytes_per_second=max_bytes_per_second,
            evict_from_page_cache=evict_from_page_cache,
        )
    finally:
        if owns_client:
            client.close()


def _materialize_objects_with_client(
    objects: tuple[GcsObjectRef, ...],
    destination_root: str,
    client: storage.Client,
    *,
    max_connections: int,
    max_bytes_per_second: int | None,
    evict_from_page_cache: bool,
) -> None:
    """Run validated materialization with an already-created GCS client."""
    total_objects = len(objects)
    total_bytes = sum(object_ref.size_bytes for object_ref in objects)
    logger.debug(
        "GCS materialization started: %d objects (%.3f GB) to %s with up to %d concurrent requests%s.",
        total_objects,
        total_bytes / 1e9,
        destination_root,
        max_connections,
        f" at {max_bytes_per_second / 1e6:.1f} MB/s" if max_bytes_per_second is not None else "",
    )

    slice_workers_per_object = min(max_connections, _MAX_SLICE_WORKERS_PER_FILE)
    download_one = functools.partial(
        _download_one,
        destination_root=destination_root,
        client=client,
        slice_workers=slice_workers_per_object,
        max_bytes_per_second=max_bytes_per_second,
        evict_from_page_cache=evict_from_page_cache,
    )
    started_at = time.perf_counter()
    last_progress_log = started_at
    completed_objects = 0
    materialized_bytes = 0
    transferred_bytes = 0
    skipped_objects = 0

    def record_result(object_ref: GcsObjectRef, result: tuple[Literal["skipped", "downloaded"], int]) -> None:
        nonlocal completed_objects, materialized_bytes, transferred_bytes, skipped_objects, last_progress_log
        status, bytes_transferred = result
        completed_objects += 1
        materialized_bytes += object_ref.size_bytes
        transferred_bytes += bytes_transferred
        if status == "skipped":
            skipped_objects += 1
        now = time.perf_counter()
        if now - last_progress_log < _MIN_PROGRESS_LOG_INTERVAL_SECONDS:
            return
        elapsed = max(now - started_at, 1e-9)
        materialization_rate = materialized_bytes / elapsed
        remaining_bytes = total_bytes - materialized_bytes
        eta_minutes = remaining_bytes / materialization_rate / 60 if materialization_rate > 0 else float("inf")
        logger.info(
            "GCS materialization progress: %d/%d objects, %.3f/%.3f GB to %s; "
            "%.1f MB/s transferred, ETA %.1f min, %d skipped.",
            completed_objects,
            total_objects,
            materialized_bytes / 1e9,
            total_bytes / 1e9,
            destination_root,
            transferred_bytes / elapsed / 1e6,
            eta_minutes,
            skipped_objects,
        )
        last_progress_log = now

    if max_connections == 1:
        for object_ref in objects:
            record_result(object_ref, download_one(object_ref))
    else:
        whole_file_objects = tuple(
            object_ref for object_ref in objects if object_ref.size_bytes < _SLICED_DOWNLOAD_THRESHOLD_BYTES
        )
        sliced_objects = tuple(
            object_ref for object_ref in objects if object_ref.size_bytes >= _SLICED_DOWNLOAD_THRESHOLD_BYTES
        )
        for phase_objects, concurrent_object_workers in (
            (whole_file_objects, max_connections),
            (sliced_objects, max(1, max_connections // slice_workers_per_object)),
        ):
            if not phase_objects:
                continue
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_object_workers) as executor:
                object_ref_by_future = {
                    executor.submit(download_one, object_ref): object_ref for object_ref in phase_objects
                }
                for future in concurrent.futures.as_completed(object_ref_by_future):
                    object_ref = object_ref_by_future[future]
                    record_result(object_ref, future.result())

    elapsed = time.perf_counter() - started_at
    # The rolling-fragment store materializes one object per call, many per fragment, so only materializations that ran
    # long enough to log progress also log their start-to-finish summary at info.
    completion_log_level = logging.INFO if elapsed >= _MIN_PROGRESS_LOG_INTERVAL_SECONDS else logging.DEBUG
    logger.log(
        completion_log_level,
        "GCS materialization complete: %d objects (%.3f GB) to %s in %.1f seconds; %.3f GB transferred, %d skipped.",
        completed_objects,
        materialized_bytes / 1e9,
        destination_root,
        elapsed,
        transferred_bytes / 1e9,
        skipped_objects,
    )
