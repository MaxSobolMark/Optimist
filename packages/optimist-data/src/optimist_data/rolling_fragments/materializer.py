"""Parquet projection for rolling fragments, and ranged fetches of the parts of a packed video that decoding one of
its episodes reads.
"""

import dataclasses
import io
import math
import os
import pathlib

import av
from google.cloud import storage
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from optimist_core import gcs_download

_PARQUET_PROJECTION_COMPRESSION = "zstd"
_PARQUET_PROJECTION_STAGING_OVERHEAD_BYTES = 1024 * 1024
_EPISODE_INDEX_COLUMN = "episode_index"
# Packets fetched past an episode's last frame, and from the start of the file. A decoder asked for the
# episode's last frame reads ahead by its frame-reordering depth plus its thread count before it returns the
# frame, and one probing the stream on open reads the file's first packets.
_EPISODE_VIDEO_MARGIN_PACKETS = 64


def parquet_projection_size_limit(source_size_bytes: int) -> int:
    """Return the enforced staging allocation limit for a projected Parquet."""
    if type(source_size_bytes) is not int or source_size_bytes < 0:
        raise ValueError("Parquet source size must be a non-negative integer.")
    return 2 * source_size_bytes + _PARQUET_PROJECTION_STAGING_OVERHEAD_BYTES


@dataclasses.dataclass(frozen=True)
class EpisodeVideoSpan:
    """One episode's place in a video file that packs many.

    ``from_timestamp`` is the episode's start in seconds after the video stream's start time, and
    ``num_frames`` is its frame count.
    """

    from_timestamp: float
    num_frames: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.from_timestamp) or self.from_timestamp < 0:
            raise ValueError(f"Episode video start must be finite and non-negative, got {self.from_timestamp}.")
        if type(self.num_frames) is not int or self.num_frames <= 0:
            raise ValueError(f"Episode video frame count must be a positive integer, got {self.num_frames}.")


@dataclasses.dataclass(frozen=True)
class EpisodeVideoParts:
    """The parts of a packed video that decoding one of its episodes reads.

    ``ranges`` holds them as ``(byte offset, data)`` in offset order, and ``num_requests`` counts the ranged
    requests that fetched them.
    """

    ranges: tuple[tuple[int, bytes], ...]
    num_requests: int

    @property
    def num_bytes(self) -> int:
        return sum(len(data) for _, data in self.ranges)

    def write(self, path: pathlib.Path, *, size_bytes: int) -> None:
        """Write a file of the whole video's length that holds these parts at their offsets and holes elsewhere.

        A decoder that seeks within the episode reads the same bytes from it as from the whole video, so frame
        indices and timestamps keep their meaning. The file allocates only the parts.
        """
        with path.open("wb") as file:
            # Sized before the parts land, so no write extends the file: XFS preallocates past the end of a file
            # that writes extend and fills that preallocation with zeros when a later write lands beyond it, which
            # allocated about twice the parts' bytes.
            file.truncate(size_bytes)
            for offset, data in self.ranges:
                os.pwrite(file.fileno(), data, offset)


def _video_packet_span(
    container: av.container.InputContainer,
    stream: av.VideoStream,
    *,
    start_pts: int,
    stop_pts: int | None,
) -> tuple[int, int]:
    """Byte span of ``stream``'s packets that decoding the frames in ``[start_pts, stop_pts)`` can read.

    It starts one keyframe before the keyframe at or before ``start_pts``, since a decoder that derives the
    timestamp to seek to from a frame index can land a keyframe early, and runs through
    ``_EPISODE_VIDEO_MARGIN_PACKETS`` packets at or past ``stop_pts``. A ``stop_pts`` of None bounds the span
    to that many packets from ``start_pts``.
    """
    container.seek(start_pts, stream=stream, backward=True)
    first_packet = next((packet for packet in container.demux(stream) if packet.pts is not None), None)
    if first_packet is None:
        raise ValueError(f"Video has no packets at or after timestamp {start_pts}.")
    if first_packet.pts > (stream.start_time or 0):
        container.seek(first_packet.pts - 1, stream=stream, backward=True)
    else:
        container.seek(first_packet.pts, stream=stream, backward=True)
    span_start: int | None = None
    span_stop = 0
    num_packets_past_stop = 0
    for packet in container.demux(stream):
        if packet.pts is None:
            continue
        if packet.pos is None or packet.pos < 0:
            raise ValueError("Video container does not report packet byte positions.")
        span_start = packet.pos if span_start is None else min(span_start, packet.pos)
        span_stop = max(span_stop, packet.pos + packet.size)
        if stop_pts is None or packet.pts >= stop_pts:
            num_packets_past_stop += 1
            if num_packets_past_stop >= _EPISODE_VIDEO_MARGIN_PACKETS:
                break
    if span_start is None:
        raise ValueError(f"Video has no packets at or after timestamp {start_pts}.")
    return span_start, span_stop


def fetch_episode_video_parts(
    object_ref: gcs_download.GcsObjectRef,
    span: EpisodeVideoSpan,
    *,
    client: storage.Client | None = None,
) -> EpisodeVideoParts:
    """Fetch, by ranged requests, the parts of a packed video that decoding one of its episodes reads.

    These are whatever the demuxer reads to open the file (its index), the file's first packets, and the
    episode's packets from one keyframe before it through a margin past its end. A supplied client remains
    caller-owned.
    """
    owns_client = client is None
    if client is None:
        client = gcs_download.pooled_storage_client(1)
    reader = gcs_download.GcsRangeReader(object_ref, client=client)
    try:
        with av.open(reader) as container:
            if not container.streams.video:
                raise ValueError(f"Video object {object_ref.object_name!r} has no video stream.")
            stream = container.streams.video[0]
            if stream.average_rate is None or stream.time_base is None:
                raise ValueError(f"Video object {object_ref.object_name!r} does not report its frame rate.")
            stream_start_pts = stream.start_time or 0
            episode_start_pts = stream_start_pts + round(span.from_timestamp / stream.time_base)
            episode_stop_pts = episode_start_pts + round(span.num_frames / stream.average_rate / stream.time_base)
            if stream.duration is not None and episode_start_pts >= stream_start_pts + stream.duration:
                raise ValueError(
                    f"An episode starting at {span.from_timestamp} s lies past the end of video "
                    f"{object_ref.object_name!r}."
                )
            packet_spans = (
                _video_packet_span(container, stream, start_pts=stream_start_pts, stop_pts=None),
                _video_packet_span(container, stream, start_pts=episode_start_pts, stop_pts=episode_stop_pts),
            )
        for span_start, span_stop in packet_spans:
            reader.fetch(span_start, span_stop)
        return EpisodeVideoParts(ranges=reader.fetched_ranges(), num_requests=reader.num_requests)
    finally:
        # The closed container still references the reader through a reference cycle.
        reader.discard_fetched_blocks()
        if owns_client:
            client.close()


class _SizeLimitedWriter(io.RawIOBase):
    """Sequential file sink that rejects a write before it exceeds its allocation limit."""

    def __init__(self, path: pathlib.Path, size_limit: int) -> None:
        super().__init__()
        self._file = path.open("wb")
        self._size_limit = size_limit

    def writable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._file.tell()

    def write(self, payload: bytes) -> int:
        if self.tell() + len(payload) > self._size_limit:
            raise OSError(f"Projected Parquet exceeds its {self._size_limit:,}-byte staging limit.")
        return self._file.write(payload)

    def flush(self) -> None:
        if not self._file.closed:
            self._file.flush()

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._file.flush()
            os.fsync(self._file.fileno())
        finally:
            try:
                self._file.close()
            finally:
                super().close()


def project_parquet_file(
    source_path: pathlib.Path,
    destination_path: pathlib.Path,
    columns: tuple[str, ...],
    *,
    max_output_bytes: int,
    episode_index: int | None = None,
) -> int:
    """Write a zstd projection preserving row order, field schemas, metadata, and row groups.

    With ``episode_index``, only that episode's rows keep their values: every other row repeats the first row
    of its row group. The projection then has the source's row count, so row offsets into the file keep
    their meaning, but compresses to little more than the episode. A table that packs hundreds of episodes
    is otherwise staged whole for each fragment that reads one of them.
    """
    if not columns or tuple(sorted(set(columns))) != columns:
        raise ValueError("Projected Parquet columns must be non-empty, sorted, and unique.")
    if type(max_output_bytes) is not int or max_output_bytes <= 0:
        raise ValueError("Projected Parquet output limit must be a positive integer.")

    source = pq.ParquetFile(source_path)
    source_schema = source.schema_arrow
    missing_columns = tuple(column for column in columns if column not in source_schema.names)
    if missing_columns:
        raise ValueError(f"Parquet source {source_path} is missing projected columns {missing_columns}.")
    projected_schema = pa.schema(
        [source_schema.field(column) for column in columns],
        metadata=source_schema.metadata,
    )
    read_columns = list(columns)
    if episode_index is not None:
        if _EPISODE_INDEX_COLUMN not in source_schema.names:
            raise ValueError(
                f"Parquet source {source_path} has no {_EPISODE_INDEX_COLUMN!r} column to select an episode by."
            )
        if _EPISODE_INDEX_COLUMN not in columns:
            read_columns.append(_EPISODE_INDEX_COLUMN)
    num_episode_rows = 0
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        _SizeLimitedWriter(destination_path, max_output_bytes) as output,
        pq.ParquetWriter(
            output,
            projected_schema,
            compression=_PARQUET_PROJECTION_COMPRESSION,
        ) as writer,
    ):
        for row_group_index in range(source.num_row_groups):
            table = source.read_row_group(row_group_index, columns=read_columns)
            if episode_index is not None:
                in_episode = table.column(_EPISODE_INDEX_COLUMN).to_numpy() == episode_index
                num_episode_rows += int(in_episode.sum())
                if not in_episode.all():
                    table = table.take(np.where(in_episode, np.arange(table.num_rows), 0))
                table = table.select(list(columns)).cast(projected_schema)
            writer.write_table(table, row_group_size=max(1, table.num_rows))
    if episode_index is not None and num_episode_rows == 0:
        raise ValueError(f"Parquet source {source_path} has no rows of episode {episode_index}.")
    return source.metadata.num_rows


def _fsync_directory(path: pathlib.Path) -> None:
    directory_fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
