import pathlib

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from optimist_core import gcs_download
from optimist_data import lerobot_dataset_gcs_utils
from optimist_data.rolling_fragments import materializer as rolling_fragment_materializer


class _FakeClient:
    def __init__(self, payload):
        self.payload = payload

    def bucket(self, _):
        return self

    def blob(self, *_args, **_kwargs):
        return self

    def download_as_bytes(self, *, start, end, **_kwargs):
        return self.payload[start : end + 1]


def test_project_parquet_file_streams_row_groups_and_preserves_values(tmp_path):
    source_path = tmp_path / "source.parquet"
    destination_path = tmp_path / "projected.parquet"
    table = pa.table(
        {
            "a": np.arange(7, dtype=np.int64),
            "b": [f"value-{index}" for index in range(7)],
            "drop": np.arange(7, dtype=np.float32),
        }
    ).replace_schema_metadata({b"contract": b"test"})
    pq.write_table(table, source_path, row_group_size=3)

    num_rows = rolling_fragment_materializer.project_parquet_file(
        source_path,
        destination_path,
        ("a", "b"),
        max_output_bytes=source_path.stat().st_size * 2,
    )

    projected = pq.read_table(destination_path)
    assert num_rows == 7
    assert projected.equals(table.select(("a", "b")))
    assert projected.schema.metadata == table.schema.metadata
    assert pq.ParquetFile(destination_path).num_row_groups == 3


def test_project_parquet_file_rejects_unsorted_columns(tmp_path):
    source_path = tmp_path / "source.parquet"
    pq.write_table(pa.table({"a": [1], "b": [2]}), source_path)

    with pytest.raises(ValueError, match="sorted"):
        rolling_fragment_materializer.project_parquet_file(
            source_path, tmp_path / "invalid.parquet", ("b", "a"), max_output_bytes=1024
        )


def test_project_parquet_file_rejects_missing_columns(tmp_path):
    source_path = tmp_path / "source.parquet"
    pq.write_table(pa.table({"a": [1]}), source_path)

    with pytest.raises(ValueError, match="missing projected columns"):
        rolling_fragment_materializer.project_parquet_file(
            source_path, tmp_path / "missing.parquet", ("c",), max_output_bytes=1024
        )


def test_project_parquet_file_keeps_one_episode_of_a_packed_table(tmp_path):
    rng = np.random.default_rng(0)
    num_rows = 6000
    table = pa.table(
        {
            "action": pa.FixedSizeListArray.from_arrays(rng.standard_normal(num_rows * 8).astype(np.float32), 8),
            "episode_index": np.repeat(np.arange(6), 1000),
            "frame_index": np.tile(np.arange(1000), 6),
            "unused": rng.standard_normal(num_rows),
        }
    )
    source_path = tmp_path / "source.parquet"
    pq.write_table(table, source_path, row_group_size=2500)
    limit = rolling_fragment_materializer.parquet_projection_size_limit(source_path.stat().st_size)

    whole_path = tmp_path / "whole.parquet"
    episode_path = tmp_path / "episode.parquet"
    rolling_fragment_materializer.project_parquet_file(
        source_path, whole_path, ("action", "frame_index"), max_output_bytes=limit
    )
    num_rows_written = rolling_fragment_materializer.project_parquet_file(
        source_path, episode_path, ("action", "frame_index"), max_output_bytes=limit, episode_index=2
    )

    whole = pq.read_table(whole_path)
    episode = pq.read_table(episode_path)
    assert num_rows_written == num_rows
    assert episode.schema == whole.schema
    assert pq.ParquetFile(episode_path).num_row_groups == pq.ParquetFile(whole_path).num_row_groups == 3
    # The episode spans the end of the first row group and the start of the second.
    assert episode.slice(2000, 1000).equals(whole.slice(2000, 1000))
    assert episode.slice(0, 2000).equals(whole.take([0] * 2000))
    assert episode.slice(3000, 2000).equals(whole.take([2500] * 2000))
    assert episode.slice(5000, 1000).equals(whole.take([5000] * 1000))
    assert episode_path.stat().st_size < whole_path.stat().st_size // 3

    with pytest.raises(ValueError, match="no rows of episode 9"):
        rolling_fragment_materializer.project_parquet_file(
            source_path, tmp_path / "missing.parquet", ("action",), max_output_bytes=limit, episode_index=9
        )


def _packed_video(path: pathlib.Path, *, num_frames: int, frames_per_second: int) -> gcs_download.GcsObjectRef:
    """Write an H.264 video of noise with reordered frames and a keyframe every 12 frames."""
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=frames_per_second, options={"g": "12", "bf": "2"})
        stream.width = 64
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        for _ in range(num_frames):
            frame = av.VideoFrame.from_ndarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return gcs_download.GcsObjectRef("bucket", "videos/file-000.mp4", path.stat().st_size, generation=7)


@pytest.mark.parametrize("first_frame", [0, 300, 540])
def test_episode_video_parts_decode_like_the_whole_video(tmp_path, monkeypatch, first_frame):
    monkeypatch.setattr(gcs_download, "_RANGE_READER_BLOCK_BYTES", 4096)
    whole_path = tmp_path / "whole.mp4"
    video_object = _packed_video(whole_path, num_frames=600, frames_per_second=10)
    span = rolling_fragment_materializer.EpisodeVideoSpan(from_timestamp=first_frame / 10, num_frames=60)

    parts = rolling_fragment_materializer.fetch_episode_video_parts(
        video_object, span, client=_FakeClient(whole_path.read_bytes())
    )
    partial_path = tmp_path / "partial.mp4"
    parts.write(partial_path, size_bytes=video_object.size_bytes)

    assert partial_path.stat().st_size == video_object.size_bytes
    assert parts.num_bytes < video_object.size_bytes // 2
    assert partial_path.stat().st_blocks * 512 < video_object.size_bytes // 2
    whole = lerobot_dataset_gcs_utils.get_video_decoder(whole_path)
    partial = lerobot_dataset_gcs_utils.get_video_decoder(partial_path)
    assert partial.metadata.num_frames == whole.metadata.num_frames == 600
    episode_frames = list(range(first_frame, first_frame + 60))
    for indices in ([frame] for frame in (episode_frames[-1], episode_frames[0], episode_frames[30])):
        assert torch.equal(partial.get_frames_at(indices=indices).data, whole.get_frames_at(indices=indices).data)
    expected = whole.get_frames_at(indices=episode_frames)
    decoded = partial.get_frames_at(indices=episode_frames)
    assert torch.equal(decoded.data, expected.data)
    assert torch.equal(decoded.pts_seconds, expected.pts_seconds)


def test_episode_video_fetch_leaves_no_bytes_in_its_reader(tmp_path, monkeypatch):
    readers = []

    class RecordedReader(gcs_download.GcsRangeReader):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            readers.append(self)

    monkeypatch.setattr(gcs_download, "GcsRangeReader", RecordedReader)
    whole_path = tmp_path / "whole.mp4"
    video_object = _packed_video(whole_path, num_frames=120, frames_per_second=10)
    client = _FakeClient(whole_path.read_bytes())

    parts = rolling_fragment_materializer.fetch_episode_video_parts(
        video_object, rolling_fragment_materializer.EpisodeVideoSpan(from_timestamp=2.0, num_frames=30), client=client
    )
    with pytest.raises(ValueError, match="past the end"):
        rolling_fragment_materializer.fetch_episode_video_parts(
            video_object,
            rolling_fragment_materializer.EpisodeVideoSpan(from_timestamp=60.0, num_frames=10),
            client=client,
        )

    assert parts.num_bytes > 0
    assert [reader.fetched_bytes for reader in readers] == [0, 0]


def test_episode_video_parts_reject_an_episode_past_the_end_of_the_video(tmp_path):
    whole_path = tmp_path / "whole.mp4"
    video_object = _packed_video(whole_path, num_frames=24, frames_per_second=10)

    with pytest.raises(ValueError, match="past the end"):
        rolling_fragment_materializer.fetch_episode_video_parts(
            video_object,
            rolling_fragment_materializer.EpisodeVideoSpan(from_timestamp=60.0, num_frames=10),
            client=_FakeClient(whole_path.read_bytes()),
        )
