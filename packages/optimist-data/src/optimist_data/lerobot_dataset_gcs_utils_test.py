"""Tests for LeRobot v3.0 read support in `lerobot_dataset_gcs_utils`.

The decode-equivalence test needs a real v3.0 dataset on disk, so it is
marked `manual` and skipped unless OPTIMIST_V3_TEST_ROOT is set. It guards the one failure mode that
silently corrupts latents: an episode's frames being read at the wrong offset inside its
shared (many-episodes-per-file) v3 mp4/parquet.
"""

import contextvars
import fractions
import json
import os
import threading
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from optimist_data import lerobot_asset_provider
from optimist_data import lerobot_dataset_gcs_utils as gcs
from optimist_data import lerobot_training_dataset as _training_dataset

# The second episode must start at a nonzero offset in the shared video.
_V3_ROOT = os.environ.get("OPTIMIST_V3_TEST_ROOT", "")


def test_file_table_cache_is_byte_bounded_across_dataset_leaves(monkeypatch):
    class FakeTable:
        def __init__(self, nbytes: int) -> None:
            self.nbytes = nbytes

    gcs._clear_file_table_cache()
    monkeypatch.setattr(gcs._file_table_cache, "max_bytes", 10)
    try:
        first = FakeTable(6)
        second = FakeTable(6)
        gcs._file_table_cache.put(("first.parquet", ("action",)), first)
        gcs._file_table_cache.put(("second.parquet", ("action",)), second)

        assert gcs._file_table_cache.get(("first.parquet", ("action",))) is None
        assert gcs._file_table_cache.get(("second.parquet", ("action",))) is second
        assert gcs._file_table_cache.total_bytes == 6

        gcs._file_table_cache.put(("oversized.parquet", None), FakeTable(11))
        assert gcs._file_table_cache.get(("oversized.parquet", None)) is None
        assert gcs._file_table_cache.total_bytes == 6
    finally:
        gcs._clear_file_table_cache()


def test_file_table_cache_keeps_tables_of_one_source_file_apart_when_a_provider_stages_them_separately(tmp_path):
    source_path = "gs://bucket/dataset/data/chunk-000/file-000.parquet"
    staged_paths = {}
    for episode in (0, 1):
        staged_paths[episode] = tmp_path / f"episode_{episode}.parquet"
        pq.write_table(pa.table({"action": [float(episode)] * 3}), staged_paths[episode])

    class EpisodeProvider:
        def __init__(self, episode: int) -> None:
            self._episode = episode

        def resolve_path(self, path: str) -> str:
            assert path == source_path
            return str(staged_paths[self._episode])

    dataset = object.__new__(gcs.LazyHfDataset)
    dataset.files = [source_path, source_path]
    dataset._parquet_columns = ["action"]
    gcs._clear_file_table_cache()
    try:
        actions = []
        for episode in (0, 1, 0):
            with lerobot_asset_provider.activate(EpisodeProvider(episode)):
                actions.append(dataset._read_file_table(episode).column("action").to_pylist())
        assert actions == [[0.0] * 3, [1.0] * 3, [0.0] * 3]
    finally:
        gcs._clear_file_table_cache()


def test_video_decoder_cache_reuses_path_and_resize_geometry(monkeypatch):
    constructor_calls = []

    class FakeDecoder:
        def __init__(self, path, *, device, decode_resize_hw, num_ffmpeg_threads):
            assert num_ffmpeg_threads == 1
            constructor_calls.append((path, device, decode_resize_hw))

    monkeypatch.setattr(gcs, "_open_video_decoder", FakeDecoder)
    monkeypatch.setattr(gcs, "_video_decoder_cache", gcs._VideoDecoderCache(max_entries=2))

    original = gcs.get_video_decoder("episode.mp4")
    assert gcs.get_video_decoder("episode.mp4") is original
    resized = gcs.get_video_decoder("episode.mp4", decode_resize_hw=(192, 384))
    assert resized is not original
    gcs.get_video_decoder("next_episode.mp4")
    reopened = gcs.get_video_decoder("episode.mp4")
    cuda_decoder = gcs.get_video_decoder("episode.mp4", device="cuda")

    assert reopened is not original
    assert cuda_decoder is not reopened
    assert [path for path, _, _ in constructor_calls] == [
        "episode.mp4",
        "episode.mp4",
        "next_episode.mp4",
        "episode.mp4",
        "episode.mp4",
    ]
    assert constructor_calls[1][2] == (192, 384)
    assert constructor_calls[-1][1] == "cuda"


def test_set_video_decoder_threads_reopens_decoders_with_the_new_thread_count(monkeypatch):
    opened_thread_counts = []

    class FakeDecoder:
        def __init__(self, path, *, device, decode_resize_hw, num_ffmpeg_threads):
            opened_thread_counts.append(num_ffmpeg_threads)

    monkeypatch.setattr(gcs, "_open_video_decoder", FakeDecoder)
    monkeypatch.setattr(gcs, "_video_decoder_cache", gcs._VideoDecoderCache(max_entries=2))

    single_threaded = gcs.get_video_decoder("episode.mp4")
    gcs.set_video_decoder_threads(4)
    multi_threaded = gcs.get_video_decoder("episode.mp4")

    assert multi_threaded is not single_threaded
    assert opened_thread_counts == [1, 4]
    with pytest.raises(ValueError, match="must be positive"):
        gcs.set_video_decoder_threads(0)


def test_file_table_cache_releases_arrow_memory_after_eviction_threshold(monkeypatch):
    class FakeTable:
        def __init__(self, nbytes: int) -> None:
            self.nbytes = nbytes

    class FakeMemoryPool:
        def __init__(self) -> None:
            self.num_releases = 0

        def release_unused(self) -> None:
            self.num_releases += 1

    memory_pool = FakeMemoryPool()
    monkeypatch.setattr(gcs, "_FILE_TABLE_CACHE_RELEASE_BYTES", 10)
    monkeypatch.setattr(gcs.pa, "default_memory_pool", lambda: memory_pool)
    cache = gcs._FileTableCache(max_bytes=10)

    cache.put(("first.parquet", None), FakeTable(6))
    cache.put(("second.parquet", None), FakeTable(6))
    assert memory_pool.num_releases == 0
    cache.put(("third.parquet", None), FakeTable(6))
    assert memory_pool.num_releases == 1


def test_parquet_file_cache_is_process_wide_and_closes_evicted_entries(monkeypatch):
    opened_paths = []
    closed_handles = []
    opened_entries = {}

    def open_parquet_file(path):
        opened_paths.append(path)
        entry = object(), None, object()
        opened_entries[path] = entry
        return entry

    def close_parquet_file(handle, arrow_source, source):
        closed_handles.append((handle, arrow_source, source))

    monkeypatch.setattr(gcs, "_open_parquet_file", open_parquet_file)
    monkeypatch.setattr(gcs, "_close_parquet_file", close_parquet_file)
    cache = gcs._ParquetFileCache(max_entries=2)

    first = cache.get("first.parquet")
    assert cache.get("first.parquet") is first
    cache.get("second.parquet")
    cache.get("third.parquet")

    assert opened_paths == ["first.parquet", "second.parquet", "third.parquet"]
    assert len(cache.entries) == 2
    assert "first.parquet" not in cache.entries
    assert closed_handles == [opened_entries["first.parquet"]]

    cache.clear()
    assert cache.entries == {}
    assert len(closed_handles) == 3


def test_open_parquet_file_reads_gcs_through_arrow_filesystem(monkeypatch):
    output = pa.BufferOutputStream()
    pq.write_table(pa.table({"value": [7]}), output)
    parquet_bytes = output.getvalue()
    opened_paths = []

    def open_gcs_input_file(path):
        opened_paths.append(path)
        return pa.BufferReader(parquet_bytes)

    monkeypatch.setattr(gcs, "_open_gcs_input_file", open_gcs_input_file)
    handle, arrow_source, source = gcs._open_parquet_file("gs://bucket/dataset/data.parquet")
    try:
        assert arrow_source is None
        assert handle.read().column("value").to_pylist() == [7]
    finally:
        gcs._close_parquet_file(handle, arrow_source, source)

    assert opened_paths == ["gs://bucket/dataset/data.parquet"]


def test_remote_v2_metadata_readers_preserve_lerobot_types(monkeypatch):
    payloads = {
        "gs://bucket/dataset/meta/info.json": json.dumps(
            {
                "codebase_version": "v2.1",
                "features": {"action": {"shape": [2], "dtype": "float32"}},
            }
        ),
        "gs://bucket/dataset/meta/tasks.jsonl": '{"task_index": 2, "task": "second"}\n'
        '{"task_index": 1, "task": "first"}\n',
        "gs://bucket/dataset/meta/episodes.jsonl": '{"episode_index": 3, "length": 4}\n'
        '{"episode_index": 1, "length": 2}\n',
    }

    class FakeGcsPath:
        def __init__(self, path):
            self.path = str(path)

        def __truediv__(self, child):
            return FakeGcsPath(f"{self.path.rstrip('/')}/{child}")

        def __str__(self):
            return self.path

        def read_text(self):
            return payloads[self.path]

    monkeypatch.setattr(gcs.epath, "Path", FakeGcsPath)

    info = gcs._read_info("gs://bucket/dataset")
    tasks, task_indices = gcs.read_v2_tasks_meta("gs://bucket/dataset")
    episodes = gcs.read_v2_episodes_meta("gs://bucket/dataset")

    assert info["features"]["action"]["shape"] == (2,)
    assert tasks == {1: "first", 2: "second"}
    assert task_indices == {"first": 1, "second": 2}
    assert list(episodes) == [1, 3]


def _load_single_episode_v2_metadata(metadata):
    metadata.info = {
        "codebase_version": "v2.1",
        "fps": 30,
        "features": {},
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }
    metadata.tasks = {}
    metadata.task_to_task_index = {}
    metadata.episodes = {0: {"episode_index": 0, "length": 2, "tasks": []}}
    metadata.episodes_stats = {}
    metadata.stats = {}


def test_fast_dataset_preserves_gcs_root_without_creating_directories(monkeypatch):
    monkeypatch.setattr(_training_dataset.FastLeRobotDatasetMetadata, "load_metadata", _load_single_episode_v2_metadata)

    dataset = _training_dataset.FastLeRobotDataset("repo", "gs://bucket/dataset", select_video_keys=())

    assert str(dataset.root) == "gs://bucket/dataset"
    assert dataset.hf_dataset.files == ["gs://bucket/dataset/data/chunk-000/episode_000000.parquet"]


def test_fast_dataset_decodes_gcs_videos_only_from_staged_copies(monkeypatch):
    monkeypatch.setattr(_training_dataset.FastLeRobotDatasetMetadata, "load_metadata", _load_single_episode_v2_metadata)
    dataset = _training_dataset.FastLeRobotDataset(
        "repo", "gs://bucket/dataset", video_backend="torchcodec", select_video_keys=("observation.images.top",)
    )
    query = {"observation.images.top": [0.0]}

    with pytest.raises(ValueError, match="must be staged locally"):
        dataset._query_videos(query, 0)

    resolved_sources = []

    class StagingProvider:
        def resolve_path(self, source_path: str) -> str:
            resolved_sources.append(source_path)
            return "/staged/top.mp4"

    def open_decoder(path, **kwargs):
        del kwargs
        raise FileNotFoundError(path)

    monkeypatch.setattr(gcs, "get_video_decoder", open_decoder)
    with (
        lerobot_asset_provider.activate(StagingProvider()),
        pytest.raises(FileNotFoundError, match=r"/staged/top\.mp4"),
    ):
        dataset._query_videos(query, 0)
    assert resolved_sources == ["gs://bucket/dataset/videos/chunk-000/observation.images.top/episode_000000.mp4"]


def test_fast_dataset_accepts_frame_timestamps_hours_into_a_packed_video(monkeypatch, tmp_path):
    monkeypatch.setattr(_training_dataset.FastLeRobotDatasetMetadata, "load_metadata", _load_single_episode_v2_metadata)
    dataset = _training_dataset.FastLeRobotDataset("repo", tmp_path, video_backend="torchcodec")
    frames_per_second = 30.0
    # Two times 4 microseconds apart on either side of a float32 rounding boundary: as float32 they would
    # be about 2 ms apart, far more than the tolerance.
    below = np.float32(19_000.0)
    above = np.nextafter(below, np.float32(np.inf))
    boundary = (float(below) + float(above)) / 2
    query_time = boundary - 2e-6
    frame_time = boundary + 2e-6
    assert abs(float(np.float32(query_time)) - float(np.float32(frame_time))) > 1e-3
    monkeypatch.setattr(dataset.meta, "video_from_timestamp", lambda _episode, _key: query_time)

    class FakeDecoder:
        metadata = types.SimpleNamespace(average_fps=frames_per_second)

        def get_frames_at(self, indices):
            assert indices == [round(query_time * frames_per_second)]
            return types.SimpleNamespace(
                data=torch.zeros((1, 3, 2, 2), dtype=torch.uint8),
                pts_seconds=torch.tensor([frame_time], dtype=torch.float64),
            )

    monkeypatch.setattr(gcs, "get_video_decoder", lambda *_args, **_kwargs: FakeDecoder())
    monkeypatch.setattr(dataset, "_video_decode_shape", lambda *_args: None)

    frames = dataset._query_videos({"observation.images.top": [0.0]}, 0)

    assert frames["observation.images.top"].shape == (3, 2, 2)


def test_fast_dataset_decodes_each_camera_at_its_own_size(monkeypatch, tmp_path):
    monkeypatch.setattr(_training_dataset.FastLeRobotDatasetMetadata, "load_metadata", _load_single_episode_v2_metadata)
    requested_sizes = []

    class DecodeSizeRecordedError(Exception):
        pass

    def open_decoder(path, *, decode_resize_hw):
        del path
        requested_sizes.append(decode_resize_hw)
        raise DecodeSizeRecordedError

    monkeypatch.setattr(gcs, "get_video_decoder", open_decoder)
    query = {"observation.images.top": [0.0]}

    for decode_resize_hw in ({"observation.images.top": (384, 512)}, (226, 302)):
        dataset = _training_dataset.FastLeRobotDataset(
            "repo",
            tmp_path,
            video_backend="torchcodec",
            decode_resize_hw=decode_resize_hw,
            select_video_keys=("observation.images.top",),
        )
        with pytest.raises(DecodeSizeRecordedError):
            dataset._query_videos(query, 0)
    unsized = _training_dataset.FastLeRobotDataset(
        "repo",
        tmp_path,
        video_backend="torchcodec",
        decode_resize_hw={"observation.images.left": (226, 302)},
        select_video_keys=("observation.images.top",),
    )

    assert requested_sizes == [(384, 512), (226, 302)]
    with pytest.raises(KeyError, match=r"observation\.images\.top"):
        unsized._query_videos(query, 0)


def test_aspect_preserving_decode_sizes_follow_each_videos_display_shape(monkeypatch, tmp_path):
    monkeypatch.setattr(_training_dataset.FastLeRobotDatasetMetadata, "load_metadata", _load_single_episode_v2_metadata)
    probed_paths = []
    requested_sizes = []

    class DecodeSizeRecordedError(Exception):
        pass

    def probe(path):
        probed_paths.append(path)
        # A 16:9 camera stored at 512x384 with a 4:3 pixel aspect ratio.
        return 384.0, 512.0 * 4 / 3

    def open_decoder(path, *, decode_resize_hw):
        del path
        requested_sizes.append(decode_resize_hw)
        raise DecodeSizeRecordedError

    monkeypatch.setattr(gcs, "video_display_shape", probe)
    monkeypatch.setattr(gcs, "get_video_decoder", open_decoder)
    query = {"observation.images.top": [0.0]}
    decode_size = gcs.AspectPreservingDecodeSize(min_box_shape=(192, 256))
    from_header = _training_dataset.FastLeRobotDataset(
        "repo",
        tmp_path,
        video_backend="torchcodec",
        decode_resize_hw={"observation.images.top": decode_size},
        select_video_keys=("observation.images.top",),
    )
    episode_shapes = np.zeros((1, 2), dtype=np.int32)
    episode_shapes[0] = (480, 640)
    from_episode_table = _training_dataset.FastLeRobotDataset(
        "repo",
        tmp_path,
        video_backend="torchcodec",
        decode_resize_hw=decode_size,
        select_video_keys=("observation.images.top",),
        episode_display_shapes=gcs.EpisodeDisplayShapes({"observation.images.top": episode_shapes}),
    )

    for dataset in (from_header, from_header, from_episode_table):
        with pytest.raises(DecodeSizeRecordedError):
            dataset._query_videos(query, 0)

    assert requested_sizes == [(192, 342), (192, 342), (192, 256)]
    assert len(probed_paths) == 1


def test_episode_display_shapes_reject_episodes_without_a_known_shape():
    shapes = gcs.EpisodeDisplayShapes({"observation.images.top": np.zeros((2, 2), dtype=np.int32)})

    with pytest.raises(KeyError, match="episode 1"):
        shapes.shape("observation.images.top", 1)


def test_video_display_shape_applies_the_pixel_aspect_ratio(tmp_path):
    av = pytest.importorskip("av")
    path = str(tmp_path / "anamorphic.mp4")
    with av.open(path, mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height = 512, 384
        stream.pix_fmt = "yuv420p"
        stream.codec_context.sample_aspect_ratio = fractions.Fraction(4, 3)
        for _ in range(2):
            frame = av.VideoFrame.from_ndarray(np.zeros((384, 512, 3), dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())

    height, width = gcs.video_display_shape(path)

    assert height == 384.0
    assert width == pytest.approx(512 * 4 / 3)


def test_video_display_shape_reads_an_unset_pixel_aspect_ratio_as_square(tmp_path):
    av = pytest.importorskip("av")
    path = str(tmp_path / "unset_aspect.mp4")
    with av.open(path, mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height = 320, 180
        stream.pix_fmt = "yuv420p"
        for _ in range(2):
            frame = av.VideoFrame.from_ndarray(np.zeros((180, 320, 3), dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())

    assert gcs.video_display_shape(path) == (180.0, 320.0)


def test_query_timestamps_address_video_frames_by_episode_position():
    dataset = object.__new__(_training_dataset.FastLeRobotDataset)
    dataset.meta = types.SimpleNamespace(video_keys=["observation.images.top", "observation.images.left"], fps=30)
    dataset._positional_episode_starts = np.array([0, 10])
    dataset._positional_episode_ends = np.array([10, 25])

    query_timestamps = dataset._get_query_timestamps(
        current_ts=0.4911, query_indices={"observation.images.top": [12, 15, 24]}
    )

    np.testing.assert_allclose(query_timestamps["observation.images.top"], [2 / 30, 5 / 30, 14 / 30])
    assert query_timestamps["observation.images.left"] == [0.4911]


def test_video_delay_moves_parquet_windows_back_within_the_episode():
    dataset = object.__new__(_training_dataset.FastLeRobotDataset)
    dataset.meta = types.SimpleNamespace(video_keys=["observation.images.top"], fps=30)
    dataset.episode_data_index = {"from": torch.tensor([0, 10]), "to": torch.tensor([10, 25])}
    dataset._positional_episode_starts = np.array([0, 10])
    dataset._positional_episode_ends = np.array([10, 25])
    dataset.delta_indices = {"observation.state": [0, 1, 2], "action": [0, 1], "observation.images.top": [0, 1]}
    dataset.video_delay_frames = np.array([0, 3])

    query_indices, padding = dataset._get_query_indices(11, ep_idx=7)

    assert query_indices["observation.state"] == [10, 10, 10]
    assert padding["observation.state_is_pad"].tolist() == [True, True, False]
    assert query_indices["action"] == [10, 10]
    assert query_indices["observation.images.top"] == [11, 12]
    assert padding["observation.images.top_is_pad"].tolist() == [False, False]

    query_indices, padding = dataset._get_query_indices(24, ep_idx=7)

    assert query_indices["observation.state"] == [21, 22, 23]
    assert not padding["observation.state_is_pad"].any()
    assert query_indices["observation.images.top"] == [24, 24]

    query_indices, _ = dataset._get_query_indices(8, ep_idx=3)

    assert query_indices["observation.state"] == [8, 9, 9]


def test_failed_parquet_open_does_not_poison_process_cache(tmp_path, monkeypatch):
    parquet_path = tmp_path / "created_after_first_open.parquet"
    dataset = gcs.LazyHfDataset(
        [str(parquet_path)],
        ep_from=pa.array([0]).to_numpy(),
        ep_to=pa.array([1]).to_numpy(),
    )
    cache = gcs._ParquetFileCache(max_entries=2)
    monkeypatch.setattr(gcs, "_parquet_file_cache", cache)

    with pytest.raises(FileNotFoundError):
        dataset._open_pq(str(parquet_path))
    assert cache.entries == {}

    pq.write_table(pa.table({"value": [7]}), parquet_path)
    assert dataset._open_pq(str(parquet_path)).read().column("value").to_pylist() == [7]


def test_read_column_at_indices_gathers_rows_across_episodes_sharing_a_file(tmp_path):
    # One v3-style parquet holding two episodes of three rows each.
    parquet_path = tmp_path / "file-000.parquet"
    pq.write_table(pa.table({"value": [10, 11, 12, 20, 21, 22]}), parquet_path)
    dataset = gcs.LazyHfDataset(
        [str(parquet_path), str(parquet_path)],
        ep_from=np.array([0, 3]),
        ep_to=np.array([3, 6]),
        in_file_start_row=np.array([0, 3]),
    )

    assert dataset.read_column_at_indices(np.array([5, 0, 4, 2]), "value") == [22, 10, 21, 12]


def test_uncached_episode_read_matches_the_cached_path_without_touching_the_cache(tmp_path, monkeypatch):
    parquet_path = tmp_path / "file-000.parquet"
    pq.write_table(pa.table({"value": [10, 11, 12, 20, 21, 22], "other": [0, 1, 2, 3, 4, 5]}), parquet_path)

    # Alias a logical name so both paths are checked to project and key results by the requested name.
    class AliasingDataset(gcs.LazyHfDataset):
        def _physical_column(self, logical_column: str) -> str:
            return "value" if logical_column == "logical.value" else logical_column

    dataset = AliasingDataset(
        [str(parquet_path), str(parquet_path)],
        ep_from=np.array([0, 3]),
        ep_to=np.array([3, 6]),
        in_file_start_row=np.array([0, 3]),
    )

    def fail_cache_get(_path):
        raise AssertionError("the uncached read must not use the process-wide parquet handle cache")

    with monkeypatch.context() as cache_patch:
        cache_patch.setattr(gcs._parquet_file_cache, "get", fail_cache_get)
        uncached = dataset.read_episode_columns_uncached(1, ["logical.value", "other"])
    cached = dataset.read_episode_columns(1, ["logical.value", "other"])

    assert set(uncached) == {"logical.value", "other"}
    np.testing.assert_array_equal(uncached["logical.value"], [20, 21, 22])
    for column in cached:
        np.testing.assert_array_equal(uncached[column], cached[column])


def test_episode_reads_decode_only_the_row_groups_holding_the_episode(tmp_path, monkeypatch):
    parquet_path = tmp_path / "file-000.parquet"
    values = list(range(20))
    pq.write_table(pa.table({"value": values, "other": [-value for value in values]}), parquet_path, row_group_size=4)
    # Episodes of 3, 9 and 8 rows straddle the 4-row groups: rows [0, 3), [3, 12) and [12, 20).
    dataset = gcs.LazyHfDataset(
        [str(parquet_path)] * 3,
        ep_from=np.array([0, 3, 12]),
        ep_to=np.array([3, 12, 20]),
        in_file_start_row=np.array([0, 3, 12]),
    )
    reader = threading.current_thread()
    read_groups = []
    read_row_groups = pq.ParquetFile.read_row_groups

    def recording_read_row_groups(self, row_groups, *args, **kwargs):
        if threading.current_thread() is reader:
            read_groups.append(list(row_groups))
        return read_row_groups(self, row_groups, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", recording_read_row_groups)
    for episode, (start, end) in enumerate([(0, 3), (3, 12), (12, 20)]):
        for read in (dataset.read_episode_columns_uncached, dataset.read_episode_columns):
            episode_columns = read(episode, ["value", "other"])
            np.testing.assert_array_equal(episode_columns["value"], values[start:end])
            np.testing.assert_array_equal(episode_columns["other"], [-value for value in values[start:end]])
    assert read_groups == [[0], [0], [0, 1, 2], [0, 1, 2], [3, 4], [3, 4]]


def test_bulk_episode_reads_decode_a_row_group_shared_by_many_episodes_once(tmp_path, monkeypatch):
    parquet_path = tmp_path / "file-000.parquet"
    values = list(range(12))
    pq.write_table(pa.table({"value": values}), parquet_path)
    # One row group holds all three episodes, as some v3 releases write their files.
    dataset = gcs.LazyHfDataset(
        [str(parquet_path)] * 3,
        ep_from=np.array([0, 4, 8]),
        ep_to=np.array([4, 8, 12]),
        in_file_start_row=np.array([0, 4, 8]),
    )
    # Only these synchronous reads belong to this test. Other loaders can still be prefetching.
    reader = threading.current_thread()
    num_decodes = 0
    read_row_groups = pq.ParquetFile.read_row_groups

    def counting_read_row_groups(self, row_groups, *args, **kwargs):
        nonlocal num_decodes
        if threading.current_thread() is reader:
            num_decodes += 1
        return read_row_groups(self, row_groups, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", counting_read_row_groups)
    for episode in range(3):
        np.testing.assert_array_equal(
            dataset.read_episode_columns_uncached(episode, ["value"])["value"], values[4 * episode : 4 * episode + 4]
        )
    assert num_decodes == 1

    # A file holding one episode is read directly: sharing its table would only hold memory.
    single_path = tmp_path / "file-001.parquet"
    pq.write_table(pa.table({"value": [7, 8]}), single_path)
    single = gcs.LazyHfDataset(
        [str(single_path)], ep_from=np.array([0]), ep_to=np.array([2]), in_file_start_row=np.array([0])
    )
    for _ in range(2):
        np.testing.assert_array_equal(single.read_episode_columns_uncached(0, ["value"])["value"], [7, 8])
    assert num_decodes == 3


def test_episode_read_rejects_rows_beyond_the_parquet(tmp_path):
    parquet_path = tmp_path / "file-000.parquet"
    pq.write_table(pa.table({"value": [0, 1, 2]}), parquet_path)
    dataset = gcs.LazyHfDataset(
        [str(parquet_path)], ep_from=np.array([0]), ep_to=np.array([4]), in_file_start_row=np.array([0])
    )
    with pytest.raises(ValueError, match="spans rows"):
        dataset.read_episode_columns_uncached(0, ["value"])


def test_read_column_at_indices_converts_only_the_requested_rows(tmp_path, monkeypatch):
    """A v3 parquet packs many episodes; only the requested rows should be converted, not the whole column."""
    parquet_path = tmp_path / "file-000.parquet"
    pq.write_table(pa.table({"value": list(range(10_000))}), parquet_path)
    dataset = gcs.LazyHfDataset(
        [str(parquet_path)], ep_from=np.array([0]), ep_to=np.array([10_000]), in_file_start_row=np.array([0])
    )
    converted_row_counts: list[int] = []
    original_rows_to_pylist = gcs._arrow_rows_to_pylist

    def counting_rows_to_pylist(array, row_indices):
        converted_row_counts.append(len(row_indices))
        return original_rows_to_pylist(array, row_indices)

    monkeypatch.setattr(gcs, "_arrow_rows_to_pylist", counting_rows_to_pylist)

    assert dataset.read_column_at_indices(np.array([7, 4242, 9999]), "value") == [7, 4242, 9999]
    assert converted_row_counts == [3]


def test_read_column_at_indices_supports_legacy_arrow_extension(monkeypatch):
    class LegacyExtensionArray(pa.ExtensionArray):
        def to_pylist(self):
            return self.storage.to_pylist()

    class LegacyExtensionType(pa.ExtensionType):
        def __init__(self):
            super().__init__(pa.int64(), "optimist.test.legacy_take")

        def __arrow_ext_serialize__(self):
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type, serialized):
            del storage_type, serialized
            return cls()

        def __arrow_ext_class__(self):
            return LegacyExtensionArray

    extension_type = LegacyExtensionType()
    extension_array = pa.ExtensionArray.from_storage(extension_type, pa.array([7, 8, 9]))
    table = pa.table({"value": pa.chunked_array([extension_array])})
    dataset = gcs.LazyHfDataset(["unused.parquet"], np.array([0]), np.array([3]))
    monkeypatch.setattr(gcs, "_file_table_cache", gcs._FileTableCache(1 << 20))
    gcs._file_table_cache.put(dataset._file_table_cache_key("unused.parquet"), table)

    assert dataset.read_column_at_indices(np.array([2, 0]), "value") == [9, 7]


def test_single_row_conversion_supports_legacy_arrow_extension(monkeypatch):
    class LegacyExtensionArray(pa.ExtensionArray):
        def to_pylist(self):
            return self.storage.to_pylist()

    class LegacyExtensionType(pa.ExtensionType):
        def __init__(self):
            super().__init__(pa.int64(), "optimist.test.legacy")

        def __arrow_ext_serialize__(self):
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type, serialized):
            del storage_type, serialized
            return cls()

        def __arrow_ext_class__(self):
            return LegacyExtensionArray

    extension_type = LegacyExtensionType()
    extension_array = pa.ExtensionArray.from_storage(extension_type, pa.array([7]))
    table = pa.table({"value": pa.chunked_array([extension_array])})
    dataset = gcs.LazyHfDataset(["unused.parquet"], np.array([0]), np.array([1]))
    monkeypatch.setattr(dataset, "_read_file_table", lambda ep_idx: table)

    assert dataset._read_single_row(0) == {"value": 7}


@pytest.mark.parametrize(("kind", "routing_prefix"), [("video", "videos/observation.images.top"), ("data", "data")])
def test_v3_file_keys_use_positional_indices_for_gapped_native_episode_indices(tmp_path, kind, routing_prefix):
    meta_dir = tmp_path / "meta" / "episodes" / "chunk-000"
    meta_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [10, 20, 40],
                f"{routing_prefix}/chunk_index": [0, 0, 1],
                f"{routing_prefix}/file_index": [3, 3, 2],
            }
        ),
        meta_dir / "file-000.parquet",
    )

    file_keys = gcs.read_v3_episode_file_keys(str(tmp_path), kind=kind, video_camera="top" if kind == "video" else None)

    assert file_keys == {0: (0, 3), 1: (0, 3), 2: (1, 2)}


@pytest.mark.manual
@pytest.mark.skipif(not _V3_ROOT, reason="Set OPTIMIST_V3_TEST_ROOT to a v3 LeRobot dataset directory")
def test_v3_decode_and_row_offset_match_direct_read():
    from torchcodec.decoders import VideoDecoder

    # LeRobot otherwise attempts a Hub lookup when the local metadata is missing.
    assert os.path.isfile(os.path.join(_V3_ROOT, "meta", "info.json")), _V3_ROOT
    meta = _training_dataset.FastLeRobotDatasetMetadata("v3_test", _V3_ROOT)
    assert meta.is_v3
    camera = meta.video_keys[0]

    # Second episode → nonzero in-file offset (the off-by-one-episode failure mode).
    ep = 1
    record = meta.episodes[ep]
    ep_global_start = int(record["dataset_from_index"])
    from_timestamp = meta.video_from_timestamp(ep, camera)
    assert from_timestamp > 0.0

    ds = _training_dataset.FastLeRobotDataset(
        repo_id="v3_test", root=_V3_ROOT, video_backend="torchcodec", select_video_keys=(camera,)
    )

    local_frame = 10
    item = ds[ep_global_start + local_frame]
    assert int(item["episode_index"]) == ep
    assert int(item["frame_index"]) == local_frame

    # Video: loader frame vs a direct torchcodec read at the file-relative index.
    decoder = VideoDecoder(str(ds.root / meta.get_video_file_path(ep, camera)), seek_mode="approximate")
    file_index = round((from_timestamp + local_frame / meta.fps) * decoder.metadata.average_fps)
    direct = decoder.get_frames_at(indices=[file_index]).data[0].to(torch.float32) / 255.0
    loader_frame = item[camera]
    if loader_frame.shape != direct.shape:
        direct = torch.nn.functional.interpolate(
            direct[None], size=loader_frame.shape[-2:], mode="bilinear", align_corners=False
        )[0]
    assert (loader_frame - direct).abs().max().item() < 1e-3

    # State: loader timestamp vs a direct parquet read at the episode's in-file row.
    table = pq.read_table(str(ds.root / meta.get_data_file_path(ep)))
    in_file_row = int(ds.hf_dataset._in_file_start_row[ep]) + local_frame
    assert int(table.column("episode_index")[in_file_row].as_py()) == ep
    assert abs(float(table.column("timestamp")[in_file_row].as_py()) - float(item["timestamp"])) < 1e-5


# =============================================================================
# iter_bounded_map
# =============================================================================


def test_iter_bounded_map_preserves_order_and_bounds_the_window():
    window = 3
    in_flight = []
    peak_in_flight = [0]
    in_flight_lock = threading.Lock()
    window_filled = threading.Event()

    def slow_square(value):
        with in_flight_lock:
            in_flight.append(value)
            peak_in_flight[0] = max(peak_in_flight[0], len(in_flight))
            if len(in_flight) == window:
                window_filled.set()
        # Hold every call until the window is full, so a fourth submission would be observed. The
        # timeout only bounds a failing run.
        window_filled.wait(timeout=5)
        with in_flight_lock:
            in_flight.remove(value)
        return value * value

    results = gcs.iter_bounded_map(slow_square, range(10), max_workers=window + 1, window=window)

    assert list(results) == [value * value for value in range(10)]
    assert peak_in_flight[0] == window


def test_iter_bounded_map_runs_calls_under_the_callers_context():
    context_value = contextvars.ContextVar("context_value", default="unset")
    context_value.set("caller")

    assert list(gcs.iter_bounded_map(lambda _: context_value.get(), [0, 1], max_workers=2)) == ["caller", "caller"]


def test_iter_bounded_map_cancels_queued_calls_when_the_consumer_stops():
    started = []
    max_workers = 1
    results = gcs.iter_bounded_map(started.append, range(100), max_workers=max_workers)
    next(results)
    results.close()

    # Only the default window of two calls per worker was ever submitted.
    assert len(started) <= 2 * max_workers
