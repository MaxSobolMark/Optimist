import base64
import logging
from types import SimpleNamespace

import google_crc32c
import pytest

from optimist_core import gcs_download


def _object(name: str, size: int) -> gcs_download.GcsObjectRef:
    return gcs_download.GcsObjectRef("bucket", name, size, generation=7)


def test_quick_materialization_logs_only_at_debug_level(monkeypatch, caplog, tmp_path):
    objects = (_object("repo/a.bin", 10), _object("repo/b.bin", 20))
    monkeypatch.setattr(
        gcs_download,
        "_download_one",
        lambda item, *_args, **_kwargs: ("downloaded", item.size_bytes),
    )

    with caplog.at_level(logging.DEBUG, logger=gcs_download.__name__):
        gcs_download.materialize_objects(objects, str(tmp_path), client=object(), max_connections=2)

    assert all(record.levelno == logging.DEBUG for record in caplog.records)
    messages = [record.getMessage() for record in caplog.records]
    assert any("GCS materialization started: 2 objects" in message for message in messages)
    assert any("GCS materialization complete: 2 objects" in message for message in messages)


def test_slow_materialization_logs_progress_and_completion(monkeypatch, caplog, tmp_path):
    objects = (_object("repo/a.bin", 10), _object("repo/b.bin", 20))
    clock = [0.0]

    def download_one(item, *_args, **_kwargs):
        clock[0] += gcs_download._MIN_PROGRESS_LOG_INTERVAL_SECONDS
        return "downloaded", item.size_bytes

    monkeypatch.setattr(gcs_download, "_download_one", download_one)
    monkeypatch.setattr(gcs_download, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    with caplog.at_level(logging.INFO, logger=gcs_download.__name__):
        gcs_download.materialize_objects(objects, str(tmp_path), client=object(), max_connections=1)

    messages = [record.getMessage() for record in caplog.records]
    assert any("GCS materialization progress: 1/2 objects" in message for message in messages)
    assert any("GCS materialization progress: 2/2 objects" in message for message in messages)
    assert any("GCS materialization complete: 2 objects" in message for message in messages)


def test_rate_limited_download_uses_bounded_ranges(monkeypatch, tmp_path):
    payload = b"abcdefghij"

    class _FakeBlob:
        name = "large.bin"
        crc32c = base64.b64encode(google_crc32c.value(payload).to_bytes(4, "big")).decode("ascii")

        def reload(self):
            pass

        def download_as_bytes(self, *, start, end, **kwargs):
            assert kwargs["if_generation_match"] == 7
            ranges.append((start, end))
            return payload[start : end + 1]

    ranges = []
    clock = [0.0]
    sleeps = []
    monkeypatch.setattr(gcs_download, "_RATE_LIMITED_CHUNK_SIZE_BYTES", 4)

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(gcs_download, "time", SimpleNamespace(perf_counter=lambda: clock[0], sleep=sleep))
    destination = tmp_path / "large.bin.partial"
    gcs_download._download_rate_limited(_FakeBlob(), str(destination), _object("large.bin", len(payload)), 2)

    assert destination.read_bytes() == payload
    assert ranges == [(0, 3), (4, 7), (8, 9)]
    assert sleeps == [2.0, 2.0, 1.0]


def test_large_object_download_respects_slice_worker_limit(tmp_path, monkeypatch):
    worker_counts = []
    blob_requests = []
    generation_preconditions = []

    def download_chunks(_blob, path, *, max_workers, download_kwargs, **_kwargs):
        worker_counts.append(max_workers)
        generation_preconditions.append(download_kwargs["if_generation_match"])
        with open(path, "wb") as file:
            file.write(b"downloaded")

    class _Bucket:
        def blob(self, object_name, *, generation):
            blob_requests.append((object_name, generation))
            return SimpleNamespace()

    client = SimpleNamespace(bucket=lambda _name: _Bucket())
    monkeypatch.setattr(gcs_download, "_SLICED_DOWNLOAD_THRESHOLD_BYTES", 10)
    monkeypatch.setattr(gcs_download.transfer_manager, "download_chunks_concurrently", download_chunks)
    monkeypatch.setattr(gcs_download, "_flush_file", lambda *_args, **_kwargs: None)

    status, size = gcs_download._download_one(
        _object("large.bin", 10),
        str(tmp_path),
        client,
        slice_workers=4,
        max_bytes_per_second=None,
        evict_from_page_cache=False,
    )

    assert status == "downloaded"
    assert size == 10
    assert worker_counts == [4]
    assert blob_requests == [("large.bin", 7)]
    assert generation_preconditions == [7]


def test_same_sized_destination_is_reused_without_gcs_request(tmp_path):
    destination = tmp_path / "object.bin"
    destination.write_bytes(b"data")

    status, transferred_bytes = gcs_download._download_one(
        _object("object.bin", 4),
        str(tmp_path),
        SimpleNamespace(bucket=lambda _name: pytest.fail("unexpected GCS request")),
        slice_workers=1,
        max_bytes_per_second=None,
        evict_from_page_cache=False,
    )

    assert status == "skipped"
    assert transferred_bytes == 0


def test_small_object_download_pins_generation(tmp_path, monkeypatch):
    blob_requests = []
    generation_preconditions = []

    class _Blob:
        def download_to_filename(self, path, *, if_generation_match, **_kwargs):
            generation_preconditions.append(if_generation_match)
            with open(path, "wb") as file:
                file.write(b"data")

    class _Bucket:
        def blob(self, object_name, *, generation):
            blob_requests.append((object_name, generation))
            return _Blob()

    monkeypatch.setattr(gcs_download, "_flush_file", lambda *_args, **_kwargs: None)
    client = SimpleNamespace(bucket=lambda _name: _Bucket())

    status, size = gcs_download._download_one(
        _object("small.bin", 4),
        str(tmp_path),
        client,
        slice_workers=1,
        max_bytes_per_second=None,
        evict_from_page_cache=False,
    )

    assert (status, size) == ("downloaded", 4)
    assert blob_requests == [("small.bin", 7)]
    assert generation_preconditions == [7]


def test_bandwidth_limit_requires_one_connection(tmp_path):
    with pytest.raises(ValueError, match="requires max_connections=1"):
        gcs_download.materialize_objects(
            (_object("object.bin", 1),),
            str(tmp_path),
            client=object(),
            max_connections=2,
            max_bytes_per_second=1,
        )


def test_destination_rejects_parent_traversal(tmp_path):
    with pytest.raises(ValueError, match="relative path"):
        gcs_download._destination_path(str(tmp_path), "../escape")


def test_destination_rejects_the_destination_root_itself(tmp_path):
    with pytest.raises(ValueError, match="relative path"):
        gcs_download._destination_path(str(tmp_path), ".")


def test_materialization_rejects_duplicate_destination_aliases(tmp_path):
    with pytest.raises(ValueError, match="map to the same destination"):
        gcs_download.materialize_objects(
            (_object("a/b", 1), _object("a//b", 1)),
            str(tmp_path),
            client=object(),
        )


def test_materialization_rejects_object_and_temporary_path_collision(tmp_path):
    with pytest.raises(ValueError, match="collides with the temporary path"):
        gcs_download.materialize_objects(
            (_object("object.bin", 1), _object("object.bin.partial", 1)),
            str(tmp_path),
            client=object(),
        )


class _TrackedClient:
    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


def test_materialization_closes_an_internally_created_client(monkeypatch, tmp_path):
    client = _TrackedClient()
    monkeypatch.setattr(gcs_download, "pooled_storage_client", lambda _max_connections: client)
    monkeypatch.setattr(gcs_download, "_materialize_objects_with_client", lambda *_args, **_kwargs: None)

    gcs_download.materialize_objects((_object("object.bin", 1),), str(tmp_path))

    assert client.close_calls == 1


def test_materialization_closes_an_internally_created_client_after_failure(monkeypatch, tmp_path):
    client = _TrackedClient()
    monkeypatch.setattr(gcs_download, "pooled_storage_client", lambda _max_connections: client)

    def fail(*_args, **_kwargs):
        raise RuntimeError("download failed")

    monkeypatch.setattr(gcs_download, "_materialize_objects_with_client", fail)

    with pytest.raises(RuntimeError, match="download failed"):
        gcs_download.materialize_objects((_object("object.bin", 1),), str(tmp_path))

    assert client.close_calls == 1


def test_materialization_does_not_close_a_borrowed_client(monkeypatch, tmp_path):
    client = _TrackedClient()
    monkeypatch.setattr(gcs_download, "_materialize_objects_with_client", lambda *_args, **_kwargs: None)

    gcs_download.materialize_objects((_object("object.bin", 1),), str(tmp_path), client=client)

    assert client.close_calls == 0


class _RangeRecordingClient:
    """Serves ranged downloads of one payload and records each requested inclusive range."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.ranges: list[tuple[int, int]] = []

    def bucket(self, _bucket):
        return self

    def blob(self, _name, *, generation):
        assert generation == 7
        return self

    def download_as_bytes(self, *, start, end, **kwargs):
        assert kwargs["if_generation_match"] == 7
        self.ranges.append((start, end))
        return self.payload[start : end + 1]


def test_range_reader_fetches_only_the_blocks_it_reads_and_reads_ahead_when_sequential(monkeypatch):
    monkeypatch.setattr(gcs_download, "_RANGE_READER_BLOCK_BYTES", 4)
    monkeypatch.setattr(gcs_download, "_RANGE_READER_MAXIMUM_REQUEST_BLOCKS", 4)
    payload = bytes(range(70))
    client = _RangeRecordingClient(payload)
    reader = gcs_download.GcsRangeReader(_object("video.mp4", len(payload)), client=client)

    reader.seek(41)
    assert reader.read(2) == payload[41:43]
    # Each read that continues where the last request ended doubles the request, up to the maximum.
    assert reader.read(5) == payload[43:48]
    assert reader.read(8) == payload[48:56]
    assert reader.read(40) == payload[56:70]
    assert reader.read(1) == b""
    reader.seek(-70, 2)
    assert reader.read(3) == payload[:3]
    assert reader.tell() == 3

    assert client.ranges == [(40, 43), (44, 51), (52, 67), (68, 69), (0, 3)]
    assert reader.num_requests == 5
    assert reader.fetched_bytes == 34
    assert reader.fetched_ranges()[0] == (0, payload[:4])
    assert b"".join(data for _, data in reader.fetched_ranges()[1:]) == payload[40:]


def test_range_reader_fetch_requests_only_missing_blocks_in_bounded_runs(monkeypatch):
    monkeypatch.setattr(gcs_download, "_RANGE_READER_BLOCK_BYTES", 4)
    monkeypatch.setattr(gcs_download, "_RANGE_READER_MAXIMUM_REQUEST_BLOCKS", 3)
    payload = bytes(range(64))
    client = _RangeRecordingClient(payload)
    reader = gcs_download.GcsRangeReader(_object("video.mp4", len(payload)), client=client)
    reader.seek(16)
    reader.read(4)

    reader.fetch(6, 41)

    assert client.ranges == [(16, 19), (4, 15), (20, 31), (32, 43)]
    with pytest.raises(ValueError, match="Invalid byte span"):
        reader.fetch(10, 65)


def test_range_reader_discards_its_fetched_blocks_and_fetches_them_again(monkeypatch):
    monkeypatch.setattr(gcs_download, "_RANGE_READER_BLOCK_BYTES", 4)
    payload = bytes(range(32))
    client = _RangeRecordingClient(payload)
    reader = gcs_download.GcsRangeReader(_object("video.mp4", len(payload)), client=client)
    reader.seek(8)
    assert reader.read(4) == payload[8:12]
    ranges = reader.fetched_ranges()

    reader.discard_fetched_blocks()

    assert ranges == ((8, payload[8:12]),)
    assert reader.fetched_bytes == 0
    assert reader.fetched_ranges() == ()
    reader.seek(8)
    assert reader.read(4) == payload[8:12]
    assert client.ranges == [(8, 11), (8, 11)]
