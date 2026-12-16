import concurrent.futures
import dataclasses
import io
import json
import os
import threading

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torchcodec.decoders import VideoDecoder
from torchcodec.encoders import VideoEncoder

from optimist_core import gcs_download
from optimist_data.rolling_fragments import cache as rolling_fragment_cache
from optimist_data.rolling_fragments import materializer as rolling_fragment_materializer
from optimist_data.rolling_fragments import plan as rolling_fragment_plan
from optimist_data.rolling_fragments import store as rolling_fragment_store


class _FakeBlob:
    def __init__(self, payload, download_calls, name):
        self._payload = payload
        self._download_calls = download_calls
        self._name = name
        self.crc32c = None

    def download_to_filename(self, path, **_kwargs):
        self._download_calls.append(self._name)
        with open(path, "wb") as file:
            file.write(self._payload)

    def download_as_bytes(self, *, start, end, **_kwargs):
        return self._payload[start : end + 1]


class _FakeClient:
    def __init__(self, payload_by_name):
        self._payload_by_name = payload_by_name
        self.download_calls = []

    def bucket(self, _bucket):
        return self

    def blob(self, name, **_kwargs):
        return _FakeBlob(self._payload_by_name[name], self.download_calls, name)


def _object(name, payload):
    return gcs_download.GcsObjectRef(
        bucket="bucket",
        object_name=name,
        size_bytes=len(payload),
        generation=1,
    )


def _observation_source(video_object, parquet_object, **kwargs):
    return rolling_fragment_plan.ObservationFrameSource(
        view_key="observation_video",
        video_object=video_object,
        parquet_object=parquet_object,
        episode_field_index=0,
        from_timestamp=0.0,
        episode_length=None,
        **kwargs,
    )


def _catalog():
    parquet_buffer = io.BytesIO()
    pq.write_table(
        pa.table({"episode_index": [0], "frame_index": [0], "timestamp": [0.0]}),
        parquet_buffer,
    )
    parquet_payload = parquet_buffer.getvalue()
    parquet_object = _object("repo/data/episode.parquet", parquet_payload)
    video_payload = b"video"
    video_object = _object("repo/videos/episode.mp4", video_payload)
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="org/repo",
        source_fingerprint="0" * 64,
        parquet_columns=("episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0,)}},
        {(0,): (0,)},
        payload_objects_by_source_episode={(0,): {0: (parquet_object, video_object)}},
        observation_by_source_episode={(0,): {0: _observation_source(video_object, parquet_object)}},
    )
    return (
        catalog,
        catalog.fragments[0],
        parquet_object,
        video_object,
        {
            parquet_object.object_name: parquet_payload,
            video_object.object_name: video_payload,
        },
    )


def _cached_payload_files(cache_root, payload):
    """Return the ready payload files under a shared object cache root whose bytes equal `payload`."""
    ready = cache_root / "ready"
    if not ready.is_dir():
        return []
    return [
        entry / "payload"
        for entry in ready.iterdir()
        if (entry / "payload").is_file() and (entry / "payload").read_bytes() == payload
    ]


def _issued_transition(fragment, *, lease_id="lease-0"):
    return rolling_fragment_cache.IssuedTransition(
        lease_id=lease_id,
        fragment_id=fragment.fragment_id,
        source_id=fragment.source_id,
        repo_id=fragment.repo_id,
        episode_position=fragment.episode_position,
        start_frame=fragment.start_frames[0],
    )


def test_shared_object_cache_deduplicates_and_removes_named_entry(tmp_path):
    payload = b"parquet"
    object_ref = _object("repo/data/episode.parquet", payload)
    cache = rolling_fragment_store._SharedObjectCache(
        tmp_path / "cache",
        client=_FakeClient({object_ref.object_name: payload}),
    )

    first = cache.materialize(object_ref)
    second = cache.materialize(object_ref)

    assert first == second
    assert first.read_bytes() == payload
    assert cache.remove((first.parent.name,)) == (first.parent.name,)
    assert not first.exists()


def test_shared_object_cache_reports_entry_recency_and_allocated_bytes(tmp_path):
    first_ref = _object("repo/videos/first.mp4", b"first")
    second_ref = _object("repo/videos/second.mp4", b"second")
    cache = rolling_fragment_store._SharedObjectCache(
        tmp_path / "cache",
        client=_FakeClient(
            {
                first_ref.object_name: b"first",
                second_ref.object_name: b"second",
            }
        ),
    )
    first = cache.materialize(first_ref)
    second = cache.materialize(second_ref)
    os.utime(first.parent, ns=(1, 1))
    os.utime(second.parent, ns=(2, 2))
    entries = {key: (modified_ns, allocated_bytes) for key, modified_ns, allocated_bytes in cache.entries()}

    assert entries[first.parent.name][0] == 1
    assert entries[second.parent.name][0] == 2
    assert entries[first.parent.name][1] > 0
    assert entries[second.parent.name][1] > 0


def test_shared_object_cache_key_includes_projection_and_source_generation(tmp_path):
    buffer = io.BytesIO()
    pq.write_table(
        pa.table({"a": [1, 2], "b": [3, 4], "c": [5, 6]}),
        buffer,
        row_group_size=1,
    )
    payload = buffer.getvalue()
    object_ref = _object("repo/data/episodes.parquet", payload)
    cache = rolling_fragment_store._SharedObjectCache(
        tmp_path / "cache",
        client=_FakeClient({object_ref.object_name: payload}),
    )

    projected_ab = cache.materialize(object_ref, parquet_columns=("a", "b"))
    same_projection = cache.materialize(object_ref, parquet_columns=("a", "b"))
    projected_ac = cache.materialize(object_ref, parquet_columns=("a", "c"))
    next_generation = cache.materialize(
        dataclasses.replace(object_ref, generation=2),
        parquet_columns=("a", "b"),
    )

    assert projected_ab == same_projection
    assert projected_ab != projected_ac
    assert projected_ab != next_generation
    assert pq.read_table(projected_ab).to_pydict() == {"a": [1, 2], "b": [3, 4]}
    assert pq.ParquetFile(projected_ab).num_row_groups == 2
    assert not list((tmp_path / "cache" / "incoming").iterdir())
    for entry in (tmp_path / "cache" / "ready").iterdir():
        assert {path.name for path in entry.iterdir()} == {"manifest.json", "payload"}


def test_shared_object_cache_replaces_invalid_ready_entry(tmp_path):
    buffer = io.BytesIO()
    pq.write_table(pa.table({"timestamp": [0.0]}), buffer)
    payload = buffer.getvalue()
    object_ref = _object("repo/data/episodes.parquet", payload)
    cache_root = tmp_path / "cache"
    cache = rolling_fragment_store._SharedObjectCache(
        cache_root,
        client=_FakeClient({object_ref.object_name: payload}),
    )
    projected = cache.materialize(object_ref, parquet_columns=("timestamp",))
    (projected.parent / "manifest.json").write_text("corrupt")

    repaired = cache.materialize(object_ref, parquet_columns=("timestamp",))

    assert repaired == projected
    assert pq.read_table(repaired).to_pydict() == {"timestamp": [0.0]}


def test_shared_object_cache_cleans_failed_projection_staging(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    pq.write_table(pa.table({"timestamp": [0.0]}), buffer)
    payload = buffer.getvalue()
    object_ref = _object("repo/data/episodes.parquet", payload)
    cache = rolling_fragment_store._SharedObjectCache(
        tmp_path / "cache",
        client=_FakeClient({object_ref.object_name: payload}),
    )

    monkeypatch.setattr(rolling_fragment_materializer, "parquet_projection_size_limit", lambda _source_size: 1)
    with pytest.raises(OSError, match="staging limit"):
        cache.materialize(object_ref, parquet_columns=("timestamp",))

    assert not list((tmp_path / "cache" / "incoming").iterdir())
    assert not list((tmp_path / "cache" / "ready").iterdir())


def test_fragment_store_reuses_source_video_across_leases(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parquet_buffer = io.BytesIO()
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "frame_index": [0],
                "timestamp": [0.0],
            }
        ),
        parquet_buffer,
    )
    parquet_payload = parquet_buffer.getvalue()
    parquet_object = _object("repo/data/episode.parquet", parquet_payload)
    video_payload = b"video"
    video_object = _object("repo/videos/episode.mp4", video_payload)
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="org/repo",
        source_fingerprint="0" * 64,
        parquet_columns=("episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0,)}},
        {(0,): (0,)},
        payload_objects_by_source_episode={(0,): {0: (parquet_object, video_object)}},
        observation_by_source_episode={(0,): {0: _observation_source(video_object, parquet_object)}},
    )
    fragment = catalog.fragments[0]
    layout = rolling_fragment_cache.FragmentCacheLayout("layout")
    store = rolling_fragment_store.FragmentStore(
        layout,
        catalog,
        raw_video_cache_bytes=None,
        client=_FakeClient(
            {
                parquet_object.object_name: parquet_payload,
                video_object.object_name: video_payload,
            }
        ),
    )

    store.initialize()
    store.materialize(fragment.fragment_id)

    ready = layout.ready_path(fragment.fragment_id)
    video_link = ready / "payloads" / video_object.bucket / video_object.object_name
    assert video_link.is_symlink()
    assert not video_link.exists()
    issued = rolling_fragment_cache.IssuedTransition(
        lease_id="lease-0",
        fragment_id=fragment.fragment_id,
        source_id=fragment.source_id,
        repo_id=fragment.repo_id,
        episode_position=fragment.episode_position,
        start_frame=fragment.start_frames[0],
    )

    def fail_full_collection(*, lru_bytes=None, minimum_free_bytes=0):
        raise AssertionError("raw-video preparation and release must not scan the full payload cache")

    monkeypatch.setattr(store, "_collect_unreferenced_payloads", fail_full_collection)
    store.prepare_transition(issued)
    assert video_link.read_bytes() == video_payload
    cache_metrics = store.raw_video_cache_metrics()
    assert cache_metrics.requests == 1
    assert cache_metrics.ram_cache_misses == 1
    assert cache_metrics.backing_cache_hits == 0
    assert cache_metrics.downloads == 1
    assert cache_metrics.downloaded_bytes == len(video_payload)
    assert cache_metrics.prepare_seconds >= 0
    with pytest.raises(ValueError, match="already prepared"):
        store.prepare_transition(issued)
    assert len(list((layout.root / "payload_cache" / "ready").iterdir())) == 2
    second_issued = dataclasses.replace(issued, lease_id="lease-1")
    store.prepare_transition(second_issued)
    (video_cache_payload,) = _cached_payload_files(layout.root / "payload_cache", video_payload)
    video_cache_entry = video_cache_payload.parent
    os.utime(video_cache_entry, ns=(1, 1))
    store.release_leases((issued.lease_id, second_issued.lease_id))
    assert video_cache_entry.stat().st_mtime_ns > 1
    assert video_link.exists()
    assert len(list((layout.root / "payload_cache" / "ready").iterdir())) == 2
    stats = os.statvfs(layout.root)
    # More than the filesystem holds, so no change in its free space (other jobs share it) can satisfy the request.
    evicted = store.reserve_fragment_staging(stats.f_blocks * stats.f_frsize + 1)
    assert rolling_fragment_store._payload_key(video_object) in evicted
    assert video_link.is_symlink()
    assert not video_link.exists()
    assert len(list((layout.root / "payload_cache" / "ready").iterdir())) == 1
    assert store.is_staged(fragment.fragment_id)
    assert store.estimated_staging_bytes(fragment.fragment_id) == (
        parquet_object.size_bytes
        + rolling_fragment_materializer.parquet_projection_size_limit(parquet_object.size_bytes)
    )


def test_fragment_store_stages_and_pins_every_camera_video(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    composite_catalog, _fragment, parquet_object, _video_object, payloads = _catalog()
    camera_payloads = {camera: camera.encode() for camera in ("top", "left", "right")}
    cameras = tuple(
        _object(f"repo/videos/observation.images.{camera}/episode.mp4", payload)
        for camera, payload in camera_payloads.items()
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        composite_catalog.sources,
        {(0,): {0: (0,)}},
        {(0,): (0,)},
        payload_objects_by_source_episode={(0,): {0: (parquet_object, *cameras)}},
        observation_by_source_episode={
            (0,): {
                0: _observation_source(
                    cameras[0],
                    parquet_object,
                    additional_camera_video_objects=cameras[1:],
                    additional_camera_from_timestamps=(0.0, 0.0),
                )
            }
        },
    )
    fragment = catalog.fragments[0]
    layout = rolling_fragment_cache.FragmentCacheLayout("layout")
    store = rolling_fragment_store.FragmentStore(
        layout,
        catalog,
        raw_video_cache_bytes=None,
        client=_FakeClient(
            {
                parquet_object.object_name: payloads[parquet_object.object_name],
                **{
                    camera.object_name: payload
                    for camera, payload in zip(cameras, camera_payloads.values(), strict=True)
                },
            }
        ),
    )
    store.initialize()
    store.materialize(fragment.fragment_id)
    ready = layout.ready_path(fragment.fragment_id)
    camera_links = [ready / "payloads" / camera.bucket / camera.object_name for camera in cameras]
    assert all(link.is_symlink() and not link.exists() for link in camera_links)

    first_lease = _issued_transition(fragment, lease_id="lease-0")
    second_lease = _issued_transition(fragment, lease_id="lease-1")
    store.prepare_transition(first_lease)
    store.prepare_transition(second_lease)

    assert [link.read_bytes() for link in camera_links] == list(camera_payloads.values())
    assert store.raw_video_cache_metrics().downloads == 3
    stats = os.statvfs(layout.root)
    unsatisfiable_bytes = stats.f_blocks * stats.f_frsize + 1
    store.release_leases((first_lease.lease_id,))
    assert store.reserve_fragment_staging(unsatisfiable_bytes) == ()
    store.release_leases((second_lease.lease_id,))
    evicted = store.reserve_fragment_staging(unsatisfiable_bytes)
    assert set(evicted) == {rolling_fragment_store._payload_key(camera) for camera in cameras}


def _packed_video_catalog(tmp_path):
    """A raw-online catalog of two 60-frame episodes that share one 600-frame camera video and one Parquet."""
    video_path = tmp_path / "packed.mp4"
    VideoEncoder(torch.randint(0, 256, (600, 3, 48, 64), dtype=torch.uint8), frame_rate=10.0).to_file(
        video_path, codec="libx264", pixel_format="yuv420p", extra_options={"g": "12"}
    )
    video_payload = video_path.read_bytes()
    composite_catalog, _fragment, _parquet_object, _video_object, _payloads = _catalog()
    parquet_buffer = io.BytesIO()
    pq.write_table(
        pa.table(
            {
                "episode_index": [0] * 3 + [1] * 2,
                "frame_index": [0, 1, 2, 0, 1],
                "timestamp": [0.0, 0.1, 0.2, 0.0, 0.1],
            }
        ),
        parquet_buffer,
    )
    parquet_object = _object("repo/data/file-000.parquet", parquet_buffer.getvalue())
    payloads = {parquet_object.object_name: parquet_buffer.getvalue()}
    video_object = _object("repo/videos/file-000.mp4", video_payload)
    catalog = rolling_fragment_plan.build_fragment_catalog(
        composite_catalog.sources,
        {(0,): {0: (200,), 1: (400,)}},
        {(0,): (200, 400)},
        payload_objects_by_source_episode={(0,): dict.fromkeys((0, 1), (parquet_object, video_object))},
        observation_by_source_episode={
            (0,): {
                episode: dataclasses.replace(
                    _observation_source(video_object, parquet_object),
                    episode_field_index=episode,
                    from_timestamp=from_timestamp,
                    episode_length=60,
                )
                for episode, from_timestamp in enumerate((20.0, 40.0))
            }
        },
    )
    payloads = {
        parquet_object.object_name: payloads[parquet_object.object_name],
        video_object.object_name: video_payload,
    }
    return catalog, video_object, video_path, payloads


def test_fragment_store_stages_only_the_episode_of_a_packed_video(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gcs_download, "_RANGE_READER_BLOCK_BYTES", 4096)
    catalog, video_object, video_path, payloads = _packed_video_catalog(tmp_path)
    layout = rolling_fragment_cache.FragmentCacheLayout("layout")
    client = _FakeClient(payloads)
    store = rolling_fragment_store.FragmentStore(layout, catalog, client=client, raw_video_cache_bytes=None)
    store.initialize()
    whole = VideoDecoder(str(video_path), seek_mode="approximate")

    staged_paths = []
    for fragment, first_frame in zip(catalog.fragments, (200, 400), strict=True):
        store.materialize(fragment.fragment_id)
        store.prepare_transition(_issued_transition(fragment, lease_id=f"lease-{first_frame}"))
        link = layout.ready_path(fragment.fragment_id) / "payloads" / video_object.bucket / video_object.object_name
        staged_paths.append(link.resolve())
        assert link.stat().st_size == video_object.size_bytes
        episode_frames = list(range(first_frame, first_frame + 60))
        staged = VideoDecoder(str(link), seek_mode="approximate")
        assert torch.equal(
            staged.get_frames_at(indices=episode_frames).data, whole.get_frames_at(indices=episode_frames).data
        )

    assert staged_paths[0] != staged_paths[1]
    assert client.download_calls.count(video_object.object_name) == 0
    # Each fragment's table keeps its own episode's rows and repeats the first row elsewhere.
    staged_tables = [
        pq.read_table(
            layout.ready_path(fragment.fragment_id) / "payloads" / "bucket" / "repo/data/file-000.parquet"
        ).to_pydict()
        for fragment in catalog.fragments
    ]
    assert staged_tables[0]["frame_index"] == [0, 1, 2, 0, 0]
    assert staged_tables[1] == {
        "episode_index": [0, 0, 0, 1, 1],
        "frame_index": [0, 0, 0, 0, 1],
        "timestamp": [0.0, 0.0, 0.0, 0.0, 0.1],
    }
    metrics = store.raw_video_cache_metrics()
    assert metrics.downloads == 2
    assert metrics.downloaded_bytes < video_object.size_bytes
    assert sum(path.stat().st_blocks * 512 for path in staged_paths) < video_object.size_bytes
    store.prepare_transition(_issued_transition(catalog.fragments[0], lease_id="lease-again"))
    assert store.raw_video_cache_metrics().downloads == 2
    assert not store._pending_video_bytes


def test_fragment_store_promotes_an_episode_video_from_the_backing_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gcs_download, "_RANGE_READER_BLOCK_BYTES", 4096)
    catalog, video_object, video_path, payloads = _packed_video_catalog(tmp_path)
    fragment = catalog.fragments[1]
    layout = rolling_fragment_cache.FragmentCacheLayout("layout")
    backing_root = tmp_path / "boot-cache"

    def start_store():
        store = rolling_fragment_store.FragmentStore(
            layout,
            catalog,
            client=_FakeClient(payloads),
            raw_video_cache_bytes=0,
            raw_video_backing_cache_root=backing_root,
            raw_video_backing_cache_bytes=None,
        )
        store.initialize()
        store.materialize(fragment.fragment_id)
        return store

    store = start_store()
    issued = _issued_transition(fragment)
    store.prepare_transition(issued)
    # A zero RAM budget drops the staged video at release, leaving only the backing copy.
    store.release_leases((issued.lease_id,))
    assert store.raw_video_cache_metrics().downloads == 1
    (backing_entry,) = (backing_root / "ready").iterdir()
    assert (backing_entry / "payload").stat().st_blocks * 512 < video_object.size_bytes // 2

    restarted_store = start_store()
    restarted_store.prepare_transition(issued)

    metrics = restarted_store.raw_video_cache_metrics()
    assert (metrics.backing_cache_hits, metrics.downloads) == (1, 0)
    link = layout.ready_path(fragment.fragment_id) / "payloads" / video_object.bucket / video_object.object_name
    assert link.resolve().stat().st_blocks * 512 < video_object.size_bytes // 2
    episode_frames = list(range(400, 460))
    assert torch.equal(
        VideoDecoder(str(link), seek_mode="approximate").get_frames_at(indices=episode_frames).data,
        VideoDecoder(str(video_path), seek_mode="approximate").get_frames_at(indices=episode_frames).data,
    )


def test_copy_file_keeping_holes_copies_data_and_allocates_no_holes(tmp_path):
    source = tmp_path / "source"
    with source.open("wb") as file:
        os.pwrite(file.fileno(), b"head", 0)
        os.pwrite(file.fileno(), b"middle", 5 * 1024 * 1024)
        file.truncate(16 * 1024 * 1024)
    destination = tmp_path / "destination"

    rolling_fragment_store._copy_file_keeping_holes(source, destination)

    assert destination.read_bytes() == source.read_bytes()
    assert destination.stat().st_blocks * 512 < 1024 * 1024


def test_fragment_store_promotes_restart_hit_from_backing_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parquet_buffer = io.BytesIO()
    pq.write_table(
        pa.table({"episode_index": [0], "frame_index": [0], "timestamp": [0.0]}),
        parquet_buffer,
    )
    parquet_payload = parquet_buffer.getvalue()
    parquet_object = _object("repo/data/episode.parquet", parquet_payload)
    video_payload = b"video"
    video_object = _object("repo/videos/episode.mp4", video_payload)
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="org/repo",
        source_fingerprint="0" * 64,
        parquet_columns=("episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0,)}},
        {(0,): (0,)},
        payload_objects_by_source_episode={(0,): {0: (parquet_object, video_object)}},
        observation_by_source_episode={(0,): {0: _observation_source(video_object, parquet_object)}},
    )
    fragment = catalog.fragments[0]
    layout = rolling_fragment_cache.FragmentCacheLayout("layout")
    backing_root = tmp_path / "boot-cache"
    client = _FakeClient(
        {
            parquet_object.object_name: parquet_payload,
            video_object.object_name: video_payload,
        }
    )
    store = rolling_fragment_store.FragmentStore(
        layout,
        catalog,
        client=client,
        raw_video_cache_bytes=0,
        raw_video_backing_cache_root=backing_root,
        raw_video_backing_cache_bytes=None,
    )
    store.initialize()
    store.materialize(fragment.fragment_id)
    issued = rolling_fragment_cache.IssuedTransition(
        lease_id="lease-0",
        fragment_id=fragment.fragment_id,
        source_id=fragment.source_id,
        repo_id=fragment.repo_id,
        episode_position=fragment.episode_position,
        start_frame=fragment.start_frames[0],
    )
    concurrent_issued = dataclasses.replace(issued, lease_id="lease-0-concurrent")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        tuple(executor.map(store.prepare_transition, (issued, concurrent_issued)))
    (backing_cache_payload,) = _cached_payload_files(backing_root, video_payload)
    os.utime(backing_cache_payload.parent, ns=(1, 1))
    store.release_leases((issued.lease_id, concurrent_issued.lease_id))
    assert backing_cache_payload.parent.stat().st_mtime_ns > 1

    assert client.download_calls.count(video_object.object_name) == 1
    assert _cached_payload_files(layout.root / "payload_cache", video_payload) == []
    first_metrics = store.raw_video_cache_metrics()
    assert first_metrics.requests == 2
    assert first_metrics.ram_cache_misses == 1
    assert first_metrics.backing_cache_hits == 0
    assert first_metrics.downloads == 1

    restarted_store = rolling_fragment_store.FragmentStore(
        layout,
        catalog,
        client=client,
        raw_video_cache_bytes=0,
        raw_video_backing_cache_root=backing_root,
        raw_video_backing_cache_bytes=None,
    )
    restarted_store.initialize()
    restarted_issued = dataclasses.replace(issued, lease_id="lease-1")
    restarted_store.prepare_transition(restarted_issued)

    assert client.download_calls.count(video_object.object_name) == 1
    assert len(_cached_payload_files(layout.root / "payload_cache", video_payload)) == 1
    restarted_metrics = restarted_store.raw_video_cache_metrics()
    assert restarted_metrics.ram_cache_misses == 1
    assert restarted_metrics.backing_cache_hits == 1
    assert restarted_metrics.downloads == 0
    # The constructor rejects a zero backing budget, so shrink it on the live store to force eviction at release.
    restarted_store._raw_video_backing_cache_bytes = 0
    restarted_store.release_leases((restarted_issued.lease_id,))
    assert _cached_payload_files(backing_root, video_payload) == []


def test_fragment_store_prestage_fetches_payloads_once_and_protects_them_until_materialize(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog, fragment, parquet_object, _video_object, payloads = _catalog()
    client = _FakeClient(payloads)
    store = rolling_fragment_store.FragmentStore(
        rolling_fragment_cache.FragmentCacheLayout("layout"), catalog, client=client
    )
    store.initialize()

    store.prestage(fragment.fragment_id)
    store.prestage(fragment.fragment_id)

    assert client.download_calls == [parquet_object.object_name]
    assert store.collect_unreferenced_payloads() == ()
    store.materialize(fragment.fragment_id)
    assert client.download_calls == [parquet_object.object_name]
    assert not store._prestaged_payload_keys
    assert not store._materializing_payload_keys


def test_fragment_store_releases_payload_protection_when_prestage_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog, fragment, _parquet_object, _video_object, _payloads = _catalog()
    store = rolling_fragment_store.FragmentStore(
        rolling_fragment_cache.FragmentCacheLayout("layout"), catalog, client=_FakeClient({})
    )
    store.initialize()

    with pytest.raises(KeyError):
        store.prestage(fragment.fragment_id)

    assert not store._prestaged_payload_keys
    assert not store._materializing_payload_keys


def test_fragment_store_keeps_shared_payload_protected_until_all_materializations_finish(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog, fragment, parquet_object, _video_object, payloads = _catalog()
    store = rolling_fragment_store.FragmentStore(
        rolling_fragment_cache.FragmentCacheLayout("layout"),
        catalog,
        client=_FakeClient(payloads),
    )
    store.initialize()
    parquet_columns = store._parquet_projection_columns(fragment, parquet_object)
    cached_path = store._payload_cache.materialize(parquet_object, parquet_columns=parquet_columns)
    payload_key = rolling_fragment_store._payload_key(parquet_object, parquet_columns)
    store._cached_payload_keys.add(payload_key)

    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    release_second = threading.Event()
    call_lock = threading.Lock()
    calls = 0

    def controlled_materialize(_fragment_id):
        nonlocal calls
        with call_lock:
            call = calls
            calls += 1
        if call == 0:
            first_started.set()
            assert release_first.wait(timeout=5)
            raise RuntimeError("first materialization failed")
        second_started.set()
        assert release_second.wait(timeout=5)
        return rolling_fragment_store._FragmentMaterializationSample(cache_hit=True)

    monkeypatch.setattr(store, "_materialize", controlled_materialize)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(store.materialize, fragment.fragment_id)
        assert first_started.wait(timeout=5)
        second = executor.submit(store.materialize, fragment.fragment_id)
        assert second_started.wait(timeout=5)
        release_first.set()
        with pytest.raises(RuntimeError, match="first materialization failed"):
            first.result(timeout=5)
        assert cached_path.exists()
        release_second.set()
        second.result(timeout=5)

    assert not cached_path.exists()


def test_fragment_store_rebuild_ignores_invalid_manifest_payload_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog, fragment, _parquet_object, _video_object, payloads = _catalog()
    layout = rolling_fragment_cache.FragmentCacheLayout("layout")
    store = rolling_fragment_store.FragmentStore(layout, catalog, client=_FakeClient(payloads))
    store.initialize()
    store.materialize(fragment.fragment_id)
    manifest_path = layout.ready_path(fragment.fragment_id) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["payload_object_keys"] = "not-a-key-list"
    manifest_path.write_text(json.dumps(manifest))

    restarted_store = rolling_fragment_store.FragmentStore(layout, catalog, client=_FakeClient(payloads))
    restarted_store.initialize()

    restarted_store.materialize(fragment.fragment_id)
    assert restarted_store.is_staged(fragment.fragment_id)


def test_prepare_transition_cleans_lease_and_reservations_after_reservation_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog, fragment, _parquet_object, _video_object, payloads = _catalog()
    store = rolling_fragment_store.FragmentStore(
        rolling_fragment_cache.FragmentCacheLayout("layout"),
        catalog,
        client=_FakeClient(payloads),
        raw_video_cache_bytes=None,
        raw_video_backing_cache_root=tmp_path / "backing-cache",
        raw_video_backing_cache_bytes=None,
    )
    store.initialize()
    assert store._raw_video_backing_cache is not None

    def fail_backing_probe(*_args, **_kwargs):
        raise RuntimeError("backing probe failed")

    issued = _issued_transition(fragment)
    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(store._raw_video_backing_cache, "contains", fail_backing_probe)
        with pytest.raises(RuntimeError, match="backing probe failed"):
            store.prepare_transition(issued)

    assert not store._pending_video_bytes
    assert not store._pending_backing_video_bytes
    # A leaked lease would make this retry fail with "already prepared".
    store.prepare_transition(issued)
    store.release_leases((issued.lease_id,))


def test_prepare_transition_times_out_and_cleans_lease_when_capacity_cannot_advance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog, fragment, _parquet_object, _video_object, payloads = _catalog()
    layout = rolling_fragment_cache.FragmentCacheLayout("layout")
    store = rolling_fragment_store.FragmentStore(layout, catalog, client=_FakeClient(payloads))
    store.initialize()
    issued = _issued_transition(fragment)
    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(layout, "free_bytes", lambda: 0)
        scoped_patch.setattr(rolling_fragment_store, "_RAW_VIDEO_CAPACITY_WAIT_TIMEOUT_SECONDS", 0.0)
        with pytest.raises(TimeoutError, match="waiting for"):
            store.prepare_transition(issued)

    assert not store._pending_video_bytes
    # A leaked lease would make this retry fail with "already prepared".
    store.prepare_transition(issued)
    store.release_leases((issued.lease_id,))


def test_prepare_transition_rejects_physically_impossible_capacity_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog, fragment, _parquet_object, video_object, payloads = _catalog()
    store = rolling_fragment_store.FragmentStore(
        rolling_fragment_cache.FragmentCacheLayout("layout"),
        catalog,
        client=_FakeClient(payloads),
    )
    store.initialize()
    issued = _issued_transition(fragment)
    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(store._payload_cache, "total_bytes", lambda: video_object.size_bytes - 1)
        with pytest.raises(OSError, match="filesystem holds only"):
            store.prepare_transition(issued)

    assert not store._pending_video_bytes
    # A leaked lease would make this retry fail with "already prepared".
    store.prepare_transition(issued)
    store.release_leases((issued.lease_id,))


def test_prepare_transition_accounts_for_two_copies_on_shared_filesystem(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog, fragment, _parquet_object, video_object, payloads = _catalog()
    layout = rolling_fragment_cache.FragmentCacheLayout("layout")
    store = rolling_fragment_store.FragmentStore(
        layout,
        catalog,
        client=_FakeClient(payloads),
        raw_video_cache_bytes=None,
        raw_video_backing_cache_root=tmp_path / "backing-cache",
        raw_video_backing_cache_bytes=None,
    )
    store.initialize()
    assert store._video_caches_share_filesystem
    assert store._raw_video_backing_cache is not None
    monkeypatch.setattr(layout, "free_bytes", lambda: video_object.size_bytes)
    monkeypatch.setattr(store._raw_video_backing_cache, "free_bytes", lambda: video_object.size_bytes)

    issued = _issued_transition(fragment)
    store.prepare_transition(issued)

    video_payload = payloads[video_object.object_name]
    assert len(_cached_payload_files(layout.root / "payload_cache", video_payload)) == 1
    assert _cached_payload_files(tmp_path / "backing-cache", video_payload) == []
    assert not store._pending_video_bytes
    assert not store._pending_backing_video_bytes
    store.release_leases((issued.lease_id,))
