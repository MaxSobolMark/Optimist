import dataclasses
import errno
import json
import threading
import time
import types

import numpy as np
import pytest

from optimist_core import gcs_download
from optimist_data.rolling_fragments import cache as rolling_fragment_cache
from optimist_data.rolling_fragments import plan as rolling_fragment_plan


def _catalog(*, max_transitions_per_fragment: int = 4):
    video_object = gcs_download.GcsObjectRef("bucket", "video.mp4", 1, 1)
    parquet_object = gcs_download.GcsObjectRef("bucket", "data.parquet", 1, 1)
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="org/repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    return rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: tuple(range(0, 60, 5))}},
        {(0,): (0,)},
        payload_objects_by_source_episode={(0,): {0: (video_object, parquet_object)}},
        observation_by_source_episode={
            (0,): {
                0: rolling_fragment_plan.ObservationFrameSource(
                    view_key="observation_video",
                    video_object=video_object,
                    parquet_object=parquet_object,
                    episode_field_index=0,
                    from_timestamp=0.0,
                    episode_length=60,
                )
            }
        },
        max_transitions_per_fragment=max_transitions_per_fragment,
    )


def _runtime(layout, sampler, materialize, thresholds, **callbacks):
    """Build a runtime with test doubles that treat every ready fragment as staged unless a test overrides them."""
    callbacks.setdefault("is_staged", lambda _fragment_id: True)
    callbacks.setdefault(
        "estimated_staging_bytes",
        lambda fragment_id: sampler.fragment(fragment_id).estimated_bytes,
    )
    callbacks.setdefault("collect_unreferenced_payloads", lambda: ())
    callbacks.setdefault("prestage", lambda _fragment_id: None)
    callbacks.setdefault("reserve_fragment_staging", lambda _required_bytes: ())
    callbacks.setdefault("evict", layout.evict)

    class TestArtifactStore:
        def materialize(self, fragment_id):
            return materialize(fragment_id)

        def prestage(self, fragment_id):
            return callbacks["prestage"](fragment_id)

        def is_staged(self, fragment_id):
            return callbacks["is_staged"](fragment_id)

        def estimated_staging_bytes(self, fragment_id):
            return callbacks["estimated_staging_bytes"](fragment_id)

        def collect_unreferenced_payloads(self):
            return callbacks["collect_unreferenced_payloads"]()

        def reserve_fragment_staging(self, required_bytes):
            return callbacks["reserve_fragment_staging"](required_bytes)

        def evict(self, fragment_id):
            return callbacks["evict"](fragment_id)

    return rolling_fragment_cache.RollingFragmentRuntime(
        layout,
        sampler,
        TestArtifactStore(),
        thresholds,
    )


def test_sampler_has_exact_coverage_and_never_evicts_outstanding():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    for fragment_id in plan.fragment_ids:
        sampler.mark_next_fragment_ready(fragment_id)

    issued = [sampler.sample() for _ in range(catalog.total_transitions)]
    assert len({(sample.source_id, sample.start_frame) for sample in issued}) == catalog.total_transitions
    with pytest.raises(RuntimeError, match="No ready transitions"):
        sampler.sample()
    first = issued[0]
    assert first.fragment_id not in sampler.acknowledge((issued[1].lease_id,))
    deletable = sampler.acknowledge(
        tuple(sample.lease_id for sample in issued if sample.lease_id != issued[1].lease_id)
    )
    assert first.fragment_id in deletable


def test_training_pause_counts_match_metrics():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)

    def metrics_counts():
        metrics = sampler.metrics()
        return metrics.ready_transitions, metrics.stream_fragments_remaining

    assert sampler.training_pause_counts() == metrics_counts() == (0, len(plan.fragment_ids))
    sampler.mark_next_fragment_ready(plan.fragment_ids[0])
    sampler.sample()
    assert sampler.training_pause_counts() == metrics_counts()
    assert sampler.training_pause_counts()[1] == len(plan.fragment_ids) - 1


def _cumulative_sum_draws(catalog, remaining_by_fragment, rng, num_draws):
    """Reference draws by a linear cumulative sum over fragments with remaining transitions, in map order.

    Consumes `rng` and removes drawn transitions from `remaining_by_fragment` in place. Returns the
    `(fragment_id, start_frame)` sequence the indexed sampler must reproduce draw for draw.
    """
    fragments = rolling_fragment_plan.fragment_by_id(catalog)
    draws = []
    for _ in range(num_draws):
        ready = tuple(fragment_id for fragment_id, remaining in remaining_by_fragment.items() if remaining)
        counts = np.asarray([len(remaining_by_fragment[fragment_id]) for fragment_id in ready], dtype=np.int64)
        draw = int(rng.integers(int(counts.sum())))
        fragment_id = ready[int(np.searchsorted(np.cumsum(counts), draw, side="right"))]
        remaining = remaining_by_fragment[fragment_id]
        transition_offset = int(rng.integers(len(remaining)))
        draws.append((fragment_id, fragments[fragment_id].start_frames[remaining[transition_offset]]))
        remaining[transition_offset] = remaining[-1]
        remaining.pop()
    return draws


def test_sampler_reproduces_the_cumulative_sum_draw_sequence_across_activation_and_restore():
    catalog = _catalog(max_transitions_per_fragment=2)
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    fragments = rolling_fragment_plan.fragment_by_id(catalog)
    assert len(plan.fragment_ids) >= 5
    original = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=7)
    original_reference_remaining = {}
    original_reference_rng = np.random.default_rng(7)

    def activate(fragment_ids):
        for fragment_id in fragment_ids:
            original.mark_next_fragment_ready(fragment_id)
            original_reference_remaining[fragment_id] = list(range(fragments[fragment_id].num_transitions))

    def draw_and_compare(sampler, reference_remaining, reference_rng, num_draws):
        issued = [sampler.sample() for _ in range(num_draws)]
        expected = _cumulative_sum_draws(catalog, reference_remaining, reference_rng, num_draws)
        assert [(sample.fragment_id, sample.start_frame) for sample in issued] == expected
        return issued

    activate(plan.fragment_ids[:3])
    prefetched = draw_and_compare(original, original_reference_remaining, original_reference_rng, 4)
    activate(plan.fragment_ids[3:])
    original.acknowledge((prefetched[0].lease_id,))
    # Saved state is written with sorted keys, so the restored sampler indexes fragments in fragment-ID
    # order rather than activation order.
    state = json.loads(json.dumps(original.snapshot(), sort_keys=True))
    restored = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=999)
    restored.restore(state)
    restored_reference_remaining = {
        fragment_id: list(indices) for fragment_id, indices in state["remaining_by_fragment"].items()
    }
    restored_reference_rng = np.random.default_rng()
    restored_reference_rng.bit_generator.state = state["rng_state"]

    num_restored_transitions = sum(len(indices) for indices in restored_reference_remaining.values())
    draw_and_compare(restored, restored_reference_remaining, restored_reference_rng, num_restored_transitions)
    assert restored.metrics().ready_transitions == 0
    with pytest.raises(RuntimeError, match="No ready transitions"):
        restored.sample()


def test_snapshot_requeues_unacknowledged_prefetch():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    original = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=5)
    for fragment_id in plan.fragment_ids:
        original.mark_next_fragment_ready(fragment_id)
    prefetched = [original.sample() for _ in range(3)]
    original.acknowledge((prefetched[0].lease_id,))
    state = original.snapshot()

    restored = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=999)
    restored.restore(state)
    remaining = [restored.sample() for _ in range(catalog.total_transitions - 1)]

    assert {sample.start_frame for sample in remaining} == set(range(0, 60, 5)) - {prefetched[0].start_frame}


def test_snapshot_restores_refill_cycle_and_window_roll_count():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    thresholds = rolling_fragment_cache.CacheThresholds(
        low_transitions=2,
        target_transitions=4,
        high_bytes=10**9,
        emergency_transitions=1,
        mandatory_free_bytes=0,
    )
    original = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=5)
    assert original.update_refill_cycle(4, thresholds) is False
    assert original.update_refill_cycle(1, thresholds) is True

    restored = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=999)
    restored.restore(original.snapshot())

    assert restored.metrics().window_rolls == 1
    assert restored.update_refill_cycle(1, thresholds) is True
    assert restored.metrics().window_rolls == 1


def test_restore_defaults_window_roll_state_for_older_snapshot():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    original = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=5)
    state = original.snapshot()
    del state["window_rolls"]
    del state["initial_window_filled"]
    del state["refill_active"]

    restored = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=999)
    restored.restore(state)

    assert restored.metrics().window_rolls == 0


def test_cache_layout_removes_only_stale_incoming_partials(tmp_path):
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    layout.initialize()
    stale = layout.incoming / "fragment.partial"
    stale.mkdir()
    (stale / "data").write_text("partial")
    ready = layout.ready / "fragment"
    ready.mkdir()
    (ready / "manifest.json").write_text("{}")

    layout.initialize()

    assert not stale.exists()
    assert ready.exists()


def test_runtime_prunes_ready_fragments_outside_the_host_plan(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    layout.initialize()
    planned = layout.ready_path(plan.fragment_ids[0])
    planned.mkdir()
    (planned / "manifest.json").write_text("{}")
    stale = layout.ready_path("stale-fragment")
    stale.mkdir()
    (stale / "manifest.json").write_text("{}")
    runtime = _runtime(
        layout,
        sampler,
        lambda _fragment_id: None,
        rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 0, 0),
    )

    assert runtime.prune_out_of_plan_fragments() == ("stale-fragment",)
    assert planned.exists()
    assert not stale.exists()


def _write_file(path, num_bytes):
    path.write_bytes(b"x" * num_bytes)
    return path.stat().st_blocks * 512


def test_layout_free_bytes_credits_dataloader_shared_memory_up_to_the_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_fragment_cache, "_filesystem_is_ram_backed", lambda _path: False)
    shared_memory = tmp_path / "shm"
    shared_memory.mkdir()
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    batch_bytes = _write_file(shared_memory / "torch_123_456_0", 1 << 20)
    _write_file(shared_memory / "other_segment", 1 << 20)

    def free_bytes(reserve):
        return rolling_fragment_cache.FragmentCacheLayout(
            str(cache_root), dataloader_reserve_bytes=reserve, shared_memory_directory=shared_memory
        ).free_bytes()

    # Every call re-reads statvfs, which can move between calls on a shared filesystem.
    without_credit = free_bytes(0)
    assert abs(free_bytes(10 * batch_bytes) - batch_bytes - without_credit) < (1 << 20)
    assert abs(free_bytes(batch_bytes // 2) - batch_bytes // 2 - without_credit) < (1 << 20)


def test_layout_free_bytes_is_bounded_by_available_memory_on_tmpfs(tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_fragment_cache, "_filesystem_is_ram_backed", lambda _path: True)
    monkeypatch.setattr(rolling_fragment_cache.psutil, "virtual_memory", lambda: types.SimpleNamespace(available=5_000))
    shared_memory = tmp_path / "shm"
    shared_memory.mkdir()
    batch_bytes = _write_file(shared_memory / "torch_1_2_3", 4096)
    layout = rolling_fragment_cache.FragmentCacheLayout(
        str(tmp_path), dataloader_reserve_bytes=1 << 30, shared_memory_directory=shared_memory
    )

    assert layout.free_bytes() == 5_000 + batch_bytes


def test_filesystem_is_ram_backed_uses_the_longest_matching_mount(tmp_path, monkeypatch):
    mounts = tmp_path / "mounts"
    mounts.write_text("/dev/root / ext4 rw 0 0\ntmpfs /dev/shm tmpfs rw 0 0\ntmpfs /dev/shm_extra tmpfs rw 0 0\n")
    monkeypatch.setattr(rolling_fragment_cache.os.path, "realpath", str)

    def is_ram_backed(path):
        return rolling_fragment_cache._filesystem_is_ram_backed(rolling_fragment_cache.pathlib.Path(path), mounts)

    assert is_ram_backed("/dev/shm/optimist/process-00000")
    assert is_ram_backed("/dev/shm")
    assert not is_ram_backed("/dev/shmother/cache")
    assert not is_ram_backed("/home/user/cache")
    assert not rolling_fragment_cache._filesystem_is_ram_backed(
        rolling_fragment_cache.pathlib.Path("/dev/shm"), tmp_path / "missing_mounts"
    )


def test_threshold_decisions():
    thresholds = rolling_fragment_cache.CacheThresholds(
        low_transitions=100,
        target_transitions=200,
        high_bytes=1000,
        emergency_transitions=20,
        mandatory_free_bytes=100,
    )
    metrics = rolling_fragment_cache.ReadyPoolMetrics(1, 10, 100, 0, 4)
    assert rolling_fragment_cache.should_refill(metrics, thresholds, free_bytes=1000, refill_active=False)
    assert rolling_fragment_cache.should_refill(metrics, thresholds, free_bytes=1000, refill_active=True)
    assert rolling_fragment_cache.requires_training_pause(
        ready_transitions=10, stream_fragments_remaining=4, thresholds=thresholds
    )
    assert not rolling_fragment_cache.requires_training_pause(
        ready_transitions=10, stream_fragments_remaining=0, thresholds=thresholds
    )
    assert not rolling_fragment_cache.requires_training_pause(
        ready_transitions=20, stream_fragments_remaining=4, thresholds=thresholds
    )
    assert not rolling_fragment_cache.should_refill(metrics, thresholds, free_bytes=99, refill_active=True)

    metrics = dataclasses.replace(metrics, ready_transitions=150)
    assert not rolling_fragment_cache.should_refill(metrics, thresholds, free_bytes=1000, refill_active=False)
    assert rolling_fragment_cache.should_refill(metrics, thresholds, free_bytes=1000, refill_active=True)


def _stage(layout, fragment_id):
    """Write a ready fragment directory with its manifest."""
    path = layout.ready_path(fragment_id)
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))


def test_required_transitions_span_remaining_leases_and_frontier():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    sampler.mark_next_fragment_ready(fragment_id)

    assert sampler.required_transition_indices(fragment_id) == frozenset({0, 1, 2, 3})
    sampler.advance_frontier()

    # A leased transition is still required, and so is everything the frontier pinned.
    issued = sampler.sample()
    assert sampler.required_transition_indices(fragment_id) == frozenset({0, 1, 2, 3})
    sampler.acknowledge((issued.lease_id,))
    assert sampler.required_transition_indices(fragment_id) == frozenset({0, 1, 2, 3})

    # Only once the frontier moves does the consumed transition stop pinning its rows.
    sampler.advance_frontier()
    remaining = frozenset({0, 1, 2, 3}) - {sampler.fragment(fragment_id).start_frames.index(issued.start_frame)}
    assert sampler.required_transition_indices(fragment_id) == remaining


def test_frontier_prevents_eviction_until_a_later_checkpoint_releases_fragment():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    sampler.mark_next_fragment_ready(fragment_id)
    sampler.advance_frontier()

    issued = [sampler.sample() for _ in range(sampler.fragment(fragment_id).num_transitions)]
    deletable, trimmable = sampler.acknowledge_partitioned(tuple(item.lease_id for item in issued))

    assert deletable == ()
    assert trimmable == (fragment_id,)
    sampler.snapshot(checkpoint_step=1)
    deletable, trimmable = sampler.advance_frontier(1)
    assert deletable == (fragment_id,)
    assert trimmable == ()


def test_pending_checkpoint_pin_keeps_data_consumed_before_its_commit():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    sampler.mark_next_fragment_ready(fragment_id)
    num_transitions = sampler.fragment(fragment_id).num_transitions
    sampler.snapshot(checkpoint_step=5)

    # A checkpoint written in the background still references the fragment after it is fully consumed.
    issued = [sampler.sample() for _ in range(num_transitions)]
    deletable, trimmable = sampler.acknowledge_partitioned(tuple(item.lease_id for item in issued))
    assert deletable == ()
    assert trimmable == (fragment_id,)
    assert sampler.required_transition_indices(fragment_id) == frozenset(range(num_transitions))

    sampler.advance_frontier(5)
    assert sampler.required_transition_indices(fragment_id) == frozenset(range(num_transitions))
    sampler.snapshot(checkpoint_step=6)
    deletable, _ = sampler.advance_frontier(6)
    assert deletable == (fragment_id,)


def test_two_pending_pins_each_hold_their_snapshot_until_committed_in_turn():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    sampler.mark_next_fragment_ready(fragment_id)
    num_transitions = sampler.fragment(fragment_id).num_transitions

    sampler.snapshot(checkpoint_step=5)
    first = sampler.sample()
    sampler.acknowledge((first.lease_id,))
    later_snapshot = sampler.snapshot(checkpoint_step=6)["remaining_by_fragment"]
    rest = [sampler.sample() for _ in range(num_transitions - 1)]
    sampler.acknowledge(tuple(item.lease_id for item in rest))
    assert sampler.required_transition_indices(fragment_id) == frozenset(range(num_transitions))

    # Committing the first checkpoint keeps the second one's pin; committing that narrows to its snapshot.
    sampler.advance_frontier(5)
    assert sampler.required_transition_indices(fragment_id) == frozenset(range(num_transitions))
    assert sampler.advance_frontier(6) == ((), (fragment_id,))
    assert sampler.required_transition_indices(fragment_id) == frozenset(later_snapshot[fragment_id])
    with pytest.raises(RuntimeError, match="No pending checkpoint pin for step 6"):
        sampler.advance_frontier(6)


def test_released_pending_pin_lets_consumed_data_go():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    sampler.mark_next_fragment_ready(fragment_id)
    sampler.snapshot(checkpoint_step=5)
    issued = [sampler.sample() for _ in range(sampler.fragment(fragment_id).num_transitions)]
    sampler.acknowledge(tuple(item.lease_id for item in issued))

    assert sampler.release_pending_pin(5) == ((fragment_id,), ())
    with pytest.raises(RuntimeError, match="No pending checkpoint pin for step 5"):
        sampler.release_pending_pin(5)


def test_a_checkpoint_step_holds_at_most_one_pending_pin():
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    sampler.snapshot(checkpoint_step=6)

    with pytest.raises(RuntimeError, match="already holds a pending pin"):
        sampler.snapshot(checkpoint_step=6)


def test_runtime_metrics_use_allocated_cache_blocks_not_catalog_estimates(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    sampler.mark_next_fragment_ready(plan.fragment_ids[0])
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    layout.initialize()
    marker = layout.ready / "allocated-marker"
    marker.write_bytes(b"x" * 8192)
    runtime = _runtime(
        layout,
        sampler,
        lambda _fragment_id: None,
        rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 0, 0),
    )

    assert runtime.metrics().ready_bytes == layout.allocated_bytes()
    assert runtime.metrics().ready_bytes != sampler.metrics().ready_bytes


def test_sampling_safety_check_does_not_scan_allocated_bytes(tmp_path, monkeypatch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    sampler.mark_next_fragment_ready(plan.fragment_ids[0])
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    monkeypatch.setattr(
        layout,
        "allocated_bytes",
        lambda: pytest.fail("per-sample safety must not scan the cache tree"),
    )
    runtime = _runtime(
        layout,
        sampler,
        lambda _fragment_id: None,
        rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 1, 0),
    )

    runtime.wait_until_sampling_safe(timeout_seconds=0.1)


def test_sampling_safety_check_reports_refill_failure_even_when_pool_is_safe(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    sampler.mark_next_fragment_ready(plan.fragment_ids[0])
    failure = RuntimeError("materializer failed")

    def fail_materialize(_fragment_id):
        raise failure

    # The first fragment already clears the emergency threshold, while the target forces a refill.
    runtime = _runtime(
        rolling_fragment_cache.FragmentCacheLayout(str(tmp_path)),
        sampler,
        fail_materialize,
        rolling_fragment_cache.CacheThresholds(5, 8, 10**9, 1, 0),
    )
    runtime.start()
    with pytest.raises(RuntimeError, match="failed during startup"):
        runtime.wait_for_startup(timeout_seconds=5)

    with pytest.raises(RuntimeError, match="refill failed while training waited") as error:
        runtime.wait_until_sampling_safe(timeout_seconds=0.1)

    assert error.value.__cause__ is failure
    with pytest.raises(RuntimeError, match="refill failed"):
        runtime.close()


def test_slow_allocated_byte_scan_does_not_hold_runtime_condition(tmp_path, monkeypatch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    sampler.mark_next_fragment_ready(plan.fragment_ids[0])
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    scan_started = threading.Event()
    release_scan = threading.Event()

    def allocated_bytes():
        scan_started.set()
        release_scan.wait(timeout=5)
        return 0

    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))

    monkeypatch.setattr(layout, "allocated_bytes", allocated_bytes)
    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(5, 8, 10**9, 4, 0),
    )
    runtime.start()
    assert scan_started.wait(timeout=5)
    sampling_safe = threading.Event()
    sampling_thread = threading.Thread(
        target=lambda: (runtime.wait_until_sampling_safe(timeout_seconds=2), sampling_safe.set())
    )
    sampling_thread.start()
    returned_during_scan = sampling_safe.wait(timeout=0.5)
    release_scan.set()
    sampling_thread.join(timeout=5)
    runtime.close()

    assert returned_during_scan


def test_allocated_byte_scan_interval_starts_after_a_slow_scan(tmp_path, monkeypatch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    clock = [0.0]
    scans = []

    def allocated_bytes():
        scans.append(clock[0])
        clock[0] += 20.0
        return 123

    monkeypatch.setattr(rolling_fragment_cache.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(layout, "allocated_bytes", allocated_bytes)
    runtime = _runtime(
        layout,
        sampler,
        lambda _fragment_id: None,
        rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 0, 0),
    )

    assert runtime.metrics().ready_bytes == 123
    assert runtime.metrics().ready_bytes == 123
    assert scans == [0.0]


def test_refill_scans_allocated_bytes_once_per_staged_fragment(tmp_path, monkeypatch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    scans = []
    reservations = []

    def allocated_bytes():
        scans.append(len(scans))
        return 0

    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))

    monkeypatch.setattr(layout, "allocated_bytes", allocated_bytes)
    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(4, 8, 10**9, 2, 0),
        reserve_fragment_staging=lambda required_bytes: reservations.append(required_bytes) or (),
    )

    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    runtime.close()

    assert scans == [0, 1]
    assert reservations == [sampler.fragment(fragment_id).estimated_bytes for fragment_id in plan.fragment_ids[:2]]


def test_emergency_admission_refreshes_stale_high_bytes_after_deletion(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    layout.initialize()
    marker = layout.ready / "deleted-before-refill"
    marker.write_bytes(b"x" * 8192)
    cached_ceiling = layout.allocated_bytes()
    materialized = threading.Event()

    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))
        materialized.set()

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(2, 4, cached_ceiling, 1, 0),
        estimated_staging_bytes=lambda _fragment_id: 0,
    )
    assert runtime.metrics().ready_bytes == cached_ceiling
    marker.unlink()

    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    runtime.close()

    assert materialized.is_set()


def _restorable_runtime(tmp_path, sampler):
    """Runtime whose materializer stages a fragment afresh."""
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    layout.initialize()
    materialized = []

    def materialize(fragment_id):
        materialized.append(fragment_id)
        if layout.fragment_is_ready(fragment_id):
            layout.evict(fragment_id)
        _stage(layout, fragment_id)

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(
            low_transitions=1,
            target_transitions=2,
            high_bytes=10**9,
            emergency_transitions=0,
            mandatory_free_bytes=0,
        ),
    )
    return layout, runtime, materialized


def test_fresh_activation_restages_a_fragment_whose_staged_artifacts_are_incomplete(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    layout.initialize()
    _stage(layout, fragment_id)
    complete = set()
    materialize_calls = []

    def materialize(candidate_fragment_id):
        materialize_calls.append(candidate_fragment_id)
        if layout.fragment_is_ready(candidate_fragment_id):
            return
        _stage(layout, candidate_fragment_id)
        complete.add(candidate_fragment_id)

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 0, 0),
        is_staged=lambda candidate_fragment_id: candidate_fragment_id in complete,
    )

    # The ready directory left behind is incomplete, so activation evicts it and stages the fragment again.
    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    runtime.close()

    assert materialize_calls == [fragment_id, fragment_id]
    assert fragment_id in complete


def test_restore_restages_a_fragment_whose_staged_artifacts_are_incomplete(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    sampler.mark_next_fragment_ready(fragment_id)
    state = sampler.snapshot()
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    layout.initialize()
    _stage(layout, fragment_id)
    materialized = []

    def materialize(candidate_fragment_id):
        materialized.append(candidate_fragment_id)
        _stage(layout, candidate_fragment_id)

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 0, 0),
        is_staged=lambda candidate_fragment_id: candidate_fragment_id in materialized,
    )

    runtime.restore(state)

    assert materialized == [fragment_id]


def test_invalid_restore_state_does_not_mutate_cache(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    layout, runtime, _ = _restorable_runtime(tmp_path, sampler)
    _stage(layout, fragment_id)
    state = sampler.snapshot()
    state["stream_cursor"] = len(plan.fragment_ids) + 1

    with pytest.raises(ValueError, match="stream cursor"):
        runtime.restore(state)

    assert layout.fragment_is_ready(fragment_id)


def test_restore_evicts_fragments_beyond_checkpoint_cursor_and_empty_active_entries(tmp_path):
    catalog = _catalog()
    host_plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    original = rolling_fragment_cache.ReadyPoolSampler(catalog, host_plan, seed=3)
    first_fragment_id, second_fragment_id = host_plan.fragment_ids[:2]
    original.mark_next_fragment_ready(first_fragment_id)
    first_issued = [original.sample() for _ in range(original.fragment(first_fragment_id).num_transitions)]
    original.acknowledge(tuple(item.lease_id for item in first_issued))
    checkpoint_state = original.snapshot()
    original.mark_next_fragment_ready(second_fragment_id)

    restored = rolling_fragment_cache.ReadyPoolSampler(catalog, host_plan, seed=4)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    layout.initialize()
    for fragment_id in (first_fragment_id, second_fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir()
        (path / "manifest.json").write_text("{}")
    runtime = _runtime(
        layout,
        restored,
        lambda _fragment_id: pytest.fail("empty checkpoint entries must not be restaged"),
        rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 0, 0),
    )

    runtime.restore(checkpoint_state)

    assert not layout.ready_path(first_fragment_id).exists()
    assert not layout.ready_path(second_fragment_id).exists()


def test_resume_at_the_frontier_reuses_the_cache(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    fragment_id = plan.fragment_ids[0]
    sampler.mark_next_fragment_ready(fragment_id)
    layout, runtime, materialized = _restorable_runtime(tmp_path, sampler)
    _stage(layout, fragment_id)

    issued = sampler.sample()
    sampler.acknowledge((issued.lease_id,))
    sampler.advance_frontier()
    state = sampler.snapshot()

    # The fragment stays whole while it is referenced, so everything the checkpoint requeues is still on disk.
    runtime.restore(state)
    assert materialized == []


def test_effective_high_bytes_tracks_space_the_filesystem_can_offer():
    thresholds = rolling_fragment_cache.CacheThresholds(
        low_transitions=100,
        target_transitions=200,
        high_bytes=1000,
        emergency_transitions=20,
        mandatory_free_bytes=100,
        concurrent_allocation_reserve_bytes=50,
    )
    # What the pool may occupy is what it already holds plus what is free, less both reserves.
    assert rolling_fragment_cache.effective_high_bytes(thresholds, free_bytes=500, ready_bytes=200) == 550
    # The configured bound still applies when the filesystem could offer more.
    assert rolling_fragment_cache.effective_high_bytes(thresholds, free_bytes=5000, ready_bytes=200) == 1000
    # Below the headroom there is no room to grow at all.
    assert rolling_fragment_cache.effective_high_bytes(thresholds, free_bytes=149, ready_bytes=0) == 0


def test_refill_stops_at_derived_ceiling_under_a_loose_configured_bound():
    thresholds = rolling_fragment_cache.CacheThresholds(
        low_transitions=100,
        target_transitions=200,
        high_bytes=10**9,
        emergency_transitions=20,
        mandatory_free_bytes=100,
    )
    metrics = rolling_fragment_cache.ReadyPoolMetrics(1, 10, 500, 0, 4)
    assert rolling_fragment_cache.should_refill(metrics, thresholds, free_bytes=200, refill_active=True)
    # `high_bytes` is nowhere near binding, but the disk cannot give back more than the headroom allows.
    assert not rolling_fragment_cache.should_refill(metrics, thresholds, free_bytes=100, refill_active=True)


def test_runtime_fails_when_thresholds_cannot_fit_the_disk(tmp_path, monkeypatch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    runtime = _runtime(
        layout,
        sampler,
        lambda _fragment_id: None,
        rolling_fragment_cache.CacheThresholds(
            low_transitions=2,
            target_transitions=4,
            high_bytes=10**9,
            emergency_transitions=1,
            mandatory_free_bytes=0,
        ),
        estimated_staging_bytes=lambda _fragment_id: 10**6,
    )
    # Room for far less than one fragment, with an empty pool below the emergency threshold. Staging
    # anyway would fill the disk rather than relieve the pool, so this is reported instead of bypassed.
    monkeypatch.setattr(layout, "free_bytes", lambda: 1000)

    runtime.start()
    with pytest.raises(RuntimeError, match="failed during startup") as startup_error:
        runtime.wait_for_startup(timeout_seconds=5)
    assert isinstance(startup_error.value.__cause__, OSError)
    assert "cannot reach its emergency threshold" in str(startup_error.value.__cause__)
    with pytest.raises(RuntimeError, match="refill failed"):
        runtime.close()


def test_runtime_uses_full_staging_estimate_for_admission(tmp_path, monkeypatch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    monkeypatch.setattr(layout, "free_bytes", lambda: 10**6)
    estimated = []

    def estimated_staging_bytes(fragment_id):
        estimated.append(fragment_id)
        return 2 * 10**6

    runtime = _runtime(
        layout,
        sampler,
        lambda _fragment_id: pytest.fail("admission must reject before materialization"),
        rolling_fragment_cache.CacheThresholds(2, 4, 10**9, 1, 0),
        estimated_staging_bytes=estimated_staging_bytes,
    )

    runtime.start()
    with pytest.raises(RuntimeError, match="failed during startup") as startup_error:
        runtime.wait_for_startup(timeout_seconds=5)
    assert isinstance(startup_error.value.__cause__, OSError)
    assert "next fragment needs 2,000,000 more" in str(startup_error.value.__cause__)
    assert estimated == [plan.fragment_ids[0]]
    with pytest.raises(RuntimeError, match="refill failed"):
        runtime.close()


def test_runtime_rolls_back_and_retries_if_concurrent_allocation_consumes_headroom(tmp_path, monkeypatch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    materialized = []
    report_concurrent_allocation = [True]

    def free_bytes():
        if len(materialized) == 1 and report_concurrent_allocation[0]:
            report_concurrent_allocation[0] = False
            return 0
        return 10**9

    monkeypatch.setattr(layout, "free_bytes", free_bytes)

    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))
        materialized.append(fragment_id)

    evicted = []

    def evict(fragment_id):
        evicted.append(fragment_id)
        layout.evict(fragment_id)

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(2, 4, 10**9, 1, 1, 100),
        evict=evict,
    )

    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    runtime.close()

    assert materialized == [plan.fragment_ids[0], plan.fragment_ids[0]]
    assert evicted == [plan.fragment_ids[0]]
    assert layout.fragment_is_ready(plan.fragment_ids[0])
    assert sampler.metrics().ready_transitions == sampler.fragment(plan.fragment_ids[0]).num_transitions


def test_runtime_refill_uses_low_to_target_hysteresis(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    materialized = []
    second_fragment_ready = threading.Event()

    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))
        materialized.append(fragment_id)
        if len(materialized) == 2:
            second_fragment_ready.set()

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(
            low_transitions=2,
            target_transitions=4,
            high_bytes=10**9,
            emergency_transitions=1,
            mandatory_free_bytes=0,
        ),
    )
    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    assert len(materialized) == 1
    assert sampler.metrics().window_rolls == 0

    first = sampler.sample()
    sampler.acknowledge((first.lease_id,))
    runtime.evict_consumed(())
    assert not second_fragment_ready.wait(timeout=0.2)

    next_samples = [sampler.sample() for _ in range(2)]
    sampler.acknowledge(tuple(sample.lease_id for sample in next_samples))
    runtime.evict_consumed(())
    assert second_fragment_ready.wait(timeout=5)
    deadline = time.monotonic() + 5
    while sampler.metrics().ready_transitions < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sampler.metrics().ready_transitions >= 4
    assert len(materialized) == 2
    assert sampler.metrics().window_rolls == 1
    runtime.close()


def test_runtime_refills_to_target_and_removes_consumed(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))

    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(
            low_transitions=4,
            target_transitions=8,
            high_bytes=10**9,
            emergency_transitions=2,
            mandatory_free_bytes=0,
        ),
    )
    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    assert sampler.metrics().ready_transitions >= 8
    first_ready = next(fragment_id for fragment_id in plan.fragment_ids if layout.fragment_is_ready(fragment_id))
    runtime.evict_consumed((first_ready,))
    assert not layout.fragment_is_ready(first_ready)
    runtime.close()


def _publishing_materialize(layout):
    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))

    return materialize


def _all_fragments_thresholds(catalog):
    return rolling_fragment_cache.CacheThresholds(
        low_transitions=catalog.total_transitions,
        target_transitions=catalog.total_transitions,
        high_bytes=10**9,
        emergency_transitions=1,
        mandatory_free_bytes=0,
    )


def test_runtime_fetches_upcoming_fragments_ahead_and_activates_them_in_stream_order(tmp_path):
    catalog = _catalog(max_transitions_per_fragment=1)
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    prestaged = set()
    prestaged_lock = threading.Lock()
    materialized = []
    publish = _publishing_materialize(layout)

    def prestage(fragment_id):
        with prestaged_lock:
            prestaged.add(fragment_id)

    def materialize(fragment_id):
        with prestaged_lock:
            # Every fragment but the stream's first was fetched ahead, and that fetch finished before this call.
            assert (fragment_id in prestaged) == (fragment_id != plan.fragment_ids[0])
        materialized.append(fragment_id)
        publish(fragment_id)

    runtime = _runtime(layout, sampler, materialize, _all_fragments_thresholds(catalog), prestage=prestage)
    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    runtime.close()

    assert len(plan.fragment_ids) == 12
    assert materialized == list(plan.fragment_ids)
    assert prestaged == set(plan.fragment_ids[1:])


def test_runtime_fails_when_fetching_a_fragment_ahead_fails(tmp_path):
    catalog = _catalog(max_transitions_per_fragment=1)
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))

    def prestage(fragment_id):
        if fragment_id == plan.fragment_ids[3]:
            raise ValueError("payload fetch failed")

    runtime = _runtime(
        layout, sampler, _publishing_materialize(layout), _all_fragments_thresholds(catalog), prestage=prestage
    )
    runtime.start()
    with pytest.raises(RuntimeError, match="failed during startup") as startup_error:
        runtime.wait_for_startup(timeout_seconds=5)
    assert isinstance(startup_error.value.__cause__, ValueError)
    assert [layout.fragment_is_ready(fragment_id) for fragment_id in plan.fragment_ids[:4]] == [True, True, True, False]
    with pytest.raises(RuntimeError, match="refill failed"):
        runtime.close()


def test_runtime_leaves_a_fetch_ahead_that_ran_out_of_space_to_materialize(tmp_path):
    catalog = _catalog(max_transitions_per_fragment=1)
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))

    def prestage(_fragment_id):
        raise OSError(errno.ENOSPC, "no space left on device")

    runtime = _runtime(
        layout, sampler, _publishing_materialize(layout), _all_fragments_thresholds(catalog), prestage=prestage
    )
    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    runtime.close()

    assert all(layout.fragment_is_ready(fragment_id) for fragment_id in plan.fragment_ids)


def test_runtime_refills_restored_pool_between_low_and_target(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    sampler.mark_next_fragment_ready(plan.fragment_ids[0])
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))

    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(
            low_transitions=2,
            target_transitions=8,
            high_bytes=10**9,
            emergency_transitions=1,
            mandatory_free_bytes=0,
        ),
    )
    runtime.start()
    runtime.wait_for_startup(timeout_seconds=5)
    assert sampler.metrics().ready_transitions >= 8
    runtime.close()


def test_runtime_restores_each_missing_fragment_in_turn(tmp_path):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    original = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    for fragment_id in plan.fragment_ids[:2]:
        original.mark_next_fragment_ready(fragment_id)
    state = original.snapshot()
    restored = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=4)
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    events = []

    def materialize(fragment_id):
        events.append(("materialize", fragment_id))
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))

    runtime = _runtime(
        layout,
        restored,
        materialize,
        rolling_fragment_cache.CacheThresholds(
            low_transitions=2,
            target_transitions=8,
            high_bytes=10**9,
            emergency_transitions=1,
            mandatory_free_bytes=0,
        ),
        is_staged=lambda fragment_id: ("materialize", fragment_id) in events,
    )

    runtime.restore(state)

    assert events == [("materialize", plan.fragment_ids[0]), ("materialize", plan.fragment_ids[1])]
    assert restored.metrics().ready_transitions == 8


def _restage_all_fragments(tmp_path, monkeypatch, *, high_bytes, estimated_bytes_per_fragment):
    """Restore a snapshot whose every activated fragment is missing from the local cache.

    Returns the planned fragment IDs, the materialized fragment IDs in call order, and the number of
    cache-tree measurements.
    """
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    original = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    for fragment_id in plan.fragment_ids:
        original.mark_next_fragment_ready(fragment_id)
    state = original.snapshot()
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    monkeypatch.setattr(layout, "free_bytes", lambda: 10**12)
    tree_walks = []
    allocated_bytes = layout.allocated_bytes
    monkeypatch.setattr(layout, "allocated_bytes", lambda: tree_walks.append(None) or allocated_bytes())
    materialized = []

    def materialize(fragment_id):
        materialized.append(fragment_id)
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))

    runtime = _runtime(
        layout,
        rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=4),
        materialize,
        rolling_fragment_cache.CacheThresholds(
            low_transitions=2,
            target_transitions=8,
            high_bytes=high_bytes,
            emergency_transitions=1,
            mandatory_free_bytes=0,
        ),
        estimated_staging_bytes=lambda _fragment_id: estimated_bytes_per_fragment,
    )
    runtime.restore(state)
    return plan.fragment_ids, materialized, len(tree_walks)


def test_restore_measures_the_cache_tree_once_while_estimates_fit(tmp_path, monkeypatch):
    fragment_ids, materialized, tree_walks = _restage_all_fragments(
        tmp_path, monkeypatch, high_bytes=10**9, estimated_bytes_per_fragment=10**6
    )

    assert materialized == list(fragment_ids)
    assert len(fragment_ids) > 1
    assert tree_walks == 1


def test_restore_remeasures_when_charged_estimates_would_cross_the_ceiling(tmp_path, monkeypatch):
    """Estimates overstate the footprint, so crossing the ceiling on estimates alone is not a refusal."""
    estimated_bytes_per_fragment = 10**6
    fragment_ids, materialized, tree_walks = _restage_all_fragments(
        tmp_path,
        monkeypatch,
        high_bytes=int(1.5 * estimated_bytes_per_fragment),
        estimated_bytes_per_fragment=estimated_bytes_per_fragment,
    )

    assert materialized == list(fragment_ids)
    assert tree_walks == len(fragment_ids)


def test_runtime_throttles_below_reserved_headroom_until_space_recovers(tmp_path, monkeypatch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0).hosts[0]
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=3)
    sampler.mark_next_fragment_ready(plan.fragment_ids[0])
    layout = rolling_fragment_cache.FragmentCacheLayout(str(tmp_path))
    free_bytes = [0]
    monkeypatch.setattr(layout, "free_bytes", lambda: free_bytes[0])
    materialized = threading.Event()

    def materialize(fragment_id):
        path = layout.ready_path(fragment_id)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps({"fragment_id": fragment_id}))
        materialized.set()

    runtime = _runtime(
        layout,
        sampler,
        materialize,
        rolling_fragment_cache.CacheThresholds(
            low_transitions=4,
            target_transitions=8,
            high_bytes=10**9,
            emergency_transitions=2,
            mandatory_free_bytes=1,
        ),
    )

    runtime.start()
    assert not materialized.wait(timeout=0.2)
    runtime.raise_if_failed()

    free_bytes[0] = 10**9
    runtime.evict_consumed(())
    assert materialized.wait(timeout=5)
    runtime.wait_for_startup(timeout_seconds=5)
    runtime.close()


@pytest.mark.parametrize("num_hosts", [1, 2])
@pytest.mark.parametrize("epoch", [0, 1, 2])
def test_exact_resume_replays_prefetched_transitions_in_original_order(num_hosts, epoch):
    catalog = _catalog()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=num_hosts, seed=17, epoch=epoch)
    for host in plan.hosts:
        sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, host, seed=epoch, replay_prefetched=True)
        for fragment_id in host.fragment_ids:
            sampler.mark_next_fragment_ready(fragment_id)
        consumed = sampler.sample()
        sampler.acknowledge((consumed.lease_id,))
        pending = [sampler.sample() for _ in range(2)]
        state = json.loads(json.dumps(sampler.snapshot(), sort_keys=True))
        expected = [(item.fragment_id, item.start_frame) for item in pending]
        sampler.acknowledge(tuple(item.lease_id for item in pending))
        for _ in range(host.num_transitions - 3):
            item = sampler.sample()
            expected.append((item.fragment_id, item.start_frame))
            sampler.acknowledge((item.lease_id,))

        restored = rolling_fragment_cache.ReadyPoolSampler(catalog, host, seed=999, replay_prefetched=True)
        restored.restore(state)
        first = restored.sample()
        restored.acknowledge((first.lease_id,))
        again = rolling_fragment_cache.ReadyPoolSampler(catalog, host, seed=999, replay_prefetched=True)
        again.restore(restored.snapshot())
        actual = [(first.fragment_id, first.start_frame)]
        for _ in range(host.num_transitions - 2):
            item = again.sample()
            actual.append((item.fragment_id, item.start_frame))
            again.acknowledge((item.lease_id,))
        assert actual == expected
