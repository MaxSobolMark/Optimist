import threading

from etils import epath
import pytest

from optimist.training import checkpoints as _checkpoints
from optimist_core import gcs_download
from optimist_data.rolling_fragments import cache as rolling_fragment_cache
from optimist_data.rolling_fragments import coordinator as rolling_fragment_coordinator
from optimist_data.rolling_fragments import plan as rolling_fragment_plan


def _stub_fragment_store(coordinator, monkeypatch, *, release_materialization=None):
    """Replace the coordinator store's GCS-backed hooks with ones that publish empty ready fragments.

    When `release_materialization` is given, each materialization blocks until that event is set.
    """

    def materialize(fragment_id):
        if release_materialization is not None:
            assert release_materialization.wait(timeout=10)
        ready = coordinator._layout.ready_path(fragment_id)
        ready.mkdir(parents=True, exist_ok=True)
        (ready / "manifest.json").write_text("{}")

    monkeypatch.setattr(coordinator._store, "initialize", coordinator._layout.initialize)
    monkeypatch.setattr(coordinator._store, "materialize", materialize)
    monkeypatch.setattr(coordinator._store, "prestage", lambda _fragment_id: None)
    monkeypatch.setattr(coordinator._store, "is_staged", lambda _fragment_id: True)
    monkeypatch.setattr(coordinator._store, "estimated_staging_bytes", lambda _fragment_id: 1)
    # Every fragment stages its source video when a transition is issued; the stub videos are in no bucket.
    monkeypatch.setattr(coordinator._store, "prepare_transition", lambda _transition: None)


def test_coordinator_can_start_refill_without_blocking_for_startup(tmp_path, monkeypatch):
    _, coordinator = _two_transition_coordinator(tmp_path)
    release_materialization = threading.Event()
    _stub_fragment_store(coordinator, monkeypatch, release_materialization=release_materialization)

    coordinator.start(startup_timeout_seconds=5, wait_for_ready=False)
    assert coordinator.metrics().ready_transitions == 0

    release_materialization.set()
    coordinator.wait_until_ready(startup_timeout_seconds=5)
    assert coordinator.metrics().ready_transitions == 2
    coordinator.close()


def test_coordinator_stages_the_next_issue_batch_while_handing_out_the_current_one(tmp_path, monkeypatch):
    coordinator = _five_transition_coordinator(tmp_path, local_batch_size=2, resume_step=None)
    _stub_fragment_store(coordinator, monkeypatch)
    staged = []
    second_batch_staged = threading.Event()

    def prepare_transition(transition):
        staged.append(transition)
        if len(staged) >= 4:
            second_batch_staged.set()

    monkeypatch.setattr(coordinator._store, "prepare_transition", prepare_transition)
    coordinator.start(startup_timeout_seconds=5)

    first = coordinator.issue()
    assert second_batch_staged.wait(timeout=10)
    issued = [first, *(coordinator.issue() for _ in range(3))]
    assert sorted(transition.lease_id for transition in staged) == sorted(transition.lease_id for transition in issued)
    with pytest.raises(RuntimeError, match="more transitions than its finite epoch contains"):
        coordinator.issue()
    coordinator.close()


@pytest.mark.parametrize(
    ("num_train_steps", "require_full_epoch", "error_pattern"),
    [
        (4, True, "requires 5 steps for exact synchronized-plan coverage"),
        (6, False, "data iterator would be exhausted"),
        (4, False, None),
    ],
)
def test_coordinator_validates_training_length_against_the_plan(
    tmp_path, num_train_steps, require_full_epoch, error_pattern
):
    coordinator = _five_transition_coordinator(tmp_path, local_batch_size=1, resume_step=None)
    assert coordinator.num_batches == 5

    if error_pattern is None:
        coordinator.validate_training_length(num_train_steps=num_train_steps, require_full_epoch=require_full_epoch)
    else:
        with pytest.raises(ValueError, match=error_pattern):
            coordinator.validate_training_length(num_train_steps=num_train_steps, require_full_epoch=require_full_epoch)
    coordinator.close()


def _materialization_inputs():
    video_object = gcs_download.GcsObjectRef("bucket", "video.mp4", 1, 1)
    parquet_object = gcs_download.GcsObjectRef("bucket", "data.parquet", 1, 1)
    return {
        "payload_objects_by_source_episode": {(0,): {0: (video_object, parquet_object)}},
        "observation_by_source_episode": {
            (0,): {
                0: rolling_fragment_plan.ObservationFrameSource(
                    view_key="observation_video",
                    video_object=video_object,
                    parquet_object=parquet_object,
                    episode_field_index=0,
                    from_timestamp=0.0,
                    episode_length=None,
                )
            }
        },
    }


def _five_transition_coordinator(tmp_path, *, local_batch_size, resume_step):
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 1, 2, 3, 4)}},
        {(0,): (0,)},
        **_materialization_inputs(),
        max_transitions_per_fragment=2,
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=0)
    return rolling_fragment_coordinator.RollingFragmentPlanCoordinator(
        catalog=catalog,
        plan=plan,
        process_index=0,
        local_batch_size=local_batch_size,
        cache_root=str(tmp_path / "cache"),
        checkpoint_dir=epath.Path(tmp_path / "checkpoints"),
        thresholds=rolling_fragment_cache.CacheThresholds(
            low_transitions=2,
            target_transitions=4,
            high_bytes=10**9,
            emergency_transitions=1,
            mandatory_free_bytes=0,
        ),
        sampler_seed=0,
        resume_step=resume_step,
    )


def _two_transition_coordinator(tmp_path):
    """Return the epoch plan and a coordinator over one two-transition fragment, with all state under `tmp_path`."""
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 1)}},
        {(0,): (0,)},
        **_materialization_inputs(),
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=0)
    coordinator = rolling_fragment_coordinator.RollingFragmentPlanCoordinator(
        catalog=catalog,
        plan=plan,
        process_index=0,
        local_batch_size=1,
        cache_root=str(tmp_path / "cache"),
        checkpoint_dir=epath.Path(tmp_path / "checkpoints"),
        thresholds=rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 0, 0),
        sampler_seed=0,
    )
    return plan, coordinator


def _start_five_transition_coordinator(coordinator, monkeypatch):
    _stub_fragment_store(coordinator, monkeypatch)
    coordinator.start(startup_timeout_seconds=5)


def _checkpoint_after_batches(coordinator, *, batches: int, key: int):
    for _ in range(batches):
        issued = coordinator.issue()
        coordinator.acknowledge((issued.lease_id,))
    coordinator.save_checkpoint_state(key)
    coordinator.commit_checkpoint_state(key)


def test_resumed_coordinator_uses_sidecar_cursor_with_one_batch_remaining(tmp_path, monkeypatch):
    coordinator = _five_transition_coordinator(tmp_path, local_batch_size=1, resume_step=None)
    _start_five_transition_coordinator(coordinator, monkeypatch)
    _checkpoint_after_batches(coordinator, batches=4, key=41)
    coordinator.close()

    restored = _five_transition_coordinator(tmp_path, local_batch_size=1, resume_step=41)
    _start_five_transition_coordinator(restored, monkeypatch)
    assert restored.num_batches == 5
    assert restored.sampling_spec().num_samples == 1
    issued = restored.issue()
    restored.acknowledge((issued.lease_id,))
    assert restored.epoch_complete
    restored.close()


def test_coordinator_rejects_restored_nonrepeating_plan_at_its_end(tmp_path, monkeypatch):
    coordinator = _five_transition_coordinator(tmp_path, local_batch_size=1, resume_step=None)
    _start_five_transition_coordinator(coordinator, monkeypatch)
    _checkpoint_after_batches(coordinator, batches=5, key=77)
    coordinator.close()

    restored = _five_transition_coordinator(tmp_path, local_batch_size=1, resume_step=77)
    with pytest.raises(ValueError, match="leaves no batches"):
        _start_five_transition_coordinator(restored, monkeypatch)
    restored.close()


def test_coordinator_exposes_padded_sampling_spec_and_checkpoint_state(tmp_path, monkeypatch):
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 1, 2, 3, 4)}},
        {(0,): (0,)},
        **_materialization_inputs(),
        max_transitions_per_fragment=2,
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=0)
    coordinator = rolling_fragment_coordinator.RollingFragmentPlanCoordinator(
        catalog=catalog,
        plan=plan,
        process_index=0,
        local_batch_size=4,
        cache_root=str(tmp_path / "cache"),
        checkpoint_dir=epath.Path(tmp_path / "checkpoints"),
        thresholds=rolling_fragment_cache.CacheThresholds(
            low_transitions=2,
            target_transitions=4,
            high_bytes=10**9,
            emergency_transitions=1,
            mandatory_free_bytes=0,
        ),
        sampler_seed=0,
    )
    _stub_fragment_store(coordinator, monkeypatch)
    coordinator.start(startup_timeout_seconds=5)
    spec = coordinator.sampling_spec()
    issued = spec.lease_source.issue()
    spec.lease_source.acknowledge((issued.lease_id,))
    coordinator.save_checkpoint_state(3)
    coordinator.commit_checkpoint_state(3)

    assert spec.num_samples == 4
    assert coordinator.num_batches == 1
    assert rolling_fragment_coordinator.rolling_fragment_checkpoint.state_path(
        epath.Path(tmp_path / "checkpoints"),
        step=3,
        process_index=0,
    ).exists()
    coordinator.close()


def test_host_start_frames_include_only_assigned_fragments():
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 1, 2, 3, 4)}},
        {(0,): (0,)},
        **_materialization_inputs(),
        max_transitions_per_fragment=2,
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=2, seed=0, epoch=0)
    host = plan.hosts[0]

    starts_by_source = rolling_fragment_coordinator._host_start_frames_by_source(catalog, host.fragment_ids)
    assigned_fragments = rolling_fragment_plan.fragment_by_id(catalog)
    expected = tuple(
        sorted(start for fragment_id in host.fragment_ids for start in assigned_fragments[fragment_id].start_frames)
    )

    assert starts_by_source == {(0,): expected}
    assert len(expected) == host.num_transitions
    assert set(expected) < set(rolling_fragment_plan.start_frames_by_source(catalog)[(0,)])


def test_coordinator_accepts_host_runtime_bundle(tmp_path):
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 1, 2, 3, 4)}},
        {(0,): (0,)},
        **_materialization_inputs(),
        max_transitions_per_fragment=2,
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=2, seed=0, epoch=0)
    bundle = rolling_fragment_plan.build_host_runtime_bundles(catalog, plan)[1]
    runtime_catalog = bundle.runtime_catalog()

    coordinator = rolling_fragment_coordinator.RollingFragmentPlanCoordinator(
        catalog=runtime_catalog,
        plan=bundle,
        process_index=1,
        local_batch_size=1,
        cache_root=str(tmp_path / "cache"),
        checkpoint_dir=epath.Path(tmp_path / "checkpoints"),
        thresholds=rolling_fragment_cache.CacheThresholds(1, 2, 10**9, 0, 0),
        sampler_seed=0,
    )

    assert coordinator.total_transitions == catalog.total_transitions
    assert coordinator.host_transitions == bundle.local_total_transitions
    assert coordinator.num_batches == bundle.minimum_host_transitions
    coordinator.close()


def test_checkpoint_commit_reconciles_the_exact_saved_frontier(tmp_path, monkeypatch):
    plan, coordinator = _two_transition_coordinator(tmp_path)
    fragment_id = plan.hosts[0].fragment_ids[0]
    coordinator._sampler.mark_next_fragment_ready(fragment_id)
    coordinator._sampler.advance_frontier()
    issued = coordinator._sampler.sample()
    coordinator._sampler.acknowledge((issued.lease_id,))
    coordinator.save_checkpoint_state(7)
    evicted = []
    checkpoint_committed = []
    monkeypatch.setattr(coordinator._runtime, "evict_consumed", evicted.append)
    monkeypatch.setattr(coordinator._runtime, "checkpoint_committed", lambda: checkpoint_committed.append(True))

    assert coordinator._sampler.required_transition_indices(fragment_id) == frozenset({0, 1})
    coordinator.commit_checkpoint_state(7)

    remaining = coordinator._sampler.snapshot()["remaining_by_fragment"]
    assert isinstance(remaining, dict)
    assert coordinator._sampler.required_transition_indices(fragment_id) == frozenset(remaining[fragment_id])
    # The fragment still holds a remaining transition, so it stays staged.
    assert evicted == []
    assert checkpoint_committed == [True]


def test_checkpoint_abort_discards_only_the_pending_frontier(tmp_path, monkeypatch):
    plan, coordinator = _two_transition_coordinator(tmp_path)
    fragment_id = plan.hosts[0].fragment_ids[0]
    coordinator._sampler.mark_next_fragment_ready(fragment_id)
    coordinator._sampler.advance_frontier()
    frontier_before = coordinator._sampler.required_transition_indices(fragment_id)
    coordinator.save_checkpoint_state(7)
    evicted = []
    monkeypatch.setattr(coordinator._runtime, "evict_consumed", evicted.append)
    sidecar = rolling_fragment_coordinator.rolling_fragment_checkpoint.state_path(
        epath.Path(tmp_path / "checkpoints"),
        step=7,
        process_index=0,
    )

    coordinator.abort_checkpoint_state(7)

    assert coordinator._sampler.required_transition_indices(fragment_id) == frontier_before
    # The fragment still holds a remaining transition, so it stays staged.
    assert evicted == []
    assert not sidecar.exists()
    with pytest.raises(RuntimeError, match="not prepared for commit"):
        coordinator.commit_checkpoint_state(7)
    with pytest.raises(RuntimeError, match="not prepared for abort"):
        coordinator.abort_checkpoint_state(7)


def test_a_failed_sidecar_write_releases_its_pin(tmp_path, monkeypatch):
    plan, coordinator = _two_transition_coordinator(tmp_path)
    fragment_id = plan.hosts[0].fragment_ids[0]
    coordinator._sampler.mark_next_fragment_ready(fragment_id)
    evicted = []
    monkeypatch.setattr(coordinator._runtime, "evict_consumed", evicted.append)
    real_save_process_state = rolling_fragment_coordinator.rolling_fragment_checkpoint.save_process_state

    def failing_save_process_state(*args, **kwargs):
        raise OSError("sidecar write failed")

    monkeypatch.setattr(
        rolling_fragment_coordinator.rolling_fragment_checkpoint, "save_process_state", failing_save_process_state
    )
    with pytest.raises(OSError, match="sidecar write failed"):
        coordinator.save_checkpoint_state(7)

    # The fragment still holds a remaining transition, so it stays staged.
    assert evicted == []
    with pytest.raises(RuntimeError, match="not prepared for commit"):
        coordinator.commit_checkpoint_state(7)
    monkeypatch.setattr(
        rolling_fragment_coordinator.rolling_fragment_checkpoint, "save_process_state", real_save_process_state
    )
    # A leaked pin would make this retry fail with "already holds a pending pin".
    coordinator.save_checkpoint_state(7)
    coordinator.commit_checkpoint_state(7)


def test_committed_checkpoint_state_can_be_deleted_once_superseded(tmp_path):
    _, coordinator = _two_transition_coordinator(tmp_path)
    checkpoint_dir = epath.Path(tmp_path / "checkpoints")
    for step in (3, 7):
        coordinator.save_checkpoint_state(step)
        coordinator.commit_checkpoint_state(step)
    coordinator.save_checkpoint_state(11)

    with pytest.raises(RuntimeError, match="still awaiting commit"):
        coordinator.delete_committed_checkpoint_state(11)
    coordinator.delete_committed_checkpoint_state(3)

    def sidecar(step):
        return rolling_fragment_coordinator.rolling_fragment_checkpoint.state_path(
            checkpoint_dir, step=step, process_index=0
        )

    assert not sidecar(3).exists()
    assert sidecar(7).exists()
    assert sidecar(11).exists()


def test_fresh_coordinator_start_clears_only_uncheckpointed_fragment_state(tmp_path, monkeypatch):
    _, coordinator = _two_transition_coordinator(tmp_path)
    coordinator._layout.initialize()
    stale_ready = coordinator._layout.ready / "stale"
    stale_ready.mkdir()
    stale_incoming = coordinator._layout.incoming / "stale"
    stale_incoming.write_text("partial")
    resident = coordinator._layout.resident / "reusable"
    resident.write_text("keep")
    evicted = []

    def evict(fragment_id):
        evicted.append(fragment_id)
        coordinator._layout.evict(fragment_id)

    monkeypatch.setattr(coordinator._store, "evict", evict)
    monkeypatch.setattr(coordinator._store, "initialize", coordinator._layout.initialize)
    monkeypatch.setattr(coordinator._runtime, "start", lambda: None)
    monkeypatch.setattr(coordinator._runtime, "wait_for_startup", lambda *, timeout_seconds: None)

    coordinator.start()

    assert not any(coordinator._layout.ready.iterdir())
    assert not any(coordinator._layout.incoming.iterdir())
    assert resident.read_text() == "keep"
    assert evicted == ["stale"]


def test_resumed_coordinator_starts_from_safe_pool_below_target_without_changing_sequence(tmp_path, monkeypatch):
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: tuple(range(12))}},
        {(0,): (0,)},
        **_materialization_inputs(),
        max_transitions_per_fragment=4,
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=0)
    host_plan = plan.hosts[0]
    thresholds = rolling_fragment_cache.CacheThresholds(4, 8, 10**9, 2, 0)
    checkpoint_sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, host_plan, seed=5)
    for fragment_id in host_plan.fragment_ids[:2]:
        checkpoint_sampler.mark_next_fragment_ready(fragment_id)
    assert checkpoint_sampler.update_refill_cycle(8, thresholds) is False
    consumed = checkpoint_sampler.sample()
    checkpoint_sampler.acknowledge((consumed.lease_id,))
    checkpoint_dir = epath.Path(tmp_path / "checkpoints")
    rolling_fragment_coordinator.rolling_fragment_checkpoint.save_process_state(
        checkpoint_dir,
        step=4,
        process_index=0,
        plan=plan,
        sampler_state=checkpoint_sampler.snapshot(),
    )
    checkpoint_state = rolling_fragment_coordinator.rolling_fragment_checkpoint.load_process_state(
        checkpoint_dir,
        step=4,
        process_index=0,
        plan=plan,
    )
    expected_sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, host_plan, seed=999)
    expected_sampler.restore(checkpoint_state)
    expected = expected_sampler.sample()

    coordinator = rolling_fragment_coordinator.RollingFragmentPlanCoordinator(
        catalog=catalog,
        plan=plan,
        process_index=0,
        local_batch_size=1,
        cache_root=str(tmp_path / "cache"),
        checkpoint_dir=checkpoint_dir,
        thresholds=thresholds,
        sampler_seed=0,
        resume_step=4,
    )
    coordinator._layout.initialize()
    for fragment_id in host_plan.fragment_ids[:2]:
        ready = coordinator._layout.ready_path(fragment_id)
        ready.mkdir()
        (ready / "manifest.json").write_text("{}")
    monkeypatch.setattr(coordinator._store, "initialize", coordinator._layout.initialize)
    monkeypatch.setattr(coordinator._store, "is_staged", lambda _fragment_id: True)
    monkeypatch.setattr(coordinator._store, "prepare_transition", lambda _transition: None)
    monkeypatch.setattr(
        coordinator._store,
        "materialize",
        lambda fragment_id: pytest.fail(f"Unexpected refill of {fragment_id}"),
    )

    coordinator.start(startup_timeout_seconds=0.1)
    actual = coordinator._sampler.sample()
    coordinator.close()

    assert coordinator._sampler.metrics().ready_transitions == 6
    assert (actual.fragment_id, actual.source_id, actual.episode_position, actual.start_frame) == (
        expected.fragment_id,
        expected.source_id,
        expected.episode_position,
        expected.start_frame,
    )


def test_abort_preserves_an_exact_sidecar_reused_after_process_crash(tmp_path):
    _, crashed_coordinator = _two_transition_coordinator(tmp_path)
    crashed_coordinator.save_checkpoint_state(7)
    sidecar = rolling_fragment_coordinator.rolling_fragment_checkpoint.state_path(
        epath.Path(tmp_path / "checkpoints"),
        step=7,
        process_index=0,
    )

    # The restarted process reaches the same sampler state and rewrites the same sidecar, which it does not own.
    _, restarted_coordinator = _two_transition_coordinator(tmp_path)
    restarted_coordinator.save_checkpoint_state(7)
    restarted_coordinator.abort_checkpoint_state(7)

    assert sidecar.exists()


def test_host_start_frames_list_an_upsampled_start_once():
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 1, 2, 3, 4)}},
        {(0,): (0,)},
        **_materialization_inputs(),
        extra_copy_starts_by_source_episode={(0,): {0: (1, 2)}},
        num_extra_copies=2,
    )
    all_fragment_ids = tuple(fragment.fragment_id for fragment in catalog.fragments)

    assert rolling_fragment_coordinator._host_start_frames_by_source(catalog, all_fragment_ids) == {
        (0,): (0, 1, 2, 3, 4)
    }


def _epoch_coordinator(tmp_path, monkeypatch, *, epoch, process_index, resume_step=None):
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: tuple(range(16))}},
        {(0,): (0,)},
        **_materialization_inputs(),
        max_transitions_per_fragment=2,
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=2, seed=11, epoch=epoch)
    coordinator = rolling_fragment_coordinator.RollingFragmentPlanCoordinator(
        catalog=catalog,
        plan=plan,
        process_index=process_index,
        local_batch_size=2,
        cache_root=str(tmp_path / "cache"),
        checkpoint_dir=epath.Path(tmp_path / "checkpoints"),
        thresholds=rolling_fragment_cache.CacheThresholds(
            low_transitions=100,
            target_transitions=100,
            high_bytes=10**9,
            emergency_transitions=0,
            mandatory_free_bytes=0,
        ),
        sampler_seed=epoch,
        resume_step=resume_step,
        replay_prefetched=True,
    )
    _stub_fragment_store(coordinator, monkeypatch)
    coordinator.start(startup_timeout_seconds=5)
    return coordinator


@pytest.mark.parametrize("checkpoint_batch", [0, 3, 4])
def test_repeated_epoch_coordinator_resume_at_and_around_boundary(tmp_path, monkeypatch, checkpoint_batch):
    for epoch in range(3):
        covered = []
        for process_index in range(2):
            run_root = tmp_path / f"epoch-{epoch}"
            coordinator = _epoch_coordinator(run_root, monkeypatch, epoch=epoch, process_index=process_index)
            coordinator.validate_training_length(num_train_steps=200000, require_full_epoch=False, repeat_epochs=True)
            before = []
            for _ in range(checkpoint_batch):
                batch = [coordinator.issue() for _ in range(2)]
                before.extend(item.start_frame for item in batch)
                coordinator.acknowledge(tuple(item.lease_id for item in batch))
            pending = [] if coordinator.epoch_complete else [coordinator.issue() for _ in range(2)]
            coordinator.save_checkpoint_state(epoch * 4 + checkpoint_batch)
            with pytest.raises(RuntimeError, match="uncommitted checkpoint"):
                coordinator.close()
            coordinator.commit_checkpoint_state(epoch * 4 + checkpoint_batch)
            expected = [item.start_frame for item in pending]
            if pending:
                coordinator.acknowledge(tuple(item.lease_id for item in pending))
            while not coordinator.epoch_complete:
                batch = [coordinator.issue() for _ in range(2)]
                expected.extend(item.start_frame for item in batch)
                coordinator.acknowledge(tuple(item.lease_id for item in batch))
            coordinator.close()
            restored = _epoch_coordinator(
                run_root,
                monkeypatch,
                epoch=epoch,
                process_index=process_index,
                resume_step=epoch * 4 + checkpoint_batch,
            )
            assert restored.epoch_complete == (checkpoint_batch == 4)
            if not restored.epoch_complete:
                assert restored.sampling_spec().num_samples == (4 - checkpoint_batch) * 2
            actual = []
            while not restored.epoch_complete:
                batch = [restored.issue() for _ in range(2)]
                actual.extend(item.start_frame for item in batch)
                restored.acknowledge(tuple(item.lease_id for item in batch))
            assert actual == expected
            covered.extend(before + actual)
            restored.close()
        assert sorted(covered) == list(range(16))


def test_pending_checkpoint_is_finished_before_the_epoch_rolls_over(tmp_path, monkeypatch):
    """Mirrors the trainer: save, finish the pending save at the epoch boundary, roll over, save again."""
    submitted_steps = []

    class _Manager:
        def should_save(self, step):
            return True

        def save(self, step, items, *, custom_metadata=None):
            submitted_steps.append(step)
            return True

        def wait_until_finished(self):
            pass

    class _FakeDataConfig:
        norm_stats = None
        asset_id = None

    class _FakeLoader:
        def data_config(self):
            return _FakeDataConfig()

    monkeypatch.setattr(_checkpoints, "_split_params", lambda state: (state, {}))
    manager = _Manager()

    def submit_checkpoint(coordinator, step):
        assert _checkpoints.save_state(manager, object(), _FakeLoader(), step, coordinator)
        return step

    coordinator = _epoch_coordinator(tmp_path / "epoch-0", monkeypatch, epoch=0, process_index=0)
    for _ in range(2):
        batch = [coordinator.issue() for _ in range(2)]
        coordinator.acknowledge(tuple(item.lease_id for item in batch))
    pending_checkpoint_step = submit_checkpoint(coordinator, 2)
    while not coordinator.epoch_complete:
        batch = [coordinator.issue() for _ in range(2)]
        coordinator.acknowledge(tuple(item.lease_id for item in batch))

    with pytest.raises(RuntimeError, match="uncommitted checkpoint"):
        coordinator.close()
    _checkpoints.finish_training_state(manager, step=pending_checkpoint_step, rolling_fragment_coordinator=coordinator)
    coordinator.close()

    next_coordinator = _epoch_coordinator(tmp_path / "epoch-1", monkeypatch, epoch=1, process_index=0)
    batch = [next_coordinator.issue() for _ in range(2)]
    next_coordinator.acknowledge(tuple(item.lease_id for item in batch))
    pending_checkpoint_step = submit_checkpoint(next_coordinator, 5)
    _checkpoints.finish_training_state(
        manager, step=pending_checkpoint_step, rolling_fragment_coordinator=next_coordinator
    )
    while not next_coordinator.epoch_complete:
        batch = [next_coordinator.issue() for _ in range(2)]
        next_coordinator.acknowledge(tuple(item.lease_id for item in batch))
    next_coordinator.close()
    assert submitted_steps == [2, 5]
