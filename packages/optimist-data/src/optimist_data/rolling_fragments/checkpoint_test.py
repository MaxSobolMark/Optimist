import json

from etils import epath
import pytest

from optimist_core import gcs_download
from optimist_data.rolling_fragments import cache as rolling_fragment_cache
from optimist_data.rolling_fragments import checkpoint as rolling_fragment_checkpoint
from optimist_data.rolling_fragments import plan as rolling_fragment_plan


def _state():
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    parquet_object = gcs_download.GcsObjectRef("bucket", "repo/data.parquet", 10, 1)
    video_object = gcs_download.GcsObjectRef("bucket", "repo/video.mp4", 10, 1)
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 1)}},
        {(0,): (0,)},
        payload_objects_by_source_episode={(0,): {0: (parquet_object, video_object)}},
        observation_by_source_episode={
            (0,): {
                0: rolling_fragment_plan.ObservationFrameSource(
                    view_key="observation",
                    video_object=video_object,
                    parquet_object=parquet_object,
                    episode_field_index=0,
                    from_timestamp=0.0,
                    episode_length=None,
                )
            }
        },
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=0)
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan.hosts[0], seed=0)
    sampler.mark_next_fragment_ready(plan.hosts[0].fragment_ids[0])
    sampler.sample()
    return catalog, plan, sampler


def test_checkpoint_state_round_trip_requeues_prefetch(tmp_path):
    catalog, plan, sampler = _state()
    checkpoint_dir = epath.Path(tmp_path)
    saved_state = rolling_fragment_checkpoint.save_process_state(
        checkpoint_dir,
        step=7,
        process_index=0,
        plan=plan,
        sampler_state=sampler.snapshot(),
    )
    state = rolling_fragment_checkpoint.load_process_state(
        checkpoint_dir,
        step=7,
        process_index=0,
        plan=plan,
    )
    restored = rolling_fragment_cache.ReadyPoolSampler(catalog, plan.hosts[0], seed=99)
    restored.restore(state)

    assert saved_state.sampler_state == state
    assert saved_state.owns_sidecar
    assert restored.metrics().ready_transitions == catalog.total_transitions


def test_checkpoint_state_rejects_different_epoch_plan(tmp_path):
    catalog, plan, sampler = _state()
    checkpoint_dir = epath.Path(tmp_path)
    rolling_fragment_checkpoint.save_process_state(
        checkpoint_dir,
        step=7,
        process_index=0,
        plan=plan,
        sampler_state=sampler.snapshot(),
    )
    changed = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=1)

    with pytest.raises(ValueError, match="does not match"):
        rolling_fragment_checkpoint.load_process_state(
            checkpoint_dir,
            step=7,
            process_index=0,
            plan=changed,
        )


def test_checkpoint_state_reuses_an_exact_existing_process_sidecar_after_a_crash(tmp_path):
    _catalog, plan, sampler = _state()
    checkpoint_dir = epath.Path(tmp_path)
    first = rolling_fragment_checkpoint.save_process_state(
        checkpoint_dir,
        step=7,
        process_index=0,
        plan=plan,
        sampler_state=sampler.snapshot(),
    )

    replayed = rolling_fragment_checkpoint.save_process_state(
        checkpoint_dir,
        step=7,
        process_index=0,
        plan=plan,
        sampler_state=sampler.snapshot(),
    )

    assert first.owns_sidecar
    assert not replayed.owns_sidecar
    assert replayed.sampler_state == first.sampler_state


def test_checkpoint_state_refuses_a_mismatched_existing_process_sidecar(tmp_path):
    _catalog, plan, sampler = _state()
    checkpoint_dir = epath.Path(tmp_path)
    rolling_fragment_checkpoint.save_process_state(
        checkpoint_dir,
        step=7,
        process_index=0,
        plan=plan,
        sampler_state=sampler.snapshot(),
    )
    sampler.sample()

    with pytest.raises(FileExistsError, match="different contents"):
        rolling_fragment_checkpoint.save_process_state(
            checkpoint_dir,
            step=7,
            process_index=0,
            plan=plan,
            sampler_state=sampler.snapshot(),
        )


def test_checkpoint_state_rejects_valid_json_content_mutation(tmp_path):
    _catalog, plan, sampler = _state()
    checkpoint_dir = epath.Path(tmp_path)
    rolling_fragment_checkpoint.save_process_state(
        checkpoint_dir,
        step=7,
        process_index=0,
        plan=plan,
        sampler_state=sampler.snapshot(),
    )
    path = rolling_fragment_checkpoint.state_path(checkpoint_dir, step=7, process_index=0)
    payload = json.loads(path.read_text())
    payload["sampler"]["stream_cursor"] = 0
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="checksum mismatch"):
        rolling_fragment_checkpoint.load_process_state(
            checkpoint_dir,
            step=7,
            process_index=0,
            plan=plan,
        )


def test_nonlocal_checkpoint_state_does_not_use_posix_fsync(tmp_path, monkeypatch):
    _catalog, plan, sampler = _state()
    destination = epath.Path(tmp_path / "remote-state.json")
    monkeypatch.setattr(
        rolling_fragment_checkpoint,
        "state_path",
        lambda _checkpoint_dir, *, step, process_index: destination,
    )
    monkeypatch.setattr(type(destination), "as_uri", lambda _self: "gs://bucket/remote-state.json")
    monkeypatch.setattr(
        rolling_fragment_checkpoint.os,
        "fsync",
        lambda _descriptor: pytest.fail("nonlocal persistence must not call os.fsync"),
    )
    monkeypatch.setattr(
        rolling_fragment_checkpoint.os,
        "open",
        lambda *_args, **_kwargs: pytest.fail("nonlocal persistence must not call os.open"),
    )

    rolling_fragment_checkpoint.save_process_state(
        epath.Path("gs://bucket/checkpoints"),
        step=7,
        process_index=0,
        plan=plan,
        sampler_state=sampler.snapshot(),
    )

    assert destination.exists()
    rolling_fragment_checkpoint.delete_process_state(
        epath.Path("gs://bucket/checkpoints"),
        step=7,
        process_index=0,
    )
    assert not destination.exists()


def test_epoch_lookup_checks_integrity_before_selecting_resume_plan(tmp_path):
    catalog, _, _ = _state()
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=3)
    sampler = rolling_fragment_cache.ReadyPoolSampler(catalog, plan.hosts[0], seed=3, replay_prefetched=True)
    checkpoint_dir = epath.Path(tmp_path)
    rolling_fragment_checkpoint.save_process_state(
        checkpoint_dir, step=19, process_index=0, plan=plan, sampler_state=sampler.snapshot()
    )
    assert rolling_fragment_checkpoint.load_process_epoch(checkpoint_dir, step=19, process_index=0) == 3
    path = rolling_fragment_checkpoint.state_path(checkpoint_dir, step=19, process_index=0)
    payload = json.loads(path.read_text())
    payload["epoch"] = 4
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        rolling_fragment_checkpoint.load_process_epoch(checkpoint_dir, step=19, process_index=0)
