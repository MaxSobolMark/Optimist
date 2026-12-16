import concurrent.futures
import itertools
import queue
import threading
import types

import jax
import ml_dtypes
import numpy as np
import pytest

import optimist.video_prediction.joint.config as _joint_config
from optimist_data import latent_queue as _latent_queue


def _arrays(num_samples: int, *, first_sample_id: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(first_sample_id)
    return {
        "video_latents": rng.standard_normal((num_samples, 4, 2, 3, 3)).astype(ml_dtypes.bfloat16),
        "video_latents_is_pad": rng.random((num_samples, 2)) < 0.5,
        "actions": rng.standard_normal((num_samples, 5, 3)).astype(np.float32),
        "sample_id": np.arange(first_sample_id, first_sample_id + num_samples, dtype=np.int32),
    }


def _metadata(num_steps: int, samples_per_step: int, fingerprint: str = "encoding-a") -> dict:
    return {"encoding_fingerprint": fingerprint, "samples_per_step": samples_per_step, "num_steps": num_steps}


def _config(tmp_path, **overrides) -> _latent_queue.LatentQueueConfig:
    settings = {
        "root": str(tmp_path),
        "num_consumer_hosts": 2,
        "steps_per_bundle": 2,
        "max_pending_bundles_per_host": 1,
        "min_poll_seconds": 0.01,
        "max_poll_seconds": 0.05,
    }
    return _latent_queue.LatentQueueConfig(**{**settings, **overrides})


def _loader(
    config,
    *,
    host_index: int = 0,
    fingerprint: str = "encoding-a",
    state_history_contract=None,
    normalization_scheme: str = "zscore",
    durable: bool = False,
    resume_cursor=None,
    recover_initial: bool = False,
) -> _latent_queue.LatentQueueDataLoader:
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("batch",))
    return _latent_queue.LatentQueueDataLoader(
        config,
        data_config=None,
        sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch")),
        local_batch_size=2,
        encoding_fingerprint=fingerprint,
        host_index=host_index,
        state_history_contract=state_history_contract,
        normalization_scheme=normalization_scheme,
        durable=durable,
        resume_cursor=resume_cursor,
        recover_initial=recover_initial,
    )


def _write_bundle(storage, name: str, *, first_sample_id: int, fingerprint: str = "encoding-a") -> None:
    storage.write(
        name, _latent_queue.encode_bundle(_arrays(4, first_sample_id=first_sample_id), _metadata(2, 2, fingerprint))
    )


def test_bundle_round_trip_preserves_arrays_and_metadata():
    arrays = _arrays(6)
    decoded, metadata = _latent_queue.decode_bundle(_latent_queue.encode_bundle(arrays, {"num_steps": 3, "note": "x"}))

    assert metadata == {"num_steps": 3, "note": "x"}
    assert decoded.keys() == arrays.keys()
    for key, array in arrays.items():
        assert decoded[key].dtype == array.dtype
        np.testing.assert_array_equal(decoded[key], array)


def test_bundle_rejects_arrays_without_a_shared_sample_axis():
    arrays = {"a": np.zeros((4, 2)), "b": np.zeros((3, 2))}
    with pytest.raises(ValueError, match="share their leading sample axis"):
        _latent_queue.encode_bundle(arrays, {})


def test_writer_fills_the_least_loaded_host_first(tmp_path):
    writer = _latent_queue.LatentBundleWriter(_config(tmp_path, max_pending_bundles_per_host=2), "producer_a")

    names = [writer.write(_arrays(4), _metadata(2, 2)) for _ in range(4)]

    hosts = [name.split("/")[0] for name in names]
    assert sorted(hosts[:2]) == ["host-00000", "host-00001"]
    assert hosts[2:] == hosts[:2]
    assert all(name.endswith(".ticket") and "-producer_a-" in name for name in names)


def test_prefill_keeps_each_hosts_bundles_together_even_if_other_hosts_are_empty(tmp_path):
    config = _config(tmp_path, max_pending_bundles_per_host=3)
    storage = _latent_queue.open_storage(config)
    for host in (1, 0):
        writer = _latent_queue.LatentBundleWriter(config, f"test.host{host}", target_host=host)
        for step in range(3):
            writer.write(_arrays(4, first_sample_id=100 * host + step * 4), _metadata(2, 2))
        tickets = storage.list_names(f"host-{host:05d}/")
        assert len(tickets) == 3
        for step, ticket in enumerate(tickets):
            arrays, metadata = _latent_queue.decode_bundle(storage.read(_latent_queue.payload_name(ticket)))
            assert metadata["producer_id"] == f"test.host{host}"
            assert arrays["sample_id"][0] == 100 * host + step * 4


@pytest.mark.parametrize("host", [-1, 2, False, 0.5])
def test_prefill_rejects_invalid_target_hosts(tmp_path, host):
    with pytest.raises(ValueError, match="target_host"):
        _latent_queue.LatentBundleWriter(_config(tmp_path), "test", target_host=host)


def test_prefill_never_spills_into_another_hosts_queue_or_waits_for_a_trainer(tmp_path, monkeypatch):
    monkeypatch.setattr(_latent_queue.time, "sleep", lambda _: pytest.fail("prefill cannot wait for a trainer"))
    config = _config(tmp_path)
    writer = _latent_queue.LatentBundleWriter(config, "first", target_host=0)
    ticket = writer.write(_arrays(4), _metadata(2, 2))
    with pytest.raises(ValueError, match="capacity"):
        writer.write(_arrays(4), _metadata(2, 2))
    with pytest.raises(ValueError, match="fresh queue"):
        _latent_queue.LatentBundleWriter(config, "other", target_host=0).write(_arrays(4), _metadata(2, 2))
    assert _latent_queue.open_storage(config).list_names("host-") == [ticket]


def test_producers_listing_the_same_empty_queue_pick_different_hosts(tmp_path):
    """Producers that start together all see an empty queue; breaking that tie by host index would
    send every first bundle to host 0 and starve the other trainer hosts."""
    first_hosts = []
    for producer_index in range(16):
        empty_queue = _config(tmp_path / f"queue_{producer_index}", num_consumer_hosts=64)
        writer = _latent_queue.LatentBundleWriter(empty_queue, f"producer{producer_index}")
        first_hosts.append(writer.write(_arrays(4), _metadata(2, 2)).split("/")[0])

    assert len(set(first_hosts)) >= 12


def test_writer_waits_while_every_host_is_full(tmp_path, monkeypatch):
    writer = _latent_queue.LatentBundleWriter(_config(tmp_path), "producer_a")
    first_name = writer.write(_arrays(4), _metadata(2, 2))
    writer.write(_arrays(4), _metadata(2, 2))
    sleeps = []

    def consume_first_bundle_while_waiting(seconds: float) -> None:
        sleeps.append(seconds)
        (tmp_path / first_name).unlink()

    monkeypatch.setattr(_latent_queue.time, "sleep", consume_first_bundle_while_waiting)
    third_name = writer.write(_arrays(4), _metadata(2, 2))

    assert len(sleeps) == 1
    assert third_name.startswith("host-00000/")


def test_writer_rejects_producer_ids_that_would_break_bundle_names(tmp_path):
    with pytest.raises(ValueError, match="producer_id"):
        _latent_queue.LatentBundleWriter(_config(tmp_path), "pod-a")


def test_only_a_blocked_consumer_warns_about_starvation(tmp_path, monkeypatch, caplog):
    storage = _latent_queue.LocalBundleStorage(str(tmp_path))
    clock = itertools.count(0, 65)
    monkeypatch.setattr(_latent_queue, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    polled = threading.Event()
    original_list = _latent_queue.LocalBundleStorage.list_names
    polls = 0

    def observe(storage, prefix):
        nonlocal polls
        if prefix.startswith("host-"):
            polls += 1
            if polls >= 3:
                polled.set()
        return original_list(storage, prefix)

    monkeypatch.setattr(_latent_queue.LocalBundleStorage, "list_names", observe)
    loader = _loader(_config(tmp_path))
    try:
        assert polled.wait(timeout=5)
        assert not [r for r in caplog.records if r.pathname == _latent_queue.__file__]
        get = loader._ready.get

        def delay_first_bundle(*, timeout):
            monkeypatch.setattr(loader._ready, "get", get)
            _write_bundle(storage, "host-00000/ready.bundle", first_sample_id=4)
            raise queue.Empty

        monkeypatch.setattr(loader._ready, "get", delay_first_bundle)
        assert next(iter(loader))["sample_id"].tolist() == [4, 5]
        assert "Host 0 has waited 65 s" in caplog.text
    finally:
        loader.close()


def test_loader_yields_bundles_in_order_and_deletes_each_after_its_last_batch(tmp_path):
    storage = _latent_queue.LocalBundleStorage(str(tmp_path))
    _write_bundle(storage, "host-00000/00000000000000000001-p-00000000.bundle", first_sample_id=0)
    _write_bundle(storage, "host-00000/00000000000000000002-p-00000001.bundle", first_sample_id=4)
    _write_bundle(storage, "host-00001/00000000000000000003-p-00000002.bundle", first_sample_id=100)
    loader = _loader(_config(tmp_path))
    batches = iter(loader)

    sample_ids = []
    for _ in range(3):
        sample_ids.extend(np.asarray(next(batches)["sample_id"]).tolist())
        loader.acknowledge_consumed_batch()
    loader.close()

    assert sample_ids == [0, 1, 2, 3, 4, 5]
    # The first bundle's last batch was acknowledged; the second is still in progress; host 1's is untouched.
    assert storage.list_names("host-") == [
        "host-00000/00000000000000000002-p-00000001.bundle",
        "host-00001/00000000000000000003-p-00000002.bundle",
    ]


def test_a_loader_on_kept_storage_reads_the_same_batches_on_every_start(tmp_path):
    storage = _latent_queue.LocalBundleStorage(str(tmp_path))
    _write_bundle(storage, "host-00000/00000000000000000001-p-00000000.bundle", first_sample_id=0)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("batch",))

    def first_two_batches() -> list[int]:
        loader = _latent_queue.LatentQueueDataLoader(
            _config(tmp_path),
            data_config=None,
            sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch")),
            local_batch_size=2,
            encoding_fingerprint="encoding-a",
            storage=_latent_queue.KeepingBundleStorage(storage),
            host_index=0,
        )
        sample_ids = []
        for batch in loader:
            sample_ids.extend(np.asarray(batch["sample_id"]).tolist())
            loader.acknowledge_consumed_batch()
            if len(sample_ids) == 4:
                break
        loader.close()
        return sample_ids

    assert first_two_batches() == [0, 1, 2, 3]
    assert first_two_batches() == [0, 1, 2, 3]
    assert storage.list_names("host-") == ["host-00000/00000000000000000001-p-00000000.bundle"]


def test_kept_storage_refuses_writes(tmp_path):
    kept = _latent_queue.KeepingBundleStorage(_latent_queue.LocalBundleStorage(str(tmp_path)))
    with pytest.raises(RuntimeError, match="read-only"):
        kept.write("host-00000/x.bundle", b"")


def test_a_deletion_failing_just_after_polling_is_still_reported_on_close(tmp_path, monkeypatch):
    storage = _latent_queue.LocalBundleStorage(str(tmp_path))
    storage.write("host-00000/last.bundle", _latent_queue.encode_bundle(_arrays(2), _metadata(1, 2)))
    loader = _loader(_config(tmp_path))
    deletion = concurrent.futures.Future()
    done = deletion.done

    def fail_after_poll() -> bool:
        # Force completion between observing the old deletion and scheduling the next one.
        was_done = done()
        if not was_done:
            deletion.set_exception(OSError("previous deletion failed"))
        return was_done

    monkeypatch.setattr(deletion, "done", fail_after_poll)
    next(iter(loader))
    loader._pending_deletions.append(deletion)
    loader.acknowledge_consumed_batch()
    if not done():
        deletion.set_exception(OSError("previous deletion failed"))
    with pytest.raises(OSError, match="previous deletion failed"):
        loader.close()


def test_loader_rereads_a_partially_consumed_bundle_after_a_restart(tmp_path):
    storage = _latent_queue.LocalBundleStorage(str(tmp_path))
    _write_bundle(storage, "host-00000/00000000000000000001-p-00000000.bundle", first_sample_id=0)
    first_run = _loader(_config(tmp_path))
    np.testing.assert_array_equal(np.asarray(next(iter(first_run))["sample_id"]), [0, 1])
    first_run.acknowledge_consumed_batch()
    first_run.close()

    second_run = _loader(_config(tmp_path))
    np.testing.assert_array_equal(np.asarray(next(iter(second_run))["sample_id"]), [0, 1])
    second_run.close()


def test_loader_rejects_bundles_from_another_encoding(tmp_path):
    storage = _latent_queue.LocalBundleStorage(str(tmp_path))
    _write_bundle(storage, "host-00000/00000000000000000001-p-00000000.bundle", first_sample_id=0, fingerprint="b")
    loader = _loader(_config(tmp_path))

    with pytest.raises(RuntimeError, match="fetching failed") as error:
        next(iter(loader))
    assert "encoded for 'b'" in str(error.value.__cause__)
    loader.close()


_GCS_QUEUE_ROOT = "gs://queue-bucket/latent_queues/run"


def _stub_gcs_bucket(monkeypatch, soft_delete_retention_seconds: str | None) -> None:
    """Make `queue-bucket` report the given soft-delete retention (no policy at all for `None`) and hold no bundles."""
    from google.cloud import storage

    class FakeClient:
        def get_bucket(self, bucket_name):
            bucket = storage.Bucket(self, bucket_name)
            if soft_delete_retention_seconds is not None:
                bucket._properties["softDeletePolicy"] = {"retentionDurationSeconds": soft_delete_retention_seconds}
            return bucket

        def list_blobs(self, *args, **kwargs):
            return []

    monkeypatch.setattr(storage, "Client", FakeClient)


@pytest.mark.parametrize(("soft_delete_retention_seconds", "accepted"), [(None, True), ("0", True), ("604800", False)])
def test_gcs_storage_rejects_buckets_with_soft_delete(monkeypatch, soft_delete_retention_seconds, accepted):
    _stub_gcs_bucket(monkeypatch, soft_delete_retention_seconds)
    if accepted:
        _latent_queue.GcsBundleStorage(_GCS_QUEUE_ROOT)
    else:
        with pytest.raises(ValueError, match="--clear-soft-delete"):
            _latent_queue.GcsBundleStorage(_GCS_QUEUE_ROOT)


def test_gcs_storage_accepts_a_soft_delete_bucket_when_the_caller_opts_in_and_logs_its_retention(monkeypatch, caplog):
    _stub_gcs_bucket(monkeypatch, "604800")

    with caplog.at_level("WARNING"):
        _latent_queue.GcsBundleStorage(_GCS_QUEUE_ROOT, allow_soft_delete_bucket=True)

    assert "gs://queue-bucket" in caplog.text
    assert "604800" in caplog.text


@pytest.mark.parametrize("soft_delete_retention_seconds", [None, "0"])
def test_gcs_storage_opt_in_is_silent_for_a_bucket_without_soft_delete(
    monkeypatch, caplog, soft_delete_retention_seconds
):
    _stub_gcs_bucket(monkeypatch, soft_delete_retention_seconds)

    with caplog.at_level("WARNING"):
        _latent_queue.GcsBundleStorage(_GCS_QUEUE_ROOT, allow_soft_delete_bucket=True)

    assert "soft delete" not in caplog.text


def _open_producer_queue(config: _latent_queue.LatentQueueConfig) -> None:
    _latent_queue.LatentBundleWriter(config, "producer_a")


def _open_trainer_queue(config: _latent_queue.LatentQueueConfig) -> None:
    _loader(config).close()


@pytest.mark.parametrize("open_queue", [_open_producer_queue, _open_trainer_queue], ids=["producer", "trainer"])
def test_producer_and_trainer_open_a_soft_delete_queue_only_when_its_config_allows_it(
    monkeypatch, tmp_path, open_queue
):
    _stub_gcs_bucket(monkeypatch, "604800")

    with pytest.raises(ValueError, match="allow_soft_delete_bucket"):
        open_queue(_config(tmp_path, root=_GCS_QUEUE_ROOT))
    open_queue(_config(tmp_path, root=_GCS_QUEUE_ROOT, allow_soft_delete_bucket=True))


def test_loader_requires_a_batch_acknowledgement_before_the_next_batch(tmp_path):
    storage = _latent_queue.LocalBundleStorage(str(tmp_path))
    _write_bundle(storage, "host-00000/00000000000000000001-p-00000000.bundle", first_sample_id=0)
    loader = _loader(_config(tmp_path))
    batches = iter(loader)
    next(batches)

    with pytest.raises(RuntimeError, match="acknowledged"):
        next(batches)
    loader.close()


_STATE_HISTORY_CONTRACT = _joint_config.StateHistoryLayout("legacy_by_lag", (0.1, 0.2)).data_contract()
_PAD_KEY = str(_STATE_HISTORY_CONTRACT["is_pad_key"])


def _history_bundle_arrays(
    *,
    num_lags: int = 2,
    with_history: bool = True,
    with_pad_mask: bool = True,
    pad_mask_shape: tuple[int, ...] = (4, 2),
    pad_mask_dtype: type = np.bool_,
) -> dict[str, np.ndarray]:
    arrays = _arrays(4)
    if with_history:
        arrays["state_history"] = np.random.default_rng(7).standard_normal((4, num_lags, 16)).astype(np.float32)
        if with_pad_mask:
            arrays[_PAD_KEY] = (np.random.default_rng(11).random(pad_mask_shape) < 0.5).astype(pad_mask_dtype)
    return arrays


def _write_through_the_writer(tmp_path, arrays, contract) -> None:
    """Upload one bundle with the real writer; the contract reaches the loader through the JSON bundle header."""
    metadata = _metadata(2, 2) if contract is None else {**_metadata(2, 2), "state_history_contract": contract}
    _latent_queue.LatentBundleWriter(_config(tmp_path, num_consumer_hosts=1), "producer_a").write(arrays, metadata)


def _first_batch(tmp_path, trainer_contract):
    loader = _loader(_config(tmp_path, num_consumer_hosts=1), state_history_contract=trainer_contract)
    try:
        return next(iter(loader))
    finally:
        loader.close()


def _assert_first_batch_is_rejected(tmp_path, trainer_contract, message: str) -> None:
    loader = _loader(_config(tmp_path, num_consumer_hosts=1), state_history_contract=trainer_contract)
    with pytest.raises(RuntimeError, match="fetching failed") as error:
        next(iter(loader))
    assert message in str(error.value.__cause__)
    loader.close()


def test_a_bundle_and_a_trainer_with_the_same_state_history_contract_agree(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(), _STATE_HISTORY_CONTRACT)

    batch = _first_batch(tmp_path, _STATE_HISTORY_CONTRACT)

    assert batch["state_history"].shape == (2, 2, 16)


def test_a_trainer_contract_built_with_tuples_matches_the_json_stamped_on_the_bundle(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(), _STATE_HISTORY_CONTRACT)

    batch = _first_batch(tmp_path, {**_STATE_HISTORY_CONTRACT, "lag_seconds": (0.1, 0.2)})

    assert batch["state_history"].shape == (2, 2, 16)


def test_a_bundle_and_a_trainer_that_both_lack_a_contract_agree(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(with_history=False), None)

    batch = _first_batch(tmp_path, None)

    assert "state_history" not in batch


def test_a_trainer_with_a_contract_rejects_a_bundle_without_one(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(), None)

    _assert_first_batch_is_rejected(tmp_path, _STATE_HISTORY_CONTRACT, "state-history contract")


def test_a_trainer_without_a_contract_rejects_a_bundle_that_has_one(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(), _STATE_HISTORY_CONTRACT)

    _assert_first_batch_is_rejected(tmp_path, None, "state-history contract")


def test_a_trainer_rejects_a_bundle_stamped_with_other_lags(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(), _STATE_HISTORY_CONTRACT)

    _assert_first_batch_is_rejected(
        tmp_path, {**_STATE_HISTORY_CONTRACT, "lag_seconds": [0.1, 0.3]}, "state-history contract"
    )


def _write_a_bundle_stamped_with(tmp_path, normalization_scheme: str | None) -> None:
    metadata = _metadata(2, 2)
    if normalization_scheme is not None:
        metadata["normalization_scheme"] = normalization_scheme
    _latent_queue.LatentBundleWriter(_config(tmp_path, num_consumer_hosts=1), "producer_a").write(_arrays(4), metadata)


@pytest.mark.parametrize(
    ("stamp", "trainer_scheme"), [(None, "zscore"), ("quantile", "quantile")], ids=["z-score", "quantile"]
)
def test_a_bundle_and_a_trainer_with_the_same_normalization_scheme_agree(tmp_path, stamp, trainer_scheme):
    _write_a_bundle_stamped_with(tmp_path, stamp)
    loader = _loader(_config(tmp_path, num_consumer_hosts=1), normalization_scheme=trainer_scheme)

    try:
        batch = next(iter(loader))
    finally:
        loader.close()

    assert batch["actions"].shape[0] == 2


@pytest.mark.parametrize(
    ("stamp", "trainer_scheme"), [(None, "quantile"), ("quantile", "zscore")], ids=["unstamped", "stamped"]
)
def test_a_trainer_rejects_a_bundle_of_the_other_normalization_scheme_both_ways(tmp_path, stamp, trainer_scheme):
    _write_a_bundle_stamped_with(tmp_path, stamp)
    loader = _loader(_config(tmp_path, num_consumer_hosts=1), normalization_scheme=trainer_scheme)

    with pytest.raises(RuntimeError, match="fetching failed") as error:
        next(iter(loader))

    assert "action normalization" in str(error.value.__cause__)
    loader.close()


def test_a_trainer_rejects_a_bundle_whose_state_history_does_not_match_its_contract(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(num_lags=3), _STATE_HISTORY_CONTRACT)

    _assert_first_batch_is_rejected(tmp_path, _STATE_HISTORY_CONTRACT, "state_history rows have shape")


def test_a_trainer_rejects_a_contract_bundle_without_a_state_history(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(with_history=False), _STATE_HISTORY_CONTRACT)

    _assert_first_batch_is_rejected(tmp_path, _STATE_HISTORY_CONTRACT, "has no state_history")


def test_the_contract_delivers_the_pad_mask_with_the_state_history(tmp_path):
    arrays = _history_bundle_arrays()
    _write_through_the_writer(tmp_path, arrays, _STATE_HISTORY_CONTRACT)

    batch = _first_batch(tmp_path, _STATE_HISTORY_CONTRACT)

    np.testing.assert_array_equal(np.asarray(batch[_PAD_KEY]), arrays[_PAD_KEY][:2])
    assert batch[_PAD_KEY].dtype == np.bool_


def test_a_bundle_without_the_pad_mask_is_rejected(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(with_pad_mask=False), _STATE_HISTORY_CONTRACT)

    _assert_first_batch_is_rejected(tmp_path, _STATE_HISTORY_CONTRACT, "state_history_is_pad is missing")


def test_a_bundle_with_a_pad_mask_of_the_wrong_shape_is_rejected(tmp_path):
    _write_through_the_writer(tmp_path, _history_bundle_arrays(pad_mask_shape=(4, 3)), _STATE_HISTORY_CONTRACT)
    _assert_first_batch_is_rejected(tmp_path, _STATE_HISTORY_CONTRACT, "rows of shape (2,)")


def test_a_bundle_with_a_non_bool_pad_mask_is_rejected(tmp_path):
    arrays = _history_bundle_arrays(pad_mask_dtype=np.float32)
    _write_through_the_writer(tmp_path, arrays, _STATE_HISTORY_CONTRACT)

    _assert_first_batch_is_rejected(tmp_path, _STATE_HISTORY_CONTRACT, "must be a bool array")


def test_checkpoint_replays_the_partial_bundle_then_later_claims_before_new_arrivals(tmp_path, monkeypatch):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    writer = _latent_queue.LatentBundleWriter(config, "producer")
    first = writer.write(_arrays(4), _metadata(2, 2))
    trainer = _loader(config, durable=True)
    try:
        batches = iter(trainer)
        np.testing.assert_array_equal(next(batches)["sample_id"], [0, 1])
        trainer.acknowledge_consumed_batch()
        np.testing.assert_array_equal(next(batches)["sample_id"], [2, 3])
        cursor = trainer.checkpoint_cursor()
        trainer.acknowledge_consumed_batch()

        # Capacity one must admit the next bundle while the old payload is retained for an async save.
        assert not storage.list_names("host-")
        second = writer.write(_arrays(4, first_sample_id=4), _metadata(2, 2))
        np.testing.assert_array_equal(next(batches)["sample_id"], [4, 5])
        trainer.acknowledge_consumed_batch()
        trainer.commit_checkpoint(cursor)
        assert len(storage.list_names("payload-")) == 2
    finally:
        trainer.close()

    # Even a new producer with a clock behind the failed run cannot jump the replay order.
    monkeypatch.setattr(_latent_queue.time, "time_ns", lambda: 1)
    third = _latent_queue.LatentBundleWriter(config, "producer").write(_arrays(4, first_sample_id=8), _metadata(2, 2))
    restored = _loader(config, durable=True, resume_cursor=cursor)
    try:
        restored.commit_checkpoint(cursor)
        batches = iter(restored)
        for start in (2, 4, 6):
            np.testing.assert_array_equal(next(batches)["sample_id"], [start, start + 1])
            restored.acknowledge_consumed_batch()
        np.testing.assert_array_equal(next(batches)["sample_id"], [8, 9])
        assert len(storage.list_names("payload-")) == 3
        restored.commit_checkpoint(restored.checkpoint_cursor())
        assert storage.list_names("payload-") == [_latent_queue.payload_name(third)]
        assert first != second
    finally:
        restored.close()


def test_checkpoint_cleanup_is_idempotent_if_a_host_dies_after_deleting_the_payload(tmp_path, monkeypatch):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    ticket = _latent_queue.LatentBundleWriter(config, "producer").write(_arrays(2), _metadata(1, 2))
    trainer = _loader(config, durable=True)
    try:
        next(iter(trainer))
        trainer.acknowledge_consumed_batch()
        cursor = trainer.checkpoint_cursor()
        delete = trainer._storage.delete

        def interrupt(name):
            if name.endswith(".claim"):
                raise OSError("claim cleanup interrupted")
            delete(name)

        monkeypatch.setattr(trainer._storage, "delete", interrupt)
        with pytest.raises(OSError, match="claim cleanup interrupted"):
            trainer.commit_checkpoint(cursor)
        assert not storage.list_names("payload-")
    finally:
        trainer.close()

    # Even a stale ticket for a committed claim must never reach prefetch or block the producer.
    storage.write(ticket, b"")
    restored = _loader(config, durable=True, resume_cursor=cursor)
    try:
        restored.commit_checkpoint(cursor)
        assert not storage.list_names("host-")
        assert not any(name.endswith(".claim") for name in storage.list_names("journal-"))
        _latent_queue.LatentBundleWriter(config, "producer").write(_arrays(2, first_sample_id=2), _metadata(1, 2))
        np.testing.assert_array_equal(next(iter(restored))["sample_id"], [2, 3])
    finally:
        restored.close()
    with pytest.raises(ValueError, match="already committed"):
        _loader(config, durable=True, recover_initial=True)


def test_an_interrupted_claim_replays_once_even_if_its_ticket_was_never_removed(tmp_path, monkeypatch):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    ticket = _latent_queue.LatentBundleWriter(config, "p").write(_arrays(2), _metadata(1, 2))
    trainer = _loader(config, durable=True)

    def interrupt(name):
        raise OSError("interrupted ticket removal")

    monkeypatch.setattr(trainer._storage, "delete", interrupt)
    try:
        with pytest.raises(OSError, match="interrupted ticket removal"):
            next(iter(trainer))
    finally:
        trainer.close()
    assert storage.list_names("host-") == [ticket]
    with pytest.raises(ValueError, match="Existing latent queue"):
        _loader(config, durable=True)
    restored = _loader(config, durable=True, recover_initial=True)
    try:
        # Startup is read-only until the trainer actually requests the recovered batch.
        assert storage.list_names("host-") == [ticket]
        np.testing.assert_array_equal(next(iter(restored))["sample_id"], [0, 1])
        assert not storage.list_names("host-")
        restored.acknowledge_consumed_batch()
        restored.commit_checkpoint(restored.checkpoint_cursor())
        assert not storage.list_names("payload-")
    finally:
        restored.close()


def test_initial_recovery_requires_an_existing_session_even_before_the_first_claim(tmp_path):
    config = _config(tmp_path)
    storage = _latent_queue.open_storage(config)
    first = _loader(config, durable=True)
    session = first.checkpoint_cursor()["session"]
    first.close()
    with pytest.raises(ValueError, match="Missing latent queue journal session for host 1"):
        _loader(config, host_index=1, durable=True, recover_initial=True)
    assert not storage.list_names("journal-00001/")
    with pytest.raises(ValueError, match="identity"):
        _loader(config, durable=True, recover_initial=True, fingerprint="different")
    restored = _loader(config, durable=True, recover_initial=True)
    try:
        assert restored.checkpoint_cursor()["session"] == session
        with pytest.raises(ValueError, match="cursor"):
            _loader(config, durable=True, recover_initial=True, resume_cursor=restored.checkpoint_cursor())
    finally:
        restored.close()


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("session", "journal session"),
        ("gap", "Missing latent queue claim"),
        ("missing", "Missing retained"),
        ("corrupt", "checksum mismatch"),
    ],
)
def test_failed_initial_recovery_does_not_remove_any_tickets(tmp_path, damage, message):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    writer = _latent_queue.LatentBundleWriter(config, "p")
    trainer = _loader(config, durable=True)
    try:
        batches = iter(trainer)
        tickets = []
        for start in (0, 2, 4):
            tickets.append(writer.write(_arrays(2, first_sample_id=start), _metadata(1, 2)))
            np.testing.assert_array_equal(next(batches)["sample_id"], [start, start + 1])
            trainer.acknowledge_consumed_batch()
    finally:
        trainer.close()
    storage.write(tickets[0], b"")
    if damage == "session":
        storage.delete("journal-00000/session.json")
    elif damage == "gap":
        storage.delete(f"journal-00000/{1:020d}.claim")
    elif damage == "missing":
        storage.delete(_latent_queue.payload_name(tickets[-1]))
    else:
        (tmp_path / _latent_queue.payload_name(tickets[0])).write_bytes(b"truncated")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match=message):
        _loader(config, durable=True, recover_initial=True)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_durable_loader_refuses_an_unavailable_partial_bundle_or_wrong_session(tmp_path):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    ticket = _latent_queue.LatentBundleWriter(config, "p").write(_arrays(4), _metadata(2, 2))
    trainer = _loader(config, durable=True)
    try:
        next(iter(trainer))
        trainer.acknowledge_consumed_batch()
        cursor = trainer.checkpoint_cursor()
    finally:
        trainer.close()

    with pytest.raises(ValueError, match="session"):
        _loader(config, durable=True, resume_cursor={**cursor, "session": "stale"})
    storage.delete(_latent_queue.payload_name(ticket))
    with pytest.raises(ValueError, match="Missing retained"):
        _loader(config, durable=True, resume_cursor=cursor)


def test_ticket_names_survive_producer_restart_with_identical_clock_and_payload(tmp_path, monkeypatch):
    config = _config(tmp_path, num_consumer_hosts=1, max_pending_bundles_per_host=2)
    monkeypatch.setattr(_latent_queue.time, "time_ns", lambda: 1)
    names = [_latent_queue.LatentBundleWriter(config, "p").write(_arrays(4), _metadata(2, 2)) for _ in range(2)]
    storage = _latent_queue.open_storage(config)
    assert names[0] != names[1]
    assert sorted(names) == storage.list_names("host-")
    assert sorted(map(_latent_queue.payload_name, names)) == storage.list_names("payload-")


def test_durable_queues_refuse_legacy_payloads_without_mutating_them(tmp_path):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    name = "host-00000/legacy.bundle"
    _write_bundle(storage, name, first_sample_id=0)
    with pytest.raises(ValueError, match="legacy"):
        _loader(config, durable=True)
    with pytest.raises(ValueError, match="legacy"):
        _latent_queue.LatentBundleWriter(config, "p").write(_arrays(4), _metadata(2, 2))
    assert storage.list_names("host-") == [name]
    assert not storage.list_names("journal-")


def test_committing_one_host_does_not_retire_another_hosts_bundle(tmp_path):
    config = _config(tmp_path)
    storage = _latent_queue.open_storage(config)
    writer = _latent_queue.LatentBundleWriter(config, "producer")
    names = sorted(writer.write(_arrays(2, first_sample_id=start), _metadata(1, 2)) for start in (0, 2))
    first = _loader(config, host_index=0, durable=True)
    second = _loader(config, host_index=1, durable=True)
    try:
        for loader in (first, second):
            next(iter(loader))
            loader.acknowledge_consumed_batch()
        first.commit_checkpoint(first.checkpoint_cursor())
        assert storage.list_names("payload-") == [_latent_queue.payload_name(names[1])]
        with pytest.raises(ValueError, match="host"):
            second.commit_checkpoint(first.checkpoint_cursor())
        second.commit_checkpoint(second.checkpoint_cursor())
        assert not storage.list_names("payload-")
    finally:
        first.close()
        second.close()


def test_a_payload_without_its_ticket_does_not_block_publication_or_enter_the_queue(tmp_path, monkeypatch):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    writer = _latent_queue.LatentBundleWriter(config, "producer", storage=storage)
    write = storage.write

    def interrupt(name, data):
        if name.endswith(".ticket"):
            raise OSError("ticket publication interrupted")
        write(name, data)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "write", interrupt)
        with pytest.raises(OSError, match="ticket publication interrupted"):
            writer.write(_arrays(2), _metadata(1, 2))
    assert not storage.list_names("host-")
    assert len(storage.list_names("payload-")) == 1
    writer.write(_arrays(2, first_sample_id=2), _metadata(1, 2))
    loader = _loader(config, durable=True)
    try:
        np.testing.assert_array_equal(next(iter(loader))["sample_id"], [2, 3])
    finally:
        loader.close()


def test_a_changed_payload_fails_before_claim_or_ack(tmp_path):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    ticket = _latent_queue.LatentBundleWriter(config, "producer").write(_arrays(2), _metadata(1, 2))
    payload = tmp_path / _latent_queue.payload_name(ticket)
    payload.write_bytes(_latent_queue.encode_bundle(_arrays(2, first_sample_id=20), _metadata(1, 2)))
    loader = _loader(config, durable=True)
    try:
        with pytest.raises(RuntimeError, match="fetching failed") as error:
            next(iter(loader))
        assert "checksum mismatch" in str(error.value.__cause__)
        assert storage.list_names("host-") == [ticket]
        assert loader.checkpoint_cursor()["sequence"] == 0
    finally:
        loader.close()


def test_heldout_ticket_and_payload_are_read_only_across_full_passes(tmp_path):
    config = _config(tmp_path, num_consumer_hosts=1)
    storage = _latent_queue.open_storage(config)
    ticket = _latent_queue.LatentBundleWriter(config, "producer").write(_arrays(2), _metadata(1, 2))
    for _ in range(2):
        loader = _latent_queue.LatentQueueDataLoader(
            config,
            data_config=None,
            sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]),
            local_batch_size=2,
            encoding_fingerprint="encoding-a",
            storage=_latent_queue.KeepingBundleStorage(storage),
            host_index=0,
        )
        try:
            np.testing.assert_array_equal(next(iter(loader))["sample_id"], [0, 1])
            loader.acknowledge_consumed_batch()
        finally:
            loader.close()
    assert storage.list_names("host-") == [ticket]
    assert storage.list_names("payload-") == [_latent_queue.payload_name(ticket)]
    assert not storage.list_names("journal-")
