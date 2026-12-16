"""Tests for checkpoint save, restore, and durability coordination."""

import dataclasses
import inspect
import json
import pathlib
import types
from typing import Any

from flax import nnx
from google.api_core import exceptions as google_exceptions
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import optimist.training.checkpoint_markers as _checkpoint_markers
import optimist.training.checkpoints as _checkpoints
import optimist.training.optimizer as _optimizer
import optimist.training.utils as _training_utils
from optimist.video_prediction.joint import model_testing as _model_testing
import optimist.video_prediction.joint.config as _joint_config
import optimist_core.array_typing as at
import optimist_data.host_coordination as _host_coordination
import optimist_data.latent_queue as _latent_queue


class _FakeDataConfig:
    norm_stats = None
    asset_id = None


class _FakeLoader:
    def data_config(self) -> _FakeDataConfig:
        return _FakeDataConfig()


class _Queue(_FakeLoader, _latent_queue.LatentQueueDataLoader):
    durable = True

    def __init__(self):
        self.offset = 1
        self.retired = []

    def checkpoint_cursor(self):
        return {"host": jax.process_index(), "offset": self.offset, "bundle": "test.bundle"}

    def commit_checkpoint(self, cursor):
        self.retired.append(cursor)


@pytest.mark.parametrize("mode", ["fresh", "overwrite", "resume", "refuse"])
def test_delayed_host_uses_primary_checkpoint_decision(tmp_path, monkeypatch, mode):
    directory = tmp_path / "checkpoints"
    if mode != "fresh":
        directory.mkdir()
    previous = directory / "previous"
    if mode == "overwrite":
        previous.touch()

    # Replay rank zero's contributions to a peer that arrives after the filesystem changed.
    primary = []

    def gather(value, *, stage, timeout_ms):
        if jax.process_index() == 0:
            primary.append((stage, value))
            return (value, "" if "failure check" in stage else "0")
        expected_stage, result = primary.pop(0)
        assert stage == expected_stage
        return (result, value)

    def latest_step():
        assert jax.process_index() == 0
        return 3

    manager = types.SimpleNamespace(latest_step=latest_step)
    monkeypatch.setattr(_host_coordination, "allgather_text", gather)
    monkeypatch.setattr(_checkpoints, "make_checkpoint_manager", lambda *args, **kwargs: manager)
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    options = {"keep_period": None, "overwrite": mode == "overwrite", "resume": mode == "resume"}
    for rank in (0, 1):
        monkeypatch.setattr(jax, "process_index", lambda rank=rank: rank)
        if mode == "refuse":
            with pytest.raises(RuntimeError, match="process 0: FileExistsError"):
                _checkpoints.initialize_checkpoint_dir(directory, **options)
        else:
            _, resuming = _checkpoints.initialize_checkpoint_dir(directory, **options)
            assert resuming == (mode == "resume")
            assert directory.is_dir()
            assert not previous.exists()
            if rank == 0:
                (directory / "new").touch()
            assert (directory / "new").exists()
    assert not primary


@pytest.mark.parametrize("entry", ["0", "1", "0.orbax-checkpoint-tmp", "params", "wandb_id.txt"])
def test_initial_recovery_rejects_any_checkpoint_or_unexpected_directory(tmp_path, entry):
    (tmp_path / entry).mkdir()
    with pytest.raises(FileExistsError, match="--recover-initial"):
        _checkpoints.initialize_checkpoint_dir(
            tmp_path, keep_period=None, overwrite=False, resume=False, recover_initial=True
        )
    assert (tmp_path / entry).is_dir()


def test_initial_recovery_never_creates_a_missing_run_directory(tmp_path):
    missing = tmp_path / "absent"
    with pytest.raises(FileNotFoundError, match="--recover-initial"):
        _checkpoints.initialize_checkpoint_dir(
            missing, keep_period=None, overwrite=False, resume=False, recover_initial=True
        )
    assert not missing.exists()


def test_single_host_refuses_existing_checkpoint_directory(tmp_path):
    with pytest.raises(FileExistsError, match="--overwrite or --resume"):
        _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=False, resume=False)


def test_queue_commit_uses_the_saved_cursor_not_later_acknowledgements(tmp_path, monkeypatch):
    state, _ = _make_train_state(1, zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=1, overwrite=True, resume=False)
    loader = _Queue()
    initial = loader.checkpoint_cursor()
    key = jax.random.key(19)
    try:
        assert _checkpoints.save_training_state(manager, critic_state=state, data_loader=loader, step=0, next_rng=key)
        assert not loader.retired
        loader.offset = 4

        def stale_writer_metadata(step):
            raise ValueError("Temporary composite item on a non-primary writer.")

        monkeypatch.setattr(manager, "metadata", stale_writer_metadata)
        _checkpoints.finish_training_state(manager, step=0, data_loader=loader)
        assert loader.retired == [initial]
        restored = _checkpoints.restore_training_rng(manager, 0)
        np.testing.assert_array_equal(jax.random.key_data(restored), jax.random.key_data(key))
    finally:
        manager.close()
    manager = _checkpoints.open_checkpoint_manager(tmp_path)
    try:
        assert _checkpoints.restore_queue_cursor(manager, 0) == initial
        restored = _checkpoints.restore_training_rng(manager, 0)
        np.testing.assert_array_equal(jax.random.key_data(restored), jax.random.key_data(key))
    finally:
        manager.close()


def test_queue_checkpoint_cannot_silently_restart_rng(tmp_path, monkeypatch):
    state, _ = _make_train_state(1, zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=1, overwrite=True, resume=False)
    loader = _Queue()
    try:
        with pytest.raises(ValueError, match="next training RNG"):
            _checkpoints.save_training_state(manager, critic_state=state, data_loader=loader, step=0)
    finally:
        manager.close()
    assert not loader.retired

    record = types.SimpleNamespace(custom_metadata=_checkpoints._queue_metadata(loader, 0))
    damaged = types.SimpleNamespace(directory=tmp_path, latest_step=lambda: 0)
    monkeypatch.setattr(_checkpoints.ocp.metadata, "get_step_metadata", lambda path: record)
    monkeypatch.setattr(_checkpoints, "make_checkpoint_manager", lambda *args, **kwargs: damaged)
    _, resuming = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=1, overwrite=False, resume=True)
    assert resuming
    with pytest.raises(ValueError, match="Missing training RNG"):
        _checkpoints.restore_training_rng(damaged, 0)


def test_each_host_restores_its_own_cursor_and_refuses_tampering(monkeypatch):
    loader = _Queue()
    local = loader.checkpoint_cursor()
    peer = {"host": 1, "offset": 11, "bundle": "another.bundle"}

    def gather(value, *, stage, timeout_ms):
        if "failure check" in stage:
            return (value, "")
        return (value, json.dumps(peer))

    monkeypatch.setattr(_host_coordination, "allgather_text", gather)
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    metadata = _checkpoints._queue_metadata(loader, 12)
    manager = types.SimpleNamespace(directory=pathlib.Path("checkpoints"))
    record = types.SimpleNamespace(custom_metadata=metadata)
    monkeypatch.setattr(_checkpoints.ocp.metadata, "get_step_metadata", lambda path: record)
    assert _checkpoints.restore_queue_cursor(manager, 12) == local
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    assert _checkpoints.restore_queue_cursor(manager, 12) == peer
    with pytest.raises(ValueError, match="latent queue"):
        _checkpoints.restore_queue_cursor(manager, 13)
    metadata["latent_queue"][0]["offset"] = 7
    with pytest.raises(ValueError, match="latent queue"):
        _checkpoints.restore_queue_cursor(manager, 12)
    del metadata["latent_queue"]
    with pytest.raises(ValueError, match="latent queue"):
        _checkpoints.restore_queue_cursor(manager, 12)


@pytest.mark.parametrize("failed_host", [0, 1])
def test_queue_does_not_retire_after_local_or_peer_checkpoint_failure(monkeypatch, failed_host):
    loader = _Queue()
    metadata = _checkpoints._queue_metadata(loader, 1)

    def wait():
        if failed_host == 0:
            raise OSError("local write failed")

    def gather(value, *, stage, timeout_ms):
        return (value, json.dumps(["OSError", "peer write failed"]) if failed_host == 1 else "")

    manager = types.SimpleNamespace(wait_until_finished=wait, directory=pathlib.Path("checkpoints"))
    record = types.SimpleNamespace(custom_metadata=metadata)
    monkeypatch.setattr(_checkpoints.ocp.metadata, "get_step_metadata", lambda path: record)
    monkeypatch.setattr(_host_coordination, "allgather_text", gather)
    with pytest.raises(RuntimeError, match="write failed"):
        _checkpoints.finish_training_state(manager, step=1, data_loader=loader)
    assert not loader.retired


def test_save_state_does_not_prepare_sampler_when_manager_declines_step():
    events = []

    class _Manager:
        def should_save(self, step):
            events.append(("preflight", step))
            return False

        def save(self, step, items, *, custom_metadata=None):
            pytest.fail(f"save must not run for declined step {step}: {items}")

    class _Coordinator:
        def save_checkpoint_state(self, step):
            events.append(("prepare", step))

    assert _checkpoints.save_state(_Manager(), object(), _FakeLoader(), 7, _Coordinator()) is False
    assert events == [("preflight", 7)]


def test_save_state_aborts_prepared_sampler_state_when_manager_declines_submission(monkeypatch):
    events = []

    class _Manager:
        def should_save(self, step):
            events.append(("preflight", step))
            return True

        def save(self, step, items, *, custom_metadata=None):
            events.append(("save", step, set(items)))
            return False

    class _Coordinator:
        def save_checkpoint_state(self, step):
            events.append(("prepare", step))

        def abort_checkpoint_state(self, step):
            events.append(("abort", step))

    monkeypatch.setattr(_checkpoints, "_split_params", lambda state: (state, {}))

    with pytest.raises(RuntimeError, match="declined step 7"):
        _checkpoints.save_state(_Manager(), object(), _FakeLoader(), 7, _Coordinator())

    assert events == [
        ("preflight", 7),
        ("prepare", 7),
        ("save", 7, {"assets", "params", "train_state"}),
        ("abort", 7),
    ]


def _make_train_state(step: int, *, zero_params: bool) -> tuple[_training_utils.TrainState, np.ndarray]:
    model = nnx.Linear(4, 4, rngs=nnx.Rngs(0))
    graphdef, params = nnx.split(model)
    if zero_params:
        params = jax.tree.map(jnp.zeros_like, params)
    tx = optax.sgd(0.1)
    opt_state = tx.init(params)
    with at.disable_typechecking():
        state = _training_utils.TrainState(
            step=jnp.asarray(step),
            params=params,
            model_def=graphdef,
            opt_state=opt_state,
            tx=tx,
            ema_decay=None,
            ema_params=None,
        )
    return state, np.array(params["kernel"].value)


def test_save_submits_without_waiting_and_finish_commits_after_the_wait(monkeypatch):
    events = []
    critic_state, _ = _make_train_state(7, zero_params=False)

    class _Manager:
        def should_save(self, step):
            events.append(("preflight", step))
            return True

        def save(self, step, items, *, custom_metadata=None):
            events.append(("save", step, set(items)))
            return True

        def wait_until_finished(self):
            events.append(("wait",))

    class _Coordinator:
        def save_checkpoint_state(self, step):
            events.append(("prepare", step))

        def abort_checkpoint_state(self, step):
            events.append(("abort", step))

        def commit_checkpoint_state(self, step):
            events.append(("commit", step))

    def split_params(state):
        assert state is critic_state
        return state, {}

    monkeypatch.setattr(_checkpoints, "_split_params", split_params)

    saved = _checkpoints.save_training_state(
        _Manager(),
        critic_state=critic_state,
        data_loader=_FakeLoader(),
        step=7,
        rolling_fragment_coordinator=_Coordinator(),
    )

    assert saved is True
    assert events == [
        ("preflight", 7),
        ("prepare", 7),
        ("save", 7, {"assets", "params", "train_state"}),
    ]

    _checkpoints.finish_training_state(_Manager(), step=7, rolling_fragment_coordinator=_Coordinator())

    assert events[3:] == [("wait",), ("commit", 7)]


def test_finish_training_state_aborts_rolling_frontier_when_durable_wait_fails(monkeypatch):
    events = []
    critic_state, _ = _make_train_state(7, zero_params=False)

    class _Manager:
        def should_save(self, step):
            return True

        def save(self, step, items, *, custom_metadata=None):
            events.append(("save", step))
            return True

        def wait_until_finished(self):
            events.append(("wait",))
            raise RuntimeError("checkpoint write failed")

    class _Coordinator:
        def save_checkpoint_state(self, step):
            events.append(("prepare", step))

        def abort_checkpoint_state(self, step):
            events.append(("abort", step))

        def commit_checkpoint_state(self, step):
            pytest.fail(f"step {step} must not commit after a failed wait")

    monkeypatch.setattr(_checkpoints, "_split_params", lambda state: (state, {}))

    manager, coordinator = _Manager(), _Coordinator()
    assert _checkpoints.save_training_state(
        manager,
        critic_state=critic_state,
        data_loader=_FakeLoader(),
        step=7,
        rolling_fragment_coordinator=coordinator,
    )
    with pytest.raises(RuntimeError, match="checkpoint write failed"):
        _checkpoints.finish_training_state(manager, step=7, rolling_fragment_coordinator=coordinator)

    assert events == [("prepare", 7), ("save", 7), ("wait",), ("abort", 7)]


def test_raise_if_checkpoint_write_failed_aborts_rolling_frontier_and_raises():
    events = []

    class _Manager:
        def check_for_errors(self):
            events.append(("check",))
            raise RuntimeError("Could not append to the internal temporary file")

    class _Coordinator:
        def abort_checkpoint_state(self, step):
            events.append(("abort", step))

    with pytest.raises(RuntimeError, match="internal temporary file"):
        _checkpoints.raise_if_checkpoint_write_failed(_Manager(), step=7, rolling_fragment_coordinator=_Coordinator())

    assert events == [("check",), ("abort", 7)]


def test_raise_if_checkpoint_write_failed_leaves_a_healthy_write_pending():
    class _Manager:
        def check_for_errors(self):
            pass

    class _Coordinator:
        def abort_checkpoint_state(self, step):
            pytest.fail(f"step {step} must not abort while its write is healthy")

    _checkpoints.raise_if_checkpoint_write_failed(_Manager(), step=7, rolling_fragment_coordinator=_Coordinator())


def test_build_validation_restore_spec_uses_asset_backed_vae(monkeypatch):
    critic_state, _ = _make_train_state(0, zero_params=False)
    _, vae_params = nnx.split(nnx.Linear(2, 2, rngs=nnx.Rngs(1)))
    critic_params = nnx.State({**critic_state.params, "vae": vae_params})
    critic_state = dataclasses.replace(critic_state, params=critic_params)
    critic_sharding = types.SimpleNamespace(params=critic_params, ema_params=None)
    init_result = types.SimpleNamespace(
        train_state=critic_state,
        sharding=critic_sharding,
    )
    config = types.SimpleNamespace(
        model=types.SimpleNamespace(backbone=types.SimpleNamespace(vae_params_path="gs://assets/vae")),
        validation_partial_restore=False,
    )
    frozen_vae_params = nnx.State({"loaded": vae_params["kernel"]})
    monkeypatch.setattr(
        _checkpoints,
        "_load_and_place_frozen_vae_params",
        lambda path, shape, sharding: frozen_vae_params,
    )
    monkeypatch.setattr(
        _checkpoints.checkpoint_utils,
        "construct_restore_args",
        lambda shape, sharding: {"shape": shape, "sharding": sharding},
    )

    spec = _checkpoints.build_validation_restore_spec(config, init_result)

    params_shape = spec.params_item_shape["params"]
    assert "vae" not in params_shape["critic"]["params"]
    assert "vae" in spec.critic_params_sharding
    assert set(params_shape) == {"critic"}
    assert spec.frozen_vae_params is frozen_vae_params
    assert spec.partial_restore is True


def test_frozen_vae_load_reads_only_params_from_the_asset(monkeypatch):
    class _VaeWithDropout(nnx.Module):
        def __init__(self, rngs: nnx.Rngs):
            self.linear = nnx.Linear(2, 2, rngs=rngs)
            self.dropout = nnx.Dropout(0.0, rngs=rngs)

    _, vae_state = nnx.split(_VaeWithDropout(nnx.Rngs(0)))
    vae_state_shape = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), vae_state)
    device_sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    vae_state_sharding = jax.tree.map(lambda _: device_sharding, vae_state)
    asset_params = {"linear": {"kernel": np.full((2, 2), 3.0, np.float32), "bias": np.full((2,), 4.0, np.float32)}}
    requested_trees = []

    def load_frozen_vae_params(path, params_tree):
        requested_trees.append(params_tree)
        return asset_params

    monkeypatch.setattr(_checkpoints._weight_loaders, "load_frozen_vae_params", load_frozen_vae_params)

    loaded = _checkpoints._load_and_place_frozen_vae_params("vae", vae_state_shape, vae_state_sharding)

    assert jax.tree.structure(requested_trees[0]) == jax.tree.structure(asset_params)
    np.testing.assert_array_equal(np.asarray(loaded["linear"]["kernel"].value), asset_params["linear"]["kernel"])
    np.testing.assert_array_equal(np.asarray(loaded["linear"]["bias"].value), asset_params["linear"]["bias"])
    assert jax.tree.structure(loaded) == jax.tree.structure(vae_state)
    nnx.merge(nnx.graphdef(_VaeWithDropout(nnx.Rngs(0))), loaded)


def test_restore_validation_state_reinserts_the_frozen_vae():
    critic_state, _ = _make_train_state(0, zero_params=True)
    _, restored_params = nnx.split(nnx.Linear(4, 4, rngs=nnx.Rngs(2)))
    _, frozen_vae_params = nnx.split(nnx.Linear(2, 2, rngs=nnx.Rngs(3)))
    spec = _checkpoints.ValidationRestoreSpec(
        critic_model_def=critic_state.model_def,
        critic_params_sharding=critic_state.params,
        params_item_shape={"params": {"critic": {"params": critic_state.params}}},
        restore_args={},
        frozen_vae_params=frozen_vae_params,
        partial_restore=True,
    )
    restore_calls = []

    class _Manager:
        def restore(self, step, *, items, restore_kwargs):
            restore_calls.append((step, items, restore_kwargs))
            return {"params": {"params": {"critic": {"params": restored_params}}}}

    restored = _checkpoints.restore_validation_state(_Manager(), 100, spec)

    np.testing.assert_array_equal(
        np.asarray(restored["vae"]["kernel"].value),
        np.asarray(frozen_vae_params["kernel"].value),
    )
    np.testing.assert_array_equal(
        np.asarray(restored["kernel"].value),
        np.asarray(restored_params["kernel"].value),
    )
    assert restore_calls[0][2]["params"]["partial_restore"] is True


class _KeptAndDropped(nnx.Module):
    def __init__(self, rngs: nnx.Rngs, *, with_dropped: bool):
        self.kept = nnx.Linear(4, 4, rngs=rngs)
        self.dropped = nnx.Linear(4, 4, rngs=rngs) if with_dropped else nnx.data(None)


def _make_kept_and_dropped_state(step: int, *, with_dropped: bool, zero_params: bool) -> _training_utils.TrainState:
    graphdef, params = nnx.split(_KeptAndDropped(nnx.Rngs(0), with_dropped=with_dropped))
    if zero_params:
        params = jax.tree.map(jnp.zeros_like, params)
    # The trainer's real optimizer, so the checkpoint holds the chained optax state that partial restore must rebuild.
    tx = _optimizer.AdamW(clip_gradient_norm=1.0).create(optax.constant_schedule(1e-4))
    with at.disable_typechecking():
        return _training_utils.TrainState(
            step=jnp.asarray(step),
            params=params,
            model_def=graphdef,
            opt_state=tx.init(params),
            tx=tx,
            ema_decay=None,
            ema_params=None,
        )


def test_partial_resume_drops_parameters_the_model_no_longer_has(tmp_path: pathlib.Path):
    saved = _make_kept_and_dropped_state(100, with_dropped=True, zero_params=False)
    manager, resuming = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    assert resuming is False
    _checkpoints.save_state(manager, saved, _FakeLoader(), step=100)
    manager.wait_until_finished()
    assert tuple(manager.all_steps()) == (100,)
    # A fresh manager and a zeroed template prove restore reads from disk, not an in-memory echo.
    resumed_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        tmp_path, keep_period=None, overwrite=False, resume=True
    )
    assert resuming is True

    template = _make_kept_and_dropped_state(0, with_dropped=False, zero_params=True)
    with at.disable_typechecking():
        restored = _checkpoints.restore_state(
            resumed_manager, template, step=100, model_config=_video_only_model_config(), partial_restore=True
        )

    assert int(restored.step) == 100
    assert "dropped" not in restored.params
    np.testing.assert_array_equal(
        np.asarray(restored.params["kept"]["kernel"].value), np.asarray(saved.params["kept"]["kernel"].value)
    )
    assert jax.tree.structure(restored.opt_state) == jax.tree.structure(template.opt_state)
    manager.close()
    resumed_manager.close()


def _save_in_a_layout_with_more_fields(
    monkeypatch: pytest.MonkeyPatch, manager, state: _training_utils.TrainState, *, extra_policy: Any
) -> None:
    """Save `state` as train states with more fields were saved: the train state under `critic` beside a `policy`
    entry, with a None `external_backbone_ema_params` field."""
    saved_items = _checkpoints._saved_items

    def saved_items_with_more_fields(state_to_save):
        items = saved_items(state_to_save)
        (train_state,) = items["train_state"].values()
        train_state_fields = {
            field.name: getattr(train_state, field.name)
            for field in dataclasses.fields(train_state)
            if field.metadata.get("pytree_node", True)
        }
        items["train_state"] = {
            "critic": {**train_state_fields, "external_backbone_ema_params": None},
            "policy": extra_policy,
        }
        return items

    with monkeypatch.context() as patch:
        patch.setattr(_checkpoints, "_saved_items", saved_items_with_more_fields)
        _checkpoints.save_state(manager, state, _FakeLoader(), step=100)
        manager.wait_until_finished()


def test_a_checkpoint_saved_with_more_empty_fields_resumes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    saved = _make_kept_and_dropped_state(100, with_dropped=False, zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    _save_in_a_layout_with_more_fields(monkeypatch, manager, saved, extra_policy=None)

    template = _make_kept_and_dropped_state(0, with_dropped=False, zero_params=True)
    with at.disable_typechecking():
        restored = _checkpoints.restore_state(manager, template, step=100, model_config=_video_only_model_config())

    assert int(restored.step) == 100
    np.testing.assert_array_equal(
        np.asarray(restored.params["kept"]["kernel"].value), np.asarray(saved.params["kept"]["kernel"].value)
    )
    for restored_leaf, saved_leaf in zip(
        jax.tree.leaves(restored.opt_state), jax.tree.leaves(saved.opt_state), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(restored_leaf), np.asarray(saved_leaf))
    manager.close()


class _ManySameShapedLayers(nnx.Module):
    """Blocks of same-shaped projections, so a restore that put values on the wrong leaves would go unnoticed by
    shape checks."""

    def __init__(self, rngs: nnx.Rngs):
        self.blocks = nnx.List(
            [
                nnx.Dict(
                    {name: nnx.Linear(4, 4, rngs=rngs) for name in ("to_gate_logits", "to_k", "to_out", "to_q", "to_v")}
                )
                for _ in range(3)
            ]
        )


def _make_many_layers_state(*, with_ema: bool) -> _training_utils.TrainState:
    graphdef, params = nnx.split(_ManySameShapedLayers(nnx.Rngs(3)))
    tx = _optimizer.AdamW(clip_gradient_norm=1.0).create(optax.constant_schedule(1e-4))
    with at.disable_typechecking():
        return _training_utils.TrainState(
            step=jnp.asarray(100),
            params=params,
            model_def=graphdef,
            opt_state=tx.init(params),
            tx=tx,
            ema_decay=0.99 if with_ema else None,
            ema_params=jax.tree.map(lambda leaf: leaf + 1.0, params) if with_ema else None,
        )


@pytest.mark.parametrize("with_ema", [False, True])
def test_a_checkpoint_saved_with_more_empty_fields_restores_every_leaf_in_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, with_ema: bool
):
    saved = _make_many_layers_state(with_ema=with_ema)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    _save_in_a_layout_with_more_fields(monkeypatch, manager, saved, extra_policy=None)

    template = jax.tree.map(jnp.zeros_like, saved)
    with at.disable_typechecking():
        restored = _checkpoints.restore_state(manager, template, step=100, model_config=_video_only_model_config())

    for field in ("params", "opt_state", "ema_params"):
        restored_leaves = jax.tree.leaves_with_path(getattr(restored, field))
        saved_leaves = jax.tree.leaves_with_path(getattr(saved, field))
        assert [path for path, _ in restored_leaves] == [path for path, _ in saved_leaves]
        for (path, restored_leaf), (_, saved_leaf) in zip(restored_leaves, saved_leaves, strict=True):
            np.testing.assert_array_equal(np.asarray(restored_leaf), np.asarray(saved_leaf), err_msg=f"{field} {path}")
    manager.close()


def test_a_checkpoint_entry_with_data_the_train_state_lacks_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    saved = _make_kept_and_dropped_state(100, with_dropped=False, zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    _save_in_a_layout_with_more_fields(monkeypatch, manager, saved, extra_policy={"step": jnp.asarray(7)})

    template = _make_kept_and_dropped_state(0, with_dropped=False, zero_params=True)
    with at.disable_typechecking(), pytest.raises(ValueError, match="entries with data"):
        _checkpoints.restore_state(manager, template, step=100, model_config=_video_only_model_config())
    manager.close()


def test_saved_checkpoints_record_the_gripper_pose_convention(tmp_path: pathlib.Path):
    saved = _make_kept_and_dropped_state(100, with_dropped=False, zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    _checkpoints.save_state(manager, saved, _FakeLoader(), step=100)
    manager.wait_until_finished()

    assert _checkpoint_markers.load_pose_convention(tmp_path / "100" / "assets") == {
        "gripper_pose_convention": "robot_models"
    }
    manager.close()


def test_a_checkpoint_without_a_pose_convention_record_loads_as_none(tmp_path: pathlib.Path):
    assert _checkpoint_markers.load_pose_convention(tmp_path) is None


def test_a_recorded_pose_convention_is_reproduced_verbatim(tmp_path: pathlib.Path):
    _checkpoint_markers.save_pose_convention(tmp_path / "assets", {"gripper_pose_convention": "other"})

    assert _checkpoint_markers.load_pose_convention(tmp_path / "assets") == {"gripper_pose_convention": "other"}


def test_saved_checkpoints_record_the_token_position_convention(tmp_path: pathlib.Path):
    saved = _make_kept_and_dropped_state(100, with_dropped=False, zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    _checkpoints.save_state(manager, saved, _FakeLoader(), step=100)
    manager.wait_until_finished()

    recorded = _checkpoint_markers.load_token_position_convention(tmp_path / "100" / "assets")
    assert recorded == _joint_config.TOKEN_POSITION_CONVENTION
    manager.close()


def test_a_checkpoint_without_a_token_position_record_loads_as_none(tmp_path: pathlib.Path):
    assert _checkpoint_markers.load_token_position_convention(tmp_path) is None


def test_a_recorded_token_position_convention_is_reproduced_verbatim(tmp_path: pathlib.Path):
    _checkpoint_markers.save_token_position_convention(
        tmp_path / "assets", _joint_config.LEGACY_TOKEN_POSITION_CONVENTION
    )

    recorded = _checkpoint_markers.load_token_position_convention(tmp_path / "assets")
    assert recorded == _joint_config.LEGACY_TOKEN_POSITION_CONVENTION


def _joint_model_config(**overrides) -> _joint_config.JointVideoModelConfig:
    """A joint video model config; by default it carries candidate-action tokens (it has a value function)."""
    return _model_testing.joint_model_config(**overrides)


def _video_only_model_config() -> _joint_config.JointVideoModelConfig:
    """A joint video model config without tokens outside the video, so its checkpoints need no position record."""
    return _joint_model_config(value_function_config=None, value_loss_weight=0.0)


@pytest.mark.parametrize("completed_update", [False, True])
def test_resume_at_zero_distinguishes_the_first_completed_update_from_initialization(tmp_path, completed_update):
    state, _ = _make_train_state(int(completed_update), zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    try:
        key = jax.random.key(37) if completed_update else None
        assert _checkpoints.save_state(manager, state, _FakeLoader(), step=0, next_rng=key)
        manager.wait_until_finished()
    finally:
        manager.close()
    manager, resuming = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=False, resume=True)
    try:
        assert resuming is completed_update
    finally:
        manager.close()


def test_checkpoint_restores_next_random_draws_and_accepts_a_legacy_step(tmp_path, caplog):
    state, _ = _make_train_state(3, zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=1, overwrite=True, resume=False)
    key = jax.random.split(jax.random.key(82), 5)[3]
    try:
        assert _checkpoints.save_state(manager, state, _FakeLoader(), step=1)
        manager.wait_until_finished()
        assert _checkpoints.save_training_state(
            manager, critic_state=state, data_loader=_FakeLoader(), step=2, next_rng=key
        )
        manager.wait_until_finished()
    finally:
        manager.close()
    manager = _checkpoints.open_checkpoint_manager(tmp_path)
    try:
        assert _checkpoints.restore_training_rng(manager, 1) is None
        assert "cannot be reproduced exactly" in caplog.text
        restored = _checkpoints.restore_training_rng(manager, 2)
        np.testing.assert_array_equal(jax.random.normal(restored, (17,)), jax.random.normal(key, (17,)))
    finally:
        manager.close()


@pytest.mark.parametrize("damaged", [None, "{"])
def test_unreadable_step_record_does_not_silently_reseed(tmp_path, damaged):
    step = tmp_path / "3"
    step.mkdir()
    if damaged is not None:
        (step / "_CHECKPOINT_METADATA").write_text(damaged)
    manager = types.SimpleNamespace(directory=tmp_path)
    with pytest.raises(ValueError, match="Step metadata not found"):
        _checkpoints.restore_training_rng(manager, 3)


@pytest.mark.parametrize("words", [[1], [-1, 2], [2**32, 0], [1, 0.5], None])
def test_malformed_training_rng_does_not_silently_reseed(words, monkeypatch):
    manager = types.SimpleNamespace(directory=pathlib.Path("checkpoints"))
    record = types.SimpleNamespace(custom_metadata={"training_rng": {"impl": "threefry2x32", "words": words}})
    monkeypatch.setattr(_checkpoints.ocp.metadata, "get_step_metadata", lambda path: record)
    with pytest.raises(ValueError, match="Invalid training RNG metadata in checkpoint 3"):
        _checkpoints.restore_training_rng(manager, 3)


def _manager_holding_a_checkpoint(tmp_path: pathlib.Path, *, recorded: str | None):
    """A manager over a directory with one saved step whose assets record `recorded` (no record when it is None)."""
    saved = _make_kept_and_dropped_state(100, with_dropped=False, zero_params=False)
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    _checkpoints.save_state(manager, saved, _FakeLoader(), step=100)
    manager.wait_until_finished()
    record_path = tmp_path / "100" / "assets" / _checkpoint_markers.TOKEN_POSITION_CONVENTION_FILENAME
    record_path.unlink()
    if recorded is not None:
        _checkpoint_markers.save_token_position_convention(tmp_path / "100" / "assets", recorded)
    return manager


def _restore_the_checkpoint(manager, model_config):
    template = _make_kept_and_dropped_state(0, with_dropped=False, zero_params=True)
    with at.disable_typechecking():
        return _checkpoints.restore_state(manager, template, step=100, model_config=model_config)


@pytest.mark.parametrize("recorded", [None, _joint_config.LEGACY_TOKEN_POSITION_CONVENTION])
def test_resuming_a_model_with_non_video_tokens_is_refused_before_restoring_a_checkpoint_without_the_current_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, recorded: str | None
):
    manager = _manager_holding_a_checkpoint(tmp_path, recorded=recorded)
    monkeypatch.setattr(manager, "restore", lambda *args, **kwargs: pytest.fail("the checkpoint was restored"))
    config = _joint_model_config()
    assert config.places_tokens_outside_the_video
    assert config.token_position_convention == _joint_config.TOKEN_POSITION_CONVENTION

    with pytest.raises(ValueError, match="token position convention"):
        _restore_the_checkpoint(manager, config)
    with pytest.raises(ValueError, match="token position convention"):
        _checkpoints.require_resumable_token_positions(manager, config)
    assert _checkpoint_markers.load_token_position_convention(tmp_path / "100" / "assets") == recorded
    manager.close()


def test_resuming_a_model_with_non_video_tokens_restores_a_checkpoint_that_records_the_current_convention(
    tmp_path: pathlib.Path,
):
    manager = _manager_holding_a_checkpoint(tmp_path, recorded=_joint_config.TOKEN_POSITION_CONVENTION)
    config = _joint_model_config()
    assert config.places_tokens_outside_the_video

    _checkpoints.require_resumable_token_positions(manager, config)
    restored = _restore_the_checkpoint(manager, config)

    assert int(restored.step) == 100
    manager.close()


def test_resuming_a_model_that_records_the_legacy_convention_is_refused_even_from_a_current_checkpoint(
    tmp_path: pathlib.Path,
):
    manager = _manager_holding_a_checkpoint(tmp_path, recorded=_joint_config.TOKEN_POSITION_CONVENTION)
    legacy_config = _joint_model_config(token_position_convention=_joint_config.LEGACY_TOKEN_POSITION_CONVENTION)

    with pytest.raises(ValueError, match="token position convention"):
        _restore_the_checkpoint(manager, legacy_config)
    manager.close()


def test_resuming_a_model_without_non_video_tokens_needs_no_token_position_record(tmp_path: pathlib.Path):
    manager = _manager_holding_a_checkpoint(tmp_path, recorded=None)
    model_config = _video_only_model_config()
    assert not model_config.places_tokens_outside_the_video

    restored = _restore_the_checkpoint(manager, model_config)

    assert int(restored.step) == 100
    manager.close()


def test_resuming_from_a_directory_without_a_checkpoint_is_refused(tmp_path: pathlib.Path):
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)

    with pytest.raises(FileNotFoundError, match="no checkpoint to resume from"):
        _checkpoints.require_resumable_token_positions(manager, _joint_model_config())
    manager.close()


def _checkpoint_step_directory(tmp_path: pathlib.Path) -> pathlib.Path:
    step_dir = tmp_path / "100"
    (step_dir / "params").mkdir(parents=True)
    return step_dir


def test_an_attested_checkpoint_records_the_convention_and_its_basis_and_passes_the_guard(tmp_path: pathlib.Path):
    step_dir = _checkpoint_step_directory(tmp_path)

    _checkpoint_markers.attest_token_position_convention(
        step_dir, _joint_config.TOKEN_POSITION_CONVENTION, attestation="trained at commit 50475582"
    )

    recorded = _checkpoint_markers.load_token_position_convention(step_dir / "assets")
    assert recorded == _joint_config.TOKEN_POSITION_CONVENTION
    attestation_path = step_dir / "assets" / _checkpoint_markers.TOKEN_POSITION_CONVENTION_ATTESTATION_FILENAME
    assert json.loads(attestation_path.read_text()) == {
        "attested_convention": _joint_config.TOKEN_POSITION_CONVENTION,
        "attestation": "trained at commit 50475582",
    }
    _checkpoints.require_current_token_positions_recorded_at(step_dir, _joint_model_config(), source="The checkpoint")


@pytest.mark.parametrize(
    "recorded", [_joint_config.TOKEN_POSITION_CONVENTION, _joint_config.LEGACY_TOKEN_POSITION_CONVENTION]
)
def test_an_attestation_never_replaces_a_recorded_convention(tmp_path: pathlib.Path, recorded: str):
    step_dir = _checkpoint_step_directory(tmp_path)
    _checkpoint_markers.save_token_position_convention(step_dir / "assets", recorded)

    with pytest.raises(ValueError, match="does not replace a record"):
        _checkpoint_markers.attest_token_position_convention(
            step_dir, _joint_config.TOKEN_POSITION_CONVENTION, attestation="trained at commit 50475582"
        )
    assert _checkpoint_markers.load_token_position_convention(step_dir / "assets") == recorded


def test_an_attestation_needs_a_known_convention_a_basis_and_a_checkpoint_directory(tmp_path: pathlib.Path):
    step_dir = _checkpoint_step_directory(tmp_path)
    current = _joint_config.TOKEN_POSITION_CONVENTION

    with pytest.raises(ValueError, match="convention must be one of"):
        _checkpoint_markers.attest_token_position_convention(
            step_dir, "other", attestation="trained at commit 50475582"
        )
    with pytest.raises(ValueError, match="needs the text saying why"):
        _checkpoint_markers.attest_token_position_convention(step_dir, current, attestation=" ")
    with pytest.raises(FileNotFoundError, match="not a checkpoint step directory"):
        _checkpoint_markers.attest_token_position_convention(
            tmp_path / "no_such_step", current, attestation="trained at commit 50475582"
        )
    assert _checkpoint_markers.load_token_position_convention(step_dir / "assets") is None


def test_a_checkpoint_without_a_record_is_refused_with_the_way_to_attest_it():
    with pytest.raises(ValueError, match=r"records no token position convention.*attest_token_position_convention"):
        _joint_config.require_current_token_positions_recorded(None, source="The checkpoint")


def test_a_checkpoint_recording_another_convention_is_refused_by_name():
    legacy = _joint_config.LEGACY_TOKEN_POSITION_CONVENTION

    with pytest.raises(ValueError, match=rf"records the '{legacy}' token position convention"):
        _joint_config.require_current_token_positions_recorded(legacy, source="The checkpoint")


@pytest.mark.parametrize("error_type", [google_exceptions.InternalServerError, google_exceptions.DeadlineExceeded])
@pytest.mark.parametrize("retry_succeeds", [False, True])
def test_retention_failure_preserves_sampler_and_allows_next_checkpoint(
    tmp_path, monkeypatch, caplog, error_type, retry_succeeds
):
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    events = []
    sampler_directory = tmp_path / "sampler"
    sampler_directory.mkdir()

    class _Coordinator:
        def save_checkpoint_state(self, step):
            (sampler_directory / str(step)).write_text(str(step))

        def commit_checkpoint_state(self, step):
            assert manager.metadata(step).commit_timestamp_nsecs > 0
            events.append(("commit", step))

        def abort_checkpoint_state(self, step):
            (sampler_directory / str(step)).unlink()
            events.append(("abort", step))

    coordinator = _Coordinator()

    def save(step):
        state, _ = _make_train_state(step, zero_params=False)
        state = dataclasses.replace(state, params=jax.tree.map(lambda value: value * step, state.params))
        assert _checkpoints.save_training_state(
            manager,
            critic_state=state,
            data_loader=_FakeLoader(),
            step=step,
            rolling_fragment_coordinator=coordinator,
        )
        _checkpoints.finish_training_state(manager, step=step, rolling_fragment_coordinator=coordinator)
        return state

    delete_steps = manager._checkpoint_deleter.delete_steps

    cleanup_attempts = 0

    def fail_after_deleting_old_model(steps):
        nonlocal cleanup_attempts
        delete_steps(steps)
        if steps:
            cleanup_attempts += 1
            if not retry_succeeds or cleanup_attempts == 1:
                raise error_type("injected GCS folder cleanup failure")

    retry = _checkpoints._CHECKPOINT_CLEANUP_RETRY.with_delay(initial=0, maximum=0).with_timeout(
        2 if retry_succeeds else 0
    )
    monkeypatch.setattr(_checkpoints, "_CHECKPOINT_CLEANUP_RETRY", retry)
    try:
        save(100)
        monkeypatch.setattr(manager._checkpoint_deleter, "delete_steps", fail_after_deleting_old_model)
        save(200)
        assert cleanup_attempts == (2 if retry_succeeds else 1)
        assert ("retention cleanup failed for old steps [100]" in caplog.text) is not retry_succeeds
        assert not (tmp_path / "100").exists()
        assert (sampler_directory / "200").read_text() == "200"
        assert tuple(manager.all_steps()) == (200,)

        monkeypatch.setattr(manager._checkpoint_deleter, "delete_steps", delete_steps)
        final_state = save(300)
        assert not (tmp_path / "200").exists()
        assert tuple(manager.all_steps()) == (300,)
        assert events == [("commit", 100), ("commit", 200), ("commit", 300)]
    finally:
        manager.close()

    resumed_manager = _checkpoints.open_checkpoint_manager(tmp_path)
    try:
        template, _ = _make_train_state(0, zero_params=True)
        with at.disable_typechecking():
            restored = _checkpoints.restore_state(
                resumed_manager,
                template,
                step=300,
                model_config=_video_only_model_config(),
            )
        assert int(restored.step) == 300
        np.testing.assert_array_equal(
            np.asarray(restored.params["kernel"].value), np.asarray(final_state.params["kernel"].value)
        )
        assert (sampler_directory / "300").read_text() == "300"
    finally:
        resumed_manager.close()


def test_cloud_write_failure_is_not_treated_as_retention_failure(tmp_path, monkeypatch):
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)

    def fail_model_finalization(self, step, steps_to_remove):
        raise google_exceptions.InternalServerError("injected model write failure")

    monkeypatch.setattr(_checkpoints.ocp.CheckpointManager, "_finalize", fail_model_finalization)
    try:
        with pytest.raises(google_exceptions.InternalServerError, match="model write failure"):
            manager._finalize(100, [50])
    finally:
        manager.close()


def test_the_orbax_internals_the_checkpoint_manager_overrides_exist(tmp_path):
    """Orbax 0.12.1 (the release `uv.lock` pins) finalizes a step through `CheckpointManager._finalize(step,
    steps_to_remove)` and deletes retired steps through `_checkpoint_deleter.delete_steps`, which `_CheckpointManager`
    overrides and calls. A release that moves them must fail here instead of turning the override into a no-op."""
    finalize_parameters = list(inspect.signature(_checkpoints.ocp.CheckpointManager._finalize).parameters)
    assert finalize_parameters == ["self", "step", "steps_to_remove"]
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    try:
        assert callable(manager._checkpoint_deleter.delete_steps)
    finally:
        manager.close()


# =============================================================================
# Restoring a model over the weights of a loaded model that shares its frozen trunk
# =============================================================================


class _SharedTrunkBackbone(nnx.Module):
    def __init__(self, *, expert_width: int, rngs: nnx.Rngs):
        # A kernel too large to compare (512 x 256 elements) and a bias small enough to.
        self.trunk = nnx.Linear(512, 256, rngs=rngs)
        self.mot_experts = nnx.Linear(256, expert_width, rngs=rngs)


class _SharedTrunkModel(nnx.Module):
    def __init__(self, *, expert_width: int, seed: int):
        self.backbone = _SharedTrunkBackbone(expert_width=expert_width, rngs=nnx.Rngs(seed))


def _abstract(state: nnx.State) -> nnx.State:
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), state)


def _restore_like(target: nnx.State, source: nnx.State) -> nnx.State:
    """What a checkpoint restore returns for `target`: `source`'s values, PLACEHOLDER where the target skips a leaf."""
    return jax.tree.map(
        lambda wanted, value: wanted if wanted is _checkpoints.ocp.PLACEHOLDER else value,
        target,
        source,
        is_leaf=lambda leaf: leaf is _checkpoints.ocp.PLACEHOLDER,
    )


def test_a_model_restored_over_a_loaded_models_trunk_takes_its_arrays_and_reads_only_its_own_experts():
    loaded = nnx.state(_SharedTrunkModel(expert_width=8, seed=0), nnx.Param)
    # The checkpoint's own trunk equals the loaded one; its experts are another model's.
    checkpoint = nnx.state(_SharedTrunkModel(expert_width=3, seed=1), nnx.Param)
    checkpoint["backbone"]["trunk"] = loaded["backbone"]["trunk"]

    plan = _checkpoints._share_params_with_loaded_model(_abstract(checkpoint), loaded)
    target = plan.restore_target
    assert target["backbone"]["trunk"]["kernel"].value is _checkpoints.ocp.PLACEHOLDER
    assert isinstance(target["backbone"]["trunk"]["bias"].value, jax.ShapeDtypeStruct)
    assert isinstance(target["backbone"]["mot_experts"]["kernel"].value, jax.ShapeDtypeStruct)

    filled = plan.fill(_restore_like(target, checkpoint))
    assert filled["backbone"]["trunk"]["kernel"].value is loaded["backbone"]["trunk"]["kernel"].value
    assert filled["backbone"]["trunk"]["bias"].value is loaded["backbone"]["trunk"]["bias"].value
    np.testing.assert_array_equal(
        filled["backbone"]["mot_experts"]["kernel"].value, checkpoint["backbone"]["mot_experts"]["kernel"].value
    )


def test_a_checkpoint_whose_trunk_is_not_the_loaded_models_is_refused():
    loaded = nnx.state(_SharedTrunkModel(expert_width=8, seed=0), nnx.Param)
    other_trunk = nnx.state(_SharedTrunkModel(expert_width=8, seed=1), nnx.Param)
    other_trunk["backbone"]["trunk"]["bias"].value = other_trunk["backbone"]["trunk"]["bias"].value + 1.0

    plan = _checkpoints._share_params_with_loaded_model(_abstract(other_trunk), loaded)

    with pytest.raises(ValueError, match="not trained on the same frozen weights: backbone/trunk/bias"):
        plan.fill(_restore_like(plan.restore_target, other_trunk))


def test_a_shared_parameter_must_have_the_restore_targets_shape_and_dtype():
    loaded = nnx.state(_SharedTrunkModel(expert_width=8, seed=0), nnx.Param)
    bfloat16_target = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, jnp.bfloat16), loaded)

    with pytest.raises(ValueError, match="differ in shape or dtype"):
        _checkpoints._share_params_with_loaded_model(bfloat16_target, loaded)


def test_sharing_needs_a_parameter_small_enough_to_compare():
    loaded = nnx.state(_SharedTrunkModel(expert_width=8, seed=0), nnx.Param)
    without_bias = _abstract(loaded)
    del without_bias["backbone"]["trunk"]["bias"]

    with pytest.raises(ValueError, match="small enough to compare"):
        _checkpoints._share_params_with_loaded_model(without_bias, loaded)


def test_a_leaf_the_restore_target_already_skips_stays_skipped():
    loaded = nnx.state(_SharedTrunkModel(expert_width=8, seed=0), nnx.Param)
    target = _abstract(loaded)
    target["backbone"]["trunk"]["kernel"].value = _checkpoints.ocp.PLACEHOLDER

    plan = _checkpoints._share_params_with_loaded_model(target, loaded)

    assert plan.restore_target["backbone"]["trunk"]["kernel"].value is _checkpoints.ocp.PLACEHOLDER
    filled = plan.fill(_restore_like(plan.restore_target, loaded))
    assert filled["backbone"]["trunk"]["kernel"].value is _checkpoints.ocp.PLACEHOLDER
