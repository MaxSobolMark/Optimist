"""Checkpoint persistence, restoration, and rolling-data durability coordination."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import concurrent.futures as futures
import copy
import dataclasses
import hashlib
import json
import logging
import math
from typing import Any, Protocol

from etils import epath
import flax.nnx as nnx
from google.api_core import exceptions as google_exceptions
from google.api_core import retry as google_retry
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from orbax.checkpoint._src.metadata import array_metadata_store as _array_metadata_store
import orbax.checkpoint.checkpoint_utils as checkpoint_utils
import orbax.checkpoint.future as future

import optimist.training.checkpoint_markers as _checkpoint_markers
import optimist.training.config as _config
import optimist.training.init_state as _init_state
import optimist.training.utils as training_utils
import optimist.training.weight_loaders as _weight_loaders
import optimist.video_prediction.joint.config as _joint_config
from optimist_core import array_typing as at
import optimist_core.normalize as _normalize
from optimist_data import lerobot_loader as _lerobot_loader
import optimist_data.host_coordination as _host_coordination
import optimist_data.latent_queue as _latent_queue
from optimist_data.rolling_fragments import coordinator as _rolling_fragment_coordinator

_VAE_PARAMS_KEY = "vae"
_QUEUE_METADATA_KEYS = {"latent_queue", "latent_queue_sha256"}
_TRAINING_METADATA_KEYS = _QUEUE_METADATA_KEYS | {"training_rng"}
_CHECKPOINT_TIMEOUT_MS = 2 * 60 * 60 * 1000
_CHECKPOINT_CLEANUP_RETRY = google_retry.Retry(
    predicate=lambda error: (
        google_retry.if_transient_error(error) or isinstance(error, google_exceptions.DeadlineExceeded)
    ),
    initial=1.0,
    maximum=5.0,
    timeout=30.0,
)


class _CheckpointManager(ocp.CheckpointManager):
    """Keep cloud retention failures separate from checkpoint durability.

    Overrides Orbax's private `CheckpointManager._finalize` and calls its private `_checkpoint_deleter`, so it is tied
    to the Orbax release pinned in `uv.lock` (orbax-checkpoint 0.12.1).
    `test_the_orbax_internals_the_checkpoint_manager_overrides_exist` fails when a release moves either.
    """

    def _finalize(self, step: int, steps_to_remove: list[int]) -> None:
        # Orbax otherwise propagates deletion failures through the same future as
        # model writes, causing a durable checkpoint's sampler state to be aborted.
        super()._finalize(step, [])
        try:
            _CHECKPOINT_CLEANUP_RETRY(self._checkpoint_deleter.delete_steps)(steps_to_remove)
        except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
            logging.warning(
                "Checkpoint %d is committed, but retention cleanup failed for old steps %s. "
                "The committed checkpoint and sampler state remain valid.",
                step,
                steps_to_remove,
                exc_info=True,
            )


def _primary_checkpoint_decision(stage: str, decide: Callable[[], bool]) -> bool:
    """Run a shared filesystem decision once and propagate its outcome or error before hosts proceed."""
    if jax.process_count() == 1:
        return decide()
    result = _host_coordination.run_coordinated(
        stage, lambda: decide() if jax.process_index() == 0 else False, timeout_ms=_CHECKPOINT_TIMEOUT_MS
    )
    return bool(_host_coordination.allgather_int(int(result), stage=stage, timeout_ms=_CHECKPOINT_TIMEOUT_MS)[0])


def make_checkpoint_manager(
    checkpoint_dir: epath.Path,
    options: ocp.CheckpointManagerOptions,
) -> ocp.CheckpointManager:
    """Build a CheckpointManager with the standard assets/train_state/params item handlers."""
    type_handler_registry = ocp.type_handlers.create_type_handler_registry(
        *((ty, ocp.type_handlers.get_type_handler(ty)) for ty in ocp.type_handlers.supported_types())
    )
    type_handler_registry.add(
        jax.Array,
        ocp.type_handlers.ArrayHandler(
            use_replica_parallel=False,
            array_metadata_store=_array_metadata_store.Store(),
        ),
        override=True,
    )
    return _CheckpointManager(
        checkpoint_dir,
        item_handlers={
            "assets": CallbackHandler(),
            "train_state": ocp.PyTreeCheckpointHandler(type_handler_registry=type_handler_registry),
            "params": ocp.PyTreeCheckpointHandler(type_handler_registry=type_handler_registry),
        },
        options=options,
    )


def open_checkpoint_manager(checkpoint_dir: epath.Path | str) -> ocp.CheckpointManager:
    """Open an existing checkpoint directory; the caller must close the returned manager."""
    return make_checkpoint_manager(
        epath.Path(checkpoint_dir),
        ocp.CheckpointManagerOptions(create=False),
    )


def initialize_checkpoint_dir(
    checkpoint_dir: epath.Path | str,
    *,
    keep_period: int | None,
    overwrite: bool,
    resume: bool,
    recover_initial: bool = False,
) -> tuple[ocp.CheckpointManager, bool]:
    """Prepare a shared checkpoint directory and report whether training should resume.

    When `overwrite` is true, process zero deletes any existing directory before
    all processes synchronize. Initial recovery reuses a run directory only
    before the first checkpoint. The caller owns the returned manager.
    """
    checkpoint_dir = epath.Path(checkpoint_dir)
    # Only resolve local paths - GCS paths don't need resolution and resolve() can mangle them
    if not str(checkpoint_dir).startswith("gs://"):
        checkpoint_dir = checkpoint_dir.resolve()

    # A delayed host could see the directory created by process zero and mistake it for a previous run.
    def prepare_directory() -> bool:
        if recover_initial:
            if overwrite or resume:
                raise ValueError("--recover-initial cannot overwrite or resume a checkpoint.")
            if not checkpoint_dir.is_dir():
                raise FileNotFoundError(
                    f"--recover-initial requires the original checkpoint directory: {checkpoint_dir}"
                )
            # A partial write or a legacy step zero may not appear in Orbax's list of trained steps.
            for entry in checkpoint_dir.iterdir():
                if entry.name != "wandb_id.txt" or not entry.is_file():
                    raise FileExistsError(
                        f"--recover-initial requires an empty checkpoint directory except for wandb_id.txt. Found {entry}."
                    )
            return False
        if checkpoint_dir.exists():
            if overwrite:
                checkpoint_dir.rmtree()
                logging.info("Wiped checkpoint directory %s", checkpoint_dir)
            elif resume:
                return True
            else:
                raise FileExistsError(
                    f"Checkpoint directory {checkpoint_dir} already exists. Use --overwrite or --resume "
                    "to indicate how to handle it."
                )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return False

    resuming = _primary_checkpoint_decision("prepare checkpoint directory", prepare_directory)
    mngr = make_checkpoint_manager(
        checkpoint_dir,
        ocp.CheckpointManagerOptions(
            max_to_keep=1,
            keep_period=keep_period,
            create=False,
            async_options=ocp.AsyncOptions(timeout_secs=_CHECKPOINT_TIMEOUT_MS // 1000),
        ),
    )

    def has_training_checkpoint() -> bool:
        latest = mngr.latest_step()
        return latest is not None and is_trained_checkpoint(mngr, latest)

    if resuming:
        resuming = _primary_checkpoint_decision("check for a resumable checkpoint", has_training_checkpoint)
        if not resuming:
            logging.info("No resumable training checkpoint found. Starting from initialization.")

    return mngr, resuming


def _cursor_digest(step: int, cursors: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps([step, cursors], sort_keys=True).encode()).hexdigest()


def _queue_metadata(loader: _latent_queue.LatentQueueDataLoader, step: int) -> dict[str, Any]:
    # Orbax writes one shared metadata record. No host can retire a bundle until its own position
    # and every other host's acknowledged position have been persisted with the same model step.
    encoded = _host_coordination.run_coordinated(
        f"snapshot latent queue at {step}",
        lambda: json.dumps(loader.checkpoint_cursor()),
        timeout_ms=_CHECKPOINT_TIMEOUT_MS,
    )
    cursors = [
        json.loads(item)
        for item in _host_coordination.allgather_text(
            encoded, stage=f"latent queue cursors at {step}", timeout_ms=_CHECKPOINT_TIMEOUT_MS
        )
    ]
    if any(cursor["host"] != host for host, cursor in enumerate(cursors)):
        raise ValueError("Latent queue cursor does not match its trainer host.")
    return {"latent_queue": cursors, "latent_queue_sha256": _cursor_digest(step, cursors)}


def _training_metadata(checkpoint_manager: ocp.CheckpointManager, step: int) -> dict[str, Any]:
    """Read a committed step without traversing the writer's in-memory item handlers.

    On GCS only the primary writer finalizes Orbax's composite item paths. Other hosts can still see
    temporary items through manager.metadata() after wait_until_finished().
    """
    directory = checkpoint_manager.directory / str(step)
    return ocp.metadata.get_step_metadata(directory).custom_metadata or {}


def is_trained_checkpoint(checkpoint_manager: ocp.CheckpointManager, step: int) -> bool:
    """A one-update run saves at zero, where legacy initialization markers have no training metadata."""
    return step > 0 or (
        step == 0 and not _TRAINING_METADATA_KEYS.isdisjoint(_training_metadata(checkpoint_manager, step))
    )


def restore_queue_cursor(checkpoint_manager: ocp.CheckpointManager, step: int) -> dict[str, Any] | None:
    """Read this host's cursor, allowing older checkpoints without any queue metadata."""
    metadata = _training_metadata(checkpoint_manager, step)
    if _QUEUE_METADATA_KEYS.isdisjoint(metadata):
        return None
    cursors = metadata.get("latent_queue")
    if (
        not isinstance(cursors, list)
        or len(cursors) != jax.process_count()
        or any(not isinstance(item, dict) or item.get("host") != host for host, item in enumerate(cursors))
        or metadata.get("latent_queue_sha256") != _cursor_digest(step, cursors)
    ):
        raise ValueError(f"Invalid latent queue cursors or changed trainer host count in checkpoint {step}.")
    return cursors[jax.process_index()]


def commit_queue_cursor(loader: _latent_queue.LatentQueueDataLoader, step: int, cursor: dict[str, Any]) -> None:
    """Retire only the checkpointed prefix. Repeat on resume if the trainer died during cleanup."""
    _host_coordination.run_coordinated(
        f"commit latent queue at {step}",
        lambda: loader.commit_checkpoint(cursor),
        timeout_ms=_CHECKPOINT_TIMEOUT_MS,
    )


def save_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _lerobot_loader.DataLoader,
    step: int,
    rolling_fragment_coordinator: _rolling_fragment_coordinator.RollingFragmentPlanCoordinator | None = None,
    *,
    next_rng: at.KeyArrayLike | None = None,
) -> bool:
    """Prepare rolling-fragment progress and submit the matching model checkpoint.

    Returns false without mutating coordinator state when Orbax declines the step
    in its preflight. Once that state is prepared, any submission failure aborts
    it so it cannot later advance the rolling retirement frontier.

    The assets record this code's token position convention for every checkpoint. That is true of the state being
    saved because the model only builds under the current convention, its warm starts copy tokens only from
    checkpoints that record it, and a resume restores only a checkpoint that records it (`restore_state`).
    """
    if not checkpoint_manager.should_save(step):
        return False

    prepared_coordinator = None
    try:
        if rolling_fragment_coordinator is not None:
            rolling_fragment_coordinator.save_checkpoint_state(step)
            prepared_coordinator = rolling_fragment_coordinator

        def save_assets(directory: epath.Path):
            # Save the normalization stats.
            data_config = data_loader.data_config()
            norm_stats = data_config.norm_stats
            if norm_stats is not None and data_config.asset_id is not None:
                _normalize.save(directory / data_config.asset_id, norm_stats)
            _checkpoint_markers.save_pose_convention(directory)
            _checkpoint_markers.save_token_position_convention(directory)

        # Split params that can be used for inference into a separate item.
        with at.disable_typechecking():
            items = {"assets": save_assets, **_saved_items(state)}
        # Store the loop key atomically with the step. It is independent of model and optimizer sharding.
        metadata = None
        if next_rng is not None:
            metadata = {
                "training_rng": {
                    "impl": str(jax.random.key_impl(next_rng)),
                    "words": jax.random.key_data(next_rng).tolist(),
                }
            }
        if isinstance(data_loader, _latent_queue.LatentQueueDataLoader) and data_loader.durable:
            if metadata is None:
                raise ValueError("A durable latent queue checkpoint requires the next training RNG.")
            metadata.update(_queue_metadata(data_loader, step))
        accepted = checkpoint_manager.save(step, items, custom_metadata=metadata)
        if accepted is not True:
            raise RuntimeError(f"Checkpoint manager declined step {step} after should_save() accepted it.")
    except Exception:
        if prepared_coordinator is not None:
            prepared_coordinator.abort_checkpoint_state(step)
        raise
    return True


def save_training_state(
    checkpoint_manager: ocp.CheckpointManager,
    *,
    critic_state: training_utils.TrainState,
    data_loader: _lerobot_loader.DataLoader,
    step: int,
    rolling_fragment_coordinator: _rolling_fragment_coordinator.RollingFragmentPlanCoordinator | None = None,
    next_rng: at.KeyArrayLike | None = None,
) -> bool:
    """Submit a complete training checkpoint without waiting for it to become durable.

    Returns false without changing the rolling frontier when Orbax declines the step during preflight. Otherwise
    Orbax writes the checkpoint in the background while training continues, and `finish_training_state` must
    follow, at the latest before the next save, to commit the step's rolling-fragment frontier once the checkpoint
    is durable. A submission failure aborts the prepared frontier.
    """
    return save_state(
        checkpoint_manager, critic_state, data_loader, step, rolling_fragment_coordinator, next_rng=next_rng
    )


def finish_training_state(
    checkpoint_manager: ocp.CheckpointManager,
    *,
    step: int,
    data_loader: _lerobot_loader.DataLoader | None = None,
    rolling_fragment_coordinator: _rolling_fragment_coordinator.RollingFragmentPlanCoordinator | None = None,
) -> None:
    """Wait for the checkpoint `save_training_state` submitted at `step`, then commit its rolling frontier.

    A failed write aborts the prepared frontier so data retirement cannot advance past an unavailable checkpoint.
    """
    if isinstance(data_loader, _latent_queue.LatentQueueDataLoader) and data_loader.durable:

        def wait_for_cursor() -> dict[str, Any]:
            checkpoint_manager.wait_until_finished()
            # The loader may already have acknowledged later batches while the checkpoint was writing.
            cursor = restore_queue_cursor(checkpoint_manager, step)
            if cursor is None:
                raise ValueError(f"Missing latent queue cursor after writing checkpoint {step}.")
            return cursor

        cursor = _host_coordination.run_coordinated(
            f"confirm latent queue checkpoint {step}", wait_for_cursor, timeout_ms=_CHECKPOINT_TIMEOUT_MS
        )
        commit_queue_cursor(data_loader, step, cursor)
        return
    try:
        checkpoint_manager.wait_until_finished()
    except Exception:
        if rolling_fragment_coordinator is not None:
            rolling_fragment_coordinator.abort_checkpoint_state(step)
        raise
    if rolling_fragment_coordinator is not None:
        rolling_fragment_coordinator.commit_checkpoint_state(step)


def raise_if_checkpoint_write_failed(
    checkpoint_manager: ocp.CheckpointManager,
    *,
    step: int,
    rolling_fragment_coordinator: _rolling_fragment_coordinator.RollingFragmentPlanCoordinator | None = None,
) -> None:
    """Raise if this host's background write of the checkpoint submitted at `step` has already failed.

    Orbax raises a background write's error only when asked, through `wait_until_finished` or `check_for_errors`.
    Until the next `wait_until_finished` the hosts whose writes succeeded wait for the failed ones at a barrier until
    the save timeout, and training continues without a usable checkpoint.
    Raising on the failed host instead ends the job right away. Like `finish_training_state`, a failure aborts the
    prepared rolling frontier.
    """
    try:
        checkpoint_manager.check_for_errors()
    except Exception:
        if rolling_fragment_coordinator is not None:
            rolling_fragment_coordinator.abort_checkpoint_state(step)
        raise


def _to_saved_layout(saved_tree: Any, item: Any) -> Any:
    """`item`'s leaves arranged in the saved tree's own dicts and lists, leaving out entries `item` lacks.

    Orbax's partial restore trims the saved tree to the target, but cannot match the custom pytree nodes of a
    train state (nnx variables, optax states) against the plain containers the saved metadata holds. A target
    built from the saved containers sidesteps that; every leaf `item` has must exist in the checkpoint.
    """
    item_leaves = ocp.tree.to_flat_dict(item)
    placed: set[tuple[str, ...]] = set()

    def trim_to_item(node: Any, path: tuple[str, ...]) -> Any:
        if isinstance(node, dict):
            children = {key: trim_to_item(child, (*path, str(key))) for key, child in node.items()}
            return {key: child for key, child in children.items() if child is not None} or None
        if isinstance(node, list | tuple):
            children = [trim_to_item(child, (*path, str(index))) for index, child in enumerate(node)]
            return children if any(child is not None for child in children) else None
        if path in item_leaves:
            placed.add(path)
            return item_leaves[path]
        return None

    target = trim_to_item(saved_tree, ())
    missing = sorted(set(item_leaves) - placed)
    if missing:
        raise ValueError(f"The checkpoint lacks {len(missing)} entries of the restore target, e.g. {missing[:5]}.")
    return {} if target is None else target


def _saved_entries_missing_from(saved_tree: Any, item: Any) -> list[tuple[str, ...]]:
    """Paths of the saved tree's entries, empty ones included, that `item` does not have."""
    item_paths = set(ocp.tree.to_flat_dict(item, keep_empty_nodes=True))
    return [path for path in ocp.tree.to_flat_dict(saved_tree, keep_empty_nodes=True) if path not in item_paths]


def _holds_no_data(saved_leaf: Any) -> bool:
    """Whether a saved metadata leaf is an empty value (None or an empty container), which carries nothing to restore."""
    return saved_leaf is None or (isinstance(saved_leaf, dict | list | tuple) and not saved_leaf)


def _from_saved_layout(restored: Any, item: Any) -> Any:
    """Rebuild `item`'s structure from a restore into `_to_saved_layout`'s containers."""
    restored_leaves = ocp.tree.to_flat_dict(restored)
    return jax.tree.unflatten(jax.tree.structure(item), [restored_leaves[path] for path in ocp.tree.to_flat_dict(item)])


def require_current_token_positions_recorded_at(
    checkpoint_step_dir: epath.Path | str, model_config: Any, *, source: str
) -> None:
    """Refuse the checkpoint step at `checkpoint_step_dir` unless it can serve or continue `model_config`'s weights.

    `model_config` is the model config the checkpoint's weights are loaded into. A joint video model whose backbone
    carries tokens placed by the token position convention (`JointVideoModelConfig.places_tokens_outside_the_video`)
    needs a config that records the current convention and a checkpoint whose assets record it, since those tokens load
    into the same shapes under any convention and would read other positions. A model without such tokens needs
    nothing.
    """
    model_config.require_current_token_positions()
    if not model_config.places_tokens_outside_the_video:
        return
    _joint_config.require_current_token_positions_recorded(
        _checkpoint_markers.load_token_position_convention(epath.Path(checkpoint_step_dir) / "assets"), source=source
    )


def require_resumable_token_positions(
    checkpoint_manager: ocp.CheckpointManager, model_config: Any, step: int | None = None
) -> None:
    """Refuse to resume `model_config`'s training from a checkpoint that does not record the current token position
    convention (`require_current_token_positions_recorded_at`).

    `step` is the step to resume from, the latest when None. The check reads the checkpoint, not the config: a config
    that says it follows the current convention can still be resumed from weights trained under another, and the next
    save would then record them as current (`save_state` writes this code's convention unconditionally, which is
    right only because every state it saves was built or restored under it).
    """
    resume_step = checkpoint_manager.latest_step() if step is None else step
    if resume_step is None:
        raise FileNotFoundError(f"{checkpoint_manager.directory} holds no checkpoint to resume from.")
    checkpoint_step_dir = checkpoint_manager.directory / str(resume_step)
    require_current_token_positions_recorded_at(
        checkpoint_step_dir, model_config, source=f"The checkpoint {checkpoint_step_dir} being resumed"
    )


def restore_training_rng(checkpoint_manager: ocp.CheckpointManager, step: int) -> jax.Array | None:
    """Read the next loop key, or report a legacy checkpoint with no record of draws during validation."""
    metadata = _training_metadata(checkpoint_manager, step)
    if "training_rng" not in metadata:
        if not _QUEUE_METADATA_KEYS.isdisjoint(metadata):
            raise ValueError(f"Missing training RNG in latent queue checkpoint {step}.")
        logging.warning(
            "Checkpoint %d predates training RNG tracking. Restarting the random stream from the configured seed. "
            "The interrupted trajectory cannot be reproduced exactly.",
            step,
        )
        return None
    record = metadata["training_rng"]
    try:
        words = record["words"]
        impl = record["impl"]
        if (
            not isinstance(impl, str)
            or not isinstance(words, list)
            or not all(type(word) is int and 0 <= word < 2**32 for word in words)
        ):
            raise ValueError("Expected an RNG implementation and unsigned 32-bit key words.")
        return jax.random.wrap_key_data(jnp.asarray(words, dtype=jnp.uint32), impl=impl)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid training RNG metadata in checkpoint {step}: {record!r}") from exc


def restore_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _lerobot_loader.DataLoader | None = None,
    step: int | None = None,
    *,
    model_config: Any,
    state_sharding: training_utils.TrainState | None = None,
    partial_restore: bool = False,
) -> training_utils.TrainState:
    """Restore train state from checkpoint.

    ``model_config`` is the config of the model being trained; a joint video model with tokens placed by the token
    position convention is restored only from a checkpoint that records the current one
    (`require_resumable_token_positions`), before anything is read from it.

    ``partial_restore`` restores only the entries ``state`` has, ignoring any others the checkpoint holds. Without it,
    saved entries ``state`` lacks are ignored only when they hold no data (a None or an empty container): train states
    saved before fields were removed carry those fields as such empty entries. A missing entry that holds data is
    refused.

    When ``state_sharding`` is provided, attaches the (current-mesh) sharding
    objects to the abstract ``jax.ShapeDtypeStruct`` leaves of ``state``
    before constructing orbax restore args. This makes resume-across-mesh-shape
    work (e.g. checkpoint saved on a v5e-128 (4x32) mesh restored onto a
    v5e-64 (2x32) mesh): without it, ``construct_restore_args`` extracts
    sharding via ``leaf.sharding`` on the abstract shapes, gets ``None`` for
    every leaf, and orbax fails with ``sharding ... Got None``.
    """
    del data_loader
    require_resumable_token_positions(checkpoint_manager, model_config, step)

    if state_sharding is not None:

        def _attach_sharding(leaf, sharding):
            if not isinstance(leaf, jax.ShapeDtypeStruct):
                return leaf
            if sharding is None:
                return leaf
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)

        state = jax.tree.map(
            _attach_sharding,
            state,
            state_sharding,
            is_leaf=lambda x: isinstance(x, jax.sharding.Sharding),
        )

    with at.disable_typechecking():
        items = _saved_items(state)
        restore_step = checkpoint_manager.latest_step() if step is None else step
        saved_items = checkpoint_manager.item_metadata(restore_step)
        saved_only = {name: _saved_entries_missing_from(saved_items[name].tree, item) for name, item in items.items()}
        if not partial_restore:
            saved_only_with_data = [
                (name, path)
                for name, paths in saved_only.items()
                for path in paths
                if not _holds_no_data(ocp.tree.to_flat_dict(saved_items[name].tree, keep_empty_nodes=True)[path])
            ]
            if saved_only_with_data:
                raise ValueError(
                    f"Checkpoint step {restore_step} holds {len(saved_only_with_data)} entries with data that the train "
                    f"state does not have, e.g. {saved_only_with_data[:5]}. Restore with partial restore to drop them."
                )
        # The saved layout drops what the train state lacks; a target with the train state's own layout would not.
        restores_through_saved_layout = partial_restore or any(saved_only.values())
        if restores_through_saved_layout:
            targets = {name: _to_saved_layout(saved_items[name].tree, item) for name, item in items.items()}
        else:
            targets = items
        restored = checkpoint_manager.restore(
            step,
            items=targets,
            restore_kwargs={
                name: {
                    "restore_args": checkpoint_utils.construct_restore_args(target),
                    "partial_restore": restores_through_saved_layout,
                }
                for name, target in targets.items()
            },
        )
        if restores_through_saved_layout:
            restored = {name: _from_saved_layout(restored[name], item) for name, item in items.items()}
    return _merge_params(
        restored["train_state"][_SAVED_MODEL_KEY], restored["params"]["params"][_SAVED_MODEL_KEY]["params"]
    )


def load_norm_stats(assets_dir: epath.Path | str, asset_id: str) -> dict[str, _normalize.NormStats] | None:
    norm_stats_dir = epath.Path(assets_dir) / asset_id
    norm_stats = _normalize.load(norm_stats_dir)
    logging.info(f"Loaded norm stats from {norm_stats_dir}")
    return norm_stats


class Callback(Protocol):
    def __call__(self, directory: epath.Path) -> None: ...


class CallbackHandler(ocp.AsyncCheckpointHandler):
    """A CheckpointHandler for calling an arbitrary function asynchronously. Only for saving, not for restoring."""

    def save(self, directory: epath.Path, args: CallbackSave):
        if jax.process_index() == 0:
            args.callback(directory)

    async def async_save(self, directory: epath.Path, args: CallbackSave) -> list[futures.Future]:
        return [future.CommitFutureAwaitingContractedSignals(asyncio.to_thread(self.save, directory, args))]

    def restore(self, *args, **kwargs):
        raise NotImplementedError("CallbackHandler does not support restore")


@ocp.args.register_with_handler(CallbackHandler, for_save=True)
@dataclasses.dataclass
class CallbackSave(ocp.args.CheckpointArgs):
    callback: Callback


@ocp.args.register_with_handler(CallbackHandler, for_restore=True)
class CallbackRestore(ocp.args.CheckpointArgs): ...


# Checkpoints keep the trained model's state under this key, inside both the `train_state` and `params` items, as they
# did when a train state could also hold a separately trained policy; the key stays so those checkpoints still load.
_SAVED_MODEL_KEY = "critic"


def _saved_items(state: training_utils.TrainState) -> dict[str, Any]:
    """The `train_state` and `params` checkpoint items of `state`, with its inference params split into `params`."""
    train_state, params = _split_params(state)
    return {
        "train_state": {_SAVED_MODEL_KEY: train_state},
        "params": {"params": {_SAVED_MODEL_KEY: {"params": params}}},
    }


def _split_params(state: training_utils.TrainState) -> tuple[training_utils.TrainState, at.Params]:
    if state.ema_params is not None:
        inference_params = state.ema_params
        train_state = dataclasses.replace(state, ema_params=None)
    else:
        inference_params = state.params
        train_state = dataclasses.replace(state, params={})
    return train_state, inference_params


def _merge_params(train_state: training_utils.TrainState, inference_params: at.Params) -> training_utils.TrainState:
    # `_split_params` leaves live params in train state only when it saved EMA params for inference.
    if train_state.params:
        return dataclasses.replace(train_state, ema_params=inference_params)
    return dataclasses.replace(train_state, params=inference_params)


def _inference_params_and_sharding(
    state: training_utils.TrainState, sharding_tree: training_utils.TrainState
) -> tuple[nnx.State, nnx.State]:
    """Select the params (and their matching sharding subtree) to load for inference.

    Prefers `ema_params` over the live `params`, matching the split convention in
    `_split_params`/`save_state`.
    """
    if state.ema_params is not None:
        return state.ema_params, sharding_tree.ema_params
    return state.params, sharding_tree.params


@dataclasses.dataclass(frozen=True)
class ValidationRestoreSpec:
    """Checkpoint restore target and asset-backed state for validation-only runs."""

    critic_model_def: nnx.GraphDef[nnx.Module]
    critic_params_sharding: nnx.State
    params_item_shape: dict[str, Any]
    restore_args: at.PyTree[ocp.RestoreArgs]
    frozen_vae_params: nnx.State | None
    partial_restore: bool


def _without_state_key(state: nnx.State, key: str) -> nnx.State:
    return nnx.State({name: value for name, value in state.items() if name != key})


def _load_and_place_frozen_vae_params(
    vae_params_path: str,
    vae_state_shape: nnx.State,
    vae_state_sharding: at.PyTree[jax.sharding.Sharding],
) -> nnx.State:
    """Load the frozen VAE asset and place it in the requested global shardings.

    Only the `nnx.Param` leaves come from the asset. The asset holds no other module state, such as the dropout
    RNG in the LTX VAE's resnet blocks (rate 0, so its value never matters): RNG keys start from keys split off
    `jax.random.key(0)` and every other leaf from zeros.
    """
    params_shape, other_state_shape = nnx.split_state(vae_state_shape, nnx.Param, ...)
    params_sharding, other_state_sharding = nnx.split_state(vae_state_sharding, nnx.Param, ...)
    loaded = _weight_loaders.load_frozen_vae_params(vae_params_path, params_shape.to_pure_dict())
    vae_params = copy.deepcopy(params_shape)
    vae_params.replace_by_pure_dict(loaded)
    vae_params = jax.tree.map(
        lambda value, reference: np.asarray(value, dtype=reference.dtype),
        vae_params,
        params_shape,
    )
    vae_params = _init_state.place_process_replicated_arrays(vae_params, params_sharding)

    def place_initial_value(reference: jax.ShapeDtypeStruct, sharding: jax.sharding.Sharding) -> jax.Array:
        if jax.dtypes.issubdtype(reference.dtype, jax.dtypes.prng_key):
            # A typed key created inside a global mesh cannot be resharded as process-local data.
            key = jax.random.split(jax.random.key(0), reference.shape)
            words = np.asarray(jax.random.key_data(key))
            placed = jax.make_array_from_process_local_data(sharding, words, words.shape)
            return jax.random.wrap_key_data(placed, impl=jax.random.key_impl(key))
        zeros = np.zeros(reference.shape, reference.dtype)
        return jax.make_array_from_process_local_data(sharding, zeros, zeros.shape)

    other_state = jax.tree.map(place_initial_value, other_state_shape, other_state_sharding)
    return nnx.merge_state(vae_params, other_state)


def build_validation_restore_spec(
    config: _config.TrainConfig,
    init_result: _init_state.InitTrainStateResult,
) -> ValidationRestoreSpec:
    """Build the parameter target used to restore validation checkpoints.

    Frozen VAE parameters are loaded from the configured asset and omitted from
    the Orbax target because online-encoding checkpoints may store only the VAE
    encoder. Omitting that subtree automatically enables partial restore; the
    training config may independently request partial restoration.
    """
    critic_params_shape, critic_params_sharding = _inference_params_and_sharding(
        init_result.train_state,
        init_result.sharding,
    )
    full_critic_params_sharding = critic_params_sharding
    frozen_vae_params = None
    if _VAE_PARAMS_KEY in critic_params_shape:
        frozen_vae_params = _load_and_place_frozen_vae_params(
            config.model.backbone.vae_params_path,
            critic_params_shape[_VAE_PARAMS_KEY],
            critic_params_sharding[_VAE_PARAMS_KEY],
        )
        critic_params_shape = _without_state_key(critic_params_shape, _VAE_PARAMS_KEY)
        critic_params_sharding = _without_state_key(critic_params_sharding, _VAE_PARAMS_KEY)

    params_shape = {_SAVED_MODEL_KEY: {"params": critic_params_shape}}
    params_sharding = {_SAVED_MODEL_KEY: {"params": critic_params_sharding}}
    params_item_shape = {"params": params_shape}
    params_item_sharding = {"params": params_sharding}
    return ValidationRestoreSpec(
        critic_model_def=init_result.train_state.model_def,
        critic_params_sharding=full_critic_params_sharding,
        params_item_shape=params_item_shape,
        restore_args=checkpoint_utils.construct_restore_args(params_item_shape, params_item_sharding),
        frozen_vae_params=frozen_vae_params,
        partial_restore=config.validation_partial_restore or frozen_vae_params is not None,
    )


def restore_validation_state(
    checkpoint_manager: ocp.CheckpointManager,
    step: int,
    spec: ValidationRestoreSpec,
) -> nnx.State:
    """Restore a checkpoint's critic parameters for validation, with the frozen VAE put back when it was left out."""
    restored_params_item = checkpoint_manager.restore(
        step,
        items={"params": spec.params_item_shape},
        restore_kwargs={
            "params": {
                "restore_args": spec.restore_args,
                "partial_restore": spec.partial_restore,
            }
        },
    )["params"]
    restored_params = restored_params_item.get("params", restored_params_item)
    restored_critic = restored_params[_SAVED_MODEL_KEY]
    critic_params = restored_critic["params"]
    if spec.frozen_vae_params is not None:
        critic_params = nnx.State({**critic_params, _VAE_PARAMS_KEY: spec.frozen_vae_params})
    return critic_params


# Shared leaves of at most this many elements are still read from the checkpoint and compared with the loaded model's,
# a cheap check that the two checkpoints hold the same frozen weights (norm scales and biases differ between
# differently trained trunks); larger shared leaves are taken unchecked.
_MAX_ELEMENTS_OF_A_COMPARED_SHARED_LEAF = 1 << 16
# Subtrees a model never takes from another: its MoT experts, their Polyak targets and its value head are its own, and
# its frozen VAE comes from its asset. Every other parameter at a path the loaded model also holds is taken from it, so
# the two models must hold the same frozen weights there.
_UNSHARED_PARAM_SUBTREES = frozenset({"mot_experts", "mot_target_experts", "value_function", _VAE_PARAMS_KEY})


def _normalized_param_path(path: tuple[Any, ...]) -> tuple[str | int, ...]:
    """A parameter's key path with integer keys as ints and without the `value` entry of its nnx variable, so that
    the paths of a restore target and of a live model's state name a parameter the same way."""
    parts: list[str | int] = []
    for entry in path:
        part = getattr(entry, "key", getattr(entry, "name", getattr(entry, "idx", entry)))
        parts.append(int(part) if isinstance(part, str) and part.isdigit() else part)
    if parts and parts[-1] == "value":
        parts.pop()
    return tuple(parts)


@dataclasses.dataclass(frozen=True)
class _SharedParamsRestore:
    """A restore target that skips the parameters another loaded model supplies, and the step that puts them in.

    `restore_target` reads `ocp.PLACEHOLDER` at every shared leaf larger than `_MAX_ELEMENTS_OF_A_COMPARED_SHARED_LEAF`;
    the smaller shared leaves are read and `fill` requires them to equal the loaded model's before replacing every
    shared leaf by the loaded model's array.
    """

    restore_target: nnx.State
    shared_arrays: dict[tuple[str | int, ...], jax.Array]
    compared_paths: frozenset[tuple[str | int, ...]]

    def fill(self, restored: nnx.State) -> nnx.State:
        differing = []

        def take_shared(path, leaf):
            key = _normalized_param_path(path)
            if key not in self.shared_arrays:
                return leaf
            shared = self.shared_arrays[key]
            if key in self.compared_paths and not np.array_equal(np.asarray(leaf), np.asarray(shared)):
                differing.append("/".join(map(str, key)))
            return shared

        filled = jax.tree_util.tree_map_with_path(take_shared, restored)
        if differing:
            raise ValueError(
                f"{len(differing)} of the {len(self.compared_paths)} compared shared parameters differ between this "
                f"checkpoint and the loaded model, so they were not trained on the same frozen weights: "
                f"{', '.join(sorted(differing)[:10])}"
            )
        return filled


def _share_params_with_loaded_model(restore_target: nnx.State, shared_params: nnx.State) -> _SharedParamsRestore:
    """Plan a restore in which every parameter of `restore_target` that `shared_params` holds at the same path comes
    from `shared_params`, outside the subtrees in `_UNSHARED_PARAM_SUBTREES`.

    A shared parameter must have the restore target's shape and dtype (the two models restore at the same precision).
    At least one shared leaf must be small enough to compare, so that the frozen weights are checked to be the same.
    """
    loaded_arrays = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(shared_params)[0]:
        key = _normalized_param_path(path)
        if not _UNSHARED_PARAM_SUBTREES.intersection(map(str, key)):
            loaded_arrays[key] = leaf
    taken: dict[tuple[str | int, ...], jax.Array] = {}
    compared: set[tuple[str | int, ...]] = set()
    mismatched = []

    def skip_shared(path, leaf):
        key = _normalized_param_path(path)
        loaded = loaded_arrays.get(key)
        if loaded is None or leaf is ocp.PLACEHOLDER:
            return leaf
        if tuple(loaded.shape) != tuple(leaf.shape) or loaded.dtype != leaf.dtype:
            mismatched.append(f"{'/'.join(map(str, key))}: {leaf.shape} {leaf.dtype} vs {loaded.shape} {loaded.dtype}")
            return leaf
        taken[key] = loaded
        if math.prod(leaf.shape) <= _MAX_ELEMENTS_OF_A_COMPARED_SHARED_LEAF:
            compared.add(key)
            return leaf
        return ocp.PLACEHOLDER

    target = jax.tree_util.tree_map_with_path(skip_shared, restore_target)
    if mismatched:
        raise ValueError(
            f"{len(mismatched)} parameters at the same path differ in shape or dtype between this model and the loaded "
            f"one it shares weights with: {'; '.join(mismatched[:10])}"
        )
    if not taken:
        raise ValueError(
            "This model holds no parameter at any path of the loaded model it shares weights with, outside "
            f"{sorted(_UNSHARED_PARAM_SUBTREES)}."
        )
    if not compared:
        raise ValueError(
            f"None of the {len(taken)} parameters shared with the loaded model is small enough to compare, so nothing "
            "shows the two checkpoints hold the same frozen weights."
        )
    logging.info(
        "Sharing %d parameters (%.2f GB) with the loaded model; %d small ones are compared.",
        len(taken),
        sum(array.nbytes for array in taken.values()) / 1e9,
        len(compared),
    )
    return _SharedParamsRestore(restore_target=target, shared_arrays=taken, compared_paths=frozenset(compared))


def restore_model(
    config: _config.TrainConfig,
    checkpoint_dir: epath.Path | str,
    step: int,
    mesh: jax.sharding.Mesh,
    init_rng: at.KeyArrayLike,
    *,
    params_dtype: at.DTypeLike | None = None,
    shared_params: nnx.State | None = None,
) -> nnx.Module:
    """Restore the trained model from a checkpoint.

    Prefers `ema_params` over `params` when both are present.

    `params_dtype` casts every restored floating-point parameter, for callers that only run
    inference. Checkpoints hold fp32 master weights, so a model whose config declares
    bf16 weights still comes back at twice the size; the layers cast to their compute dtype at
    use, so pre-casting to that dtype halves resident memory. Defaults to no cast.

    `shared_params` are the parameters of a model already loaded on `mesh` whose checkpoint holds the same frozen
    weights as this one at the same paths (two experts runs trained on one frozen trunk). The primary model takes
    those arrays (outside `_UNSHARED_PARAM_SUBTREES`) instead of keeping its own copies, so the shared weights are
    resident once; small shared leaves are still read and must equal the loaded ones (see
    `_share_params_with_loaded_model`).
    """
    init_result = _init_state.init_train_state(config, init_rng, mesh, resume=True)
    critic_state = init_result.train_state
    critic_sharding_tree = init_result.sharding

    critic_params_shape, critic_params_sharding = _inference_params_and_sharding(critic_state, critic_sharding_tree)
    # The frozen VAE comes from its asset, as in `build_validation_restore_spec`: a run that
    # encodes video online checkpoints an encoder-only VAE, so a model served with its decoder
    # (`vae_include_decoder=True`, needed to render generated futures) cannot read the decoder
    # from the checkpoint. Omitting the subtree from the Orbax target makes the restore partial.
    frozen_vae_params = None
    if _VAE_PARAMS_KEY in critic_params_shape:
        frozen_vae_params = _load_and_place_frozen_vae_params(
            config.model.backbone.vae_params_path,
            critic_params_shape[_VAE_PARAMS_KEY],
            critic_params_sharding[_VAE_PARAMS_KEY],
        )
        critic_params_shape = _without_state_key(critic_params_shape, _VAE_PARAMS_KEY)
        critic_params_sharding = _without_state_key(critic_params_sharding, _VAE_PARAMS_KEY)
    params_shape: dict[str, Any] = {_SAVED_MODEL_KEY: {"params": critic_params_shape}}
    params_sharding: dict[str, Any] = {_SAVED_MODEL_KEY: {"params": critic_params_sharding}}

    if params_dtype is not None:
        # Cast in the restore target rather than after the fact: orbax reads straight into the
        # requested dtype, so the fp32 copy never materializes. Casting afterwards transiently
        # holds both dtypes at once and can exhaust host memory for large checkpoints.
        def to_params_dtype(leaf):
            dtype = getattr(leaf, "dtype", None)
            if dtype is not None and jnp.issubdtype(dtype, jnp.floating):
                return jax.ShapeDtypeStruct(leaf.shape, params_dtype)
            return leaf

        params_shape = jax.tree.map(to_params_dtype, params_shape)

    restore_item_shape = {"params": params_shape}
    restore_item_sharding = {"params": params_sharding}
    # Build restore args from the full (real) structure before any leaves are placeholdered.
    restore_args = checkpoint_utils.construct_restore_args(restore_item_shape, restore_item_sharding)
    critic_model_def = critic_state.model_def

    shared_restore = None
    if shared_params is not None:
        shared_restore = _share_params_with_loaded_model(
            restore_item_shape["params"][_SAVED_MODEL_KEY]["params"], shared_params
        )
        restore_item_shape["params"][_SAVED_MODEL_KEY]["params"] = shared_restore.restore_target
    checkpoint_manager = open_checkpoint_manager(checkpoint_dir)
    try:
        restored_item = checkpoint_manager.restore(
            step,
            items={"params": restore_item_shape},
            restore_kwargs={"params": {"restore_args": restore_args, "partial_restore": frozen_vae_params is not None}},
        )["params"]
    finally:
        checkpoint_manager.close()
    restored_params = restored_item.get("params", restored_item)
    restored_critic = restored_params[_SAVED_MODEL_KEY]
    critic_params = restored_critic["params"]
    if shared_restore is not None:
        critic_params = shared_restore.fill(critic_params)
    if frozen_vae_params is not None:
        if params_dtype is not None:
            frozen_vae_params = jax.tree.map(
                lambda leaf: leaf.astype(params_dtype) if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf,
                frozen_vae_params,
            )
        critic_params = nnx.State({**critic_params, _VAE_PARAMS_KEY: frozen_vae_params})
    return nnx.merge(critic_model_def, critic_params)
