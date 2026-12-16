from collections.abc import Iterator, Mapping
import contextlib
import dataclasses
import logging
import math
import os
import pathlib
from typing import TYPE_CHECKING, Any

from etils import epath
import jax
import jax.numpy as jnp
import numpy as np

import optimist.training.config as _config
from optimist_data import lerobot_loader as _lerobot_loader
from optimist_data.data_config import normalization_scheme_of
from optimist_data.data_config import resolve_image_view_offsets
import optimist_data.host_coordination as _host_coordination
import optimist_data.latent_queue as _latent_queue
from optimist_data.rolling_fragments import cache as rolling_fragment_cache
from optimist_data.rolling_fragments import checkpoint as _rolling_fragment_checkpoint
from optimist_data.rolling_fragments import coordinator as rolling_fragment_coordinator
from optimist_data.rolling_fragments import inventory as rolling_fragment_inventory
from optimist_data.rolling_fragments import loader as rolling_fragment_loader
from optimist_data.rolling_fragments import mix as _rolling_fragment_mix
from optimist_data.rolling_fragments import plan as rolling_fragment_plan

if TYPE_CHECKING:
    pass


_ROLLING_SOURCE_VALIDATION_TIMEOUT_MS = 20 * 60 * 1000


def dataset_mix(config: _config.TrainConfig) -> _rolling_fragment_mix.DatasetMix:
    """The data `config` trains on, as the rolling-fragment catalog builders and source checks read it."""
    return _rolling_fragment_mix.DatasetMix(
        name=config.name,
        factory=config.data,
        data_config=config.data.create(config.assets_dirs, config.model, load_norm_stats=False),
        action_horizon=config.model.action_horizon,
        upsampling=config.rolling_fragment_upsampling,
        dataset_balance=config.rolling_fragment_dataset_balance,
    )


def _load_and_validate_rolling_fragment_artifacts(
    config: _config.TrainConfig,
    *,
    plan_host_index: int,
) -> tuple[
    rolling_fragment_plan.FragmentCatalog,
    rolling_fragment_plan.FragmentEpochPlan | rolling_fragment_plan.HostRuntimeBundle,
]:
    """Load rolling artifacts and verify live source identity before cache mutation.

    `plan_host_index` is the rolling-fragment plan host whose runtime bundle is loaded when the config
    names a host runtime directory; it differs from the JAX process index when this run covers only a
    slice of the plan's hosts.
    """
    assert config.rolling_fragment_catalog_path is not None
    assert config.rolling_fragment_epoch_plan_path is not None
    if config.rolling_fragment_host_runtime_directory is None:
        catalog = rolling_fragment_plan.load_catalog(epath.Path(config.rolling_fragment_catalog_path))
        rolling_plan: rolling_fragment_plan.FragmentEpochPlan | rolling_fragment_plan.HostRuntimeBundle = (
            rolling_fragment_plan.load_epoch_plan(epath.Path(config.rolling_fragment_epoch_plan_path))
        )
    else:
        rolling_plan = rolling_fragment_plan.load_host_runtime_bundle(
            epath.Path(config.rolling_fragment_host_runtime_directory),
            process_index=plan_host_index,
        )
        catalog = rolling_plan.runtime_catalog()

    def validate_sources_on_process_zero() -> None:
        if jax.process_index() == 0:
            rolling_fragment_inventory.validate_catalog_source_fingerprints(dataset_mix(config), catalog)

    _host_coordination.run_coordinated(
        "rolling-fragment catalog source validation",
        validate_sources_on_process_zero,
        timeout_ms=_ROLLING_SOURCE_VALIDATION_TIMEOUT_MS,
    )
    return catalog, rolling_plan


def _load_repeating_rolling_fragment_artifacts(
    config: _config.TrainConfig, *, resume_step: int | None, epoch: int | None, plan_host_index: int
) -> tuple[rolling_fragment_plan.FragmentCatalog, rolling_fragment_plan.HostRuntimeBundle]:
    catalog, initial_plan = _load_and_validate_rolling_fragment_artifacts(
        dataclasses.replace(config, rolling_fragment_host_runtime_directory=None), plan_host_index=plan_host_index
    )
    assert isinstance(initial_plan, rolling_fragment_plan.FragmentEpochPlan)
    if resume_step is not None:
        if epoch is not None:
            raise ValueError("Specify either a resume checkpoint or a fresh rolling epoch.")
        epoch = _rolling_fragment_checkpoint.load_process_epoch(
            config.checkpoint_dir, step=resume_step, process_index=plan_host_index
        )
    if epoch is None:
        epoch = initial_plan.epoch
    if epoch < initial_plan.epoch:
        raise ValueError("Restored epoch precedes the configured initial rolling plan.")
    plan = (
        initial_plan
        if epoch == initial_plan.epoch
        else rolling_fragment_plan.build_epoch_plan(
            catalog, num_hosts=len(initial_plan.hosts), seed=initial_plan.seed, epoch=epoch
        )
    )
    bundle = rolling_fragment_plan.build_host_runtime_bundles(catalog, plan)[plan_host_index]
    return bundle.runtime_catalog(), bundle


def _rolling_fragment_concurrent_allocation_reserve_bytes(
    config: _config.TrainConfig,
    *,
    local_batch_size: int,
) -> int:
    """Return the shared-memory bytes that every _lerobot_loader.DataLoader batch alive at once can occupy.

    A worker batch holds `inputs_spec(batch_size=worker_batch_size)` plus every configured image view the
    spec does not name, such as the RL successor view `next_observation_video`. Top-level spec keys that are image-view outputs are
    counted once; every other input, or a whole non-mapping spec, is counted twice to cover its successor
    fields (next state, next actions). An image view absent from the spec counts as its raw RGB composite
    in the dtype `CastRawVideoInputs` gives raw video (`vae_activation_dtype`, float32 when unset), which
    also bounds a view served as precomputed latents. Each worker holds up to `prefetch_factor` finished
    worker batches, and the consumer holds the `local_batch_size // worker_batch_size` worker batches it
    concatenates into one local batch.
    """
    worker_batch_size = config.dataloader_worker_batch_size or local_batch_size
    worker_batches_per_batch = local_batch_size // worker_batch_size
    model_config = config.model
    batch_spec = model_config.inputs_spec(batch_size=worker_batch_size)
    image_views = resolve_image_view_offsets(getattr(config.data, "image_views", ()), model_config)
    view_keys = {view.output_key for view in image_views}

    if isinstance(batch_spec, Mapping):
        named_leaves = {key: jax.tree.leaves(value) for key, value in batch_spec.items()}
    else:
        named_leaves = {"": jax.tree.leaves(batch_spec)}
    batch_bytes = 0
    for key, leaves in named_leaves.items():
        spec_bytes = sum(
            math.prod(leaf.shape) * np.dtype(leaf.dtype).itemsize
            for leaf in leaves
            if isinstance(leaf, jax.ShapeDtypeStruct)
        )
        batch_bytes += spec_bytes if key in view_keys else 2 * spec_bytes
    raw_video_itemsize = jnp.dtype(model_config.raw_video_input_dtype or jnp.float32).itemsize
    rgb_channels = 3
    for view in image_views:
        if view.output_key not in named_leaves:
            batch_bytes += (
                worker_batch_size
                * rgb_channels
                * len(view.offsets)
                * view.composite_height
                * view.composite_width
                * raw_video_itemsize
            )
    concurrent_batch_allocations = max(1, config.num_workers * config.prefetch_factor + worker_batches_per_batch)
    return batch_bytes * concurrent_batch_allocations


def read_heldout_latent_batches(
    config: _config.TrainConfig, *, sharding: jax.sharding.Sharding
) -> list[dict[str, Any]]:
    """The first `config.heldout_loss_num_batches` global batches of `config.heldout_loss_queue`, read without deleting
    any bundle, so every start of the run reads the same batches."""
    queue_config = config.heldout_loss_queue
    assert queue_config is not None
    loader = _latent_queue.LatentQueueDataLoader(
        queue_config,
        config.data.create(config.assets_dirs, config.model),
        sharding=sharding,
        local_batch_size=config.batch_size // jax.process_count(),
        encoding_fingerprint=config.video_latent_encoding_fingerprint,
        storage=_latent_queue.KeepingBundleStorage(_latent_queue.open_storage(queue_config)),
        state_history_contract=config.model.expert_state_history_contract,
        normalization_scheme=normalization_scheme_of(config.data),
    )
    batches = []
    try:
        for batch in loader:
            batches.append(batch)
            loader.acknowledge_consumed_batch()
            if len(batches) == config.heldout_loss_num_batches:
                break
    finally:
        loader.close()
    return batches


def create_data_loader_for_training(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.NamedSharding,
    resume_step: int | None,
    resume_cursor: Mapping[str, Any] | None = None,
    validate_training_length: bool = True,
    rolling_epoch: int | None = None,
    latent_producer_plan_host_offset: int | None = None,
) -> tuple[
    _lerobot_loader.DataLoader[_lerobot_loader.TrainingBatch],
    rolling_fragment_coordinator.RollingFragmentPlanCoordinator | None,
]:
    """Create and start the configured ordinary, rolling-fragment or latent-queue training data path.

    For rolling fragments, the coordinator owns the fragment resources, while the caller owns the returned
    loader. If setup fails, this function closes every acquired resource.

    With `config.latent_queue` set, the loader reads pre-encoded latent bundles rather than decoding
    video. A latent-queue producer passes `latent_producer_plan_host_offset` to bypass the queue and read
    pixels through the configured data path; under a rolling-fragment plan its JAX process `i` serves
    plan host `offset + i`, so several producer runs can split one plan.
    """
    is_latent_producer = latent_producer_plan_host_offset is not None
    if resume_cursor is not None and (
        config.latent_queue is None or is_latent_producer or resume_step is None or config.save_interval <= 0
    ):
        raise ValueError("Restoring a latent cursor requires a checkpointed latent-queue trainer.")
    if config.latent_queue is not None and not is_latent_producer:
        durable = config.save_interval > 0
        if config.recover_initial and resume_step is not None:
            raise ValueError("Initial queue recovery cannot restore a training checkpoint.")
        if resume_step is not None and resume_cursor is None:
            logging.warning(
                "Checkpoint %d has no latent queue cursor. Use a fresh, isolated queue. Historical input order "
                "cannot be reproduced exactly.",
                resume_step,
            )

        with contextlib.ExitStack() as cleanup:

            def open_queue() -> _latent_queue.LatentQueueDataLoader:
                loader = _latent_queue.LatentQueueDataLoader(
                    config.latent_queue,
                    config.data.create(config.assets_dirs, config.model),
                    sharding=sharding,
                    local_batch_size=config.batch_size // jax.process_count(),
                    encoding_fingerprint=config.video_latent_encoding_fingerprint,
                    state_history_contract=config.model.expert_state_history_contract,
                    normalization_scheme=normalization_scheme_of(config.data),
                    durable=durable,
                    resume_cursor=resume_cursor,
                    recover_initial=config.recover_initial,
                )

                cleanup.callback(loader.close)
                return loader

            latent_loader = (
                _host_coordination.run_coordinated(
                    "open trainer latent queue", open_queue, timeout_ms=_ROLLING_SOURCE_VALIDATION_TIMEOUT_MS
                )
                if durable
                else open_queue()
            )
            cleanup.pop_all()
        return latent_loader, None
    if config.rolling_fragment_catalog_path is None:
        # The checkpoint label names the last completed update. Prefetched batches do not count.
        loader = create_data_loader(
            config,
            sharding=sharding,
            shuffle=True,
            joint_sampler_batches_consumed=0 if resume_step is None or is_latent_producer else resume_step + 1,
        )
        return loader, None

    assert config.rolling_fragment_epoch_plan_path is not None
    assert config.rolling_fragment_cache_root is not None
    plan_host_offset = latent_producer_plan_host_offset if is_latent_producer else 0
    plan_host_index = plan_host_offset + jax.process_index()
    catalog, rolling_plan = (
        _load_repeating_rolling_fragment_artifacts(
            config, resume_step=resume_step, epoch=rolling_epoch, plan_host_index=plan_host_index
        )
        if config.rolling_fragment_repeat_epochs
        else _load_and_validate_rolling_fragment_artifacts(config, plan_host_index=plan_host_index)
    )
    plan_host_count = (
        rolling_plan.num_hosts
        if isinstance(rolling_plan, rolling_fragment_plan.HostRuntimeBundle)
        else len(rolling_plan.hosts)
    )
    if not is_latent_producer:
        if plan_host_count != jax.process_count():
            raise ValueError(
                f"Rolling-fragment plan has {plan_host_count} hosts, but this run has {jax.process_count()} JAX "
                "processes."
            )
    elif not 0 <= plan_host_offset <= plan_host_count - jax.process_count():
        raise ValueError(
            f"Plan hosts {plan_host_offset}..{plan_host_offset + jax.process_count() - 1} are outside the "
            f"{plan_host_count}-host rolling-fragment plan."
        )

    local_batch_size = config.batch_size // jax.process_count()
    cache_root = pathlib.Path(config.rolling_fragment_cache_root).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True)
    action_horizon = config.model.action_horizon

    coordinator = None
    data_loader = None
    try:
        disk_stats = os.statvfs(cache_root)
        disk_capacity = disk_stats.f_blocks * disk_stats.f_frsize
        cache_high_bytes = config.rolling_fragment_cache_high_bytes
        if cache_high_bytes == 0:
            # This static bound cannot account for space held outside the cache. The runtime derives its
            # effective ceiling from live free space while preserving the mandatory floor.
            cache_high_bytes = max(1, disk_capacity - config.rolling_fragment_mandatory_free_bytes)
        concurrent_allocation_reserve_bytes = _rolling_fragment_concurrent_allocation_reserve_bytes(
            config,
            local_batch_size=local_batch_size,
        )
        logging.info(
            "Rolling-fragment cache reserves %.2f GiB beyond the %.2f GiB mandatory floor for concurrent "
            "DataLoader allocations.",
            concurrent_allocation_reserve_bytes / 1024**3,
            config.rolling_fragment_mandatory_free_bytes / 1024**3,
        )
        reset_rolling_fragment_sampler = (
            config.rolling_fragment_reset_on_resume_step is not None
            and config.rolling_fragment_reset_on_resume_step == resume_step
        )
        dataset_cache_key = (
            None
            if config.data_loader_dataset_cache_directory is None
            else _lerobot_loader.build_lerobot_dataset_cache_key(
                config.name,
                config.data,
                config.model.expert_state_history_contract,
                catalog_id=catalog.catalog_id,
                plan_id=rolling_plan.plan_id,
                process_index=plan_host_index,
                action_horizon=action_horizon,
            )
        )
        coordinator = rolling_fragment_coordinator.RollingFragmentPlanCoordinator(
            catalog=catalog,
            plan=rolling_plan,
            process_index=plan_host_index,
            local_batch_size=local_batch_size,
            cache_root=str(cache_root),
            checkpoint_dir=config.checkpoint_dir,
            thresholds=rolling_fragment_cache.CacheThresholds(
                low_transitions=config.rolling_fragment_low_transitions,
                target_transitions=config.rolling_fragment_target_transitions,
                high_bytes=cache_high_bytes,
                emergency_transitions=config.rolling_fragment_emergency_transitions,
                mandatory_free_bytes=config.rolling_fragment_mandatory_free_bytes,
                concurrent_allocation_reserve_bytes=concurrent_allocation_reserve_bytes,
            ),
            sampler_seed=config.rolling_fragment_seed + rolling_plan.epoch,
            raw_video_cache_bytes=config.rolling_fragment_video_cache_bytes,
            raw_video_backing_cache_root=config.rolling_fragment_video_backing_cache_root,
            raw_video_backing_cache_bytes=config.rolling_fragment_video_backing_cache_bytes,
            raw_video_backing_cache_minimum_free_bytes=config.rolling_fragment_video_backing_cache_minimum_free_bytes,
            resume_step=None if reset_rolling_fragment_sampler else resume_step,
            dataset_cache_key=dataset_cache_key,
            replay_prefetched=config.rolling_fragment_repeat_epochs,
        )
        if reset_rolling_fragment_sampler:
            logging.warning(
                "Resuming model and optimizer state from step %s with a fresh rolling-fragment shuffle; "
                "the previous sampler sidecar and cache contents will not be restored.",
                resume_step,
            )
        if validate_training_length:
            # A checkpoint at step `s` is written after that step, so a sampler reset there has to feed
            # only the steps after it rather than the whole run.
            num_train_steps = config.num_train_steps
            if reset_rolling_fragment_sampler:
                assert resume_step is not None
                num_train_steps -= resume_step + 1
            coordinator.validate_training_length(
                num_train_steps=num_train_steps,
                require_full_epoch=config.rolling_fragment_require_full_epoch,
                repeat_epochs=config.rolling_fragment_repeat_epochs,
            )
        coordinator.start(
            startup_timeout_seconds=config.rolling_fragment_startup_timeout_seconds,
            wait_for_ready=False,
        )
        if config.rolling_fragment_repeat_epochs and coordinator.epoch_complete:
            next_epoch = coordinator.epoch + 1
            coordinator.close()
            coordinator = None
            return create_data_loader_for_training(
                config,
                sharding=sharding,
                resume_step=None,
                rolling_epoch=next_epoch,
                latent_producer_plan_host_offset=latent_producer_plan_host_offset,
            )
        data_loader = create_data_loader(
            config,
            sharding=sharding,
            shuffle=False,
            rolling_fragment_sampling=coordinator.sampling_spec(),
        )
        coordinator.wait_until_ready(startup_timeout_seconds=config.rolling_fragment_startup_timeout_seconds)
    except BaseException:
        try:
            if data_loader is not None:
                data_loader.close()
        finally:
            if coordinator is not None:
                coordinator.close()
        raise
    return data_loader, coordinator


def advance_rolling_fragment_epoch(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.NamedSharding,
    data_iterator: Iterator,
    data_loader: _lerobot_loader.DataLoader,
    coordinator: rolling_fragment_coordinator.RollingFragmentPlanCoordinator,
    latent_producer_plan_host_offset: int | None = None,
) -> tuple[_lerobot_loader.DataLoader, rolling_fragment_coordinator.RollingFragmentPlanCoordinator]:
    """Drain the completed pass before acquiring the next pass's host assignment.

    A latent producer keeps its original `latent_producer_plan_host_offset` across passes.
    """
    if not config.rolling_fragment_repeat_epochs:
        raise ValueError(
            "A rolling epoch advances only when the config repeats epochs; set `rolling_fragment_repeat_epochs`."
        )
    if not coordinator.epoch_complete:
        raise ValueError("A rolling epoch may advance only after its synchronized batches are acknowledged.")
    next_epoch = coordinator.epoch + 1
    data_iterator.close()
    data_loader.close()
    coordinator.close()
    logging.info("Starting rolling-fragment epoch %d", next_epoch)
    return create_data_loader_for_training(
        config,
        sharding=sharding,
        resume_step=None,
        rolling_epoch=next_epoch,
        validate_training_length=latent_producer_plan_host_offset is None,
        latent_producer_plan_host_offset=latent_producer_plan_host_offset,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    joint_sampler_batches_consumed: int = 0,
    rolling_fragment_sampling: rolling_fragment_loader.RollingFragmentSamplingSpec | None = None,
) -> _lerobot_loader.DataLoader[_lerobot_loader.TrainingBatch]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        joint_sampler_batches_consumed: Completed updates for the ordinary joint sampler.
        rolling_fragment_sampling: Runtime sampler for one exact rolling-fragment plan.
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")
    if data_config.lerobot_dataset_class is None:
        raise ValueError(f"Config {config.name!r} has no LeRobot dataset to train on.")
    return _lerobot_loader.create_lerobot_rl_data_loader(
        data_config,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        prefetch_factor=config.prefetch_factor,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        joint_sampler_without_replacement=config.joint_sampler_without_replacement,
        joint_sampler_batches_consumed=joint_sampler_batches_consumed,
        rolling_fragment_sampling=rolling_fragment_sampling,
        shared_array_directory=config.data_loader_shared_array_directory,
        shared_array_minimum_free_bytes=config.data_loader_shared_array_minimum_free_bytes,
        dataset_cache_directory=config.data_loader_dataset_cache_directory,
        dataset_cache_mirror=config.data_loader_dataset_cache_mirror,
        worker_batch_size=config.dataloader_worker_batch_size,
    )
