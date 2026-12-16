"""Train value, video-prediction, and joint models."""

from collections.abc import Callable
import contextlib
import dataclasses
import itertools
import logging
import platform
import time
from typing import TYPE_CHECKING, Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import tqdm_loggable.auto as tqdm
import wandb

import optimist.shared.nnx_utils as _nnx_utils
import optimist.training.checkpoints as _checkpoints
import optimist.training.config as _config
import optimist.training.config.data_config_utils as _data_config_utils
import optimist.training.config_validation as _config_validation
import optimist.training.data_loader as _data_loader
import optimist.training.init_state as _init_state
import optimist.training.logging_utils as _logging
import optimist.training.memory_utils as _memory_utils
import optimist.training.sharding as _sharding
from optimist.training.time_utils import Timer
import optimist.training.utils as training_utils
import optimist.training.validation as _validation
import optimist.training.weight_loaders as _weight_loaders
import optimist.value_functions.base_value_functions as _value_fn
import optimist.video_prediction.joint.pdd as _pdd
import optimist.video_prediction.ltx_text_encoder as _ltx_text_encoder
import optimist_core.array_typing as at
from optimist_data import lerobot_loader as _lerobot_loader
import optimist_data.host_coordination as _host_coordination

if TYPE_CHECKING:
    import optimist.video_prediction.joint.model as _joint_model


class _SynchronizedRateTqdm(tqdm.tqdm):
    """Progress bar whose rate is based on completed, device-synchronized steps."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._synchronized_rate: float | None = None
        super().__init__(*args, **kwargs)

    @property
    def format_dict(self) -> dict[str, Any]:
        format_dict = super().format_dict
        if self._synchronized_rate is not None:
            format_dict["rate"] = self._synchronized_rate
        return format_dict

    def record_synchronized_window(self, completed_steps: int, elapsed_seconds: float) -> None:
        """Update the displayed rate from a completed synchronized window."""
        if completed_steps <= 0:
            raise ValueError(f"completed_steps must be positive, got {completed_steps}")
        if elapsed_seconds <= 0:
            raise ValueError(f"elapsed_seconds must be positive, got {elapsed_seconds}")
        self._synchronized_rate = completed_steps / elapsed_seconds


# =============================================================================
# Training Steps
# =============================================================================


def _cast_float_leaves(tree: at.PyTree, dtype: at.DTypeLike) -> at.PyTree:
    """Cast floating-point leaves while preserving non-floating optimizer state.

    Optimizer updates may promote reduced-precision state, such as Adam moments,
    back to float32; this restores the configured storage dtype after each update.
    """
    return jax.tree.map(
        lambda x: x.astype(dtype) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        tree,
    )


def _loss_and_grads(
    model: "_joint_model.JointVideoModel",
    trainable_filter: nnx.filterlib.Filter,
    batch: dict[str, Any],
    rng: at.KeyArrayLike,
    *,
    pdd_teacher: nnx.Module | None = None,
    pdd_step: at.Array | None = None,
) -> tuple[at.Array, dict[str, Any], nnx.State]:
    """Return the mean loss, model info, and trainable-parameter gradients of one batch.

    With `pdd_teacher` the model is a PDD student: it trains through `compute_pdd_loss` against that frozen teacher
    backbone at training step `pdd_step`.
    """
    transition = _value_fn.Transition.from_batch(batch)

    def loss_fn(
        model: "_joint_model.JointVideoModel",
    ) -> tuple[at.Array, dict[str, Any]]:
        if pdd_teacher is not None:
            per_sample_loss, model_info = model.compute_pdd_loss(
                transition, teacher=pdd_teacher, step=pdd_step, rng=rng
            )
        else:
            per_sample_loss, model_info = model.compute_loss(transition, train=True, rng=rng)
        return jnp.mean(per_sample_loss), model_info

    diff_state = nnx.DiffState(0, trainable_filter)
    (loss, model_info), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(model)
    return loss, model_info, grads


def _split_batch_into_micro_batches(batch: dict[str, Any], num_micro_batches: int, batch_size: int) -> dict[str, Any]:
    """Reshape every `[B, ...]` leaf to `[K, B / K, ...]` without moving rows between devices.

    Each device holds a contiguous block of `B / num_devices` rows, so a strided split (micro-batch `k`
    takes rows `k, k + K, ...`) keeps every micro-batch's rows on the device that already owns them
    whenever `B / num_devices` is a multiple of `K`. The loader shuffles, so which samples share a
    micro-batch does not matter.
    """
    micro_batch_size = batch_size // num_micro_batches

    def split(leaf: at.Array) -> at.Array:
        if leaf.shape[0] != batch_size:
            raise ValueError(f"Batch leaf has leading dimension {leaf.shape[0]}, expected batch size {batch_size}.")
        strided = leaf.reshape(micro_batch_size, num_micro_batches, *leaf.shape[1:])
        return jnp.swapaxes(strided, 0, 1)

    return _sharding.micro_batch_sharding_constraint(jax.tree.map(split, batch))


def _accumulate_loss_and_grads(
    model_def: nnx.GraphDef,
    params: nnx.State,
    trainable_filter: nnx.filterlib.Filter,
    batch: dict[str, Any],
    rng: at.KeyArrayLike,
    *,
    num_micro_batches: int,
    gradient_sharding: nnx.State | None,
) -> tuple[at.Array, dict[str, Any], nnx.State]:
    """Average loss, model info and trainable gradients over `num_micro_batches` sequential micro-batches.

    The loss and every `model_info` leaf are means over micro-batches: exact for per-sample means, and
    means of per-micro-batch ratios for masked or ratio metrics. Gradients equal the full-batch gradients
    up to floating-point summation order. Each micro-batch draws its own key from `rng`, so stochastic
    losses match the unaccumulated step only in expectation. `compute_loss` must not mutate nnx state
    (running statistics, internal `Rngs`), because mutations made inside the scan body are discarded.
    """
    batch_size = jax.tree.leaves(batch)[0].shape[0]
    micro_batches = _split_batch_into_micro_batches(batch, num_micro_batches, batch_size)
    micro_batch_rngs = jax.random.split(rng, num_micro_batches)

    def loss_info_and_grads(
        params: nnx.State, micro_batch: dict[str, Any], micro_batch_rng: at.KeyArrayLike
    ) -> tuple[at.Array, dict[str, Any], nnx.State]:
        # nnx refuses to differentiate a module whose Variables were created at an outer trace level.
        # Merging here creates Variables owned by the current trace while the arrays stay closed-over
        # loop invariants, so nothing is copied.
        model = nnx.merge(model_def, jax.tree.map(lambda leaf: leaf, params))
        return _loss_and_grads(model, trainable_filter, micro_batch, micro_batch_rng)

    first_micro_batch = jax.tree.map(lambda leaf: leaf[0], micro_batches)
    loss_shape, info_shape, _ = jax.eval_shape(loss_info_and_grads, params, first_micro_batch, micro_batch_rngs[0])
    histogram_keys = [key for key in info_shape if key.startswith("histogram/")]
    if histogram_keys:
        raise ValueError(
            f"Metrics {histogram_keys} have per-batch bin edges and cannot be averaged across micro-batches; "
            "use gradient_accumulation_steps=1 with this model."
        )

    zero_grads = jax.tree.map(jnp.zeros_like, params.filter(trainable_filter))
    if gradient_sharding is not None:
        zero_grads = jax.tree.map(jax.lax.with_sharding_constraint, zero_grads, gradient_sharding)
    zero_info = jax.tree.map(
        lambda leaf: jnp.zeros(leaf.shape, jnp.float32 if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf.dtype),
        info_shape,
    )

    def accumulate(carry, micro_batch_and_rng):
        loss_sum, info_sum, grads_sum = carry
        micro_batch, micro_batch_rng = micro_batch_and_rng
        loss, info, grads = loss_info_and_grads(params, micro_batch, micro_batch_rng)
        if gradient_sharding is not None:
            grads = jax.tree.map(jax.lax.with_sharding_constraint, grads, gradient_sharding)
        info = jax.tree.map(
            lambda leaf: leaf.astype(jnp.float32) if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf, info
        )
        return (
            loss_sum + loss.astype(jnp.float32),
            jax.tree.map(jnp.add, info_sum, info),
            jax.tree.map(jnp.add, grads_sum, grads),
        ), None

    initial_carry = (jnp.zeros(loss_shape.shape, jnp.float32), zero_info, zero_grads)
    (loss_sum, info_sum, grads_sum), _ = jax.lax.scan(accumulate, initial_carry, (micro_batches, micro_batch_rngs))
    return (
        loss_sum / num_micro_batches,
        jax.tree.map(lambda leaf: leaf / num_micro_batches, info_sum),
        jax.tree.map(lambda leaf: leaf / num_micro_batches, grads_sum),
    )


@at.typecheck
def value_function_train_step(
    config: _config.TrainConfig,
    lr_schedule: optax.Schedule,
    state: training_utils.TrainState,
    batch: dict[str, Any],
    rng: at.KeyArrayLike,
    *,
    gradient_sharding: nnx.State | None = None,
    pdd_teacher_graphdef: nnx.GraphDef | None = None,
    pdd_teacher_state: nnx.State | None = None,
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    """Process one joint batch and apply one optimizer update.

    `gradient_sharding` optionally constrains trainable gradients before the optimizer update. A PDD student
    (`config.model.pdd`) trains through `compute_pdd_loss` against the frozen teacher backbone
    `nnx.merge(pdd_teacher_graphdef, pdd_teacher_state)`, which stays outside the trained state; its noise and head
    draws are keyed by the seed and the step, so a resumed run continues the same stream.
    """
    model = nnx.merge(state.model_def, state.params)

    if config.gradient_accumulation_steps == 1:
        if pdd_teacher_state is None:
            loss, model_info, grads = _loss_and_grads(model, config.trainable_filter, batch, rng)
        else:
            loss, model_info, grads = _loss_and_grads(
                model,
                config.trainable_filter,
                batch,
                jax.random.fold_in(jax.random.key(config.seed), state.step),
                pdd_teacher=nnx.merge(pdd_teacher_graphdef, pdd_teacher_state),
                pdd_step=state.step,
            )
        if gradient_sharding is not None:
            grads = jax.tree.map(jax.lax.with_sharding_constraint, grads, gradient_sharding)
    else:
        if pdd_teacher_state is not None:
            raise ValueError("gradient_accumulation_steps > 1 is not supported for a PDD student.")
        loss, model_info, grads = _accumulate_loss_and_grads(
            state.model_def,
            state.params,
            config.trainable_filter,
            batch,
            rng,
            num_micro_batches=config.gradient_accumulation_steps,
            gradient_sharding=gradient_sharding,
        )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    if config.optimizer_state_dtype != "float32":
        new_opt_state = _cast_float_leaves(new_opt_state, jnp.bfloat16)
    updated_trainable_params = optax.apply_updates(params, updates)

    nnx.update(model, updated_trainable_params)
    model.post_step_update()
    next_params = nnx.state(model)

    new_state = dataclasses.replace(
        state,
        step=state.step + 1,
        params=next_params,
        opt_state=new_opt_state,
    )
    if state.ema_decay is not None and state.ema_params is not None:
        updated_ema_params = jax.tree.map(
            lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
            state.ema_params,
            next_params,
        )
        new_state = dataclasses.replace(
            new_state,
            ema_params=updated_ema_params,
        )

    train_metrics = {
        "loss": loss,
        "learning_rate": lr_schedule(state.step),
        **model_info,
    }
    if config.compute_grad_norm_metrics:
        train_metrics["grad_norm"] = optax.global_norm(grads)
    return new_state, train_metrics


# Number of held-out micro-batches cached for the `val_action_gen_holdout` diagnostic. Averaging the
# action-generation metric over a fixed handful of held-out micro-batches gives a stabler estimate
# than a single noisy batch while keeping the per-diagnostic cost (K sequential inference samplers)
# small.
VAL_ACTION_GEN_HOLDOUT_BATCHES = 8


@dataclasses.dataclass(frozen=True)
class _CompiledTrainSteps:
    critic_step: Any
    action_generation_metrics: Any | None
    video_generation_metrics: Any | None
    heldout_loss: Any | None


def _run_holdout_action_gen(
    jit_val_action_gen_step: Any,
    state: training_utils.TrainState,
    batches: list[dict[str, Any]],
    seed: int,
) -> dict[str, at.Array]:
    """Mean of the action-generation metrics over a fixed held-out micro-batch set.

    Each batch gets its own sampling key, reused across checkpoints so sampling noise
    does not change the comparison or advance the training RNG.
    """
    rng = jax.random.key(seed)
    summed: dict[str, at.Array] = {}
    for i, batch in enumerate(batches):
        metrics = jit_val_action_gen_step(state, batch, jax.random.fold_in(rng, i))
        for key, value in metrics.items():
            summed[key] = summed.get(key, 0.0) + value
    return {key: value / len(batches) for key, value in summed.items()}


def _run_heldout_loss(
    jit_heldout_loss_step: Any,
    state: training_utils.TrainState,
    batches_by_split: dict[str, list[dict[str, Any]]],
    seed: int,
) -> dict[str, float]:
    """Mean held-out loss of every split's batches (`heldout/<split>/loss_<weights>`).

    Batch `i` of every split always gets the key `fold_in(key(seed), i)`, so a split's loss is measured under the same
    noise at every step and the splits share their noise draws.
    """
    rng = jax.random.key(seed)
    metrics: dict[str, float] = {}
    for split, batches in batches_by_split.items():
        summed: dict[str, float] = {}
        for index, batch in enumerate(batches):
            batch_metrics = jax.device_get(jit_heldout_loss_step(state, batch, jax.random.fold_in(rng, index)))
            for key, value in batch_metrics.items():
                summed[key] = summed.get(key, 0.0) + float(value)
        metrics.update({f"heldout/{split}/{key}": value / len(batches) for key, value in summed.items()})
    return metrics


# =============================================================================
# Validation Only Mode
# =============================================================================


def _select_validation_steps(checkpoint_manager: ocp.CheckpointManager, requested_steps: tuple[int, ...]) -> list[int]:
    """Select saved training updates in ascending order, excluding legacy initialization markers."""
    available_steps = sorted(
        step for step in checkpoint_manager.all_steps() if _checkpoints.is_trained_checkpoint(checkpoint_manager, step)
    )
    if not available_steps:
        raise ValueError("No valid checkpoints found in directory (no saved training updates)")
    if not requested_steps:
        return available_steps
    missing_steps = sorted(set(requested_steps) - set(available_steps))
    if missing_steps:
        raise ValueError(
            f"validate_only_steps requests steps {missing_steps} that are not saved; saved steps: {available_steps}."
        )
    return sorted(set(requested_steps))


def _build_plot_datasets(
    config: _config.TrainConfig,
    factory: _config.DataConfigFactory,
    *,
    train_seen: bool = False,
) -> _lerobot_loader.ValidationDatasetSet:
    count = config.num_val_train_trajectories if train_seen else config.num_val_trajectories
    datasets = _lerobot_loader.build_validation_datasets(
        factory.create(config.assets_dirs, config.model),
        action_horizon=config.model.action_horizon,
        num_trajectories=count,
        mode=config.validation_mode,
        expert_video_conditioning=getattr(config.model, "expert_video_conditioning", "none"),
        max_starts_per_trajectory=config.video_validation_starts_per_trajectory,
        value_decode_stride=_validation.value_decode_stride(config),
    )
    if datasets.value is not None:
        if train_seen:
            logging.info(f"Train-seen dataset: {len(datasets.value)} trajectories (split=train)")
        else:
            logging.info(f"Validation dataset: up to {len(datasets.value)} requested trajectories")
    if not train_seen and datasets.video_samples is not None:
        logging.info(f"Video validation samples dataset: up to {count} trajectories")
    return datasets


@dataclasses.dataclass(frozen=True)
class _ValidationPlots:
    """Plot settings shared by online validation and evaluation of restored checkpoints."""

    config: _config.TrainConfig
    data_sharding: jax.sharding.NamedSharding
    timer: Timer
    video_fps: float
    action_clip_bounds: tuple[float, float] | None
    action_overrides: tuple[at.Float[np.ndarray, "1 action_horizon action_dim"], ...] | None = None

    def values(
        self, model: nnx.Module, dataset: Any, step: int, rng: at.KeyArrayLike, *, prefix: str = "val"
    ) -> at.KeyArrayLike:
        count, rng = _validation.generate_validation_plots(
            model=model,
            val_dataset=dataset,
            step=step,
            timer=self.timer,
            data_sharding=self.data_sharding,
            fps=5,
            source_fps=30,
            rng=rng,
            val_batch_size=self.config.val_batch_size,
            key_prefix=prefix,
        )
        if count:
            label = "validation items" if prefix == "val" else "train-seen plots"
            logging.info("Generated %d %s at step %d", count, label, step)
        return rng

    def videos(
        self, model: nnx.Module, samples: Any, step: int, rng: at.KeyArrayLike, *, prefix: str = "val"
    ) -> at.KeyArrayLike:
        count, rng = _validation.generate_joint_video_validation_logs_over_durations(
            self.config,
            key_prefix=f"{prefix}_joint",
            model=model,
            val_trajectories=samples,
            mesh=self.data_sharding.mesh,
            rng=rng,
            step=step,
            fps=self.video_fps,
            actions_from_action_expert=self.config.video_validation_actions_from_action_expert,
            action_overrides=self.action_overrides,
            action_clip_bounds=self.action_clip_bounds,
            text_mask_mode=self.config.video_validation_text_mask_mode,
            samples_per_start=self.config.video_validation_samples_per_start,
            show_ground_truth=self.config.video_validation_show_ground_truth,
        )
        if count:
            label = "joint validation videos" if prefix == "val" else "train-seen joint videos"
            logging.info("Generated %d %s at step %d", count, label, step)
        return rng


def _init_validation_wandb(config: _config.TrainConfig) -> None:
    # Validation-only runs log to a separate wandb run (so they can run concurrently
    # with the training run) grouped with the training run. The training run's group
    # name matches its experiment name.
    val_wandb_id_file = config.checkpoint_dir / "wandb_id_val.txt"
    if config.wandb_enabled and jax.process_index() == 0:
        run_name = config.exp_name or config.name
        val_run_name = f"{run_name}_val"
        if config.validation_mode == "video_only":
            val_run_name += "_video_only"
        elif config.validation_mode == "value_only":
            val_run_name += "_value_only"
        if val_wandb_id_file.exists() and not config.new_wandb_run:
            val_run_id = val_wandb_id_file.read_text().strip()
            logging.info(f"Resuming validation wandb run: {val_run_id}")
            wandb.init(id=val_run_id, resume="must", project=config.project_name)
        else:
            if val_wandb_id_file.exists():
                logging.info(
                    f"Starting new validation wandb run "
                    f"(--new_wandb_run set; previous id was {val_wandb_id_file.read_text().strip()})"
                )
            wandb.init(
                name=val_run_name,
                group=run_name,
                config=_logging.json_safe(dataclasses.asdict(config)),
                project=config.project_name,
            )
            val_wandb_id_file.write_text(wandb.run.id)
    else:
        wandb.init(mode="disabled")


def run_validation_only(config: _config.TrainConfig) -> None:
    """Run validation on the selected checkpoint steps without training.

    Iterates through `config.validate_only_steps` (every saved step when empty) in the checkpoint
    directory, restores critic parameters for each, runs validation, and logs results to wandb.
    """
    mesh = _sharding.initialize_mesh(
        tpu_run=config.tpu_run,
        slurm_run=config.slurm_run,
        checkpoint_base_dir=config.checkpoint_base_dir,
        num_fsdp_devices=config.fsdp_devices,
        num_tensor_devices=config.tensor_parallelism,
    )
    _logging.init_logging()
    logging.info(f"Running validation-only mode on: {platform.node()}")

    _config_validation.validate_config(config)
    checkpoint_dir = config.checkpoint_dir
    logging.info(f"Checkpoint directory: {checkpoint_dir}")

    with contextlib.ExitStack() as readers:
        checkpoint_manager = _checkpoints.open_checkpoint_manager(checkpoint_dir)
        readers.callback(checkpoint_manager.close)

        all_steps = _select_validation_steps(checkpoint_manager, config.validate_only_steps)

        logging.info(f"Found {len(all_steps)} checkpoints to validate: {all_steps}")

        _init_validation_wandb(config)

        data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
        init_rng = jax.random.key(config.seed)

        init_result = _init_state.init_train_state(config, init_rng, mesh, resume=True)
        restore_spec = _checkpoints.build_validation_restore_spec(config, init_result)

        train_loss_eval_loader = None
        train_loss_eval_step = None
        if config.num_train_loss_eval_batches > 0:
            if config.train_loss_eval_batch_size % jax.device_count() != 0:
                raise ValueError(
                    f"train_loss_eval_batch_size={config.train_loss_eval_batch_size} must be divisible by "
                    f"device_count={jax.device_count()}."
                )
            train_loss_eval_config = dataclasses.replace(config, batch_size=config.train_loss_eval_batch_size)
            train_loss_eval_loader = _data_loader.create_data_loader(
                train_loss_eval_config,
                sharding=data_sharding,
                shuffle=False,
            )
            readers.callback(train_loss_eval_loader.close)
            replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
            train_loss_eval_step = _validation.compile_training_loss_evaluation_step(
                restore_spec.critic_model_def,
                params_sharding=restore_spec.critic_params_sharding,
                data_sharding=data_sharding,
                replicated_sharding=replicated_sharding,
            )
            prepare_training_loss_batch = _build_prompt_encoder(config, mesh)

        data_factory = _data_config_utils.plot_validation_data_factory(config)
        validation = _build_plot_datasets(config, data_factory)
        reference_action_overrides = _validation.load_reference_action_overrides(
            config, action_horizon=config.model.action_horizon
        )
        action_clip_bounds = _validation.validation_action_clip_bounds(config, data_factory)

        splits = [("val", "", validation)]
        if config.num_val_train_trajectories > 0:
            train_factory = dataclasses.replace(data_factory, discover_split="train")
            train_seen = _build_plot_datasets(config, train_factory, train_seen=True)
            splits.append(("train_seen", "_train_seen", train_seen))

        timer = Timer()
        plots = _ValidationPlots(
            config=config,
            data_sharding=data_sharding,
            timer=timer,
            video_fps=_validation.video_validation_playback_fps(config.model),
            action_clip_bounds=action_clip_bounds,
            action_overrides=reference_action_overrides,
        )
        validation_key = jax.random.key(config.seed)

        for step in all_steps:
            # A checkpoint must draw the same noise in isolation and in a sweep.
            loss_eval_rng, rng = jax.random.split(jax.random.fold_in(validation_key, step))
            logging.info(f"Validating step {step}...")

            restored_params = _checkpoints.restore_validation_state(checkpoint_manager, step, restore_spec)
            model = nnx.merge(restore_spec.critic_model_def, restored_params)

            # Validation forwards may invoke `jax.lax.with_sharding_constraint`
            # with a `PartitionSpec`, which requires an active JAX mesh — install
            # the same mesh that the train step uses.
            with _sharding.set_mesh(mesh):
                if train_loss_eval_loader is not None and train_loss_eval_step is not None:
                    raw_metrics = _validation.evaluate_training_loss_batches(
                        training_loss_step=train_loss_eval_step,
                        critic_params=restored_params,
                        data_loader=train_loss_eval_loader,
                        num_batches=config.num_train_loss_eval_batches,
                        rng=loss_eval_rng,
                        prepare_batch=prepare_training_loss_batch,
                    )
                    averaged_metrics = {f"validation/{key}": value for key, value in raw_metrics.items()}
                    wandb.log(averaged_metrics, step=step)
                    logging.info(
                        "Step %s training-style validation: %s",
                        step,
                        ", ".join(f"{key}={float(value):.5f}" for key, value in averaged_metrics.items()),
                    )

                # Each pass advances the same key. Finish both value passes before either video pass.
                for prefix, suffix, datasets in splits:
                    if validation.value is not None and datasets.value is not None:
                        with timer.context(f"validation_plot{suffix}"):
                            rng = plots.values(model, datasets.value, step, rng, prefix=prefix)
                for prefix, suffix, datasets in splits:
                    if validation.video_samples is not None and datasets.video_samples is not None:
                        with timer.context(f"validation_joint_video{suffix}"):
                            rng = plots.videos(model, datasets.video_samples, step, rng, prefix=prefix)

            logging.info(f"Step {step} validation complete")

    logging.info("Validation-only mode complete")


def main(config: _config.TrainConfig, *, strict_resume: bool = False) -> None:
    training_utils.require_writable_compilation_cache()
    if config.validate_only:
        run_validation_only(config)
        return

    mesh = _sharding.initialize_mesh(
        tpu_run=config.tpu_run,
        slurm_run=config.slurm_run,
        checkpoint_base_dir=config.checkpoint_base_dir,
        num_fsdp_devices=config.fsdp_devices,
        num_tensor_devices=config.tensor_parallelism,
    )
    _logging.init_logging()
    logging.info(f"Running on: {platform.node()}")

    _config_validation.validate_config(config)
    _config_validation.validate_expert_proprio_statistics(config)
    if _pdd.distills(config.model.pdd) and isinstance(config.weight_loader, _weight_loaders.PddStudentWeightLoader):
        # Orbax can initialize JAX, so inspect the teacher only after distributed setup, including on resume.
        _weight_loaders.require_video_source(config.model.pdd.teacher_params_path, distilled=False)
    if config.gradient_accumulation_steps > 1:
        micro_batch_size = config.batch_size // config.gradient_accumulation_steps
        logging.info(
            f"Gradient accumulation: {config.gradient_accumulation_steps} micro-batches of {micro_batch_size} "
            f"({micro_batch_size // jax.device_count()} per device) per optimizer update."
        )

    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    rng = jax.random.key(config.seed)
    rng, init_rng = jax.random.split(rng)

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
        recover_initial=config.recover_initial,
    )

    if strict_resume and config.resume and not resuming:
        checkpoint_manager.close()
        raise ValueError(f"--resume requires an existing training checkpoint in {config.checkpoint_dir}.")
    resume_step = checkpoint_manager.latest_step() if resuming else None
    resume_cursor = None
    if resuming:
        # Before the data loader and the state are built: a refused resume costs nothing on every host.
        if resume_step is None:
            raise RuntimeError("No checkpoint step available for resume.")
        _checkpoints.require_resumable_token_positions(checkpoint_manager, config.model, resume_step)
        if (restored_rng := _checkpoints.restore_training_rng(checkpoint_manager, resume_step)) is not None:
            rng = restored_rng
            resume_cursor = _checkpoints.restore_queue_cursor(checkpoint_manager, resume_step)
        # Checkpoint labels are zero-based. A completed run may no longer have any live producers.
        if resume_step + 1 >= config.num_train_steps:
            logging.info("Checkpoint %d already covers the requested %d updates.", resume_step, config.num_train_steps)
            checkpoint_manager.close()
            return

    def start_logging(*, resume_run: bool) -> None:
        _logging.init_wandb(
            config, resuming=resume_run, enabled=config.wandb_enabled, multi_process=config.tpu_run or config.slurm_run
        )

    if not config.recover_initial:
        start_logging(resume_run=resuming)

    logging.info("Creating data loader...")
    data_loader, rolling_fragment_coordinator = _data_loader.create_data_loader_for_training(
        config,
        sharding=data_sharding,
        resume_step=resume_step,
        resume_cursor=resume_cursor,
    )
    logging.info("Data loader created")

    if config.recover_initial:
        # Check every queue journal before creating a tracking run or changing an existing run ID.
        start_logging(resume_run=config.wandb_enabled and (config.checkpoint_dir / "wandb_id.txt").is_file())
        logging.info("Replaying the initial latent queue from step zero with the supplied initial weights and seed.")

    total_transitions: int | None = None
    if rolling_fragment_coordinator is not None:
        total_transitions = rolling_fragment_coordinator.total_transitions
        logging.info(
            f"Training dataset size: {rolling_fragment_coordinator.host_transitions:,} transitions on this host; "
            f"{total_transitions:,} exact transitions in the rolling-fragment catalog."
        )
    elif data_loader.dataset_size is not None:
        per_host_transitions = int(data_loader.dataset_size)
        total_transitions = sum(
            _host_coordination.allgather_int(
                per_host_transitions,
                stage="transitions per shard round",
            )
        )
        logging.info(
            f"Training dataset size: {per_host_transitions:,} transitions on this host; "
            f"{total_transitions:,} total across {jax.process_count()} host(s)."
        )
    # Note: the data iterator is created AFTER `init_train_state` below. `iter()` spawns the
    # DataLoader workers, which then decode from disk in the background and contend with the
    # checkpoint restore — overlapping them roughly doubled restore's wall time.

    validation = _lerobot_loader.ValidationDatasetSet(value=None, video_samples=None)
    if config.plot_interval <= config.num_train_steps:
        # Plot validation must use the original source, before the trainer localizes its shard.
        data_factory = _data_config_utils.plot_validation_data_factory(config)
        validation = _build_plot_datasets(config, data_factory)
    else:
        logging.info(
            f"plot_interval ({config.plot_interval}) > num_train_steps ({config.num_train_steps}), skipping validation"
        )

    action_clip_bounds = _validation.validation_action_clip_bounds(config, config.data)
    video_validation_fps = _validation.video_validation_playback_fps(config.model)

    init_result = _init_state.init_train_state(config, init_rng, mesh, resume=resuming)
    critic_state = init_result.train_state
    critic_sharding = init_result.sharding

    if resuming:
        critic_state = _checkpoints.restore_state(
            checkpoint_manager,
            critic_state,
            data_loader,
            step=resume_step,
            model_config=config.model,
            state_sharding=critic_sharding,
            partial_restore=config.resume_partial_restore,
        )
        if resume_cursor is not None:
            # A crash may have left bundles from this already durable checkpoint on disk.
            # Restore on every host before retiring anything, even when no new bundle has arrived yet.
            jax.block_until_ready(critic_state)
            _host_coordination.barrier(stage=f"restored latent queue checkpoint {resume_step}")
            _checkpoints.commit_queue_cursor(data_loader, resume_step, resume_cursor)

    _lerobot_loader.configure_worker_environment(num_workers=config.num_workers, tpu_run=config.tpu_run)

    encode_prompts = _build_prompt_encoder(config, mesh)

    # Start the data iterator after state initialization (see the note above on
    # why worker creation is deferred past `init_train_state`).
    data_iter = iter(data_loader)
    data_iter_to_close = data_iter
    raw_batch = next(data_iter)
    batch = encode_prompts(raw_batch)
    logging.info(f"Initialized data loader. Batch keys: {list(batch.keys())}")
    if config.debug_reuse_single_batch:
        logging.info("Debug mode enabled: reusing the first training batch for every step.")
        data_iter = None
    if config.wandb_enabled:
        _logging.log_first_batch_images(batch)
    # The held-out loss compares fixed held-out batches with the first training batch this start read; after a resume
    # that is another training batch than the first start's.
    heldout_loss_batches: dict[str, list[dict[str, Any]]] = {}
    if config.heldout_loss_queue is not None:
        heldout_loss_batches = {
            "val": _data_loader.read_heldout_latent_batches(config, sharding=data_sharding),
            "train": [batch],
        }
        logging.info(
            f"Read {len(heldout_loss_batches['val'])} held-out batches from {config.heldout_loss_queue.root} for the "
            f"held-out loss every {config.heldout_loss_interval} steps."
        )

    # Held-out action-generation validation: cache a fixed set of micro-batches from the disjoint
    # `discover_split="val"` split once at startup, so the cadence-gated diagnostic can run on data
    # the model never trains on (logged under `val/`). Built eagerly here — not lazily — so a
    # misconfigured or empty val split fails fast before the training loop rather than mid-run.
    # `num_workers=0` (no persistent workers) lets the loader be closed immediately after caching.
    # Reusing `config` (micro-batch sized) and `data_sharding` keeps the cached batches
    # byte-compatible with the already-compiled action-generation step, so no second jit trace.
    cached_val_action_gen_batches: list[dict[str, Any]] = []
    if config.val_action_gen_holdout:
        val_loader_config = dataclasses.replace(
            config,
            data=_config.with_discover_split(config.data, "val"),
            num_workers=0,
            # This derived config only builds the throwaway val loader; it is not a training run.
            # Clearing the holdout flag keeps `TrainConfig.__post_init__` from re-raising its own
            # `discover_split="train"` guard against the just-swapped `discover_split="val"`.
            val_action_gen_holdout=False,
        )
        val_loader = _data_loader.create_data_loader(val_loader_config, sharding=data_sharding, shuffle=True)
        with contextlib.closing(val_loader):
            cached_val_action_gen_batches = [
                encode_prompts(raw_val_batch)
                for raw_val_batch in itertools.islice(iter(val_loader), VAL_ACTION_GEN_HOLDOUT_BATCHES)
            ]
        if not cached_val_action_gen_batches:
            raise RuntimeError(
                f"val_action_gen_holdout=True but the held-out val split (discover_split='val') yielded "
                f"no micro-batches for config {config.name!r}; cannot build the val/ action-generation "
                "diagnostic."
            )
        logging.info(
            f"Cached {len(cached_val_action_gen_batches)} held-out val micro-batches for the "
            "action-generation diagnostic."
        )

    logging.info(f"Initialized state - Critic: {training_utils.array_tree_to_info(critic_state.params)}")

    param_count_metrics = _logging.log_param_counts(
        critic_state.params,
        init_result.critic_loaded_params,
        init_result.critic_loaded_keys,
        config.trainable_filter,
        resuming=resuming,
        label="Critic",
    )

    jax.block_until_ready(critic_state)

    if config.wandb_enabled:
        _logging.log_first_batch_diagnostics(critic_state, batch, mesh=mesh)

    pdd_teacher = _load_pdd_teacher_if_distilling(config, mesh)

    lr_schedule = config.lr_schedule.create()
    compiled_steps = _compile_train_steps(
        config,
        lr_schedule,
        critic_sharding,
        data_sharding,
        replicated_sharding,
        pdd_teacher=pdd_teacher,
    )

    start_step = int(critic_state.step)
    pbar = _SynchronizedRateTqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )
    timer = Timer()
    process_memory_tracker = _memory_utils.ProcessMemoryTracker(
        (
            "train_step_compute",
            "data_acknowledge",
            "data_fetch",
            "data_postprocess",
            "checkpoint_save",
        )
    )
    param_count_logged = False
    profiler_active = False
    profile_start = config.profile_skip_steps
    profile_end = config.profile_skip_steps + config.profile_num_steps
    previous_synchronized_step: int | None = None
    previous_synchronized_time: float | None = None
    previous_rate_log_step: int | None = None
    previous_rate_log_time: float | None = None
    synchronized_step_seconds: float | None = None
    # Step of the submitted checkpoint not yet passed to `finish_training_state`.
    pending_checkpoint_step: int | None = None

    plots = _ValidationPlots(
        config=config,
        data_sharding=data_sharding,
        timer=timer,
        video_fps=video_validation_fps,
        action_clip_bounds=action_clip_bounds,
    )

    def generate_plots(step: int, state: training_utils.TrainState, rng: at.KeyArrayLike) -> at.KeyArrayLike:
        if validation.value is not None:
            with timer.context("validation_plot"), _sharding.set_mesh(mesh):
                model = nnx.merge(state.model_def, state.params)
                rng = plots.values(model, validation.value, step, rng)
        if validation.video_samples is not None:
            with timer.context("validation_joint_video"), _sharding.set_mesh(mesh):
                model = nnx.merge(state.model_def, state.params)
                rng = plots.videos(model, validation.video_samples, step, rng)
        return rng

    for step in pbar:
        timer.tick("step_total")

        if config.profile_log_dir is not None and step == profile_start and not profiler_active:
            # JAX dispatches training steps asynchronously. Drain work queued before
            # the capture so the trace starts at an actual step boundary.
            jax.block_until_ready(critic_state)
            jax.profiler.start_trace(config.profile_log_dir)
            profiler_active = True
            logging.info(
                "Started JAX profiler trace at step %d, capturing %d steps to %s",
                step,
                config.profile_num_steps,
                config.profile_log_dir,
            )

        rng, step_rng = jax.random.split(rng)
        step_annotation = (
            jax.profiler.StepTraceAnnotation("train_step", step_num=step)
            if profiler_active
            else contextlib.nullcontext()
        )
        with (
            step_annotation,
            process_memory_tracker.context("train_step_compute"),
            timer.context("train_step_compute"),
            _sharding.set_mesh(mesh),
        ):
            critic_state, train_metrics = compiled_steps.critic_step(critic_state, batch, step_rng)

        if step % config.log_interval == 0:
            _logging.raise_on_nonfinite_training_metrics(train_metrics, step)
            if pending_checkpoint_step is not None:
                _checkpoints.raise_if_checkpoint_write_failed(
                    checkpoint_manager,
                    step=pending_checkpoint_step,
                    rolling_fragment_coordinator=rolling_fragment_coordinator,
                )
            synchronized_time = time.monotonic()
            synchronized_step = step + 1
            if previous_synchronized_step is not None and previous_synchronized_time is not None:
                pbar.record_synchronized_window(
                    synchronized_step - previous_synchronized_step,
                    synchronized_time - previous_synchronized_time,
                )
            previous_synchronized_step = synchronized_step
            previous_synchronized_time = synchronized_time

            if previous_rate_log_step is not None and previous_rate_log_time is not None:
                rate_log_steps = synchronized_step - previous_rate_log_step
                synchronized_step_seconds = (synchronized_time - previous_rate_log_time) / rate_log_steps
                logging.info(
                    "Synchronized training rate over %d completed steps: %.3f s/step",
                    rate_log_steps,
                    synchronized_step_seconds,
                )
            previous_rate_log_step = synchronized_step
            previous_rate_log_time = synchronized_time

        if profiler_active and step + 1 == profile_end:
            # Steps are dispatched asynchronously; wait for the device to drain so
            # the trace captures the profiled steps to completion.
            jax.block_until_ready(critic_state)
            jax.profiler.stop_trace()
            profiler_active = False
            logging.info("Stopped JAX profiler trace at step %d; trace at %s", step, config.profile_log_dir)

        # Combine action and video samples at the same step, even between regular training logs.
        generation_metrics = {}
        if (
            compiled_steps.action_generation_metrics is not None
            and config.val_action_gen_interval > 0
            and step > 0
            and step % config.val_action_gen_interval == 0
        ):
            with timer.context("val_action_gen"), _sharding.set_mesh(mesh):
                if config.val_action_gen_holdout:
                    val_gen_metrics = _run_holdout_action_gen(
                        compiled_steps.action_generation_metrics,
                        critic_state,
                        cached_val_action_gen_batches,
                        config.seed,
                    )
                else:
                    rng, val_gen_rng = jax.random.split(rng)
                    val_gen_metrics = compiled_steps.action_generation_metrics(critic_state, batch, val_gen_rng)
                jax.block_until_ready(val_gen_metrics)
            if config.val_action_gen_holdout:
                if config.wandb_enabled and jax.process_index() == 0:
                    wandb.log({f"val/{k}": v for k, v in jax.device_get(val_gen_metrics).items()}, step=step)
            else:
                generation_metrics.update({f"train/{k}": v for k, v in val_gen_metrics.items()})

        if (
            compiled_steps.video_generation_metrics is not None
            and config.val_video_gen_interval > 0
            and step > 0
            and step % config.val_video_gen_interval == 0
        ):
            rng, video_gen_rng = jax.random.split(rng)
            with timer.context("val_video_gen"), _sharding.set_mesh(mesh):
                video_gen_metrics = compiled_steps.video_generation_metrics(critic_state, batch, video_gen_rng)
                jax.block_until_ready(video_gen_metrics)
            generation_metrics.update({f"train/{k}": v for k, v in video_gen_metrics.items()})

        if compiled_steps.heldout_loss is not None and (
            step % config.heldout_loss_interval == 0 or step == config.num_train_steps - 1
        ):
            with timer.context("heldout_loss"), _sharding.set_mesh(mesh):
                heldout_metrics = _run_heldout_loss(
                    compiled_steps.heldout_loss, critic_state, heldout_loss_batches, config.seed
                )
            if config.wandb_enabled and jax.process_index() == 0:
                wandb.log(heldout_metrics, step=step)
            logging.info(f"Held-out loss at step {step}: {heldout_metrics}")

        # Logging
        should_log = step % config.log_interval == 0 or step == config.num_train_steps - 1
        # Batch input statistics and timing summaries change slowly and are verbose,
        # so log them on a coarser cadence than the core scalars to keep wandb traffic down.
        should_log_verbose = (
            step > start_step and step % config.verbose_log_interval == 0
        ) or step == config.num_train_steps - 1
        if should_log or should_log_verbose or (not param_count_logged and step == start_step):
            train_metrics.update(generation_metrics)
            train_metrics = jax.device_get(train_metrics)
            if synchronized_step_seconds is not None:
                train_metrics["average_times/synchronized_step"] = synchronized_step_seconds

            if should_log_verbose:
                transition = _value_fn.Transition.from_batch(batch)
                batch_stats = _logging.compute_training_batch_statistics(transition)
                train_metrics.update(jax.device_get(batch_stats))
                # Loop locals persist between iterations; release this diagnostic view so it does not pin
                # the full sharded video batch on device until the next verbose logging step.
                del transition, batch_stats

            if not param_count_logged and step == start_step:
                train_metrics.update(param_count_metrics)
                if total_transitions is not None:
                    train_metrics["dataset/total_transitions"] = total_transitions
                param_count_logged = True
            if rolling_fragment_coordinator is not None:
                train_metrics["epoch"] = rolling_fragment_coordinator.epoch_progress
                rolling_metrics = rolling_fragment_coordinator.metrics()
                raw_video_metrics = rolling_fragment_coordinator.raw_video_cache_metrics()
                materialization_metrics = rolling_fragment_coordinator.fragment_materialization_metrics()
                train_metrics.update(
                    _logging.rolling_fragment_metrics(
                        rolling_metrics,
                        raw_video_metrics,
                        materialization_metrics,
                    )
                )
            elif data_loader.dataset_size is not None:
                train_metrics["epoch"] = (step + 1) * config.batch_size / int(data_loader.dataset_size)

            if should_log_verbose:
                timing_metrics = {f"average_times/{k}": v for k, v in timer.get_average_times(reset=False).items()}
                timing_metrics.update({f"total_times/{k}": v for k, v in timer.get_total_times(reset=True).items()})
                train_metrics.update(timing_metrics)
            host_ram_summary = None
            process_ram_summary = None
            device_hbm_summary = None
            if should_log_verbose:
                host_ram_metrics, host_ram_summary = _memory_utils.collect_host_ram_metrics()
                train_metrics.update(host_ram_metrics)
                process_ram_metrics, process_ram_summary = _memory_utils.collect_process_memory_metrics(
                    process_memory_tracker
                )
                train_metrics.update(process_ram_metrics)
                device_hbm_metrics, device_hbm_summary = _memory_utils.collect_device_hbm_metrics()
                train_metrics.update(device_hbm_metrics)

            metrics_str = ", ".join(
                f"{k}={v:.4f}" if isinstance(v, int | float) else f"{k}={v}"
                for k, v in train_metrics.items()
                if not k.startswith(("host_ram/worker_", "device_hbm/worker_", "histogram/"))
            )
            pbar.write(f"Step {step}: {metrics_str}")
            if jax.process_index() == 0 and host_ram_summary is not None:
                logging.info(f"Step {step} host RAM: {host_ram_summary}")
                logging.info(f"Step {step} process RAM: {process_ram_summary}")
                logging.info(f"Step {step} device HBM: {device_hbm_summary}")
            _logging.materialize_wandb_histograms(train_metrics)
            wandb.log(train_metrics, step=step)
        elif generation_metrics and jax.process_index() == 0:
            generation_metrics = jax.device_get(generation_metrics)
            logging.info("Generation metrics at step %d: %s", step, generation_metrics)
            wandb.log(generation_metrics, step=step)

        with process_memory_tracker.context("data_acknowledge"), timer.context("data_acknowledge"):
            data_loader.acknowledge_consumed_batch()

        # The epoch rollover replaces the coordinator, which refuses to close with an uncommitted frontier, so a
        # still-pending checkpoint is finished (made durable and committed) first.
        if (
            config.rolling_fragment_repeat_epochs
            and rolling_fragment_coordinator is not None
            and rolling_fragment_coordinator.epoch_complete
            and data_iter is not None
            and step + 1 < config.num_train_steps
        ):
            if pending_checkpoint_step is not None:
                _checkpoints.finish_training_state(
                    checkpoint_manager,
                    data_loader=data_loader,
                    step=pending_checkpoint_step,
                    rolling_fragment_coordinator=rolling_fragment_coordinator,
                )
                pending_checkpoint_step = None
            data_loader, rolling_fragment_coordinator = _data_loader.advance_rolling_fragment_epoch(
                config,
                sharding=data_sharding,
                data_iterator=data_iter_to_close,
                data_loader=data_loader,
                coordinator=rolling_fragment_coordinator,
            )
            data_iter = iter(data_loader)
            data_iter_to_close = data_iter

        # Data loading
        if data_iter is not None and step + 1 < config.num_train_steps:
            with process_memory_tracker.context("data_fetch"), timer.context("data_fetch"):
                raw_batch = next(data_iter)
            with process_memory_tracker.context("data_postprocess"), timer.context("data_postprocess"):
                batch = encode_prompts(raw_batch)
        timer.tock("step_total")

        # Scheduled plots consume draws from the same stream as training. Persist the resulting key.
        if step > 0 and step % config.plot_interval == 0:
            rng = generate_plots(step, critic_state, rng)

        # Checkpointing
        if config.save_interval > 0 and (
            (step % config.save_interval == 0 and step > 0) or step == config.num_train_steps - 1
        ):
            with process_memory_tracker.context("checkpoint_save"), timer.context("checkpoint_save"):
                if pending_checkpoint_step is not None:
                    _checkpoints.finish_training_state(
                        checkpoint_manager,
                        data_loader=data_loader,
                        step=pending_checkpoint_step,
                        rolling_fragment_coordinator=rolling_fragment_coordinator,
                    )
                    pending_checkpoint_step = None
                if _checkpoints.save_training_state(
                    checkpoint_manager,
                    critic_state=critic_state,
                    data_loader=data_loader,
                    step=step,
                    next_rng=rng,
                    rolling_fragment_coordinator=rolling_fragment_coordinator,
                ):
                    pending_checkpoint_step = step

    if pending_checkpoint_step is not None:
        logging.info("Waiting for the checkpoint of step %d to finish", pending_checkpoint_step)
        _checkpoints.finish_training_state(
            checkpoint_manager,
            data_loader=data_loader,
            step=pending_checkpoint_step,
            rolling_fragment_coordinator=rolling_fragment_coordinator,
        )
    # Extra end-of-run plots would not happen during uninterrupted training. Finish saving first
    # so extending the run uses the right key even if rendering fails.
    last_step = config.num_train_steps - 1
    if start_step <= last_step and (last_step == 0 or last_step % config.plot_interval != 0):
        generate_plots(last_step, critic_state, rng)
    data_iter_to_close.close()
    data_loader.close()
    if rolling_fragment_coordinator is not None:
        rolling_fragment_coordinator.close()
    checkpoint_manager.close()


def _build_prompt_encoder(
    config: _config.TrainConfig, mesh: jax.sharding.Mesh
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """The step that encodes a batch's packed prompt tokens into text features, applied to every batch the model sees.

    With an online text encoder and no latent queue (whose bundles already carry the features), the loader packs each
    sample's prompt tokens, so training and validation batches alike need them encoded here before the model reads
    them. Otherwise the batches already carry their features and pass through unchanged.
    """
    online_text_encoder = (
        config.data.online_text_encoder if isinstance(config.data, _config.JointLeRobotDataConfig) else None
    )
    if online_text_encoder is None or config.latent_queue is not None:
        return lambda batch: batch
    return _ltx_text_encoder.OnlineLtxTextEncoder(online_text_encoder, mesh).attach_packed_text_embeddings


def _load_pdd_teacher_if_distilling(
    config: _config.TrainConfig, mesh: jax.sharding.Mesh
) -> tuple[Any, nnx.State] | None:
    """The frozen teacher of a PDD student under distillation, and None for any other model, which trains through its
    ordinary loss (a model that only carries distilled PDD heads included)."""
    if not _pdd.distills(getattr(config.model, "pdd", None)):
        return None
    return _load_pdd_teacher(config, mesh)


def _load_pdd_teacher(config: _config.TrainConfig, mesh: jax.sharding.Mesh) -> tuple[Any, nnx.State]:
    """The frozen teacher backbone of a PDD student: `(graphdef, state)` with bfloat16 weights from
    `config.model.pdd.teacher_params_path`, sharded like the student's parameters.

    It is loaded on every start, resumes included, and is never part of the trained state or its checkpoints.
    """
    pdd = config.model.pdd
    assert _pdd.distills(pdd), "Only a PDD student under distillation has a teacher to load."
    assert pdd.teacher_params_path is not None
    # `jax.eval_shape` returns only array pytrees, so the graph definition that `nnx.split` also produces is carried out
    # of the traced function through this list.
    graphdefs = []

    def teacher_state() -> tuple[nnx.State, nnx.State]:
        graphdef, params, rest = nnx.split(
            config.model.create(jax.random.key(0)).build_pdd_teacher_backbone(), nnx.Param, ...
        )
        graphdefs.append(graphdef)
        return params, rest

    # Shapes only, as `init_train_state` builds the trained state: no parameter is materialized.
    abstract_params, abstract_rest = jax.eval_shape(teacher_state)
    (graphdef,) = graphdefs
    if jax.tree.leaves(abstract_rest):
        raise ValueError(
            f"The PDD teacher backbone holds non-parameter state this loader does not fill: {abstract_rest}"
        )
    restored = _weight_loaders.restore_joint_critic_params(
        pdd.teacher_params_path, restore_reference={"backbone": abstract_params.to_pure_dict()}
    )["backbone"]
    restored = jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if np.issubdtype(leaf.dtype, np.floating) else leaf, restored
    )
    teacher_sharding = _sharding.fsdp_sharding(
        restored,
        mesh,
        log=False,
        replicate_path_regex=config.fsdp_replicate_path_regex,
        prefer_leading_axis=config.fsdp_prefer_leading_axis,
    )
    placed = _init_state.place_process_replicated_arrays(restored, teacher_sharding)
    _nnx_utils.replace_state_from_pure_dict_numeric_key_compat(abstract_params, placed)
    logging.info(
        f"Loaded the PDD teacher from {pdd.teacher_params_path}: {training_utils.array_tree_to_info(abstract_params)}"
    )
    return graphdef, abstract_params


def _compile_train_steps(
    config: _config.TrainConfig,
    lr_schedule: optax.Schedule,
    critic_sharding: Any,
    data_sharding: jax.sharding.NamedSharding,
    replicated_sharding: jax.sharding.NamedSharding,
    pdd_teacher: tuple[Any, nnx.State] | None = None,
) -> _CompiledTrainSteps:
    """Compile the train and optional sampling-diagnostic functions.

    `pdd_teacher` is the `(graphdef, state)` of a PDD student's frozen teacher backbone (see `_load_pdd_teacher`).
    """
    critic_gradient_sharding = critic_sharding.params.filter(config.trainable_filter)
    action_generation_metrics = None
    if getattr(config.model, "predict_actions", False):
        action_generation_metrics = jax.jit(
            _validation.action_generation_metrics_step,
            in_shardings=(critic_sharding, data_sharding, replicated_sharding),
            out_shardings=replicated_sharding,
        )
    heldout_loss = None
    if config.heldout_loss_queue is not None:
        heldout_loss = jax.jit(
            _validation.heldout_loss_step,
            in_shardings=(critic_sharding, data_sharding, replicated_sharding),
            out_shardings=replicated_sharding,
        )
    video_generation_metrics = None
    if config.val_video_gen_interval > 0:
        video_generation_metrics = jax.jit(
            _validation.video_generation_metrics_step,
            in_shardings=(critic_sharding, data_sharding, replicated_sharding),
            out_shardings=replicated_sharding,
        )

    if pdd_teacher is not None:
        if heldout_loss is not None:
            raise ValueError("The held-out loss is the flow-matching loss, which a PDD student does not train.")
        teacher_graphdef, teacher_state = pdd_teacher
        teacher_sharding = jax.tree.map(lambda leaf: leaf.sharding, teacher_state)

        def _pdd_train_step(
            critic_state: training_utils.TrainState,
            teacher_state: nnx.State,
            batch: dict[str, Any],
            rng: at.KeyArrayLike,
        ) -> tuple[training_utils.TrainState, dict[str, Any]]:
            return value_function_train_step(
                config,
                lr_schedule,
                critic_state,
                batch,
                rng,
                gradient_sharding=critic_gradient_sharding,
                pdd_teacher_graphdef=teacher_graphdef,
                pdd_teacher_state=teacher_state,
            )

        jit_pdd_train_step = jax.jit(
            _pdd_train_step,
            in_shardings=(critic_sharding, teacher_sharding, data_sharding, replicated_sharding),
            out_shardings=(critic_sharding, replicated_sharding),
            donate_argnums=(0,),
        )
        return _CompiledTrainSteps(
            # The teacher is an argument, not a closure constant, so it is never baked into the compiled program.
            critic_step=lambda critic_state, batch, rng: jit_pdd_train_step(critic_state, teacher_state, batch, rng),
            action_generation_metrics=None,
            video_generation_metrics=None,
            heldout_loss=None,
        )

    def _train_step(
        critic_state: training_utils.TrainState, batch: dict[str, Any], rng: at.KeyArrayLike
    ) -> tuple[training_utils.TrainState, dict[str, Any]]:
        return value_function_train_step(
            config,
            lr_schedule,
            critic_state,
            batch,
            rng,
            gradient_sharding=critic_gradient_sharding,
        )

    jit_train_step = jax.jit(
        _train_step,
        in_shardings=(critic_sharding, data_sharding, replicated_sharding),
        out_shardings=(critic_sharding, replicated_sharding),
        donate_argnums=(0,),
    )
    return _CompiledTrainSteps(
        critic_step=jit_train_step,
        action_generation_metrics=action_generation_metrics,
        video_generation_metrics=video_generation_metrics,
        heldout_loss=heldout_loss,
    )


if __name__ == "__main__":
    main(_config.cli())
