"""Initialize the `TrainState` of the model a `TrainConfig` trains.

Builds the model from a `TrainConfig`, runs the
weight-loader to seed any pretrained subset, casts dtypes per the freeze /
trainable filters, and shards the resulting state across the FSDP mesh.

In `resume=True` mode, returns the abstract shape tree only (no on-device
arrays), suitable as the restore target for `orbax.CheckpointManager.restore`.
"""

import dataclasses
from typing import Any

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import optax

import optimist.shared.nnx_utils as nnx_utils
import optimist.training.config as _config
import optimist.training.sharding as sharding
import optimist.training.utils as training_utils
import optimist.training.weight_loaders as _weight_loaders
import optimist_core.array_typing as at


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    def is_loaded(subtree: Any) -> bool:
        return not any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree_util.tree_leaves(subtree))

    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if is_loaded(v)}
    )


@dataclasses.dataclass(frozen=True)
class InitTrainStateResult:
    train_state: training_utils.TrainState
    sharding: Any
    critic_loaded_params: int  # 0 if resuming
    critic_loaded_keys: frozenset[str]  # Empty if resuming


def place_process_replicated_arrays(
    arrays: at.Params,
    shardings: at.PyTree[jax.sharding.Sharding],
) -> at.Params:
    """Place identical host arrays directly into their global shardings.

    Every process restores the same complete warm-start checkpoint. Passing those NumPy arrays to
    ``jax.device_put`` with a multi-process sharding makes JAX validate equality through a full
    cross-host all-gather before slicing the arrays, which transiently materializes the model in HBM.
    ``make_array_from_process_local_data`` can slice the complete host copy directly because the
    explicit global shapes match the local shapes.
    """
    global_shapes = jax.tree.map(lambda array: array.shape, arrays)
    return jax.make_array_from_process_local_data(shardings, arrays, global_shapes)


@at.typecheck
def init_train_state(
    config: _config.TrainConfig,
    init_rng: at.KeyArrayLike,
    mesh: jax.sharding.Mesh,
    *,
    resume: bool,
) -> InitTrainStateResult:
    """Initialize the training state of `config.model`."""

    optimizer_state_dtype = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}[config.optimizer_state_dtype]

    def init_optimizer_state(
        tx: optax.GradientTransformation,
        params: nnx.State,
    ) -> optax.OptState:
        # Optax's dtype-inferred state buffers, including Adam moments, inherit the parameter
        # dtype passed to `init`. Use a temporary cast state without changing stored master weights.
        optimizer_init_params = nnx_utils.state_map(
            params,
            config.trainable_filter,
            lambda p: p.replace(p.value.astype(optimizer_state_dtype)) if p.value is not None else p,
        ).filter(config.trainable_filter)
        return tx.init(optimizer_init_params)

    critic_tx = config.optimizer.create(config.lr_schedule.create())
    model_config = config.model

    def init_critic(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        model = model_config.create(model_rng)

        if partial_params is not None:
            graphdef, state = nnx.split(model)
            nnx_utils.replace_state_from_pure_dict_numeric_key_compat(state, partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Frozen params: always bf16 in storage (no opt state, so no precision
        # cost; saves memory).
        params = nnx_utils.state_map(
            params,
            config.freeze_filter,
            lambda p: p.replace(p.value.astype(jnp.bfloat16)),
        )
        # Trainable params (master weights) are always stored fp32.
        params = nnx_utils.state_map(
            params,
            config.trainable_filter,
            lambda p: p.replace(p.value.astype(jnp.float32)) if p.value is not None else p,
        )
        # EMA target params: stored fp32 to stabilize the slow Polyak track. They carry no
        # optimizer state (excluded from `trainable_filter`).
        params = nnx_utils.state_map(
            params,
            nnx_utils.EMA_TARGET_PARAM_FILTER,
            lambda p: p.replace(p.value.astype(jnp.float32)) if p.value is not None else p,
        )
        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=critic_tx,
            opt_state=init_optimizer_state(critic_tx, params),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else jax.tree.map(jnp.copy, params),
        )

    def init_model_state(
        rng: at.KeyArrayLike, critic_partial_params: at.Params | None = None
    ) -> training_utils.TrainState:
        # The model's key is the second of three, so a seed initializes the same weights as in runs whose state also
        # held a separately trained policy.
        _, critic_rng, _ = jax.random.split(rng, 3)
        return init_critic(critic_rng, critic_partial_params)

    train_state_shape = jax.eval_shape(init_model_state, init_rng)
    state_sharding = sharding.fsdp_sharding(
        train_state_shape,
        mesh,
        log=True,
        replicate_path_regex=config.fsdp_replicate_path_regex,
        prefer_leading_axis=config.fsdp_prefer_leading_axis,
    )

    if resume:
        return InitTrainStateResult(
            train_state=train_state_shape,
            sharding=state_sharding,
            critic_loaded_params=0,
            critic_loaded_keys=frozenset(),
        )

    critic_partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())

    critic_loaded_count = nnx_utils.count_parameters(critic_partial_params)
    from optimist.training import logging_utils as _logging

    critic_loaded_keys = frozenset(_logging.flatten_param_keys(critic_partial_params))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Pre-shard loaded partial params so each device receives only its local shard
    # during init. This avoids transient replicated copies that can OOM on large models.
    critic_params_sharding = sharding.fsdp_sharding(
        critic_partial_params,
        mesh,
        log=False,
        replicate_path_regex=config.fsdp_replicate_path_regex,
        prefer_leading_axis=config.fsdp_prefer_leading_axis,
    )
    critic_partial_params = place_process_replicated_arrays(critic_partial_params, critic_params_sharding)

    train_state = jax.jit(
        init_model_state,
        donate_argnums=(1,),
        in_shardings=(replicated_sharding, critic_params_sharding),
        out_shardings=state_sharding,
    )(init_rng, critic_partial_params)

    return InitTrainStateResult(
        train_state=train_state,
        sharding=state_sharding,
        critic_loaded_params=critic_loaded_count,
        critic_loaded_keys=critic_loaded_keys,
    )
