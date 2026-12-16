import dataclasses
import itertools
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import types
from typing import override

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from optimist.models import model as _model
import optimist.shared.nnx_utils as _nnx_utils
from optimist.training import checkpoints as _checkpoints
from optimist.training import config as _config
from optimist.training import config_validation as _config_validation
from optimist.training import init_state as _init_state
from optimist.training import sharding
from optimist.training import utils as training_utils
from optimist.training import weight_loaders as _weight_loaders
from optimist.training.config.configs import maxdiffusion_mot_config_available
import optimist.training.config.configs.ltx as _ltx
from optimist.value_functions import base_value_functions as _value_fn
import optimist.video_prediction.base as _video_prediction
from optimist.video_prediction.joint.config import JointVideoModelConfig
import optimist.video_prediction.joint.pdd as _pdd
import optimist_core.array_typing as at
from optimist_core.ltx_prompt_tokens import LtxTextEncoderConfig
from optimist_data.data_configs.joint import JointLeRobotSubSpec
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
from optimist_data.latent_queue import LatentQueueConfig

from . import train_value_function


def test_synchronized_rate_tqdm_reports_completed_device_rate():
    progress = train_value_function._SynchronizedRateTqdm(total=10, disable=True)

    progress.record_synchronized_window(completed_steps=10, elapsed_seconds=15.0)

    assert progress.format_dict["rate"] == pytest.approx(2 / 3)


@dataclasses.dataclass(frozen=True)
class _StubJointModelConfig(JointVideoModelConfig):
    """A joint model config whose `create` builds a small stand-in model; skips the joint model's own validation."""

    def __post_init__(self) -> None:
        pass


class _StubModel(nnx.Module):
    def post_step_update(self) -> None:
        pass


class NumericStringKeyModel(_StubModel):
    def __init__(self, config: "NumericStringKeyModelConfig", rngs: nnx.Rngs):
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.mods = nnx.data(
            {
                "1": nnx.Linear(2, 2, rngs=rngs),
                "2": nnx.Linear(2, 2, rngs=rngs),
            }
        )

    @override
    def compute_loss(
        self,
        transition: _value_fn.Transition,
        *,
        rng: at.KeyArrayLike,
        train: bool = False,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        del rng, train
        batch_size = transition.observation.state.shape[0]
        return jnp.zeros((batch_size,), dtype=jnp.float32), {}

    def sample_actions(self, rng: at.KeyArrayLike, transition: _value_fn.Transition, **kwargs) -> _model.Actions:
        del rng, kwargs
        batch_size = transition.observation.state.shape[0]
        return _model.Actions(actions=jnp.zeros((batch_size, self.action_horizon, self.action_dim), dtype=jnp.float32))


@dataclasses.dataclass(frozen=True)
class NumericStringKeyModelConfig(_StubJointModelConfig):
    action_dim: int = 1
    action_horizon: int = 1

    @override
    def create(self, rng: at.KeyArrayLike) -> NumericStringKeyModel:
        return NumericStringKeyModel(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={},
                image_masks={},
                state=jax.ShapeDtypeStruct([batch_size, 1], jnp.float32),
            )
        action_spec = _model.Actions(
            actions=jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)
        )
        return observation_spec, action_spec


@dataclasses.dataclass(frozen=True)
class NumericStringSubsetWeightLoader(_weight_loaders.WeightLoader):
    def load(self, params: at.Params) -> at.Params:
        flat_params = traverse_util.flatten_dict(params)
        loaded_params = dict(flat_params)
        loaded_any = False

        for key, value in flat_params.items():
            if len(key) >= 2 and key[0] == "mods" and key[1] == "1":
                loaded_params[key] = np.zeros(value.shape, dtype=value.dtype)
                loaded_any = True

        if not loaded_any:
            raise ValueError("Test loader did not find expected numeric-string keys.")

        return traverse_util.unflatten_dict(loaded_params)


def test_init_train_state_loads_numeric_string_keys_into_float32_master_weights():
    config = _config.TrainConfig(
        name="test_numeric_string_keys",
        model=NumericStringKeyModelConfig(),
        weight_loader=NumericStringSubsetWeightLoader(),
        optimizer_state_dtype="bfloat16",
        batch_size=1,
        num_train_steps=1,
        wandb_enabled=False,
    )
    mesh = sharding.make_mesh(1)

    init_result = _init_state.init_train_state(config, jax.random.PRNGKey(0), mesh, resume=False)
    critic_params = init_result.train_state.params.to_pure_dict()
    assert "mods" in critic_params
    assert "1" in critic_params["mods"]
    assert not np.any(np.asarray(critic_params["mods"]["1"]["kernel"]))
    # A bfloat16 optimizer state must not lower the precision of the trainable master weights.
    trainable_params = init_result.train_state.params.filter(config.trainable_filter)
    trainable_leaves = jax.tree.leaves(trainable_params)
    assert trainable_leaves
    assert all(param.dtype == jnp.float32 for param in trainable_leaves)


def test_config_rejects_batch_not_divisible_by_device_count(monkeypatch):
    config = _config.TrainConfig(
        name="test_indivisible_device_batch",
        model=DummyVideoPredictionConfig(),
        batch_size=3,
        num_train_steps=1,
        wandb_enabled=False,
    )
    monkeypatch.setattr(_config_validation.jax, "device_count", lambda: 2)

    with pytest.raises(ValueError, match="Batch size 3 must be divisible by device count 2"):
        _config_validation.validate_config(config)


class DummyVideoPredictionModel(_StubModel):
    @override
    def compute_loss(
        self,
        transition: _value_fn.Transition,
        *,
        train: bool = False,
        rng: at.KeyArrayLike | None = None,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        del train, rng
        if transition.video_latents is None:
            raise ValueError("Expected transition.video_latents for video prediction.")
        latents = jnp.asarray(transition.video_latents)
        per_sample_loss = jnp.mean(jnp.square(latents), axis=(1, 2, 3, 4))
        return per_sample_loss, {"video/test_metric": jnp.mean(per_sample_loss)}

    @override
    def generate_latents(
        self,
        batch: dict,
        *,
        rng: at.KeyArrayLike,
        max_videos: int,
    ) -> _video_prediction.GenerateLatentsOutput:
        del rng
        latents = jnp.asarray(batch["video_latents"])
        num_videos = min(max_videos, latents.shape[0]) if max_videos > 0 else latents.shape[0]
        return _video_prediction.GenerateLatentsOutput(
            predicted=latents[:num_videos],
            gt=latents[:num_videos],
        )

    @override
    def latents_to_videos_uint8(self, latents: jax.Array, *, obs_video: jax.Array) -> list[np.ndarray]:
        del obs_video
        latents_np = np.asarray(jax.device_get(latents))
        batch_size = latents_np.shape[0]
        num_frames = latents_np.shape[2]
        videos = np.zeros((batch_size, num_frames, 8, 8, 3), dtype=np.uint8)
        for i in range(batch_size):
            intensity = np.clip(np.mean(latents_np[i]) * 255.0, 0.0, 255.0).astype(np.uint8)
            videos[i] = intensity
        return [videos]


@dataclasses.dataclass(frozen=True)
class DummyVideoPredictionConfig(_StubJointModelConfig):
    latent_channels: int = 16
    latent_frames: int = 2
    latent_height: int = 4
    latent_width: int = 4

    @override
    def create(self, rng: at.KeyArrayLike) -> DummyVideoPredictionModel:
        del rng
        return DummyVideoPredictionModel()

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> dict[str, jax.ShapeDtypeStruct]:
        return {
            "video_latents": jax.ShapeDtypeStruct(
                [batch_size, self.latent_channels, self.latent_frames, self.latent_height, self.latent_width],
                jnp.float32,
            ),
            "actions": jax.ShapeDtypeStruct([batch_size, 12, 7], jnp.float32),
        }


@dataclasses.dataclass(frozen=True)
class _DummyDataConfig:
    norm_stats: dict | None = None
    asset_id: str | None = None


class _DummyDataLoader:
    def data_config(self) -> _DummyDataConfig:
        return _DummyDataConfig()


def _make_video_training_batch(batch_size: int, latent_value: float = 1.0) -> dict[str, jax.Array]:
    return {
        "state": jnp.zeros((batch_size, 1), dtype=jnp.float32),
        "next_state": jnp.zeros((batch_size, 1), dtype=jnp.float32),
        "actions": jnp.zeros((batch_size, 12, 7), dtype=jnp.float32),
        "next_actions": jnp.zeros((batch_size, 12, 7), dtype=jnp.float32),
        "reward": jnp.zeros((batch_size,), dtype=jnp.float32),
        "mc_return": jnp.zeros((batch_size,), dtype=jnp.float32),
        "termination": jnp.zeros((batch_size,), dtype=jnp.bool_),
        "truncation": jnp.zeros((batch_size,), dtype=jnp.bool_),
        "text_embeddings": jnp.zeros((batch_size, 2, 4), dtype=jnp.float32),
        "text_embeddings_mask": jnp.ones((batch_size, 2), dtype=jnp.bool_),
        "video_latents": jnp.full((batch_size, 16, 2, 4, 4), latent_value, dtype=jnp.float32),
    }


class DummyLinearVideoPredictionModel(DummyVideoPredictionModel):
    """Parametric video model with a masked per-sample loss; its loss ignores `rng` so steps are comparable."""

    def __init__(self) -> None:
        self.linear = nnx.Linear(_LATENT_FEATURES, 1, rngs=nnx.Rngs(0))
        self.unused_rngs = nnx.Rngs(1)

    @override
    def compute_loss(
        self,
        transition: _value_fn.Transition,
        *,
        train: bool = False,
        rng: at.KeyArrayLike | None = None,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        del train, rng
        assert transition.video_latents is not None
        assert transition.value_loss_mask is not None
        latents = jnp.asarray(transition.video_latents)
        prediction = self.linear(latents.reshape(latents.shape[0], _LATENT_FEATURES))[:, 0]
        mask = transition.value_loss_mask.astype(jnp.float32)
        per_sample_loss = jnp.square(prediction - 1.0) * mask
        return per_sample_loss, {
            "video/plain_mean": jnp.mean(per_sample_loss),
            "video/masked_ratio": jnp.sum(per_sample_loss) / jnp.maximum(jnp.sum(mask), 1.0),
        }


class DummyHistogramVideoPredictionModel(DummyLinearVideoPredictionModel):
    @override
    def compute_loss(
        self,
        transition: _value_fn.Transition,
        *,
        train: bool = False,
        rng: at.KeyArrayLike | None = None,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        per_sample_loss, info = super().compute_loss(transition, train=train, rng=rng)
        info["histogram/x__counts"] = jnp.ones((3,))
        info["histogram/x__edges"] = jnp.linspace(0.0, 1.0, 4)
        return per_sample_loss, info


@dataclasses.dataclass(frozen=True)
class DummyLinearVideoPredictionConfig(DummyVideoPredictionConfig):
    @override
    def create(self, rng: at.KeyArrayLike) -> DummyLinearVideoPredictionModel:
        del rng
        return DummyLinearVideoPredictionModel()


@dataclasses.dataclass(frozen=True)
class DummyHistogramVideoPredictionConfig(DummyVideoPredictionConfig):
    @override
    def create(self, rng: at.KeyArrayLike) -> DummyHistogramVideoPredictionModel:
        del rng
        return DummyHistogramVideoPredictionModel()


class DummyBfloat16LossVideoPredictionModel(DummyLinearVideoPredictionModel):
    """Linear model whose per-sample loss and metrics are bfloat16, as in the joint video configs."""

    @override
    def compute_loss(
        self,
        transition: _value_fn.Transition,
        *,
        train: bool = False,
        rng: at.KeyArrayLike | None = None,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        per_sample_loss, info = super().compute_loss(transition, train=train, rng=rng)
        return per_sample_loss.astype(jnp.bfloat16), jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), info)


@dataclasses.dataclass(frozen=True)
class DummyBfloat16LossVideoPredictionConfig(DummyVideoPredictionConfig):
    @override
    def create(self, rng: at.KeyArrayLike) -> DummyBfloat16LossVideoPredictionModel:
        del rng
        return DummyBfloat16LossVideoPredictionModel()


_LATENT_FEATURES = 16 * 2 * 4 * 4
_UNBALANCED_LOSS_MASK = (True, False, True, True, False, False, True, True)


def _make_accumulation_config(
    model: DummyVideoPredictionConfig, *, batch_size: int, gradient_accumulation_steps: int
) -> _config.TrainConfig:
    return _config.TrainConfig(
        name="test_gradient_accumulation",
        model=model,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_steps=1,
        wandb_enabled=False,
    )


def _make_masked_training_batch(batch_size: int) -> dict[str, jax.Array]:
    batch = _make_video_training_batch(batch_size)
    batch["video_latents"] = jax.random.normal(jax.random.PRNGKey(7), batch["video_latents"].shape)
    batch["value_loss_mask"] = jnp.asarray((_UNBALANCED_LOSS_MASK * batch_size)[:batch_size])
    return batch


def _init_critic_state(config: _config.TrainConfig) -> tuple[training_utils.TrainState, jax.sharding.Mesh]:
    mesh = sharding.make_mesh(1)
    init_result = _init_state.init_train_state(config, jax.random.PRNGKey(0), mesh, resume=False)
    return init_result.train_state, mesh


def _as_numpy(leaf) -> np.ndarray:
    if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        leaf = jax.random.key_data(leaf)
    return np.asarray(leaf)


def _assert_trees_close(actual, expected) -> None:
    jax.tree.map(
        lambda a, e: np.testing.assert_allclose(_as_numpy(a), _as_numpy(e), rtol=1e-6, atol=1e-7), actual, expected
    )


@pytest.mark.parametrize("num_micro_batches", [2, 4])
def test_gradient_accumulation_matches_full_batch_step(num_micro_batches):
    batch_size = 8
    batch = _make_masked_training_batch(batch_size)
    rng = jax.random.PRNGKey(1)
    full_config = _make_accumulation_config(
        DummyLinearVideoPredictionConfig(), batch_size=batch_size, gradient_accumulation_steps=1
    )
    accumulated_config = _make_accumulation_config(
        DummyLinearVideoPredictionConfig(), batch_size=batch_size, gradient_accumulation_steps=num_micro_batches
    )

    # Eager train steps update the input state's shared variables in place, so every step gets a fresh state.
    full_state, full_metrics = train_value_function.value_function_train_step(
        full_config, full_config.lr_schedule.create(), _init_critic_state(full_config)[0], batch, rng
    )
    accumulated_state, accumulated_metrics = train_value_function.value_function_train_step(
        accumulated_config,
        accumulated_config.lr_schedule.create(),
        _init_critic_state(accumulated_config)[0],
        batch,
        rng,
    )

    _assert_trees_close(accumulated_state.params, full_state.params)
    _assert_trees_close(accumulated_state.opt_state, full_state.opt_state)
    assert int(accumulated_state.step) == int(full_state.step)
    for key in ("loss", "grad_norm", "learning_rate", "video/plain_mean"):
        np.testing.assert_allclose(accumulated_metrics[key], full_metrics[key], rtol=1e-4)

    micro_batches = train_value_function._split_batch_into_micro_batches(batch, num_micro_batches, batch_size)
    per_micro_batch_ratios = []
    for micro_batch_index in range(num_micro_batches):
        micro_batch = {key: leaf[micro_batch_index] for key, leaf in micro_batches.items()}
        _, micro_batch_metrics = train_value_function.value_function_train_step(
            full_config, full_config.lr_schedule.create(), _init_critic_state(full_config)[0], micro_batch, rng
        )
        per_micro_batch_ratios.append(float(micro_batch_metrics["video/masked_ratio"]))
    np.testing.assert_allclose(accumulated_metrics["video/masked_ratio"], np.mean(per_micro_batch_ratios), rtol=1e-4)
    assert not np.isclose(float(accumulated_metrics["video/masked_ratio"]), float(full_metrics["video/masked_ratio"]))


def test_accumulated_bfloat16_loss_is_a_float32_mean_of_micro_batch_losses():
    num_micro_batches = 4
    batch_size = 8
    batch = _make_masked_training_batch(batch_size)
    rng = jax.random.PRNGKey(1)
    config = _make_accumulation_config(
        DummyBfloat16LossVideoPredictionConfig(), batch_size=batch_size, gradient_accumulation_steps=num_micro_batches
    )
    state = _init_critic_state(config)[0]

    _, metrics = train_value_function.value_function_train_step(config, config.lr_schedule.create(), state, batch, rng)

    micro_batches = train_value_function._split_batch_into_micro_batches(batch, num_micro_batches, batch_size)
    micro_batch_losses = []
    for micro_batch_index in range(num_micro_batches):
        micro_batch = {key: leaf[micro_batch_index] for key, leaf in micro_batches.items()}
        model = nnx.merge(state.model_def, state.params)
        micro_batch_loss, _, _ = train_value_function._loss_and_grads(model, config.trainable_filter, micro_batch, rng)
        assert micro_batch_loss.dtype == jnp.bfloat16
        micro_batch_losses.append(micro_batch_loss.astype(jnp.float32))
    assert metrics["loss"].dtype == jnp.float32
    assert metrics["video/plain_mean"].dtype == jnp.float32
    np.testing.assert_allclose(metrics["loss"], jnp.mean(jnp.stack(micro_batch_losses)), rtol=1e-6)


def test_single_micro_batch_step_is_the_unaccumulated_step():
    batch_size = 8
    batch = _make_masked_training_batch(batch_size)
    rng = jax.random.PRNGKey(1)
    config = _make_accumulation_config(
        DummyLinearVideoPredictionConfig(), batch_size=batch_size, gradient_accumulation_steps=1
    )
    critic_state, _ = _init_critic_state(config)
    actual_state, actual_metrics = train_value_function.value_function_train_step(
        config, config.lr_schedule.create(), _init_critic_state(config)[0], batch, rng
    )

    model = nnx.merge(critic_state.model_def, critic_state.params)
    transition = _value_fn.Transition.from_batch(batch)

    def loss_fn(model):
        per_sample_loss, model_info = model.compute_loss(transition, train=True, rng=rng)
        return jnp.mean(per_sample_loss), model_info

    (loss, _), grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, config.trainable_filter), has_aux=True)(
        model
    )
    params = critic_state.params.filter(config.trainable_filter)
    updates, expected_opt_state = critic_state.tx.update(grads, critic_state.opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates))
    model.post_step_update()

    np.testing.assert_array_equal(actual_metrics["loss"], loss)
    np.testing.assert_array_equal(actual_metrics["grad_norm"], optax.global_norm(grads))
    jax.tree.map(
        lambda a, e: np.testing.assert_array_equal(_as_numpy(a), _as_numpy(e)), actual_state.params, nnx.state(model)
    )
    jax.tree.map(np.testing.assert_array_equal, actual_state.opt_state, expected_opt_state)


def test_micro_batch_split_keeps_each_devices_rows_together():
    batch = {"rows": jnp.arange(8)[:, None]}

    micro_batches = train_value_function._split_batch_into_micro_batches(batch, num_micro_batches=4, batch_size=8)

    assert micro_batches["rows"].shape == (4, 2, 1)
    for micro_batch_index in range(4):
        np.testing.assert_array_equal(
            micro_batches["rows"][micro_batch_index, :, 0], [micro_batch_index, micro_batch_index + 4]
        )
    with pytest.raises(ValueError, match="leading dimension 3, expected batch size 8"):
        train_value_function._split_batch_into_micro_batches({"rows": jnp.zeros((3, 1))}, 4, 8)


@pytest.mark.parametrize("num_micro_batches", [1, 2])
def test_compiled_accumulated_step_matches_the_eager_step(num_micro_batches):
    config = _make_accumulation_config(
        DummyLinearVideoPredictionConfig(), batch_size=4, gradient_accumulation_steps=num_micro_batches
    )
    mesh = sharding.make_mesh(1)
    init_result = _init_state.init_train_state(config, jax.random.PRNGKey(0), mesh, resume=False)
    # The compiled step donates its input state and the eager step updates its input in place, so each
    # gets its own identically initialized state.
    eager_critic_state, _ = _init_critic_state(config)
    batch = _make_masked_training_batch(4)
    rng = jax.random.PRNGKey(1)
    lr_schedule = config.lr_schedule.create()

    expected_state, expected_metrics = train_value_function.value_function_train_step(
        config, lr_schedule, eager_critic_state, batch, rng
    )
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    compiled_steps = train_value_function._compile_train_steps(
        config, lr_schedule, init_result.sharding, replicated_sharding, replicated_sharding
    )
    with sharding.set_mesh(mesh):
        actual_state, actual_metrics = compiled_steps.critic_step(init_result.train_state, batch, rng)

    _assert_trees_close(actual_state.params, expected_state.params)
    _assert_trees_close(actual_state.opt_state, expected_state.opt_state)
    _assert_trees_close(actual_metrics, expected_metrics)


def test_accumulation_rejects_histogram_metrics():
    batch = _make_masked_training_batch(4)
    rng = jax.random.PRNGKey(1)
    unaccumulated_config = _make_accumulation_config(
        DummyHistogramVideoPredictionConfig(), batch_size=4, gradient_accumulation_steps=1
    )
    accumulated_config = _make_accumulation_config(
        DummyHistogramVideoPredictionConfig(), batch_size=4, gradient_accumulation_steps=2
    )
    _, metrics = train_value_function.value_function_train_step(
        unaccumulated_config,
        unaccumulated_config.lr_schedule.create(),
        _init_critic_state(unaccumulated_config)[0],
        batch,
        rng,
    )
    assert "histogram/x__counts" in metrics
    with pytest.raises(ValueError, match="cannot be averaged across micro-batches"):
        train_value_function.value_function_train_step(
            accumulated_config,
            accumulated_config.lr_schedule.create(),
            _init_critic_state(accumulated_config)[0],
            batch,
            rng,
        )


def test_config_rejects_micro_batch_not_divisible_by_device_count(monkeypatch):
    config = _make_accumulation_config(DummyVideoPredictionConfig(), batch_size=8, gradient_accumulation_steps=4)
    monkeypatch.setattr(_config_validation.jax, "device_count", lambda: 4)

    with pytest.raises(ValueError, match=r"Micro-batch size 2 .* must be divisible by device count 4"):
        _config_validation.validate_config(config)


_PDD_UNDER_DISTILLATION = _pdd.PddConfig(
    teacher_params_path="teacher", negative_text_embeddings_path="negative", grid_shift=2.0
)
_PDD_DISTILLED = _pdd.PddConfig(grid_shift=2.0, distill=False)
_RESTORES_PDD_HEADS = _weight_loaders.JointCheckpointWarmStartWeightLoader(params_path="student")


def _freezing_pdd_heads_and_trunk(
    *, frozen_head_parameters: str | None = "(?:kernel|bias)", unfrozen_trunk_subtree: str | None = None
):
    """A freeze filter that freezes the PDD head parameters matching `frozen_head_parameters` (none for None) and the
    whole trunk but its experts and `unfrozen_trunk_subtree`."""
    heads = "" if frozen_head_parameters is None else f"pdd_heads/{frozen_head_parameters}|"
    unfrozen = "mot_experts" if unfrozen_trunk_subtree is None else f"(?:mot_experts|{unfrozen_trunk_subtree})"
    return nnx.All(nnx.Param, _nnx_utils.PathRegex(rf".*(?:{heads}backbone/(?!{unfrozen}(?:/|$))).*"))


def _distilled_pdd_heads_config(**overrides) -> _config.TrainConfig:
    """A model carrying distilled PDD heads on a run that restores them, freezes them and the trunk, and trains no
    video loss, with `overrides` applied."""
    config = _make_accumulation_config(
        DummyPddHeadsVideoPredictionConfig(), batch_size=4, gradient_accumulation_steps=1
    )
    return dataclasses.replace(
        config,
        **{
            "weight_loader": _RESTORES_PDD_HEADS,
            "freeze_filter": _freezing_pdd_heads_and_trunk(),
            "validation_mode": "disabled",
            **overrides,
        },
    )


@dataclasses.dataclass(frozen=True)
class DummyPddStudentVideoPredictionConfig(DummyVideoPredictionConfig):
    pdd: _pdd.PddConfig = _PDD_UNDER_DISTILLATION


@dataclasses.dataclass(frozen=True)
class DummyPddHeadsVideoPredictionConfig(DummyVideoPredictionConfig):
    pdd: _pdd.PddConfig = _PDD_DISTILLED


def test_config_rejects_accumulation_with_a_pdd_student():
    config = _make_accumulation_config(
        DummyPddStudentVideoPredictionConfig(), batch_size=4, gradient_accumulation_steps=2
    )

    with pytest.raises(ValueError, match="not supported for a PDD student"):
        _config_validation.validate_config(config)


def test_config_rejects_the_ordinary_loss_evaluation_of_a_pdd_student():
    config = dataclasses.replace(
        _make_accumulation_config(DummyPddStudentVideoPredictionConfig(), batch_size=4, gradient_accumulation_steps=1),
        num_train_loss_eval_batches=1,
    )

    with pytest.raises(ValueError, match="num_train_loss_eval_batches > 0 evaluates the ordinary training loss"):
        _config_validation.validate_config(config)
    without_pdd = dataclasses.replace(config, model=DummyVideoPredictionConfig(), validation_mode="disabled")
    _config_validation.validate_config(without_pdd)


def test_pdd_student_rejects_generation_and_heldout_loss_before_training():
    student = _make_accumulation_config(
        DummyPddStudentVideoPredictionConfig(), batch_size=4, gradient_accumulation_steps=1
    )
    with pytest.raises(ValueError, match=r"val_video_gen_interval.*PDD student"):
        _config_validation.validate_config(dataclasses.replace(student, val_video_gen_interval=2))
    # Carrying previously distilled heads does not turn an expert trainer into a student.
    _config_validation.validate_config(_distilled_pdd_heads_config(val_video_gen_interval=2))

    with_heldout = dataclasses.replace(
        student,
        latent_queue=LatentQueueConfig(root="train", num_consumer_hosts=1),
        heldout_loss_queue=LatentQueueConfig(root="heldout", num_consumer_hosts=1),
        heldout_loss_interval=2,
    )
    with pytest.raises(ValueError, match=r"heldout_loss_queue.*PDD student"):
        _config_validation.validate_config(with_heldout)
    _config_validation.validate_config(dataclasses.replace(with_heldout, model=DummyVideoPredictionConfig()))


def test_config_allows_accumulation_and_the_ordinary_loss_evaluation_of_a_model_carrying_distilled_pdd_heads():
    config = _distilled_pdd_heads_config(gradient_accumulation_steps=2, num_train_loss_eval_batches=1)

    _config_validation.validate_config(config)


@pytest.mark.parametrize(
    ("frozen_head_parameters", "unfrozen_head_parameter"), [(None, "kernel"), ("bias", "kernel"), ("kernel", "bias")]
)
def test_config_requires_the_freeze_filter_to_freeze_distilled_pdd_heads(
    frozen_head_parameters, unfrozen_head_parameter
):
    freeze_filter = _freezing_pdd_heads_and_trunk(frozen_head_parameters=frozen_head_parameters)

    with pytest.raises(ValueError, match=f"must freeze pdd_heads/{unfrozen_head_parameter}"):
        _config_validation.validate_config(_distilled_pdd_heads_config(freeze_filter=freeze_filter))
    _config_validation.validate_config(_distilled_pdd_heads_config())


@pytest.mark.parametrize(
    "unfrozen_trunk_subtree",
    ["blocks", "proj_in", "time_embed", "text_connector", "proprio_encoder", "scale_shift_table"],
)
def test_config_requires_the_freeze_filter_to_freeze_the_trunk_of_distilled_pdd_heads(unfrozen_trunk_subtree):
    heads_only = nnx.All(nnx.Param, _nnx_utils.PathRegex(".*pdd_heads.*"))
    one_subtree_trained = _freezing_pdd_heads_and_trunk(unfrozen_trunk_subtree=unfrozen_trunk_subtree)

    unfrozen_subtree_message = f"such as backbone/{unfrozen_trunk_subtree}"

    with pytest.raises(ValueError, match="must freeze the trunk"):
        _config_validation.validate_config(_distilled_pdd_heads_config(freeze_filter=heads_only))
    with pytest.raises(ValueError, match=unfrozen_subtree_message):
        _config_validation.validate_config(_distilled_pdd_heads_config(freeze_filter=one_subtree_trained))


@pytest.mark.parametrize(
    "weight_loader",
    [
        _weight_loaders.NoOpWeightLoader(),
        _weight_loaders.PretrainedVideoBackboneWeightLoader(params_path="student"),
    ],
    ids=["no_op", "pretrained_video_backbone"],
)
def test_config_requires_distilled_pdd_heads_to_come_from_the_loader_that_restores_them(weight_loader):
    with pytest.raises(ValueError, match="requires a loader that restores them"):
        _config_validation.validate_config(_distilled_pdd_heads_config(weight_loader=weight_loader))


def test_config_accepts_distilled_pdd_heads_restored_with_the_trunk_beside_experts_of_another_run():
    weight_loader = _weight_loaders.VideoModelAndExpertsWarmStartWeightLoader(
        video_params_path="student", experts_params_path="experts"
    )

    _config_validation.validate_config(_distilled_pdd_heads_config(weight_loader=weight_loader))


@pytest.mark.parametrize(
    ("model", "loads_a_teacher"),
    [
        (DummyPddStudentVideoPredictionConfig(), True),
        (DummyPddHeadsVideoPredictionConfig(), False),
        (DummyVideoPredictionConfig(), False),
    ],
    ids=["pdd_student", "distilled_pdd_heads", "no_pdd"],
)
def test_only_a_pdd_student_under_distillation_loads_a_teacher(monkeypatch, model, loads_a_teacher):
    teacher = (object(), object())
    monkeypatch.setattr(train_value_function, "_load_pdd_teacher", lambda config, mesh: teacher)
    config = _make_accumulation_config(model, batch_size=4, gradient_accumulation_steps=1)

    loaded = train_value_function._load_pdd_teacher_if_distilling(config, mesh=None)

    assert loaded is (teacher if loads_a_teacher else None)


def test_value_train_step_can_skip_grad_norm_metric():
    config = _config.TrainConfig(
        name="test_skip_grad_norm_metric",
        model=DummyVideoPredictionConfig(),
        batch_size=2,
        num_train_steps=1,
        compute_grad_norm_metrics=False,
        wandb_enabled=False,
    )
    mesh = sharding.make_mesh(1)
    init_result = _init_state.init_train_state(config, jax.random.PRNGKey(0), mesh, resume=False)

    _, info = train_value_function.value_function_train_step(
        config,
        config.lr_schedule.create(),
        init_result.train_state,
        _make_video_training_batch(batch_size=2),
        jax.random.PRNGKey(1),
    )

    assert "grad_norm" not in info


def test_compiled_train_step_preserves_update_with_gradient_sharding_constraint():
    config = _config.TrainConfig(
        name="test_compiled_gradient_sharding_constraint",
        model=DummyVideoPredictionConfig(),
        batch_size=2,
        num_train_steps=1,
        wandb_enabled=False,
    )
    mesh = sharding.make_mesh(1)
    init_result = _init_state.init_train_state(config, jax.random.PRNGKey(0), mesh, resume=False)
    critic_state = init_result.train_state
    batch = _make_video_training_batch(batch_size=2, latent_value=1.0)
    rng = jax.random.PRNGKey(1)
    lr_schedule = config.lr_schedule.create()

    expected_state, expected_metrics = train_value_function.value_function_train_step(
        config,
        lr_schedule,
        critic_state,
        batch,
        rng,
    )
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    compiled_steps = train_value_function._compile_train_steps(
        config,
        lr_schedule,
        init_result.sharding,
        replicated_sharding,
        replicated_sharding,
    )
    with sharding.set_mesh(mesh):
        actual_state, actual_metrics = compiled_steps.critic_step(critic_state, batch, rng)
    jax.block_until_ready((actual_state, actual_metrics))

    jax.tree.map(
        lambda actual, expected: np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6),
        actual_state,
        expected_state,
    )
    jax.tree.map(
        lambda actual, expected: np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6),
        actual_metrics,
        expected_metrics,
    )


def test_resuming_a_completed_run_never_waits_for_another_batch(tmp_path, monkeypatch):
    config = _config.TrainConfig(
        name="completed",
        model=DummyVideoPredictionConfig(),
        batch_size=2,
        num_train_steps=1,
        checkpoint_dir_override=str(tmp_path),
        resume=True,
        wandb_enabled=False,
    )
    mesh = sharding.make_mesh(1)
    state = _init_state.init_train_state(config, jax.random.key(0), mesh, resume=False).train_state
    manager, _ = _checkpoints.initialize_checkpoint_dir(tmp_path, keep_period=None, overwrite=True, resume=False)
    try:
        assert _checkpoints.save_state(
            manager,
            dataclasses.replace(state, step=jnp.asarray(1)),
            _DummyDataLoader(),
            step=0,
            next_rng=jax.random.key(1),
        )
        manager.wait_until_finished()
        assert train_value_function._select_validation_steps(manager, ()) == [0]
    finally:
        manager.close()

    def unexpected_loader(*args, **kwargs):
        pytest.fail("A completed trainer should not open the input queue.")

    monkeypatch.setattr(sharding, "initialize_mesh", lambda **kwargs: mesh)
    monkeypatch.setattr(train_value_function._logging, "init_logging", lambda: None)
    monkeypatch.setattr(training_utils, "require_writable_compilation_cache", lambda: None)
    monkeypatch.setattr(train_value_function._data_loader, "create_data_loader_for_training", unexpected_loader)
    train_value_function.main(config)


def test_video_prediction_smoke_train_and_checkpoint_roundtrip(tmp_path):
    config = _config.TrainConfig(
        name="test_video_prediction_smoke",
        model=DummyVideoPredictionConfig(),
        batch_size=2,
        num_train_steps=5,
        wandb_enabled=False,
    )
    mesh = sharding.make_mesh(1)
    init_result = _init_state.init_train_state(config, jax.random.PRNGKey(0), mesh, resume=False)
    critic_state = init_result.train_state
    lr_schedule = config.lr_schedule.create()

    for step in range(3):
        batch = _make_video_training_batch(batch_size=2, latent_value=1.0 + step)
        critic_state, info = train_value_function.value_function_train_step(
            config,
            lr_schedule,
            critic_state,
            batch,
            jax.random.PRNGKey(step + 1),
        )
        assert np.isfinite(float(info["loss"]))
        assert "video/test_metric" in info
        assert "param_norm" not in info
    assert int(critic_state.step) == 3

    checkpoint_dir = tmp_path / "video_smoke_ckpt"
    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        checkpoint_dir,
        keep_period=None,
        overwrite=True,
        resume=False,
    )
    assert not resuming

    dummy_loader = _DummyDataLoader()
    _checkpoints.save_state(
        checkpoint_manager,
        critic_state,
        dummy_loader,
        int(critic_state.step),
    )
    checkpoint_manager.wait_until_finished()

    restore_template = _init_state.init_train_state(config, jax.random.PRNGKey(123), mesh, resume=False).train_state
    restored_state = _checkpoints.restore_state(
        checkpoint_manager,
        restore_template,
        dummy_loader,
        step=int(critic_state.step),
        model_config=config.model,
    )
    restored_critic = restored_state
    assert int(restored_critic.step) == int(critic_state.step)

    before = traverse_util.flatten_dict(critic_state.params.to_pure_dict(), sep="/")
    after = traverse_util.flatten_dict(restored_critic.params.to_pure_dict(), sep="/")
    assert before.keys() == after.keys()
    for key in before:
        np.testing.assert_allclose(np.asarray(before[key]), np.asarray(after[key]), atol=1e-6, rtol=1e-6)


def test_run_holdout_action_gen_averages_over_batches():
    # The held-out diagnostic averages the per-micro-batch action-gen metrics into one estimate.
    # A stub step returns a per-batch constant dict; the helper must return their elementwise mean
    # over the cached batch set and fold in an independent key per batch.
    batches = [{"scale": float(i)} for i in range(4)]
    seen_keys: list[int] = []

    def stub_step(state, batch, rng):
        del state
        # Each batch must receive a distinct sampling key (fold_in(rng, i)); a draw off the
        # key is a key-type-agnostic fingerprint of it.
        seen_keys.append(int(jax.random.randint(rng, (), 0, 1_000_000_000)))
        scale = batch["scale"]
        return {"action_l1": jnp.float32(scale), "action_mse": jnp.float32(scale * scale)}

    result = train_value_function._run_holdout_action_gen(stub_step, None, batches, seed=0)

    assert set(result.keys()) == {"action_l1", "action_mse"}
    np.testing.assert_allclose(float(result["action_l1"]), np.mean([0.0, 1.0, 2.0, 3.0]))
    np.testing.assert_allclose(float(result["action_mse"]), np.mean([0.0, 1.0, 4.0, 9.0]))
    # Distinct folded keys per batch (not all identical).
    assert len(set(seen_keys)) == len(batches)


class _FakeCheckpointManager:
    def __init__(self, saved_steps: list[int]):
        self._saved_steps = saved_steps
        self.closed = False

    def all_steps(self) -> list[int]:
        return list(self._saved_steps)

    def close(self) -> None:
        self.closed = True


def test_validation_steps_distinguish_the_first_update_from_a_legacy_initialization_marker(monkeypatch):
    manager = _FakeCheckpointManager([5000, 0, 1000, 3000])
    metadata = {}

    def training_metadata(reader, step):
        assert reader is manager
        assert step == 0
        return metadata

    monkeypatch.setattr(_checkpoints, "_training_metadata", training_metadata)
    assert train_value_function._select_validation_steps(manager, ()) == [1000, 3000, 5000]
    with pytest.raises(ValueError, match=r"\[0\]"):
        train_value_function._select_validation_steps(manager, (0,))
    metadata["training_rng"] = {"impl": "threefry2x32", "words": [123, 456]}
    assert train_value_function._select_validation_steps(manager, ()) == [0, 1000, 3000, 5000]
    assert train_value_function._select_validation_steps(manager, (0,)) == [0]


def test_validation_steps_select_the_requested_subset_in_ascending_order():
    manager = _FakeCheckpointManager([1000, 3000, 5000])
    assert train_value_function._select_validation_steps(manager, (5000, 1000)) == [1000, 5000]


def test_validation_steps_reject_unsaved_requested_steps_listing_the_saved_ones():
    manager = _FakeCheckpointManager([1000, 3000, 5000])
    with pytest.raises(ValueError, match=r"\[2000, 4999\].*saved steps: \[1000, 3000, 5000\]"):
        train_value_function._select_validation_steps(manager, (4999, 1000, 2000))


def test_validation_steps_require_a_saved_checkpoint():
    with pytest.raises(ValueError, match="No valid checkpoints"):
        train_value_function._select_validation_steps(_FakeCheckpointManager([]), ())


@pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package")
@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"val_action_gen_interval": 2}, "val_action_gen_interval.*latent_queue"),
        ({"val_action_gen_interval": 2, "val_action_gen_holdout": True}, "val_action_gen_interval.*latent_queue"),
        ({"val_video_gen_interval": 2}, "val_video_gen_interval.*latent_queue"),
        ({"validate_only": True, "num_train_loss_eval_batches": 1}, "num_train_loss_eval_batches.*latent_queue"),
        ({"validate_only": True}, "validate-only.*enabled plots"),
        ({"validate_only": True, "validation_mode": "video_only"}, "validate-only.*num_val_trajectories"),
        ({"validate_only": True, "num_val_trajectories": 1}, "validate-only.*enabled plots"),
        ({"validate_only": True, "num_val_train_trajectories": 1}, "num_val_train_trajectories.*joint datasets"),
    ],
)
def test_queue_trainer_refuses_incompatible_diagnostics_before_opening_checkpoints(monkeypatch, options, error):
    expert = _config._CONFIGS_DICT[_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME]
    config = dataclasses.replace(expert, data=_config.with_discover_split(expert.data, "train"), **options)
    monkeypatch.setattr(training_utils, "require_writable_compilation_cache", lambda: None)
    monkeypatch.setattr(sharding, "initialize_mesh", lambda **kwargs: None)
    monkeypatch.setattr(train_value_function._logging, "init_logging", lambda: None)

    def unexpected_checkpoint_access(*args, **kwargs):
        pytest.fail("The diagnostic should have failed before opening a checkpoint.")

    monkeypatch.setattr(_checkpoints, "initialize_checkpoint_dir", unexpected_checkpoint_access)
    monkeypatch.setattr(_checkpoints, "open_checkpoint_manager", unexpected_checkpoint_access)
    with pytest.raises(ValueError, match=error):
        train_value_function.main(config)


@pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package")
def test_queue_video_validation_requires_explicit_decoder_and_precomputed_prompts(tmp_path):
    video = _config._CONFIGS_DICT[_ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME]
    _config_validation.validate_config(video)
    plots = dataclasses.replace(video, validate_only=True, validation_mode="video_only", num_val_trajectories=1)
    with pytest.raises(ValueError, match="include_vae"):
        _config_validation.validate_config(plots)
    plots = _config.override(plots, name=plots.name, **{"model.include_vae": True})
    with pytest.raises(ValueError, match="vae_include_decoder"):
        _config_validation.validate_config(plots)
    plots = _config.override(plots, name=plots.name, **{"model.backbone.vae_include_decoder": True})
    with pytest.raises(ValueError, match="text_embeddings_dir"):
        _config_validation.validate_config(plots)

    with pytest.raises(ValueError, match="pinned dataset manifest"):
        train_value_function._data_config_utils.with_validation_embeddings(plots.data, str(tmp_path))


@pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package")
def test_val_loader_replace_does_not_retrigger_holdout_guard():
    # `main()` builds the throwaway held-out val loader by re-`replace`-ing the (frozen) TrainConfig
    # onto the "val" split. Because `dataclasses.replace` re-runs `__post_init__`, the derived
    # config must clear `val_action_gen_holdout` or the config's own train-split guard would raise
    # against the just-swapped val split, killing every holdout run at startup. Mirror that exact
    # replace for a raw-data loader and assert it constructs cleanly.
    action_expert = _config._CONFIGS_DICT[_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME]
    holdout_config = _config.override(
        action_expert,
        name=f"{action_expert.name}_holdout",
        data=_config.with_discover_split(action_expert.data, "train"),
        latent_queue=None,
        val_action_gen_interval=1_000,
        val_action_gen_holdout=True,
    )
    val_loader_config = dataclasses.replace(
        holdout_config,
        data=_config.with_discover_split(holdout_config.data, "val"),
        num_workers=0,
        val_action_gen_holdout=False,
    )
    leaf_factories = [sub_dataset.factory for sub_dataset in val_loader_config.data.sub_datasets]
    assert all(leaf.discover_split == "val" for leaf in leaf_factories)
    assert val_loader_config.val_action_gen_holdout is False
    # The diagnostic cadence is untouched, so the action-predicting-critic guard still applies.
    assert val_loader_config.val_action_gen_interval == holdout_config.val_action_gen_interval


def test_holdout_action_sampling_reuses_noise_across_checkpoints():
    def stochastic_step(state, batch, rng):
        del state, batch
        return {"action_l1": jax.random.uniform(rng, (4,))}

    batches = [{}, {}]
    first = train_value_function._run_holdout_action_gen(stochastic_step, None, batches, seed=17)
    repeated = train_value_function._run_holdout_action_gen(stochastic_step, None, batches, seed=17)
    different_seed = train_value_function._run_holdout_action_gen(stochastic_step, None, batches, seed=18)

    np.testing.assert_array_equal(first["action_l1"], repeated["action_l1"])
    assert not np.array_equal(first["action_l1"], different_seed["action_l1"])


@dataclasses.dataclass(frozen=True)
class _MixedDurationVideoPredictionConfig(DummyVideoPredictionConfig):
    action_horizon: int = 12
    video_action_conditioning_durations_seconds: tuple[float, ...] = (0.0, 1.0, 3.0)


@dataclasses.dataclass(frozen=True)
class _SplitFakeDataConfig(_config.FakeDataConfig):
    discover_split: str = "val"


def test_split_plots_and_reference_actions_require_validation_only():
    config = _config.TrainConfig(
        name="reference_plots",
        model=DummyVideoPredictionConfig(),
        data=_SplitFakeDataConfig(),
        validation_mode="video_only",
        batch_size=jax.device_count(),
        video_validation_action_reference_config_name="reference",
    )
    with pytest.raises(ValueError, match="video_validation_action_reference_config_name requires --validate-only"):
        _config_validation.validate_config(config)
    with pytest.raises(ValueError, match="num_val_train_trajectories requires --validate-only"):
        _config_validation.validate_config(dataclasses.replace(config, num_val_train_trajectories=1))
    validate_only = dataclasses.replace(config, validate_only=True, num_val_train_trajectories=1)
    _config_validation.validate_config(validate_only)
    with pytest.raises(ValueError, match="positive num_val_trajectories"):
        _config_validation.validate_config(dataclasses.replace(validate_only, num_val_trajectories=0))


@pytest.mark.parametrize(
    "options",
    [
        {"validation_mode": "disabled"},
        {"validation_mode": "value_only"},
        {"num_val_trajectories": 0},
        {"video_validation_action_reference_num_trajectories": 0},
    ],
)
def test_reference_actions_require_both_a_video_plot_and_reference_samples(options):
    config = _config.TrainConfig(
        name="reference_without_video",
        model=DummyVideoPredictionConfig(),
        data=_SplitFakeDataConfig(),
        validate_only=True,
        batch_size=jax.device_count(),
        video_validation_action_reference_config_name="reference",
        **options,
    )
    with pytest.raises(ValueError, match="Reference actions require"):
        _config_validation.validate_config(config)


class _StepMarkedModel(nnx.Module):
    """A model whose one parameter holds the checkpoint step it was restored from."""

    def __init__(self, step: int):
        self.step_marker = nnx.Param(jnp.asarray(float(step)))


def test_validation_closes_both_readers_when_compilation_fails(monkeypatch, tmp_path):
    config = _config.TrainConfig(
        name="validate_reader_cleanup",
        model=DummyVideoPredictionConfig(),
        data=_config.FakeDataConfig(),
        checkpoint_base_dir=str(tmp_path),
        validate_only=True,
        num_train_loss_eval_batches=1,
        train_loss_eval_batch_size=jax.device_count(),
        wandb_enabled=False,
    )
    manager = _FakeCheckpointManager([500])
    closed = []
    loader = types.SimpleNamespace(close=lambda: closed.append("training loss"))
    spec = types.SimpleNamespace(critic_model_def=None, critic_params_sharding=None)

    def fail_compilation(*args, **kwargs):
        raise RuntimeError("validation compilation failed")

    monkeypatch.setattr(train_value_function._sharding, "initialize_mesh", lambda **kwargs: sharding.make_mesh(1))
    monkeypatch.setattr(train_value_function._logging, "init_logging", lambda: None)
    monkeypatch.setattr(train_value_function._config_validation, "validate_config", lambda config: None)
    monkeypatch.setattr(train_value_function.wandb, "init", lambda **kwargs: None)
    monkeypatch.setattr(_checkpoints, "open_checkpoint_manager", lambda directory: manager)
    monkeypatch.setattr(_init_state, "init_train_state", lambda *args, **kwargs: None)
    monkeypatch.setattr(_checkpoints, "build_validation_restore_spec", lambda *args: spec)
    monkeypatch.setattr(train_value_function._data_loader, "create_data_loader", lambda *args, **kwargs: loader)
    monkeypatch.setattr(train_value_function._validation, "compile_training_loss_evaluation_step", fail_compilation)

    with pytest.raises(RuntimeError, match="validation compilation failed"):
        train_value_function.run_validation_only(config)
    assert manager.closed
    assert closed == ["training loss"]


@pytest.mark.parametrize("mode", ["video_only", "value_and_video"])
def test_validate_only_restores_each_step_once_and_preserves_split_and_sweep_order(monkeypatch, tmp_path, mode):
    saved_steps = [500, 1000]
    sweep = (0.0, 1.0, 3.0)
    config = _config.TrainConfig(
        name="test_validate_only_sweep",
        model=_MixedDurationVideoPredictionConfig(),
        data=_SplitFakeDataConfig(),
        batch_size=1,
        validate_only=True,
        validation_mode=mode,
        num_val_train_trajectories=1,
        video_validation_action_conditioning_seconds_sweep=sweep,
        checkpoint_base_dir=str(tmp_path),
        wandb_enabled=False,
    )
    checkpoint_manager = _FakeCheckpointManager(saved_steps)
    restored_steps: list[int] = []
    generation_calls: list[dict] = []
    pass_order = []
    pass_keys = []
    include_values = mode == "value_and_video"
    validation_datasets = itertools.cycle(
        [
            types.SimpleNamespace(
                value="held-out-values" if include_values else None, video_samples="held-out-samples"
            ),
            types.SimpleNamespace(value="train-values" if include_values else None, video_samples="train-samples"),
        ]
    )

    def restore_validation_state(manager, step, restore_spec):
        del manager, restore_spec
        restored_steps.append(step)
        return nnx.state(_StepMarkedModel(step))

    def generate_values(*, model, rng, val_dataset, key_prefix, **kwargs):
        pass_order.append((int(model.step_marker.value), key_prefix, val_dataset))
        pass_keys.append(rng)
        return 1, jax.random.fold_in(rng, 1)

    def generate_logs(*, model, rng, **kwargs):
        if kwargs["action_conditioning_duration_seconds"] == sweep[0]:
            pass_order.append((int(model.step_marker.value), kwargs["key_prefix"], kwargs["val_trajectories"]))
            pass_keys.append(rng)
        generation_calls.append({"restored_step": float(model.step_marker.value), "rng": rng, **kwargs})
        return 1, jax.random.fold_in(rng, 1)

    monkeypatch.setattr(train_value_function._sharding, "initialize_mesh", lambda **kwargs: sharding.make_mesh(1))
    monkeypatch.setattr(train_value_function._logging, "init_logging", lambda: None)
    monkeypatch.setattr(train_value_function._config_validation, "validate_config", lambda config: None)
    monkeypatch.setattr(train_value_function.wandb, "init", lambda **kwargs: None)
    monkeypatch.setattr(
        train_value_function._checkpoints, "open_checkpoint_manager", lambda checkpoint_dir: checkpoint_manager
    )
    monkeypatch.setattr(
        train_value_function._init_state, "init_train_state", lambda *args, **kwargs: types.SimpleNamespace()
    )
    monkeypatch.setattr(
        train_value_function._checkpoints,
        "build_validation_restore_spec",
        lambda config, init_result: types.SimpleNamespace(critic_model_def=nnx.graphdef(_StepMarkedModel(0))),
    )
    monkeypatch.setattr(train_value_function._checkpoints, "restore_validation_state", restore_validation_state)
    monkeypatch.setattr(
        train_value_function._lerobot_loader,
        "build_validation_datasets",
        lambda *args, **kwargs: next(validation_datasets),
    )
    monkeypatch.setattr(train_value_function._validation, "video_validation_playback_fps", lambda model_config: 5.0)
    monkeypatch.setattr(train_value_function._validation, "generate_validation_plots", generate_values)
    monkeypatch.setattr(train_value_function._validation, "generate_joint_video_validation_logs", generate_logs)

    train_value_function.run_validation_only(config)

    assert restored_steps == [500, 1000]
    assert checkpoint_manager.closed
    expected_durations = [*sweep, *sweep]
    expected_prefixes = [
        *(f"val_joint_actcond_{seconds:g}s" for seconds in sweep),
        *(f"train_seen_joint_actcond_{seconds:g}s" for seconds in sweep),
    ]
    calls_per_step = len(expected_prefixes)
    assert len(generation_calls) == 2 * calls_per_step
    for step_index, step in enumerate(restored_steps):
        step_calls = generation_calls[step_index * calls_per_step : (step_index + 1) * calls_per_step]
        assert [call["step"] for call in step_calls] == [step] * calls_per_step
        assert [call["restored_step"] for call in step_calls] == [float(step)] * calls_per_step
        assert [call["key_prefix"] for call in step_calls] == expected_prefixes
        assert [call["action_conditioning_duration_seconds"] for call in step_calls] == expected_durations
        assert [call["val_trajectories"] for call in step_calls] == (
            ["held-out-samples"] * len(sweep) + ["train-samples"] * len(sweep)
        )
    logged_keys = [(call["step"], call["key_prefix"]) for call in generation_calls]
    assert len(set(logged_keys)) == len(logged_keys)
    # Every duration of a pass starts from the same sampler noise, and each pass advances the key once.
    passes = [generation_calls[start : start + len(sweep)] for start in range(0, len(generation_calls), len(sweep))]
    for pass_calls in passes:
        assert len({jax.random.key_data(call["rng"]).tobytes() for call in pass_calls}) == 1
    expected_order = []
    for step in restored_steps:
        if include_values:
            expected_order.extend([(step, "val", "held-out-values"), (step, "train_seen", "train-values")])
        expected_order.extend(
            [
                (step, "val_joint_actcond_0s", "held-out-samples"),
                (step, "train_seen_joint_actcond_0s", "train-samples"),
            ]
        )
    assert pass_order == expected_order
    passes_per_step = 4 if include_values else 2
    for step_keys in itertools.batched(pass_keys, passes_per_step):
        for earlier_key, later_key in itertools.pairwise(step_keys):
            np.testing.assert_array_equal(
                jax.random.key_data(jax.random.fold_in(earlier_key, 1)), jax.random.key_data(later_key)
            )

    # A standalone request for the last step should reproduce every draw, even after skipping earlier plots.
    full_sweep = [jax.random.key_data(key).tobytes() for key in pass_keys]
    assert len(set(full_sweep[::passes_per_step])) == len(restored_steps)
    pass_keys.clear()
    checkpoint_manager = _FakeCheckpointManager(saved_steps)
    train_value_function.run_validation_only(dataclasses.replace(config, validate_only_steps=(1000,)))
    assert [jax.random.key_data(key).tobytes() for key in pass_keys] == full_sweep[-passes_per_step:]


@pytest.mark.parametrize(
    ("has_online_encoder", "has_latent_queue", "expects_encoding"),
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_prompt_tokens_are_encoded_only_when_the_loader_packs_them(
    monkeypatch, has_online_encoder, has_latent_queue, expects_encoding
):
    encoder_config = LtxTextEncoderConfig(encoder_path="encoder", projection_path="projection")
    built_with = []

    class RecordingTextEncoder:
        def __init__(self, config, mesh):
            built_with.append((config, mesh))

        def attach_packed_text_embeddings(self, batch):
            return {**batch, "text_embeddings": "encoded"}

    monkeypatch.setattr(train_value_function._ltx_text_encoder, "OnlineLtxTextEncoder", RecordingTextEncoder)
    config = types.SimpleNamespace(
        data=_config.JointLeRobotDataConfig(
            sub_datasets=(JointLeRobotSubSpec(factory=RoboCoinLeRobotDataConfig(discover_root="/tmp/stub")),),
            online_text_encoder=encoder_config if has_online_encoder else None,
        ),
        latent_queue=object() if has_latent_queue else None,
    )

    encoded = train_value_function._build_prompt_encoder(config, "mesh")({"text_token_ids": "tokens"})

    if expects_encoding:
        assert encoded == {"text_token_ids": "tokens", "text_embeddings": "encoded"}
        assert built_with == [(encoder_config, "mesh")]
    else:
        assert encoded == {"text_token_ids": "tokens"}
        assert built_with == []


def test_heldout_loss_averages_each_split_under_fixed_noise():
    seen_keys = []

    def fake_heldout_loss_step(state, batch, rng):
        seen_keys.append(np.asarray(jax.random.key_data(rng)).tolist())
        return {"loss_online": jnp.asarray(batch["value"]), "loss_ema": jnp.asarray(2 * batch["value"])}

    batches = {"val": [{"value": 1.0}, {"value": 3.0}], "train": [{"value": 5.0}]}
    metrics = train_value_function._run_heldout_loss(fake_heldout_loss_step, None, batches, seed=7)
    repeated = train_value_function._run_heldout_loss(fake_heldout_loss_step, None, batches, seed=7)

    assert (
        metrics
        == repeated
        == {
            "heldout/val/loss_online": 2.0,
            "heldout/val/loss_ema": 4.0,
            "heldout/train/loss_online": 5.0,
            "heldout/train/loss_ema": 10.0,
        }
    )
    # Batch i of every split gets the same key at every call.
    assert seen_keys[:3] == seen_keys[3:]
    assert seen_keys[0] == seen_keys[2]
    assert seen_keys[0] != seen_keys[1]
