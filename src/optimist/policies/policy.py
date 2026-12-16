from collections.abc import Sequence
import contextlib
import dataclasses
import functools
import itertools
import logging
import pathlib
import time
from typing import Any, override

import flax
from flax import nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from optimist.models import model as _model
from optimist.training import sharding as _sharding
from optimist.value_functions import base_value_functions as _base_vf
from optimist_client import base_policy as _base_policy
from optimist_core import array_typing as at
from optimist_core import transforms as _transforms

BasePolicy = _base_policy.BasePolicy


@dataclasses.dataclass(frozen=True)
class SampledActions:
    """Native action chunks from one batched sampling call.

    The leading dim is the batch of the `sample_actions` call that produced them. Joint video+action policies
    conditioned on a generated future also return the exact latents each chunk was sampled against; every other policy
    leaves `future_video_latents` as None.
    """

    actions: at.Float[np.ndarray, "*b ah native_ad"]
    future_video_latents: at.Float[np.ndarray, "*b c t h w"] | None = None


def _place_model_array(value: jax.Array, sharding: jax.sharding.NamedSharding) -> jax.Array:
    # A batched typed key can carry P(None) when the target is P(). JAX rejects this
    # otherwise redundant cross-host placement on typed keys. Move the underlying words.
    if isinstance(value, jax.Array) and jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        words = jax.device_put(jax.random.key_data(value), sharding)
        return jax.random.wrap_key_data(words, impl=jax.random.key_impl(value))
    return jax.device_put(value, sharding)


class Policy(BasePolicy):
    def __init__(
        self,
        model: nnx.Module,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        action_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        mesh: jax.sharding.Mesh | None = None,
        batch_size: int | None = None,
    ):
        """Initialize the Policy.

        Args:
            model: Model implementing the common `sample_actions` contract.
            rng: Random number generator key.
            transforms: Input data transformations to apply before inference.
            action_transforms: Transform model-space actions into native action space.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            mesh: Optional execution mesh required by models with logical sharding constraints.
            batch_size: Optional compiled batch size. Smaller requests are padded and sliced back
                to their original size, avoiding recompilation for final partial batches.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._action_transform = _transforms.compose(action_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._mesh = mesh
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self._batch_size = batch_size
        self._rng = rng if rng is not None else jax.random.key(0)
        self._last_model_time_ms = 0.0

        graphdef, state = nnx.split(model)
        self._graphdef = graphdef
        if mesh is not None:
            # `fsdp_sharding` replicates every weight on a mesh whose FSDP and tensor axes have size 1, and
            # otherwise splits the weights over those axes by its default rules, which ignore the training
            # config's `fsdp_replicate_path_regex` and `fsdp_prefer_leading_axis`.
            state = jax.tree.map(_place_model_array, state, _sharding.fsdp_sharding(state, mesh))
            # When the restored arrays sit in a different device order than `mesh`, device_put copies them.
            # The caller's module still points at the pre-placement arrays, so both copies would stay
            # resident and double per-device HBM; repoint the module at the placed arrays so the originals
            # can be freed.
            nnx.update(model, state)
            self._replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        else:
            self._replicated_sharding = None
        self._frozen_state = state

        static_sample_kwargs = dict(self._sample_kwargs)

        @jax.jit
        def sample_jax_actions(
            frozen_state: nnx.State,
            sample_rng: at.KeyArrayLike,
            transition: _base_vf.Transition,
            noise: at.Float[jax.Array, "b ah ad"] | None,
        ) -> _model.Actions:
            live_model = nnx.merge(graphdef, frozen_state)
            sample_kwargs = dict(static_sample_kwargs)
            if noise is not None:
                sample_kwargs["noise"] = noise
            return live_model.sample_actions(sample_rng, transition, **sample_kwargs)

        self._sample_model_actions = functools.partial(sample_jax_actions, state)

    def _decode_actions(
        self,
        model_states: at.Float[np.ndarray, "b s"],
        model_actions: at.Float[np.ndarray, "b ah ad"],
        references: Sequence[dict[str, np.ndarray]],
    ) -> at.Float[np.ndarray, "b ah native_ad"]:
        native_actions = []
        for state, actions, reference in zip(model_states, model_actions, references, strict=True):
            outputs = self._action_transform({"state": state, "actions": actions, **reference})
            native_actions.append(np.asarray(outputs["actions"], dtype=np.float32))
        return np.stack(native_actions, axis=0)

    def _prepare_transition(self, observation: dict[str, Any]) -> tuple[_base_vf.Transition, dict[str, np.ndarray]]:
        """Separate the model transition from any output transform references that stay on the host."""
        inputs = self._input_transform(jax.tree.map(lambda value: value, observation))
        return _base_vf.Transition(observation=_model.Observation.from_dict(inputs)), {}

    def sample_actions(
        self,
        observations: Sequence[dict[str, Any]],
        *,
        rng: at.KeyArrayLike | None = None,
        noise: at.Float[np.ndarray, "b ah ad"] | None = None,
    ) -> SampledActions:
        """Sample one native action chunk for each observation."""
        if not observations:
            raise ValueError("Policy.sample_actions requires at least one observation.")
        prepared = [self._prepare_transition(observation) for observation in observations]
        requested_batch_size = len(prepared)
        if self._batch_size is not None:
            if requested_batch_size > self._batch_size:
                raise ValueError(
                    f"Policy received {requested_batch_size} observations, exceeding its compiled batch size "
                    f"of {self._batch_size}."
                )
            prepared.extend([prepared[-1]] * (self._batch_size - requested_batch_size))
        transitions, references = zip(*prepared, strict=True)
        model_batch_size = len(transitions)

        if noise is not None:
            noise = np.asarray(noise)
            if noise.ndim != 3 or noise.shape[0] != requested_batch_size:
                raise ValueError(f"noise must be rank 3 with {requested_batch_size} rows, got shape {noise.shape}.")
            if model_batch_size > requested_batch_size:
                noise = np.concatenate(
                    [
                        noise,
                        np.tile(
                            noise[-1:],
                            (model_batch_size - requested_batch_size, 1, 1),
                        ),
                    ],
                    axis=0,
                )

        batched_transition = jax.tree.map(lambda *values: jnp.stack(values), *transitions)
        if self._replicated_sharding is not None:
            batched_transition = jax.device_put(batched_transition, self._replicated_sharding)
        if rng is None:
            self._rng, sample_rng = jax.random.split(self._rng)
        else:
            sample_rng = rng
        noise_array = None if noise is None else jnp.asarray(noise)
        mesh_context = contextlib.nullcontext() if self._mesh is None else _sharding.set_mesh(self._mesh)
        start_time = time.monotonic()
        with mesh_context:
            sampled_actions = self._sample_model_actions(sample_rng, batched_transition, noise_array)
        model_actions = np.asarray(jax.block_until_ready(sampled_actions.actions), dtype=np.float32)
        self._last_model_time_ms = (time.monotonic() - start_time) * 1000
        model_states = np.asarray(batched_transition.observation.state, dtype=np.float32)

        if model_actions.shape[0] != model_batch_size:
            raise ValueError(
                "Model sample_actions returned an incompatible batch: "
                f"expected {model_batch_size}, got {model_actions.shape[0]}."
            )
        native_actions = self._decode_actions(model_states, model_actions, references)
        return SampledActions(native_actions[:requested_batch_size])

    @override
    def infer(self, obs: dict, *, noise: at.Float[np.ndarray, "*b ah ad"] | None = None) -> dict:  # type: ignore[misc]
        noise_batch = noise
        if noise_batch is not None and noise_batch.ndim == 2:
            noise_batch = noise_batch[None, ...]
        actions = self.sample_actions([obs], noise=noise_batch).actions
        return {
            "actions": actions[0],
            "policy_timing": {"infer_ms": self._last_model_time_ms},
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def frozen_state(self) -> nnx.State:
        """The model's state as placed on `mesh`, which every jitted call reads."""
        return self._frozen_state

    @property
    def mesh(self) -> jax.sharding.Mesh | None:
        """The mesh `frozen_state` is placed on; None for a policy that runs unsharded."""
        return self._mesh


def make_mesh_on_devices(devices: Sequence[jax.Device], num_tensor_devices: int = 1) -> jax.sharding.Mesh:
    """Create a serving mesh over `devices` alone: consecutive groups of `num_tensor_devices` devices split the rows
    (batch axis), and each group holds the whole model, split over its devices by attention heads and FFN width when
    `num_tensor_devices` > 1 (for a model too large for one device).

    Lets one process serve several models side by side, each on its own devices.
    """
    if not devices:
        raise ValueError("A serving mesh needs at least one device.")
    if num_tensor_devices < 1 or len(devices) % num_tensor_devices:
        raise ValueError(f"{len(devices)} devices do not split into groups of {num_tensor_devices} tensor devices.")
    num_data_parallel = len(devices) // num_tensor_devices
    device_grid = np.asarray(list(devices)).reshape(num_data_parallel, 1, num_tensor_devices)
    axis_names = (_sharding.BATCH_AXIS, _sharding.FSDP_AXIS, _sharding.TENSOR_AXIS)
    axis_types = (jax.sharding.AxisType.Auto,) * len(axis_names)
    mesh = jax.sharding.Mesh(device_grid, axis_names, axis_types=axis_types)
    logging.info(
        "Policy using a %d-way data-parallel, %d-way tensor-parallel mesh on %s",
        num_data_parallel,
        num_tensor_devices,
        list(devices),
    )
    return mesh


def make_single_device_mesh() -> jax.sharding.Mesh:
    """Create the one-device mesh used by models with MaxDiffusion axis rules."""
    return make_mesh_on_devices(jax.local_devices()[:1])


def make_inference_mesh(num_fsdp_devices: int = 1, num_tensor_devices: int = 1) -> jax.sharding.Mesh:
    """Create the serving mesh: every device split between the batch, FSDP and tensor axes.

    A single device gets `make_single_device_mesh()`; asking it for more than one FSDP or tensor device is an
    error.
    With one FSDP and one tensor device, weights are replicated across the data-parallel devices, and
    MaxDiffusion model configurations must use the device count for `ici_data_parallelism` and size 1 for
    the other ICI axes. A model too large for one device splits its weights instead: FSDP-style over
    `num_fsdp_devices` devices, or over `num_tensor_devices` devices by attention heads and FFN width
    (tensor parallelism, which keeps each weight shard in place and exchanges only activations, the
    faster layout for few-row inference).
    """
    if jax.device_count() == 1:
        if num_fsdp_devices != 1 or num_tensor_devices != 1:
            raise ValueError(
                f"Cannot split the weights over {num_fsdp_devices} FSDP and {num_tensor_devices} tensor devices "
                "on a single device."
            )
        return make_single_device_mesh()
    mesh = _sharding.make_mesh(num_fsdp_devices=num_fsdp_devices, num_tensor_devices=num_tensor_devices)
    logging.info(
        "Policy using a %d-device mesh, %d-way data parallel, %d-way FSDP and %d-way tensor parallel",
        jax.device_count(),
        mesh.shape[_sharding.BATCH_AXIS],
        num_fsdp_devices,
        num_tensor_devices,
    )
    return mesh


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        # `next` on a count is atomic, so requests served concurrently (see `WebsocketPolicyServer`) never share a step.
        self._record_steps = itertools.count()

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{next(self._record_steps)}"

        np.save(output_path, np.asarray(data))
        return results
