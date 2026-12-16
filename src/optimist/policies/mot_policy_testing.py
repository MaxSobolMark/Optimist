"""Dummy joint models, fake transforms and policy builders that the tests of the MoT serving policies share."""

import dataclasses
import json
import types
from typing import NamedTuple

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from optimist.models import model as _model
from optimist.policies import mot_policy as _mot_policy
from optimist.value_functions import base_value_functions as _base_vf
from optimist_core import array_typing as at
from optimist_core import normalize as _normalize
from optimist_core import text_embedding_lookup as _text_embedding_lookup
from optimist_core import transforms as _transforms
from optimist_core import video_observation as _video_observation

ACTION_HORIZON = 4
ACTION_DIM = 12
STATE_DIM = 16
COMPOSITE_SIZE = 32
CAMERA_IMAGE_SIZE = 64
# The wire order `FakeMotOutputs` sends the model's action dimensions in, standing in for a robot's reorder.
WIRE_ACTION_ORDER = np.arange(ACTION_DIM)[::-1]


class DummyJointModel(nnx.Module):
    """Stands in for a joint video+action model: `sample_actions` echoes the
    (normalized) state into every action step so the test can verify the full
    input → batch → unnormalize → reorder plumbing end to end.

    `expert_video_conditioning` drives the same mode dispatch `MotPolicy` reads off a real
    model's config: under "dataset_t0", `sample_actions` requires (and folds into its output)
    the `future_video_latents` `MotPolicy` is expected to have generated via
    `generate_future_latents`; under "none"/"noise_tmax" it asserts none were passed, since the
    real model rejects a non-None argument in those modes too.
    """

    def __init__(self, expert_video_conditioning: str = "none", dtype: str = "float32"):
        self.gain = nnx.Param(jnp.array(1.0))
        self.config = types.SimpleNamespace(
            proprio_dim=STATE_DIM, expert_video_conditioning=expert_video_conditioning, dtype=dtype
        )

    def sample_actions(self, rng, transition, *, future_video_latents=None, **kwargs):
        del rng, kwargs
        observation = transition.observation
        batch_size = observation.observation_video.shape[0]
        actions = jnp.tile(observation.state[:, None, :ACTION_DIM], (1, ACTION_HORIZON, 1)) * self.gain.value
        assert actions.shape == (batch_size, ACTION_HORIZON, ACTION_DIM)
        if self.config.expert_video_conditioning == "dataset_t0":
            assert future_video_latents is not None, "dataset_t0 must receive generated futures"
            # Fold the futures into the output so a test can tell they reached this call, without
            # relying on a side-effecting mutation (merge/split gives this method a fresh copy).
            actions = actions + jnp.sum(future_video_latents, axis=(1, 2, 3))[:, None, None]
        else:
            assert future_video_latents is None, (
                f"expert_video_conditioning={self.config.expert_video_conditioning!r} must not receive futures"
            )
        return _model.Actions(actions=actions)

    def generate_future_latents(self, observation, *, rng, num_inference_steps_override=None, **kwargs):
        del kwargs
        batch_size, _, num_obs_frames, _, _ = observation.observation_video.shape
        # Scale by the override so a test can confirm video_sample_kwargs actually reached this
        # closure, purely through the returned values (no side-effecting mutation, see above).
        scale = 1.0 if num_inference_steps_override is None else float(num_inference_steps_override)
        # The latent time axis grows with the observation frames a test conditions on, so a test can
        # tell how many frames reached the video stage.
        return scale * jax.random.normal(rng, (batch_size, 3, 3 + num_obs_frames, 4))

    def decode_future_frames_uint8(
        self,
        latents: at.Float[jax.Array, "b c t w"] | at.Float[jax.Array, "b c t h w"],
        observation_video: at.Float[jax.Array, "obs_b 3 obs_frames height width"],
    ) -> at.UInt8[jax.Array, "b frames 4 4 3"]:
        # Same pixels as `latents_to_videos_uint8`, produced on device: one observation may stand
        # in for every candidate, as in serving.
        if observation_video.shape[0] not in (1, latents.shape[0]):
            raise ValueError("observation_video must hold 1 or one-per-candidate observations.")
        pixel = jnp.clip(jnp.abs(jnp.mean(latents.astype(jnp.float32))) * 100.0, 0, 255).astype(jnp.uint8)
        return jnp.full((latents.shape[0], observation_video.shape[2] + 1, 4, 4, 3), pixel, dtype=jnp.uint8)

    def latents_to_videos_uint8(self, latents, *, obs_video):
        # One composite view whose pixels encode the latents' mean, so a test can tell the decoded
        # video came from these exact latents; one frame more than the observation frames, so a
        # test can tell how many frames the decode conditioned on.
        pixel = np.uint8(np.clip(np.abs(np.mean(np.asarray(latents, dtype=np.float32))) * 100.0, 0, 255))
        return [np.full((latents.shape[0], obs_video.shape[2] + 1, 4, 4, 3), pixel, dtype=np.uint8)]


@dataclasses.dataclass(frozen=True)
class FakeMotInputs(_transforms.DataTransformFn):
    """Builds the MoT batch keys from `make_obs` requests, standing in for a robot's MoT inputs transform.

    The three camera frames go into one composite frame; state and prompt pass through.
    """

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (STATE_DIM,):
            raise ValueError(f"Expected state of shape ({STATE_DIM},), got {state.shape}.")
        inputs = {
            "state": state,
            "observation_video": _video_observation.compose_observation_video(
                np.asarray(data["observation/image"]),
                np.asarray(data["observation/image_right"]),
                np.asarray(data["observation/wrist_image"]),
                composite_height=COMPOSITE_SIZE,
                composite_width=COMPOSITE_SIZE,
            ),
        }
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class FakeMotOutputs(_transforms.DataTransformFn):
    """Sends the model's first `ACTION_DIM` action dimensions in `WIRE_ACTION_ORDER`."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM])[..., WIRE_ACTION_ORDER]}


@dataclasses.dataclass(frozen=True)
class FakeTextEmbeddingLookup(_transforms.DataTransformFn):
    """Injects a fixed text embedding, standing in for `PromptTextEmbeddingLookup`."""

    def __call__(self, data: dict) -> dict:
        if "prompt" not in data:
            raise KeyError("Expected key 'prompt' for text embedding lookup.")
        return {
            **data,
            "text_embeddings": np.zeros((8, 32), dtype=np.float32),
            "text_embeddings_mask": np.ones((8,), dtype=bool),
        }


def make_norm_stats() -> dict[str, _transforms.NormStats]:
    rng = np.random.default_rng(0)
    return {
        "state": _normalize.NormStats(
            mean=rng.normal(size=STATE_DIM).astype(np.float32),
            std=rng.uniform(0.5, 2.0, size=STATE_DIM).astype(np.float32),
        ),
        "actions": _normalize.NormStats(
            mean=rng.normal(size=ACTION_DIM).astype(np.float32),
            std=rng.uniform(0.5, 2.0, size=ACTION_DIM).astype(np.float32),
        ),
    }


def make_policy(
    norm_stats: dict[str, _transforms.NormStats],
    *,
    model: nnx.Module | None = None,
    video_sample_kwargs: dict | None = None,
    enable_diagnostic_future_generation: bool = False,
    generate_future_latents: _mot_policy.GenerateFutureLatentsFn | None = None,
    batch_size: int | None = None,
    identical_observation_group_size: int = 1,
) -> _mot_policy.MotPolicy:
    mot_inputs = FakeMotInputs()
    return _mot_policy.MotPolicy(
        model if model is not None else DummyJointModel(),
        transforms=[
            mot_inputs,
            FakeTextEmbeddingLookup(),
            _transforms.Normalize(norm_stats),
        ],
        action_transforms=[
            _transforms.Unnormalize(norm_stats),
            FakeMotOutputs(),
        ],
        video_sample_kwargs=video_sample_kwargs,
        enable_diagnostic_future_generation=enable_diagnostic_future_generation,
        generate_future_latents=generate_future_latents,
        batch_size=batch_size,
        identical_observation_group_size=identical_observation_group_size,
    )


def make_obs(image_size: int = CAMERA_IMAGE_SIZE) -> dict:
    return {
        "observation/state": np.random.rand(STATE_DIM).astype(np.float32),
        "observation/image": np.random.randint(256, size=(image_size, image_size, 3), dtype=np.uint8),
        "observation/image_right": np.random.randint(256, size=(image_size, image_size, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(image_size, image_size, 3), dtype=np.uint8),
        "prompt": "pick up the cheese",
    }


@dataclasses.dataclass(frozen=True)
class FakeHistoryInputs(_transforms.DataTransformFn):
    """Adds a history composite, standing in for `YamMotInputs` given history frames."""

    num_history_frames: int

    def __call__(self, data: dict) -> dict:
        history = np.random.default_rng(7).uniform(-1, 1, size=(3, self.num_history_frames, 32, 32))
        return {**data, "observation_history_video": history.astype(np.float32)}


NUM_LATENT_TEXT_SLOTS = 3
NUM_LATENTS = 7


@dataclasses.dataclass(frozen=True)
class FakeLatentTextLookup(_transforms.DataTransformFn):
    """Injects the per-latent prompt arrays a client packs, standing in for the client's encoder."""

    def __call__(self, data: dict) -> dict:
        slot_masks = np.zeros((NUM_LATENT_TEXT_SLOTS, 8), dtype=bool)
        slot_masks[0, :3] = True
        slot_masks[1, 3:6] = True
        return {
            **FakeTextEmbeddingLookup()(data),
            "text_embeddings_mask": slot_masks[0].copy(),
            "latent_text_masks": slot_masks,
            "latent_text_slots": np.asarray([0, 0, 0, 0, 0, 1, 1], dtype=np.int32),
        }


class DummyValueJointModel(DummyJointModel):
    """`DummyJointModel` with a value head: Q = sum of the chunk plus the future it conditions on."""

    def __init__(self, expert_video_conditioning: str = "dataset_t0"):
        super().__init__(expert_video_conditioning=expert_video_conditioning)
        self.value_function = types.SimpleNamespace(kind="dummy")

    def compute_value(
        self,
        observation: _model.Observation,
        action: at.Float[jax.Array, "b ah ad"],
        *,
        future_video_latents: at.Float[jax.Array, "b c t w"] | None = None,
        rng: at.KeyArrayLike | None = None,
    ) -> at.Float[jax.Array, " b"]:
        del observation, rng
        values = jnp.sum(action, axis=(1, 2))
        if future_video_latents is not None:
            values = values + jnp.sum(future_video_latents, axis=(1, 2, 3))
        return values


class _FakeServingCache(NamedTuple):
    observation_latents: at.Float[jax.Array, "1"]
    cached_inputs: at.Float[jax.Array, ""] | None
    cached_kv: tuple[at.Float[jax.Array, ""], ...]
    expert_cached_inputs: at.Float[jax.Array, ""] | None = None
    expert_cached_kv: tuple[at.Float[jax.Array, ""], ...] | None = None


class DummyCachedJointModel(DummyValueJointModel):
    """Expose cache use through a request-specific marker in sampled latents, actions, and values.

    The marker is the observation video's mean. Cached decoding returns constant pixels of 7
    to distinguish it from the uncached decoder.
    """

    def supports_cached_video_generation(self) -> bool:
        return True

    def prepare_serving_cache(
        self,
        observation: _model.Observation,
        *,
        classifier_free_guidance_scale: float | None = None,
        experts_only: bool = False,
        observation_latents: at.Float[jax.Array, "1"] | None = None,
    ) -> _FakeServingCache:
        del classifier_free_guidance_scale
        assert observation.observation_video.shape[0] == 1
        marker = (
            jnp.mean(observation.observation_video, axis=(1, 2, 3, 4))
            if observation_latents is None
            else observation_latents
        )
        if experts_only:
            return _FakeServingCache(
                observation_latents=marker,
                cached_inputs=None,
                cached_kv=(),
                expert_cached_inputs=jnp.zeros(()),
                expert_cached_kv=(jnp.ones(()),),
            )
        return _FakeServingCache(observation_latents=marker, cached_inputs=jnp.zeros(()), cached_kv=(jnp.ones(()),))

    def generate_future_latents(
        self,
        observation: _model.Observation,
        *,
        rng: at.KeyArrayLike,
        serving_cache: _FakeServingCache | None = None,
        **kwargs,
    ) -> at.Float[jax.Array, "b c t w"]:
        latents = super().generate_future_latents(observation, rng=rng, **kwargs)
        assert serving_cache is not None, "the policy must generate from its serving cache"
        return latents + serving_cache.observation_latents[0]

    def sample_actions_and_values(
        self,
        rng: at.KeyArrayLike,
        transition: _base_vf.Transition,
        *,
        future_video_latents: at.Float[jax.Array, "b c t w"],
        serving_cache: _FakeServingCache,
        **kwargs,
    ) -> tuple[_model.Actions, at.Float[jax.Array, " b"]]:
        sampled = self.sample_actions(rng, transition, future_video_latents=future_video_latents, **kwargs)
        sampled = _model.Actions(actions=sampled.actions + serving_cache.observation_latents[0])
        values = jnp.full((sampled.actions.shape[0],), 1000.0) + serving_cache.observation_latents[0]
        return sampled, values

    def decode_future_frames_uint8(
        self,
        latents: at.Float[jax.Array, "b c t w"] | at.Float[jax.Array, "b c t h w"],
        observation_video: at.Float[jax.Array, "obs_b 3 obs_frames height width"] | None = None,
        *,
        observation_latents: at.Float[jax.Array, "1"] | None = None,
    ) -> at.UInt8[jax.Array, "b frames 4 4 3"]:
        assert (observation_video is None) != (observation_latents is None)
        if observation_latents is not None:
            return jnp.full((latents.shape[0], 2, 4, 4, 3), 7, dtype=jnp.uint8)
        return super().decode_future_frames_uint8(latents, observation_video)


def _row_markers(serving_cache: _FakeServingCache, num_rows: int) -> at.Float[jax.Array, " rows"]:
    """Each row's observation marker: the rows come in one group per cached observation."""
    num_observations = serving_cache.observation_latents.shape[0]
    assert num_rows % num_observations == 0, "rows must come in one group per cached observation"
    return jnp.repeat(serving_cache.observation_latents, num_rows // num_observations)


class DummyBatchedCachedJointModel(DummyValueJointModel):
    """Serving caches over several observations, marked by each observation's video mean.

    Futures are that marker exactly, and sampled chunks and values add it, so a test can tell which
    observation's cache rows served each candidate.
    """

    def supports_cached_video_generation(self) -> bool:
        return True

    def prepare_serving_cache(
        self,
        observation: _model.Observation,
        *,
        classifier_free_guidance_scale: float | None = None,
        experts_only: bool = False,
        observation_latents: at.Float[jax.Array, " observations"] | None = None,
    ) -> _FakeServingCache:
        del classifier_free_guidance_scale
        assert not experts_only
        assert observation_latents is None
        markers = jnp.mean(observation.observation_video, axis=(1, 2, 3, 4))
        return _FakeServingCache(observation_latents=markers, cached_inputs=jnp.zeros(()), cached_kv=(jnp.ones(()),))

    def generate_future_latents(
        self,
        observation: _model.Observation,
        *,
        rng: at.KeyArrayLike,
        serving_cache: _FakeServingCache | None = None,
        identical_observation_group_size: int = 1,
        **kwargs,
    ) -> at.Float[jax.Array, "b c t w"]:
        del rng, kwargs
        assert serving_cache is not None, "the policy must generate from its serving cache"
        num_rows, _, num_obs_frames, _, _ = observation.observation_video.shape
        assert num_rows == identical_observation_group_size * serving_cache.observation_latents.shape[0]
        markers = _row_markers(serving_cache, num_rows)
        return jnp.broadcast_to(markers[:, None, None, None], (num_rows, 3, 3 + num_obs_frames, 4))

    def sample_actions_and_values(
        self,
        rng: at.KeyArrayLike,
        transition: _base_vf.Transition,
        *,
        future_video_latents: at.Float[jax.Array, "b c t w"],
        serving_cache: _FakeServingCache,
        **kwargs,
    ) -> tuple[_model.Actions, at.Float[jax.Array, " b"]]:
        sampled = self.sample_actions(rng, transition, future_video_latents=future_video_latents, **kwargs)
        markers = _row_markers(serving_cache, sampled.actions.shape[0])
        return _model.Actions(actions=sampled.actions + markers[:, None, None]), 1000.0 + markers


class DummyBatchedCachedFlowModel(DummyJointModel):
    """Serving caches over several observations for a flow-only model: it has no value head.

    As `DummyBatchedCachedJointModel`, futures are each observation's video mean exactly and the sampled chunks add
    it, so a test can tell which observation's cache rows served each candidate.
    """

    def __init__(self):
        super().__init__(expert_video_conditioning="dataset_t0")

    def supports_cached_video_generation(self) -> bool:
        return True

    def prepare_serving_cache(
        self,
        observation: _model.Observation,
        *,
        classifier_free_guidance_scale: float | None = None,
        experts_only: bool = False,
        observation_latents: at.Float[jax.Array, " observations"] | None = None,
    ) -> _FakeServingCache:
        del classifier_free_guidance_scale
        assert not experts_only
        assert observation_latents is None
        markers = jnp.mean(observation.observation_video, axis=(1, 2, 3, 4))
        return _FakeServingCache(observation_latents=markers, cached_inputs=jnp.zeros(()), cached_kv=(jnp.ones(()),))

    def generate_future_latents(
        self,
        observation: _model.Observation,
        *,
        rng: at.KeyArrayLike,
        serving_cache: _FakeServingCache | None = None,
        identical_observation_group_size: int = 1,
        **kwargs,
    ) -> at.Float[jax.Array, "b c t w"]:
        del rng, kwargs
        assert serving_cache is not None, "the policy must generate from its serving cache"
        num_rows, _, num_obs_frames, _, _ = observation.observation_video.shape
        assert num_rows == identical_observation_group_size * serving_cache.observation_latents.shape[0]
        markers = _row_markers(serving_cache, num_rows)
        return jnp.broadcast_to(markers[:, None, None, None], (num_rows, 3, 3 + num_obs_frames, 4))

    def sample_actions(
        self, rng: at.KeyArrayLike, transition: _base_vf.Transition, *, serving_cache: _FakeServingCache, **kwargs
    ) -> _model.Actions:
        sampled = super().sample_actions(rng, transition, **kwargs)
        markers = _row_markers(serving_cache, sampled.actions.shape[0])
        return _model.Actions(actions=sampled.actions + markers[:, None, None])


class _HistoryCheckingJointModel(DummyJointModel):
    def sample_actions(self, rng, transition, **kwargs):
        video = transition.observation.observation_video
        assert video.shape[2] == 3, "action sampling must receive history plus current observation"
        result = super().sample_actions(rng, transition, **kwargs)
        weights = jnp.arange(1, 4)[None, None, :, None, None]
        signal = jnp.mean(video * weights, axis=(1, 2, 3, 4))
        return _model.Actions(actions=result.actions + signal[:, None, None])


def make_history_policy(*, batch_size=None):
    return _mot_policy.MotPolicy(
        _HistoryCheckingJointModel(expert_video_conditioning="dataset_t0"),
        transforms=[
            FakeMotInputs(),
            FakeHistoryInputs(num_history_frames=2),
            FakeTextEmbeddingLookup(),
        ],
        batch_size=batch_size,
    )


@dataclasses.dataclass(frozen=True)
class FakePromptEcho(_transforms.DataTransformFn):
    """Leaves the echo `EchoLatentPromptSlots` would, as the JSON string it records."""

    def __call__(self, data: dict) -> dict:
        echo = {"experts_prompt": data["prompt"], "latent_slots": [0, 0, 0, 0, 0, 1, 1], "overflow_latents": []}
        return {**data, "latent_prompt_echo": json.dumps(echo)}


def make_prompt_policy(model: nnx.Module, *input_transforms, **policy_kwargs) -> _mot_policy.MotPolicy:
    mot_inputs = FakeMotInputs()
    norm_stats = make_norm_stats()
    return _mot_policy.MotPolicy(
        model,
        transforms=[mot_inputs, *input_transforms, _transforms.Normalize(norm_stats)],
        action_transforms=[_transforms.Unnormalize(norm_stats), FakeMotOutputs()],
        **policy_kwargs,
    )


def make_echoing_policy(model: nnx.Module) -> _mot_policy.MotPolicy:
    """A policy whose requests carry an echo, over the per-latent prompts a client packs."""
    return make_prompt_policy(model, FakeLatentTextLookup(), FakePromptEcho())


_SCHEDULE_FPS = 2.0
_SCHEDULE_LATENT_OFFSETS = tuple((index / _SCHEDULE_FPS,) for index in range(NUM_LATENTS))
SCHEDULE_PROTOCOL_METADATA = {"prompt_schedule_protocol": {"key": _text_embedding_lookup.PROMPT_SCHEDULE_KEY}}
PROMPT_SCHEDULE = [{"start_s": 0.0, "end_s": 3.5, "prompt": "reach for the cheese"}]


@dataclasses.dataclass(frozen=True)
class KeepRequestKeys(_transforms.DataTransformFn):
    """Runs `inner` and restores the request's `keys`, which `inner` drops: the YAM inputs transform passes the whole
    request on, so what a client packed or planned reaches the transforms behind it."""

    inner: _transforms.DataTransformFn
    keys: tuple[str, ...]

    def __call__(self, data: dict) -> dict:
        return {**{key: data[key] for key in self.keys if key in data}, **self.inner(data)}


def scheduled_latent_prompts() -> _text_embedding_lookup.ScheduledLatentPrompts:
    return _text_embedding_lookup.ScheduledLatentPrompts(
        latent_prompt_frame_offsets=_SCHEDULE_LATENT_OFFSETS, fps=_SCHEDULE_FPS
    )


def make_schedule_policy(model: nnx.Module) -> _mot_policy.MotPolicy:
    """A server whose input transforms build each latent's prompt from the request's `prompt_schedule`."""
    mot_inputs = FakeMotInputs()
    norm_stats = make_norm_stats()
    return _mot_policy.MotPolicy(
        model,
        transforms=[
            KeepRequestKeys(mot_inputs, (_text_embedding_lookup.PROMPT_SCHEDULE_KEY,)),
            scheduled_latent_prompts(),
            FakeLatentTextLookup(),
            _transforms.Normalize(norm_stats),
        ],
        action_transforms=[_transforms.Unnormalize(norm_stats), FakeMotOutputs()],
        metadata=SCHEDULE_PROTOCOL_METADATA,
    )
