"""Serving-time policy wrapper for joint video+action (MoT) models.

Extends `optimist.policies.policy.Policy` with what joint models need beyond plain action
sampling: under `expert_video_conditioning="dataset_t0"` the model must first generate a future
video latent to condition on, so inference runs a video-generation stage before the
action-sampling stage. The stages are also exposed individually (prepare an observation, generate
and decode futures, sample and score actions for a chosen future) for interactive callers and
diagnostics.
"""

import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import json
import math
import time
from typing import Any, override

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from optimist.models import model as _model
from optimist.policies import policy as _policy
from optimist.training import sharding as _sharding
from optimist.value_functions import base_value_functions as _base_vf
from optimist_core import array_typing as at
from optimist_core import text_embedding_lookup as _text_embedding_lookup
from optimist_core import transforms as _transforms
from optimist_core import yam_inputs as _yam_inputs

# Keys mapped onto `Observation.from_dict` before calling into the model. Everything else the
# transform chain emits (e.g. the raw "prompt" string kept for the embedding lookup) is not
# batchable and must stay out of the jitted calls.
_OBSERVATION_BATCH_KEYS = ("observation_video", "text_embeddings", "text_embeddings_mask", "state")
# The transformed inputs the output transforms turn a model-space chunk back into the robot's actions with: the state,
# and the measured joints a joint-action server's deltas are relative to (`yam_inputs.CHUNK_DELTA_REFERENCE_KEY`).
_ACTION_REFERENCE_KEYS = ("state", _yam_inputs.CHUNK_DELTA_REFERENCE_KEY)


def _action_references(inputs: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Fresh float32 copies of the `_ACTION_REFERENCE_KEYS` that `inputs` holds, for one chunk's output transforms."""
    return {key: np.array(inputs[key], dtype=np.float32) for key in _ACTION_REFERENCE_KEYS if key in inputs}


# Per-latent prompt keys, batched exactly when the model reads them (`num_latent_text_slots`).
LATENT_TEXT_KEYS = ("latent_text_masks", "latent_text_slots")
# A request key holding the prompt arrays the experts read instead of the request's own prompt (see
# `interactive_mot_policy`).
EXPERT_PROMPT_KEY = "expert_prompt"
_STATE_HISTORY_KEY = "state_history"
_STATE_HISTORY_IS_PAD_KEY = "state_history_is_pad"


def _has_scheduled_latent_prompts(transforms: Sequence[_transforms.DataTransformFn]) -> bool:
    """Whether `transforms`, composites included, build each latent's prompt from the request's `prompt_schedule`."""
    return any(
        isinstance(transform, _text_embedding_lookup.ScheduledLatentPrompts)
        or (
            isinstance(transform, _transforms.CompositeTransform)
            and _has_scheduled_latent_prompts(transform.transforms)
        )
        for transform in transforms
    )


def check_request_prompts(request: Mapping[str, Any], *, builds_prompts_from_schedule: bool) -> None:
    """Refuse a raw request that gives a server its prompts the way the server does not read them.

    A server that builds the latents' prompts from a schedule overwrites the prompt arrays of a client that packs its
    own, and its experts read the request's own `prompt`, so it refuses those arrays and `expert_prompt`. A server that
    reads packed prompts has nothing to apply a `prompt_schedule` to and would drop it without a word.
    """
    if builds_prompts_from_schedule:
        if mixed := [
            key for key in (*_text_embedding_lookup.CLIENT_PACKED_TEXT_KEYS, EXPERT_PROMPT_KEY) if key in request
        ]:
            raise ValueError(
                "This server builds each latent's prompt from the request's 'prompt' and "
                f"{_text_embedding_lookup.PROMPT_SCHEDULE_KEY!r} and reads no prompts a client packed, but the "
                f"request carries {mixed}. Send a prompt schedule instead."
            )
    elif _text_embedding_lookup.PROMPT_SCHEDULE_KEY in request:
        raise ValueError(
            "This server reads the prompts a client packs and has nothing to build from the request's "
            f"{_text_embedding_lookup.PROMPT_SCHEDULE_KEY!r}, which it would drop unread. Pack the prompts on the "
            "client, or serve a config whose input transforms build them from a schedule."
        )


def state_history_batch_keys(inputs: dict[str, Any], lag_seconds: tuple[float, ...] | None) -> tuple[str, ...]:
    """`("state_history", "state_history_is_pad")` exactly when the served model reads a state history; raises if a
    key is missing, misshaped or unread.

    `lag_seconds` are the lags of the history the model reads (`expert_history.state.lag_seconds`), or None when
    it reads none. The history is `[len(lag_seconds), state_dim]`, the width of the request's own `state`; the pad mask
    is a bool `[len(lag_seconds)]`.
    """
    if lag_seconds is None:
        unread = [key for key in (_STATE_HISTORY_KEY, _STATE_HISTORY_IS_PAD_KEY) if key in inputs]
        if unread:
            raise ValueError(
                f"The input transforms produced {unread}, but the model reads no state history "
                "(expert_history.state is unset)."
            )
        return ()
    if _STATE_HISTORY_KEY not in inputs:
        raise ValueError(
            f"The model reads a state history (expert_history.state, {len(lag_seconds)} lags), so the "
            f"input transforms must produce {_STATE_HISTORY_KEY!r}. Available keys: {sorted(inputs)}"
        )
    expected_shape = (len(lag_seconds), np.shape(inputs["state"])[-1])
    if np.shape(inputs[_STATE_HISTORY_KEY]) != expected_shape:
        raise ValueError(
            f"{_STATE_HISTORY_KEY!r} must have shape {expected_shape} (lags x state width), "
            f"got {np.shape(inputs[_STATE_HISTORY_KEY])}."
        )
    if _STATE_HISTORY_IS_PAD_KEY not in inputs:
        raise ValueError(
            f"The model reads a state history, so the input transforms must produce {_STATE_HISTORY_IS_PAD_KEY!r}, "
            f"its pad mask. Available keys: {sorted(inputs)}"
        )
    is_pad = np.asarray(inputs[_STATE_HISTORY_IS_PAD_KEY])
    if is_pad.dtype != np.bool_ or is_pad.shape != (len(lag_seconds),):
        raise ValueError(
            f"{_STATE_HISTORY_IS_PAD_KEY!r} must be a bool array of shape {(len(lag_seconds),)}, got "
            f"{is_pad.dtype} {is_pad.shape}."
        )
    return (_STATE_HISTORY_KEY, _STATE_HISTORY_IS_PAD_KEY)


# Batched future-latent generator and decoder: `[b, C, T, h, w]` latents for a batched
# observation, and `[b, T, H, W, 3]` uint8 pixels for those latents plus the observation whose
# frames sit in the VAE's feature cache.
type GenerateFutureLatentsFn = Callable[[at.KeyArrayLike, _model.Observation], at.Float[jax.Array, "b c t h w"]]
type DecodeFutureLatentsFn = Callable[
    [at.Float[jax.Array, "b c t h w"], _model.Observation], at.UInt8[np.ndarray, "b t h w 3"]
]
# Generates one future per row of an observation batch whose rows are identical copies, each conditioned on its
# own normalized action window: `(rng, observation, video_conditioning_actions [b, window, action_dim], fps,
# duration_seconds) -> [b, C, T, h, w]`.
type GenerateActionConditionedFutureLatentsFn = Callable[
    [at.KeyArrayLike, _model.Observation, at.Float[jax.Array, "b window action_dim"], float, float],
    at.Float[jax.Array, "b c t h w"],
]
# Decodes `k` future latents against ONE observation (batch 1) to `[k, T, H, W, 3]` uint8 pixels.
type DecodeSharedObservationFuturesFn = Callable[
    [at.Float[jax.Array, "k c t h w"], _model.Observation], at.UInt8[np.ndarray, "k t h w 3"]
]
# Generates one future per row of an observation batch whose rows are identical copies, reading the
# request's serving cache (None when the model has none).
type CandidateFutureGeneratorFn = Callable[
    [at.KeyArrayLike, _model.Observation, Any | None], at.Float[jax.Array, "b c t h w"]
]

type _CandidateOutputs = list[dict[str, at.Float[np.ndarray, "ah native_ad"] | at.Float[np.ndarray, " state_dim"]]]


def decode_futures_in_data_parallel_chunks(
    decode_rows: Callable[[at.Float[jax.Array, "rows c t h w"]], at.UInt8[np.ndarray, "rows t height width 3"]],
    future_latents: at.Float[jax.Array, "k c t h w"],
    *,
    mesh: jax.sharding.Mesh,
) -> at.UInt8[np.ndarray, "k t height width 3"]:
    """Decode `k` futures with at most one future per data-parallel shard resident per call.

    Each call receives exactly `data_parallel_width` rows (a short last chunk is padded by repeating real
    rows, and the padding is dropped from the result), row-sharded over the mesh's data axes so every chip
    decodes only its own row. Decoding all rows in one replicated-output program instead makes each chip
    hold the activations of every row, which does not fit in HBM for long, high-resolution futures.
    """
    data_parallel_width = _sharding.data_parallel_width(mesh)
    row_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    num_futures = int(future_latents.shape[0])
    decoded_chunks = []
    for start in range(0, num_futures, data_parallel_width):
        chunk = future_latents[start : start + data_parallel_width]
        num_real_rows = int(chunk.shape[0])
        padded_chunk = _sharding.repeat_rows_to_count(chunk, data_parallel_width)
        decoded = np.asarray(decode_rows(jax.device_put(padded_chunk, row_sharding)), dtype=np.uint8)
        decoded_chunks.append(decoded[:num_real_rows])
    return np.concatenate(decoded_chunks, axis=0)


@dataclasses.dataclass(frozen=True)
class MotPolicyDiagnostics:
    """Immutable numpy-side details from one MoT inference call."""

    selected_actions: at.Float[np.ndarray, "ah native_ad"]
    candidate_actions: at.Float[np.ndarray, "k ah native_ad"]
    model_candidate_actions: at.Float[np.ndarray, "k ah ad"]
    selected_index: int
    q_values: at.Float[np.ndarray, "*k"] | None
    future_video_latents: at.Float[np.ndarray, "c t h w"] | None
    future_video: at.UInt8[np.ndarray, "t h w 3"] | None
    policy_timing: dict[str, float]
    transformed_state: at.Float[np.ndarray, "*s"] | None = None
    # The post-input-transform composite exactly as fed to the model (`inputs["observation_video"]`,
    # cast to float32), values in [-1, 1], so a serve-side dump can reconstruct exactly what the
    # model conditioned on.
    observation_video: at.Float[np.ndarray, "3 1 h w"] | None = None
    observation_history_video: at.Float[np.ndarray, "3 history_frames h w"] | None = None
    # The prompts and slots the request read, when the server built them (see `latent_prompt_echo`).
    latent_prompt_echo: dict[str, Any] | None = None


def immutable_array(value: Any) -> np.ndarray:
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


@dataclasses.dataclass(frozen=True)
class PreparedObservation:
    """One request after the input transforms, batched (size 1) for the model.

    Produced by `MotPolicy.prepare_observation` and consumed by the step methods
    (`generate_future`, `decode_future`, `sample_actions_from_future`) so a caller can run the
    video-generation and action-sampling stages separately -- e.g. generate several futures for
    one observation, show them, and only then sample actions from the chosen one.
    """

    inputs: dict[str, Any]
    observation: _model.Observation
    # Current post-transform composite in [-1, 1], without the model batch dimension.
    observation_video: at.Float[np.ndarray, "3 1 height width"]
    # Composites captured before the current frame, oldest first, in
    # [-1, 1], batch dim removed; None unless the request carried history frames. Every model
    # stage sees them through `generation_observation`: the experts were trained on the
    # observation latents of the whole history window, not on the current frame's latent alone.
    observation_history_video: at.Float[np.ndarray, "3 history_frames height width"] | None = None
    # `JointVideoModel.prepare_serving_cache` output for `generation_observation`:
    # observation latents and backbone observation K/V shared by candidate generation, action
    # sampling, and decoding. None when no serving cache was constructed.
    serving_cache: Any | None = None
    # The actions executed before the current frame, normalized and relative to the current state, and which of them
    # reach before the episode start, for a flow expert that reads an action history; None for one that does not.
    action_history: at.Float[jax.Array, "1 history_steps action_dim"] | None = None
    action_history_is_pad: at.Bool[jax.Array, "1 history_steps"] | None = None

    def __post_init__(self) -> None:
        if (self.action_history is None) != (self.action_history_is_pad is None):
            raise ValueError("action_history and action_history_is_pad must be given together.")

    def without_backbone_cache(self) -> "PreparedObservation":
        """A copy keeping only the observation latents of the serving cache, for a later decode.

        The backbone K/V is the bulk of the cache and only the round's generation and expert stages
        read it; a session that outlives the round (waiting for a deferred decode or a choose) needs
        just the latents.
        """
        if self.serving_cache is None:
            return self
        return dataclasses.replace(
            self,
            serving_cache=self.serving_cache._replace(
                cached_inputs=None, cached_kv=(), expert_cached_inputs=None, expert_cached_kv=None
            ),
        )

    @property
    def transition(self) -> _base_vf.Transition:
        return _base_vf.Transition(
            observation=self.generation_observation,
            action_history=self.action_history,
            action_history_is_pad=self.action_history_is_pad,
        )

    @property
    def observation_frames_uint8(self) -> at.UInt8[np.ndarray, "frames height width 3"]:
        """Every composite the model conditions on, oldest first.

        Built from the same post-transform tensors `generation_observation` feeds the model (history
        followed by the current frame), so it shows exactly what the model saw rather than the raw
        camera frames the request carried. Without history it contains only the current frame.
        """
        composites = np.asarray(self.observation_video, dtype=np.float32)
        if self.observation_history_video is not None:
            history = np.asarray(self.observation_history_video, dtype=np.float32)
            composites = np.concatenate([history, composites], axis=1)
        frames = np.transpose(composites, (1, 2, 3, 0))
        return (np.clip((frames + 1.0) * 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)

    @property
    def generation_observation(self) -> _model.Observation:
        """The observation every model stage (video generation, decode, experts) conditions on.

        With history frames the observation video is the history followed by the current frame,
        so the generated future continues a clip rather than a still and the experts read the same
        history latents they trained on; without them it is `observation` itself.
        """
        if self.observation_history_video is None:
            return self.observation
        current = self.observation.observation_video
        history = jnp.asarray(self.observation_history_video, dtype=current.dtype)[jnp.newaxis, ...]
        return dataclasses.replace(self.observation, observation_video=jnp.concatenate([history, current], axis=2))


@dataclasses.dataclass(frozen=True)
class PreparedObservations:
    """Several requests after the input transforms, served together as one batched round.

    Produced by `MotPolicy.prepare_observations`. `members` keep each request's own inputs (their
    `serving_cache` is None); `generation_observation` stacks their generation observations, one row
    each, so every member must share the window geometry (history length and composite size); and
    `serving_cache` covers all of them, in order (None when the served model builds no serving cache, so video
    generation and the experts run the whole backbone for every row).
    """

    members: tuple[PreparedObservation, ...]
    generation_observation: _model.Observation
    serving_cache: Any | None

    def __len__(self) -> int:
        return len(self.members)


def _action_history_arrays(
    inputs: dict[str, Any],
) -> tuple[at.Float[jax.Array, "history_steps action_dim"] | None, at.Bool[jax.Array, " history_steps"] | None]:
    """The transformed request's action history and its padding, or (None, None) when it carries none."""
    if "action_history" not in inputs:
        return None, None
    return (
        jnp.asarray(inputs["action_history"], dtype=jnp.float32),
        jnp.asarray(inputs["action_history_is_pad"], dtype=jnp.bool_),
    )


def latent_prompt_echo(inputs: Mapping[str, Any]) -> dict[str, Any] | None:
    """What a request's per-latent prompts came to, as `ltx_prompt_tokens.EchoLatentPromptSlots` recorded it in the
    request's transformed `inputs`, or None for a request whose prompts the client packed."""
    echo = inputs.get(_text_embedding_lookup.LATENT_PROMPT_ECHO_KEY)
    return None if echo is None else json.loads(echo)


def outputs_from_diagnostics(diagnostics: MotPolicyDiagnostics) -> dict[str, Any]:
    """Build the wire-format `infer()` reply from diagnostics.

    Module-level so a wrapper that runs `infer_with_diagnostics` itself (e.g. to dump the
    diagnostics) returns exactly the `actions`/`policy_timing`/`state` dict `MotPolicy.infer` does.
    """
    outputs = {
        "actions": np.array(diagnostics.selected_actions, copy=True),
        "policy_timing": dict(diagnostics.policy_timing),
    }
    if diagnostics.transformed_state is not None:
        outputs["state"] = np.array(diagnostics.transformed_state, copy=True)
    if diagnostics.latent_prompt_echo is not None:
        outputs[_text_embedding_lookup.LATENT_PROMPT_ECHO_KEY] = diagnostics.latent_prompt_echo
    return outputs


class CachedPromptEncoder:
    """A prompt encoder that remembers its last `max_entries` answers, keyed on the exact input arrays.

    The text encoder is deterministic and a robot client repeats its prompt for many requests in a row, so a repeated
    prompt skips the encoder pass (~0.26 s per request on the YAM servers) and gets the same features back.
    """

    def __init__(self, encode: Callable[[dict[str, Any]], dict[str, Any]], max_entries: int = 64) -> None:
        self._encode = encode
        self._max_entries = max_entries
        self._answers: collections.OrderedDict[tuple, dict[str, Any]] = collections.OrderedDict()

    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        arrays = {key: np.asarray(value) for key, value in batch.items()}
        key = tuple((name, array.dtype.str, array.shape, array.tobytes()) for name, array in sorted(arrays.items()))
        answer = self._answers.get(key)
        if answer is None:
            answer = dict(self._encode(batch))
            self._answers[key] = answer
            if len(self._answers) > self._max_entries:
                self._answers.popitem(last=False)
        else:
            self._answers.move_to_end(key)
        return dict(answer)


class MotPolicy(_policy.Policy):
    """`Policy` for joint video+action models; see module docstring."""

    def __init__(
        self,
        model: nnx.Module,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        action_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        video_sample_kwargs: dict[str, Any] | None = None,
        enable_diagnostic_future_generation: bool = False,
        generate_future_latents: GenerateFutureLatentsFn | None = None,
        decode_future_latents: DecodeFutureLatentsFn | None = None,
        metadata: dict[str, Any] | None = None,
        mesh: jax.sharding.Mesh | None = None,
        batch_size: int | None = None,
        identical_observation_group_size: int = 1,
        value_only: bool = False,
        encode_prompt_tokens: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ):
        """Initialize the MotPolicy.

        Args:
            model: The joint video+action model to sample actions from.
            rng: Random number generator key.
            transforms: Input data transformations to apply before inference. Must
                produce the observation batch keys ("observation_video",
                "text_embeddings", "text_embeddings_mask", and "state").
            action_transforms: Transform model-space actions into native action space.
            sample_kwargs: Additional keyword arguments for `sample_actions`
                (e.g. classifier_free_guidance_scale, num_steps).
            video_sample_kwargs: Additional keyword arguments for `generate_future_latents`
                (the video-generation stage under `expert_video_conditioning="dataset_t0"`),
                independent of `sample_kwargs`. Only consumed when that stage is built, i.e. under
                `dataset_t0` or with `enable_diagnostic_future_generation`; a non-empty dict
                otherwise raises, since it would be silently ignored.
            generate_future_latents: Optional externally restored full-video generator for a
                partial-depth action checkpoint that cannot generate its own futures. When given,
                the model's own `generate_future_latents` is never called and `video_sample_kwargs`
                must be baked into this function instead.
            decode_future_latents: Decoder paired with `generate_future_latents`.
            metadata: Additional metadata to store with the policy.
            mesh: Mesh to install while tracing/running `sample_actions` (its
                maxdiffusion internals emit sharding constraints that need an
                active mesh even on one device). Defaults to a single-device mesh
                (`policy.make_single_device_mesh()`) — batch-size-1 serving cannot
                shard across devices, so multi-device setups must pass an explicit mesh.
            batch_size: Optional compiled model-row batch size. Smaller requests are padded and
                sliced back, as `Policy` does.
            identical_observation_group_size: Rows per group of identical observations in a
                batched `sample_actions` call, for models that compute observation conditioning
                once per group (`cache_observation_conditioning`). Must agree with any
                `identical_observation_group_size` inside `sample_kwargs`/`video_sample_kwargs`;
                batched calls verify that every group really holds one observation.
            value_only: The model generates no actions and only scores (future, chunk) pairs, e.g. a
                value-expert critic. Every action-sampling entry point then raises, and the model must
                carry a value head.
            encode_prompt_tokens: For requests whose prompts the server encodes: maps a batch holding the packed
                prompt tokens (`text_token_ids` and `latent_text_masks`, one row) to one with their
                `text_embeddings` (`OnlineLtxTextEncoder.attach_packed_text_embeddings`). It runs on each
                request's transformed inputs, before the model batch is built and outside the serving mesh, so the
                input transforms must leave `text_token_ids` where the model batch needs `text_embeddings`.

        Raises:
            ValueError: If the input transforms build each latent's prompt from a `prompt_schedule` (a
                `ScheduledLatentPrompts` among them) and `metadata` publishes no `prompt_schedule_protocol`, or the
                reverse: a client plans its prompts from the metadata, so the two must agree.
        """
        builds_prompts_from_schedule = _has_scheduled_latent_prompts(transforms)
        publishes_schedule_protocol = "prompt_schedule_protocol" in (metadata or {})
        if builds_prompts_from_schedule and not publishes_schedule_protocol:
            raise ValueError(
                "The input transforms build each latent's prompt from the request's prompt_schedule, but the policy's "
                "metadata publishes no prompt_schedule_protocol, so no client would know to send one."
            )
        if publishes_schedule_protocol and not builds_prompts_from_schedule:
            raise ValueError(
                "The policy's metadata publishes a prompt_schedule_protocol, but its input transforms have no "
                "ScheduledLatentPrompts to build the latents' prompts from a prompt_schedule."
            )
        super().__init__(
            model,
            rng=rng,
            transforms=transforms,
            action_transforms=action_transforms,
            sample_kwargs=sample_kwargs,
            metadata=metadata,
            mesh=mesh if mesh is not None else _policy.make_single_device_mesh(),
            batch_size=batch_size,
        )
        if value_only and getattr(model, "value_function", None) is None:
            raise ValueError("value_only=True requires a model with a value head to score candidates with.")
        self._value_only = value_only
        self._builds_prompts_from_schedule = builds_prompts_from_schedule
        self._encode_prompt_tokens = encode_prompt_tokens
        self._seed_rng = self._rng
        self._diagnostic_seed_rng = jax.random.fold_in(self._seed_rng, 0xD1A6)
        self._diagnostic_rng = self._diagnostic_seed_rng
        group_sizes = {
            identical_observation_group_size,
            (sample_kwargs or {}).get("identical_observation_group_size", 1),
            (video_sample_kwargs or {}).get("identical_observation_group_size", 1),
        }
        if any(type(size) is not int or size < 1 for size in group_sizes):
            raise ValueError(f"Identical-observation group sizes must be positive ints, got {group_sizes}.")
        shared_group_sizes = group_sizes - {1}
        if len(shared_group_sizes) > 1:
            raise ValueError("Action and video conditioning must use the same observation-sharing groups.")
        self._identical_observation_group_size = max(group_sizes)
        self._data_parallel_width = _sharding.data_parallel_width(self._mesh)

        model_config = getattr(model, "config", None)
        guidance_scale = (video_sample_kwargs or {}).get(
            "classifier_free_guidance_scale", getattr(model_config, "classifier_free_guidance_scale", 0.0)
        )
        self._video_rows_per_candidate = 1 + int((guidance_scale or 0.0) > 0.0)
        # Models without this field (e.g. test doubles) default to "none", the single-stage path.
        self._expert_video_conditioning = getattr(model_config, "expert_video_conditioning", "none")
        self._enable_diagnostic_future_generation = enable_diagnostic_future_generation
        self._num_latent_text_slots = getattr(model_config, "num_latent_text_slots", None)
        expert_history = getattr(model_config, "expert_history", None)
        state_history = None if expert_history is None else expert_history.state
        self._state_history_lag_seconds = None if state_history is None else tuple(state_history.lag_seconds)

        # Truthiness, not `is not None`: an empty dict is what a caller's null-defaulted config
        # knobs collapse to when unset, and that must stay a no-op rather than hard-error on every
        # non-dataset_t0 checkpoint served through the same call site.
        if video_sample_kwargs and not self.policy_uses_generated_future and not enable_diagnostic_future_generation:
            raise ValueError(
                "video_sample_kwargs is only consumed by the video-generation stage under "
                f"expert_video_conditioning='dataset_t0'; got expert_video_conditioning="
                f"{self._expert_video_conditioning!r}, where it would be silently ignored."
            )

        # `sample_kwargs`/`video_sample_kwargs` are baked in via closure rather than traced: they
        # steer Python-level control flow (inference-schedule length, cond/uncond batching).
        graphdef = self._graphdef
        state = self._frozen_state
        static_sample_kwargs = dict(sample_kwargs or {})
        # Stage outputs come back fully replicated so the host can read them even when the mesh
        # spans several processes (a multi-host TPU slice); the model still spreads its work over
        # the batch axis internally.
        replicated_sharding = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())

        @functools.partial(jax.jit, out_shardings=replicated_sharding)
        def sample_actions(
            frozen_state: nnx.State,
            sample_rng: at.KeyArrayLike,
            transition: _base_vf.Transition,
            future_video_latents: at.Float[jax.Array, "b c t h w"] | None = None,
            noise: at.Float[jax.Array, "b ah ad"] | None = None,
            serving_cache: Any | None = None,
        ) -> _model.Actions:
            merged_model = nnx.merge(graphdef, frozen_state)
            call_kwargs = dict(static_sample_kwargs)
            if noise is not None:
                call_kwargs["noise"] = noise
            if serving_cache is not None:
                call_kwargs["serving_cache"] = serving_cache
            return merged_model.sample_actions(
                sample_rng, transition, future_video_latents=future_video_latents, **call_kwargs
            )

        self._sample_actions = functools.partial(sample_actions, state)
        # `Policy.sample_actions` drives this hook, which adds the video-generation stage in front
        # of the action-sampling closure. The hook can only return `Actions`, so it keeps the
        # latents of the batch it just conditioned for `sample_actions` to pair with the actions.
        self._sample_model_actions = self._sample_model_actions_with_generated_future
        self._last_batch_future_video_latents: jax.Array | None = None

        # Configs with a value head (a clean value expert reading the same observation, future
        # and chunk as the flow expert) can score a sampled chunk; flow-only configs cannot.
        self._compute_value = None
        self._compute_candidate_values = None
        self._sample_actions_and_values = None
        if getattr(model, "value_function", None) is not None:

            @functools.partial(jax.jit, out_shardings=replicated_sharding)
            def compute_value(
                frozen_state: nnx.State,
                observation: _model.Observation,
                action: at.Float[jax.Array, "b ah ad"],
                future_video_latents: at.Float[jax.Array, "b c t h w"] | None,
            ) -> at.Float[jax.Array, "*b"]:
                merged_model = nnx.merge(graphdef, frozen_state)
                return merged_model.compute_value(observation, action, future_video_latents=future_video_latents)

            self._compute_value = functools.partial(compute_value, state)

            # Scores a whole candidate batch as one program. The serving cache, when present, supplies the
            # shared observation's K/V so only the candidates' futures and chunks run through the experts.
            @functools.partial(jax.jit, out_shardings=replicated_sharding)
            def compute_candidate_values(
                frozen_state: nnx.State,
                observation: _model.Observation,
                actions: at.Float[jax.Array, "k ah ad"],
                future_video_latents: at.Float[jax.Array, "k c t h w"] | None,
                serving_cache: Any | None,
            ) -> at.Float[jax.Array, " k"]:
                merged_model = nnx.merge(graphdef, frozen_state)
                if serving_cache is None:
                    return merged_model.compute_value(observation, actions, future_video_latents=future_video_latents)
                return merged_model.compute_value(
                    observation, actions, future_video_latents=future_video_latents, serving_cache=serving_cache
                )

            self._compute_candidate_values = functools.partial(compute_candidate_values, state)

            # The model's fused entry point shares backbone conditioning between the experts
            # when a serving cache is available.
            @functools.partial(jax.jit, out_shardings=replicated_sharding)
            def sample_actions_and_values(
                frozen_state: nnx.State,
                sample_rng: at.KeyArrayLike,
                transition: _base_vf.Transition,
                future_video_latents: at.Float[jax.Array, "b c t h w"] | None,
                serving_cache: Any | None,
            ) -> tuple[_model.Actions, at.Float[jax.Array, "*b"]]:
                merged_model = nnx.merge(graphdef, frozen_state)
                if serving_cache is not None:
                    return merged_model.sample_actions_and_values(
                        sample_rng,
                        transition,
                        future_video_latents=future_video_latents,
                        serving_cache=serving_cache,
                        **static_sample_kwargs,
                    )
                sampled = merged_model.sample_actions(
                    sample_rng, transition, future_video_latents=future_video_latents, **static_sample_kwargs
                )
                values = merged_model.compute_value(
                    transition.observation, sampled.actions, future_video_latents=future_video_latents
                )
                return sampled, values

            self._sample_actions_and_values = functools.partial(sample_actions_and_values, state)

        # Only `dataset_t0` needs a generated future: `none` passes no video tokens and
        # `noise_tmax` samples its conditioning noise inside `sample_actions` itself.
        self._generate_future_latents = generate_future_latents
        self._decode_future_latents = decode_future_latents
        # Built only for the served model itself (not an injected future generator): the
        # per-request observation cache and the stages that read it.
        self._prepare_serving_cache: Callable[..., Any] | None = None
        self._candidate_future_generator: Callable[[int], CandidateFutureGeneratorFn] | None = None
        self._decode_future_latents_from_cache: (
            Callable[
                [at.Float[jax.Array, "b c latent_frames latent_height latent_width"], Any],
                at.UInt8[np.ndarray, "b frames height width 3"],
            ]
            | None
        ) = None
        if self._generate_future_latents is None and (
            self.policy_uses_generated_future or enable_diagnostic_future_generation
        ):
            static_video_sample_kwargs = dict(video_sample_kwargs or {})

            @functools.partial(jax.jit, out_shardings=replicated_sharding)
            def generate_future_latents(
                frozen_state: nnx.State, video_rng: at.KeyArrayLike, observation: _model.Observation
            ) -> at.Float[jax.Array, "b c t h w"]:
                merged_model = nnx.merge(graphdef, frozen_state)
                return merged_model.generate_future_latents(observation, rng=video_rng, **static_video_sample_kwargs)

            self._generate_future_latents = functools.partial(generate_future_latents, state)

            # Candidate batches share one observation: `prepare_observation` encodes it and caches its
            # backbone K/V once (the serving cache), and every stage of the round reads that cache.
            supports_shared_observation = bool(getattr(model, "supports_cached_video_generation", lambda: False)())
            # A value-only policy's cache would only serve its value scoring, which some value heads cannot read.
            if value_only and not getattr(model, "supports_cached_value_scoring", lambda: True)():
                supports_shared_observation = False
            if supports_shared_observation:

                @functools.partial(jax.jit, out_shardings=replicated_sharding, static_argnames="experts_only")
                def prepare_serving_cache(
                    frozen_state: nnx.State,
                    observation: _model.Observation,
                    observation_latents: jax.Array | None,
                    *,
                    experts_only: bool,
                ) -> Any:
                    merged_model = nnx.merge(graphdef, frozen_state)
                    return merged_model.prepare_serving_cache(
                        observation,
                        classifier_free_guidance_scale=static_video_sample_kwargs.get("classifier_free_guidance_scale"),
                        experts_only=experts_only,
                        observation_latents=observation_latents,
                    )

                self._prepare_serving_cache = functools.partial(prepare_serving_cache, state)

                # Cache the JIT closure per padded candidate count; each count fixes the sharing group size.
                @functools.cache
                def candidate_future_generator(num_candidates: int) -> CandidateFutureGeneratorFn:
                    shared_kwargs = {
                        **static_video_sample_kwargs,
                        "cache_observation_conditioning": True,
                        "identical_observation_group_size": num_candidates,
                    }

                    @functools.partial(jax.jit, out_shardings=replicated_sharding)
                    def generate_shared(
                        frozen_state: nnx.State,
                        video_rng: at.KeyArrayLike,
                        observation: _model.Observation,
                        serving_cache: Any,
                    ) -> at.Float[jax.Array, "b c t h w"]:
                        merged_model = nnx.merge(graphdef, frozen_state)
                        return merged_model.generate_future_latents(
                            observation, rng=video_rng, serving_cache=serving_cache, **shared_kwargs
                        )

                    return functools.partial(generate_shared, state)

                self._candidate_future_generator = candidate_future_generator

            @functools.partial(jax.jit, out_shardings=replicated_sharding)
            def decode_future_frames(
                frozen_state: nnx.State,
                future_latents: at.Float[jax.Array, "b c latent_frames latent_height latent_width"],
                observation_video: at.Float[jax.Array, "1 3 observation_frames height width"] | None,
                serving_cache: Any | None,
            ) -> at.UInt8[jax.Array, "b frames height width 3"]:
                merged_model = nnx.merge(graphdef, frozen_state)
                if serving_cache is not None:
                    return merged_model.decode_future_frames_uint8(
                        future_latents, observation_latents=serving_cache.observation_latents
                    )
                return merged_model.decode_future_frames_uint8(future_latents, observation_video)

            def decode_future_latents(
                future_latents: at.Float[jax.Array, "b c latent_frames latent_height latent_width"],
                observation: _model.Observation,
            ) -> at.UInt8[np.ndarray, "b frames height width 3"]:
                return np.asarray(decode_future_frames(state, future_latents, observation.observation_video, None))

            def decode_future_latents_from_cache(
                future_latents: at.Float[jax.Array, "b c latent_frames latent_height latent_width"], serving_cache: Any
            ) -> at.UInt8[np.ndarray, "b frames height width 3"]:
                return np.asarray(decode_future_frames(state, future_latents, None, serving_cache))

            self._decode_future_latents = decode_future_latents
            self._decode_future_latents_from_cache = decode_future_latents_from_cache

        if self.policy_uses_generated_future and self._generate_future_latents is None:
            raise ValueError("expert_video_conditioning='dataset_t0' requires a future-latent generator.")
        if self._decode_future_latents is not None and self._generate_future_latents is None:
            raise ValueError("decode_future_latents requires generate_future_latents.")

    @property
    def policy_uses_generated_future(self) -> bool:
        """Whether action sampling conditions on a generated future (`expert_video_conditioning="dataset_t0"`)."""
        return self._expert_video_conditioning == "dataset_t0"

    @property
    def can_generate_future(self) -> bool:
        return self._generate_future_latents is not None

    @property
    def encode_prompt_tokens(self) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
        """The step that encodes a request's packed prompt tokens into text features, if the server builds prompts."""
        return self._encode_prompt_tokens

    @property
    def can_sample_actions(self) -> bool:
        """Whether the served model samples action chunks (False for a value-only critic)."""
        return not self._value_only

    def _require_action_sampling(self, operation: str) -> None:
        if self._value_only:
            raise ValueError(
                f"{operation} is unavailable: this policy is value-only, it scores candidates but samples no actions."
            )

    @property
    def can_compute_value(self) -> bool:
        """Whether the served model carries a value head that scores (future, chunk) pairs."""
        return self._compute_value is not None

    # =============================================================================
    # Batched sampling, built on `Policy`'s path
    # =============================================================================

    def _assert_identical_observation_groups(self, batched_observation: _model.Observation) -> None:
        group_size = self._identical_observation_group_size
        model_batch_size = batched_observation.state.shape[0]
        if model_batch_size % group_size:
            raise ValueError("Model batch does not contain complete identical-observation groups.")
        if group_size == 1:
            return
        for leaf in jax.tree.leaves(batched_observation):
            rows = np.asarray(leaf)
            grouped = rows.reshape(model_batch_size // group_size, group_size, *rows.shape[1:])
            if not np.array_equal(grouped, np.broadcast_to(grouped[:, :1], grouped.shape)):
                raise ValueError("Conditioning sharing cannot mix different observations or instructions.")

    def _sample_model_actions_with_generated_future(
        self,
        sample_rng: at.KeyArrayLike,
        transition: _base_vf.Transition,
        noise: at.Float[jax.Array, "b ah ad"] | None,
    ) -> _model.Actions:
        self._assert_identical_observation_groups(transition.observation)
        future_video_latents = None
        if self.policy_uses_generated_future:
            assert self._generate_future_latents is not None
            sample_rng, video_rng = jax.random.split(sample_rng)
            future_video_latents = self._generate_future_latents(video_rng, transition.observation)
        self._last_batch_future_video_latents = future_video_latents
        return self._sample_actions(sample_rng, transition, future_video_latents, noise)

    @override
    def _prepare_transition(self, observation: dict[str, Any]) -> tuple[_base_vf.Transition, dict[str, np.ndarray]]:
        self.check_prompt_path(observation)
        inputs = self._encode_request_prompts(self._input_transform(jax.tree.map(lambda value: value, observation)))
        if "observation_history_video" in inputs:
            history = np.asarray(inputs["observation_history_video"])
            current = np.asarray(inputs["observation_video"])
            if history.ndim != 4 or history.shape[0] != 3:
                raise ValueError(f"observation_history_video must be [3, T, H, W], got {history.shape}.")
            inputs["observation_video"] = np.concatenate([history.astype(current.dtype), current], axis=1)
        self._check_latent_text_inputs(inputs)
        state_history_batch_keys(inputs, self._state_history_lag_seconds)
        action_history, action_history_is_pad = _action_history_arrays(inputs)
        transition = _base_vf.Transition(
            observation=_model.Observation.from_dict(inputs),
            action_history=action_history,
            action_history_is_pad=action_history_is_pad,
        )
        # The model reads gripper poses, but the output transform adds deltas to measured joint angles.
        references = {}
        key = _yam_inputs.CHUNK_DELTA_REFERENCE_KEY
        if key in inputs:
            references[key] = np.array(inputs[key], dtype=np.float32)
        return transition, references

    @override
    def sample_actions(
        self,
        observations: Sequence[dict[str, Any]],
        *,
        rng: at.KeyArrayLike | None = None,
        noise: at.Float[np.ndarray, "b ah ad"] | None = None,
    ) -> _policy.SampledActions:
        """Sample one native action chunk per observation, generating one future per row under `dataset_t0`."""
        self._require_action_sampling("sample_actions")
        sampled = super().sample_actions(observations, rng=rng, noise=noise)
        future_video_latents = self._last_batch_future_video_latents
        if future_video_latents is None:
            return sampled
        return dataclasses.replace(sampled, future_video_latents=np.asarray(future_video_latents)[: len(observations)])

    # =============================================================================
    # Single-request serving, exposed stage by stage
    # =============================================================================

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        self._require_action_sampling("infer")
        diagnostics = self.infer_with_diagnostics(obs, decode_future=False)
        return outputs_from_diagnostics(diagnostics)

    def prepare_observation(
        self,
        obs: dict,
        *,
        experts_only: bool = False,
        observation_latents: jax.Array | None = None,
        timing: dict[str, float] | None = None,
    ) -> PreparedObservation:
        """Run the input transforms and batch the result for the model.

        `experts_only` builds a serving cache for the action and value experts alone, for an observation whose
        experts read other prompts than the round's video generation; it cannot generate video.
        `observation_latents`, the serving cache latents of an observation with the same frames, skips their VAE
        encode. `timing`, when given, receives the milliseconds of each stage: `input_transform_ms` (which includes
        `prompt_encode_ms`, the server's text encoder) and `serving_cache_ms`.
        """
        started = time.monotonic()
        prepared = self._transform_observation(obs, timing=timing)
        cache_started = time.monotonic()
        serving_cache = self._build_serving_cache(
            prepared.generation_observation, experts_only=experts_only, observation_latents=observation_latents
        )
        if timing is not None:
            timing["input_transform_ms"] = (cache_started - started) * 1000
            timing["serving_cache_ms"] = (time.monotonic() - cache_started) * 1000
        return dataclasses.replace(prepared, serving_cache=serving_cache)

    def prepare_observations(self, observations: Sequence[dict]) -> PreparedObservations:
        """Run the input transforms on each request and build one serving cache for all of them."""
        if not observations:
            raise ValueError("prepare_observations needs at least one observation.")
        members = tuple(self._transform_observation(obs) for obs in observations)
        generation_observation = jax.tree.map(
            lambda *rows: jnp.concatenate(rows, axis=0), *(member.generation_observation for member in members)
        )
        return PreparedObservations(
            members=members,
            generation_observation=generation_observation,
            serving_cache=self._build_serving_cache(generation_observation),
        )

    def _build_serving_cache(
        self,
        generation_observation: _model.Observation,
        *,
        experts_only: bool = False,
        observation_latents: jax.Array | None = None,
    ) -> Any | None:
        """The model's serving cache for every row of `generation_observation`, or None when it builds none."""
        if self._prepare_serving_cache is None:
            return None
        with _sharding.set_mesh(self._mesh):
            serving_cache = self._prepare_serving_cache(
                generation_observation, observation_latents, experts_only=experts_only
            )
            jax.block_until_ready(serving_cache)
        return serving_cache

    def _check_latent_text_inputs(self, inputs: dict[str, Any]) -> None:
        """Require the per-latent prompt keys exactly when the model reads them.

        The video model's cross-attention gives each latent the prompt of its own slot; a model that reads none must
        not be handed them, and one that does must be, because without them every latent would silently read the
        request's single prompt. Only video generation reads the slots: the experts and the value readout read slot 0,
        the request's own prompt, whatever the prediction latents read.
        """
        if self._num_latent_text_slots is None:
            present = [key for key in LATENT_TEXT_KEYS if key in inputs]
            if present:
                raise ValueError(
                    f"The input transforms produced {present}, but the model reads one prompt per request "
                    "(num_latent_text_slots is None)."
                )
            return
        missing = [key for key in LATENT_TEXT_KEYS if key not in inputs]
        if missing:
            raise ValueError(
                f"The model reads per-latent prompts (num_latent_text_slots={self._num_latent_text_slots}), so the "
                f"input transforms must produce {list(LATENT_TEXT_KEYS)}; missing {missing}. "
                f"Available keys: {sorted(inputs)}"
            )

    def _encode_request_prompts(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """`inputs` with the packed prompt tokens the input transforms left encoded into `text_embeddings`.

        It runs on the one unbatched request, outside `set_mesh`: the encoder shards its weights over a mesh of its
        own (`ltx_text_encoder.serving_text_mesh`) and `set_mesh` forbids nesting. The features return as host
        arrays, so the model's jitted calls never receive an array committed to the encoder's mesh. Without an
        encoder, `inputs` come back as they are.
        """
        if self._encode_prompt_tokens is None:
            return inputs
        token_keys = (_text_embedding_lookup.TEXT_TOKEN_IDS_KEY, _text_embedding_lookup.LATENT_TEXT_MASKS_KEY)
        if missing := [key for key in token_keys if key not in inputs]:
            raise ValueError(
                "The policy encodes the request's packed prompts, so the input transforms must produce "
                f"{list(token_keys)}; missing {missing}. Available keys: {sorted(inputs)}"
            )
        encoded = self._encode_prompt_tokens({key: np.asarray(inputs[key])[np.newaxis] for key in token_keys})
        features = np.asarray(encoded[_text_embedding_lookup.TEXT_EMBEDDINGS_KEY])
        remaining = {key: value for key, value in inputs.items() if key != _text_embedding_lookup.TEXT_TOKEN_IDS_KEY}
        return {**remaining, _text_embedding_lookup.TEXT_EMBEDDINGS_KEY: features[0]}

    def check_prompt_path(self, request: Mapping[str, Any]) -> None:
        """Refuse a raw request that gives this server its prompts the way it does not read them.

        Every entry point calls this on the request as the client sent it, before the input transforms, since the
        transforms may drop a key they do not know. See `check_request_prompts` for the rule.
        """
        check_request_prompts(request, builds_prompts_from_schedule=self._builds_prompts_from_schedule)

    def _transform_observation(self, obs: dict, *, timing: dict[str, float] | None = None) -> PreparedObservation:
        self.check_prompt_path(obs)
        # Make a copy since transformations may modify the inputs in place.
        inputs = self._input_transform(jax.tree.map(lambda x: x, obs))
        encode_started = time.monotonic()
        inputs = self._encode_request_prompts(inputs)
        if timing is not None:
            timing["prompt_encode_ms"] = (time.monotonic() - encode_started) * 1000

        missing_keys = [key for key in _OBSERVATION_BATCH_KEYS if key not in inputs]
        if missing_keys:
            raise ValueError(
                f"Input transforms must produce {list(_OBSERVATION_BATCH_KEYS)} for the joint model; "
                f"missing {missing_keys}. "
                f"Available keys: {sorted(inputs)}"
            )

        observation_video = immutable_array(np.asarray(inputs["observation_video"], dtype=np.float32))
        observation_history_video = None
        if "observation_history_video" in inputs:
            observation_history_video = immutable_array(np.asarray(inputs["observation_history_video"]))
            if observation_history_video.ndim != 4 or observation_history_video.shape[0] != 3:
                raise ValueError(
                    f"observation_history_video must be [3, T, H, W], got {observation_history_video.shape}."
                )
        self._check_latent_text_inputs(inputs)
        batch_keys = (
            *_OBSERVATION_BATCH_KEYS,
            *(LATENT_TEXT_KEYS if self._num_latent_text_slots is not None else ()),
            *state_history_batch_keys(inputs, self._state_history_lag_seconds),
        )
        batched = {key: jnp.asarray(inputs[key])[jnp.newaxis, ...] for key in batch_keys}
        observation = _model.Observation.from_dict(batched)
        action_history, action_history_is_pad = _action_history_arrays(inputs)
        if action_history is not None:
            action_history = action_history[jnp.newaxis, ...]
            action_history_is_pad = action_history_is_pad[jnp.newaxis, ...]
        return PreparedObservation(
            inputs=inputs,
            observation=observation,
            observation_video=observation_video,
            observation_history_video=observation_history_video,
            action_history=action_history,
            action_history_is_pad=action_history_is_pad,
        )

    def _next_video_rng(self, *, diagnostic: bool) -> at.KeyArrayLike:
        """Check generation is available before consuming a key from the policy or display-only stream."""
        if self._generate_future_latents is None:
            raise RuntimeError(
                "This policy has no video-generation stage: it is only built under "
                "expert_video_conditioning='dataset_t0' or enable_diagnostic_future_generation=True."
            )
        if diagnostic:
            self._diagnostic_rng, video_rng = jax.random.split(self._diagnostic_rng)
        else:
            self._rng, video_rng = jax.random.split(self._rng)
        return video_rng

    def generate_future(
        self, prepared: PreparedObservation, *, diagnostic: bool = False
    ) -> at.Float[jax.Array, "1 c t h w"]:
        """Sample one future's latents for `prepared`, blocking until ready.

        `diagnostic=True` draws from the diagnostics rng stream instead of the policy's own, so
        a future generated only for display (under a non-`dataset_t0` model) leaves the action
        sampling stream — and therefore the sampled actions — bit-identical to a run without it.
        """
        video_rng = self._next_video_rng(diagnostic=diagnostic)
        with _sharding.set_mesh(self._mesh):
            future_video_latents = self._generate_future_latents(video_rng, prepared.generation_observation)
            # jax.jit dispatch returns as soon as the call is enqueued, not once the device
            # finishes computing it; without blocking here a caller's timer would measure dispatch
            # latency, and the real compute would land — unmeasured — on whatever forces the
            # first host sync (the actions closure, or a later np.asarray).
            jax.block_until_ready(future_video_latents)
        return future_video_latents

    def decode_future(
        self,
        prepared: PreparedObservation,
        future_video_latents: at.Float[jax.Array, "1 c latent_frames latent_height latent_width"],
    ) -> at.UInt8[np.ndarray, "frames height width 3"]:
        """Decode latents generated for `prepared` to pixels."""
        return self._decode_batched_future(
            future_video_latents, prepared.generation_observation, serving_cache=prepared.serving_cache
        )

    def sample_actions_from_future(
        self, prepared: PreparedObservation, future_video_latents: at.Float[jax.Array, "1 c t h w"] | None
    ) -> tuple[
        dict[str, at.Float[np.ndarray, "ah native_ad"] | at.Float[np.ndarray, " state_dim"]],
        at.Float[np.ndarray, "1 ah ad"],
    ]:
        """Sample one action chunk for `prepared`, conditioned on `future_video_latents` under `dataset_t0`.

        Returns the action-transformed outputs (`actions`, plus `state` when the inputs carried
        one) and the model-space chunk it was transformed from. Under any other conditioning mode
        the latents are ignored, exactly as `infer` ignores a diagnostic future; under `dataset_t0`
        they are required.
        """
        self._require_action_sampling("sample_actions_from_future")
        if self.policy_uses_generated_future and future_video_latents is None:
            raise ValueError("expert_video_conditioning='dataset_t0' needs generated future latents to sample actions.")
        action_future_video_latents = future_video_latents if self.policy_uses_generated_future else None
        self._rng, sample_rng = jax.random.split(self._rng)
        with _sharding.set_mesh(self._mesh):
            sampled_actions = self._sample_actions(
                sample_rng, prepared.transition, action_future_video_latents, serving_cache=prepared.serving_cache
            )
            jax.block_until_ready(sampled_actions)

        outputs = {
            # Cast out of any bf16 compute dtype before the numpy-side
            # unnormalize/reorder output transforms.
            "actions": np.asarray(sampled_actions.actions[0, ...], dtype=np.float32),
            **_action_references(prepared.inputs),
        }
        outputs = self._action_transform(outputs)
        return outputs, np.asarray(sampled_actions.actions, dtype=np.float32)

    # =============================================================================
    # Candidate batches: several futures and chunks per observation, as single programs
    # =============================================================================

    def _padded_candidate_count(self, num_candidates: int, rows_per_candidate: int, num_observations: int = 1) -> int:
        """Smallest per-observation candidate count >= `num_candidates` that fills the data-parallel shards evenly.

        Each candidate takes `rows_per_candidate` model rows (two under classifier-free guidance), so
        `count * rows_per_candidate * num_observations` must be a multiple of the data-parallel width.
        """
        step = self._data_parallel_width // math.gcd(rows_per_candidate * num_observations, self._data_parallel_width)
        return _sharding.rows_padded_to_multiple(num_candidates, step)

    @staticmethod
    def _tiled_observation(
        prepared: PreparedObservation | PreparedObservations, candidates_per_observation: int
    ) -> _model.Observation:
        """`prepared.generation_observation` with each observation row repeated once per candidate.

        Observation `i` owns the consecutive batch rows `[i * c, (i + 1) * c)` for
        `c = candidates_per_observation`, the grouping the serving cache and
        `identical_observation_group_size` expect (the model adds classifier-free guidance rows itself).
        """
        if candidates_per_observation < 1:
            raise ValueError(f"candidates_per_observation must be >= 1, got {candidates_per_observation}.")
        return jax.tree.map(
            lambda leaf: jnp.repeat(leaf, candidates_per_observation, axis=0), prepared.generation_observation
        )

    @classmethod
    def _tiled_transition(
        cls, prepared: PreparedObservation | PreparedObservations, candidates_per_observation: int
    ) -> _base_vf.Transition:
        """The model's transition for `_tiled_observation`, with each observation's action history in the same rows.

        Every member of a batched round must carry an action history, or none does.
        """
        members = prepared.members if isinstance(prepared, PreparedObservations) else (prepared,)
        observation = cls._tiled_observation(prepared, candidates_per_observation)
        if all(member.action_history is None for member in members):
            return _base_vf.Transition(observation=observation)
        if any(member.action_history is None for member in members):
            raise ValueError("Every request of a batched round must carry an action history, or none may.")

        def tiled(rows: list[jax.Array]) -> jax.Array:
            return jnp.repeat(jnp.concatenate(rows, axis=0), candidates_per_observation, axis=0)

        return _base_vf.Transition(
            observation=observation,
            action_history=tiled([member.action_history for member in members]),
            action_history_is_pad=tiled([member.action_history_is_pad for member in members]),
        )

    def generate_candidate_futures(
        self, prepared: PreparedObservation, num_candidates: int, *, diagnostic: bool = False
    ) -> at.Float[jax.Array, "k c t h w"]:
        """Sample `num_candidates` independent futures for `prepared` in one batched generation call.

        Each batch row draws its own noise. Candidate counts are padded to fill the mesh batch
        axis, and requests with the same padded count reuse the compiled generation shape.
        """
        return self._generate_candidates(prepared, num_candidates, diagnostic=diagnostic)

    def _generate_candidates(
        self, prepared: PreparedObservation | PreparedObservations, num_candidates: int, *, diagnostic: bool
    ) -> jax.Array:
        """Generate once, then trim each observation's own padded group."""
        batched = isinstance(prepared, PreparedObservations)
        num_observations = len(prepared) if batched else 1
        video_rng = self._next_video_rng(diagnostic=diagnostic)
        padded_candidates = self._padded_candidate_count(
            num_candidates, self._video_rows_per_candidate, num_observations
        )
        with _sharding.set_mesh(self._mesh):
            tiled_observation = self._tiled_observation(prepared, padded_candidates)
            if self._candidate_future_generator is None:
                future_video_latents = self._generate_future_latents(video_rng, tiled_observation)
            else:
                future_video_latents = self._candidate_future_generator(padded_candidates)(
                    video_rng, tiled_observation, prepared.serving_cache
                )
            if batched:
                future_video_latents = future_video_latents.reshape(
                    (num_observations, padded_candidates, *future_video_latents.shape[1:])
                )[:, :num_candidates]
            else:
                future_video_latents = future_video_latents[:num_candidates]
            jax.block_until_ready(future_video_latents)
        return future_video_latents

    def sample_candidate_actions(
        self, prepared: PreparedObservation, future_video_latents: at.Float[jax.Array, "k c t h w"]
    ) -> tuple[
        _CandidateOutputs,
        at.Float[np.ndarray, "k ah ad"],
    ]:
        """One action chunk per candidate future, sampled as a single batch.

        Returns the per-candidate action-transformed outputs (`actions`, plus `state` when the
        inputs carried one) and the model-space chunks they came from. Under `dataset_t0` chunk k
        conditions on future k; otherwise the futures are ignored, as in `sample_actions_from_future`.
        """
        self._require_action_sampling("sample_candidate_actions")
        outputs, actions, _ = self._sample_candidates(prepared, future_video_latents, score=False)
        return outputs, actions

    def sample_candidate_actions_and_values(
        self, prepared: PreparedObservation, future_video_latents: at.Float[jax.Array, "k c t h w"]
    ) -> tuple[
        _CandidateOutputs,
        at.Float[np.ndarray, "k ah ad"],
        at.Float[np.ndarray, " k"],
    ]:
        """Sample and score each candidate in one compiled call.

        Returns native outputs, model-space chunks, and one value per candidate. A serving cache
        lets the model share observation and future conditioning between the action and value experts.
        """
        self._require_action_sampling("sample_candidate_actions_and_values")
        if self._sample_actions_and_values is None:
            raise ValueError("sample_candidate_actions_and_values requires a served model with a value head.")
        if self._expert_video_conditioning == "noise_tmax":
            raise ValueError("Candidate values are not supported under expert_video_conditioning='noise_tmax'.")
        outputs, actions, values = self._sample_candidates(prepared, future_video_latents, score=True)
        assert values is not None
        return outputs, actions, values

    def _sample_candidates(
        self, prepared: PreparedObservation, future_video_latents: jax.Array, *, score: bool
    ) -> tuple[_CandidateOutputs, np.ndarray, np.ndarray | None]:
        num_candidates = int(future_video_latents.shape[0])
        self._rng, sample_rng = jax.random.split(self._rng)
        padded_candidates = self._padded_candidate_count(num_candidates, 1)
        with _sharding.set_mesh(self._mesh):
            transition = self._tiled_transition(prepared, padded_candidates)
            latents = None
            if self.policy_uses_generated_future:
                latents = _sharding.repeat_rows_to_count(future_video_latents, padded_candidates)
            sampled, values = self._sample_candidate_rows(
                sample_rng, transition, latents, prepared.serving_cache, score=score
            )
            sampled = jax.tree.map(lambda leaf: leaf[:num_candidates], sampled)
            if values is None:
                jax.block_until_ready(sampled)
            else:
                values = values[:num_candidates]
                jax.block_until_ready((sampled, values))
        actions = np.asarray(sampled.actions, dtype=np.float32)
        outputs = self._candidate_outputs(prepared, actions, num_candidates)
        scores = None if values is None else np.asarray(values, dtype=np.float32).reshape(num_candidates)
        return outputs, actions, scores

    def _sample_candidate_rows(
        self,
        rng: at.KeyArrayLike,
        transition: _base_vf.Transition,
        latents: jax.Array | None,
        serving_cache: Any,
        *,
        score: bool,
    ) -> tuple[_model.Actions, jax.Array | None]:
        """Run one compiled program on the padded rows, fusing value scoring only when requested."""
        if score:
            assert self._sample_actions_and_values is not None
            return self._sample_actions_and_values(rng, transition, latents, serving_cache)
        return self._sample_actions(rng, transition, latents, serving_cache=serving_cache), None

    # =============================================================================
    # Batched rounds: several observations' candidates as single programs
    # =============================================================================

    def generate_candidate_futures_for_all(
        self, prepared: PreparedObservations, num_candidates: int
    ) -> at.Float[jax.Array, "observations k c t h w"]:
        """`num_candidates` independent futures for every observation of `prepared`, in one generation call.

        A model without a serving cache (see `supports_cached_video_generation`) runs its whole backbone for every row.
        """
        if self._generate_future_latents is None:
            raise RuntimeError("Batched rounds need a policy with a video-generation stage.")
        return self._generate_candidates(prepared, num_candidates, diagnostic=False)

    def sample_candidate_actions_and_values_for_all(
        self,
        prepared: PreparedObservations,
        future_video_latents: at.Float[jax.Array, "observations k c t h w"],
    ) -> tuple[
        list[_CandidateOutputs],
        at.Float[np.ndarray, "observations k ah ad"],
        at.Float[np.ndarray, "observations k"],
    ]:
        """Sample and score every observation's candidates in one compiled call.

        Returns, per observation, its candidates' native outputs, and the model-space chunks and values
        of all candidates. Candidate k of an observation conditions on its future k.
        """
        self._require_action_sampling("sample_candidate_actions_and_values_for_all")
        if self._sample_actions_and_values is None:
            raise ValueError("Batched rounds need a served model with a value head.")
        outputs, actions, values = self._sample_candidates_for_all(prepared, future_video_latents, score=True)
        assert values is not None
        return outputs, actions, values

    def sample_candidate_actions_for_all(
        self,
        prepared: PreparedObservations,
        future_video_latents: at.Float[jax.Array, "observations k c t h w"],
    ) -> tuple[
        list[_CandidateOutputs],
        at.Float[np.ndarray, "observations k ah ad"],
    ]:
        """Sample every observation's candidates in one compiled call, for a served model that scores none.

        Returns, per observation, its candidates' native outputs, and the model-space chunks of all candidates.
        Candidate k of an observation conditions on its future k. Unlike `sample_candidate_actions_and_values_for_all`
        it needs no value head, so it samples through the plain action program.
        """
        self._require_action_sampling("sample_candidate_actions_for_all")
        outputs, actions, _ = self._sample_candidates_for_all(prepared, future_video_latents, score=False)
        return outputs, actions

    def _sample_candidates_for_all(
        self, prepared: PreparedObservations, future_video_latents: jax.Array, *, score: bool
    ) -> tuple[list[_CandidateOutputs], np.ndarray, np.ndarray | None]:
        if not self.policy_uses_generated_future:
            raise ValueError("Batched rounds require expert_video_conditioning='dataset_t0'.")
        num_observations, num_candidates = (int(size) for size in future_video_latents.shape[:2])
        if num_observations != len(prepared):
            raise ValueError(f"{len(prepared)} observations but futures for {num_observations}.")
        padded_candidates = self._padded_candidate_count(num_candidates, 1, num_observations)
        self._rng, sample_rng = jax.random.split(self._rng)
        with _sharding.set_mesh(self._mesh):
            transition = self._tiled_transition(prepared, padded_candidates)
            action_future_video_latents = jnp.concatenate(
                [_sharding.repeat_rows_to_count(latents, padded_candidates) for latents in future_video_latents], axis=0
            )
            sampled, values = self._sample_candidate_rows(
                sample_rng, transition, action_future_video_latents, prepared.serving_cache, score=score
            )
            model_actions = np.asarray(sampled.actions, dtype=np.float32)
            scores = None if values is None else np.asarray(values, dtype=np.float32)

        # Padding belongs to each observation. Regroup before slicing or later members would get the wrong rows.
        model_actions = model_actions.reshape((num_observations, padded_candidates, *model_actions.shape[1:]))
        model_actions = model_actions[:, :num_candidates]
        outputs = [
            self._candidate_outputs(member, chunks, num_candidates)
            for member, chunks in zip(prepared.members, model_actions, strict=True)
        ]
        if scores is not None:
            scores = scores.reshape((num_observations, padded_candidates))[:, :num_candidates]
        return outputs, model_actions, scores

    def _candidate_outputs(
        self, prepared: PreparedObservation, model_actions: at.Float[np.ndarray, "k ah ad"], num_candidates: int
    ) -> _CandidateOutputs:
        if model_actions.shape[0] != num_candidates:
            raise ValueError(f"Expected {num_candidates} sampled chunks, got {model_actions.shape[0]}.")
        outputs = []
        for chunk in model_actions:
            candidate_outputs = {"actions": np.array(chunk, copy=True), **_action_references(prepared.inputs)}
            outputs.append(self._action_transform(candidate_outputs))
        return outputs

    def decode_candidate_futures(
        self,
        prepared: PreparedObservation,
        future_video_latents: at.Float[jax.Array, "k c latent_frames latent_height latent_width"],
    ) -> at.UInt8[np.ndarray, "k frames height width 3"]:
        """Decode every candidate future of `prepared`, one future per data-parallel shard per VAE call.

        The single observation is passed once (batch 1): the decoder encodes it once (or reads the
        serving cache) and shares the result across the candidates.
        """
        num_candidates = int(future_video_latents.shape[0])
        decoded = decode_futures_in_data_parallel_chunks(
            lambda chunk: self._decode_batched(chunk, prepared.generation_observation, prepared.serving_cache),
            future_video_latents,
            mesh=self._mesh,
        )
        if decoded.ndim != 5 or decoded.shape[0] != num_candidates:
            raise ValueError(f"Decoded futures must have shape [{num_candidates}, t, h, w, 3], got {decoded.shape}.")
        return np.asarray(decoded, dtype=np.uint8)

    def decode_futures_for_members(
        self,
        members: Sequence[PreparedObservation],
        future_video_latents: Sequence[at.Float[jax.Array, "k c latent_frames latent_height latent_width"]],
    ) -> list[at.UInt8[np.ndarray, "k frames height width 3"]]:
        """Decode the candidate futures of each member of a batched round against that member's own observation.

        The members of a batched round hold no serving cache, so each member's decode encodes its conditioning frames
        again (`decode_candidate_futures`).
        """
        if len(members) != len(future_video_latents):
            raise ValueError(f"Got {len(future_video_latents)} members' futures for {len(members)} members.")
        return [
            self.decode_candidate_futures(member, latents)
            for member, latents in zip(members, future_video_latents, strict=True)
        ]

    def compute_value(
        self,
        prepared: PreparedObservation,
        future_video_latents: at.Float[jax.Array, "1 c t h w"] | None,
        model_actions: at.Float[np.ndarray, "1 ah ad"],
    ) -> float:
        """Q(observation, chunk) for one model-space chunk.

        Under `dataset_t0` the value expert conditions on `future_video_latents` exactly as the
        flow expert that produced `model_actions` did, so the score is of the (imagined future,
        chunk) pair; under `none` the latents are ignored. Regression heads return the predicted
        discounted return.
        """
        if self._compute_value is None:
            raise ValueError("compute_value requires a served model with a value head; this config has none.")
        if self._expert_video_conditioning == "noise_tmax":
            raise ValueError("compute_value is not supported under expert_video_conditioning='noise_tmax'.")
        if self.policy_uses_generated_future and future_video_latents is None:
            raise ValueError("expert_video_conditioning='dataset_t0' needs generated future latents to score a chunk.")
        value_future_video_latents = future_video_latents if self.policy_uses_generated_future else None
        actions = jnp.asarray(model_actions, dtype=jnp.float32)
        if actions.ndim != 3 or actions.shape[0] != 1:
            raise ValueError(
                f"model_actions must be one batched chunk [1, action_horizon, action_dim], got {actions.shape}."
            )
        with _sharding.set_mesh(self._mesh):
            value = self._compute_value(prepared.generation_observation, actions, value_future_video_latents)
            value = jax.block_until_ready(value)
        return float(np.asarray(value, dtype=np.float32)[0])

    def candidate_values(
        self,
        prepared: PreparedObservation,
        model_candidate_actions: at.Float[np.ndarray, "candidates action_horizon model_action_dim"],
        future_video_latents: at.Float[
            np.ndarray, "candidates_or_1 latent_channels latent_frames latent_height latent_width"
        ]
        | None,
    ) -> at.Float[np.ndarray, " candidates"]:
        """Score each candidate (future, chunk) pair for `prepared` in one program, one value each.

        `future_video_latents` holds one future per candidate (per-candidate generation) or a single
        future that every candidate shares; `None` is only valid when the value expert conditions on no
        generated future. The candidates are padded to a multiple of the data-parallel width by repeating
        real rows, and the padded scores are dropped. Only under `expert_video_conditioning="dataset_t0"` does a
        request's serving cache, when it has one, feed the shared observation's K/V to the value expert instead of
        re-running the backbone per row.
        """
        if self._compute_candidate_values is None:
            raise ValueError("candidate_values requires a served model with a value head; this config has none.")
        if self._expert_video_conditioning == "noise_tmax":
            raise ValueError("candidate_values is not supported under expert_video_conditioning='noise_tmax'.")
        actions = jnp.asarray(model_candidate_actions, dtype=jnp.float32)
        if actions.ndim != 3:
            raise ValueError(
                f"model_candidate_actions must be [candidates, action_horizon, action_dim], got {actions.shape}."
            )
        num_candidates = actions.shape[0]
        value_future_video_latents = None
        if self.policy_uses_generated_future:
            if future_video_latents is None:
                raise ValueError(
                    "expert_video_conditioning='dataset_t0' needs generated future latents to score candidates."
                )
            value_future_video_latents = jnp.asarray(future_video_latents)
            if value_future_video_latents.shape[0] not in (1, num_candidates):
                raise ValueError(
                    f"{num_candidates} candidate chunks but {value_future_video_latents.shape[0]} candidate futures; "
                    "pass one future per candidate or a single shared future."
                )
        padded_candidates = self._padded_candidate_count(num_candidates, 1)
        serving_cache = prepared.serving_cache if self.policy_uses_generated_future else None
        with _sharding.set_mesh(self._mesh):
            if value_future_video_latents is not None:
                value_future_video_latents = _sharding.repeat_rows_to_count(
                    value_future_video_latents, padded_candidates
                )
            values = self._compute_candidate_values(
                self._tiled_observation(prepared, padded_candidates),
                _sharding.repeat_rows_to_count(actions, padded_candidates),
                value_future_video_latents,
                serving_cache,
            )
            values = jax.block_until_ready(values[:num_candidates])
        return np.asarray(values, dtype=np.float32).reshape(num_candidates)

    def infer_with_diagnostics(self, obs: dict, *, decode_future: bool = True) -> MotPolicyDiagnostics:
        """Run inference while retaining the sampled action and generated future."""
        self._require_action_sampling("infer_with_diagnostics")
        prepared = self.prepare_observation(obs)

        future_video_latents = None
        video_time = None
        start_time = time.monotonic()
        should_generate_future = self.policy_uses_generated_future or (
            self._enable_diagnostic_future_generation and decode_future
        )
        if should_generate_future:
            video_start_time = time.monotonic()
            future_video_latents = self.generate_future(prepared, diagnostic=not self.policy_uses_generated_future)
            video_time = time.monotonic() - video_start_time

        action_start_time = time.monotonic()
        outputs, model_candidate_actions = self.sample_actions_from_future(prepared, future_video_latents)
        action_time = time.monotonic() - action_start_time
        model_time = time.monotonic() - start_time

        policy_timing = {
            "infer_ms": model_time * 1000,
        }
        if video_time is not None:
            policy_timing["video_generation_ms"] = video_time * 1000
            policy_timing["action_generation_ms"] = action_time * 1000

        future_video = None
        if decode_future and future_video_latents is not None:
            future_video = self.decode_future(prepared, future_video_latents)

        selected_actions = immutable_array(outputs["actions"])
        return MotPolicyDiagnostics(
            selected_actions=selected_actions,
            candidate_actions=immutable_array(selected_actions[np.newaxis, ...]),
            model_candidate_actions=immutable_array(model_candidate_actions),
            selected_index=0,
            q_values=None,
            future_video_latents=(None if future_video_latents is None else immutable_array(future_video_latents[0])),
            future_video=None if future_video is None else immutable_array(future_video),
            policy_timing=dict(policy_timing),
            transformed_state=(None if "state" not in outputs else immutable_array(outputs["state"])),
            observation_video=prepared.observation_video,
            observation_history_video=prepared.observation_history_video,
            latent_prompt_echo=latent_prompt_echo(prepared.inputs),
        )

    def _decode_batched(
        self,
        future_video_latents: at.Float[jax.Array, "b c latent_frames latent_height latent_width"],
        observation: _model.Observation,
        serving_cache: Any | None,
    ) -> at.UInt8[np.ndarray, "b frames height width 3"]:
        """Decode a batch of future latents against one observation (batch 1), via the cache when it has one."""
        if self._decode_future_latents is None:
            raise RuntimeError("Generated future latents are present but no decoder was constructed.")
        with _sharding.set_mesh(self._mesh):
            if serving_cache is not None and self._decode_future_latents_from_cache is not None:
                return self._decode_future_latents_from_cache(future_video_latents, serving_cache)
            return self._decode_future_latents(future_video_latents, observation)

    def _decode_batched_future(
        self,
        future_video_latents: at.Float[jax.Array, "1 c latent_frames latent_height latent_width"],
        observation: _model.Observation,
        *,
        serving_cache: Any | None = None,
    ) -> at.UInt8[np.ndarray, "frames height width 3"]:
        """Decode already-batched future latents and strip the batch dim.

        `future_video_latents` and `observation.observation_video` must both carry a leading
        batch dimension of size 1, as they do inside `infer_with_diagnostics`.
        """
        decoded = self._decode_batched(future_video_latents, observation, serving_cache)
        if decoded.ndim != 5 or decoded.shape[0] != 1:
            raise ValueError(f"Decoded future video must have shape [1, t, h, w, 3], got {decoded.shape}.")
        return decoded[0]

    def decode_future_latents(
        self,
        latents: at.Float[np.ndarray, "c latent_frames latent_height latent_width"],
        observation_video: at.Float[np.ndarray, "3 observation_frames height width"],
    ) -> at.UInt8[np.ndarray, "frames height width 3"]:
        """Decode one previously-generated future's latents to pixels, e.g. from a serve-time dump.

        A checkpoint served for action sampling alone carries no VAE decoder, so decoding dumped
        latents offline means re-loading the policy with `enable_diagnostic_future_generation=True`
        from a config with `model.backbone.vae_include_decoder=True`, then calling this against the dumped
        `MotPolicyDiagnostics.future_video_latents` and `.observation_video` arrays.

        Args:
            latents: Generated future latents, batch dim removed. Decoded as float32, the dtype
                the live path hands the decoder, so a float32 dump decodes bit-identically to the
                live path; re-casting to the model's bfloat16 compute dtype changes the decoded
                pixels (up to 11/255 in about a sixth of them on a bfloat16 config).
            observation_video: The float32 composite in `[-1, 1]` the model conditioned on, batch
                dim removed.

        Returns:
            uint8 decoded frames.
        """
        if self._decode_future_latents is None:
            raise RuntimeError(
                "No decoder was constructed for this policy; call create_trained_policy with "
                "enable_diagnostic_future_generation=True and a config whose "
                "model.backbone.vae_include_decoder=True."
            )
        batched_latents = jnp.asarray(latents, dtype=jnp.float32)[jnp.newaxis, ...]
        batched_observation_video = jnp.asarray(observation_video, dtype=jnp.float32)[jnp.newaxis, ...]
        # The decoder only reads `observation.observation_video`; `state` is required by
        # `Observation.from_dict` but otherwise unused here, so a zero placeholder with the
        # matching batch dim makes a valid, minimal `Observation`.
        dummy_state = jnp.zeros((batched_observation_video.shape[0], 1), dtype=jnp.float32)
        observation = _model.Observation.from_dict(
            {"observation_video": batched_observation_video, "state": dummy_state}
        )
        return self._decode_batched_future(batched_latents, observation)

    @override
    def reset(self) -> None:
        """Restore the construction-time inference RNG."""
        self._rng = self._seed_rng
        self._diagnostic_rng = self._diagnostic_seed_rng
