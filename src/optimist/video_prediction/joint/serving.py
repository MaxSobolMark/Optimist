"""Observation caches, serving inputs and value scoring."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import jax.numpy as jnp

from optimist.models import model as _model
from optimist.value_functions import base_value_functions as _value_fn
from optimist.value_functions.value_function import IQLReadoutValueFunction
from optimist.video_prediction.joint import config as _config
from optimist.video_prediction.joint import guidance as _guidance
from optimist.video_prediction.joint import vae as _vae
from optimist_core import array_typing as at

if TYPE_CHECKING:
    from optimist.video_prediction.joint.model import JointVideoModel


class ServingObservationCache(NamedTuple):
    """Per-observation VAE latents and main-backbone observation K/V for one serving round, computed once.

    `prepare_serving_cache` builds it for one or more observations, each with its own instruction and
    state; reuse it only with that conditioning. Every stage that reads the cache lays out its rows in
    consecutive equal groups, one per cached observation, in cache order. `cached_inputs` and
    `cached_kv` hold one row per text-guidance branch and observation, branch-major (all
    observations' conditional rows, then their unconditional rows when CFG is enabled), at full
    backbone depth. Video generation reads every layer; the action and value experts read a prefix.

    With per-latent prompts the observation tokens of `cached_inputs`/`cached_kv` read their own latents' prompts,
    and the cache also holds the prediction latents' packed prompts, as video generation needs, while the experts
    read each observation's single prompt (`text_embeddings_mask`), as in training: `expert_cached_inputs`/
    `expert_cached_kv` then hold the conditional rows under that prompt, through the layers the experts read. Both
    are None for a model without per-latent prompts, whose experts read the conditional rows of the main cache, and
    for one without experts. An experts-only cache (`prepare_serving_cache(..., experts_only=True)`) holds only the
    experts' rows: `cached_inputs` is None and `cached_kv` empty.
    """

    observation_latents: at.Float[
        at.Array, "observations latent_channels observation_latent_frames latent_height latent_width"
    ]
    text_embeddings: at.Float[at.Array, "observations text_tokens text_dim"]
    text_embeddings_mask: at.Bool[at.Array, "observations text_tokens"]
    negative_text_embeddings: at.Float[at.Array, "observations text_tokens text_dim"] | None
    negative_text_embeddings_mask: at.Bool[at.Array, "observations text_tokens"] | None
    proprio: at.Float[at.Array, "observations proprio_dim"] | None
    cached_inputs: Any
    cached_kv: tuple[Any, ...]
    expert_cached_inputs: Any | None = None
    expert_cached_kv: tuple[Any, ...] | None = None

    @property
    def num_observations(self) -> int:
        return int(self.observation_latents.shape[0])

    def rows_per_observation(self, num_rows: int) -> int:
        """The group size of a stage running `num_rows` rows against this cache."""
        if num_rows % self.num_observations:
            raise ValueError(
                f"{num_rows} rows do not split into equal groups over the {self.num_observations} cached observations."
            )
        return num_rows // self.num_observations

    def repeated_observation_latents(
        self, num_rows: int
    ) -> at.Float[at.Array, "rows latent_channels observation_latent_frames latent_height latent_width"]:
        """Each cached observation's latents repeated over its group of `num_rows` rows."""
        return jnp.repeat(self.observation_latents, self.rows_per_observation(num_rows), axis=0)

    def conditional_branch(self) -> tuple[Any, tuple[Any, ...]]:
        """The cache restricted to the conditional-text rows, for the experts (which never use text CFG).

        By the branch-major layout these are the first `num_observations` rows of the main cache, unless the experts
        have their own cache.
        """
        if self.expert_cached_inputs is not None:
            return self.expert_cached_inputs, self.expert_cached_kv
        num_conditional_rows = self.num_observations
        inputs = self.cached_inputs._replace(
            observation_tokens=self.cached_inputs.observation_tokens[:num_conditional_rows],
            observation_key_keep=(
                None
                if self.cached_inputs.observation_key_keep is None
                else self.cached_inputs.observation_key_keep[:num_conditional_rows]
            ),
            main_backbone_cross_attention_context=(
                self.cached_inputs.main_backbone_cross_attention_context[:num_conditional_rows]
            ),
            main_backbone_cross_attention_mask=(
                None
                if self.cached_inputs.main_backbone_cross_attention_mask is None
                else self.cached_inputs.main_backbone_cross_attention_mask[:num_conditional_rows]
            ),
        )
        cached_kv = tuple(
            layer._replace(
                k_obs=layer.k_obs[:num_conditional_rows],
                v_obs=layer.v_obs[:num_conditional_rows],
                obs_key_keep=None if layer.obs_key_keep is None else layer.obs_key_keep[:num_conditional_rows],
            )
            for layer in self.cached_kv
        )
        return inputs, cached_kv


def prepare_serving_cache(
    model: JointVideoModel,
    observation: _model.Observation,
    *,
    classifier_free_guidance_scale: float | None = None,
    experts_only: bool = False,
    camera_present: at.Bool[at.Array, "observations 3"] | None = None,
    observation_latents: at.Float[
        at.Array, "observations latent_channels observation_latent_frames latent_height latent_width"
    ]
    | None = None,
) -> ServingObservationCache:
    if not model.supports_cached_video_generation():
        raise ValueError("prepare_serving_cache requires a model that supports cached video generation.")
    if observation.observation_video is None or observation.text_embeddings is None:
        raise ValueError("prepare_serving_cache requires observation_video and text_embeddings.")
    if observation.text_embeddings_mask is None:
        raise ValueError("prepare_serving_cache requires text_embeddings_mask.")
    num_observations = observation.observation_video.shape[0]
    cfg_scale = (
        float(model.config.classifier_free_guidance_scale)
        if classifier_free_guidance_scale is None
        else float(classifier_free_guidance_scale)
    )
    obs_video = jnp.asarray(observation.observation_video, dtype=model.dtype)
    text_emb = jnp.asarray(observation.text_embeddings, dtype=jnp.float32)
    text_mask = jnp.asarray(observation.text_embeddings_mask)
    proprio = model.backbone_proprio(observation.state)
    if observation_latents is None:
        observation_latents = model.encode_obs_latents(obs_video)
    elif observation_latents.shape[0] != num_observations:
        raise ValueError(
            f"observation_latents hold {observation_latents.shape[0]} observations; the observation holds "
            f"{num_observations}."
        )
    observation_key_keep = model.camera_key_keep(camera_present, observation_latents)
    if experts_only and model.config.mot_config is None:
        raise ValueError("An experts-only serving cache needs a model with experts.")
    uses_latent_text = observation.latent_text_masks is not None
    expert_cached_inputs, expert_cached_kv = None, None
    if experts_only or (uses_latent_text and model.config.mot_config is not None):
        expert_cached_inputs, expert_cached_kv = model.backbone.precompute_main_backbone_kv(
            observation_latents,
            text_emb,
            text_mask,
            proprio=proprio,
            materialize_observation_cache=True,
            main_backbone_depth=model.backbone.expert_cache_depth(),
            observation_key_keep=observation_key_keep,
        )
    if experts_only:
        return ServingObservationCache(
            observation_latents=observation_latents,
            text_embeddings=text_emb,
            text_embeddings_mask=text_mask,
            negative_text_embeddings=None,
            negative_text_embeddings_mask=None,
            proprio=proprio,
            cached_inputs=None,
            cached_kv=(),
            expert_cached_inputs=expert_cached_inputs,
            expert_cached_kv=expert_cached_kv,
        )
    negative_text_emb = None
    negative_text_mask = None
    if cfg_scale > 0.0:
        if observation.negative_text_embeddings is not None:
            negative_text_emb = jnp.asarray(observation.negative_text_embeddings, dtype=jnp.float32)
            negative_text_mask = jnp.asarray(observation.negative_text_embeddings_mask)
        elif model.config.backbone.uncond_text_embeddings_path is not None:
            negative_text_emb, negative_text_mask = model.get_uncond_embeddings(batch_size=num_observations)
        else:
            raise KeyError(
                "classifier_free_guidance_scale > 0.0 requires either observation.negative_text_embeddings or "
                "`backbone.uncond_text_embeddings_path` set on the model config."
            )
    text_rows = [text_emb]
    mask_rows = [text_mask]
    if uses_latent_text:
        latent_text_masks = jnp.asarray(observation.latent_text_masks, dtype=jnp.bool_)
        latent_text_slots = jnp.asarray(observation.latent_text_slots, dtype=jnp.int32)
        latent_text_mask_rows, latent_text_slot_rows = [latent_text_masks], [latent_text_slots]
    if negative_text_emb is not None:
        text_rows.append(negative_text_emb)
        mask_rows.append(negative_text_mask.astype(text_mask.dtype))
        if uses_latent_text:
            negative_masks, negative_slots = _guidance.negative_prompt_latent_text(
                latent_text_masks, latent_text_slots, negative_text_mask
            )
            latent_text_mask_rows.append(negative_masks)
            latent_text_slot_rows.append(negative_slots)
    # Branch-major rows, as the guidance branches are stacked in every stage that reads the cache.
    num_branches = len(text_rows)
    latent_text = None
    if uses_latent_text:
        from maxdiffusion.models.joint.engine import LatentTextSlots

        latent_text = LatentTextSlots(
            masks=jnp.concatenate(latent_text_mask_rows, axis=0),
            latent_slots=jnp.concatenate(latent_text_slot_rows, axis=0),
            per_sample=True,
        )
    cached_inputs, cached_kv = model.backbone.precompute_main_backbone_kv(
        jnp.concatenate([observation_latents] * num_branches, axis=0),
        jnp.concatenate(text_rows, axis=0),
        jnp.concatenate(mask_rows, axis=0),
        proprio=None if proprio is None else jnp.concatenate([proprio] * num_branches, axis=0),
        materialize_observation_cache=True,
        latent_text=latent_text,
        observation_key_keep=(
            None if observation_key_keep is None else jnp.concatenate([observation_key_keep] * num_branches, axis=0)
        ),
    )
    return ServingObservationCache(
        observation_latents=observation_latents,
        text_embeddings=text_emb,
        text_embeddings_mask=text_mask,
        negative_text_embeddings=negative_text_emb,
        negative_text_embeddings_mask=negative_text_mask,
        proprio=proprio,
        cached_inputs=cached_inputs,
        cached_kv=cached_kv,
        expert_cached_inputs=expert_cached_inputs,
        expert_cached_kv=expert_cached_kv,
    )


def extend_serving_cache(
    model: JointVideoModel,
    serving_cache: ServingObservationCache,
    *,
    obs_latents: at.Float[at.Array, "*b latent_channels observation_latent_frames latent_height latent_width"],
    video_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"],
    video_timesteps: at.Float[at.Array, "*b"],
    text_emb: at.Float[at.Array, "*b text_tokens text_dim"],
    text_mask: at.Bool[at.Array, "*b text_tokens"] | None,
    proprio: at.Float[at.Array, "*b proprio_dim"] | None,
    video_key_keep: at.Bool[at.Array, "*b video_tokens"] | None,
) -> tuple[Any, tuple[Any, ...]]:
    """Extend cached observation K/V with future-video K/V for the action and value experts.

    The inputs' rows come in one equal group per cached observation, each row repeating its
    group's observation; only the video stream runs, and only through the layers the experts read.
    """
    cached_inputs, cached_kv = serving_cache.conditional_branch()
    return model.backbone.extend_observation_cache_with_video(
        cached_inputs,
        cached_kv,
        obs_latents,
        video_latents,
        video_timesteps,
        text_emb,
        text_mask,
        proprio=proprio,
        main_backbone_depth=model.backbone.expert_cache_depth(),
        identical_observation_group_size=serving_cache.rows_per_observation(video_latents.shape[0]),
        video_key_keep=video_key_keep,
    )


def decode_future_frames_uint8(
    model: JointVideoModel,
    latents: at.Float[at.Array, "candidates latent_channels latent_frames latent_height latent_width"],
    observation_video: at.Float[at.Array, "observations 3 observation_frames height width"] | None = None,
    *,
    observation_latents: at.Float[
        at.Array, "observations latent_channels observation_latent_frames latent_height latent_width"
    ]
    | None = None,
) -> at.UInt8[at.Array, "candidates frames height width 3"]:
    if model.config.video_latent_decode_mode != "obs_latents_joint":
        raise ValueError(
            "decode_future_frames_uint8 requires video_latent_decode_mode='obs_latents_joint'; "
            f"got {model.config.video_latent_decode_mode!r}."
        )
    if (observation_video is None) == (observation_latents is None):
        raise ValueError("Pass exactly one of observation_video and observation_latents.")
    num_candidates = latents.shape[0]
    if observation_latents is None:
        observation_video = jnp.asarray(observation_video, dtype=model.dtype)
        num_observation_frames = observation_video.shape[2]
        observation_latents = model.encode_composite_video(observation_video)
    else:
        # The causal VAE maps T latent slots back to 1 + (T - 1) * ds frames.
        num_observation_frames = 1 + (observation_latents.shape[2] - 1) * model.config.vae_temporal_downsample_factor
    num_observations = observation_latents.shape[0]
    if num_observations not in (1, num_candidates):
        raise ValueError(f"Expected 1 or {num_candidates} observations, got {num_observations}.")
    if num_observations != num_candidates:
        observation_latents = jnp.repeat(observation_latents, num_candidates, axis=0)
    joint_latents = jnp.concatenate([observation_latents, jnp.asarray(latents)], axis=2)
    joint_pixels = model.decode_composite_latents(joint_latents, vae=_vae.vae_with_bfloat16_decoder(model.vae))
    future_pixels = joint_pixels[:, :, num_observation_frames:]
    frames = jnp.transpose(future_pixels, (0, 2, 3, 4, 1))
    frames = jnp.clip((frames.astype(jnp.float32) + 1.0) * 0.5, 0.0, 1.0)
    return (frames * 255.0).astype(jnp.uint8)


def sample_actions_and_values(
    model: JointVideoModel,
    rng: at.KeyArrayLike,
    transition: _value_fn.Transition,
    *,
    future_video_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"],
    serving_cache: ServingObservationCache,
    num_steps: int | None = None,
) -> tuple[_model.Actions, at.Float[at.Array, "*b"]]:
    observation = transition.observation
    if observation is None or observation.observation_video is None:
        raise ValueError("sample_actions_and_values requires transition.observation with observation_video.")
    if model.config.expert_video_conditioning != "dataset_t0":
        raise ValueError("sample_actions_and_values requires expert_video_conditioning='dataset_t0'.")
    if model.value_function is None:
        raise ValueError("sample_actions_and_values requires a value head.")
    if observation.text_embeddings is None or observation.text_embeddings_mask is None:
        raise ValueError("sample_actions_and_values requires text_embeddings and text_embeddings_mask.")
    num_rows = observation.observation_video.shape[0]
    text_emb = jnp.asarray(observation.text_embeddings, dtype=model.dtype)
    text_mask = jnp.asarray(observation.text_embeddings_mask)
    proprio = model.backbone_proprio(observation.state)
    video_latents = jnp.asarray(future_video_latents, dtype=model.dtype)
    if video_latents.shape[0] != num_rows:
        raise ValueError(f"Expected {num_rows} future rows, got {video_latents.shape[0]}.")
    obs_latents = serving_cache.repeated_observation_latents(num_rows)
    cached_main_backbone = extend_serving_cache(
        model,
        serving_cache,
        obs_latents=obs_latents,
        video_latents=video_latents,
        video_timesteps=jnp.zeros((num_rows,), dtype=model.dtype),
        text_emb=text_emb,
        text_mask=text_mask,
        proprio=proprio,
        video_key_keep=model.camera_key_keep(transition.camera_present, video_latents),
    )
    sampled = model.sample_actions(
        rng,
        transition,
        num_steps=num_steps,
        future_video_latents=future_video_latents,
        serving_cache=serving_cache,
        cached_main_backbone=cached_main_backbone,
    )
    values = model.compute_value(
        observation,
        sampled.actions,
        future_video_latents=future_video_latents,
        serving_cache=serving_cache,
        cached_main_backbone=cached_main_backbone,
        camera_present=transition.camera_present,
    )
    return sampled, values


def compute_value(
    model: JointVideoModel,
    observation: _model.Observation,
    action: at.Float[at.Array, "*b action_horizon action_dim"] | None = None,
    *,
    future_video_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]
    | None = None,
    rng: at.KeyArrayLike | None = None,
    serving_cache: ServingObservationCache | None = None,
    cached_main_backbone: tuple[Any, tuple[Any, ...]] | None = None,
    camera_present: at.Bool[at.Array, "*b 3"] | None = None,
) -> at.Float[at.Array, "*b"]:
    if model.value_function is None:
        raise ValueError(
            "compute_value requires a value path, but this config has no value head (e.g. a flow-only "
            "config). Add a clean (value) expert to mot_config + a value_function_config to evaluate "
            "Q(s, action_chunk)."
        )
    value_reads_no_actions = isinstance(model.value_function, IQLReadoutValueFunction)
    if action is None and not value_reads_no_actions:
        raise ValueError("action required for JointVideoModel.compute_value")
    if observation.text_embeddings is None:
        raise ValueError("observation.text_embeddings required for JointVideoModel.compute_value")
    if observation.text_embeddings_mask is None:
        raise ValueError("observation.text_embeddings_mask required for JointVideoModel.compute_value")
    if observation.observation_video is None:
        raise ValueError("observation.observation_video is required (raw composite video in [-1, 1]).")
    obs_video = jnp.asarray(observation.observation_video, dtype=model.dtype)
    text_emb = jnp.asarray(observation.text_embeddings, dtype=model.dtype)
    text_mask = jnp.asarray(observation.text_embeddings_mask)
    batch_size = obs_video.shape[0]
    actions_for_backbone = None if value_reads_no_actions else jnp.asarray(action, dtype=model.dtype)[:, None, :, :]
    proprio = model.backbone_proprio(observation.state)
    mode = model.config.expert_video_conditioning

    if serving_cache is not None or cached_main_backbone is not None:
        if not model.supports_cached_value_scoring():
            raise ValueError("Cached value scoring is not implemented for the IQL value experts.")
        if mode != "dataset_t0" or future_video_latents is None:
            raise ValueError("Cached value scoring requires expert_video_conditioning='dataset_t0' and futures.")
        if cached_main_backbone is None:
            cached_main_backbone = extend_serving_cache(
                model,
                serving_cache,
                obs_latents=serving_cache.repeated_observation_latents(batch_size),
                video_latents=jnp.asarray(future_video_latents, dtype=model.dtype),
                video_timesteps=jnp.zeros((batch_size,), dtype=model.dtype),
                text_emb=text_emb,
                text_mask=text_mask,
                proprio=proprio,
                video_key_keep=model.camera_key_keep(camera_present, future_video_latents),
            )
        prepared_inputs, cached_kv = cached_main_backbone
        expert_outputs = model.backbone.run_experts_from_cached_kv(
            prepared_inputs,
            cached_kv,
            actions=actions_for_backbone,
            value_expert_proprio=model.expert_proprio(observation.state),
            proprio=proprio,
            deterministic=True,
        )
        embedding = model.value_readout(expert_outputs)[:, 0, :]
        return model.value_function.value_from_features(embedding)

    obs_latents = model.encode_obs_latents(obs_video)
    if mode == "none":
        video_latents = None
        timesteps = jnp.zeros((batch_size,), dtype=model.dtype)
    elif mode == "dataset_t0":
        if future_video_latents is None:
            raise ValueError(
                "compute_value under expert_video_conditioning='dataset_t0' requires externally supplied "
                "future_video_latents (generated future latents at timestep 0)."
            )
        video_latents = jnp.asarray(future_video_latents, dtype=model.dtype)
        timesteps = jnp.zeros((batch_size,), dtype=model.dtype)
    else:  # "noise_tmax"
        if rng is None:
            raise ValueError(
                "compute_value under expert_video_conditioning='noise_tmax' requires an rng: the video-token "
                "slot is fresh model-side Gaussian noise, sampled identically to training."
            )
        video_latents = model.sample_tmax_noise_latents(rng, obs_latents)
        timesteps = jnp.full((batch_size,), model.train_scheduler.num_train_timesteps, dtype=model.dtype)

    value_output = model.backbone(
        observation_latents=obs_latents,
        observation_key_keep=model.camera_key_keep(camera_present, obs_latents),
        video_key_keep=model.camera_key_keep(camera_present, video_latents),
        actions=actions_for_backbone,
        video_latents=video_latents,
        timesteps=timesteps,
        cross_attn_context=text_emb,
        cross_attn_mask=text_mask,
        proprio=proprio,
        value_expert_proprio=model.expert_proprio(observation.state),
        deterministic=True,
        **model.expert_depth_truncation_kwargs(),
        value_expert_names=(_config.IQL_Q_EXPERT_NAME,) if value_reads_no_actions else None,
    )
    embedding = model.value_readout(value_output)[:, 0, :]
    return model.value_function.value_from_features(embedding)
