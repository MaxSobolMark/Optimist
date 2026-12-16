"""Action denoising, sampling and validation errors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

from optimist.models import model as _model
from optimist.value_functions import base_value_functions as _value_fn
from optimist.video_prediction.joint import serving as _serving
from optimist.video_prediction.joint.serving import ServingObservationCache
from optimist_core import array_typing as at

if TYPE_CHECKING:
    from optimist.video_prediction.joint.model import JointVideoModel


def _predict_action_velocity(
    model: JointVideoModel,
    action_xt: at.Float[at.Array, "flow_batch action_horizon action_dim"],
    action_t: at.Float[at.Array, " flow_batch"],
    obs_latents: at.Float[at.Array, "flow_batch latent_channels observation_latent_frames latent_height latent_width"],
    text_emb: at.Float[at.Array, "flow_batch text_tokens text_dim"],
    text_mask: at.Bool[at.Array, "flow_batch text_tokens"] | None,
    proprio: at.Float[at.Array, "flow_batch proprio_dim"] | None,
    *,
    classifier_free_guidance_scale: float = 0.0,
    video_latents: jnp.ndarray | None = None,
    video_timesteps: jnp.ndarray | None = None,
    observation_key_keep: at.Bool[at.Array, "observations observation_tokens"] | None = None,
    video_key_keep: at.Bool[at.Array, "observations video_tokens"] | None = None,
    cached_main_backbone: tuple[Any, tuple[Any, ...]] | None = None,
    samples_per_observation: int = 1,
    expert_history_inputs: dict[str, jnp.ndarray] | None = None,
) -> tuple[
    at.Float[at.Array, "flow_batch action_horizon action_dim"],
    at.Float[at.Array, "flow_batch action_horizon action_dim"],
]:
    """One Euler step's action velocity (the action analog of `_predict_video_velocity`).

    `action_xt` is `[B, action_horizon, action_dim]`; the K=1 candidate axis is added for the
    generic expert seam and dropped from the velocity. Text-CFG (cond/uncond) combine happens
    inside this step, then `action_xt` is sliced back to the un-doubled batch.

    When `cached_main_backbone` is given (from `model.backbone.precompute_main_backbone_kv`),
    the flow expert runs against the cached observation/video K/V instead of a full backbone
    forward; `video_latents`/`video_timesteps` are ignored in that case (the cache already
    bakes them in). `samples_per_observation` is forwarded to the cache read only — the
    uncached path always draws exactly one sample per observation. `expert_history_inputs`, the entries
    `_expert_history_inputs` builds, is per-observation (already CFG-doubled by the caller) and each entry is
    repeated `samples_per_observation` times here to line up with the flow batch.

    The video-token slot mirrors the conditioning-mode ladder used in training: `None` in mode
    "none", generated/teacher-forced future latents at timestep 0 under "dataset_t0",
    model-sampled noise at t_max under "noise_tmax". `video_timesteps` is `None` exactly when
    there are no video tokens, and then falls back to zeros in `action_xt`'s dtype.

    Returns `(action_velocity [B, ah, ad], action_xt)`.
    """
    assert (video_latents is None) == (video_timesteps is None), (
        "video_latents and video_timesteps must be supplied together: timesteps without latents "
        "condition on nothing, and latents without timesteps would silently be read at t=0."
    )
    if video_timesteps is None:
        video_timesteps = jnp.zeros((action_xt.shape[0],), dtype=action_xt.dtype)
    flow_expert_inputs = {
        model.flow_expert_name: {
            "noised_input": action_xt[:, None, :, :],
            "diffusion_timestep": action_t,
            **jax.tree.map(
                lambda entry: jnp.repeat(entry, samples_per_observation, axis=0), expert_history_inputs or {}
            ),
        }
    }
    if cached_main_backbone is not None:
        prepared_inputs, cached_kv = cached_main_backbone
        action_velocity = model.backbone.run_flow_expert_from_cached_kv(
            prepared_inputs,
            cached_kv,
            flow_expert_inputs,
            proprio=proprio,
            deterministic=True,
            samples_per_observation=samples_per_observation,
        )[:, 0, :, :]
    else:
        backbone_output = model.backbone(
            observation_latents=obs_latents,
            actions=None,
            video_latents=video_latents,
            timesteps=video_timesteps,
            cross_attn_context=text_emb,
            cross_attn_mask=text_mask,
            observation_key_keep=observation_key_keep,
            video_key_keep=video_key_keep,
            proprio=proprio,
            deterministic=True,
            flow_expert_inputs=flow_expert_inputs,
            **model.expert_depth_truncation_kwargs(),
        )
        action_velocity = model.action_velocity(backbone_output)[:, 0, :, :]
    if classifier_free_guidance_scale > 0.0:
        bsz = action_velocity.shape[0] // 2
        v_cond = action_velocity[:bsz]
        v_uncond = action_velocity[bsz:]
        action_velocity = v_uncond + classifier_free_guidance_scale * (v_cond - v_uncond)
        action_xt = action_xt[:bsz]
    return action_velocity, action_xt


def _sample_action_chunks(
    model: JointVideoModel,
    rng: at.KeyArrayLike,
    *,
    obs_video: at.Float[at.Array, "observations 3 observation_frames height width"],
    text_emb: at.Float[at.Array, "observations text_tokens text_dim"],
    text_mask: at.Bool[at.Array, "observations text_tokens"] | None,
    proprio: at.Float[at.Array, "observations proprio_dim"] | None,
    future_video_latents: at.Float[at.Array, "future_rows latent_channels latent_frames latent_height latent_width"]
    | None,
    negative_text_emb: at.Float[at.Array, "observations text_tokens text_dim"] | None,
    negative_text_mask: at.Bool[at.Array, "observations text_tokens"] | None,
    classifier_free_guidance_scale: float,
    num_inference_steps: int,
    cache_main_backbone: bool,
    noise: at.Float[at.Array, "samples action_horizon action_dim"] | None,
    samples_per_observation: int = 1,
    identical_observation_group_size: int = 1,
    expert_history_inputs: dict[str, jnp.ndarray] | None = None,
    serving_cache: ServingObservationCache | None = None,
    cached_main_backbone: tuple[Any, tuple[Any, ...]] | None = None,
    future_video_sigma: float = 0.0,
    arm_present: at.Bool[at.Array, "observations 2"] | None = None,
    camera_present: at.Bool[at.Array, "observations 3"] | None = None,
) -> _model.Actions:
    """Shared sigma-space Euler sampling core for `generate_actions` and `sample_actions`.

    Under `joint_denoising`, `future_video_latents` are held at video noise level `future_video_sigma`.

    `serving_cache` (rows in one equal group per cached observation) replaces the VAE encode with
    the cached latents and builds the main-backbone cache by extending the cached observation K/V
    with the futures' video K/V; `cached_main_backbone` supplies that cache ready-made (the fused
    actions+values path builds it once for both experts). Neither supports text CFG on actions
    or `samples_per_observation > 1`.

    Encodes `obs_video` once, resolves the conditioning-mode ladder's video-token slot
    (`config.expert_video_conditioning`), optionally precomputes the main-backbone K/V once
    (`cache_main_backbone=True`, the default — amortises the backbone across denoising steps
    and, when `samples_per_observation > 1`, across candidates too), then integrates
    noise -> action over the flow scheduler's `build_inference_schedule` / `step`.

    `expert_history_inputs` holds the flow expert's proprio and history entries, one row per observation, as
    `_expert_history_inputs` builds them (the entries are required exactly when the flow expert reads them); every
    entry is doubled for text CFG and repeated per sample the same way, whatever the entries are.

    `identical_observation_group_size=g` declares that consecutive rows come in groups of `g`
    sharing one observation, so the VAE encodes only the first row of each group and repeats
    the latents. `future_video_latents` must have at least one row per observation; extra rows
    are discarded. `noise` has `observations * samples_per_observation` rows.
    """
    assert model.flow_infer_scheduler is not None
    num_observations = obs_video.shape[0]
    if samples_per_observation > 1:
        if not cache_main_backbone:
            raise ValueError(
                "samples_per_observation > 1 requires cache_main_backbone=True: the uncached per-step "
                "forward has no repeat path (see the backbone's run_flow_expert_from_cached_kv)."
            )
        if future_video_latents is not None:
            raise ValueError(
                "samples_per_observation > 1 is incompatible with future_video_latents: dataset_t0 "
                "futures are per-candidate, so a single-observation cache cannot represent them."
            )
        if model.config.expert_video_conditioning == "noise_tmax":
            raise ValueError(
                "samples_per_observation > 1 is incompatible with expert_video_conditioning="
                "'noise_tmax': the per-row noise draw inside the cache would be shared across the N "
                "samples, changing the distribution."
            )

    group_size = identical_observation_group_size
    if group_size < 1 or num_observations % group_size:
        raise ValueError("Action batch must contain complete identical-observation groups.")
    if (serving_cache is not None or cached_main_backbone is not None) and (
        samples_per_observation > 1 or classifier_free_guidance_scale > 0.0
    ):
        raise ValueError("Serving caches support one sample per row and no text CFG on actions.")
    if cached_main_backbone is not None and not cache_main_backbone:
        raise ValueError("cached_main_backbone was given but cache_main_backbone is False.")
    if serving_cache is not None:
        obs_latents = serving_cache.repeated_observation_latents(num_observations)
    else:
        obs_latents = model.encode_obs_latents(obs_video[::group_size])
        if group_size > 1:
            obs_latents = jnp.repeat(obs_latents, group_size, axis=0)

    # Video-token slot (the conditioning-mode ladder, mirroring compute_loss and compute_value).
    # The `noise_tmax` split lives inside its own branch so modes "none"/"dataset_t0" reach the
    # action-noise split below with an unadvanced rng.
    mode = model.config.expert_video_conditioning
    if not 0.0 <= future_video_sigma <= 1.0 or (future_video_sigma > 0.0 and mode != "joint_denoising"):
        raise ValueError(
            f"future_video_sigma={future_video_sigma} must be in [0, 1] and is only read under "
            "expert_video_conditioning='joint_denoising'."
        )
    if mode == "joint_denoising":
        if future_video_latents is None:
            raise ValueError(
                "Under expert_video_conditioning='joint_denoising' actions are denoised together with their "
                "future video: use sample_video_and_actions, or pass future_video_latents to hold a given "
                "future fixed."
            )
        video_latents = jnp.asarray(future_video_latents, dtype=model.dtype)[:num_observations]
        video_timesteps = jnp.full(
            (num_observations,),
            future_video_sigma * model.train_scheduler.num_train_timesteps,
            dtype=jnp.float32,
        )
        if future_video_sigma > 0.0:
            rng, video_noise_rng = jax.random.split(rng)
            video_noise = jax.random.normal(video_noise_rng, video_latents.shape, dtype=jnp.float32)
            video_latents = model.train_scheduler.add_noise(
                video_latents, video_noise.astype(video_latents.dtype), video_timesteps
            )
    elif mode == "dataset_t0":
        if future_video_latents is None:
            raise ValueError(
                "sampling under expert_video_conditioning='dataset_t0' requires externally supplied "
                "future_video_latents (the futures the flow expert conditions on, at timestep 0). They "
                "are never derived internally: deployment must pass GENERATED futures, and silently "
                "teacher-forcing ground-truth futures would hide a missing generation pipeline."
            )
        future_video_latents = jnp.asarray(future_video_latents, dtype=model.dtype)
        if future_video_latents.shape[0] < num_observations:
            raise ValueError(
                f"future_video_latents has batch {future_video_latents.shape[0]} but sampling requires "
                f"{num_observations} rows; supply one future-latent row per observation."
            )
        video_latents = future_video_latents[:num_observations]
        video_timesteps = jnp.zeros((num_observations,), dtype=model.dtype)
    elif future_video_latents is not None:
        raise ValueError(
            f"received future_video_latents under expert_video_conditioning={mode!r}, which consumes no "
            "external future latents ('none' passes no video tokens; 'noise_tmax' samples its own noise "
            "model-side)."
        )
    elif mode == "noise_tmax":
        rng, video_noise_rng = jax.random.split(rng)
        video_latents = model.sample_tmax_noise_latents(video_noise_rng, obs_latents)
        video_timesteps = jnp.full((num_observations,), model.train_scheduler.num_train_timesteps, dtype=model.dtype)
    else:
        assert mode == "none", f"unexpected expert_video_conditioning: {mode!r}"
        video_latents = None
        # None (not zeros) so `_predict_action_velocity` restores its pre-ladder
        # `action_xt.dtype` zeros, and so no video tokens enter the forward at all.
        video_timesteps = None

    # Text-CFG prep (mirrors generate_latents): only the text condition differs between
    # cond/uncond; obs/proprio/video are shared structural conditioning — as are the future
    # video latents, which are identical across the cond/uncond halves so the uncond velocity
    # stays a pure text-drop. Off by default (classifier_free_guidance_scale=0).
    cfg_scale = float(classifier_free_guidance_scale)
    do_cfg = cfg_scale > 0.0
    if do_cfg:
        if negative_text_emb is None or negative_text_mask is None:
            raise ValueError("classifier_free_guidance_scale > 0.0 requires negative_text_emb and negative_text_mask.")
        text_emb_for_step = jnp.concatenate([text_emb, negative_text_emb], axis=0)
        text_mask_for_step = jnp.concatenate([text_mask, negative_text_mask.astype(text_mask.dtype)], axis=0)
        obs_latents_for_step = jnp.concatenate([obs_latents, obs_latents], axis=0)
        proprio_for_step = None if proprio is None else jnp.concatenate([proprio, proprio], axis=0)
        video_latents_for_step = (
            None if video_latents is None else jnp.concatenate([video_latents, video_latents], axis=0)
        )
        video_timesteps_for_step = (
            None if video_timesteps is None else jnp.concatenate([video_timesteps, video_timesteps], axis=0)
        )
    else:
        text_emb_for_step = text_emb
        obs_latents_for_step = obs_latents
        proprio_for_step = proprio
        text_mask_for_step = text_mask
        video_latents_for_step = video_latents
        video_timesteps_for_step = video_timesteps

    for name, entry in (expert_history_inputs or {}).items():
        if entry.shape[0] != num_observations:
            raise ValueError(
                f"Expected one row of the flow expert's {name!r} input per observation ({num_observations}), "
                f"got {entry.shape[0]}."
            )
    expert_history_inputs_for_step = expert_history_inputs
    if do_cfg:
        expert_history_inputs_for_step = jax.tree.map(
            lambda entry: jnp.concatenate([entry, entry], axis=0), expert_history_inputs
        )

    num_inference_steps = int(num_inference_steps)
    timesteps, deltas = model.flow_infer_scheduler.build_inference_schedule(num_inference_steps)
    expected_noise_shape = (
        num_observations * samples_per_observation,
        model.config.action_horizon,
        model.config.action_dim,
    )
    if noise is None:
        rng, noise_rng = jax.random.split(rng)
        action_xt = jax.random.normal(noise_rng, expected_noise_shape, dtype=jnp.float32)
    else:
        action_xt = jnp.asarray(noise, dtype=jnp.float32)
        if action_xt.shape != expected_noise_shape:
            raise ValueError(f"noise must have shape {expected_noise_shape}, got {action_xt.shape}.")
    # Under `mask_absent_arms` an absent arm's dimensions stay zero through sampling, as in training.
    action_keep = model.present_arm_action_keep(arm_present)
    if action_keep is not None:
        action_keep = jnp.repeat(action_keep, samples_per_observation, axis=0)[:, None, :]

    def zero_absent_arms(actions: jnp.ndarray) -> jnp.ndarray:
        return actions if action_keep is None else jnp.where(action_keep, actions, jnp.zeros_like(actions))

    action_xt = zero_absent_arms(action_xt)

    if do_cfg and camera_present is not None:
        camera_present = jnp.concatenate([camera_present, camera_present], axis=0)
    observation_key_keep = model.camera_key_keep(camera_present, obs_latents_for_step)
    video_key_keep = model.camera_key_keep(camera_present, video_latents_for_step)

    if cached_main_backbone is None and cache_main_backbone:
        if serving_cache is not None:
            if video_latents_for_step is None:
                raise ValueError("Extending a serving cache for the experts requires future video latents.")
            cached_main_backbone = _serving.extend_serving_cache(
                model,
                serving_cache,
                obs_latents=obs_latents_for_step,
                video_latents=video_latents_for_step,
                video_timesteps=video_timesteps_for_step,
                video_key_keep=video_key_keep,
                text_emb=text_emb_for_step,
                text_mask=text_mask_for_step,
                proprio=proprio_for_step,
            )
        else:
            cached_main_backbone = model.backbone.precompute_main_backbone_kv(
                observation_latents=obs_latents_for_step,
                cross_attn_context=text_emb_for_step,
                cross_attn_mask=text_mask_for_step,
                proprio=proprio_for_step,
                deterministic=True,
                video_latents=video_latents_for_step,
                timesteps=video_timesteps_for_step,
                observation_key_keep=observation_key_keep,
                video_key_keep=video_key_keep,
                **model.expert_depth_truncation_kwargs(),
            )

    if model.config.action_objective == "l1_regression":
        # One forward at the training input: the all-zero chunk at the maximum timestep; the chunk is the
        # negated velocity (`x_t - sigma * velocity` at sigma 1).
        action_xt = jnp.zeros(expected_noise_shape, dtype=jnp.float32)
        max_timestep = jnp.full((action_xt.shape[0],), model.flow_infer_scheduler.num_train_timesteps, action_xt.dtype)
        velocity, _ = _predict_action_velocity(
            model,
            jnp.concatenate([action_xt, action_xt], axis=0) if do_cfg else action_xt,
            jnp.concatenate([max_timestep, max_timestep], axis=0) if do_cfg else max_timestep,
            obs_latents_for_step,
            text_emb_for_step,
            text_mask_for_step,
            proprio_for_step,
            classifier_free_guidance_scale=cfg_scale,
            video_latents=None if cached_main_backbone is not None else video_latents_for_step,
            video_timesteps=None if cached_main_backbone is not None else video_timesteps_for_step,
            observation_key_keep=observation_key_keep,
            video_key_keep=video_key_keep,
            cached_main_backbone=cached_main_backbone,
            samples_per_observation=samples_per_observation,
            expert_history_inputs=expert_history_inputs_for_step,
        )
        return _model.Actions(actions=zero_absent_arms(-velocity.astype(jnp.float32)))

    def euler_action_step(action_xt, step_idx):
        step_t = jnp.broadcast_to(timesteps[step_idx].astype(action_xt.dtype), (action_xt.shape[0],))
        action_xt_for_step = jnp.concatenate([action_xt, action_xt], axis=0) if do_cfg else action_xt
        step_t_for_step = jnp.concatenate([step_t, step_t], axis=0) if do_cfg else step_t
        velocity, action_xt_next = _predict_action_velocity(
            model,
            action_xt_for_step,
            step_t_for_step,
            obs_latents_for_step,
            text_emb_for_step,
            text_mask_for_step,
            proprio_for_step,
            classifier_free_guidance_scale=cfg_scale,
            video_latents=None if cached_main_backbone is not None else video_latents_for_step,
            video_timesteps=None if cached_main_backbone is not None else video_timesteps_for_step,
            observation_key_keep=observation_key_keep,
            video_key_keep=video_key_keep,
            cached_main_backbone=cached_main_backbone,
            samples_per_observation=samples_per_observation,
            expert_history_inputs=expert_history_inputs_for_step,
        )
        # Euler in sigma-space: x_{sigma+dsigma} = x_sigma + velocity*dsigma
        # (deltas are negative; the noise->data integration of `noise - x0`).
        return zero_absent_arms(model.flow_infer_scheduler.step(velocity, deltas[step_idx], action_xt_next)), None

    action_xt, _ = jax.lax.scan(euler_action_step, action_xt, jnp.arange(num_inference_steps, dtype=jnp.int32))
    return _model.Actions(actions=action_xt)


def generate_actions(
    model: JointVideoModel,
    batch: dict[str, Any],
    *,
    rng: at.KeyArrayLike,
    max_actions: int = -1,
    classifier_free_guidance_scale: float | None = None,
    num_inference_steps_override: int | None = None,
    future_video_latents: jnp.ndarray | None = None,
    cache_main_backbone: bool = True,
) -> _model.Actions:
    if not model.config.predict_actions:
        raise ValueError("generate_actions requires predict_actions=True (the model has no action-flow head).")
    with jax.named_scope("generate_actions"):
        for key in ("observation_video", "text_embeddings", "text_embeddings_mask"):
            if key not in batch:
                raise KeyError(f"Expected batch key '{key}'.")
        obs_video = jnp.asarray(batch["observation_video"], dtype=model.dtype)
        text_emb = jnp.asarray(batch["text_embeddings"], dtype=model.dtype)
        batch_size = obs_video.shape[0]
        num_actions = min(max_actions, batch_size) if max_actions > 0 else batch_size
        obs_video = obs_video[:num_actions]
        text_emb = text_emb[:num_actions]
        text_mask = jnp.asarray(batch["text_embeddings_mask"])[:num_actions]
        proprio = model.backbone_proprio(batch.get("state"))
        if proprio is not None:
            proprio = proprio[:num_actions]

        cfg_scale = (
            float(model.config.action_classifier_free_guidance_scale)
            if classifier_free_guidance_scale is None
            else float(classifier_free_guidance_scale)
        )
        negative_text_emb = None
        negative_text_mask = None
        if cfg_scale > 0.0:
            if "negative_text_embeddings" in batch:
                if "negative_text_embeddings_mask" not in batch:
                    raise KeyError("'negative_text_embeddings' requires 'negative_text_embeddings_mask' in the batch.")
                negative_text_emb = jnp.asarray(batch["negative_text_embeddings"], dtype=model.dtype)[:num_actions]
                negative_text_mask = jnp.asarray(batch["negative_text_embeddings_mask"])[:num_actions]
            elif model.config.backbone.uncond_text_embeddings_path is not None:
                negative_text_emb, negative_text_mask = model.get_uncond_embeddings(batch_size=num_actions)
                negative_text_emb = negative_text_emb.astype(model.dtype)
            else:
                raise KeyError(
                    "classifier_free_guidance_scale > 0.0 requires 'negative_text_embeddings' (+ "
                    "'negative_text_embeddings_mask') in the batch or `backbone.uncond_text_embeddings_path` "
                    "on the model config."
                )

        num_inference_steps = (
            model.config.flow_validation_num_steps
            if num_inference_steps_override is None
            else int(num_inference_steps_override)
        )
        arm_present = batch.get("arm_present")
        if arm_present is not None:
            arm_present = jnp.asarray(arm_present, dtype=bool)[:num_actions]
        camera_present = batch.get("camera_present")
        if camera_present is not None:
            camera_present = jnp.asarray(camera_present, dtype=bool)[:num_actions]
        return _sample_action_chunks(
            model,
            rng,
            obs_video=obs_video,
            text_emb=text_emb,
            text_mask=text_mask,
            proprio=proprio,
            future_video_latents=future_video_latents,
            negative_text_emb=negative_text_emb,
            negative_text_mask=negative_text_mask,
            classifier_free_guidance_scale=cfg_scale,
            num_inference_steps=num_inference_steps,
            cache_main_backbone=cache_main_backbone,
            noise=None,
            expert_history_inputs=model.expert_history_inputs_from_batch(batch, max_rows=num_actions),
            arm_present=arm_present,
            camera_present=camera_present,
        )


def sample_actions(
    model: JointVideoModel,
    rng: at.KeyArrayLike,
    transition: _value_fn.Transition,
    *,
    num_steps: int | None = None,
    cache_main_backbone: bool = True,
    noise: at.Float[at.Array, "sample_batch action_horizon action_dim"] | None = None,
    future_video_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]
    | None = None,
    classifier_free_guidance_scale: float | None = None,
    samples_per_observation: int = 1,
    identical_observation_group_size: int = 1,
    serving_cache: ServingObservationCache | None = None,
    cached_main_backbone: tuple[Any, tuple[Any, ...]] | None = None,
    future_video_sigma: float = 0.0,
) -> _model.Actions:
    observation = transition.observation
    if observation is None:
        raise ValueError("Joint action sampling requires transition.observation.")
    if observation.observation_video is None:
        raise ValueError("Joint action sampling requires Observation.observation_video.")
    if observation.text_embeddings is None:
        raise ValueError("Joint action sampling requires Observation.text_embeddings.")
    if observation.text_embeddings_mask is None:
        raise ValueError("Joint action sampling requires Observation.text_embeddings_mask.")
    if not model.config.predict_actions:
        raise ValueError("sample_actions requires predict_actions=True (the model has no action-flow head).")
    if model.config.expert_video_conditioning == "joint_denoising":
        unsupported = {
            "noise": noise is not None and future_video_latents is None,
            "classifier_free_guidance_scale": classifier_free_guidance_scale is not None,
            "samples_per_observation": samples_per_observation != 1,
            "identical_observation_group_size": identical_observation_group_size != 1,
            "serving_cache": serving_cache is not None,
            "cached_main_backbone": cached_main_backbone is not None,
        }
        if set_arguments := [name for name, is_set in unsupported.items() if is_set]:
            raise ValueError(
                "Under expert_video_conditioning='joint_denoising' actions are sampled together with their "
                f"future video, which does not take {', '.join(set_arguments)}."
            )
        if future_video_latents is None:
            batch = {
                "observation_video": observation.observation_video,
                "text_embeddings": observation.text_embeddings,
                "text_embeddings_mask": observation.text_embeddings_mask,
                "latent_text_masks": observation.latent_text_masks,
                "latent_text_slots": observation.latent_text_slots,
                "negative_text_embeddings": observation.negative_text_embeddings,
                "negative_text_embeddings_mask": observation.negative_text_embeddings_mask,
                "state": observation.state,
                "state_history": observation.state_history,
                "state_history_is_pad": observation.state_history_is_pad,
                "action_history": transition.action_history,
                "action_history_is_pad": transition.action_history_is_pad,
                "arm_present": transition.arm_present,
                "camera_present": transition.camera_present,
            }
            samples = model.sample_video_and_actions(batch, rng=rng, num_action_steps=num_steps)
            return _model.Actions(actions=samples.actions)
    with jax.named_scope("sample_actions"):
        obs_video = jnp.asarray(observation.observation_video, dtype=model.dtype)
        text_emb = jnp.asarray(observation.text_embeddings, dtype=model.dtype)
        text_mask = jnp.asarray(observation.text_embeddings_mask)
        proprio = model.backbone_proprio(observation.state)
        cfg_scale = (
            model.config.action_classifier_free_guidance_scale
            if classifier_free_guidance_scale is None
            else float(classifier_free_guidance_scale)
        )
        negative_text_emb = None
        negative_text_mask = None
        if observation.negative_text_embeddings is not None:
            negative_text_emb = jnp.asarray(observation.negative_text_embeddings, dtype=model.dtype)
            negative_text_mask = jnp.asarray(observation.negative_text_embeddings_mask)
        elif cfg_scale > 0.0:
            # Mirror generate_actions: fall back to the configured unconditional store when the
            # Observation carries no negatives. The mask always comes from the store alongside
            # its embedding (_get_uncond_embeddings raises if neither source exists).
            negative_text_emb, negative_text_mask = model.get_uncond_embeddings(batch_size=obs_video.shape[0])
            negative_text_emb = negative_text_emb.astype(model.dtype)

        num_inference_steps = model.config.flow_validation_num_steps if num_steps is None else int(num_steps)
        return _sample_action_chunks(
            model,
            rng,
            obs_video=obs_video,
            text_emb=text_emb,
            text_mask=text_mask,
            proprio=proprio,
            future_video_latents=future_video_latents,
            negative_text_emb=negative_text_emb,
            negative_text_mask=negative_text_mask,
            classifier_free_guidance_scale=cfg_scale,
            num_inference_steps=num_inference_steps,
            cache_main_backbone=cache_main_backbone,
            noise=noise,
            expert_history_inputs=model.expert_history_inputs_from_transition(transition),
            samples_per_observation=samples_per_observation,
            identical_observation_group_size=identical_observation_group_size,
            serving_cache=serving_cache,
            cached_main_backbone=cached_main_backbone,
            future_video_sigma=future_video_sigma,
            arm_present=transition.arm_present,
            camera_present=transition.camera_present,
        )


def compute_sampling_loss(
    model: JointVideoModel,
    rng: at.KeyArrayLike,
    transition: _value_fn.Transition,
    target_actions: _model.Actions,
    *,
    future_video_latents: jnp.ndarray | None = None,
) -> dict[str, at.Array]:
    if model.config.expert_video_conditioning == "dataset_t0" and future_video_latents is None:
        raise ValueError(
            "compute_sampling_loss under expert_video_conditioning='dataset_t0' requires "
            "future_video_latents; validation must teacher-force the dataset futures via "
            "encode_prediction_video_latents."
        )
    sampled_actions = model.sample_actions(rng, transition, future_video_latents=future_video_latents)
    difference = sampled_actions.actions.astype(jnp.float32) - target_actions.actions.astype(jnp.float32)
    absolute_difference = jnp.abs(difference)
    squared_difference = jnp.square(difference)

    reduction_axes = tuple(range(difference.ndim - 1))
    if target_actions.action_mask is None:
        l1 = jnp.mean(absolute_difference)
        mse = jnp.mean(squared_difference)
        per_dimension_l1 = jnp.mean(absolute_difference, axis=reduction_axes)
    else:
        valid = jnp.broadcast_to(
            target_actions.action_mask[..., None, :].astype(difference.dtype),
            difference.shape,
        )
        num_valid = jnp.maximum(jnp.sum(valid), 1.0)
        l1 = jnp.sum(absolute_difference * valid) / num_valid
        mse = jnp.sum(squared_difference * valid) / num_valid
        valid_per_dimension = jnp.maximum(jnp.sum(valid, axis=reduction_axes), 1.0)
        per_dimension_l1 = jnp.sum(absolute_difference * valid, axis=reduction_axes) / valid_per_dimension

    metrics = {"sampling/l1": l1, "sampling/mse": mse}
    metrics.update(
        {
            f"sampling/l1_per_dim/dim{dimension_index:02d}": per_dimension_l1[dimension_index]
            for dimension_index in range(per_dimension_l1.shape[0])
        }
    )
    return metrics
