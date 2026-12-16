"""Future latent generation and joint video and action denoising."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from optimist.models import model as _model
from optimist.video_prediction import base as _video_base
from optimist.video_prediction.joint import guidance as _guidance
from optimist.video_prediction.joint import pdd as _pdd
from optimist.video_prediction.joint import schedulers as _schedulers
from optimist.video_prediction.joint.serving import ServingObservationCache
from optimist_core import array_typing as at

if TYPE_CHECKING:
    from maxdiffusion.models.joint.engine import LatentTextSlots

    from optimist.video_prediction.joint.model import JointVideoModel


def _predict_video_velocity(
    backbone: Any,
    xt: at.Float[at.Array, "step_batch latent_channels latent_frames latent_height latent_width"],
    t: at.Real[at.Array, "step_batch timestep_tokens"],
    obs_latents: at.Float[at.Array, "step_batch latent_channels observation_latent_frames latent_height latent_width"],
    actions_for_backbone: at.Float[at.Array, "step_batch candidates action_steps action_dim"] | None,
    text_emb: at.Float[at.Array, "step_batch text_tokens text_dim"],
    text_mask: at.Bool[at.Array, "step_batch text_tokens"] | None,
    proprio: at.Float[at.Array, "step_batch proprio_dim"] | None,
    video_action_eligibility_mask: at.Float[at.Array, "step_batch video_tokens"] | None,
    classifier_free_guidance_scale: float = 0.0,
    zero_action_guidance_scale: float = 0.0,
    *,
    classifier_free_guidance_rescale: float = 0.0,
    sigma: at.Float[at.Array, ""] | None = None,
    video_action_token_mask: at.Bool[at.Array, "step_batch action_steps"] | None = None,
    observation_cache: tuple[Any, Any] | None = None,
    identical_observation_group_size: int = 1,
    latent_text: LatentTextSlots | None = None,
    observation_key_keep: at.Bool[at.Array, "step_batch observation_tokens"] | None = None,
    video_key_keep: at.Bool[at.Array, "step_batch video_tokens"] | None = None,
) -> at.Float[at.Array, "output_batch latent_channels latent_frames latent_height latent_width"]:
    """Predict one video denoising velocity and combine its guidance branches (`_guidance.combine_video_guidance_branches`).

    The leading axis of every input stacks the guidance branches in the order
    `[conditional | unconditional (if text CFG) | zero-action (if zero-action guidance)]`, each
    `output_batch` rows. `t` is the timestep layout the backbone family conditions on (`generation_timesteps` of
    `config.backbone`).

    `observation_cache` is the `(prepared_inputs, cached_kv)` pair from
    `backbone.precompute_main_backbone_kv(..., materialize_observation_cache=True)`, computed once
    per run of `identical_observation_group_size` rows that share an observation; when given, the
    video tokens run against that cache instead of a full backbone forward.

    `latent_text` (branch-stacked like the other inputs) gives each video latent its own prompt from `text_emb`;
    None gives every latent the prompt selected by `text_mask`. A cached forward reads the per-latent prompts packed
    into its cache instead, which must have been built from the same rows' `latent_text`. `observation_key_keep` /
    `video_key_keep` (branch-stacked) hide the latent tokens of absent cameras; a cached forward takes the
    observation mask from its cache.
    """
    if observation_cache is None:
        backbone_output = backbone(
            observation_latents=obs_latents,
            actions=actions_for_backbone,
            video_latents=xt,
            timesteps=t,
            cross_attn_context=text_emb,
            cross_attn_mask=text_mask,
            proprio=proprio,
            deterministic=True,
            video_action_eligibility_mask=video_action_eligibility_mask,
            video_action_token_mask=video_action_token_mask,
            latent_text=latent_text,
            observation_key_keep=observation_key_keep,
            video_key_keep=video_key_keep,
        )
        velocity = backbone_output.video_velocity
    else:
        velocity = backbone.video_velocity_from_observation_cache(
            obs_latents,
            xt,
            t,
            text_emb,
            text_mask,
            *observation_cache,
            identical_observation_group_size=identical_observation_group_size,
            video_key_keep=video_key_keep,
        )
    return _guidance.combine_video_guidance_branches(
        velocity,
        xt,
        classifier_free_guidance_scale=classifier_free_guidance_scale,
        zero_action_guidance_scale=zero_action_guidance_scale,
        classifier_free_guidance_rescale=classifier_free_guidance_rescale,
        sigma=sigma,
    )


class VideoAndActionSamples(NamedTuple):
    """Jointly denoised future video latents and action chunks of `JointVideoModel.sample_video_and_actions`."""

    video_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]
    actions: at.Float[at.Array, "*b action_horizon action_dim"]


def _spread_schedule(
    num_stream_steps: int, num_steps: int
) -> tuple[at.Int[at.Array, " num_steps"], at.Bool[at.Array, " num_steps"]]:
    """Spread a stream's `num_stream_steps` evenly over `num_steps` shared steps.

    Returns, per shared step, the stream's schedule index (its current noise level) and whether it advances to the
    next one at that step; between advances the stream holds its noise level.
    """
    shared_steps = np.arange(num_steps)
    index = shared_steps * num_stream_steps // num_steps
    advances = (shared_steps + 1) * num_stream_steps // num_steps > index
    return jnp.asarray(index, dtype=jnp.int32), jnp.asarray(advances)


def generate_latents(
    model: JointVideoModel,
    batch: dict[str, Any],
    *,
    rng: at.KeyArrayLike,
    max_videos: int,
    classifier_free_guidance_scale: float | None = None,
    zero_action_guidance_scale: float | None = None,
    num_inference_steps_override: int | None = None,
    action_conditioning_duration_seconds: float | None = None,
    cache_observation_conditioning: bool = False,
    identical_observation_group_size: int = 1,
    serving_cache: ServingObservationCache | None = None,
    placeholder_gt_latents: bool = False,
    initial_noise: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"] | None = None,
) -> _video_base.GenerateLatentsOutput:
    if model.config.backbone_feature_depth is not None:
        raise ValueError(
            "Video generation is unavailable on a feature-only partial-depth backbone. Restore the trained "
            "action expert into a full-depth backbone for generated-future evaluation or inference."
        )
    cfg_scale = (
        float(model.config.classifier_free_guidance_scale)
        if classifier_free_guidance_scale is None
        else float(classifier_free_guidance_scale)
    )
    zero_action_scale = (
        float(model.config.zero_action_guidance_scale)
        if zero_action_guidance_scale is None
        else float(zero_action_guidance_scale)
    )
    if zero_action_scale < 0.0:
        raise ValueError(f"zero_action_guidance_scale must be nonnegative, got {zero_action_scale}.")
    if model.config.backbone.validation_solver == "pdd":
        if cfg_scale > 0.0 or zero_action_scale > 0.0:
            raise ValueError("The PDD student samples unguided: pass classifier_free_guidance_scale=0.0.")
        if not cache_observation_conditioning:
            raise ValueError(
                "The PDD sampler runs each pass on the observation cache: pass cache_observation_conditioning=True."
            )
    do_text_cfg = cfg_scale > 0.0
    do_zero_action_guidance = zero_action_scale > 0.0
    group_size = identical_observation_group_size
    if group_size < 1:
        raise ValueError(f"identical_observation_group_size must be >= 1, got {group_size}.")
    if cache_observation_conditioning:
        if (
            model.config.video_conditions_on_actions
            or model.config.proprio_dim is not None
            or action_conditioning_duration_seconds not in (None, 0.0)
        ):
            raise ValueError(
                "Cached video generation requires video_conditions_on_actions=False, "
                "proprio_dim=None, and no nonzero action-conditioning duration."
            )
        if do_zero_action_guidance:
            raise ValueError("Cached video generation does not support zero-action guidance.")
    if serving_cache is not None and not cache_observation_conditioning:
        raise ValueError("A serving cache requires cache_observation_conditioning=True.")
    with jax.named_scope("generate_latents"):
        required = ("observation_video", "text_embeddings", "text_embeddings_mask", "actions")
        for key in required:
            if key not in batch:
                raise KeyError(f"Expected batch key '{key}'.")
            if batch[key] is None:
                raise ValueError(f"Expected batch key '{key}' to be non-None.")
        negative_text_emb_value = batch.get("negative_text_embeddings")
        negative_text_mask_value = batch.get("negative_text_embeddings_mask")
        if (negative_text_emb_value is None) != (negative_text_mask_value is None):
            raise ValueError("negative_text_embeddings and negative_text_embeddings_mask must be provided together.")
        latent_text_masks_value = batch.get("latent_text_masks")
        latent_text_slots_value = batch.get("latent_text_slots")
        if (latent_text_masks_value is None) != (latent_text_slots_value is None):
            raise ValueError("latent_text_masks and latent_text_slots must be provided together.")
        uses_latent_text = latent_text_masks_value is not None
        use_stored_video_latents = "video_latents" in batch
        if placeholder_gt_latents and (use_stored_video_latents or "prediction_video" in batch):
            raise ValueError(
                "placeholder_gt_latents=True replaces the ground-truth future, so the batch must carry neither "
                "'video_latents' nor 'prediction_video'."
            )
        if not placeholder_gt_latents and not use_stored_video_latents and "prediction_video" not in batch:
            raise KeyError(
                "generate_latents batch must carry either 'prediction_video' (raw ground-truth "
                "pixels, VAE-encoded on-device) or 'video_latents' (precomputed by a latent-queue "
                "producer)."
            )

        obs_video = jnp.asarray(batch["observation_video"], dtype=model.dtype)
        text_emb = jnp.asarray(batch["text_embeddings"], dtype=jnp.float32)
        text_mask = jnp.asarray(batch["text_embeddings_mask"])
        actions = jnp.asarray(batch["actions"], dtype=jnp.float32)

        stored_gt_latents = None
        gt_video = None
        if use_stored_video_latents:
            stored_gt_latents = model.validated_stored_video_latents(batch["video_latents"])
            stored_t_lat = stored_gt_latents.shape[2]
            if stored_t_lat != model.config.num_video_latent_frames:
                raise ValueError(
                    f"Stored video_latents carry t_lat={stored_t_lat} latent frames, but the model expects "
                    f"{model.config.num_video_latent_frames} for pred_num_frames={model.config.pred_num_frames}. "
                    "The latent producer and the model config disagree on the prediction horizon."
                )
            batch_size = stored_gt_latents.shape[0]
        elif placeholder_gt_latents:
            batch_size = obs_video.shape[0]
        else:
            gt_video = jnp.asarray(batch["prediction_video"], dtype=model.dtype)
            batch_size = gt_video.shape[0]

        num_videos = min(max_videos, batch_size) if max_videos > 0 else batch_size
        obs_video = obs_video[:num_videos]
        if use_stored_video_latents:
            stored_gt_latents = stored_gt_latents[:num_videos]
        elif not placeholder_gt_latents:
            gt_video = gt_video[:num_videos]
        text_emb = text_emb[:num_videos]
        text_mask = text_mask[:num_videos]
        actions = actions[:num_videos]
        if uses_latent_text:
            latent_text_masks = jnp.asarray(latent_text_masks_value, dtype=jnp.bool_)[:num_videos]
            latent_text_slots = jnp.asarray(latent_text_slots_value, dtype=jnp.int32)[:num_videos]
        proprio = model.backbone_proprio(batch.get("state"))
        if proprio is not None:
            proprio = proprio[:num_videos]
        camera_present = batch.get("camera_present")
        if camera_present is not None:
            camera_present = jnp.asarray(camera_present, dtype=bool)[:num_videos]

        if model.config.video_conditioning_action_horizon is None:
            # Generation consumes only video_velocity. Under MoT drop actions on velocity-only
            # rollouts UNLESS action-conditioned video is on: with video_conditions_on_actions the
            # real chunk (and the eligibility mask) is piped on EVERY step.
            actions_for_backbone = (
                None
                if (model.config.mot_config is not None and not model.config.video_conditions_on_actions)
                else actions[:, None, :, :]
            )
        else:
            if "video_conditioning_actions" not in batch:
                raise KeyError(
                    "video_conditioning_action_horizon requires 'video_conditioning_actions' in the "
                    "generate_latents batch."
                )
            actions_for_backbone = jnp.asarray(batch["video_conditioning_actions"], dtype=jnp.float32)[
                :num_videos, None
            ]

        if num_videos % group_size:
            raise ValueError("Video batch must contain complete identical-observation groups.")
        if serving_cache is not None and group_size * serving_cache.num_observations != num_videos:
            raise ValueError(
                f"A serving cache of {serving_cache.num_observations} observations needs one group of "
                f"identical_observation_group_size={group_size} rows per observation; got {num_videos} rows."
            )
        if serving_cache is not None:
            obs_latents = serving_cache.repeated_observation_latents(num_videos)
        else:
            # Only the first row of each identical-observation group is encoded.
            obs_latents = jnp.repeat(model.encode_obs_latents(obs_video[::group_size]), group_size, axis=0)
        if serving_cache is not None or placeholder_gt_latents:
            # The ground-truth latents only seed the sampler's noise shape, so they are zeros of that
            # shape rather than an encode.
            _, latent_channels, _, latent_height, latent_width = obs_latents.shape
            gt_latents = jnp.zeros(
                (num_videos, latent_channels, model.config.num_video_latent_frames, latent_height, latent_width),
                dtype=model.dtype,
            )
        elif use_stored_video_latents:
            # Precomputed latents skip the on-device encode.
            gt_latents = stored_gt_latents
        else:
            # `gt_latents` come from the same encode training used so they live in the latent space the
            # rollout produces.
            gt_latents = jnp.repeat(
                model.encode_video_latents(obs_video[::group_size], gt_video[::group_size]), group_size, axis=0
            )

        if do_text_cfg:
            if negative_text_emb_value is not None:
                negative_text_emb = jnp.asarray(negative_text_emb_value, dtype=jnp.float32)[:num_videos]
                negative_text_mask = jnp.asarray(negative_text_mask_value)[:num_videos]
            elif model.config.backbone.uncond_text_embeddings_path is not None:
                negative_text_emb, negative_text_mask = model.get_uncond_embeddings(batch_size=num_videos)
            else:
                raise KeyError(
                    "classifier_free_guidance_scale > 0.0 requires either "
                    "'negative_text_embeddings' in the generate_latents batch "
                    "or `backbone.uncond_text_embeddings_path` set on the model config."
                )

        video_action_mask: jnp.ndarray | None = None
        video_action_token_mask: jnp.ndarray | None = None
        # Masks opening the whole action window, for the zero-action guidance branch.
        full_window_action_mask: jnp.ndarray | None = None
        full_window_action_token_mask: jnp.ndarray | None = None
        if model.config.video_conditions_on_actions:
            if "fps" not in batch:
                raise KeyError("video_conditions_on_actions=True requires 'fps' in the generate_latents batch.")
            fps_jnp = jnp.asarray(batch["fps"], dtype=jnp.float32)[:num_videos]
            if model.config.video_action_conditioning_durations_seconds:
                max_duration = max(model.config.video_action_conditioning_durations_seconds)
                duration = (
                    max_duration
                    if action_conditioning_duration_seconds is None
                    else float(action_conditioning_duration_seconds)
                )
                if not 0.0 <= duration <= max_duration:
                    raise ValueError(
                        f"action_conditioning_duration_seconds must lie in [0.0, {max_duration}], got {duration}."
                    )
                conditioning_durations_seconds = jnp.full((num_videos,), duration, dtype=jnp.float32)
                video_action_mask, video_action_token_mask = model.build_video_action_conditioning_masks(
                    fps_jnp, gt_latents.shape, conditioning_durations_seconds
                )
                if do_zero_action_guidance:
                    if duration != 0.0:
                        raise ValueError(
                            "zero_action_guidance_scale is only valid when action_conditioning_duration_seconds=0.0."
                        )
                    full_window_durations_seconds = jnp.full((num_videos,), max_duration, dtype=jnp.float32)
                    full_window_action_mask, full_window_action_token_mask = (
                        model.build_video_action_conditioning_masks(
                            fps_jnp, gt_latents.shape, full_window_durations_seconds
                        )
                    )
            else:
                if do_zero_action_guidance:
                    raise ValueError(
                        "zero_action_guidance_scale requires a model trained with "
                        "video_action_conditioning_durations_seconds."
                    )
                if action_conditioning_duration_seconds is not None:
                    raise ValueError(
                        "action_conditioning_duration_seconds requires a model trained with "
                        "video_action_conditioning_durations_seconds; this one conditions on the whole "
                        "action window."
                    )
                video_action_mask = model.build_video_action_eligibility_mask(fps_jnp, gt_latents.shape)
        elif do_zero_action_guidance:
            raise ValueError("zero_action_guidance_scale requires video_conditions_on_actions=True.")

        # Guidance branches are stacked along the batch axis once here, in the order
        # `_predict_video_velocity` expects (`[conditional | unconditional | zero-action]`);
        # `xt` is duplicated per step inside the loop. Text CFG differs only in the text
        # condition; zero-action guidance
        # keeps the text but zeroes the action window and opens its masks to the full duration.
        # Observation latents and proprio are shared by every branch.
        text_embedding_branches = [text_emb]
        text_mask_branches = [text_mask]
        latent_text_mask_branches = [latent_text_masks] if uses_latent_text else [None]
        latent_text_slot_branches = [latent_text_slots] if uses_latent_text else [None]
        action_branches = [actions_for_backbone]
        video_action_mask_branches = [video_action_mask]
        video_action_token_mask_branches = [video_action_token_mask]
        if do_text_cfg:
            text_embedding_branches.append(negative_text_emb)
            text_mask_branches.append(negative_text_mask.astype(text_mask.dtype))
            if uses_latent_text:
                negative_masks, negative_slots = _guidance.negative_prompt_latent_text(
                    latent_text_masks, latent_text_slots, negative_text_mask
                )
                latent_text_mask_branches.append(negative_masks)
                latent_text_slot_branches.append(negative_slots)
            action_branches.append(actions_for_backbone)
            video_action_mask_branches.append(video_action_mask)
            video_action_token_mask_branches.append(video_action_token_mask)
        if do_zero_action_guidance:
            # Zero-action guidance requires video_conditions_on_actions, which always pipes actions.
            assert actions_for_backbone is not None
            text_embedding_branches.append(text_emb)
            text_mask_branches.append(text_mask)
            latent_text_mask_branches.append(latent_text_mask_branches[0])
            latent_text_slot_branches.append(latent_text_slot_branches[0])
            action_branches.append(jnp.zeros_like(actions_for_backbone))
            video_action_mask_branches.append(full_window_action_mask)
            video_action_token_mask_branches.append(full_window_action_token_mask)
        num_guidance_branches = len(text_embedding_branches)
        step_batch_size = num_videos * num_guidance_branches

        def stack_branches(branches: list[jnp.ndarray | None]) -> jnp.ndarray | None:
            return None if branches[0] is None else jnp.concatenate(branches, axis=0)

        text_emb_for_step = stack_branches(text_embedding_branches)
        text_mask_for_step = stack_branches(text_mask_branches)
        from maxdiffusion.models.joint.engine import LatentTextSlots

        latent_text_for_step = (
            LatentTextSlots(
                masks=stack_branches(latent_text_mask_branches),
                latent_slots=stack_branches(latent_text_slot_branches),
                per_sample=True,
            )
            if uses_latent_text
            else None
        )
        actions_for_step = stack_branches(action_branches)
        video_action_mask_for_step = stack_branches(video_action_mask_branches)
        video_action_token_mask_for_step = stack_branches(video_action_token_mask_branches)
        obs_latents_for_step = stack_branches([obs_latents] * num_guidance_branches)
        proprio_for_step = stack_branches([proprio] * num_guidance_branches)
        observation_key_keep_for_step = stack_branches(
            [model.camera_key_keep(camera_present, obs_latents)] * num_guidance_branches
        )
        video_key_keep_for_step = stack_branches(
            [model.camera_key_keep(camera_present, gt_latents)] * num_guidance_branches
        )

        rng, noise_rng = jax.random.split(rng)
        if initial_noise is None:
            xt = jax.random.normal(noise_rng, gt_latents.shape, dtype=jnp.float32)
        else:
            if initial_noise.shape != gt_latents.shape:
                raise ValueError(
                    f"initial_noise must have the sampled latent shape {gt_latents.shape}, got {initial_noise.shape}."
                )
            xt = jnp.asarray(initial_noise, dtype=jnp.float32)

        observation_cache = None
        if serving_cache is not None:
            if serving_cache.cached_inputs is None:
                raise ValueError("This serving cache holds no video-generation K/V (experts-only or released).")
            cached_rows = serving_cache.cached_inputs.observation_tokens.shape[0]
            if cached_rows != num_guidance_branches * serving_cache.num_observations:
                raise ValueError(
                    f"The serving cache holds {cached_rows} rows for {serving_cache.num_observations} observations "
                    f"but this generation runs {num_guidance_branches} text-guidance branches; build it with "
                    "the same classifier_free_guidance_scale."
                )
            observation_cache = (serving_cache.cached_inputs, serving_cache.cached_kv)
        elif cache_observation_conditioning:
            # `num_videos % group_size == 0`, so striding the branch-stacked inputs by the group
            # size keeps exactly one representative row per (branch, group).
            observation_cache = model.backbone.precompute_main_backbone_kv(
                obs_latents_for_step[::group_size],
                text_emb_for_step[::group_size],
                text_mask_for_step[::group_size],
                proprio=None if proprio_for_step is None else proprio_for_step[::group_size],
                materialize_observation_cache=True,
                observation_key_keep=(
                    None if observation_key_keep_for_step is None else observation_key_keep_for_step[::group_size]
                ),
                latent_text=(
                    None
                    if latent_text_for_step is None
                    else LatentTextSlots(
                        masks=latent_text_for_step.masks[::group_size],
                        latent_slots=latent_text_for_step.latent_slots[::group_size],
                        per_sample=True,
                    )
                ),
            )

        def guided_velocity(xt_in, timestep, sigma):
            xt_for_step = jnp.concatenate([xt_in] * num_guidance_branches, axis=0)
            t = model.config.backbone.generation_timesteps(
                xt_for_step.shape, timestep, step_batch_size, model.backbone.patch_size
            )
            velocity = _predict_video_velocity(
                model.backbone,
                xt_for_step,
                t,
                obs_latents_for_step,
                actions_for_step,
                text_emb_for_step,
                text_mask_for_step,
                proprio_for_step,
                video_action_mask_for_step,
                classifier_free_guidance_scale=cfg_scale,
                zero_action_guidance_scale=zero_action_scale,
                classifier_free_guidance_rescale=model.config.classifier_free_guidance_rescale,
                sigma=sigma,
                video_action_token_mask=video_action_token_mask_for_step,
                observation_cache=observation_cache,
                identical_observation_group_size=group_size,
                latent_text=latent_text_for_step,
                observation_key_keep=observation_key_keep_for_step,
                video_key_keep=video_key_keep_for_step,
            )
            # Work around a bf16 fusion bug: with XLA free to fuse the backbone
            # forward into the scheduler update and across scan iterations, the
            # compiled denoising loop emits all-NaN latents even though the math is
            # finite (forcing a per-step materialization boundary removes the NaN).
            # optimization_barrier is a value-identity fence that forbids that
            # cross-op fusion/rewrite, materializing velocity and the loop carry each
            # step.
            return jax.lax.optimization_barrier(velocity)

        num_inference_steps = (
            model.config.backbone.validation_num_steps
            if num_inference_steps_override is None
            else int(num_inference_steps_override)
        )
        shift_override = model.config.backbone.validation_shift
        sampling_shift = shift_override if shift_override is not None else model.config.backbone.train_shift
        solver = model.config.backbone.validation_solver
        if solver == "unipc":
            from maxdiffusion.schedulers.scheduling_unipc_multistep_flax import FlaxUniPCMultistepScheduler

            unipc = FlaxUniPCMultistepScheduler(
                num_train_timesteps=model.config.backbone.num_train_timesteps,
                prediction_type="flow_prediction",
                use_flow_sigmas=True,
                flow_shift=model.config.backbone.train_shift,
            )
            scheduler_state = unipc.create_state()
            scheduler_state = unipc.set_timesteps(
                scheduler_state,
                num_inference_steps=num_inference_steps,
                shape=xt.shape,
                flow_shift=sampling_shift,
            )

            timesteps = jnp.asarray(scheduler_state.timesteps, dtype=jnp.int32)

            # `scan` requires a carry with stable pytree structure; replace the
            # `None` placeholders left by `set_timesteps` with arrays of the shapes
            # `unipc.step` produces.
            scheduler_state = scheduler_state.replace(
                step_index=jnp.int32(0),
                last_sample=jnp.zeros_like(xt, dtype=jnp.float32),
            )

            def unipc_step(carry, step_idx):
                xt_in, sched = carry
                t_scalar = timesteps[step_idx]
                velocity = guided_velocity(xt_in, t_scalar, sched.sigmas[step_idx])
                xt_out, sched_out = unipc.step(sched, velocity, t_scalar, xt_in).to_tuple()
                # The fence must cover the scheduler state as well: UniPC's multistep update reads
                # its stored model-output history, and on TPU letting XLA fuse that history across
                # scan iterations again yields all-NaN latents from finite math.
                xt_out, sched_out = jax.lax.optimization_barrier((xt_out, sched_out))
                return (xt_out, sched_out), None

            (xt, _), _ = jax.lax.scan(
                unipc_step,
                (xt, scheduler_state),
                jnp.arange(num_inference_steps, dtype=jnp.int32),
            )
        elif solver == "euler":
            euler_sigmas = jnp.asarray(
                _schedulers.flow_euler_sigmas(
                    num_inference_steps, sampling_shift, model.config.backbone.validation_shift_terminal
                )
            )

            def euler_step(xt_in, step_idx):
                sigma = euler_sigmas[step_idx]
                velocity = guided_velocity(xt_in, sigma * model.config.backbone.num_train_timesteps, sigma)
                xt_out = xt_in + (euler_sigmas[step_idx + 1] - sigma) * velocity
                return jax.lax.optimization_barrier(xt_out), None

            xt, _ = jax.lax.scan(euler_step, xt, jnp.arange(num_inference_steps, dtype=jnp.int32))
        elif solver == "pdd":
            # One student forward per block, its heads fused over the block's intervals (`joint/pdd.py`); the
            # student was distilled from the guided teacher, so it runs a single unguided branch.
            pdd = model.config.pdd
            if pdd is None:
                raise ValueError("validation_solver='pdd' needs config.pdd.")
            assert num_guidance_branches == 1
            assert observation_cache is not None
            grid = pdd.sigma_grid()
            interval_step = jnp.asarray(_pdd.interval_steps(grid), dtype=jnp.float32)
            nodes = pdd.block_nodes(num_inference_steps)
            for start, end in itertools.pairwise(nodes):
                timesteps = model.config.backbone.generation_timesteps(
                    xt.shape,
                    grid[start] * model.config.backbone.num_train_timesteps,
                    step_batch_size,
                    model.backbone.patch_size,
                )
                hidden = model.backbone.video_hidden_from_observation_cache(
                    obs_latents_for_step,
                    xt.astype(model.dtype),
                    timesteps,
                    text_emb_for_step,
                    text_mask_for_step,
                    *observation_cache,
                    identical_observation_group_size=group_size,
                    video_key_keep=video_key_keep_for_step,
                )
                weights = jnp.broadcast_to(
                    _pdd.block_weights(interval_step, start, end), (step_batch_size, pdd.num_intervals)
                )
                advance = _pdd.tokens_to_latents(model.pdd_heads.weighted(hidden, weights), xt.shape)
                xt = jax.lax.optimization_barrier(xt + advance)
        else:
            raise ValueError(f"Unknown validation_solver {solver!r}.")

        return _video_base.GenerateLatentsOutput(
            predicted=xt,
            gt=gt_latents,
        )


def sample_video_and_actions(
    model: JointVideoModel,
    batch: dict[str, Any],
    *,
    rng: at.KeyArrayLike,
    num_video_steps: int | None = None,
    num_action_steps: int | None = None,
    classifier_free_guidance_scale: float | None = None,
) -> VideoAndActionSamples:
    if model.config.expert_video_conditioning != "joint_denoising":
        raise ValueError("sample_video_and_actions requires expert_video_conditioning='joint_denoising'.")
    if model.config.backbone.validation_solver != "euler":
        raise ValueError(
            "sample_video_and_actions steps the video with Euler; the backbone's validation_solver is "
            f"{model.config.backbone.validation_solver!r}."
        )
    assert model.flow_infer_scheduler is not None
    assert model.flow_expert_name is not None
    num_video_steps = model.config.backbone.validation_num_steps if num_video_steps is None else int(num_video_steps)
    num_action_steps = model.config.flow_validation_num_steps if num_action_steps is None else int(num_action_steps)
    if num_video_steps <= 0 or num_action_steps <= 0:
        raise ValueError(f"Step counts must be positive, got {num_video_steps} and {num_action_steps}.")
    cfg_scale = (
        float(model.config.classifier_free_guidance_scale)
        if classifier_free_guidance_scale is None
        else float(classifier_free_guidance_scale)
    )
    with jax.named_scope("sample_video_and_actions"):
        for key in ("observation_video", "text_embeddings", "text_embeddings_mask"):
            if batch.get(key) is None:
                raise KeyError(f"Expected batch key '{key}'.")
        latent_text_masks = batch.get("latent_text_masks")
        latent_text_slots = batch.get("latent_text_slots")
        if (latent_text_masks is None) != (latent_text_slots is None):
            raise ValueError("latent_text_masks and latent_text_slots must be provided together.")
        if (latent_text_masks is None) != (model.config.num_latent_text_slots is None):
            raise ValueError("Per-latent prompts must be in the batch exactly when the model uses them.")

        obs_latents = model.encode_obs_latents(jnp.asarray(batch["observation_video"], dtype=model.dtype))
        num_rows, latent_channels, _, latent_height, latent_width = obs_latents.shape
        text_emb = jnp.asarray(batch["text_embeddings"], dtype=jnp.float32)
        text_mask = jnp.asarray(batch["text_embeddings_mask"])
        proprio = model.backbone_proprio(batch.get("state"))
        arm_present = batch.get("arm_present")
        expert_history_inputs = model.expert_history_inputs_from_batch(batch)
        # Under `mask_absent_arms` an absent arm's action dimensions stay zero through sampling, as in training.
        action_keep = model.present_arm_action_keep(arm_present)

        # Guidance branches stacked along the batch axis, `[conditional | unconditional]`, as in
        # `generate_latents`; the unconditional rows give every latent the negative prompt.
        text_embedding_branches, text_mask_branches = [text_emb], [text_mask]
        latent_text_mask_branches = [None if latent_text_masks is None else jnp.asarray(latent_text_masks, jnp.bool_)]
        latent_text_slot_branches = [None if latent_text_slots is None else jnp.asarray(latent_text_slots, jnp.int32)]
        if cfg_scale > 0.0:
            if batch.get("negative_text_embeddings") is not None:
                negative_text_emb = jnp.asarray(batch["negative_text_embeddings"], dtype=jnp.float32)
                negative_text_mask = jnp.asarray(batch["negative_text_embeddings_mask"])
            else:
                negative_text_emb, negative_text_mask = model.get_uncond_embeddings(batch_size=num_rows)
            text_embedding_branches.append(negative_text_emb)
            text_mask_branches.append(negative_text_mask.astype(text_mask.dtype))
            if latent_text_mask_branches[0] is not None:
                negative_masks, negative_slots = _guidance.negative_prompt_latent_text(
                    latent_text_mask_branches[0], latent_text_slot_branches[0], negative_text_mask
                )
                latent_text_mask_branches.append(negative_masks)
                latent_text_slot_branches.append(negative_slots)
        num_branches = len(text_embedding_branches)

        def repeat_over_branches(rows: jnp.ndarray | None) -> jnp.ndarray | None:
            return None if rows is None else jnp.concatenate([rows] * num_branches, axis=0)

        from maxdiffusion.models.joint.engine import LatentTextSlots

        latent_text = (
            None
            if latent_text_mask_branches[0] is None
            else LatentTextSlots(
                masks=jnp.concatenate(latent_text_mask_branches, axis=0),
                latent_slots=jnp.concatenate(latent_text_slot_branches, axis=0),
                per_sample=True,
            )
        )
        text_for_step = jnp.concatenate(text_embedding_branches, axis=0)
        text_mask_for_step = jnp.concatenate(text_mask_branches, axis=0)
        obs_latents_for_step = repeat_over_branches(obs_latents)
        proprio_for_step = repeat_over_branches(proprio)
        expert_history_inputs_for_step = jax.tree.map(repeat_over_branches, expert_history_inputs)

        num_steps = max(num_video_steps, num_action_steps)
        video_sigmas = jnp.asarray(
            _schedulers.flow_euler_sigmas(
                num_video_steps,
                model.config.backbone.train_shift
                if model.config.backbone.validation_shift is None
                else model.config.backbone.validation_shift,
                model.config.backbone.validation_shift_terminal,
            )
        )
        action_timesteps, action_deltas = model.flow_infer_scheduler.build_inference_schedule(num_action_steps)
        video_index, video_advances = _spread_schedule(num_video_steps, num_steps)
        action_index, action_advances = _spread_schedule(num_action_steps, num_steps)

        video_noise_rng, action_noise_rng = jax.random.split(rng)
        video_xt = jax.random.normal(
            video_noise_rng,
            (num_rows, latent_channels, model.config.num_video_latent_frames, latent_height, latent_width),
            dtype=jnp.float32,
        )
        action_xt = jax.random.normal(
            action_noise_rng, (num_rows, model.config.action_horizon, model.config.action_dim), dtype=jnp.float32
        )
        if action_keep is not None:
            action_xt = jnp.where(action_keep[:, None, :], action_xt, jnp.zeros_like(action_xt))
        camera_present = batch.get("camera_present")
        observation_key_keep_for_step = repeat_over_branches(model.camera_key_keep(camera_present, obs_latents))
        video_key_keep_for_step = repeat_over_branches(model.camera_key_keep(camera_present, video_xt))

        def joint_step(carry, step):
            video_xt, action_xt = carry
            video_sigma = video_sigmas[video_index[step]]
            action_timestep = jnp.broadcast_to(action_timesteps[action_index[step]], (num_rows,))
            video_xt_for_step = repeat_over_branches(video_xt)
            flow_inputs = {
                "noised_input": repeat_over_branches(action_xt)[:, None].astype(model.dtype),
                "diffusion_timestep": repeat_over_branches(action_timestep),
                **expert_history_inputs_for_step,
            }
            backbone_output = model.backbone(
                observation_latents=obs_latents_for_step,
                actions=None,
                video_latents=video_xt_for_step.astype(model.dtype),
                timesteps=model.config.backbone.generation_timesteps(
                    video_xt_for_step.shape,
                    video_sigma * model.config.backbone.num_train_timesteps,
                    num_rows * num_branches,
                    model.backbone.patch_size,
                ),
                cross_attn_context=text_for_step,
                cross_attn_mask=text_mask_for_step,
                proprio=proprio_for_step,
                deterministic=True,
                flow_expert_inputs={model.flow_expert_name: flow_inputs},
                latent_text=latent_text,
                observation_key_keep=observation_key_keep_for_step,
                video_key_keep=video_key_keep_for_step,
            )
            video_velocity = _guidance.combine_video_guidance_branches(
                backbone_output.video_velocity,
                video_xt_for_step,
                classifier_free_guidance_scale=cfg_scale,
                zero_action_guidance_scale=0.0,
                classifier_free_guidance_rescale=model.config.classifier_free_guidance_rescale,
                sigma=video_sigma,
            )
            action_velocity = model.action_velocity(backbone_output)[:num_rows, 0].astype(jnp.float32)
            # The same bf16 fusion fence as `generate_latents`: materialize each step's velocities.
            video_velocity, action_velocity = jax.lax.optimization_barrier((video_velocity, action_velocity))
            next_video_xt = video_xt + (video_sigmas[video_index[step] + 1] - video_sigma) * video_velocity
            next_action_xt = model.flow_infer_scheduler.step(
                action_velocity, action_deltas[action_index[step]], action_xt
            )
            video_xt = jnp.where(video_advances[step], next_video_xt, video_xt)
            action_xt = jnp.where(action_advances[step], next_action_xt, action_xt)
            if action_keep is not None:
                action_xt = jnp.where(action_keep[:, None, :], action_xt, jnp.zeros_like(action_xt))
            return jax.lax.optimization_barrier((video_xt, action_xt)), None

        (video_xt, action_xt), _ = jax.lax.scan(
            joint_step, (video_xt, action_xt), jnp.arange(num_steps, dtype=jnp.int32)
        )
        return VideoAndActionSamples(video_latents=video_xt, actions=action_xt)


def generate_future_latents(
    model: JointVideoModel,
    observation: _model.Observation,
    *,
    rng: at.KeyArrayLike,
    classifier_free_guidance_scale: float | None = None,
    num_inference_steps_override: int | None = None,
    cache_observation_conditioning: bool | None = None,
    identical_observation_group_size: int = 1,
    serving_cache: ServingObservationCache | None = None,
    camera_present: at.Bool[at.Array, "*b 3"] | None = None,
) -> at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]:
    generation_batch = model.serving_generation_batch(observation)
    if camera_present is not None:
        generation_batch["camera_present"] = camera_present
    batch_size = generation_batch["observation_video"].shape[0]
    action_conditioning_duration_seconds = None
    if model.config.video_conditions_on_actions:
        if 0.0 not in model.config.video_action_conditioning_durations_seconds:
            raise ValueError(
                "Observation-only future generation requires a trained zero-duration video action conditioning branch."
            )
        # At zero duration every action token and video-to-action edge is masked, so the
        # numerical FPS value cannot affect the generated future.
        generation_batch["fps"] = jnp.ones((batch_size,), dtype=jnp.float32)
        action_conditioning_duration_seconds = 0.0

    if cache_observation_conditioning is None:
        cache_observation_conditioning = model.supports_cached_video_generation()
    output = model.generate_latents(
        generation_batch,
        rng=rng,
        max_videos=batch_size,
        classifier_free_guidance_scale=classifier_free_guidance_scale,
        num_inference_steps_override=num_inference_steps_override,
        action_conditioning_duration_seconds=action_conditioning_duration_seconds,
        cache_observation_conditioning=cache_observation_conditioning,
        identical_observation_group_size=identical_observation_group_size,
        serving_cache=serving_cache,
        placeholder_gt_latents=True,
    )
    return output.predicted
