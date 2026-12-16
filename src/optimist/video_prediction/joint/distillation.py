"""Frozen teacher predictions and per-block PDD student training."""

from __future__ import annotations

from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from optimist.value_functions import base_value_functions as _value_fn
from optimist.video_prediction.joint import guidance as _guidance
from optimist.video_prediction.joint import losses as _losses
from optimist.video_prediction.joint import pdd as _pdd
from optimist_core import array_typing as at

if TYPE_CHECKING:
    from optimist.video_prediction.joint.model import JointVideoModel
    from optimist.video_prediction.joint.model import ObservationConditioning


def build_pdd_teacher_backbone(model: JointVideoModel) -> nnx.Module:
    if not _pdd.distills(model.config.pdd):
        raise ValueError("Only a PDD student under distillation (config.pdd.distill) has a teacher backbone.")
    return model.config.backbone.build_backbone(
        model.config,
        rngs=nnx.Rngs(0),
        dtype=model.dtype,
        weights_dtype=jnp.bfloat16,
        mesh=model.mesh,
        with_recompute=False,
        variant_kwargs=model.backbone_variant_kwargs,
    )


def _pdd_video_hidden(
    model: JointVideoModel,
    backbone: nnx.Module,
    inputs: ObservationConditioning,
    xt: at.Float[at.Array, "b latent_channels latent_frames latent_height latent_width"],
    sigma: at.Float[at.Array, " b"],
    *,
    actions_for_backbone: jnp.ndarray | None,
    observation_key_keep: jnp.ndarray | None,
    video_key_keep: jnp.ndarray | None,
) -> at.Float[at.Array, "b tokens inner_dim"]:
    """The trunk's video tokens before the output projection, at per-row noise levels `sigma`."""
    return backbone(
        observation_latents=inputs.obs_latents,
        actions=actions_for_backbone,
        video_latents=xt.astype(model.dtype),
        timesteps=sigma.astype(jnp.float32) * float(model.config.backbone.num_train_timesteps),
        cross_attn_context=inputs.text_emb,
        cross_attn_mask=inputs.text_mask,
        proprio=inputs.proprio,
        deterministic=True,
        latent_text=inputs.latent_text(),
        observation_key_keep=observation_key_keep,
        video_key_keep=video_key_keep,
        return_video_hidden=True,
    ).video_hidden


def _pdd_teacher_velocity(
    model: JointVideoModel,
    teacher: nnx.Module,
    inputs: ObservationConditioning,
    xt: at.Float[at.Array, "b latent_channels latent_frames latent_height latent_width"],
    sigma: at.Float[at.Array, " b"],
    *,
    actions_for_backbone: jnp.ndarray | None,
    observation_key_keep: jnp.ndarray | None,
    video_key_keep: jnp.ndarray | None,
) -> at.Float[at.Array, "b latent_channels latent_frames latent_height latent_width"]:
    """The teacher's guided velocity as served (`_guidance.combine_video_guidance_branches` with the PDD guidance scale and
    rescale against the PDD negative prompt), with each row at its own noise level."""
    pdd = model.config.pdd
    assert pdd is not None
    assert pdd.negative_text_embeddings_path is not None, "Only a PDD student under distillation has a teacher."
    batch_size = xt.shape[0]
    negative_emb, negative_mask = model.load_uncond_embeddings(pdd.negative_text_embeddings_path)
    negative_emb = jnp.broadcast_to(
        jnp.asarray(negative_emb, dtype=inputs.text_emb.dtype)[None], (batch_size, *negative_emb.shape)
    )
    negative_mask = jnp.broadcast_to(
        jnp.asarray(negative_mask, dtype=inputs.text_mask.dtype)[None], (batch_size, negative_mask.shape[0])
    )
    if negative_emb.shape[1] != inputs.text_emb.shape[1]:
        raise ValueError(
            f"The negative prompt has {negative_emb.shape[1]} text tokens but the batch packs "
            f"{inputs.text_emb.shape[1]}; encode it at the training text length."
        )
    latent_text = None
    if inputs.latent_text_masks is not None:
        from maxdiffusion.models.joint.engine import LatentTextSlots

        negative_masks, negative_slots = _guidance.negative_prompt_latent_text(
            inputs.latent_text_masks, inputs.latent_text_slots, negative_mask
        )
        latent_text = LatentTextSlots(
            masks=jnp.concatenate([inputs.latent_text_masks, negative_masks], axis=0),
            latent_slots=jnp.concatenate([inputs.latent_text_slots, negative_slots], axis=0),
            per_sample=True,
        )

    def both_branches(value: jnp.ndarray | None) -> jnp.ndarray | None:
        return None if value is None else jnp.concatenate([value, value], axis=0)

    xt_branches = both_branches(xt)
    sigma_branches = both_branches(sigma.astype(jnp.float32))
    velocity = teacher(
        observation_latents=both_branches(inputs.obs_latents),
        actions=both_branches(actions_for_backbone),
        video_latents=xt_branches.astype(model.dtype),
        timesteps=sigma_branches * float(model.config.backbone.num_train_timesteps),
        cross_attn_context=jnp.concatenate([inputs.text_emb, negative_emb], axis=0),
        cross_attn_mask=jnp.concatenate([inputs.text_mask, negative_mask], axis=0),
        proprio=both_branches(inputs.proprio),
        deterministic=True,
        latent_text=latent_text,
        observation_key_keep=both_branches(observation_key_keep),
        video_key_keep=both_branches(video_key_keep),
    ).video_velocity
    return _guidance.combine_video_guidance_branches(
        velocity,
        xt_branches,
        classifier_free_guidance_scale=pdd.teacher_guidance_scale,
        zero_action_guidance_scale=0.0,
        classifier_free_guidance_rescale=pdd.teacher_guidance_rescale,
        sigma=sigma.astype(jnp.float32)[:, None, None, None, None],
    )


def compute_pdd_loss(
    model: JointVideoModel,
    transition: _value_fn.Transition,
    *,
    teacher: nnx.Module,
    step: at.Int[at.ArrayLike, ""],
    rng: at.KeyArrayLike,
) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
    pdd = model.config.pdd
    if pdd is None:
        raise ValueError("compute_pdd_loss needs config.pdd.")
    if not pdd.distill:
        raise ValueError("compute_pdd_loss needs config.pdd.distill: this model's PDD heads are already distilled.")
    if transition.observation_latents is None or transition.video_latents is None:
        raise ValueError("PDD trains from latent-queue batches carrying observation_latents and video_latents.")
    inputs = model.prepare_observation_conditioning(transition)
    latent_shape = tuple(transition.video_latents.shape)
    batch_size = latent_shape[0]
    actions_for_backbone = jnp.asarray(transition.action, dtype=model.dtype)[:, None, :, :]
    observation_key_keep = model.camera_key_keep(transition.camera_present, inputs.obs_latents)
    video_key_keep = model.camera_key_keep(transition.camera_present, jax.ShapeDtypeStruct(latent_shape, model.dtype))
    hidden_kwargs = {
        "actions_for_backbone": actions_for_backbone,
        "observation_key_keep": observation_key_keep,
        "video_key_keep": video_key_keep,
    }

    sigmas = jnp.asarray(pdd.sigma_grid(), dtype=jnp.float32)
    interval_step = jnp.asarray(_pdd.interval_steps(pdd.sigma_grid()), dtype=jnp.float32)
    block_start = (jnp.asarray(step, dtype=jnp.int32) % pdd.num_phases) * pdd.min_block_intervals
    noise_rng, head_rng = jax.random.split(rng)

    # The walk reads stopped copies of the student's parameters: no gradient flows through it, and reverse-mode
    # differentiation cannot cross its dynamic trip count.
    backbone_graphdef, backbone_state = nnx.split(model.backbone)
    walk_backbone = nnx.merge(backbone_graphdef, jax.tree.map(jax.lax.stop_gradient, backbone_state))
    heads_graphdef, heads_state = nnx.split(model.pdd_heads)
    stopped_heads = nnx.merge(heads_graphdef, jax.tree.map(jax.lax.stop_gradient, heads_state))

    def walk_block(block: jnp.ndarray, xt: jnp.ndarray) -> jnp.ndarray:
        start = block * pdd.min_block_intervals
        hidden = _pdd_video_hidden(
            model, walk_backbone, inputs, xt, jnp.full((batch_size,), sigmas[start]), **hidden_kwargs
        )
        weights = jnp.broadcast_to(
            _pdd.block_weights(interval_step, start, start + pdd.min_block_intervals),
            (batch_size, pdd.num_intervals),
        )
        advance = _pdd.tokens_to_latents(stopped_heads.weighted(hidden, weights), latent_shape)
        # Same TPU bf16 fusion workaround as the sampler's denoising loop.
        return jax.lax.optimization_barrier(xt + advance)

    noise = jax.random.normal(noise_rng, latent_shape, dtype=jnp.float32)
    start_state = jax.lax.stop_gradient(jax.lax.fori_loop(0, block_start // pdd.min_block_intervals, walk_block, noise))

    start_sigma = jnp.full((batch_size,), sigmas[block_start])
    hidden = _pdd_video_hidden(model, model.backbone, inputs, start_state, start_sigma, **hidden_kwargs)
    num_reachable_heads = jnp.minimum(pdd.max_block_intervals, pdd.num_intervals - block_start)
    head_index = block_start + jax.random.randint(head_rng, (batch_size,), 0, num_reachable_heads)

    prefix = _pdd.block_weights(interval_step, jnp.full((batch_size,), block_start), head_index)
    head_state = jax.lax.stop_gradient(
        start_state
        + _pdd.tokens_to_latents(stopped_heads.weighted(jax.lax.stop_gradient(hidden), prefix), latent_shape)
    )
    target = jax.lax.stop_gradient(
        _pdd_teacher_velocity(model, teacher, inputs, head_state, sigmas[head_index], **hidden_kwargs)
    )
    prediction = _pdd.tokens_to_latents(model.pdd_heads.single(hidden, head_index), latent_shape)

    present_cells = model.present_camera_cells(transition.camera_present, prediction)
    per_sample_loss = jnp.mean(
        _losses.mean_over_present_cells(_losses.float32_squared_error(prediction, target), present_cells), axis=1
    )
    head_offset = head_index - block_start
    within_min_block = (head_offset < pdd.min_block_intervals).astype(jnp.float32)
    info = {
        "pdd_loss": jnp.mean(per_sample_loss),
        "pdd_block_start": block_start.astype(jnp.float32),
        "pdd_loss_first_min_block": jnp.sum(per_sample_loss * within_min_block)
        / jnp.maximum(jnp.sum(within_min_block), 1.0),
        "pdd_loss_beyond_min_block": jnp.sum(per_sample_loss * (1.0 - within_min_block))
        / jnp.maximum(jnp.sum(1.0 - within_min_block), 1.0),
        "pdd_target_rms": jnp.sqrt(jnp.mean(jnp.square(target))),
    }
    return per_sample_loss, info
