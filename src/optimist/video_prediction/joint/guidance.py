"""Prompt layout and guidance shared by video sampling and the PDD teacher."""

from __future__ import annotations

import jax.numpy as jnp

from optimist_core import array_typing as at


def negative_prompt_latent_text(
    latent_text_masks: at.Bool[at.Array, "*b slots text_tokens"],
    latent_text_slots: at.Int[at.Array, "*b latents"],
    negative_text_mask: at.Bool[at.Array, "*b text_tokens"],
) -> tuple[at.Bool[at.Array, "*b slots text_tokens"], at.Int[at.Array, "*b latents"]]:
    """The per-latent prompts of an unconditional guidance row: every latent reads slot 0, which holds the negative
    prompt."""
    masks = jnp.zeros_like(latent_text_masks).at[:, 0].set(negative_text_mask.astype(jnp.bool_))
    return masks, jnp.zeros_like(latent_text_slots)


def combine_video_guidance_branches(
    velocity: at.Float[at.Array, "step_batch latent_channels latent_frames latent_height latent_width"],
    xt: at.Float[at.Array, "step_batch latent_channels latent_frames latent_height latent_width"],
    *,
    classifier_free_guidance_scale: float,
    zero_action_guidance_scale: float,
    classifier_free_guidance_rescale: float,
    sigma: at.Float[at.Array, ""] | None,
) -> at.Float[at.Array, "output_batch latent_channels latent_frames latent_height latent_width"]:
    """Combine branch-stacked video velocities into the guided velocity.

    `velocity` and `xt` stack the guidance branches along the leading axis in the order
    `[conditional | unconditional (if text CFG) | zero-action (if zero-action guidance)]`, each `output_batch` rows.
    The result is `v_uncond + s_cfg * (v_cond - v_uncond) + s_zero * (v_cond - v_zero)`, with `v_uncond := v_cond`
    when text CFG is off. `classifier_free_guidance_rescale` (see `JointVideoModelConfig`) then rescales the guided
    velocity through the clean-sample estimates `xt - sigma * v`, which needs the current `sigma`.
    """
    num_guidance_branches = 1 + int(classifier_free_guidance_scale > 0.0) + int(zero_action_guidance_scale > 0.0)
    branch_velocities = iter(jnp.split(velocity, num_guidance_branches, axis=0))
    conditional_velocity = next(branch_velocities)
    guided_velocity = conditional_velocity
    if classifier_free_guidance_scale > 0.0:
        unconditional_velocity = next(branch_velocities)
        guided_velocity = unconditional_velocity + classifier_free_guidance_scale * (
            conditional_velocity - unconditional_velocity
        )
    if zero_action_guidance_scale > 0.0:
        zero_action_velocity = next(branch_velocities)
        guided_velocity = guided_velocity + zero_action_guidance_scale * (conditional_velocity - zero_action_velocity)
    if classifier_free_guidance_rescale > 0.0:
        if sigma is None:
            raise ValueError("classifier_free_guidance_rescale needs the current sigma.")
        conditional_xt = jnp.split(xt, num_guidance_branches, axis=0)[0].astype(jnp.float32)
        guided_x0 = conditional_xt - sigma * guided_velocity.astype(jnp.float32)
        conditional_x0 = conditional_xt - sigma * conditional_velocity.astype(jnp.float32)
        per_sample_axes = tuple(range(1, guided_x0.ndim))
        rescaled_x0 = guided_x0 * (
            jnp.std(conditional_x0, axis=per_sample_axes, keepdims=True)
            / jnp.std(guided_x0, axis=per_sample_axes, keepdims=True)
        )
        guided_x0 = (
            classifier_free_guidance_rescale * rescaled_x0 + (1.0 - classifier_free_guidance_rescale) * guided_x0
        )
        guided_velocity = (conditional_xt - guided_x0) / sigma
    return guided_velocity
