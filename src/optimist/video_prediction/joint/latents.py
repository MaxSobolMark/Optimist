"""VAE-agnostic latent orchestration of the joint video models.

These helpers decide which frames each latent is encoded from, assemble the encode windows, and derive the
latent-level masks, given only a per-clip encode function and the VAE's temporal downsample factor. They assume a
causal video VAE that encodes its first input frame alone and every following `vae_temporal_downsample_factor`
frames into one latent.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from optimist_core import array_typing as at

if TYPE_CHECKING:
    from optimist.video_prediction.joint.config import JointVideoModelConfig


@dataclasses.dataclass(frozen=True)
class LatentStats:
    """Per-channel VAE latent normalization stats.

    A frozen dataclass, so nnx treats it as a single static field of the model. Stored as a plain dict, tuple or
    list, nnx would track the stats as a graph subgraph whose metadata desyncs across `eval_shape` and `jit` init
    (`ValueError: pytree structure error: different pytree metadata at key path pjit out_shardings.critic.model_def`).
    """

    mean: tuple[float, ...]
    std: tuple[float, ...]


def check_obs_video_matches_history(
    config: JointVideoModelConfig, obs_video: at.Float[at.Array, "*b 3 observation_frames height width"]
) -> None:
    """Raise unless `obs_video` carries exactly one frame per history offset the obs descriptors reference."""
    history_offsets = config.latent_layout.history_offsets
    if obs_video.shape[2] != len(history_offsets):
        raise ValueError(
            f"observation_video carries {obs_video.shape[2]} frames but the latent descriptors reference "
            f"{len(history_offsets)} distinct history offsets ({history_offsets}); the data view must load "
            f"exactly these second-offsets in ascending temporal order."
        )


def encode_obs_and_prediction_latents(
    config: JointVideoModelConfig,
    encode_composite_video: Callable[
        [at.Float[at.Array, "*b 3 frames height width"]],
        at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"],
    ],
    obs_video: at.Float[at.Array, "*b 3 observation_frames height width"],
    pred_video: at.Float[at.Array, "*b 3 prediction_frames height width"],
) -> tuple[
    at.Float[at.Array, "*b latent_channels observation_latent_frames latent_height latent_width"],
    at.Float[at.Array, "*b latent_channels prediction_latent_frames latent_height latent_width"],
]:
    """One VAE pass yielding both the obs-token latents and the prediction-target latents.

    Only valid under `video_latent_decode_mode == "obs_latents_joint"`: the single prediction
    descriptor's chunks are the observation descriptor's chunks continued onto the grid, so
    the causal fresh-cache encode of the combined window emits the observation latents in its
    leading slots and the prediction latents in the rest. Running the observation descriptor
    separately would re-encode the same history frames for identical latents. Any encode that
    must reproduce the model's online latents goes through this function; `encode_composite_video`
    is the per-clip VAE encode.
    """
    if config.video_latent_decode_mode != "obs_latents_joint":
        raise ValueError(
            "A shared observation+prediction encode requires the prediction descriptor to continue "
            f"the observation encode (video_latent_decode_mode={config.video_latent_decode_mode!r})."
        )
    layout = config.latent_layout
    assert layout.pred_descriptors is not None
    assert layout.pred_descriptor_windows is not None
    (obs_descriptor,) = layout.obs_descriptors
    (pred_descriptor,) = layout.pred_descriptors
    (pred_window,) = layout.pred_descriptor_windows
    check_obs_video_matches_history(config, obs_video)
    if pred_video.shape[2] != config.pred_num_frames:
        raise ValueError(
            f"prediction_video carries {pred_video.shape[2]} frames, expected pred_num_frames={config.pred_num_frames}."
        )
    combined = jnp.concatenate([obs_video, pred_video], axis=2)
    latents = encode_composite_video(jnp.take(combined, np.asarray(pred_window), axis=2))
    num_slots = len(pred_descriptor.chunks)
    if latents.shape[2] != num_slots:
        raise ValueError(
            f"VAE produced {latents.shape[2]} latent slots for a {num_slots}-chunk descriptor window; "
            "the chunk partition does not match the VAE's temporal mapping."
        )
    num_obs_slots = len(obs_descriptor.chunks)
    return latents[:, :, :num_obs_slots], latents[:, :, num_obs_slots:]


def encode_successor_observation_latents(
    config: JointVideoModelConfig,
    encode_composite_video: Callable[
        [at.Float[at.Array, "*b 3 frames height width"]],
        at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"],
    ],
    pred_video: at.Float[at.Array, "*b 3 prediction_frames height width"],
) -> at.Float[at.Array, "*b latent_channels observation_latent_frames latent_height latent_width"]:
    """The observation latents of the successor state: the observation whose current frame is `pred_video`'s last.

    The prediction video ends with that observation's history frames, which `config`'s
    `external_successor_observation_latents` validation guarantees. Those frames are encoded as a clip of their own
    rather than sliced from the prediction video's latents: a causal encoder's latents depend on where the clip
    starts, and an observation's encode starts at its first history frame. `encode_composite_video` is the per-clip
    VAE encode.
    """
    if not config.external_successor_observation_latents:
        raise ValueError("Successor observation latents need external_successor_observation_latents.")
    if pred_video.shape[2] != config.pred_num_frames:
        raise ValueError(
            f"prediction_video carries {pred_video.shape[2]} frames, expected pred_num_frames={config.pred_num_frames}."
        )
    layout = config.latent_layout
    latents = encode_composite_video(pred_video[:, :, -len(layout.history_offsets) :])
    if latents.shape[2] != layout.num_obs_latents:
        raise ValueError(
            f"VAE produced {latents.shape[2]} latent slots for the {layout.num_obs_latents} observation latents."
        )
    return latents


def video_latents_pad_mask(
    config: JointVideoModelConfig, image_is_pad: at.Bool[at.Array, "*b raw_frames"]
) -> at.Bool[at.Array, "*b latent_frames"]:
    """The prediction-latent pad mask the train step derives from `image_is_pad` on the raw-video path."""
    latent_is_pad = resolve_video_latent_pad_mask(
        image_is_pad=image_is_pad,
        video_latents_is_pad=None,
        covered_positions_per_latent=config.video_latent_covered_positions,
        expected_shape=(image_is_pad.shape[0], config.num_video_latent_frames),
    )
    assert latent_is_pad is not None
    return latent_is_pad


def video_action_eligibility_mask(
    action_window_seconds: at.Float[at.Array, "*b"],
    *,
    covered_offsets_per_latent: tuple[tuple[float, ...], ...],
    patch_t: int,
    h_patch: int,
    w_patch: int,
) -> at.Float[at.Array, "*b video_tokens"]:
    """`[B, N_video]` float mask: 1 where a video token's latent covers a frame inside the action window.

    A latent is eligible iff its earliest covered offset is at or before the window end (inclusive);
    covered offsets are positive, so a zero-second window marks no latents. A temporal patch is
    eligible iff any latent inside it is, and the mask is constant across the `h_patch * w_patch`
    spatial tokens of each patch.
    """
    num_latent_frames = len(covered_offsets_per_latent)
    if num_latent_frames % patch_t != 0:
        raise ValueError(f"{num_latent_frames} latent frames do not tile into temporal patches of {patch_t}.")
    earliest_offset_per_latent = jnp.asarray(
        [min(offsets) for offsets in covered_offsets_per_latent], dtype=jnp.float32
    )
    latent_eligible = earliest_offset_per_latent[None, :] <= action_window_seconds.astype(jnp.float32)[:, None]
    batch_size = latent_eligible.shape[0]
    patch_eligible = jnp.any(latent_eligible.reshape(batch_size, num_latent_frames // patch_t, patch_t), axis=2)
    return jnp.repeat(patch_eligible, h_patch * w_patch, axis=1).astype(jnp.float32)


def anchor_frame(obs_video: jnp.ndarray) -> jnp.ndarray:
    """The frame at offset 0.0, which the descriptors place last in `observation_video`."""
    return obs_video[:, :, -1:]


def resolve_video_latent_pad_mask(
    *,
    image_is_pad: at.Bool[at.Array, "*b raw_frames"] | None,
    video_latents_is_pad: at.Bool[at.Array, "*b latent_frames"] | None,
    covered_positions_per_latent: tuple[tuple[int, ...], ...],
    expected_shape: tuple[int, int],
) -> at.Bool[at.Array, "*b latent_frames"] | None:
    """Return a validated latent pad mask, preferring a precomputed mask.

    Without one, a latent is padded when any of the raw frames it covers is padded.
    """
    if video_latents_is_pad is not None:
        latent_is_pad = jnp.asarray(video_latents_is_pad, dtype=jnp.bool_)
    elif image_is_pad is not None:
        image_is_pad = jnp.asarray(image_is_pad, dtype=jnp.bool_)
        if image_is_pad.ndim != 2:
            raise ValueError(f"image_is_pad must have shape [B, T_raw], got {image_is_pad.shape}.")
        num_raw_frames = image_is_pad.shape[1]
        last_covered_position = max(position for chunk in covered_positions_per_latent for position in chunk)
        # Out-of-range gathers clamp silently, so check the coverage against the mask explicitly.
        if last_covered_position >= num_raw_frames:
            raise ValueError(
                f"image_is_pad covers {num_raw_frames} raw frames but the video latents read position "
                f"{last_covered_position}."
            )
        latent_is_pad = jnp.stack(
            [jnp.any(image_is_pad[:, list(positions)], axis=1) for positions in covered_positions_per_latent], axis=1
        )
    else:
        return None

    if latent_is_pad.ndim != 2 or latent_is_pad.shape != expected_shape:
        raise ValueError(f"Video latent pad mask must have shape {expected_shape}, got {latent_is_pad.shape}.")
    return latent_is_pad
