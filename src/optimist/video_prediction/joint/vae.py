"""The frozen video VAE of a joint model, usable without the backbone (offline latent encoding)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp

import optimist.training.weight_loaders as _weight_loaders
from optimist.video_prediction.joint import latents as _latents
from optimist_core import array_typing as at

if TYPE_CHECKING:
    from optimist.video_prediction.backbones.ltx import LtxBackboneSpec
    from optimist.video_prediction.joint.config import JointVideoModelConfig


def channel_first_latent_stats(
    stats: _latents.LatentStats,
) -> tuple[at.Float[at.Array, "1 c 1 1 1"], at.Float[at.Array, "1 c 1 1 1"]]:
    """The per-channel latent mean and std, shaped to broadcast over `[B, C, T, H, W]` latents."""
    mean = jnp.asarray(stats.mean, dtype=jnp.float32)
    std = jnp.asarray(stats.std, dtype=jnp.float32)
    num_latent_channels = mean.shape[0]
    return mean.reshape(1, num_latent_channels, 1, 1, 1), std.reshape(1, num_latent_channels, 1, 1, 1)


class VaeEncoder(NamedTuple):
    """A frozen video VAE with the backbone spec that runs it, and the latent stats and dtype its encodes use."""

    backbone: LtxBackboneSpec
    vae: Any
    latent_mean: at.Float[at.Array, "1 c 1 1 1"]
    latent_std: at.Float[at.Array, "1 c 1 1 1"]
    dtype: Any

    def encode_composite_video(
        self, video: at.Float[at.Array, "b 3 frames height width"]
    ) -> at.Float[at.Array, "b latent_channels latent_frames latent_height latent_width"]:
        """Normalized channel-first latents of pixels in `[-1, 1]`, encoded as the model's online encode is."""
        return self.backbone.encode_video(self.vae, self.latent_mean, self.latent_std, self.dtype, video)


def load_vae_encoder(config: JointVideoModelConfig, mesh: jax.sharding.Mesh) -> VaeEncoder:
    """Build the config's encode-only VAE with its pretrained params, for encoding video without the backbone.

    The construction, params and latent stats match the model's own VAE, so encodes agree with the
    model's online encode.
    """
    backbone = config.backbone
    dtype = jnp.bfloat16 if config.dtype == "bfloat16" else jnp.float32
    vae = backbone.build_vae(dtype=dtype, mesh=mesh, include_decoder=False)
    # Only the parameters come from the asset; module state such as the LTX VAE's dropout RNG keeps its init.
    graphdef, params, other_state = nnx.split(vae, nnx.Param, ...)
    params.replace_by_pure_dict(_weight_loaders.load_frozen_vae_params(backbone.vae_params_path, params.to_pure_dict()))
    latent_mean, latent_std = channel_first_latent_stats(backbone.latent_stats())
    return VaeEncoder(
        backbone=backbone,
        vae=nnx.merge(graphdef, params, other_state),
        latent_mean=latent_mean,
        latent_std=latent_std,
        dtype=dtype,
    )


def vae_with_bfloat16_decoder(vae: Any) -> Any:
    """A copy of `vae` whose decoder weights and compute dtype are bfloat16; `vae` itself is left unchanged.

    The copy shares `vae`'s encoder and its arrays. Each decoder conv or linear reads its compute dtype from its
    own `dtype` attribute (baked in at construction), so that attribute is switched as well as the weights. A `vae`
    built without its decoder (`include_decoder=False`) is refused: there would be nothing to convert.
    """
    if getattr(vae, "decoder", None) is None:
        raise ValueError(
            f"{type(vae).__name__} has no decoder, so it cannot decode latents to bfloat16 pixels. Build the VAE with "
            "its decoder (include_decoder=True)."
        )
    vae_copy = nnx.clone(vae)
    for _, node in nnx.iter_graph(vae_copy.decoder):
        if isinstance(node, nnx.Variable):
            if jnp.issubdtype(node.get_value().dtype, jnp.floating):
                node.set_value(node.get_value().astype(jnp.bfloat16))
        elif hasattr(node, "dtype") and hasattr(node, "param_dtype"):
            node.dtype = jnp.bfloat16
            node.param_dtype = jnp.bfloat16
    return vae_copy
