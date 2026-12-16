"""Outputs shared by the video generation paths."""

import flax.struct as struct
import jax


@struct.dataclass
class GenerateLatentsOutput:
    """Output of generate_latents().

    Contains the various latent types produced during video generation,
    allowing the caller to decode them separately with a JIT-compiled VAE.
    """

    predicted: jax.Array
    """Generated latents [B, C, T, H, W]."""

    gt: jax.Array
    """Ground truth input latents [B, C, T, H, W]."""
