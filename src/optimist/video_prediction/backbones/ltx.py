"""LTX-2.5 backbone family of the joint video models.

`LtxBackboneSpec` holds what depends on LTX-2.5: the converted video-stream and VAE assets, the latent geometry
(128-channel latents, 32x spatial and 8x causal temporal compression), text conditioning by the per-token
`video_text_proj_in` features of the Gemma-4 states, which the backbone's frozen text connector reads, and the
flow-matching schedule. Its methods build the maxdiffusion modules and run the VAE; the joint model owns the
modules and calls these methods.

The noise conventions follow the LTX-2.5 pipeline: sigma in `[0, 1]` enters the transformer as `1000 * sigma`,
training sigmas are shifted-uniform with LTX's resolution-dependent shift evaluated once for the joint latent grid,
and the loss is unweighted.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from optimist.training import sharding as _sharding
from optimist.video_prediction.joint import latents as _latents
from optimist.video_prediction.joint import schedulers as _schedulers
from optimist_core import array_typing as at
import optimist_core.download as _download

if TYPE_CHECKING:
    from maxdiffusion.models.ltx2.transformer_ltx2_joint import JointLtxDiT

    from optimist.video_prediction.joint.config import JointVideoModelConfig

# LTX-2's resolution-dependent shift (`calculate_shift` with the pipeline's dynamic-shift constants): `mu` grows
# linearly with the number of video latent tokens, and sigmas are shifted by `exp(mu)`.
_SHIFT_BASE_TOKENS = 1024
_SHIFT_MAX_TOKENS = 4096
_SHIFT_BASE = 0.95
_SHIFT_MAX = 2.05


def ltx_resolution_shift(num_video_latent_tokens: int) -> float:
    """The sigma shift `exp(mu)` LTX-2 applies to a video of `num_video_latent_tokens` latent tokens."""
    slope = (_SHIFT_MAX - _SHIFT_BASE) / (_SHIFT_MAX_TOKENS - _SHIFT_BASE_TOKENS)
    mu = _SHIFT_BASE + slope * (num_video_latent_tokens - _SHIFT_BASE_TOKENS)
    return math.exp(mu)


@dataclasses.dataclass(frozen=True)
class LtxBackboneSpec:
    """The LTX-2.5 video stream, VAE, text conditioning and flow schedule of a joint video model.

    `backbone_kwargs_path` points at the JSON written by the converter (`scripts/convert_ltx25_backbone.py`): the
    `JointLtxDiT` architecture kwargs, the VAE config with its per-channel latent statistics, and the source
    checkpoint's identity.
    """

    family: ClassVar[str] = "ltx"

    backbone_kwargs_path: str = "assets/ltx25_backbone/metadata.json"
    vae_params_path: str = "assets/ltx25_backbone/vae_params"

    latent_channels: int = 128
    # Per-token `video_text_proj_in` features of the Gemma-4 states, valid tokens first: the length the data
    # zero-pads each prompt's features to, and their width (the transformer's cross-attention width).
    text_seq_len: int = 1024
    text_dim: int = 4096
    # Features of the unconditional or negative prompt in the same layout, the fallback `negative_text_embeddings`
    # under classifier-free guidance.
    uncond_text_embeddings_path: str | None = None

    vae_activation_dtype: Literal["float32", "bfloat16"] = "bfloat16"
    vae_include_decoder: bool = True
    vae_temporal_downsample_factor: int = 8
    vae_spatial_downsample_factor: int = 32

    # Rate of the action steps, which places the candidate-action and expert tokens in time.
    action_steps_per_second: float = 30.0
    # Tokens that receive the keyframe embedding: every observation token, or only the first latent's.
    keyframe_marker: Literal["observation", "first_latent"] = "observation"
    # `"splash"` runs the unmasked attentions through the TPU splash kernel (dense attention off TPU).
    attention: Literal["dot_product", "splash"] = "dot_product"
    # Positions of the frozen text connector's sequence (prompt tokens, then registers), which every block's
    # cross-attention reads. None keeps the checkpoint's context (1024 for LTX-2.5); shorter contexts change the
    # pretrained conditioning.
    text_context_length: int | None = None
    # Compute dtype of the frozen text connector's blocks; it leaves their parameter dtype unchanged.
    text_connector_dtype: Literal["float32", "bfloat16"] = "float32"

    # Backward-pass activation memory of the online backbone; see `JointDiTBase`.
    recompute_attention_in_backward: bool = False
    recompute_ffn_last_blocks: int = 0
    # Recompute each whole block in the backward, saving only the streams entering it, except for the feed-forward
    # output of the first `blocks_saving_feed_forward_output` blocks and everything in the last
    # `last_blocks_without_recompute` blocks.
    recompute_blocks_in_backward: bool = False
    blocks_saving_feed_forward_output: int = 0
    last_blocks_without_recompute: int = 0

    # Shifted-uniform training sigmas with an unweighted loss; configs set `train_shift` to LTX's resolution shift
    # of the joint latent grid (`ltx_resolution_shift`). Inference uses the same shift unless `validation_shift` is
    # set, and by default follows the LTX-2.5 pipeline: Euler steps over sigmas stretched to end at 0.1 before the
    # terminal 0 (`flow_euler_sigmas`).
    train_shift: float = 1.0
    validation_shift: float | None = None
    num_train_timesteps: int = 1000
    validation_num_steps: int = 30
    validation_solver: Literal["unipc", "euler", "pdd"] = "euler"
    validation_shift_terminal: float | None = 0.1

    def fingerprint_fields(self) -> tuple[Any, ...]:
        """Fingerprint fields LTX latents add to the shared ones: the family and its VAE's downsampling factors."""
        return (self.family, self.vae_temporal_downsample_factor, self.vae_spatial_downsample_factor)

    def load_metadata(self) -> dict[str, Any]:
        with open(_download.maybe_download(self.backbone_kwargs_path)) as f:
            return json.load(f)

    def latent_stats(self) -> _latents.LatentStats:
        """Per-channel latent mean/std, read by the converter from the VAE checkpoint's `latents_mean/std`."""
        vae_config = self.load_metadata()["vae_config"]
        if vae_config.get("scaling_factor", 1.0) != 1.0:
            raise ValueError(
                f"LTX latent normalization assumes scaling_factor 1.0, got {vae_config['scaling_factor']}."
            )
        return _latents.LatentStats(mean=tuple(vae_config["latents_mean"]), std=tuple(vae_config["latents_std"]))

    def training_scheduler(self) -> _schedulers.UnweightedFlowMatchScheduler:
        return _schedulers.UnweightedFlowMatchScheduler(
            shift=self.train_shift, num_train_timesteps=self.num_train_timesteps
        )

    def frame_rate(self, config: JointVideoModelConfig) -> float:
        """Frames per second of the uniform grid (see `validate`) the observation and prediction frames lie on."""
        offsets = config.prediction_video_offsets
        if len(offsets) < 2:
            raise ValueError("The LTX backbone needs at least two prediction_video_offsets to read its frame rate.")
        return 1.0 / (offsets[1] - offsets[0])

    def validate(self, config: JointVideoModelConfig) -> None:
        """LTX positions assume one causal encode of the history and prediction frames on a uniform grid."""
        grid = (*config.obs_history_offsets, *config.prediction_video_offsets)
        steps = [b - a for a, b in itertools.pairwise(grid)]
        if any(abs(step - steps[0]) > 1e-6 for step in steps):
            raise ValueError(
                f"The LTX backbone needs the history and prediction frames on one uniform grid, got {grid}."
            )

    def build_backbone(
        self,
        config: JointVideoModelConfig,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype,
        weights_dtype: jnp.dtype,
        mesh: jax.sharding.Mesh,
        with_recompute: bool,
        variant_kwargs: dict[str, Any],
    ) -> JointLtxDiT:
        """Construct the joint LTX DiT from the converted checkpoint's architecture kwargs."""
        from maxdiffusion.models.ltx2.transformer_ltx2_joint import JointLtxDiT

        backbone_kwargs = dict(self.load_metadata()["backbone_kwargs"])
        checkpoint_latent_channels = backbone_kwargs.pop("in_channels")
        if checkpoint_latent_channels != self.latent_channels:
            raise ValueError(
                f"The checkpoint has {checkpoint_latent_channels} latent channels, not "
                f"latent_channels={self.latent_channels}."
            )
        checkpoint_text_dim = backbone_kwargs.pop("cross_attention_dim")
        if checkpoint_text_dim != self.text_dim:
            raise ValueError(f"The checkpoint's text width is {checkpoint_text_dim}, not text_dim={self.text_dim}.")
        if config.backbone_feature_depth is not None:
            if config.backbone_feature_depth > backbone_kwargs["num_layers"]:
                raise ValueError(
                    f"backbone_feature_depth={config.backbone_feature_depth} exceeds the checkpoint depth "
                    f"{backbone_kwargs['num_layers']}."
                )
            backbone_kwargs["num_layers"] = config.backbone_feature_depth
            backbone_kwargs["construct_video_output_head"] = False
        if self.text_context_length is not None:
            if self.text_context_length < self.text_seq_len:
                raise ValueError(
                    f"text_context_length={self.text_context_length} is shorter than text_seq_len={self.text_seq_len}."
                )
            backbone_kwargs["text_context_length"] = self.text_context_length
        recompute_kwargs = {}
        if with_recompute:
            recompute_kwargs = {
                "recompute_attention_in_backward": self.recompute_attention_in_backward,
                "recompute_ffn_last_blocks": self.recompute_ffn_last_blocks,
                "recompute_blocks_in_backward": self.recompute_blocks_in_backward,
                "blocks_saving_feed_forward_output": self.blocks_saving_feed_forward_output,
                "last_blocks_without_recompute": self.last_blocks_without_recompute,
            }
        latent_text_kwargs = {}
        if config.num_latent_text_slots is not None:
            latent_text_kwargs = {
                "latent_text_group_size": config.latent_text_group_size,
                "latent_text_observation_capacity": config.latent_text_observation_capacity,
                "latent_text_video_capacity": config.latent_text_video_capacity,
                "latent_text_connector_capacity": config.latent_text_connector_capacity,
                "latent_text_prompts_per_sample": config.latent_text_prompts_per_sample,
                "latent_text_history_prompts": config.latent_text_history_prompts,
            }
        return JointLtxDiT(
            rngs=rngs,
            action_dim=config.action_dim,
            action_horizon=config.num_video_conditioning_action_steps,
            frame_rate=self.frame_rate(config),
            action_steps_per_second=self.action_steps_per_second,
            proprio_dim=config.backbone_proprio_dim,
            proprio_conditioning=config.backbone_proprio_conditioning,
            mask_absent_proprio=config.mask_absent_grippers,
            in_channels=self.latent_channels,
            cross_attention_dim=self.text_dim,
            keyframe_marker=self.keyframe_marker,
            dtype=dtype,
            weights_dtype=weights_dtype,
            mesh=mesh,
            attention=self.attention,
            # Attention outside the splash kernel is dense rather than memory-efficient: at a few thousand
            # tokens its scores are short-lived per block, whereas XLA allocates the memory-efficient kernel's
            # backward scan buffers for every layer at once.
            use_memory_efficient_attention=False,
            text_connector_dtype=jnp.dtype(self.text_connector_dtype),
            **recompute_kwargs,
            **latent_text_kwargs,
            **variant_kwargs,
            **backbone_kwargs,
        )

    def build_vae(self, *, dtype: Any, mesh: jax.sharding.Mesh, include_decoder: bool) -> Any:
        """The frozen LTX-2 video VAE; `include_decoder=False` skips the decoder stack for encode-only callers."""
        from maxdiffusion.models.ltx2.autoencoder_kl_ltx2 import LTX2VideoAutoencoderKL

        vae_config = {
            key: value
            for key, value in self.load_metadata()["vae_config"].items()
            if key not in ("latents_mean", "latents_std")
        }
        return LTX2VideoAutoencoderKL(
            rngs=nnx.Rngs(0),
            mesh=mesh,
            dtype=dtype,
            weights_dtype=dtype,
            include_decoder=include_decoder,
            **vae_config,
        )

    def encode_video(
        self,
        vae: Any,
        latent_mean: at.Float[at.Array, "1 c 1 1 1"],
        latent_std: at.Float[at.Array, "1 c 1 1 1"],
        dtype: Any,
        video: at.Float[at.Array, "b 3 t h w"],
    ) -> at.Float[at.Array, "b c latent_t latent_h latent_w"]:
        """Frozen causal encode of pixels in `[-1, 1]` to normalized channel-first latents."""
        video = _sharding.activation_sharding_constraint(video)
        channel_last_video = jnp.transpose(video, (0, 2, 3, 4, 1)).astype(jnp.dtype(self.vae_activation_dtype))
        vae_graphdef, vae_state = nnx.split(vae)

        def encode(vae_state: nnx.State, channel_last_video: jax.Array) -> jax.Array:
            return nnx.merge(vae_graphdef, vae_state).encode(channel_last_video, return_dict=False)[0].mode()

        latents = _sharding.map_over_data_shards(encode, vae_state, channel_last_video)
        latents = jnp.transpose(latents, (0, 4, 1, 2, 3)).astype(jnp.float32)
        latents = (latents - latent_mean) / latent_std
        return jax.lax.stop_gradient(_sharding.activation_sharding_constraint(latents.astype(dtype)))

    def decode_latents(
        self, vae: Any, raw_latents: at.Float[at.Array, "b latent_t latent_h latent_w c"]
    ) -> at.Float[at.Array, "b t h w 3"]:
        """Decode channel-last, unnormalized latents to channel-last pixels."""
        return vae.decode(raw_latents, return_dict=False)[0]

    def generation_timesteps(
        self,
        latents_shape: tuple[int, ...],
        timestep: at.Real[at.Array, ""],
        batch_size: int,
        patch_size: tuple[int, int, int],
    ) -> at.Float[at.Array, "b 1"]:
        """One timestep per video: LTX modulates every video token of a sample at the same timestep."""
        del latents_shape, patch_size
        return jnp.full((batch_size, 1), timestep, dtype=jnp.float32)
