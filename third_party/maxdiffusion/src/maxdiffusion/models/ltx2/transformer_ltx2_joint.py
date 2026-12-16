"""
LTX-2.5 family of the joint video + action DiT.

The stream layout, attention routing, block loop, caches and experts are shared (`models/joint`); this module owns
what depends on LTX-2.5: the pretrained video-stream modules (under the names of `LTX2VideoTransformer3DModel`, with
the blocks under `blocks`), patchify/unpatchify, per-stream timestep and prompt modulation, the keyframe embedding,
the coordinate-based rotary encoding, per-latent prompt packing, and the execution of one LTX block over the
packed streams, optionally through the TPU splash kernel.

Positions: observation and video latents form one causal encode on a uniform frame grid at `frame_rate`, so their
coordinates are exactly the native `(seconds, pixels, pixels)` intervals of that latent stack. A token outside the
video at the time `t` the engine assigns it (`models/joint/engine.py`) spans one frame of that grid from `t_now + t`,
so its interval midpoint, which is all the rotary encoding reads, is that of a video frame showing time `t`; it takes
the pixels of the patch cell just below and right of the image. `t_now` (`LtxLayout.current_time_seconds`) is the
start of the current frame, the last pixel frame of the observation latents.

Modulation: video tokens are modulated at the diffusion timestep and observation tokens at 0 (they are clean), in
the self-attention, the cross-attention query and text keys/values, and the feed-forward. Candidate-action and
readout tokens use the plain norms with ungated residuals, and in the cross-attention they read the text keys and
values of the observation group. Every token keeps the per-head attention output gates, which depend only on its
own normalized input.
"""

import dataclasses
import itertools
from typing import Literal, NamedTuple

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask
import jax.numpy as jnp
import numpy as np
from flax import nnx
import flax.linen as nn

from ..joint.attention import (
    MainBackboneKV,
    StreamQKV,
    concatenated_key_keep,
    count_nonfinite,
    split_heads,
    split_streams,
)
from ..joint.engine import (
    FEED_FORWARD_OUTPUT,
    AttentionSpace,
    BlockStepOutput,
    JointDiTBase,
    LatentTextSlots,
    PreparedModelInputs,
    RematPolicy,
    RouteFn,
    StreamBatch,
)
from ..attention_flax import NNXAttentionOp
from ..joint.mot_config import MoTSpec
from .attention_ltx2 import LTX2Attention, LTX2RotaryPosEmbed, apply_split_rotary_emb
from .rope_heads_kernel_ltx2 import RopeHeadTables, heads_padded, map_over_batch_shards, norm_rope_heads
from .logical_sharding_ltx2 import get_sharding_specs
from .text_encoders.embeddings_connector_ltx2 import Embeddings1DConnector
from .text_encoders.embeddings_connector_ltx2 import _BasicTransformerBlock1D
from .transformer_ltx2 import LTX2AdaLayerNormSingle, LTX2VideoTransformerBlock

# AdaLN rows of a block's `scale_shift_table` (cross_attn_mod layout).
_SHIFT_ATTN, _SCALE_ATTN, _GATE_ATTN, _SHIFT_MLP, _SCALE_MLP, _GATE_MLP, _SHIFT_Q, _SCALE_Q, _GATE_Q = range(9)
_NUM_BLOCK_MODULATION_ROWS = 9
# AdaLN rows of a block's `prompt_scale_shift_table`, which modulates the text keys/values.
_SHIFT_PROMPT, _SCALE_PROMPT = range(2)
_NUM_PROMPT_MODULATION_ROWS = 2

KeyframeMarker = Literal["observation", "first_latent"]


class LtxRotary(NamedTuple):
  """Split-RoPE cosines and sines of a token sequence, each `[1, heads, tokens, head_dim // 2]` (float32).

  `head_tables` holds the same rotation in the layout of the splash path's RoPE kernels, built once per forward for
  the main backbone's observation and video tokens.
  """

  cos: jax.Array
  sin: jax.Array
  head_tables: RopeHeadTables | None = None

  def slice_tokens(self, start: int, stop: int) -> "LtxRotary":
    return LtxRotary(
        self.cos[:, :, start:stop],
        self.sin[:, :, start:stop],
        None if self.head_tables is None else self.head_tables.slice_tokens(start, stop),
    )

  def tile_tokens(self, repeats: int) -> "LtxRotary":
    return LtxRotary(jnp.tile(self.cos, (1, 1, repeats, 1)), jnp.tile(self.sin, (1, 1, repeats, 1)))


def _concatenate_rotaries(rotaries: list[LtxRotary]) -> LtxRotary:
  return LtxRotary(
      jnp.concatenate([rotary.cos for rotary in rotaries], axis=2),
      jnp.concatenate([rotary.sin for rotary in rotaries], axis=2),
  )


def apply_ltx_rotary(query: jax.Array, key: jax.Array, rotary: LtxRotary) -> tuple[jax.Array, jax.Array]:
  """Rotate `[batch, heads, tokens, head_dim]` queries and keys by LTX's split RoPE."""
  freqs = (rotary.cos, rotary.sin)
  return apply_split_rotary_emb(query, freqs), apply_split_rotary_emb(key, freqs)


class LtxLayout(NamedTuple):
  """The latent grid and the time of the current frame, which place the tokens outside the video."""

  latent_height: int
  latent_width: int
  current_time_seconds: float


class LtxStreamModulation(NamedTuple):
  """One stream's AdaLN inputs at one timestep.

  `block_modulation` is `[batch, 9, inner_dim]` (self-attention, feed-forward and cross-attention query rows),
  `prompt_modulation` is `[batch, 2, inner_dim]` (shift and scale of the text keys/values), and
  `embedded_timestep` is `[batch, inner_dim]` (the video head's modulation input).
  """

  block_modulation: jax.Array
  prompt_modulation: jax.Array
  embedded_timestep: jax.Array


class LtxStreamConditioning(NamedTuple):
  """Video tokens are modulated at the diffusion timestep, observation tokens at 0.

  Without video latents (value-only mode), `video` is the observation modulation, so both fields are always present.
  """

  video: LtxStreamModulation
  observation: LtxStreamModulation


def _batch_sharded(x: jax.Array) -> jax.Array:
  """Keep a per-sample activation sharded along the batch only.

  Sums with a feature-sharded parameter table otherwise inherit the table's sharding, and every consumer then
  re-gathers the full feature axis.
  """
  return jax.lax.with_sharding_constraint(x, nn.logical_to_mesh_axes(("activation_batch",) + (None,) * (x.ndim - 1)))


def _block_ada_values(block: LTX2VideoTransformerBlock, modulation: LtxStreamModulation) -> jax.Array:
  """`[batch, 1, 9, inner_dim]` AdaLN values: the block's table plus the stream's timestep projection."""
  return _batch_sharded(jnp.expand_dims(block.scale_shift_table.value, axis=(0, 1)) + modulation.block_modulation[:, None])


def _modulate(normalized: jax.Array, ada_values: jax.Array, shift_row: int, scale_row: int) -> jax.Array:
  return normalized * (1 + ada_values[:, :, scale_row, :]) + ada_values[:, :, shift_row, :]


def _fp32_residual(x: jax.Array, delta: jax.Array) -> jax.Array:
  """The ungated residual `x + delta` of candidate-action and readout tokens, in float32."""
  return x.astype(jnp.float32) + delta.astype(jnp.float32)


def _gated_residual(x: jax.Array, delta: jax.Array, ada_values: jax.Array, gate_row: int) -> jax.Array:
  """`x + delta * gate`, in the dtype the AdaLN values promote it to.

  That is float32 when the block's `scale_shift_table` is (float32 weights); with bfloat16 weights it is not.
  """
  return x + delta * ada_values[:, :, gate_row, :]


def _modulated_text_context(
    block: LTX2VideoTransformerBlock, context: jax.Array, modulation: LtxStreamModulation
) -> jax.Array:
  """The text context modulated by the block's prompt table at the stream's timestep (`cross_attn_mod`)."""
  prompt_ada_values = _batch_sharded(
      jnp.expand_dims(block.prompt_scale_shift_table.value, axis=(0, 1)) + modulation.prompt_modulation[:, None]
  )
  modulated = context * (1 + prompt_ada_values[:, :, _SCALE_PROMPT, :]) + prompt_ada_values[:, :, _SHIFT_PROMPT, :]
  # The key/value projections cast their input to the block's dtype anyway, so casting first changes no result.
  return _batch_sharded(modulated.astype(block.attn2.to_k.dtype))


def _gate_attention_heads(attn: LTX2Attention, attention_output: jax.Array, attention_input: jax.Array) -> jax.Array:
  """Scale each head of `[batch, tokens, heads * head_dim]` by its gate from the token's attention input."""
  batch_size, num_tokens, _ = attention_output.shape
  gates = 2.0 * jax.nn.sigmoid(attn.to_gate_logits(attention_input))
  gated = attention_output.reshape(batch_size, num_tokens, attn.heads, attn.dim_head) * gates[..., None]
  return gated.reshape(batch_size, num_tokens, attn.heads * attn.dim_head)


def _normalized(norm: nnx.RMSNorm, projection: jax.Array) -> jax.Array:
  """Q/K RMS norm (computed in float32) cast back to the projection's dtype, as the reference model's norms are.

  Keeping the float32 output would run every attention matmul in float32 at full precision.
  """
  return norm(projection).astype(projection.dtype)


def _text_kv(attn: LTX2Attention, context: jax.Array) -> tuple[jax.Array, jax.Array]:
  """`attn.compute_kv` with the normalized keys cast back to the projection dtype, as `_normalized` casts them."""
  key, value = attn.compute_kv(context)
  return key.astype(value.dtype), value


def _padded_length(length: int, block_size: int) -> int:
  return -(-length // block_size) * block_size


# Splash block sizes, measured on v5e at the joint model's sequence lengths (432-1944 queries, 129-2916 keys):
# wider blocks run faster as long as they add no padding. 512-wide blocks are about 3x faster than 128-wide ones,
# and 1024-wide ones another 10-20% faster again (972x972 self-attention 2.15 -> 1.79 ms, 1944x2916 11.7 ->
# 9.8 ms forward and backward). Each sequence takes the widest block among those that pad it least, so 576 queries
# take 256-wide blocks (768 instead of 1024) and 972 take one 1024 block. Key sequences of at most 512 take one
# block of their length rounded up to 128 rather than padding to 512.
def _widest_block_with_least_padding(length: int, block_sizes: tuple[int, ...]) -> int:
  padded_lengths = {block_size: _padded_length(length, block_size) for block_size in block_sizes}
  least_padded_length = min(padded_lengths.values())
  return max(block_size for block_size, padded in padded_lengths.items() if padded == least_padded_length)


def _splash_block_q(length: int) -> int:
  return _widest_block_with_least_padding(length, (256, 512, 1024))


def _splash_block_kv(length: int) -> int:
  if length <= 512:
    return _padded_length(length, 128)
  return _widest_block_with_least_padding(length, (512, 1024))


def _splash_padded_q_length(length: int) -> int:
  return _padded_length(length, _splash_block_q(length))


def _splash_padded_kv_length(length: int) -> int:
  return _padded_length(length, _splash_block_kv(length))


def _splash_forward_blocks(q_length: int, kv_length: int, block_q: int, block_kv: int) -> tuple[int, int]:
  """Forward-kernel `(block_q, block_kv)` of padded sequences; the backward keeps `(block_q, block_kv)`.

  Long queries against more than 512 and up to 3072 keys run faster with 512-query blocks over a single key block,
  computed in `block_kv` chunks: 2.73 instead of 3.24 ms for 2048 x 3072 on v5e, with bitwise-identical outputs since
  the chunks keep the order of the key reduction.
  """
  if q_length >= 2048 and 512 < kv_length <= 3072:
    return 512, kv_length
  return block_q, block_kv


def _splash_kernel(
    num_heads: int, q_length: int, kv_length: int, block_q: int, block_kv: int, interpret: bool
) -> splash_attention_kernel.SplashAttentionKernel:
  mask = splash_attention_mask.MultiHeadMask(
      tuple(splash_attention_mask.FullMask((q_length, kv_length)) for _ in range(num_heads))
  )
  forward_block_q, forward_block_kv = _splash_forward_blocks(q_length, kv_length, block_q, block_kv)
  block_sizes = splash_attention_kernel.BlockSizes(
      block_q=forward_block_q,
      block_kv=forward_block_kv,
      block_kv_compute=block_kv,
      block_q_dkv=block_q,
      block_kv_dkv=block_kv,
      block_kv_dkv_compute=block_kv,
      use_fused_bwd_kernel=True,
  )
  # Built in every trace: its mask arrays belong to the trace, while the mask processing behind them is cached
  # by the splash library.
  return splash_attention_kernel.make_splash_mha(
      mask, block_sizes=block_sizes, head_shards=1, q_seq_shards=1, interpret=interpret
  )


def splash_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float,
    segment_ids: tuple[jax.Array, jax.Array] | None = None,
    interpret: bool = False,
) -> jax.Array:
  """Attention of `[batch, heads, tokens, head_dim]` inputs through the TPU splash kernel.

  Returns `[batch, query_tokens, heads * head_dim]`, like `NNXAttentionOp.apply_attention`. Both sequences are
  padded to whole kernel blocks: padded keys form their own segment, which no query attends to, and padded query
  rows are dropped. `segment_ids`, `([batch, query_tokens], [batch, key_tokens])` non-negative integers, restricts
  each query to the keys of its own segment; None attends to every key. With an active mesh the kernel runs per
  device on its slice of the batch, which must divide evenly over the mesh axes of `activation_batch`.
  """
  q_length, kv_length = query.shape[2], key.shape[2]
  padded_q_length, padded_kv_length = _splash_padded_q_length(q_length), _splash_padded_kv_length(kv_length)

  def pad_tokens(x: jax.Array, length: int) -> jax.Array:
    return jnp.pad(x, ((0, 0), (0, 0), (0, length - x.shape[2]), (0, 0)))

  query = pad_tokens((query.astype(jnp.float32) * scale).astype(query.dtype), padded_q_length)
  key, value = pad_tokens(key, padded_kv_length), pad_tokens(value, padded_kv_length)
  return splash_attention_padded(
      query, key, value, q_length=q_length, kv_length=kv_length, segment_ids=segment_ids, interpret=interpret
  )


def splash_attention_padded(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    q_length: int,
    kv_length: int,
    segment_ids: tuple[jax.Array, jax.Array] | None = None,
    interpret: bool = False,
) -> jax.Array:
  """`splash_attention` of inputs already scaled and padded to the lengths it pads `q_length` and `kv_length` to.

  Key rows past `kv_length` are masked whatever they hold; query rows past `q_length` are dropped. `segment_ids`
  are as in `splash_attention`, over the unpadded tokens.
  """
  batch_size, num_heads, padded_q_length, head_dim = query.shape
  padded_kv_length = key.shape[2]
  expected_padded_lengths = (_splash_padded_q_length(q_length), _splash_padded_kv_length(kv_length))
  if (padded_q_length, padded_kv_length) != expected_padded_lengths:
    raise ValueError(
        f"Splash inputs padded to {padded_q_length} x {padded_kv_length}, expected "
        f"{expected_padded_lengths[0]} x {expected_padded_lengths[1]}."
    )
  if segment_ids is None:
    segment_ids = splash_attention_kernel.SegmentIds(
        q=jnp.zeros((batch_size, padded_q_length), jnp.int32),
        kv=jnp.broadcast_to((jnp.arange(padded_kv_length) >= kv_length).astype(jnp.int32), (batch_size, padded_kv_length)),
    )
  else:
    # Padded keys take segment -1, which no query has.
    q_segments, kv_segments = segment_ids
    segment_ids = splash_attention_kernel.SegmentIds(
        q=jnp.pad(q_segments.astype(jnp.int32), ((0, 0), (0, padded_q_length - q_length))),
        kv=jnp.pad(kv_segments.astype(jnp.int32), ((0, 0), (0, padded_kv_length - kv_length)), constant_values=-1),
    )
  kernel = _splash_kernel(
      num_heads, padded_q_length, padded_kv_length, _splash_block_q(q_length), _splash_block_kv(kv_length), interpret
  )

  def attend(query, key, value, segment_ids):
    return jax.vmap(kernel)(query, key, value, segment_ids=segment_ids)

  attend = map_over_batch_shards(attend, in_batch_sharded=(True, True, True, True))
  output = attend(query, key, value, segment_ids)[:, :, :q_length]
  return output.transpose(0, 2, 1, 3).reshape(batch_size, q_length, num_heads * head_dim)


def _key_keep_segment_ids(key_keep: jax.Array | None, q_length: int) -> tuple[jax.Array, jax.Array] | None:
  """Splash segment ids hiding the keys `key_keep` drops: queries and kept keys are segment 0, dropped keys 1.

  None (every key kept) leaves splash its default segments, which put every unpadded key in segment 0 too.
  """
  if key_keep is None:
    return None
  batch_size = key_keep.shape[0]
  return jnp.zeros((batch_size, q_length), jnp.int32), (~key_keep.astype(bool)).astype(jnp.int32)


def attend_with_key_keep(
    attention_op: "NNXAttentionOp | _SplashAttentionOp",
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    key_keep: jax.Array | None,
) -> jax.Array:
  """`attention_op.apply_attention` over `[batch, heads, tokens, head_dim]` inputs with the keys `key_keep` drops
  hidden: through splash segments when the op runs splash, else as the dense attention mask."""
  if key_keep is not None and isinstance(attention_op, _SplashAttentionOp) and attention_op.runs_splash():
    return splash_attention(
        query,
        key,
        value,
        scale=attention_op.scale,
        segment_ids=_key_keep_segment_ids(key_keep, query.shape[2]),
        interpret=attention_op.interpret,
    )
  return attention_op.apply_attention(query, key, value, attention_mask=key_keep)


@dataclasses.dataclass(frozen=True)
class _SplashAttentionOp:
  """`dense_op`'s `apply_attention` with unmasked TPU calls through `splash_attention`.

  Masked calls, `force_dense` calls and calls off TPU (by the platform of `dense_op.mesh`, else the default
  backend) keep `dense_op`. `interpret` runs the splash kernels in Pallas interpret mode on any platform.
  """

  dense_op: NNXAttentionOp
  interpret: bool = False

  @property
  def scale(self) -> float:
    return self.dense_op.scale

  def runs_splash(self) -> bool:
    """Whether unmasked calls take the splash kernel."""
    mesh = getattr(self.dense_op, "mesh", None)
    platform = mesh.devices.flat[0].platform if mesh is not None else jax.default_backend()
    return self.interpret or platform == "tpu"

  def apply_attention(
      self,
      query: jax.Array,
      key: jax.Array,
      value: jax.Array,
      attention_mask: jax.Array | None = None,
      *,
      force_dense: bool = False,
      deterministic: bool = True,
  ) -> jax.Array:
    if attention_mask is not None or force_dense or not self.runs_splash():
      return self.dense_op.apply_attention(
          query, key, value, attention_mask=attention_mask, force_dense=force_dense, deterministic=deterministic
      )
    heads, head_dim = self.dense_op.heads, self.dense_op.dim_head
    query, key, value = (x if x.ndim == 4 else split_heads(x, heads, head_dim) for x in (query, key, value))
    return splash_attention(query, key, value, scale=self.scale, interpret=self.interpret)


def _splash_self_attention_core(
    attn: LTX2Attention,
    projections: tuple[jax.Array, jax.Array, jax.Array],
    tables: RopeHeadTables,
    *,
    num_obs_tokens: int,
    observation_queries: bool,
    has_video: bool,
    scale: float,
    interpret: bool,
    obs_key_keep: jax.Array | None = None,
    video_key_keep: jax.Array | None = None,
) -> tuple[None, jax.Array | None, jax.Array | None, MainBackboneKV]:
  """The routed obs -> obs and video -> obs + video self-attention, without candidate-action tokens, in splash.

  `projections` are the Q/K/V projections of the obs then video tokens (queries without the obs tokens when
  `observation_queries` is off). The RoPE kernels write the keys and values of all tokens once, padded for the
  video queries; the obs queries read their leading block, where splash masks the rows past the obs tokens.
  Keys that `obs_key_keep` / `video_key_keep` drop go to their own segment, which no query attends to.
  """
  query, key, value = projections
  num_tokens = key.shape[1]
  padded_kv_length = _splash_padded_kv_length(num_tokens)
  keys = norm_rope_heads(key, attn.norm_k, tables, padded_kv_length, interpret=interpret)
  values = heads_padded(value, attn.heads, padded_kv_length, interpret=interpret)

  def query_heads(stream_query: jax.Array, start: int) -> jax.Array:
    length = stream_query.shape[1]
    stream_tables = tables.slice_tokens(start, start + length)
    padded_q_length = _splash_padded_q_length(length)
    return norm_rope_heads(stream_query, attn.norm_q, stream_tables, padded_q_length, scale=scale, interpret=interpret)

  out_obs = None
  if observation_queries:
    padded_obs_kv_length = _splash_padded_kv_length(num_obs_tokens)
    out_obs = splash_attention_padded(
        query_heads(query[:, :num_obs_tokens], 0),
        keys[:, :, :padded_obs_kv_length],
        values[:, :, :padded_obs_kv_length],
        q_length=num_obs_tokens,
        kv_length=num_obs_tokens,
        segment_ids=_key_keep_segment_ids(obs_key_keep, num_obs_tokens),
        interpret=interpret,
    )
  out_video = None
  if has_video:
    video_query = query[:, num_obs_tokens if observation_queries else 0 :]
    out_video = splash_attention_padded(
        query_heads(video_query, num_obs_tokens),
        keys,
        values,
        q_length=video_query.shape[1],
        kv_length=num_tokens,
        segment_ids=_key_keep_segment_ids(
            concatenated_key_keep((obs_key_keep, num_obs_tokens), (video_key_keep, num_tokens - num_obs_tokens)),
            video_query.shape[1],
        ),
        interpret=interpret,
    )
  main_backbone_kv = MainBackboneKV(
      k_obs=keys[:, :, :num_obs_tokens],
      v_obs=values[:, :, :num_obs_tokens],
      k_video=keys[:, :, num_obs_tokens:num_tokens] if has_video else None,
      v_video=values[:, :, num_obs_tokens:num_tokens] if has_video else None,
      obs_key_keep=obs_key_keep,
      video_key_keep=video_key_keep if has_video else None,
  )
  return None, out_obs, out_video, main_backbone_kv


class PackedLatentText(NamedTuple):
  """One stream's per-latent prompts, packed within groups of consecutive samples.

  Each group of `group_size` samples shares `slots` packed prompts: `context` is `[groups, slots, rows, inner_dim]`,
  each packed prompt's connector output (plus the proprio row), and `owner` is `[groups, slots]`, the sample within
  its group that it belongs to. `latent_slot` is `[batch, latents]`, the packed prompt each of the stream's latents
  reads, and `prompt_positions` is `[batch, max_prompts]`, the packed positions of each sample's distinct prompts.
  `prompt_modulation` is `[groups, slots, 2, inner_dim]`, the owner's prompt modulation at the stream's timestep.
  `proprio_keep` is `[batch]`, False for the samples without proprio (a non-finite value, under
  `mask_absent_proprio`), whose queries skip the proprio row of their prompts; None when every sample has proprio.
  Every array keeps the groups (or batch) leading and sharded like the batch.
  """

  context: jax.Array
  owner: jax.Array
  latent_slot: jax.Array
  prompt_positions: jax.Array
  prompt_modulation: jax.Array | None
  proprio_keep: jax.Array | None = None


class LatentTextStreams(NamedTuple):
  """The observation and video streams' packed per-latent prompts (video is None without video latents)."""

  observation: PackedLatentText
  video: PackedLatentText | None


def _pack_latent_prompts(
    latent_slots: jax.Array, *, num_slots: int, group_size: int, capacity: int
) -> tuple[jax.Array, jax.Array]:
  """Pack the prompt slots a stream's latents use into `capacity` packed slots per group of `group_size` samples.

  `latent_slots` is `[batch, latents]`. Returns `owner_entries` `[groups, capacity]` (`sample_in_group * num_slots +
  slot` of each packed prompt; unfilled entries are 0, the group's first sample's slot 0, whose result no latent
  reads) and `latent_slot` `[batch, latents]`, the packed slot of each latent. Packing takes every sample's
  lowest-numbered used slot, then every sample's second-lowest, and so on, so each sample keeps at least one prompt
  (`capacity >= group_size`). A latent whose prompt does not fit reads the previous latent's packed prompt, the
  first ones their sample's lowest-numbered used slot.
  """
  batch_size, num_latents = latent_slots.shape
  num_groups = batch_size // group_size
  num_group_entries = group_size * num_slots
  used = jnp.any(latent_slots[:, :, None] == jnp.arange(num_slots), axis=1)
  rank = jnp.cumsum(used, axis=1) - 1
  sample_in_group = (jnp.arange(batch_size) % group_size)[:, None]
  # Unused slots sort after every used one.
  order_key = jnp.where(used, rank * group_size + sample_in_group, num_group_entries)
  order_key = order_key.reshape(num_groups, num_group_entries)
  entry_position = jnp.sum(order_key[:, None, :] < order_key[:, :, None], axis=-1)
  entry_kept = (order_key < num_group_entries) & (entry_position < capacity)
  fills = entry_kept[:, :, None] & (entry_position[:, :, None] == jnp.arange(capacity))
  owner_entries = jnp.argmax(fills, axis=1).astype(jnp.int32)
  slot_position = entry_position.reshape(batch_size, num_slots)
  slot_kept = entry_kept.reshape(batch_size, num_slots)
  latent_position = jnp.take_along_axis(slot_position, latent_slots, axis=1)
  latent_kept = jnp.take_along_axis(slot_kept, latent_slots, axis=1)
  previous = jnp.min(jnp.where(used, slot_position, capacity), axis=1)
  resolved = []
  for latent in range(num_latents):
    previous = jnp.where(latent_kept[:, latent], latent_position[:, latent], previous)
    resolved.append(previous)
  return owner_entries, jnp.stack(resolved, axis=1).astype(jnp.int32)


def _group_take(x: jax.Array, index: jax.Array, group_size: int) -> jax.Array:
  """`[groups, n, ...]`: `x` `[batch, ...]` regrouped as `[groups, group_size, ...]`, gathered within each group.

  `index` is `[groups, n]`, sample indices within the group.
  """
  grouped = x.reshape(x.shape[0] // group_size, group_size, *x.shape[1:])
  return jnp.take_along_axis(grouped, index.reshape(*index.shape, *(1,) * (x.ndim - 1)), axis=1)


def _limit_distinct_prompts(latent_slot: jax.Array, max_prompts: int) -> jax.Array:
  """`[batch, latents]` packed prompts with at most `max_prompts` distinct ones per sample.

  A latent whose prompt would be its sample's `max_prompts + 1`-th distinct one reads the previous latent's.
  """
  batch_size, num_latents = latent_slot.shape
  distinct = jnp.full((batch_size, max_prompts), -1, latent_slot.dtype)
  count = jnp.zeros((batch_size,), jnp.int32)
  previous = latent_slot[:, 0]
  resolved = []
  for latent in range(num_latents):
    current = latent_slot[:, latent]
    seen = jnp.any(distinct == current[:, None], axis=1)
    added = ~seen & (count < max_prompts)
    distinct = jnp.where(added[:, None] & (jnp.arange(max_prompts) == count[:, None]), current[:, None], distinct)
    count = count + added
    previous = jnp.where(seen | added, current, previous)
    resolved.append(previous)
  return jnp.stack(resolved, axis=1)


def _sample_prompt_positions(latent_slot: jax.Array, max_prompts: int) -> jax.Array:
  """`[batch, max_prompts]` packed positions of each sample's distinct prompts, in order of first use.

  `latent_slot` is `[batch, latents]`. A sample with fewer distinct prompts fills the remaining positions with its
  first prompt; no latent maps to those, because `_segmented_cross_attention` matches each latent to the first equal
  position.
  """
  num_latents = latent_slot.shape[1]
  earlier = jnp.tril(jnp.ones((num_latents, num_latents), bool), k=-1)
  repeats = jnp.any((latent_slot[:, :, None] == latent_slot[:, None, :]) & earlier, axis=-1)
  rank = jnp.cumsum(~repeats, axis=1) - 1
  first_use = ~repeats[:, :, None] & (rank[:, :, None] == jnp.arange(max_prompts))
  positions = jnp.sum(jnp.where(first_use, latent_slot[:, :, None], 0), axis=1)
  return jnp.where(jnp.any(first_use, axis=1), positions, latent_slot[:, :1])


def _current_frame_prompt(packed_rows: jax.Array, packed: PackedLatentText) -> jax.Array:
  """`[batch, rows, features]`: each sample's rows of the packed prompt its current frame's latent reads.

  `packed_rows` is `[groups, slots, rows, features]`, laid out like `packed.context` (the current frame is the last
  observation latent).
  """
  batch_size = packed.latent_slot.shape[0]
  num_groups = packed.owner.shape[0]
  current_slot = packed.latent_slot[:, -1].reshape(num_groups, batch_size // num_groups, 1, 1)
  return jnp.take_along_axis(packed_rows, current_slot, axis=1).reshape(batch_size, *packed_rows.shape[2:])


def _proprio_row_keep(proprio_keep: jax.Array, *, num_rows: int) -> jax.Array:
  """`[batch, num_rows]`: the rows of a prompt each sample may read. A prompt's last row is its sample's proprio
  token (`mask_absent_proprio` requires the cross-attention proprio token), read only where `proprio_keep`
  (`[batch]`) is True."""
  return (jnp.arange(num_rows) < num_rows - 1)[None, :] | proprio_keep.astype(bool)[:, None]


def _segmented_cross_attention(
    attention_op: NNXAttentionOp | _SplashAttentionOp,
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    packed: PackedLatentText,
    *,
    tokens_per_latent: int,
    num_heads: int,
    head_dim: int,
) -> jax.Array:
  """Cross-attention of a stream's `[batch, latents * tokens_per_latent, features]` queries, latent-major, in which
  each latent reads its own packed prompt.

  Each sample's distinct prompts' rows of the `[groups, slots, rows, features]` packed keys and values are laid side
  by side, and one call attends every query to them with segment ids, so each latent's tokens see only their own
  prompt's rows: the splash kernel when `attention_op` runs it, else a dense masked attention. Where
  `packed.proprio_keep` is False, the proprio row of each of the sample's prompts gets a segment no query has, so
  that sample reads its text alone.
  """
  batch_size, num_queries, _ = queries.shape
  num_groups = packed.owner.shape[0]
  group_size = batch_size // num_groups
  positions = packed.prompt_positions
  num_prompts, num_rows = positions.shape[1], keys.shape[2]
  index = positions.reshape(num_groups, group_size * num_prompts, 1, 1)

  def sample_rows(x: jax.Array) -> jax.Array:
    rows = jnp.take_along_axis(x, index, axis=1)
    return _batch_sharded(rows.reshape(batch_size, num_prompts * num_rows, x.shape[-1]))

  sample_keys, sample_values = sample_rows(keys), sample_rows(values)
  latent_prompt = jnp.argmax(packed.latent_slot[:, :, None] == positions[:, None, :], axis=-1)
  query_segments = jnp.repeat(latent_prompt, tokens_per_latent, axis=1).astype(jnp.int32)
  key_segments = jnp.broadcast_to(
      jnp.repeat(jnp.arange(num_prompts, dtype=jnp.int32), num_rows), (batch_size, num_prompts * num_rows)
  )
  if packed.proprio_keep is not None:
    row_keep = _proprio_row_keep(packed.proprio_keep, num_rows=num_rows)
    key_segments = jnp.where(jnp.tile(row_keep, (1, num_prompts)), key_segments, num_prompts)
  scale = attention_op.scale
  if isinstance(attention_op, _SplashAttentionOp) and attention_op.runs_splash():
    return splash_attention(
        split_heads(queries, num_heads, head_dim),
        split_heads(sample_keys, num_heads, head_dim),
        split_heads(sample_values, num_heads, head_dim),
        scale=scale,
        segment_ids=(query_segments, key_segments),
        interpret=attention_op.interpret,
    )
  query_heads = queries.reshape(batch_size, num_queries, num_heads, head_dim)
  key_heads = sample_keys.reshape(batch_size, num_prompts * num_rows, num_heads, head_dim)
  value_heads = sample_values.reshape(batch_size, num_prompts * num_rows, num_heads, head_dim)
  logits = jnp.einsum("bqhd,bkhd->bhqk", query_heads, key_heads, preferred_element_type=jnp.float32) * scale
  same_prompt = query_segments[:, None, :, None] == key_segments[:, None, None, :]
  weights = jax.nn.softmax(jnp.where(same_prompt, logits, -jnp.inf), axis=-1).astype(value_heads.dtype)
  output = jnp.einsum("bhqk,bkhd->bqhd", weights, value_heads)
  return output.reshape(batch_size, num_queries, num_heads * head_dim)


@dataclasses.dataclass(frozen=True)
class LtxBlockOps:
  """Runs one `LTX2VideoTransformerBlock` over the packed value/obs/video streams.

  Self-attention projects the streams in one call, routes through the shared block-wise attention and projects
  the concatenated, head-gated outputs once. Cross-attention runs once per text group: observation and
  candidate-action queries against the text keys/values at timestep 0, and video queries against those at the
  diffusion timestep. The feed-forward runs once over all streams. Within a block the residual streams are float32
  (given float32 AdaLN tables, see `_gated_residual`); the block returns them in their input dtype, as the native
  transformer does between blocks.

  With `splash_attention` (TPU only, or anywhere with `splash_interpret`), every unmasked attention runs through
  the splash kernel instead of the blocks' dense attention. Without candidate-action tokens, the self-attention
  then builds its splash operands with the RoPE kernels of `rope_heads_kernel_ltx2` straight from the projections.
  The first `text_context_length` context rows come from the frozen connector and carry no gradient; any rows
  after them (the proprio token) do.

  Without `observation_outputs_needed`, the observation tokens only supply their self-attention keys and values:
  their queries, attention outputs, cross-attention and feed-forward are skipped, and the block returns no
  observation stream (`obs=None`).
  """

  text_context_length: int
  splash_attention: bool = False
  splash_interpret: bool = False

  def _attention_op(self, attn: LTX2Attention) -> NNXAttentionOp | _SplashAttentionOp:
    if not self.splash_attention:
      return attn.attention_op
    return _SplashAttentionOp(attn.attention_op, interpret=self.splash_interpret)

  def _detach_text_rows(self, context: jax.Array) -> jax.Array:
    """`context` with its text rows behind a stop-gradient.

    Each block's backward otherwise produces a full context gradient, and XLA keeps every block's until it sums
    them, although only the proprio row's is used.
    """
    num_text_rows = self.text_context_length
    # A per-latent context holds one group of rows per prompt slot, each led by its text rows.
    row_axis = context.ndim - 2
    text_rows = jax.lax.slice_in_dim(context, 0, num_text_rows, axis=row_axis)
    other_rows = jax.lax.slice_in_dim(context, num_text_rows, context.shape[row_axis], axis=row_axis)
    return jnp.concatenate([jax.lax.stop_gradient(text_rows), other_rows], axis=row_axis)

  @staticmethod
  def _latent_text_cross_attention(
      block: LTX2VideoTransformerBlock,
      cross_attention_op: NNXAttentionOp | _SplashAttentionOp,
      latent_text: LatentTextStreams,
      contexts: tuple[jax.Array | None, jax.Array | None],
      queries: tuple[jax.Array, jax.Array, jax.Array | None],
      *,
      tokens_per_latent: int,
  ) -> list[jax.Array]:
    """The value, observation and video cross-attention outputs when every latent reads its own packed prompt.

    The observation stream's packed prompts are modulated at timestep 0 and the video stream's at the diffusion
    timestep, each with its owner sample's modulation. Candidate actions and readouts read the packed prompt of the
    current frame's latent.
    """
    attn = block.attn2
    queries_value, queries_obs, queries_video = queries
    num_value_tokens = queries_value.shape[1]
    num_obs_tokens = 0 if queries_obs is None else queries_obs.shape[1]
    has_observation_group = num_value_tokens + num_obs_tokens > 0
    streams = []
    if has_observation_group:
      streams.append((latent_text.observation, contexts[0]))
    if queries_video is not None:
      assert latent_text.video is not None
      streams.append((latent_text.video, contexts[1]))
    # Both streams' packed prompts go through one key and one value projection, which halves their weight-gradient
    # reductions; the groups stay leading, so the work stays on each group's device.
    contexts_by_stream = [context for _, context in streams]
    context = jnp.concatenate(contexts_by_stream, axis=1)
    ada_values = jnp.expand_dims(block.prompt_scale_shift_table.value, axis=(0, 1)) + jnp.concatenate(
        [packed.prompt_modulation for packed, _ in streams], axis=1
    )
    modulated = context * (1 + ada_values[:, :, None, _SCALE_PROMPT, :]) + ada_values[:, :, None, _SHIFT_PROMPT, :]
    num_groups, num_packed, num_rows, width = context.shape
    modulated = _batch_sharded(modulated.astype(attn.to_k.dtype).reshape(num_groups, num_packed * num_rows, width))
    text_keys, text_values = _text_kv(attn, modulated)
    text_keys = text_keys.reshape(num_groups, num_packed, num_rows, attn.inner_dim)
    text_values = text_values.reshape(num_groups, num_packed, num_rows, attn.inner_dim)
    split_points = list(itertools.accumulate(c.shape[1] for c in contexts_by_stream))[:-1]
    stream_kv = list(zip(jnp.split(text_keys, split_points, axis=1), jnp.split(text_values, split_points, axis=1)))
    outputs = []
    if has_observation_group:
      observation = latent_text.observation
      obs_keys, obs_values = stream_kv[0]
      if num_value_tokens:
        value_key_keep = None
        if observation.proprio_keep is not None:
          value_key_keep = _proprio_row_keep(observation.proprio_keep, num_rows=obs_keys.shape[2])
        outputs.append(
            cross_attention_op.apply_attention(
                queries_value,
                _current_frame_prompt(obs_keys, observation),
                _current_frame_prompt(obs_values, observation),
                attention_mask=value_key_keep,
            )
        )
      if num_obs_tokens:
        outputs.append(
            _segmented_cross_attention(
                cross_attention_op,
                queries_obs,
                obs_keys,
                obs_values,
                observation,
                tokens_per_latent=tokens_per_latent,
                num_heads=attn.heads,
                head_dim=attn.dim_head,
            )
        )
    if queries_video is not None:
      video_keys, video_values = stream_kv[-1]
      outputs.append(
          _segmented_cross_attention(
              cross_attention_op,
              queries_video,
              video_keys,
              video_values,
              latent_text.video,
              tokens_per_latent=tokens_per_latent,
              num_heads=attn.heads,
              head_dim=attn.dim_head,
          )
      )
    return outputs

  def joint_block(
      self,
      block: LTX2VideoTransformerBlock,
      streams: StreamBatch,
      inputs: PreparedModelInputs,
      candidate_positions: LtxRotary | None,
      route: RouteFn,
      *,
      num_candidate_actions: int,
      tokens_per_candidate_action: int,
      remat: RematPolicy,
      recompute_ffn: bool,
      deterministic: bool,
      rngs: nnx.Rngs | None,
      observation_outputs_needed: bool = True,
  ) -> BlockStepOutput:
    del deterministic, rngs
    conditioning: LtxStreamConditioning = inputs.conditioning
    observation_ada = _block_ada_values(block, conditioning.observation)
    video_ada = _block_ada_values(block, conditioning.video)
    x_value, x_obs, x_video = streams
    stream_dtype = x_obs.dtype
    num_value_tokens = x_value.shape[1]
    num_obs_tokens = x_obs.shape[1]
    # Observation rows among the queries, the cross-attention and the feed-forward.
    num_obs_query_tokens = num_obs_tokens if observation_outputs_needed else 0
    has_video = x_video is not None

    def normalize_streams(
        norm: nnx.RMSNorm, shift_row: int, scale_row: int, x_value, x_obs, x_video
    ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
      """`norm` on the value stream; `norm` plus AdaLN modulation on obs and video (when given)."""
      normalized_value = norm(x_value)
      normalized_obs = _modulate(norm(x_obs), observation_ada, shift_row, scale_row) if x_obs is not None else None
      normalized_video = _modulate(norm(x_video), video_ada, shift_row, scale_row) if x_video is not None else None
      return normalized_value, normalized_obs, normalized_video

    # ─── self-attention ─────────────────────────────────────────────────────
    self_attn_value, self_attn_obs, self_attn_video, main_backbone_kv = self._self_attention(
        block,
        normalize_streams(block.norm1, _SHIFT_ATTN, _SCALE_ATTN, x_value, x_obs, x_video),
        attention_op=self._attention_op(block.attn1),
        positions=inputs.positions,
        candidate_positions=candidate_positions,
        num_candidate_actions=num_candidate_actions,
        tokens_per_candidate_action=tokens_per_candidate_action,
        route=route,
        remat=remat,
        observation_queries=observation_outputs_needed,
        obs_key_keep=inputs.observation_key_keep,
        video_key_keep=inputs.video_key_keep,
    )
    x_value = _fp32_residual(x_value, self_attn_value)
    x_obs = _gated_residual(x_obs, self_attn_obs, observation_ada, _GATE_ATTN) if observation_outputs_needed else None
    if has_video:
      x_video = _gated_residual(x_video, self_attn_video, video_ada, _GATE_ATTN)
    x_value_after_self_attn, x_obs_after_self_attn = x_value, x_obs

    # ─── cross-attention, one text group per modulation timestep ────────────
    attn = block.attn2
    cross_attention_op = self._attention_op(attn)
    cross_input_value, cross_input_obs, cross_input_video = normalize_streams(
        block.norm2, _SHIFT_Q, _SCALE_Q, x_value, x_obs, x_video
    )
    latent_text: LatentTextStreams | None = inputs.main_backbone_latent_text
    if latent_text is None:
      text_contexts = self._detach_text_rows(inputs.main_backbone_cross_attention_context)
    else:
      text_contexts = tuple(
          None if packed is None else self._detach_text_rows(packed.context)
          for packed in (latent_text.observation, latent_text.video)
      )
    # The text keys and values do not depend on the residual streams, so without this barrier XLA hoists every
    # block's (and every recomputed block's) text projections to the start of the pass and keeps them all live.
    (cross_input_value, cross_input_obs, cross_input_video), text_contexts = jax.lax.optimization_barrier(
        ((cross_input_value, cross_input_obs, cross_input_video), text_contexts)
    )
    cross_inputs = jnp.concatenate(
        [stream for stream in (cross_input_value, cross_input_obs, cross_input_video) if stream is not None], axis=1
    )
    queries = _normalized(attn.norm_q, attn.to_q(cross_inputs))
    queries_value, queries_obs, queries_video = split_streams(queries, num_value_tokens, num_obs_query_tokens, has_video)
    has_observation_group = num_value_tokens + num_obs_query_tokens > 0
    if latent_text is None:
      context_mask = inputs.main_backbone_cross_attention_mask
      # Both text groups go through one key and one value projection, which halves their weight-gradient
      # reductions.
      text_groups = []
      if has_observation_group:
        text_groups.append(_modulated_text_context(block, text_contexts, conditioning.observation))
      if has_video:
        text_groups.append(_modulated_text_context(block, text_contexts, conditioning.video))
      text_keys, text_values = _text_kv(attn, jnp.concatenate(text_groups, axis=1))
      group_keys = jnp.split(text_keys, len(text_groups), axis=1)
      group_values = jnp.split(text_values, len(text_groups), axis=1)
      cross_attn_outputs = []
      if has_observation_group:
        cross_attn_outputs.append(
            cross_attention_op.apply_attention(
                jnp.concatenate([queries_value, queries_obs], axis=1),
                group_keys[0],
                group_values[0],
                attention_mask=context_mask,
            )
        )
      if has_video:
        cross_attn_outputs.append(
            cross_attention_op.apply_attention(queries_video, group_keys[-1], group_values[-1], attention_mask=context_mask)
        )
    else:
      cross_attn_outputs = self._latent_text_cross_attention(
          block,
          cross_attention_op,
          latent_text,
          text_contexts,
          (queries_value, queries_obs, queries_video),
          tokens_per_latent=inputs.layout.latent_height * inputs.layout.latent_width,
      )
    cross_attn_out = attn.to_out(_gate_attention_heads(attn, jnp.concatenate(cross_attn_outputs, axis=1), cross_inputs))
    cross_value, cross_obs, cross_video = split_streams(cross_attn_out, num_value_tokens, num_obs_query_tokens, has_video)
    x_value = _fp32_residual(x_value, cross_value)
    if observation_outputs_needed:
      x_obs = _gated_residual(x_obs, cross_obs, observation_ada, _GATE_Q)
    if has_video:
      x_video = _gated_residual(x_video, cross_video, video_ada, _GATE_Q)
    x_value_after_cross_attn, x_obs_after_cross_attn = x_value, x_obs

    # ─── feed-forward ───────────────────────────────────────────────────────
    def normalize_and_feed_forward(x_value, x_obs, x_video):
      streams = [s for s in normalize_streams(block.norm3, _SHIFT_MLP, _SCALE_MLP, x_value, x_obs, x_video) if s is not None]
      output = checkpoint_name(block.ff(jnp.concatenate(streams, axis=1)), FEED_FORWARD_OUTPUT)
      return split_streams(output, num_value_tokens, num_obs_query_tokens, has_video)

    if recompute_ffn:
      normalize_and_feed_forward = jax.checkpoint(
          normalize_and_feed_forward, policy=jax.checkpoint_policies.nothing_saveable
      )
    mlp_value, mlp_obs, mlp_video = normalize_and_feed_forward(x_value, x_obs, x_video)
    x_value = _fp32_residual(x_value, mlp_value).astype(stream_dtype)
    if observation_outputs_needed:
      x_obs = _gated_residual(x_obs, mlp_obs, observation_ada, _GATE_MLP).astype(stream_dtype)
    if has_video:
      x_video = _gated_residual(x_video, mlp_video, video_ada, _GATE_MLP).astype(stream_dtype)

    intra_block_diagnostics = (
        {
            "self_attn_obs_nonfinite": count_nonfinite(self_attn_obs),
            "self_attn_value_nonfinite": count_nonfinite(self_attn_value),
            "post_self_attn_obs_nonfinite": count_nonfinite(x_obs_after_self_attn),
            "post_self_attn_value_nonfinite": count_nonfinite(x_value_after_self_attn),
            "post_cross_attn_obs_nonfinite": count_nonfinite(x_obs_after_cross_attn),
            "post_cross_attn_value_nonfinite": count_nonfinite(x_value_after_cross_attn),
            "post_mlp_obs_nonfinite": count_nonfinite(x_obs),
            "post_mlp_value_nonfinite": count_nonfinite(x_value),
        }
        if observation_outputs_needed
        else {}
    )
    return BlockStepOutput(StreamBatch(x_value, x_obs, x_video), main_backbone_kv, intra_block_diagnostics)

  @staticmethod
  def _self_attention(
      block: LTX2VideoTransformerBlock,
      normalized_streams: tuple[jax.Array, jax.Array, jax.Array | None],
      *,
      attention_op: NNXAttentionOp | _SplashAttentionOp,
      positions: LtxRotary,
      candidate_positions: LtxRotary | None,
      num_candidate_actions: int,
      tokens_per_candidate_action: int,
      route: RouteFn,
      remat: RematPolicy,
      observation_queries: bool,
      obs_key_keep: jax.Array | None = None,
      video_key_keep: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array | None, MainBackboneKV]:
    """Block-wise self-attention through `block.attn1`, routed by the shared engine.

    `normalized_streams` are the (modulated) value, obs and video inputs of the Q/K/V projection. With
    `recompute_attention_in_backward`, everything between the Q/K/V projections and the output projection
    (Q/K norms, head splits, RoPE, the routed attentions) is recomputed in the backward. Without
    `observation_queries`, the observation tokens enter only the key and value projections and get no output.
    Under splash attention without candidate-action tokens, `_splash_self_attention_core` replaces the routing.
    `obs_key_keep` and `video_key_keep` hide observation and video keys from every query of the splash core; the
    routed path takes the same masks from `route`.
    """
    attn = block.attn1
    normalized_value, normalized_obs, normalized_video = normalized_streams
    num_value_tokens = normalized_value.shape[1]
    num_obs_tokens = normalized_obs.shape[1]
    num_obs_query_tokens = num_obs_tokens if observation_queries else 0
    has_video = normalized_video is not None
    streams = [stream for stream in normalized_streams if stream is not None]
    combined_streams = jnp.concatenate(streams, axis=1)
    query_inputs = (
        combined_streams
        if observation_queries
        else jnp.concatenate([stream for stream in (normalized_value, normalized_video) if stream is not None], axis=1)
    )
    projections = (attn.to_q(query_inputs), attn.to_k(combined_streams), attn.to_v(combined_streams))

    def to_heads(x):
      return split_heads(x, attn.heads, attn.dim_head)

    def routed_attention_core(projections):
      query, key, value = projections
      query, key = _normalized(attn.norm_q, query), _normalized(attn.norm_k, key)
      q_value, q_obs, q_video = split_streams(query, num_value_tokens, num_obs_query_tokens, has_video)
      (k_value, k_obs, k_video), (v_value, v_obs, v_video) = (
          split_streams(x, num_value_tokens, num_obs_tokens, has_video) for x in (key, value)
      )
      obs_positions = positions.slice_tokens(0, num_obs_tokens)
      if observation_queries:
        q_obs, k_obs = apply_ltx_rotary(to_heads(q_obs), to_heads(k_obs), obs_positions)
      else:
        q_obs, k_obs = None, apply_split_rotary_emb(to_heads(k_obs), (obs_positions.cos, obs_positions.sin))
      q_value, k_value = to_heads(q_value), to_heads(k_value)
      if tokens_per_candidate_action:
        q_value, k_value = apply_ltx_rotary(q_value, k_value, candidate_positions.tile_tokens(num_candidate_actions))
      video_stream = None
      if has_video:
        q_video, k_video = apply_ltx_rotary(
            to_heads(q_video), to_heads(k_video), positions.slice_tokens(num_obs_tokens, positions.cos.shape[2])
        )
        video_stream = StreamQKV(q_video, k_video, to_heads(v_video))
      outputs, main_backbone_kv = route(
          attention_op,
          StreamQKV(q_value, k_value, to_heads(v_value)),
          StreamQKV(q_obs, k_obs, to_heads(v_obs)),
          video_stream,
      )
      return outputs.value, outputs.obs, outputs.video, main_backbone_kv

    def splash_attention_core(projections):
      return _splash_self_attention_core(
          attn,
          projections,
          positions.head_tables,
          num_obs_tokens=num_obs_tokens,
          observation_queries=observation_queries,
          has_video=has_video,
          scale=attention_op.scale,
          interpret=attention_op.interpret,
          obs_key_keep=obs_key_keep,
          video_key_keep=video_key_keep,
      )

    takes_splash_core = (
        isinstance(attention_op, _SplashAttentionOp)
        and attention_op.runs_splash()
        and not num_value_tokens
        and positions.head_tables is not None
    )
    attention_core = splash_attention_core if takes_splash_core else routed_attention_core
    if remat.recompute_attention_in_backward:
      attention_core = jax.checkpoint(attention_core, policy=jax.checkpoint_policies.nothing_saveable)
    out_value, out_obs, out_video, main_backbone_kv = attention_core(projections)
    # Streams without queries (no candidate actions, skipped observation outputs, no video) have no output.
    attention_outputs = [out for out in (out_value, out_obs, out_video) if out is not None]
    gated_outputs = _gate_attention_heads(attn, jnp.concatenate(attention_outputs, axis=1), query_inputs)
    combined_output = attn.to_out(gated_outputs)
    self_attn_value, self_attn_obs, self_attn_video = split_streams(
        combined_output, num_value_tokens, num_obs_query_tokens, has_video
    )
    return self_attn_value, self_attn_obs if observation_queries else None, self_attn_video, main_backbone_kv

  def video_stream_block(
      self,
      block: LTX2VideoTransformerBlock,
      cached_kv: MainBackboneKV,
      x_video: jax.Array,
      video_positions: LtxRotary,
      video_conditioning: LtxStreamModulation,
      context: jax.Array | None,
      context_mask: jax.Array | None,
      group_size: int,
      video_key_keep: jax.Array | None = None,
      latent_text: LatentTextStreams | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One block of the video stream against cached observation K/V.

    Runs the video branch of `joint_block` with no candidate actions: one prompt per sample (`context`), or with
    `latent_text` each video latent's own packed prompt. Returns the updated video tokens and the
    `[batch, heads, tokens, head_dim]` video keys (normalized and rotated) and values of the block's
    self-attention. Each cached observation row is repeated `group_size` times to match the consecutive video rows
    that share it. `cached_kv.obs_key_keep` and `video_key_keep` (`[batch, video_tokens]`) hide keys from the video
    queries.
    """
    attn = block.attn1
    stream_dtype = x_video.dtype
    ada_values = _block_ada_values(block, video_conditioning)
    normalized = _modulate(block.norm1(x_video), ada_values, _SHIFT_ATTN, _SCALE_ATTN)
    query, key = _normalized(attn.norm_q, attn.to_q(normalized)), _normalized(attn.norm_k, attn.to_k(normalized))
    value = split_heads(attn.to_v(normalized), attn.heads, attn.dim_head)
    query, key = apply_ltx_rotary(
        split_heads(query, attn.heads, attn.dim_head), split_heads(key, attn.heads, attn.dim_head), video_positions
    )
    key_obs_video = jnp.concatenate([jnp.repeat(cached_kv.k_obs, group_size, axis=0), key], axis=2)
    value_obs_video = jnp.concatenate([jnp.repeat(cached_kv.v_obs, group_size, axis=0), value], axis=2)
    obs_key_keep = cached_kv.obs_key_keep
    if obs_key_keep is not None:
      obs_key_keep = jnp.repeat(obs_key_keep, group_size, axis=0)
    key_keep = concatenated_key_keep((obs_key_keep, cached_kv.k_obs.shape[2]), (video_key_keep, key.shape[2]))
    attention_output = attend_with_key_keep(self._attention_op(attn), query, key_obs_video, value_obs_video, key_keep)
    self_attn = attn.to_out(_gate_attention_heads(attn, attention_output, normalized))
    x = _gated_residual(x_video, self_attn, ada_values, _GATE_ATTN)

    cross = block.attn2
    cross_attention_op = self._attention_op(cross)
    cross_query_input = _modulate(block.norm2(x), ada_values, _SHIFT_Q, _SCALE_Q)
    cross_queries = _normalized(cross.norm_q, cross.to_q(cross_query_input))
    if latent_text is None:
      text_key, text_value = _text_kv(cross, _modulated_text_context(block, context, video_conditioning))
      cross_output = cross_attention_op.apply_attention(
          cross_queries, text_key, text_value, attention_mask=context_mask
      )
    else:
      assert latent_text.video is not None
      (cross_output,) = self._latent_text_cross_attention(
          block,
          cross_attention_op,
          latent_text,
          (None, self._detach_text_rows(latent_text.video.context)),
          (cross_queries[:, :0], None, cross_queries),
          tokens_per_latent=cross_queries.shape[1] // latent_text.video.latent_slot.shape[1],
      )
    x = _gated_residual(x, cross.to_out(_gate_attention_heads(cross, cross_output, cross_query_input)), ada_values, _GATE_Q)

    feed_forward = block.ff(_modulate(block.norm3(x), ada_values, _SHIFT_MLP, _SCALE_MLP))
    x = _gated_residual(x, feed_forward, ada_values, _GATE_MLP).astype(stream_dtype)
    return x, key, value


class LtxTextConnector(nnx.Module):
  """LTX-2's video text connector (`Embeddings1DConnector`) with its blocks held as a list.

  The native connector scans over vmap-stacked blocks with `nnx.scan`, which cannot run inside the JAX transforms
  the joint model's forward is traced under; a Python loop over the same blocks computes the same function.
  """

  _replace_padded_with_learnable_registers = Embeddings1DConnector._replace_padded_with_learnable_registers
  _compute_1d_rope = Embeddings1DConnector._compute_1d_rope

  def __init__(
      self,
      *,
      dim: int,
      heads: int,
      head_dim: int,
      layers: int,
      num_learnable_registers: int,
      theta: float,
      base_seq_len: int,
      double_precision: bool,
      mesh: jax.sharding.Mesh | None,
      rngs: nnx.Rngs,
      dtype: jnp.dtype = jnp.float32,
  ):
    self.dim = dim
    self.dtype = dtype
    self.heads = heads
    self.theta = theta
    self.num_learnable_registers = num_learnable_registers
    self.rope_type = "split"
    self.base_seq_len = base_seq_len
    self.double_precision = double_precision
    sharding_specs = get_sharding_specs("default", "text_connector")
    self.blocks = nnx.List(
        [
            _BasicTransformerBlock1D(
                dim=dim,
                heads=heads,
                dim_head=head_dim,
                rope_type="split",
                attention_kernel="dot_product",
                mesh=mesh,
                rngs=rngs,
                sharding_specs=sharding_specs,
                gated_attn=True,
                dtype=dtype,
            )
            for _ in range(layers)
        ]
    )
    self.learnable_registers = nnx.Param(
        jax.random.uniform(rngs.params(), (num_learnable_registers, dim), dtype=jnp.bfloat16) * 2.0 - 1.0
    )
    self.final_norm = nnx.RMSNorm(dim, epsilon=1e-6, dtype=jnp.float32, use_scale=False, rngs=rngs)

  def __call__(self, hidden_states: jax.Array, attention_mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    hidden_states, attention_mask = self._replace_padded_with_learnable_registers(hidden_states, attention_mask)
    # The blocks' residual stream runs in the connector's compute dtype (the registers are bfloat16 parameters).
    hidden_states = hidden_states.astype(self.dtype)
    batch_size, num_tokens, _ = hidden_states.shape
    rotary_emb = self._compute_1d_rope(batch_size, num_tokens, hidden_states.dtype)
    # The registers fill every padded slot, so the mask is all ones; without it the blocks take the
    # memory-efficient attention instead of materializing dense masked scores.
    for block in self.blocks:
      hidden_states = block(hidden_states, attention_mask=None, rotary_emb=rotary_emb)
    return self.final_norm(hidden_states), attention_mask


class JointLtxDiT(JointDiTBase):
  """LTX-2.5-based joint video + action DiT.

  The native modules carry the names of `LTX2VideoTransformer3DModel` (`proj_in`, `keyframes_abs_pos_embedding`,
  `prompt_adaln`, `time_embed`, `scale_shift_table`, `norm_out`, `proj_out`), with the transformer blocks under
  `blocks` instead of `transformer_blocks`, so the pretrained video-stream weights load with only that rename. Only
  the LTX-2.5 video stream is supported: gated attention, timestep-modulated cross-attention (`cross_attn_mod`) and
  text already projected to the model width by the connectors.

  `frame_rate` is the frame rate of the uniform grid that the observation and video latents are encoded from;
  `action_steps_per_second` is the rate of the action chunk's steps (see `JointDiTBase`). `keyframe_marker` selects
  the tokens that receive the keyframe embedding: `"observation"` marks every observation token (the clean
  conditioning frames) and `"first_latent"` only the tokens of the first latent of the stack, as the native
  video-only pipeline does.

  Text arrives as the per-token `video_text_proj_in` features of the Gemma-4 states, valid tokens first. The
  frozen video text connector (`text_connector`) pads them to `text_context_length` with its learned registers
  and runs its transformer, as the LTX-2.5 pipeline does, so precomputed text-feature stores hold only each
  prompt's valid tokens.
  `candidate_action_token_layout` defaults to `"actions_and_readout"` without experts and to `"none"` with them.
  `attention` is the blocks' attention kernel; `"splash"` keeps their dense attention for masked calls and runs
  the rest through the TPU splash kernel. See `JointDiTBase` for the shared options.
  """

  def __init__(
      self,
      rngs: nnx.Rngs,
      action_dim: int,
      action_horizon: int,
      frame_rate: float,
      action_steps_per_second: float,
      proprio_dim: int | None = None,
      proprio_conditioning: Literal["cross_attention", "observation_token"] = "cross_attention",
      mask_absent_proprio: bool = False,
      in_channels: int = 128,
      out_channels: int | None = None,
      num_attention_heads: int = 32,
      attention_head_dim: int = 128,
      cross_attention_dim: int = 4096,
      num_layers: int = 48,
      activation_fn: str = "gelu",
      norm_eps: float = 1e-6,
      attention_bias: bool = True,
      attention_out_bias: bool = True,
      ff_bias: bool = False,
      rope_theta: float = 10000.0,
      rope_double_precision: bool = True,
      causal_offset: int = 1,
      vae_scale_factors: tuple[int, int, int] = (8, 32, 32),
      pos_embed_max_pos: int = 20,
      base_height: int = 2048,
      base_width: int = 2048,
      keyframe_marker: KeyframeMarker = "observation",
      text_context_length: int = 1024,
      connector_num_layers: int = 8,
      connector_num_attention_heads: int = 32,
      connector_attention_head_dim: int = 128,
      connector_num_learnable_registers: int = 128,
      connector_rope_base_seq_len: int = 4096,
      mesh: jax.sharding.Mesh | None = None,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: jax.lax.Precision | None = None,
      attention: str = "dot_product",
      use_memory_efficient_attention: bool = False,
      flash_min_seq_length: int = 4096,
      flash_block_sizes=None,
      action_embedder_hidden_dim_mult: int = 4,
      candidate_action_token_layout: Literal["none", "actions", "actions_and_readout"] | None = None,
      construct_video_output_head: bool = True,
      mot_config: MoTSpec | None = None,
      expert_proprio_dim: int | None = None,
      recompute_attention_in_backward: bool = False,
      recompute_ffn_last_blocks: int = 0,
      recompute_blocks_in_backward: bool = False,
      blocks_saving_feed_forward_output: int = 0,
      last_blocks_without_recompute: int = 0,
      text_connector_dtype: jnp.dtype = jnp.float32,
      latent_text_group_size: int = 1,
      latent_text_observation_capacity: int | None = None,
      latent_text_video_capacity: int | None = None,
      latent_text_connector_capacity: int | None = None,
      latent_text_prompts_per_sample: int | None = None,
      latent_text_history_prompts: bool = True,
  ):
    if keyframe_marker not in ("observation", "first_latent"):
      raise ValueError(f"keyframe_marker must be 'observation' or 'first_latent', got {keyframe_marker!r}.")
    if candidate_action_token_layout is None:
      candidate_action_token_layout = "none" if mot_config is not None else "actions_and_readout"
    self._init_joint_settings(
        action_dim=action_dim,
        action_horizon=action_horizon,
        proprio_dim=proprio_dim,
        proprio_conditioning=proprio_conditioning,
        num_attention_heads=num_attention_heads,
        attention_head_dim=attention_head_dim,
        num_layers=num_layers,
        text_dim=cross_attention_dim,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        eps=norm_eps,
        dropout=0.0,
        candidate_action_token_layout=candidate_action_token_layout,
        mot_config=mot_config,
        expert_proprio_dim=expert_proprio_dim,
        action_steps_per_second=action_steps_per_second,
        recompute_attention_in_backward=recompute_attention_in_backward,
        recompute_ffn_last_blocks=recompute_ffn_last_blocks,
        recompute_blocks_in_backward=recompute_blocks_in_backward,
        blocks_saving_feed_forward_output=blocks_saving_feed_forward_output,
        last_blocks_without_recompute=last_blocks_without_recompute,
    )
    if mask_absent_proprio and (proprio_dim is None or proprio_conditioning != "cross_attention"):
      raise ValueError("mask_absent_proprio needs a proprio token in the text cross-attention context.")
    if mask_absent_proprio and mot_config is not None and expert_proprio_dim is None:
      raise ValueError(
          "mask_absent_proprio hides only the main backbone's proprio token, and MoT experts without "
          "expert_proprio_dim read the same proprio; give the experts their own (expert_proprio_dim)."
      )
    # A sample whose proprio holds a non-finite value has none: its proprio token is hidden from its queries.
    self.mask_absent_proprio = mask_absent_proprio
    inner_dim = self.inner_dim
    self.patch_size = (1, 1, 1)
    self.in_channels = in_channels
    self.out_channels = out_channels if out_channels is not None else in_channels
    self.frame_rate = frame_rate
    self.vae_scale_factors = tuple(vae_scale_factors)
    self.causal_offset = causal_offset
    self.keyframe_marker = keyframe_marker
    self.text_context_length = text_context_length
    # Per-latent prompts pack within groups of this many consecutive samples, which should not straddle devices.
    if latent_text_group_size < 1:
      raise ValueError(f"latent_text_group_size must be positive, got {latent_text_group_size}.")
    for capacity in (latent_text_observation_capacity, latent_text_video_capacity, latent_text_connector_capacity):
      if capacity is not None and capacity < latent_text_group_size:
        raise ValueError(f"A packed-prompt capacity of {capacity} cannot give each of {latent_text_group_size} samples one.")
    self.latent_text_group_size = latent_text_group_size
    self.latent_text_observation_capacity = latent_text_observation_capacity
    self.latent_text_video_capacity = latent_text_video_capacity
    self.latent_text_connector_capacity = latent_text_connector_capacity
    if latent_text_prompts_per_sample is not None and latent_text_prompts_per_sample < 1:
      raise ValueError(f"latent_text_prompts_per_sample must be positive, got {latent_text_prompts_per_sample}.")
    self.latent_text_prompts_per_sample = latent_text_prompts_per_sample
    self.latent_text_history_prompts = latent_text_history_prompts
    # Splash is a block-op substitution, not an attention-op kernel: the modules keep the dense kernel for the
    # calls splash does not take, and the experts' attentions stay dense.
    module_attention_kernel = "dot_product" if attention == "splash" else attention
    self.block_ops = LtxBlockOps(text_context_length=text_context_length, splash_attention=attention == "splash")
    self.attention_space = AttentionSpace(
        num_heads=num_attention_heads, head_dim=attention_head_dim, apply_rotary=apply_ltx_rotary
    )
    sharding_specs = get_sharding_specs("default", "ltx2_dit")

    # ─── LTX-2.5 video stream (names mirror LTX2VideoTransformer3DModel) ────
    self.proj_in = nnx.Linear(
        in_channels,
        inner_dim,
        rngs=rngs,
        dtype=dtype,
        param_dtype=weights_dtype,
        kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), sharding_specs.embed_kernel),
        bias_init=nnx.with_partitioning(nnx.initializers.zeros, sharding_specs.embed_bias),
    )
    self.keyframes_abs_pos_embedding = nnx.Param(
        nnx.with_partitioning(nnx.initializers.zeros, (None,) + tuple(sharding_specs.embed_bias))(
            rngs.params(), (1, inner_dim), weights_dtype
        )
    )
    self.prompt_adaln = LTX2AdaLayerNormSingle(
        rngs=rngs,
        embedding_dim=inner_dim,
        num_mod_params=_NUM_PROMPT_MODULATION_ROWS,
        dtype=dtype,
        weights_dtype=weights_dtype,
        sharding_specs=sharding_specs,
    )
    self.time_embed = LTX2AdaLayerNormSingle(
        rngs=rngs,
        embedding_dim=inner_dim,
        num_mod_params=_NUM_BLOCK_MODULATION_ROWS,
        dtype=dtype,
        weights_dtype=weights_dtype,
        sharding_specs=sharding_specs,
    )
    self.rope = LTX2RotaryPosEmbed(
        dim=inner_dim,
        base_num_frames=pos_embed_max_pos,
        base_height=base_height,
        base_width=base_width,
        scale_factors=self.vae_scale_factors,
        theta=rope_theta,
        causal_offset=causal_offset,
        modality="video",
        double_precision=rope_double_precision,
        rope_type="split",
        num_attention_heads=num_attention_heads,
    )
    self.blocks = nnx.data(
        [
            LTX2VideoTransformerBlock(
                rngs=rngs,
                sharding_specs=sharding_specs,
                dim=inner_dim,
                num_attention_heads=num_attention_heads,
                attention_head_dim=attention_head_dim,
                cross_attention_dim=inner_dim,
                audio_dim=inner_dim,
                audio_num_attention_heads=num_attention_heads,
                audio_attention_head_dim=attention_head_dim,
                audio_cross_attention_dim=inner_dim,
                activation_fn=activation_fn,
                attention_bias=attention_bias,
                attention_out_bias=attention_out_bias,
                norm_elementwise_affine=False,
                norm_eps=norm_eps,
                rope_type="split",
                gated_attn=True,
                cross_attn_mod=True,
                dtype=dtype,
                weights_dtype=weights_dtype,
                mesh=mesh,
                precision=precision,
                attention_kernel=module_attention_kernel,
                flash_block_sizes=flash_block_sizes,
                flash_min_seq_length=flash_min_seq_length,
                ff_bias=ff_bias,
                video_only=True,
                use_memory_efficient_attention=use_memory_efficient_attention,
                split_head_dim=False,
            )
            for _ in range(num_layers)
        ]
    )
    self.text_connector = LtxTextConnector(
        dim=cross_attention_dim,
        heads=connector_num_attention_heads,
        head_dim=connector_attention_head_dim,
        layers=connector_num_layers,
        num_learnable_registers=connector_num_learnable_registers,
        theta=rope_theta,
        base_seq_len=connector_rope_base_seq_len,
        double_precision=rope_double_precision,
        mesh=mesh,
        rngs=rngs,
        dtype=text_connector_dtype,
    )
    self.scale_shift_table = nnx.data(None)
    self.norm_out = nnx.data(None)
    self.proj_out = nnx.data(None)
    if construct_video_output_head:
      self.scale_shift_table = nnx.Param(
          nnx.with_partitioning(
              lambda key, shape: jax.random.normal(key, shape, dtype=weights_dtype) / jnp.sqrt(inner_dim),
              sharding_specs.scale_shift_table,
          )(rngs.params(), (2, inner_dim))
      )
      self.norm_out = nnx.LayerNorm(
          inner_dim, epsilon=1e-6, use_scale=False, use_bias=False, rngs=rngs, dtype=jnp.float32, param_dtype=jnp.float32
      )
      self.proj_out = nnx.Linear(
          inner_dim,
          self.out_channels,
          rngs=rngs,
          dtype=dtype,
          param_dtype=weights_dtype,
          kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), sharding_specs.out_embed_kernel),
          bias_init=nnx.with_partitioning(nnx.initializers.zeros, sharding_specs.out_embed_bias),
      )

    self._build_candidate_action_modules(rngs, action_embedder_hidden_dim_mult)
    self._build_cross_attention_proprio(rngs)
    self._build_readout_free_action_embedder(rngs, action_embedder_hidden_dim_mult)
    self._build_observation_proprio(rngs)
    self._build_experts(
        rngs,
        expert_layer_kwargs={
            "qk_norm": "rms_norm_across_heads",
            "flash_min_seq_length": flash_min_seq_length,
            "flash_block_sizes": flash_block_sizes,
            "mesh": mesh,
            "attention_kernel": module_attention_kernel,
            "mask_padding_tokens": True,
            "use_memory_efficient_attention": use_memory_efficient_attention,
        },
    )

  # ─── positions ────────────────────────────────────────────────────────────

  def _rotary(self, coords: jax.Array) -> LtxRotary:
    """Split-RoPE of `[1, 3, tokens, 2]` `(seconds, pixels, pixels)` start/end coordinates."""
    cos, sin = self.rope(coords)
    return LtxRotary(cos, sin)

  def _coords(
      self,
      start_seconds: jax.Array | float,
      duration_seconds: float,
      row: jax.Array | int,
      column: jax.Array | int,
  ) -> jax.Array:
    """`[1, 3, tokens, 2]` coordinates of tokens at the given start times and patch rows and columns."""
    _, patch_height, patch_width = self.vae_scale_factors
    start_seconds, row, column = jnp.broadcast_arrays(
        jnp.atleast_1d(jnp.asarray(start_seconds, jnp.float32)),
        jnp.asarray(row, jnp.float32),
        jnp.asarray(column, jnp.float32),
    )
    time = jnp.stack([start_seconds, start_seconds + duration_seconds], axis=-1)
    height = jnp.stack([row * patch_height, (row + 1) * patch_height], axis=-1)
    width = jnp.stack([column * patch_width, (column + 1) * patch_width], axis=-1)
    return jnp.stack([time, height, width], axis=0)[None]

  def _current_time_seconds(self, num_observation_latents: int) -> float:
    """Start of the last pixel frame of the observation latents, in the native causal coordinates."""
    temporal_factor = self.vae_scale_factors[0]
    return max(temporal_factor * (num_observation_latents - 1) + self.causal_offset - 1, 0) / self.frame_rate

  def _positions_outside_video(self, layout: LtxLayout, seconds_after_current_frame: np.ndarray) -> LtxRotary:
    """Tokens spanning one frame of the video grid from `t_now + seconds_after_current_frame`, in the state cell."""
    return self._rotary(
        self._coords(
            layout.current_time_seconds + seconds_after_current_frame,
            1.0 / self.frame_rate,
            row=layout.latent_height,
            column=layout.latent_width,
        )
    )

  def _video_positions(self, inputs: PreparedModelInputs) -> LtxRotary:
    return inputs.positions.slice_tokens(inputs.observation_tokens.shape[1], inputs.positions.cos.shape[2])

  def _video_conditioning(self, inputs: PreparedModelInputs) -> LtxStreamModulation:
    return inputs.conditioning.video

  def _cached_latent_text_for_video_step(
      self, cached_inputs: PreparedModelInputs, inputs: PreparedModelInputs, group_size: int
  ) -> LatentTextStreams:
    cached: LatentTextStreams = cached_inputs.main_backbone_latent_text
    if cached.video is None:
      raise ValueError("The observation cache was built without the video latents' prompts; pass their slots too.")
    # Deriving the frame width from the cached slot count can silently split a frame across prompts.
    video_frames = inputs.video_tokens.shape[1] // (inputs.layout.latent_height * inputs.layout.latent_width)
    cached_frames = cached.video.latent_slot.shape[1]
    if cached_frames != video_frames:
      raise ValueError(f"Cached prompts cover {cached_frames} video latents, but the video has {video_frames}.")
    for packed in (cached.observation, cached.video):
      if packed.owner.shape[0] != packed.latent_slot.shape[0]:
        raise ValueError("A cache for cached video steps must pack each sample's prompts on their own (per_sample).")

    def repeat_rows(packed: PackedLatentText) -> PackedLatentText:
      return jax.tree.map(lambda leaf: jnp.repeat(leaf, group_size, axis=0), packed)

    video = repeat_rows(cached.video)
    # Every row is its own packing group, so each prompt's owner is its own row.
    video = video._replace(
        prompt_modulation=_batch_sharded(_group_take(inputs.conditioning.video.prompt_modulation, video.owner, 1))
    )
    return LatentTextStreams(repeat_rows(cached.observation), video)

  # ─── timestep and prompt modulation ───────────────────────────────────────

  def _stream_modulation(self, timesteps: jax.Array, hidden_dtype: jnp.dtype) -> LtxStreamModulation:
    """Modulation at `[batch]` timesteps on the `[0, 1000]` scale, as `time_embed` and `prompt_adaln` take them."""
    batch_size = timesteps.shape[0]
    block_modulation, embedded_timestep = self.time_embed(timesteps, hidden_dtype=hidden_dtype)
    prompt_modulation, _ = self.prompt_adaln(timesteps, hidden_dtype=hidden_dtype)
    # `time_embed` shards its output features, which GSPMD otherwise propagates into every block's AdaLN sum.
    projection_axes = nn.logical_to_mesh_axes(("activation_batch", None, None))
    return LtxStreamModulation(
        block_modulation=jax.lax.with_sharding_constraint(
            block_modulation.reshape(batch_size, _NUM_BLOCK_MODULATION_ROWS, self.inner_dim), projection_axes
        ),
        prompt_modulation=jax.lax.with_sharding_constraint(
            prompt_modulation.reshape(batch_size, _NUM_PROMPT_MODULATION_ROWS, self.inner_dim), projection_axes
        ),
        embedded_timestep=jax.lax.with_sharding_constraint(
            embedded_timestep, nn.logical_to_mesh_axes(("activation_batch", None))
        ),
    )

  # ─── patchify / unpatchify ────────────────────────────────────────────────

  def _keyframe_mask(self, num_obs_tokens: int, tokens_per_latent: int, num_tokens: int) -> jax.Array:
    num_marked = num_obs_tokens if self.keyframe_marker == "observation" else tokens_per_latent
    return (jnp.arange(num_tokens) < num_marked)[None, :, None]

  def _video_hidden(self, x_video: jax.Array, inputs: PreparedModelInputs) -> jax.Array:
    """Final AdaLN of the video tokens: the `[batch, num_video_tokens, inner_dim]` input of `proj_out`."""
    if self.norm_out is None or self.proj_out is None or self.scale_shift_table is None:
      raise ValueError("video output requested from a feature-only backbone constructed without the video output head")
    embedded_timestep = inputs.conditioning.video.embedded_timestep
    scale_shift_values = self.scale_shift_table.value[None] + embedded_timestep[:, None, :]
    shift, scale = scale_shift_values[:, None, 0, :], scale_shift_values[:, None, 1, :]
    return self.norm_out(x_video) * (1 + scale) + shift

  def _video_output(self, x_video: jax.Array, inputs: PreparedModelInputs, video_latents: jax.Array) -> jax.Array:
    """Final AdaLN + `proj_out`, then the `[batch, channels, frames, height, width]` latent layout."""
    batch_size, _, num_frames, latent_height, latent_width = video_latents.shape
    output = self.proj_out(self._video_hidden(x_video, inputs))
    output = output.reshape(batch_size, num_frames, latent_height, latent_width, self.out_channels)
    return jnp.transpose(output, (0, 4, 1, 2, 3))

  def _connect_text(self, text_features: jax.Array, text_mask: jax.Array | None) -> jax.Array:
    """The frozen connector's `[batch, text_context_length, inner_dim]` context from valid-first text features.

    The connector fills the padding with its registers, so every context token is valid and the context needs no
    mask; without one the cross-attention takes the memory-efficient kernel instead of the dense masked one.
    """
    batch_size, num_text_tokens, _ = text_features.shape
    if num_text_tokens > self.text_context_length:
      raise ValueError(f"{num_text_tokens} text tokens exceed text_context_length={self.text_context_length}.")
    if text_mask is None:
      text_mask = jnp.ones((batch_size, num_text_tokens), dtype=jnp.bool_)
    padding = self.text_context_length - num_text_tokens
    text_features = _batch_sharded(jnp.pad(text_features, ((0, 0), (0, padding), (0, 0))))
    text_mask = jnp.pad(text_mask.astype(jnp.bool_), ((0, 0), (0, padding)))
    context, _ = self.text_connector(text_features, text_mask)
    return jax.lax.stop_gradient(_batch_sharded(context))

  def _pack_latent_text(
      self,
      text_features: jax.Array,
      latent_text: LatentTextSlots,
      proprio: jax.Array | None,
      *,
      num_obs_latents: int,
      num_latent_frames: int,
  ) -> LatentTextStreams:
    """Pack each stream's per-latent prompts and run the frozen connector on the distinct prompts only.

    Within groups of `latent_text_group_size` consecutive samples, the prompts any latent uses pack into
    `latent_text_connector_capacity` slots that the connector reads, each its rows of the shared buffer as its own
    prompt (which equals a single prompt with the same rows). The observation and video streams then pack the
    connector slots their latents use into `latent_text_observation_capacity` and `latent_text_video_capacity`
    packed prompts. Prompt modulation is attached once the streams' timesteps are known.

    `latent_text.per_sample` packs each sample as its own group with every capacity unbounded. A sample's latents
    read the same prompts either way, except that nothing overflows; the per-sample prompt limit still applies.
    """
    batch_size, num_text_tokens, text_dim = text_features.shape
    masks, latent_slots = latent_text.masks, latent_text.latent_slots
    if masks.ndim != 3 or masks.shape[0] != batch_size or masks.shape[2] != num_text_tokens:
      raise ValueError(f"Slot masks of shape {masks.shape} do not match text features {text_features.shape}.")
    if latent_slots.shape != (batch_size, num_latent_frames):
      raise ValueError(
          f"Per-latent prompt slots have shape {latent_slots.shape}, expected {(batch_size, num_latent_frames)}."
      )
    if not self.latent_text_history_prompts:
      # The history latents read the current frame's prompt, so only the prediction latents' prompts vary.
      current = latent_slots[:, num_obs_latents - 1 : num_obs_latents]
      latent_slots = jnp.concatenate(
          [jnp.broadcast_to(current, (batch_size, num_obs_latents)), latent_slots[:, num_obs_latents:]], axis=1
      )
    per_sample = latent_text.per_sample
    group_size = 1 if per_sample else self.latent_text_group_size
    if batch_size % group_size:
      raise ValueError(f"Batch {batch_size} does not split into per-latent prompt groups of {group_size}.")
    num_groups, num_slots = batch_size // group_size, masks.shape[1]
    # The connector runs once per distinct prompt of each group, over every latent of both streams.
    connector_capacity = (
        group_size * num_slots
        if per_sample or self.latent_text_connector_capacity is None
        else self.latent_text_connector_capacity
    )
    connector_entries, connector_slot = _pack_latent_prompts(
        latent_slots, num_slots=num_slots, group_size=group_size, capacity=connector_capacity
    )
    connector_owner = connector_entries // num_slots
    features = _batch_sharded(_group_take(text_features, connector_owner, group_size)).reshape(
        num_groups * connector_capacity, num_text_tokens, text_dim
    )
    connector_masks = jnp.take_along_axis(
        masks.reshape(num_groups, group_size * num_slots, num_text_tokens), connector_entries[..., None], axis=1
    )
    context = self._connect_text(features, connector_masks.reshape(num_groups * connector_capacity, num_text_tokens))
    context = context.reshape(num_groups, connector_capacity, *context.shape[1:])
    proprio_keep = None
    if proprio is not None and self.proprio_conditioning == "cross_attention":
      proprio_token, proprio_keep = self._proprio_token(proprio, context.dtype)
      context = jnp.concatenate([context, _group_take(proprio_token, connector_owner, group_size)[:, :, None, :]], axis=2)
    context = _batch_sharded(context)

    def pack(stream_connector_slot: jax.Array, capacity: int | None, prompts_per_sample: int | None) -> PackedLatentText:
      # Each sample's latents name group-wide connector slots, so a sample's slot ids range over the group's.
      capacity = group_size * connector_capacity if capacity is None else capacity
      entries, latent_slot = _pack_latent_prompts(
          stream_connector_slot, num_slots=connector_capacity, group_size=group_size, capacity=capacity
      )
      stream_context = jnp.take_along_axis(context, (entries % connector_capacity)[:, :, None, None], axis=1)
      # A sample's latents read at most as many distinct prompts as it has slots or latents, or the configured
      # limit, which bounds the keys each query's segment is laid out among.
      max_prompts = min(num_slots, stream_connector_slot.shape[1])
      if prompts_per_sample is not None and prompts_per_sample < max_prompts:
        max_prompts = prompts_per_sample
        latent_slot = _limit_distinct_prompts(latent_slot, max_prompts)
      return PackedLatentText(
          _batch_sharded(stream_context),
          entries // connector_capacity,
          latent_slot,
          _sample_prompt_positions(latent_slot, max_prompts),
          None,
          proprio_keep,
      )

    if self.latent_text_history_prompts:
      observation_capacity, observation_prompts_per_sample = (
          None if per_sample else self.latent_text_observation_capacity,
          self.latent_text_prompts_per_sample,
      )
    else:
      # Every history latent of a sample reads the same prompt, so its keys hold one prompt.
      observation_capacity, observation_prompts_per_sample = group_size, 1
    observation = pack(connector_slot[:, :num_obs_latents], observation_capacity, observation_prompts_per_sample)
    video = None
    if num_latent_frames > num_obs_latents:
      video_capacity = None if per_sample else self.latent_text_video_capacity
      video = pack(connector_slot[:, num_obs_latents:], video_capacity, self.latent_text_prompts_per_sample)
    return LatentTextStreams(observation, video)

  def _proprio_token(self, proprio: jax.Array, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array | None]:
    """Each sample's `[batch, inner_dim]` proprio token and, under `mask_absent_proprio`, `[batch]` whether it has
    one (its proprio is finite); None when every sample does."""
    assert self.proprio_encoder is not None
    proprio_keep = None
    if self.mask_absent_proprio:
      proprio_keep = jnp.all(jnp.isfinite(proprio), axis=-1)
      # The hidden token still runs through the encoder, whose gradient a non-finite input would poison.
      proprio = jnp.where(proprio_keep[:, None], proprio, 0)
    return self.proprio_encoder(proprio.astype(dtype)), proprio_keep

  def _append_proprio(self, cross_attn_context: jax.Array, proprio: jax.Array) -> tuple[jax.Array, jax.Array | None]:
    """The connector's context with each sample's proprio token appended as its last row, and the `[batch, rows]`
    mask of the rows each sample may read: None unless `mask_absent_proprio` hides some sample's proprio row."""
    proprio_token, proprio_keep = self._proprio_token(proprio, cross_attn_context.dtype)
    cross_attn_context = jnp.concatenate([cross_attn_context, proprio_token[:, None, :]], axis=1)
    if proprio_keep is None:
      return cross_attn_context, None
    return cross_attn_context, _proprio_row_keep(proprio_keep, num_rows=cross_attn_context.shape[1])

  # ─── input preparation ────────────────────────────────────────────────────

  def _prepare_inputs(
      self,
      observation_latents: jax.Array,
      video_latents: jax.Array | None,
      timesteps: jax.Array,
      cross_attn_context: jax.Array,
      cross_attn_mask: jax.Array | None,
      proprio: jax.Array | None,
      latent_text: LatentTextSlots | None = None,
  ) -> PreparedModelInputs:
    """Patchify, position and modulate the observation and video latents.

    `timesteps` is `[batch]` (or `[batch, tokens]`, uniform within each row) on the `[0, 1000]` scale; observation
    tokens are always modulated at 0. `cross_attn_context` holds the text features the connector reads; experts see
    the connector's output as their text.

    With `latent_text`, the connector reads each slot's rows of `cross_attn_context` as its own prompt, and the
    main backbone's cross-attention reads the packed per-latent prompts of `main_backbone_latent_text` (see
    `_pack_latent_text`). The single-prompt context fields, which the experts read, then hold each sample's prompt
    at the current frame. Without `video_latents`, slots that also cover the video latents pack those latents'
    prompts too, unmodulated (an observation cache for cached video steps).
    """
    batch_size, _, num_obs_latents, latent_height, latent_width = observation_latents.shape
    latent_stack = observation_latents
    if video_latents is not None:
      latent_stack = jnp.concatenate([observation_latents, video_latents], axis=2)
    num_latent_frames = latent_stack.shape[2]
    num_prompted_latents = num_latent_frames
    if latent_text is not None and video_latents is None:
      num_prompted_latents = latent_text.latent_slots.shape[1]
    latent_streams = None
    if latent_text is None:
      cross_attn_context, cross_attn_mask = self._connect_text(cross_attn_context, cross_attn_mask), None
      raw_text_context, raw_text_mask = cross_attn_context, cross_attn_mask
      if proprio is not None and self.proprio_conditioning == "cross_attention":
        cross_attn_context, cross_attn_mask = self._append_proprio(cross_attn_context, proprio)
    else:
      if proprio is not None and self.proprio_conditioning == "observation_token":
        raise ValueError("Per-latent prompts need every observation token to belong to a latent.")
      latent_streams = self._pack_latent_text(
          cross_attn_context,
          latent_text,
          proprio,
          num_obs_latents=num_obs_latents,
          num_latent_frames=num_prompted_latents,
      )
      cross_attn_context = _current_frame_prompt(latent_streams.observation.context, latent_streams.observation)
      cross_attn_mask = None
      proprio_keep = latent_streams.observation.proprio_keep
      if proprio_keep is not None:
        # The single-prompt context ends in the proprio row, which the same samples must not read.
        cross_attn_mask = _proprio_row_keep(proprio_keep, num_rows=cross_attn_context.shape[1])
      raw_text_context, raw_text_mask = cross_attn_context[:, : self.text_context_length], None
    tokens_per_latent = latent_height * latent_width
    num_obs_tokens = num_obs_latents * tokens_per_latent
    num_tokens = num_latent_frames * tokens_per_latent
    packed = jnp.transpose(latent_stack, (0, 2, 3, 4, 1)).reshape(batch_size, num_tokens, self.in_channels)
    tokens = self.proj_in(packed)
    keyframe_mask = self._keyframe_mask(num_obs_tokens, tokens_per_latent, num_tokens).astype(tokens.dtype)
    tokens = tokens + keyframe_mask * self.keyframes_abs_pos_embedding.value.astype(tokens.dtype)
    observation_tokens = tokens[:, :num_obs_tokens]
    video_tokens = tokens[:, num_obs_tokens:] if video_latents is not None else None

    positions = self._rotary(
        self.rope.prepare_video_coords(1, num_latent_frames, latent_height, latent_width, fps=self.frame_rate)
    )
    layout = LtxLayout(latent_height, latent_width, self._current_time_seconds(num_obs_latents))
    if proprio is not None and self.proprio_conditioning == "observation_token":
      assert self.proprio_token_embed is not None
      proprio_token = self.proprio_token_embed(proprio.astype(observation_tokens.dtype))[:, None, :]
      observation_tokens = jnp.concatenate([observation_tokens, proprio_token], axis=1)
      positions = _concatenate_rotaries([
          positions.slice_tokens(0, num_obs_tokens),
          self._proprio_positions(layout),
          positions.slice_tokens(num_obs_tokens, num_tokens),
      ])

    if self.block_ops.splash_attention:
      replicated = nn.logical_to_mesh_axes((None, None, None))
      head_tables = RopeHeadTables.from_split_rotary(positions.cos, positions.sin)
      positions = positions._replace(
          head_tables=RopeHeadTables(*(jax.lax.with_sharding_constraint(table, replicated) for table in head_tables))
      )

    video_timesteps = timesteps if timesteps.ndim == 1 else timesteps[:, 0]
    observation_modulation = self._stream_modulation(jnp.zeros_like(video_timesteps), tokens.dtype)
    video_modulation = (
        self._stream_modulation(video_timesteps, tokens.dtype) if video_latents is not None else observation_modulation
    )
    if latent_streams is not None:

      def with_owner_modulation(packed: PackedLatentText, modulation: LtxStreamModulation) -> PackedLatentText:
        # The packing's own groups, which per-sample packing makes single samples.
        group_size = batch_size // packed.owner.shape[0]
        owner_modulation = _group_take(modulation.prompt_modulation, packed.owner, group_size)
        return packed._replace(prompt_modulation=_batch_sharded(owner_modulation))

      video_text = latent_streams.video
      if video_text is not None and video_latents is not None:
        video_text = with_owner_modulation(video_text, video_modulation)
      latent_streams = LatentTextStreams(
          with_owner_modulation(latent_streams.observation, observation_modulation), video_text
      )
    return PreparedModelInputs(
        observation_tokens=observation_tokens,
        video_tokens=video_tokens,
        positions=positions,
        layout=layout,
        conditioning=LtxStreamConditioning(video=video_modulation, observation=observation_modulation),
        main_backbone_cross_attention_context=cross_attn_context.astype(tokens.dtype),
        main_backbone_cross_attention_mask=cross_attn_mask,
        raw_text_context=raw_text_context,
        raw_text_mask=raw_text_mask,
        main_backbone_latent_text=latent_streams,
    )
