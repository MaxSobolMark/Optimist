"""
Copyright 2025 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

     https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Expert projections, conditioning and feed-forward blocks.

The attribute paths and initialization order match the original Wan-derived expert checkpoints.
Self-attention uses the joint router and LTX rotary encoding. Cross-attention reads private text and proprioception.
"""

from typing import NamedTuple

import flax.linen as nn
from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp

from ... import common_types as axes
from .. import _init_cache as init
from ..attention_flax import NNXAttentionOp
from ..embeddings_flax import NNXFlaxTimesteps, NNXPixArtAlphaTextProjection, NNXTimestepEmbedding
from ..modeling_flax_utils import get_activation


class AdaLNModulation(NamedTuple):
  """The six AdaLN modulation tensors split from a fused `[..., 6, D]` table.

  A DiT transformer block has two AdaLN-modulated sub-blocks (self-attention
  and MLP); each gets its own `(shift, scale, gate)` triplet.
  """

  shift_attn: jax.Array
  scale_attn: jax.Array
  gate_attn: jax.Array
  shift_mlp: jax.Array
  scale_mlp: jax.Array
  gate_mlp: jax.Array


class FlowConditioning(nnx.Module):
  """One timestep per candidate and a private context at the expert width."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      time_freq_dim: int,
      text_embed_dim: int,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: jax.lax.Precision = None,
  ):
    self.timesteps_proj = NNXFlaxTimesteps(dim=time_freq_dim, flip_sin_to_cos=True, freq_shift=0)
    # The timestep MLP runs in float32 regardless of the activation dtype, matching reference Wan.
    self.time_embedder = NNXTimestepEmbedding(
        rngs=rngs,
        in_channels=time_freq_dim,
        time_embed_dim=dim,
        dtype=jnp.float32,
        weights_dtype=weights_dtype,
        precision=precision,
    )
    self.act_fn = get_activation("silu")
    self.time_proj = nnx.Linear(
        rngs=rngs,
        in_features=dim,
        out_features=6 * dim,
        dtype=jnp.float32,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=init.nnx_xavier(("embed", "mlp")),
        bias_init=init.nnx_zeros(("mlp",)),
    )
    self.text_embedder = NNXPixArtAlphaTextProjection(
        rngs=rngs,
        in_features=text_embed_dim,
        hidden_size=dim,
        act_fn="gelu_tanh",
    )

  def project_timestep(self, timestep: jax.Array) -> jax.Array:
    """Return the shift, scale and gate for each of the two residual branches."""
    if timestep.ndim != 1:
      raise ValueError(f"Expected one timestep per example, got {timestep.shape}.")
    time_embedding = self.time_embedder(self.timesteps_proj(timestep))
    with jax.named_scope("time_proj"):
      projection = self.time_proj(self.act_fn(time_embedding))
    return projection.reshape(timestep.shape[0], 6, time_embedding.shape[-1])

  def __call__(self, timestep: jax.Array, context: jax.Array) -> tuple[jax.Array, jax.Array]:
    return self.project_timestep(timestep), self.text_embedder(context)


class _GeluProjection(nnx.Module):

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim_in: int,
      dim_out: int,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: jax.lax.Precision = None,
  ):
    self.proj = nnx.Linear(
        rngs=rngs,
        in_features=dim_in,
        out_features=dim_out,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=init.nnx_xavier(("mlp", "embed")),
        bias_init=init.nnx_zeros(("embed",)),
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    with jax.named_scope("gelu"):
      x = self.proj(x)
    return nnx.gelu(x)


class ExpertFeedForward(nnx.Module):

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      inner_dim: int,
      dropout: float,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: jax.lax.Precision | None,
  ):
    self.act_fn = _GeluProjection(
        rngs=rngs, dim_in=dim, dim_out=inner_dim, dtype=dtype, weights_dtype=weights_dtype, precision=precision
    )
    self.drop_out = nnx.Dropout(dropout, deterministic=False)
    self.proj_out = nnx.Linear(
        rngs=rngs,
        in_features=inner_dim,
        out_features=dim,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=init.nnx_xavier(("embed", "mlp")),
    )

  def __call__(self, hidden_states: jax.Array, deterministic: bool = True, rngs: nnx.Rngs | None = None) -> jax.Array:
    hidden_states = self.act_fn(hidden_states)
    hidden_states = checkpoint_name(hidden_states, "ffn_activation")
    hidden_states = self.drop_out(hidden_states, deterministic=deterministic, rngs=rngs)
    with jax.named_scope("proj_out"):
      return self.proj_out(hidden_states)


class ExpertAttention(nnx.Module):
  """Project narrow residuals into the backbone head layout shared by all attention sources."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      query_dim: int,
      heads: int,
      dim_head: int,
      *,
      attention_kernel: str,
      cross_attention_dim: int | None = None,
      dropout: float = 0.0,
      eps: float = 1e-6,
      qk_norm: str | None = "rms_norm_across_heads",
      use_memory_efficient_attention: bool = False,
      flash_min_seq_length: int = 0,
      flash_block_sizes: axes.BlockSizes | None = None,
      mesh: jax.sharding.Mesh | None = None,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: jax.lax.Precision | None = None,
      mask_padding_tokens: bool = True,
      residual_checkpoint_name: str | None = None,
  ):
    if attention_kernel in {"flash", "cudnn_flash_te"} and mesh is None:
      raise ValueError(f"{attention_kernel} attention requires a mesh.")
    self.dim_head = dim_head
    self.heads = heads
    self.inner_dim = dim_head * heads
    self.qk_norm = qk_norm
    is_self_attention = cross_attention_dim is None

    cross_attention_remapped_to_flash = not is_self_attention and attention_kernel in (
        "tokamax_ring",
        "tokamax_ring_custom",
        "ulysses_ring",
        "ulysses_ring_custom",
        "ulysses_ring_custom_fixed_m",
        "ulysses_ring_custom_bidir",
        "ulysses_custom",
        "ulysses_custom_fixed_m",
    )
    if cross_attention_remapped_to_flash:
      attention_kernel = "tokamax_flash"
    if is_self_attention:
      axis_names_q = (axes.BATCH, axes.SELF_ATTN_HEAD, axes.SELF_ATTN_Q_LENGTH, axes.D_KV)
      axis_names_kv = (axes.BATCH, axes.SELF_ATTN_HEAD, axes.SELF_ATTN_KV_LENGTH, axes.D_KV)
    else:
      local_kv = attention_kernel in ("flash", "tokamax_flash", "cudnn_flash_te")
      axis_names_q = (axes.BATCH, axes.CROSS_ATTN_HEAD, axes.CROSS_ATTN_Q_LENGTH, axes.D_KV)
      axis_names_kv = (axes.BATCH, axes.CROSS_ATTN_HEAD, None if local_kv else axes.CROSS_ATTN_KV_LENGTH, axes.D_KV)

    self.attention_op = NNXAttentionOp(
        mesh=mesh,
        attention_kernel=attention_kernel,
        scale=dim_head**-0.5,
        heads=heads,
        dim_head=dim_head,
        use_memory_efficient_attention=use_memory_efficient_attention,
        split_head_dim=False,
        float32_qk_product=False,
        axis_names_q=axis_names_q,
        axis_names_kv=axis_names_kv,
        flash_min_seq_length=flash_min_seq_length,
        flash_block_sizes=flash_block_sizes,
        dtype=dtype,
        mask_padding_tokens=mask_padding_tokens,
        residual_checkpoint_name=residual_checkpoint_name,
        # The masked training path needs float32 to avoid overflowing the key gradient.
        float32_masked_attention=True,
    )

    def projection(width: int) -> nnx.Linear:
      return nnx.Linear(
          rngs=rngs,
          in_features=width,
          out_features=self.inner_dim,
          kernel_init=init.nnx_lecun(("embed", "heads")),
          dtype=dtype,
          param_dtype=weights_dtype,
          precision=precision,
          bias_init=init.nnx_zeros(("embed",)),
      )

    context_dim = query_dim if cross_attention_dim is None else cross_attention_dim
    self.query = projection(query_dim)
    self.key = projection(context_dim)
    self.value = projection(context_dim)
    self.proj_attn = nnx.Linear(
        rngs=rngs,
        in_features=self.inner_dim,
        out_features=query_dim,
        kernel_init=init.nnx_lecun(("heads", "embed")),
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        bias_init=init.nnx_zeros(("heads",)),
    )

    self.drop_out = nnx.Dropout(dropout, deterministic=False)

    self.norm_q = nnx.data(None)
    self.norm_k = nnx.data(None)
    if qk_norm is not None:
      self.norm_q = nnx.RMSNorm(
          num_features=self.inner_dim,
          rngs=rngs,
          epsilon=eps,
          dtype=dtype,
          scale_init=init.nnx_ones(("norm",)),
          param_dtype=weights_dtype,
      )

      # Existing experts use the configured epsilon on Q and the Flax default on K.
      self.norm_k = nnx.RMSNorm(
          num_features=self.inner_dim,
          rngs=rngs,
          dtype=dtype,
          scale_init=init.nnx_ones(("norm",)),
          param_dtype=weights_dtype,
      )

  def project(self, tokens: jax.Array, context: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    query = self.query(tokens)
    key = self.key(context)
    if self.qk_norm:
      query = self.norm_q(query)
      key = self.norm_k(key)
    return query, key, self.value(context)

  def cross_attention(
      self,
      hidden_states: jax.Array,
      encoder_hidden_states: jax.Array,
      encoder_attention_mask: jax.Array | None,
      deterministic: bool,
      rngs: nnx.Rngs | None,
  ) -> jax.Array:
    layout = nn.logical_to_mesh_axes((axes.BATCH, axes.LENGTH, axes.HEAD))
    query, key, value = self.project(
        jax.lax.with_sharding_constraint(hidden_states, layout),
        jax.lax.with_sharding_constraint(encoder_hidden_states, layout),
    )
    with jax.named_scope("apply_attention"):
      output = self.attention_op.apply_attention(
          checkpoint_name(query, "query_proj"),
          checkpoint_name(key, "key_proj"),
          checkpoint_name(value, "value_proj"),
          attention_mask=encoder_attention_mask,
          deterministic=deterministic,
      )
    with jax.named_scope("proj_attn"):
      output = self.proj_attn(checkpoint_name(output.astype(hidden_states.dtype), "attn_output"))
      if self.drop_out.rate > 0:
        output = self.drop_out(output, deterministic=deterministic, rngs=rngs)
      return output
