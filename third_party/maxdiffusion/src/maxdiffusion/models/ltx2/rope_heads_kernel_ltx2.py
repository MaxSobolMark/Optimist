"""
Pallas kernels that turn LTX's token-major Q/K/V projections into the head-major, padded inputs of splash attention.

XLA lowers the reference sequence (Q/K RMS norm, head split, split RoPE in float32, the query scale, padding to whole
splash blocks) to float32 head-major copies and transposes that cost more than the RoPE math itself. These kernels
read a `[batch, tokens, heads * head_dim]` projection once, zero-padded to whole token tiles, and write the
`[batch, heads, padded_tokens, head_dim]` splash operand directly, with the padded rows zeroed:

- `norm_rope_heads`: RMS norm (float32 statistics, rounded to the projection's dtype as the reference Q/K norms are),
  split RoPE (float32 math, rounded again) and an optional query scale, for queries and keys;
- `heads_padded`: head split and padding alone, for values.

The kernels slice heads along lanes, so `head_dim` must be a multiple of 128. Each has a custom backward kernel.
Results match the XLA reference to the rounding of the projection's dtype: the RMS statistics and the norm-scale
gradient sum in a different order than XLA's fusions.

With an active mesh the kernels and their backward run per device on its slice of the batch, which must divide over
the mesh axes of `activation_batch` (as splash attention requires).
"""

from collections.abc import Callable
import functools
from typing import NamedTuple

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from flax import nnx
import flax.linen as nn

# Token rows per kernel tile; tables and projections are read one tile at a time.
_BLOCK_TOKENS = 128
_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


class RopeHeadTables(NamedTuple):
  """Full-width split-RoPE tables of a token sequence, each `[heads, tokens, head_dim]` float32.

  `cos` holds the cosines twice (`[cos, cos]`) and `sin_signed` holds `[-sin, sin]`, so a row's rotation is
  `x * cos + swap_halves(x) * sin_signed`.
  """

  cos: jax.Array
  sin_signed: jax.Array

  @classmethod
  def from_split_rotary(cls, cos: jax.Array, sin: jax.Array) -> "RopeHeadTables":
    """Tables of `[1, heads, tokens, head_dim // 2]` split-RoPE cosines and sines."""
    cos, sin = cos[0].astype(jnp.float32), sin[0].astype(jnp.float32)
    return cls(jnp.concatenate([cos, cos], axis=-1), jnp.concatenate([-sin, sin], axis=-1))

  def slice_tokens(self, start: int, stop: int) -> "RopeHeadTables":
    return RopeHeadTables(self.cos[:, start:stop], self.sin_signed[:, start:stop])


def _swap_halves(x: jax.Array) -> jax.Array:
  return pltpu.roll(x, x.shape[-1] // 2, 1)


_COMPILER_PARAMS = pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"), vmem_limit_bytes=_VMEM_LIMIT_BYTES)


def _whole_tiles_length(length: int) -> int:
  return -(-length // _BLOCK_TOKENS) * _BLOCK_TOKENS


def _pad_to_whole_tiles(x: jax.Array, axis: int) -> jax.Array:
  """`x` with zero rows appended along `axis` up to a whole number of token tiles.

  The kernels must read whole tiles only: reading a partial last tile can load past the end of its VMEM buffer and
  halt the TPU core (`vmem_address_out_of_range_vld1`).
  """
  num_missing_rows = _whole_tiles_length(x.shape[axis]) - x.shape[axis]
  padding = [(0, 0)] * x.ndim
  padding[axis] = (0, num_missing_rows)
  return jnp.pad(x, padding)


def _valid_rows(length: int, num_lanes: int) -> jax.Array:
  rows = pl.program_id(0) * _BLOCK_TOKENS + jax.lax.broadcasted_iota(jnp.int32, (_BLOCK_TOKENS, num_lanes), 0)
  return rows < length


def map_over_batch_shards(
    function: Callable[..., jax.Array], *, in_batch_sharded: tuple[bool, ...]
) -> Callable[..., jax.Array]:
  """`function` per device on its slice of the batch under an active mesh; unchanged without one.

  Inputs flagged in `in_batch_sharded` are split along their leading axis, the others replicated; the output is
  split along its leading axis. Mapping the custom-VJP functions as a whole keeps their backward per device too, and
  sums the gradients of replicated inputs over the batch shards.
  """
  mesh = jax.sharding.get_abstract_mesh()
  batch_axes = nn.logical_to_mesh_axes(("activation_batch",))[0]
  if mesh.empty or batch_axes is None:
    return function
  batch_spec = jax.sharding.PartitionSpec(batch_axes)
  in_specs = tuple(batch_spec if sharded else jax.sharding.PartitionSpec() for sharded in in_batch_sharded)
  return jax.shard_map(function, mesh=mesh, in_specs=in_specs, out_specs=batch_spec, check_vma=False)


# ─── head split and padding (values) ──────────────────────────────────────────


def _heads_forward_kernel(x_ref, o_ref, *, num_heads: int, head_dim: int, length: int):
  valid = _valid_rows(length, head_dim)
  for head in range(num_heads):
    rows = x_ref[0, :, head * head_dim : (head + 1) * head_dim]
    o_ref[0, head] = jnp.where(valid, rows, jnp.zeros_like(rows))


def _heads_backward_kernel(g_ref, dx_ref, *, num_heads: int, head_dim: int):
  for head in range(num_heads):
    dx_ref[0, :, head * head_dim : (head + 1) * head_dim] = g_ref[0, head]


def _heads_forward(x: jax.Array, num_heads: int, padded_length: int, length: int, interpret: bool) -> jax.Array:
  batch_size, num_input_rows, width = x.shape
  head_dim = width // num_heads
  last_input_tile = num_input_rows // _BLOCK_TOKENS - 1
  return pl.pallas_call(
      functools.partial(_heads_forward_kernel, num_heads=num_heads, head_dim=head_dim, length=length),
      grid=(padded_length // _BLOCK_TOKENS, batch_size),
      # Tiles past the input re-read its last tile; their rows are zeroed.
      in_specs=[pl.BlockSpec((1, _BLOCK_TOKENS, width), lambda i, b: (b, jnp.minimum(i, last_input_tile), 0))],
      out_specs=pl.BlockSpec((1, num_heads, _BLOCK_TOKENS, head_dim), lambda i, b: (b, 0, i, 0)),
      out_shape=jax.ShapeDtypeStruct((batch_size, num_heads, padded_length, head_dim), x.dtype),
      compiler_params=_COMPILER_PARAMS,
      interpret=interpret,
  )(x)


def _heads_backward(g: jax.Array, num_input_rows: int, interpret: bool) -> jax.Array:
  batch_size, num_heads, _, head_dim = g.shape
  return pl.pallas_call(
      functools.partial(_heads_backward_kernel, num_heads=num_heads, head_dim=head_dim),
      grid=(num_input_rows // _BLOCK_TOKENS, batch_size),
      in_specs=[pl.BlockSpec((1, num_heads, _BLOCK_TOKENS, head_dim), lambda i, b: (b, 0, i, 0))],
      out_specs=pl.BlockSpec((1, _BLOCK_TOKENS, num_heads * head_dim), lambda i, b: (b, i, 0)),
      out_shape=jax.ShapeDtypeStruct((batch_size, num_input_rows, num_heads * head_dim), g.dtype),
      compiler_params=_COMPILER_PARAMS,
      interpret=interpret,
  )(g)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _heads_padded(x: jax.Array, num_heads: int, padded_length: int, length: int, interpret: bool) -> jax.Array:
  return _heads_forward(x, num_heads, padded_length, length, interpret)


def _heads_padded_forward(x, num_heads, padded_length, length, interpret):
  return _heads_forward(x, num_heads, padded_length, length, interpret), None


def _heads_padded_backward(num_heads, padded_length, length, interpret, residuals, g):
  del num_heads, padded_length, residuals
  # The gradient covers the tile-padded input; the transpose of `_pad_to_whole_tiles` drops its padding rows.
  return (_heads_backward(g, _whole_tiles_length(length), interpret),)


_heads_padded.defvjp(_heads_padded_forward, _heads_padded_backward)


def _check_padded_length(padded_length: int, num_tokens: int) -> None:
  if padded_length % _BLOCK_TOKENS or padded_length < num_tokens:
    raise ValueError(f"padded_length {padded_length} must be a multiple of {_BLOCK_TOKENS} covering {num_tokens}.")


def heads_padded(x: jax.Array, num_heads: int, padded_length: int, *, interpret: bool = False) -> jax.Array:
  """`[batch, tokens, heads * head_dim]` -> `[batch, heads, padded_length, head_dim]`, padded rows zero.

  `padded_length` must be a multiple of 128 that covers the tokens.
  """
  _check_padded_length(padded_length, x.shape[1])
  per_shard = functools.partial(
      _heads_padded, num_heads=num_heads, padded_length=padded_length, length=x.shape[1], interpret=interpret
  )
  return map_over_batch_shards(per_shard, in_batch_sharded=(True,))(_pad_to_whole_tiles(x, axis=1))


# ─── RMS norm + split RoPE + head split + padding (queries and keys) ──────────


def _norm_rope_forward_kernel(
    x_ref, w_ref, cos_ref, sin_ref, o_ref, *, num_heads: int, head_dim: int, length: int, eps: float, scale: float | None
):
  dtype = o_ref.dtype
  valid = _valid_rows(length, head_dim)
  x = x_ref[0].astype(jnp.float32)
  inverse_rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
  for head in range(num_heads):
    lanes = slice(head * head_dim, (head + 1) * head_dim)
    normalized = (x[:, lanes] * (inverse_rms * w_ref[:, lanes])).astype(dtype).astype(jnp.float32)
    rotated = (normalized * cos_ref[head] + _swap_halves(normalized) * sin_ref[head]).astype(dtype)
    if scale is not None:
      rotated = (rotated.astype(jnp.float32) * scale).astype(dtype)
    o_ref[0, head] = jnp.where(valid, rotated, jnp.zeros_like(rotated))


def _norm_rope_backward_kernel(
    g_ref,
    x_ref,
    w_ref,
    cos_ref,
    sin_ref,
    dx_ref,
    dw_ref,
    normalized_grad_scratch,
    *,
    num_heads: int,
    head_dim: int,
    length: int,
    eps: float,
    scale: float | None,
):
  dtype = dx_ref.dtype
  width = num_heads * head_dim
  valid = _valid_rows(length, 1)
  x = jnp.where(valid, x_ref[0].astype(jnp.float32), 0.0)
  inverse_rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
  weighted_sum = jnp.zeros((_BLOCK_TOKENS, 1), jnp.float32)
  for head in range(num_heads):
    lanes = slice(head * head_dim, (head + 1) * head_dim)
    g = g_ref[0, head]
    if scale is not None:
      g = (g.astype(jnp.float32) * scale).astype(dtype)
    g = g.astype(jnp.float32)
    # The inverse rotation: `g * cos - swap_halves(g) * sin_signed`.
    normalized_grad = (g * cos_ref[head] - _swap_halves(g) * sin_ref[head]).astype(dtype).astype(jnp.float32)
    normalized_grad = jnp.where(valid, normalized_grad, 0.0)
    normalized_grad_scratch[:, lanes] = normalized_grad
    weighted_sum += jnp.sum(normalized_grad * w_ref[:, lanes] * x[:, lanes], axis=-1, keepdims=True)
  correction = weighted_sum * inverse_rms * inverse_rms * inverse_rms / width
  for head in range(num_heads):
    lanes = slice(head * head_dim, (head + 1) * head_dim)
    normalized_grad = normalized_grad_scratch[:, lanes]
    dx_ref[0, :, lanes] = (normalized_grad * (inverse_rms * w_ref[:, lanes]) - x[:, lanes] * correction).astype(dtype)
    dw_ref[0, :, lanes] = jnp.sum(normalized_grad * x[:, lanes] * inverse_rms, axis=0, keepdims=True)


def _norm_rope_forward(x, w, cos, sin_signed, *, eps, padded_length, length, scale, interpret):
  batch_size, num_input_rows, width = x.shape
  num_heads, _, head_dim = cos.shape
  last_input_tile = num_input_rows // _BLOCK_TOKENS - 1

  def clamped(i):
    return jnp.minimum(i, last_input_tile)

  table_spec = pl.BlockSpec((num_heads, _BLOCK_TOKENS, head_dim), lambda i, b: (0, clamped(i), 0))
  return pl.pallas_call(
      functools.partial(
          _norm_rope_forward_kernel, num_heads=num_heads, head_dim=head_dim, length=length, eps=eps, scale=scale
      ),
      # Token tiles outermost, so each tile's tables stay resident across the batch.
      grid=(padded_length // _BLOCK_TOKENS, batch_size),
      in_specs=[
          pl.BlockSpec((1, _BLOCK_TOKENS, width), lambda i, b: (b, clamped(i), 0)),
          pl.BlockSpec((1, width), lambda i, b: (0, 0)),
          table_spec,
          table_spec,
      ],
      out_specs=pl.BlockSpec((1, num_heads, _BLOCK_TOKENS, head_dim), lambda i, b: (b, 0, i, 0)),
      out_shape=jax.ShapeDtypeStruct((batch_size, num_heads, padded_length, head_dim), x.dtype),
      compiler_params=_COMPILER_PARAMS,
      interpret=interpret,
  )(x, w.reshape(1, width), cos, sin_signed)


def _norm_rope_backward(g, x, w, cos, sin_signed, *, eps, length, scale, interpret):
  batch_size, num_input_rows, width = x.shape
  num_heads, _, head_dim = cos.shape
  num_tiles = num_input_rows // _BLOCK_TOKENS
  table_spec = pl.BlockSpec((num_heads, _BLOCK_TOKENS, head_dim), lambda i, b: (0, i, 0))
  return pl.pallas_call(
      functools.partial(
          _norm_rope_backward_kernel, num_heads=num_heads, head_dim=head_dim, length=length, eps=eps, scale=scale
      ),
      grid=(num_tiles, batch_size),
      in_specs=[
          pl.BlockSpec((1, num_heads, _BLOCK_TOKENS, head_dim), lambda i, b: (b, 0, i, 0)),
          pl.BlockSpec((1, _BLOCK_TOKENS, width), lambda i, b: (b, i, 0)),
          pl.BlockSpec((1, width), lambda i, b: (0, 0)),
          table_spec,
          table_spec,
      ],
      out_specs=[
          pl.BlockSpec((1, _BLOCK_TOKENS, width), lambda i, b: (b, i, 0)),
          pl.BlockSpec((1, 1, width), lambda i, b: (b * num_tiles + i, 0, 0)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((batch_size, num_input_rows, width), x.dtype),
          jax.ShapeDtypeStruct((batch_size * num_tiles, 1, width), jnp.float32),
      ],
      scratch_shapes=[pltpu.VMEM((_BLOCK_TOKENS, width), jnp.float32)],
      compiler_params=_COMPILER_PARAMS,
      interpret=interpret,
  )(g, x, w.reshape(1, width), cos, sin_signed)


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8))
def _norm_rope_heads(x, w, cos, sin_signed, eps, padded_length, length, scale, interpret):
  return _norm_rope_forward(
      x, w, cos, sin_signed, eps=eps, padded_length=padded_length, length=length, scale=scale, interpret=interpret
  )


def _norm_rope_heads_forward(x, w, cos, sin_signed, eps, padded_length, length, scale, interpret):
  output = _norm_rope_forward(
      x, w, cos, sin_signed, eps=eps, padded_length=padded_length, length=length, scale=scale, interpret=interpret
  )
  return output, (x, w, cos, sin_signed)


def _norm_rope_heads_backward(eps, padded_length, length, scale, interpret, residuals, g):
  del padded_length
  x, w, cos, sin_signed = residuals
  dx, dw_partials = _norm_rope_backward(g, x, w, cos, sin_signed, eps=eps, length=length, scale=scale, interpret=interpret)
  return dx, jnp.sum(dw_partials, axis=(0, 1)).astype(w.dtype), jnp.zeros_like(cos), jnp.zeros_like(sin_signed)


_norm_rope_heads.defvjp(_norm_rope_heads_forward, _norm_rope_heads_backward)


def norm_rope_heads(
    x: jax.Array,
    norm: nnx.RMSNorm,
    tables: RopeHeadTables,
    padded_length: int,
    *,
    scale: float | None = None,
    interpret: bool = False,
) -> jax.Array:
  """RMS norm, split RoPE, head split and padding of a `[batch, tokens, heads * head_dim]` projection.

  `norm` normalizes over the whole projection width (its `scale` parameter gets a gradient); `tables` cover the
  projection's tokens. Returns `[batch, heads, padded_length, head_dim]` in the projection's dtype with zero rows
  past the tokens, times `scale` if given (splash attention's query scale). `padded_length` must be a multiple of
  128 that covers the tokens.
  """
  num_heads, num_tokens, head_dim = tables.cos.shape
  if x.shape[1:] != (num_tokens, num_heads * head_dim):
    raise ValueError(f"Projection {x.shape} does not match RoPE tables {tables.cos.shape}.")
  _check_padded_length(padded_length, num_tokens)
  cos, sin_signed = (_pad_to_whole_tiles(jax.lax.stop_gradient(table), axis=1) for table in tables)
  per_shard = functools.partial(
      _norm_rope_heads,
      eps=norm.epsilon,
      padded_length=padded_length,
      length=num_tokens,
      scale=scale,
      interpret=interpret,
  )
  return map_over_batch_shards(per_shard, in_batch_sharded=(True, False, False, False))(
      _pad_to_whole_tiles(x, axis=1), norm.scale.value, cos, sin_signed
  )
