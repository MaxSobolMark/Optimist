"""Cached `with_partitioning(initializer, axes)` wrappers.

`nnx.with_partitioning(nnx.initializers.lecun_normal(), axes)` returns a
fresh closure on every call, and `lecun_normal()` itself returns a fresh
initializer each call. When optimist's training loop traces module
construction twice (`jax.eval_shape`, then `jax.jit`), the two traces
produce different closure identities, the resulting `static_fields`
don't compare equal, and `out_shardings` can't match. Caching by axes
tuple gives every `__init__` the same wrapper across traces.
"""

import functools

import flax.linen as nn
from flax import nnx


_NNX_LECUN = nnx.initializers.lecun_normal()
_NNX_XAVIER = nnx.initializers.xavier_uniform()
_LINEN_LECUN = nn.initializers.lecun_normal()


@functools.cache
def nnx_lecun(axes):
  return nnx.with_partitioning(_NNX_LECUN, axes)


@functools.cache
def nnx_xavier(axes):
  return nnx.with_partitioning(_NNX_XAVIER, axes)


@functools.cache
def nnx_zeros(axes):
  return nnx.with_partitioning(nnx.initializers.zeros, axes)


@functools.cache
def nnx_ones(axes):
  return nnx.with_partitioning(nnx.initializers.ones, axes)


@functools.cache
def linen_lecun(axes):
  return nn.with_logical_partitioning(_LINEN_LECUN, axes)


@functools.cache
def linen_zeros(axes):
  return nn.with_logical_partitioning(nn.initializers.zeros, axes)


@functools.cache
def linen_ones(axes):
  return nn.with_logical_partitioning(nn.initializers.ones, axes)
