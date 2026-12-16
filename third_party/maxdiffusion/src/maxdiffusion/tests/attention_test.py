"""
Copyright 2024 Google LLC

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

import contextlib
import os
import unittest
from unittest import mock
from absl.testing import absltest
from flax.linen import partitioning as nn_partitioning
import jax
from jax.sharding import Mesh
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
import numpy as np
from ..models import attention_flax
from ..models.attention_flax import FlaxAttention, NNXAttentionOp, _select_flash_block_sizes
from .. import max_utils
from .. import pyconfig

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


class UnmaskedFusedAttentionTest(unittest.TestCase):
  """Tests for the `rocm_unmasked`/`cudnn_unmasked` kernels."""

  def test_padding_preserves_unmasked_attention(self):
    if jax.default_backend() != "gpu":
      self.skipTest("Compiled Pallas attention requires a GPU")
    rng = np.random.default_rng(42)
    for query_length, key_length in ((128, 128), (90, 952), (952, 952), (952, 512), (130, 65)):
      with self.subTest(query_length=query_length, key_length=key_length):
        query = jnp.asarray(rng.normal(size=(1, query_length, 2, 64)), dtype=jnp.bfloat16)
        key = jnp.asarray(rng.normal(size=(1, key_length, 2, 64)), dtype=jnp.bfloat16)
        value = jnp.asarray(rng.normal(size=(1, key_length, 2, 64)), dtype=jnp.bfloat16)
        expected = jax.nn.dot_product_attention(query, key, value, scale=0.2, implementation="xla")
        actual = jax.jit(attention_flax._rocm_unmasked_attention, static_argnums=3)(query, key, value, 0.2)
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float32), np.asarray(expected, dtype=np.float32), atol=0.01, rtol=0.02
        )

  def test_explicit_mask_preserves_reference_route(self):
    query = jnp.ones((1, 8, 64), dtype=jnp.bfloat16)
    mask = jnp.ones((1, 8), dtype=jnp.bool_)
    for kernel in ("rocm_unmasked", "cudnn_unmasked"):
      with self.subTest(kernel=kernel), mock.patch.object(attention_flax, "_apply_attention_dot") as reference:
        attention_flax._apply_attention(
            query,
            query,
            query,
            heads=1,
            dim_head=64,
            split_head_dim=False,
            float32_qk_product=False,
            attention_kernel=kernel,
            flash_min_seq_length=0,
            use_memory_efficient_attention=True,
            scale=0.125,
            dtype=jnp.bfloat16,
            mesh=None,
            axis_names_q=None,
            axis_names_kv=None,
            flash_block_sizes=None,
            dpa_layer=None,
            attention_mask=mask,
        )
        reference.assert_called_once()
        self.assertIs(reference.call_args.args[-1], mask)


@contextlib.contextmanager
def _single_device_mesh():
  """A one-device mesh with empty axis rules, so the sharding constraints inside the
  head-reshaping helpers are no-ops on CPU."""
  devices = np.asarray(jax.devices()[:1]).reshape(1, 1, 1, 1)
  with Mesh(devices, ("data", "fsdp", "context", "tensor")), nn_partitioning.axis_rules(()):
    yield


def _masked_dot_attention(query, key, value, mask, *, dtype, split_head_dim, float32_masked_attention=True):
  """Call `_apply_attention_dot` with two heads and an explicit key mask."""
  heads = 2
  dim_head = query.shape[-1] // heads
  with _single_device_mesh():
    return attention_flax._apply_attention_dot(
        query,
        key,
        value,
        dtype=dtype,
        heads=heads,
        dim_head=dim_head,
        scale=dim_head**-0.5,
        split_head_dim=split_head_dim,
        float32_qk_product=False,
        float32_masked_attention=float32_masked_attention,
        use_memory_efficient_attention=False,
        attention_mask=mask,
    )


class HeadsAxisDenseAttentionTest(unittest.TestCase):
  """The heads-axis dense path (`split_head_dim=False`, no memory-efficient attention) matches
  `jax.nn.dot_product_attention` for merged-head 3-D and per-head 4-D inputs, with and without a key mask."""

  def _reference(self, query, key, value, mask, heads, head_dim):
    """`jax.nn.dot_product_attention` on `[batch, tokens, heads, head_dim]` inputs, merged back to 3-D."""

    def to_tokens_heads_layout(x):
      if x.ndim == 4:
        return x.transpose(0, 2, 1, 3)
      return x.reshape(x.shape[0], x.shape[1], heads, head_dim)

    output = jax.nn.dot_product_attention(
        to_tokens_heads_layout(query),
        to_tokens_heads_layout(key),
        to_tokens_heads_layout(value),
        mask=None if mask is None else mask[:, None, None, :],
    )
    return output.reshape(output.shape[0], output.shape[1], heads * head_dim)

  def test_matches_reference_for_split_and_merged_heads(self):
    rng = np.random.default_rng(0)
    batch, heads, head_dim, q_length, kv_length = 2, 4, 8, 5, 7
    mask = jnp.asarray(rng.random((batch, kv_length)) > 0.3).at[:, 0].set(True)

    def random_input(rank, length):
      shape = (batch, heads, length, head_dim) if rank == 4 else (batch, length, heads * head_dim)
      return jnp.asarray(rng.standard_normal(shape), jnp.float32)

    for rank in (3, 4):
      for attention_mask in (None, mask):
        query, key, value = (random_input(rank, length) for length in (q_length, kv_length, kv_length))
        with self.subTest(rank=rank, masked=attention_mask is not None), _single_device_mesh():
          output = attention_flax._apply_attention_dot(
              query,
              key,
              value,
              dtype=jnp.float32,
              heads=heads,
              dim_head=head_dim,
              scale=head_dim**-0.5,
              split_head_dim=False,
              float32_qk_product=False,
              float32_masked_attention=True,
              use_memory_efficient_attention=False,
              attention_mask=attention_mask,
          )
          expected = self._reference(query, key, value, attention_mask, heads, head_dim)
          np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-5)


class ForceDenseTest(unittest.TestCase):

  def test_force_dense_skips_memory_efficient_kernel(self):
    attention_op = NNXAttentionOp(
        mesh=None,
        attention_kernel="dot_product",
        scale=0.125,
        heads=1,
        dim_head=64,
        use_memory_efficient_attention=True,
        split_head_dim=False,
        float32_qk_product=False,
    )
    query = jnp.ones((1, 8, 64), dtype=jnp.float32)
    with (
        _single_device_mesh(),
        mock.patch.object(
            attention_flax, "jax_memory_efficient_attention", side_effect=lambda query, key, value, **_: query
        ) as kernel,
    ):
      attention_op.apply_attention(query, query, query)
      kernel.assert_called_once()
      kernel.reset_mock()
      attention_op.apply_attention(query, query, query, force_dense=True)
      kernel.assert_not_called()


class MaskedAttentionTrainingOnlyTest(unittest.TestCase):
  """`NNXAttentionOp` promotes masked attention to float32 only on training calls."""

  def test_float32_masked_attention_follows_deterministic(self):
    attention_op = NNXAttentionOp(
        mesh=None,
        attention_kernel="dot_product",
        scale=0.125,
        heads=1,
        dim_head=64,
        use_memory_efficient_attention=False,
        split_head_dim=False,
        float32_qk_product=False,
        float32_masked_attention=True,
    )
    query = jnp.ones((1, 8, 64), dtype=jnp.bfloat16)
    mask = jnp.ones((1, 8), dtype=bool)
    with (
        _single_device_mesh(),
        mock.patch.object(attention_flax, "_apply_attention", wraps=attention_flax._apply_attention) as apply,
    ):
      attention_op.apply_attention(query, query, query, attention_mask=mask)
      self.assertFalse(apply.call_args.kwargs["float32_masked_attention"])
      attention_op.apply_attention(query, query, query, attention_mask=mask, deterministic=True)
      self.assertFalse(apply.call_args.kwargs["float32_masked_attention"])
      attention_op.apply_attention(query, query, query, attention_mask=mask, deterministic=False)
      self.assertTrue(apply.call_args.kwargs["float32_masked_attention"])


class MaskedAttentionPrecisionTest(unittest.TestCase):
  """With `float32_masked_attention`, the masked dense path runs its scores, softmax and P/V in
  float32 and returns the requested dtype."""

  # (query_length, key_length): a tiny smoke case, and the observation-history query
  # length at which bf16 key gradients overflowed against a 512-token text context.
  SHAPES = ((8, 8), (1200, 512))

  def _inputs(self, query_length, key_length, seed=0):
    rng = np.random.default_rng(seed)
    # Scaling Q and K by 3 spreads the scores wide enough that bf16 rounding is visible.
    query = jnp.asarray(3.0 * rng.normal(size=(1, query_length, 128)), dtype=jnp.bfloat16)
    key = jnp.asarray(3.0 * rng.normal(size=(1, key_length, 128)), dtype=jnp.bfloat16)
    value = jnp.asarray(rng.normal(size=(1, key_length, 128)), dtype=jnp.bfloat16)
    # Mask out roughly 30% of the keys.
    mask = jnp.asarray(rng.random((1, key_length)) < 0.7)
    return query, key, value, mask

  def test_bf16_masked_output_matches_float32_reference(self):
    for split_head_dim in (False, True):
      for query_length, key_length in self.SHAPES:
        with self.subTest(split_head_dim=split_head_dim, query_length=query_length, key_length=key_length):
          query, key, value, mask = self._inputs(query_length, key_length)
          actual = _masked_dot_attention(query, key, value, mask, dtype=jnp.bfloat16, split_head_dim=split_head_dim)
          expected = _masked_dot_attention(
              query.astype(jnp.float32),
              key.astype(jnp.float32),
              value.astype(jnp.float32),
              mask,
              dtype=jnp.float32,
              split_head_dim=split_head_dim,
          )
          self.assertEqual(actual.dtype, jnp.bfloat16)
          self.assertEqual(expected.dtype, jnp.float32)
          # The bf16 run differs only by rounding the output to bf16, so the two agree to bf16
          # precision.
          np.testing.assert_allclose(np.asarray(actual, dtype=np.float32), np.asarray(expected), rtol=2**-7, atol=2**-7)

  def test_bf16_masked_gradients_are_finite_and_match_float32_reference(self):
    query_length, key_length = self.SHAPES[-1]
    query, key, value, mask = self._inputs(query_length, key_length)

    def loss(query, key, value, mask, dtype):
      out = _masked_dot_attention(query, key, value, mask, dtype=dtype, split_head_dim=False)
      return jnp.sum(out.astype(jnp.float32) ** 2)

    grads = jax.grad(loss, argnums=(0, 1, 2))(query, key, value, mask, jnp.bfloat16)
    reference_grads = jax.grad(loss, argnums=(0, 1, 2))(
        query.astype(jnp.float32), key.astype(jnp.float32), value.astype(jnp.float32), mask, jnp.float32
    )
    for name, grad, reference in zip(("query", "key", "value"), grads, reference_grads):
      with self.subTest(gradient=name):
        self.assertEqual(grad.dtype, jnp.bfloat16)
        self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))
        reference_magnitude = float(jnp.max(jnp.abs(reference)))
        np.testing.assert_allclose(
            np.asarray(grad, dtype=np.float32),
            np.asarray(reference),
            rtol=2**-6,
            atol=2**-6 * reference_magnitude,
        )

  def test_float32_promotion_is_opt_in(self):
    query, key, value, mask = self._inputs(*self.SHAPES[-1])
    expected = _masked_dot_attention(
        query.astype(jnp.float32),
        key.astype(jnp.float32),
        value.astype(jnp.float32),
        mask,
        dtype=jnp.float32,
        split_head_dim=False,
    )
    error_by_flag = {}
    for float32_masked_attention in (False, True):
      actual = _masked_dot_attention(
          query,
          key,
          value,
          mask,
          dtype=jnp.bfloat16,
          split_head_dim=False,
          float32_masked_attention=float32_masked_attention,
      )
      self.assertEqual(actual.dtype, jnp.bfloat16)
      error_by_flag[float32_masked_attention] = float(jnp.max(jnp.abs(actual.astype(jnp.float32) - expected)))
    self.assertGreater(error_by_flag[False], error_by_flag[True])

  def test_masked_keys_do_not_influence_output(self):
    query, key, value, mask = self._inputs(*self.SHAPES[0])
    masked_out = ~mask[0]
    perturbed_key = key.at[:, masked_out].add(5.0)
    perturbed_value = value.at[:, masked_out].add(5.0)
    baseline = _masked_dot_attention(query, key, value, mask, dtype=jnp.bfloat16, split_head_dim=False)
    perturbed = _masked_dot_attention(query, perturbed_key, perturbed_value, mask, dtype=jnp.bfloat16, split_head_dim=False)
    np.testing.assert_array_equal(np.asarray(baseline, dtype=np.float32), np.asarray(perturbed, dtype=np.float32))


class AttentionTest(unittest.TestCase):
  """Test Attention"""

  def setUp(self):
    AttentionTest.dummy_data = {}

  def _ulysses_mesh(self):
    devices = np.array(jax.devices()[:2]).reshape(1, 1, 2, 1)
    return Mesh(devices, ("data", "fsdp", "context", "tensor"))

  def _ulysses_ring_mesh(self):
    devices = np.array(jax.devices()[:4]).reshape(1, 1, 4, 1)
    return Mesh(devices, ("data", "fsdp", "context", "tensor"))

  def _ulysses_axis_rules(self):
    return (
        (attention_flax.BATCH, "data"),
        (attention_flax.SELF_ATTN_HEAD, None),
        (attention_flax.SELF_ATTN_Q_LENGTH, "context"),
        (attention_flax.SELF_ATTN_KV_LENGTH, "context"),
        (attention_flax.D_KV, None),
    )

  def _ulysses_ring_axis_rules(self):
    return (
        (attention_flax.BATCH, "data"),
        (attention_flax.SELF_ATTN_HEAD, None),
        (attention_flax.SELF_ATTN_Q_LENGTH, "context"),
        (attention_flax.SELF_ATTN_KV_LENGTH, "context"),
        (attention_flax.D_KV, None),
    )

  def _flash_axis_rules(self):
    return (
        (attention_flax.BATCH, "data"),
        (attention_flax.SELF_ATTN_HEAD, None),
        (attention_flax.SELF_ATTN_Q_LENGTH, "context"),
        (attention_flax.SELF_ATTN_KV_LENGTH, None),
        (attention_flax.D_KV, None),
    )

  def _ulysses_block_sizes(self, block_size=4):
    return attention_flax.BlockSizes(
        block_q=block_size,
        block_kv_compute=block_size,
        block_kv=block_size,
        block_q_dkv=block_size,
        block_kv_dkv=block_size,
        block_kv_dkv_compute=block_size,
        block_q_dq=block_size,
        block_kv_dq=block_size,
        use_fused_bwd_kernel=False,
    )

  def test_splash_attention(self):
    """Test numerics of splash attention are equivalent to dot_product"""

    pyconfig.initialize(
        [
            None,
            os.path.join(THIS_DIR, "..", "configs", "base_wan_14b.yml"),
            'flash_block_sizes={"block_q" : 512, "block_kv_compute": 512, "block_kv": 512,'
            '"block_q_dkv": 512, "block_kv_dkv": 512, "block_kv_dkv_compute": 512,'
            '"block_q_dq": 512, "block_kv_dq": 512}',
        ],
        unittest=True,
    )
    config = pyconfig.config

    batch = 8
    length = 4096
    heads = 10
    head_depth = 64

    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.normal(key1, (batch, length, heads * head_depth))
    dot_product_attention = FlaxAttention(
        heads * head_depth,
        heads,
        head_depth,
        split_head_dim=True,
        attention_kernel="dot_product",
        mesh=None,
        dtype=jnp.bfloat16,
    )

    params = dot_product_attention.init(key2, x)["params"]
    p_apply = jax.jit(dot_product_attention.apply).lower({"params": params}, x).compile()
    dot_attention_out = p_apply({"params": params}, x)

    devices_array = max_utils.create_device_mesh(config)
    mesh = Mesh(devices_array, config.mesh_axes)
    flash_block_sizes = max_utils.get_flash_block_sizes(config)
    with mesh:
      splash_attention = FlaxAttention(
          heads * head_depth,
          heads,
          head_depth,
          split_head_dim=True,
          attention_kernel="flash",
          mesh=mesh,
          dtype=jnp.bfloat16,
          flash_block_sizes=flash_block_sizes,
      )

      params = splash_attention.init(key2, x)["params"]
      p_apply = jax.jit(splash_attention.apply).lower({"params": params}, x).compile()
      splash_attention_out = p_apply({"params": params}, x)

    diff_norm = jnp.linalg.norm(dot_attention_out - splash_attention_out)

    assert diff_norm < 1.0

  def test_cross_attention_overrides_configured_flash_block_sizes(self):
    query = jnp.zeros((1, 1024, 256), dtype=jnp.bfloat16)
    key = jnp.zeros((1, 257, 256), dtype=jnp.bfloat16)
    configured_block_sizes = splash_attention_kernel.BlockSizes(
        block_q=384,
        block_kv_compute=192,
        block_kv=320,
        block_q_dkv=256,
        block_kv_dkv=288,
        block_kv_dkv_compute=160,
        block_q_dq=128,
        block_kv_dq=96,
        use_fused_bwd_kernel=False,
    )

    block_sizes = _select_flash_block_sizes(
        query=query,
        key=key,
        flash_block_sizes=configured_block_sizes,
        dtype=jnp.bfloat16,
        attention_kernel="flash",
    )

    assert block_sizes.block_q == configured_block_sizes.block_q
    assert block_sizes.block_q_dkv == configured_block_sizes.block_q
    assert block_sizes.block_q_dq == configured_block_sizes.block_q
    assert block_sizes.block_kv_compute == 257
    assert block_sizes.block_kv == 257
    assert block_sizes.block_kv_dkv == 257
    assert block_sizes.block_kv_dkv_compute == 384
    assert block_sizes.block_kv_dq == 384

  def test_default_flash_block_sizes_use_sequence_axis_for_3d_inputs(self):
    query = jnp.zeros((1, 128, 4096), dtype=jnp.bfloat16)
    key = jnp.zeros((1, 257, 4096), dtype=jnp.bfloat16)

    block_sizes = _select_flash_block_sizes(
        query=query,
        key=key,
        flash_block_sizes=None,
        dtype=jnp.bfloat16,
        attention_kernel="flash",
    )

    assert block_sizes.block_q == 1024
    assert block_sizes.block_kv_compute == 257
    assert block_sizes.block_kv == 257
    assert block_sizes.block_q_dkv == 1024
    assert block_sizes.block_kv_dkv == 257
    assert block_sizes.block_kv_dkv_compute == 128
    assert block_sizes.block_q_dq == 1024
    assert block_sizes.block_kv_dq == 128

  def test_select_flash_block_sizes_returns_configured_for_self_attention(self):
    """Block-size selection should return the configured sizes unchanged for self-attention."""
    custom_block_sizes = self._ulysses_block_sizes(block_size=16)
    query = jnp.zeros((1, 128, 1), dtype=jnp.float32)
    key = jnp.zeros((1, 128, 1), dtype=jnp.float32)

    self_attention_block_sizes = _select_flash_block_sizes(
        query=query,
        key=key,
        flash_block_sizes=custom_block_sizes,
        dtype=jnp.float32,
        attention_kernel="flash",
    )
    self.assertIs(self_attention_block_sizes, custom_block_sizes)

  def test_select_flash_block_sizes_derives_cross_attn_defaults_for_tokamax(self):
    """Block-size selection should derive cross-attn defaults and set tokamax_flash flags."""
    custom_block_sizes = self._ulysses_block_sizes(block_size=16)
    query = jnp.zeros((1, 257, 1), dtype=jnp.float32)
    key = jnp.zeros((1, 513, 1), dtype=jnp.float32)

    cross_attention_block_sizes = _select_flash_block_sizes(
        query=query,
        key=key,
        flash_block_sizes=custom_block_sizes,
        dtype=jnp.float32,
        attention_kernel="tokamax_flash",
    )
    self.assertEqual(cross_attention_block_sizes.block_q, 16)
    self.assertEqual(cross_attention_block_sizes.block_kv, 513)
    self.assertEqual(cross_attention_block_sizes.block_kv_compute, 513)
    self.assertEqual(cross_attention_block_sizes.block_kv_dkv_compute, 257)
    self.assertIsNone(cross_attention_block_sizes.block_q_dq)
    self.assertIsNone(cross_attention_block_sizes.block_kv_dq)
    self.assertTrue(cross_attention_block_sizes.use_fused_bwd_kernel)

  def test_select_flash_block_sizes_coerces_custom_carrier_for_local_flash(self):
    custom_sizes = max_utils.CustomFlashBlockSizes(
        block_q=16,
        block_kv=16,
        block_kv_compute=16,
        block_kv_compute_in=16,
        heads_per_tile=1,
    )
    query = jnp.zeros((1, 32, 64), dtype=jnp.bfloat16)

    block_sizes = _select_flash_block_sizes(
        query=query,
        key=query,
        flash_block_sizes=custom_sizes,
        dtype=jnp.bfloat16,
        attention_kernel="tokamax_flash",
    )

    self.assertTrue(block_sizes.use_fused_bwd_kernel)
    self.assertEqual(block_sizes.block_q, 16)
    self.assertEqual(block_sizes.block_kv, 16)
    self.assertEqual(block_sizes.block_kv_compute, 16)

  def test_ulysses_head_chunk_ranges_preserve_head_layout_with_remainder(self):
    ranges = attention_flax._ulysses_head_chunk_ranges(num_heads=40, ulysses_shards=8, num_chunks=2)

    self.assertEqual(ranges, [(0, 16), (16, 40)])
    self.assertEqual(
        attention_flax._ulysses_head_chunk_ranges(num_heads=40, ulysses_shards=8, num_chunks=5),
        [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)],
    )
    self.assertEqual(
        attention_flax._ulysses_head_chunk_ranges(num_heads=40, ulysses_shards=8, num_chunks=3), [(0, 8), (8, 16), (16, 40)]
    )
    self.assertEqual(attention_flax._ulysses_head_chunk_ranges(num_heads=40, ulysses_shards=8, num_chunks=1), [(0, 40)])

    head_major = jnp.arange(40 * 3, dtype=jnp.float32).reshape(40, 3)
    reconstructed = jnp.concatenate((head_major[0:16], head_major[16:40]), axis=0)
    self.assertTrue(jnp.array_equal(reconstructed, head_major))

    ranges_array = jnp.array(ranges)
    self.assertTrue(jnp.all((ranges_array[:, 1] - ranges_array[:, 0]) % 8 == 0))

  def test_ulysses_attention_round_trips_query_when_heads_are_divisible(self):
    """Ulysses attention should preserve the query layout after its collectives."""
    batch = 2
    length = 5
    heads = 4
    head_depth = 4
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_mesh()

    def fake_make_splash_mha(**unused_kwargs):
      def fake_kernel(q, k, v, segment_ids):
        del k, v, segment_ids
        return q

      return fake_kernel

    with (
        mesh,
        nn_partitioning.axis_rules(self._ulysses_axis_rules()),
        mock.patch.object(
            attention_flax.splash_attention_kernel,
            "make_splash_mha",
            side_effect=fake_make_splash_mha,
        ),
    ):
      output = attention_flax._ulysses_attention(
          query,
          key,
          value,
          heads=heads,
          mesh=mesh,
          axis_names_q=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_Q_LENGTH,
              attention_flax.D_KV,
          ),
          axis_names_kv=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_KV_LENGTH,
              attention_flax.D_KV,
          ),
          flash_block_sizes=self._ulysses_block_sizes(),
          dtype=jnp.float32,
      )

    self.assertEqual(output.shape, query.shape)
    self.assertTrue(jnp.array_equal(output, query))

  def test_ulysses_attention_chunk_counts_are_numerically_equivalent(self):
    """Chunked all-to-all should preserve the same head/sequence layout as one-shot all-to-all."""
    batch = 2
    length = 6
    heads = 8
    head_depth = 3
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_mesh()

    def fake_make_splash_mha(**unused_kwargs):
      def fake_kernel(q, k, v, segment_ids):
        del k, segment_ids
        return q + jnp.mean(v, axis=1, keepdims=True)

      return fake_kernel

    def run_with_chunks(num_chunks):
      with (
          mesh,
          nn_partitioning.axis_rules(self._ulysses_axis_rules()),
          mock.patch.object(
              attention_flax.splash_attention_kernel,
              "make_splash_mha",
              side_effect=fake_make_splash_mha,
          ),
      ):
        return attention_flax._ulysses_attention(
            query,
            key,
            value,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
            ulysses_attention_chunks=num_chunks,
        )

    one_chunk = run_with_chunks(1)
    two_chunks = run_with_chunks(2)
    three_chunks_with_remainder = run_with_chunks(3)

    self.assertEqual(one_chunk.shape, query.shape)
    self.assertTrue(jnp.array_equal(one_chunk, two_chunks))
    self.assertTrue(jnp.array_equal(one_chunk, three_chunks_with_remainder))

  def test_ulysses_attention_raises_when_heads_are_not_divisible_by_context_shards(self):
    """Ulysses attention should fail fast when heads cannot be evenly sharded."""
    batch = 2
    length = 5
    heads = 3
    head_depth = 4
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_mesh()

    with mesh, nn_partitioning.axis_rules(self._ulysses_axis_rules()):
      with self.assertRaisesRegex(
          ValueError,
          r"heads=3 and context_shards=2",
      ):
        attention_flax._ulysses_attention(
            query,
            key,
            value,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
        )

  def test_ulysses_attention_matches_flash_attention_with_same_local_kernel(self):
    """Flash and Ulysses should agree when the local splash kernel is shared."""
    batch = 2
    length = 6
    heads = 4
    head_depth = 3
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 100.0
    value = query + 200.0
    mesh = self._ulysses_mesh()

    def fake_make_splash_mha(**unused_kwargs):
      def fake_kernel(q, k, v, segment_ids):
        del k, segment_ids
        return q + jnp.mean(v, axis=1, keepdims=True)

      return fake_kernel

    with mock.patch.object(
        attention_flax.splash_attention_kernel,
        "make_splash_mha",
        side_effect=fake_make_splash_mha,
    ):
      with mesh, nn_partitioning.axis_rules(self._flash_axis_rules()):
        flash_output = attention_flax._tpu_flash_attention(
            query,
            key,
            value,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
            attention_kernel="flash",
        )

      with mesh, nn_partitioning.axis_rules(self._ulysses_axis_rules()):
        ulysses_output = attention_flax._ulysses_attention(
            query,
            key,
            value,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
        )

    self.assertEqual(flash_output.shape, ulysses_output.shape)
    self.assertTrue(jnp.array_equal(flash_output, ulysses_output))

  def test_ulysses_attention_uses_attention_mask_for_segment_ids(self):
    """Ulysses attention should forward the attention mask into kv segment ids."""
    batch = 2
    length = 5
    heads = 4
    head_depth = 3
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 100.0
    value = query + 200.0
    attention_mask = jnp.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=jnp.int32)
    mesh = self._ulysses_mesh()

    def fake_make_splash_mha(**unused_kwargs):
      def fake_kernel(q, k, v, segment_ids):
        del k, v
        kv_mask = segment_ids.kv.astype(q.dtype)[None, :, None]
        return q + kv_mask

      return fake_kernel

    with (
        mesh,
        nn_partitioning.axis_rules(self._ulysses_axis_rules()),
        mock.patch.object(
            attention_flax.splash_attention_kernel,
            "make_splash_mha",
            side_effect=fake_make_splash_mha,
        ),
    ):
      output = attention_flax._ulysses_attention(
          query,
          key,
          value,
          heads=heads,
          mesh=mesh,
          axis_names_q=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_Q_LENGTH,
              attention_flax.D_KV,
          ),
          axis_names_kv=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_KV_LENGTH,
              attention_flax.D_KV,
          ),
          flash_block_sizes=self._ulysses_block_sizes(),
          dtype=jnp.float32,
          attention_mask=attention_mask,
      )

    expected = query + jnp.broadcast_to(attention_mask[:, :, None], query.shape)
    self.assertEqual(output.shape, query.shape)
    self.assertTrue(jnp.array_equal(output, expected))

  @unittest.skipIf(len(jax.devices()) < 4, "Mask shard_map test requires at least 4 devices.")
  def test_flash_and_ulysses_shard_distinct_masks_over_batch_and_sequence(self):
    """Masks must follow data sharding and Ulysses must gather their KV axis."""
    batch = 2
    length = 6
    heads = 4
    head_depth = 3
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    attention_mask = jnp.array(
        [[1, 0, 1, 0, 1, 0], [0, 1, 1, 1, 0, 1]],
        dtype=jnp.int32,
    )
    devices = np.array(jax.devices()[:4]).reshape(2, 1, 2, 1)
    mesh = Mesh(devices, ("data", "fsdp", "context", "tensor"))

    def fake_make_splash_mha(**unused_kwargs):
      def fake_kernel(q, k, v, segment_ids):
        del k, v
        return q + jnp.sum(segment_ids.kv).astype(q.dtype)

      return fake_kernel

    with mock.patch.object(
        attention_flax.splash_attention_kernel,
        "make_splash_mha",
        side_effect=fake_make_splash_mha,
    ):
      with mesh, nn_partitioning.axis_rules(self._flash_axis_rules()):
        flash_output = attention_flax._tpu_flash_attention(
            query,
            query,
            query,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
            attention_kernel="flash",
            attention_mask=attention_mask,
        )

      with mesh, nn_partitioning.axis_rules(self._ulysses_axis_rules()):
        ulysses_output = attention_flax._ulysses_attention(
            query,
            query,
            query,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
            attention_mask=attention_mask,
        )

    expected = query + jnp.sum(attention_mask, axis=1)[:, None, None]
    self.assertTrue(jnp.array_equal(flash_output, expected))
    self.assertTrue(jnp.array_equal(ulysses_output, expected))

  @unittest.skipIf(len(jax.devices()) < 4, "Ulysses ring attention layout test requires at least 4 devices.")
  def test_ulysses_ring_attention_round_trips_query_when_heads_are_divisible(self):
    """Hybrid Ulysses+ring should preserve layout while only exposing context."""
    batch = 2
    length = 8
    heads = 4
    head_depth = 4
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_ring_mesh()

    def fake_make_ring_attention(**unused_kwargs):
      def fake_kernel(q, k, v, segment_ids):
        del k, v, segment_ids
        return q

      return fake_kernel

    with (
        mesh,
        nn_partitioning.axis_rules(self._ulysses_ring_axis_rules()),
        mock.patch.object(
            attention_flax.tokamax_ring_attention_kernel,
            "make_ring_attention",
            side_effect=fake_make_ring_attention,
        ),
    ):
      output = attention_flax._ulysses_ring_attention(
          query,
          key,
          value,
          heads=heads,
          mesh=mesh,
          axis_names_q=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_Q_LENGTH,
              attention_flax.D_KV,
          ),
          axis_names_kv=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_KV_LENGTH,
              attention_flax.D_KV,
          ),
          flash_block_sizes=self._ulysses_block_sizes(),
          dtype=jnp.float32,
          ulysses_shards=4,
      )

    self.assertEqual(output.shape, query.shape)
    self.assertTrue(jnp.array_equal(output, query))

  @unittest.skipIf(len(jax.devices()) < 4, "Ulysses ring chunk equivalence test requires at least 4 devices.")
  def test_ulysses_ring_attention_chunk_counts_are_numerically_equivalent(self):
    """Chunked Ulysses+ring all-to-all should match the one-shot layout and numerics."""
    batch = 2
    length = 8
    heads = 8
    head_depth = 3
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_ring_mesh()

    def fake_make_ring_attention(**unused_kwargs):
      def fake_kernel(q, k, v, segment_ids):
        del k, segment_ids
        return q + jnp.mean(v, axis=1, keepdims=True)

      return fake_kernel

    def run_with_chunks(num_chunks):
      with (
          mesh,
          nn_partitioning.axis_rules(self._ulysses_ring_axis_rules()),
          mock.patch.object(
              attention_flax.tokamax_ring_attention_kernel,
              "make_ring_attention",
              side_effect=fake_make_ring_attention,
          ),
      ):
        return attention_flax._ulysses_ring_attention(
            query,
            key,
            value,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
            ulysses_shards=2,
            ulysses_attention_chunks=num_chunks,
        )

    one_chunk = run_with_chunks(1)
    two_chunks = run_with_chunks(2)
    three_chunks_with_remainder = run_with_chunks(3)

    self.assertEqual(one_chunk.shape, query.shape)
    self.assertTrue(jnp.array_equal(one_chunk, two_chunks))
    self.assertTrue(jnp.array_equal(one_chunk, three_chunks_with_remainder))

  @unittest.skipIf(len(jax.devices()) < 4, "Ulysses ring attention mask test requires at least 4 devices.")
  def test_ulysses_ring_attention_masks_global_kv_padding(self):
    """Hybrid Ulysses+ring masks padding via segment ids, not a NumpyMask."""
    batch = 1
    length = 7
    heads = 4
    head_depth = 4
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_ring_mesh()
    segment_ids_seen = []

    def fake_make_ring_attention(**kwargs):
      # Padding should be handled by segment ids, so the kernel gets a FullMask.
      assert kwargs["rotate_segment_ids"] is False
      assert not hasattr(kwargs["mask"], "array")

      def fake_kernel(q, k, v, segment_ids):
        del k, v
        # Record padding masking is segment-id based; don't leak tracers outside.
        segment_ids_seen.append(segment_ids is not None and hasattr(segment_ids, "q") and hasattr(segment_ids, "kv"))
        return q

      return fake_kernel

    with (
        mesh,
        nn_partitioning.axis_rules(self._ulysses_ring_axis_rules()),
        mock.patch.object(
            attention_flax.tokamax_ring_attention_kernel,
            "make_ring_attention",
            side_effect=fake_make_ring_attention,
        ),
    ):
      output = attention_flax._ulysses_ring_attention(
          query,
          key,
          value,
          heads=heads,
          mesh=mesh,
          axis_names_q=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_Q_LENGTH,
              attention_flax.D_KV,
          ),
          axis_names_kv=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_KV_LENGTH,
              attention_flax.D_KV,
          ),
          flash_block_sizes=self._ulysses_block_sizes(),
          dtype=jnp.float32,
          ulysses_shards=2,
      )

    self.assertEqual(output.shape, query.shape)
    self.assertTrue(jnp.array_equal(output, query))
    # Padding is masked via segment ids (q and kv), not a NumpyMask.
    self.assertEqual(segment_ids_seen, [True])

  @unittest.skipIf(len(jax.devices()) < 4, "Ulysses ring attention mask test requires at least 4 devices.")
  def test_ulysses_ring_attention_folds_attention_mask_into_segment_ids(self):
    """Hybrid Ulysses+ring zeros masked kv tokens and rotates segment ids."""
    batch = 1
    length = 8
    heads = 4
    head_depth = 4
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    attention_mask = jnp.array([[1, 1, 0, 0, 1, 1, 1, 0]], dtype=jnp.int32)
    mesh = self._ulysses_ring_mesh()
    seen = []

    def fake_make_ring_attention(**kwargs):
      seen.append(kwargs["rotate_segment_ids"])

      def fake_kernel(q, k, v, segment_ids):
        del k, v, segment_ids
        return q

      return fake_kernel

    with (
        mesh,
        nn_partitioning.axis_rules(self._ulysses_ring_axis_rules()),
        mock.patch.object(
            attention_flax.tokamax_ring_attention_kernel,
            "make_ring_attention",
            side_effect=fake_make_ring_attention,
        ),
    ):
      output = attention_flax._ulysses_ring_attention(
          query,
          query,
          query,
          heads=heads,
          mesh=mesh,
          axis_names_q=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_Q_LENGTH,
              attention_flax.D_KV,
          ),
          axis_names_kv=(
              attention_flax.BATCH,
              attention_flax.SELF_ATTN_HEAD,
              attention_flax.SELF_ATTN_KV_LENGTH,
              attention_flax.D_KV,
          ),
          flash_block_sizes=self._ulysses_block_sizes(),
          dtype=jnp.float32,
          ulysses_shards=2,
          attention_mask=attention_mask,
      )

    self.assertEqual(output.shape, query.shape)
    self.assertTrue(jnp.array_equal(output, query))
    # Explicit per-token IDs must rotate with their corresponding K/V shard.
    self.assertEqual(seen, [True])

  def test_ulysses_ring_attention_raises_when_heads_are_not_divisible_by_ulysses_shards(self):
    """The hidden all-to-all head split still requires divisible heads."""
    if len(jax.devices()) < 4:
      self.skipTest("Ulysses ring attention validation test requires at least 4 devices.")
    batch = 2
    length = 8
    heads = 3
    head_depth = 4
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_ring_mesh()

    with mesh, nn_partitioning.axis_rules(self._ulysses_ring_axis_rules()):
      with self.assertRaisesRegex(
          ValueError,
          r"heads=3 and ulysses_shards=2",
      ):
        attention_flax._ulysses_ring_attention(
            query,
            key,
            value,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
            ulysses_shards=2,
        )

  def test_ulysses_ring_attention_raises_when_ulysses_shards_are_not_set(self):
    if len(jax.devices()) < 4:
      self.skipTest("Ulysses ring attention validation test requires at least 4 devices.")
    batch = 2
    length = 8
    heads = 4
    head_depth = 4
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_ring_mesh()

    with mesh, nn_partitioning.axis_rules(self._ulysses_ring_axis_rules()):
      with self.assertRaisesRegex(ValueError, r"ulysses_shards"):
        attention_flax._ulysses_ring_attention(
            query,
            key,
            value,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
        )

  def test_ulysses_ring_attention_raises_when_ulysses_shards_do_not_divide_context(self):
    if len(jax.devices()) < 4:
      self.skipTest("Ulysses ring attention validation test requires at least 4 devices.")
    batch = 2
    length = 8
    heads = 4
    head_depth = 4
    query = jnp.arange(batch * length * heads * head_depth, dtype=jnp.float32).reshape(batch, length, heads * head_depth)
    key = query + 1000.0
    value = query + 2000.0
    mesh = self._ulysses_ring_mesh()

    with mesh, nn_partitioning.axis_rules(self._ulysses_ring_axis_rules()):
      with self.assertRaisesRegex(ValueError, r"context_shards=4 and ulysses_shards=3"):
        attention_flax._ulysses_ring_attention(
            query,
            key,
            value,
            heads=heads,
            mesh=mesh,
            axis_names_q=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_Q_LENGTH,
                attention_flax.D_KV,
            ),
            axis_names_kv=(
                attention_flax.BATCH,
                attention_flax.SELF_ATTN_HEAD,
                attention_flax.SELF_ATTN_KV_LENGTH,
                attention_flax.D_KV,
            ),
            flash_block_sizes=self._ulysses_block_sizes(),
            dtype=jnp.float32,
            ulysses_shards=3,
        )


if __name__ == "__main__":
  absltest.main()
