"""
Copyright 2026 Google LLC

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

import os
import jax
import jax.numpy as jnp
import unittest
from absl.testing import absltest
from flax import nnx
from jax.sharding import Mesh
from flax.linen import partitioning as nn_partitioning
from maxdiffusion import pyconfig
from maxdiffusion.max_utils import create_device_mesh
from maxdiffusion.models.ltx2.transformer_ltx2 import (
    LTX2StaticContext,
    LTX2BlockContext,
    LTX2VideoTransformerBlock,
    LTX2VideoTransformer3DModel,
    LTX2AdaLayerNormSingle,
    LTX2RotaryPosEmbed,
    first_latent_frame_keyframes_mask,
)
from maxdiffusion.models.ltx2.ltx2_utils import is_audio_stream_weight
import flax
from unittest.mock import Mock, patch, MagicMock
from maxdiffusion.pipelines.ltx2.ltx2_pipeline import LTX2Pipeline
from maxdiffusion.pyconfig import HyperParameters


flax.config.update("flax_always_shard_variable", False)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


class LTX2TransformerTest(unittest.TestCase):

  def setUp(self):
    LTX2TransformerTest.dummy_data = {}
    pyconfig.initialize(
        [
            None,
            os.path.join(THIS_DIR, "..", "..", "configs", "ltx2_video.yml"),
        ],
        unittest=True,
    )
    config = pyconfig.config
    self.config = config
    devices_array = create_device_mesh(config)
    self.mesh = Mesh(devices_array, config.mesh_axes)

    self.batch_size = 1
    self.num_frames = 4
    self.height = 32
    self.width = 32
    self.patch_size = 1
    self.patch_size_t = 1

    self.in_channels = 8
    self.out_channels = 8
    self.audio_in_channels = 4

    self.seq_len = (
        (self.num_frames // self.patch_size_t) * (self.height // self.patch_size) * (self.width // self.patch_size)
    )

    self.dim = 1024
    self.num_heads = 8
    self.head_dim = 128
    self.cross_dim = 1024  # context dim

    self.audio_dim = 1024
    self.audio_num_heads = 8
    self.audio_head_dim = 128
    self.audio_cross_dim = 1024

  def test_ltx2_rope(self):
    """Tests LTX2RotaryPosEmbed output shapes and basic functionality."""
    dim = self.dim
    patch_size = self.patch_size
    patch_size_t = self.patch_size_t
    base_num_frames = 8
    base_height = 32
    base_width = 32

    # Video RoPE
    rope = LTX2RotaryPosEmbed(
        dim=dim,
        patch_size=patch_size,
        patch_size_t=patch_size_t,
        base_num_frames=base_num_frames,
        base_height=base_height,
        base_width=base_width,
        modality="video",
    )
    ids = jnp.ones((1, 10, 3))  # (B, S, Axes) for 3D coords
    cos, sin = rope(ids)

    # Check output shape
    self.assertEqual(cos.shape, (1, 10, dim))
    self.assertEqual(sin.shape, (1, 10, dim))

  def test_ltx2_rope_split(self):
    """Tests LTX2RotaryPosEmbed with rope_type='split'."""
    dim = self.dim
    patch_size = self.patch_size
    patch_size_t = self.patch_size_t
    base_num_frames = 8
    base_height = 32
    base_width = 32

    # Video RoPE Split
    rope = LTX2RotaryPosEmbed(
        dim=dim,
        patch_size=patch_size,
        patch_size_t=patch_size_t,
        base_num_frames=base_num_frames,
        base_height=base_height,
        base_width=base_width,
        modality="video",
        rope_type="split",
    )
    ids = jnp.ones((1, 10, 3))  # (B, S, Axes)
    cos, sin = rope(ids)

    # Check output shape
    # Split RoPE returns [B, H, S, D//2]
    # dim=1024, heads=32 => head_dim=32 => D//2 = 16
    self.assertEqual(cos.shape, (1, 32, 10, 16))
    self.assertEqual(sin.shape, (1, 32, 10, 16))

  def test_video_coords_use_channel_first_layout(self):
    """Video coordinate axes remain [batch, axis, sequence, start_or_end]."""
    rope = LTX2RotaryPosEmbed(
        dim=self.dim,
        patch_size=self.patch_size,
        patch_size_t=self.patch_size_t,
        base_num_frames=8,
        base_height=32,
        base_width=32,
        modality="video",
    )

    coords = rope.prepare_video_coords(batch_size=2, num_frames=2, height=3, width=4, fps=24.0)

    self.assertEqual(coords.shape, (2, 3, 24, 2))

  def test_kv_cache_rejects_timestep_modulated_prompt_embeddings(self):
    """Caching must not bypass the per-timestep LTX2.3 prompt modulation."""
    model = Mock(cross_attn_mod=True)

    with self.assertRaisesRegex(ValueError, "KV caching is incompatible with cross_attn_mod=True"):
      LTX2VideoTransformer3DModel.compute_kv_cache(
          model,
          encoder_hidden_states=None,
          audio_encoder_hidden_states=None,
          num_frames=1,
          height=1,
          width=1,
          fps=24.0,
          audio_num_frames=1,
      )

  def test_kv_cache_matches_uncached_output_with_and_without_layer_scan(self):
    """Layer-scanned KV inputs must be equivalent to normal cross-attention projections."""
    batch_size = 1
    seq_len = jax.device_count()
    num_frames, height, width = seq_len, 2, 2
    audio_num_frames = seq_len
    video_dim, audio_dim, caption_dim = 64, 64, 32
    hidden_states = jnp.ones((batch_size, num_frames * height * width, 8), dtype=jnp.float32)
    audio_hidden_states = jnp.ones((batch_size, audio_num_frames, 4), dtype=jnp.float32)
    encoder_hidden_states = jnp.ones((batch_size, seq_len, caption_dim), dtype=jnp.float32)
    audio_encoder_hidden_states = jnp.ones((batch_size, seq_len, caption_dim), dtype=jnp.float32)
    attention_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

    for scan_layers in (False, True):
      with self.subTest(scan_layers=scan_layers), self.mesh, nn_partitioning.axis_rules(self.config.logical_axis_rules):
        model = LTX2VideoTransformer3DModel(
            rngs=nnx.Rngs(jax.random.key(0)),
            in_channels=8,
            out_channels=8,
            num_attention_heads=4,
            attention_head_dim=16,
            cross_attention_dim=video_dim,
            caption_channels=caption_dim,
            audio_in_channels=4,
            audio_out_channels=4,
            audio_num_attention_heads=4,
            audio_attention_head_dim=16,
            audio_cross_attention_dim=audio_dim,
            num_layers=2,
            mesh=self.mesh,
            scan_layers=scan_layers,
            attention_kernel="dot_product",
            a2v_attention_kernel="dot_product",
            v2a_attention_kernel="dot_product",
        )

        common_args = {
            "hidden_states": hidden_states,
            "audio_hidden_states": audio_hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "audio_encoder_hidden_states": audio_encoder_hidden_states,
            "timestep": jnp.array([1.0]),
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "audio_num_frames": audio_num_frames,
            "encoder_attention_mask": attention_mask,
            "audio_encoder_attention_mask": attention_mask,
            "return_dict": True,
        }
        uncached_output = model(**common_args)
        kv_cache, rope_cache, cached_video_embeds, cached_audio_embeds = model.compute_kv_cache(
            encoder_hidden_states,
            audio_encoder_hidden_states,
            num_frames,
            height,
            width,
            24.0,
            audio_num_frames,
        )
        cached_output = model(
            **{
                **common_args,
                "encoder_hidden_states": cached_video_embeds,
                "audio_encoder_hidden_states": cached_audio_embeds,
                "cached_kv": kv_cache,
                "rope_cache": rope_cache,
            }
        )

        self.assertTrue(bool(jnp.allclose(uncached_output["sample"], cached_output["sample"], atol=5e-2, rtol=5e-2)))
        self.assertTrue(
            bool(jnp.allclose(uncached_output["audio_sample"], cached_output["audio_sample"], atol=5e-2, rtol=5e-2))
        )

  def test_ltx2_ada_layer_norm_single(self):
    """Tests LTX2AdaLayerNormSingle initialization and execution."""
    key = jax.random.key(0)
    rngs = nnx.Rngs(key)
    embedding_dim = self.dim

    with self.mesh, nn_partitioning.axis_rules(self.config.logical_axis_rules):
      layer = LTX2AdaLayerNormSingle(
          rngs=rngs, embedding_dim=embedding_dim, num_mod_params=6, use_additional_conditions=False  # Default
      )

      timestep = jnp.array([1.0])
      batch_size = self.batch_size

      # Forward
      output, embedded_timestep = layer(timestep)

      # Expected output shape: (B, num_mod_params * embedding_dim)
      # embedded_timestep shape: (B, embedding_dim)
      self.assertEqual(output.shape, (batch_size, 6 * embedding_dim))
      self.assertEqual(embedded_timestep.shape, (batch_size, embedding_dim))

  def test_ltx2_transformer_block(self):
    """Tests LTX2VideoTransformerBlock with video and audio inputs."""
    key = jax.random.key(0)
    rngs = nnx.Rngs(key)

    dim = self.dim
    audio_dim = self.audio_dim
    cross_attention_dim = self.cross_dim
    audio_cross_attention_dim = self.audio_cross_dim

    with self.mesh, nn_partitioning.axis_rules(self.config.logical_axis_rules):
      block = LTX2VideoTransformerBlock(
          rngs=rngs,
          dim=dim,
          num_attention_heads=self.num_heads,
          attention_head_dim=self.head_dim,
          cross_attention_dim=cross_attention_dim,
          audio_dim=audio_dim,
          audio_num_attention_heads=self.audio_num_heads,
          audio_attention_head_dim=self.audio_head_dim,
          audio_cross_attention_dim=audio_cross_attention_dim,
          mesh=self.mesh,
      )

      batch_size = self.batch_size
      seq_len = self.seq_len
      audio_seq_len = 128  # Matching parity test

      hidden_states = jnp.zeros((batch_size, seq_len, dim))
      audio_hidden_states = jnp.zeros((batch_size, audio_seq_len, audio_dim))
      encoder_hidden_states = jnp.zeros((batch_size, 128, cross_attention_dim))
      audio_encoder_hidden_states = jnp.zeros((batch_size, 128, audio_cross_attention_dim))

      # Mock modulation parameters
      # sizes based on `transformer_ltx2.py` logic
      temb_dim = 6 * dim  # 6 params * dim
      temb = jnp.zeros((batch_size, temb_dim))
      temb_audio = jnp.zeros((batch_size, 6 * audio_dim))

      temb_ca_scale_shift = jnp.zeros((batch_size, 4 * dim))
      temb_ca_audio_scale_shift = jnp.zeros((batch_size, 4 * audio_dim))
      temb_ca_gate = jnp.zeros((batch_size, 1 * dim))
      temb_ca_audio_gate = jnp.zeros((batch_size, 1 * audio_dim))

      static_ctx = LTX2StaticContext(
          encoder_hidden_states=encoder_hidden_states,
          audio_encoder_hidden_states=audio_encoder_hidden_states,
          temb=temb,
          temb_audio=temb_audio,
          temb_ca_scale_shift=temb_ca_scale_shift,
          temb_ca_audio_scale_shift=temb_ca_audio_scale_shift,
          temb_ca_gate=temb_ca_gate,
          temb_ca_audio_gate=temb_ca_audio_gate,
      )

      ctx = LTX2BlockContext(
          hidden_states=hidden_states,
          audio_hidden_states=audio_hidden_states,
          static=static_ctx,
      )

      output_hidden, output_audio = block(ctx)

      self.assertEqual(output_hidden.shape, hidden_states.shape)
      self.assertEqual(output_audio.shape, audio_hidden_states.shape)

  def test_ltx2_transformer_model(self):
    """Tests LTX2VideoTransformer3DModel full forward pass."""
    key = jax.random.key(0)
    rngs = nnx.Rngs(key)

    in_channels = self.in_channels
    out_channels = self.out_channels
    audio_in_channels = self.audio_in_channels

    with self.mesh, nn_partitioning.axis_rules(self.config.logical_axis_rules):
      model = LTX2VideoTransformer3DModel(
          rngs=rngs,
          in_channels=in_channels,
          out_channels=out_channels,
          patch_size=self.patch_size,
          patch_size_t=self.patch_size_t,
          num_attention_heads=self.num_heads,
          attention_head_dim=self.head_dim,
          cross_attention_dim=self.cross_dim,
          caption_channels=32,
          audio_in_channels=audio_in_channels,
          audio_out_channels=audio_in_channels,
          audio_num_attention_heads=self.audio_num_heads,
          audio_attention_head_dim=self.audio_head_dim,
          audio_cross_attention_dim=self.audio_cross_dim,
          num_layers=1,
          mesh=self.mesh,
          attention_kernel="dot_product",
      )

      batch_size = self.batch_size
      seq_len = self.seq_len
      audio_seq_len = 128

      hidden_states = jnp.zeros((batch_size, seq_len, in_channels))
      audio_hidden_states = jnp.zeros((batch_size, audio_seq_len, audio_in_channels))

      timestep = jnp.array([1.0])
      encoder_hidden_states = jnp.zeros((batch_size, 128, 32))  # (B, L, D) match caption_channels
      audio_encoder_hidden_states = jnp.zeros((batch_size, 128, 32))

      encoder_attention_mask = jnp.ones((batch_size, 128), dtype=jnp.bool_)
      audio_encoder_attention_mask = jnp.ones((batch_size, 128), dtype=jnp.bool_)

      output = model(
          hidden_states=hidden_states,
          audio_hidden_states=audio_hidden_states,
          encoder_hidden_states=encoder_hidden_states,
          audio_encoder_hidden_states=audio_encoder_hidden_states,
          timestep=timestep,
          num_frames=self.num_frames,
          height=self.height,
          width=self.width,
          audio_num_frames=audio_seq_len,
          encoder_attention_mask=encoder_attention_mask,
          audio_encoder_attention_mask=audio_encoder_attention_mask,
          return_dict=True,
      )

      self.assertEqual(output["sample"].shape, (batch_size, seq_len, out_channels))
      self.assertEqual(output["audio_sample"].shape, (batch_size, audio_seq_len, audio_in_channels))

  # The tiny transformer: 4 heads of 16 over a 2x4x4 latent grid, 8 audio tokens and 8 caption tokens.
  tiny_heads, tiny_head_dim = 4, 16
  tiny_num_frames, tiny_height, tiny_width = 2, 4, 4
  tiny_seq_len = tiny_num_frames * tiny_height * tiny_width
  tiny_audio_seq_len, tiny_caption_len, tiny_caption_channels = 8, 8, 32

  def _build_tiny_model(self, **kwargs):
    width = self.tiny_heads * self.tiny_head_dim
    return LTX2VideoTransformer3DModel(
        rngs=nnx.Rngs(jax.random.key(0)),
        in_channels=self.in_channels,
        out_channels=self.out_channels,
        patch_size=1,
        patch_size_t=1,
        num_attention_heads=self.tiny_heads,
        attention_head_dim=self.tiny_head_dim,
        cross_attention_dim=width,
        caption_channels=self.tiny_caption_channels,
        audio_in_channels=self.audio_in_channels,
        audio_out_channels=self.audio_in_channels,
        audio_num_attention_heads=self.tiny_heads,
        audio_attention_head_dim=self.tiny_head_dim,
        audio_cross_attention_dim=width,
        num_layers=1,
        mesh=self.mesh,
        attention_kernel="dot_product",
        **kwargs,
    )

  def _tiny_model_outputs(self, model, audio: bool, video_keyframes_mask=None):
    hidden_states = jax.random.normal(jax.random.key(1), (self.batch_size, self.tiny_seq_len, self.in_channels))
    caption_shape = (self.batch_size, self.tiny_caption_len, self.tiny_caption_channels)
    caption_mask = jnp.ones((self.batch_size, self.tiny_caption_len), dtype=jnp.bool_)
    if audio:
      audio_kwargs = {
          "audio_hidden_states": jax.random.normal(
              jax.random.key(2), (self.batch_size, self.tiny_audio_seq_len, self.audio_in_channels)
          ),
          "audio_encoder_hidden_states": jax.random.normal(jax.random.key(3), caption_shape),
          "audio_encoder_attention_mask": caption_mask,
          "audio_num_frames": self.tiny_audio_seq_len,
      }
    else:
      audio_kwargs = {"audio_hidden_states": None, "audio_encoder_hidden_states": None}
    return model(
        hidden_states=hidden_states,
        encoder_hidden_states=jax.random.normal(jax.random.key(4), caption_shape),
        timestep=jnp.array([300.0]),
        sigma=jnp.array([300.0]),
        num_frames=self.tiny_num_frames,
        height=self.tiny_height,
        width=self.tiny_width,
        encoder_attention_mask=caption_mask,
        return_dict=False,
        video_keyframes_mask=video_keyframes_mask,
        **audio_kwargs,
    )

  def _tiny_model_video_output(self, model, video_keyframes_mask):
    return self._tiny_model_outputs(model, audio=True, video_keyframes_mask=video_keyframes_mask)[0]

  def test_feed_forward_bias_flags(self):
    """`ff_bias` and `audio_ff_bias` independently control the video and audio feed-forward biases."""
    with self.mesh, nn_partitioning.axis_rules(self.config.logical_axis_rules):
      model = self._build_tiny_model(ff_bias=False, audio_ff_bias=True)
    block = model.transformer_blocks
    self.assertIsNone(block.ff.net_0.bias)
    self.assertIsNone(block.ff.net_2.bias)
    self.assertIsNotNone(block.audio_ff.net_0.bias)
    self.assertIsNotNone(block.audio_ff.net_2.bias)

  def test_first_latent_frame_keyframes_mask(self):
    mask = first_latent_frame_keyframes_mask(
        batch_size=2, num_tokens=4 * 3 * 5, latent_height=3, latent_width=5, patch_size=1, patch_size_t=1
    )
    self.assertEqual(mask.shape, (2, 60, 1))
    self.assertEqual(float(mask[:, :15].min()), 1.0)
    self.assertEqual(float(mask[:, 15:].max()), 0.0)
    with self.assertRaises(ValueError):
      first_latent_frame_keyframes_mask(1, 60, 3, 5, patch_size=1, patch_size_t=2)

  def test_keyframe_embedding_applies_only_to_marked_tokens(self):
    with self.mesh, nn_partitioning.axis_rules(self.config.logical_axis_rules):
      model = self._build_tiny_model(use_keyframes_abs_pos_embedding=True)
      model.keyframes_abs_pos_embedding.value = jnp.full_like(model.keyframes_abs_pos_embedding.value, 0.5)
      unmarked = self._tiny_model_video_output(model, None)
      all_zero_mask = self._tiny_model_video_output(model, jnp.zeros((self.batch_size, self.tiny_seq_len, 1)))
      first_frame_mask = first_latent_frame_keyframes_mask(
          self.batch_size, self.tiny_seq_len, self.tiny_height, self.tiny_width, 1, 1
      )
      first_frame_marked = self._tiny_model_video_output(model, first_frame_mask)
      with self.assertRaises(ValueError):
        self._tiny_model_video_output(model, jnp.zeros((self.batch_size, self.tiny_seq_len)))
    self.assertTrue(bool(jnp.array_equal(unmarked, all_zero_mask)))
    self.assertFalse(bool(jnp.allclose(unmarked, first_frame_marked)))

  def test_video_only_model_has_no_audio_stream(self):
    with self.mesh, nn_partitioning.axis_rules(self.config.logical_axis_rules):
      model = self._build_tiny_model(video_only=True)
      video_output, audio_output = self._tiny_model_outputs(model, audio=False)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    param_paths = [".".join(str(k) for k in path) for path in flax.traverse_util.flatten_dict(params.to_pure_dict())]
    self.assertFalse([p for p in param_paths if "audio" in p or "av_cross_attn" in p or "a2v" in p])
    self.assertEqual(video_output.shape, (self.batch_size, self.tiny_seq_len, self.out_channels))
    self.assertIsNone(audio_output)
    with self.assertRaises(ValueError):
      self._tiny_model_outputs(model, audio=True)

  def test_video_only_matches_audio_video_model_with_closed_audio_to_video_gate(self):
    """Video-only output equals the audio-video model's video output once audio cannot reach the video stream."""
    with self.mesh, nn_partitioning.axis_rules(self.config.logical_axis_rules):
      audio_video_model = self._build_tiny_model(cross_attn_mod=True)
      video_only_model = self._build_tiny_model(cross_attn_mod=True, video_only=True)
      # Close the audio-to-video gate: its per-layer table row and timestep projection both become zero.
      table = audio_video_model.transformer_blocks.video_a2v_cross_attn_scale_shift_table
      table.value = table.value.at[..., 4, :].set(0.0)
      gate_projection = audio_video_model.av_cross_attn_video_a2v_gate.linear
      gate_projection.kernel.value = jnp.zeros_like(gate_projection.kernel.value)
      gate_projection.bias.value = jnp.zeros_like(gate_projection.bias.value)
      video_only_state = nnx.state(video_only_model, nnx.Param)
      audio_video_flat = flax.traverse_util.flatten_dict(nnx.state(audio_video_model, nnx.Param).to_pure_dict())
      video_only_flat = flax.traverse_util.flatten_dict(video_only_state.to_pure_dict())
      video_only_state.replace_by_pure_dict(
          flax.traverse_util.unflatten_dict({path: audio_video_flat[path] for path in video_only_flat})
      )
      nnx.update(video_only_model, video_only_state)
      expected_video, _ = self._tiny_model_outputs(audio_video_model, audio=True)
      video_only_video, _ = self._tiny_model_outputs(video_only_model, audio=False)
    self.assertTrue(bool(jnp.allclose(expected_video, video_only_video, atol=1e-5, rtol=1e-5)))

  def test_audio_stream_weight_classification(self):
    audio_keys = [
        "audio_proj_in.weight",
        "av_cross_attn_video_a2v_gate.linear.weight",
        "transformer_blocks.3.audio_attn1.to_q.weight",
        "transformer_blocks.3.audio_to_video_attn.to_k.weight",
        "transformer_blocks.3.video_to_audio_attn.to_out.0.bias",
        "transformer_blocks.3.video_a2v_cross_attn_scale_shift_table",
    ]
    video_keys = [
        "proj_in.weight",
        "keyframes_abs_pos_embedding",
        "transformer_blocks.3.attn1.to_q.weight",
        "transformer_blocks.3.ff.net.0.proj.weight",
        "transformer_blocks.3.scale_shift_table",
    ]
    self.assertTrue(all(is_audio_stream_weight(k) for k in audio_keys))
    self.assertFalse(any(is_audio_stream_weight(k) for k in video_keys))

  def test_get_qt_provider(self):
    config = Mock(spec=HyperParameters)

    # Test disabled
    config.use_qwix_quantization = False
    self.assertIsNone(LTX2Pipeline.get_qt_provider(config))

    # Test int8
    config.use_qwix_quantization = True
    config.quantization = "int8"
    config.qwix_module_path = ".*"
    provider = LTX2Pipeline.get_qt_provider(config)
    self.assertIsNotNone(provider)

    # Test fp8
    config.quantization = "fp8"
    # Mocking calibration method attributes which might be accessed
    config.weight_quantization_calibration_method = "max"
    config.act_quantization_calibration_method = "max"
    config.bwd_quantization_calibration_method = "max"
    provider = LTX2Pipeline.get_qt_provider(config)
    self.assertIsNotNone(provider)

    # Test fp8_full
    config.quantization = "fp8_full"
    provider = LTX2Pipeline.get_qt_provider(config)
    self.assertIsNotNone(provider)

  def get_dummy_inputs(self, config):
    batch_size = config.global_batch_size_to_train_on
    num_tokens = 256
    in_channels = 128
    caption_channels = 4096

    hidden_states = jnp.ones((batch_size, num_tokens, in_channels), dtype=jnp.float32)
    jnp.ones((batch_size, 3, num_tokens), dtype=jnp.float32)
    encoder_hidden_states = jnp.ones((batch_size, 128, caption_channels), dtype=jnp.float32)
    timestep = jnp.ones((batch_size, 256), dtype=jnp.float32)
    jnp.ones((batch_size, 256), dtype=jnp.int32)
    encoder_attention_mask = jnp.ones((batch_size, 128), dtype=jnp.bool_)

    return (
        hidden_states,
        hidden_states,  # audio_hidden_states
        encoder_hidden_states,
        encoder_hidden_states,  # audio_encoder_hidden_states
        timestep,
        None,  # audio_timestep
        encoder_attention_mask,  # encoder_attention_mask
        encoder_attention_mask,  # audio_encoder_attention_mask
        8,  # latent num_frames
        32,  # latent height
        32,  # latent width
        24.0,  # fps
        256,  # audio_num_frames
    )

  @patch("maxdiffusion.pipelines.ltx2.ltx2_pipeline.get_dummy_ltx2_inputs")
  @patch("maxdiffusion.pipelines.ltx2.ltx2_pipeline.qwix.quantize_model")
  def test_quantize_transformer(self, mock_quantize_model, mock_get_dummy_inputs):
    config = Mock(spec=HyperParameters)
    config.use_qwix_quantization = True
    config.quantization = "int8"
    config.qwix_module_path = ".*"
    config.global_batch_size_to_train_on = 1

    model = Mock()
    pipeline = Mock()
    mesh = MagicMock()
    mesh.__enter__.return_value = None
    mesh.__exit__.return_value = None

    mock_quantized_model = Mock()
    mock_quantize_model.return_value = mock_quantized_model

    dummy_inputs = self.get_dummy_inputs(config)
    mock_get_dummy_inputs.return_value = dummy_inputs

    result = LTX2Pipeline.quantize_transformer(config, model, pipeline, mesh)

    self.assertEqual(result, mock_quantized_model)
    mock_quantize_model.assert_called_once()
    mock_get_dummy_inputs.assert_called_once_with(config, pipeline, 1)

    # Check arguments passed to quantize_model
    args, _ = mock_quantize_model.call_args
    self.assertEqual(args[0], model)
    # args[1] is rules
    # args[2:] are dummy inputs
    self.assertTrue(len(args) > 2)


if __name__ == "__main__":
  absltest.main()
