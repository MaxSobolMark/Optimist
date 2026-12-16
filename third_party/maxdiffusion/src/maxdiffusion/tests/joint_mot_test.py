"""
Tests for the Mixture-of-Transformers experts of the joint video + action DiT, on a tiny `JointLtxDiT`.

The CPU-sized fixtures cover fixed-role value and flow outputs, candidate-action
isolation, gradient routing, expert-specific cross-attention, AdaLN, action
conditioning on the main backbone, configuration validation, checkpoint
compatibility, partial-depth experts, video attention sources, depth truncation, the experts' zero-initialized
linear proprio encoder, the float32 `ProprioMlpEncoder`, and a flow expert's proprio-prefix tokens (spec validation,
token layout and lag order, padded lags, key mask, clean-timestep modulation, velocity slice) and the modules and
tokens it builds with no history, a clean action prefix, proprio-prefix tokens or both.

The main backbone's own contracts shared by every family are covered here too: zero-initialized action tokens,
`main_backbone_depth` validation and prefix caching, candidate-action attention on the dense path, and the depth check
of `recompute_ffn_last_blocks`.

Models are built once per configuration and copied per test (`_build_mot_model`).
"""

from __future__ import annotations

import dataclasses
import functools
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from flax import nnx
from flax import traverse_util

from ..models.attention_flax import NNXAttentionOp
from ..models.joint.blocks import ExpertAttention
from ..models.joint.attention import AttentionKV, apply_candidate_action_attention
from ..models.joint.engine import JointOutput
from ..models.joint.experts import (
    MoTCleanActionTokenInputSpec,
    MoTExpertSpec,
    MoTFlowExpert,
    MoTNoisedActionTokenInputSpec,
    MoTProprioPrefixSpec,
    MoTReadoutSpec,
    MoTSharedActionTokenInputSpec,
    MoTSourceSpec,
    MoTSpec,
    MoTTimestepConditioningSpec,
    MoTValueExpert,
    MoTVelocityHeadSpec,
    ProprioMlpEncoder,
)
from ..models.ltx2.transformer_ltx2_joint import JointLtxDiT
from .attention_test import _single_device_mesh

_test_mesh_context = _single_device_mesh


def _tiny_model_kwargs(**overrides):
  kwargs = {
      "action_dim": 4,
      "action_horizon": 3,
      "proprio_dim": None,
      # The VAE's 8x temporal downsampling at 16 fps puts consecutive latents half a second apart, so an action step
      # at 4 Hz moves half a latent frame.
      "frame_rate": 16.0,
      "action_steps_per_second": 4.0,
      "num_attention_heads": 2,
      "attention_head_dim": 12,
      "in_channels": 4,
      "out_channels": 4,
      "cross_attention_dim": 24,
      "num_layers": 2,
      "text_context_length": 8,
      "connector_num_layers": 1,
      "connector_num_attention_heads": 2,
      "connector_attention_head_dim": 12,
      "connector_num_learnable_registers": 4,
      "connector_rope_base_seq_len": 16,
      "attention": "dot_product",
      "use_memory_efficient_attention": False,
  }
  kwargs.update(overrides)
  return kwargs


def _make_inputs(batch_size=1, T_obs=1, T_pred=2, H=2, W=2, K=2, rng_seed=0, **kwargs):
  """Build a consistent set of forward-call inputs sized for a tiny model."""
  cfg = _tiny_model_kwargs(**kwargs)
  rng = jax.random.PRNGKey(rng_seed)
  rngs = [jax.random.fold_in(rng, i) for i in range(6)]
  obs = jax.random.normal(rngs[0], (batch_size, cfg["in_channels"], T_obs, H, W))
  video = jax.random.normal(rngs[1], (batch_size, cfg["in_channels"], T_pred, H, W))
  actions = jax.random.normal(rngs[2], (batch_size, K, cfg["action_horizon"], cfg["action_dim"]))
  timesteps = jnp.array([250.0] * batch_size)
  text = jax.random.normal(rngs[3], (batch_size, 5, cfg["cross_attention_dim"]))
  text_mask = jnp.ones((batch_size, 5), dtype=jnp.int32)
  return obs, actions, video, timesteps, text, text_mask


def _build_model(**overrides) -> JointLtxDiT:
  return JointLtxDiT(rngs=nnx.Rngs(jax.random.PRNGKey(42)), **_tiny_model_kwargs(**overrides))


def _randomize_timestep_modulation(model: JointLtxDiT, seed: int) -> None:
  """Make the blocks' AdaLN modulation depend on the timestep.

  `time_embed`'s output projection is zero-initialised, so without this every timestep modulates the blocks the same
  way and any assertion that a timestep changes their activations fails.
  """
  kernel_key, bias_key = jax.random.split(jax.random.PRNGKey(seed))
  linear = model.time_embed.linear
  linear.kernel.value = 0.02 * jax.random.normal(kernel_key, linear.kernel.value.shape)
  linear.bias.value = 0.02 * jax.random.normal(bias_key, linear.bias.value.shape)


def _randomize_action_embedder_output(model: JointLtxDiT, seed: int) -> None:
  """Make candidate-action embeddings depend on their input for routing tests.

  The action embedder's `fc2` is zero-initialised, so without this every candidate
  embeds to the same zero token and any routing assertion holds vacuously.
  """
  action_embedder = (
      model.action_token_embed if model.action_token_embed is not None else model.main_backbone_action_token_embed
  )
  assert action_embedder is not None
  kernel_key, bias_key = jax.random.split(jax.random.PRNGKey(seed))
  action_embedder.fc2.kernel.value = jax.random.normal(kernel_key, action_embedder.fc2.kernel.value.shape)
  action_embedder.fc2.bias.value = jax.random.normal(bias_key, action_embedder.fc2.bias.value.shape)


def _value_expert_spec(**overrides) -> MoTExpertSpec:
  kwargs = {"name": "value", "hidden_dim": 16, "ffn_dim": 32}
  kwargs.update(overrides)
  return MoTExpertSpec(**kwargs)


def _flow_expert_spec(**overrides) -> MoTExpertSpec:
  """Build a flow-expert spec for the tiny test model."""
  kwargs = {
      "name": "flow",
      "hidden_dim": 16,
      "ffn_dim": 32,
      "token_inputs": (MoTNoisedActionTokenInputSpec(),),
      "readouts": (),
      "velocity_heads": (MoTVelocityHeadSpec(),),
      "modulation": "adaln",
      "timestep_conditioning": MoTTimestepConditioningSpec(freq_dim=16),
  }
  kwargs.update(overrides)
  return MoTExpertSpec(**kwargs)


def _adaln_unit_spec(**overrides) -> MoTExpertSpec:
  """A valid AdaLN expert spec for layer tests."""
  kwargs = {
      "modulation": "adaln",
      "timestep_conditioning": MoTTimestepConditioningSpec(),
      "velocity_heads": (MoTVelocityHeadSpec(),),
      "token_inputs": (MoTNoisedActionTokenInputSpec(),),
      "readouts": (),
  }
  kwargs.update(overrides)
  return _value_expert_spec(**kwargs)


@functools.cache
def _split_mot_model(experts: tuple[MoTExpertSpec, ...], overrides: tuple[tuple[str, object], ...]):
  """Build one tiny MoT model per configuration and return its `nnx.split`; `_build_mot_model` merges copies."""
  with _test_mesh_context():
    model = JointLtxDiT(
        rngs=nnx.Rngs(jax.random.PRNGKey(42)),
        mot_config=MoTSpec(experts=experts),
        **_tiny_model_kwargs(**dict(overrides)),
    )
  return nnx.split(model)


def _build_mot_model(experts: tuple[MoTExpertSpec, ...] | None = None, **overrides) -> JointLtxDiT:
  """Return a fresh tiny MoT model with the same seed as `_build_model`.

  Construction is cached per configuration. `nnx.merge` reuses the state's variables, so each call merges a copy of
  the cached state: tests that overwrite parameters cannot leak into later tests.
  """
  experts = experts if experts is not None else (_value_expert_spec(),)
  graphdef, state = _split_mot_model(experts, tuple(sorted(overrides.items())))
  return nnx.merge(graphdef, jax.tree.map(lambda leaf: leaf, state))


def _build_mot_model_with_candidate_action_tokens(
    experts: tuple[MoTExpertSpec, ...] | None = None, **overrides
) -> JointLtxDiT:
  """Build the tiny MoT model with main-backbone candidate-action tokens, readout-free."""
  return _build_mot_model(experts=experts, candidate_action_token_layout="actions", **overrides)


def _call_model(
    model: JointLtxDiT,
    observation_latents: jax.Array,
    actions: jax.Array | None,
    video_latents: jax.Array | None,
    timesteps: jax.Array,
    cross_attention_context: jax.Array,
    cross_attention_mask: jax.Array | None,
    **extra_kwargs,
) -> JointOutput:
  return model(
      observation_latents=observation_latents,
      actions=actions,
      video_latents=video_latents,
      timesteps=timesteps,
      cross_attn_context=cross_attention_context,
      cross_attn_mask=cross_attention_mask,
      **extra_kwargs,
  )


def _num_video_tokens(video: jax.Array) -> int:
  """LTX patchifies one latent pixel per token."""
  _, _, video_frames, video_height, video_width = video.shape
  return video_frames * video_height * video_width


def _expert_unit_kwargs() -> dict[str, object]:
  """Constructor kwargs for building a `MoTExpert` directly (unit tests)."""
  model_kwargs = _tiny_model_kwargs()
  return {
      "num_layers": model_kwargs["num_layers"],
      "num_heads": model_kwargs["num_attention_heads"],
      "head_dim": model_kwargs["attention_head_dim"],
      "action_dim": model_kwargs["action_dim"],
      "action_horizon": model_kwargs["action_horizon"],
      "text_dim": model_kwargs["cross_attention_dim"],
      "proprio_dim": None,
      "qk_norm": "rms_norm_across_heads",
      "eps": 1e-6,
      "dropout": 0.0,
      "flash_min_seq_length": 4096,
      "flash_block_sizes": None,
      "mesh": None,
      "dtype": jnp.float32,
      "weights_dtype": jnp.float32,
      "precision": None,
      "attention_kernel": "dot_product",
      "mask_padding_tokens": True,
      "use_memory_efficient_attention": False,
  }


def _randomize_expert_readout_tokens(model: JointLtxDiT, seed: int = 11) -> None:
  """Randomize expert readouts so routing tests do not rely on zero initialization."""
  for expert in model.mot_experts:
    if expert.readout_tokens is None:
      continue
    expert.readout_tokens.value = jax.random.normal(
        jax.random.PRNGKey(seed), expert.readout_tokens.value.shape, dtype=expert.readout_tokens.value.dtype
    )


def _randomize_shared_action_bridge(model: JointLtxDiT, seed: int = 5) -> None:
  """Randomize the first expert's bridge so its output depends on main-backbone action tokens."""
  bridge = model.mot_experts[0].action_bridge
  assert bridge is not None
  bridge.kernel.value = 0.1 * jax.random.normal(
      jax.random.PRNGKey(seed), bridge.kernel.value.shape, dtype=bridge.kernel.value.dtype
  )


def _randomize_main_backbone_action_embedder_output(model: JointLtxDiT, seed: int = 7) -> None:
  """Randomize the main-backbone action embedder so its output depends on actions."""
  action_embedder = model.main_backbone_action_token_embed
  assert action_embedder is not None
  kernel = action_embedder.fc2.kernel.value
  action_embedder.fc2.kernel.value = 0.1 * jax.random.normal(jax.random.PRNGKey(seed), kernel.shape, dtype=kernel.dtype)


def _flow_inputs(seed: int = 7) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Return `(observation_latents, text_context, text_mask, video_timesteps, noised_actions, diffusion_timesteps)`.

  These are the inputs of a flow-expert-only forward; video timesteps are zero.
  """
  model_kwargs = _tiny_model_kwargs()
  observation_latents, _, _, _, text_context, text_mask = _make_inputs(K=1)
  batch_size = observation_latents.shape[0]
  noised_actions = jax.random.normal(
      jax.random.PRNGKey(seed),
      (
          batch_size,
          1,
          model_kwargs["action_horizon"],
          model_kwargs["action_dim"],
      ),
  )
  video_timesteps = jnp.zeros((batch_size,), dtype=observation_latents.dtype)
  diffusion_timesteps = jnp.full((batch_size,), 250.0)
  return (
      observation_latents,
      text_context,
      text_mask,
      video_timesteps,
      noised_actions,
      diffusion_timesteps,
  )


class MoTStepZeroParityTests(unittest.TestCase):

  def test_video_outputs_match_single_backbone_model_at_init(self):
    """Adding experts leaves same-seed main-backbone video outputs unchanged at initialization.

    This holds when dropping the main-backbone readout stream, with a partial-depth expert, with main-backbone
    candidate-action tokens (no eligibility residual), and with proprio input. Separate XLA graphs may differ
    slightly in floating-point reduction order, so this checks numerical rather than bitwise parity.
    """

    def assert_video_parity(single_backbone_output, mot_output):
      np.testing.assert_allclose(
          np.asarray(single_backbone_output.video_velocity),
          np.asarray(mot_output.video_velocity),
          atol=5e-3,
          rtol=5e-3,
      )

    with _test_mesh_context():
      obs, actions, video, t, text, tmask = _make_inputs()
      single_backbone_output = _call_model(_build_model(), obs, actions, video, t, text, tmask)
      mot_models = {
          "default": _build_mot_model(),
          "partial_depth": _build_mot_model(experts=(_value_expert_spec(num_layers=1),)),
          "candidate_action_tokens": _build_mot_model_with_candidate_action_tokens(),
      }
      for name, mot_model in mot_models.items():
        with self.subTest(name):
          assert_video_parity(single_backbone_output, _call_model(mot_model, obs, actions, video, t, text, tmask))

      with self.subTest("proprio"):
        proprio = jax.random.normal(jax.random.PRNGKey(3), (obs.shape[0], 5))
        assert_video_parity(
            _call_model(_build_model(proprio_dim=5), obs, actions, video, t, text, tmask, proprio=proprio),
            _call_model(_build_mot_model(proprio_dim=5), obs, actions, video, t, text, tmask, proprio=proprio),
        )


class MoTPartialDepthTests(unittest.TestCase):
  """Partial-depth expert construction and forward invariants."""

  def test_partial_depth_sizes_expert_layers_and_adaln_table(self):
    value_expert = MoTValueExpert(
        rngs=nnx.Rngs(jax.random.PRNGKey(0)),
        spec=_value_expert_spec(num_layers=1),
        **_expert_unit_kwargs(),
    )
    flow_expert = MoTFlowExpert(
        rngs=nnx.Rngs(jax.random.PRNGKey(1)),
        spec=_flow_expert_spec(num_layers=1),
        **_expert_unit_kwargs(),
    )
    self.assertEqual(len(value_expert.layers), 1)
    self.assertEqual(len(flow_expert.layers), 1)
    self.assertEqual(flow_expert.modulation_table.value.shape, (1, 1, 6, 16))
    batch_size = 2
    timestep_projection = jax.random.normal(jax.random.PRNGKey(1), (batch_size, 6, 16))
    modulation = flow_expert.modulation_for_layer(0, timestep_projection)
    self.assertIsNotNone(modulation)
    for field in modulation:
      self.assertEqual(field.shape, (batch_size, 16))

  def test_partial_depth_expert_state_is_frozen_after_its_last_layer(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_value_expert_spec(num_layers=1),))
      _randomize_expert_readout_tokens(model)
      obs, actions, video, timesteps, text, text_mask = _make_inputs()
      before_perturbation = _call_model(model, obs, actions, video, timesteps, text, text_mask)
      model.blocks[1].scale_shift_table.value += 1.0
      after_perturbation = _call_model(model, obs, actions, video, timesteps, text, text_mask)
    self.assertEqual(before_perturbation.readout_features.shape, (obs.shape[0], actions.shape[1], 16))
    self.assertTrue(bool(jnp.all(jnp.isfinite(before_perturbation.readout_features))))
    np.testing.assert_array_equal(
        np.asarray(before_perturbation.readout_features), np.asarray(after_perturbation.readout_features)
    )
    video_velocity_difference = np.max(
        np.abs(np.asarray(before_perturbation.video_velocity) - np.asarray(after_perturbation.video_velocity))
    )
    self.assertGreater(float(video_velocity_difference), 0.0)

  def test_flow_diagnostics_follow_the_expert_depth(self):
    """`block_expert_nonfinite` follows the flow expert's post-MLP diagnostic in every block the expert runs in;
    a partial-depth expert's diagnostics stop after its last layer."""
    for expert_num_layers in (None, 1):
      with self.subTest(expert_num_layers=expert_num_layers), _test_mesh_context():
        model = _build_mot_model(experts=(_flow_expert_spec(num_layers=expert_num_layers),))
        observation_latents, text_context, text_mask, video_timesteps, noised_actions, diffusion_timesteps = _flow_inputs()
        output = _call_model(
            model,
            observation_latents,
            None,
            None,
            video_timesteps,
            text_context,
            text_mask,
            flow_expert_inputs={"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}},
            return_block_diagnostics=True,
        )
        self.assertEqual(output.action_velocity.shape, noised_actions.shape)
        self.assertTrue(bool(jnp.all(jnp.isfinite(output.action_velocity))))
        diagnostics = output.block_diagnostics
        self.assertIsNotNone(diagnostics)
        block_expert_nonfinite = np.asarray(diagnostics["block_expert_nonfinite"])
        # Index 0 is the pre-block slot, which is zero in MoT mode.
        self.assertEqual(block_expert_nonfinite.shape, (model.num_layers + 1,))
        expert_depth = model.num_layers if expert_num_layers is None else expert_num_layers
        for block_index in range(model.num_layers):
          key = f"intra_b{block_index:02d}_flow_post_mlp_nonfinite"
          if block_index < expert_depth:
            np.testing.assert_array_equal(block_expert_nonfinite[block_index + 1], np.asarray(diagnostics[key]))
          else:
            self.assertNotIn(key, diagnostics)
            np.testing.assert_array_equal(block_expert_nonfinite[block_index + 1], 0)


class MoTTruncateToExpertDepthTests(unittest.TestCase):
  """`truncate_to_expert_depth` stops the main backbone at the deepest running expert."""

  def test_feature_only_backbone_omits_video_head_and_runs_expert(self):
    with _test_mesh_context():
      model = _build_mot_model(
          experts=(_flow_expert_spec(num_layers=1),),
          num_layers=1,
          construct_video_output_head=False,
      )
      obs, _, video, timesteps, text, text_mask = _make_inputs(K=1)
      noised = jax.random.normal(jax.random.PRNGKey(6), (obs.shape[0], 1, model.action_horizon, model.action_dim))
      output = _call_model(
          model,
          obs,
          None,
          video,
          timesteps,
          text,
          text_mask,
          flow_expert_inputs={"flow": {"noised_input": noised, "diffusion_timestep": timesteps}},
          truncate_to_expert_depth=True,
      )
    self.assertIsNone(model.norm_out)
    self.assertIsNone(model.proj_out)
    self.assertIsNone(model.scale_shift_table)
    self.assertIsNone(output.video_velocity)
    self.assertEqual(output.action_velocity.shape, (obs.shape[0], 1, model.action_horizon, model.action_dim))

  def test_feature_only_backbone_rejects_video_output(self):
    with _test_mesh_context():
      model = _build_mot_model(construct_video_output_head=False)
      obs, actions, video, timesteps, text, text_mask = _make_inputs()
      with self.assertRaisesRegex(ValueError, "feature-only backbone"):
        _call_model(model, obs, actions, video, timesteps, text, text_mask)

  def test_full_depth_expert_truncation_keeps_outputs_bit_identical(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_value_expert_spec(),))
      _randomize_expert_readout_tokens(model)
      obs, actions, video, t, text, tmask = _make_inputs()
      untruncated = _call_model(model, obs, actions, video, t, text, tmask)
      truncated = _call_model(model, obs, actions, video, t, text, tmask, truncate_to_expert_depth=True)
    np.testing.assert_array_equal(np.asarray(untruncated.readout_features), np.asarray(truncated.readout_features))
    self.assertIsNone(truncated.video_velocity)

  def test_partial_depth_value_truncation_matches_untruncated_readout(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_value_expert_spec(num_layers=1),))
      _randomize_expert_readout_tokens(model)
      obs, actions, video, t, text, tmask = _make_inputs()
      untruncated = _call_model(model, obs, actions, video, t, text, tmask)
      truncated = _call_model(model, obs, actions, video, t, text, tmask, truncate_to_expert_depth=True)
    np.testing.assert_array_equal(np.asarray(untruncated.readout_features), np.asarray(truncated.readout_features))
    self.assertIsNone(truncated.video_velocity)

  def test_truncation_never_touches_deeper_blocks(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_value_expert_spec(num_layers=1),))
      _randomize_expert_readout_tokens(model)
      obs, actions, video, t, text, tmask = _make_inputs()
      truncated_before = _call_model(model, obs, actions, video, t, text, tmask, truncate_to_expert_depth=True)
      model.blocks[1].scale_shift_table.value = jnp.full_like(model.blocks[1].scale_shift_table.value, jnp.nan)
      truncated_after = _call_model(
          model, obs, actions, video, t, text, tmask, truncate_to_expert_depth=True, return_block_diagnostics=True
      )
      untruncated_after = _call_model(model, obs, actions, video, t, text, tmask, return_block_diagnostics=True)
    self.assertTrue(bool(jnp.all(jnp.isfinite(truncated_after.readout_features))))
    np.testing.assert_array_equal(
        np.asarray(truncated_before.readout_features), np.asarray(truncated_after.readout_features)
    )
    self.assertFalse(bool(jnp.all(jnp.isfinite(untruncated_after.video_velocity))))
    # Directly witness that block 1 never executed under truncation: only the pre-block slot
    # and the one block that ran are present, and both are clean, whereas the untruncated call
    # (which does run the poisoned block 1) shows non-finite counts in its last slot.
    truncated_block_obs_nonfinite = np.asarray(truncated_after.block_diagnostics["block_obs_nonfinite"])
    self.assertEqual(truncated_block_obs_nonfinite.shape, (2,))
    np.testing.assert_array_equal(truncated_block_obs_nonfinite, 0)
    self.assertIn("intra_b00_value_post_mlp_nonfinite", truncated_after.block_diagnostics)
    # Block 1 never ran, so no per-block key of any kind exists for it; checking only the expert's key would pass
    # without truncation too, since a partial-depth expert's own keys stop early anyway.
    self.assertFalse(any(key.startswith("intra_b01_") for key in truncated_after.block_diagnostics))
    untruncated_block_obs_nonfinite = np.asarray(untruncated_after.block_diagnostics["block_obs_nonfinite"])
    self.assertGreater(untruncated_block_obs_nonfinite[-1], 0)

  def test_truncation_gradient_to_deeper_blocks_is_zero(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_value_expert_spec(num_layers=1),))
      _randomize_expert_readout_tokens(model)
      obs, actions, _, t, text, tmask = _make_inputs()
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def value_loss(params_):
        merged_model = nnx.merge(graphdef, params_, rest)
        output = _call_model(merged_model, obs, actions, None, jnp.zeros_like(t), text, tmask, truncate_to_expert_depth=True)
        return jnp.sum(output.readout_features**2)

      grads = jax.grad(value_loss)(params)
    self.assertEqual(MoTStopGradientTests._abs_grad_sum(grads, "['blocks'][1]"), 0.0)
    self.assertGreater(MoTStopGradientTests._abs_grad_sum(grads, "['blocks'][0]"), 0.0)

  def test_truncation_cotrain_uses_deepest_expert(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_value_expert_spec(num_layers=1), _flow_expert_spec()))
      _randomize_expert_readout_tokens(model)
      obs, actions, video, t, text, tmask = _make_inputs(K=1)
      noised_actions = jax.random.normal(jax.random.PRNGKey(29), (obs.shape[0], 1, model.action_horizon, model.action_dim))
      diffusion_timesteps = jnp.full((obs.shape[0],), 250.0)
      flow_expert_inputs = {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}}
      untruncated = _call_model(model, obs, actions, video, t, text, tmask, flow_expert_inputs=flow_expert_inputs)
      truncated = _call_model(
          model,
          obs,
          actions,
          video,
          t,
          text,
          tmask,
          flow_expert_inputs=flow_expert_inputs,
          truncate_to_expert_depth=True,
          return_block_diagnostics=True,
      )
      video_free = _call_model(
          model, obs, actions, None, jnp.zeros_like(t), text, tmask, flow_expert_inputs=flow_expert_inputs
      )
    # The flow expert is full-depth (num_layers=None -> L), so K = L = num_layers: truncation
    # is a no-op for the block loop even though the value expert is partial-depth.
    self.assertEqual(np.asarray(truncated.block_diagnostics["block_obs_nonfinite"]).shape, (model.num_layers + 1,))
    self.assertIsNotNone(untruncated.readout_features)
    self.assertIsNotNone(untruncated.action_velocity)
    np.testing.assert_array_equal(np.asarray(untruncated.readout_features), np.asarray(truncated.readout_features))
    np.testing.assert_array_equal(np.asarray(untruncated.action_velocity), np.asarray(truncated.action_velocity))
    # Co-training without video latents still produces both the value readout and the flow velocity.
    self.assertIsNotNone(video_free.readout_features)
    self.assertIsNotNone(video_free.action_velocity)

  def test_truncation_with_actions_layout_carries_clean_action_tokens(self):
    with _test_mesh_context():
      model = _build_mot_model_with_candidate_action_tokens(
          experts=(_value_expert_spec(num_layers=1, attention_sources=(MoTSourceSpec(stream="action"),)),)
      )
      _randomize_main_backbone_action_embedder_output(model)
      _randomize_expert_readout_tokens(model)
      obs, actions, video, t, text, tmask = _make_inputs()
      untruncated = _call_model(model, obs, actions, video, t, text, tmask)
      truncated = _call_model(model, obs, actions, video, t, text, tmask, truncate_to_expert_depth=True)
      eligibility_mask = jnp.ones((obs.shape[0], _num_video_tokens(video)), dtype=jnp.int32)
      untruncated_eligible = _call_model(
          model, obs, actions, video, t, text, tmask, video_action_eligibility_mask=eligibility_mask
      )
      truncated_eligible = _call_model(
          model,
          obs,
          actions,
          video,
          t,
          text,
          tmask,
          video_action_eligibility_mask=eligibility_mask,
          truncate_to_expert_depth=True,
      )
    np.testing.assert_array_equal(np.asarray(untruncated.readout_features), np.asarray(truncated.readout_features))
    # The eligibility residual only feeds video tokens, so it cannot change the truncated readout.
    self.assertIsNone(truncated_eligible.video_velocity)
    self.assertTrue(bool(jnp.all(jnp.isfinite(truncated_eligible.readout_features))))
    np.testing.assert_array_equal(
        np.asarray(untruncated_eligible.readout_features), np.asarray(truncated_eligible.readout_features)
    )

  def test_depth_limits_reject_the_readout_layout(self):
    """`truncate_to_expert_depth` and `main_backbone_depth` both need a layout without a final-block readout."""
    with _test_mesh_context():
      obs, actions, video, t, text, tmask = _make_inputs()
      models = {
          "single_backbone": _build_model(),
          "mot": _build_mot_model(candidate_action_token_layout="actions_and_readout"),
      }
      for name, model in models.items():
        for depth_kwargs in ({"truncate_to_expert_depth": True}, {"main_backbone_depth": 1}):
          with self.subTest(name, **depth_kwargs):
            with self.assertRaisesRegex(ValueError, "requires candidate_action_token_layout 'none' or 'actions'"):
              _call_model(model, obs, actions, video, t, text, tmask, **depth_kwargs)

  def test_depth_limits_require_a_running_expert(self):
    """A depth limit needs a running expert, whether the backbone has no experts or its value expert is idle."""
    with _test_mesh_context():
      obs, _, video, t, text, tmask = _make_inputs()
      models = {"single_backbone": _build_model(candidate_action_token_layout="none"), "mot": _build_mot_model()}
      for name, model in models.items():
        for depth_kwargs in ({"truncate_to_expert_depth": True}, {"main_backbone_depth": 1}):
          with self.subTest(name, **depth_kwargs):
            with self.assertRaisesRegex(ValueError, "requires a running expert"):
              _call_model(model, obs, None, video, t, text, tmask, **depth_kwargs)


class NarrowAttentionShapeTests(unittest.TestCase):
  """Projection shapes the expert forwards do not reach: expert self- and cross-attention read their own hidden
  width, so only this test covers a cross-attention context narrower than the query."""

  def test_narrow_cross_attention_kernel_shapes(self):
    """Cross-attention k/v consume the (narrow) context width, not query_dim."""
    attn = ExpertAttention(
        rngs=nnx.Rngs(jax.random.PRNGKey(0)),
        query_dim=16,
        cross_attention_dim=8,
        heads=2,
        dim_head=12,
        attention_kernel="dot_product",
    )
    inner_dim = 2 * 12
    self.assertEqual(attn.query.kernel.shape, (16, inner_dim))
    self.assertEqual(attn.key.kernel.shape, (8, inner_dim))
    self.assertEqual(attn.value.kernel.shape, (8, inner_dim))
    self.assertEqual(attn.proj_attn.kernel.shape, (inner_dim, 16))

    # Masked text must not leak into the expert residual, even when its width differs from the text width.
    tokens = jax.random.normal(jax.random.key(1), (2, 3, 16))
    context = jax.random.normal(jax.random.key(2), (2, 4, 8))
    mask = jnp.array([[True, True, False, False], [False, True, True, True]])
    with _test_mesh_context():
      output = attn.cross_attention(tokens, context, mask, deterministic=True, rngs=None)
      changed = jnp.where(mask[..., None], context, -100 * context)
      masked = attn.cross_attention(tokens, changed, mask, deterministic=True, rngs=None)
      unmasked = attn.cross_attention(tokens, changed, None, deterministic=True, rngs=None)
    self.assertEqual(output.shape, tokens.shape)
    np.testing.assert_allclose(masked, output, rtol=1e-6, atol=1e-6)
    self.assertFalse(jnp.allclose(unmasked, output))


class MoTReadoutShapeTests(unittest.TestCase):

  def test_joint_mode_named_readouts(self):
    with _test_mesh_context():
      model = _build_mot_model()
      obs, actions, video, t, text, tmask = _make_inputs()
      output = _call_model(model, obs, actions, video, t, text, tmask)
    self.assertEqual(output.video_velocity.shape, video.shape)
    self.assertIsNone(output.action_features)
    batch_size, num_candidate_actions = actions.shape[:2]
    self.assertIsNotNone(output.readout_features)
    self.assertEqual(output.readout_features.shape, (batch_size, num_candidate_actions, 16))
    self.assertIsNone(output.action_velocity)
    self.assertTrue(bool(jnp.all(jnp.isfinite(output.readout_features))))

  def test_value_only_mode_named_readouts(self):
    with _test_mesh_context():
      model = _build_mot_model()
      obs, actions, _, t, text, tmask = _make_inputs()
      output = _call_model(model, obs, actions, None, jnp.zeros_like(t), text, tmask)
    self.assertIsNone(output.video_velocity)
    batch_size, num_candidate_actions = actions.shape[:2]
    self.assertEqual(output.readout_features.shape, (batch_size, num_candidate_actions, 16))

  def test_no_actions_or_flow_expert_inputs_skips_value_expert(self):
    """A forward without value or flow inputs skips the value expert."""
    with _test_mesh_context():
      model = _build_mot_model()
      obs, _, video, t, text, tmask = _make_inputs()
      output = _call_model(model, obs, None, video, t, text, tmask)
    self.assertIsNone(output.action_features)
    self.assertIsNone(output.readout_features)
    self.assertTrue(bool(jnp.all(jnp.isfinite(output.video_velocity))))

  def test_block_diagnostics_carry_expert_canaries(self):
    """Diagnostics retain each expert stage's non-finite count under XLA DCE."""
    with _test_mesh_context():
      model = _build_mot_model()
      obs, actions, video, t, text, tmask = _make_inputs()
      output = _call_model(model, obs, actions, video, t, text, tmask, return_block_diagnostics=True)
    diagnostics = output.block_diagnostics
    num_layers = _tiny_model_kwargs()["num_layers"]
    self.assertEqual(diagnostics["block_expert_nonfinite"].shape, (num_layers + 1,))
    for layer_idx in range(num_layers):
      for stage in ("post_self_attn", "post_cross_attn", "post_mlp"):
        key = f"intra_b{layer_idx:02d}_value_{stage}_nonfinite"
        self.assertIn(key, diagnostics)
        self.assertEqual(int(diagnostics[key]), 0)
    np.testing.assert_array_equal(np.asarray(diagnostics["block_expert_nonfinite"]), 0)


class MoTTokenReadoutConfigTests(unittest.TestCase):

  def test_multiple_readouts_rejected(self):
    with self.assertRaisesRegex(ValueError, "at most one readout"):
      _value_expert_spec(readouts=(MoTReadoutSpec(name="q_value"), MoTReadoutSpec(name="uncertainty")))

  def test_several_value_experts_are_accepted(self):
    spec = MoTSpec(experts=(_value_expert_spec(), _value_expert_spec(name="aux", hidden_dim=8, ffn_dim=16)))
    self.assertEqual([expert.name for expert in spec.experts], ["value", "aux"])

  def test_a_polyak_target_must_copy_an_expert_that_trains(self):
    online = _value_expert_spec()
    target = dataclasses.replace(online, name="value_target", polyak_target_of="value")
    MoTSpec(experts=(online, target))
    with self.assertRaisesRegex(ValueError, "must name an expert of this spec"):
      MoTSpec(experts=(online, dataclasses.replace(target, polyak_target_of="missing")))
    with self.assertRaisesRegex(ValueError, "must have the architecture"):
      MoTSpec(experts=(online, dataclasses.replace(target, hidden_dim=8, ffn_dim=16)))
    with self.assertRaisesRegex(ValueError, "not itself a Polyak target"):
      MoTSpec(
          experts=(online, target, dataclasses.replace(online, name="second_target", polyak_target_of="value_target"))
      )


class MoTCandidateActionIsolationTests(unittest.TestCase):

  def test_perturbing_one_candidate_action_leaves_others_unchanged(self):
    with _test_mesh_context():
      model = _build_mot_model()
      # Randomizing zero-initialized parameters prevents a vacuous invariance result.
      _randomize_expert_readout_tokens(model)
      embedder = model.mot_experts[0].action_token_embed
      embedder.fc2.kernel.value = 0.02 * jax.random.normal(
          jax.random.PRNGKey(12), embedder.fc2.kernel.value.shape, dtype=embedder.fc2.kernel.value.dtype
      )
      obs, actions, _, t, text, tmask = _make_inputs(K=2)
      output = _call_model(model, obs, actions, None, jnp.zeros_like(t), text, tmask)
      actions_perturbed = actions.at[:, 1].set(jax.random.normal(jax.random.PRNGKey(5), actions[:, 1].shape))
      output_perturbed = _call_model(model, obs, actions_perturbed, None, jnp.zeros_like(t), text, tmask)
    readout = np.asarray(output.readout_features)
    readout_perturbed = np.asarray(output_perturbed.readout_features)
    np.testing.assert_array_equal(readout[:, 0], readout_perturbed[:, 0])
    self.assertGreater(float(np.max(np.abs(readout[:, 1] - readout_perturbed[:, 1]))), 0.0)


class MoTValueExpertActionHorizonTests(unittest.TestCase):
  """A clean expert's `action_horizon` embeds only a leading prefix of each candidate chunk."""

  def _readout(self, model: JointLtxDiT, actions: jax.Array) -> np.ndarray:
    obs, _, _, t, text, tmask = _make_inputs(K=actions.shape[1])
    return np.asarray(_call_model(model, obs, actions, None, jnp.zeros_like(t), text, tmask).readout_features)

  def _model(self, **spec_overrides) -> JointLtxDiT:
    model = _build_mot_model(experts=(_value_expert_spec(**spec_overrides),))
    # Randomizing zero-initialized parameters prevents a vacuous invariance result.
    _randomize_expert_readout_tokens(model)
    embedder = model.mot_experts[0].action_token_embed
    embedder.fc2.kernel.value = 0.02 * jax.random.normal(
        jax.random.PRNGKey(12), embedder.fc2.kernel.value.shape, dtype=embedder.fc2.kernel.value.dtype
    )
    return model

  def test_shorter_horizon_reads_only_the_leading_action_steps(self):
    expert_action_horizon = 2
    with _test_mesh_context():
      model = self._model(action_horizon=expert_action_horizon)
      _, actions, _, _, _, _ = _make_inputs(K=2)
      self.assertGreater(actions.shape[2], expert_action_horizon)
      readout = self._readout(model, actions)
      trailing_perturbed = self._readout(model, actions.at[:, :, expert_action_horizon].add(1.0))
      leading_perturbed = self._readout(model, actions.at[:, :, 0].add(1.0))
    self.assertEqual(model.mot_experts[0].tokens_per_candidate_action(), expert_action_horizon + 1)
    np.testing.assert_array_equal(readout, trailing_perturbed)
    self.assertGreater(float(np.max(np.abs(readout - leading_perturbed))), 0.0)

  def test_rejects_a_horizon_longer_than_the_backbone(self):
    backbone_action_horizon = _expert_unit_kwargs()["action_horizon"]
    with self.assertRaisesRegex(ValueError, "exceeds the backbone action horizon"):
      MoTValueExpert(
          rngs=nnx.Rngs(jax.random.PRNGKey(0)),
          spec=_value_expert_spec(action_horizon=backbone_action_horizon + 1),
          **_expert_unit_kwargs(),
      )

  def test_spec_rejects_invalid_horizons(self):
    with self.assertRaisesRegex(ValueError, "only shorten a clean expert's private action tokens"):
      _flow_expert_spec(action_horizon=2)
    with self.assertRaisesRegex(ValueError, "only shorten a clean expert's private action tokens"):
      _value_expert_spec(action_horizon=2, token_inputs=(MoTSharedActionTokenInputSpec(),))
    with self.assertRaisesRegex(ValueError, "only shorten a clean expert's private action tokens"):
      _value_expert_spec(action_horizon=2, token_inputs=(), attention_sources=(MoTSourceSpec(stream="action"),))
    with self.assertRaisesRegex(ValueError, "action_horizon must be positive"):
      _value_expert_spec(action_horizon=0)


class MoTVideoSourceTests(unittest.TestCase):
  """A `MoTSourceSpec(stream="video")` routes the main backbone's video-token K/V into the
  expert's candidate-shared K/V group, so the readout can attend the future/noise video
  frames. The main backbone's obs->obs path is pure, so an expert without a video source
  stays invariant to the video latents.
  """

  def _readout_features(self, video, sources):
    """Readout for a value expert with `sources`, called with `video_latents=video`."""
    expert = _value_expert_spec(attention_sources=sources)
    with _test_mesh_context():
      model = _build_mot_model(experts=(expert,))
      _randomize_expert_readout_tokens(model)
      obs, actions, _, t, text, tmask = _make_inputs()
      output = _call_model(model, obs, actions, video, t, text, tmask)
    return np.asarray(output.readout_features)

  def test_video_source_routes_video_kv(self):
    """Perturbing `video_latents` moves the readout of an obs+video-source expert: video K/V
    is delivered into the candidate-shared group."""
    _, _, video, _, _, _ = _make_inputs()
    sources = (MoTSourceSpec(), MoTSourceSpec(stream="video"))
    baseline = self._readout_features(video, sources)
    perturbed = self._readout_features(video + 1.0, sources)
    self.assertGreater(float(np.max(np.abs(baseline))), 0.0)
    self.assertGreater(float(np.max(np.abs(baseline - perturbed))), 0.0)

  def test_video_source_free_expert_invariant_to_video(self):
    """Without a video source the readout is bit-invariant to `video_latents` (obs->obs is
    pure)."""
    _, _, video, _, _, _ = _make_inputs()
    sources = (MoTSourceSpec(),)
    baseline = self._readout_features(video, sources)
    perturbed = self._readout_features(video + 1.0, sources)
    np.testing.assert_array_equal(baseline, perturbed)

  def test_video_source_requires_video_latents(self):
    """A video-source expert on a `video_latents=None` forward raises at its first layer: the
    main-backbone video K/V does not exist."""
    expert = _value_expert_spec(attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video")))
    with _test_mesh_context():
      model = _build_mot_model(experts=(expert,))
      _randomize_expert_readout_tokens(model)
      obs, actions, _, t, text, tmask = _make_inputs()
      with self.assertRaisesRegex(ValueError, "requires video_latents"):
        _call_model(model, obs, actions, None, jnp.zeros_like(t), text, tmask)

  def test_video_source_order_is_spec_independent(self):
    """The candidate-shared K/V group concatenates in a fixed (obs, video) order regardless
    of how the spec lists its sources, so readouts are bit-identical either way."""
    _, _, video, _, _, _ = _make_inputs()
    obs_then_video = self._readout_features(video, (MoTSourceSpec(), MoTSourceSpec(stream="video")))
    video_then_obs = self._readout_features(video, (MoTSourceSpec(stream="video"), MoTSourceSpec()))
    np.testing.assert_array_equal(obs_then_video, video_then_obs)


class MoTStopGradientTests(unittest.TestCase):
  """`gradient="stop_gradient"` on observation K/V must be a complete cut.

  Expert-owned text and proprio projections leave attention-source K/V as the
  only main-backbone-dependent inputs for the default value expert.
  """

  def _value_loss_grads(self, gradient_mode):
    with _test_mesh_context():
      expert = _value_expert_spec(attention_sources=(MoTSourceSpec(stream="obs", gradient=gradient_mode),))
      model = _build_mot_model(experts=(expert,))
      _randomize_expert_readout_tokens(model)
      obs, actions, _, t, text, tmask = _make_inputs()
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def value_loss(params_):
        merged_model = nnx.merge(graphdef, params_, rest)
        output = _call_model(merged_model, obs, actions, None, jnp.zeros_like(t), text, tmask)
        return jnp.sum(output.readout_features**2)

      grads = jax.grad(value_loss)(params)
    return grads

  @staticmethod
  def _abs_grad_sum(grads, path_substring):
    leaves_with_paths = jax.tree_util.tree_flatten_with_path(grads)[0]
    matching = [leaf for path, leaf in leaves_with_paths if path_substring in jax.tree_util.keystr(path)]
    assert matching, f"no gradient leaves match {path_substring!r}"
    return sum(float(jnp.sum(jnp.abs(leaf))) for leaf in matching)

  def test_stop_gradient_cuts_all_base_gradients(self):
    grads = self._value_loss_grads("stop_gradient")
    self.assertEqual(self._main_backbone_grad_sum(grads), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "mot_experts"), 0.0)

  def test_live_gradients_reach_base_parameters(self):
    grads = self._value_loss_grads("live")
    self.assertGreater(self._abs_grad_sum(grads, "proj_in"), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "['blocks'][0]['attn1']"), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "mot_experts"), 0.0)

  def _candidate_action_backbone_value_grads(self, expert_spec, activate_gradient_path, num_candidate_actions=1):
    """Differentiate a value-only loss through main-backbone candidate-action tokens."""
    with _test_mesh_context():
      model = _build_mot_model_with_candidate_action_tokens(experts=(expert_spec,))
      _randomize_expert_readout_tokens(model)
      activate_gradient_path(model)
      obs, actions, _, t, text, tmask = _make_inputs(K=num_candidate_actions)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def value_loss(params_):
        merged_model = nnx.merge(graphdef, params_, rest)
        output = _call_model(merged_model, obs, actions, None, jnp.zeros_like(t), text, tmask)
        return jnp.sum(output.readout_features**2)

      grads = jax.grad(value_loss)(params)
    return grads

  @staticmethod
  def _main_backbone_grad_sum(grads):
    main_backbone_grad_sum = 0.0
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]:
      if "mot_experts" not in jax.tree_util.keystr(path):
        main_backbone_grad_sum += float(jnp.sum(jnp.abs(leaf)))
    return main_backbone_grad_sum

  def test_stop_gradient_cuts_all_base_gradients_shared(self):
    """Stop-gradient on shared action tokens blocks all main-backbone gradients."""
    expert = _value_expert_spec(
        token_inputs=(MoTSharedActionTokenInputSpec(gradient="stop_gradient"),),
        attention_sources=(MoTSourceSpec(stream="obs", gradient="stop_gradient"),),
    )
    grads = self._candidate_action_backbone_value_grads(expert, _randomize_shared_action_bridge)
    self.assertEqual(self._main_backbone_grad_sum(grads), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "mot_experts"), 0.0)

  def test_stop_gradient_cuts_all_main_backbone_gradients_for_action_source(self):
    """Stopping observation and action K/V blocks all main-backbone gradients."""
    expert = _value_expert_spec(
        token_inputs=(),
        attention_sources=(
            MoTSourceSpec(stream="obs", gradient="stop_gradient"),
            MoTSourceSpec(stream="action", gradient="stop_gradient"),
        ),
    )
    grads = self._candidate_action_backbone_value_grads(expert, _randomize_main_backbone_action_embedder_output)
    self.assertEqual(self._main_backbone_grad_sum(grads), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "mot_experts"), 0.0)

  def test_shared_action_gradient_is_independent_of_observation_source(self):
    """Live shared tokens reach their embedder even when observation K/V is stopped."""
    expert = _value_expert_spec(
        token_inputs=(MoTSharedActionTokenInputSpec(gradient="live"),),
        attention_sources=(MoTSourceSpec(stream="obs", gradient="stop_gradient"),),
    )
    grads = self._candidate_action_backbone_value_grads(expert, _randomize_shared_action_bridge)
    self.assertGreater(self._abs_grad_sum(grads, "main_backbone_action_token_embed"), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "mot_experts"), 0.0)

  def _video_source_value_grads(self, obs_gradient, video_gradient):
    """Value-only-loss gradients for an obs+video-source expert on a `video_latents`-present
    forward. `obs_gradient` and `video_gradient` gate the expert's two main-backbone-dependent
    inputs; with the obs source cut, the video source is the only path to the main backbone's
    shared K/V projection."""
    with _test_mesh_context():
      expert = _value_expert_spec(
          attention_sources=(
              MoTSourceSpec(stream="obs", gradient=obs_gradient),
              MoTSourceSpec(stream="video", gradient=video_gradient),
          )
      )
      model = _build_mot_model(experts=(expert,))
      _randomize_expert_readout_tokens(model)
      obs, actions, video, t, text, tmask = _make_inputs()
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def value_loss(params_):
        merged_model = nnx.merge(graphdef, params_, rest)
        output = _call_model(merged_model, obs, actions, video, t, text, tmask)
        return jnp.sum(output.readout_features**2)

      grads = jax.grad(value_loss)(params)
    return grads

  def test_stop_gradient_video_source_no_base_leak(self):
    """A stop_gradient'd video source (obs also cut) yields no main-backbone gradient: the
    only main-backbone-dependent expert inputs are both stop_gradient'd."""
    grads = self._video_source_value_grads("stop_gradient", "stop_gradient")
    self.assertEqual(self._main_backbone_grad_sum(grads), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "mot_experts"), 0.0)

  def test_live_video_source_reaches_base(self):
    """A live video source lets the value loss shape the main-backbone video K/V projection.
    With the obs source cut, the main-backbone attention gradient can only arrive through
    `k_video`/`v_video`."""
    grads = self._video_source_value_grads("stop_gradient", "live")
    self.assertGreater(self._main_backbone_grad_sum(grads), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "['blocks'][0]['attn1']"), 0.0)
    self.assertGreater(self._abs_grad_sum(grads, "mot_experts"), 0.0)


class MoTExpertSpecificCrossAttnTests(unittest.TestCase):
  """Test the expert-owned text path without main-backbone attention sources."""

  def _isolated_expert_readouts(self, *, enable_cross_attention: bool, text_context: jax.Array) -> np.ndarray:
    expert = _value_expert_spec(
        attention_sources=(),
        expert_specific_cross_attention=enable_cross_attention,
    )
    with _test_mesh_context():
      model = _build_mot_model(experts=(expert,))
      expert_module = model.mot_experts[0]
      if enable_cross_attention:
        self.assertIsNotNone(expert_module.text_context_projection)
        self.assertIsNotNone(expert_module.layers[0].cross_attn)
      else:
        self.assertIsNone(expert_module.text_context_projection)
        self.assertIsNone(expert_module.layers[0].cross_attn)
      _randomize_expert_readout_tokens(model)
      obs, actions, _, t, _, tmask = _make_inputs()
      output = _call_model(model, obs, actions, None, jnp.zeros_like(t), text_context, tmask)
    return np.asarray(output.readout_features)

  def test_off_isolated_expert_ignores_text_context(self):
    _, _, _, _, text, _ = _make_inputs()
    text_alternative = jax.random.normal(jax.random.PRNGKey(123), text.shape)
    readout = self._isolated_expert_readouts(enable_cross_attention=False, text_context=text)
    readout_alternative = self._isolated_expert_readouts(
        enable_cross_attention=False,
        text_context=text_alternative,
    )
    self.assertGreater(float(np.max(np.abs(readout))), 0.0)
    np.testing.assert_array_equal(readout, readout_alternative)

  def test_on_isolated_expert_sees_text_context(self):
    _, _, _, _, text, _ = _make_inputs()
    text_alternative = jax.random.normal(jax.random.PRNGKey(123), text.shape)
    readout = self._isolated_expert_readouts(enable_cross_attention=True, text_context=text)
    readout_alternative = self._isolated_expert_readouts(
        enable_cross_attention=True,
        text_context=text_alternative,
    )
    self.assertGreater(float(np.max(np.abs(readout - readout_alternative))), 0.0)


_PROPRIO_DIM = 6
_PROPRIO_HIDDEN_DIM = 32
_PROPRIO_ROLES = ("flow", "value")


def _proprio_expert(role: str, **overrides):
  """Build a flow or value expert of the tiny model whose linear proprio encoder reads `_PROPRIO_DIM` inputs."""
  expert_class, spec = (
      (MoTFlowExpert, _flow_expert_spec()) if role == "flow" else (MoTValueExpert, _value_expert_spec())
  )
  kwargs = {**_expert_unit_kwargs(), "proprio_dim": _PROPRIO_DIM, **overrides}
  return expert_class(rngs=nnx.Rngs(jax.random.PRNGKey(0)), spec=spec, **kwargs)


def _proprio_text(dtype: jnp.dtype = jnp.float32) -> tuple[jax.Array, jax.Array]:
  text_dim = _tiny_model_kwargs()["cross_attention_dim"]
  raw_text = jnp.asarray(np.random.default_rng(1).normal(size=(2, 5, text_dim)), dtype)
  return raw_text, jnp.ones((2, 5), dtype=jnp.int32)


def _build_proprio_context(
    expert: MoTFlowExpert | MoTValueExpert,
    role: str,
    raw_text: jax.Array,
    mask: jax.Array,
    proprio: jax.Array,
) -> jax.Array:
  """Run the expert's public cross-attention context builder and return the projected context."""
  if role == "flow":
    context, _, _ = expert.build_flow_context_and_timestep(
        raw_text, mask, proprio, jnp.full((raw_text.shape[0],), 250.0)
    )
  else:
    context, _ = expert.build_cross_attention_context(raw_text, mask, proprio)
  return context


def _param_shapes(module: nnx.Module) -> dict[tuple, tuple[int, ...]]:
  flat_params = traverse_util.flatten_dict(nnx.state(module, nnx.Param).to_pure_dict())
  return {path: tuple(leaf.shape) for path, leaf in flat_params.items()}


def _set_proprio_encoder_weights(encoder: ProprioMlpEncoder, seed: int = 0) -> None:
  """Give every encoder parameter a deterministic nonzero value."""
  rng = np.random.default_rng(seed)
  in_features, hidden_dim = encoder.fc1.kernel.value.shape
  out_features = encoder.fc2.kernel.value.shape[1]
  encoder.fc1.kernel.value = jnp.asarray(
      rng.normal(size=(in_features, hidden_dim)) / np.sqrt(in_features), jnp.float32
  )
  encoder.fc1.bias.value = jnp.asarray(0.1 * rng.normal(size=(hidden_dim,)), jnp.float32)
  encoder.norm.layer_norm.scale.value = jnp.asarray(1.0 + 0.1 * rng.normal(size=(hidden_dim,)), jnp.float32)
  encoder.norm.layer_norm.bias.value = jnp.asarray(0.1 * rng.normal(size=(hidden_dim,)), jnp.float32)
  encoder.fc2.kernel.value = jnp.asarray(
      rng.normal(size=(hidden_dim, out_features)) / np.sqrt(hidden_dim), jnp.float32
  )
  encoder.fc2.bias.value = jnp.asarray(0.1 * rng.normal(size=(out_features,)), jnp.float32)


def _reference_proprio_token(encoder: ProprioMlpEncoder, proprio: np.ndarray, eps: float) -> np.ndarray:
  """The encoder's `fc1 -> LayerNorm -> tanh GELU -> fc2` evaluated in float64 numpy."""

  def array(variable) -> np.ndarray:
    return np.asarray(variable.value, np.float64)

  hidden = np.asarray(proprio, np.float64) @ array(encoder.fc1.kernel) + array(encoder.fc1.bias)
  centered = hidden - hidden.mean(axis=-1, keepdims=True)
  normalized = centered / np.sqrt(hidden.var(axis=-1, keepdims=True) + eps)
  normalized = normalized * array(encoder.norm.layer_norm.scale) + array(encoder.norm.layer_norm.bias)
  activated = 0.5 * normalized * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (normalized + 0.044715 * normalized**3)))
  return activated @ array(encoder.fc2.kernel) + array(encoder.fc2.bias)


def _nested_jaxprs(parameter):
  """Yield the jaxprs held by an equation parameter (a jaxpr, a closed jaxpr, or a sequence of them)."""
  if hasattr(parameter, "jaxpr"):
    yield parameter.jaxpr
  elif hasattr(parameter, "eqns"):
    yield parameter
  elif isinstance(parameter, (tuple, list)):
    for item in parameter:
      yield from _nested_jaxprs(item)


def _dot_general_precisions(jaxpr) -> list[object]:
  """The `precision` of every `dot_general` in `jaxpr`, including those inside nested jaxprs such as `pjit`."""
  precisions = []
  for equation in jaxpr.eqns:
    if equation.primitive.name == "dot_general":
      precisions.append(equation.params["precision"])
    for parameter in equation.params.values():
      for nested in _nested_jaxprs(parameter):
        precisions.extend(_dot_general_precisions(nested))
  return precisions


def _is_highest_precision(precision: object) -> bool:
  highest = jax.lax.Precision.HIGHEST
  if isinstance(precision, tuple):
    return all(entry == highest for entry in precision)
  return precision == highest


class MoTProprioMlpEncoderTests(unittest.TestCase):
  """The experts' zero-initialized linear proprio encoder, and the float32 `ProprioMlpEncoder` that embeds the
  proprio-prefix tokens."""

  def test_default_construction_keeps_the_linear_encoder(self):
    text_dim = _tiny_model_kwargs()["cross_attention_dim"]
    for role in _PROPRIO_ROLES:
      with self.subTest(role=role):
        expert = _proprio_expert(role)
        self.assertIsInstance(expert.proprio_encoder, nnx.Linear)
        encoder_shapes = {path: shape for path, shape in _param_shapes(expert).items() if path[0] == "proprio_encoder"}
        self.assertEqual(
            encoder_shapes,
            {("proprio_encoder", "kernel"): (_PROPRIO_DIM, text_dim), ("proprio_encoder", "bias"): (text_dim,)},
        )

  def test_fc1_and_fc2_follow_weights_dtype_and_layer_norm_stays_float32(self):
    text_dim = _tiny_model_kwargs()["cross_attention_dim"]
    encoder = ProprioMlpEncoder(
        nnx.Rngs(jax.random.PRNGKey(0)),
        in_features=_PROPRIO_DIM,
        hidden_dim=_PROPRIO_HIDDEN_DIM,
        out_features=text_dim,
        eps=1e-6,
        weights_dtype=jnp.bfloat16,
    )
    for variable in (encoder.fc1.kernel, encoder.fc1.bias, encoder.fc2.kernel, encoder.fc2.bias):
      self.assertEqual(variable.value.dtype, jnp.dtype(jnp.bfloat16))
    for variable in (encoder.norm.layer_norm.scale, encoder.norm.layer_norm.bias):
      self.assertEqual(variable.value.dtype, jnp.dtype(jnp.float32))
    self.assertEqual(encoder(jnp.ones((2, _PROPRIO_DIM), jnp.bfloat16)).dtype, jnp.dtype(jnp.float32))

  def test_fc2_takes_the_standard_initialization_and_a_zero_bias(self):
    text_dim = _tiny_model_kwargs()["cross_attention_dim"]
    encoder = ProprioMlpEncoder(
        nnx.Rngs(jax.random.PRNGKey(0)),
        in_features=_PROPRIO_DIM,
        hidden_dim=_PROPRIO_HIDDEN_DIM,
        out_features=text_dim,
        eps=1e-6,
        weights_dtype=jnp.float32,
    )
    self.assertGreater(float(jnp.max(jnp.abs(encoder.fc2.kernel.value))), 0.0)
    np.testing.assert_array_equal(np.asarray(encoder.fc2.bias.value), 0.0)
    token = encoder(jax.random.normal(jax.random.PRNGKey(3), (2, _PROPRIO_DIM)))
    self.assertGreater(float(jnp.max(jnp.abs(token))), 0.0)

  def test_encoder_resolves_inputs_that_differ_below_bf16_resolution(self):
    """The encoder's float32 output matches a float64 reference on inputs one bf16 rounding step apart.

    `nudged` differs from `base` by 2**-9 in one component, below half the bf16 spacing at 1.0, so rounding either to
    bf16 gives the same vector. Only an encoder that keeps float32 end to end can tell them apart.
    """
    text_dim = _tiny_model_kwargs()["cross_attention_dim"]
    eps = _expert_unit_kwargs()["eps"]
    rng = np.random.default_rng(3)
    base = np.array(jnp.asarray(rng.normal(size=(2, _PROPRIO_DIM)), jnp.bfloat16).astype(jnp.float32))
    base[:, 1] = 1.0
    nudged = base.copy()
    nudged[:, 1] = 1.0 + 2.0**-9
    rounded_base = jnp.asarray(base, jnp.bfloat16)
    rounded_nudged = jnp.asarray(nudged, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(rounded_nudged.astype(jnp.float32)), base)

    encoder = ProprioMlpEncoder(
        nnx.Rngs(jax.random.PRNGKey(0)),
        in_features=_PROPRIO_DIM,
        hidden_dim=_PROPRIO_HIDDEN_DIM,
        out_features=text_dim,
        eps=eps,
        weights_dtype=jnp.float32,
    )
    _set_proprio_encoder_weights(encoder)
    tokens = [encoder(proprio) for proprio in (jnp.asarray(base), jnp.asarray(nudged), rounded_base, rounded_nudged)]
    for token in tokens:
      self.assertEqual(token.dtype, jnp.dtype(jnp.float32))
    base_token, nudged_token, rounded_base_token, rounded_nudged_token = (np.asarray(token) for token in tokens)

    reference_base = _reference_proprio_token(encoder, base, eps)
    reference_nudged = _reference_proprio_token(encoder, nudged, eps)
    np.testing.assert_allclose(base_token, reference_base, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(nudged_token, reference_nudged, rtol=1e-4, atol=1e-5)
    self.assertGreater(float(np.max(np.abs(nudged_token - base_token))), 1e-5)
    np.testing.assert_allclose(nudged_token - base_token, reference_nudged - reference_base, atol=1e-5)
    np.testing.assert_array_equal(rounded_base_token, rounded_nudged_token)

  def test_linear_encoder_rounds_proprio_to_the_text_dtype_first(self):
    """The control for the test above: the linear encoder rounds to the text dtype first and cannot tell the two
    inputs apart."""
    rng = np.random.default_rng(3)
    base = np.array(jnp.asarray(rng.normal(size=(2, _PROPRIO_DIM)), jnp.bfloat16).astype(jnp.float32))
    base[:, 1] = 1.0
    nudged = base.copy()
    nudged[:, 1] = 1.0 + 2.0**-9
    resolvable = base.copy()
    resolvable[:, 1] = 2.0
    raw_text, mask = _proprio_text(jnp.bfloat16)

    for role in _PROPRIO_ROLES:
      with self.subTest(role=role), _test_mesh_context():
        expert = _proprio_expert(role)
        kernel = expert.proprio_encoder.kernel
        kernel.value = jnp.asarray(rng.normal(size=kernel.value.shape), jnp.float32)
        base_context, nudged_context, resolvable_context = (
            np.asarray(_build_proprio_context(expert, role, raw_text, mask, jnp.asarray(proprio)))
            for proprio in (base, nudged, resolvable)
        )
        np.testing.assert_array_equal(base_context, nudged_context)
        self.assertGreater(float(np.max(np.abs(resolvable_context - base_context))), 0.0)

  def test_encoder_matmuls_use_highest_precision(self):
    text_dim = _tiny_model_kwargs()["cross_attention_dim"]
    for weights_dtype in (jnp.float32, jnp.bfloat16):
      with self.subTest(weights_dtype=jnp.dtype(weights_dtype).name):
        encoder = ProprioMlpEncoder(
            nnx.Rngs(jax.random.PRNGKey(0)),
            in_features=_PROPRIO_DIM,
            hidden_dim=_PROPRIO_HIDDEN_DIM,
            out_features=text_dim,
            eps=1e-6,
            weights_dtype=weights_dtype,
        )
        jaxpr = jax.make_jaxpr(lambda proprio, encoder=encoder: encoder(proprio))(
            jnp.zeros((2, _PROPRIO_DIM), jnp.float32)
        )
        precisions = _dot_general_precisions(jaxpr.jaxpr)
        self.assertEqual(len(precisions), 2)
        for precision in precisions:
          self.assertTrue(_is_highest_precision(precision), precision)

  def test_precision_walker_flags_default_precision_matmuls(self):
    """Guards the test above against a walker that finds nothing or accepts any precision."""
    linear = nnx.Linear(_PROPRIO_DIM, _PROPRIO_HIDDEN_DIM, rngs=nnx.Rngs(jax.random.PRNGKey(0)))
    jaxpr = jax.make_jaxpr(lambda proprio: jax.nn.gelu(linear(proprio)))(jnp.zeros((2, _PROPRIO_DIM), jnp.float32))
    (precision,) = _dot_general_precisions(jaxpr.jaxpr)
    self.assertFalse(_is_highest_precision(precision))

  def test_expert_proprio_dim_reaches_both_experts_through_the_joint_constructor(self):
    text_dim = _tiny_model_kwargs()["cross_attention_dim"]
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(), _value_expert_spec()), expert_proprio_dim=_PROPRIO_DIM)
    self.assertEqual(len(model.mot_experts), 2)
    for expert in model.mot_experts:
      self.assertIsInstance(expert.proprio_encoder, nnx.Linear)
      self.assertEqual(expert.proprio_encoder.kernel.value.shape, (_PROPRIO_DIM, text_dim))

  def test_joint_forward_runs_both_experts_with_the_linear_encoder(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(), _value_expert_spec()), expert_proprio_dim=_PROPRIO_DIM)
      (
          observation_latents,
          text_context,
          text_mask,
          video_timesteps,
          noised_actions,
          diffusion_timesteps,
      ) = _flow_inputs()
      _, clean_actions, _, _, _, _ = _make_inputs(K=1)
      proprio = jax.random.normal(jax.random.PRNGKey(5), (observation_latents.shape[0], _PROPRIO_DIM))
      output = _call_model(
          model,
          observation_latents,
          clean_actions,
          None,
          video_timesteps,
          text_context,
          text_mask,
          flow_expert_inputs={
              "flow": {
                  "noised_input": noised_actions,
                  "diffusion_timestep": diffusion_timesteps,
                  "expert_proprio": proprio,
              }
          },
          value_expert_proprio=proprio,
      )
    self.assertEqual(output.action_velocity.shape, noised_actions.shape)
    self.assertEqual(output.readout_features.shape, (observation_latents.shape[0], clean_actions.shape[1], 16))
    self.assertTrue(bool(jnp.all(jnp.isfinite(output.action_velocity))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(output.readout_features))))


_PREFIX_BATCH_SIZE = 2
_PREFIX_NUM_CANDIDATES = 2
_PREFIX_CURRENT_DIM = 5
_PREFIX_LAG_DIM = 7
_PREFIX_LAG_SECONDS = (0.1, 0.2, 0.4)
_PREFIX_ENCODER_HIDDEN_DIM = 12
_PREFIX_CLEAN_STEPS = 2
_PREFIX_HIDDEN_DIM = 16
_PREFIX_ACTION_DIM = _tiny_model_kwargs()["action_dim"]
_PREFIX_ACTION_HORIZON = _tiny_model_kwargs()["action_horizon"]


def _proprio_prefix_spec(**overrides) -> MoTProprioPrefixSpec:
  kwargs = {
      "current_dim": _PREFIX_CURRENT_DIM,
      "lag_dim": _PREFIX_LAG_DIM,
      "lag_seconds": _PREFIX_LAG_SECONDS,
      "encoder_hidden_dim": _PREFIX_ENCODER_HIDDEN_DIM,
  }
  kwargs.update(overrides)
  return MoTProprioPrefixSpec(**kwargs)


def _proprio_prefix_expert(order: str = "by_lag", **spec_overrides) -> MoTFlowExpert:
  """A tiny flow expert whose spec carries the proprio prefix (and `spec_overrides`) and builds no vector encoder."""
  spec = _flow_expert_spec(proprio_prefix=_proprio_prefix_spec(order=order), **spec_overrides)
  return MoTFlowExpert(rngs=nnx.Rngs(jax.random.PRNGKey(0)), spec=spec, **_expert_unit_kwargs())


def _proprio_prefix_inputs(seed: int = 0) -> dict[str, jax.Array]:
  """The expert's three proprio-prefix inputs; the last lag of example 0 and the first lag of example 1 are padded."""
  current_key, lags_key = jax.random.split(jax.random.PRNGKey(seed))
  return {
      "proprio_prefix_current": jax.random.normal(current_key, (_PREFIX_BATCH_SIZE, _PREFIX_CURRENT_DIM)),
      "proprio_prefix_lags": jax.random.normal(
          lags_key, (_PREFIX_BATCH_SIZE, len(_PREFIX_LAG_SECONDS), _PREFIX_LAG_DIM)
      ),
      "proprio_prefix_lags_is_pad": jnp.asarray([[False, False, True], [True, False, False]]),
  }


class MoTProprioPrefixTokenTests(unittest.TestCase):
  """A flow expert's proprio-prefix tokens: token layout and lag order, padded lags, key mask, clean-timestep
  modulation and the velocity slice."""

  @staticmethod
  def _expert(**spec_overrides) -> MoTFlowExpert:
    expert = _proprio_prefix_expert(**spec_overrides)
    _set_proprio_encoder_weights(expert.proprio_prefix_current_embed, seed=1)
    _set_proprio_encoder_weights(expert.proprio_prefix_lag_embed, seed=2)
    return expert

  @staticmethod
  def _actions() -> jax.Array:
    shape = (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES, _PREFIX_ACTION_HORIZON, _PREFIX_ACTION_DIM)
    return jax.random.normal(jax.random.PRNGKey(5), shape)

  @staticmethod
  def _clean_prefix() -> jax.Array:
    return jax.random.normal(jax.random.PRNGKey(6), (_PREFIX_BATCH_SIZE, _PREFIX_CLEAN_STEPS, _PREFIX_ACTION_DIM))

  def _tokens_by_candidate(self, expert: MoTFlowExpert, inputs: dict[str, jax.Array]) -> jax.Array:
    clean_prefix = self._clean_prefix() if expert.spec.clean_prefix_steps else None
    actions = self._actions()
    tokens = expert.build_tokens(actions, _PREFIX_BATCH_SIZE, jnp.float32, clean_prefix=clean_prefix, **inputs)
    total = expert.tokens_per_candidate_action()
    self.assertEqual(tokens.shape, (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES * total, _PREFIX_HIDDEN_DIM))
    return tokens.reshape(_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES, total, _PREFIX_HIDDEN_DIM)

  def test_proprio_prefix_adds_only_its_embeds_and_leaves_the_other_initial_values_unchanged(self):
    plain = MoTFlowExpert(rngs=nnx.Rngs(jax.random.PRNGKey(0)), spec=_flow_expert_spec(), **_expert_unit_kwargs())
    prefixed = _proprio_prefix_expert()
    plain_params = traverse_util.flatten_dict(nnx.state(plain, nnx.Param).to_pure_dict())
    prefixed_params = traverse_util.flatten_dict(nnx.state(prefixed, nnx.Param).to_pure_dict())
    self.assertIsNone(plain.proprio_prefix_current_embed)
    self.assertIsNone(plain.proprio_prefix_lag_embed)
    added_paths = set(prefixed_params) - set(plain_params)
    self.assertTrue(added_paths)
    self.assertEqual({path[0] for path in added_paths}, {"proprio_prefix_current_embed", "proprio_prefix_lag_embed"})
    self.assertEqual(set(plain_params) - set(prefixed_params), set())
    for path, value in plain_params.items():
      np.testing.assert_array_equal(np.asarray(prefixed_params[path]), np.asarray(value), err_msg=str(path))

  def test_embeds_use_the_prefix_dimensions_and_carry_signal_at_initialization(self):
    expert = _proprio_prefix_expert()
    for embed, in_dim in (
        (expert.proprio_prefix_current_embed, _PREFIX_CURRENT_DIM),
        (expert.proprio_prefix_lag_embed, _PREFIX_LAG_DIM),
    ):
      self.assertIsInstance(embed, ProprioMlpEncoder)
      self.assertEqual(embed.fc1.kernel.value.shape, (in_dim, _PREFIX_ENCODER_HIDDEN_DIM))
      self.assertEqual(embed.fc2.kernel.value.shape, (_PREFIX_ENCODER_HIDDEN_DIM, _PREFIX_HIDDEN_DIM))
      token = embed(jax.random.normal(jax.random.PRNGKey(3), (_PREFIX_BATCH_SIZE, in_dim)))
      self.assertGreater(float(jnp.max(jnp.abs(token))), 0.0)

  def test_expert_with_a_proprio_prefix_builds_no_vector_encoder(self):
    self.assertIsNone(_proprio_prefix_expert().proprio_encoder)
    spec = _flow_expert_spec(proprio_prefix=_proprio_prefix_spec())
    with self.assertRaisesRegex(ValueError, "builds no vector proprioception encoder"):
      MoTFlowExpert(rngs=nnx.Rngs(jax.random.PRNGKey(0)), spec=spec, **{**_expert_unit_kwargs(), "proprio_dim": 6})

  def test_segments_lead_every_candidate_in_order(self):
    expert = self._expert(clean_prefix_steps=_PREFIX_CLEAN_STEPS)
    inputs = _proprio_prefix_inputs()
    offsets = expert.spec.segment_offsets(_PREFIX_ACTION_HORIZON)
    self.assertEqual(offsets, (0, 2, 2, 3, 6, 9, 9))
    tokens = self._tokens_by_candidate(expert, inputs)

    leading_tokens = tokens[:, :, : offsets.chunk]
    for candidate in range(1, _PREFIX_NUM_CANDIDATES):
      np.testing.assert_array_equal(np.asarray(leading_tokens[:, candidate]), np.asarray(leading_tokens[:, 0]))
    np.testing.assert_allclose(
        np.asarray(tokens[:, :, offsets.chunk : offsets.readouts]),
        np.asarray(expert.action_token_embed(self._actions())),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(tokens[:, 0, offsets.clean_prefix : offsets.proprio]),
        np.asarray(expert.action_token_embed(self._clean_prefix())),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(tokens[:, 0, offsets.proprio_current]),
        np.asarray(expert.proprio_prefix_current_embed(inputs["proprio_prefix_current"])),
        rtol=1e-6,
        atol=1e-6,
    )
    lags = jnp.where(inputs["proprio_prefix_lags_is_pad"][:, :, None], 0.0, inputs["proprio_prefix_lags"])
    for lag_index in range(len(_PREFIX_LAG_SECONDS)):
      np.testing.assert_allclose(
          np.asarray(tokens[:, 0, offsets.proprio_lags + lag_index]),
          np.asarray(expert.proprio_prefix_lag_embed(lags[:, lag_index])),
          rtol=1e-6,
          atol=1e-6,
      )

  def test_perturbing_one_lag_changes_only_its_own_token(self):
    expert = self._expert()
    inputs = {**_proprio_prefix_inputs(), "proprio_prefix_lags_is_pad": jnp.zeros((2, 3), dtype=bool)}
    offsets = expert.spec.segment_offsets(_PREFIX_ACTION_HORIZON)
    baseline = self._tokens_by_candidate(expert, inputs)
    for lag_index in range(len(_PREFIX_LAG_SECONDS)):
      with self.subTest(lag_index=lag_index):
        lags = inputs["proprio_prefix_lags"].at[:, lag_index].add(1.0)
        tokens = self._tokens_by_candidate(expert, {**inputs, "proprio_prefix_lags": lags})
        changed = np.any(np.asarray(tokens) != np.asarray(baseline), axis=(0, 1, 3))
        expected = np.arange(offsets.total) == offsets.proprio_lags + lag_index
        np.testing.assert_array_equal(changed, expected)

  def test_padded_lags_are_zeroed_before_they_are_embedded(self):
    expert = self._expert()
    inputs = _proprio_prefix_inputs()
    offsets = expert.spec.segment_offsets(_PREFIX_ACTION_HORIZON)
    reference = self._tokens_by_candidate(expert, inputs)
    for padded_value in (jnp.nan, jnp.inf, -jnp.inf, 7.0):
      with self.subTest(padded_value=float(padded_value)):
        lags = inputs["proprio_prefix_lags"].at[0, 2].set(padded_value).at[1, 0].set(padded_value)
        tokens = self._tokens_by_candidate(expert, {**inputs, "proprio_prefix_lags": lags})
        self.assertTrue(bool(jnp.all(jnp.isfinite(tokens))))
        np.testing.assert_array_equal(np.asarray(tokens), np.asarray(reference))
    zero_lag_token = expert.proprio_prefix_lag_embed(jnp.zeros((1, _PREFIX_LAG_DIM)))[0]
    self.assertGreater(float(jnp.max(jnp.abs(zero_lag_token))), 1e-3)
    for example, lag_index in ((0, 2), (1, 0)):
      np.testing.assert_allclose(
          np.asarray(reference[example, 0, offsets.proprio_lags + lag_index]),
          np.asarray(zero_lag_token),
          rtol=1e-6,
          atol=1e-6,
      )

  def test_inputs_are_validated(self):
    expert = self._expert()
    inputs = _proprio_prefix_inputs()
    actions = self._actions()
    invalid_inputs_by_error = {
        "expected proprio_prefix_current with shape": {
            **inputs,
            "proprio_prefix_current": inputs["proprio_prefix_current"][:, :-1],
        },
        "expected proprio_prefix_lags with shape": {
            **inputs,
            "proprio_prefix_lags": inputs["proprio_prefix_lags"][:, :-1],
        },
        "expected proprio_prefix_lags_is_pad with shape": {
            **inputs,
            "proprio_prefix_lags_is_pad": inputs["proprio_prefix_lags_is_pad"][:, :-1],
        },
        "expected proprio_prefix_lags_is_pad with shape.*got None": {
            key: value for key, value in inputs.items() if key != "proprio_prefix_lags_is_pad"
        },
        "expected proprio_prefix_current with shape.*got None": {},
    }
    for expected_error, invalid_inputs in invalid_inputs_by_error.items():
      with self.subTest(expected_error), self.assertRaisesRegex(ValueError, expected_error):
        expert.build_tokens(actions, _PREFIX_BATCH_SIZE, jnp.float32, **invalid_inputs)
    invalid_dtypes_by_error = {
        "expected boolean proprio_prefix_lags_is_pad": {
            **inputs,
            "proprio_prefix_lags_is_pad": inputs["proprio_prefix_lags_is_pad"].astype(jnp.int32),
        },
        "expected floating proprio_prefix_current": {
            **inputs,
            "proprio_prefix_current": inputs["proprio_prefix_current"].astype(jnp.int32),
        },
    }
    for expected_error, invalid_inputs in invalid_dtypes_by_error.items():
      with self.subTest(expected_error), self.assertRaisesRegex(TypeError, expected_error):
        expert.build_tokens(actions, _PREFIX_BATCH_SIZE, jnp.float32, **invalid_inputs)
    plain_expert = MoTFlowExpert(
        rngs=nnx.Rngs(jax.random.PRNGKey(0)), spec=_flow_expert_spec(), **_expert_unit_kwargs()
    )
    with self.assertRaisesRegex(ValueError, "has no proprio_prefix"):
      plain_expert.build_tokens(actions, _PREFIX_BATCH_SIZE, jnp.float32, **inputs)

  def test_key_mask_hides_padded_clean_steps_and_lags_only(self):
    expert = self._expert(clean_prefix_steps=_PREFIX_CLEAN_STEPS)
    clean_prefix_is_pad = jnp.asarray([[True, False], [False, False]])
    lags_is_pad = jnp.asarray([[False, False, True], [True, False, False]])
    # Per example: 2 clean-prefix steps, the current token, 3 lags, 3 chunk tokens.
    first_example = [False, True, True, True, True, False, True, True, True]
    second_example = [True, True, True, False, True, True, True, True, True]

    mask = expert.own_key_mask(clean_prefix_is_pad, _PREFIX_NUM_CANDIDATES, lags_is_pad)

    self.assertEqual(mask.shape, (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES * 9))
    by_candidate = np.asarray(mask).reshape(_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES, 9)
    for candidate in range(_PREFIX_NUM_CANDIDATES):
      np.testing.assert_array_equal(by_candidate[:, candidate], np.asarray([first_example, second_example]))

    lags_only = np.asarray(expert.own_key_mask(None, _PREFIX_NUM_CANDIDATES, lags_is_pad)).reshape(2, 2, 9)
    np.testing.assert_array_equal(lags_only[:, 0, :2], True)
    np.testing.assert_array_equal(lags_only[:, 0, 3:6], ~np.asarray(lags_is_pad))
    clean_only = np.asarray(expert.own_key_mask(clean_prefix_is_pad, _PREFIX_NUM_CANDIDATES)).reshape(2, 2, 9)
    np.testing.assert_array_equal(clean_only[:, 0, :2], ~np.asarray(clean_prefix_is_pad))
    np.testing.assert_array_equal(clean_only[:, 0, 2:], True)
    with self.assertRaisesRegex(ValueError, "needs a pad array"):
      expert.own_key_mask(None, _PREFIX_NUM_CANDIDATES)

  def test_every_leading_clean_token_takes_the_clean_timestep_modulation(self):
    for clean_prefix_steps in (0, _PREFIX_CLEAN_STEPS):
      with self.subTest(clean_prefix_steps=clean_prefix_steps), _test_mesh_context():
        expert = self._expert(clean_prefix_steps=clean_prefix_steps)
        timestep_projection = jax.random.normal(jax.random.PRNGKey(8), (_PREFIX_BATCH_SIZE, 6, _PREFIX_HIDDEN_DIM))
        clean_projection = expert.clean_prefix_timestep_projection()
        every_example_clean = jnp.broadcast_to(clean_projection, timestep_projection.shape)
        modulation = expert.modulation_for_layer(0, timestep_projection, clean_projection, _PREFIX_NUM_CANDIDATES)
        noised_reference = expert.modulation_for_layer(0, timestep_projection)
        clean_reference = expert.modulation_for_layer(0, every_example_clean)
        offsets = expert.spec.segment_offsets(_PREFIX_ACTION_HORIZON)
        self.assertEqual(offsets.chunk, clean_prefix_steps + 1 + len(_PREFIX_LAG_SECONDS))
        is_leading = np.tile(np.arange(offsets.total) < offsets.chunk, _PREFIX_NUM_CANDIDATES)
        np.testing.assert_array_equal(np.asarray(expert.clean_prefix_token_mask(_PREFIX_NUM_CANDIDATES)), is_leading)
        for part, noised_part, clean_part in zip(modulation, noised_reference, clean_reference):
          self.assertEqual(part.shape, (_PREFIX_BATCH_SIZE, is_leading.size, _PREFIX_HIDDEN_DIM))
          np.testing.assert_allclose(
              part[:, is_leading], np.repeat(clean_part[:, None], is_leading.sum(), axis=1), rtol=1e-6
          )
          np.testing.assert_allclose(
              part[:, ~is_leading], np.repeat(noised_part[:, None], (~is_leading).sum(), axis=1), rtol=1e-6
          )

  def test_velocity_is_read_from_the_chunk_tokens_only(self):
    expert = self._expert(clean_prefix_steps=_PREFIX_CLEAN_STEPS)
    offsets = expert.spec.segment_offsets(_PREFIX_ACTION_HORIZON)
    tokens = jax.random.normal(
        jax.random.PRNGKey(9), (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES * offsets.total, _PREFIX_HIDDEN_DIM)
    )
    by_candidate = tokens.reshape(_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES, offsets.total, _PREFIX_HIDDEN_DIM)

    velocity = expert.extract_velocity(tokens, _PREFIX_NUM_CANDIDATES)

    self.assertEqual(
        velocity.shape,
        (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES, _PREFIX_ACTION_HORIZON, _PREFIX_ACTION_DIM),
    )
    chunk_tokens = by_candidate[:, :, offsets.chunk : offsets.chunk + _PREFIX_ACTION_HORIZON]
    np.testing.assert_allclose(
        np.asarray(velocity), np.asarray(expert.velocity_heads[0](chunk_tokens)), rtol=1e-6, atol=1e-6
    )
    perturbed = by_candidate.at[:, :, : offsets.chunk].add(3.0).reshape(tokens.shape)
    np.testing.assert_array_equal(
        np.asarray(expert.extract_velocity(perturbed, _PREFIX_NUM_CANDIDATES)), np.asarray(velocity)
    )

  def test_by_lag_is_the_default_order_and_keeps_the_current_token_first(self):
    default = _proprio_prefix_spec()
    self.assertEqual(default.order, "by_lag")
    self.assertEqual(default, _proprio_prefix_spec(order="by_lag"))
    self.assertEqual(default.token_seconds_before_now, (0.0, 0.1, 0.2, 0.4))
    self.assertEqual((default.current_token_index, default.lag_token_index), (0, 1))
    for clean_prefix_steps in (0, _PREFIX_CLEAN_STEPS):
      with self.subTest(clean_prefix_steps=clean_prefix_steps):
        offsets = _flow_expert_spec(clean_prefix_steps=clean_prefix_steps, proprio_prefix=default).segment_offsets(
            _PREFIX_ACTION_HORIZON
        )
        self.assertEqual(offsets.proprio, clean_prefix_steps)
        self.assertEqual(offsets.proprio_current, clean_prefix_steps)
        self.assertEqual(offsets.proprio_lags, clean_prefix_steps + 1)

  def test_chronological_order_keeps_the_lag_set_and_reverses_the_token_seconds(self):
    chronological = _proprio_prefix_spec(order="chronological")
    self.assertEqual(chronological.lag_seconds, _PREFIX_LAG_SECONDS)
    self.assertEqual(chronological.num_tokens, 4)
    self.assertEqual(chronological.token_seconds_before_now, (0.4, 0.2, 0.1, 0.0))
    self.assertEqual((chronological.current_token_index, chronological.lag_token_index), (3, 0))

  def test_order_does_not_change_the_parameters(self):
    def initial_params(order: str) -> dict[tuple, jax.Array]:
      expert = _proprio_prefix_expert(order=order)
      return traverse_util.flatten_dict(nnx.state(expert, nnx.Param).to_pure_dict())

    by_lag_params, chronological_params = initial_params("by_lag"), initial_params("chronological")
    self.assertEqual(set(chronological_params), set(by_lag_params))
    for path, value in by_lag_params.items():
      np.testing.assert_array_equal(np.asarray(chronological_params[path]), np.asarray(value), err_msg=str(path))

  def test_chronological_tokens_run_from_the_oldest_lag_row_to_the_current_token(self):
    num_lags = len(_PREFIX_LAG_SECONDS)
    for clean_prefix_steps in (0, _PREFIX_CLEAN_STEPS):
      with self.subTest(clean_prefix_steps=clean_prefix_steps):
        expert = self._expert(order="chronological", clean_prefix_steps=clean_prefix_steps)
        inputs = _proprio_prefix_inputs()
        first_lag = clean_prefix_steps
        current = clean_prefix_steps + num_lags
        chunk = current + 1
        total = chunk + _PREFIX_ACTION_HORIZON
        offsets = expert.spec.segment_offsets(_PREFIX_ACTION_HORIZON)
        self.assertEqual(offsets, (0, first_lag, current, first_lag, chunk, total, total))
        tokens = self._tokens_by_candidate(expert, inputs)

        for candidate in range(1, _PREFIX_NUM_CANDIDATES):
          np.testing.assert_array_equal(np.asarray(tokens[:, candidate, :chunk]), np.asarray(tokens[:, 0, :chunk]))
        np.testing.assert_allclose(
            np.asarray(tokens[:, :, chunk:total]),
            np.asarray(expert.action_token_embed(self._actions())),
            rtol=1e-6,
            atol=1e-6,
        )
        if clean_prefix_steps:
          np.testing.assert_allclose(
              np.asarray(tokens[:, 0, :clean_prefix_steps]),
              np.asarray(expert.action_token_embed(self._clean_prefix())),
              rtol=1e-6,
              atol=1e-6,
          )
        lags = jnp.where(inputs["proprio_prefix_lags_is_pad"][:, :, None], 0.0, inputs["proprio_prefix_lags"])
        for lag_row in range(num_lags):
          np.testing.assert_allclose(
              np.asarray(tokens[:, 0, first_lag + lag_row]),
              np.asarray(expert.proprio_prefix_lag_embed(lags[:, lag_row])),
              rtol=1e-6,
              atol=1e-6,
          )
        np.testing.assert_allclose(
            np.asarray(tokens[:, 0, current]),
            np.asarray(expert.proprio_prefix_current_embed(inputs["proprio_prefix_current"])),
            rtol=1e-6,
            atol=1e-6,
        )

  def test_chronological_tokens_are_the_by_lag_tokens_with_the_proprio_block_reversed(self):
    num_lags = len(_PREFIX_LAG_SECONDS)
    inputs = _proprio_prefix_inputs()
    oldest_first_inputs = {
        **inputs,
        "proprio_prefix_lags": inputs["proprio_prefix_lags"][:, ::-1],
        "proprio_prefix_lags_is_pad": inputs["proprio_prefix_lags_is_pad"][:, ::-1],
    }
    for clean_prefix_steps in (0, _PREFIX_CLEAN_STEPS):
      with self.subTest(clean_prefix_steps=clean_prefix_steps):
        by_lag_tokens = self._tokens_by_candidate(self._expert(clean_prefix_steps=clean_prefix_steps), inputs)
        chronological_tokens = self._tokens_by_candidate(
            self._expert(order="chronological", clean_prefix_steps=clean_prefix_steps), oldest_first_inputs
        )
        proprio_end = clean_prefix_steps + 1 + num_lags
        permutation = [
            *range(clean_prefix_steps),
            *range(proprio_end - 1, clean_prefix_steps - 1, -1),
            *range(proprio_end, proprio_end + _PREFIX_ACTION_HORIZON),
        ]
        np.testing.assert_allclose(
            np.asarray(chronological_tokens), np.asarray(by_lag_tokens[:, :, permutation]), rtol=1e-6, atol=1e-6
        )

  def test_chronological_perturbing_one_input_changes_only_its_own_token(self):
    num_lags = len(_PREFIX_LAG_SECONDS)
    expert = self._expert(order="chronological", clean_prefix_steps=_PREFIX_CLEAN_STEPS)
    inputs = {**_proprio_prefix_inputs(), "proprio_prefix_lags_is_pad": jnp.zeros((2, num_lags), dtype=bool)}
    baseline = self._tokens_by_candidate(expert, inputs)
    total = _PREFIX_CLEAN_STEPS + num_lags + 1 + _PREFIX_ACTION_HORIZON
    for lag_row in range(num_lags):
      with self.subTest(lag_row=lag_row):
        lags = inputs["proprio_prefix_lags"].at[:, lag_row].add(1.0)
        tokens = self._tokens_by_candidate(expert, {**inputs, "proprio_prefix_lags": lags})
        changed = np.any(np.asarray(tokens) != np.asarray(baseline), axis=(0, 1, 3))
        np.testing.assert_array_equal(changed, np.arange(total) == _PREFIX_CLEAN_STEPS + lag_row)
    current = inputs["proprio_prefix_current"] + 1.0
    tokens = self._tokens_by_candidate(expert, {**inputs, "proprio_prefix_current": current})
    changed = np.any(np.asarray(tokens) != np.asarray(baseline), axis=(0, 1, 3))
    np.testing.assert_array_equal(changed, np.arange(total) == _PREFIX_CLEAN_STEPS + num_lags)

  def test_chronological_padded_lag_rows_are_zeroed_before_they_are_embedded(self):
    expert = self._expert(order="chronological", clean_prefix_steps=_PREFIX_CLEAN_STEPS)
    inputs = _proprio_prefix_inputs()
    reference = self._tokens_by_candidate(expert, inputs)
    for padded_value in (jnp.nan, jnp.inf, -jnp.inf, 7.0):
      with self.subTest(padded_value=float(padded_value)):
        lags = inputs["proprio_prefix_lags"].at[0, 2].set(padded_value).at[1, 0].set(padded_value)
        tokens = self._tokens_by_candidate(expert, {**inputs, "proprio_prefix_lags": lags})
        self.assertTrue(bool(jnp.all(jnp.isfinite(tokens))))
        np.testing.assert_array_equal(np.asarray(tokens), np.asarray(reference))
    zero_lag_token = expert.proprio_prefix_lag_embed(jnp.zeros((1, _PREFIX_LAG_DIM)))[0]
    self.assertGreater(float(jnp.max(jnp.abs(zero_lag_token))), 1e-3)
    for example, lag_row in ((0, 2), (1, 0)):
      np.testing.assert_allclose(
          np.asarray(reference[example, 0, _PREFIX_CLEAN_STEPS + lag_row]),
          np.asarray(zero_lag_token),
          rtol=1e-6,
          atol=1e-6,
      )

  def test_chronological_key_mask_hides_padded_clean_steps_and_lag_rows_only(self):
    expert = self._expert(order="chronological", clean_prefix_steps=_PREFIX_CLEAN_STEPS)
    clean_prefix_is_pad = jnp.asarray([[True, False], [False, False]])
    lags_is_pad = jnp.asarray([[False, False, True], [True, False, False]])
    # Per example: 2 clean-prefix steps, 3 lag rows, the current token, 3 chunk tokens.
    first_example = [False, True, True, True, False, True, True, True, True]
    second_example = [True, True, False, True, True, True, True, True, True]

    mask = expert.own_key_mask(clean_prefix_is_pad, _PREFIX_NUM_CANDIDATES, lags_is_pad)

    self.assertEqual(mask.shape, (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES * 9))
    by_candidate = np.asarray(mask).reshape(_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES, 9)
    for candidate in range(_PREFIX_NUM_CANDIDATES):
      np.testing.assert_array_equal(by_candidate[:, candidate], np.asarray([first_example, second_example]))

    lags_only = np.asarray(expert.own_key_mask(None, _PREFIX_NUM_CANDIDATES, lags_is_pad)).reshape(2, 2, 9)
    np.testing.assert_array_equal(lags_only[:, 0, :2], True)
    np.testing.assert_array_equal(lags_only[:, 0, 2:5], ~np.asarray(lags_is_pad))
    np.testing.assert_array_equal(lags_only[:, 0, 5:], True)

  def test_lag_pad_without_a_proprio_prefix_is_rejected_by_the_key_mask(self):
    plain_expert = MoTFlowExpert(
        rngs=nnx.Rngs(jax.random.PRNGKey(0)), spec=_flow_expert_spec(), **_expert_unit_kwargs()
    )
    with self.assertRaisesRegex(ValueError, "has no proprio_prefix"):
      plain_expert.own_key_mask(None, _PREFIX_NUM_CANDIDATES, jnp.zeros((2, 3), dtype=bool))

  def test_chronological_leading_tokens_take_the_clean_mask_and_the_chunk_alone_reads_velocity(self):
    expert = self._expert(order="chronological", clean_prefix_steps=_PREFIX_CLEAN_STEPS)
    chunk = _PREFIX_CLEAN_STEPS + 1 + len(_PREFIX_LAG_SECONDS)
    total = chunk + _PREFIX_ACTION_HORIZON
    is_leading = np.tile(np.arange(total) < chunk, _PREFIX_NUM_CANDIDATES)
    np.testing.assert_array_equal(np.asarray(expert.clean_prefix_token_mask(_PREFIX_NUM_CANDIDATES)), is_leading)

    tokens = jax.random.normal(
        jax.random.PRNGKey(9), (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES * total, _PREFIX_HIDDEN_DIM)
    )
    by_candidate = tokens.reshape(_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES, total, _PREFIX_HIDDEN_DIM)
    velocity = expert.extract_velocity(tokens, _PREFIX_NUM_CANDIDATES)
    np.testing.assert_allclose(
        np.asarray(velocity),
        np.asarray(expert.velocity_heads[0](by_candidate[:, :, chunk:total])),
        rtol=1e-6,
        atol=1e-6,
    )
    perturbed = by_candidate.at[:, :, :chunk].add(3.0).reshape(tokens.shape)
    np.testing.assert_array_equal(
        np.asarray(expert.extract_velocity(perturbed, _PREFIX_NUM_CANDIDATES)), np.asarray(velocity)
    )


class MoTFlowExpertHistoryConstructionTests(unittest.TestCase):
  """A flow expert builds the history modules and tokens its spec asks for: no history, a clean action prefix,
  proprio-prefix tokens, or both."""

  _CASES = (
      ("no history", 0, False),
      ("action history only", _PREFIX_CLEAN_STEPS, False),
      ("state prefix only", 0, True),
      ("action history and state prefix", _PREFIX_CLEAN_STEPS, True),
  )

  def test_embeds_exist_exactly_when_the_spec_has_a_proprio_prefix(self):
    for name, clean_prefix_steps, with_proprio_prefix in self._CASES:
      with self.subTest(name):
        spec = _flow_expert_spec(
            clean_prefix_steps=clean_prefix_steps,
            proprio_prefix=_proprio_prefix_spec() if with_proprio_prefix else None,
        )
        expert = MoTFlowExpert(rngs=nnx.Rngs(jax.random.PRNGKey(0)), spec=spec, **_expert_unit_kwargs())
        self.assertIsNone(expert.proprio_encoder)
        for embed in (expert.proprio_prefix_current_embed, expert.proprio_prefix_lag_embed):
          if with_proprio_prefix:
            self.assertIsInstance(embed, ProprioMlpEncoder)
          else:
            self.assertIsNone(embed)
        num_proprio_tokens = 1 + len(_PREFIX_LAG_SECONDS) if with_proprio_prefix else 0
        tokens_per_candidate_action = clean_prefix_steps + num_proprio_tokens + _PREFIX_ACTION_HORIZON
        self.assertEqual(expert.tokens_per_candidate_action(), tokens_per_candidate_action)

        actions_shape = (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES, _PREFIX_ACTION_HORIZON, _PREFIX_ACTION_DIM)
        clean_prefix = None
        if clean_prefix_steps:
          clean_prefix_shape = (_PREFIX_BATCH_SIZE, clean_prefix_steps, _PREFIX_ACTION_DIM)
          clean_prefix = jax.random.normal(jax.random.PRNGKey(6), clean_prefix_shape)
        tokens = expert.build_tokens(
            jax.random.normal(jax.random.PRNGKey(5), actions_shape),
            _PREFIX_BATCH_SIZE,
            jnp.float32,
            clean_prefix=clean_prefix,
            **(_proprio_prefix_inputs() if with_proprio_prefix else {}),
        )
        self.assertEqual(
            tokens.shape,
            (_PREFIX_BATCH_SIZE, _PREFIX_NUM_CANDIDATES * tokens_per_candidate_action, _PREFIX_HIDDEN_DIM),
        )


class MoTMainBackboneCandidateActionTests(unittest.TestCase):
  """Tests for eligibility-gated video attention to candidate-action tokens.

  The residual test uses one block and one candidate action. Later blocks may
  update the candidate-action tokens, so zero initialization is only a
  block-zero property.
  """

  def test_video_residual_is_gated_by_eligibility_at_depth1(self):
    """Zero-initialized candidate actions make the depth-one residual a no-op. Once the candidate actions are
    nonzero, an all-eligible mask changes the video velocity and a zero mask suppresses the residual."""
    with _test_mesh_context():
      model = _build_mot_model_with_candidate_action_tokens(num_layers=1)
      obs, actions, video, t, text, tmask = _make_inputs(K=1)
      num_video_tokens = _num_video_tokens(video)
      all_eligible = jnp.ones((obs.shape[0], num_video_tokens), jnp.int32)
      none_eligible = jnp.zeros((obs.shape[0], num_video_tokens), jnp.int32)

      def video_velocity(eligibility_mask):
        return np.asarray(
            _call_model(
                model, obs, actions, video, t, text, tmask, video_action_eligibility_mask=eligibility_mask
            ).video_velocity
        )

      zero_init_baseline = video_velocity(None)
      zero_init_all_eligible = video_velocity(all_eligible)
      _randomize_main_backbone_action_embedder_output(model)
      baseline = video_velocity(None)
      gated = video_velocity(none_eligible)
      active = video_velocity(all_eligible)
    np.testing.assert_allclose(zero_init_baseline, zero_init_all_eligible, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(baseline, gated, atol=1e-5, rtol=1e-5)
    self.assertGreater(float(np.max(np.abs(active - baseline))), 1e-3)

  def test_mask_rejected_without_main_backbone_candidate_actions(self):
    """Eligibility masks require main-backbone candidate-action tokens."""
    with _test_mesh_context():
      model = _build_mot_model()
      obs, actions, video, t, text, tmask = _make_inputs(K=1)
      num_video_tokens = _num_video_tokens(video)
      with self.assertRaisesRegex(ValueError, "video_action_eligibility_mask"):
        _call_model(
            model,
            obs,
            actions,
            video,
            t,
            text,
            tmask,
            video_action_eligibility_mask=jnp.ones((obs.shape[0], num_video_tokens), jnp.int32),
        )


class MoTSharedTokenAndActionSourceExpertTests(unittest.TestCase):
  """Value experts can bridge candidate-action tokens or attend to their K/V."""

  def test_shared_bridge_zero_init_is_noop(self):
    """The zero-initialized bridge starts with zero shared action tokens."""
    with _test_mesh_context():
      expert = _value_expert_spec(token_inputs=(MoTSharedActionTokenInputSpec(),))
      model = _build_mot_model_with_candidate_action_tokens(experts=(expert,))
      expert_module = model.mot_experts[0]
      self.assertIsNotNone(expert_module.action_bridge)
      self.assertIsNone(expert_module.action_token_embed)
      probe = jax.random.normal(jax.random.PRNGKey(1), (2, 3, model.inner_dim))
      bridged = expert_module.action_bridge(probe)
    np.testing.assert_array_equal(np.asarray(bridged), 0.0)

  def test_shared_bridge_wires_base_embedder(self):
    """A nonzero bridge makes value readouts depend on shared action tokens."""
    with _test_mesh_context():
      expert = _value_expert_spec(token_inputs=(MoTSharedActionTokenInputSpec(),))
      model = _build_mot_model_with_candidate_action_tokens(experts=(expert,))
      _randomize_expert_readout_tokens(model)
      _randomize_main_backbone_action_embedder_output(model)
      _randomize_shared_action_bridge(model)
      obs, actions, _, t, text, tmask = _make_inputs(K=1)
      baseline = _call_model(model, obs, actions, None, jnp.zeros_like(t), text, tmask)
      perturbed = _call_model(model, obs, actions + 1.0, None, jnp.zeros_like(t), text, tmask)
    diff = float(np.max(np.abs(np.asarray(baseline.readout_features) - np.asarray(perturbed.readout_features))))
    self.assertGreater(diff, 1e-6)

  def test_action_source_candidate_actions_are_isolated(self):
    """A readout-only value expert scores several candidate actions in one forward through their K/V, and
    perturbing one candidate action leaves the other readout unchanged."""
    with _test_mesh_context():
      expert = _value_expert_spec(
          token_inputs=(),
          attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action")),
      )
      model = _build_mot_model_with_candidate_action_tokens(experts=(expert,))
      expert_module = model.mot_experts[0]
      self.assertIsNone(expert_module.action_token_embed)
      self.assertIsNone(expert_module.action_bridge)
      self.assertEqual(expert_module.tokens_per_candidate_action(), expert.num_readout_tokens)
      obs, actions, _, t, text, tmask = _make_inputs(K=2)
      # The zero-initialized main-backbone embedder carries no action information yet, which would make the
      # isolation check below vacuous; randomizing it makes candidate-action K/V the readout's action input.
      np.testing.assert_array_equal(np.asarray(model.main_backbone_action_token_embed(actions)), 0.0)
      _randomize_expert_readout_tokens(model)
      _randomize_main_backbone_action_embedder_output(model)
      output = _call_model(model, obs, actions, None, jnp.zeros_like(t), text, tmask)
      actions_perturbed = actions.at[:, 1].set(jax.random.normal(jax.random.PRNGKey(5), actions[:, 1].shape))
      output_perturbed = _call_model(model, obs, actions_perturbed, None, jnp.zeros_like(t), text, tmask)
    readout = np.asarray(output.readout_features)
    readout_perturbed = np.asarray(output_perturbed.readout_features)
    self.assertEqual(readout.shape, (obs.shape[0], 2, 16))
    self.assertTrue(bool(np.all(np.isfinite(readout))))
    np.testing.assert_array_equal(readout[:, 0], readout_perturbed[:, 0])
    self.assertGreater(float(np.max(np.abs(readout[:, 1] - readout_perturbed[:, 1]))), 0.0)

  def test_action_source_candidate_actions_are_isolated_with_video_source(self):
    """Isolation holds with a video source added: video attends obs+video only (no
    `video_action_eligibility_mask`), never the candidate-action stream, so it cannot leak
    one candidate's actions into another candidate's readout."""
    with _test_mesh_context():
      expert = _value_expert_spec(
          token_inputs=(),
          attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action"), MoTSourceSpec(stream="video")),
      )
      model = _build_mot_model_with_candidate_action_tokens(experts=(expert,))
      _randomize_expert_readout_tokens(model)
      _randomize_main_backbone_action_embedder_output(model)
      obs, actions, video, t, text, tmask = _make_inputs(K=2)
      output = _call_model(model, obs, actions, video, t, text, tmask)
      actions_perturbed = actions.at[:, 1].set(jax.random.normal(jax.random.PRNGKey(5), actions[:, 1].shape))
      output_perturbed = _call_model(model, obs, actions_perturbed, video, t, text, tmask)
    readout = np.asarray(output.readout_features)
    readout_perturbed = np.asarray(output_perturbed.readout_features)
    self.assertEqual(readout.shape, (obs.shape[0], 2, 16))
    self.assertTrue(bool(np.all(np.isfinite(readout))))
    np.testing.assert_array_equal(readout[:, 0], readout_perturbed[:, 0])
    self.assertGreater(float(np.max(np.abs(readout[:, 1] - readout_perturbed[:, 1]))), 0.0)

  def test_action_source_is_permutation_equivariant(self):
    """Permuting candidate actions applies the same permutation to readouts."""
    with _test_mesh_context():
      expert = _value_expert_spec(
          token_inputs=(),
          attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action")),
      )
      model = _build_mot_model_with_candidate_action_tokens(experts=(expert,))
      _randomize_expert_readout_tokens(model)
      _randomize_main_backbone_action_embedder_output(model)
      obs, actions, _, t, text, tmask = _make_inputs(K=3)
      readout_features = np.asarray(_call_model(model, obs, actions, None, jnp.zeros_like(t), text, tmask).readout_features)
      permutation = jnp.array([2, 0, 1])
      permuted_readout_features = np.asarray(
          _call_model(
              model,
              obs,
              actions[:, permutation],
              None,
              jnp.zeros_like(t),
              text,
              tmask,
          ).readout_features
      )
    np.testing.assert_allclose(
        permuted_readout_features,
        readout_features[:, np.asarray(permutation)],
        atol=1e-5,
        rtol=1e-5,
    )

  def test_action_source_combined_matches_separate_forwards(self):
    """A joint two-candidate forward matches separate single-candidate forwards."""
    with _test_mesh_context():
      expert = _value_expert_spec(
          token_inputs=(),
          attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action")),
      )
      model = _build_mot_model_with_candidate_action_tokens(experts=(expert,))
      _randomize_expert_readout_tokens(model)
      _randomize_main_backbone_action_embedder_output(model)
      obs, actions, _, t, text, tmask = _make_inputs(K=2)
      combined_readouts = np.asarray(_call_model(model, obs, actions, None, jnp.zeros_like(t), text, tmask).readout_features)
      first_readout = np.asarray(
          _call_model(model, obs, actions[:, 0:1], None, jnp.zeros_like(t), text, tmask).readout_features
      )
      second_readout = np.asarray(
          _call_model(model, obs, actions[:, 1:2], None, jnp.zeros_like(t), text, tmask).readout_features
      )
    # The fused stream projections run one GEMM over the concatenated streams, so its shape
    # changes with the candidate count and GPU kernels can round the two paths differently.
    np.testing.assert_allclose(combined_readouts[:, 0], first_readout[:, 0], atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(combined_readouts[:, 1], second_readout[:, 0], atol=1e-3, rtol=1e-3)

  def test_constructor_requires_main_backbone_candidate_actions(self):
    """Shared tokens and action-source attention require candidate-action tokens."""
    shared_expert = _value_expert_spec(token_inputs=(MoTSharedActionTokenInputSpec(),))
    action_source_expert = _value_expert_spec(
        token_inputs=(),
        attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action")),
    )
    with _test_mesh_context():
      for offending_expert in (shared_expert, action_source_expert):
        with self.assertRaisesRegex(ValueError, "main-backbone candidate-action tokens"):
          _build_mot_model(experts=(offending_expert,))


class MoTValidationTests(unittest.TestCase):

  def test_spec_rejects_adaln_without_timestep_conditioning(self):
    with self.assertRaisesRegex(ValueError, "timestep_conditioning"):
      _value_expert_spec(modulation="adaln")

  def test_spec_rejects_adaln_without_velocity_head(self):
    with self.assertRaisesRegex(ValueError, "requires at least one velocity head"):
      _adaln_unit_spec(velocity_heads=())

  def test_spec_rejects_adaln_without_noised_input(self):
    with self.assertRaisesRegex(ValueError, "requires a noised token input"):
      _flow_expert_spec(token_inputs=(MoTCleanActionTokenInputSpec(),))

  def test_spec_rejects_clean_with_noised_input(self):
    with self.assertRaisesRegex(ValueError, "cannot take a noised token input"):
      _value_expert_spec(token_inputs=(MoTNoisedActionTokenInputSpec(),))

  def test_spec_rejects_flow_expert_without_action_tokens(self):
    with self.assertRaisesRegex(ValueError, "clean"):
      _flow_expert_spec(token_inputs=())

  def test_readout_only_clean_expert_needs_a_source_and_reads_actions_only_through_an_action_source(self):
    self.assertTrue(_value_expert_spec().reads_actions)
    self.assertFalse(_value_expert_spec(token_inputs=(), attention_sources=(MoTSourceSpec(),)).reads_actions)
    self.assertTrue(
        _value_expert_spec(token_inputs=(), attention_sources=(MoTSourceSpec(stream="action"),)).reads_actions
    )
    with self.assertRaisesRegex(ValueError, "requires an attention source"):
      _value_expert_spec(token_inputs=(), attention_sources=())

  def test_tokens_per_candidate_action_readout_only(self):
    self.assertEqual(
        _value_expert_spec(
            token_inputs=(),
            attention_sources=(MoTSourceSpec(stream="action"),),
        ).tokens_per_candidate_action(4),
        1,
    )
    self.assertEqual(_value_expert_spec().tokens_per_candidate_action(4), 5)

  def test_spec_rejects_clean_with_velocity_head(self):
    with self.assertRaisesRegex(ValueError, "cannot have velocity heads"):
      _value_expert_spec(velocity_heads=(MoTVelocityHeadSpec(),))

  def test_spec_rejects_flow_readout_tokens(self):
    with self.assertRaisesRegex(ValueError, "cannot have readout tokens"):
      _flow_expert_spec(readouts=(MoTReadoutSpec(),))

  def test_timestep_conditioning_requires_even_frequency_dimension(self):
    with self.assertRaisesRegex(ValueError, "must be even"):
      MoTTimestepConditioningSpec(freq_dim=15)

  def test_config_is_hashable(self):
    spec = MoTSpec(experts=(_value_expert_spec(),))
    self.assertEqual(hash(spec), hash(MoTSpec(experts=(_value_expert_spec(),))))
    self.assertEqual(len({spec, MoTSpec(experts=(_value_expert_spec(),))}), 1)

  def test_video_forward_with_candidate_action_tokens_rejects_missing_actions(self):
    """Both candidate-action layouts require actions whenever the video/value stream runs."""
    with _test_mesh_context():
      obs, _, video, t, text, tmask = _make_inputs(K=1)
      models = {
          "actions": _build_mot_model_with_candidate_action_tokens(),
          "actions_and_readout": _build_mot_model(
              experts=(_flow_expert_spec(),), candidate_action_token_layout="actions_and_readout"
          ),
      }
      for layout, model in models.items():
        with self.subTest(layout=layout), self.assertRaisesRegex(ValueError, "flow-expert-only"):
          _call_model(model, obs, None, video, t, text, tmask)

  def test_flow_only_forward_allows_actions_none_under_candidate_action_layouts(self):
    """A flow-only forward accepts no clean candidate actions under both candidate-action layouts.

    A value-function config plus a flow-only expert selects `actions_and_readout`, and sampling runs the flow
    expert alone, so the candidate-action token block is empty and carries no readout.
    """
    with _test_mesh_context():
      observation_latents, text_context, text_mask, video_timesteps, noised_actions, diffusion_timesteps = _flow_inputs()
      for layout in ("actions", "actions_and_readout"):
        with self.subTest(layout=layout):
          model = _build_mot_model(experts=(_flow_expert_spec(),), candidate_action_token_layout=layout)
          output = _call_model(
              model,
              observation_latents,
              None,
              None,
              video_timesteps,
              text_context,
              text_mask,
              flow_expert_inputs={"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}},
          )
          self.assertIsNone(output.action_features)
          self.assertIsNone(output.readout_features)
          self.assertTrue(bool(np.all(np.isfinite(np.asarray(output.action_velocity)))))

  def test_spec_rejects_shared_token_on_flow(self):
    with self.assertRaisesRegex(ValueError, "shared"):
      _flow_expert_spec(token_inputs=(MoTSharedActionTokenInputSpec(),))

  def test_shared_token_rejects_unknown_gradient_mode(self):
    with self.assertRaisesRegex(ValueError, "gradient mode"):
      MoTSharedActionTokenInputSpec(gradient="freeze")

  def test_spec_rejects_empty_expert(self):
    with self.assertRaisesRegex(ValueError, "empty"):
      _value_expert_spec(readouts=())

  def test_spec_rejects_duplicate_expert_names(self):
    with self.assertRaisesRegex(ValueError, "duplicate"):
      MoTSpec(experts=(_value_expert_spec(), _value_expert_spec()))

  def test_spec_rejects_duplicate_source_streams(self):
    sources = (MoTSourceSpec(stream="obs", gradient="live"), MoTSourceSpec(stream="obs", gradient="stop_gradient"))
    with self.assertRaisesRegex(ValueError, "duplicate attention source streams"):
      _value_expert_spec(attention_sources=sources)

  def test_model_rejects_dictionary_config(self):
    with self.assertRaisesRegex(TypeError, "mot_config must be a MoTSpec"):
      JointLtxDiT(
          rngs=nnx.Rngs(jax.random.PRNGKey(42)),
          mot_config={"experts": []},
          **_tiny_model_kwargs(),
      )

  def test_spec_rejects_nonpositive_num_layers(self):
    for num_layers in (0, -1):
      with self.assertRaisesRegex(ValueError, "num_layers must be positive"):
        _value_expert_spec(num_layers=num_layers)

  def test_rejects_expert_depth_larger_than_backbone(self):
    with self.assertRaisesRegex(ValueError, r"spec num_layers=3 exceeds the backbone depth \(2 layers\)"):
      _build_mot_model(experts=(_value_expert_spec(num_layers=3),))

  def test_proprio_prefix_is_allowed_on_a_flow_expert_only(self):
    prefix = _proprio_prefix_spec()
    for build_spec in (_flow_expert_spec, _adaln_unit_spec):
      with self.subTest(build_spec.__name__):
        self.assertIs(build_spec(proprio_prefix=prefix).proprio_prefix, prefix)
    with self.assertRaisesRegex(ValueError, "proprio_prefix needs a flow expert"):
      _value_expert_spec(proprio_prefix=prefix)
    with self.assertRaisesRegex(TypeError, "must be a MoTProprioPrefixSpec"):
      _flow_expert_spec(proprio_prefix=_PREFIX_LAG_SECONDS)

  def test_proprio_prefix_spec_rejects_invalid_fields(self):
    invalid_overrides_by_error = (
        ({"current_dim": 0}, ValueError, "current_dim must be positive"),
        ({"lag_dim": -1}, ValueError, "lag_dim must be positive"),
        ({"encoder_hidden_dim": 0}, ValueError, "encoder_hidden_dim must be positive"),
        ({"lag_seconds": ()}, ValueError, "at least one lag"),
        ({"lag_seconds": (0.0, 0.1)}, ValueError, "strictly increasing"),
        ({"lag_seconds": (-0.1, 0.1)}, ValueError, "strictly increasing"),
        ({"lag_seconds": (0.2, 0.1)}, ValueError, "strictly increasing"),
        ({"lag_seconds": (0.1, 0.1)}, ValueError, "strictly increasing"),
        ({"lag_seconds": (0.1, float("nan"))}, ValueError, "strictly increasing"),
        ({"lag_seconds": (0.1, float("inf"))}, ValueError, "strictly increasing"),
        ({"lag_seconds": [0.1, 0.2]}, TypeError, "must be a tuple"),
        ({"order": "newest_first"}, ValueError, "unknown proprio prefix order"),
    )
    for overrides, error_type, message in invalid_overrides_by_error:
      with self.subTest(**overrides), self.assertRaisesRegex(error_type, message):
        _proprio_prefix_spec(**overrides)

  def test_segment_offsets_place_every_leading_clean_token_ahead_of_the_chunk(self):
    prefix = _proprio_prefix_spec()
    chronological_prefix = _proprio_prefix_spec(order="chronological")
    readout_only_value = _value_expert_spec(token_inputs=(), attention_sources=(MoTSourceSpec(stream="action"),))
    cases = (
        # (spec, leading clean tokens, offsets of
        # (clean prefix, proprio, current proprio, lags, chunk, readouts, total))
        (_flow_expert_spec(), 0, (0, 0, 0, 0, 0, 3, 3)),
        (_flow_expert_spec(clean_prefix_steps=2), 2, (0, 2, 2, 2, 2, 5, 5)),
        (_flow_expert_spec(proprio_prefix=prefix), 4, (0, 0, 0, 1, 4, 7, 7)),
        (_flow_expert_spec(clean_prefix_steps=2, proprio_prefix=prefix), 6, (0, 2, 2, 3, 6, 9, 9)),
        (_flow_expert_spec(proprio_prefix=chronological_prefix), 4, (0, 0, 3, 0, 4, 7, 7)),
        (_flow_expert_spec(clean_prefix_steps=2, proprio_prefix=chronological_prefix), 6, (0, 2, 5, 2, 6, 9, 9)),
        (_value_expert_spec(), 0, (0, 0, 0, 0, 0, 3, 4)),
        (readout_only_value, 0, (0, 0, 0, 0, 0, 0, 1)),
    )
    for spec, num_leading_clean_tokens, offsets in cases:
      with self.subTest(offsets=offsets):
        self.assertEqual(spec.num_leading_clean_tokens, num_leading_clean_tokens)
        self.assertEqual(spec.segment_offsets(3), offsets)
        self.assertEqual(spec.tokens_per_candidate_action(3), offsets[-1])


class MoTFlowExpertTests(unittest.TestCase):
  """End-to-end tests for flow velocity, routing, coexistence, and RoPE."""

  @staticmethod
  def _flow_inputs(
      seed: int = 7,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    return _flow_inputs(seed)

  def test_flow_velocity_shape_and_no_readout(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(),))
      (
          observation_latents,
          text_context,
          text_mask,
          video_timesteps,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      output = _call_model(
          model,
          observation_latents,
          None,
          None,
          video_timesteps,
          text_context,
          text_mask,
          flow_expert_inputs={
              "flow": {
                  "noised_input": noised_actions,
                  "diffusion_timestep": diffusion_timesteps,
              }
          },
      )
      action_velocity = output.action_velocity
      self.assertIsNotNone(action_velocity)
      self.assertEqual(action_velocity.shape, noised_actions.shape)
      self.assertTrue(bool(jnp.all(jnp.isfinite(action_velocity))))
      # The velocity head is not zero-initialized, so the expert produces a signal at step zero.
      self.assertTrue(bool(jnp.any(action_velocity != 0.0)))
      self.assertIsNone(output.readout_features)

  def test_flow_runs_only_with_expert_input(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(),))
      observation_latents, text_context, text_mask, video_timesteps, _, _ = self._flow_inputs()
      output = _call_model(
          model,
          observation_latents,
          None,
          None,
          video_timesteps,
          text_context,
          text_mask,
      )
      self.assertIsNone(output.action_velocity)

  def test_flow_inputs_are_validated(self):
    """`flow_expert_inputs` must name known flow experts and carry exactly the expected, correctly shaped fields."""
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(),))
      (
          observation_latents,
          text_context,
          text_mask,
          video_timesteps,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      invalid_inputs_by_error = {
          "unknown flow experts": {"typo": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}},
          "missing=.*diffusion_timestep": {"flow": {"noised_input": noised_actions}},
          "unexpected=.*extra": {
              "flow": {
                  "noised_input": noised_actions,
                  "diffusion_timestep": diffusion_timesteps,
                  "extra": diffusion_timesteps,
              }
          },
          "expected actions with shape": {
              "flow": {"noised_input": noised_actions[..., :-1], "diffusion_timestep": diffusion_timesteps}
          },
          "expected diffusion_timestep with shape": {
              "flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps[:, None]}
          },
      }
      for expected_error, flow_expert_inputs in invalid_inputs_by_error.items():
        with self.subTest(expected_error), self.assertRaisesRegex(ValueError, expected_error):
          _call_model(
              model,
              observation_latents,
              None,
              None,
              video_timesteps,
              text_context,
              text_mask,
              flow_expert_inputs=flow_expert_inputs,
          )

  def test_action_source_flow_expert_requires_matching_clean_actions(self):
    expert = _flow_expert_spec(
        attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action")),
    )
    with _test_mesh_context():
      model = _build_mot_model_with_candidate_action_tokens(experts=(expert,))
      (
          observation_latents,
          text_context,
          text_mask,
          video_timesteps,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      with self.assertRaisesRegex(ValueError, "requires clean actions"):
        _call_model(
            model,
            observation_latents,
            None,
            None,
            video_timesteps,
            text_context,
            text_mask,
            flow_expert_inputs={
                "flow": {
                    "noised_input": noised_actions,
                    "diffusion_timestep": diffusion_timesteps,
                }
            },
        )
      _, clean_actions, _, _, _, _ = _make_inputs(K=2)
      with self.assertRaisesRegex(ValueError, "noised candidate actions"):
        _call_model(
            model,
            observation_latents,
            clean_actions,
            None,
            video_timesteps,
            text_context,
            text_mask,
            flow_expert_inputs={
                "flow": {
                    "noised_input": noised_actions,
                    "diffusion_timestep": diffusion_timesteps,
                }
            },
        )

  def test_experts_follow_the_action_times_in_the_state_cell(self):
    """Expert token `i` sits `i + 1` action steps after the current frame, in the backbone's state cell.

    The flow expert's three actions and the value expert's two leading actions plus its readout take the same times,
    for every candidate.
    """
    num_candidate_actions = 2
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(), _value_expert_spec(action_horizon=2)))
      observation_latents, actions, video_latents, timesteps, text_context, text_mask = _make_inputs(K=num_candidate_actions)
      inputs = model._prepare_inputs(observation_latents, video_latents, timesteps, text_context, text_mask, None)
      flow_state, value_state = model._init_expert_states(
          actions,
          inputs,
          None,
          {"flow": {"noised_input": actions, "diffusion_timestep": jnp.full((actions.shape[0],), 250.0)}},
      )
      # At 4 actions per second, tokens 0, 1 and 2 start 0.25, 0.5 and 0.75 s after the current frame, each spanning
      # one video frame, in the cell just past the 2x2 patch grid.
      patch_grid_height = patch_grid_width = 2
      token_starts = inputs.layout.current_time_seconds + np.tile([0.25, 0.5, 0.75], num_candidate_actions)
      expected = model._rotary(
          model._coords(token_starts, 1.0 / model.frame_rate, row=patch_grid_height, column=patch_grid_width)
      )
    for state in (flow_state, value_state):
      np.testing.assert_allclose(np.asarray(state.rope.cos), np.asarray(expected.cos), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(np.asarray(state.rope.sin), np.asarray(expected.sin), rtol=1e-6, atol=1e-6)

  def test_cached_kv_flow_velocity_matches_full_forward_with_readout_layout(self):
    """The cached main backbone must reproduce the populated forward under `actions_and_readout`.

    `precompute_main_backbone_kv` builds the candidate-action stream empty, while a normal forward
    populates it with action and readout tokens. The two agree because self-attention runs
    `obs -> obs`: value tokens read observation tokens, never the reverse, and cross-attention and
    the MLP are per-token. A flow expert sourcing only `"obs"` therefore cannot observe the
    difference. Without this, a sampler taking the cached path would silently drift from the
    uncached one on any model using this layout.
    """
    # `highest` matmul precision: the two paths group the same arithmetic differently, so XLA:GPU's
    # default TF32 leaves a ~1e-3 relative gap that says nothing about whether they agree.
    with _test_mesh_context(), jax.default_matmul_precision("highest"):
      model = _build_mot_model(experts=(_flow_expert_spec(),), candidate_action_token_layout="actions_and_readout")
      # Make the candidate-action stream non-trivial, so the cached path is compared against a
      # genuinely populated forward rather than one whose action tokens are all zero. This layout
      # embeds through `action_token_embed` and appends `readout_token`, not the `"actions"`
      # layout's `main_backbone_action_token_embed`, which is None here.
      _randomize_action_embedder_output(model, seed=13)
      model.readout_token.value = jax.random.normal(
          jax.random.PRNGKey(17), model.readout_token.value.shape, dtype=model.readout_token.value.dtype
      )
      (
          observation_latents,
          text_context,
          text_mask,
          video_timesteps,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      _, clean_actions, _, _, _, _ = _make_inputs(K=1)
      flow_expert_inputs = {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}}

      full_forward_velocity = _call_model(
          model,
          observation_latents,
          clean_actions,
          None,
          video_timesteps,
          text_context,
          text_mask,
          flow_expert_inputs=flow_expert_inputs,
      ).action_velocity

      prepared_inputs, cached_kv = model.precompute_main_backbone_kv(observation_latents, text_context, text_mask)
      cached_velocity = model.run_flow_expert_from_cached_kv(prepared_inputs, cached_kv, flow_expert_inputs)

    np.testing.assert_allclose(np.asarray(cached_velocity), np.asarray(full_forward_velocity), atol=1e-5, rtol=1e-5)

  def test_cached_kv_flow_velocity_matches_full_forward_with_video_source(self):
    """A flow expert with a `"video"` attention source must sample identically off a cache
    built with `video_latents`, so a sampler can condition on a fixed clip (e.g. an IDM-style
    expert) without re-running the backbone on every denoising step.
    """
    with _test_mesh_context(), jax.default_matmul_precision("highest"):
      model = _build_mot_model(
          experts=(_flow_expert_spec(attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video"))),)
      )
      _randomize_timestep_modulation(model, seed=19)
      (
          observation_latents,
          text_context,
          text_mask,
          _,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      _, _, video, video_timesteps, _, _ = _make_inputs(K=1)
      flow_expert_inputs = {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}}

      full_forward_velocity = _call_model(
          model,
          observation_latents,
          None,
          video,
          video_timesteps,
          text_context,
          text_mask,
          flow_expert_inputs=flow_expert_inputs,
      ).action_velocity

      prepared_inputs, cached_kv = model.precompute_main_backbone_kv(
          observation_latents, text_context, text_mask, video_latents=video, timesteps=video_timesteps
      )
      self.assertIsNotNone(cached_kv[0].k_video)
      tiny_kwargs = _tiny_model_kwargs()
      expected_k_video_shape = (
          video.shape[0],
          tiny_kwargs["num_attention_heads"],
          _num_video_tokens(video),
          tiny_kwargs["attention_head_dim"],
      )
      self.assertEqual(cached_kv[0].k_video.shape, expected_k_video_shape)

      _, cached_kv_zero_timestep = model.precompute_main_backbone_kv(
          observation_latents,
          text_context,
          text_mask,
          video_latents=video,
          timesteps=jnp.zeros_like(video_timesteps),
      )
      self.assertFalse(bool(jnp.allclose(cached_kv_zero_timestep[0].k_video, cached_kv[0].k_video)))

      cached_velocity = model.run_flow_expert_from_cached_kv(prepared_inputs, cached_kv, flow_expert_inputs)

    np.testing.assert_allclose(np.asarray(cached_velocity), np.asarray(full_forward_velocity), atol=1e-5, rtol=1e-5)

  def test_cached_kv_with_video_source_replicates_samples_per_observation(self):
    """`samples_per_observation` must repeat the cached video K/V like every other field."""
    with _test_mesh_context(), jax.default_matmul_precision("highest"):
      model = _build_mot_model(
          experts=(_flow_expert_spec(attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video"))),)
      )
      (
          observation_latents,
          text_context,
          text_mask,
          _,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      _, _, video, video_timesteps, _, _ = _make_inputs(K=1)

      prepared_inputs, cached_kv = model.precompute_main_backbone_kv(
          observation_latents, text_context, text_mask, video_latents=video, timesteps=video_timesteps
      )
      samples_per_observation = 2
      repeated_flow_expert_inputs = {
          "flow": {
              "noised_input": jnp.repeat(noised_actions, samples_per_observation, axis=0),
              "diffusion_timestep": jnp.repeat(diffusion_timesteps, samples_per_observation, axis=0),
          }
      }
      replicated_velocity = model.run_flow_expert_from_cached_kv(
          prepared_inputs,
          cached_kv,
          repeated_flow_expert_inputs,
          samples_per_observation=samples_per_observation,
      )
      single_sample_velocity = model.run_flow_expert_from_cached_kv(
          prepared_inputs,
          cached_kv,
          {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}},
      )

    for replica_index in range(samples_per_observation):
      np.testing.assert_allclose(
          np.asarray(replicated_velocity[replica_index]),
          np.asarray(single_sample_velocity[0]),
          atol=1e-5,
          rtol=1e-5,
      )

  def test_cached_kv_without_video_rejects_video_source_expert(self):
    with _test_mesh_context():
      model = _build_mot_model(
          experts=(_flow_expert_spec(attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video"))),)
      )
      (
          observation_latents,
          text_context,
          text_mask,
          _,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      prepared_inputs, cached_kv = model.precompute_main_backbone_kv(observation_latents, text_context, text_mask)
      with self.assertRaisesRegex(ValueError, "requires video_latents"):
        model.run_flow_expert_from_cached_kv(
            prepared_inputs,
            cached_kv,
            {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}},
        )

  def test_precompute_requires_timesteps_with_video_latents(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(),))
      observation_latents, text_context, text_mask, _, _, _ = self._flow_inputs()
      _, _, video, _, _, _ = _make_inputs(K=1)
      with self.assertRaisesRegex(ValueError, "must be given together"):
        model.precompute_main_backbone_kv(observation_latents, text_context, text_mask, video_latents=video)

  def test_cached_kv_truncated_matches_truncated_full_forward(self):
    """A cache built with `truncate_to_expert_depth=True` must reproduce both the truncated and
    the untruncated full forward: the expert never reads past its own depth either way. A full-depth
    cache deeper than the expert is accepted and gives the same velocity."""
    with _test_mesh_context(), jax.default_matmul_precision("highest"):
      model = _build_mot_model(experts=(_flow_expert_spec(num_layers=1),))
      (
          observation_latents,
          text_context,
          text_mask,
          video_timesteps,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      flow_expert_inputs = {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}}
      untruncated_velocity = _call_model(
          model,
          observation_latents,
          None,
          None,
          video_timesteps,
          text_context,
          text_mask,
          flow_expert_inputs=flow_expert_inputs,
      ).action_velocity
      truncated_velocity = _call_model(
          model,
          observation_latents,
          None,
          None,
          video_timesteps,
          text_context,
          text_mask,
          flow_expert_inputs=flow_expert_inputs,
          truncate_to_expert_depth=True,
      ).action_velocity

      prepared_inputs, cached_kv = model.precompute_main_backbone_kv(
          observation_latents, text_context, text_mask, truncate_to_expert_depth=True
      )
      self.assertEqual(len(cached_kv), 1)
      cached_velocity = model.run_flow_expert_from_cached_kv(prepared_inputs, cached_kv, flow_expert_inputs)

      full_depth_inputs, full_depth_cached_kv = model.precompute_main_backbone_kv(
          observation_latents, text_context, text_mask
      )
      self.assertEqual(len(full_depth_cached_kv), model.num_layers)
      full_depth_cached_velocity = model.run_flow_expert_from_cached_kv(
          full_depth_inputs, full_depth_cached_kv, flow_expert_inputs
      )

    np.testing.assert_allclose(np.asarray(cached_velocity), np.asarray(truncated_velocity), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(cached_velocity), np.asarray(untruncated_velocity), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(full_depth_cached_velocity), np.asarray(untruncated_velocity), atol=1e-5, rtol=1e-5
    )

  def test_cached_kv_truncated_with_video_source_matches_full_forward(self):
    """A flow expert reading `"video"` samples identically from the untruncated forward, the truncated forward
    and a truncated cache: the deeper block it never reaches cannot affect its output."""
    with _test_mesh_context(), jax.default_matmul_precision("highest"):
      model = _build_mot_model(
          experts=(_flow_expert_spec(num_layers=1, attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video"))),)
      )
      (
          observation_latents,
          text_context,
          text_mask,
          _,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      _, _, video, video_timesteps, _, _ = _make_inputs(K=1)
      flow_expert_inputs = {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}}
      full_forward = _call_model(
          model,
          observation_latents,
          None,
          video,
          video_timesteps,
          text_context,
          text_mask,
          flow_expert_inputs=flow_expert_inputs,
      )
      truncated_forward = _call_model(
          model,
          observation_latents,
          None,
          video,
          video_timesteps,
          text_context,
          text_mask,
          flow_expert_inputs=flow_expert_inputs,
          truncate_to_expert_depth=True,
      )

      prepared_inputs, cached_kv = model.precompute_main_backbone_kv(
          observation_latents,
          text_context,
          text_mask,
          video_latents=video,
          timesteps=video_timesteps,
          truncate_to_expert_depth=True,
      )
      self.assertEqual(len(cached_kv), 1)
      self.assertIsNotNone(cached_kv[0].k_video)
      cached_velocity = model.run_flow_expert_from_cached_kv(prepared_inputs, cached_kv, flow_expert_inputs)

    self.assertIsNone(truncated_forward.video_velocity)
    np.testing.assert_array_equal(np.asarray(full_forward.action_velocity), np.asarray(truncated_forward.action_velocity))
    np.testing.assert_allclose(np.asarray(cached_velocity), np.asarray(full_forward.action_velocity), atol=1e-5, rtol=1e-5)

  def test_cached_kv_shallower_than_expert_is_rejected(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(),))
      (
          observation_latents,
          text_context,
          text_mask,
          _,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      flow_expert_inputs = {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}}
      prepared_inputs, cached_kv = model.precompute_main_backbone_kv(
          observation_latents, text_context, text_mask, main_backbone_depth=1
      )
      with self.assertRaisesRegex(ValueError, "rebuild the cache with main_backbone_depth >= 2"):
        model.run_flow_expert_from_cached_kv(prepared_inputs, cached_kv, flow_expert_inputs)

  def test_cached_kv_length_out_of_range_is_rejected(self):
    with _test_mesh_context():
      model = _build_mot_model(experts=(_flow_expert_spec(),))
      (
          observation_latents,
          text_context,
          text_mask,
          _,
          noised_actions,
          diffusion_timesteps,
      ) = self._flow_inputs()
      flow_expert_inputs = {"flow": {"noised_input": noised_actions, "diffusion_timestep": diffusion_timesteps}}
      prepared_inputs, cached_kv = model.precompute_main_backbone_kv(observation_latents, text_context, text_mask)
      with self.assertRaisesRegex(ValueError, "expected between 1 and 2"):
        model.run_flow_expert_from_cached_kv(prepared_inputs, cached_kv + cached_kv, flow_expert_inputs)
      with self.assertRaisesRegex(ValueError, "expected between 1 and 2"):
        model.run_flow_expert_from_cached_kv(prepared_inputs, (), flow_expert_inputs)

  def test_precompute_truncation_requires_flow_expert(self):
    with _test_mesh_context():
      value_only_model = _build_mot_model()
      obs, _, _, _, text, tmask = _make_inputs()
      with self.assertRaisesRegex(ValueError, "requires at least one flow expert"):
        value_only_model.precompute_main_backbone_kv(obs, text, tmask, truncate_to_expert_depth=True)

      flow_model = _build_mot_model(experts=(_flow_expert_spec(),))
      with self.assertRaisesRegex(ValueError, "not both"):
        flow_model.precompute_main_backbone_kv(obs, text, tmask, main_backbone_depth=1, truncate_to_expert_depth=True)


class MoTReadoutFreeExpertCheckpointTests(unittest.TestCase):
  """Experts carry only the modules their spec needs, so the state has no zero-sized checkpoint leaves."""

  def test_no_zero_size_leaf_blocks_checkpoint(self):
    """The factory builds a value expert for the clean spec and a flow expert for the AdaLN spec. The clean
    expert has readout modules and no AdaLN modulation; the readout-free flow expert has modulation and no
    readout fields. Orbax-compatible model state contains no zero-sized array leaves."""
    with _test_mesh_context():
      model = _build_mot_model(experts=(_value_expert_spec(), _flow_expert_spec()))
    self.assertEqual(len(model.mot_experts), 2)
    value_expert = next(expert for expert in model.mot_experts if isinstance(expert, MoTValueExpert))
    flow_expert = next(expert for expert in model.mot_experts if isinstance(expert, MoTFlowExpert))
    self.assertIsNotNone(value_expert.readout_tokens)
    self.assertIsNotNone(value_expert.readout_norm)
    self.assertIsNone(value_expert.modulation_table)
    self.assertIsNone(value_expert.modulation_for_layer(0, None))
    self.assertIsNone(flow_expert.readout_tokens)
    self.assertIsNone(flow_expert.readout_norm)
    self.assertIsNotNone(flow_expert.modulation_table)
    _, model_state = nnx.split(model)
    zero_size_paths = [
        jax.tree_util.keystr(path)
        for path, leaf in jax.tree_util.tree_flatten_with_path(model_state)[0]
        if jnp.size(leaf) == 0
    ]
    self.assertEqual(zero_size_paths, [], f"zero-size leaves would block orbax save: {zero_size_paths}")



class MainBackboneInitTests(unittest.TestCase):

  def test_action_tokens_zero_at_init(self):
    """Candidate-action and readout tokens enter the first block as zeros."""
    with _test_mesh_context():
      model = _build_model()
      rngs = nnx.Rngs(jax.random.PRNGKey(7))
      actions = jax.random.normal(rngs.params(), (1, 2, model.action_horizon, model.action_dim))
      tokens = model.action_token_embed(actions.astype(jnp.float32))
      np.testing.assert_array_equal(np.asarray(tokens), np.zeros_like(np.asarray(tokens)))
      np.testing.assert_array_equal(
          np.asarray(model.readout_token.value),
          np.zeros_like(np.asarray(model.readout_token.value)),
      )

  def test_recompute_ffn_last_blocks_must_fit_the_depth(self):
    with self.assertRaisesRegex(ValueError, "recompute_ffn_last_blocks"):
      _build_model(recompute_ffn_last_blocks=3)


class MainBackboneDepthTests(unittest.TestCase):
  """Validation and prefix-caching behavior for `main_backbone_depth`."""

  def test_main_backbone_depth_out_of_range(self):
    with _test_mesh_context():
      model = _build_model(candidate_action_token_layout="none")
      obs, _, video, t, text, tmask = _make_inputs()
      for out_of_range_depth in (0, 3):
        with self.assertRaisesRegex(ValueError, r"must be in \[1, 2\]"):
          _call_model(model, obs, None, video, t, text, tmask, main_backbone_depth=out_of_range_depth)
      with self.assertRaises(TypeError):
        _call_model(model, obs, None, video, t, text, tmask, main_backbone_depth=True)

  def test_precompute_main_backbone_depth_caches_prefix(self):
    with _test_mesh_context():
      model = _build_model(candidate_action_token_layout="none")
      obs, _, _, _, text, tmask = _make_inputs()
      _, cached_kv = model.precompute_main_backbone_kv(obs, text, tmask, main_backbone_depth=1)
      self.assertEqual(len(cached_kv), 1)
      with self.assertRaises(ValueError):
        model.precompute_main_backbone_kv(obs, text, tmask, main_backbone_depth=0)


class CandidateActionAttentionPathTests(unittest.TestCase):
  """Candidate-action attention stays on the dense path even when the model runs
  memory-efficient attention elsewhere, so its backward stays finite as the
  observation history (and with it the shared source K/V) grows."""

  HEADS = 2
  HEAD_DIM = 12

  def _attention_op(self, *, memory_efficient):
    return NNXAttentionOp(
        mesh=None,
        attention_kernel="dot_product",
        scale=self.HEAD_DIM**-0.5,
        heads=self.HEADS,
        dim_head=self.HEAD_DIM,
        use_memory_efficient_attention=memory_efficient,
        split_head_dim=False,
        float32_qk_product=False,
    )

  def _candidate_attention(
      self, attention_op, num_shared_source_tokens, num_candidate_actions=2, tokens_per_candidate_action=3
  ):
    query_rng, key_rng, value_rng, shared_key_rng, shared_value_rng = jax.random.split(jax.random.PRNGKey(3), 5)
    token_shape = (1, self.HEADS, num_candidate_actions * tokens_per_candidate_action, self.HEAD_DIM)
    shared_shape = (1, self.HEADS, num_shared_source_tokens, self.HEAD_DIM)
    return apply_candidate_action_attention(
        attention_op,
        jax.random.normal(query_rng, token_shape),
        jax.random.normal(key_rng, token_shape),
        jax.random.normal(value_rng, token_shape),
        num_candidate_actions=num_candidate_actions,
        shared_source_kv=AttentionKV(
            key=jax.random.normal(shared_key_rng, shared_shape), value=jax.random.normal(shared_value_rng, shared_shape)
        ),
    )

  def test_candidate_action_attention_requests_the_dense_path(self):
    # The memory-efficient backward went non-finite at around 750 shared source keys; the dense request does not
    # depend on the key length, so one long-key case suffices.
    num_shared_source_tokens = 1200
    with _test_mesh_context():
      memory_efficient_op = self._attention_op(memory_efficient=True)
      with mock.patch.object(memory_efficient_op, "apply_attention", wraps=memory_efficient_op.apply_attention) as apply:
        memory_efficient_output = self._candidate_attention(memory_efficient_op, num_shared_source_tokens)
      apply.assert_called_once()
      self.assertTrue(apply.call_args.kwargs["force_dense"])
      dense_output = self._candidate_attention(self._attention_op(memory_efficient=False), num_shared_source_tokens)
    np.testing.assert_array_equal(np.asarray(memory_efficient_output), np.asarray(dense_output))

  def test_training_mode_reaches_backbone_and_expert_candidate_attention(self):
    apply = NNXAttentionOp.apply_attention
    calls = []

    def record(op, *args, **kwargs):
      if kwargs.get("force_dense") and kwargs.get("attention_mask") is not None:
        calls.append((op.float32_masked_attention, kwargs.get("deterministic", True)))
      return apply(op, *args, **kwargs)

    with _test_mesh_context(), mock.patch.object(NNXAttentionOp, "apply_attention", record):
      model = _build_mot_model_with_candidate_action_tokens(num_layers=1)
      inputs = _make_inputs()
      keep = jnp.array([[True, False, True, True]])
      for deterministic in (False, True):
        calls.clear()
        _call_model(model, *inputs, observation_key_keep=keep, deterministic=deterministic)
        # Only the expert opts into float32 masked attention.
        self.assertCountEqual(calls, [(False, deterministic), (True, deterministic)])

  def test_long_masked_expert_attention_matches_float32_only_in_training(self):
    rng = np.random.default_rng(3)
    shared = 1200
    query = jnp.asarray(3 * rng.normal(size=(1, self.HEADS, 3, self.HEAD_DIM)), dtype=jnp.bfloat16)
    kv_shape = (1, self.HEADS, shared + 3, self.HEAD_DIM)
    key = jnp.asarray(3 * rng.normal(size=kv_shape), dtype=jnp.bfloat16)
    value = jnp.asarray(rng.normal(size=kv_shape), dtype=jnp.bfloat16)
    keep = jnp.arange(shared)[None, :] % 3 != 0
    mask = jnp.concatenate([keep, jnp.ones((1, 3), dtype=bool)], axis=1)
    op = ExpertAttention(
        rngs=nnx.Rngs(0),
        query_dim=16,
        heads=self.HEADS,
        dim_head=self.HEAD_DIM,
        attention_kernel="dot_product",
        use_memory_efficient_attention=True,
        dtype=jnp.bfloat16,
    ).attention_op

    def candidate(q, k, v, *, masked=True, deterministic=False):
      return apply_candidate_action_attention(
          op,
          q,
          k[:, :, shared:],
          v[:, :, shared:],
          num_candidate_actions=1,
          shared_source_kv=AttentionKV(k[:, :, :shared], v[:, :, :shared]),
          shared_key_mask=keep if masked else None,
          deterministic=deterministic,
      )

    def reference(q, k, v):
      scores = jnp.einsum("bhqd,bhkd->bhqk", q, k) * self.HEAD_DIM**-0.5
      probs = jax.nn.softmax(jnp.where(mask[:, None, None, :], scores, -jnp.inf), axis=-1)
      return jnp.einsum("bhqk,bhkd->bqhd", probs, v).reshape(1, 3, self.HEADS * self.HEAD_DIM)

    def output_and_grads(attend, q, k, v):
      def loss(q, k, v):
        out = attend(q, k, v)
        return jnp.sum(out.astype(jnp.float32)), out

      (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(q, k, v)
      return (out, *grads)

    with _test_mesh_context():
      inputs = (query, key, value)
      actual = output_and_grads(candidate, *inputs)
      expected = output_and_grads(reference, *(x.astype(jnp.float32) for x in inputs))
      inference = candidate(*inputs, deterministic=True)
      baseline = op.apply_attention(*inputs, attention_mask=mask, force_dense=True)
      np.testing.assert_array_equal(np.asarray(inference), np.asarray(baseline))
      self.assertFalse(bool(jnp.array_equal(actual[0], inference)))
      np.testing.assert_array_equal(
          np.asarray(candidate(*inputs, masked=False)),
          np.asarray(candidate(*inputs, masked=False, deterministic=True)),
      )
    for name, result, target in zip(("output", "d_query", "d_key", "d_value"), actual, expected):
      with self.subTest(name=name):
        self.assertEqual(result.dtype, jnp.bfloat16)
        self.assertTrue(bool(jnp.all(jnp.isfinite(result))))
        self.assertGreater(float(jnp.max(jnp.abs(target))), 0)
        np.testing.assert_allclose(np.asarray(result, dtype=np.float32), np.asarray(target), rtol=2**-7, atol=1e-6)

  def test_value_gradients_are_finite_with_memory_efficient_attention(self):
    """End-to-end: a multi-latent observation history with memory-efficient attention keeps value gradients finite.

    The tiny model cannot reach the key lengths where the memory-efficient backward failed; the dense routing that
    fixed it is pinned by `test_candidate_action_attention_requests_the_dense_path`.
    """
    num_history_latents = 6
    with _test_mesh_context():
      model = _build_model(use_memory_efficient_attention=True)
      _randomize_action_embedder_output(model, seed=num_history_latents)
      obs, actions, _, t, text, tmask = _make_inputs(T_obs=num_history_latents)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def value_loss(trainable_params):
        merged_model = nnx.merge(graphdef, trainable_params, rest)
        output = _call_model(merged_model, obs, actions, None, jnp.zeros_like(t), text, tmask)
        return jnp.sum(output.readout_features**2)

      grads = jax.grad(value_loss)(params)
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]:
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))), msg=jax.tree_util.keystr(path))


if __name__ == "__main__":
  absltest.main()
