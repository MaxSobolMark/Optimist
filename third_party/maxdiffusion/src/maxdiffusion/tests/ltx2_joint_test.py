"""Tests for JointLtxDiT, the LTX-2.5 family of the joint video + action DiT.

Tiny configs on the CPU. The tests cover:

- Native parity: the unstacked text connector equals the native scanned connector, and with no observation latents
  and no candidate actions the joint forward equals the native video-only `LTX2VideoTransformer3DModel` forward with
  the same weights.
- Stream isolation: the video ignores candidate actions without the video-to-action residual, candidate readouts
  ignore the video, its timestep and the other candidates, and the observation proprio token reaches the video.
- Per-latent prompts: one slot equals the single-prompt forward, each latent reads only its own prompt, packing
  matches the unpacked prompts when they fit, and the packing and prompt-limit helpers.
- The cached video and flow-expert paths equal the uncached forward.
- MoT experts run in LTX's attention space with finite gradients, and the experts' linear proprio encoder reaches
  both experts and receives gradients; a flow expert builds the history modules its spec asks for (a clean action
  prefix, proprio-prefix tokens, both or neither); a flow expert's clean prefix hides its padded steps, runs at the
  clean timestep's modulation, and sits at the times of its poses. A flow expert's proprio-prefix tokens (the current
  proprioception and its lags) condition the velocity, hide padded lags, take the clean timestep's modulation alone
  or beside a clean action prefix, sit at the current pose's time and at their lags in the same cell as every other
  token without moving any other, and agree across the full, cached and action-flow-subset paths. With the
  chronological order, the current token follows the lags in position, key mask and embedding, and the chunk velocity
  equals the by-lag velocity of the same tokens.
- Observation and video tokens keep the backbone's pretrained positions whatever other tokens the model carries.
- Backward recomputation, and skipping the last block's observation outputs, leave outputs and gradients unchanged.
- The splash attention kernel, the RoPE kernels and the fused splash self-attention match their dense references
  (in Pallas interpret mode; off TPU without it, the splash setting runs the dense op).
"""

import contextlib
import dataclasses
import functools
import unittest
from unittest import mock

import flax
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.sharding import Mesh
import jax.numpy as jnp
import numpy as np

from ..models.joint.engine import ActionFlowSubset
from ..models.joint.engine import LatentTextSlots
from ..models.joint.experts import ProprioMlpEncoder
from ..models.joint.mot_config import MoTExpertSpec
from ..models.joint.mot_config import MoTNoisedActionTokenInputSpec
from ..models.joint.mot_config import MoTProprioPrefixSpec
from ..models.joint.mot_config import MoTSourceSpec
from ..models.joint.mot_config import MoTSpec
from ..models.joint.mot_config import MoTTimestepConditioningSpec
from ..models.joint.mot_config import MoTVelocityHeadSpec
from ..models.ltx2.attention_ltx2 import apply_split_rotary_emb
from ..models.ltx2.rope_heads_kernel_ltx2 import RopeHeadTables
from ..models.ltx2.rope_heads_kernel_ltx2 import heads_padded
from ..models.ltx2.rope_heads_kernel_ltx2 import norm_rope_heads
from ..models.ltx2.transformer_ltx2 import LTX2VideoTransformer3DModel
from ..models.ltx2.transformer_ltx2 import first_latent_frame_keyframes_mask
from ..models.ltx2.text_encoders.embeddings_connector_ltx2 import Embeddings1DConnector
from ..models.ltx2 import transformer_ltx2_joint
from ..models.ltx2.transformer_ltx2_joint import JointLtxDiT
from ..models.ltx2.transformer_ltx2_joint import LtxTextConnector
from ..models.ltx2.transformer_ltx2_joint import splash_attention

_BATCH_SIZE = 2
_CHANNELS = 8
_HEADS = 2
_HEAD_DIM = 8
_INNER_DIM = _HEADS * _HEAD_DIM
_LATENT_HEIGHT = 2
_LATENT_WIDTH = 3
_TEXT_TOKENS = 5
_FRAME_RATE = 32.0 / 3.0
_ACTION_DIM = 4
_ACTION_HORIZON = 3
_TIMESTEPS = jnp.asarray([300.0, 700.0])
_PROPRIO_DIM = 5


@contextlib.contextmanager
def _cpu_mesh():
  cpu = jax.devices("cpu")[0]
  with jax.default_device(cpu), Mesh(np.asarray([cpu]).reshape(1, 1, 1, 1), ("data", "fsdp", "context", "tensor")):
    with nn_partitioning.axis_rules(()):
      yield


def _joint_kwargs(**overrides):
  kwargs = {
      "action_dim": _ACTION_DIM,
      "action_horizon": _ACTION_HORIZON,
      "frame_rate": _FRAME_RATE,
      "action_steps_per_second": 30.0,
      "in_channels": _CHANNELS,
      "num_attention_heads": _HEADS,
      "attention_head_dim": _HEAD_DIM,
      "cross_attention_dim": _INNER_DIM,
      "num_layers": 2,
      "text_context_length": 8,
      "connector_num_layers": 1,
      "connector_num_attention_heads": _HEADS,
      "connector_attention_head_dim": _HEAD_DIM,
      "connector_num_learnable_registers": 4,
      "connector_rope_base_seq_len": 16,
      "dtype": jnp.float32,
      "weights_dtype": jnp.float32,
  }
  kwargs.update(overrides)
  return kwargs


def _randomize(model: nnx.Module, seed: int) -> None:
  """Replace every parameter with small random values, so zero-initialized modulations take part."""
  state = nnx.state(model, nnx.Param)
  leaves, treedef = jax.tree_util.tree_flatten(state)
  keys = jax.random.split(jax.random.key(seed), len(leaves))
  leaves = [0.2 * jax.random.normal(key, leaf.shape, leaf.dtype) for key, leaf in zip(keys, leaves)]
  nnx.update(model, jax.tree_util.tree_unflatten(treedef, leaves))


def _build_joint(seed: int = 0, **overrides) -> JointLtxDiT:
  model = JointLtxDiT(rngs=nnx.Rngs(jax.random.key(seed)), **_joint_kwargs(**overrides))
  _randomize(model, seed + 100)
  return model


def _make_first_expert_position_sensitive(model: JointLtxDiT) -> None:
  """Sharpen the first expert's attention and widen its velocity head.

  `_randomize` draws the query/key norm scales at about 0.2, so the attention logits are of order 0.04, a key that
  moves in time shifts the softmax by about 1e-3, and the 0.2-scaled output weights damp that shift further. With norm
  scales of 3 the logits are of order one or more, so a moved key changes which keys a query reads, and the larger
  velocity head makes that change large next to float rounding.
  """
  expert = model.mot_experts[0]
  for layer in expert.layers:
    for norm in (layer.self_attn.norm_q, layer.self_attn.norm_k):
      norm.scale.value = jnp.full_like(norm.scale.value, 3.0)
  velocity_head = expert.velocity_heads[0]
  velocity_head.kernel.value = 10.0 * velocity_head.kernel.value


def _latents(seed: int, num_frames: int) -> jax.Array:
  return jax.random.normal(jax.random.key(seed), (_BATCH_SIZE, _CHANNELS, num_frames, _LATENT_HEIGHT, _LATENT_WIDTH))


def _text(seed: int = 3) -> tuple[jax.Array, jax.Array]:
  context = jax.random.normal(jax.random.key(seed), (_BATCH_SIZE, _TEXT_TOKENS, _INNER_DIM))
  mask = jnp.asarray([[True] * _TEXT_TOKENS, [True] * (_TEXT_TOKENS - 2) + [False] * 2])
  return context, mask


def _actions(seed: int, num_candidates: int = 2) -> jax.Array:
  return jax.random.normal(jax.random.key(seed), (_BATCH_SIZE, num_candidates, _ACTION_HORIZON, _ACTION_DIM))


class NativeParityTests(unittest.TestCase):

  def test_text_connector_matches_native_connector(self):
    with _cpu_mesh():
      native = Embeddings1DConnector(
          input_dim=_INNER_DIM,
          heads=_HEADS,
          head_dim=_HEAD_DIM,
          layers=2,
          num_learnable_registers=4,
          rope_type="split",
          base_seq_len=16,
          attention_kernel="dot_product",
          rngs=nnx.Rngs(0),
          gated_attn=True,
      )
      _randomize(native, 3)
      connector = LtxTextConnector(
          dim=_INNER_DIM,
          heads=_HEADS,
          head_dim=_HEAD_DIM,
          layers=2,
          num_learnable_registers=4,
          theta=10000.0,
          base_seq_len=16,
          double_precision=True,
          mesh=None,
          rngs=nnx.Rngs(1),
      )
      native_params = nnx.state(native, nnx.Param).to_pure_dict()
      stacked = native_params.pop("stacked_blocks")
      native_params["blocks"] = {layer: jax.tree.map(lambda x, layer=layer: x[layer], stacked) for layer in range(2)}
      state = nnx.state(connector, nnx.Param)
      state.replace_by_pure_dict(native_params)
      nnx.update(connector, state)
      features = jax.random.normal(jax.random.key(4), (_BATCH_SIZE, 8, _INNER_DIM))
      mask = jnp.arange(8)[None, :] < jnp.asarray([[3], [8]])
      expected, expected_mask = native(features, mask)
      actual, actual_mask = connector(features, mask)
    np.testing.assert_array_equal(np.asarray(actual_mask), np.asarray(expected_mask))
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)

  def test_matches_native_video_only_forward_without_observations(self):
    with _cpu_mesh():
      native = LTX2VideoTransformer3DModel(
          rngs=nnx.Rngs(jax.random.key(0)),
          in_channels=_CHANNELS,
          out_channels=_CHANNELS,
          num_attention_heads=_HEADS,
          attention_head_dim=_HEAD_DIM,
          cross_attention_dim=_INNER_DIM,
          num_layers=2,
          activation_fn="gelu",
          gated_attn=True,
          cross_attn_mod=True,
          use_prompt_embeddings=False,
          use_keyframes_abs_pos_embedding=True,
          ff_bias=False,
          rope_type="split",
          scan_layers=False,
          video_only=True,
          attention_kernel="dot_product",
      )
      _randomize(native, 1)
      joint = JointLtxDiT(
          rngs=nnx.Rngs(jax.random.key(0)),
          **_joint_kwargs(candidate_action_token_layout="none", keyframe_marker="first_latent"),
      )
      native_params = nnx.state(native, nnx.Param).to_pure_dict()
      joint_params = nnx.state(joint, nnx.Param).to_pure_dict()
      native_params["blocks"] = native_params.pop("transformer_blocks")
      native_params["text_connector"] = joint_params["text_connector"]
      flat_joint = flax.traverse_util.flatten_dict(joint_params)
      flat_native = flax.traverse_util.flatten_dict(native_params)
      self.assertEqual(set(flat_joint), set(flat_native))
      joint_state = nnx.state(joint, nnx.Param)
      joint_state.replace_by_pure_dict(native_params)
      nnx.update(joint, joint_state)

      num_frames = 3
      video = _latents(1, num_frames)
      context, mask = _text()
      # The native transformer reads the connector's output, as the LTX-2.5 pipeline feeds it.
      connected_context = joint._connect_text(context, mask)
      packed = jnp.transpose(video, (0, 2, 3, 4, 1)).reshape(
          _BATCH_SIZE, num_frames * _LATENT_HEIGHT * _LATENT_WIDTH, _CHANNELS
      )
      native_output, _ = native(
          hidden_states=packed,
          audio_hidden_states=None,
          encoder_hidden_states=connected_context,
          audio_encoder_hidden_states=None,
          timestep=_TIMESTEPS,
          sigma=_TIMESTEPS,
          encoder_attention_mask=None,
          num_frames=num_frames,
          height=_LATENT_HEIGHT,
          width=_LATENT_WIDTH,
          fps=_FRAME_RATE,
          return_dict=False,
          video_keyframes_mask=first_latent_frame_keyframes_mask(
              _BATCH_SIZE, packed.shape[1], _LATENT_HEIGHT, _LATENT_WIDTH, 1, 1
          ),
      )
      joint_output = joint(
          observation_latents=_latents(2, 0),
          actions=None,
          video_latents=video,
          timesteps=_TIMESTEPS,
          cross_attn_context=context,
          cross_attn_mask=mask,
      ).video_velocity
    expected = jnp.transpose(
        native_output.reshape(_BATCH_SIZE, num_frames, _LATENT_HEIGHT, _LATENT_WIDTH, _CHANNELS), (0, 4, 1, 2, 3)
    )
    np.testing.assert_allclose(np.asarray(joint_output), np.asarray(expected), rtol=2e-5, atol=2e-5)


class StreamIsolationTests(unittest.TestCase):

  def _forward(self, model, observation, actions, video, timesteps=_TIMESTEPS, **kwargs):
    context, mask = _text()
    return model(
        observation_latents=observation,
        actions=actions,
        video_latents=video,
        timesteps=timesteps,
        cross_attn_context=context,
        cross_attn_mask=mask,
        **kwargs,
    )

  def test_video_ignores_candidate_actions(self):
    with _cpu_mesh():
      model = _build_joint()
      output = self._forward(model, _latents(1, 2), _actions(2), _latents(3, 3))
      second = self._forward(model, _latents(1, 2), _actions(9), _latents(3, 3)).video_velocity
    first = output.video_velocity
    self.assertEqual(first.shape, (_BATCH_SIZE, _CHANNELS, 3, _LATENT_HEIGHT, _LATENT_WIDTH))
    self.assertEqual(output.readout_features.shape, (_BATCH_SIZE, 2, _INNER_DIM))
    self.assertTrue(bool(jnp.all(jnp.isfinite(first))))
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))

  def test_readout_ignores_video_and_its_timestep(self):
    with _cpu_mesh():
      model = _build_joint()
      first = self._forward(model, _latents(1, 2), _actions(2), _latents(3, 3)).readout_features
      second = self._forward(model, _latents(1, 2), _actions(2), _latents(4, 3), timesteps=_TIMESTEPS / 2).readout_features
      value_only = self._forward(model, _latents(1, 2), _actions(2), None).readout_features
    np.testing.assert_allclose(np.asarray(first), np.asarray(second), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(first), np.asarray(value_only), rtol=1e-6, atol=1e-6)

  def test_candidate_permutation_permutes_readouts(self):
    with _cpu_mesh():
      model = _build_joint()
      actions = _actions(2, num_candidates=3)
      permutation = jnp.asarray([2, 0, 1])
      readouts = self._forward(model, _latents(1, 2), actions, _latents(3, 3)).readout_features
      permuted = self._forward(model, _latents(1, 2), actions[:, permutation], _latents(3, 3)).readout_features
    np.testing.assert_allclose(np.asarray(readouts[:, permutation]), np.asarray(permuted), rtol=1e-5, atol=1e-6)

  def test_observation_proprio_token_conditions_the_video(self):
    with _cpu_mesh():
      model = _build_joint(proprio_dim=5, proprio_conditioning="observation_token")
      proprio = jax.random.normal(jax.random.key(8), (_BATCH_SIZE, 5))
      first = self._forward(model, _latents(1, 2), _actions(2), _latents(3, 3), proprio=proprio).video_velocity
      second = self._forward(model, _latents(1, 2), _actions(2), _latents(3, 3), proprio=proprio + 1).video_velocity
    self.assertFalse(bool(jnp.allclose(first, second)))

  def test_proprio_and_candidate_actions_form_one_pose_sequence_in_the_state_cell(self):
    """Proprio holds the current pose, at `t_now`, and action token `i` the pose `i + 1` action steps later.

    Each spans one frame of the video grid, as a video frame of that moment does, in the state cell just below and
    right of the image.
    """
    with _cpu_mesh():
      model = _build_joint(proprio_dim=5, proprio_conditioning="observation_token")
      context, mask = _text()
      observation = _latents(1, 2)
      proprio = jax.random.normal(jax.random.key(8), (_BATCH_SIZE, 5))
      inputs = model._prepare_inputs(observation, _latents(3, 3), _TIMESTEPS, context, mask, proprio)
      num_observation_patch_tokens = observation.shape[2] * _LATENT_HEIGHT * _LATENT_WIDTH
      proprio_position = inputs.positions.slice_tokens(num_observation_patch_tokens, num_observation_patch_tokens + 1)
      num_action_tokens = _ACTION_HORIZON + 1
      action_positions = model._candidate_action_positions(inputs.layout, tokens_per_candidate_action=num_action_tokens)
      start_seconds = inputs.layout.current_time_seconds + jnp.arange(num_action_tokens + 1) / 30.0
      expected = model._rotary(model._coords(start_seconds, 1.0 / _FRAME_RATE, row=_LATENT_HEIGHT, column=_LATENT_WIDTH))
    expected_proprio, expected_actions = expected.slice_tokens(0, 1), expected.slice_tokens(1, num_action_tokens + 1)
    for actual, wanted in ((proprio_position, expected_proprio), (action_positions, expected_actions)):
      np.testing.assert_allclose(np.asarray(actual.cos), np.asarray(wanted.cos), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(np.asarray(actual.sin), np.asarray(wanted.sin), rtol=1e-6, atol=1e-6)

  def test_a_token_at_the_current_frame_has_that_frames_time_interval(self):
    """With one observation latent the current frame is pixel frame 0, which that latent alone covers natively."""
    with _cpu_mesh():
      model = _build_joint(proprio_dim=5, proprio_conditioning="observation_token")
      layout = model._prepare_inputs(_latents(1, 1), None, _TIMESTEPS, *_text(), None).layout
      with mock.patch.object(JointLtxDiT, "_rotary", lambda _, coords: coords):
        proprio_coords = model._proprio_positions(layout)
      native_coords = model.rope.prepare_video_coords(1, 1, _LATENT_HEIGHT, _LATENT_WIDTH, fps=_FRAME_RATE)
    np.testing.assert_allclose(np.asarray(proprio_coords[0, 0, 0]), np.asarray(native_coords[0, 0, 0]), rtol=1e-6)

class PerLatentTextTests(unittest.TestCase):
  """Per-latent prompts: one slot is the single-prompt forward, and each latent reads only its own slot."""

  _NUM_OBS, _NUM_VIDEO = 2, 3

  def _forward(self, model, context, mask, latent_text=None, actions=None):
    return model(
        observation_latents=_latents(1, self._NUM_OBS),
        actions=actions,
        video_latents=_latents(3, self._NUM_VIDEO),
        timesteps=_TIMESTEPS,
        cross_attn_context=context,
        cross_attn_mask=mask,
        proprio=jax.random.normal(jax.random.key(8), (_BATCH_SIZE, 5)),
        latent_text=latent_text,
    )

  def test_one_slot_equals_the_single_prompt_forward(self):
    context, mask = _text()
    latent_text = LatentTextSlots(
        masks=mask[:, None], latent_slots=jnp.zeros((_BATCH_SIZE, self._NUM_OBS + self._NUM_VIDEO), jnp.int32)
    )
    with _cpu_mesh():
      model = _build_joint(proprio_dim=5)
      single = self._forward(model, context, mask, actions=_actions(2))
      per_latent = self._forward(model, context, mask, latent_text, actions=_actions(2))
    np.testing.assert_allclose(
        np.asarray(per_latent.video_velocity), np.asarray(single.video_velocity), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(per_latent.readout_features), np.asarray(single.readout_features), rtol=1e-5, atol=1e-5
    )

  def test_each_latent_reads_only_its_own_prompt(self):
    """With one block, a video latent's velocity depends on the text only through its own cross-attention."""
    context, _ = _text()
    first_rows = jnp.arange(_TEXT_TOKENS) < 3
    first_mask = jnp.broadcast_to(first_rows, (_BATCH_SIZE, _TEXT_TOKENS))
    second_mask = ~first_mask
    latent_slots = jnp.asarray([[0, 0, 0, 1, 1], [0, 1, 1, 0, 1]], jnp.int32)
    latent_text = LatentTextSlots(masks=jnp.stack([first_mask, second_mask], axis=1), latent_slots=latent_slots)
    with _cpu_mesh():
      model = _build_joint(num_layers=1, proprio_dim=5)
      actions = _actions(2)
      first_prompt = self._forward(model, context, first_mask, actions=actions).video_velocity
      second_prompt = self._forward(model, context, second_mask, actions=actions).video_velocity
      per_latent = self._forward(model, context, first_mask, latent_text, actions=actions).video_velocity
    video_slots = np.asarray(latent_slots[:, self._NUM_OBS :])
    expected = np.where(video_slots[:, None, :, None, None] == 0, np.asarray(first_prompt), np.asarray(second_prompt))
    np.testing.assert_allclose(np.asarray(per_latent), expected, rtol=1e-5, atol=1e-5)

  def test_a_sample_without_proprio_reads_its_text_alone(self):
    """Under `mask_absent_proprio`, a non-finite proprio hides that sample's proprio token: its video is the one a
    forward without proprio gives, while a sample with proprio keeps reading it."""
    context, mask = _text()
    first_mask = jnp.broadcast_to(jnp.arange(_TEXT_TOKENS) < 3, (_BATCH_SIZE, _TEXT_TOKENS))
    latent_slots = jnp.asarray([[0, 0, 0, 1, 1], [0, 1, 1, 0, 1]], jnp.int32)
    latent_text = LatentTextSlots(masks=jnp.stack([first_mask, ~first_mask], axis=1), latent_slots=latent_slots)
    proprio = jax.random.normal(jax.random.key(8), (_BATCH_SIZE, 5))

    def video_velocity(model, proprio, latent_text):
      return model(
          observation_latents=_latents(1, self._NUM_OBS),
          actions=None,
          video_latents=_latents(3, self._NUM_VIDEO),
          timesteps=_TIMESTEPS,
          cross_attn_context=context,
          cross_attn_mask=mask,
          proprio=proprio,
          latent_text=latent_text,
      ).video_velocity

    with _cpu_mesh():
      model = _build_joint(proprio_dim=5, mask_absent_proprio=True, candidate_action_token_layout="none")
      for prompts in (latent_text, None):
        with_proprio = video_velocity(model, proprio, prompts)
        first_absent = video_velocity(model, proprio.at[0, 2].set(jnp.nan), prompts)
        without_proprio = video_velocity(model, None, prompts)
        self.assertTrue(bool(jnp.all(jnp.isfinite(first_absent))))
        np.testing.assert_allclose(np.asarray(first_absent[0]), np.asarray(without_proprio[0]), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(first_absent[1]), np.asarray(with_proprio[1]), rtol=1e-5, atol=1e-5)
        self.assertFalse(bool(jnp.allclose(with_proprio[0], without_proprio[0], rtol=1e-3, atol=1e-3)))

  def test_mask_absent_proprio_needs_a_cross_attention_proprio_token(self):
    with self.assertRaisesRegex(ValueError, "needs a proprio token"):
      _build_joint(mask_absent_proprio=True)

  def test_mask_absent_proprio_rejects_experts_that_read_the_backbone_proprio(self):
    with self.assertRaisesRegex(ValueError, "expert_proprio_dim"):
      _build_joint(proprio_dim=5, mask_absent_proprio=True, mot_config=MoTSpec(experts=(_flow_expert_spec(),)))

  def test_packed_prompts_equal_unpacked_ones_when_they_fit(self):
    context, _ = _text()
    first_mask = jnp.broadcast_to(jnp.arange(_TEXT_TOKENS) < 3, (_BATCH_SIZE, _TEXT_TOKENS))
    latent_text = LatentTextSlots(
        masks=jnp.stack([first_mask, ~first_mask], axis=1),
        latent_slots=jnp.asarray([[1, 0, 0, 1, 1], [0, 0, 1, 1, 0]], jnp.int32),
    )
    with _cpu_mesh():
      unpacked = self._forward(_build_joint(proprio_dim=5), context, first_mask, latent_text, actions=_actions(2))
      packed = self._forward(
          _build_joint(
              proprio_dim=5,
              latent_text_group_size=2,
              latent_text_connector_capacity=4,
              latent_text_observation_capacity=3,
              latent_text_video_capacity=4,
          ),
          context,
          first_mask,
          latent_text,
          actions=_actions(2),
      )
    np.testing.assert_allclose(np.asarray(packed.video_velocity), np.asarray(unpacked.video_velocity), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(packed.readout_features), np.asarray(unpacked.readout_features), rtol=1e-5, atol=1e-5
    )

  def test_per_sample_packing_ignores_the_training_groups(self):
    """Sampling rows need not fill a training group; packed on their own they read the same prompts."""
    context, _ = _text()
    first_mask = jnp.broadcast_to(jnp.arange(_TEXT_TOKENS) < 3, (_BATCH_SIZE, _TEXT_TOKENS))
    masks = jnp.stack([first_mask, ~first_mask], axis=1)
    latent_slots = jnp.asarray([[1, 0, 0, 1, 1], [0, 0, 1, 1, 0]], jnp.int32)
    with _cpu_mesh():
      unpacked = self._forward(
          _build_joint(proprio_dim=5), context, first_mask, LatentTextSlots(masks, latent_slots), actions=_actions(2)
      )
      # Training groups of twice the batch, which a forward of this batch cannot fill.
      grouped_model = _build_joint(
          proprio_dim=5,
          latent_text_group_size=2 * _BATCH_SIZE,
          latent_text_connector_capacity=2 * _BATCH_SIZE,
          latent_text_observation_capacity=2 * _BATCH_SIZE,
          latent_text_video_capacity=2 * _BATCH_SIZE,
      )
      per_sample = self._forward(
          grouped_model, context, first_mask, LatentTextSlots(masks, latent_slots, per_sample=True), actions=_actions(2)
      )
      with self.assertRaisesRegex(ValueError, "does not split into per-latent prompt groups"):
        self._forward(grouped_model, context, first_mask, LatentTextSlots(masks, latent_slots), actions=_actions(2))
    np.testing.assert_allclose(
        np.asarray(per_sample.video_velocity), np.asarray(unpacked.video_velocity), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(per_sample.readout_features), np.asarray(unpacked.readout_features), rtol=1e-5, atol=1e-5
    )

  def test_without_history_prompts_history_latents_read_the_current_frames_prompt(self):
    context, _ = _text()
    first_mask = jnp.broadcast_to(jnp.arange(_TEXT_TOKENS) < 3, (_BATCH_SIZE, _TEXT_TOKENS))
    masks = jnp.stack([first_mask, ~first_mask], axis=1)
    latent_slots = jnp.asarray([[1, 0, 0, 1, 1], [0, 1, 1, 0, 0]], jnp.int32)
    current_frame_slot = latent_slots[:, self._NUM_OBS - 1 : self._NUM_OBS]
    history_from_current_frame = latent_slots.at[:, : self._NUM_OBS].set(current_frame_slot)
    with _cpu_mesh():
      expected = self._forward(
          _build_joint(proprio_dim=5),
          context,
          first_mask,
          LatentTextSlots(masks=masks, latent_slots=history_from_current_frame),
          actions=_actions(2),
      )
      without_history = self._forward(
          _build_joint(
              proprio_dim=5,
              latent_text_group_size=2,
              latent_text_connector_capacity=4,
              latent_text_video_capacity=4,
              latent_text_history_prompts=False,
          ),
          context,
          first_mask,
          LatentTextSlots(masks=masks, latent_slots=latent_slots),
          actions=_actions(2),
      )
    np.testing.assert_allclose(
        np.asarray(without_history.video_velocity), np.asarray(expected.video_velocity), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(without_history.readout_features), np.asarray(expected.readout_features), rtol=1e-5, atol=1e-5
    )

class LatentPromptPackingTests(unittest.TestCase):

  def test_every_sample_keeps_its_lowest_used_slot_and_overflow_reads_the_previous_latent(self):
    # Two groups of two samples, three slots each, three packed prompts per group.
    latent_slots = jnp.asarray([[0, 1, 2], [1, 1, 1], [2, 0, 0], [0, 0, 0]], jnp.int32)
    owner_entries, latent_slot = transformer_ltx2_joint._pack_latent_prompts(
        latent_slots, num_slots=3, group_size=2, capacity=3
    )
    # Group 0 packs sample 0's slot 0, sample 1's slot 1, then sample 0's slot 1; sample 0's slot 2 overflows.
    np.testing.assert_array_equal(np.asarray(owner_entries[0]), [0, 4, 1])
    np.testing.assert_array_equal(np.asarray(latent_slot[:2]), [[0, 2, 2], [1, 1, 1]])
    # Group 1 packs sample 0's slot 0 first (its lowest-numbered used slot), sample 1's slot 0, then sample 0's slot 2.
    np.testing.assert_array_equal(np.asarray(owner_entries[1]), [0, 3, 2])
    np.testing.assert_array_equal(np.asarray(latent_slot[2:]), [[2, 0, 0], [1, 1, 1]])

  def test_a_third_distinct_prompt_reads_the_previous_latents(self):
    latent_slot = jnp.asarray([[3, 3, 5, 7, 5], [1, 2, 1, 2, 4]], jnp.int32)
    limited = transformer_ltx2_joint._limit_distinct_prompts(latent_slot, 2)
    np.testing.assert_array_equal(np.asarray(limited), [[3, 3, 5, 5, 5], [1, 2, 1, 2, 2]])

  def test_capacity_below_the_group_size_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "cannot give each"):
      _build_joint(latent_text_group_size=2, latent_text_video_capacity=1)


class CacheTests(unittest.TestCase):

  def test_cached_video_hidden_matches_the_forward_video_hidden(self):
    with _cpu_mesh():
      model = _build_joint(candidate_action_token_layout="none")
      observation, video = _latents(1, 2), _latents(3, 3)
      context, mask = _text()
      expected = model(
          observation_latents=observation,
          actions=None,
          video_latents=video,
          timesteps=_TIMESTEPS,
          cross_attn_context=context,
          cross_attn_mask=mask,
          return_video_hidden=True,
      ).video_hidden
      cached_inputs, cached_kv = model.precompute_main_backbone_kv(observation, context, mask)
      per_token_timesteps = jnp.broadcast_to(_TIMESTEPS[:, None], (_BATCH_SIZE, 3 * _LATENT_HEIGHT * _LATENT_WIDTH))
      cached = model.video_hidden_from_observation_cache(
          observation, video, per_token_timesteps, context, mask, cached_inputs, cached_kv
      )
    self.assertEqual(cached.shape, expected.shape)
    np.testing.assert_allclose(np.asarray(cached), np.asarray(expected), rtol=1e-5, atol=1e-5)

  def test_an_empty_observation_group_cannot_supply_a_video_batch(self):
    with _cpu_mesh():
      model = _build_joint(candidate_action_token_layout="none")
      observation, video = _latents(1, 2), _latents(3, 3)
      context, mask = _text()
      inputs, kv = model.precompute_main_backbone_kv(observation, context, mask)
      with self.assertRaisesRegex(ValueError, "identical_observation_group_size must be positive"):
        model.video_velocity_from_observation_cache(
            observation, video, _TIMESTEPS[:, None], context, mask, inputs, kv, identical_observation_group_size=0
        )

  def test_cached_video_velocity_matches_forward(self):
    with _cpu_mesh():
      model = _build_joint(candidate_action_token_layout="none")
      observation, video = _latents(1, 2), _latents(3, 3)
      context, mask = _text()
      expected = model(
          observation_latents=observation,
          actions=None,
          video_latents=video,
          timesteps=_TIMESTEPS,
          cross_attn_context=context,
          cross_attn_mask=mask,
      ).video_velocity
      cached_inputs, cached_kv = model.precompute_main_backbone_kv(observation, context, mask)
      per_token_timesteps = jnp.broadcast_to(_TIMESTEPS[:, None], (_BATCH_SIZE, 3 * _LATENT_HEIGHT * _LATENT_WIDTH))
      cached = model.video_velocity_from_observation_cache(
          observation, video, _TIMESTEPS, context, mask, cached_inputs, cached_kv
      )
      grouped_inputs, grouped_kv = model.precompute_main_backbone_kv(observation[:1], context[:1], mask[:1])
      grouped = model.video_velocity_from_observation_cache(
          jnp.repeat(observation[:1], 2, axis=0),
          video,
          per_token_timesteps,
          jnp.repeat(context[:1], 2, axis=0),
          jnp.repeat(mask[:1], 2, axis=0),
          grouped_inputs,
          grouped_kv,
          identical_observation_group_size=2,
      )
      ungrouped_first_row = model(
          observation_latents=jnp.repeat(observation[:1], 2, axis=0),
          actions=None,
          video_latents=video,
          timesteps=_TIMESTEPS,
          cross_attn_context=jnp.repeat(context[:1], 2, axis=0),
          cross_attn_mask=jnp.repeat(mask[:1], 2, axis=0),
      ).video_velocity
    np.testing.assert_allclose(np.asarray(cached), np.asarray(expected), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(grouped), np.asarray(ungrouped_first_row), rtol=1e-5, atol=1e-5)

  def test_cached_prompts_must_cover_the_video_horizon(self):
    with _cpu_mesh():
      model = _build_joint(candidate_action_token_layout="none")
      observation, video = _latents(1, 2), _latents(3, 3)
      context, mask = _text()
      # The 18 video tokens divide evenly into two prompt groups, but each frame has six tokens.
      prompts = LatentTextSlots(
          masks=jnp.stack([mask, mask.at[:, :2].set(False)], axis=1),
          latent_slots=jnp.asarray([[0, 0, 0, 1], [0, 0, 1, 0]], dtype=jnp.int32),
          per_sample=True,
      )
      inputs, kv = model.precompute_main_backbone_kv(observation, context, mask, latent_text=prompts)
      with self.assertRaisesRegex(ValueError, "Cached prompts cover 2 video latents, but the video has 3"):
        model.video_velocity_from_observation_cache(observation, video, _TIMESTEPS[:, None], context, mask, inputs, kv)
      with self.assertRaisesRegex(ValueError, "Cached prompts cover 2 video latents, but the video has 3"):
        model.extend_observation_cache_with_video(inputs, kv, observation, video, _TIMESTEPS, context, mask)

  def test_extended_cache_uses_the_video_prompts_and_keeps_the_current_prompt_for_experts(self):
    with _cpu_mesh():
      model = _build_joint(candidate_action_token_layout="none")
      context, mask = _text()
      observation, context, mask = (jnp.repeat(x[:1], 2, axis=0) for x in (_latents(1, 2), context, mask))
      video = _latents(3, 3)
      # The current frame reads slot 1, the video alternates between the two slots.
      slots = jnp.asarray([[0, 1, 0, 1, 0]], dtype=jnp.int32)
      masks = jnp.stack([mask, mask.at[:, :3].set(False)], axis=1)
      cached_inputs, cached_kv = model.precompute_main_backbone_kv(
          observation[:1], context[:1], mask[:1], latent_text=LatentTextSlots(masks[:1], slots, per_sample=True)
      )
      inputs, extended = model.extend_observation_cache_with_video(
          cached_inputs, cached_kv, observation, video, _TIMESTEPS, context, mask, identical_observation_group_size=2
      )
      expected_inputs, expected_kv = model.precompute_main_backbone_kv(
          observation,
          context,
          mask,
          video_latents=video,
          timesteps=_TIMESTEPS,
          latent_text=LatentTextSlots(masks, jnp.repeat(slots, 2, axis=0), per_sample=True),
      )
    np.testing.assert_allclose(inputs.raw_text_context, expected_inputs.raw_text_context, rtol=1e-5, atol=1e-5)
    for actual, expected in zip(extended, expected_kv, strict=True):
      np.testing.assert_allclose(actual.k_video, expected.k_video, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(actual.v_video, expected.v_video, rtol=1e-5, atol=1e-5)

  def test_cached_video_velocity_with_per_latent_prompts_matches_forward(self):
    """The cache holds the observation latents under their own prompts and the video latents' packed prompts, which
    every cached step reads at its own timestep, also when a cached row serves a group of rows."""
    observation, video = _latents(1, 2), _latents(3, 3)
    context, first_mask = _text()
    second_mask = jnp.arange(_TEXT_TOKENS)[None, :] >= jnp.asarray([[1], [3]])
    latent_slots = jnp.asarray([[1, 0, 0, 1, 1], [0, 1, 1, 0, 1]], jnp.int32)
    latent_text = LatentTextSlots(
        masks=jnp.stack([first_mask, second_mask], axis=1), latent_slots=latent_slots, per_sample=True
    )
    per_token_timesteps = jnp.broadcast_to(_TIMESTEPS[:, None], (_BATCH_SIZE, 3 * _LATENT_HEIGHT * _LATENT_WIDTH))
    first_observation, first_context, first_row_mask = (
        jnp.repeat(leaf[:1], 2, axis=0) for leaf in (observation, context, first_mask)
    )
    first_row_text = LatentTextSlots(
        masks=jnp.repeat(latent_text.masks[:1], 2, axis=0),
        latent_slots=jnp.repeat(latent_slots[:1], 2, axis=0),
        per_sample=True,
    )
    for history_prompts in (True, False):
      with self.subTest(history_prompts=history_prompts), _cpu_mesh():
        model = _build_joint(candidate_action_token_layout="none", latent_text_history_prompts=history_prompts)

        def forward(observation, context, mask, latent_text):
          return model(
              observation_latents=observation,
              actions=None,
              video_latents=video,
              timesteps=_TIMESTEPS,
              cross_attn_context=context,
              cross_attn_mask=mask,
              latent_text=latent_text,
          ).video_velocity

        cached_inputs, cached_kv = model.precompute_main_backbone_kv(
            observation, context, first_mask, latent_text=latent_text
        )
        cached = model.video_velocity_from_observation_cache(
            observation, video, per_token_timesteps, context, first_mask, cached_inputs, cached_kv
        )
        grouped_inputs, grouped_kv = model.precompute_main_backbone_kv(
            observation[:1],
            context[:1],
            first_mask[:1],
            latent_text=LatentTextSlots(masks=latent_text.masks[:1], latent_slots=latent_slots[:1], per_sample=True),
        )
        grouped = model.video_velocity_from_observation_cache(
            first_observation,
            video,
            per_token_timesteps,
            first_context,
            first_row_mask,
            grouped_inputs,
            grouped_kv,
            identical_observation_group_size=2,
        )
        single_prompt_inputs, single_prompt_kv = model.precompute_main_backbone_kv(observation, context, first_mask)
        single_prompt = model.video_velocity_from_observation_cache(
            observation, video, per_token_timesteps, context, first_mask, single_prompt_inputs, single_prompt_kv
        )
        expected = forward(observation, context, first_mask, latent_text)
        np.testing.assert_allclose(np.asarray(cached), np.asarray(expected), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            np.asarray(grouped),
            np.asarray(forward(first_observation, first_context, first_row_mask, first_row_text)),
            rtol=1e-5,
            atol=1e-5,
        )
        self.assertFalse(np.allclose(np.asarray(single_prompt), np.asarray(expected), rtol=1e-3, atol=1e-3))


def _flow_expert_spec() -> MoTExpertSpec:
  return MoTExpertSpec(
      name="flow",
      hidden_dim=16,
      ffn_dim=32,
      token_inputs=(MoTNoisedActionTokenInputSpec(),),
      readouts=(),
      velocity_heads=(MoTVelocityHeadSpec(),),
      modulation="adaln",
      timestep_conditioning=MoTTimestepConditioningSpec(freq_dim=16),
  )


def _value_expert_spec() -> MoTExpertSpec:
  return MoTExpertSpec(name="value", hidden_dim=16, ffn_dim=32)


class ExpertTests(unittest.TestCase):

  def _expert_model(self):
    return _build_joint(mot_config=MoTSpec(experts=(_flow_expert_spec(), _value_expert_spec())))

  def _flow_inputs(self):
    return {
        "flow": {
            "noised_input": _actions(5, num_candidates=1),
            "diffusion_timestep": jnp.asarray([250.0, 600.0]),
        }
    }

  def test_experts_follow_the_action_times_in_the_state_cell(self):
    """Expert token `i` sits at the pose `i + 1` action steps after `t_now`, in the backbone's state cell.

    The flow expert's three actions and the value expert's three actions plus its readout take the candidate actions'
    times, for every candidate.
    """
    num_candidate_actions = 2
    with _cpu_mesh():
      model = self._expert_model()
      context, mask = _text()
      inputs = model._prepare_inputs(_latents(1, 2), _latents(3, 3), _TIMESTEPS, context, mask, None)
      actions = _actions(2, num_candidates=num_candidate_actions)
      flow_state, value_state = model._init_expert_states(
          actions, inputs, None, {"flow": {"noised_input": actions, "diffusion_timestep": jnp.asarray([250.0, 600.0])}}
      )
      expected_by_expert = []
      for num_tokens in (_ACTION_HORIZON, _ACTION_HORIZON + 1):
        start_seconds = inputs.layout.current_time_seconds + jnp.arange(1, num_tokens + 1) / 30.0
        expected_by_expert.append(
            model._rotary(
                model._coords(start_seconds, 1.0 / _FRAME_RATE, row=_LATENT_HEIGHT, column=_LATENT_WIDTH)
            ).tile_tokens(num_candidate_actions)
        )
    for state, expected in zip((flow_state, value_state), expected_by_expert, strict=True):
      np.testing.assert_allclose(np.asarray(state.rope.cos), np.asarray(expected.cos), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(np.asarray(state.rope.sin), np.asarray(expected.sin), rtol=1e-6, atol=1e-6)

  def test_experts_run_with_finite_gradients(self):
    with _cpu_mesh():
      model = self._expert_model()
      context, mask = _text()
      observation, video, actions = _latents(1, 2), _latents(3, 3), _actions(2, num_candidates=1)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss(params):
        merged = nnx.merge(graphdef, params, rest)
        output = merged(
            observation_latents=observation,
            actions=actions,
            video_latents=video,
            timesteps=_TIMESTEPS,
            cross_attn_context=context,
            cross_attn_mask=mask,
            flow_expert_inputs=self._flow_inputs(),
        )
        return (
            jnp.mean(output.video_velocity**2)
            + jnp.mean(output.action_velocity**2)
            + jnp.mean(output.readout_features**2)
        )

      value, grads = jax.value_and_grad(loss)(params)
    self.assertTrue(bool(jnp.isfinite(value)))
    self.assertTrue(all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(grads)))
    expert_grads = jax.tree_util.tree_leaves(grads["mot_experts"])
    self.assertTrue(any(float(jnp.max(jnp.abs(leaf))) > 0 for leaf in expert_grads))

  def test_flow_expert_from_cache_matches_forward(self):
    with _cpu_mesh():
      model = self._expert_model()
      context, mask = _text()
      observation = _latents(1, 2)
      expected = model(
          observation_latents=observation,
          actions=None,
          video_latents=None,
          timesteps=jnp.zeros((_BATCH_SIZE,)),
          cross_attn_context=context,
          cross_attn_mask=mask,
          flow_expert_inputs=self._flow_inputs(),
      ).action_velocity
      inputs, cached_kv = model.precompute_main_backbone_kv(observation, context, mask)
      cached = model.run_flow_expert_from_cached_kv(inputs, cached_kv, self._flow_inputs())
    np.testing.assert_allclose(np.asarray(cached), np.asarray(expected), rtol=1e-5, atol=1e-5)


class ExpertProprioEncoderTests(unittest.TestCase):
  """The experts' vector proprio encoder: a zero-initialized linear layer whose token joins the text context."""

  @staticmethod
  def _proprio_joint_kwargs():
    mot_config = MoTSpec(experts=(_flow_expert_spec(), _value_expert_spec()))
    return _joint_kwargs(mot_config=mot_config, expert_proprio_dim=_PROPRIO_DIM)

  def test_linear_encoder_reaches_both_experts_and_the_token_starts_at_zero(self):
    with _cpu_mesh():
      model = JointLtxDiT(rngs=nnx.Rngs(jax.random.key(0)), **self._proprio_joint_kwargs())
      proprio = jax.random.normal(jax.random.key(1), (_BATCH_SIZE, _PROPRIO_DIM))
      self.assertEqual(len(model.mot_experts), 2)
      for expert in model.mot_experts:
        encoder = expert.proprio_encoder
        self.assertIsInstance(encoder, nnx.Linear)
        self.assertEqual(encoder.kernel.value.shape, (_PROPRIO_DIM, _INNER_DIM))
        np.testing.assert_array_equal(np.asarray(encoder(proprio)), 0.0)

  def test_linear_encoders_receive_gradients_from_both_experts(self):
    with _cpu_mesh():
      model = _build_joint(**self._proprio_joint_kwargs())
      context, mask = _text()
      observation, video, actions = _latents(1, 2), _latents(3, 3), _actions(2, num_candidates=1)
      proprio = jax.random.normal(jax.random.key(9), (_BATCH_SIZE, _PROPRIO_DIM))
      flow_inputs = {
          "flow": {
              "noised_input": _actions(5, num_candidates=1),
              "diffusion_timestep": jnp.asarray([250.0, 600.0]),
              "expert_proprio": proprio,
          }
      }
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss(params):
        output = nnx.merge(graphdef, params, rest)(
            observation_latents=observation,
            actions=actions,
            video_latents=video,
            timesteps=_TIMESTEPS,
            cross_attn_context=context,
            cross_attn_mask=mask,
            flow_expert_inputs=flow_inputs,
            value_expert_proprio=proprio,
        )
        return (
            jnp.mean(output.video_velocity**2)
            + jnp.mean(output.action_velocity**2)
            + jnp.mean(output.readout_features**2)
        )

      grads = flax.traverse_util.flatten_dict(jax.grad(loss)(params).to_pure_dict())
    kernel_grads = {path: grad for path, grad in grads.items() if "proprio_encoder" in path and path[-1] == "kernel"}
    self.assertEqual(len(kernel_grads), 2)
    for path, grad in kernel_grads.items():
      self.assertGreater(float(np.max(np.abs(np.asarray(grad)))), 0.0, path)


_CLEAN_PREFIX_STEPS = 2


def _readout_expert_spec(name: str, *, reads_video: bool, polyak_target_of: str | None = None) -> MoTExpertSpec:
  sources = (MoTSourceSpec(gradient="stop_gradient"),)
  if reads_video:
    sources += (MoTSourceSpec(stream="video", gradient="stop_gradient"),)
  return MoTExpertSpec(
      name=name,
      hidden_dim=16,
      ffn_dim=32,
      attention_sources=sources,
      token_inputs=(),
      polyak_target_of=polyak_target_of,
  )


class ActionFreeValueExpertTests(unittest.TestCase):
  """Readout-only value experts that read no actions: Q over the observation and the video, V over the observation
  alone, and Q's Polyak target."""

  def _model(self, *, randomize: bool = True) -> JointLtxDiT:
    """The Q, V and target-Q model. `_build_joint` randomizes every parameter, the target's too; `randomize=False`
    keeps the constructor's parameters, where the target is still an exact copy of Q."""
    mot_config = MoTSpec(
        experts=(
            _readout_expert_spec("q", reads_video=True),
            _readout_expert_spec("v", reads_video=False),
            _readout_expert_spec("q_target", reads_video=True, polyak_target_of="q"),
        )
    )
    if randomize:
      return _build_joint(mot_config=mot_config)
    return JointLtxDiT(rngs=nnx.Rngs(jax.random.key(0)), **_joint_kwargs(mot_config=mot_config))

  def _forward(self, model, observation, video, value_expert_names):
    context, mask = _text()
    return model(
        observation_latents=observation,
        actions=None,
        video_latents=video,
        timesteps=_TIMESTEPS if video is not None else jnp.zeros((_BATCH_SIZE,)),
        cross_attn_context=context,
        cross_attn_mask=mask,
        value_expert_names=value_expert_names,
        truncate_to_expert_depth=True,
    )

  def test_each_named_expert_returns_its_readout_without_actions(self):
    with _cpu_mesh():
      model = self._model()
      output = self._forward(model, _latents(1, 2), _latents(3, 3), ("q", "v", "q_target"))
    self.assertEqual(sorted(output.expert_readouts), ["q", "q_target", "v"])
    self.assertIsNone(output.readout_features)
    for readout in output.expert_readouts.values():
      self.assertEqual(readout.shape, (_BATCH_SIZE, 1, 16))
      self.assertTrue(bool(jnp.all(jnp.isfinite(readout))))

  def test_only_the_named_experts_run(self):
    with _cpu_mesh():
      model = self._model()
      output = self._forward(model, _latents(1, 2), _latents(3, 3), ("v",))
    self.assertEqual(list(output.expert_readouts), ["v"])
    np.testing.assert_array_equal(np.asarray(output.readout_features), np.asarray(output.expert_readouts["v"]))
    with _cpu_mesh(), self.assertRaisesRegex(ValueError, "unknown value experts"):
      self._forward(model, _latents(1, 2), _latents(3, 3), ("value",))

  def test_the_state_value_is_the_same_with_and_without_the_video(self):
    """The V expert scores a state before its future is known: its readout on a forward that also carries the
    future video equals its readout on the observation alone, whatever the video and its timestep."""
    with _cpu_mesh():
      model = self._model()
      observation = _latents(1, 2)
      with_video = self._forward(model, observation, _latents(3, 3), ("q", "v", "q_target")).expert_readouts
      other_video = self._forward(model, observation, _latents(4, 3), ("q", "v", "q_target")).expert_readouts
      observation_only = self._forward(model, observation, None, ("v",)).expert_readouts
    np.testing.assert_allclose(np.asarray(with_video["v"]), np.asarray(observation_only["v"]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(with_video["v"]), np.asarray(other_video["v"]), rtol=1e-5, atol=1e-5)
    self.assertFalse(np.allclose(np.asarray(with_video["q"]), np.asarray(other_video["q"]), rtol=1e-3, atol=1e-3))

  def test_the_video_expert_cannot_run_without_the_video(self):
    with _cpu_mesh():
      model = self._model()
      with self.assertRaisesRegex(ValueError, "requires video_latents"):
        self._forward(model, _latents(1, 2), None, ("q",))

  def test_the_polyak_target_starts_as_a_copy_and_follows_its_expert(self):
    with _cpu_mesh():
      model = self._model(randomize=False)
      (target_expert,) = model.mot_target_experts
      online_expert = model.mot_experts[0]
      self.assertEqual(online_expert.spec.name, "q")
      online_leaves = jax.tree_util.tree_leaves(nnx.state(online_expert, nnx.Param))
      target_leaves = jax.tree_util.tree_leaves(nnx.state(target_expert, nnx.Param))
      for online, target in zip(online_leaves, target_leaves, strict=True):
        np.testing.assert_array_equal(np.asarray(online), np.asarray(target))

      shifted = jax.tree.map(lambda leaf: leaf + 1.0, nnx.state(online_expert, nnx.Param))
      nnx.update(online_expert, shifted)
      model.polyak_update_target_experts(0.75)
      new_target_leaves = jax.tree_util.tree_leaves(nnx.state(target_expert, nnx.Param))
      for before, after in zip(target_leaves, new_target_leaves, strict=True):
        np.testing.assert_allclose(np.asarray(after), np.asarray(before) + 0.25, rtol=1e-6, atol=1e-6)

  def test_gradients_reach_both_experts_that_train(self):
    with _cpu_mesh():
      model = self._model()
      observation, video = _latents(1, 2), _latents(3, 3)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss(params):
        readouts = self._forward(
            nnx.merge(graphdef, params, rest), observation, video, ("q", "v", "q_target")
        ).expert_readouts
        return jnp.mean(readouts["q"] ** 2) + jnp.mean(readouts["v"] ** 2)

      grads = jax.grad(loss)(params)
    for expert_grads in grads["mot_experts"].values():
      self.assertTrue(any(float(jnp.max(jnp.abs(leaf))) > 0 for leaf in jax.tree_util.tree_leaves(expert_grads)))

  def test_an_expert_that_reads_actions_cannot_run_without_them(self):
    with _cpu_mesh():
      model = _build_joint(mot_config=MoTSpec(experts=(_value_expert_spec(),)))
      context, mask = _text()
      with self.assertRaisesRegex(ValueError, "reads actions"):
        model(
            observation_latents=_latents(1, 2),
            actions=None,
            video_latents=None,
            timesteps=jnp.zeros((_BATCH_SIZE,)),
            cross_attn_context=context,
            cross_attn_mask=mask,
            value_expert_names=("value",),
        )

  def test_the_readout_sits_one_action_step_after_the_current_pose(self):
    """Without action tokens the last action is the one that arrived at the current pose, so the lone readout follows
    it by one step, as it follows the last action of a chunk."""
    start_seconds = []
    original_coords = JointLtxDiT._coords

    def capture_coords(model, start, *args, **kwargs):
      start_seconds.append(np.asarray(start))
      return original_coords(model, start, *args, **kwargs)

    layout = mock.Mock(latent_height=_LATENT_HEIGHT, latent_width=_LATENT_WIDTH, current_time_seconds=1.0)
    with _cpu_mesh(), mock.patch.object(JointLtxDiT, "_coords", capture_coords):
      model = self._model()
      for expert in model.mot_experts:
        segment_offsets = expert.spec.segment_offsets(expert.action_horizon)
        self.assertEqual(segment_offsets.total, 1)
        model._expert_positions(
            layout, segment_offsets=segment_offsets, proprio_prefix=expert.spec.proprio_prefix, num_candidate_actions=1
        )
        np.testing.assert_allclose(start_seconds[-1], [1.0 + 1.0 / 30.0], rtol=1e-6)


class CleanPrefixTests(unittest.TestCase):
  """A flow expert reading a clean prefix of past action steps ahead of its noised chunk."""

  def _model(self):
    flow_spec = dataclasses.replace(_flow_expert_spec(), clean_prefix_steps=_CLEAN_PREFIX_STEPS)
    return _build_joint(mot_config=MoTSpec(experts=(flow_spec,)))

  def _velocity(self, model, clean_prefix, clean_prefix_is_pad):
    context, mask = _text()
    flow_inputs = {
        "flow": {
            "noised_input": _actions(5, num_candidates=1),
            "diffusion_timestep": jnp.asarray([250.0, 600.0]),
            "clean_prefix": clean_prefix,
            "clean_prefix_is_pad": clean_prefix_is_pad,
        }
    }
    return model(
        observation_latents=_latents(1, 2),
        actions=None,
        video_latents=None,
        timesteps=jnp.zeros((_BATCH_SIZE,)),
        cross_attn_context=context,
        cross_attn_mask=mask,
        flow_expert_inputs=flow_inputs,
    ).action_velocity

  def test_velocity_reads_the_visible_prefix_steps_only(self):
    clean_prefix = jax.random.normal(jax.random.key(7), (_BATCH_SIZE, _CLEAN_PREFIX_STEPS, _ACTION_DIM))
    clean_prefix_is_pad = jnp.asarray([[True, False], [False, False]])
    with _cpu_mesh():
      model = self._model()
      velocity = self._velocity(model, clean_prefix, clean_prefix_is_pad)
      padded_step_changed = self._velocity(model, clean_prefix.at[0, 0].add(5.0), clean_prefix_is_pad)
      visible_step_changed = self._velocity(model, clean_prefix.at[0, 1].add(5.0), clean_prefix_is_pad)
    self.assertEqual(velocity.shape, (_BATCH_SIZE, 1, _ACTION_HORIZON, _ACTION_DIM))
    np.testing.assert_allclose(np.asarray(padded_step_changed), np.asarray(velocity), rtol=1e-5, atol=1e-5)
    self.assertGreater(float(jnp.max(jnp.abs(visible_step_changed[0] - velocity[0]))), 1e-4)
    np.testing.assert_allclose(np.asarray(visible_step_changed[1]), np.asarray(velocity[1]), rtol=1e-5, atol=1e-5)

  def test_prefix_tokens_take_the_clean_timestep_modulation(self):
    with _cpu_mesh():
      expert = self._model().mot_experts[0]
      timestep_projection = jax.random.normal(jax.random.key(8), (_BATCH_SIZE, 6, 16))
      clean_projection = expert.clean_prefix_timestep_projection()
      num_candidate_actions = 2
      modulation = expert.modulation_for_layer(0, timestep_projection, clean_projection, num_candidate_actions)
      noised_reference = expert.modulation_for_layer(0, timestep_projection)
      clean_reference = expert.modulation_for_layer(0, jnp.broadcast_to(clean_projection, timestep_projection.shape))
    tokens_per_candidate_action = _CLEAN_PREFIX_STEPS + _ACTION_HORIZON
    is_prefix = np.tile(np.arange(tokens_per_candidate_action) < _CLEAN_PREFIX_STEPS, num_candidate_actions)
    for part, noised_part, clean_part in zip(modulation, noised_reference, clean_reference):
      self.assertEqual(part.shape, (_BATCH_SIZE, num_candidate_actions * tokens_per_candidate_action, 16))
      np.testing.assert_allclose(part[:, is_prefix], np.repeat(clean_part[:, None], is_prefix.sum(), axis=1))
      np.testing.assert_allclose(part[:, ~is_prefix], np.repeat(noised_part[:, None], (~is_prefix).sum(), axis=1))

  def test_prefix_and_chunk_sit_at_the_times_of_their_poses(self):
    """The prefix holds the poses of steps -2 and -1 and the chunk those of steps 1, 2, 3; the current pose is absent."""
    start_seconds = []
    original_coords = JointLtxDiT._coords

    def capture_coords(model, start, *args, **kwargs):
      start_seconds.append(np.asarray(start))
      return original_coords(model, start, *args, **kwargs)

    layout = mock.Mock(latent_height=_LATENT_HEIGHT, latent_width=_LATENT_WIDTH, current_time_seconds=1.0)
    flow_spec = dataclasses.replace(_flow_expert_spec(), clean_prefix_steps=_CLEAN_PREFIX_STEPS)
    with _cpu_mesh(), mock.patch.object(JointLtxDiT, "_coords", capture_coords):
      self._model()._expert_positions(
          layout,
          segment_offsets=flow_spec.segment_offsets(_ACTION_HORIZON),
          proprio_prefix=None,
          num_candidate_actions=1,
      )
    np.testing.assert_allclose(start_seconds[-1], 1.0 + np.asarray([-2, -1, 1, 2, 3]) / 30.0, rtol=1e-6)


_PREFIX_CURRENT_DIM = _PROPRIO_DIM
_PREFIX_LAG_DIM = 3
_PREFIX_LAG_SECONDS = (0.1, 0.2, 0.4)
_PREFIX_ENCODER_HIDDEN_DIM = 12
_PREFIX_TOKENS = 1 + len(_PREFIX_LAG_SECONDS)


def _proprio_prefix_spec(order: str = "by_lag") -> MoTProprioPrefixSpec:
  return MoTProprioPrefixSpec(
      current_dim=_PREFIX_CURRENT_DIM,
      lag_dim=_PREFIX_LAG_DIM,
      lag_seconds=_PREFIX_LAG_SECONDS,
      encoder_hidden_dim=_PREFIX_ENCODER_HIDDEN_DIM,
      order=order,
  )


def _prefix_flow_spec(order: str = "by_lag", **overrides) -> MoTExpertSpec:
  return dataclasses.replace(_flow_expert_spec(), proprio_prefix=_proprio_prefix_spec(order), **overrides)


def _with_flow_inputs(flow_expert_inputs, **updates):
  return {"flow": {**flow_expert_inputs["flow"], **updates}}


def _in_token_order(flow_expert_inputs, order: str):
  """`flow_expert_inputs` of a by-lag spec (lag rows newest first) with its lag rows and pad in the token order of
  `order`; the by-lag inputs come back as they are."""
  if order == "by_lag":
    return flow_expert_inputs
  fields = flow_expert_inputs["flow"]
  return _with_flow_inputs(
      flow_expert_inputs,
      proprio_prefix_lags=fields["proprio_prefix_lags"][:, ::-1],
      proprio_prefix_lags_is_pad=fields["proprio_prefix_lags_is_pad"][:, ::-1],
  )


def _proprio_prefix_flow_fields() -> dict[str, jax.Array]:
  """The three proprio-prefix inputs of a flow expert; the third lag of the first example is padded."""
  current_key, lags_key = jax.random.split(jax.random.key(11))
  lags_shape = (_BATCH_SIZE, len(_PREFIX_LAG_SECONDS), _PREFIX_LAG_DIM)
  return {
      "proprio_prefix_current": jax.random.normal(current_key, (_BATCH_SIZE, _PREFIX_CURRENT_DIM)),
      "proprio_prefix_lags": jax.random.normal(lags_key, lags_shape),
      "proprio_prefix_lags_is_pad": jnp.asarray([[False, False, True], [False, False, False]]),
  }


class ProprioPrefixTests(unittest.TestCase):
  """A flow expert reading its proprioception and its history as clean tokens ahead of its noised chunk."""

  @staticmethod
  def _flow_inputs(num_candidates: int = 1):
    """Flow inputs whose third lag of the first example is padded."""
    return {
        "flow": {
            "noised_input": _actions(5, num_candidates=num_candidates),
            "diffusion_timestep": jnp.asarray([250.0, 600.0]),
            **_proprio_prefix_flow_fields(),
        }
    }

  @staticmethod
  def _model(**spec_overrides) -> JointLtxDiT:
    return _build_joint(mot_config=MoTSpec(experts=(_prefix_flow_spec(**spec_overrides),)))

  @staticmethod
  def _velocity(model, flow_expert_inputs):
    context, mask = _text()
    return model(
        observation_latents=_latents(1, 2),
        actions=None,
        video_latents=None,
        timesteps=jnp.zeros((_BATCH_SIZE,)),
        cross_attn_context=context,
        cross_attn_mask=mask,
        flow_expert_inputs=flow_expert_inputs,
    ).action_velocity

  def test_velocity_reads_unpadded_proprio_and_ignores_padded_lags(self):
    flow_inputs = self._flow_inputs(num_candidates=2)
    lags = flow_inputs["flow"]["proprio_prefix_lags"]
    current = flow_inputs["flow"]["proprio_prefix_current"]
    with _cpu_mesh():
      model = self._model()
      velocity = self._velocity(model, flow_inputs)
      unpadded_lag_changed = self._velocity(
          model, _with_flow_inputs(flow_inputs, proprio_prefix_lags=lags.at[0, 0].add(5.0))
      )
      current_changed = self._velocity(
          model, _with_flow_inputs(flow_inputs, proprio_prefix_current=current.at[0].add(5.0))
      )
      padded_lag_velocities = [
          self._velocity(model, _with_flow_inputs(flow_inputs, proprio_prefix_lags=lags.at[0, 2].set(padded_value)))
          for padded_value in (jnp.nan, jnp.inf, -jnp.inf, 5.0)
      ]
    self.assertEqual(velocity.shape, (_BATCH_SIZE, 2, _ACTION_HORIZON, _ACTION_DIM))
    self.assertTrue(bool(jnp.all(jnp.isfinite(velocity))))
    for padded_lag_velocity in padded_lag_velocities:
      self.assertTrue(bool(jnp.all(jnp.isfinite(padded_lag_velocity))))
      np.testing.assert_array_equal(np.asarray(padded_lag_velocity), np.asarray(velocity))
    for changed in (unpadded_lag_changed, current_changed):
      self.assertGreater(float(jnp.max(jnp.abs(changed[0] - velocity[0]))), 1e-4)
    np.testing.assert_allclose(np.asarray(unpadded_lag_changed[1]), np.asarray(velocity[1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(current_changed[1]), np.asarray(velocity[1]), rtol=1e-5, atol=1e-5)

  def test_runs_alongside_a_long_clean_action_prefix(self):
    num_clean_prefix_steps = 46
    clean_prefix = jax.random.normal(jax.random.key(7), (_BATCH_SIZE, num_clean_prefix_steps, _ACTION_DIM))
    clean_prefix_is_pad = jnp.zeros((_BATCH_SIZE, num_clean_prefix_steps), dtype=bool).at[0, :10].set(True)
    flow_inputs = _with_flow_inputs(
        self._flow_inputs(), clean_prefix=clean_prefix, clean_prefix_is_pad=clean_prefix_is_pad
    )
    with _cpu_mesh():
      model = self._model(clean_prefix_steps=num_clean_prefix_steps)
      velocity = self._velocity(model, flow_inputs)
      padded_step_changed = self._velocity(
          model, _with_flow_inputs(flow_inputs, clean_prefix=clean_prefix.at[0, 3].add(5.0))
      )
      visible_step_changed = self._velocity(
          model, _with_flow_inputs(flow_inputs, clean_prefix=clean_prefix.at[0, 20].add(5.0))
      )
    self.assertEqual(velocity.shape, (_BATCH_SIZE, 1, _ACTION_HORIZON, _ACTION_DIM))
    self.assertTrue(bool(jnp.all(jnp.isfinite(velocity))))
    np.testing.assert_allclose(np.asarray(padded_step_changed), np.asarray(velocity), rtol=1e-5, atol=1e-5)
    self.assertGreater(float(jnp.max(jnp.abs(visible_step_changed[0] - velocity[0]))), 1e-4)

  def test_proprio_tokens_alone_take_the_clean_timestep_and_hide_padded_lags(self):
    flow_inputs = self._flow_inputs(num_candidates=2)
    context, mask = _text()
    with _cpu_mesh():
      model = self._model()
      inputs, _ = model.precompute_main_backbone_kv(_latents(1, 2), context, mask)
      (state,) = model._init_expert_states(None, inputs, None, flow_inputs, None)
      clean_projection = model.mot_experts[0].clean_prefix_timestep_projection()
    tokens_per_candidate = _PREFIX_TOKENS + _ACTION_HORIZON
    self.assertEqual(state.tokens.shape[1], 2 * tokens_per_candidate)
    self.assertEqual(state.rope.cos.shape[2], 2 * tokens_per_candidate)
    np.testing.assert_allclose(np.asarray(state.clean_prefix_timestep_projection), np.asarray(clean_projection))
    # The current token leads, then the lags; the third lag of the first example is the only padded key.
    expected_visible = np.ones((_BATCH_SIZE, 2, tokens_per_candidate), dtype=bool)
    expected_visible[0, :, 1 + 2] = False
    np.testing.assert_array_equal(
        np.asarray(state.own_key_mask), expected_visible.reshape(_BATCH_SIZE, 2 * tokens_per_candidate)
    )

  def test_chronological_proprio_tokens_hide_padded_lag_rows_and_keep_the_current_token_visible(self):
    flow_inputs = self._flow_inputs(num_candidates=2)
    context, mask = _text()
    with _cpu_mesh():
      model = self._model(order="chronological")
      inputs, _ = model.precompute_main_backbone_kv(_latents(1, 2), context, mask)
      (state,) = model._init_expert_states(None, inputs, None, flow_inputs, None)
    tokens_per_candidate = _PREFIX_TOKENS + _ACTION_HORIZON
    self.assertEqual(state.tokens.shape[1], 2 * tokens_per_candidate)
    self.assertEqual(state.rope.cos.shape[2], 2 * tokens_per_candidate)
    # The lag rows lead and the current token follows them; the third lag row of the first example is the only
    # padded key, and it is the third token.
    expected_visible = np.ones((_BATCH_SIZE, 2, tokens_per_candidate), dtype=bool)
    expected_visible[0, :, 2] = False
    np.testing.assert_array_equal(
        np.asarray(state.own_key_mask), expected_visible.reshape(_BATCH_SIZE, 2 * tokens_per_candidate)
    )

  def test_chronological_order_gives_the_by_lag_velocity_for_the_same_tokens(self):
    """Own-group attention has no causal or block structure, and each token's rotary position, clean timestep and
    key-mask entry travel with it, so presenting the lag rows in the token order of each spec gives the same chunk
    velocity up to the order in which the keys are summed. Both models are made sensitive to where a token sits in
    time (a rotary time scale of one second, sharp attention, a wide velocity head), so the same rows presented in the
    other order, which puts every lag at another time, move the velocity by far more than that rounding."""
    flow_inputs = self._flow_inputs(num_candidates=2)
    oldest_first_inputs = _in_token_order(flow_inputs, "chronological")

    def build(order):
      model = _build_joint(mot_config=MoTSpec(experts=(_prefix_flow_spec(order),)), pos_embed_max_pos=1)
      _make_first_expert_position_sensitive(model)
      return model

    with _cpu_mesh():
      by_lag_model = build("by_lag")
      chronological_model = build("chronological")
      by_lag_params = flax.traverse_util.flatten_dict(nnx.state(by_lag_model, nnx.Param).to_pure_dict())
      chronological_params = flax.traverse_util.flatten_dict(nnx.state(chronological_model, nnx.Param).to_pure_dict())
      velocity = self._velocity(by_lag_model, flow_inputs)
      chronological_velocity = self._velocity(chronological_model, oldest_first_inputs)
      unreversed_rows_velocity = self._velocity(chronological_model, flow_inputs)
    self.assertEqual(set(chronological_params), set(by_lag_params))
    for path, value in by_lag_params.items():
      np.testing.assert_array_equal(np.asarray(chronological_params[path]), np.asarray(value), err_msg=str(path))
    self.assertTrue(bool(jnp.all(jnp.isfinite(velocity))))
    agreement_gap = float(jnp.max(jnp.abs(chronological_velocity - velocity)))
    control_gap = float(jnp.max(jnp.abs(unreversed_rows_velocity - velocity)))
    np.testing.assert_allclose(np.asarray(chronological_velocity), np.asarray(velocity), rtol=1e-5, atol=1e-5)
    self.assertGreater(control_gap, 1e-3)
    self.assertGreater(control_gap, 100 * max(agreement_gap, 1e-7))

  def test_chronological_state_is_the_by_lag_state_under_the_token_permutation(self):
    num_candidates = 2
    context, mask = _text()
    for clean_prefix_steps in (0, _CLEAN_PREFIX_STEPS):
      with self.subTest(clean_prefix_steps=clean_prefix_steps):
        flow_inputs = self._flow_inputs(num_candidates=num_candidates)
        if clean_prefix_steps:
          clean_prefix_shape = (_BATCH_SIZE, clean_prefix_steps, _ACTION_DIM)
          flow_inputs = _with_flow_inputs(
              flow_inputs,
              clean_prefix=jax.random.normal(jax.random.key(7), clean_prefix_shape),
              clean_prefix_is_pad=jnp.zeros(clean_prefix_shape[:2], dtype=bool).at[0, 0].set(True),
          )
        states = {}
        with _cpu_mesh():
          for order in ("by_lag", "chronological"):
            model = self._model(order=order, clean_prefix_steps=clean_prefix_steps)
            inputs, _ = model.precompute_main_backbone_kv(_latents(1, 2), context, mask)
            (states[order],) = model._init_expert_states(None, inputs, None, _in_token_order(flow_inputs, order), None)
        tokens_per_candidate = clean_prefix_steps + _PREFIX_TOKENS + _ACTION_HORIZON
        proprio_end = clean_prefix_steps + _PREFIX_TOKENS
        permutation = [
            *range(clean_prefix_steps),
            *range(proprio_end - 1, clean_prefix_steps - 1, -1),
            *range(proprio_end, tokens_per_candidate),
        ]
        token_permutation = [
            candidate * tokens_per_candidate + token for candidate in range(num_candidates) for token in permutation
        ]
        by_lag, chronological = states["by_lag"], states["chronological"]
        np.testing.assert_array_equal(
            np.asarray(chronological.tokens), np.asarray(by_lag.tokens[:, token_permutation])
        )
        np.testing.assert_array_equal(
            np.asarray(chronological.own_key_mask), np.asarray(by_lag.own_key_mask[:, token_permutation])
        )
        for chronological_table, by_lag_table in (
            (chronological.rope.cos, by_lag.rope.cos),
            (chronological.rope.sin, by_lag.rope.sin),
        ):
          np.testing.assert_allclose(
              np.asarray(chronological_table),
              np.asarray(by_lag_table[:, :, token_permutation]),
              rtol=1e-6,
              atol=1e-6,
          )

  def test_chronological_order_ignores_padded_lag_rows(self):
    flow_inputs = self._flow_inputs(num_candidates=2)
    lags = flow_inputs["flow"]["proprio_prefix_lags"][:, ::-1]
    lags_is_pad = flow_inputs["flow"]["proprio_prefix_lags_is_pad"][:, ::-1]
    oldest_first_inputs = _with_flow_inputs(
        flow_inputs, proprio_prefix_lags=lags, proprio_prefix_lags_is_pad=lags_is_pad
    )
    with _cpu_mesh():
      model = self._model(order="chronological")
      velocity = self._velocity(model, oldest_first_inputs)
      padded_row_velocities = [
          self._velocity(model, _with_flow_inputs(oldest_first_inputs, proprio_prefix_lags=lags.at[0, 0].set(value)))
          for value in (jnp.nan, jnp.inf, -jnp.inf, 5.0)
      ]
      unpadded_row_changed = self._velocity(
          model, _with_flow_inputs(oldest_first_inputs, proprio_prefix_lags=lags.at[0, 2].add(5.0))
      )
    self.assertTrue(bool(lags_is_pad[0, 0]) and not bool(lags_is_pad[0, 2]))
    for padded_row_velocity in padded_row_velocities:
      self.assertTrue(bool(jnp.all(jnp.isfinite(padded_row_velocity))))
      np.testing.assert_array_equal(np.asarray(padded_row_velocity), np.asarray(velocity))
    self.assertGreater(float(jnp.max(jnp.abs(unpadded_row_changed[0] - velocity[0]))), 1e-4)

  def test_inputs_are_required_and_vector_proprio_is_rejected(self):
    flow_inputs = self._flow_inputs()
    vector_proprio = jnp.zeros((_BATCH_SIZE, _PROPRIO_DIM))
    with _cpu_mesh():
      model = self._model()
      for field in ("proprio_prefix_current", "proprio_prefix_lags", "proprio_prefix_lags_is_pad"):
        without_field = {"flow": {key: value for key, value in flow_inputs["flow"].items() if key != field}}
        with self.subTest(missing=field), self.assertRaisesRegex(ValueError, f"missing=.*{field}"):
          self._velocity(model, without_field)
      with self.assertRaisesRegex(ValueError, "unexpected=.*expert_proprio"):
        self._velocity(model, _with_flow_inputs(flow_inputs, expert_proprio=vector_proprio))
      too_few_lags = flow_inputs["flow"]["proprio_prefix_lags"][:, :2]
      with self.assertRaisesRegex(ValueError, "expected proprio_prefix_lags with shape"):
        self._velocity(model, _with_flow_inputs(flow_inputs, proprio_prefix_lags=too_few_lags))
      integer_pad = flow_inputs["flow"]["proprio_prefix_lags_is_pad"].astype(jnp.int32)
      with self.assertRaisesRegex(TypeError, "expected boolean proprio_prefix_lags_is_pad"):
        self._velocity(model, _with_flow_inputs(flow_inputs, proprio_prefix_lags_is_pad=integer_pad))

      # A backbone with vector expert proprio leaves the prefixed expert on its tokens alone.
      vector_model = _build_joint(mot_config=MoTSpec(experts=(_prefix_flow_spec(),)), expert_proprio_dim=_PROPRIO_DIM)
      self.assertIsNone(vector_model.mot_experts[0].proprio_encoder)
      self.assertTrue(bool(jnp.all(jnp.isfinite(self._velocity(vector_model, flow_inputs)))))
      with self.assertRaisesRegex(ValueError, "unexpected=.*expert_proprio"):
        self._velocity(vector_model, _with_flow_inputs(flow_inputs, expert_proprio=vector_proprio))

  def test_backbone_proprio_never_reaches_a_prefixed_expert(self):
    proprio = jax.random.normal(jax.random.key(4), (_BATCH_SIZE, _PROPRIO_DIM))
    plain_flow_inputs = {"flow": {"noised_input": _actions(5, num_candidates=1), "diffusion_timestep": _TIMESTEPS}}
    context, mask = _text()
    context_lengths = {}
    with _cpu_mesh():
      for name, spec, flow_inputs in (
          ("prefixed", _prefix_flow_spec(), self._flow_inputs()),
          ("plain", _flow_expert_spec(), plain_flow_inputs),
      ):
        model = _build_joint(proprio_dim=_PROPRIO_DIM, mot_config=MoTSpec(experts=(spec,)))
        inputs, _ = model.precompute_main_backbone_kv(_latents(1, 2), context, mask, proprio=proprio)
        (state,) = model._init_expert_states(None, inputs, proprio, flow_inputs, None)
        context_lengths[name] = (state.cross_attention_context.shape[1], inputs.raw_text_context.shape[1])
    prefixed_length, raw_length = context_lengths["prefixed"]
    self.assertEqual(prefixed_length, raw_length)
    self.assertEqual(context_lengths["plain"][0], raw_length + 1)

  def test_cached_path_matches_the_full_forward(self):
    for order in ("by_lag", "chronological"):
      with self.subTest(order=order):
        flow_inputs = _in_token_order(self._flow_inputs(num_candidates=2), order)
        context, mask = _text()
        samples_per_observation = 2

        def repeat_rows(leaf):
          return jnp.repeat(leaf, samples_per_observation, axis=0)

        repeated_inputs = jax.tree_util.tree_map(repeat_rows, flow_inputs)
        with _cpu_mesh():
          model = self._model(order=order)
          expected = self._velocity(model, flow_inputs)
          inputs, cached_kv = model.precompute_main_backbone_kv(_latents(1, 2), context, mask)
          cached = model.run_flow_expert_from_cached_kv(inputs, cached_kv, flow_inputs)
          repeated = model.run_flow_expert_from_cached_kv(
              inputs, cached_kv, repeated_inputs, samples_per_observation=samples_per_observation
          )
        np.testing.assert_allclose(np.asarray(cached), np.asarray(expected), rtol=1e-5, atol=1e-5)
        for sample in range(samples_per_observation):
          np.testing.assert_allclose(
              np.asarray(repeated[sample::samples_per_observation]), np.asarray(expected), rtol=1e-5, atol=1e-5
          )

  def test_action_flow_subset_matches_a_forward_of_the_subset_rows(self):
    for order in ("by_lag", "chronological"):
      with self.subTest(order=order):
        flow_spec = _prefix_flow_spec(order, attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video")))
        context, mask = _text()
        observation, noised_video = _latents(1, 2), _latents(3, 3)
        row_stride = 2
        subset_clean_video = _latents(4, 3)[::row_stride]
        subset_timesteps = jnp.zeros((_BATCH_SIZE // row_stride,))
        subset_flow_inputs = jax.tree_util.tree_map(
            lambda leaf: leaf[::row_stride], _in_token_order(self._flow_inputs(), order)
        )
        with _cpu_mesh():
          model = _build_joint(mot_config=MoTSpec(experts=(flow_spec,)))
          separate = model(
              observation_latents=observation[::row_stride],
              actions=None,
              video_latents=subset_clean_video,
              timesteps=subset_timesteps,
              cross_attn_context=context[::row_stride],
              cross_attn_mask=mask[::row_stride],
              flow_expert_inputs=subset_flow_inputs,
          ).action_velocity
          in_the_video_forward = model(
              observation_latents=observation,
              actions=None,
              video_latents=noised_video,
              timesteps=_TIMESTEPS,
              cross_attn_context=context,
              cross_attn_mask=mask,
              action_flow_subset=ActionFlowSubset(
                  row_stride=row_stride,
                  video_latents=subset_clean_video,
                  timesteps=subset_timesteps,
                  flow_expert_inputs=subset_flow_inputs,
              ),
          ).action_velocity
        self.assertEqual(in_the_video_forward.shape, (_BATCH_SIZE // row_stride, 1, _ACTION_HORIZON, _ACTION_DIM))
        np.testing.assert_allclose(np.asarray(in_the_video_forward), np.asarray(separate), rtol=1e-5, atol=1e-5)

  def test_embeds_receive_gradients(self):
    flow_inputs = self._flow_inputs()
    context, mask = _text()
    with _cpu_mesh():
      model = self._model()
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss(params):
        output = nnx.merge(graphdef, params, rest)(
            observation_latents=_latents(1, 2),
            actions=None,
            video_latents=None,
            timesteps=jnp.zeros((_BATCH_SIZE,)),
            cross_attn_context=context,
            cross_attn_mask=mask,
            flow_expert_inputs=flow_inputs,
        )
        return jnp.mean(output.action_velocity**2)

      grads = flax.traverse_util.flatten_dict(jax.grad(loss)(params).to_pure_dict())
    embed_kernel_suffixes = {
        (embed, layer, "kernel")
        for embed in ("proprio_prefix_current_embed", "proprio_prefix_lag_embed")
        for layer in ("fc1", "fc2")
    }
    embed_kernel_grads = {path: grad for path, grad in grads.items() if path[-3:] in embed_kernel_suffixes}
    self.assertEqual(len(embed_kernel_grads), 4)
    self.assertEqual({path[-3:] for path in embed_kernel_grads}, embed_kernel_suffixes)
    self.assertEqual({path[0] for path in embed_kernel_grads}, {"mot_experts"})
    for path, grad in embed_kernel_grads.items():
      self.assertGreater(float(np.max(np.abs(np.asarray(grad)))), 0.0, path)

  def test_prefix_adds_only_its_embeds_and_leaves_the_other_initial_values_unchanged(self):
    def initial_params(mot_config):
      with _cpu_mesh():
        model = JointLtxDiT(rngs=nnx.Rngs(jax.random.key(0)), **_joint_kwargs(mot_config=mot_config))
      return flax.traverse_util.flatten_dict(nnx.state(model, nnx.Param).to_pure_dict())

    plain = initial_params(MoTSpec(experts=(_flow_expert_spec(),)))
    prefixed = initial_params(MoTSpec(experts=(_prefix_flow_spec(),)))
    added_paths = set(prefixed) - set(plain)
    self.assertTrue(added_paths)
    self.assertEqual({path[0] for path in added_paths}, {"mot_experts"})
    self.assertEqual({path[2] for path in added_paths}, {"proprio_prefix_current_embed", "proprio_prefix_lag_embed"})
    self.assertEqual(set(plain) - set(prefixed), set())
    for path, value in plain.items():
      np.testing.assert_array_equal(np.asarray(prefixed[path]), np.asarray(value), err_msg=str(path))


class ExpertHistoryConstructionTests(unittest.TestCase):
  """A flow expert builds the history modules and tokens its spec asks for: no history, a clean action prefix,
  proprio-prefix tokens, or both."""

  _CASES = (
      ("no history", 0, False),
      ("action history only", _CLEAN_PREFIX_STEPS, False),
      ("state prefix only", 0, True),
      ("action history and state prefix", _CLEAN_PREFIX_STEPS, True),
  )

  @staticmethod
  def _flow_spec(clean_prefix_steps: int, with_proprio_prefix: bool) -> MoTExpertSpec:
    return dataclasses.replace(
        _flow_expert_spec(),
        clean_prefix_steps=clean_prefix_steps,
        proprio_prefix=_proprio_prefix_spec() if with_proprio_prefix else None,
    )

  @staticmethod
  def _flow_inputs(clean_prefix_steps: int, with_proprio_prefix: bool):
    flow_input = {"noised_input": _actions(5, num_candidates=1), "diffusion_timestep": jnp.asarray([250.0, 600.0])}
    if clean_prefix_steps:
      clean_prefix_shape = (_BATCH_SIZE, clean_prefix_steps, _ACTION_DIM)
      flow_input["clean_prefix"] = jax.random.normal(jax.random.key(7), clean_prefix_shape)
      flow_input["clean_prefix_is_pad"] = jnp.zeros(clean_prefix_shape[:2], dtype=bool).at[0, 0].set(True)
    if with_proprio_prefix:
      flow_input.update(_proprio_prefix_flow_fields())
    return {"flow": flow_input}

  def test_modules_and_parameter_paths_follow_the_spec(self):
    paths_by_case = {}
    with _cpu_mesh():
      for name, clean_prefix_steps, with_proprio_prefix in self._CASES:
        flow_spec = self._flow_spec(clean_prefix_steps, with_proprio_prefix)
        model = _build_joint(mot_config=MoTSpec(experts=(flow_spec,)))
        self.assertEqual(len(model.mot_experts), 1, name)
        expert = model.mot_experts[0]
        self.assertIsNone(expert.proprio_encoder, name)
        for embed in (expert.proprio_prefix_current_embed, expert.proprio_prefix_lag_embed):
          if with_proprio_prefix:
            self.assertIsInstance(embed, ProprioMlpEncoder, name)
          else:
            self.assertIsNone(embed, name)
        num_proprio_tokens = _PREFIX_TOKENS if with_proprio_prefix else 0
        self.assertEqual(
            expert.tokens_per_candidate_action(), clean_prefix_steps + num_proprio_tokens + _ACTION_HORIZON, name
        )
        paths_by_case[name] = set(flax.traverse_util.flatten_dict(nnx.state(model, nnx.Param).to_pure_dict()))
    self.assertEqual(paths_by_case["action history only"], paths_by_case["no history"])
    self.assertEqual(paths_by_case["action history and state prefix"], paths_by_case["state prefix only"])
    self.assertEqual(paths_by_case["no history"] - paths_by_case["state prefix only"], set())
    added_paths = paths_by_case["state prefix only"] - paths_by_case["no history"]
    self.assertEqual({path[2] for path in added_paths}, {"proprio_prefix_current_embed", "proprio_prefix_lag_embed"})

  def test_every_combination_runs_and_returns_the_chunk_velocity(self):
    context, mask = _text()
    for name, clean_prefix_steps, with_proprio_prefix in self._CASES:
      with self.subTest(name), _cpu_mesh():
        flow_spec = self._flow_spec(clean_prefix_steps, with_proprio_prefix)
        model = _build_joint(mot_config=MoTSpec(experts=(flow_spec,)))
        velocity = model(
            observation_latents=_latents(1, 2),
            actions=None,
            video_latents=None,
            timesteps=jnp.zeros((_BATCH_SIZE,)),
            cross_attn_context=context,
            cross_attn_mask=mask,
            flow_expert_inputs=self._flow_inputs(clean_prefix_steps, with_proprio_prefix),
        ).action_velocity
        self.assertEqual(velocity.shape, (_BATCH_SIZE, 1, _ACTION_HORIZON, _ACTION_DIM))
        self.assertTrue(bool(jnp.all(jnp.isfinite(velocity))))


class ProprioPrefixPositionTests(unittest.TestCase):
  """The clean action prefix and the proprio prefix sit at the times of their poses, in the one state cell."""

  _CURRENT_TIME_SECONDS = 1.0

  def _expert_positions(self, clean_prefix_steps: int, proprio_prefix: MoTProprioPrefixSpec | None):
    """The rotary of one candidate's expert tokens and the arguments the model gave `_coords` for it."""
    flow_spec = dataclasses.replace(
        _flow_expert_spec(), clean_prefix_steps=clean_prefix_steps, proprio_prefix=proprio_prefix
    )
    captured = {}
    original_coords = JointLtxDiT._coords

    def capture_coords(model, start_seconds, duration_seconds, row, column):
      captured.update(
          start_seconds=np.asarray(start_seconds), duration_seconds=duration_seconds, row=row, column=column
      )
      return original_coords(model, start_seconds, duration_seconds, row, column)

    with _cpu_mesh():
      model = _build_joint()
      with mock.patch.object(JointLtxDiT, "_coords", capture_coords):
        rotary = model._expert_positions(
            self._layout(),
            segment_offsets=flow_spec.segment_offsets(_ACTION_HORIZON),
            proprio_prefix=proprio_prefix,
            num_candidate_actions=1,
        )
    return rotary, captured

  def _layout(self):
    return mock.Mock(
        latent_height=_LATENT_HEIGHT, latent_width=_LATENT_WIDTH, current_time_seconds=self._CURRENT_TIME_SECONDS
    )

  def _assert_in_the_state_cell(self, captured):
    self.assertEqual((captured["row"], captured["column"]), (_LATENT_HEIGHT, _LATENT_WIDTH))
    self.assertEqual(captured["duration_seconds"], 1.0 / _FRAME_RATE)

  def test_tokens_sit_at_the_times_of_their_poses_in_the_state_cell(self):
    """The current pose is at 0, a lag `l` seconds back at `-l`, and chunk step `s` at `(s + 1) / 30`."""
    _, captured = self._expert_positions(_CLEAN_PREFIX_STEPS, _proprio_prefix_spec())
    expected_seconds = self._CURRENT_TIME_SECONDS + np.concatenate([
        np.asarray([-2, -1]) / 30.0,
        -np.asarray([0.0, *_PREFIX_LAG_SECONDS]),
        np.asarray([1, 2, 3]) / 30.0,
    ])
    np.testing.assert_allclose(captured["start_seconds"], expected_seconds, rtol=1e-6)
    self._assert_in_the_state_cell(captured)

  def test_chronological_tokens_sit_from_the_oldest_lag_to_the_current_pose(self):
    for clean_prefix_steps in (0, _CLEAN_PREFIX_STEPS):
      with self.subTest(clean_prefix_steps=clean_prefix_steps):
        _, captured = self._expert_positions(clean_prefix_steps, _proprio_prefix_spec("chronological"))
        expected_seconds = self._CURRENT_TIME_SECONDS + np.concatenate([
            np.arange(-clean_prefix_steps, 0) / 30.0,
            -np.asarray([0.4, 0.2, 0.1, 0.0]),
            np.asarray([1, 2, 3]) / 30.0,
        ])
        np.testing.assert_allclose(captured["start_seconds"], expected_seconds, rtol=1e-6)
        self._assert_in_the_state_cell(captured)

  def test_a_clean_action_prefix_of_46_steps_sits_at_the_times_of_its_poses(self):
    num_clean_prefix_steps = 46
    rotary, _ = self._expert_positions(num_clean_prefix_steps, None)
    steps = np.concatenate([np.arange(-num_clean_prefix_steps, 0), np.arange(1, _ACTION_HORIZON + 1)])
    with _cpu_mesh():
      model = _build_joint()
      start_seconds = self._CURRENT_TIME_SECONDS + steps / 30.0
      expected = model._rotary(
          model._coords(start_seconds, 1.0 / _FRAME_RATE, row=_LATENT_HEIGHT, column=_LATENT_WIDTH)
      )
    np.testing.assert_array_equal(np.asarray(rotary.cos), np.asarray(expected.cos))
    np.testing.assert_array_equal(np.asarray(rotary.sin), np.asarray(expected.sin))

  def test_chronological_order_is_the_by_lag_order_permuted(self):
    """The two orders place the same set of times; the chronological proprio block is the by-lag one reversed."""
    for clean_prefix_steps in (0, _CLEAN_PREFIX_STEPS):
      with self.subTest(clean_prefix_steps=clean_prefix_steps):
        chunk_start = clean_prefix_steps + _PREFIX_TOKENS
        clean_steps = slice(0, clean_prefix_steps)
        proprio_tokens = slice(clean_prefix_steps, chunk_start)
        by_lag, by_lag_captured = self._expert_positions(clean_prefix_steps, _proprio_prefix_spec())
        chronological, chronological_captured = self._expert_positions(
            clean_prefix_steps, _proprio_prefix_spec("chronological")
        )
        np.testing.assert_array_equal(
            np.sort(chronological_captured["start_seconds"]), np.sort(by_lag_captured["start_seconds"])
        )
        for by_lag_table, chronological_table in ((by_lag.cos, chronological.cos), (by_lag.sin, chronological.sin)):
          np.testing.assert_array_equal(
              np.asarray(chronological_table[:, :, clean_steps]), np.asarray(by_lag_table[:, :, clean_steps])
          )
          np.testing.assert_array_equal(
              np.asarray(chronological_table[:, :, chunk_start:]), np.asarray(by_lag_table[:, :, chunk_start:])
          )
          np.testing.assert_allclose(
              np.asarray(chronological_table[:, :, proprio_tokens]),
              np.asarray(by_lag_table[:, :, proprio_tokens])[:, :, ::-1],
              rtol=1e-6,
              atol=1e-6,
          )

  def test_the_prefix_leaves_the_other_tokens_where_they_were(self):
    for clean_prefix_steps in (0, _CLEAN_PREFIX_STEPS):
      with self.subTest(clean_prefix_steps=clean_prefix_steps):
        chunk_start = clean_prefix_steps + _PREFIX_TOKENS
        clean_steps = slice(0, clean_prefix_steps)
        plain, plain_captured = self._expert_positions(clean_prefix_steps, None)
        prefixed, prefixed_captured = self._expert_positions(clean_prefix_steps, _proprio_prefix_spec())
        np.testing.assert_array_equal(
            prefixed_captured["start_seconds"][clean_steps], plain_captured["start_seconds"][clean_steps]
        )
        np.testing.assert_array_equal(
            prefixed_captured["start_seconds"][chunk_start:], plain_captured["start_seconds"][clean_prefix_steps:]
        )
        for plain_table, prefixed_table in ((plain.cos, prefixed.cos), (plain.sin, prefixed.sin)):
          np.testing.assert_array_equal(
              np.asarray(prefixed_table[:, :, clean_steps]), np.asarray(plain_table[:, :, clean_steps])
          )
          np.testing.assert_array_equal(
              np.asarray(prefixed_table[:, :, chunk_start:]), np.asarray(plain_table[:, :, clean_prefix_steps:])
          )

  def test_the_current_token_precedes_the_first_chunk_step_in_the_same_cell(self):
    prefixed, captured = self._expert_positions(0, _proprio_prefix_spec())
    current_token = prefixed.cos[:, :, 0]
    first_chunk_step = prefixed.cos[:, :, _PREFIX_TOKENS]
    current_to_first_chunk_step = captured["start_seconds"][_PREFIX_TOKENS] - captured["start_seconds"][0]
    np.testing.assert_allclose(current_to_first_chunk_step, 1.0 / 30.0, rtol=1e-6)
    self.assertGreater(float(jnp.max(jnp.abs(current_token - first_chunk_step))), 1e-4)
    self._assert_in_the_state_cell(captured)

  def test_the_current_token_sits_where_the_observation_proprio_token_does(self):
    expert_rotary, _ = self._expert_positions(0, _proprio_prefix_spec())
    with _cpu_mesh():
      observation_proprio_rotary = _build_joint()._proprio_positions(self._layout())
    for expert_table, observation_proprio_table in (
        (expert_rotary.cos, observation_proprio_rotary.cos),
        (expert_rotary.sin, observation_proprio_rotary.sin),
    ):
      np.testing.assert_array_equal(np.asarray(expert_table[:, :, 0]), np.asarray(observation_proprio_table[:, :, 0]))

  def test_padded_lags_keep_their_positions_and_stay_hidden(self):
    num_candidate_actions = 2
    tokens_per_candidate_action = _PREFIX_TOKENS + _ACTION_HORIZON
    fields = _proprio_prefix_flow_fields()
    padded_lag_token = 1 + 2
    states = {}
    with _cpu_mesh():
      model = _build_joint(mot_config=MoTSpec(experts=(_prefix_flow_spec(),)))
      context, mask = _text()
      inputs = model._prepare_inputs(_latents(1, 2), None, _TIMESTEPS, context, mask, None)
      for case, lags_is_pad in (
          ("padded", fields["proprio_prefix_lags_is_pad"]),
          ("visible", jnp.zeros_like(fields["proprio_prefix_lags_is_pad"])),
      ):
        flow_inputs = {
            "flow": {
                "noised_input": _actions(5, num_candidates=num_candidate_actions),
                "diffusion_timestep": jnp.asarray([250.0, 600.0]),
                **fields,
                "proprio_prefix_lags_is_pad": lags_is_pad,
            }
        }
        (states[case],) = model._init_expert_states(None, inputs, None, flow_inputs)
    np.testing.assert_array_equal(np.asarray(states["padded"].rope.cos), np.asarray(states["visible"].rope.cos))
    np.testing.assert_array_equal(np.asarray(states["padded"].rope.sin), np.asarray(states["visible"].rope.sin))
    expected_keep = np.ones((_BATCH_SIZE, num_candidate_actions * tokens_per_candidate_action), dtype=bool)
    np.testing.assert_array_equal(np.asarray(states["visible"].own_key_mask), expected_keep)
    for candidate_index in range(num_candidate_actions):
      expected_keep[0, candidate_index * tokens_per_candidate_action + padded_lag_token] = False
    np.testing.assert_array_equal(np.asarray(states["padded"].own_key_mask), expected_keep)


class VideoStreamPositionTests(unittest.TestCase):
  """Observation and video tokens keep the backbone's pretrained positions whatever other tokens the model carries."""

  def test_positions_of_the_video_grid_ignore_experts_and_their_histories(self):
    num_observation_latents, num_video_latents = 2, 3
    flow_spec = _prefix_flow_spec(clean_prefix_steps=_CLEAN_PREFIX_STEPS)
    with _cpu_mesh():
      model = _build_joint(mot_config=MoTSpec(experts=(flow_spec, _value_expert_spec())))
      context, mask = _text()
      inputs = model._prepare_inputs(
          _latents(1, num_observation_latents), _latents(3, num_video_latents), _TIMESTEPS, context, mask, None
      )
      native = model._rotary(
          model.rope.prepare_video_coords(
              1, num_observation_latents + num_video_latents, _LATENT_HEIGHT, _LATENT_WIDTH, fps=_FRAME_RATE
          )
      )
    np.testing.assert_array_equal(np.asarray(inputs.positions.cos), np.asarray(native.cos))
    np.testing.assert_array_equal(np.asarray(inputs.positions.sin), np.asarray(native.sin))

  def test_the_observation_proprio_token_keeps_its_time_and_the_grid_keeps_its_positions(self):
    """The token holds the current pose: the start of the current frame, one video frame long, in the state cell."""
    num_observation_latents, num_video_latents = 2, 3
    tokens_per_latent = _LATENT_HEIGHT * _LATENT_WIDTH
    num_observation_tokens = num_observation_latents * tokens_per_latent
    with _cpu_mesh():
      model = _build_joint(proprio_dim=_PROPRIO_DIM, proprio_conditioning="observation_token")
      context, mask = _text()
      proprio = jax.random.normal(jax.random.key(8), (_BATCH_SIZE, _PROPRIO_DIM))
      inputs = model._prepare_inputs(
          _latents(1, num_observation_latents), _latents(3, num_video_latents), _TIMESTEPS, context, mask, proprio
      )
      native = model._rotary(
          model.rope.prepare_video_coords(
              1, num_observation_latents + num_video_latents, _LATENT_HEIGHT, _LATENT_WIDTH, fps=_FRAME_RATE
          )
      )
      current_pose = model._rotary(
          model._coords(
              inputs.layout.current_time_seconds, 1.0 / _FRAME_RATE, row=_LATENT_HEIGHT, column=_LATENT_WIDTH
          )
      )
    for actual_table, native_table, current_pose_table in (
        (inputs.positions.cos, native.cos, current_pose.cos),
        (inputs.positions.sin, native.sin, current_pose.sin),
    ):
      actual_table, native_table = np.asarray(actual_table), np.asarray(native_table)
      observation_grid, video_grid = slice(0, num_observation_tokens), slice(num_observation_tokens, None)
      np.testing.assert_array_equal(actual_table[:, :, observation_grid], native_table[:, :, observation_grid])
      np.testing.assert_array_equal(actual_table[:, :, num_observation_tokens + 1 :], native_table[:, :, video_grid])
      proprio_token_table = actual_table[:, :, num_observation_tokens]
      np.testing.assert_array_equal(proprio_token_table, np.asarray(current_pose_table)[:, :, 0])


class ActionFlowSubsetTests(unittest.TestCase):
  """Flow experts on a subset inside a video forward equal a video forward plus a flow-expert forward of their own."""

  def test_subset_in_the_video_forward_matches_separate_forwards(self):
    flow_spec = dataclasses.replace(
        _flow_expert_spec(), attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video"))
    )
    context, current_mask = _text()
    # The video forward packs two prompts: the current one (slot 0, which the observation latents read) and
    # another that some prediction latents read.
    latent_text = LatentTextSlots(
        masks=jnp.stack([current_mask, ~current_mask], axis=1),
        latent_slots=jnp.asarray([[0, 0, 1, 0, 1], [0, 0, 0, 1, 1]], jnp.int32),
    )
    observation, noised_video = _latents(1, 2), _latents(3, 3)
    proprio = jax.random.normal(jax.random.key(8), (_BATCH_SIZE, 5))
    row_stride = 2
    subset_clean_video = _latents(4, 3)[::row_stride]
    subset_timesteps = jnp.zeros((_BATCH_SIZE // row_stride,))
    subset_flow_inputs = {
        "flow": {
            "noised_input": _actions(5, num_candidates=1)[::row_stride],
            "diffusion_timestep": jnp.asarray([250.0, 600.0])[::row_stride],
        }
    }
    for options in ({}, {"recompute_blocks_in_backward": True}):
      with self.subTest(**options), _cpu_mesh():
        model = _build_joint(proprio_dim=5, mot_config=MoTSpec(experts=(flow_spec,)), **options)
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)

        def video_forward(merged, **kwargs):
          return merged(
              observation_latents=observation,
              actions=None,
              video_latents=noised_video,
              timesteps=_TIMESTEPS,
              cross_attn_context=context,
              cross_attn_mask=current_mask,
              proprio=proprio,
              latent_text=latent_text,
              **kwargs,
          )

        def separate_forwards(params):
          merged = nnx.merge(graphdef, params, rest)
          video_velocity = video_forward(merged).video_velocity
          action_velocity = merged(
              observation_latents=observation[::row_stride],
              actions=None,
              video_latents=subset_clean_video,
              timesteps=subset_timesteps,
              cross_attn_context=context[::row_stride],
              cross_attn_mask=current_mask[::row_stride],
              proprio=proprio[::row_stride],
              flow_expert_inputs=subset_flow_inputs,
          ).action_velocity
          return video_velocity, action_velocity

        def one_forward(params):
          output = video_forward(
              nnx.merge(graphdef, params, rest),
              action_flow_subset=ActionFlowSubset(
                  row_stride=row_stride,
                  video_latents=subset_clean_video,
                  timesteps=subset_timesteps,
                  flow_expert_inputs=subset_flow_inputs,
              ),
          )
          return output.video_velocity, output.action_velocity

        def loss(forward, params):
          video_velocity, action_velocity = forward(params)
          return jnp.mean(video_velocity**2) + jnp.mean(action_velocity**2)

        for expected, actual in zip(separate_forwards(params), one_forward(params), strict=True):
          np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)
        expected_loss, expected_grads = jax.value_and_grad(functools.partial(loss, separate_forwards))(params)
        actual_loss, actual_grads = jax.value_and_grad(functools.partial(loss, one_forward))(params)
        np.testing.assert_allclose(float(actual_loss), float(expected_loss), rtol=1e-5)
        for expected_leaf, actual_leaf in zip(
            jax.tree_util.tree_leaves(expected_grads), jax.tree_util.tree_leaves(actual_grads), strict=True
        ):
          np.testing.assert_allclose(np.asarray(actual_leaf), np.asarray(expected_leaf), rtol=1e-4, atol=1e-6)


class ExpertsInTheVideoForwardTests(unittest.TestCase):
  """A flow expert reading the noisy video of a video forward: block and expert layers share a recompute region when
  the expert's loss reaches the backbone, and the block recomputes on its own when the expert reads it through
  stop_gradient."""

  def test_recompute_leaves_outputs_and_gradients_unchanged(self):
    self._assert_recompute_leaves_outputs_and_gradients_unchanged(gradient="live")

  def test_recompute_under_stop_gradient_sources_leaves_outputs_and_gradients_unchanged(self):
    self._assert_recompute_leaves_outputs_and_gradients_unchanged(gradient="stop_gradient")

  def test_recompute_with_clean_prefix_and_proprio_prefix_leaves_outputs_and_gradients_unchanged(self):
    self._assert_recompute_leaves_outputs_and_gradients_unchanged(
        gradient="live", with_clean_prefix=True, with_proprio_prefix=True
    )

  def test_recompute_with_clean_prefix_and_chronological_proprio_prefix_leaves_outputs_and_gradients_unchanged(self):
    self._assert_recompute_leaves_outputs_and_gradients_unchanged(
        gradient="live", with_clean_prefix=True, with_proprio_prefix=True, proprio_prefix_order="chronological"
    )

  def test_recompute_with_expert_proprio_leaves_outputs_and_gradients_unchanged(self):
    """The expert's vector proprio token joins its text context inside the recompute region."""
    self._assert_recompute_leaves_outputs_and_gradients_unchanged(gradient="live", with_expert_proprio=True)

  def test_recompute_with_a_value_expert_and_actions_leaves_outputs_and_gradients_unchanged(self):
    """The shape of an expert-only forward that trains a flow and a value expert together."""
    self._assert_recompute_leaves_outputs_and_gradients_unchanged(gradient="live", with_value_expert=True)

  def _assert_recompute_leaves_outputs_and_gradients_unchanged(
      self,
      gradient,
      *,
      with_clean_prefix=False,
      with_proprio_prefix=False,
      proprio_prefix_order="by_lag",
      with_expert_proprio=False,
      with_value_expert=False,
  ):
    flow_spec = dataclasses.replace(
        _flow_expert_spec(),
        attention_sources=(MoTSourceSpec(gradient=gradient), MoTSourceSpec(stream="video", gradient=gradient)),
        clean_prefix_steps=_CLEAN_PREFIX_STEPS if with_clean_prefix else 0,
        proprio_prefix=_proprio_prefix_spec(proprio_prefix_order) if with_proprio_prefix else None,
    )
    experts = (flow_spec,)
    if with_value_expert:
      experts += (dataclasses.replace(_value_expert_spec(), attention_sources=flow_spec.attention_sources),)
    context, mask = _text()
    observation, noised_video = _latents(1, 2), _latents(3, 3)
    actions = _actions(2, num_candidates=1) if with_value_expert else None
    flow_input = {"noised_input": _actions(5, num_candidates=1), "diffusion_timestep": jnp.asarray([250.0, 600.0])}
    if with_clean_prefix:
      clean_prefix_shape = (_BATCH_SIZE, _CLEAN_PREFIX_STEPS, _ACTION_DIM)
      flow_input["clean_prefix"] = jax.random.normal(jax.random.key(7), clean_prefix_shape)
      flow_input["clean_prefix_is_pad"] = jnp.asarray([[True, False], [False, False]])
    if with_proprio_prefix:
      flow_input.update(_proprio_prefix_flow_fields())
    model_kwargs = {}
    if with_expert_proprio:
      model_kwargs = {"expert_proprio_dim": _PROPRIO_DIM}
      flow_input["expert_proprio"] = jax.random.normal(jax.random.key(9), (_BATCH_SIZE, _PROPRIO_DIM))
    flow_inputs = _in_token_order({"flow": flow_input}, proprio_prefix_order)

    def loss_and_grads(model):
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss(params):
        output = nnx.merge(graphdef, params, rest)(
            observation_latents=observation,
            actions=actions,
            video_latents=noised_video,
            timesteps=_TIMESTEPS,
            cross_attn_context=context,
            cross_attn_mask=mask,
            flow_expert_inputs=flow_inputs,
        )
        total = jnp.mean(output.video_velocity**2) + jnp.mean(output.action_velocity**2)
        return total + jnp.mean(output.readout_features**2) if with_value_expert else total

      return jax.value_and_grad(loss)(params)

    with _cpu_mesh():
      baseline_loss, baseline_grads = loss_and_grads(_build_joint(mot_config=MoTSpec(experts=experts), **model_kwargs))
      if with_expert_proprio:
        encoder_kernel_grads = [
            grad
            for path, grad in flax.traverse_util.flatten_dict(baseline_grads.to_pure_dict()).items()
            if "proprio_encoder" in path and path[-1] == "kernel"
        ]
        self.assertEqual(len(encoder_kernel_grads), 1)
        for grad in encoder_kernel_grads:
          self.assertGreater(float(np.max(np.abs(np.asarray(grad)))), 0.0)
      if with_proprio_prefix:
        embed_names = ("proprio_prefix_current_embed", "proprio_prefix_lag_embed")
        embed_kernel_grads = [
            grad
            for path, grad in flax.traverse_util.flatten_dict(baseline_grads.to_pure_dict()).items()
            if path[-1] == "kernel" and any(embed_name in path for embed_name in embed_names)
        ]
        self.assertEqual(len(embed_kernel_grads), 4)
        for grad in embed_kernel_grads:
          self.assertGreater(float(np.max(np.abs(np.asarray(grad)))), 0.0)
      for options in (
          {"recompute_blocks_in_backward": True},
          {"recompute_blocks_in_backward": True, "blocks_saving_feed_forward_output": 1},
      ):
        with self.subTest(**options):
          recompute_loss, recompute_grads = loss_and_grads(
              _build_joint(mot_config=MoTSpec(experts=experts), **model_kwargs, **options)
          )
          np.testing.assert_allclose(float(recompute_loss), float(baseline_loss), rtol=1e-6)
          for baseline, recomputed in zip(
              jax.tree_util.tree_leaves(baseline_grads), jax.tree_util.tree_leaves(recompute_grads), strict=True
          ):
            np.testing.assert_allclose(np.asarray(recomputed), np.asarray(baseline), rtol=1e-5, atol=1e-6)


class RecomputeTests(unittest.TestCase):

  def test_recompute_leaves_outputs_and_gradients_unchanged(self):
    with _cpu_mesh():
      context, mask = _text()
      observation, video, actions = _latents(1, 2), _latents(3, 3), _actions(2)

      def loss_and_grads(model):
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)

        def loss(params):
          output = nnx.merge(graphdef, params, rest)(
              observation_latents=observation,
              actions=actions,
              video_latents=video,
              timesteps=_TIMESTEPS,
              cross_attn_context=context,
              cross_attn_mask=mask,
          )
          return jnp.mean(output.video_velocity**2) + jnp.mean(output.readout_features**2)

        return jax.value_and_grad(loss)(params)

      baseline_loss, baseline_grads = loss_and_grads(_build_joint())
      for options in (
          {"recompute_attention_in_backward": True, "recompute_ffn_last_blocks": 1},
          {"recompute_blocks_in_backward": True},
          {
              "recompute_blocks_in_backward": True,
              "blocks_saving_feed_forward_output": 1,
              "last_blocks_without_recompute": 1,
          },
      ):
        with self.subTest(**options):
          recompute_loss, recompute_grads = loss_and_grads(_build_joint(**options))
          np.testing.assert_allclose(float(recompute_loss), float(baseline_loss), rtol=1e-6)
          for baseline, recomputed in zip(
              jax.tree_util.tree_leaves(baseline_grads), jax.tree_util.tree_leaves(recompute_grads)
          ):
            np.testing.assert_allclose(np.asarray(recomputed), np.asarray(baseline), rtol=1e-5, atol=1e-6)

  def test_block_recompute_refinements_require_block_recompute(self):
    for option in ("blocks_saving_feed_forward_output", "last_blocks_without_recompute"):
      with self.assertRaisesRegex(ValueError, option):
        JointLtxDiT(rngs=nnx.Rngs(0), **_joint_kwargs(**{option: 1}))

class LastBlockObservationOutputTests(unittest.TestCase):
  """A video forward skips the last block's observation outputs; the block diagnostics, which count them, keep them."""

  def test_skipping_leaves_outputs_and_gradients_unchanged_and_saves_work(self):
    with _cpu_mesh():
      context, mask = _text()
      observation, video = _latents(1, 2), _latents(3, 3)
      for layout, actions in (("none", None), ("actions_and_readout", _actions(2))):
        model = _build_joint(candidate_action_token_layout=layout, recompute_blocks_in_backward=True)
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)

        def loss(params, keep_observation_outputs, actions=actions):
          output = nnx.merge(graphdef, params, rest)(
              observation_latents=observation,
              actions=actions,
              video_latents=video,
              timesteps=_TIMESTEPS,
              cross_attn_context=context,
              cross_attn_mask=mask,
              return_block_diagnostics=keep_observation_outputs,
          )
          readout_loss = 0.0 if output.readout_features is None else jnp.mean(output.readout_features**2)
          return jnp.mean(output.video_velocity**2) + readout_loss

        results = {}
        for keep_observation_outputs in (True, False):
          step = jax.jit(jax.value_and_grad(functools.partial(loss, keep_observation_outputs=keep_observation_outputs)))
          compiled_step = step.lower(params).compile()
          results[keep_observation_outputs] = (compiled_step(params), compiled_step.cost_analysis()["flops"])
        (full_loss, full_grads), full_flops = results[True]
        (skipped_loss, skipped_grads), skipped_flops = results[False]
        np.testing.assert_allclose(float(skipped_loss), float(full_loss), rtol=1e-6)
        for full, skipped in zip(jax.tree_util.tree_leaves(full_grads), jax.tree_util.tree_leaves(skipped_grads)):
          np.testing.assert_allclose(np.asarray(skipped), np.asarray(full), rtol=1e-5, atol=1e-6)
        self.assertLess(skipped_flops, full_flops, layout)


def _dense_attention(query, key, value, scale):
  probabilities = jax.nn.softmax(jnp.einsum("bhqd,bhkd->bhqk", query, key) * scale, axis=-1)
  output = jnp.einsum("bhqk,bhkd->bhqd", probabilities, value)
  batch_size, num_heads, num_queries, head_dim = output.shape
  return output.transpose(0, 2, 1, 3).reshape(batch_size, num_queries, num_heads * head_dim)


class SplashAttentionTests(unittest.TestCase):

  def test_matches_dense_attention_and_gradients_with_padded_lengths(self):
    keys = jax.random.split(jax.random.key(0), 4)
    query = jax.random.normal(keys[0], (2, 2, 150, 128))
    key = jax.random.normal(keys[1], (2, 2, 200, 128))
    value = jax.random.normal(keys[2], (2, 2, 200, 128))
    cotangent = jax.random.normal(keys[3], (2, 150, 256))
    scale = 128**-0.5

    def weighted(attention):
      return lambda q, k, v: jnp.sum(attention(q, k, v) * cotangent)

    splash = functools.partial(splash_attention, scale=scale, interpret=True)
    dense = functools.partial(_dense_attention, scale=scale)
    np.testing.assert_allclose(splash(query, key, value), dense(query, key, value), rtol=1e-4, atol=1e-4)
    splash_grads = jax.grad(weighted(splash), argnums=(0, 1, 2))(query, key, value)
    dense_grads = jax.grad(weighted(dense), argnums=(0, 1, 2))(query, key, value)
    for splash_grad, dense_grad in zip(splash_grads, dense_grads, strict=True):
      np.testing.assert_allclose(splash_grad, dense_grad, rtol=1e-3, atol=1e-3)

  def test_runs_in_separate_traces(self):
    query = jax.random.normal(jax.random.key(1), (1, 1, 140, 128))
    splash = functools.partial(splash_attention, scale=0.1, interpret=True)
    first = jax.jit(splash)(query, query, query)
    second = jax.jit(lambda q: 2.0 * splash(q, q, q))(query)
    np.testing.assert_allclose(second, 2.0 * first, rtol=1e-6)


# The kernels need a 128-wide head dimension.
_KERNEL_HEAD_DIM = 128


def _rotary_tables(num_heads: int, num_tokens: int, seed: int) -> tuple[jax.Array, jax.Array]:
  angles = jax.random.uniform(jax.random.key(seed), (1, num_heads, num_tokens, _KERNEL_HEAD_DIM // 2)) * 6.0
  return jnp.cos(angles), jnp.sin(angles)


def _reference_norm_rope_heads(x, norm, cos, sin, padded_length, scale):
  """The XLA sequence the kernel replaces: `_normalized`, head split, split RoPE, the query scale and padding."""
  batch_size, num_tokens, width = x.shape
  normalized = norm(x).astype(x.dtype)
  heads = normalized.reshape(batch_size, num_tokens, width // _KERNEL_HEAD_DIM, _KERNEL_HEAD_DIM).transpose(0, 2, 1, 3)
  rotated = apply_split_rotary_emb(heads, (cos, sin))
  scaled = (rotated.astype(jnp.float32) * scale).astype(x.dtype)
  return jnp.pad(scaled, ((0, 0), (0, 0), (0, padded_length - num_tokens), (0, 0)))


class RopeHeadKernelTests(unittest.TestCase):
  """The kernels in Pallas interpret mode against the XLA reference, at a length that is not a whole tile."""

  def test_norm_rope_heads_matches_reference_and_its_gradients(self):
    num_heads, num_tokens, padded_length, scale = 2, 150, 384, 0.3
    width = num_heads * _KERNEL_HEAD_DIM
    cos, sin = _rotary_tables(num_heads, num_tokens, seed=0)
    tables = RopeHeadTables.from_split_rotary(cos, sin)
    norm_graphdef, _ = nnx.split(
        nnx.RMSNorm(width, epsilon=1e-6, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(0))
    )
    norm_scale = 1.0 + 0.1 * jax.random.normal(jax.random.key(1), (width,))
    x = jax.random.normal(jax.random.key(2), (2, num_tokens, width))
    cotangent = jax.random.normal(jax.random.key(3), (2, num_heads, padded_length, _KERNEL_HEAD_DIM))

    def norm_with_scale(norm_scale):
      return nnx.merge(norm_graphdef, nnx.State({"scale": nnx.Param(norm_scale)}))

    def kernel(x, norm_scale):
      return norm_rope_heads(x, norm_with_scale(norm_scale), tables, padded_length, scale=scale, interpret=True)

    def reference(x, norm_scale):
      return _reference_norm_rope_heads(x, norm_with_scale(norm_scale), cos, sin, padded_length, scale)

    np.testing.assert_allclose(kernel(x, norm_scale), reference(x, norm_scale), rtol=1e-5, atol=1e-5)
    kernel_grads = jax.grad(lambda *a: jnp.sum(kernel(*a) * cotangent), argnums=(0, 1))(x, norm_scale)
    reference_grads = jax.grad(lambda *a: jnp.sum(reference(*a) * cotangent), argnums=(0, 1))(x, norm_scale)
    for kernel_grad, reference_grad in zip(kernel_grads, reference_grads, strict=True):
      np.testing.assert_allclose(kernel_grad, reference_grad, rtol=1e-4, atol=1e-4)

  def test_heads_padded_matches_reshape_and_its_gradient(self):
    num_heads, num_tokens, padded_length = 2, 150, 384
    x = jax.random.normal(jax.random.key(0), (2, num_tokens, num_heads * _KERNEL_HEAD_DIM))

    def reference(x):
      heads = x.reshape(2, num_tokens, num_heads, _KERNEL_HEAD_DIM).transpose(0, 2, 1, 3)
      return jnp.pad(heads, ((0, 0), (0, 0), (0, padded_length - num_tokens), (0, 0)))

    kernel = functools.partial(heads_padded, num_heads=num_heads, padded_length=padded_length, interpret=True)
    np.testing.assert_array_equal(kernel(x), reference(x))
    cotangent = jax.random.normal(jax.random.key(1), (2, num_heads, padded_length, _KERNEL_HEAD_DIM))
    np.testing.assert_array_equal(
        jax.grad(lambda x: jnp.sum(kernel(x) * cotangent))(x), jax.grad(lambda x: jnp.sum(reference(x) * cotangent))(x)
    )

  def test_heads_padded_rejects_invalid_padded_lengths(self):
    x = jnp.zeros((1, 150, _KERNEL_HEAD_DIM))
    for padded_length in (200, 128):
      with self.assertRaisesRegex(ValueError, "padded_length"):
        heads_padded(x, 1, padded_length, interpret=True)


class SplashSelfAttentionTests(unittest.TestCase):
  """Without candidate actions, the splash path's fused self-attention matches the dense blocks."""

  def test_matches_dense_outputs_and_gradients(self):
    width = _HEADS * _KERNEL_HEAD_DIM
    kernel_widths = {
        "attention_head_dim": _KERNEL_HEAD_DIM,
        "cross_attention_dim": width,
        "connector_attention_head_dim": _KERNEL_HEAD_DIM,
        "candidate_action_token_layout": "none",
        "recompute_blocks_in_backward": True,
    }
    # One sample: the Pallas interpret-mode kernels are slow on CPU. Both blocks stay, since only the first
    # keeps its observation outputs.
    with _cpu_mesh():
      context = jax.random.normal(jax.random.key(3), (1, _TEXT_TOKENS, width))
      mask = jnp.ones((1, _TEXT_TOKENS), bool)
      observation, video = _latents(1, 2)[:1], _latents(3, 3)[:1]

      def loss_and_grads(model):
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)

        def loss(params):
          output = nnx.merge(graphdef, params, rest)(
              observation_latents=observation,
              actions=None,
              video_latents=video,
              timesteps=_TIMESTEPS[:1],
              cross_attn_context=context,
              cross_attn_mask=mask,
          )
          return jnp.mean(output.video_velocity**2)

        return jax.value_and_grad(loss)(params)

      dense_loss, dense_grads = loss_and_grads(_build_joint(**kernel_widths))
      splash_model = _build_joint(attention="splash", **kernel_widths)
      splash_model.block_ops = dataclasses.replace(splash_model.block_ops, splash_interpret=True)
      with mock.patch.object(
          transformer_ltx2_joint, "norm_rope_heads", wraps=transformer_ltx2_joint.norm_rope_heads
      ) as fused_rope_heads:
        splash_loss, splash_grads = loss_and_grads(splash_model)
      self.assertTrue(fused_rope_heads.called)
    np.testing.assert_allclose(float(splash_loss), float(dense_loss), rtol=1e-5)
    for splash_grad, dense_grad in zip(
        jax.tree_util.tree_leaves(splash_grads), jax.tree_util.tree_leaves(dense_grads), strict=True
    ):
      np.testing.assert_allclose(np.asarray(splash_grad), np.asarray(dense_grad), rtol=1e-3, atol=1e-5)


# Each sample lacks one camera: with the latent grid's three columns as the row layout's three camera tiles, sample 0
# lacks the camera of column 0 and sample 1 that of column 2.
_ABSENT_COLUMNS = (0, 2)


def _camera_key_keep(num_frames: int) -> jax.Array:
  keep = np.ones((_BATCH_SIZE, num_frames, _LATENT_HEIGHT, _LATENT_WIDTH), bool)
  for row, column in enumerate(_ABSENT_COLUMNS):
    keep[row, :, :, column] = False
  return jnp.asarray(keep.reshape(_BATCH_SIZE, num_frames * _LATENT_HEIGHT * _LATENT_WIDTH))


def _with_absent_tiles_changed(latents: jax.Array, seed: int) -> jax.Array:
  """`latents` with every absent camera's cells replaced by large unrelated values."""
  changed = latents
  noise = 10.0 * jax.random.normal(jax.random.key(seed), latents.shape)
  for row, column in enumerate(_ABSENT_COLUMNS):
    changed = changed.at[row, :, :, :, column].set(noise[row, :, :, :, column])
  return changed


def _present_cells(velocity: jax.Array) -> list[np.ndarray]:
  """Each sample's video velocity outside its absent camera's column."""
  return [np.delete(np.asarray(velocity[row]), column, axis=-1) for row, column in enumerate(_ABSENT_COLUMNS)]


class CameraKeyMaskTests(unittest.TestCase):
  """Tokens of an absent camera, hidden as keys, reach no other output of the backbone or its experts."""

  def test_observation_mask_covers_exactly_the_latents_even_when_proprio_is_optional(self):
    with _cpu_mesh():
      model = _build_joint(proprio_dim=_PROPRIO_DIM, proprio_conditioning="observation_token")
      observation, keep = _latents(1, 2), _camera_key_keep(2)
      context, mask = _text()
      for proprio in (None, jnp.ones((_BATCH_SIZE, _PROPRIO_DIM))):
        with self.subTest(with_proprio=proprio is not None):
          inputs, _ = model.precompute_main_backbone_kv(
              observation, context, mask, proprio=proprio, observation_key_keep=keep
          )
          expected = keep if proprio is None else jnp.pad(keep, ((0, 0), (0, 1)), constant_values=True)
          np.testing.assert_array_equal(inputs.observation_key_keep, expected)
          for malformed in (keep[:, :-1], jnp.pad(keep, ((0, 0), (0, 1)))):
            with self.assertRaisesRegex(ValueError, "observation_key_keep"):
              model.precompute_main_backbone_kv(
                  observation, context, mask, proprio=proprio, observation_key_keep=malformed
              )

  def _video_source_flow_expert_model(self, **overrides):
    flow_spec = dataclasses.replace(
        _flow_expert_spec(), attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video"))
    )
    return _build_joint(mot_config=MoTSpec(experts=(flow_spec, _value_expert_spec())), **overrides)

  def _forward(self, model, observation, video, *, masked: bool, **kwargs):
    context, mask = _text()
    return model(
        observation_latents=observation,
        actions=_actions(2, num_candidates=1),
        video_latents=video,
        timesteps=_TIMESTEPS,
        cross_attn_context=context,
        cross_attn_mask=mask,
        flow_expert_inputs={
            "flow": {"noised_input": _actions(5, num_candidates=1), "diffusion_timestep": jnp.asarray([250.0, 600.0])}
        },
        observation_key_keep=_camera_key_keep(observation.shape[2]) if masked else None,
        video_key_keep=_camera_key_keep(video.shape[2]) if masked else None,
        **kwargs,
    )

  def _assert_absent_tiles_reach_no_output(self, model):
    observation, video = _latents(1, 2), _latents(3, 3)
    changed_observation, changed_video = _with_absent_tiles_changed(observation, 11), _with_absent_tiles_changed(video, 12)
    reference = self._forward(model, observation, video, masked=True)
    changed = self._forward(model, changed_observation, changed_video, masked=True)
    for expected, actual in zip(_present_cells(reference.video_velocity), _present_cells(changed.video_velocity)):
      np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(changed.action_velocity, reference.action_velocity, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(changed.readout_features, reference.readout_features, rtol=1e-5, atol=1e-5)
    # Without the masks the same change reaches every output.
    unmasked = self._forward(model, observation, video, masked=False)
    unmasked_changed = self._forward(model, changed_observation, changed_video, masked=False)
    self.assertGreater(float(jnp.max(jnp.abs(unmasked_changed.action_velocity - unmasked.action_velocity))), 1e-3)

  def test_absent_tiles_reach_no_output_with_candidate_action_tokens(self):
    with _cpu_mesh():
      self._assert_absent_tiles_reach_no_output(self._video_source_flow_expert_model())

  def test_absent_tiles_reach_no_output_without_candidate_action_tokens(self):
    with _cpu_mesh():
      self._assert_absent_tiles_reach_no_output(
          self._video_source_flow_expert_model(candidate_action_token_layout="none")
      )

  def test_masks_that_keep_every_token_change_nothing(self):
    with _cpu_mesh():
      model = self._video_source_flow_expert_model()
      observation, video = _latents(1, 2), _latents(3, 3)
      context, mask = _text()
      kwargs = {
          "observation_latents": observation,
          "actions": _actions(2, num_candidates=1),
          "video_latents": video,
          "timesteps": _TIMESTEPS,
          "cross_attn_context": context,
          "cross_attn_mask": mask,
      }
      unmasked = model(**kwargs)
      all_kept = model(
          **kwargs,
          observation_key_keep=jnp.ones((_BATCH_SIZE, 2 * _LATENT_HEIGHT * _LATENT_WIDTH), bool),
          video_key_keep=jnp.ones((_BATCH_SIZE, 3 * _LATENT_HEIGHT * _LATENT_WIDTH), bool),
      )
    np.testing.assert_allclose(all_kept.video_velocity, unmasked.video_velocity, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(all_kept.readout_features, unmasked.readout_features, rtol=1e-5, atol=1e-5)

  def test_cached_paths_match_the_masked_forward(self):
    with _cpu_mesh():
      model = self._video_source_flow_expert_model(candidate_action_token_layout="none")
      observation, video = _latents(1, 2), _latents(3, 3)
      context, mask = _text()
      observation_keep, video_keep = _camera_key_keep(2), _camera_key_keep(3)
      flow_inputs = {
          "flow": {"noised_input": _actions(5, num_candidates=1), "diffusion_timestep": jnp.asarray([250.0, 600.0])}
      }
      expected = model(
          observation_latents=observation,
          actions=None,
          video_latents=video,
          timesteps=_TIMESTEPS,
          cross_attn_context=context,
          cross_attn_mask=mask,
          flow_expert_inputs=flow_inputs,
          observation_key_keep=observation_keep,
          video_key_keep=video_keep,
      )
      cached_inputs, cached_kv = model.precompute_main_backbone_kv(
          observation, context, mask, observation_key_keep=observation_keep
      )
      per_token_timesteps = jnp.broadcast_to(_TIMESTEPS[:, None], (_BATCH_SIZE, 3 * _LATENT_HEIGHT * _LATENT_WIDTH))
      cached_velocity = model.video_velocity_from_observation_cache(
          observation, video, per_token_timesteps, context, mask, cached_inputs, cached_kv, video_key_keep=video_keep
      )
      extended_inputs, extended_kv = model.extend_observation_cache_with_video(
          cached_inputs, cached_kv, observation, video, _TIMESTEPS, context, mask, video_key_keep=video_keep
      )
      cached_action_velocity = model.run_flow_expert_from_cached_kv(extended_inputs, extended_kv, flow_inputs)
    np.testing.assert_allclose(cached_velocity, expected.video_velocity, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cached_action_velocity, expected.action_velocity, rtol=1e-5, atol=1e-5)

  def test_action_flow_subset_reads_no_absent_tile(self):
    with _cpu_mesh():
      model = self._video_source_flow_expert_model(candidate_action_token_layout="none")
      context, mask = _text()
      observation, video, subset_video = _latents(1, 2), _latents(3, 3), _latents(4, 3)

      def subset_action_velocity(observation, subset_video):
        return model(
            observation_latents=observation,
            actions=None,
            video_latents=video,
            timesteps=_TIMESTEPS,
            cross_attn_context=context,
            cross_attn_mask=mask,
            observation_key_keep=_camera_key_keep(2),
            video_key_keep=_camera_key_keep(3),
            action_flow_subset=ActionFlowSubset(
                row_stride=1,
                video_latents=subset_video,
                timesteps=jnp.zeros((_BATCH_SIZE,)),
                flow_expert_inputs={
                    "flow": {
                        "noised_input": _actions(5, num_candidates=1),
                        "diffusion_timestep": jnp.asarray([250.0, 600.0]),
                    }
                },
            ),
        ).action_velocity

      reference = subset_action_velocity(observation, subset_video)
      changed = subset_action_velocity(
          _with_absent_tiles_changed(observation, 11), _with_absent_tiles_changed(subset_video, 12)
      )
    np.testing.assert_allclose(changed, reference, rtol=1e-5, atol=1e-5)

  def test_splash_path_reads_no_absent_tile(self):
    width = _HEADS * _KERNEL_HEAD_DIM
    with _cpu_mesh():
      model = _build_joint(
          attention="splash",
          attention_head_dim=_KERNEL_HEAD_DIM,
          cross_attention_dim=width,
          connector_attention_head_dim=_KERNEL_HEAD_DIM,
          candidate_action_token_layout="none",
      )
      model.block_ops = dataclasses.replace(model.block_ops, splash_interpret=True)
      context = jax.random.normal(jax.random.key(3), (_BATCH_SIZE, _TEXT_TOKENS, width))
      mask = jnp.ones((_BATCH_SIZE, _TEXT_TOKENS), bool)
      observation, video = _latents(1, 2), _latents(3, 3)

      def velocity(observation, video):
        return model(
            observation_latents=observation,
            actions=None,
            video_latents=video,
            timesteps=_TIMESTEPS,
            cross_attn_context=context,
            cross_attn_mask=mask,
            observation_key_keep=_camera_key_keep(2),
            video_key_keep=_camera_key_keep(3),
        ).video_velocity

      with mock.patch.object(
          transformer_ltx2_joint, "norm_rope_heads", wraps=transformer_ltx2_joint.norm_rope_heads
      ) as fused_rope_heads:
        reference = velocity(observation, video)
        changed = velocity(_with_absent_tiles_changed(observation, 11), _with_absent_tiles_changed(video, 12))
      self.assertTrue(fused_rope_heads.called)
    for expected, actual in zip(_present_cells(reference), _present_cells(changed)):
      np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
  unittest.main()
