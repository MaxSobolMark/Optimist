"""Shared engine of the joint video + action DiTs.

Sequence packing: [candidate_action_0 || ... || candidate_action_{K-1}] [obs] [video], where each candidate action
holds its action tokens and, for the single-backbone value model, one readout token. Attention routing between the
streams is in `attention.route_blockwise_attention`.

`JointDiTBase` coordinates action and proprio tokens, depth truncation, the block loop, diagnostics and optional
Mixture-of-Transformers experts. Cached inference runs in `cache.py`. `JointLtxDiT` preserves the pretrained LTX-2.5
module names and supplies:

- `_prepare_inputs`: patchify, positions, per-stream timestep conditioning, text context.
- `block_ops`: a stateless `JointBlockOps` that runs one native block over all streams (self-attention through the
  shared routing, cross-attention, feed-forward), with the family's own fusion, residual and remat policy.
- `_positions_outside_video`: its rotary positions of tokens outside the video, from their times.
- `_video_positions` and `_video_conditioning` for the cached video stream, and the video output head `_video_output`.
- `attention_space`: the conventions expert tokens need to attend in the backbone's attention space.

Positions: observation and video tokens keep the family's pretrained positions. Every other token stands for the
robot's pose at one moment, and sits where a video frame of that moment would, in seconds after the current frame (the
last observation frame), in one patch cell just past the video grid, `(grid_height, grid_width)`:
- The observation proprio token holds the current pose, at 0.
- Action chunk step `s` holds the pose reached at step `s + 1`, so its token sits at
  `(s + 1) / action_steps_per_second`. This covers the backbone's candidate actions and every expert's tokens, and a
  flow expert's clean prefix (the action history, steps `-clean_prefix_steps - 1 .. -2`) as well: history, current
  pose and chunk form one evenly spaced sequence.
- A flow expert's proprio prefix (`MoTProprioPrefixSpec`, the state history) holds the pose at the current frame and at
  each lag before it: its current token sits at 0 and the token of a lag of `l` seconds at `-l`, whatever the rate of
  the action steps. They lie between the clean prefix and the chunk in token order, in either order of the prefix.
- A readout token sits one step after the last action of its candidate.
Experts attend only to main-backbone streams and their own tokens, never to each other, so they share the cell. Every
candidate action shares these positions, so RoPE does not encode the candidate index; attention routing already keeps
candidates from seeing each other.

The family constructor controls the whole initialization order and calls the `_build_*` helpers below at the points
where its parameter draws must happen, so that adding a family never changes another family's initialization.

Mixture-of-Transformers experts: a value expert produces the value readout in place of the main backbone's readout
token, and a flow expert produces the action velocity. Each expert has one narrow layer per main-backbone block, or
per leading block for a partial-depth expert (`MoTExpertSpec.num_layers`), and attends to configured
`MainBackboneKV` sources plus its own candidate-specific tokens. Main-backbone tokens never attend to experts, so
expert computation cannot affect video features. Clean value experts run when `actions` is present; flow experts
run when their entry is present in `flow_expert_inputs`. `truncate_to_expert_depth=True` stops the forward after the
deepest running expert; on `precompute_main_backbone_kv` it selects the deepest flow expert instead (use an explicit
`main_backbone_depth` to build a shallower cache that also covers value experts).
"""

import functools
from collections.abc import Sequence
from typing import Any, Callable, Literal, NamedTuple, NotRequired, Protocol, TypedDict, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax import nnx

from ..normalization_flax import FP32LayerNorm
from . import cache as _cache
from .attention import (
    AttentionKV,
    AttentionOp,
    MainBackboneKV,
    StreamAttentionOutputs,
    StreamQKV,
    concatenated_key_keep,
    count_nonfinite,
    route_blockwise_attention,
)
from .experts import (
    ActionTokenMlp,
    ApplyRotary,
    MoTExpert,
    MoTExpertSpec,
    MoTExpertState,
    MoTFlowExpert,
    MoTValueExpert,
)
from .mot_config import MoTProprioPrefixSpec, MoTSegmentOffsets, MoTSharedActionTokenInputSpec, MoTSpec

# Checkpoint name of the feed-forward output, which the `blocks_saving_feed_forward_output` checkpoint policy keeps
# saved.
FEED_FORWARD_OUTPUT = "feed_forward_output"


class StreamBatch(NamedTuple):
  """The three residual streams of a block: candidate actions (+ readouts), observation, and video.

  Each is `[batch, tokens, inner_dim]`; `value` may hold zero tokens, `obs` may be `None` after a block that skipped
  the observation outputs (see `JointBlockOps.joint_block`), and `video` is `None` in value-only mode.
  """

  value: jax.Array
  obs: jax.Array | None
  video: jax.Array | None


class RematPolicy(NamedTuple):
  """Execution options shared by every block.

  The recompute options are described on `JointDiTBase`. `fuse_stream_projections` lets a block project all its
  streams in one call; it is off with dropout, since a fused call would share one dropout mask across the streams.
  """

  recompute_attention_in_backward: bool
  fuse_stream_projections: bool


class PreparedModelInputs(NamedTuple):
  """Inputs prepared once for the block loop, the expert hooks, and the video head.

  `positions`, `layout` and `conditioning` are opaque to the engine and owned by the family: the observation and
  video token positions, the token-grid extents the family uses to place other tokens, and the per-stream timestep
  conditioning (observation tokens are always clean, at t=0). Without `main_backbone_latent_text`,
  `main_backbone_cross_attention_context` is the text context every latent's cross-attention reads (with the proprio
  token under `proprio_conditioning="cross_attention"`). `raw_text_context`/`raw_text_mask` are the family's text
  features without the main backbone's proprio token, from which experts build their own cross-attention contexts.
  """

  observation_tokens: jax.Array
  video_tokens: jax.Array | None
  positions: Any
  layout: Any
  conditioning: Any
  main_backbone_cross_attention_context: jax.Array
  main_backbone_cross_attention_mask: jax.Array | None
  raw_text_context: jax.Array
  raw_text_mask: jax.Array | None
  # The family's packed per-latent prompts, built from the forward's `LatentTextSlots`; None when every latent reads
  # `main_backbone_cross_attention_context`.
  main_backbone_latent_text: Any = None
  # `[batch, observation_tokens]` / `[batch, video_tokens]` key masks over the observation and video streams (see
  # `with_key_keep`); False hides a token from every attention as a key. None keeps every key.
  observation_key_keep: jax.Array | None = None
  video_key_keep: jax.Array | None = None


class LatentTextSlots(NamedTuple):
  """Per-latent prompts over one packed text buffer.

  `masks` is `[batch, slots, text_tokens]` boolean: slot `k` reads the buffer rows of its mask, as a single
  prompt reads the rows of its text mask. `latent_slots` is `[batch, latents]` int32: the slot each observation
  then video latent cross-attends to. `per_sample` (a Python bool, fixed at trace time) packs every sample's prompts
  on their own with no capacity limits instead of in the family's training groups of samples.
  """

  masks: jax.Array
  latent_slots: jax.Array
  per_sample: bool = False


class JointOutput(NamedTuple):
  """Return type of a joint backbone's forward.

  `video_velocity` is `[batch, output_channels, num_prediction_frames, height, width]` or `None` in value-only mode
  (`video_latents=None`) and on a depth-truncated forward. `action_features` is `[batch, num_candidate_actions,
  action_horizon, inner_dim]` and exists only when candidate actions carry readouts. `readout_features` is `[batch,
  num_candidate_actions, readout_dim]`, from either those tokens or the one MoT value expert that ran.
  `action_velocity` is `[batch, num_candidate_actions, action_horizon, action_dim]`, from the MoT flow expert.
  `block_diagnostics` is `None` unless the caller passed `return_block_diagnostics=True`. With `action_flow_subset`,
  `action_velocity` is the subset's: `[subset, 1, action_horizon, action_dim]`. `expert_readouts` maps the name of
  every clean value expert that ran to its `[batch, num_candidate_actions, readout_dim]` readout (empty when none
  ran); when several ran, `readout_features` is `None`, since no one of them is the forward's readout.
  """

  video_velocity: jax.Array | None
  action_features: jax.Array | None
  readout_features: jax.Array | None
  block_diagnostics: dict[str, jax.Array] | None = None
  action_velocity: jax.Array | None = None
  # The video tokens after the final norm and modulation, before the output projection: `[batch, num_video_tokens,
  # inner_dim]`, returned instead of `video_velocity` when the caller passes `return_video_hidden=True`.
  video_hidden: jax.Array | None = None
  expert_readouts: dict[str, jax.Array] | None = None


class ActionValueOutputs(NamedTuple):
  """The candidate-action outputs of a forward; the fields match `JointOutput`'s."""

  action_features: jax.Array | None
  readout_features: jax.Array | None
  action_velocity: jax.Array | None
  expert_readouts: dict[str, jax.Array]


class FlowExpertInput(TypedDict):
  """Inputs of one flow expert.

  `noised_input` is `[batch, num_candidate_actions, action_horizon, action_dim]` and `diffusion_timestep` is
  `[batch]`. `expert_proprio` (`[batch, expert_proprio_dim]`) is required exactly when the backbone sets
  `expert_proprio_dim` and the expert's spec has no `proprio_prefix`; an expert with one reads its proprioception
  from the three `proprio_prefix_*` fields only, takes no backbone-proprio fallback, and rejects `expert_proprio`.
  `future_visible` (`[batch]` booleans) hides the expert's video attention source on the
  examples where it is false. `clean_prefix` (`[batch, clean_prefix_steps, action_dim]`) is required exactly when
  the expert's spec sets `clean_prefix_steps`; `clean_prefix_is_pad` (`[batch, clean_prefix_steps]` booleans)
  optionally hides its padded steps. `proprio_prefix_current` (`[batch, current_dim]`), `proprio_prefix_lags`
  (`[batch, num_lags, lag_dim]`) and `proprio_prefix_lags_is_pad` (`[batch, num_lags]` booleans, true where a lag
  reaches before the start of the episode) are required exactly when the expert's spec sets `proprio_prefix`. The
  rows of `proprio_prefix_lags` and `proprio_prefix_lags_is_pad` are in token order, which the prefix's `order` sets
  (see `MoTProprioPrefixSpec`).
  """

  noised_input: jax.Array
  diffusion_timestep: jax.Array
  expert_proprio: NotRequired[jax.Array]
  future_visible: NotRequired[jax.Array]
  clean_prefix: NotRequired[jax.Array]
  clean_prefix_is_pad: NotRequired[jax.Array]
  proprio_prefix_current: NotRequired[jax.Array]
  proprio_prefix_lags: NotRequired[jax.Array]
  proprio_prefix_lags_is_pad: NotRequired[jax.Array]


FlowExpertInputsByName = dict[str, FlowExpertInput]
ExpertStates = tuple[MoTExpertState | None, ...]


class ActionFlowSubset(NamedTuple):
  """Flow-expert inputs for every `row_stride`-th sample of a forward, with a video stream of their own.

  The experts read those samples' observation K/V from the forward's own blocks (observation tokens never attend to
  video tokens and are conditioned at t=0) and the K/V of `video_latents` at `timesteps`, e.g. clean dataset futures
  at t=0 while the forward's video stream is noised for a video loss. Both run block by block in one loop, so each
  block's weights and gradients serve both. The subset takes the forward's text context, mask and proprio at its
  rows; its video stream cross-attends to the single prompt `cross_attn_mask` selects, not to per-latent prompts.
  `video_latents` is `[subset, C, T, H, W]`, `timesteps` `[subset]`, and `flow_expert_inputs` is sized for the subset.
  """

  row_stride: int
  video_latents: jax.Array
  timesteps: jax.Array
  flow_expert_inputs: FlowExpertInputsByName


class _ActionFlowSubsetStream(NamedTuple):
  """An `ActionFlowSubset`'s prepared inputs, video-stream tokens and flow-expert states as the block loop advances."""

  row_stride: int
  inputs: PreparedModelInputs
  x_video: jax.Array
  expert_states: ExpertStates


def _take_batch_rows(x: jax.Array, *, row_stride: int) -> jax.Array:
  """Every `row_stride`-th row, kept sharded over the batch: a strided slice alone would replicate it over the FSDP
  axis of the batch sharding."""
  return jax.lax.with_sharding_constraint(
      x[::row_stride], nn.logical_to_mesh_axes(("activation_batch",) + (None,) * (x.ndim - 1))
  )


# The shared block-wise routing, bound to one block's routing arguments: maps the block's attention op and the
# value, observation and (optional) video streams' queries, keys and values to the routed attention outputs and
# the layer's K/V.
RouteFn = Callable[
    [AttentionOp, StreamQKV, StreamQKV, StreamQKV | None], tuple[StreamAttentionOutputs, MainBackboneKV]
]


class AttentionSpace(NamedTuple):
  """How tokens outside the main backbone (expert tokens) attend in its multi-head attention space.

  `apply_rotary(query, key, positions)` rotates `[batch, heads, tokens, head_dim]` queries and keys by the family's
  rotary encoding at `positions` (as returned by the family's position hooks).
  """

  num_heads: int
  head_dim: int
  apply_rotary: ApplyRotary


class BlockStepOutput(NamedTuple):
  """One block's updated streams, its main-backbone K/V, and its intra-block non-finite counts."""

  streams: StreamBatch
  main_backbone_kv: MainBackboneKV
  diagnostics: dict[str, jax.Array]


class _BlockDiagnostics:
  """Collect non-finite counts during tracing. The first slot covers the input streams before block zero."""

  def __init__(self, streams: StreamBatch, *, has_experts: bool):
    self.has_experts = has_experts
    self.observation = [count_nonfinite(streams.obs)]
    self.value = [count_nonfinite(streams.value)]
    self.expert = [jnp.zeros((), jnp.int32) if has_experts else self.value[0]]
    self.intra: dict[str, jax.Array] = {}

  def record(
      self,
      layer: int,
      streams: StreamBatch,
      backbone_counts: dict[str, jax.Array],
      expert_counts: dict[str, jax.Array],
  ) -> None:
    self.observation.append(count_nonfinite(streams.obs))
    self.value.append(count_nonfinite(streams.value))
    # Beyond the deepest running expert there are no post-MLP counts, so the slot is zero.
    self.expert.append(
        sum((v for k, v in expert_counts.items() if k.endswith("_post_mlp_nonfinite")), jnp.zeros((), jnp.int32))
        if self.has_experts
        else self.value[-1]
    )
    for name, count in {**backbone_counts, **expert_counts}.items():
      self.intra[f"intra_b{layer:02d}_{name}"] = count

  def metrics(self) -> dict[str, jax.Array]:
    return {
        "block_obs_nonfinite": jnp.stack(self.observation),
        "block_value_nonfinite": jnp.stack(self.value),
        "block_expert_nonfinite": jnp.stack(self.expert),
        **self.intra,
    }


@runtime_checkable
class JointBlockOps(Protocol):
  """A family's stateless execution of one native block over the packed streams."""

  def joint_block(
      self,
      block: nnx.Module,
      streams: StreamBatch,
      inputs: PreparedModelInputs,
      candidate_positions: Any,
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
    """Run `block` over all streams, with self-attention routed through `route`.

    The block calls `route` once, on its projected, Q/K-normalized and rotated streams, and returns the
    `MainBackboneKV` that `route` produced. Without candidate-action tokens a family may instead run its
    own attention core with the same routing (LTX's splash path) and build the `MainBackboneKV` itself.
    `candidate_positions` are one candidate action's positions from `_candidate_action_positions` (the block
    tiles them over the candidates), or `None` without candidate-action tokens. `recompute_ffn` recomputes
    this block's feed-forward in the backward. With `observation_outputs_needed=False` the family may skip the
    observation tokens' outputs (they still supply this block's K/V); the returned `obs` stream may then be
    `None` or stale and must not be read.

    The returned diagnostics are `{phase}_{stream}_nonfinite` counts; the engine keeps them live in the graph when
    the caller requests block diagnostics.
    """
    ...

  def video_stream_block(
      self,
      block: nnx.Module,
      cached_kv: MainBackboneKV,
      x_video: jax.Array,
      video_positions: Any,
      video_conditioning: Any,
      context: jax.Array,
      context_mask: jax.Array | None,
      group_size: int,
      video_key_keep: jax.Array | None = None,
      latent_text: Any = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run `block` over the video tokens alone against `cached_kv`'s observation K/V, with dropout disabled.

    Each cached row serves `group_size` consecutive rows of `x_video` and `context`. No candidate-action tokens take
    part. With `latent_text` (a `PreparedModelInputs.main_backbone_latent_text` over `x_video`'s rows), each video
    latent cross-attends to its own packed prompt instead of `context`, which is then None. The video queries attend
    to no observation key `cached_kv.obs_key_keep` drops and no video key `video_key_keep` (`[batch, video_tokens]`)
    drops. Returns the updated video tokens and this block's
    pre-self-attention video key and value, each `[batch, heads, video_tokens, head_dim]`, with the key
    Q/K-normalized and rotated like `MainBackboneKV`'s.
    """
    ...


class JointDiTBase(nnx.Module):
  """Family-independent part of a joint video + action DiT; see the module docstring.

  `proprio_conditioning` picks how `proprio` reaches the backbone: `"cross_attention"` appends one token to the
  text context, and `"observation_token"` appends one token to the observation stream, where the video tokens,
  candidate-action tokens, and experts configured to read observations attend to it through the observation K/V.

  `candidate_action_token_layout` controls which candidate-action tokens the main backbone carries.
  `"actions_and_readout"` is the single-backbone value model, `"actions"` provides readout-free action conditioning and
  expert K/V, and `"none"` omits candidate-action tokens. With experts the value and action outputs live on them.
  `action_steps_per_second` is the rate of the action chunk's steps, which places candidate-action and expert tokens
  in time (see the module docstring); a model with either needs it.

  Three options trade backward-pass compute for activation memory; results agree with the default to float
  rounding, and all three require `dropout=0`:
  - `recompute_attention_in_backward` recomputes, in the backward, each block's self-attention between the Q/K/V
    projections and the output projection, and the attention call of its cross-attention module.
  - `recompute_ffn_last_blocks` recomputes the feed-forward of that many of the last blocks that run.
  - `recompute_blocks_in_backward` recomputes every block's forward in the backward, saving only the streams
    entering each block: the least activation memory, for one extra forward of the stack. Under it, the first
    `blocks_saving_feed_forward_output` blocks also save their feed-forward output, whose recompute only serves
    the gradient of its gate, and the last `last_blocks_without_recompute` blocks that run keep all their
    activations instead.

  With `expert_proprio_dim` set, every expert's proprio encoder takes its own `[batch, expert_proprio_dim]` vector
  instead of the backbone's `proprio_dim` one: flow experts read it from their
  `flow_expert_inputs["expert_proprio"]` and value experts from the `value_expert_proprio` forward argument. The
  main backbone's own proprio conditioning is unaffected. A flow expert whose spec sets `proprio_prefix` is the
  exception: it builds no vector encoder and reads proprioception only from the per-token `proprio_prefix_*` fields of
  its flow input.
  """

  # Set by the family: its native blocks, its latent patch size `(time, height, width)`, its stateless block
  # operations and its attention-space conventions.
  blocks: Sequence[nnx.Module]
  patch_size: tuple[int, int, int]
  block_ops: JointBlockOps
  attention_space: AttentionSpace

  # ─── construction helpers (called by the family constructor, in its order) ─

  def _init_joint_settings(
      self,
      *,
      action_dim: int,
      action_horizon: int,
      proprio_dim: int | None,
      proprio_conditioning: Literal["cross_attention", "observation_token"],
      num_attention_heads: int,
      attention_head_dim: int,
      num_layers: int,
      text_dim: int,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: jax.lax.Precision | None,
      eps: float,
      dropout: float,
      candidate_action_token_layout: Literal["none", "actions", "actions_and_readout"],
      mot_config: MoTSpec | None,
      expert_proprio_dim: int | None,
      action_steps_per_second: float | None,
      recompute_attention_in_backward: bool,
      recompute_ffn_last_blocks: int,
      recompute_blocks_in_backward: bool = False,
      blocks_saving_feed_forward_output: int = 0,
      last_blocks_without_recompute: int = 0,
  ) -> None:
    """Validate and store the settings shared by every family. Creates no parameters."""
    if not 0 <= recompute_ffn_last_blocks <= num_layers:
      raise ValueError(f"recompute_ffn_last_blocks must be in [0, {num_layers}], got {recompute_ffn_last_blocks}.")
    for name, value in (
        ("blocks_saving_feed_forward_output", blocks_saving_feed_forward_output),
        ("last_blocks_without_recompute", last_blocks_without_recompute),
    ):
      if not 0 <= value <= num_layers:
        raise ValueError(f"{name} must be in [0, {num_layers}], got {value}.")
      if value and not recompute_blocks_in_backward:
        raise ValueError(f"{name} refines recompute_blocks_in_backward, which is off.")
    if dropout != 0.0 and (
        recompute_attention_in_backward or recompute_ffn_last_blocks or recompute_blocks_in_backward
    ):
      raise ValueError("Backward recomputation replays the forward, so it requires dropout=0.")
    if proprio_conditioning not in ("cross_attention", "observation_token"):
      raise ValueError(
          f"proprio_conditioning must be 'cross_attention' or 'observation_token', got {proprio_conditioning!r}"
      )
    if candidate_action_token_layout not in ("none", "actions", "actions_and_readout"):
      raise ValueError(
          "candidate_action_token_layout must be 'none', 'actions', or 'actions_and_readout', "
          f"got {candidate_action_token_layout!r}"
      )
    if mot_config is not None and not isinstance(mot_config, MoTSpec):
      raise TypeError(f"mot_config must be a MoTSpec, got {type(mot_config).__name__}")
    if action_steps_per_second is not None and action_steps_per_second <= 0:
      raise ValueError(f"action_steps_per_second must be positive, got {action_steps_per_second}.")
    if expert_proprio_dim is not None:
      if expert_proprio_dim <= 0:
        raise ValueError(f"expert_proprio_dim must be positive, got {expert_proprio_dim}.")
      if mot_config is None:
        raise ValueError("expert_proprio_dim requires MoT experts.")
      if not any(expert.modulation == "adaln" for expert in mot_config.experts):
        raise ValueError("expert_proprio_dim requires a flow expert.")
      if any(not expert.expert_specific_cross_attention for expert in mot_config.experts):
        raise ValueError("expert_proprio_dim requires expert-specific cross-attention.")
    self.recompute_ffn_last_blocks = recompute_ffn_last_blocks
    self.recompute_blocks_in_backward = recompute_blocks_in_backward
    self.blocks_saving_feed_forward_output = blocks_saving_feed_forward_output
    self.last_blocks_without_recompute = last_blocks_without_recompute
    self.remat = RematPolicy(
        recompute_attention_in_backward=recompute_attention_in_backward,
        fuse_stream_projections=dropout == 0.0,
    )
    self.action_dim = action_dim
    self.action_horizon = action_horizon
    self.proprio_dim = proprio_dim
    self.proprio_conditioning = proprio_conditioning
    self.num_attention_heads = num_attention_heads
    self.attention_head_dim = attention_head_dim
    self.inner_dim = num_attention_heads * attention_head_dim
    self.num_layers = num_layers
    self.text_dim = text_dim
    self.dtype = dtype
    self.weights_dtype = weights_dtype
    self.precision = precision
    self.eps = eps
    self.dropout_rate = dropout
    self.candidate_action_token_layout = candidate_action_token_layout
    self.mot_spec = mot_config
    self.expert_proprio_dim = expert_proprio_dim
    self.action_steps_per_second = action_steps_per_second
    if action_steps_per_second is None and self._has_action_tokens:
      raise ValueError("Candidate-action and expert tokens need action_steps_per_second to place them in time.")

  @property
  def _has_observation_proprio_token(self) -> bool:
    return self.proprio_dim is not None and self.proprio_conditioning == "observation_token"

  @property
  def _has_action_tokens(self) -> bool:
    """Whether the model carries candidate-action or expert tokens, which are placed by the action steps' times."""
    return self.candidate_action_token_layout != "none" or self.mot_spec is not None

  def _build_candidate_action_modules(self, rngs: nnx.Rngs, action_embedder_hidden_dim_mult: int) -> None:
    """The action embedder, readout token and readout norm of the `"actions_and_readout"` layout."""
    self.action_token_embed = nnx.data(None)
    self.readout_token = nnx.data(None)
    self.readout_norm = nnx.data(None)
    if self.candidate_action_token_layout == "actions_and_readout":
      self.action_token_embed = ActionTokenMlp(
          rngs=rngs,
          action_dim=self.action_dim,
          hidden_dim=self.inner_dim * action_embedder_hidden_dim_mult,
          out_dim=self.inner_dim,
          dtype=self.dtype,
          weights_dtype=self.weights_dtype,
          precision=self.precision,
      )
      self.readout_token = nnx.Param(jnp.zeros((1, self.inner_dim), dtype=self.weights_dtype))
      # The value head skips the video head's norm, so without this the readout
      # sees unnormalized token activations and produces huge logits at init.
      self.readout_norm = FP32LayerNorm(rngs=rngs, dim=self.inner_dim, eps=self.eps, elementwise_affine=True)

  def _build_cross_attention_proprio(self, rngs: nnx.Rngs) -> None:
    """The zero-initialized proprio encoder that appends one token to the text context."""
    self.proprio_encoder = nnx.data(None)
    if self.proprio_dim is not None and self.proprio_conditioning == "cross_attention":
      self.proprio_encoder = nnx.Linear(
          rngs=rngs,
          in_features=self.proprio_dim,
          out_features=self.text_dim,
          dtype=self.dtype,
          param_dtype=self.weights_dtype,
          precision=self.precision,
          kernel_init=nnx.initializers.zeros,
          bias_init=nnx.initializers.zeros,
      )

  def _build_readout_free_action_embedder(self, rngs: nnx.Rngs, action_embedder_hidden_dim_mult: int) -> None:
    """The action embedder of the readout-free `"actions"` layout; its name matches optimist's warm-start pattern."""
    self.main_backbone_action_token_embed = nnx.data(None)
    if self.candidate_action_token_layout == "actions":
      self.main_backbone_action_token_embed = ActionTokenMlp(
          rngs=rngs,
          action_dim=self.action_dim,
          hidden_dim=self.inner_dim * action_embedder_hidden_dim_mult,
          out_dim=self.inner_dim,
          dtype=self.dtype,
          weights_dtype=self.weights_dtype,
          precision=self.precision,
      )

  def _build_observation_proprio(self, rngs: nnx.Rngs) -> None:
    """The zero-initialized proprio embedder that appends one token to the observation stream."""
    self.proprio_token_embed = nnx.data(None)
    if self._has_observation_proprio_token:
      self.proprio_token_embed = nnx.Linear(
          rngs=rngs,
          in_features=self.proprio_dim,
          out_features=self.inner_dim,
          dtype=self.dtype,
          param_dtype=self.weights_dtype,
          precision=self.precision,
          kernel_init=nnx.initializers.zeros,
          bias_init=nnx.initializers.zeros,
      )

  def _expert_vector_proprio_dim(self, expert_spec: MoTExpertSpec) -> int | None:
    """The `proprio_dim` an expert is built with.

    None for an expert with `proprio_prefix`, which reads proprioception only through its prefix tokens and never
    falls back to the backbone's `proprio`. Otherwise `expert_proprio_dim`, falling back to the backbone's
    `proprio_dim`.
    """
    if expert_spec.proprio_prefix is not None:
      return None
    return self.proprio_dim if self.expert_proprio_dim is None else self.expert_proprio_dim

  def _build_experts(self, rngs: nnx.Rngs, expert_layer_kwargs: dict[str, Any]) -> None:
    """The MoT experts of `mot_spec`, separate from the pretrained backbone parameters: those that train under
    `mot_experts`, and their Polyak targets (`MoTExpertSpec.polyak_target_of`) under `mot_target_experts`, each
    starting as a copy of the expert it follows.

    `expert_layer_kwargs` carries the family's attention-module settings for the expert layers.
    """
    self.mot_experts = nnx.data(None)
    self.mot_target_experts = nnx.data(None)
    if self.mot_spec is None:
      return
    expert_kwargs = {
        "num_layers": self.num_layers,
        "num_heads": self.num_attention_heads,
        "head_dim": self.attention_head_dim,
        "action_dim": self.action_dim,
        "action_horizon": self.action_horizon,
        "text_dim": self.text_dim,
        "eps": self.eps,
        "dropout": self.dropout_rate,
        "dtype": self.dtype,
        "weights_dtype": self.weights_dtype,
        "precision": self.precision,
        **expert_layer_kwargs,
    }

    def build_expert(expert_spec: MoTExpertSpec) -> MoTValueExpert | MoTFlowExpert:
      return (MoTFlowExpert if expert_spec.modulation == "adaln" else MoTValueExpert)(
          rngs=rngs,
          spec=expert_spec,
          proprio_dim=self._expert_vector_proprio_dim(expert_spec),
          **expert_kwargs,
      )

    self.mot_experts = nnx.data(
        [build_expert(expert_spec) for expert_spec in self.mot_spec.experts if expert_spec.polyak_target_of is None]
    )
    # Built after every expert that trains, wherever the spec lists them: the experts that train then draw the same
    # initialization from `rngs` whether or not the spec has Polyak targets.
    target_specs = [expert_spec for expert_spec in self.mot_spec.experts if expert_spec.polyak_target_of is not None]
    if target_specs:
      self.mot_target_experts = nnx.data([build_expert(expert_spec) for expert_spec in target_specs])
      for target_expert in self.mot_target_experts:
        nnx.update(target_expert, nnx.state(self._online_expert_of(target_expert), nnx.Param))
    needs_main_backbone_action_tokens = any(
        expert.uses_shared_action_tokens or any(source.stream == "action" for source in expert.spec.attention_sources)
        for expert in self.mot_experts
    )
    if needs_main_backbone_action_tokens and self.candidate_action_token_layout != "actions":
      raise ValueError(
          "an expert with shared action tokens or an 'action' attention source requires "
          "main-backbone candidate-action tokens"
      )

  @property
  def _experts(self) -> list[MoTValueExpert | MoTFlowExpert]:
    """Every expert: those that train, then the Polyak targets (`MoTExpertSpec.polyak_target_of`)."""
    if self.mot_experts is None:
      return []
    return [*self.mot_experts, *([] if self.mot_target_experts is None else self.mot_target_experts)]

  def _online_expert_of(self, target_expert: MoTValueExpert) -> MoTValueExpert:
    """The expert that trains and that `target_expert` follows (`MoTExpertSpec.polyak_target_of`)."""
    (online_expert,) = (
        expert for expert in self.mot_experts if expert.spec.name == target_expert.spec.polyak_target_of
    )
    return online_expert

  def polyak_update_target_experts(self, decay: float) -> None:
    """Move every Polyak target expert toward the expert it follows: `target = decay * target + (1 - decay) *
    online`, computed in float32 and stored in the target's dtype. The backbone never calls this: the trainer does,
    after each optimizer step. Without Polyak targets it does nothing."""
    if self.mot_target_experts is None:
      return
    for target_expert in self.mot_target_experts:
      target_params = nnx.state(target_expert, nnx.Param)
      online_params = nnx.state(self._online_expert_of(target_expert), nnx.Param)
      nnx.update(
          target_expert,
          jax.tree.map(
              lambda target, online: (
                  decay * target.astype(jnp.float32) + (1.0 - decay) * online.astype(jnp.float32)
              ).astype(target.dtype),
              target_params,
              online_params,
          ),
      )

  # ─── family hooks ─────────────────────────────────────────────────────────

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
    """Embed the observation and video latents and build their positions, timestep conditioning and text context.

    Arguments follow `__call__`: `timesteps` is `[batch]` or `[batch, timestep_tokens]`, uniform within each row,
    and conditions the video stream (the observation stream is conditioned at t=0). `proprio` joins the text context
    or the observation stream according to `proprio_conditioning`.
    """
    raise NotImplementedError

  def with_key_keep(
      self,
      inputs: PreparedModelInputs,
      observation_key_keep: jax.Array | None,
      video_key_keep: jax.Array | None,
      *,
      proprio: jax.Array | None = None,
  ) -> PreparedModelInputs:
    """`inputs` with key masks over its observation and video latent tokens.

    `observation_key_keep` is `[batch, observation_latent_tokens]` and `video_key_keep`
    `[batch, video_latent_tokens]`, one entry per patchified latent token in (time, height, width) order; False hides
    that token from every attention as a key (the tiles of a camera a sample does not have). Tokens the family
    appends to the observation stream after its latent tokens (an observation-token proprio) stay visible.
    Pass the same `proprio` used to prepare the observation to account for that appended token.
    """
    if observation_key_keep is not None:
      batch_size, num_obs_tokens = inputs.observation_tokens.shape[:2]
      has_proprio_token = self._has_observation_proprio_token and proprio is not None
      expected_shape = (batch_size, num_obs_tokens - int(has_proprio_token))
      if observation_key_keep.shape != expected_shape:
        raise ValueError(
            f"observation_key_keep has shape {observation_key_keep.shape}, expected {expected_shape}."
        )
      observation_key_keep = observation_key_keep.astype(bool)
      if has_proprio_token:
        observation_key_keep = jnp.concatenate([observation_key_keep, jnp.ones((batch_size, 1), dtype=bool)], axis=1)
    if video_key_keep is not None:
      if inputs.video_tokens is None or video_key_keep.shape != inputs.video_tokens.shape[:2]:
        raise ValueError(
            f"video_key_keep {video_key_keep.shape} does not match the video stream "
            f"{None if inputs.video_tokens is None else inputs.video_tokens.shape[:2]}."
        )
      video_key_keep = video_key_keep.astype(bool)
    return inputs._replace(observation_key_keep=observation_key_keep, video_key_keep=video_key_keep)

  def _positions_outside_video(self, layout: Any, seconds_after_current_frame: np.ndarray) -> Any:
    """The family's rotary positions of tokens outside the video, one per entry of `seconds_after_current_frame`.

    Each token sits where a video frame at that time would, in the state cell `(grid_height, grid_width)` of the
    latent patch grid that `layout` describes. Only the position helpers below call it, so the time and cell
    conventions stay in the engine.
    """
    raise NotImplementedError

  def _video_positions(self, inputs: PreparedModelInputs) -> Any:
    """Positions of the video tokens alone, for the cached video stream."""
    raise NotImplementedError

  def _video_conditioning(self, inputs: PreparedModelInputs) -> Any:
    """The video stream's timestep conditioning, for the cached video stream."""
    raise NotImplementedError

  def _cached_latent_text_for_video_step(
      self, cached_inputs: PreparedModelInputs, inputs: PreparedModelInputs, group_size: int
  ) -> Any:
    """`cached_inputs`' packed per-latent prompts for a cached video step on `inputs`' rows.

    Each cached row's prompts are repeated over its group of `group_size` consecutive rows, and the prediction
    latents' prompts take the modulation of `inputs`' video timesteps.
    """
    raise NotImplementedError

  def _video_output(self, x_video: jax.Array, inputs: PreparedModelInputs, video_latents: jax.Array) -> jax.Array:
    """Final norm, output projection and unpatchify of the video tokens into a latent-space velocity."""
    raise NotImplementedError

  def _video_hidden(self, x_video: jax.Array, inputs: PreparedModelInputs) -> jax.Array:
    """The video tokens after the final norm and modulation, `[batch, num_video_tokens, inner_dim]`: the input of the
    output projection."""
    raise NotImplementedError

  # ─── positions outside the video ──────────────────────────────────────────

  def _action_token_seconds(self, num_tokens: int, *, clean_prefix_steps: int = 0) -> np.ndarray:
    """Seconds after the current frame of one candidate's tokens: a clean prefix, then actions and any readouts.

    The token of chunk step `s` sits at `(s + 1) / action_steps_per_second`, when that step's pose is reached. The
    prefix holds steps `-clean_prefix_steps - 1 .. -2` and the rest steps `0, 1, ...`, so a readout following the
    actions sits one step after the last of them.
    """
    assert self.action_steps_per_second is not None, "checked at construction"
    assert 0 <= clean_prefix_steps <= num_tokens
    chunk_steps = np.concatenate([
        np.arange(-clean_prefix_steps - 1, -1, dtype=np.float64),
        np.arange(num_tokens - clean_prefix_steps, dtype=np.float64),
    ])
    return (chunk_steps + 1) / self.action_steps_per_second

  def _proprio_positions(self, layout: Any) -> Any:
    """Positions of the observation proprio token, the current pose."""
    return self._positions_outside_video(layout, np.zeros(1))

  def _candidate_action_positions(self, layout: Any, *, tokens_per_candidate_action: int) -> Any:
    """Positions of one candidate action's tokens (plus its readout), shared by every candidate."""
    return self._positions_outside_video(layout, self._action_token_seconds(tokens_per_candidate_action))

  def _expert_positions(
      self,
      layout: Any,
      *,
      segment_offsets: MoTSegmentOffsets,
      proprio_prefix: MoTProprioPrefixSpec | None,
      num_candidate_actions: int,
  ) -> Any:
    """Positions of one expert's tokens, repeated for each of `num_candidate_actions` candidates.

    `segment_offsets` (`MoTExpertSpec.segment_offsets`) says where each segment of one candidate's tokens starts. The
    clean action prefix, the chunk and the readouts follow `_action_token_seconds`. The proprio tokens (the current
    proprioception and the lags, in the token order of `proprio_prefix.order`) sit between the prefix and the chunk,
    at the pose they hold: the current token at 0 and the token of a lag `l` seconds back at `-l`.
    """
    clean_prefix_steps = segment_offsets.proprio - segment_offsets.clean_prefix
    num_proprio_tokens = segment_offsets.chunk - segment_offsets.proprio
    if proprio_prefix is None:
      assert num_proprio_tokens == 0
      proprio_seconds = np.zeros(0, dtype=np.float64)
    else:
      assert num_proprio_tokens == proprio_prefix.num_tokens
      proprio_seconds = -np.asarray(proprio_prefix.token_seconds_before_now, dtype=np.float64)
    action_seconds = self._action_token_seconds(
        segment_offsets.total - num_proprio_tokens, clean_prefix_steps=clean_prefix_steps
    )
    seconds = np.concatenate([
        action_seconds[:clean_prefix_steps],
        proprio_seconds,
        action_seconds[clean_prefix_steps:],
    ])
    return self._positions_outside_video(layout, np.tile(seconds, num_candidate_actions))

  # ─── candidate actions ────────────────────────────────────────────────────

  def _build_candidate_action_tokens(self, actions: jax.Array, dtype: jnp.dtype) -> tuple[jax.Array, int, int]:
    """Pack the configured main-backbone candidate-action stream.

    Returns the packed `[batch, num_candidate_actions * tokens_per_candidate_action, inner_dim]` tokens in
    candidate-action order, `num_candidate_actions`, and `tokens_per_candidate_action`.
    """
    batch_size, num_candidate_actions, _, _ = actions.shape
    if self.candidate_action_token_layout == "actions_and_readout":
      assert self.action_token_embed is not None
      assert self.readout_token is not None
      action_tokens = self.action_token_embed(actions.astype(dtype))
      readout = jnp.broadcast_to(
          self.readout_token.value[None, None, :, :],
          (batch_size, num_candidate_actions, 1, self.inner_dim),
      ).astype(dtype)
      tokens_by_candidate_action = jnp.concatenate([action_tokens, readout], axis=2)
    else:
      assert self.candidate_action_token_layout == "actions"
      assert self.main_backbone_action_token_embed is not None
      tokens_by_candidate_action = self.main_backbone_action_token_embed(actions.astype(dtype))
    tokens_per_candidate_action = tokens_by_candidate_action.shape[2]
    return (
        tokens_by_candidate_action.reshape(
            batch_size, num_candidate_actions * tokens_per_candidate_action, self.inner_dim
        ),
        num_candidate_actions,
        tokens_per_candidate_action,
    )

  # ─── one block ────────────────────────────────────────────────────────────

  def _block_checkpoint_policy(self, layer_idx: int, num_blocks_to_run: int) -> Any:
    """The `jax.checkpoint` policy of a block under `recompute_blocks_in_backward`, or None to save everything."""
    if not self.recompute_blocks_in_backward or layer_idx >= num_blocks_to_run - self.last_blocks_without_recompute:
      return None
    if layer_idx < self.blocks_saving_feed_forward_output:
      return jax.checkpoint_policies.save_only_these_names(FEED_FORWARD_OUTPUT)
    return jax.checkpoint_policies.nothing_saveable

  def _joint_block_forward(
      self,
      block: nnx.Module,
      streams: StreamBatch,
      inputs: PreparedModelInputs,
      candidate_positions: Any,
      num_candidate_actions: int,
      tokens_per_candidate_action: int,
      deterministic: bool,
      rngs: nnx.Rngs | None,
      video_action_eligibility_mask: jax.Array | None = None,
      video_action_token_mask: jax.Array | None = None,
      recompute_ffn: bool = False,
      observation_outputs_needed: bool = True,
      checkpoint_policy: Any = None,
  ) -> BlockStepOutput:
    """One block over the packed streams: the family's block, routing through the shared attention.

    With a `checkpoint_policy` (see `_block_checkpoint_policy`) the block recomputes in the backward what the
    policy does not save.
    """
    route = functools.partial(
        route_blockwise_attention,
        num_candidate_actions=num_candidate_actions,
        tokens_per_candidate_action=tokens_per_candidate_action,
        action_horizon=self.action_horizon,
        # A forward or cache without candidate actions has no action K/V to expose; `None` makes an expert's
        # 'action' attention source fail instead of attending to zero keys.
        expose_action_kv=self.candidate_action_token_layout == "actions" and tokens_per_candidate_action > 0,
        video_action_eligibility_mask=video_action_eligibility_mask,
        video_action_token_mask=video_action_token_mask,
        obs_key_keep=inputs.observation_key_keep,
        video_key_keep=inputs.video_key_keep,
        deterministic=deterministic,
    )

    def run_block(streams: StreamBatch) -> BlockStepOutput:
      return self.block_ops.joint_block(
          block,
          streams,
          inputs,
          candidate_positions,
          route,
          num_candidate_actions=num_candidate_actions,
          tokens_per_candidate_action=tokens_per_candidate_action,
          remat=self.remat,
          recompute_ffn=recompute_ffn,
          deterministic=deterministic,
          rngs=rngs,
          observation_outputs_needed=observation_outputs_needed,
      )

    if checkpoint_policy is not None:
      run_block = jax.checkpoint(run_block, policy=checkpoint_policy)
    return run_block(streams)

  # ─── experts ──────────────────────────────────────────────────────────────

  def _attention_sources_for_expert(
      self, main_backbone_kv: MainBackboneKV, expert_spec: MoTExpertSpec, future_visible: jax.Array | None
  ) -> tuple[AttentionKV | None, AttentionKV | None, jax.Array | None]:
    """Select and gradient-gate an expert's main-backbone attention sources.

    Returns the shared source (observation then video K/V, seen by every candidate action), the candidate-specific
    source (main-backbone action K/V), and the shared source's `[batch, shared source tokens]` key mask. The mask
    hides the keys `main_backbone_kv`'s key masks drop and the video keys where `future_visible` is false, and is
    `None` when every key stays visible. The shared order is fixed regardless of how the spec lists its sources,
    and a single shared source is passed on as-is, so a single-source expert reads the main backbone's exact
    tensors.

    `gradient="stop_gradient"` cuts a source only at the expert boundary; main-backbone consumers retain the
    original tensor. Shared action-token inputs are gated separately when expert states are initialized.
    """
    source_kv_by_stream: dict[str, AttentionKV] = {}
    for source in expert_spec.attention_sources:
      if source.stream == "obs":
        source_kv = AttentionKV(main_backbone_kv.k_obs, main_backbone_kv.v_obs)
      elif source.stream == "action":
        if main_backbone_kv.k_action is None or main_backbone_kv.v_action is None:
          raise ValueError(
              f"expert {expert_spec.name!r}: attention source 'action' requires main-backbone candidate-action "
              "tokens; they are absent on a forward without actions and in the caches built by "
              "precompute_main_backbone_kv and extend_observation_cache_with_video"
          )
        source_kv = AttentionKV(main_backbone_kv.k_action, main_backbone_kv.v_action)
      elif source.stream == "video":
        if main_backbone_kv.k_video is None or main_backbone_kv.v_video is None:
          raise ValueError(
              f"expert {expert_spec.name!r}: attention source 'video' requires video_latents; main-backbone "
              "video tokens are absent on a forward with video_latents=None and on a KV cache built without "
              "video_latents (pass video_latents and timesteps to precompute_main_backbone_kv)"
          )
        source_kv = AttentionKV(main_backbone_kv.k_video, main_backbone_kv.v_video)
      else:
        raise AssertionError(f"unexpected attention source stream: {source.stream!r}")
      if source.gradient == "stop_gradient":
        source_kv = AttentionKV(
            jax.lax.stop_gradient(source_kv.key),
            jax.lax.stop_gradient(source_kv.value),
        )
      source_kv_by_stream[source.stream] = source_kv

    shared_streams = [stream for stream in ("obs", "video") if stream in source_kv_by_stream]
    shared_sources = [source_kv_by_stream[stream] for stream in shared_streams]
    if len(shared_sources) > 1:
      shared_source_kv = AttentionKV(
          jnp.concatenate([source.key for source in shared_sources], axis=2),
          jnp.concatenate([source.value for source in shared_sources], axis=2),
      )
    else:
      shared_source_kv = shared_sources[0] if shared_sources else None

    key_keep_by_stream = {"obs": main_backbone_kv.obs_key_keep, "video": main_backbone_kv.video_key_keep}
    if future_visible is not None:
      assert "video" in source_kv_by_stream
      batch_size = future_visible.shape[0]
      num_video_keys = source_kv_by_stream["video"].key.shape[2]
      future_keep = jnp.broadcast_to(future_visible.astype(bool)[:, None], (batch_size, num_video_keys))
      video_keep = key_keep_by_stream["video"]
      key_keep_by_stream["video"] = future_keep if video_keep is None else future_keep & video_keep
    shared_key_mask = concatenated_key_keep(
        *((key_keep_by_stream[stream], source_kv_by_stream[stream].key.shape[2]) for stream in shared_streams)
    )
    return shared_source_kv, source_kv_by_stream.get("action"), shared_key_mask

  def expert_cache_depth(self) -> int:
    """Minimum main-backbone cache depth covering all configured flow and value experts."""
    if not self._experts:
      raise ValueError("expert_cache_depth requires MoT experts.")
    return max(len(expert.layers) for expert in self._experts)

  def _init_expert_states(
      self,
      actions: jax.Array | None,
      inputs: PreparedModelInputs,
      proprio: jax.Array | None,
      flow_expert_inputs: FlowExpertInputsByName | None,
      value_expert_proprio: jax.Array | None = None,
      value_expert_names: Sequence[str] | None = None,
  ) -> ExpertStates:
    """Build initial expert states in `_experts` order: the experts that train, then the Polyak targets.

    Each flow expert runs when its name is present in `flow_expert_inputs`. Clean value experts all run when
    `actions` is present; with `value_expert_names`, exactly the named ones run instead, with or without `actions`,
    and a named expert that reads actions (`MoTExpertSpec.reads_actions`) still needs them. Skipped experts retain
    a `None` placeholder so subsequent layer and output routing stays aligned. A flow input's optional
    `future_visible` `[batch]` booleans hide that expert's video (future) source on the examples where they are
    false.
    """
    if not self._experts:
      return ()
    flow_expert_inputs = flow_expert_inputs or {}
    flow_expert_names = {expert.spec.name for expert in self._experts if isinstance(expert, MoTFlowExpert)}
    unknown_expert_names = set(flow_expert_inputs) - flow_expert_names
    if unknown_expert_names:
      raise ValueError(f"flow_expert_inputs contains unknown flow experts: {sorted(unknown_expert_names)}")
    if value_expert_names is not None:
      clean_expert_names = {expert.spec.name for expert in self._experts if isinstance(expert, MoTValueExpert)}
      unknown_value_expert_names = set(value_expert_names) - clean_expert_names
      if unknown_value_expert_names:
        raise ValueError(f"value_expert_names contains unknown value experts: {sorted(unknown_value_expert_names)}")
    expert_states: list[MoTExpertState | None] = []
    for expert in self._experts:
      name = expert.spec.name
      state = None
      if isinstance(expert, MoTFlowExpert):
        expert_input = flow_expert_inputs.get(name)
        if expert_input is not None:
          state = self._init_flow_expert_state(expert, expert_input, inputs, actions, proprio)
      else:
        selected = actions is not None if value_expert_names is None else name in value_expert_names
        if selected:
          state = self._init_value_expert_state(expert, inputs, actions, proprio, value_expert_proprio)
      expert_states.append(state)
    return tuple(expert_states)

  def _expert_token_positions(self, expert: MoTExpert, inputs: PreparedModelInputs, tokens: jax.Array) -> Any:
    return self._expert_positions(
        inputs.layout,
        segment_offsets=expert.spec.segment_offsets(expert.action_horizon),
        proprio_prefix=expert.spec.proprio_prefix,
        num_candidate_actions=tokens.shape[1] // expert.tokens_per_candidate_action(),
    )

  def _init_flow_expert_state(
      self,
      expert: MoTFlowExpert,
      expert_input: FlowExpertInput,
      inputs: PreparedModelInputs,
      actions: jax.Array | None,
      proprio: jax.Array | None,
  ) -> MoTExpertState:
    """Condition the noised chunk and any clean action or proprio history on their respective timesteps."""
    expert_name = expert.spec.name
    batch_size = inputs.observation_tokens.shape[0]
    dtype = inputs.observation_tokens.dtype
    proprio_prefix = expert.spec.proprio_prefix
    required_fields = {"noised_input", "diffusion_timestep"}
    if self.expert_proprio_dim is not None and proprio_prefix is None:
      required_fields.add("expert_proprio")
    optional_fields = {"future_visible"}
    if expert.spec.clean_prefix_steps:
      required_fields.add("clean_prefix")
      optional_fields.add("clean_prefix_is_pad")
    if proprio_prefix is not None:
      required_fields.update(("proprio_prefix_current", "proprio_prefix_lags", "proprio_prefix_lags_is_pad"))
    missing_fields = required_fields - set(expert_input)
    unexpected_fields = set(expert_input) - required_fields - optional_fields
    if missing_fields or unexpected_fields:
      raise ValueError(
          f"flow_expert_inputs[{expert_name!r}] must contain {sorted(required_fields)} and optionally "
          f"{sorted(optional_fields)}; missing={sorted(missing_fields)}, unexpected={sorted(unexpected_fields)}"
      )
    future_visible = expert_input.get("future_visible")
    if future_visible is not None:
      if future_visible.shape != (batch_size,):
        raise ValueError(f"future_visible must have shape {(batch_size,)}, got {future_visible.shape}.")
      if not any(source.stream == "video" for source in expert.spec.attention_sources):
        raise ValueError(f"flow expert {expert_name!r} has no 'video' attention source for future_visible.")
    noised_actions = expert_input["noised_input"]
    expert_proprio = None
    if proprio_prefix is None:
      expert_proprio = proprio if self.expert_proprio_dim is None else expert_input["expert_proprio"]
      if self.expert_proprio_dim is not None:
        if expert_proprio.shape != (batch_size, self.expert_proprio_dim):
          raise ValueError(
              f"expert_proprio must have shape {(batch_size, self.expert_proprio_dim)}, got "
              f"{expert_proprio.shape}."
          )
    tokens = expert.build_tokens(
        noised_actions,
        batch_size,
        dtype,
        clean_prefix=expert_input.get("clean_prefix"),
        proprio_prefix_current=expert_input.get("proprio_prefix_current"),
        proprio_prefix_lags=expert_input.get("proprio_prefix_lags"),
        proprio_prefix_lags_is_pad=expert_input.get("proprio_prefix_lags_is_pad"),
    )
    if any(source.stream == "action" for source in expert.spec.attention_sources):
      if actions is None:
        raise ValueError(f"flow expert {expert_name!r} has an 'action' attention source and requires clean actions")
      if noised_actions.shape[1] != actions.shape[1]:
        raise ValueError(
            f"flow expert {expert_name!r} has {noised_actions.shape[1]} noised candidate actions, "
            f"but the main backbone has {actions.shape[1]} clean candidate actions"
        )
    (
        cross_attention_context,
        cross_attention_mask,
        timestep_projection,
    ) = expert.build_flow_context_and_timestep(
        inputs.raw_text_context,
        inputs.raw_text_mask,
        expert_proprio,
        expert_input["diffusion_timestep"],
    )
    clean_prefix_timestep_projection = None
    own_key_mask = None
    if expert.spec.num_leading_clean_tokens:
      clean_prefix_timestep_projection = expert.clean_prefix_timestep_projection()
      clean_prefix_is_pad = expert_input.get("clean_prefix_is_pad")
      if clean_prefix_is_pad is not None:
        if clean_prefix_is_pad.shape != (batch_size, expert.spec.clean_prefix_steps):
          raise ValueError(
              f"clean_prefix_is_pad must have shape {(batch_size, expert.spec.clean_prefix_steps)}, "
              f"got {clean_prefix_is_pad.shape}."
          )
      proprio_prefix_lags_is_pad = expert_input.get("proprio_prefix_lags_is_pad")
      if clean_prefix_is_pad is not None or proprio_prefix_lags_is_pad is not None:
        own_key_mask = expert.own_key_mask(
            clean_prefix_is_pad, noised_actions.shape[1], proprio_prefix_lags_is_pad=proprio_prefix_lags_is_pad
        )
    return MoTExpertState(
        tokens=tokens,
        cross_attention_context=cross_attention_context,
        cross_attention_mask=cross_attention_mask,
        rope=self._expert_token_positions(expert, inputs, tokens),
        timestep_projection=timestep_projection,
        clean_prefix_timestep_projection=clean_prefix_timestep_projection,
        future_visible=future_visible,
        own_key_mask=own_key_mask,
    )

  def _init_value_expert_state(
      self,
      expert: MoTValueExpert,
      inputs: PreparedModelInputs,
      actions: jax.Array | None,
      proprio: jax.Array | None,
      value_expert_proprio: jax.Array | None,
  ) -> MoTExpertState:
    """Build clean readout tokens, reusing backbone action embeddings only for shared-token experts."""
    expert_name = expert.spec.name
    batch_size = inputs.observation_tokens.shape[0]
    dtype = inputs.observation_tokens.dtype
    if actions is None and expert.spec.reads_actions:
      raise ValueError(f"value expert {expert_name!r} reads actions and cannot run on a forward without them.")
    if self.expert_proprio_dim is not None and (
        value_expert_proprio is None or value_expert_proprio.shape != (batch_size, self.expert_proprio_dim)
    ):
      raise ValueError(
          f"value_expert_proprio must have shape {(batch_size, self.expert_proprio_dim)} for the value expert."
      )
    main_backbone_action_tokens = None
    if expert.uses_shared_action_tokens:
      (shared_action_input,) = expert.spec.token_inputs
      assert isinstance(shared_action_input, MoTSharedActionTokenInputSpec)
      assert (
          self.main_backbone_action_token_embed is not None
      ), "shared value tokens require the main-backbone action embedder"
      main_backbone_action_tokens = self.main_backbone_action_token_embed(actions.astype(dtype))
      if shared_action_input.gradient == "stop_gradient":
        main_backbone_action_tokens = jax.lax.stop_gradient(main_backbone_action_tokens)
    tokens = expert.build_tokens(
        actions,
        batch_size,
        dtype,
        main_backbone_action_tokens=main_backbone_action_tokens,
    )
    (
        cross_attention_context,
        cross_attention_mask,
    ) = expert.build_cross_attention_context(
        inputs.raw_text_context,
        inputs.raw_text_mask,
        proprio if self.expert_proprio_dim is None else value_expert_proprio,
    )
    return MoTExpertState(
        tokens=tokens,
        cross_attention_context=cross_attention_context,
        cross_attention_mask=cross_attention_mask,
        rope=self._expert_token_positions(expert, inputs, tokens),
    )

  def _run_expert_layer(
      self,
      expert: MoTExpert,
      layer_idx: int,
      state: MoTExpertState,
      main_backbone_kv: MainBackboneKV,
      *,
      deterministic: bool,
      rngs: nnx.Rngs | None,
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """One expert layer over its state and the main-backbone K/V of the paired block.

    Returns the updated tokens and the layer's per-stage non-finite counts.
    """
    tokens_per_candidate_action = expert.tokens_per_candidate_action()
    num_candidate_actions = state.tokens.shape[1] // tokens_per_candidate_action
    shared_source_kv, candidate_source_kv, shared_source_key_mask = self._attention_sources_for_expert(
        main_backbone_kv, expert.spec, state.future_visible
    )
    return expert.layers[layer_idx](
        state.tokens,
        shared_source_kv=shared_source_kv,
        candidate_source_kv=candidate_source_kv,
        shared_source_key_mask=shared_source_key_mask,
        own_key_mask=state.own_key_mask,
        rope=state.rope,
        apply_rotary=self.attention_space.apply_rotary,
        num_candidate_actions=num_candidate_actions,
        cross_attention_context=state.cross_attention_context,
        cross_attention_mask=state.cross_attention_mask,
        modulation=expert.modulation_for_layer(
            layer_idx, state.timestep_projection, state.clean_prefix_timestep_projection, num_candidate_actions
        ),
        deterministic=deterministic,
        rngs=rngs,
    )

  def _run_expert_layers(
      self,
      layer_idx: int,
      expert_states: ExpertStates,
      main_backbone_kv: MainBackboneKV,
      deterministic: bool,
      rngs: nnx.Rngs | None,
  ) -> tuple[ExpertStates, dict[str, jax.Array]]:
    """Run the expert layer corresponding to one main-backbone layer.

    An expert shallower than the backbone (`MoTExpertSpec.num_layers`) is skipped past its last layer; its state
    passes through unchanged. Every returned diagnostic must reach the model output, or XLA removes the reductions
    that act as fusion barriers.
    """
    new_states: list[MoTExpertState | None] = []
    expert_diagnostics: dict[str, jax.Array] = {}
    for expert, state in zip(self._experts, expert_states):
      if state is None:
        new_states.append(None)
        continue
      if layer_idx >= len(expert.layers):
        # A partial-depth expert keeps its final-layer state so the post-loop
        # readout/velocity extraction observes its last layer unchanged.
        new_states.append(state)
        continue
      new_tokens, stage_nonfinite_counts = self._run_expert_layer(
          expert, layer_idx, state, main_backbone_kv, deterministic=deterministic, rngs=rngs
      )
      new_states.append(state._replace(tokens=new_tokens))
      for stage_name, nonfinite_count in stage_nonfinite_counts.items():
        expert_diagnostics[f"{expert.spec.name}_{stage_name}_nonfinite"] = nonfinite_count
    return tuple(new_states), expert_diagnostics

  def _running_expert_depth(self, expert_states: ExpertStates) -> int:
    """Deepest running expert's layer count, from states built by `_init_expert_states`; 0 with none running.

    Bounds `main_backbone_depth` on the forward and the cache length on `run_experts_from_cached_kv`.
    """
    return max(
        (len(expert.layers) for expert, state in zip(self._experts, expert_states) if state is not None),
        default=0,
    )

  def _extract_action_value_outputs(
      self,
      candidate_action_tokens: jax.Array,
      num_candidate_actions: int,
      tokens_per_candidate_action: int,
      expert_states: ExpertStates,
  ) -> ActionValueOutputs:
    """Combine the main backbone's readout outputs with expert-owned outputs.

    `expert_readouts` holds the readout of every value expert that ran, by expert name. When exactly one ran, its
    readout also replaces the main backbone's as `readout_features`; when several ran, `readout_features` is `None`.
    An empty candidate-action stream (`tokens_per_candidate_action == 0`, on a forward without candidate actions or
    from a cache) has no readout token, so it yields no main-backbone action or readout features.
    """
    action_features = None
    readout_features = None
    if self.candidate_action_token_layout == "actions_and_readout" and tokens_per_candidate_action != 0:
      assert self.readout_norm is not None
      batch_size = candidate_action_tokens.shape[0]
      tokens_by_candidate_action = candidate_action_tokens.reshape(
          batch_size, num_candidate_actions, tokens_per_candidate_action, self.inner_dim
      )
      action_features = tokens_by_candidate_action[:, :, : self.action_horizon, :]
      readout_features = self.readout_norm(tokens_by_candidate_action[:, :, self.action_horizon, :])
    action_velocity: jax.Array | None = None
    expert_readouts: dict[str, jax.Array] = {}
    for expert, state in zip(self._experts, expert_states):
      if state is None:
        continue
      expert_num_candidate_actions = state.tokens.shape[1] // expert.tokens_per_candidate_action()
      if isinstance(expert, MoTFlowExpert):
        action_velocity = expert.extract_velocity(state.tokens, expert_num_candidate_actions)
      else:
        expert_readouts[expert.spec.name] = expert.extract_readout(state.tokens, expert_num_candidate_actions)
    if len(expert_readouts) == 1:
      (readout_features,) = expert_readouts.values()
    elif len(expert_readouts) > 1:
      readout_features = None
    return ActionValueOutputs(action_features, readout_features, action_velocity, expert_readouts)

  # ─── cached backbone and expert execution ─────────────────────────────────

  def _resolve_main_backbone_depth(self, main_backbone_depth: int | None) -> int:
    """Validate an explicit block count against the stack and return the blocks to run."""
    if main_backbone_depth is None:
      return len(self.blocks)
    if isinstance(main_backbone_depth, bool) or not isinstance(main_backbone_depth, int):
      raise TypeError(f"main_backbone_depth must be an int or None, got {type(main_backbone_depth).__name__}")
    if not 1 <= main_backbone_depth <= len(self.blocks):
      raise ValueError(
          f"main_backbone_depth={main_backbone_depth} must be in [1, {len(self.blocks)}] (the backbone depth)."
      )
    return main_backbone_depth

  def _empty_value_stream(self, observation_tokens: jax.Array) -> jax.Array:
    return jnp.zeros((observation_tokens.shape[0], 0, self.inner_dim), dtype=observation_tokens.dtype)

  def precompute_main_backbone_kv(
      self,
      observation_latents: jax.Array,
      cross_attn_context: jax.Array,
      cross_attn_mask: jax.Array | None = None,
      proprio: jax.Array | None = None,
      deterministic: bool = True,
      rngs: nnx.Rngs | None = None,
      video_latents: jax.Array | None = None,
      timesteps: jax.Array | None = None,
      main_backbone_depth: int | None = None,
      truncate_to_expert_depth: bool = False,
      materialize_observation_cache: bool = False,
      observation_key_keep: jax.Array | None = None,
      video_key_keep: jax.Array | None = None,
      latent_text: LatentTextSlots | None = None,
  ) -> tuple[PreparedModelInputs, tuple[MainBackboneKV, ...]]:
    """Run the main backbone once and return the per-layer attention sources the experts read.

    Observation conditioning is pinned to t=0. With a video stream, `timesteps` drives the video conditioning;
    it is independent of the flow expert's diffusion timestep. Observation and video streams never attend to
    expert tokens, so their K/V can be reused while expert inputs change. `video_latents` and `timesteps` must be
    supplied together and stay fixed while reusing the resulting cache, or both be omitted for an
    observation-only cache.

    The candidate-action stream is empty. Observation/video K/V therefore matches a forward with video action
    conditioning disabled, but this cache cannot supply an expert's `"action"` attention source. Shared
    action-token inputs are separate: `_init_expert_states` rebuilds those from the actions supplied to the
    expert call.

    `main_backbone_depth` caches only the leading blocks; the cache must cover every expert that will run from
    it. `run_experts_from_cached_kv` checks the required depth. `truncate_to_expert_depth=True` caches only the
    blocks the deepest flow expert reads; it cannot be combined with an explicit `main_backbone_depth` (use
    `expert_cache_depth()` as that explicit depth when the cache must cover value experts too). Cached video
    generation requires every backbone layer.

    `materialize_observation_cache` fences the per-layer observation state behind optimization barriers so XLA
    stores it once rather than fusing the backbone forward into every consumer (e.g. each step of a denoising
    loop that reads the cache).

    `observation_key_keep` and `video_key_keep` hide latent tokens as keys, as in `__call__`; the returned cache
    carries the masks to every consumer.

    `latent_text` gives each latent of the cache its own prompt, as in `__call__`; its `latent_slots` cover the
    observation latents, then the video latents. Without `video_latents` the cache still packs the video latents'
    prompts, so that `video_velocity_from_observation_cache` runs the text connector on none of its steps.

    Pair with `run_experts_from_cached_kv` (or its flow-only wrapper) or `video_velocity_from_observation_cache`,
    which consume both return values.
    """
    if truncate_to_expert_depth:
      if main_backbone_depth is not None:
        raise ValueError("pass either truncate_to_expert_depth or main_backbone_depth, not both.")
      main_backbone_depth = max(
          (len(expert.layers) for expert in self._experts if isinstance(expert, MoTFlowExpert)), default=0
      )
      if main_backbone_depth == 0:
        raise ValueError("truncate_to_expert_depth requires at least one flow expert; this model has none.")
    if (video_latents is None) != (timesteps is None):
      raise ValueError(
          "video_latents and timesteps must be given together: timesteps drives the video conditioning, and "
          "observation conditioning is always t=0 (pass neither for an observation-only cache)."
      )
    if timesteps is None:
      timesteps = jnp.zeros((observation_latents.shape[0],), dtype=jnp.float32)
    num_blocks_to_run = self._resolve_main_backbone_depth(main_backbone_depth)
    inputs = self._prepare_inputs(
        observation_latents,
        video_latents,
        timesteps,
        cross_attn_context,
        cross_attn_mask,
        proprio,
        latent_text=latent_text,
    )
    inputs = self.with_key_keep(inputs, observation_key_keep, video_key_keep, proprio=proprio)
    streams = StreamBatch(
        self._empty_value_stream(inputs.observation_tokens), inputs.observation_tokens, inputs.video_tokens
    )

    cached_kv = _cache.build(
        self,
        inputs,
        streams,
        num_blocks_to_run,
        materialize_observation_cache=materialize_observation_cache,
        deterministic=deterministic,
        rngs=rngs,
    )
    return inputs, cached_kv

  def video_velocity_from_observation_cache(
      self,
      observation_latents: jax.Array,
      video_latents: jax.Array,
      timesteps: jax.Array,
      cross_attn_context: jax.Array,
      cross_attn_mask: jax.Array | None,
      cached_inputs: PreparedModelInputs,
      cached_kv: tuple[MainBackboneKV, ...],
      identical_observation_group_size: int = 1,
      video_key_keep: jax.Array | None = None,
  ) -> jax.Array:
    """Predict the video velocity by running only the video tokens against cached observation K/V.

    The cache's observation key mask applies; `video_key_keep` hides video latent tokens as in `__call__`.

    `cached_inputs`/`cached_kv` come from `precompute_main_backbone_kv` called without `video_latents`, on one
    representative row per group of `identical_observation_group_size` consecutive rows of the inputs given
    here; the cache is repeated along the batch axis to line up with them. Every row in a group must share the
    observation, text, and proprio conditioning used to build the cache. Video timesteps are [batch] or
    [batch, timestep_tokens], uniform within each row. No candidate-action tokens take part, so this matches
    a forward without `video_action_eligibility_mask`.

    Each block runs the family's video-stream block: self-attention over the cached observation K/V plus the
    block's own video K/V, cross-attention to the cached context, and the feed-forward. A cache built with proprio
    already holds its token, in the context or in the observation K/V depending on `proprio_conditioning`.

    A cache built with per-latent prompts (`precompute_main_backbone_kv`'s `latent_text`) gives each video latent
    the prompt packed there; `cross_attn_context` and `cross_attn_mask` are then unused.
    """
    x_video, inputs = _cache.video_stream(
        self,
        observation_latents,
        video_latents,
        timesteps,
        cross_attn_context,
        cross_attn_mask,
        cached_inputs,
        cached_kv,
        identical_observation_group_size,
        video_key_keep,
    )
    return self._video_output(x_video, inputs, video_latents)

  def video_hidden_from_observation_cache(
      self,
      observation_latents: jax.Array,
      video_latents: jax.Array,
      timesteps: jax.Array,
      cross_attn_context: jax.Array,
      cross_attn_mask: jax.Array | None,
      cached_inputs: PreparedModelInputs,
      cached_kv: tuple[MainBackboneKV, ...],
      identical_observation_group_size: int = 1,
      video_key_keep: jax.Array | None = None,
  ) -> jax.Array:
    """`video_velocity_from_observation_cache`'s video tokens before the output projection,
    `[batch, num_video_tokens, inner_dim]`: what `__call__(..., return_video_hidden=True)` returns in
    `JointOutput.video_hidden`, for heads other than the backbone's own (a PDD student's)."""
    x_video, inputs = _cache.video_stream(
        self,
        observation_latents,
        video_latents,
        timesteps,
        cross_attn_context,
        cross_attn_mask,
        cached_inputs,
        cached_kv,
        identical_observation_group_size,
        video_key_keep,
    )
    return self._video_hidden(x_video, inputs)

  def extend_observation_cache_with_video(
      self,
      cached_inputs: PreparedModelInputs,
      cached_kv: tuple[MainBackboneKV, ...],
      observation_latents: jax.Array,
      video_latents: jax.Array,
      timesteps: jax.Array,
      cross_attn_context: jax.Array,
      cross_attn_mask: jax.Array | None,
      proprio: jax.Array | None = None,
      main_backbone_depth: int | None = None,
      identical_observation_group_size: int = 1,
      video_key_keep: jax.Array | None = None,
  ) -> tuple[PreparedModelInputs, tuple[MainBackboneKV, ...]]:
    """Add per-layer video K/V to an observation cache for `run_experts_from_cached_kv`.

    The cache's observation key mask carries over; `video_key_keep` hides video latent tokens as in `__call__`.

    Build `cached_inputs` and `cached_kv` with `precompute_main_backbone_kv` without video latents and with
    dropout disabled. Every group of `identical_observation_group_size` consecutive input rows must repeat its
    cached row's observation, text, mask, and proprio. Video latents and timesteps may differ between rows.
    For per-latent text, cache the video prompt slots too and pack each sample independently.

    Observation tokens never attend to video tokens, so their K/V is reused. Only the video stream runs, through
    `main_backbone_depth` leading blocks (all blocks when omitted). The returned inputs and cache have one row per
    input video; action K/V is absent.

    Latents are floating-point [batch, channels, frames, height, width], with independent observation/video frame
    counts. `timesteps` is numeric [batch] or [batch, timestep_tokens], uniform within each row.
    `cross_attn_context` is floating-point [batch, text_tokens, text_dim]; its optional mask is boolean or numeric
    [batch, text_tokens]. Optional `proprio` is floating-point [batch, proprio_dim].
    """
    return _cache.extend_with_video(
        self,
        cached_inputs,
        cached_kv,
        observation_latents,
        video_latents,
        timesteps,
        cross_attn_context,
        cross_attn_mask,
        proprio=proprio,
        main_backbone_depth=main_backbone_depth,
        identical_observation_group_size=identical_observation_group_size,
        video_key_keep=video_key_keep,
    )

  def run_flow_expert_from_cached_kv(
      self,
      inputs: PreparedModelInputs,
      cached_main_backbone_kv: tuple[MainBackboneKV, ...],
      flow_expert_inputs: FlowExpertInputsByName,
      proprio: jax.Array | None = None,
      deterministic: bool = True,
      rngs: nnx.Rngs | None = None,
      samples_per_observation: int = 1,
  ) -> jax.Array:
    """Run flow experts using `run_experts_from_cached_kv` and require an action velocity.

    Inputs follow that method's contract. The floating-point result has dimensions
    [batch * samples_per_observation, candidates, action_horizon, action_dim].
    """
    outputs = self.run_experts_from_cached_kv(
        inputs,
        cached_main_backbone_kv,
        flow_expert_inputs=flow_expert_inputs,
        proprio=proprio,
        deterministic=deterministic,
        rngs=rngs,
        samples_per_observation=samples_per_observation,
    )
    if outputs.action_velocity is None:
      raise ValueError("No flow expert produced an action velocity.")
    return outputs.action_velocity

  def run_experts_from_cached_kv(
      self,
      inputs: PreparedModelInputs,
      cached_main_backbone_kv: tuple[MainBackboneKV, ...],
      *,
      flow_expert_inputs: FlowExpertInputsByName | None = None,
      actions: jax.Array | None = None,
      value_expert_proprio: jax.Array | None = None,
      proprio: jax.Array | None = None,
      deterministic: bool = True,
      rngs: nnx.Rngs | None = None,
      samples_per_observation: int = 1,
  ) -> ActionValueOutputs:
    """Run selected flow and value experts without recomputing the main backbone.

    Flow experts named in `flow_expert_inputs` produce action velocity. Value experts run when `actions` is given
    and produce readout features; with `expert_proprio_dim` set, value experts also require `value_expert_proprio`.
    Floating-point `actions` has dimensions [batch, candidates, action_horizon, action_dim],
    `value_expert_proprio` is [batch, expert_proprio_dim], and optional `proprio` is [batch, proprio_dim]. Each flow
    input is a `FlowExpertInput`: floating-point `noised_input` [batch, candidates, action_horizon, action_dim],
    `diffusion_timestep` [batch], and the fields its expert's spec and the backbone's `expert_proprio_dim` require.

    `inputs` and `cached_main_backbone_kv` must come from the same cache construction, using
    `precompute_main_backbone_kv` or `extend_observation_cache_with_video`. The cache must cover every running
    expert's depth and contain its required attention sources. In particular, video-source experts require video
    K/V, and the cache constructors do not populate clean-action K/V. Only expert-owned outputs are returned;
    main-backbone action/readout tokens are not run.

    `samples_per_observation > 1` supports flow experts only. It repeats cached context and `proprio` along the
    batch axis; the caller supplies flow inputs with that expanded batch, keeping each observation's samples
    consecutive. Prepared video tokens remain unexpanded because expert hooks consume only observation tokens,
    raw text, and the family layout.
    """
    return _cache.run_experts(
        self,
        inputs,
        cached_main_backbone_kv,
        flow_expert_inputs=flow_expert_inputs,
        actions=actions,
        value_expert_proprio=value_expert_proprio,
        proprio=proprio,
        deterministic=deterministic,
        rngs=rngs,
        samples_per_observation=samples_per_observation,
    )

  def _prepare_action_flow_subset(
      self,
      subset: ActionFlowSubset,
      observation_latents: jax.Array,
      cross_attn_context: jax.Array,
      cross_attn_mask: jax.Array | None,
      proprio: jax.Array | None,
      observation_key_keep: jax.Array | None = None,
      video_key_keep: jax.Array | None = None,
  ) -> _ActionFlowSubsetStream:
    """The subset rows' inputs, video stream and flow-expert states, ready for the block loop."""
    take = functools.partial(_take_batch_rows, row_stride=subset.row_stride)
    subset_proprio = None if proprio is None else take(proprio)
    inputs = self._prepare_inputs(
        take(observation_latents),
        subset.video_latents,
        subset.timesteps,
        take(cross_attn_context),
        None if cross_attn_mask is None else take(cross_attn_mask),
        subset_proprio,
    )
    inputs = self.with_key_keep(
        inputs,
        None if observation_key_keep is None else take(observation_key_keep),
        None if video_key_keep is None else take(video_key_keep),
        proprio=subset_proprio,
    )
    expert_states = self._init_expert_states(
        actions=None, inputs=inputs, proprio=subset_proprio, flow_expert_inputs=subset.flow_expert_inputs
    )
    if self._running_expert_depth(expert_states) == 0:
      raise ValueError("action_flow_subset.flow_expert_inputs selects none of the backbone's flow experts.")
    return _ActionFlowSubsetStream(
        row_stride=subset.row_stride, inputs=inputs, x_video=inputs.video_tokens, expert_states=expert_states
    )

  def _joint_block_with_expert_layers(
      self,
      layer_idx: int,
      block_forward: Callable[..., BlockStepOutput],
      checkpoint_policy: Any,
      streams: StreamBatch,
      expert_states: ExpertStates,
      deterministic: bool,
      rngs: nnx.Rngs | None,
  ) -> tuple[StreamBatch, ExpertStates, dict[str, jax.Array], dict[str, jax.Array]]:
    """One block over the forward's streams and the experts' layer reading its K/V, in one checkpointed region.

    The block's gathered weights and full-batch K/V stay inside the region, so the backward recomputes them instead
    of holding them from the forward for every block. Returns the block's streams, the advanced expert states, and
    the block's and the experts' diagnostics.
    """

    def run_block(streams: StreamBatch, expert_states: ExpertStates):
      streams, main_backbone_kv, intra_block_diagnostics = block_forward(streams=streams, checkpoint_policy=None)
      expert_states, expert_diagnostics = self._run_expert_layers(
          layer_idx, expert_states, main_backbone_kv, deterministic, rngs
      )
      return streams, expert_states, intra_block_diagnostics, expert_diagnostics

    return jax.checkpoint(run_block, policy=checkpoint_policy)(streams, expert_states)

  def _joint_block_with_action_flow_subset(
      self,
      layer_idx: int,
      block_forward: Callable[..., BlockStepOutput],
      checkpoint_policy: Any,
      streams: StreamBatch,
      subset_stream: _ActionFlowSubsetStream,
      return_main_backbone_kv: bool,
      deterministic: bool,
      rngs: nnx.Rngs | None,
  ) -> tuple[StreamBatch, MainBackboneKV | None, dict[str, jax.Array], _ActionFlowSubsetStream]:
    """One block over the forward's streams and, in the same checkpointed region, the subset's video stream and
    flow-expert layer. The subset's video stream attends to the subset rows' observation K/V of that block
    (observation tokens never attend to video tokens, so they are the same).

    One region per block keeps the block's gathered weights, the forward's full-batch K/V and the subset's K/V inside
    it, so the backward recomputes them instead of holding them from the forward for every block. The forward's K/V
    leaves the region only when `return_main_backbone_kv` (experts of the forward itself run).
    """
    take = functools.partial(_take_batch_rows, row_stride=subset_stream.row_stride)
    video_positions = self._video_positions(subset_stream.inputs)
    video_conditioning = self._video_conditioning(subset_stream.inputs)
    block = self.blocks[layer_idx]

    def run_block(streams: StreamBatch, subset_x_video: jax.Array, subset_expert_states: ExpertStates):
      streams, main_backbone_kv, intra_block_diagnostics = block_forward(streams=streams, checkpoint_policy=None)
      subset_kv = MainBackboneKV(
          k_obs=take(main_backbone_kv.k_obs),
          v_obs=take(main_backbone_kv.v_obs),
          k_video=None,
          v_video=None,
          obs_key_keep=subset_stream.inputs.observation_key_keep,
      )
      subset_x_video, k_video, v_video = self.block_ops.video_stream_block(
          block,
          subset_kv,
          subset_x_video,
          video_positions,
          video_conditioning,
          subset_stream.inputs.main_backbone_cross_attention_context,
          subset_stream.inputs.main_backbone_cross_attention_mask,
          group_size=1,
          video_key_keep=subset_stream.inputs.video_key_keep,
      )
      subset_kv = subset_kv._replace(
          k_video=k_video, v_video=v_video, video_key_keep=subset_stream.inputs.video_key_keep
      )
      subset_expert_states, _ = self._run_expert_layers(
          layer_idx, subset_expert_states, subset_kv, deterministic, rngs
      )
      if not return_main_backbone_kv:
        main_backbone_kv = None
      return streams, main_backbone_kv, intra_block_diagnostics, subset_x_video, subset_expert_states

    if checkpoint_policy is not None:
      run_block = jax.checkpoint(run_block, policy=checkpoint_policy)
    streams, main_backbone_kv, intra_block_diagnostics, subset_x_video, subset_expert_states = run_block(
        streams, subset_stream.x_video, subset_stream.expert_states
    )
    return (
        streams,
        main_backbone_kv,
        intra_block_diagnostics,
        subset_stream._replace(x_video=subset_x_video, expert_states=subset_expert_states),
    )

  def _run_blocks(
      self,
      inputs: PreparedModelInputs,
      streams: StreamBatch,
      expert_states: ExpertStates,
      subset_stream: _ActionFlowSubsetStream | None,
      *,
      num_blocks_to_run: int,
      running_expert_depth: int,
      candidate_positions: Any,
      num_candidate_actions: int,
      tokens_per_candidate_action: int,
      video_action_eligibility_mask: jax.Array | None,
      video_action_token_mask: jax.Array | None,
      return_block_diagnostics: bool,
      deterministic: bool,
      rngs: nnx.Rngs | None,
  ) -> tuple[StreamBatch, ExpertStates, _ActionFlowSubsetStream | None, dict[str, jax.Array] | None]:
    """Advance the backbone and expert streams, sharing checkpoint regions only where gradients cross."""
    # Whether some expert's loss reaches the main backbone through the block K/V it attends to.
    experts_read_live_backbone_features = any(
        source.gradient == "live" for expert in self._experts for source in expert.spec.attention_sources
    )
    diagnostics = _BlockDiagnostics(streams, has_experts=bool(expert_states)) if return_block_diagnostics else None

    for layer_idx in range(num_blocks_to_run):
      block_forward = functools.partial(
          self._joint_block_forward,
          block=self.blocks[layer_idx],
          inputs=inputs,
          candidate_positions=candidate_positions,
          num_candidate_actions=num_candidate_actions,
          tokens_per_candidate_action=tokens_per_candidate_action,
          deterministic=deterministic,
          rngs=rngs,
          video_action_eligibility_mask=video_action_eligibility_mask,
          video_action_token_mask=video_action_token_mask,
          recompute_ffn=layer_idx >= num_blocks_to_run - self.recompute_ffn_last_blocks,
          # Nothing reads the observation stream after the last block of a video forward: experts read the
          # per-layer K/V, and only the block diagnostics count its values.
          observation_outputs_needed=(
              layer_idx < num_blocks_to_run - 1 or inputs.video_tokens is None or return_block_diagnostics
          ),
      )
      checkpoint_policy = self._block_checkpoint_policy(layer_idx, num_blocks_to_run)
      experts_run_here = layer_idx < running_expert_depth
      if subset_stream is not None:
        streams, main_backbone_kv, intra_block_diagnostics, subset_stream = self._joint_block_with_action_flow_subset(
            layer_idx,
            block_forward,
            checkpoint_policy,
            streams,
            subset_stream,
            return_main_backbone_kv=experts_run_here,
            deterministic=deterministic,
            rngs=rngs,
        )
        # The two chains meet only through each block's K/V, so XLA may run the forward's chain to the end before
        # the subset's and hold every block's K/V and gathered weights in between; the barrier keeps them in step.
        streams, subset_x_video, subset_expert_states = jax.lax.optimization_barrier(
            (streams, subset_stream.x_video, subset_stream.expert_states)
        )
        subset_stream = subset_stream._replace(x_video=subset_x_video, expert_states=subset_expert_states)
        expert_states, expert_diagnostics = self._run_expert_layers(
            layer_idx, expert_states, main_backbone_kv, deterministic, rngs
        )
      # Experts that read the backbone only through stop_gradient take no gradient through the block, so a shared
      # region would recompute the whole block in the backward for nothing: the block then checkpoints on its own.
      elif experts_run_here and checkpoint_policy is not None and experts_read_live_backbone_features:
        streams, expert_states, intra_block_diagnostics, expert_diagnostics = self._joint_block_with_expert_layers(
            layer_idx, block_forward, checkpoint_policy, streams, expert_states, deterministic, rngs
        )
        # As above, the barrier keeps the backbone's and the experts' chains in step.
        streams, expert_states = jax.lax.optimization_barrier((streams, expert_states))
      else:
        streams, main_backbone_kv, intra_block_diagnostics = block_forward(
            streams=streams, checkpoint_policy=checkpoint_policy
        )
        expert_states, expert_diagnostics = self._run_expert_layers(
            layer_idx, expert_states, main_backbone_kv, deterministic, rngs
        )
      if diagnostics is not None:
        diagnostics.record(layer_idx, streams, intra_block_diagnostics, expert_diagnostics)
    return streams, expert_states, subset_stream, diagnostics.metrics() if diagnostics is not None else None

  # ─── forward ──────────────────────────────────────────────────────────────

  def __call__(
      self,
      observation_latents: jax.Array,
      actions: jax.Array | None,
      video_latents: jax.Array | None,
      timesteps: jax.Array,
      cross_attn_context: jax.Array,
      cross_attn_mask: jax.Array | None = None,
      proprio: jax.Array | None = None,
      deterministic: bool = True,
      rngs: nnx.Rngs | None = None,
      video_action_eligibility_mask: jax.Array | None = None,
      video_action_token_mask: jax.Array | None = None,
      return_block_diagnostics: bool = False,
      flow_expert_inputs: FlowExpertInputsByName | None = None,
      main_backbone_depth: int | None = None,
      truncate_to_expert_depth: bool = False,
      value_expert_proprio: jax.Array | None = None,
      latent_text: LatentTextSlots | None = None,
      action_flow_subset: ActionFlowSubset | None = None,
      observation_key_keep: jax.Array | None = None,
      video_key_keep: jax.Array | None = None,
      return_video_hidden: bool = False,
      value_expert_names: Sequence[str] | None = None,
  ) -> JointOutput:
    """Run the main backbone and the experts selected by the provided inputs.

    Args:
      observation_latents: [B, C, T_obs, H, W]
      actions: [B, K, action_horizon, action_dim]. Required whenever the main backbone carries candidate-action
        tokens, except on a flow-expert-only forward (`flow_expert_inputs` set, `video_latents=None`); runs every
        value expert when present, unless `value_expert_names` selects them.
      video_latents: [B, C, T_pred, H, W] or None (value-only mode)
      timesteps: [B] or [B, timestep_tokens], uniform within each row — used for the video conditioning;
        observation conditioning always uses t=0
      cross_attn_context: [B, S_text, text_dim]
      cross_attn_mask: [B, S_text] or None
      proprio: [B, proprio_dim] or None
      deterministic: disables dropout when True.
      rngs: dropout RNGs, consulted only when not `deterministic`.
      video_action_eligibility_mask: [B, N_video] in {0, 1}, optional. See
        `attention.route_blockwise_attention` for semantics.
      video_action_token_mask: [B, K * action_horizon], optional. Hides action tokens from the video-to-action
        residual attention and from the candidate actions' own attention. Requires
        `video_action_eligibility_mask` and the `"actions"` layout.
      return_block_diagnostics: return per-block non-finite counts in `JointOutput.block_diagnostics`. Besides
        diagnosing, these reductions work around an XLA fusion bug on value-only forwards (`video_latents=None`):
        without a reduction after every block, XLA fuses across block boundaries into a kernel whose tokens are
        all NaN after the first training step. Callers relying on this must keep every returned count live in the
        jitted graph (e.g. as a metric) so dead-code elimination keeps the reductions; covering only some blocks
        delays the bug without preventing it.
      flow_expert_inputs: maps a flow expert name to its `FlowExpertInput`, which lists the fields its expert's spec
        and the backbone's `expert_proprio_dim` require. Clean value experts consume `actions` (those that read them)
        and the separate `[B, expert_proprio_dim]` `value_expert_proprio`. Expert proprio bypasses the backbone's
        proprio conditioning.
      main_backbone_depth: run only this many leading blocks and skip the video head (`video_velocity=None`).
        Requires a running expert, at least as deep as the deepest one, and the `"none"` or `"actions"` layout.
      truncate_to_expert_depth: set `main_backbone_depth` to the deepest running expert's layer count. Requires
        at least one running expert; a full-depth expert makes it a no-op for the block loop.
      value_expert_proprio: [B, expert_proprio_dim], the value experts' proprio; required whenever a value expert
        runs and `expert_proprio_dim` is set.
      latent_text: per-latent prompts: each slot's mask selects its prompt's rows of `cross_attn_context`, and
        each latent cross-attends to its slot's prompt. None gives every latent the single prompt selected by
        `cross_attn_mask`. Only families that implement per-latent prompts accept it.
      action_flow_subset: run the flow experts on every `row_stride`-th sample with a video stream of their own
        (see `ActionFlowSubset`), block by block alongside this forward's streams. Requires `video_latents`, the
        full backbone depth and no `flow_expert_inputs`.
      observation_key_keep: [B, N_obs_latent_tokens] boolean, optional: one entry per patchified observation latent
        token; False hides the token as a key from every attention, the main backbone's and the experts' (see
        `with_key_keep`).
      video_key_keep: [B, N_video_latent_tokens] boolean, optional: likewise for the video latent tokens. The
        action-flow subset's video stream takes the same rows of both masks.
      return_video_hidden: return the video tokens before the output projection in `JointOutput.video_hidden`
        instead of `video_velocity`, for callers that apply their own output projections.
      value_expert_names: the clean value experts to run, in place of running all of them whenever `actions` is
        present. An expert that reads no actions (`MoTExpertSpec.reads_actions`) runs without them;
        `JointOutput.expert_readouts` holds each one's readout.

    Returns a `JointOutput` NamedTuple. `block_diagnostics` is populated only
    when `return_block_diagnostics=True`, and then covers only the blocks that ran.
    """
    if video_action_eligibility_mask is not None and self.candidate_action_token_layout == "none":
      raise ValueError(
          "video_action_eligibility_mask requires main-backbone candidate-action tokens; "
          "set candidate_action_token_layout='actions' or 'actions_and_readout'"
      )
    if video_action_token_mask is not None and video_action_eligibility_mask is None:
      raise ValueError("video_action_token_mask requires video_action_eligibility_mask")
    if video_action_token_mask is not None and self.candidate_action_token_layout != "actions":
      raise ValueError(
          "video_action_token_mask requires candidate_action_token_layout='actions': a readout token would "
          f"carry the masked actions to the visible ones, got {self.candidate_action_token_layout!r}."
      )
    if truncate_to_expert_depth and main_backbone_depth is not None:
      raise ValueError("pass either truncate_to_expert_depth or main_backbone_depth, not both.")
    num_blocks_to_run = self._resolve_main_backbone_depth(main_backbone_depth)
    truncates_depth = truncate_to_expert_depth or main_backbone_depth is not None
    if truncates_depth and self.candidate_action_token_layout == "actions_and_readout":
      raise ValueError(
          "main_backbone_depth requires candidate_action_token_layout 'none' or 'actions': the "
          "'actions_and_readout' layout reads its value readout from the final main-backbone block."
      )

    inputs = self._prepare_inputs(
        observation_latents,
        video_latents,
        timesteps,
        cross_attn_context,
        cross_attn_mask,
        proprio,
        latent_text=latent_text,
    )
    inputs = self.with_key_keep(inputs, observation_key_keep, video_key_keep, proprio=proprio)
    x_obs = inputs.observation_tokens

    backbone_carries_candidate_actions = self.candidate_action_token_layout != "none"
    is_flow_expert_only_forward = flow_expert_inputs is not None and video_latents is None

    if actions is None and backbone_carries_candidate_actions and not is_flow_expert_only_forward:
      raise ValueError(
          f"candidate_action_token_layout={self.candidate_action_token_layout!r} requires candidate actions on "
          "every video/value forward; actions=None is legal only on a flow-expert-only forward "
          "(flow_expert_inputs set, video_latents=None)."
      )

    if actions is None or not backbone_carries_candidate_actions:
      x_value = self._empty_value_stream(x_obs)
      num_candidate_actions = 1
      tokens_per_candidate_action = 0
      candidate_positions = None
    else:
      if actions.shape[1] < 1:
        raise ValueError("actions must contain at least one candidate")
      x_value, num_candidate_actions, tokens_per_candidate_action = self._build_candidate_action_tokens(
          actions, x_obs.dtype
      )
      candidate_positions = self._candidate_action_positions(
          inputs.layout, tokens_per_candidate_action=tokens_per_candidate_action
      )

    expert_states = self._init_expert_states(
        actions, inputs, proprio, flow_expert_inputs, value_expert_proprio, value_expert_names
    )

    running_expert_depth = self._running_expert_depth(expert_states)
    if actions is None and is_flow_expert_only_forward and running_expert_depth == 0:
      raise ValueError("flow_expert_inputs selects none of the backbone's flow experts on a flow-expert-only forward.")
    if truncates_depth and running_expert_depth == 0:
      depth_argument = "truncate_to_expert_depth" if truncate_to_expert_depth else "main_backbone_depth"
      raise ValueError(
          f"{depth_argument} requires a running expert to bound the depth; none runs on this forward "
          "(pass actions or value_expert_names for a value expert, or flow_expert_inputs for a flow expert)."
      )
    if truncate_to_expert_depth:
      main_backbone_depth = num_blocks_to_run = running_expert_depth
    elif main_backbone_depth is not None and main_backbone_depth < running_expert_depth:
      raise ValueError(
          f"main_backbone_depth={main_backbone_depth} is shallower than the deepest running expert "
          f"({running_expert_depth} layers); pass main_backbone_depth >= that depth or "
          "truncate_to_expert_depth=True."
      )

    subset_stream = None
    if action_flow_subset is not None:
      if video_latents is None or flow_expert_inputs is not None or truncates_depth:
        raise ValueError(
            "action_flow_subset needs video_latents, the full backbone depth and no flow_expert_inputs of the forward."
        )
      subset_stream = self._prepare_action_flow_subset(
          action_flow_subset,
          observation_latents,
          cross_attn_context,
          cross_attn_mask,
          proprio,
          observation_key_keep=observation_key_keep,
          video_key_keep=video_key_keep,
      )

    streams, expert_states, subset_stream, block_diagnostics = self._run_blocks(
        inputs,
        StreamBatch(x_value, x_obs, inputs.video_tokens),
        expert_states,
        subset_stream,
        num_blocks_to_run=num_blocks_to_run,
        running_expert_depth=running_expert_depth,
        candidate_positions=candidate_positions,
        num_candidate_actions=num_candidate_actions,
        tokens_per_candidate_action=tokens_per_candidate_action,
        video_action_eligibility_mask=video_action_eligibility_mask,
        video_action_token_mask=video_action_token_mask,
        return_block_diagnostics=return_block_diagnostics,
        deterministic=deterministic,
        rngs=rngs,
    )

    action_value_outputs = self._extract_action_value_outputs(
        streams.value, num_candidate_actions, tokens_per_candidate_action, expert_states
    )
    if subset_stream is not None:
      subset_outputs = self._extract_action_value_outputs(
          self._empty_value_stream(subset_stream.inputs.observation_tokens),
          num_candidate_actions=1,
          tokens_per_candidate_action=0,
          expert_states=subset_stream.expert_states,
      )
      action_value_outputs = action_value_outputs._replace(action_velocity=subset_outputs.action_velocity)

    video_velocity: jax.Array | None = None
    video_hidden: jax.Array | None = None
    if video_latents is not None and main_backbone_depth is None:
      assert streams.video is not None
      if return_video_hidden:
        video_hidden = self._video_hidden(streams.video, inputs)
      else:
        video_velocity = self._video_output(streams.video, inputs, video_latents)
    elif return_video_hidden:
      raise ValueError("return_video_hidden needs video_latents and the full backbone depth.")

    return JointOutput(
        video_velocity=video_velocity,
        action_features=action_value_outputs.action_features,
        readout_features=action_value_outputs.readout_features,
        block_diagnostics=block_diagnostics,
        action_velocity=action_value_outputs.action_velocity,
        video_hidden=video_hidden,
        expert_readouts=action_value_outputs.expert_readouts,
    )
