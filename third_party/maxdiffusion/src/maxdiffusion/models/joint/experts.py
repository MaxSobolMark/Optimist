"""
Mixture-of-Transformers expert layers for joint video + action backbones.

Each expert has one narrow layer per main-backbone block it spans (an expert may
span only the first blocks). Its candidate-specific tokens attend to configured
main-backbone K/V and to their own candidate group. Optional expert-owned
cross-attention consumes privately projected text and proprioception. Expert
Q/K/V share the main backbone's attention width, while the residual and
feed-forward widths are configured per expert. Expert queries and keys are
rotated by the backbone family's rotary encoding, so they share the attention
space of the main-backbone keys they attend to.
"""

from typing import Any, Callable, NamedTuple, TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import nnx

from ..embeddings_flax import NNXPixArtAlphaTextProjection
from ..normalization_flax import FP32LayerNorm
from .attention import (
    AttentionKV,
    apply_candidate_action_attention,
    count_nonfinite,
    gated_fp32_residual,
    split_heads,
)
from .blocks import AdaLNModulation, ExpertAttention, ExpertFeedForward, FlowConditioning
from .mot_config import (
    MoTCleanActionTokenInputSpec,
    MoTExpertSpec,
    MoTNoisedActionTokenInputSpec,
    MoTProprioPrefixSpec,
    MoTReadoutSpec,
    MoTSharedActionTokenInputSpec,
    MoTSourceSpec,
    MoTSpec,
    MoTTimestepConditioningSpec,
    MoTVelocityHeadSpec,
)

if TYPE_CHECKING:
  from ... import common_types

# Expert specs are defined in `mot_config` and re-exported as part of this module's public API.
__all__ = [
    "ActionTokenMlp",
    "ApplyRotary",
    "MoTCleanActionTokenInputSpec",
    "MoTExpert",
    "MoTExpertLayer",
    "MoTExpertSpec",
    "MoTExpertState",
    "MoTFlowExpert",
    "MoTNoisedActionTokenInputSpec",
    "MoTProprioPrefixSpec",
    "MoTReadoutSpec",
    "MoTSharedActionTokenInputSpec",
    "MoTSourceSpec",
    "MoTSpec",
    "MoTTimestepConditioningSpec",
    "MoTValueExpert",
    "MoTVelocityHeadSpec",
    "ProprioMlpEncoder",
    "apply_adaln_modulation",
    "project_tokens_to_qkv",
]

# Rotates `[batch, heads, tokens, head_dim]` queries and keys at the given positions: the backbone
# family's rotary encoding.
ApplyRotary = Callable[[jax.Array, jax.Array, Any], tuple[jax.Array, jax.Array]]


class ActionTokenMlp(nnx.Module):
  """Embeds each step of an action chunk as one token.

  With `init_fc2_to_zero=True` (the default) the final linear is zero-initialized,
  so every embedded action token is zero at initialization. A
  diffusion-style flow expert passes `False` because its noised-token embedder
  must carry input signal at initialization.
  """

  def __init__(
      self,
      rngs: nnx.Rngs,
      action_dim: int,
      hidden_dim: int,
      out_dim: int,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: jax.lax.Precision | None = None,
      init_fc2_to_zero: bool = True,
  ):
    self.fc1 = nnx.Linear(
        rngs=rngs,
        in_features=action_dim,
        out_features=hidden_dim,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
    )
    self.fc2 = nnx.Linear(
        rngs=rngs,
        in_features=hidden_dim,
        out_features=out_dim,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.zeros if init_fc2_to_zero else nnx.initializers.lecun_normal(),
        bias_init=nnx.initializers.zeros,
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    return self.fc2(jax.nn.gelu(self.fc1(x), approximate=True))


class ProprioMlpEncoder(nnx.Module):
  """Embeds a proprioception vector as one token of width `out_features`.

  `fc1 -> LayerNorm -> GELU -> fc2`, computed in float32 at the highest matmul precision whatever the model's
  activation dtype, so geometry that differs below bf16 resolution still reaches the token. The `fc1` and `fc2`
  parameters are created in `weights_dtype` (training upcasts trainable parameters to float32) and the LayerNorm
  parameters are always float32. `fc2` takes the standard initialization, so the token carries signal at
  initialization.
  """

  def __init__(
      self,
      rngs: nnx.Rngs,
      *,
      in_features: int,
      hidden_dim: int,
      out_features: int,
      eps: float,
      weights_dtype: jnp.dtype,
  ):
    self.fc1 = nnx.Linear(
        rngs=rngs,
        in_features=in_features,
        out_features=hidden_dim,
        dtype=jnp.float32,
        param_dtype=weights_dtype,
        precision=jax.lax.Precision.HIGHEST,
    )
    self.norm = FP32LayerNorm(rngs=rngs, dim=hidden_dim, eps=eps, elementwise_affine=True)
    self.fc2 = nnx.Linear(
        rngs=rngs,
        in_features=hidden_dim,
        out_features=out_features,
        dtype=jnp.float32,
        param_dtype=weights_dtype,
        precision=jax.lax.Precision.HIGHEST,
        kernel_init=nnx.initializers.lecun_normal(),
        bias_init=nnx.initializers.zeros,
    )

  def __call__(self, proprio: jax.Array) -> jax.Array:
    """Return the float32 token, `[batch, out_features]`, for `proprio` of shape `[batch, in_features]`."""
    hidden = self.fc1(proprio.astype(jnp.float32))
    return self.fc2(jax.nn.gelu(self.norm(hidden), approximate=True))


def project_tokens_to_qkv(
    attn: ExpertAttention, tokens: jax.Array, positions: Any, apply_rotary: ApplyRotary
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Project tokens through `attn`'s q/k/v, split heads, and rotate q/k at `positions`.

  Returns `(q, k, v)` shaped `[batch, heads, num_tokens, head_dim]`.
  """
  q, k, v = attn.project(tokens, tokens)
  q = split_heads(q, attn.heads, attn.dim_head)
  k = split_heads(k, attn.heads, attn.dim_head)
  v = split_heads(v, attn.heads, attn.dim_head)
  q, k = apply_rotary(q, k, positions)
  return q, k, v


# ─── per-forward expert state ────────────────────────────────────────────────


class MoTExpertState(NamedTuple):
  """One expert's state during a forward pass.

  Only `tokens` changes between layers. The concrete expert defines whether
  each candidate group contains action tokens, readout tokens, or both.

  Attributes:
    tokens: Packed candidate-specific expert tokens,
      `[batch, num_candidate_actions * tokens_per_candidate_action, hidden_dim]`.
    cross_attention_context: Expert-owned text and optional proprioception
      projected to the expert width, or `None` when cross-attention is disabled.
    cross_attention_mask: Padding mask for `cross_attention_context`.
    rope: Rotary encoding of the positions of `tokens`, tiled over candidate actions, in the format the
      family's `apply_rotary` consumes (an `LtxRotary` for LTX-2.5).
    timestep_projection: Per-example `[batch, 6, hidden_dim]` AdaLN conditioning for a flow expert;
      `None` for clean value experts.
    clean_prefix_timestep_projection: `[1, 6, hidden_dim]` AdaLN conditioning at the clean diffusion timestep for
      a flow expert's leading clean tokens (its clean action-prefix steps and proprio-prefix tokens); `None`
      without any.
    future_visible: Per-example `[batch]` booleans; where false the expert's attention to the main
      backbone's video (future) tokens is masked out. `None` leaves every source visible.
    own_key_mask: `[batch, tokens]` booleans over the expert's own keys; false keys (padded clean-prefix steps and
      padded proprio lags) are hidden from every query. `None` keeps every key visible.
  """

  tokens: jax.Array
  cross_attention_context: jax.Array | None
  cross_attention_mask: jax.Array | None
  rope: Any
  timestep_projection: jax.Array | None = None
  clean_prefix_timestep_projection: jax.Array | None = None
  future_visible: jax.Array | None = None
  own_key_mask: jax.Array | None = None


# ─── AdaLN ───────────────────────────────────────────────────────────────────


def apply_adaln_modulation(
    tokens: jax.Array,
    norm: FP32LayerNorm,
    modulation_shift: jax.Array,
    modulation_scale: jax.Array,
) -> jax.Array:
  """Normalize `[batch, tokens, dim]` tokens in fp32, then apply AdaLN shift and scale.

  The shift and scale are per-example `[batch, dim]` or per-token `[batch, tokens, dim]`. The result stays fp32;
  callers cast it back to the residual-stream dtype.
  """
  if modulation_scale.ndim == 2:
    modulation_scale = modulation_scale[:, None, :]
    modulation_shift = modulation_shift[:, None, :]
  return norm(tokens.astype(jnp.float32)) * (1.0 + modulation_scale) + modulation_shift


# ─── expert modules ──────────────────────────────────────────────────────────


class MoTExpertLayer(nnx.Module):
  """One narrow expert layer, paired 1:1 with a main-backbone block.

  The layer applies self-attention over configured main-backbone sources and
  the expert's candidate-specific tokens, optional expert-owned
  cross-attention, and a feed-forward block. Its attention projections map the
  expert width into the main backbone's shared multi-head attention space.
  """

  def __init__(
      self,
      rngs: nnx.Rngs,
      *,
      hidden_dim: int,
      ffn_dim: int,
      num_heads: int,
      head_dim: int,
      expert_specific_cross_attention: bool,
      qk_norm: str,
      eps: float,
      dropout: float,
      flash_min_seq_length: int,
      flash_block_sizes: "common_types.BlockSizes | None",
      mesh: jax.sharding.Mesh | None,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: jax.lax.Precision | None,
      attention_kernel: str,
      mask_padding_tokens: bool,
      use_memory_efficient_attention: bool,
  ):
    """Build an expert-width transformer layer in the shared attention space."""
    self.self_attn = ExpertAttention(
        rngs=rngs,
        query_dim=hidden_dim,
        heads=num_heads,
        dim_head=head_dim,
        qk_norm=qk_norm,
        eps=eps,
        flash_min_seq_length=flash_min_seq_length,
        flash_block_sizes=flash_block_sizes,
        mesh=mesh,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        attention_kernel=attention_kernel,
        use_memory_efficient_attention=use_memory_efficient_attention,
        dropout=dropout,
        mask_padding_tokens=mask_padding_tokens,
        residual_checkpoint_name="mot_self_attn",
    )
    self.norm1 = FP32LayerNorm(rngs=rngs, dim=hidden_dim, eps=eps, elementwise_affine=False)
    self.cross_attn = nnx.data(None)
    self.norm2 = nnx.data(None)
    if expert_specific_cross_attention:
      self.cross_attn = ExpertAttention(
          rngs=rngs,
          query_dim=hidden_dim,
          cross_attention_dim=hidden_dim,
          heads=num_heads,
          dim_head=head_dim,
          qk_norm=qk_norm,
          eps=eps,
          flash_min_seq_length=flash_min_seq_length,
          flash_block_sizes=flash_block_sizes,
          mesh=mesh,
          dtype=dtype,
          weights_dtype=weights_dtype,
          precision=precision,
          attention_kernel=attention_kernel,
          use_memory_efficient_attention=use_memory_efficient_attention,
          dropout=dropout,
          mask_padding_tokens=mask_padding_tokens,
          residual_checkpoint_name="mot_cross_attn",
      )
      self.norm2 = FP32LayerNorm(rngs=rngs, dim=hidden_dim, eps=eps, elementwise_affine=True)
    self.norm3 = FP32LayerNorm(rngs=rngs, dim=hidden_dim, eps=eps, elementwise_affine=False)
    self.ffn = ExpertFeedForward(
        rngs=rngs,
        dim=hidden_dim,
        inner_dim=ffn_dim,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        dropout=dropout,
    )

  def __call__(
      self,
      tokens: jax.Array,
      *,
      shared_source_kv: AttentionKV | None,
      candidate_source_kv: AttentionKV | None,
      shared_source_key_mask: jax.Array | None = None,
      own_key_mask: jax.Array | None = None,
      rope: Any,
      apply_rotary: ApplyRotary,
      num_candidate_actions: int,
      cross_attention_context: jax.Array | None,
      cross_attention_mask: jax.Array | None,
      modulation: AdaLNModulation | None,
      deterministic: bool,
      rngs: nnx.Rngs | None,
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Apply one expert layer independently to each candidate action.

    Args:
      tokens: Expert tokens packed in candidate-action order,
        `[batch, num_candidate_actions * tokens_per_candidate_action, hidden_dim]`.
      shared_source_kv: Gradient-gated main-backbone source shared by every
        candidate action, such as observation K/V.
      candidate_source_kv: Gradient-gated main-backbone source packed in
        candidate-action order, such as main-backbone action K/V.
      shared_source_key_mask: Optional `[batch, shared source tokens]` boolean mask over
        `shared_source_kv`.
      own_key_mask: Optional `[batch, tokens]` boolean mask over the expert's own keys.
      rope: Rotary encoding of the positions of `tokens`, in the format `apply_rotary` consumes.
      apply_rotary: The backbone family's rotary encoding.
      num_candidate_actions: Number of candidate groups packed into `tokens`.
      cross_attention_context: Expert-owned projected text and optional
        proprioception for cross-attention.
      cross_attention_mask: Padding mask for `cross_attention_context`.
      modulation: per-layer AdaLN shift/scale/gate for a flow expert; `None` (clean experts) means
        plain norms and ungated residuals.
      deterministic: disables dropout when True.
      rngs: dropout RNGs (only consulted when not deterministic).

    Returns:
      Updated tokens and per-stage non-finite counts.
    """
    stage_nonfinite_counts: dict[str, jax.Array] = {}

    if modulation is None:
      tokens_pre_self_attn = self.norm1(tokens.astype(jnp.float32)).astype(tokens.dtype)
    else:
      tokens_pre_self_attn = apply_adaln_modulation(
          tokens, self.norm1, modulation.shift_attn, modulation.scale_attn
      ).astype(tokens.dtype)
    query, key, value = project_tokens_to_qkv(self.self_attn, tokens_pre_self_attn, rope, apply_rotary)
    self_attn_out = apply_candidate_action_attention(
        self.self_attn.attention_op,
        query,
        key,
        value,
        num_candidate_actions=num_candidate_actions,
        shared_source_kv=shared_source_kv,
        candidate_source_kv=candidate_source_kv,
        shared_key_mask=shared_source_key_mask,
        own_key_mask=own_key_mask,
        deterministic=deterministic,
    )
    self_attn_out = self.self_attn.proj_attn(self_attn_out)
    tokens = gated_fp32_residual(tokens, self_attn_out, modulation.gate_attn if modulation is not None else None)
    stage_nonfinite_counts["post_self_attn"] = count_nonfinite(tokens)

    if self.cross_attn is not None:
      assert cross_attention_context is not None, "expert-specific cross-attention requires a private context"
      assert self.norm2 is not None
      tokens_pre_cross_attn = self.norm2(tokens.astype(jnp.float32)).astype(tokens.dtype)
      cross_attn_out = self.cross_attn.cross_attention(
          hidden_states=tokens_pre_cross_attn,
          encoder_hidden_states=cross_attention_context,
          encoder_attention_mask=cross_attention_mask,
          deterministic=deterministic,
          rngs=rngs,
      )
      tokens = gated_fp32_residual(tokens, cross_attn_out)
      stage_nonfinite_counts["post_cross_attn"] = count_nonfinite(tokens)

    if modulation is None:
      tokens_pre_mlp = self.norm3(tokens.astype(jnp.float32)).astype(tokens.dtype)
    else:
      tokens_pre_mlp = apply_adaln_modulation(tokens, self.norm3, modulation.shift_mlp, modulation.scale_mlp).astype(
          tokens.dtype
      )
    mlp_out = self.ffn(tokens_pre_mlp, deterministic=deterministic, rngs=rngs)
    tokens = gated_fp32_residual(tokens, mlp_out, modulation.gate_mlp if modulation is not None else None)
    stage_nonfinite_counts["post_mlp"] = count_nonfinite(tokens)

    return tokens, stage_nonfinite_counts


class MoTExpert(nnx.Module):
  """One named expert with role-specific tokens and a private transformer stack.

  Expert layers use standard initialization. Readout tokens, the clean-action embedder's final layer, the
  shared-action bridge, and the private proprioception encoder are zero-initialized. Flow experts use a nonzero final
  action-embedder layer so their velocity output carries signal at initialization.

  AdaLN experts (`modulation="adaln"`) get a stacked per-layer modulation
  table. `MoTFlowExpert` owns the timestep embedder that feeds this table.

  `layers` may be shorter than the backbone depth for a partial-depth expert
  (`spec.num_layers`).
  """

  def __init__(
      self,
      rngs: nnx.Rngs,
      spec: MoTExpertSpec,
      *,
      num_layers: int,
      num_heads: int,
      head_dim: int,
      action_dim: int,
      action_horizon: int,
      text_dim: int,
      proprio_dim: int | None,
      qk_norm: str,
      eps: float,
      dropout: float,
      flash_min_seq_length: int,
      flash_block_sizes: "common_types.BlockSizes | None",
      mesh: jax.sharding.Mesh | None,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: jax.lax.Precision | None,
      attention_kernel: str,
      mask_padding_tokens: bool,
      use_memory_efficient_attention: bool,
      embed_fc2_zero_init: bool = True,
      build_text_context_projection: bool = True,
  ):
    """Build the expert modules described by `spec`.

    The layer stack may be a prefix of the backbone depth (`spec.num_layers`),
    with expert layer `i` paired to main-backbone block `i`. `action_horizon`
    is the backbone's per-candidate chunk length; `self.action_horizon` is the
    expert's own horizon, `spec.action_horizon` when set and otherwise the
    backbone's.

    `embed_fc2_zero_init=False` gives the private action embedder a nonzero
    final layer. `build_text_context_projection=False` skips the expert-owned
    text projection for a subclass that projects text itself (`MoTFlowExpert`
    uses its `condition_embedder`). A non-None `proprio_dim` gives an expert with expert-specific cross-attention a
    zero-initialized linear proprioception encoder whose token joins its text context. An expert whose spec sets
    `proprio_prefix` reads proprioception only through its prefix tokens, so it requires `proprio_dim` to be None.
    """
    if spec.proprio_prefix is not None and proprio_dim is not None:
      raise ValueError(
          f"expert {spec.name!r}: an expert with proprio_prefix reads proprioception through its prefix tokens and "
          "builds no vector proprioception encoder, so proprio_dim must be None"
      )
    if spec.num_layers is not None and spec.num_layers > num_layers:
      raise ValueError(
          f"expert {spec.name!r}: spec num_layers={spec.num_layers} exceeds the backbone depth "
          f"({num_layers} layers); a partial-depth expert joins only the first K <= num_layers backbone layers"
      )
    effective_num_layers = spec.num_layers if spec.num_layers is not None else num_layers
    if spec.action_horizon is not None and spec.action_horizon > action_horizon:
      raise ValueError(
          f"expert {spec.name!r}: spec action_horizon={spec.action_horizon} exceeds the backbone action horizon "
          f"({action_horizon}); an expert can only embed a leading prefix of each candidate chunk"
      )
    self.spec = spec
    self.action_dim = action_dim
    self.action_horizon = spec.action_horizon if spec.action_horizon is not None else action_horizon
    self.compute_dtype = dtype

    self.action_token_embed = nnx.data(None)
    if spec.token_inputs and not isinstance(spec.token_inputs[0], MoTSharedActionTokenInputSpec):
      (token_input,) = spec.token_inputs
      self.action_token_embed = ActionTokenMlp(
          rngs=rngs,
          action_dim=action_dim,
          hidden_dim=spec.hidden_dim * token_input.embedder_hidden_dim_mult,
          out_dim=spec.hidden_dim,
          dtype=dtype,
          weights_dtype=weights_dtype,
          precision=precision,
          init_fc2_to_zero=embed_fc2_zero_init,
      )

    # Orbax cannot serialize zero-size arrays, so experts without readouts keep
    # these fields unset instead of allocating an empty parameter.
    self.readout_tokens = nnx.data(None)
    self.readout_norm = nnx.data(None)
    if spec.readouts:
      self.readout_tokens = nnx.Param(jnp.zeros((spec.num_readout_tokens, spec.hidden_dim), dtype=weights_dtype))
      self.readout_norm = FP32LayerNorm(rngs=rngs, dim=spec.hidden_dim, eps=eps, elementwise_affine=True)

    self.text_context_projection = nnx.data(None)
    self.proprio_encoder = nnx.data(None)
    if spec.expert_specific_cross_attention:
      if build_text_context_projection:
        # Project text once so every expert cross-attention layer consumes the
        # expert width rather than the larger input embedding width. The
        # projection runs in float32 regardless of the activation dtype, like the
        # main backbone's text embedder.
        self.text_context_projection = NNXPixArtAlphaTextProjection(
            rngs=rngs,
            in_features=text_dim,
            hidden_size=spec.hidden_dim,
            dtype=jnp.float32,
            weights_dtype=weights_dtype,
            precision=precision,
        )
      if proprio_dim is not None:
        # Proprioception joins raw text before the expert-owned projection, so
        # this encoder outputs the raw text width.
        self.proprio_encoder = nnx.Linear(
            rngs=rngs,
            in_features=proprio_dim,
            out_features=text_dim,
            dtype=dtype,
            param_dtype=weights_dtype,
            precision=precision,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
        )

    self.layers = nnx.data(
        [
            MoTExpertLayer(
                rngs=rngs,
                hidden_dim=spec.hidden_dim,
                ffn_dim=spec.ffn_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                expert_specific_cross_attention=spec.expert_specific_cross_attention,
                qk_norm=qk_norm,
                eps=eps,
                dropout=dropout,
                flash_min_seq_length=flash_min_seq_length,
                flash_block_sizes=flash_block_sizes,
                mesh=mesh,
                dtype=dtype,
                weights_dtype=weights_dtype,
                precision=precision,
                attention_kernel=attention_kernel,
                mask_padding_tokens=mask_padding_tokens,
                use_memory_efficient_attention=use_memory_efficient_attention,
            )
            for _ in range(effective_num_layers)
        ]
    )

    self.modulation_table = nnx.data(None)
    if spec.modulation == "adaln":
      self.modulation_table = nnx.Param(
          jax.random.normal(rngs.params(), (effective_num_layers, 1, 6, spec.hidden_dim)) / spec.hidden_dim**0.5
      )

    # Initialize this optional bridge last to preserve parameter RNG assignment
    # for expert configurations that do not use it.
    self.action_bridge = nnx.data(None)
    if spec.token_inputs and isinstance(spec.token_inputs[0], MoTSharedActionTokenInputSpec):
      self.action_bridge = nnx.Linear(
          rngs=rngs,
          in_features=num_heads * head_dim,
          out_features=spec.hidden_dim,
          dtype=dtype,
          param_dtype=weights_dtype,
          precision=precision,
          kernel_init=nnx.initializers.zeros,
          bias_init=nnx.initializers.zeros,
      )

  def tokens_per_candidate_action(self) -> int:
    """Return this expert's token count for one candidate action."""
    return self.spec.tokens_per_candidate_action(self.action_horizon)

  @property
  def uses_shared_action_tokens(self) -> bool:
    """Whether this expert bridges the main-backbone action embedder."""
    return self.action_bridge is not None

  def _embed_candidate_actions(
      self,
      actions: jax.Array | None,
      batch_size: int,
      dtype: jnp.dtype,
  ) -> jax.Array:
    """Validate and embed candidate actions whose horizon is `self.action_horizon`."""
    if actions is None:
      raise ValueError(f"expert {self.spec.name!r} has an action-token input and requires actions")
    if (
        actions.ndim != 4
        or actions.shape[0] != batch_size
        or actions.shape[1] < 1
        or actions.shape[2] != self.action_horizon
        or actions.shape[3] != self.action_dim
    ):
      raise ValueError(
          f"expert {self.spec.name!r} expected actions with shape "
          f"({batch_size}, num_candidate_actions, {self.action_horizon}, {self.action_dim}), "
          f"got {actions.shape}"
      )
    assert self.action_token_embed is not None
    return self.action_token_embed(actions.astype(dtype))

  def build_tokens(self, actions: jax.Array | None, batch_size: int, dtype: jnp.dtype) -> jax.Array:
    """Pack role-specific tokens in candidate-action order."""
    raise NotImplementedError(
        f"expert {self.spec.name!r}: build_tokens is role-specific; use MoTValueExpert or MoTFlowExpert"
    )

  def _append_private_proprio(
      self,
      raw_text_context: jax.Array,
      raw_text_mask: jax.Array | None,
      proprio: jax.Array | None,
  ) -> tuple[jax.Array, jax.Array | None]:
    """Append privately encoded proprioception to the raw text sequence."""
    if proprio is None:
      return raw_text_context, raw_text_mask
    assert self.proprio_encoder is not None, f"expert {self.spec.name!r} got proprio but was built without proprio_dim"
    proprio_token = self.proprio_encoder(proprio.astype(raw_text_context.dtype))[:, None, :]
    context = jnp.concatenate([raw_text_context, proprio_token], axis=1)
    if raw_text_mask is None:
      return context, None
    extra_mask = jnp.ones((raw_text_mask.shape[0], 1), dtype=raw_text_mask.dtype)
    return context, jnp.concatenate([raw_text_mask, extra_mask], axis=1)

  def build_cross_attention_context(
      self,
      raw_text_context: jax.Array,
      raw_text_mask: jax.Array | None,
      proprio: jax.Array | None,
  ) -> tuple[jax.Array | None, jax.Array | None]:
    """Build the expert-owned cross-attention context.

    Proprioception is encoded and appended to the raw text, then the combined
    sequence is projected to the expert width. Returns `(None, None)` when the
    expert has no expert-owned text projection.
    """
    if self.text_context_projection is None:
      return None, None
    context, mask = self._append_private_proprio(raw_text_context, raw_text_mask, proprio)
    projected_context = self.text_context_projection(context).astype(self.compute_dtype)
    return projected_context, mask

  def modulation_for_layer(
      self,
      layer_idx: int,
      timestep_projection: jax.Array | None,
      clean_prefix_timestep_projection: jax.Array | None = None,
      num_candidate_actions: int = 1,
  ) -> AdaLNModulation | None:
    """This layer's AdaLN modulation, or None for clean experts.

    `timestep_projection` is the per-example `[batch, 6, hidden_dim]` diffusion-timestep projection; it is added
    in fp32 to the layer's learned `[1, 6, hidden_dim]` table, giving `[batch, hidden_dim]` modulation. With
    `clean_prefix_timestep_projection` (`[1, 6, hidden_dim]`), every leading clean token (clean action-prefix steps
    and proprio-prefix tokens) takes the modulation of the clean timestep instead, giving per-token
    `[batch, tokens, hidden_dim]` modulation that is selected by token position, so XLA fuses it into its consumers
    rather than storing a per-token table.
    """
    if self.modulation_table is None:
      return None
    assert timestep_projection is not None, "AdaLN experts require a timestep projection"
    table = self.modulation_table[...][layer_idx]

    def modulation_from(projection: jax.Array) -> AdaLNModulation:
      combined = table + projection.astype(jnp.float32)
      return AdaLNModulation(*(jnp.squeeze(part, axis=1) for part in jnp.split(combined, 6, axis=1)))

    modulation = modulation_from(timestep_projection)
    if clean_prefix_timestep_projection is None:
      return modulation
    is_clean_prefix = self.clean_prefix_token_mask(num_candidate_actions)[None, :, None]
    return AdaLNModulation(
        *(
            jnp.where(is_clean_prefix, clean_part[:, None, :], noised_part[:, None, :])
            for clean_part, noised_part in zip(modulation_from(clean_prefix_timestep_projection), modulation)
        )
    )

  def clean_prefix_token_mask(self, num_candidate_actions: int) -> jax.Array:
    """`[num_candidate_actions * tokens_per_candidate]` booleans, true on each candidate's leading clean tokens."""
    offsets = self.spec.segment_offsets(self.action_horizon)
    is_clean_prefix = jnp.arange(offsets.total) < offsets.chunk
    return jnp.tile(is_clean_prefix, num_candidate_actions)

  def extract_readout(self, tokens: jax.Array, num_candidate_actions: int) -> jax.Array:
    """Return each candidate action's normalized final readout token, `[batch, num_candidate_actions, hidden_dim]`."""
    assert self.readout_norm is not None
    batch_size = tokens.shape[0]
    tokens_per_candidate_action = self.tokens_per_candidate_action()
    tokens_by_candidate_action = tokens.reshape(
        batch_size,
        num_candidate_actions,
        tokens_per_candidate_action,
        self.spec.hidden_dim,
    )
    return self.readout_norm(tokens_by_candidate_action[:, :, -1, :])


# ─── clean value expert ──────────────────────────────────────────────────────


class MoTValueExpert(MoTExpert):
  """A timestep-free expert that produces one value readout per candidate action."""

  def build_tokens(
      self,
      actions: jax.Array | None,
      batch_size: int,
      dtype: jnp.dtype,
      *,
      main_backbone_action_tokens: jax.Array | None = None,
  ) -> jax.Array:
    """Pack value-expert tokens in candidate-action order.

    Each candidate carries a learned readout plus either privately embedded
    action tokens for the leading `self.action_horizon` steps of its chunk,
    bridged main-backbone action tokens, or no action tokens.
    For a readout-only expert (no token input), any action information arrives through an 'action'
    attention source and `actions` supplies only the number of candidates; without that source the
    expert reads no actions and has a single candidate.
    """
    assert self.readout_tokens is not None, f"value expert {self.spec.name!r} must carry readout tokens"
    num_readouts = self.spec.num_readout_tokens
    if self.action_bridge is not None:
      assert main_backbone_action_tokens is not None, "shared value tokens require main-backbone action tokens"
      action_tokens = self.action_bridge(main_backbone_action_tokens.astype(dtype))
      num_candidate_actions = action_tokens.shape[1]
    elif self.action_token_embed is not None:
      leading_actions = None if actions is None else actions[:, :, : self.action_horizon]
      action_tokens = self._embed_candidate_actions(leading_actions, batch_size, dtype)
      num_candidate_actions = action_tokens.shape[1]
    elif self.spec.reads_actions:
      assert actions is not None, f"value expert {self.spec.name!r} needs actions to count candidates"
      action_tokens = None
      num_candidate_actions = actions.shape[1]
    else:
      action_tokens = None
      num_candidate_actions = 1
    readouts = jnp.broadcast_to(
        self.readout_tokens.value[None, None, :, :],
        (batch_size, num_candidate_actions, num_readouts, self.spec.hidden_dim),
    ).astype(dtype)
    tokens_by_candidate_action = (
        readouts if action_tokens is None else jnp.concatenate([action_tokens, readouts], axis=2)
    )
    tokens_per_candidate_action = self.tokens_per_candidate_action()
    return tokens_by_candidate_action.reshape(
        batch_size,
        num_candidate_actions * tokens_per_candidate_action,
        self.spec.hidden_dim,
    )


# ─── flow (diffusion-style) expert ───────────────────────────────────────────


class MoTFlowExpert(MoTExpert):
  """An AdaLN-conditioned expert that predicts action velocity.

  Each candidate's tokens are the leading clean tokens (`MoTExpertSpec.clean_prefix_steps` action steps, then the
  `MoTExpertSpec.proprio_prefix` tokens), followed by the noised action chunk, which alone feeds the velocity
  head. `MoTExpertSpec.segment_offsets` gives where each segment starts.
  """

  def __init__(
      self,
      rngs: nnx.Rngs,
      spec: MoTExpertSpec,
      *,
      num_layers: int,
      num_heads: int,
      head_dim: int,
      action_dim: int,
      action_horizon: int,
      text_dim: int,
      proprio_dim: int | None,
      qk_norm: str,
      eps: float,
      dropout: float,
      flash_min_seq_length: int,
      flash_block_sizes: "common_types.BlockSizes | None",
      mesh: jax.sharding.Mesh | None,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: jax.lax.Precision | None,
      attention_kernel: str,
      mask_padding_tokens: bool,
      use_memory_efficient_attention: bool,
  ):
    """Build the flow expert's token, conditioning, layer, and velocity modules."""
    super().__init__(
        rngs,
        spec,
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        action_dim=action_dim,
        action_horizon=action_horizon,
        text_dim=text_dim,
        proprio_dim=proprio_dim,
        qk_norm=qk_norm,
        eps=eps,
        dropout=dropout,
        flash_min_seq_length=flash_min_seq_length,
        flash_block_sizes=flash_block_sizes,
        mesh=mesh,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        attention_kernel=attention_kernel,
        mask_padding_tokens=mask_padding_tokens,
        use_memory_efficient_attention=use_memory_efficient_attention,
        embed_fc2_zero_init=False,
        build_text_context_projection=False,
    )
    assert spec.timestep_conditioning is not None, "MoTFlowExpert requires a timestep_conditioning spec"
    if not spec.velocity_heads:
      raise ValueError(f"flow expert {spec.name!r} has no velocity heads")
    self.condition_embedder = FlowConditioning(
        rngs=rngs,
        dim=spec.hidden_dim,
        time_freq_dim=spec.timestep_conditioning.freq_dim,
        text_embed_dim=text_dim,
        weights_dtype=weights_dtype,
        precision=precision,
    )
    self.velocity_heads = nnx.data(
        [
            nnx.Linear(
                rngs=rngs,
                in_features=spec.hidden_dim,
                out_features=self.action_dim,
                dtype=dtype,
                param_dtype=weights_dtype,
                precision=precision,
            )
            for _ in spec.velocity_heads
        ]
    )
    # Created after this expert's other parameters. On a backbone with neither `proprio_dim` nor `expert_proprio_dim`
    # (otherwise a plain expert builds a vector proprioception encoder that a prefixed one skips), those parameters
    # and everything built before this expert draw the values they drew without the prefix. Parameters built after
    # it, such as a later expert's, draw from a later point of the random stream.
    self.proprio_prefix_current_embed = nnx.data(None)
    self.proprio_prefix_lag_embed = nnx.data(None)
    if spec.proprio_prefix is not None:
      self.proprio_prefix_current_embed = ProprioMlpEncoder(
          rngs=rngs,
          in_features=spec.proprio_prefix.current_dim,
          hidden_dim=spec.proprio_prefix.encoder_hidden_dim,
          out_features=spec.hidden_dim,
          eps=eps,
          weights_dtype=weights_dtype,
      )
      self.proprio_prefix_lag_embed = ProprioMlpEncoder(
          rngs=rngs,
          in_features=spec.proprio_prefix.lag_dim,
          hidden_dim=spec.proprio_prefix.encoder_hidden_dim,
          out_features=spec.hidden_dim,
          eps=eps,
          weights_dtype=weights_dtype,
      )

  def _embed_proprio_prefix(
      self,
      current: jax.Array | None,
      lags: jax.Array | None,
      lags_is_pad: jax.Array | None,
      batch_size: int,
      dtype: jnp.dtype,
  ) -> jax.Array | None:
    """Embed the current proprioception and its lags as `[batch, 1 + num_lags, hidden_dim]` tokens.

    With `spec.proprio_prefix.order == "by_lag"` the current token comes first, then the lags; with
    `"chronological"` the lags come first and the current token last. The lag rows are embedded in the order they are
    given, which is token order (see `MoTProprioPrefixSpec`). The embedding MLPs run in float32 (see
    `ProprioMlpEncoder`) and the tokens are cast to `dtype`. A padded lag is zeroed before its embedding, so its token
    stays finite whatever the padded values hold. Returns `None` for an expert without a proprio prefix.
    """
    proprio_prefix = self.spec.proprio_prefix
    if proprio_prefix is None:
      if current is not None or lags is not None or lags_is_pad is not None:
        raise ValueError(f"flow expert {self.spec.name!r} got proprio prefix inputs but has no proprio_prefix")
      return None
    assert self.proprio_prefix_current_embed is not None and self.proprio_prefix_lag_embed is not None
    num_lags = proprio_prefix.num_lags
    for name, value, expected_shape in (
        ("proprio_prefix_current", current, (batch_size, proprio_prefix.current_dim)),
        ("proprio_prefix_lags", lags, (batch_size, num_lags, proprio_prefix.lag_dim)),
        ("proprio_prefix_lags_is_pad", lags_is_pad, (batch_size, num_lags)),
    ):
      if value is None or value.shape != expected_shape:
        raise ValueError(
            f"flow expert {self.spec.name!r} expected {name} with shape {expected_shape}, got "
            f"{None if value is None else value.shape}"
        )
    if not (jnp.issubdtype(current.dtype, jnp.floating) and jnp.issubdtype(lags.dtype, jnp.floating)):
      raise TypeError(
          f"flow expert {self.spec.name!r} expected floating proprio_prefix_current and proprio_prefix_lags, got "
          f"{current.dtype} and {lags.dtype}"
      )
    if lags_is_pad.dtype != jnp.bool_:
      raise TypeError(
          f"flow expert {self.spec.name!r} expected boolean proprio_prefix_lags_is_pad, got {lags_is_pad.dtype}"
      )
    lags = jnp.where(lags_is_pad[:, :, None], jnp.zeros((), dtype=lags.dtype), lags)
    current_token = self.proprio_prefix_current_embed(current)
    lag_tokens = self.proprio_prefix_lag_embed(lags.reshape(batch_size * num_lags, proprio_prefix.lag_dim))
    lag_tokens = lag_tokens.reshape(batch_size, num_lags, self.spec.hidden_dim)
    if proprio_prefix.order == "chronological":
      return jnp.concatenate([lag_tokens, current_token[:, None, :]], axis=1).astype(dtype)
    return jnp.concatenate([current_token[:, None, :], lag_tokens], axis=1).astype(dtype)

  def build_tokens(
      self,
      actions: jax.Array | None,
      batch_size: int,
      dtype: jnp.dtype,
      clean_prefix: jax.Array | None = None,
      proprio_prefix_current: jax.Array | None = None,
      proprio_prefix_lags: jax.Array | None = None,
      proprio_prefix_lags_is_pad: jax.Array | None = None,
  ) -> jax.Array:
    """Embed and pack noised actions in candidate-action order.

    With `spec.clean_prefix_steps`, `clean_prefix` (`[batch, clean_prefix_steps, action_dim]`) is embedded by the
    same action embedder and leads every candidate's noised chunk. With `spec.proprio_prefix`,
    `proprio_prefix_current` (`[batch, current_dim]`), `proprio_prefix_lags` (`[batch, num_lags, lag_dim]`) and
    `proprio_prefix_lags_is_pad` (`[batch, num_lags]` booleans) follow it as one current-proprioception token and
    one token per lag, in the order of `MoTExpertSpec.segment_offsets`. The rows of the lag inputs are in token
    order (see `MoTProprioPrefixSpec.order`). Both prefixes are the same for every candidate.
    """
    action_tokens = self._embed_candidate_actions(actions, batch_size, dtype)
    num_candidate_actions = action_tokens.shape[1]
    offsets = self.spec.segment_offsets(self.action_horizon)
    num_prefix_steps = offsets.proprio - offsets.clean_prefix
    num_proprio_tokens = offsets.chunk - offsets.proprio
    leading_tokens = []
    if num_prefix_steps:
      expected_shape = (batch_size, num_prefix_steps, self.action_dim)
      if clean_prefix is None or clean_prefix.shape != expected_shape:
        raise ValueError(
            f"flow expert {self.spec.name!r} expected clean_prefix with shape {expected_shape}, got "
            f"{None if clean_prefix is None else clean_prefix.shape}"
        )
      assert self.action_token_embed is not None
      prefix_tokens = self.action_token_embed(clean_prefix[:, None].astype(dtype))
      leading_tokens.append(
          jnp.broadcast_to(prefix_tokens, (batch_size, num_candidate_actions, num_prefix_steps, self.spec.hidden_dim))
      )
    elif clean_prefix is not None:
      raise ValueError(f"flow expert {self.spec.name!r} got a clean_prefix but has clean_prefix_steps=0")
    proprio_tokens = self._embed_proprio_prefix(
        proprio_prefix_current, proprio_prefix_lags, proprio_prefix_lags_is_pad, batch_size, dtype
    )
    if proprio_tokens is not None:
      assert proprio_tokens.shape[1] == num_proprio_tokens, (proprio_tokens.shape, num_proprio_tokens)
      leading_tokens.append(
          jnp.broadcast_to(
              proprio_tokens[:, None], (batch_size, num_candidate_actions, num_proprio_tokens, self.spec.hidden_dim)
          )
      )
    if leading_tokens:
      action_tokens = jnp.concatenate([*leading_tokens, action_tokens], axis=2)
    return action_tokens.reshape(batch_size, num_candidate_actions * offsets.total, self.spec.hidden_dim)

  def build_flow_context_and_timestep(
      self,
      raw_text_context: jax.Array,
      raw_text_mask: jax.Array | None,
      proprio: jax.Array | None,
      diffusion_timestep: jax.Array,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array]:
    """Build flow-expert cross-attention and timestep conditioning.

    Proprioception is appended to the raw text, and the expert's
    `condition_embedder` projects that sequence to the expert width and
    `diffusion_timestep` (one per batch item) to AdaLN modulation in one call.
    Returns `(projected_context, mask, timestep_projection)`, the last
    `[batch, 6, hidden_dim]`.
    """
    batch_size = raw_text_context.shape[0]
    if diffusion_timestep.ndim != 1 or diffusion_timestep.shape[0] != batch_size:
      raise ValueError(
          f"flow expert {self.spec.name!r} expected diffusion_timestep with shape ({batch_size},), "
          f"got {diffusion_timestep.shape}"
      )
    context, mask = self._append_private_proprio(raw_text_context, raw_text_mask, proprio)
    timestep_projection, projected_context = self.condition_embedder(diffusion_timestep, context)
    return projected_context.astype(self.compute_dtype), mask, timestep_projection

  def clean_prefix_timestep_projection(self) -> jax.Array:
    """`[1, 6, hidden_dim]` timestep projection of the clean diffusion timestep, for the leading clean tokens.

    The clean action prefix follows training-time real-time chunking, and the proprio-prefix tokens are as clean as
    it: they are told apart from the noised chunk only by their own (clean) diffusion timestep. The projection
    depends on the timestep alone, so one row serves every example.
    """
    return self.condition_embedder.project_timestep(jnp.zeros((1,), dtype=jnp.float32))

  def own_key_mask(
      self,
      clean_prefix_is_pad: jax.Array | None,
      num_candidate_actions: int,
      proprio_prefix_lags_is_pad: jax.Array | None = None,
  ) -> jax.Array:
    """`[batch, num_candidate_actions * tokens_per_candidate]` visibility of each expert key.

    Padded clean-prefix steps (`clean_prefix_is_pad`, `[batch, clean_prefix_steps]`) and padded proprio lags
    (`proprio_prefix_lags_is_pad`, `[batch, num_lags]`) are hidden. A pad array that is `None` leaves its segment
    visible, and every other token, the current-proprioception token included, is always visible.
    """
    pad_arrays = [pad for pad in (clean_prefix_is_pad, proprio_prefix_lags_is_pad) if pad is not None]
    if not pad_arrays:
      raise ValueError(f"flow expert {self.spec.name!r} needs a pad array to build an own-key mask")
    batch_size = pad_arrays[0].shape[0]
    offsets = self.spec.segment_offsets(self.action_horizon)
    visible = jnp.ones((batch_size, num_candidate_actions, offsets.total), dtype=bool)
    if clean_prefix_is_pad is not None:
      is_visible = ~clean_prefix_is_pad.astype(bool)[:, None, :]
      visible = visible.at[:, :, offsets.clean_prefix : offsets.proprio].set(is_visible)
    if proprio_prefix_lags_is_pad is not None:
      proprio_prefix = self.spec.proprio_prefix
      if proprio_prefix is None:
        raise ValueError(f"flow expert {self.spec.name!r} got proprio_prefix_lags_is_pad but has no proprio_prefix")
      is_visible = ~proprio_prefix_lags_is_pad.astype(bool)[:, None, :]
      visible = visible.at[:, :, offsets.proprio_lags : offsets.proprio_lags + proprio_prefix.num_lags].set(is_visible)
    return visible.reshape(batch_size, num_candidate_actions * offsets.total)

  def extract_velocity(self, tokens: jax.Array, num_candidate_actions: int) -> jax.Array:
    """Project noised-action tokens to `[batch, candidates, action_horizon, action_dim]` action velocity."""
    assert len(self.velocity_heads) == 1
    batch_size = tokens.shape[0]
    offsets = self.spec.segment_offsets(self.action_horizon)
    tokens_by_candidate_action = tokens.reshape(
        batch_size,
        num_candidate_actions,
        offsets.total,
        self.spec.hidden_dim,
    )
    noised_tokens = tokens_by_candidate_action[:, :, offsets.chunk : offsets.readouts, :]
    return self.velocity_heads[0](noised_tokens)
