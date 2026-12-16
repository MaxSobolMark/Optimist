"""Backbone-agnostic attention routing for joint video + action DiTs.

A joint backbone packs three token streams per sample: candidate actions (each with its action tokens and, for
the single-backbone value model, one readout token), observation latents, and the video latents being denoised.
Attention between them is block-wise, with no dense mask:

  obs                            -> obs
  video                          -> obs + video  (+ a gated residual video -> action-token attention)
  each candidate action/readout  -> obs + itself (block-diagonal over candidates)

`route_blockwise_attention` implements this routing on queries, keys and values that the backbone family has
already projected, normalized and rotated. Everything family-specific (projections, Q/K normalization, rotary
encodings, output projection, residuals) stays with the family's block operations. This module also holds stream
utilities that the families and experts share (head splitting, non-finite counting, the gated float32 residual);
expert projections and conditioning live in `blocks.py`.
"""

from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp


@runtime_checkable
class AttentionOp(Protocol):
  """The attention kernel the routing calls: `attention_flax.NNXAttentionOp` or a family's drop-in substitute.

  Queries, keys and values are `[batch, heads, tokens, head_dim]`; the result is `[batch, query tokens,
  heads * head_dim]`. `attention_mask` is an optional `[batch, key tokens]` keep mask, and `force_dense` selects
  the dense kernel regardless of the configured one.
  """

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
    ...


def count_nonfinite(x: jax.Array) -> jax.Array:
  return jnp.sum(~jnp.isfinite(x)).astype(jnp.int32)


def gated_fp32_residual(x: jax.Array, delta: jax.Array, gate: jax.Array | None = None) -> jax.Array:
  """fp32-accumulated residual with an optional per-sample gate.

  Shapes (`batch_size`, `seq_len` = number of tokens in the stream,
  `feature_dim` = inner_dim):
    - `x`, `delta`: `[batch_size, seq_len, feature_dim]`
    - `gate` (optional): per-example `[batch_size, feature_dim]`, broadcast across the
      sequence axis, or per-token `[batch_size, seq_len, feature_dim]`.

  fp32 accumulation keeps numerics stable across the deep block stack; the
  result is cast back to `x.dtype` for storage in the next residual stream.
  """
  assert x.ndim == 3
  assert delta.shape == x.shape
  delta_fp32 = delta.astype(jnp.float32)
  if gate is not None:
    if gate.ndim == 2:
      assert gate.shape == (x.shape[0], x.shape[2])
      gate = gate[:, None, :]
    else:
      assert gate.shape == x.shape
    delta_fp32 = delta_fp32 * gate
  return (x.astype(jnp.float32) + delta_fp32).astype(x.dtype)


def split_heads(x: jax.Array, num_heads: int, head_dim: int) -> jax.Array:
  """`[batch, seq_len, heads * head_dim]` -> `[batch, heads, seq_len, head_dim]`."""
  batch_size, seq_len, _ = x.shape
  return x.reshape(batch_size, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)


def split_streams(
    combined: jax.Array, num_value_tokens: int, num_obs_tokens: int, has_video: bool
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """Split a `[batch, value + obs (+ video) tokens, ...]` packed sequence into its value, obs and video streams."""
  obs_end = num_value_tokens + num_obs_tokens
  return (
      combined[:, :num_value_tokens],
      combined[:, num_value_tokens:obs_end],
      combined[:, obs_end:] if has_video else None,
  )


class AttentionKV(NamedTuple):
  """Keys and values of an attention source, each `[batch, heads, tokens, head_dim]`."""

  key: jax.Array
  value: jax.Array


class MainBackboneKV(NamedTuple):
  """Pre-self-attention K/V exposed to the corresponding expert layer.

  Q/K normalization and rotary positions have already been applied. Experts may run after the
  main-backbone block because these tensors were captured before its
  self-attention, and main-backbone blocks never attend to expert tokens.

  `k_obs`/`v_obs` are `[batch, heads, num_observation_tokens, head_dim]`.
  `k_video`/`v_video` are `[batch, heads, num_video_tokens, head_dim]`, or `None`
  in value-only mode. `k_action`/`v_action` are `[batch, heads,
  num_candidate_actions * action_horizon, head_dim]`, set only under the
  readout-free `"actions"` layout on a forward with candidate actions.
  `obs_key_keep`/`video_key_keep` are `[batch, num_observation_tokens]`/`[batch, num_video_tokens]` boolean key
  masks (e.g. hiding the tokens of a camera the sample does not have): False hides that key from every query of
  this layer and of the experts that read these K/V. None keeps every key.
  """

  k_obs: jax.Array
  v_obs: jax.Array
  k_video: jax.Array | None
  v_video: jax.Array | None
  k_action: jax.Array | None = None
  v_action: jax.Array | None = None
  obs_key_keep: jax.Array | None = None
  video_key_keep: jax.Array | None = None


class StreamQKV(NamedTuple):
  """Queries, keys and values of one stream, each `[batch, heads, tokens, head_dim]`, positions applied.

  `query` is `None` for an observation stream that only supplies keys and values.
  """

  query: jax.Array | None
  key: jax.Array
  value: jax.Array


class StreamAttentionOutputs(NamedTuple):
  """Per-stream attention outputs before the output projection, each `[batch, tokens, heads * head_dim]`.

  `value` is `None` without candidate-action tokens, `obs` is `None` when the observation stream has no queries,
  and `video` is `None` without a video stream.
  """

  value: jax.Array | None
  obs: jax.Array | None
  video: jax.Array | None


def _fold_candidate_actions_into_batch(tensor: jax.Array, num_candidate_actions: int) -> jax.Array:
  """`[batch, heads, num_candidate_actions * tokens_per_candidate_action, head_dim]`
  -> `[batch * num_candidate_actions, heads, tokens_per_candidate_action, head_dim]`,
  so each candidate action gets an independent softmax.
  """
  batch_size, num_heads, total_tokens, head_dim = tensor.shape
  tokens_per_candidate_action, remainder = divmod(total_tokens, num_candidate_actions)
  if remainder:
    raise ValueError(f"token count {total_tokens} must be divisible by {num_candidate_actions} candidate actions")
  return (
      tensor.reshape(batch_size, num_heads, num_candidate_actions, tokens_per_candidate_action, head_dim)
      .transpose(0, 2, 1, 3, 4)
      .reshape(batch_size * num_candidate_actions, num_heads, tokens_per_candidate_action, head_dim)
  )


def _broadcast_source_across_candidate_actions(tensor: jax.Array, num_candidate_actions: int) -> jax.Array:
  """`[batch, heads, num_source_tokens, head_dim]`
  -> `[batch * num_candidate_actions, heads, num_source_tokens, head_dim]`,
  laid out to match `_fold_candidate_actions_into_batch` so every candidate
  action sees the same source K/V.
  """
  batch_size, num_heads, num_source_tokens, head_dim = tensor.shape
  return jnp.broadcast_to(
      tensor[:, None, :, :, :],
      (batch_size, num_candidate_actions, num_heads, num_source_tokens, head_dim),
  ).reshape(batch_size * num_candidate_actions, num_heads, num_source_tokens, head_dim)


def apply_candidate_action_attention(
    attention_op: AttentionOp,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    num_candidate_actions: int,
    shared_source_kv: AttentionKV | None = None,
    candidate_source_kv: AttentionKV | None = None,
    shared_key_mask: jax.Array | None = None,
    own_key_mask: jax.Array | None = None,
    deterministic: bool = True,
) -> jax.Array:
  """Apply attention independently for each packed candidate action.

  `query`, `key`, and `value` are
  `[batch, heads, num_candidate_actions * tokens_per_candidate_action, head_dim]`.
  Each query attends to `shared_source_kv`, then its matching group of
  `candidate_source_kv`, then its own K/V, in that concatenation order.

  `shared_source_kv` is `[batch, heads, num_shared_source_tokens, head_dim]` and
  is seen by every candidate action — typically the main backbone's observation
  K/V. `candidate_source_kv` is
  `[batch, heads, num_candidate_actions * tokens_per_source_group, head_dim]`
  packed in candidate-action order, and each candidate sees only its own group —
  typically the main backbone's candidate-action K/V consumed by a value expert.

  `shared_key_mask` is an optional `[batch, num_shared_source_tokens]` boolean mask over
  `shared_source_kv`, applied alike to every candidate action. `own_key_mask` is an optional
  `[batch, num_candidate_actions * tokens_per_candidate_action]` boolean mask over the candidates'
  own keys. `candidate_source_kv` always stays fully visible. Pass `deterministic=False` in
  training so operators that opt into float32 masked attention use it for stable gradients.

  Returns `[batch, num_candidate_actions * tokens_per_candidate_action,
  heads * head_dim]`, ready for the output projection.
  """
  if num_candidate_actions < 1:
    raise ValueError(f"num_candidate_actions must be positive, got {num_candidate_actions}")
  if query.ndim != 4:
    raise ValueError(f"query must be rank-4 [batch, heads, candidate_actions * tokens, head_dim], got {query.shape}")
  if key.shape != query.shape or value.shape != query.shape:
    raise ValueError(f"query, key, and value shapes must match, got {query.shape}, {key.shape}, {value.shape}")
  if shared_key_mask is not None and shared_source_kv is None:
    raise ValueError("shared_key_mask requires shared_source_kv")

  batch_size, num_heads, total_tokens, head_dim = query.shape
  query_by_candidate_action = _fold_candidate_actions_into_batch(query, num_candidate_actions)
  tokens_per_candidate_action = query_by_candidate_action.shape[2]
  key_parts = []
  value_parts = []
  if shared_source_kv is not None:
    key_parts.append(_broadcast_source_across_candidate_actions(shared_source_kv.key, num_candidate_actions))
    value_parts.append(_broadcast_source_across_candidate_actions(shared_source_kv.value, num_candidate_actions))
  if candidate_source_kv is not None:
    key_parts.append(_fold_candidate_actions_into_batch(candidate_source_kv.key, num_candidate_actions))
    value_parts.append(_fold_candidate_actions_into_batch(candidate_source_kv.value, num_candidate_actions))
  key_parts.append(_fold_candidate_actions_into_batch(key, num_candidate_actions))
  value_parts.append(_fold_candidate_actions_into_batch(value, num_candidate_actions))
  attention_key = jnp.concatenate(key_parts, axis=2)
  attention_value = jnp.concatenate(value_parts, axis=2)
  attention_mask = None
  if shared_key_mask is not None or own_key_mask is not None:
    folded_batch_size = batch_size * num_candidate_actions
    mask_parts = []
    if shared_source_kv is not None:
      num_shared_keys = shared_source_kv.key.shape[2]
      if shared_key_mask is None:
        mask_parts.append(jnp.ones((folded_batch_size, num_shared_keys), dtype=bool))
      else:
        if shared_key_mask.shape != (batch_size, num_shared_keys):
          raise ValueError(
              f"shared_key_mask must have shape {(batch_size, num_shared_keys)}, got {shared_key_mask.shape}"
          )
        mask_parts.append(
            jnp.broadcast_to(
                shared_key_mask.astype(bool)[:, None, :], (batch_size, num_candidate_actions, num_shared_keys)
            ).reshape(folded_batch_size, num_shared_keys)
        )
    if candidate_source_kv is not None:
      num_candidate_source_keys = candidate_source_kv.key.shape[2] // num_candidate_actions
      mask_parts.append(jnp.ones((folded_batch_size, num_candidate_source_keys), dtype=bool))
    if own_key_mask is None:
      mask_parts.append(jnp.ones((folded_batch_size, tokens_per_candidate_action), dtype=bool))
    else:
      if own_key_mask.shape != (batch_size, total_tokens):
        raise ValueError(f"own_key_mask must have shape {(batch_size, total_tokens)}, got {own_key_mask.shape}")
      mask_parts.append(own_key_mask.astype(bool).reshape(folded_batch_size, tokens_per_candidate_action))
    attention_mask = jnp.concatenate(mask_parts, axis=1)
  # Dense on purpose: with memory-efficient attention the backward produced non-finite
  # gradients once the shared source K/V (the observation history) reached about 1200
  # keys, four or more history latents; about 750 keys was stable. Each query group is
  # one candidate action's few tokens, so the dense scores matrix is small.
  output = attention_op.apply_attention(
      query_by_candidate_action,
      attention_key,
      attention_value,
      attention_mask=attention_mask,
      force_dense=True,
      deterministic=deterministic,
  )
  return output.reshape(
      batch_size,
      num_candidate_actions * tokens_per_candidate_action,
      num_heads * head_dim,
  )


def concatenated_key_keep(*parts: tuple[jax.Array | None, int]) -> jax.Array | None:
  """One `[batch, total_tokens]` key mask over concatenated key sequences, or None when every part keeps all keys.

  Each part is `(keep, num_tokens)`, with `keep` a `[batch, num_tokens]` boolean mask or None for all kept.
  """
  if all(keep is None for keep, _ in parts):
    return None
  batch_size = next(keep for keep, _ in parts if keep is not None).shape[0]
  masks = []
  for keep, num_tokens in parts:
    if keep is None:
      masks.append(jnp.ones((batch_size, num_tokens), dtype=bool))
    else:
      if keep.shape != (batch_size, num_tokens):
        raise ValueError(f"key mask must have shape {(batch_size, num_tokens)}, got {keep.shape}")
      masks.append(keep.astype(bool))
  return jnp.concatenate(masks, axis=1)


def route_blockwise_attention(
    attention_op: AttentionOp,
    value_stream: StreamQKV,
    obs_stream: StreamQKV,
    video_stream: StreamQKV | None,
    *,
    num_candidate_actions: int,
    tokens_per_candidate_action: int,
    action_horizon: int,
    expose_action_kv: bool,
    video_action_eligibility_mask: jax.Array | None = None,
    video_action_token_mask: jax.Array | None = None,
    obs_key_keep: jax.Array | None = None,
    video_key_keep: jax.Array | None = None,
    deterministic: bool = True,
) -> tuple[StreamAttentionOutputs, MainBackboneKV]:
  """Block-wise attention over already projected, normalized and rotated streams.

  - obs   -> obs
  - video -> obs + video  (+ video -> action tokens when `video_action_eligibility_mask` is set; the readout is
    never in that K/V)
  - each candidate action's tokens -> obs + that candidate's own tokens (block-diagonal over candidates)

  `video_action_eligibility_mask` (`[batch, num_video_tokens]` in {0, 1}) gates a residual video -> action-token
  softmax (separate from video -> obs+video, summed before the output projection). The action K/V excludes the readout
  at index `action_horizon`; multiple candidates are flattened in candidate order. `video_action_token_mask`
  (`[batch, num_candidate_actions * action_horizon]`) hides action tokens from both that residual and the candidates'
  own attention.

  Returns the per-stream attention outputs and the layer's `MainBackboneKV`; `expose_action_kv` adds the
  candidate-action K/V to it (the readout-free `"actions"` layout). An `obs_stream` without queries only supplies
  keys and values, and its output is `None`. `obs_key_keep` (`[batch, num_obs_tokens]`) and `video_key_keep`
  (`[batch, num_video_tokens]`) hide observation and video keys from every query, and travel on in the returned
  `MainBackboneKV` to the experts.
  """
  batch_size, num_heads, num_obs_tokens, head_dim = obs_stream.key.shape
  out_obs = (
      None
      if obs_stream.query is None
      else attention_op.apply_attention(
          obs_stream.query,
          obs_stream.key,
          obs_stream.value,
          attention_mask=obs_key_keep,
      )
  )

  out_video: jax.Array | None = None
  if video_stream is not None:
    key_obs_video = jnp.concatenate([obs_stream.key, video_stream.key], axis=2)
    value_obs_video = jnp.concatenate([obs_stream.value, video_stream.value], axis=2)
    out_video = attention_op.apply_attention(
        video_stream.query,
        key_obs_video,
        value_obs_video,
        attention_mask=concatenated_key_keep(
            (obs_key_keep, num_obs_tokens), (video_key_keep, video_stream.key.shape[2])
        ),
    )

    if video_action_eligibility_mask is not None:
      if not tokens_per_candidate_action:
        raise ValueError("video_action_eligibility_mask requires main-backbone action tokens")
      # Drop each candidate's readout token, then flatten the candidate chunks.
      by_candidate = (batch_size, num_heads, num_candidate_actions, tokens_per_candidate_action, head_dim)
      flat_actions = (batch_size, num_heads, num_candidate_actions * action_horizon, head_dim)
      key_action = value_stream.key.reshape(by_candidate)[:, :, :, :action_horizon, :].reshape(flat_actions)
      value_action = value_stream.value.reshape(by_candidate)[:, :, :, :action_horizon, :].reshape(flat_actions)
      if video_action_token_mask is not None and video_action_token_mask.shape != (
          batch_size,
          num_candidate_actions * action_horizon,
      ):
        raise ValueError(
            "video_action_token_mask must have shape "
            f"{(batch_size, num_candidate_actions * action_horizon)}, got "
            f"{video_action_token_mask.shape}."
        )
      # Dense on purpose: the action K/V is only num_candidate_actions * action_horizon keys,
      # and the memory-efficient backward produced non-finite gradients at this length.
      out_video_action = attention_op.apply_attention(
          video_stream.query,
          key_action,
          value_action,
          attention_mask=video_action_token_mask,
          force_dense=True,
          deterministic=deterministic,
      )
      eligibility = video_action_eligibility_mask[..., None].astype(out_video_action.dtype)
      out_video = out_video + out_video_action * eligibility

  # Each candidate action attends to obs plus itself. Action tokens hidden from the video are hidden here too,
  # so the visible actions the video reads carry nothing from them.
  out_value: jax.Array | None = None
  if tokens_per_candidate_action:
    out_value = apply_candidate_action_attention(
        attention_op,
        value_stream.query,
        value_stream.key,
        value_stream.value,
        num_candidate_actions=num_candidate_actions,
        shared_source_kv=AttentionKV(obs_stream.key, obs_stream.value),
        shared_key_mask=obs_key_keep,
        own_key_mask=video_action_token_mask,
        deterministic=deterministic,
    )
  main_backbone_kv = MainBackboneKV(
      k_obs=obs_stream.key,
      v_obs=obs_stream.value,
      k_video=None if video_stream is None else video_stream.key,
      v_video=None if video_stream is None else video_stream.value,
      k_action=value_stream.key if expose_action_kv else None,
      v_action=value_stream.value if expose_action_kv else None,
      obs_key_keep=obs_key_keep,
      video_key_keep=None if video_stream is None else video_key_keep,
  )
  return StreamAttentionOutputs(out_value, out_obs, out_video), main_backbone_kv
