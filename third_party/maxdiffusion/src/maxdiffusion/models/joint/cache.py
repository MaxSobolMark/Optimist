"""Layer-wise observation and video caches for the joint backbone.

The model owns all parameters. These functions only build or consume per-request K/V tuples.
Observation tokens never attend to video, so the same observation can serve several video candidates.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from flax import nnx
import jax
import jax.numpy as jnp

from .attention import AttentionKV, MainBackboneKV

if TYPE_CHECKING:
  from .engine import ActionValueOutputs, FlowExpertInputsByName, JointDiTBase, PreparedModelInputs, StreamBatch


def build(
    model: JointDiTBase,
    inputs: PreparedModelInputs,
    streams: StreamBatch,
    num_blocks_to_run: int,
    *,
    materialize_observation_cache: bool,
    deterministic: bool,
    rngs: nnx.Rngs | None,
) -> tuple[MainBackboneKV, ...]:
  """Collect per-layer attention sources, optionally forcing observation K/V to materialize at each layer."""
  cached_kv: list[MainBackboneKV] = []
  for layer_idx in range(num_blocks_to_run):
    streams, main_backbone_kv, _ = model._joint_block_forward(
        block=model.blocks[layer_idx],
        streams=streams,
        inputs=inputs,
        candidate_positions=None,
        num_candidate_actions=1,
        tokens_per_candidate_action=0,
        deterministic=deterministic,
        rngs=rngs,
        video_action_eligibility_mask=None,
        checkpoint_policy=model._block_checkpoint_policy(layer_idx, num_blocks_to_run),
    )
    if materialize_observation_cache:
      streams = streams._replace(obs=jax.lax.optimization_barrier(streams.obs))
      main_backbone_kv = main_backbone_kv._replace(
          k_obs=jax.lax.optimization_barrier(main_backbone_kv.k_obs),
          v_obs=jax.lax.optimization_barrier(main_backbone_kv.v_obs),
      )
    cached_kv.append(main_backbone_kv)
  return tuple(cached_kv)


def _run_video_stream(
    model: JointDiTBase,
    cached_inputs: PreparedModelInputs,
    cached_kv: tuple[MainBackboneKV, ...],
    inputs: PreparedModelInputs,
    group_size: int,
) -> tuple[jax.Array, list[AttentionKV], PreparedModelInputs]:
  """Run the video tokens of `inputs` through the leading `len(cached_kv)` blocks against cached observation K/V.

  Each cached row serves `group_size` consecutive rows of `inputs`, whose video tokens attend to that row's cached
  observation K/V and cross-attend to its cached text context, including per-latent prompts. Returns the final
  video tokens, each block's video K/V and the inputs with the cached prompts used by the experts.
  """
  if group_size < 1:
    raise ValueError(f"identical_observation_group_size must be positive, got {group_size}.")
  batch_size = inputs.video_tokens.shape[0]
  cached_batch_size = cached_inputs.observation_tokens.shape[0]
  if batch_size != cached_batch_size * group_size:
    raise ValueError(
        f"video batch {batch_size} must be the cached batch {cached_batch_size} times the group size {group_size}."
    )
  x_video = inputs.video_tokens
  video_positions = model._video_positions(inputs)
  video_conditioning = model._video_conditioning(inputs)

  def repeat(rows: jax.Array | None) -> jax.Array | None:
    return None if rows is None else jnp.repeat(rows, group_size, axis=0)

  context = repeat(cached_inputs.main_backbone_cross_attention_context)
  context_mask = repeat(cached_inputs.main_backbone_cross_attention_mask)
  if cached_inputs.main_backbone_latent_text is not None:
    # The video reads its own packed prompts, while experts read the cached current-frame prompt.
    inputs = inputs._replace(
        main_backbone_latent_text=model._cached_latent_text_for_video_step(cached_inputs, inputs, group_size),
        main_backbone_cross_attention_context=context,
        main_backbone_cross_attention_mask=context_mask,
        raw_text_context=repeat(cached_inputs.raw_text_context),
        raw_text_mask=repeat(cached_inputs.raw_text_mask),
    )
    context, context_mask = None, None

  def run_block(block: nnx.Module, kv: MainBackboneKV, tokens: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    return model.block_ops.video_stream_block(
        block,
        kv,
        tokens,
        video_positions,
        video_conditioning,
        context,
        context_mask,
        group_size,
        video_key_keep=inputs.video_key_keep,
        latent_text=inputs.main_backbone_latent_text,
    )

  video_kv_by_layer: list[AttentionKV] = []
  for layer_idx, kv in enumerate(cached_kv):
    step = functools.partial(run_block, model.blocks[layer_idx])
    policy = model._block_checkpoint_policy(layer_idx, len(cached_kv))
    if policy is not None:
      step = jax.checkpoint(step, policy=policy)
    x_video, k_video, v_video = step(kv, x_video)
    video_kv_by_layer.append(AttentionKV(k_video, v_video))
  return x_video, video_kv_by_layer, inputs


def video_stream(
    model: JointDiTBase,
    observation_latents: jax.Array,
    video_latents: jax.Array,
    timesteps: jax.Array,
    cross_attn_context: jax.Array,
    cross_attn_mask: jax.Array | None,
    cached_inputs: PreparedModelInputs,
    cached_kv: tuple[MainBackboneKV, ...],
    identical_observation_group_size: int,
    video_key_keep: jax.Array | None,
) -> tuple[jax.Array, PreparedModelInputs]:
  """The video tokens after every block, run against the cached observation K/V, and the inputs they were
  prepared from."""
  if model.patch_size[0] != 1 or len(cached_kv) != len(model.blocks):
    raise ValueError("Cached video generation requires temporal patch size one and every backbone layer.")
  # The cache already holds any proprio token. The video positions do not depend on it.
  inputs = model._prepare_inputs(
      observation_latents, video_latents, timesteps, cross_attn_context, cross_attn_mask, None
  )
  inputs = model.with_key_keep(inputs, None, video_key_keep)
  x_video, _, inputs = _run_video_stream(model, cached_inputs, cached_kv, inputs, identical_observation_group_size)
  return x_video, inputs


def extend_with_video(
    model: JointDiTBase,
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
  """Attach each candidate's video K/V to its repeated observation keys and masks."""
  num_blocks = model._resolve_main_backbone_depth(main_backbone_depth)
  if len(cached_kv) < num_blocks:
    raise ValueError(f"The observation cache holds {len(cached_kv)} layers, fewer than the {num_blocks} requested.")
  if model.patch_size[0] != 1:
    raise ValueError("Extending an observation cache requires temporal patch size one.")
  inputs = model._prepare_inputs(
      observation_latents, video_latents, timesteps, cross_attn_context, cross_attn_mask, proprio
  )
  inputs = model.with_key_keep(inputs, None, video_key_keep)
  group_size = identical_observation_group_size
  _, video_kv_by_layer, inputs = _run_video_stream(model, cached_inputs, cached_kv[:num_blocks], inputs, group_size)
  extended_kv = tuple(
      MainBackboneKV(
          k_obs=jnp.repeat(kv.k_obs, group_size, axis=0),
          v_obs=jnp.repeat(kv.v_obs, group_size, axis=0),
          k_video=video_kv.key,
          v_video=video_kv.value,
          obs_key_keep=None if kv.obs_key_keep is None else jnp.repeat(kv.obs_key_keep, group_size, axis=0),
          video_key_keep=inputs.video_key_keep,
      )
      for kv, video_kv in zip(cached_kv[:num_blocks], video_kv_by_layer, strict=True)
  )
  return inputs, extended_kv


def run_experts(
    model: JointDiTBase,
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
  """Run only expert layers, repeating rows for consecutive flow samples when requested."""
  if not 1 <= len(cached_main_backbone_kv) <= len(model.blocks):
    raise ValueError(
        f"cached_main_backbone_kv has {len(cached_main_backbone_kv)} layers; expected between 1 and "
        f"{len(model.blocks)} (the backbone depth)."
    )
  if samples_per_observation < 1:
    raise ValueError(f"samples_per_observation must be >= 1, got {samples_per_observation}.")
  if flow_expert_inputs is None and actions is None:
    raise ValueError("run_experts_from_cached_kv needs flow_expert_inputs, actions, or both.")
  if samples_per_observation > 1 and actions is not None:
    raise ValueError(
        "samples_per_observation > 1 supports flow-expert inputs only; " "pass actions with samples_per_observation=1."
    )
  if samples_per_observation > 1:

    def repeat(tensor: jax.Array | None) -> jax.Array | None:
      # `jnp.repeat`, not `jnp.tile`: each observation's samples must occupy consecutive rows.
      return None if tensor is None else jnp.repeat(tensor, samples_per_observation, axis=0)

    cached_main_backbone_kv = tuple(
        MainBackboneKV(*(repeat(field) for field in layer_kv)) for layer_kv in cached_main_backbone_kv
    )
    inputs = inputs._replace(
        observation_tokens=repeat(inputs.observation_tokens),
        raw_text_context=repeat(inputs.raw_text_context),
        raw_text_mask=repeat(inputs.raw_text_mask),
    )
    proprio = repeat(proprio)
  expert_states = model._init_expert_states(actions, inputs, proprio, flow_expert_inputs, value_expert_proprio)
  running_expert_depth = model._running_expert_depth(expert_states)
  if running_expert_depth == 0:
    raise ValueError("No expert runs: `flow_expert_inputs` and `actions` selected none of the backbone's experts.")
  if len(cached_main_backbone_kv) < running_expert_depth:
    raise ValueError(
        f"cached_main_backbone_kv has {len(cached_main_backbone_kv)} layers, but a running expert reads "
        f"{running_expert_depth}; rebuild the cache with main_backbone_depth >= {running_expert_depth} "
        "(or omit it to cache the full backbone)."
    )
  for layer_idx, main_backbone_kv in enumerate(cached_main_backbone_kv[:running_expert_depth]):
    expert_states, _ = model._run_expert_layers(layer_idx, expert_states, main_backbone_kv, deterministic, rngs)
  return model._extract_action_value_outputs(
      candidate_action_tokens=model._empty_value_stream(inputs.observation_tokens),
      num_candidate_actions=1,
      tokens_per_candidate_action=0,
      expert_states=expert_states,
  )
