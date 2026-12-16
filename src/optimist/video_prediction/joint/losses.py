"""Training objectives and the shared video, action and value forward passes."""

from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp

from optimist.training import sharding as _sharding
from optimist.value_functions import base_value_functions as _value_fn
from optimist.value_functions.value_function import IQLReadoutValueFunction
from optimist.value_functions.value_function import MCValueFunction
from optimist.video_prediction import dreamzero_augmentation as _dreamzero_augmentation
from optimist.video_prediction.joint import config as _config
from optimist.video_prediction.joint import latents as _latents
from optimist.video_prediction.joint import pdd as _pdd
from optimist_core import array_typing as at

if TYPE_CHECKING:
    from maxdiffusion.models.joint.engine import ActionFlowSubset

    from optimist.video_prediction.joint.model import JointVideoModel
    from optimist.video_prediction.joint.model import ObservationConditioning


def float32_squared_error(
    prediction: at.Float[at.Array, "*dims"], target: at.Float[at.Array, "*dims"]
) -> at.Float[at.Array, "*dims"]:
    """Elementwise squared error computed in float32.

    Predictions and targets are bfloat16 under mixed precision; subtracting and squaring them
    in that dtype would leave the loss with 8 significant bits.
    """
    return (prediction.astype(jnp.float32) - target.astype(jnp.float32)) ** 2


class _ActionLossMasks(NamedTuple):
    """Which parts of an action chunk the BC loss scores.

    `step_is_pad` is True for chunk steps that repeat the final in-episode action (None scores every step).
    `dim_is_scored` is False for action dimensions a sample's dataset gives no usable target for, e.g. the gripper
    "commands" of a dataset that recorded none (None scores every dimension).
    """

    step_is_pad: at.Bool[at.Array, "*b action_horizon"] | None
    dim_is_scored: at.Bool[at.Array, "*b action_dim"] | None


def _reduce_action_loss(
    elementwise_loss: at.Float[at.Array, "*b action_horizon action_dim"], masks: _ActionLossMasks
) -> at.Float[at.Array, "*b"]:
    """Per-sample action loss: each step's mean over its scored dimensions, then the mean over unpadded steps.

    A partially padded final chunk remains supervised on its non-padded steps.
    """
    if masks.dim_is_scored is None:
        loss_per_step = jnp.mean(elementwise_loss, axis=2)
    else:
        assert masks.dim_is_scored.shape == (elementwise_loss.shape[0], elementwise_loss.shape[2])
        dim_weight = masks.dim_is_scored.astype(elementwise_loss.dtype)[:, None, :]
        loss_per_step = jnp.sum(elementwise_loss * dim_weight, axis=2) / jnp.maximum(jnp.sum(dim_weight, axis=2), 1.0)
    if masks.step_is_pad is None:
        return jnp.mean(loss_per_step, axis=1)
    valid = (~masks.step_is_pad).astype(loss_per_step.dtype)
    valid_sum = jnp.maximum(jnp.sum(valid, axis=1), 1.0)
    return jnp.sum(loss_per_step * valid, axis=1) / valid_sum


def _reduce_action_flow_mse(
    velocity_pred: at.Float[at.Array, "*b action_horizon action_dim"],
    target: at.Float[at.Array, "*b action_horizon action_dim"],
    masks: _ActionLossMasks,
) -> at.Float[at.Array, "*b"]:
    """Per-sample flow-matching BC loss over an action chunk, reduced by `_reduce_action_loss`."""
    return _reduce_action_loss(float32_squared_error(velocity_pred, target), masks)


def _reduce_action_l1(
    predicted_actions: at.Float[at.Array, "*b action_horizon action_dim"],
    target: at.Float[at.Array, "*b action_horizon action_dim"],
    masks: _ActionLossMasks,
) -> at.Float[at.Array, "*b"]:
    """Per-sample L1 regression loss over an action chunk, in float32, reduced by `_reduce_action_loss`."""
    return _reduce_action_loss(jnp.abs(predicted_actions.astype(jnp.float32) - target.astype(jnp.float32)), masks)


def _gripper_event_mask(
    actions: at.Float[at.Array, "*b action_horizon action_dim"],
    state: at.Float[at.Array, "*b state_dim"],
    action_is_pad: at.Bool[at.Array, "*b action_horizon"] | None,
    window_steps: int,
) -> at.Bool[at.Array, "*b"]:
    """Whether each sample's chunk commands a gripper side change within its first `window_steps` steps.

    A sample is an event if, for either arm, any non-padded step among the first `window_steps` commands
    a gripper on the other side of `_config.GRIPPER_SIDE_THRESHOLD` from that arm's current achieved gripper.
    `actions` is the raw unified 20D chunk and `state` the unified 16D state; `action_is_pad` is the mask
    the flow loss uses, `None` meaning every step counts.
    """
    if actions.shape[-1] != _config.UNIFIED_ACTION_DIM:
        raise ValueError(f"Gripper events need the unified {_config.UNIFIED_ACTION_DIM}D actions, got {actions.shape}.")
    if state.ndim != 2 or state.shape[-1] != _config.UNIFIED_STATE_DIM:
        raise ValueError(
            f"Gripper events need a batched unified {_config.UNIFIED_STATE_DIM}D state, got {state.shape}."
        )
    if not 1 <= window_steps <= actions.shape[1]:
        raise ValueError(f"window_steps must be in [1, {actions.shape[1]}], got {window_steps}.")
    commanded_above = actions[:, :window_steps, _config.UNIFIED_ACTION_GRIPPER_SLICE] > _config.GRIPPER_SIDE_THRESHOLD
    achieved_above = state[:, None, _config.UNIFIED_STATE_GRIPPER_SLICE] > _config.GRIPPER_SIDE_THRESHOLD
    side_differs = commanded_above != achieved_above
    if action_is_pad is not None:
        side_differs = side_differs & ~action_is_pad[:, :window_steps, None]
    return jnp.any(side_differs, axis=(1, 2))


class _VideoBranchOutput(NamedTuple):
    rng: at.KeyArrayLike
    per_sample_video_loss: at.Float[at.Array, "*b"]
    video_loss: at.Float[at.Array, ""]
    conditioning_durations_seconds: at.Float[at.Array, "*b"] | None
    backbone_output: Any


class _ActionFlowLossTerms(NamedTuple):
    # Timestep-weighted base loss plus `gripper_flow_loss_weight` times the weighted gripper loss.
    per_sample_flow_loss: at.Float[at.Array, "*b"]
    # Timestep-weighted base loss alone, the quantity logged as `flow/loss`.
    per_sample_base_loss: at.Float[at.Array, "*b"]
    # Batch mean of `per_sample_base_loss`.
    flow_loss: at.Float[at.Array, ""]
    # Batch mean of the timestep-weighted gripper-only loss; None when `gripper_flow_loss_weight == 0`.
    gripper_loss: at.Float[at.Array, ""] | None


class _ActionFlowBranchOutput(NamedTuple):
    loss_terms: _ActionFlowLossTerms
    action_is_pad: at.Bool[at.Array, "*b action_horizon"] | None
    fusion_canary: at.Float[at.Array, ""]
    # Video-token timesteps the flow expert conditioned on (zeros in mode "none").
    expert_conditioning_timesteps: at.Float[at.Array, "*b"]


def mean_over_present_cells(
    squared_error: at.Float[at.Array, "b latent_channels latent_frames latent_height latent_width"],
    present_cells: at.Bool[at.Array, "b latent_height latent_width"] | None,
) -> at.Float[at.Array, "b latent_frames"]:
    """Each latent frame's mean squared error over channels and the cells of present cameras (all cells for None)."""
    if present_cells is None:
        return jnp.mean(squared_error, axis=(1, 3, 4))
    weight = present_cells.astype(squared_error.dtype)[:, None, None]
    num_present = squared_error.shape[1] * jnp.maximum(jnp.sum(weight, axis=(1, 3, 4)), 1.0)
    return jnp.sum(squared_error * weight, axis=(1, 3, 4)) / num_present


def _reduce_with_pad_mask(
    loss_per_frame: jnp.ndarray,
    latent_is_pad: jnp.ndarray | None,
) -> jnp.ndarray:
    """Average each sample over valid latent targets; all-masked samples return zero."""
    if latent_is_pad is None:
        return jnp.mean(loss_per_frame, axis=1)
    valid = (~latent_is_pad).astype(loss_per_frame.dtype)
    valid_sum = jnp.maximum(jnp.sum(valid, axis=1), 1.0)
    return jnp.sum(loss_per_frame * valid, axis=1) / valid_sum


def _validate_transition_for_loss(model: JointVideoModel, transition: _value_fn.Transition) -> None:
    if transition.observation_video is None and transition.observation_latents is None:
        raise ValueError("Transition must have observation_video or observation_latents for JointVideoModel.")
    if model.config.external_video_latents:
        if transition.observation_latents is None or transition.video_latents is None:
            raise ValueError(
                "external_video_latents=True requires observation_latents and video_latents in every training batch."
            )
        if transition.observation_latents.shape[-2:] != model.config.latent_grid:
            raise ValueError(
                f"External latents have a {transition.observation_latents.shape[-2:]} grid, but "
                f"vae_spatial_downsample_factor={model.config.vae_spatial_downsample_factor} implies "
                f"{model.config.latent_grid} for {model.config.pixel_height}x{model.config.pixel_width} pixels."
            )
    # The video target may arrive as raw pixels (prediction_video) or as precomputed
    # latents (video_latents); either satisfies the video loss.
    if transition.prediction_video is None and transition.video_latents is None and model.config.video_loss_weight > 0:
        raise ValueError("Transition must have prediction_video or video_latents when video_loss_weight > 0.")
    if transition.observation.text_embeddings is None:
        raise ValueError("Transition must have text_embeddings for JointVideoModel.")
    if transition.observation.text_embeddings_mask is None:
        raise ValueError("Transition must have text_embeddings_mask for JointVideoModel.")
    if model.config.mask_padded_frames and model.config.video_loss_weight > 0:
        if transition.video_latents is not None and transition.video_latents_is_pad is None:
            raise ValueError(
                "mask_padded_frames=True but Transition.video_latents_is_pad is None on the "
                "latent queue path. Supply one padding flag per prediction latent frame."
            )
        if transition.video_latents is None and transition.image_is_pad is None:
            raise ValueError(
                "mask_padded_frames=True but Transition.image_is_pad is None on the raw-video path. "
                "The loader emits the prediction pad mask as `prediction_video_is_pad`; the repack "
                "must remap it to `image_is_pad` (see image_view_repack_entries)."
            )
    value_objective_uses_next_state = model.value_function is not None and not isinstance(
        model.value_function, MCValueFunction
    )
    if model.config.value_loss_weight > 0 and value_objective_uses_next_state and transition.termination is None:
        raise ValueError("Transition.termination is required by value objectives that read the next state.")
    if (model.config.num_latent_text_slots is None) != (transition.observation.latent_text_masks is None):
        raise ValueError(
            "Per-latent prompts (latent_text_masks) must be in the batch exactly when num_latent_text_slots is "
            "set; JointLeRobotDataConfig is the data config that produces them."
        )
    if model.config.num_latent_text_slots is not None:
        _check_latent_text_groups_stay_on_device(model, transition.observation.latent_text_masks.shape[0], "batch")


def _check_latent_text_groups_stay_on_device(model: JointVideoModel, batch_size: int, batch_name: str) -> None:
    """Fail unless each device's share of a `batch_size` batch holds whole prompt-packing groups.

    A group that spans two devices makes every block reshard the packed prompts between them, which can take
    most of the step's time. Passes without an active mesh or without prompt packing (`latent_text_group_size`
    1).
    """
    num_data_shards = _sharding.num_active_data_shards()
    group_size = model.config.latent_text_group_size
    if num_data_shards is None or group_size == 1:
        return
    if batch_size % num_data_shards or (batch_size // num_data_shards) % group_size:
        raise ValueError(
            f"latent_text_group_size={group_size} must divide each device's share of the {batch_name} "
            f"({batch_size} samples over {num_data_shards} devices), so each prompt-packing group stays on one "
            "device."
        )


def _action_flow_subset(
    model: JointVideoModel, transition: _value_fn.Transition, inputs: ObservationConditioning
) -> tuple[_value_fn.Transition, ObservationConditioning, int]:
    """The `action_flow_batch_size` evenly spaced samples the action flow trains on, and their row stride.

    Each subset array is constrained back onto every device's share of the batch: a strided slice otherwise
    keeps only the data axis of the batch sharding and replicates the subset over the FSDP axis, which runs the
    action forward on every FSDP device's copy of the whole data shard.
    """
    subset_size = model.config.action_flow_batch_size
    assert subset_size is not None
    if inputs.batch_size % subset_size != 0:
        raise ValueError(f"action_flow_batch_size={subset_size} must divide the batch size {inputs.batch_size}.")
    stride = inputs.batch_size // subset_size
    _check_latent_text_groups_stay_on_device(model, subset_size, "action flow subset")

    def take_subset_rows(array: jnp.ndarray) -> jnp.ndarray:
        assert array.shape[0] == inputs.batch_size
        return _sharding.activation_sharding_constraint(array[::stride])

    subset_inputs = jax.tree.map(take_subset_rows, inputs._replace(batch_size=None))
    subset_inputs = subset_inputs._replace(batch_size=subset_size)
    return jax.tree.map(take_subset_rows, transition), subset_inputs, stride


def _run_video_branch(
    model: JointVideoModel,
    rng: at.KeyArrayLike,
    transition: _value_fn.Transition,
    inputs: ObservationConditioning,
    *,
    train: bool,
    flow_expert_inputs: dict[str, dict[str, jnp.ndarray]] | None = None,
    return_block_diagnostics: bool = False,
    action_flow_subset: ActionFlowSubset | None = None,
    timestep: at.Float[at.Array, "*b"] | None = None,
) -> _VideoBranchOutput:
    """Diffuse `prediction_video` latents and compute their flow-matching loss.

    When `flow_expert_inputs` is given (the fused video+flow path), the flow
    expert rides this same forward; `return_block_diagnostics` keeps the fusion
    canary alive there. Under `joint_expert_pass="separate"` no expert rides it at all. `action_flow_subset` runs
    the flow expert on a subset of the batch, block by block inside this forward. `timestep` replaces the
    sampled video timestep, for a caller that ties other noise levels to it.
    """
    obs_latents = inputs.obs_latents
    video_latents = model.dataset_prediction_latents(transition, inputs)

    rng, noise_rng, time_rng = jax.random.split(rng, 3)
    if timestep is None:
        # Timesteps stay float32: bfloat16 rounds them to multiples of 4 above 512, a grid that
        # the exact timesteps fed at inference do not follow.
        timestep = model.train_scheduler.sample_training_t(time_rng, inputs.batch_size)
    noise = jax.random.normal(noise_rng, video_latents.shape, dtype=jnp.float32).astype(model.dtype)
    xt = model.train_scheduler.add_noise(video_latents, noise, timestep)
    target = model.train_scheduler.training_target(video_latents, noise, timestep)

    video_action_mask: jnp.ndarray | None = None
    video_action_token_mask: jnp.ndarray | None = None
    conditioning_durations_seconds: jnp.ndarray | None = None
    if model.config.video_conditions_on_actions:
        if transition.fps is None:
            raise ValueError(
                "video_conditions_on_actions=True requires Transition.fps; "
                "make sure the data loader emits 'fps' in each frame."
            )
        if model.config.video_action_conditioning_durations_seconds:
            durations = jnp.asarray(model.config.video_action_conditioning_durations_seconds, dtype=jnp.float32)
            if train:
                rng, conditioning_rng = jax.random.split(rng)
                duration_indices = jax.random.categorical(
                    conditioning_rng,
                    jnp.log(jnp.asarray(model.config.video_action_conditioning_probabilities)),
                    shape=(inputs.batch_size,),
                )
                conditioning_durations_seconds = durations[duration_indices]
            else:
                conditioning_durations_seconds = jnp.full((inputs.batch_size,), jnp.max(durations), dtype=jnp.float32)
            video_action_mask, video_action_token_mask = model.build_video_action_conditioning_masks(
                jnp.asarray(transition.fps, dtype=jnp.float32),
                video_latents.shape,
                conditioning_durations_seconds,
            )
        else:
            video_action_mask = model.build_video_action_eligibility_mask(
                jnp.asarray(transition.fps, dtype=jnp.float32), video_latents.shape
            )

    if model.config.joint_expert_pass == "separate":
        # A clean value expert starts whenever the forward carries actions, so withholding them (with no
        # flow inputs) is what leaves every expert idle in the video forward.
        actions_for_backbone = None
    elif model.config.video_conditioning_action_horizon is None:
        actions_for_backbone = jnp.asarray(transition.action, dtype=model.dtype)[:, None, :, :]
    else:
        if transition.video_conditioning_actions is None:
            raise ValueError("video_conditioning_action_horizon requires Transition.video_conditioning_actions.")
        actions_for_backbone = jnp.asarray(transition.video_conditioning_actions, dtype=model.dtype)[:, None]
    backbone_output = model.backbone(
        observation_latents=obs_latents,
        actions=actions_for_backbone,
        video_latents=xt,
        timesteps=timestep,
        cross_attn_context=inputs.text_emb,
        cross_attn_mask=inputs.text_mask,
        proprio=inputs.proprio,
        deterministic=not train,
        video_action_eligibility_mask=video_action_mask,
        video_action_token_mask=video_action_token_mask,
        return_block_diagnostics=return_block_diagnostics,
        flow_expert_inputs=flow_expert_inputs,
        value_expert_proprio=inputs.expert_proprio,
        latent_text=inputs.latent_text(),
        action_flow_subset=action_flow_subset,
        observation_key_keep=model.camera_key_keep(transition.camera_present, obs_latents),
        video_key_keep=model.camera_key_keep(transition.camera_present, xt),
    )
    velocity_pred = backbone_output.video_velocity

    # Per-latent-frame MSE (matching FastWAM's per-sample video loss) over the present cameras' cells, then a
    # pad-aware reduction over frames.
    present_cells = model.present_camera_cells(transition.camera_present, velocity_pred)
    loss_per_frame = mean_over_present_cells(float32_squared_error(velocity_pred, target), present_cells)
    latent_is_pad = _latents.resolve_video_latent_pad_mask(
        image_is_pad=transition.image_is_pad if model.config.mask_padded_frames else None,
        video_latents_is_pad=transition.video_latents_is_pad if model.config.mask_padded_frames else None,
        covered_positions_per_latent=model.config.video_latent_covered_positions,
        expected_shape=loss_per_frame.shape,
    )
    unweighted_per_sample_video_loss = _reduce_with_pad_mask(loss_per_frame, latent_is_pad)
    per_sample_weight = model.train_scheduler.training_weight(timestep).astype(unweighted_per_sample_video_loss.dtype)
    per_sample_video_loss = per_sample_weight * unweighted_per_sample_video_loss
    video_loss = jnp.mean(per_sample_video_loss)
    return _VideoBranchOutput(
        rng=rng,
        per_sample_video_loss=per_sample_video_loss,
        video_loss=video_loss,
        conditioning_durations_seconds=conditioning_durations_seconds,
        backbone_output=backbone_output,
    )


def _run_expert_only_branch(
    model: JointVideoModel,
    transition: _value_fn.Transition,
    inputs: ObservationConditioning,
    *,
    train: bool,
    video_latents: jnp.ndarray | None = None,
    timesteps: jnp.ndarray | None = None,
    flow_expert_inputs: dict[str, dict[str, jnp.ndarray]] | None = None,
    return_block_diagnostics: bool = False,
) -> Any:
    """Expert-only forward pass: the MoT experts (the value expert, and/or the flow expert when
    `flow_expert_inputs` rides this forward) run over the observation. Returns the backbone output, from which
    `compute_loss` extracts the value readout (and flow velocity / canary); the pass has no video loss.

    The video-token slot is mode-parameterized (the conditioning-mode ladder): `video_latents=None`
    at `timesteps=0` in mode "none" — the fused-NaN regime for which the caller keeps
    `return_block_diagnostics=True` to hold the canary alive — or future/noise latents at their mode
    timestep otherwise. `timesteps` defaults to zeros so the "none" mode and other callers are
    untouched. With an IQL readout value function its three value experts run instead of the one,
    without actions, and `compute_loss` reads each one's readout from `expert_readouts`."""
    if isinstance(model.value_function, IQLReadoutValueFunction):
        # The IQL value experts read no actions (see `JointVideoModelConfig._validate_iql_value_experts`).
        actions_for_backbone = None
        value_expert_names = _config.IQL_VALUE_EXPERT_NAMES
    else:
        actions_for_backbone = jnp.asarray(transition.action, dtype=model.dtype)[:, None, :, :]
        value_expert_names = None
    return model.backbone(
        observation_latents=inputs.obs_latents,
        actions=actions_for_backbone,
        video_latents=video_latents,
        timesteps=timesteps if timesteps is not None else jnp.zeros((inputs.batch_size,), dtype=model.dtype),
        cross_attn_context=inputs.text_emb,
        cross_attn_mask=inputs.text_mask,
        proprio=inputs.proprio,
        deterministic=not train,
        return_block_diagnostics=return_block_diagnostics,
        flow_expert_inputs=flow_expert_inputs,
        **model.expert_depth_truncation_kwargs(),
        value_expert_proprio=inputs.expert_proprio,
        observation_key_keep=model.camera_key_keep(transition.camera_present, inputs.obs_latents),
        video_key_keep=model.camera_key_keep(transition.camera_present, video_latents),
        value_expert_names=value_expert_names,
    )


def _run_successor_state_value_branch(
    model: JointVideoModel, transition: _value_fn.Transition, inputs: ObservationConditioning
) -> tuple[at.Float[at.Array, "*b feature_dim"], at.Float[at.Array, ""]]:
    """The V expert's readout at the successor state, which the IQL Q target bootstraps from, and the forward's
    fusion canary.

    The successor state is the observation at the end of the transition's prediction video: its latents
    (`Transition.next_observation_latents`) and proprio state (`Transition.next_observation.state`), whose latents
    a latent-queue producer makes (`latents.encode_successor_observation_latents`) or `compute_loss` encodes from
    the batch's `next_observation_video`. The forward runs under the transition's own prompt,
    since the goal stays fixed along a transition, and only the V expert runs, over the observation alone and
    without gradient.
    """
    if transition.next_observation_latents is None or transition.next_observation is None:
        raise ValueError(
            "IQL bootstraps from the successor state: the batch needs next_observation_latents and next_state."
        )
    next_obs_latents = jnp.asarray(transition.next_observation_latents, dtype=model.dtype)
    successor_output = model.backbone(
        observation_latents=next_obs_latents,
        actions=None,
        video_latents=None,
        timesteps=jnp.zeros((inputs.batch_size,), dtype=model.dtype),
        cross_attn_context=inputs.text_emb,
        cross_attn_mask=inputs.text_mask,
        proprio=model.backbone_proprio(transition.next_observation.state),
        deterministic=True,
        # Keeps the per-block reductions that prevent XLA's cross-block fusion bug on forwards without video
        # latents. The step records this check as `value/successor_fusion_canary`.
        return_block_diagnostics=True,
        **model.expert_depth_truncation_kwargs(),
        value_expert_proprio=model.expert_proprio(
            transition.next_observation.state, arm_present=transition.arm_present
        ),
        observation_key_keep=model.camera_key_keep(transition.camera_present, next_obs_latents),
        value_expert_names=(_config.IQL_V_EXPERT_NAME,),
    )
    next_state_value_token = jax.lax.stop_gradient(successor_output.expert_readouts[_config.IQL_V_EXPERT_NAME][:, 0, :])
    return next_state_value_token, _fusion_canary(successor_output.block_diagnostics)


def _sample_action_flow(
    model: JointVideoModel,
    rng: at.KeyArrayLike,
    transition: _value_fn.Transition,
    inputs: ObservationConditioning,
    *,
    train: bool,
    action_timestep: at.Float[at.Array, "*b"] | None = None,
) -> tuple[
    dict[str, dict[str, jnp.ndarray]],
    at.Float[at.Array, "*b 1 action_horizon action_dim"],
    at.Float[at.Array, "*b"],
    _ActionLossMasks,
]:
    """Sample the action-flow training inputs once, shared by the dedicated flow forward and
    the fused (value/video) forward. Returns `(flow_expert_inputs, action_target,
    per_sample_weight, action_loss_masks)`: `flow_expert_inputs` holds the opaque
    `{name: {"noised_input": ..., "diffusion_timestep": ...[, proprio entries][, "future_visible": ...]}}`
    bag the single backbone forward consumes (the proprio entries are `inputs.flow_proprio_entries`, which
    `_flow_expert_proprio_entries` built with the observation's conditioning: the `expert_proprio` vector, or with
    a state history the `proprio_prefix_*` tokens and their pad mask;
    `future_visible`, present only in training with `flow_expert_future_dropout_probability > 0`, is a
    per-sample bool whose False hides the main backbone's video tokens from the flow expert; a flow expert that
    reads an action history also gets `action_history_entries`' clean-prefix entries); the rest score the
    predicted velocity (`noise - x0` target, the timestep loss weight — all ones under the pi0.5 scheduler,
    kept for the shared `_action_flow_loss` seam — and the step pad and scored-dimension masks, the latter the
    transition's `action_mask`). Under `mask_absent_arms` the noised input is zero in absent arms' dimensions.
    Under `l1_regression` the expert reads the all-zero chunk at the maximum timestep and the target is the clean
    chunk. `action_timestep` replaces the sampled action timestep (the tied joint-denoising coupling);
    `l1_regression` takes none."""
    assert model.flow_train_scheduler is not None
    assert model.flow_expert_name is not None
    clean_actions = jnp.asarray(transition.action, dtype=model.dtype)[:, None, :, :]
    noise_rng, time_rng, future_dropout_rng = jax.random.split(rng, 3)
    if model.config.action_objective == "l1_regression":
        assert action_timestep is None
        action_timestep = jnp.full(
            (inputs.batch_size,), model.flow_train_scheduler.num_train_timesteps, dtype=jnp.float32
        )
        noisy_actions = jnp.zeros_like(clean_actions)
        action_target = clean_actions
    else:
        if action_timestep is None:
            action_timestep = model.flow_train_scheduler.sample_training_t(time_rng, inputs.batch_size)
        action_noise = jax.random.normal(noise_rng, clean_actions.shape, dtype=jnp.float32).astype(model.dtype)
        noisy_actions = model.flow_train_scheduler.add_noise(clean_actions, action_noise, action_timestep)
        action_target = model.flow_train_scheduler.training_target(clean_actions, action_noise, action_timestep)
    if (action_keep := model.present_arm_action_keep(transition.arm_present)) is not None:
        noisy_actions = jnp.where(action_keep[:, None, None, :], noisy_actions, jnp.zeros_like(noisy_actions))
    action_is_pad = None
    if model.config.mask_padded_actions:
        if transition.action_is_pad is None:
            raise ValueError(
                "mask_padded_actions=True but transition.action_is_pad is None; surface action_is_pad from the "
                "data loader or set mask_padded_actions=False."
            )
        action_is_pad = transition.action_is_pad
    action_loss_masks = _ActionLossMasks(step_is_pad=action_is_pad, dim_is_scored=transition.action_mask)
    per_sample_weight = model.flow_train_scheduler.training_weight(action_timestep)
    flow_expert_inputs = {
        model.flow_expert_name: {
            "noised_input": noisy_actions,
            "diffusion_timestep": action_timestep,
            **(inputs.flow_proprio_entries or {}),
        }
    }
    if train and model.config.flow_expert_future_dropout_probability > 0.0:
        flow_expert_inputs[model.flow_expert_name]["future_visible"] = (
            jax.random.uniform(future_dropout_rng, (inputs.batch_size,))
            >= model.config.flow_expert_future_dropout_probability
        )
    flow_expert_inputs[model.flow_expert_name].update(
        model.action_history_entries(transition.action_history, transition.action_history_is_pad)
    )
    return flow_expert_inputs, action_target, per_sample_weight, action_loss_masks


def _action_flow_loss(
    model: JointVideoModel,
    velocity_pred: at.Float[at.Array, "*b action_horizon action_dim"],
    action_target: at.Float[at.Array, "*b 1 action_horizon action_dim"],
    per_sample_weight: at.Float[at.Array, "*b"],
    action_loss_masks: _ActionLossMasks,
) -> _ActionFlowLossTerms:
    """BC loss of the flow expert's predicted velocity (candidate axis already dropped) against the target of
    `_sample_action_flow`: a mean over scored dimensions and unpadded steps (`_reduce_action_loss`) scaled by the
    per-sample timestep weight. "flow" scores the velocity against `noise - x0` by squared error; `l1_regression`
    scores the negated velocity (`x_t - sigma * velocity` at the all-zero input and sigma 1) against the clean
    chunk by L1. With `gripper_flow_loss_weight > 0` the same MSE reduction over only the gripper dims is added on
    top, weighted by that factor (the config refuses it under `l1_regression`)."""
    target = action_target[:, 0, :, :]
    if model.config.action_objective == "l1_regression":
        unweighted = _reduce_action_l1(-velocity_pred, target, action_loss_masks)
    else:
        unweighted = _reduce_action_flow_mse(velocity_pred, target, action_loss_masks)
    timestep_weight = per_sample_weight.astype(unweighted.dtype)
    per_sample_base_loss = timestep_weight * unweighted
    flow_loss = jnp.mean(per_sample_base_loss)
    if model.config.gripper_flow_loss_weight == 0:
        return _ActionFlowLossTerms(
            per_sample_flow_loss=per_sample_base_loss,
            per_sample_base_loss=per_sample_base_loss,
            flow_loss=flow_loss,
            gripper_loss=None,
        )
    gripper_loss_masks = _ActionLossMasks(
        step_is_pad=action_loss_masks.step_is_pad,
        dim_is_scored=(
            None
            if action_loss_masks.dim_is_scored is None
            else action_loss_masks.dim_is_scored[:, _config.UNIFIED_ACTION_GRIPPER_SLICE]
        ),
    )
    gripper_unweighted = _reduce_action_flow_mse(
        velocity_pred[..., _config.UNIFIED_ACTION_GRIPPER_SLICE],
        target[..., _config.UNIFIED_ACTION_GRIPPER_SLICE],
        gripper_loss_masks,
    )
    per_sample_gripper_loss = timestep_weight * gripper_unweighted
    return _ActionFlowLossTerms(
        per_sample_flow_loss=per_sample_base_loss + model.config.gripper_flow_loss_weight * per_sample_gripper_loss,
        per_sample_base_loss=per_sample_base_loss,
        flow_loss=flow_loss,
        gripper_loss=jnp.mean(per_sample_gripper_loss),
    )


def _flow_loss_by_video_noise(
    per_sample_flow_loss: at.Float[at.Array, "*b"], video_sigma: at.Float[at.Array, "*b"]
) -> dict[str, jnp.ndarray]:
    """The flow loss over rows whose future video was noised to each quarter of the noise range, and the
    fractions of rows whose future was nearly clean (sigma below 0.1 and 0.01)."""
    diagnostics: dict[str, jnp.ndarray] = {}
    bin_edges = (0.0, 0.25, 0.5, 0.75, 1.0)
    for lower, upper in itertools.pairwise(bin_edges):
        in_bin = (video_sigma >= lower) & ((video_sigma < upper) if upper < 1.0 else (video_sigma <= upper))
        weight = in_bin.astype(jnp.float32)
        count = jnp.sum(weight)
        diagnostics[f"flow/loss_video_sigma_{lower:g}_{upper:g}".replace(".", "")] = jnp.where(
            count > 0, jnp.sum(per_sample_flow_loss.astype(jnp.float32) * weight) / jnp.maximum(count, 1.0), 0.0
        )
    for threshold in (0.1, 0.01):
        diagnostics[f"flow/video_sigma_below_{threshold:g}_fraction".replace(".", "_")] = jnp.mean(
            (video_sigma < threshold).astype(jnp.float32)
        )
    return diagnostics


def _fusion_canary(block_diagnostics: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Full fusion-NaN canary for a `video_latents=None` forward: the stacked obs/value/expert
    non-finite totals PLUS every per-stage `intra_*` count. The flow expert's AdaLN /
    gated-residual surface fails at the SELF-ATTN stage, whose count lands only in the
    `intra_*` keys — consuming only the value total would let XLA DCE that barrier. Consuming
    the returned scalar into `info` is what keeps the `jnp.isfinite` reductions alive."""
    parts = [
        jnp.sum(block_diagnostics["block_obs_nonfinite"]),
        jnp.sum(block_diagnostics["block_value_nonfinite"]),
        jnp.sum(block_diagnostics["block_expert_nonfinite"]),
    ]
    parts.extend(value for key, value in block_diagnostics.items() if key.startswith("intra_"))
    return jnp.sum(jnp.stack(parts)).astype(jnp.float32)


def _run_action_flow_branch(
    model: JointVideoModel,
    rng: at.KeyArrayLike,
    transition: _value_fn.Transition,
    inputs: ObservationConditioning,
    *,
    train: bool,
) -> _ActionFlowBranchOutput:
    """Dedicated action-flow forward + BC loss, for the flow-only and non-folded co-train
    cases (the fused cases ride the value/video forward instead). Predict the velocity
    through the flow expert via the generic seam (`actions=None` so the value expert is
    skipped). The video-token slot is mode-parameterized exactly like the value arm
    (the conditioning-mode ladder): `video_latents=None` at timestep 0 in mode "none",
    dataset futures at timestep 0 under "dataset_t0" (the IDM regime; possibly forward-noised
    in training, see `expert_conditioning_latents`), pure noise at t_max under "noise_tmax".
    """
    expert_video_latents, expert_timesteps, rng = model.expert_conditioning_latents(
        rng, transition, inputs, train=train
    )
    if expert_timesteps is None:
        expert_timesteps = jnp.zeros((inputs.batch_size,), dtype=model.dtype)
    flow_expert_inputs, action_target, per_sample_weight, action_loss_masks = _sample_action_flow(
        model, rng, transition, inputs, train=train
    )
    backbone_output = model.backbone(
        observation_latents=inputs.obs_latents,
        actions=None,
        video_latents=expert_video_latents,
        timesteps=expert_timesteps,
        cross_attn_context=inputs.text_emb,
        cross_attn_mask=inputs.text_mask,
        proprio=inputs.proprio,
        deterministic=not train,
        # Mode "none" (video_latents=None) is the documented XLA fused-NaN regime; the AdaLN/
        # gated-residual surface adds fusion targets, so keep the canary alive (consumed below).
        # Requested in every mode, not just that one, so the canary reading is comparable across
        # the ladder.
        return_block_diagnostics=True,
        flow_expert_inputs=flow_expert_inputs,
        **model.expert_depth_truncation_kwargs(),
        observation_key_keep=model.camera_key_keep(transition.camera_present, inputs.obs_latents),
        video_key_keep=model.camera_key_keep(transition.camera_present, expert_video_latents),
    )
    velocity_pred = model.action_velocity(backbone_output)[:, 0, :, :]  # [B, ah, ad]
    return _ActionFlowBranchOutput(
        loss_terms=_action_flow_loss(model, velocity_pred, action_target, per_sample_weight, action_loss_masks),
        action_is_pad=action_loss_masks.step_is_pad,
        fusion_canary=_fusion_canary(backbone_output.block_diagnostics),
        expert_conditioning_timesteps=expert_timesteps,
    )


def compute_loss(
    model: JointVideoModel,
    transition: _value_fn.Transition,
    *,
    train: bool = False,
    rng: at.KeyArrayLike,
) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
    if _pdd.distills(model.config.pdd):
        raise ValueError("A PDD model trains through compute_pdd_loss, which needs the frozen teacher.")
    _validate_transition_for_loss(model, transition)

    # External latents were augmented by their producer before encoding.
    if train and model.config.video_augmentation != "none" and not model.config.external_video_latents:
        rng, augmentation_rng = jax.random.split(rng)
        observation_video = jnp.asarray(transition.observation_video, dtype=model.dtype)
        observation_frames = observation_video.shape[2]
        # Observation and future frames are augmented as one clip so the jitter is temporally
        # consistent across them; `prediction_video` may be absent.
        clip = observation_video
        if transition.prediction_video is not None:
            prediction_video = jnp.asarray(transition.prediction_video, dtype=model.dtype)
            clip = jnp.concatenate((observation_video, prediction_video), axis=2)
        augmented_video = _dreamzero_augmentation.augment_video_clip(
            augmentation_rng, clip, crop=model.config.video_augmentation == "dreamzero"
        )
        transition = dataclasses.replace(
            transition,
            observation_video=augmented_video[:, :, :observation_frames],
            prediction_video=(
                None if transition.prediction_video is None else augmented_video[:, :, observation_frames:]
            ),
        )

    run_video_branch = model.config.video_loss_weight > 0 and (
        transition.prediction_video is not None or transition.video_latents is not None
    )
    run_value_branch = model.value_function is not None and model.config.value_loss_weight > 0
    # `predict_actions` is the capability; `flow_loss_weight > 0` gates the train loss
    # (mirrors the video gate). generate_actions/sample_actions stay available at weight 0.
    run_action_flow = model.config.predict_actions and model.config.flow_loss_weight > 0
    joint_denoising = model.config.expert_video_conditioning == "joint_denoising"
    # An IQL readout value function bootstraps from its own successor forward
    # (`_run_successor_state_value_branch`), which reads the successor's latents.
    needs_next_observation_latents = run_value_branch and isinstance(model.value_function, IQLReadoutValueFunction)
    observation_latents = transition.observation_latents
    prediction_latents = None
    if observation_latents is None:
        obs_video = jnp.asarray(transition.observation_video, dtype=model.dtype)
        # Under "dataset_t0" the value and flow experts read the dataset future too
        # (`expert_conditioning_latents`), so they share this encode like the video branch.
        reads_dataset_future = run_video_branch or (
            model.config.expert_video_conditioning == "dataset_t0" and (run_value_branch or run_action_flow)
        )
        encode_prediction_with_observation = (
            reads_dataset_future
            and transition.video_latents is None
            and transition.prediction_video is not None
            and model.config.video_latent_decode_mode == "obs_latents_joint"
        )
        if encode_prediction_with_observation:
            pred_video = jnp.asarray(transition.prediction_video, dtype=model.dtype)
            observation_latents, prediction_latents = model.encode_obs_and_prediction_latents(obs_video, pred_video)
        else:
            observation_latents = model.encode_obs_latents(obs_video)
    next_observation_latents = transition.next_observation_latents
    if (
        next_observation_latents is None
        and needs_next_observation_latents
        and transition.next_observation_video is not None
    ):
        next_observation_latents = model.encode_obs_latents(
            jnp.asarray(transition.next_observation_video, dtype=model.dtype)
        )
    transition = dataclasses.replace(
        transition,
        observation_latents=observation_latents,
        next_observation_latents=next_observation_latents,
    )
    inputs = model.prepare_observation_conditioning(transition)._replace(prediction_latents=prediction_latents)
    cfg_dropout_fraction = jnp.zeros((), dtype=jnp.float32)
    if train and model.config.cfg_dropout_prob > 0:
        rng, cfg_dropout_rng = jax.random.split(rng)
        drop_prompt = jax.random.bernoulli(cfg_dropout_rng, model.config.cfg_dropout_prob, (inputs.batch_size,))
        uncond_text_emb, uncond_text_mask = model.get_uncond_embeddings(batch_size=inputs.batch_size)
        inputs = inputs._replace(
            text_emb=jnp.where(drop_prompt[:, None, None], uncond_text_emb.astype(model.dtype), inputs.text_emb),
            text_mask=jnp.where(drop_prompt[:, None], uncond_text_mask, inputs.text_mask),
        )
        if inputs.latent_text_masks is not None:
            # A dropped prompt drops every latent's: all latents read slot 0, which holds the unconditional text.
            dropped_masks = jnp.zeros_like(inputs.latent_text_masks).at[:, 0].set(uncond_text_mask)
            inputs = inputs._replace(
                latent_text_masks=jnp.where(drop_prompt[:, None, None], dropped_masks, inputs.latent_text_masks),
                latent_text_slots=jnp.where(drop_prompt[:, None], 0, inputs.latent_text_slots),
            )
        cfg_dropout_fraction = jnp.mean(drop_prompt.astype(jnp.float32))

    # The video loss and the experts combine in one of three ways: folded (the experts ride the video forward),
    # separate (the video forward carries none; they run an expert-only forward of their own), or on a subset
    # (the flow expert trains on `action_flow_batch_size` rows of an expert forward run block by block inside
    # the video forward). The config makes them mutually exclusive.
    separate_expert_pass = run_video_branch and model.config.joint_expert_pass == "separate"
    video_forward_carries_experts = run_video_branch and not separate_expert_pass
    action_flow_on_subset = model.config.action_flow_batch_size is not None

    # IQL records the successor forward's fusion check separately.
    flow_canary = None
    expert_conditioning_timesteps = None
    conditioning_durations_seconds = None
    per_sample_video_loss = jnp.zeros((inputs.batch_size,), dtype=jnp.float32)
    video_loss = jnp.zeros((), dtype=jnp.float32)

    video_branch_output = None
    if separate_expert_pass:
        rng, expert_rng = jax.random.split(rng)
        video_branch_output = _run_video_branch(model, rng, transition, inputs, train=train)
        rng = expert_rng

    # Where the action-flow forward rides. The flow expert folds into the video forward whenever both are
    # active (unless it trains on a subset), and always into a value-only forward.
    fold_action_flow_into_video = run_action_flow and video_forward_carries_experts and not action_flow_on_subset
    fold_action_flow_into_value = (
        run_action_flow and run_value_branch and not video_forward_carries_experts and not action_flow_on_subset
    )
    flow_expert_inputs = action_target = per_sample_flow_weight = action_loss_masks = None
    video_timestep = video_sigma = tied_action_timestep = None
    if joint_denoising and run_video_branch:
        rng, video_time_rng = jax.random.split(rng)
        # Timesteps stay float32 (see `_run_video_branch`).
        video_timestep = model.train_scheduler.sample_training_t(video_time_rng, inputs.batch_size)
        video_sigma = video_timestep / float(model.train_scheduler.num_train_timesteps)
        if model.config.action_timestep_coupling == "tied":
            assert model.flow_train_scheduler is not None
            tied_action_timestep = video_sigma * float(model.flow_train_scheduler.num_train_timesteps)
    if fold_action_flow_into_video or fold_action_flow_into_value:
        rng, flow_sample_rng = jax.random.split(rng)
        flow_expert_inputs, action_target, per_sample_flow_weight, action_loss_masks = _sample_action_flow(
            model, flow_sample_rng, transition, inputs, train=train, action_timestep=tied_action_timestep
        )

    action_flow_subset = None
    if run_action_flow and action_flow_on_subset:
        from maxdiffusion.models.joint.engine import ActionFlowSubset

        rng, flow_sample_rng = jax.random.split(rng)
        subset_transition, subset_inputs, row_stride = _action_flow_subset(model, transition, inputs)
        subset_video_latents, expert_conditioning_timesteps, flow_sample_rng = model.expert_conditioning_latents(
            flow_sample_rng, subset_transition, subset_inputs, train=train
        )
        subset_flow_inputs, action_target, per_sample_flow_weight, action_loss_masks = _sample_action_flow(
            model, flow_sample_rng, subset_transition, subset_inputs, train=train
        )
        action_flow_subset = ActionFlowSubset(
            row_stride=row_stride,
            video_latents=subset_video_latents,
            timesteps=expert_conditioning_timesteps,
            flow_expert_inputs=subset_flow_inputs,
        )

    if video_forward_carries_experts:
        video_branch_output = _run_video_branch(
            model,
            rng,
            transition,
            inputs,
            train=train,
            flow_expert_inputs=flow_expert_inputs if fold_action_flow_into_video else None,
            timestep=video_timestep,
            # Video present ⇒ not the classic video_latents=None bug, but the folded flow
            # expert adds new fused-kernel surface, so canary it when the flow rides here.
            return_block_diagnostics=fold_action_flow_into_video,
            # The action flow on a subset runs block by block inside this forward.
            action_flow_subset=action_flow_subset,
        )
        rng = video_branch_output.rng
    if video_branch_output is not None:
        per_sample_video_loss = video_branch_output.per_sample_video_loss
        video_loss = video_branch_output.video_loss
        conditioning_durations_seconds = video_branch_output.conditioning_durations_seconds

    if video_forward_carries_experts:
        assert video_branch_output is not None
        backbone_output = video_branch_output.backbone_output
        readout_features = model.value_readout(backbone_output) if run_value_branch else None
        if fold_action_flow_into_video:
            flow_canary = _fusion_canary(backbone_output.block_diagnostics)
    elif run_value_branch:
        expert_video_latents, expert_conditioning_timesteps, rng = model.expert_conditioning_latents(
            rng, transition, inputs, train=train
        )
        backbone_output = _run_expert_only_branch(
            model,
            transition,
            inputs,
            train=train,
            video_latents=expert_video_latents,
            timesteps=expert_conditioning_timesteps,
            flow_expert_inputs=flow_expert_inputs if fold_action_flow_into_value else None,
            return_block_diagnostics=True,
        )
        readout_features = model.value_readout(backbone_output)
        flow_canary = _fusion_canary(backbone_output.block_diagnostics)
    else:
        # Flow-only (no value expert): no value forward, and the video forward, if any, carries no expert.
        backbone_output = None
        readout_features = None

    total_loss = model.config.video_loss_weight * per_sample_video_loss
    info = {
        "video/loss": video_loss,
        "video/per_instance_loss_mean": jnp.mean(per_sample_video_loss),
    }
    if train and conditioning_durations_seconds is not None:
        for duration in model.config.video_action_conditioning_durations_seconds:
            duration_mask = conditioning_durations_seconds == jnp.float32(duration)
            duration_mask_float = duration_mask.astype(per_sample_video_loss.dtype)
            duration_count = jnp.sum(duration_mask_float)
            duration_loss = jnp.sum(per_sample_video_loss * duration_mask_float) / jnp.maximum(duration_count, 1.0)
            duration_label = f"{duration:g}".replace(".", "_")
            info[f"video/loss_action_conditioning_{duration_label}s"] = duration_loss
    if model.config.cfg_dropout_prob > 0:
        info["cfg/dropout_fraction"] = cfg_dropout_fraction

    if run_value_branch:
        assert readout_features is not None
        assert model.value_function is not None
        # readout_features: [B, 1, D] → squeeze K=1 for the current transition.
        modified_transition = dataclasses.replace(
            transition,
            action_value_token=readout_features[:, 0, :],
        )
        if isinstance(model.value_function, IQLReadoutValueFunction):
            assert backbone_output is not None
            next_state_value_token, successor_canary = _run_successor_state_value_branch(model, transition, inputs)
            info["value/successor_fusion_canary"] = successor_canary
            modified_transition = dataclasses.replace(
                modified_transition,
                state_value_token=backbone_output.expert_readouts[_config.IQL_V_EXPERT_NAME][:, 0, :],
                target_action_value_token=jax.lax.stop_gradient(
                    backbone_output.expert_readouts[_config.IQL_TARGET_Q_EXPERT_NAME][:, 0, :]
                ),
                next_state_value_token=next_state_value_token,
            )
        value_loss, value_info = model.value_function.compute_loss(modified_transition, train=train, rng=rng)
        if transition.value_loss_mask is not None:
            value_loss_mask = transition.value_loss_mask.astype(value_loss.dtype)
            value_loss = value_loss * value_loss_mask
            eligible_value_samples = jnp.sum(value_loss_mask)
            info["value/eligible_fraction"] = jnp.mean(value_loss_mask)
            info["value/loss"] = jnp.where(
                eligible_value_samples > 0,
                jnp.sum(value_loss) / jnp.maximum(eligible_value_samples, 1),
                jnp.zeros((), dtype=value_loss.dtype),
            )
        else:
            info["value/loss"] = jnp.mean(value_loss)
        total_loss = total_loss + model.config.value_loss_weight * value_loss
        info.update({f"value/{k}": v for k, v in value_info.items()})

    if run_action_flow:
        if fold_action_flow_into_video or fold_action_flow_into_value or action_flow_on_subset:
            # The flow expert rode the value/video forward; score its velocity off that output.
            assert backbone_output is not None
            assert action_target is not None
            assert per_sample_flow_weight is not None
            assert action_loss_masks is not None
            flow_loss_terms = _action_flow_loss(
                model,
                model.action_velocity(backbone_output)[:, 0, :, :],
                action_target,
                per_sample_flow_weight,
                action_loss_masks,
            )
            action_is_pad = action_loss_masks.step_is_pad
        else:
            rng, flow_rng = jax.random.split(rng)
            flow_branch_output = _run_action_flow_branch(model, flow_rng, transition, inputs, train=train)
            flow_loss_terms = flow_branch_output.loss_terms
            action_is_pad = flow_branch_output.action_is_pad
            flow_canary = flow_branch_output.fusion_canary
            expert_conditioning_timesteps = flow_branch_output.expert_conditioning_timesteps
        per_sample_weighted_flow_loss = flow_loss_terms.per_sample_flow_loss
        if model.config.gripper_event_window_steps is not None:
            gripper_event = _gripper_event_mask(
                transition.action,
                transition.observation.state,
                action_is_pad,
                model.config.gripper_event_window_steps,
            )
            gripper_event_float = gripper_event.astype(per_sample_weighted_flow_loss.dtype)
            per_sample_weighted_flow_loss = (
                1.0 + (model.config.gripper_event_flow_loss_multiplier - 1.0) * gripper_event_float
            ) * per_sample_weighted_flow_loss
            # Metric-only means: an empty subset reports 0 rather than NaN.
            event_count = jnp.sum(gripper_event_float)
            non_event_float = 1.0 - gripper_event_float
            non_event_count = jnp.sum(non_event_float)
            info["flow/gripper_event_fraction"] = jnp.mean(gripper_event_float)
            info["flow/loss_event_windows"] = jnp.sum(
                flow_loss_terms.per_sample_base_loss * gripper_event_float
            ) / jnp.maximum(event_count, 1.0)
            info["flow/loss_non_event_windows"] = jnp.sum(
                flow_loss_terms.per_sample_base_loss * non_event_float
            ) / jnp.maximum(non_event_count, 1.0)
        if action_flow_on_subset:
            # The subset's mean loss is added to every sample: the batch mean is the sum of both mean losses.
            total_loss = total_loss + model.config.flow_loss_weight * flow_loss_terms.flow_loss
        else:
            total_loss = total_loss + model.config.flow_loss_weight * per_sample_weighted_flow_loss
        info["flow/loss"] = flow_loss_terms.flow_loss
        if flow_loss_terms.gripper_loss is not None:
            info["flow/gripper_loss"] = flow_loss_terms.gripper_loss
        # The flow term as added to `total_loss`, before `flow_loss_weight`: `flow/loss` plus the gripper
        # term and the event multiplier. Only logged when either is active.
        if flow_loss_terms.gripper_loss is not None or model.config.gripper_event_window_steps is not None:
            info["flow/weighted_loss"] = jnp.mean(per_sample_weighted_flow_loss)
        if video_sigma is not None:
            info.update(_flow_loss_by_video_noise(flow_loss_terms.per_sample_base_loss, video_sigma))
        if expert_conditioning_timesteps is not None:
            info["flow/video_conditioning_noisy_fraction"] = jnp.mean(
                (expert_conditioning_timesteps > 0).astype(jnp.float32)
            )
            info["flow/video_conditioning_timestep_mean"] = jnp.mean(expert_conditioning_timesteps.astype(jnp.float32))

    # Fusion-NaN canary: consuming the per-stage non-finite total of the
    # video_latents=None / flow-surface forward into a RETURNED info key is what keeps the
    # `jnp.isfinite` reductions alive under XLA DCE. It covers the whole fused online forward.
    if flow_canary is not None:
        info["flow/fusion_canary"] = flow_canary

    info["joint/total_loss"] = jnp.mean(total_loss)
    return total_loss, info
