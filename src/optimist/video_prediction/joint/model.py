"""Joint video prediction + value estimation + action flow on a pretrained video DiT.

`JointVideoModel` wraps a joint backbone from the `maxdiffusion` submodule (`config.backbone` builds it, along
with its VAE) in the optimist training stack.

- Raw composite videos flow in through the `observation_video` / `prediction_video`
  fields of `Transition`, and the VAE encode happens inside `compute_loss` under
  `jax.lax.stop_gradient`, unless the batch carries externally encoded latents.
- Validation decodes with the backbone family's full VAE decode.
- Video training samples timesteps and loss weights from the backbone's flow-matching
  schedule (`config.backbone.training_scheduler()`). Action-flow training uses pi0.5's
  Beta(1.5, 1) timestep distribution with an unweighted flow MSE (`Pi05ActionFlowTrainingScheduler`),
  and action sampling (`_sample_action_chunks`) integrates sigma-space Euler steps of a
  `schedulers.WanContinuousFlowMatchScheduler` schedule. Video-latent generation (`generate_latents`)
  integrates with the backbone's `validation_solver`: UniPC (`FlaxUniPCMultistepScheduler`), Euler
  (`schedulers.flow_euler_sigmas`) or, for a PDD student, its per-block heads (`pdd`).

The backbone's per-chunk readout (or a MoT value expert's) feeds the value head (not the
per-action-timestep `action_features`). A state value V(s) exists only as the V expert of an IQL
readout value function.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import flax.nnx as nnx
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

from optimist.models import model as _model
from optimist.training import sharding as _sharding
from optimist.value_functions import base_value_functions as _value_fn
from optimist.value_functions.value_function import IQLReadoutValueFunction
from optimist.video_prediction import base as _video_base
from optimist.video_prediction import latent_descriptors as _descriptors
from optimist.video_prediction.joint import action_sampling as _action_sampling
from optimist.video_prediction.joint import config as _config
from optimist.video_prediction.joint import distillation as _distillation
from optimist.video_prediction.joint import latents as _latents
from optimist.video_prediction.joint import losses as _losses
from optimist.video_prediction.joint import mesh as _mesh
from optimist.video_prediction.joint import pdd as _pdd
from optimist.video_prediction.joint import schedulers as _schedulers
from optimist.video_prediction.joint import serving as _serving
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
from optimist.video_prediction.joint import vae as _vae
from optimist.video_prediction.joint import video_sampling as _video_sampling
from optimist.video_prediction.joint.config import JointVideoModelConfig
from optimist.video_prediction.joint.serving import ServingObservationCache
from optimist.video_prediction.joint.video_sampling import VideoAndActionSamples
from optimist_core import array_typing as at
import optimist_core.download as _download
import optimist_core.unified_state_action_spaces as _state_action_spaces

if TYPE_CHECKING:
    from maxdiffusion.models.joint.engine import LatentTextSlots


# Cache for precomputed unconditional text embeddings keyed by resolved local
# path, so repeated `generate_latents` calls don't re-read the same file. Each
# entry pairs the embedding array with its attention mask.
_UNCOND_EMBEDDINGS_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def absent_arm_action_keep(arm_present: at.Bool[at.Array, "*b 2"]) -> at.Bool[at.Array, "*b 20"]:
    """Whether each unified 20D action dimension is kept for a sample: False exactly for the dimensions of an arm
    `arm_present` (in `ARMS` order) marks absent."""
    arm_dims = np.stack(
        [
            _state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC.arm_dimension_mask(arm)
            for arm in _state_action_spaces.ARMS
        ]
    )
    absent = ~jnp.asarray(arm_present, dtype=bool)
    return ~jnp.any(absent[..., :, None] & jnp.asarray(arm_dims), axis=-2)


def _expert_arm_pose_features(
    state: at.Float[at.Array, "*b 16"],
    arm_present: at.Bool[at.Array, "*b 2"] | None = None,
) -> tuple[at.Float[at.Array, "*b 6"], at.Float[at.Array, "*b 9"]]:
    """Arm-pose features of the absolute unified 16D state for the experts' proprio.

    Returns the unit gravity direction expressed in the left then the right wrist frame, and the right
    gripper's pose in the left gripper's frame: its position, then its orientation as the first two
    rotation-matrix columns laid out `(r00, r10, r20, r01, r11, r21)`. The unified base frame has +z up.
    With `arm_present`, an absent arm's gravity direction and, when either arm is absent, the cross-arm pose are
    zero.
    """
    state = jnp.asarray(state, dtype=jnp.float32)
    left_rotation = _umi_proprio.rotation_matrices_from_unit_quaternions(
        state[..., _config.UNIFIED_STATE_LEFT_ORIENTATION_SLICE]
    )
    right_rotation = _umi_proprio.rotation_matrices_from_unit_quaternions(
        state[..., _config.UNIFIED_STATE_RIGHT_ORIENTATION_SLICE]
    )
    # Gravity, (0, 0, -1) in the base frame, is -R^T e_z in a wrist frame: minus the rotation's third row.
    projected_gravity = jnp.concatenate([-left_rotation[..., 2, :], -right_rotation[..., 2, :]], axis=-1)
    left_rotation_transpose = jnp.swapaxes(left_rotation, -1, -2)
    position_offset = (
        state[..., _config.UNIFIED_STATE_RIGHT_POSITION_SLICE] - state[..., _config.UNIFIED_STATE_LEFT_POSITION_SLICE]
    )
    relative_position = jnp.einsum("...ij,...j->...i", left_rotation_transpose, position_offset)
    relative_rotation = left_rotation_transpose @ right_rotation
    relative_gripper_pose = jnp.concatenate(
        [relative_position, relative_rotation[..., :, 0], relative_rotation[..., :, 1]], axis=-1
    )
    if arm_present is not None:
        arm_present = jnp.asarray(arm_present, dtype=bool)
        projected_gravity = projected_gravity * jnp.repeat(arm_present, 3, axis=-1).astype(projected_gravity.dtype)
        both_present = jnp.all(arm_present, axis=-1, keepdims=True)
        relative_gripper_pose = relative_gripper_pose * both_present.astype(relative_gripper_pose.dtype)
    return projected_gravity, relative_gripper_pose


class ObservationConditioning(NamedTuple):
    """Observation features shared by online loss branches."""

    text_emb: at.Float[at.Array, "*b text_tokens text_dim"]
    text_mask: at.Bool[at.Array, "*b text_tokens"]
    proprio: at.Float[at.Array, "*b proprio_dim"] | None
    batch_size: int
    obs_latents: at.Float[at.Array, "*b latent_channels observation_latent_frames latent_height latent_width"]
    expert_proprio: at.Float[at.Array, "*b expert_proprio_dim"] | None = None
    # The proprio entries of the flow expert's input (`_flow_expert_proprio_entries`), built once with the rest of the
    # observation's conditioning so that a row subset of it carries their rows.
    flow_proprio_entries: dict[str, jnp.ndarray] | None = None
    # The dataset prediction latents when the observation encode already produced them
    # (see `encode_obs_and_prediction_latents`); consumers use these instead of re-encoding.
    prediction_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"] | None = None
    # Per-latent prompts packed into `text_emb` (`Observation.latent_text_masks` and `latent_text_slots`). Only
    # the video branch reads them; every other forward reads slot 0, the prompt at the current frame.
    latent_text_masks: at.Bool[at.Array, "*b slots text_tokens"] | None = None
    latent_text_slots: at.Int[at.Array, "*b latents"] | None = None

    def latent_text(self) -> LatentTextSlots | None:
        """The backbone's `LatentTextSlots`, or None without per-latent prompts."""
        if self.latent_text_masks is None:
            return None
        from maxdiffusion.models.joint.engine import LatentTextSlots

        return LatentTextSlots(masks=self.latent_text_masks, latent_slots=self.latent_text_slots)


class JointVideoModel(nnx.Module):
    """Joint video + Q-value + action-flow model on the pretrained video DiT `config.backbone` selects.

    Sequence structure (owned by the backbone; see `maxdiffusion/models/joint/engine.py`):
        [value_groups_0 .. value_groups_{K-1}] [obs_tokens] [video_tokens]

    Each value-group holds `action_horizon` action tokens plus one readout
    token; the readout token is what we take as Q(s, chunk). Under the readout-free
    "actions" candidate layout (a separate video-conditioning action sequence, or a MoT
    base action sub-stream) a group holds only its action tokens.
    """

    def __init__(self, config: JointVideoModelConfig, rng: at.KeyArrayLike):
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        config.require_current_token_positions()
        self.config = config
        self.dtype = jnp.bfloat16 if config.dtype == "bfloat16" else jnp.float32
        self.train_scheduler = config.backbone.training_scheduler()
        # Separate action training and inference schedulers, built iff the model predicts
        # actions (the capability flag, not the loss weight: `generate_actions`/`sample_actions`
        # need the inference instance even at `flow_loss_weight=0`). Training follows pi0.5;
        # inference is the shift-configurable sigma-space Euler schedule.
        self.flow_train_scheduler = None
        self.flow_infer_scheduler = None
        if config.predict_actions:
            self.flow_train_scheduler = _schedulers.Pi05ActionFlowTrainingScheduler(
                num_train_timesteps=config.flow_num_train_timesteps
            )
            self.flow_infer_scheduler = _schedulers.WanContinuousFlowMatchScheduler(
                shift=config.flow_train_shift if config.flow_validation_shift is None else config.flow_validation_shift,
                num_train_timesteps=config.flow_num_train_timesteps,
            )

        self._latent_stats = config.backbone.latent_stats()

        rng_key = jax.random.key(rng) if isinstance(rng, int) else rng
        mesh = _mesh.build_maxdiffusion_mesh(config)
        # Name of the single flow (adaln) expert, derived from the MoT config — the only
        # place optimist needs an expert name, to key the opaque `flow_expert_inputs` seam bag
        # (`{name: {"noised_input": ..., "diffusion_timestep": ...}}`). None when no flow expert.
        self.flow_expert_name: str | None = None
        # Action-history steps the flow expert reads as its clean prefix (`expert_history.action`, which
        # `resolved_mot_config` derives into the spec's `clean_prefix_steps`).
        self._flow_expert_history_steps = 0
        backbone_variant_kwargs: dict[str, Any] = {}
        if config.mot_config is None:
            if config.video_conditioning_action_horizon is not None:
                # The candidate stream holds the whole video-conditioning sequence as a single
                # readout-free candidate, so there is no value readout to score.
                if config.value_loss_weight > 0:
                    raise ValueError(
                        "video_conditioning_action_horizon requires value_loss_weight=0 on the single backbone: "
                        "its action stream carries only the video-conditioning sequence, with no value readout."
                    )
                backbone_variant_kwargs["candidate_action_token_layout"] = "actions"
            elif config.value_function_config is None and not config.video_conditions_on_actions:
                # Nothing reads candidate-action tokens: no value readout, and the video does not attend to
                # actions. Without them the backbone builds no action embedder or readout token.
                backbone_variant_kwargs["candidate_action_token_layout"] = "none"
        else:
            if config.video_conditioning_action_horizon not in (None, config.action_horizon):
                raise ValueError(
                    f"Under MoT, video_conditioning_action_horizon must equal action_horizon "
                    f"({config.action_horizon}), got {config.video_conditioning_action_horizon}: experts take their "
                    "horizon from the backbone's action chunk, so a longer sequence needs the single backbone."
                )
            # The MoT config is owned by maxdiffusion; pass its `MoTSpec` straight through, as resolved from
            # `expert_history` (the one place the clean prefix's steps and the proprio prefix's lags and width are
            # derived).
            mot_config = config.resolved_mot_config
            backbone_variant_kwargs = {
                "mot_config": mot_config,
                "expert_proprio_dim": config.expert_proprio_dim,
            }
            # A flow-only MoT (no clean value expert) with a value head reads its Q readout off
            # the base backbone's own readout token instead of an expert; the "actions_and_readout"
            # layout is what wires that. Otherwise, when video conditions on actions, the base
            # backbone carries a readout-free action sub-stream so video tokens can attend it.
            has_clean_value_expert = any(expert.modulation == "clean" for expert in mot_config.experts)
            if config.value_function_config is not None and not has_clean_value_expert:
                if config.video_action_conditioning_durations_seconds:
                    raise ValueError(
                        "Mixed video action conditioning is unsupported with a backbone value readout: the readout "
                        "token attends to every action, including those past a sample's conditioning duration, and "
                        "the video attends to the readout token."
                    )
                backbone_variant_kwargs["candidate_action_token_layout"] = "actions_and_readout"
            elif config.video_conditions_on_actions:
                backbone_variant_kwargs["candidate_action_token_layout"] = "actions"
            flow_experts = [expert for expert in mot_config.experts if expert.modulation == "adaln"]
            self.flow_expert_name = flow_experts[0].name if flow_experts else None
            action_history = config.expert_history.action
            self._flow_expert_history_steps = 0 if action_history is None else action_history.steps
        self.backbone = config.backbone.build_backbone(
            config,
            rngs=nnx.Rngs(rng_key),
            dtype=self.dtype,
            weights_dtype=self.dtype,
            mesh=mesh,
            with_recompute=True,
            variant_kwargs=backbone_variant_kwargs,
        )
        self.backbone_variant_kwargs = backbone_variant_kwargs
        self.mesh = mesh
        if config.pdd is not None:
            if tuple(self.backbone.patch_size) != (1, 1, 1):
                raise ValueError(f"PDD heads need a unit patch size, got {self.backbone.patch_size}.")
            # Sized like the video output projection, whose shape a feature-only backbone (`backbone_feature_depth`,
            # which carries heads that are already distilled) does not build.
            self.pdd_heads = _pdd.PddHeads(
                config.pdd.num_intervals, self.backbone.inner_dim, self.backbone.out_channels, param_dtype=self.dtype
            )
        else:
            self.pdd_heads = nnx.data(None)

        # The value function (Q head) is built iff a value head is configured. The "a value path
        # requires value_function_config" fail-fast lives in `__post_init__` (config-time), so
        # here we just build it when present (None for a video-only / flow-only config).
        self.value_function = (
            config.value_function_config.create(rng_key) if config.value_function_config is not None else None
        )

        # VAE as an nnx submodule (not a module-level cache): its params flow through
        # `critic_state.params` as a JIT arg and get laid out by the normal
        # `state_sharding` pipeline; `freeze_filter=".*vae.*"` keeps it non-trainable,
        # so no opt state is allocated for it. The layout is a per-config trade-off:
        # FSDP-sharding the VAE saves HBM (replicating it OOMs at our res/batch on
        # v5e), but on larger meshes GSPMD can resolve the channel-sharded conv
        # kernels by partitioning the conv compute itself (~2.7 s/step at fsdp=32 on
        # v4) — set `TrainConfig.fsdp_replicate_path_regex=".*vae.*"` there instead.
        if config.include_vae:
            self.vae = config.backbone.build_vae(
                dtype=self.dtype, mesh=mesh, include_decoder=config.backbone.vae_include_decoder
            )
        else:
            self.vae = nnx.data(None)

    def post_step_update(self) -> None:
        if self.value_function is not None:
            self.value_function.post_step_update()
        if isinstance(self.value_function, IQLReadoutValueFunction):
            self.backbone.polyak_update_target_experts(self.value_function.target_decay)

    def value_readout(self, backbone_output) -> at.Float[at.Array, "*b candidates feature_dim"]:
        """The readout features the value head scores.

        The single selection point shared by the video branch, expert-only branch and `compute_value`. A forward on which one
        value expert ran carries its readout in `readout_features`, as does the single-backbone
        model under the "actions_and_readout" layout. With an IQL readout value function several
        value experts can run on one forward, which leaves `readout_features` unset; the value
        head then scores the Q expert's readout.
        """
        if isinstance(self.value_function, IQLReadoutValueFunction):
            return backbone_output.expert_readouts[_config.IQL_Q_EXPERT_NAME]
        assert backbone_output.readout_features is not None, (
            "backbone output has no readout_features: no value expert ran on this forward (a value forward "
            "passes actions), or several did."
        )
        return backbone_output.readout_features

    def action_velocity(self, backbone_output) -> jnp.ndarray:
        """The flow path's velocity `[B, K, action_horizon, action_dim]` — the canonical
        `action_velocity` (the MoT model routes its single flow expert's velocity there)."""
        assert backbone_output.action_velocity is not None, (
            "backbone output has no action_velocity; flow forwards must pass flow_expert_inputs with the "
            "flow expert's noised_input + diffusion_timestep."
        )
        return backbone_output.action_velocity

    def expert_depth_truncation_kwargs(self) -> dict[str, bool]:
        """`truncate_to_expert_depth=True` on the call sites where the video head is unused.

        Only meaningful on a MoT backbone whose forward at these sites is not itself the video
        supervision signal: `video_loss_weight == 0` means nothing reads `video_velocity`, and
        under `joint_expert_pass="separate"` the video forward is a different call that never
        passes through here, so the full-depth backbone stops after the deepest expert's
        blocks at every expert forward. The "actions_and_readout" layout is excluded because
        maxd rejects truncation there (its value readout comes from the final main-backbone
        block, not a truncated prefix). Every site this feeds always runs at least one expert
        (it passes actions, flow_expert_inputs or value_expert_names), so maxd's "no expert
        runs" reject never fires on them.
        """
        if (
            self.config.mot_config is not None
            and (self.config.video_loss_weight == 0 or self.config.joint_expert_pass == "separate")
            and self.backbone.candidate_action_token_layout != "actions_and_readout"
        ):
            return {"truncate_to_expert_depth": True}
        return {}

    def encode_composite_video(
        self, video: at.Float[at.Array, "b 3 frames height width"]
    ) -> at.Float[at.Array, "b latent_channels latent_frames latent_height latent_width"]:
        """Frozen VAE encode of raw video in [-1, 1] to normalized channel-first latents.

        Runs the backbone family's `encode_video`, which stops gradients and pins the batch sharding at the VAE
        boundary.
        """
        if self.vae is None:
            raise ValueError("Encoding video needs the VAE, which this model was built without (include_vae=False).")
        mean, std = _vae.channel_first_latent_stats(self._latent_stats)
        return self.config.backbone.encode_video(self.vae, mean, std, self.dtype, video)

    def _encode_observation_and_prediction_video(
        self, obs_video: jnp.ndarray, pred_video: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Joint VAE encode of `[obs_video, pred_video]` along the temporal axis.

        The VAE is causal: the latent at time t depends on raw frames at times <= t
        via an internal feature cache. Encoding `obs_video` and `pred_video` in two
        separate passes resets the cache between them, so the prediction latents
        differ from what they'd be if the obs frame were temporally adjacent. This
        helper performs a *single* encode of the concatenated stream so the cache is
        consistent across the obs/pred boundary, then splits the result.

        Takes only the anchor frame (callers pass `observation_video[:, :, -1:]`; history
        latents are descriptor-encoded separately). With ds = vae_temporal_downsample_factor
        and obs=1, the combined causal mapping gives:
          - `combined_latents[:, :, 0]`  ← raw[0]              = obs frame.
          - `combined_latents[:, :, k]`  ← raw[(k-1)*ds + 1 .. k*ds]
                                         = pred_raw[(k-1)*ds .. k*ds - 1]   for k >= 1.

        Returns:
          - `obs_latents`:   `[B, C, 1, H_lat, W_lat]` — the obs latent (slot 0).
          - `video_latents`: `[B, C, T_lat_pred, H_lat, W_lat]` with
                             `T_lat_pred = ceil(pred_num_frames / ds)`.
                             `video_latents[:, :, j]` covers
                             `pred_raw[j*ds .. (j+1)*ds - 1]`.
        """
        if obs_video.shape[2] != 1:
            raise ValueError(
                f"Joint VAE encoding takes a single anchor obs frame; got {obs_video.shape[2]} frames. "
                f"Callers pass only `observation_video[:, :, -1:]` here."
            )
        combined = jnp.concatenate([obs_video, pred_video], axis=2)
        combined_latents = self.encode_composite_video(combined)
        return combined_latents[:, :, :1], combined_latents[:, :, 1:]

    def _encode_latents_per_descriptor(
        self,
        descriptors: tuple[_descriptors.VaeEncodeDescriptor, ...],
        gather_source: jnp.ndarray,
        windows: tuple[tuple[int, ...], ...],
    ) -> jnp.ndarray:
        """Run each descriptor's fresh-cache encode; return the emitted latents `[B, C, N_emitted, H_lat, W_lat]`
        ordered by descriptor, then by `emitted_slots`.

        `gather_source` is `[B, 3, N, H, W]`; `windows[i]` holds descriptor i's positions along its
        time axis. Descriptors with the same input length are stacked along the batch axis into
        one VAE call, so each distinct input length compiles once; batch rows are independent
        through the VAE.
        """
        batch_size = gather_source.shape[0]
        descriptor_indices_by_input_length: dict[int, list[int]] = {}
        for descriptor_index, window in enumerate(windows):
            descriptor_indices_by_input_length.setdefault(len(window), []).append(descriptor_index)
        emitted_by_descriptor_index: dict[int, jnp.ndarray] = {}
        for descriptor_indices in descriptor_indices_by_input_length.values():
            clips = [
                jnp.take(gather_source, np.asarray(windows[descriptor_index]), axis=2)
                for descriptor_index in descriptor_indices
            ]
            stacked_latents = self.encode_composite_video(jnp.concatenate(clips, axis=0))
            # Chunk lengths are fixed (1, then ds each), so equal input lengths mean equal slot counts.
            num_slots = len(descriptors[descriptor_indices[0]].chunks)
            if stacked_latents.shape[2] != num_slots:
                raise ValueError(
                    f"VAE produced {stacked_latents.shape[2]} latent slots for a {num_slots}-chunk descriptor "
                    f"window; the chunk partition does not match the VAE's temporal mapping."
                )
            for position_in_stack, descriptor_index in enumerate(descriptor_indices):
                descriptor_latents = stacked_latents[
                    position_in_stack * batch_size : (position_in_stack + 1) * batch_size
                ]
                emitted_by_descriptor_index[descriptor_index] = jnp.take(
                    descriptor_latents, np.asarray(descriptors[descriptor_index].emitted_slots), axis=2
                )
        return jnp.concatenate([emitted_by_descriptor_index[index] for index in range(len(descriptors))], axis=2)

    def encode_obs_latents(self, obs_video: jnp.ndarray) -> jnp.ndarray:
        """Encode `observation_video` `[B, 3, N_hist, H, W]` into the obs-token latents `[B, C, num_obs_latents, ...]`.

        Follows `config.obs_latent_descriptors`; with the default descriptor this is the
        single-frame encode. The next-state observation at s' uses the same descriptors, so
        the `next_observation_video` view must carry the same frame layout.
        """
        _latents.check_obs_video_matches_history(self.config, obs_video)
        layout = self.config.latent_layout
        return self._encode_latents_per_descriptor(layout.obs_descriptors, obs_video, layout.obs_descriptor_windows)

    def _encode_video_latents_from_descriptors(self, obs_video: jnp.ndarray, pred_video: jnp.ndarray) -> jnp.ndarray:
        """Encode the prediction targets per `config.pred_latent_descriptors` → `[B, C, num_pred_latents, ...]`.

        The gather source concatenates the observation tensor (history offsets) with the
        prediction tensor (future offsets snapped onto the grid), so context chunks can
        reach into real history without duplicating loaded frames.
        """
        layout = self.config.latent_layout
        assert layout.pred_descriptors is not None
        assert layout.pred_descriptor_windows is not None
        _latents.check_obs_video_matches_history(self.config, obs_video)
        if pred_video.shape[2] != self.config.pred_num_frames:
            raise ValueError(
                f"prediction_video carries {pred_video.shape[2]} frames, expected pred_num_frames="
                f"{self.config.pred_num_frames}."
            )
        combined = jnp.concatenate([obs_video, pred_video], axis=2)
        return self._encode_latents_per_descriptor(layout.pred_descriptors, combined, layout.pred_descriptor_windows)

    def encode_obs_and_prediction_latents(
        self,
        obs_video: at.Float[at.Array, "*b 3 observation_frames height width"],
        pred_video: at.Float[at.Array, "*b 3 prediction_frames height width"],
    ) -> tuple[
        at.Float[at.Array, "*b latent_channels observation_latent_frames latent_height latent_width"],
        at.Float[at.Array, "*b latent_channels prediction_latent_frames latent_height latent_width"],
    ]:
        """`encode_obs_and_prediction_latents` through this model's VAE."""
        return _latents.encode_obs_and_prediction_latents(
            self.config, self.encode_composite_video, obs_video, pred_video
        )

    def encode_video_latents(self, obs_video: jnp.ndarray, pred_video: jnp.ndarray) -> jnp.ndarray:
        """Encode `prediction_video` into the flow-matching target latents `[B, C, T_lat, H_lat, W_lat]`.

        `obs_video` is the full loaded observation tensor. With `pred_latent_descriptors` the
        descriptors decide the encode; otherwise the anchor frame and the prediction frames are
        encoded in one causal call. This method returns only prediction latents; observation conditioning is
        encoded separately or obtained from `encode_obs_and_prediction_latents`.
        """
        if self.config.pred_latent_descriptors is not None:
            return self._encode_video_latents_from_descriptors(obs_video, pred_video)
        _, video_latents = self._encode_observation_and_prediction_video(_latents.anchor_frame(obs_video), pred_video)
        return video_latents

    def dataset_prediction_latents(
        self, transition: _value_fn.Transition, inputs: ObservationConditioning
    ) -> at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]:
        """Clean latents of the dataset future frames.

        Precomputed `transition.video_latents` when the batch carries them, else the prediction
        latents of the shared observation+prediction encode, else a fresh encode of
        `prediction_video` through `encode_video_latents`.
        """
        if transition.video_latents is not None:
            return self.validated_stored_video_latents(transition.video_latents)
        if inputs.prediction_latents is not None:
            return inputs.prediction_latents
        assert transition.prediction_video is not None, (
            "The dataset future requires Transition.prediction_video or Transition.video_latents."
        )
        obs_video = jnp.asarray(transition.observation_video, dtype=self.dtype)
        pred_video = jnp.asarray(transition.prediction_video, dtype=self.dtype)
        return self.encode_video_latents(obs_video, pred_video)

    def validated_stored_video_latents(self, stored_latents: jnp.ndarray) -> jnp.ndarray:
        """Precomputed prediction latents, which only latent-queue bundles (`external_video_latents`) supply."""
        if not self.config.external_video_latents:
            raise ValueError("The batch carries precomputed video_latents, but external_video_latents is off.")
        return jnp.asarray(stored_latents, dtype=self.dtype)

    @_mesh.with_maxdiffusion_axis_rules
    def encode_prediction_video_latents(
        self, observation_video: jnp.ndarray, prediction_video: jnp.ndarray
    ) -> jnp.ndarray:
        """VAE-encode dataset future frames into the clean timestep-0 video-token latents.

        The public form of the encode the `dataset_t0` conditioning mode runs at train time, for
        callers that must supply `future_video_latents` explicitly — notably the held-out
        action-generation diagnostic, which teacher-forces the dataset futures rather than
        generating them. Deterministic (draws no rng) and routed through `encode_video_latents`,
        whose latents equal those `dataset_prediction_latents` feeds the experts at train time
        (the shared observation+prediction encode yields the same prediction latents), so the
        diagnostic conditions on exactly what training saw.

        Returns `[B, C, T_lat_pred, H_lat, W_lat]` with `T_lat_pred = config.num_video_latent_frames`.
        """
        obs_video = jnp.asarray(observation_video, dtype=self.dtype)
        pred_video = jnp.asarray(prediction_video, dtype=self.dtype)
        return self.encode_video_latents(obs_video, pred_video)

    def sample_tmax_noise_latents(self, rng: at.KeyArrayLike, obs_latents: jnp.ndarray) -> jnp.ndarray:
        """Gaussian noise in the video-latent shape for the `noise_tmax` conditioning mode.

        Spatial dims (channels, height, width) come from the encoded obs latents so the
        VAE spatial-downsample factor is never hardcoded.
        """
        batch_size, latent_channels, _obs_t_lat, h_lat, w_lat = obs_latents.shape
        t_lat = self.config.num_video_latent_frames
        return jax.random.normal(rng, (batch_size, latent_channels, t_lat, h_lat, w_lat), dtype=self.dtype)

    def expert_conditioning_latents(
        self,
        rng: at.KeyArrayLike,
        transition: _value_fn.Transition,
        inputs: ObservationConditioning,
        *,
        train: bool,
    ) -> tuple[
        at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"] | None,
        at.Float[at.Array, "*b"] | None,
        at.KeyArrayLike,
    ]:
        """Loss-time video-token latents + timesteps for the conditioning-mode ladder.

        Shared by the value and flow loss arms so both experts see the same contract:
        "none" passes no video tokens and draws no RNG (preserving the mode-"none" RNG
        stream byte-for-byte); "dataset_t0" conditions on `dataset_prediction_latents`, the same
        dataset-future latents the video branch diffuses, so the conditioning latents match what the
        warm-start backbone was trained under (origin-agnostic — inference supplies externally
        generated latents instead). That path is RNG-free and yields clean futures at t=0 unless
        `train=True` and `expert_video_conditioning_noise_probability > 0`, in which case each
        example is independently kept clean or forward-noised at a timestep drawn from the video
        training scheduler (`train_scheduler`), advancing the rng; the separately encoded
        observation stream always stays clean. "noise_tmax" samples pure-noise latents at the
        scheduler's t_max. Returns `(video_latents, timesteps, rng)` with the possibly advanced rng.
        """
        mode = self.config.expert_video_conditioning
        if mode == "none":
            return None, None, rng
        if mode == "dataset_t0":
            video_latents = self.dataset_prediction_latents(transition, inputs)
            timesteps = jnp.zeros((inputs.batch_size,), dtype=jnp.float32)
            noise_probability = self.config.expert_video_conditioning_noise_probability
            if train and noise_probability > 0.0:
                rng, selection_rng, timestep_rng, noise_rng = jax.random.split(rng, 4)
                use_noisy_future = jax.random.bernoulli(selection_rng, noise_probability, (inputs.batch_size,))
                sampled_timesteps = self.train_scheduler.sample_training_t(timestep_rng, inputs.batch_size)
                conditioning_noise = jax.random.normal(noise_rng, video_latents.shape, dtype=self.dtype)
                noisy_video_latents = self.train_scheduler.add_noise(
                    video_latents, conditioning_noise, sampled_timesteps
                )
                use_noisy_future_per_latent = use_noisy_future.reshape(
                    (inputs.batch_size,) + (1,) * (video_latents.ndim - 1)
                )
                video_latents = jnp.where(use_noisy_future_per_latent, noisy_video_latents, video_latents)
                timesteps = jnp.where(use_noisy_future, sampled_timesteps, timesteps)
            return video_latents, timesteps, rng
        if mode != "noise_tmax":
            raise ValueError(
                f"expert_video_conditioning={mode!r} has no separate conditioning video: under 'joint_denoising' the "
                "experts read the video loss's own forward."
            )
        rng, noise_rng = jax.random.split(rng)
        video_latents = self.sample_tmax_noise_latents(noise_rng, inputs.obs_latents)
        timesteps = jnp.full((inputs.batch_size,), self.train_scheduler.num_train_timesteps, dtype=self.dtype)
        return video_latents, timesteps, rng

    def decode_composite_latents(self, latents: jnp.ndarray, *, vae: Any | None = None) -> jnp.ndarray:
        """Decode latents `[B, C, T_lat, H_lat, W_lat]` → pixels `[B, 3, T_pixel, H, W]`.

        `vae` substitutes for `self.vae` (e.g. a reduced-precision decoder copy).
        """
        vae = self.vae if vae is None else vae
        if vae is None:
            raise ValueError("Decoding latents needs the VAE, which this model was built without (include_vae=False).")
        latents = _sharding.activation_sharding_constraint(latents)
        mean, std = _vae.channel_first_latent_stats(self._latent_stats)
        raw_latents = latents.astype(jnp.float32) * std + mean
        pixels = self.config.backbone.decode_latents(vae, jnp.transpose(raw_latents, (0, 2, 3, 4, 1)))
        return _sharding.activation_sharding_constraint(jnp.transpose(pixels, (0, 4, 1, 2, 3)))

    def _decode_behind_context_latents(self, context_latents: jnp.ndarray, video_latents: jnp.ndarray) -> jnp.ndarray:
        """One joint decode of `[context_latents, video_latents]`, returning only the predicted frames.

        Faithful when the context latents are a complete fresh-cache encode the prediction
        latents were produced behind (the anchor frame's single latent, or every observation
        latent when the pred descriptor continues the obs descriptor): the VAE is causal, so it
        would have produced the concatenation as one sequence. A complete encode's slot 0 covers
        one frame and each later slot covers `ds` frames; those leading context frames are
        sliced off.
        """
        joint_pixels = self.decode_composite_latents(jnp.concatenate([context_latents, video_latents], axis=2))
        num_context_frames = 1 + (context_latents.shape[2] - 1) * self.config.vae_temporal_downsample_factor
        return joint_pixels[:, :, num_context_frames:]

    @_mesh.with_maxdiffusion_axis_rules
    def vae_reconstruct_composite_video(self, video: jnp.ndarray) -> jnp.ndarray:
        """Encode then decode a composite video `[B, 3, T, H, W]` through the frozen VAE.

        Used for sanity-check logging: shows what the VAE's lossy latent round-trip
        does to the pixel frames the model is trained to predict. Always joint
        encode+decode — purely diagnostic of the VAE, scheme-agnostic.
        """
        latents = self.encode_composite_video(video)
        return self.decode_composite_latents(latents)

    def load_uncond_embeddings(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        """Load and cache an unconditional text embedding and its sibling token mask.

        Accepts `.npy` files holding `[seq, dim]` or `[1, seq, dim]`. The mask lives
        alongside the embedding at `{path with .npy replaced by}.mask.npy` (the same
        convention `text_embedding_lookup.py` requires for stored prompt embeddings).
        """
        emb_path = _download.maybe_download(path)
        cache_key = str(emb_path)
        if cache_key in _UNCOND_EMBEDDINGS_CACHE:
            return _UNCOND_EMBEDDINGS_CACHE[cache_key]
        embeddings = np.load(emb_path)
        if embeddings.ndim == 3 and embeddings.shape[0] == 1:
            embeddings = embeddings[0]
        if embeddings.ndim != 2:
            raise ValueError(
                f"Unconditional embeddings must have shape [seq, dim] or [1, seq, dim], got {embeddings.shape}"
            )
        embeddings = embeddings.astype(np.float32)

        mask_source = re.sub(r"\.npy$", ".mask.npy", path)
        mask_path = _download.maybe_download(mask_source)
        mask = np.load(mask_path).astype(bool).reshape(embeddings.shape[0])

        _UNCOND_EMBEDDINGS_CACHE[cache_key] = (embeddings, mask)
        return embeddings, mask

    def get_uncond_embeddings(self, *, batch_size: int) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Broadcast the configured unconditional embedding and its own mask over a batch.

        Loads from `config.backbone.uncond_text_embeddings_path`. Caller-provided
        `batch["negative_text_embeddings"]` (+ its own mask) always wins over this fallback.
        """
        if self.config.backbone.uncond_text_embeddings_path is None:
            raise ValueError(
                "No unconditional text embedding provided. "
                "Set backbone.uncond_text_embeddings_path in the model config or provide "
                "batch['negative_text_embeddings']."
            )
        uncond, uncond_mask = self.load_uncond_embeddings(self.config.backbone.uncond_text_embeddings_path)
        return (
            jnp.broadcast_to(jnp.asarray(uncond, dtype=jnp.float32)[None, :, :], (batch_size, *uncond.shape)),
            jnp.broadcast_to(jnp.asarray(uncond_mask)[None, :], (batch_size, uncond_mask.shape[0])),
        )

    # ------------------------------------------------------------------
    # Loss + generation
    # ------------------------------------------------------------------

    def camera_key_keep(
        self,
        camera_present: at.Bool[at.Array, "b 3"] | None,
        latents: at.Float[at.Array, "b latent_channels latent_frames latent_height latent_width"] | None,
    ) -> at.Bool[at.Array, "b latent_tokens"] | None:
        """Backbone key mask hiding the tokens of `latents` that show a camera `camera_present`
        (`Transition.camera_present`) marks absent. None with `mask_absent_cameras` off or without latents."""
        if not self.config.mask_absent_cameras or latents is None:
            return None
        if camera_present is None:
            raise ValueError("mask_absent_cameras needs the samples' camera_present from the data pipeline.")
        _, _, num_frames, height, width = latents.shape
        return camera_token_keep(camera_present, self.config.camera_tile_layout, num_frames, height, width)

    def present_camera_cells(
        self,
        camera_present: at.Bool[at.Array, "b 3"] | None,
        latents: at.Float[at.Array, "b latent_channels latent_frames latent_height latent_width"],
    ) -> at.Bool[at.Array, "b latent_height latent_width"] | None:
        """Which latent cells show a present camera, for the video loss; None with `mask_absent_cameras` off."""
        if not self.config.mask_absent_cameras:
            return None
        if camera_present is None:
            raise ValueError("mask_absent_cameras needs the samples' camera_present from the data pipeline.")
        _, _, _, height, width = latents.shape
        slots = camera_tile_slots(self.config.camera_tile_layout, height, width)
        return jnp.asarray(camera_present, dtype=bool)[:, slots]

    def prepare_observation_conditioning(self, transition: _value_fn.Transition) -> ObservationConditioning:
        obs_latents = jnp.asarray(transition.observation_latents, dtype=self.dtype)
        text_emb = jnp.asarray(transition.observation.text_embeddings, dtype=self.dtype)
        text_mask = jnp.asarray(transition.observation.text_embeddings_mask)
        latent_text_masks = transition.observation.latent_text_masks
        latent_text_slots = transition.observation.latent_text_slots
        return ObservationConditioning(
            text_emb=text_emb,
            text_mask=text_mask,
            proprio=self.backbone_proprio(transition.observation.state),
            batch_size=obs_latents.shape[0],
            obs_latents=obs_latents,
            expert_proprio=self.expert_proprio(transition.observation.state, arm_present=transition.arm_present),
            flow_proprio_entries=self._flow_expert_proprio_entries(
                transition.observation.state,
                state_history=transition.observation.state_history,
                state_history_is_pad=transition.observation.state_history_is_pad,
                arm_present=transition.arm_present,
            ),
            latent_text_masks=None if latent_text_masks is None else jnp.asarray(latent_text_masks, dtype=jnp.bool_),
            latent_text_slots=None if latent_text_slots is None else jnp.asarray(latent_text_slots, dtype=jnp.int32),
        )

    def build_video_action_eligibility_mask(
        self,
        fps: at.Float[at.Array, "*b"],
        video_latents_shape: tuple[int, ...],
        *,
        conditioning_durations_seconds: at.Float[at.Array, "*b"] | None = None,
    ) -> at.Float[at.Array, "*b video_tokens"]:
        """Build the `[B, N_video]` float mask for video → action attention: 1 where a video
        token's latent covers a frame within the action window (inclusive). The window spans the
        video-conditioning action sequence at `fps` unless `conditioning_durations_seconds` supplies
        a per-sample duration. Caller is responsible for gating on `config.video_conditions_on_actions`.

        The window ends `n / fps` after the current frame, `n` being the number of conditioning action steps. The
        backbone places the last step's token at `n / backbone.action_steps_per_second` in RoPE time, so the two agree
        only when the sample's fps equals the backbone's action rate.
        """
        p_t, p_h, p_w = self.backbone.patch_size
        # video_latents_shape: [B, C, T_lat, H_lat, W_lat]
        h_lat, w_lat = video_latents_shape[3], video_latents_shape[4]
        h_patch = (h_lat + p_h - 1) // p_h
        w_patch = (w_lat + p_w - 1) // p_w
        if conditioning_durations_seconds is None:
            action_window_seconds = jnp.float32(self.config.num_video_conditioning_action_steps) / fps.astype(
                jnp.float32
            )
        else:
            action_window_seconds = conditioning_durations_seconds
        return _latents.video_action_eligibility_mask(
            action_window_seconds,
            covered_offsets_per_latent=self.config.video_latent_covered_offsets,
            patch_t=p_t,
            h_patch=h_patch,
            w_patch=w_patch,
        )

    def build_video_action_conditioning_masks(
        self,
        fps: at.Float[at.Array, "*b"],
        video_latents_shape: tuple[int, ...],
        conditioning_durations_seconds: at.Float[at.Array, "*b"],
    ) -> tuple[at.Float[at.Array, "*b video_tokens"], at.Bool[at.Array, "*b action_tokens"]]:
        """Mask action and video tokens beyond each sample's conditioning duration.

        Returns `(eligibility_mask, token_mask)`. Each sample keeps the leading
        `round(duration / longest configured duration * video_conditioning_action_horizon)` action
        tokens, so the longest duration keeps the whole sequence. Video tokens are eligible up to
        the duration, capped at the time the kept tokens span at the sample's `fps`.
        """
        assert self.config.video_conditioning_action_horizon is not None
        max_duration = jnp.max(jnp.asarray(self.config.video_action_conditioning_durations_seconds, dtype=jnp.float32))
        num_valid_action_tokens = jnp.rint(
            conditioning_durations_seconds / max_duration * self.config.video_conditioning_action_horizon
        ).astype(jnp.int32)
        token_mask = (
            jnp.arange(self.config.video_conditioning_action_horizon)[None, :] < num_valid_action_tokens[:, None]
        )
        covered_seconds = jnp.minimum(conditioning_durations_seconds, num_valid_action_tokens.astype(jnp.float32) / fps)
        eligibility_mask = self.build_video_action_eligibility_mask(
            fps, video_latents_shape, conditioning_durations_seconds=covered_seconds
        )
        return eligibility_mask, token_mask

    def backbone_proprio(
        self, state: at.Float[at.Array, "*b state_dim"] | None
    ) -> at.Float[at.Array, "*b proprio_dim"] | None:
        """The backbone's proprio input: the full state under `proprio_dim`, the two gripper dims
        under `video_gripper_conditioning`, `None` when neither is set."""
        if self.config.backbone_proprio_dim is None:
            return None
        if state is None:
            raise ValueError("The backbone is proprio-conditioned, so the batch must carry `state`.")
        state = jnp.asarray(state, dtype=self.dtype)
        if not self.config.video_gripper_conditioning:
            return state
        if self.config.state_gripper_dims is not None:
            if state.ndim != 2 or state.shape[-1] != self.config.state_dim:
                raise ValueError(
                    f"video_gripper_conditioning reads the grippers {self.config.state_gripper_dims} of a batched "
                    f"{self.config.state_dim}D state, got shape {state.shape}."
                )
            return state[:, list(self.config.state_gripper_dims)]
        if state.ndim != 2 or state.shape[-1] != _config.UNIFIED_STATE_DIM:
            raise ValueError(
                f"video_gripper_conditioning requires a batched unified {_config.UNIFIED_STATE_DIM}D state."
            )
        return state[:, _config.UNIFIED_STATE_GRIPPER_SLICE]

    def present_arm_action_keep(self, arm_present: at.Bool[at.Array, "b 2"] | None) -> at.Bool[at.Array, "b 20"] | None:
        """`absent_arm_action_keep(arm_present)` under `mask_absent_arms`; None with the flag off or without
        `arm_present` (both arms present)."""
        if not self.config.mask_absent_arms or arm_present is None:
            return None
        return absent_arm_action_keep(arm_present)

    def expert_proprio(
        self,
        state: at.Float[at.Array, "*b state_dim"] | None,
        *,
        arm_present: at.Bool[at.Array, "*b 2"] | None = None,
    ) -> at.Float[at.Array, "*b expert_proprio_dim"] | None:
        """The experts' own vector proprio, read from the unified 16D state.

        The two gripper dims, then the enabled arm-pose features (`_expert_arm_pose_features`, which zeroes the
        features of the arms `arm_present` marks absent under `mask_absent_arms`). Feeds the flow expert's input,
        through `_flow_expert_proprio_entries`, and the backbone's `value_expert_proprio`; `None` when the experts take
        no vector proprio (`JointVideoModelConfig.expert_proprio_dim`). A state history never enters it: the flow
        expert reads that through its prefix tokens, and a value expert reads no history.
        """
        if self.config.expert_proprio_dim is None:
            return None
        if state is None:
            raise ValueError("The experts' vector proprio is read from the state, which was not given.")
        if self.config.expert_state_proprio_dim is not None:
            if state.ndim != 2 or state.shape[-1] != self.config.expert_state_proprio_dim:
                raise ValueError(
                    f"expert_state_proprio_dim={self.config.expert_state_proprio_dim} reads a batched state of that "
                    f"width, got shape {state.shape}."
                )
            proprio = jnp.asarray(state, dtype=self.dtype)
            hidden = list(self.config.expert_state_proprio_hidden_dims)
            if hidden:
                proprio = proprio.at[:, hidden].set(0)
            return proprio
        if state.ndim != 2 or state.shape[-1] != _config.UNIFIED_STATE_DIM:
            raise ValueError(
                f"action_gripper_conditioning requires a batched unified {_config.UNIFIED_STATE_DIM}D state."
            )
        features = [state[:, _config.UNIFIED_STATE_GRIPPER_SLICE]]
        if self.config.expert_projected_gravity_conditioning or self.config.expert_relative_gripper_pose_conditioning:
            projected_gravity, relative_gripper_pose = _expert_arm_pose_features(
                state, arm_present if self.config.mask_absent_arms else None
            )
            if self.config.expert_projected_gravity_conditioning:
                features.append(projected_gravity)
            if self.config.expert_relative_gripper_pose_conditioning:
                features.append(relative_gripper_pose)
        return jnp.concatenate([jnp.asarray(feature, dtype=self.dtype) for feature in features], axis=-1)

    def _expert_history_inputs(
        self,
        *,
        state: at.Float[at.Array, "b state_dim"] | None,
        state_history: at.Float[at.Array, "b lags state_dim"] | None,
        state_history_is_pad: at.Bool[at.Array, "b lags"] | None,
        action_history: at.Float[at.Array, "b history_steps action_dim"] | None,
        action_history_is_pad: at.Bool[at.Array, "b history_steps"] | None,
        arm_present: at.Bool[at.Array, "b 2"] | None = None,
    ) -> dict[str, jnp.ndarray]:
        """Every proprio and history entry of the flow expert's input, built in one place from one observation's rows.

        The proprio entries come from `_flow_expert_proprio_entries` and the clean-prefix entries of the action
        history from `action_history_entries`; each part is empty when the flow expert reads none of its kind. Every
        entry has the batch as its leading axis, so a caller subsets, repeats or doubles the whole dict with one
        tree-map. The adapters `expert_history_inputs_from_transition` and `expert_history_inputs_from_batch` feed
        it from the typed and the dict forms of an observation.
        """
        return {
            **self._flow_expert_proprio_entries(
                state,
                state_history=state_history,
                state_history_is_pad=state_history_is_pad,
                arm_present=arm_present,
            ),
            **self.action_history_entries(action_history, action_history_is_pad),
        }

    def expert_history_inputs_from_transition(self, transition: _value_fn.Transition) -> dict[str, jnp.ndarray]:
        """`_expert_history_inputs` of a transition's observation."""
        observation = transition.observation
        assert observation is not None, "The transition has no observation to read the history of."
        return self._expert_history_inputs(
            state=observation.state,
            state_history=observation.state_history,
            state_history_is_pad=observation.state_history_is_pad,
            action_history=transition.action_history,
            action_history_is_pad=transition.action_history_is_pad,
            arm_present=transition.arm_present,
        )

    def expert_history_inputs_from_batch(
        self, batch: dict[str, Any], *, max_rows: int | None = None
    ) -> dict[str, jnp.ndarray]:
        """`_expert_history_inputs` of the first `max_rows` rows of a dict batch (all rows when None).

        The batch carries `state` when the experts read their own proprio or a state history; `state_history` and
        `state_history_is_pad` when the flow expert reads a state history; `action_history` and
        `action_history_is_pad` when it reads an action history; and `arm_present`, which marks the absent arms under
        `mask_absent_arms`.
        """
        rows = slice(None, max_rows)

        def first_rows(key: str, **kwargs: Any) -> jnp.ndarray | None:
            return None if batch.get(key) is None else jnp.asarray(batch[key], **kwargs)[rows]

        reads_state = self.config.expert_history.state is not None or self.config.expert_proprio_dim is not None
        return self._expert_history_inputs(
            state=jnp.asarray(batch["state"])[rows] if reads_state else None,
            state_history=first_rows("state_history"),
            state_history_is_pad=first_rows("state_history_is_pad"),
            action_history=first_rows("action_history"),
            action_history_is_pad=first_rows("action_history_is_pad"),
            arm_present=first_rows("arm_present", dtype=bool),
        )

    def _flow_expert_proprio_entries(
        self,
        state: at.Float[at.Array, "b state_dim"] | None,
        *,
        state_history: at.Float[at.Array, "b lags state_dim"] | None,
        state_history_is_pad: at.Bool[at.Array, "b lags"] | None,
        arm_present: at.Bool[at.Array, "b 2"] | None = None,
    ) -> dict[str, jnp.ndarray]:
        """The proprio entries of the flow expert's input.

        A flow expert with a state-history prefix reads its proprio only through its prefix tokens
        (`_state_history_entries`). Otherwise it reads the experts' vector proprio (`expert_proprio`) under
        `expert_proprio`, when the model has one.
        """
        if self.config.expert_history.state is not None:
            if state is None:
                raise ValueError("expert_history.state reads the state, which was not given.")
            return self._state_history_entries(state, state_history, state_history_is_pad)
        expert_proprio = self.expert_proprio(state, arm_present=arm_present)
        return {} if expert_proprio is None else {"expert_proprio": expert_proprio}

    def _state_history_entries(
        self,
        state: at.Float[at.Array, "b state_dim"],
        state_history: at.Float[at.Array, "b lags state_dim"] | None,
        state_history_is_pad: at.Bool[at.Array, "b lags"] | None,
    ) -> dict[str, jnp.ndarray]:
        """The prefix entries of a flow expert that reads a state history.

        The UMI relative features of the state and its history, scaled by the frozen statistics, are split into the
        current-step features (`proprio_prefix_current`, `[b, 20]`) and one row per history lag
        (`proprio_prefix_lags`, `[b, lags, layout.lag_dim]`, in the row order of the state history's layout), each of
        which becomes a clean token of the expert's prefix. They stay float32: the experts' encoder reads them at full
        precision, so they skip the cast to the model dtype. `proprio_prefix_lags_is_pad` is `state_history_is_pad`,
        which marks the lags that precede the episode start so that the expert hides them. The state-history contract
        carries that mask, so an input without it is refused rather than read as repeated first frames.
        """
        state_history_spec = self.config.expert_history.state
        assert state_history_spec is not None, "_state_history_entries requires expert_history.state."
        lag_seconds = state_history_spec.lag_seconds
        if state.ndim != 2 or state.shape[-1] != _config.UNIFIED_STATE_DIM:
            raise ValueError(f"expert_history.state requires a batched unified {_config.UNIFIED_STATE_DIM}D state.")
        if state_history is None:
            raise ValueError(
                "expert_history.state needs the state history of this observation, which this input does not carry."
            )
        expected_shape = (state.shape[0], len(lag_seconds), _config.UNIFIED_STATE_DIM)
        if tuple(state_history.shape) != expected_shape:
            raise ValueError(f"state_history must have shape {expected_shape}, got {tuple(state_history.shape)}.")
        if state_history_is_pad is None:
            raise ValueError(
                "expert_history.state needs state_history_is_pad, which marks the lags that precede "
                "the episode start; this batch has none. The state-history contract carries it."
            )
        expected_pad_shape = (state.shape[0], len(lag_seconds))
        if tuple(state_history_is_pad.shape) != expected_pad_shape:
            raise ValueError(
                f"state_history_is_pad must have shape {expected_pad_shape} (batch, lags), got "
                f"{tuple(state_history_is_pad.shape)}."
            )
        layout = state_history_spec.layout
        statistics = _umi_proprio.load_expert_umi_proprio_statistics(state_history_spec.scaling_path, layout=layout)
        center, scale = _umi_proprio.expert_umi_proprio_scaling(statistics.q01, statistics.q99, layout)
        scaled = _umi_proprio.scale_expert_umi_proprio_features(
            _umi_proprio.flat_expert_umi_proprio_features(state, state_history, layout), center, scale
        )
        current, lags = layout.unflatten(scaled)
        if state_history_spec.hide_grippers:
            current, lags = layout.without_grippers(current, lags)
        return {
            "proprio_prefix_current": current,
            "proprio_prefix_lags": lags,
            "proprio_prefix_lags_is_pad": state_history_is_pad,
        }

    def action_history_entries(
        self,
        action_history: at.Float[at.Array, "*b history_steps action_dim"] | None,
        action_history_is_pad: at.Bool[at.Array, "*b history_steps"] | None,
    ) -> dict[str, jnp.ndarray]:
        """The flow expert's clean-prefix entries (`clean_prefix`, `clean_prefix_is_pad`) built from an action history.

        Empty for a flow expert that reads no history. Raises when an expert that reads one gets none, when one that
        reads none gets one, when only one of the two arrays is given, or when the history has the wrong length.
        """
        if (action_history is None) != (action_history_is_pad is None):
            raise ValueError("action_history and action_history_is_pad must be given together.")
        if not self._flow_expert_history_steps:
            if action_history is not None:
                raise ValueError(
                    "An action history was given, but the flow expert reads none (no expert_history.action)."
                )
            return {}
        if action_history is None or action_history_is_pad is None:
            raise ValueError(
                f"The flow expert reads {self._flow_expert_history_steps} action-history steps, so the batch must "
                "carry action_history and action_history_is_pad (set the data config's action_history_steps)."
            )
        if action_history.shape[1] != self._flow_expert_history_steps:
            raise ValueError(
                f"action_history has {action_history.shape[1]} steps, but the flow expert reads "
                f"{self._flow_expert_history_steps}."
            )
        return {
            "clean_prefix": jnp.asarray(action_history, dtype=self.dtype),
            "clean_prefix_is_pad": jnp.asarray(action_history_is_pad, dtype=jnp.bool_),
        }

    @_mesh.with_maxdiffusion_axis_rules
    def build_pdd_teacher_backbone(self) -> nnx.Module:
        """A fresh backbone shaped like this model's, as the frozen PDD teacher: bfloat16 weights and no recompute,
        since it only runs forward. Its weights come from `config.pdd.teacher_params_path`, loaded by the trainer."""
        return _distillation.build_pdd_teacher_backbone(self)

    @_mesh.with_maxdiffusion_axis_rules
    def compute_pdd_loss(
        self,
        transition: _value_fn.Transition,
        *,
        teacher: nnx.Module,
        step: at.Int[at.ArrayLike, ""],
        rng: at.KeyArrayLike,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        """Per-sample PDD loss of one training step (see `joint/pdd.py`).

        Every row of the step starts its block at grid index `(step % num_phases) * min_block_intervals`. Each row
        draws fresh noise and walks to that start with no-gradient student blocks of `min_block_intervals`
        intervals, takes one student forward there, and regresses a uniformly drawn head `k` of the block onto the
        teacher's guided Euler velocity at the state the student's heads reach at interval `k`. The loss averages
        over the cells of present cameras, like the video loss. `teacher` is the frozen teacher backbone.
        """
        return _distillation.compute_pdd_loss(
            self,
            transition,
            teacher=teacher,
            step=step,
            rng=rng,
        )

    @_mesh.with_maxdiffusion_axis_rules
    def compute_loss(
        self,
        transition: _value_fn.Transition,
        *,
        train: bool = False,
        rng: at.KeyArrayLike,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        """Compute the joint loss: video flow + (optional) Q-value + (optional) BC flow.

        Under `action_flow_batch_size` the BC flow trains on that many evenly spaced samples of the batch, reading a
        conditioning video of their own inside the video forward; its mean loss is added to every sample's video
        loss, so the mean of the result is the sum of the two weighted mean losses.

        The three branches are independently gated (any combination is valid under MoT): video
        iff a video target is present, value iff a value head exists AND `value_loss_weight > 0`,
        flow iff `predict_actions` and `flow_loss_weight > 0`. To avoid recomputing the obs
        backbone, the value + flow experts ride the SAME online `self.backbone(...)` forward as
        the video branch whenever both are active; a value-only forward (no video target) always
        folds the flow expert in too. A flow-only BC config runs only the flow forward, optionally
        conditioned on the ladder's video-token slot (`expert_video_conditioning`).

        Under `joint_expert_pass="separate"` the video branch runs alone and the experts run in
        their own expert-only forward, exactly as in a config without a video loss. `rng` splits
        once: the first half is the stream a video-only config draws from that key, the second
        the stream an expert-only config draws from it.
        """
        return _losses.compute_loss(
            self,
            transition,
            train=train,
            rng=rng,
        )

    @_mesh.with_maxdiffusion_axis_rules
    def generate_latents(
        self,
        batch: dict[str, Any],
        *,
        rng: at.KeyArrayLike,
        max_videos: int,
        classifier_free_guidance_scale: float | None = None,
        zero_action_guidance_scale: float | None = None,
        num_inference_steps_override: int | None = None,
        action_conditioning_duration_seconds: float | None = None,
        cache_observation_conditioning: bool = False,
        identical_observation_group_size: int = 1,
        serving_cache: ServingObservationCache | None = None,
        placeholder_gt_latents: bool = False,
        initial_noise: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"] | None = None,
    ) -> _video_base.GenerateLatentsOutput:
        """Sampling in flow-sigma space with the backbone's `validation_solver`. VAE-encodes the raw observation once.

        `serving_cache` (from `prepare_serving_cache`, on the observations whose groups of
        `identical_observation_group_size` rows make up the batch, in order) supplies the observation
        latents and the observation K/V instead of computing them here, so this call runs no VAE
        encode at all; requires `cache_observation_conditioning=True`.

        Returns latents only. Decoding is handled by `latents_to_videos_uint8` /
        the caller's JIT'd decoder.

        `classifier_free_guidance_scale` defaults to `self.config.classifier_free_guidance_scale`. `num_inference_steps_override`
        defaults to `self.config.backbone.validation_num_steps`. `action_conditioning_duration_seconds`
        selects the visible prefix of a mixed-duration action-conditioning window, from 0.0
        (conditioning only on the observation and instruction) up to the longest trained
        duration, which None selects. A model that conditions video on its whole action window
        (no `video_action_conditioning_durations_seconds`) rejects any value; one whose video does
        not condition on actions ignores it, except that cached generation rejects a nonzero one.

        Per-latent prompts (`latent_text_masks` and `latent_text_slots` in the batch, as the prompt lookup packs
        them) condition the guided and zero-action branches latent by latent; the unconditional branch gives every
        latent the negative prompt, as a dropped prompt does in training. Each row packs its prompts on its own
        (`LatentTextSlots.per_sample`), since a sampling step's rows need not fill the backbone's training groups.
        Without them every latent reads the prompt selected by `text_embeddings_mask`.

        `zero_action_guidance_scale` (default `self.config.zero_action_guidance_scale`) pushes
        the prediction away from an auxiliary branch that sees a full window of zero-valued
        actions. It is only valid when `action_conditioning_duration_seconds` is zero.

        `cache_observation_conditioning=True` precomputes the main-backbone observation/text K/V
        (with the backbone's proprio token, when it has one) once and reuses it every step;
        supported with the joint VAE scheme, `proprio_dim=None` (gripper conditioning in either
        `video_gripper_conditioning_mode` is fine), no video action conditioning, and no zero-action
        guidance.
        `identical_observation_group_size=g` declares that each run of `g` consecutive rows shares
        one observation and state, so the VAE encode (and, with caching, the observation K/V) is computed
        once per group and repeated; requires `num_videos % g == 0`.

        The ground-truth video latents (`gt_latents`, whose shape seeds the sampler's noise) come from
        whichever of two batch keys is present: `'video_latents'` (latents a latent-queue bundle
        carries), else `'prediction_video'` (raw ground-truth pixels), VAE-encoded on-device via
        `encode_video_latents`. With `placeholder_gt_latents=True`
        (generation with no ground-truth future, as serving does) the batch must carry neither key, and
        `gt_latents` is zeros of the sampled shape.

        `initial_noise`, of that sampled latent shape, replaces the noise drawn from `rng`, so rows given the
        same noise start from the same latents.

        With `backbone.validation_solver == "pdd"` the student samples one unguided branch per block
        (`classifier_free_guidance_scale` and `zero_action_guidance_scale` both 0.0), each block's pass running only
        the video tokens against the observation cache, so `cache_observation_conditioning` must be on.
        """
        return _video_sampling.generate_latents(
            self,
            batch,
            rng=rng,
            max_videos=max_videos,
            classifier_free_guidance_scale=classifier_free_guidance_scale,
            zero_action_guidance_scale=zero_action_guidance_scale,
            num_inference_steps_override=num_inference_steps_override,
            action_conditioning_duration_seconds=action_conditioning_duration_seconds,
            cache_observation_conditioning=cache_observation_conditioning,
            identical_observation_group_size=identical_observation_group_size,
            serving_cache=serving_cache,
            placeholder_gt_latents=placeholder_gt_latents,
            initial_noise=initial_noise,
        )

    @_mesh.with_maxdiffusion_axis_rules
    def sample_video_and_actions(
        self,
        batch: dict[str, Any],
        *,
        rng: at.KeyArrayLike,
        num_video_steps: int | None = None,
        num_action_steps: int | None = None,
        classifier_free_guidance_scale: float | None = None,
    ) -> VideoAndActionSamples:
        """Denoise future video and an action chunk together, one backbone forward per step
        (`expert_video_conditioning='joint_denoising'`).

        Each step runs the forward the model trained on: the future latents at the video's current noise level and
        the flow expert's actions at theirs, the expert reading that noisy future at every layer. The video follows
        the backbone's Euler sigmas over `num_video_steps` (default `backbone.validation_num_steps`) and the actions
        the flow scheduler's over `num_action_steps` (default `flow_validation_num_steps`). The two schedules share
        `max(num_video_steps, num_action_steps)` forwards: the stream with fewer steps takes them evenly spread and
        holds its latents and noise level in between, and both streams update from the same forward's velocities.

        Text guidance (`classifier_free_guidance_scale`, default `config.classifier_free_guidance_scale`) applies to
        the video only: the unconditional rows ride the same forward, and the actions take the conditional rows'
        velocity. The batch carries `observation_video`, `text_embeddings`, `text_embeddings_mask` (the experts'
        prompt, as in training), per-latent prompts when the model uses them, `state` when the model reads
        proprio, `action_history` with `action_history_is_pad` when the flow expert reads an action history, and
        `arm_present` / `camera_present` when the model masks absent arms (`mask_absent_arms`) / cameras
        (`mask_absent_cameras`).
        """
        return _video_sampling.sample_video_and_actions(
            self,
            batch,
            rng=rng,
            num_video_steps=num_video_steps,
            num_action_steps=num_action_steps,
            classifier_free_guidance_scale=classifier_free_guidance_scale,
        )

    @_mesh.with_maxdiffusion_axis_rules
    def generate_future_latents(
        self,
        observation: _model.Observation,
        *,
        rng: at.KeyArrayLike,
        classifier_free_guidance_scale: float | None = None,
        num_inference_steps_override: int | None = None,
        cache_observation_conditioning: bool | None = None,
        identical_observation_group_size: int = 1,
        serving_cache: ServingObservationCache | None = None,
        camera_present: at.Bool[at.Array, "*b 3"] | None = None,
    ) -> at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]:
        """Generate clean future video latents from a serving observation.

        `serving_cache` (see `prepare_serving_cache`) makes this call free of VAE encodes and of the
        observation backbone pass; `observation` must then repeat each cached observation over one
        group of `identical_observation_group_size` rows, in the cache's order. Repeat the same
        `camera_present` rows as well when masking absent cameras.

        `cache_observation_conditioning=None` caches whenever the model supports it
        (`supports_cached_video_generation`): the observation and text conditioning are then run
        through the backbone once, and only the video tokens per denoising step.

        Serving uses the same typed `Observation` as `sample_actions` and `compute_value`.
        It requires `observation_video`, `text_embeddings` and `text_embeddings_mask`.
        When present, `state`, `negative_text_embeddings` and `negative_text_embeddings_mask` pass through unchanged.

        Batch-in/batch-out: this method does not replicate rows for best-of-N sampling. The
        caller replicates the observation N-wide and passes one rng before calling, matching the
        best-of-N pattern used for action sampling; the noise this method draws is i.i.d. per
        row, so N replicated rows still get N independent futures.

        Synthesizes zero-valued actions and future-video placeholders for `generate_latents`.
        The future placeholders determine the sampling shape; their returned ground-truth latents
        are discarded. A serving cache bypasses their VAE encode.

        For mixed-duration video models, generation explicitly selects the zero-duration
        branch. The synthesized action window is therefore fully masked and the future is
        conditioned only on the observation and instruction.

        `cache_observation_conditioning` and `identical_observation_group_size` are forwarded to
        `generate_latents`.

        Returns clean future latents suitable for the action and value experts' `future_video_latents`.
        """
        return _video_sampling.generate_future_latents(
            self,
            observation,
            rng=rng,
            classifier_free_guidance_scale=classifier_free_guidance_scale,
            num_inference_steps_override=num_inference_steps_override,
            cache_observation_conditioning=cache_observation_conditioning,
            identical_observation_group_size=identical_observation_group_size,
            serving_cache=serving_cache,
            camera_present=camera_present,
        )

    def serving_generation_batch(self, observation: _model.Observation) -> dict[str, Any]:
        """The `generate_latents` batch a serving observation maps to, with zero actions and no future.

        Carries the observation video, text conditioning (and negatives, and the proprio state when the
        backbone takes one) plus zero-valued `actions` and, for a model with a video-conditioning action
        window, zero `video_conditioning_actions`. The ground-truth future is left out: serving calls pass
        `placeholder_gt_latents=True`.
        """
        if observation.observation_video is None:
            raise ValueError("Expected observation.observation_video.")
        if observation.text_embeddings is None:
            raise ValueError("Expected observation.text_embeddings.")
        if observation.text_embeddings_mask is None:
            raise ValueError("Expected observation.text_embeddings_mask.")
        obs_video = jnp.asarray(observation.observation_video, dtype=self.dtype)
        batch_size = obs_video.shape[0]

        generation_batch: dict[str, Any] = {
            "observation_video": obs_video,
            "text_embeddings": jnp.asarray(observation.text_embeddings, dtype=jnp.float32),
            "text_embeddings_mask": jnp.asarray(observation.text_embeddings_mask),
        }
        if self.config.backbone_proprio_dim is not None:
            generation_batch["state"] = observation.state
        if observation.negative_text_embeddings is not None:
            generation_batch["negative_text_embeddings"] = observation.negative_text_embeddings
            generation_batch["negative_text_embeddings_mask"] = observation.negative_text_embeddings_mask
        if observation.latent_text_masks is not None:
            generation_batch["latent_text_masks"] = observation.latent_text_masks
            generation_batch["latent_text_slots"] = observation.latent_text_slots
        generation_batch["actions"] = jnp.zeros(
            (batch_size, self.config.action_horizon, self.config.action_dim), dtype=jnp.float32
        )
        if self.config.video_conditioning_action_horizon is not None:
            generation_batch["video_conditioning_actions"] = jnp.zeros(
                (batch_size, self.config.video_conditioning_action_horizon, self.config.action_dim),
                dtype=jnp.float32,
            )
        return generation_batch

    def video_action_conditioning_visible_steps(self, duration_seconds: float) -> int:
        """Action steps of the video-conditioning window a generation at `duration_seconds` attends.

        See `JointVideoModelConfig.video_action_conditioning_visible_steps`.
        """
        return self.config.video_action_conditioning_visible_steps(duration_seconds)

    @_mesh.with_maxdiffusion_axis_rules
    def prepare_serving_cache(
        self,
        observation: _model.Observation,
        *,
        classifier_free_guidance_scale: float | None = None,
        experts_only: bool = False,
        camera_present: at.Bool[at.Array, "observations 3"] | None = None,
        observation_latents: at.Float[
            at.Array, "observations latent_channels observation_latent_frames latent_height latent_width"
        ]
        | None = None,
    ) -> ServingObservationCache:
        """VAE-encode a round's observations and run the backbone over their tokens, once for the whole round.

        `observation` holds one row per observation. The text-guidance rows of the cache follow
        `classifier_free_guidance_scale` (default `config.classifier_free_guidance_scale`): the
        unconditional rows come from `observation.negative_text_embeddings` or the configured
        unconditional store, and with per-latent prompts give every latent the negative prompt, as in
        `generate_latents`. `experts_only` builds only the experts' cache (no video generation reads it), for
        observations whose experts read other prompts than the round's video. `observation_latents` (the
        `observation_latents` of a cache built from the same frames) skips the VAE encode. Requires
        `supports_cached_video_generation()`. Under `mask_absent_cameras`, pass `camera_present` here and
        on every call using this cache. The loader fills missing tiles with gray before the VAE sees them;
        the mask excludes their latent keys, not pixels in a neighboring token's receptive field. Wrap in `jax.jit`.
        """
        return _serving.prepare_serving_cache(
            self,
            observation,
            classifier_free_guidance_scale=classifier_free_guidance_scale,
            experts_only=experts_only,
            observation_latents=observation_latents,
            camera_present=camera_present,
        )

    def supports_cached_video_generation(self) -> bool:
        """Whether `generate_latents` can run the per-step backbone on video tokens only.

        The observation stream never depends on the noisy video latents (it attends only to itself
        and to the cross-attention context, with its AdaLN pinned at t=0), so its per-layer K/V can be
        computed once per generation. This checks no full-state `proprio_dim`,
        disabled video action conditioning, and disabled zero-action guidance.
        `generate_latents` also checks the per-call action-conditioning duration. The PDD sampler needs it: each of
        its passes runs only the video tokens on the cache.
        """
        return (
            not self.config.video_conditions_on_actions
            and self.config.proprio_dim is None
            and float(self.config.zero_action_guidance_scale) == 0.0
        )

    def supports_cached_value_scoring(self) -> bool:
        """Whether `compute_value` can score from a serving cache instead of a backbone forward: every value head
        but the IQL value experts', whose Q reads no action tokens and has no cached path."""
        return not isinstance(self.value_function, IQLReadoutValueFunction)

    @_mesh.with_maxdiffusion_axis_rules
    def decode_future_frames_uint8(
        self,
        latents: at.Float[at.Array, "candidates latent_channels latent_frames latent_height latent_width"],
        observation_video: at.Float[at.Array, "observations 3 observation_frames height width"] | None = None,
        *,
        observation_latents: at.Float[
            at.Array, "observations latent_channels observation_latent_frames latent_height latent_width"
        ]
        | None = None,
    ) -> at.UInt8[at.Array, "candidates frames height width 3"]:
        """Decode generated future latents to uint8 composite frames, entirely on device.

        Requires `video_latent_decode_mode="obs_latents_joint"`. Pass exactly one observation source:
        raw frames in [-1, 1] for a joint VAE encode, or cached observation latents. The source must
        represent the complete causal context behind which the future latents were encoded. A single
        observation is shared across all candidates; otherwise there must be one observation per
        candidate. The joint decode drops the context frames and converts pixels to uint8 before
        transfer to the host.

        These frames are diagnostic only, so the VAE decoder runs in bfloat16 (weights and activations)
        to fit the decode's activations beside the serving weights; the latents passed in, and the
        observation encode, keep their precision.
        """
        return _serving.decode_future_frames_uint8(
            self,
            latents,
            observation_video,
            observation_latents=observation_latents,
        )

    @_mesh.with_maxdiffusion_axis_rules
    def generate_actions(
        self,
        batch: dict[str, Any],
        *,
        rng: at.KeyArrayLike,
        max_actions: int = -1,
        classifier_free_guidance_scale: float | None = None,
        num_inference_steps_override: int | None = None,
        future_video_latents: jnp.ndarray | None = None,
        cache_main_backbone: bool = True,
    ) -> _model.Actions:
        """Sample action chunks from the flow expert via a sigma-space Euler loop.

        Requires `predict_actions=True` (an action-flow head). Dict-batch counterpart of
        `sample_actions`: used by `MotPolicy`, which also
        needs `future_video_latents`/`generate_future_latents` and diagnostics that don't fit the
        typed `Transition` seam. Supply `camera_present` in the batch under `mask_absent_cameras`.
        VAE-encodes the observation video once, then integrates
        noise -> action over the FlowMatch scheduler's `build_inference_schedule` / `step` (the
        training scheduler shares its `noise - x0` velocity convention, so the trained expert
        integrates correctly). Text-CFG is supported: `classifier_free_guidance_scale` defaults to
        `self.config.action_classifier_free_guidance_scale` (a separate knob from the video
        `classifier_free_guidance_scale`, off by default). Returns `_model.Actions` of shape
        `[B, action_horizon, action_dim]`.

        `cache_main_backbone=True` (the default) precomputes the observation/video K/V once via
        `self.backbone.precompute_main_backbone_kv` and reuses it across denoising steps instead
        of a full backbone forward per step; pass `False` for the (slower, bit-exact-with-pre-cache
        behavior) per-step full forward.

        Under `expert_video_conditioning="dataset_t0"` the flow expert additionally attends future
        video tokens at timestep 0, and `future_video_latents` is required — origin-agnostic and
        never derived from `batch`. Deployment supplies GENERATED futures; the held-out
        action-generation diagnostic teacher-forces the VAE-encoded dataset futures via
        `encode_prediction_video_latents`. Silently falling back to the batch's ground-truth futures
        would mask a missing generation pipeline, so a missing argument raises. Modes "none" and
        "noise_tmax" consume no external latents and reject the argument.
        """
        return _action_sampling.generate_actions(
            self,
            batch,
            rng=rng,
            max_actions=max_actions,
            classifier_free_guidance_scale=classifier_free_guidance_scale,
            num_inference_steps_override=num_inference_steps_override,
            future_video_latents=future_video_latents,
            cache_main_backbone=cache_main_backbone,
        )

    @_mesh.with_maxdiffusion_axis_rules
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        transition: _value_fn.Transition,
        *,
        num_steps: int | None = None,
        cache_main_backbone: bool = True,
        noise: at.Float[at.Array, "sample_batch action_horizon action_dim"] | None = None,
        future_video_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]
        | None = None,
        classifier_free_guidance_scale: float | None = None,
        samples_per_observation: int = 1,
        identical_observation_group_size: int = 1,
        serving_cache: ServingObservationCache | None = None,
        cached_main_backbone: tuple[Any, tuple[Any, ...]] | None = None,
        future_video_sigma: float = 0.0,
    ) -> _model.Actions:
        """Sample an action chunk by sigma-space Euler integration.

        Under `expert_video_conditioning='joint_denoising'`, without `future_video_latents` the actions are denoised
        together with a generated future (`sample_video_and_actions`); with them, the future is held fixed at video
        noise level `future_video_sigma` (noised with this call's rng) while only the actions are denoised, the
        teacher-forced reading of a given future.

        `serving_cache` supplies observation latents without a VAE encode. `cached_main_backbone`
        supplies precomputed observation/future K/V; pass both to skip the encode and cache build.
        See `_sample_action_chunks` for their conditioning requirements.

        `future_video_latents`, `samples_per_observation` and `identical_observation_group_size`
        are extensions `MotPolicy`/`BestOfNMotPolicy` call by keyword; see `_sample_action_chunks`
        for their semantics. `classifier_free_guidance_scale` defaults to
        `self.config.action_classifier_free_guidance_scale` (a separate knob from the video
        `classifier_free_guidance_scale`, off by default).
        """
        return _action_sampling.sample_actions(
            self,
            rng,
            transition,
            num_steps=num_steps,
            cache_main_backbone=cache_main_backbone,
            noise=noise,
            future_video_latents=future_video_latents,
            classifier_free_guidance_scale=classifier_free_guidance_scale,
            samples_per_observation=samples_per_observation,
            identical_observation_group_size=identical_observation_group_size,
            serving_cache=serving_cache,
            cached_main_backbone=cached_main_backbone,
            future_video_sigma=future_video_sigma,
        )

    @_mesh.with_maxdiffusion_axis_rules
    def sample_actions_and_values(
        self,
        rng: at.KeyArrayLike,
        transition: _value_fn.Transition,
        *,
        future_video_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"],
        serving_cache: ServingObservationCache,
        num_steps: int | None = None,
    ) -> tuple[_model.Actions, at.Float[at.Array, "*b"]]:
        """`sample_actions` then `compute_value` on the sampled chunks, sharing one main-backbone cache.

        The rows of `transition.observation` come in one equal group per cached observation, each
        repeating its group's observation, and `future_video_latents` holds one clean future per row
        (`dataset_t0`). The cached observation K/V is extended with
        the futures' video K/V once; the flow expert integrates its chunks and the value expert
        scores them from that same cache, so the round encodes nothing and runs the backbone over
        the observation tokens zero times.
        """
        return _serving.sample_actions_and_values(
            self,
            rng,
            transition,
            future_video_latents=future_video_latents,
            serving_cache=serving_cache,
            num_steps=num_steps,
        )

    def compute_sampling_loss(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation | _value_fn.Transition,
        target_actions: _model.Actions,
        *,
        future_video_latents: jnp.ndarray | None = None,
    ) -> dict[str, at.Array]:
        """Compute normalized continuous-action sampling errors.

        Pass the transition for models that need camera or arm presence or action history.
        An observation alone supplies only observation-side conditioning, including state history.

        `future_video_latents` is required whenever `expert_video_conditioning == "dataset_t0"`:
        validation must teacher-force the VAE-encoded dataset futures (via
        `encode_prediction_video_latents`) rather than silently falling back to a missing
        generation pipeline.
        """
        transition = (
            observation
            if isinstance(observation, _value_fn.Transition)
            else _value_fn.Transition(observation=observation)
        )
        return _action_sampling.compute_sampling_loss(
            self,
            rng,
            transition,
            target_actions,
            future_video_latents=future_video_latents,
        )

    @_mesh.with_maxdiffusion_axis_rules
    def compute_value(
        self,
        observation: _model.Observation,
        action: at.Float[at.Array, "*b action_horizon action_dim"] | None = None,
        *,
        future_video_latents: at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]
        | None = None,
        rng: at.KeyArrayLike | None = None,
        serving_cache: ServingObservationCache | None = None,
        cached_main_backbone: tuple[Any, tuple[Any, ...]] | None = None,
        camera_present: at.Bool[at.Array, "*b 3"] | None = None,
    ) -> at.Float[at.Array, "*b"]:
        """Q(s, chunk) via the backbone's expert-only branch + per-chunk readout token.

        With an IQL readout value function the value is the Q expert's score of the observation and
        `future_video_latents`: `action` is not read and may be None, and neither cache is supported.

        `serving_cache` (rows in one equal group per cached observation; `dataset_t0` only) scores from the
        cached observation K/V extended with the futures' video K/V instead of a backbone forward,
        with no VAE encode; `cached_main_backbone` supplies that extended cache ready-made.

        `camera_present` is required with `mask_absent_cameras` and must match any supplied cache.
        Reads raw composite frames from `observation.observation_video`. Without either cache,
        this method owns the VAE encode; `observation.observation_latents` is not used.

        The video-token slot mirrors the conditioning-mode ladder used in training:
        "none" passes no video tokens; "dataset_t0" conditions on origin-agnostic
        `future_video_latents` at timestep 0 (required in that mode; the generation
        pipeline that produces them is external); "noise_tmax" samples fresh Gaussian
        noise model-side at the scheduler's max timestep, which requires `rng`.
        """
        return _serving.compute_value(
            self,
            observation,
            action,
            future_video_latents=future_video_latents,
            rng=rng,
            serving_cache=serving_cache,
            cached_main_backbone=cached_main_backbone,
            camera_present=camera_present,
        )

    def latents_to_videos_uint8(
        self,
        latents: jax.Array,
        *,
        obs_video: jax.Array,
    ) -> list[np.ndarray]:
        """Decode predicted latents through the backbone's VAE, honoring `config.video_latent_decode_mode`
        so the decode matches how the latents were produced.

        anchor_joint: one decode seeded by the anchor frame's latent, dropping the anchor slot.

        obs_latents_joint: one decode seeded by every observation latent, dropping the context
        frames. Any other descriptor layout has no faithful inverse and raises.

        Compositing happens in the dataset pipeline, so the backbone output is
        one composite video — we return a list of length 1, matching the
        multi-camera-list contract of the base class.
        """
        obs_video_typed = jnp.asarray(obs_video, dtype=self.dtype)
        decode_mode = self.config.video_latent_decode_mode
        if decode_mode is None:
            raise ValueError(
                "latents_to_videos_uint8 needs pred_latent_descriptors that continue the observation encode "
                "(`pred_descriptors_continue_obs_encode`); this config's descriptors describe latents the VAE "
                "decoder cannot faithfully invert."
            )
        if decode_mode == "anchor_joint":
            anchor_latent = self.encode_composite_video(_latents.anchor_frame(obs_video_typed))
            pred_pixels_jax = self._decode_behind_context_latents(anchor_latent, latents)
        else:
            pred_pixels_jax = self._decode_behind_context_latents(self.encode_obs_latents(obs_video_typed), latents)
        # Multi-host: the decoded pixels are data-parallel-sharded across processes,
        # so a plain device_get on one host spans non-addressable devices. Gather
        # the full batch to every host first (no-op on a single process).
        if jax.process_count() > 1:
            pred_pixels = np.asarray(multihost_utils.process_allgather(pred_pixels_jax, tiled=True))
        else:
            pred_pixels = np.asarray(jax.device_get(pred_pixels_jax))
        pred_pixels = np.transpose(pred_pixels, (0, 2, 3, 4, 1))  # [B, T, H, W, 3]
        pred_pixels = np.clip((pred_pixels + 1.0) * 0.5, 0.0, 1.0)
        return [(pred_pixels * 255.0).astype(np.uint8)]


def camera_tile_slots(
    tile_layout: Literal["row", "fastwam"], latent_height: int, latent_width: int
) -> at.Int[np.ndarray, "latent_height latent_width"]:
    """The composite camera slot (0, 1 or 2, in `ImageViewConfig.camera_layout` order) each latent cell shows.

    "row" tiles the three cameras side by side, "fastwam" puts slot 0 over the top half and slots 1 and 2 in the
    bottom-left and bottom-right quarters. Every tile must span whole cells, or a cell would mix two cameras.
    """
    slots = np.empty((latent_height, latent_width), dtype=np.int32)
    if tile_layout == "row":
        if latent_width % 3:
            raise ValueError(f"The row layout needs a latent width divisible by 3, got {latent_width}.")
        tile_width = latent_width // 3
        for slot in range(3):
            slots[:, slot * tile_width : (slot + 1) * tile_width] = slot
    elif tile_layout == "fastwam":
        if latent_height % 2 or latent_width % 2:
            raise ValueError(f"The fastwam layout needs an even latent grid, got {latent_height}x{latent_width}.")
        half_height, half_width = latent_height // 2, latent_width // 2
        slots[:half_height] = 0
        slots[half_height:, :half_width] = 1
        slots[half_height:, half_width:] = 2
    else:
        raise ValueError(f"Unknown tile layout {tile_layout!r}.")
    return slots


def camera_token_keep(
    camera_present: at.Bool[at.Array, "b 3"],
    tile_layout: Literal["row", "fastwam"],
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
) -> at.Bool[at.Array, "b latent_tokens"]:
    """Whether each latent token shows a present camera, in the backbone's (time, height, width) token order."""
    keep_per_cell = jnp.asarray(camera_present, dtype=bool)[
        :, camera_tile_slots(tile_layout, latent_height, latent_width)
    ]
    batch_size = keep_per_cell.shape[0]
    tokens_per_frame = latent_height * latent_width
    return jnp.broadcast_to(
        keep_per_cell.reshape(batch_size, 1, tokens_per_frame), (batch_size, num_latent_frames, tokens_per_frame)
    ).reshape(batch_size, num_latent_frames * tokens_per_frame)
