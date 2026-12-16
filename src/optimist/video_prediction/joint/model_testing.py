"""A tiny joint video model against a fake VAE, and the model overrides of its test setups, shared by the tests of the
joint model and of the serving policies and checkpoints built on it.

The MaxDiffusion imports are inside the functions that need them, so importing this module needs no MaxDiffusion.
"""

import dataclasses
import json
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from optimist.models import model as _model
from optimist.video_prediction import latent_descriptors as _descriptors
import optimist.video_prediction.backbones.ltx as _ltx_backbone
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.model as _joint_model


def quarter_second_grid(num_frames: int) -> tuple[float, ...]:
    """Prediction offsets 0.25 s apart: frame i sits at 0.25 * (i + 1) s."""
    return tuple(round(0.25 * (index + 1), 4) for index in range(num_frames))


def make_tiny_metadata(
    tmp_path, *, latent_channels: int = 16, vae_config_overrides: dict[str, Any] | None = None
) -> str:
    """Build a tiny `metadata.json` for `LtxBackboneSpec.backbone_kwargs_path`.

    Includes `latents_mean`/`latents_std` (read by `LtxBackboneSpec.latent_stats`) and
    enough backbone kwargs to instantiate a 2-layer / 4-head / 16-head_dim model.
    """

    meta = {
        "backbone_kwargs": {
            "num_attention_heads": 4,
            "attention_head_dim": 16,
            "num_layers": 2,
            "in_channels": latent_channels,
            "out_channels": latent_channels,
            "cross_attention_dim": 64,
            "text_context_length": 16,
            "connector_num_layers": 1,
            "connector_num_attention_heads": 4,
            "connector_attention_head_dim": 16,
            "connector_num_learnable_registers": 8,
            "connector_rope_base_seq_len": 32,
        },
        "vae_config": {
            "scaling_factor": 1.0,
            "latents_mean": [0.0] * latent_channels,
            "latents_std": [1.0] * latent_channels,
            **(vae_config_overrides or {}),
        },
    }
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta))
    return str(path)


def install_fake_vae(monkeypatch, cfg, *, encode_latents=None) -> None:
    """Replace `maxdiffusion.models.ltx2.autoencoder_kl_ltx2.LTX2VideoAutoencoderKL` with a stub of its causal contract.

      - encode([B, T_raw, H, W, C]) -> ([B, T_lat, H / s, W / s, latent_channels], ) with
        `T_lat = 1 + ceil((T_raw - 1) / ds)` for T_raw > 0, where `ds` and `s` are the config's temporal and spatial
        downsampling factors. Latents are zeros unless `encode_latents(x_channel_last, t_lat)` supplies them.
      - decode([B, T_lat, h, w, C]) -> ([B, T_raw, h * s, w * s, 3], ) with `T_raw = 1 + (T_lat - 1) * ds`, the inverse
        causal mapping.

    The real VAE needs pretrained weights; the stub ignores the metadata's `vae_config`.
    """
    from flax import nnx
    import maxdiffusion.models.ltx2.autoencoder_kl_ltx2 as _vae_module

    spatial_factor = cfg.vae_spatial_downsample_factor
    latent_h = cfg.pixel_height // spatial_factor
    latent_w = cfg.pixel_width // spatial_factor
    ds = cfg.vae_temporal_downsample_factor
    latent_channels = cfg.latent_channels

    class _FakePosterior:
        def __init__(self, latents):
            self._latents = latents

        def mode(self):
            return self._latents

    class _FakeDecoder(nnx.Module):
        pass

    class _FakeVAE(nnx.Module):
        def __init__(self, **kwargs):
            self.decoder = _FakeDecoder() if kwargs["include_decoder"] else None

        def encode(self, x, *, return_dict):
            del return_dict
            b, t_raw, _h, _w, _c = x.shape
            t_lat = 0 if t_raw == 0 else 1 + (t_raw - 1 + ds - 1) // ds
            if encode_latents is None:
                latents = jnp.zeros((b, t_lat, latent_h, latent_w, latent_channels), dtype=jnp.float32)
            else:
                latents = encode_latents(x, t_lat)
            return (_FakePosterior(latents),)

        def decode(self, z, *, return_dict):
            del return_dict
            b, t_lat, h_lat, w_lat, num_channels = z.shape
            assert num_channels == latent_channels
            t_raw = 0 if t_lat == 0 else 1 + (t_lat - 1) * ds
            return (jnp.zeros((b, t_raw, h_lat * spatial_factor, w_lat * spatial_factor, 3), dtype=jnp.float32),)

    monkeypatch.setattr(_vae_module, "LTX2VideoAutoencoderKL", _FakeVAE)


def install_prefix_mean_vae(monkeypatch, cfg) -> None:
    """Content- and context-dependent fake VAE for descriptor-identity tests.

    Emulates the causal chunk mapping: latent slot k is the mean over all input frames up
    to the end of chunk k (`1 + k * ds` frames), spatially 8x average-pooled and broadcast
    over latent channels. Slot values depend on the full causal prefix, so two encodes emit
    identical latents iff their input sequences agree up to that slot, which is the
    identity property the descriptor tests verify.
    """
    spatial_factor = cfg.vae_spatial_downsample_factor
    latent_h = cfg.pixel_height // spatial_factor
    latent_w = cfg.pixel_width // spatial_factor
    ds = cfg.vae_temporal_downsample_factor
    latent_channels = cfg.latent_channels

    def prefix_mean_latents(x, t_lat):
        b, t_raw, _h, _w, _c = x.shape
        slots = []
        for k in range(t_lat):
            prefix_len = min(t_raw, 1 + k * ds)
            prefix_mean = jnp.mean(x[:, :prefix_len], axis=(1, 4))  # [b, h, w]
            pooled = jnp.mean(prefix_mean.reshape(b, latent_h, spatial_factor, latent_w, spatial_factor), axis=(2, 4))
            slots.append(jnp.broadcast_to(pooled[:, None, :, :, None], (b, 1, latent_h, latent_w, latent_channels)))
        return jnp.concatenate(slots, axis=1)

    install_fake_vae(monkeypatch, cfg, encode_latents=prefix_mean_latents)


class TinyJointModelBuilder:
    """Builds a **tiny** JointVideoModel (an LTX backbone of 2 layers, 4 heads, head_dim=16) against a fake VAE.

    Base class of the model-level test classes; it holds no tests of its own. The fake VAE
    (`install_fake_vae`) means no pretrained VAE params are needed on disk. The tiny VAE downsamples 4x in time and
    8x in space, so a few frames of a small composite give several latents of several tokens.

    **Environment dependency.** These tests need `maxdiffusion` importable (the real
    `JointLtxDiT` backbone).
    """

    def build_model(
        self,
        monkeypatch,
        tiny_config_path,
        *,
        proprio_dim=None,
        action_gripper_conditioning=False,
        expert_projected_gravity_conditioning=False,
        expert_relative_gripper_pose_conditioning=False,
        flow_expert_future_dropout_probability=0.0,
        video_gripper_conditioning=False,
        video_gripper_conditioning_mode="observation_token",
        action_dim=7,
        action_horizon=4,
        latent_channels=16,
        pred_num_frames=4,
        prediction_video_offsets=None,
        mask_padded_frames=True,
        value_function_config=None,
        video_loss_weight=1.0,
        value_loss_weight=1.0,
        next_state_offset_seconds=None,
        mot_config=None,
        predict_actions=False,
        mask_padded_actions=True,
        flow_loss_weight=1.0,
        gripper_flow_loss_weight=0.0,
        gripper_event_flow_loss_multiplier=1.0,
        gripper_event_window_steps=None,
        action_flow_batch_size=None,
        video_conditions_on_actions=False,
        video_conditioning_action_horizon=None,
        video_action_conditioning_durations_seconds=(),
        video_action_conditioning_probabilities=(),
        uncond_text_embeddings_path=None,
        classifier_free_guidance_scale=0.0,
        action_classifier_free_guidance_scale=0.0,
        cfg_dropout_prob=0.0,
        video_augmentation="none",
        external_video_latents=False,
        expert_video_conditioning="none",
        expert_video_conditioning_noise_probability=0.0,
        joint_expert_pass="folded",
        action_timestep_coupling="independent",
        action_objective="flow",
        validation_solver="unipc",
        backbone_feature_depth=None,
        obs_num_frames=1,
        obs_latent_descriptors=_descriptors.DEFAULT_OBS_LATENT_DESCRIPTORS,
        pred_latent_descriptors=None,
        install_vae=install_fake_vae,
    ):
        from optimist.value_functions.heads import RegressionHeadConfig
        from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
        from optimist.value_functions.value_function import MCValueFunctionConfig

        # A flow-only MoT config (flow expert, no clean value expert) has no value head.
        has_value_path = mot_config is None or any(expert.modulation == "clean" for expert in mot_config.experts)
        if value_function_config is not None:
            vf = value_function_config
        elif has_value_path:
            vf = MCValueFunctionConfig(
                network_config=PrecomputedFeaturesNetworkConfig(
                    feature_dim=64,  # 4 heads * 16 head_dim
                    action_horizon=4,
                    action_conditioned=True,
                ),
                head_config=RegressionHeadConfig(),
            )
        else:
            vf = None
        cfg = _joint_config.JointVideoModelConfig(
            value_function_config=vf,
            backbone=_ltx_backbone.LtxBackboneSpec(
                backbone_kwargs_path=tiny_config_path,
                vae_params_path=tiny_config_path,
                latent_channels=latent_channels,
                text_dim=64,
                text_seq_len=8,
                vae_activation_dtype="float32",
                vae_temporal_downsample_factor=4,
                vae_spatial_downsample_factor=8,
                num_train_timesteps=1000,
                validation_num_steps=3,
                validation_solver=validation_solver,
                uncond_text_embeddings_path=uncond_text_embeddings_path,
            ),
            action_dim=action_dim,
            action_horizon=action_horizon,
            pixel_height=32,
            pixel_width=64,
            obs_num_frames=obs_num_frames,
            pred_num_frames=pred_num_frames,
            obs_latent_descriptors=obs_latent_descriptors,
            pred_latent_descriptors=pred_latent_descriptors,
            proprio_dim=proprio_dim,
            action_gripper_conditioning=action_gripper_conditioning,
            expert_projected_gravity_conditioning=expert_projected_gravity_conditioning,
            expert_relative_gripper_pose_conditioning=expert_relative_gripper_pose_conditioning,
            flow_expert_future_dropout_probability=flow_expert_future_dropout_probability,
            action_objective=action_objective,
            video_gripper_conditioning=video_gripper_conditioning,
            video_gripper_conditioning_mode=video_gripper_conditioning_mode,
            dtype="float32",
            # The backbone needs prediction latents to place candidate-action and expert tokens in time, so default to
            # a quarter-second grid.
            prediction_video_offsets=(
                quarter_second_grid(pred_num_frames) if prediction_video_offsets is None else prediction_video_offsets
            ),
            mask_padded_frames=mask_padded_frames,
            video_loss_weight=video_loss_weight,
            value_loss_weight=value_loss_weight,
            next_state_offset_seconds=next_state_offset_seconds,
            mot_config=mot_config,
            predict_actions=predict_actions,
            mask_padded_actions=mask_padded_actions,
            flow_loss_weight=flow_loss_weight,
            gripper_flow_loss_weight=gripper_flow_loss_weight,
            gripper_event_flow_loss_multiplier=gripper_event_flow_loss_multiplier,
            gripper_event_window_steps=gripper_event_window_steps,
            action_flow_batch_size=action_flow_batch_size,
            video_conditions_on_actions=video_conditions_on_actions,
            video_conditioning_action_horizon=video_conditioning_action_horizon,
            video_action_conditioning_durations_seconds=video_action_conditioning_durations_seconds,
            video_action_conditioning_probabilities=video_action_conditioning_probabilities,
            classifier_free_guidance_scale=classifier_free_guidance_scale,
            action_classifier_free_guidance_scale=action_classifier_free_guidance_scale,
            cfg_dropout_prob=cfg_dropout_prob,
            video_augmentation=video_augmentation,
            external_video_latents=external_video_latents,
            expert_video_conditioning=expert_video_conditioning,
            expert_video_conditioning_noise_probability=expert_video_conditioning_noise_probability,
            joint_expert_pass=joint_expert_pass,
            action_timestep_coupling=action_timestep_coupling,
            backbone_feature_depth=backbone_feature_depth,
        )
        install_vae(monkeypatch, cfg)
        model = _joint_model.JointVideoModel(cfg, rng=jax.random.key(0))
        return model, cfg

    @staticmethod
    def random_video(rng_seed, *, batch_size: int, num_frames: int, cfg):
        rng = np.random.default_rng(rng_seed)
        return jnp.asarray(
            rng.uniform(-1.0, 1.0, (batch_size, 3, num_frames, cfg.pixel_height, cfg.pixel_width)),
            dtype=jnp.float32,
        )

    @staticmethod
    def write_uncond_embeddings(tmp_path, cfg_text_seq_len, cfg_text_dim, *, mask=None):
        """Write an uncond embedding (and optionally its mask) and return its path."""
        uncond_path = tmp_path / "uncond.npy"
        np.save(uncond_path, np.ones((cfg_text_seq_len, cfg_text_dim), dtype=np.float32))
        if mask is not None:
            np.save(tmp_path / "uncond.mask.npy", np.asarray(mask, dtype=bool))
        return str(uncond_path)


def mot_kwargs(hidden_dim=32, *, num_layers=None):
    """build_model overrides for a single value-expert MoT setup.

    Uses a narrow expert (hidden_dim != backbone inner_dim=64) so the
    feature_dim == hidden_dim contract is exercised at a genuinely narrow
    width, with a value-function config sized to match.
    """
    from maxdiffusion.models.joint.mot_config import MoTExpertSpec
    from maxdiffusion.models.joint.mot_config import MoTSpec

    from optimist.value_functions.heads import RegressionHeadConfig
    from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
    from optimist.value_functions.value_function import MCValueFunctionConfig

    mot_config = MoTSpec(
        experts=(MoTExpertSpec(name="value", hidden_dim=hidden_dim, ffn_dim=2 * hidden_dim, num_layers=num_layers),)
    )
    vf = MCValueFunctionConfig(
        network_config=PrecomputedFeaturesNetworkConfig(
            feature_dim=hidden_dim,
            action_horizon=4,
            action_conditioned=True,
        ),
        head_config=RegressionHeadConfig(),
    )
    return {"mot_config": mot_config, "value_function_config": vf}


def ladder_kwargs(mode, hidden_dim=32, *, num_layers=None):
    """build_model overrides for a conditioning-ladder value expert.

    The value expert attends the obs stream and the base video K/V (the
    MoTSourceSpec(stream="video") the non-"none" modes require); every mode keeps
    video_loss_weight == 0 so the shared expert-only value arm runs.
    """
    from maxdiffusion.models.joint.mot_config import MoTExpertSpec
    from maxdiffusion.models.joint.mot_config import MoTSourceSpec
    from maxdiffusion.models.joint.mot_config import MoTSpec

    from optimist.value_functions.heads import RegressionHeadConfig
    from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
    from optimist.value_functions.value_function import MCValueFunctionConfig

    mot_config = MoTSpec(
        experts=(
            MoTExpertSpec(
                name="value",
                hidden_dim=hidden_dim,
                ffn_dim=2 * hidden_dim,
                attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video")),
                num_layers=num_layers,
            ),
        )
    )
    vf = MCValueFunctionConfig(
        network_config=PrecomputedFeaturesNetworkConfig(
            feature_dim=hidden_dim,
            action_horizon=4,
            action_conditioned=True,
        ),
        head_config=RegressionHeadConfig(),
    )
    return {
        "mot_config": mot_config,
        "value_function_config": vf,
        "expert_video_conditioning": mode,
        "video_loss_weight": 0.0,
    }


def flow_mot_kwargs(hidden_dim=32, *, mask_padded_actions=False, num_layers=None):
    """build_model overrides for a flow-only (BC) MoT setup: one flow expert, no value
    expert (value_function_config=None), pure BC (video_loss_weight=0)."""
    from maxdiffusion.models.joint.mot_config import MoTExpertSpec
    from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
    from maxdiffusion.models.joint.mot_config import MoTSpec
    from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
    from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

    flow = MoTExpertSpec(
        name="flow",
        hidden_dim=hidden_dim,
        ffn_dim=2 * hidden_dim,
        token_inputs=(MoTNoisedActionTokenInputSpec(),),
        readouts=(),
        velocity_heads=(MoTVelocityHeadSpec(),),
        modulation="adaln",
        timestep_conditioning=MoTTimestepConditioningSpec(freq_dim=32),
        num_layers=num_layers,
    )
    return {
        "mot_config": MoTSpec(experts=(flow,)),
        "predict_actions": True,
        "value_function_config": None,
        "video_loss_weight": 0.0,
        "mask_padded_actions": mask_padded_actions,
    }


def flow_ladder_kwargs(mode, hidden_dim=32, *, num_layers=None):
    """`flow_mot_kwargs` plus a video attention source and a conditioning mode.

    The IDM (inverse-dynamics) flow setup: the flow expert additionally attends the
    backbone's video-token slot, which the non-"none" modes fill. Derived from
    `flow_mot_kwargs` rather than copied so the two fixtures provably differ only in
    the video source and the mode — which is what the param-tree twin test rests on.
    """
    from maxdiffusion.models.joint.mot_config import MoTSourceSpec
    from maxdiffusion.models.joint.mot_config import MoTSpec

    kwargs = flow_mot_kwargs(hidden_dim, num_layers=num_layers)
    (flow,) = kwargs["mot_config"].experts
    flow = dataclasses.replace(flow, attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="video")))
    return {**kwargs, "mot_config": MoTSpec(experts=(flow,)), "expert_video_conditioning": mode}


def mixed_duration_kwargs():
    """Overrides for a model trained on a mixture of action-conditioning durations.

    The video-conditioning sequence is twice the policy chunk, so the longest duration keeps all
    8 of its action tokens and half the window keeps 4. At the training frame rate of 8 Hz
    those 8 tokens span exactly the 1 s the video covers. The single backbone carries that
    sequence on its action stream, so the value loss is off.
    """
    return {
        "value_loss_weight": 0.0,
        "video_conditions_on_actions": True,
        "pred_num_frames": 8,
        "prediction_video_offsets": tuple(round(0.125 * (i + 1), 4) for i in range(8)),
        "video_conditioning_action_horizon": 8,
        "video_action_conditioning_durations_seconds": (0.0, 0.5, 1.0),
        "video_action_conditioning_probabilities": (0.5, 0.25, 0.25),
    }


def build_action_conditioned_model(monkeypatch, tiny_config_path, *, wake_up=False, **overrides):
    """A tiny mixed-duration model. `wake_up` perturbs every backbone parameter, since the zero-initialized
    layers would otherwise make the sampled latents independent of the actions."""
    from flax import nnx

    model, cfg = TinyJointModelBuilder().build_model(
        monkeypatch, tiny_config_path, **mixed_duration_kwargs(), **overrides
    )
    if wake_up:
        params = nnx.state(model.backbone, nnx.Param)
        leaves, treedef = jax.tree.flatten(params)
        keys = jax.random.split(jax.random.key(123), len(leaves))
        nnx.update(
            model.backbone,
            jax.tree.unflatten(
                treedef,
                [
                    leaf + 0.05 * jax.random.normal(key, leaf.shape, leaf.dtype)
                    for key, leaf in zip(keys, leaves, strict=True)
                ],
            ),
        )
    return model, cfg


def observation_rows(cfg, num_rows, *, seed=0):
    """`num_rows` identical copies of one observation, as best-of-N feeds the generator."""
    rng = np.random.default_rng(seed)
    video = rng.uniform(-1, 1, size=(1, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width))
    text = rng.normal(size=(1, cfg.text_seq_len, cfg.text_dim))
    return _model.Observation(
        images={},
        image_masks={},
        state=jnp.zeros((num_rows, 4), dtype=jnp.float32),
        text_embeddings=jnp.asarray(np.repeat(text, num_rows, axis=0), dtype=jnp.float32),
        text_embeddings_mask=jnp.ones((num_rows, cfg.text_seq_len), dtype=jnp.bool_),
        observation_video=jnp.asarray(np.repeat(video, num_rows, axis=0), dtype=jnp.float32),
    )


def candidate_windows(cfg, num_candidates, *, seed=1):
    rng = np.random.default_rng(seed)
    return jnp.asarray(
        rng.normal(size=(num_candidates, cfg.video_conditioning_action_horizon, cfg.action_dim)),
        dtype=jnp.float32,
    )


def video_latent_shape(model, cfg, num_rows):
    latent_h = cfg.pixel_height // cfg.vae_spatial_downsample_factor
    latent_w = cfg.pixel_width // cfg.vae_spatial_downsample_factor
    return (num_rows, cfg.latent_channels, model.config.num_video_latent_frames, latent_h, latent_w)


def joint_model_config(**overrides) -> _joint_config.JointVideoModelConfig:
    """A joint video model config with a value function over a four-step chunk; `overrides` replace its fields.

    Its backbone has 16 latent channels, 512 text tokens and a VAE that downsamples 4x in time and 16x in space.
    """
    from optimist.value_functions.heads import RegressionHeadConfig
    from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
    from optimist.value_functions.value_function import MCValueFunctionConfig

    value_function_config = MCValueFunctionConfig(
        network_config=PrecomputedFeaturesNetworkConfig(feature_dim=64, action_horizon=4),
        head_config=RegressionHeadConfig(),
    )
    backbone = _ltx_backbone.LtxBackboneSpec(
        latent_channels=16, text_seq_len=512, vae_temporal_downsample_factor=4, vae_spatial_downsample_factor=16
    )
    return _joint_config.JointVideoModelConfig(
        **{"value_function_config": value_function_config, "action_horizon": 4, "backbone": backbone, **overrides}
    )
