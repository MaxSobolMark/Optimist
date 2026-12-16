"""Tests for the LTX-2.5 family of the joint video model, on a tiny backbone with a fake VAE.

The tiny configs mirror the production layout: one causal encode of 17 history frames and 32 prediction frames on
the 32/3 Hz grid, emitted as three observation and four prediction latents. Tests that only read the default tiny
model share one module-scoped build (`base_model`).
"""

import dataclasses
import itertools
import json
import math
import types
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optimist.models import model as _model
from optimist.policies import mot_policy as _mot_policy
from optimist.policies import yam_policy as _yam_policy
from optimist.policies import yam_policy_testing as _yam_policy_testing
from optimist.value_functions import base_value_functions as _value_fn
from optimist.value_functions.heads import RegressionHeadConfig
from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
from optimist.value_functions.value_function import MCValueFunctionConfig
from optimist.video_prediction import latent_descriptors as _descriptors
from optimist.video_prediction.backbones import ltx_testing as _ltx_testing
import optimist.video_prediction.backbones.ltx as _ltx
from optimist.video_prediction.joint import pdd as _pdd
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
from optimist.video_prediction.joint import umi_proprio_testing as _umi_proprio_testing
import optimist.video_prediction.joint.action_sampling as _action_sampling
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.distillation as _distillation
import optimist.video_prediction.joint.guidance as _guidance
import optimist.video_prediction.joint.losses as _losses
import optimist.video_prediction.joint.model as _joint_model
from optimist_core import transforms as _transforms
from optimist_core import yam_inputs as _yam_inputs
from optimist_core import yam_kinematics as _yam_kinematics
import optimist_core.normalize as _normalize
import optimist_core.unified_state_action_spaces as _unified_spaces
from optimist_data import lerobot_rl_dataset as _lerobot_rl_dataset
from optimist_data import lerobot_rl_dataset_testing as _loader_testing
from optimist_data import molmo_yam_lerobot_dataset as _molmo_yam_dataset

_PIXEL_HEIGHT = _ltx_testing.PIXEL_HEIGHT
_PIXEL_WIDTH = _ltx_testing.PIXEL_WIDTH
_LATENT_CHANNELS = _ltx_testing.LATENT_CHANNELS
_TEXT_SEQ_LEN = _ltx_testing.TEXT_SEQ_LEN
_TEXT_DIM = _ltx_testing.TEXT_DIM
_BATCH_SIZE = 2
_frames = _ltx_testing.frames
_config = _ltx_testing.joint_model_config


def _single_device_mesh() -> jax.sharding.Mesh:
    devices = np.asarray(jax.devices()[:1]).reshape(1, 1, 1)
    return jax.sharding.Mesh(devices, ("batch", "fsdp", "tensor"))


@pytest.fixture
def single_device_mesh():
    with _single_device_mesh() as mesh:
        yield mesh


@pytest.fixture(scope="module")
def tiny_metadata_path(tmp_path_factory):
    rng = np.random.default_rng(0)
    metadata = {
        "backbone_kwargs": {
            "num_attention_heads": 4,
            "attention_head_dim": 16,
            "num_layers": 2,
            "in_channels": _LATENT_CHANNELS,
            "out_channels": _LATENT_CHANNELS,
            "cross_attention_dim": _TEXT_DIM,
            "text_context_length": 16,
            "connector_num_layers": 1,
            "connector_num_attention_heads": 4,
            "connector_attention_head_dim": 16,
            "connector_num_learnable_registers": 8,
            "connector_rope_base_seq_len": 32,
        },
        "vae_config": {
            "scaling_factor": 1.0,
            "latents_mean": rng.normal(0.0, 0.1, _LATENT_CHANNELS).round(4).tolist(),
            "latents_std": rng.uniform(0.5, 1.5, _LATENT_CHANNELS).round(4).tolist(),
        },
    }
    path = tmp_path_factory.mktemp("tiny_ltx_backbone") / "metadata.json"
    path.write_text(json.dumps(metadata))
    return str(path)


@pytest.fixture(scope="module")
def fake_ltx_vae():
    """Replace the LTX video VAE with a causal stand-in: latent slot k pools pixel frames `[8k-7, 8k]`."""
    import maxdiffusion.models.ltx2.autoencoder_kl_ltx2 as _vae_module

    class _Posterior:
        def __init__(self, latents):
            self._latents = latents

        def mode(self):
            return self._latents

    class _FakeVae(nnx.Module):
        def __init__(self, **kwargs):
            self.include_decoder = kwargs["include_decoder"]
            self.scale = nnx.Param(jnp.ones((_LATENT_CHANNELS,)))

        def encode(self, video, *, return_dict):
            del return_dict
            batch_size, num_frames, height, width, _ = video.shape
            assert (num_frames - 1) % 8 == 0
            slots = [video[:, :1]] + [video[:, 1 + 8 * k : 9 + 8 * k] for k in range((num_frames - 1) // 8)]
            pooled = jnp.stack([slot.mean(axis=(1, 4)) for slot in slots], axis=1)
            pooled = pooled.reshape(batch_size, len(slots), height // 32, 32, width // 32, 32).mean(axis=(3, 5))
            return (_Posterior(pooled[..., None] * self.scale.value),)

        def decode(self, latents, *, return_dict):
            del return_dict
            batch_size, num_latents, latent_height, latent_width, _ = latents.shape
            frames = 1 + 8 * (num_latents - 1)
            return (jnp.zeros((batch_size, frames, latent_height * 32, latent_width * 32, 3)),)

    with pytest.MonkeyPatch.context() as module_monkeypatch:
        module_monkeypatch.setattr(_vae_module, "LTX2VideoAutoencoderKL", _FakeVae)
        yield


@pytest.fixture(scope="module")
def base_model(tiny_metadata_path, fake_ltx_vae):
    """The default tiny LTX model, built once for the tests that only read it."""
    del fake_ltx_vae
    with _single_device_mesh():
        return _config(tiny_metadata_path).create(jax.random.key(0))


def _expert_history(
    *, action_steps: int = 0, state: _joint_config.StateHistorySpec | None = None
) -> _joint_config.ExpertHistoryConfig:
    """What the flow expert reads of the past: `action_steps` executed actions in the base frame (none for 0) and
    the state history `state`."""
    action = _joint_config.ActionHistorySpec(steps=action_steps, frame="base") if action_steps else None
    return _joint_config.ExpertHistoryConfig(action=action, state=state)


def _random(seed, shape):
    return jax.random.uniform(jax.random.key(seed), shape, jnp.float32, -1.0, 1.0)


def _observation(cfg, seed):
    return _model.Observation(
        images={},
        image_masks={},
        state=_random(seed, (_BATCH_SIZE, 16)),
        text_embeddings=_random(seed + 1, (_BATCH_SIZE, cfg.text_seq_len, cfg.text_dim)),
        text_embeddings_mask=jnp.arange(cfg.text_seq_len)[None, :] < jnp.asarray([[cfg.text_seq_len], [3]]),
        observation_video=_random(seed + 2, (_BATCH_SIZE, 3, cfg.obs_num_frames, _PIXEL_HEIGHT, _PIXEL_WIDTH)),
    )


def _transition(cfg):
    observation = _observation(cfg, 10)
    return _value_fn.Transition(
        observation=observation,
        action=_random(20, (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim)),
        reward=_random(21, (_BATCH_SIZE,)),
        next_observation=_observation(cfg, 30),
        next_action=_random(22, (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim)),
        mc_return=_random(23, (_BATCH_SIZE,)),
        termination=jnp.asarray([False, True]),
        truncation=jnp.asarray([False, False]),
        observation_video=observation.observation_video,
        prediction_video=_random(24, (_BATCH_SIZE, 3, cfg.pred_num_frames, _PIXEL_HEIGHT, _PIXEL_WIDTH)),
        image_is_pad=jnp.zeros((_BATCH_SIZE, cfg.pred_num_frames), jnp.bool_).at[1, -8:].set(True),
        fps=jnp.full((_BATCH_SIZE,), 30.0),
        action_is_pad=jnp.zeros((_BATCH_SIZE, cfg.action_horizon), jnp.bool_),
    )


def _latent_transition(model, transition):
    """`transition` with its videos replaced by `model`'s encodes of them; the second sample's last latent is pad."""
    observation_latents, video_latents = model.encode_obs_and_prediction_latents(
        transition.observation_video, transition.prediction_video
    )
    return transition.replace(
        observation_latents=observation_latents,
        video_latents=video_latents,
        video_latents_is_pad=jnp.asarray([[False] * 4, [False, False, False, True]]),
        observation_video=None,
        prediction_video=None,
    )


def _loss_and_grads(model, transition):
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def loss_fn(params):
        per_sample, _ = nnx.merge(graphdef, params, rest).compute_loss(transition, train=True, rng=jax.random.key(5))
        return jnp.mean(per_sample)

    return jax.value_and_grad(loss_fn)(params)


def test_resolution_shift_matches_ltx_at_the_production_grid():
    # Seven latents of 6 x 24 tokens (192 x 768 pixels at 32x).
    mu = 0.95 + (2.05 - 0.95) / (4096 - 1024) * (7 * 144 - 1024)
    assert _ltx.ltx_resolution_shift(7 * 144) == pytest.approx(math.exp(mu))


def test_current_latent_reads_the_current_prompt_and_history_latents_read_theirs_only_with_history_prompts(
    tiny_metadata_path,
):
    with_history = _config(tiny_metadata_path, num_latent_text_slots=2)
    num_obs_latents = with_history.num_obs_latents
    assert num_obs_latents > 1
    assert with_history.latent_prompt_frame_offsets == (
        *with_history.latent_covered_offsets[: num_obs_latents - 1],
        (0.0,),
        *with_history.video_latent_covered_offsets,
    )
    without_history = _config(tiny_metadata_path, num_latent_text_slots=2, latent_text_history_prompts=False)
    assert without_history.latent_prompt_frame_offsets == (
        *((0.0,),) * num_obs_latents,
        *without_history.video_latent_covered_offsets,
    )


def test_rejects_history_off_the_prediction_grid(tiny_metadata_path):
    gappy_chunks = (_frames(-24), _frames(*range(-15, -7)), _frames(*range(-7, 1)))
    with pytest.raises(ValueError, match="uniform grid"):
        _config(
            tiny_metadata_path,
            obs_latent_descriptors=(_descriptors.VaeEncodeDescriptor(chunks=gappy_chunks, emitted_slots=(0, 1, 2)),),
            pred_latent_descriptors=(
                _descriptors.VaeEncodeDescriptor(
                    chunks=(*gappy_chunks, *(_frames(*range(s, s + 8)) for s in (1, 9, 17, 25))),
                    emitted_slots=(3, 4, 5, 6),
                ),
            ),
        )


def test_train_step_on_pixels_is_finite_and_unweighted(base_model, single_device_mesh):
    """The backbone takes the grid's frame rate, and a train step on pixels is finite and reaches the blocks."""
    del single_device_mesh
    model = base_model
    cfg = model.config
    assert model.backbone.frame_rate == pytest.approx(32 / 3)
    assert cfg.num_obs_latents == 3
    assert cfg.num_video_latent_frames == 4
    assert float(model.train_scheduler.training_weight(jnp.asarray([10.0]))[0]) == 1.0
    loss, grads = _loss_and_grads(model, _transition(cfg))
    assert bool(jnp.isfinite(loss))
    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    backbone_grads = jax.tree_util.tree_leaves(grads["backbone"]["blocks"])
    assert any(float(jnp.max(jnp.abs(leaf))) > 0 for leaf in backbone_grads)


def test_a_sample_without_gripper_openings_trains_with_its_gripper_token_hidden(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh
):
    """Under `mask_absent_grippers`, a non-finite state hides that sample's gripper token: its loss changes, the other
    sample's does not, and the loss and gradients stay finite."""
    del fake_ltx_vae, single_device_mesh
    cfg = _config(
        tiny_metadata_path,
        video_gripper_conditioning=True,
        video_gripper_conditioning_mode="cross_attention",
        mask_absent_grippers=True,
    )
    model = cfg.create(jax.random.key(0))
    # The gripper encoder's kernel initializes to zero, so its token is zero and hiding it would change nothing.
    gripper_encoder = model.backbone.proprio_encoder
    gripper_encoder.kernel.value = jnp.full_like(gripper_encoder.kernel.value, 0.5)
    transition = _transition(cfg)
    first_absent = transition.replace(
        observation=dataclasses.replace(transition.observation, state=transition.observation.state.at[0].set(jnp.nan))
    )

    all_present_loss, _ = model.compute_loss(transition, train=False, rng=jax.random.key(5))
    first_absent_loss, _ = model.compute_loss(first_absent, train=False, rng=jax.random.key(5))

    assert bool(jnp.all(jnp.isfinite(first_absent_loss)))
    np.testing.assert_allclose(np.asarray(first_absent_loss[1]), np.asarray(all_present_loss[1]), rtol=1e-5)
    assert not np.allclose(np.asarray(first_absent_loss[0]), np.asarray(all_present_loss[0]), rtol=1e-6, atol=0.0)
    loss, grads = _loss_and_grads(model, first_absent)
    assert bool(jnp.isfinite(loss))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(grads))


def test_external_latents_reproduce_the_pixel_loss(base_model, single_device_mesh):
    del single_device_mesh
    model = base_model
    cfg = model.config
    transition = _transition(cfg)
    pixel_loss, _ = model.compute_loss(transition, train=False, rng=jax.random.key(5))
    external = dataclasses.replace(cfg, external_video_latents=True).create(jax.random.key(0))
    nnx.update(external, nnx.state(model, nnx.Param))
    latent_loss, _ = external.compute_loss(_latent_transition(model, transition), train=False, rng=jax.random.key(5))
    np.testing.assert_allclose(np.asarray(latent_loss), np.asarray(pixel_loss), rtol=1e-5, atol=1e-6)


def test_video_only_trainer_without_action_value_and_vae_modules_keeps_the_video_loss(base_model, single_device_mesh):
    del single_device_mesh
    model = base_model
    cfg = model.config
    transition = _transition(cfg)
    latent_transition = _latent_transition(model, transition)
    video_only = dataclasses.replace(cfg, external_video_latents=True, value_loss_weight=0.0)
    full = video_only.create(jax.random.key(0))
    nnx.update(full, nnx.state(model, nnx.Param))
    lean = dataclasses.replace(video_only, value_function_config=None, include_vae=False).create(jax.random.key(0))

    assert lean.backbone.candidate_action_token_layout == "none"
    assert lean.backbone.action_token_embed is None
    assert lean.backbone.readout_token is None
    assert lean.value_function is None
    assert lean.vae is None
    lean_params = nnx.state(lean, nnx.Param)
    full_params = nnx.state(full, nnx.Param).to_pure_dict()

    def narrowed(source, reference):
        if isinstance(reference, dict):
            return {key: narrowed(source[key], value) for key, value in reference.items()}
        return source

    lean_params.replace_by_pure_dict(narrowed(full_params, lean_params.to_pure_dict()))
    nnx.update(lean, lean_params)

    # Full-precision matmuls: the two models multiply differently shaped token batches, which reduced-precision
    # (TF32) matmuls round differently.
    with jax.default_matmul_precision("highest"):
        full_loss, _ = full.compute_loss(latent_transition, train=False, rng=jax.random.key(5))
        lean_loss, _ = lean.compute_loss(latent_transition, train=False, rng=jax.random.key(5))
    np.testing.assert_allclose(np.asarray(lean_loss), np.asarray(full_loss), rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError, match="include_vae=False"):
        lean.encode_obs_and_prediction_latents(transition.observation_video, transition.prediction_video)


def test_include_vae_false_requires_external_latents(tiny_metadata_path):
    with pytest.raises(ValueError, match="include_vae=False requires external_video_latents"):
        _config(tiny_metadata_path, include_vae=False)


def test_generation_cached_matches_uncached(tiny_metadata_path, fake_ltx_vae, single_device_mesh):
    del fake_ltx_vae, single_device_mesh
    cfg = _config(tiny_metadata_path, value_loss_weight=0.0)
    model = cfg.create(jax.random.key(0))
    observation = _observation(cfg, 40)
    uncached = model.generate_future_latents(observation, rng=jax.random.key(7), num_inference_steps_override=2)
    assert uncached.shape == (_BATCH_SIZE, _LATENT_CHANNELS, 4, 2, 4)
    assert bool(jnp.all(jnp.isfinite(uncached)))
    assert model.supports_cached_video_generation()
    cache = model.prepare_serving_cache(observation)
    cached = model.generate_future_latents(
        observation,
        rng=jax.random.key(7),
        num_inference_steps_override=2,
        cache_observation_conditioning=True,
        serving_cache=cache,
    )
    np.testing.assert_allclose(np.asarray(cached), np.asarray(uncached), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("history_prompts", [True, False])
def test_serving_cache_with_per_latent_prompts_matches_uncached_generation_and_actions(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh, monkeypatch, history_prompts
):
    """Under text CFG, the serving cache reproduces uncached generation, in which every latent reads its own prompt
    and the unconditional rows the negative prompt, and the experts' chunk, which reads the single prompt."""
    del fake_ltx_vae, single_device_mesh
    cfg, model = _flow_model(
        tiny_metadata_path,
        history_steps=0,
        num_latent_text_slots=2,
        latent_text_history_prompts=history_prompts,
        classifier_free_guidance_scale=3.0,
    )
    num_latents = len(cfg.latent_covered_offsets)
    observation = _observation(cfg, 60)
    second_prompt_mask = jnp.arange(cfg.text_seq_len)[None, :] >= jnp.asarray([[2], [4]])
    observation = observation.replace(
        negative_text_embeddings=_random(70, (_BATCH_SIZE, cfg.text_seq_len, cfg.text_dim)),
        negative_text_embeddings_mask=jnp.ones((_BATCH_SIZE, cfg.text_seq_len), jnp.bool_),
        latent_text_masks=jnp.stack([observation.text_embeddings_mask, second_prompt_mask], axis=1),
        # The history and prediction latents both read either prompt.
        latent_text_slots=jnp.asarray([[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 0, 1, 1, 1]], jnp.int32),
    )
    assert observation.latent_text_slots.shape == (_BATCH_SIZE, num_latents)
    assert model.supports_cached_video_generation()
    generation = {"rng": jax.random.key(7), "num_inference_steps_override": 2}
    uncached = model.generate_future_latents(observation, **generation, cache_observation_conditioning=False)
    cache = model.prepare_serving_cache(observation)
    cached = model.generate_future_latents(
        observation, **generation, cache_observation_conditioning=True, serving_cache=cache
    )
    np.testing.assert_allclose(np.asarray(cached), np.asarray(uncached), rtol=1e-4, atol=1e-4)
    single_prompt = model.generate_future_latents(
        observation.replace(latent_text_masks=None, latent_text_slots=None),
        **generation,
        cache_observation_conditioning=False,
    )
    assert not np.allclose(np.asarray(single_prompt), np.asarray(uncached), rtol=1e-3, atol=1e-3)

    transition = _transition(cfg).replace(observation=observation)

    def sample(**kwargs):
        return np.asarray(
            model.sample_actions(jax.random.key(2), transition, future_video_latents=uncached, **kwargs).actions
        )

    np.testing.assert_allclose(sample(serving_cache=cache), sample(), rtol=1e-4, atol=1e-4)
    experts_cache = model.prepare_serving_cache(observation, experts_only=True)
    np.testing.assert_allclose(sample(serving_cache=experts_cache), sample(), rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError, match="no video-generation"):
        model.generate_future_latents(
            observation, **generation, cache_observation_conditioning=True, serving_cache=experts_cache
        )

    def no_encode(*args, **kwargs):
        raise AssertionError("The cache was given the observation latents and must not encode them again.")

    monkeypatch.setattr(type(model), "encode_obs_latents", no_encode)
    reused_cache = model.prepare_serving_cache(
        observation, experts_only=True, observation_latents=cache.observation_latents
    )
    np.testing.assert_allclose(sample(serving_cache=reused_cache), sample(serving_cache=experts_cache), rtol=1e-5)


# =============================================================================
# Joint training with a separate expert pass and per-latent prompts
# =============================================================================

_EXPERT_HIDDEN_DIM = 32
_NUM_LATENTS = 7
_LATENT_TEXT_FIELDS = {
    "num_latent_text_slots": 2,
    "latent_text_group_size": _BATCH_SIZE,
    "latent_text_connector_capacity": 4,
    "latent_text_video_capacity": 4,
    "latent_text_prompts_per_sample": 2,
    "latent_text_history_prompts": False,
}


def _experts_mot_config():
    """A flow and a value expert reading the first backbone block through stop-gradient sources."""
    from maxdiffusion.models.joint import mot_config as _mot

    sources = (
        _mot.MoTSourceSpec(stream="obs", gradient="stop_gradient"),
        _mot.MoTSourceSpec(stream="video", gradient="stop_gradient"),
    )
    flow = _mot.MoTExpertSpec(
        name="flow",
        hidden_dim=_EXPERT_HIDDEN_DIM,
        ffn_dim=2 * _EXPERT_HIDDEN_DIM,
        attention_sources=sources,
        token_inputs=(_mot.MoTNoisedActionTokenInputSpec(),),
        readouts=(),
        velocity_heads=(_mot.MoTVelocityHeadSpec(),),
        modulation="adaln",
        timestep_conditioning=_mot.MoTTimestepConditioningSpec(freq_dim=32),
        num_layers=1,
    )
    value = _mot.MoTExpertSpec(
        name="value",
        hidden_dim=_EXPERT_HIDDEN_DIM,
        ffn_dim=2 * _EXPERT_HIDDEN_DIM,
        attention_sources=sources,
        num_layers=1,
    )
    return _mot.MoTSpec(experts=(flow, value))


def _joint_model_with_both_experts(tiny_metadata_path, **overrides) -> _joint_config.JointVideoModelConfig:
    """Video loss and both experts in separate passes, with per-latent prompts."""
    return _config(
        tiny_metadata_path,
        **{
            "mot_config": _experts_mot_config(),
            "value_function_config": MCValueFunctionConfig(
                network_config=PrecomputedFeaturesNetworkConfig(
                    feature_dim=_EXPERT_HIDDEN_DIM, action_horizon=4, action_conditioned=True
                ),
                head_config=RegressionHeadConfig(),
            ),
            "predict_actions": True,
            "mask_padded_actions": False,
            "expert_video_conditioning": "dataset_t0",
            "joint_expert_pass": "separate",
            "external_video_latents": True,
            "include_vae": False,
            "video_loss_weight": 1.0,
            "video_gripper_conditioning": True,
            "video_gripper_conditioning_mode": "cross_attention",
            "action_gripper_conditioning": True,
            "expert_relative_gripper_pose_conditioning": True,
            **_LATENT_TEXT_FIELDS,
            **overrides,
        },
    )


def _prompted_latent_transition(cfg):
    """A batch of random external latents and actions whose samples read two prompts across their latents."""
    spec = cfg.external_video_latents_spec(batch_size=_BATCH_SIZE)
    transition = _transition(cfg)
    observation = transition.observation
    slot_zero_mask = jnp.asarray(observation.text_embeddings_mask)
    slot_one_mask = jnp.arange(cfg.text_seq_len)[None, :] < 5
    latent_slots = jnp.asarray([[0] * 5 + [1] * 2, [0] * _NUM_LATENTS], dtype=jnp.int32)
    observation = dataclasses.replace(
        observation,
        latent_text_masks=jnp.stack([slot_zero_mask, jnp.broadcast_to(slot_one_mask, slot_zero_mask.shape)], axis=1),
        latent_text_slots=latent_slots,
    )
    return transition.replace(
        observation=observation,
        observation_video=None,
        prediction_video=None,
        observation_latents=_random(50, spec["observation_latents"].shape),
        video_latents=_random(51, spec["video_latents"].shape),
        video_latents_is_pad=jnp.zeros(spec["video_latents_is_pad"].shape, jnp.bool_),
    )


def _flat_params(model) -> dict[str, jax.Array]:
    return {
        "/".join(str(part) for part in path): variable[...]
        for path, variable in nnx.to_flat_state(nnx.state(model, nnx.Param))
    }


def _is_expert_parameter(path: str) -> bool:
    return "mot_experts" in path or path.startswith("value_function")


def _gradients(model, transition, loss_keys: tuple[str, ...]) -> dict[str, jax.Array]:
    def loss_function(candidate):
        _, info = candidate.compute_loss(transition, train=True, rng=jax.random.key(3))
        return sum(info[key] for key in loss_keys)

    gradients = nnx.grad(loss_function)(model)
    return {"/".join(str(part) for part in path): variable[...] for path, variable in nnx.to_flat_state(gradients)}


def test_joint_separate_pass_trains_the_video_and_both_experts_with_per_latent_prompts(
    tiny_metadata_path, single_device_mesh
):
    """The video loss trains the backbone on per-latent prompts, the expert losses only the experts, each finitely."""
    del single_device_mesh
    cfg = _joint_model_with_both_experts(tiny_metadata_path)
    model = cfg.create(jax.random.key(0))
    transition = _prompted_latent_transition(cfg)

    _, info = model.compute_loss(transition, train=True, rng=jax.random.key(3))
    for key in ("video/loss", "flow/loss", "value/loss"):
        assert bool(jnp.isfinite(info[key])), key
        assert float(info[key]) > 0, key

    expert_gradients = _gradients(model, transition, ("flow/loss", "value/loss"))
    video_gradients = _gradients(model, transition, ("video/loss",))
    backbone_paths = [path for path in expert_gradients if not _is_expert_parameter(path)]
    expert_paths = [path for path in expert_gradients if _is_expert_parameter(path)]
    assert backbone_paths
    assert expert_paths
    for path in backbone_paths:
        np.testing.assert_array_equal(expert_gradients[path], 0, err_msg=path)
    for path in expert_paths:
        np.testing.assert_array_equal(video_gradients[path], 0, err_msg=path)
    assert any(np.any(np.asarray(video_gradients[path]) != 0) for path in backbone_paths)
    assert any(np.any(np.asarray(expert_gradients[path]) != 0) for path in expert_paths if "mot_experts/0" in path)
    assert any(np.any(np.asarray(expert_gradients[path]) != 0) for path in expert_paths if "mot_experts/1" in path)
    assert any(np.any(np.asarray(expert_gradients[path]) != 0) for path in expert_paths if "value_function" in path)


def test_joint_experts_read_only_the_first_prompt_of_each_clip(tiny_metadata_path, single_device_mesh):
    """Changing a clip's later per-latent prompts moves the video loss and leaves both expert losses untouched."""
    del single_device_mesh
    cfg = _joint_model_with_both_experts(tiny_metadata_path)
    model = cfg.create(jax.random.key(0))
    transition = _prompted_latent_transition(cfg)
    observation = transition.observation
    later_prompt_changed = dataclasses.replace(
        observation, latent_text_slots=jnp.zeros_like(observation.latent_text_slots)
    )

    _, info = model.compute_loss(transition, train=True, rng=jax.random.key(3))
    _, changed_info = model.compute_loss(
        transition.replace(observation=later_prompt_changed), train=True, rng=jax.random.key(3)
    )

    assert float(changed_info["video/loss"]) != pytest.approx(float(info["video/loss"]))
    np.testing.assert_allclose(np.asarray(changed_info["flow/loss"]), np.asarray(info["flow/loss"]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(changed_info["value/loss"]), np.asarray(info["value/loss"]), rtol=1e-6)


def test_joint_warm_start_sources_cover_every_parameter(tiny_metadata_path, single_device_mesh):
    """Outside the experts and the value head, the joint model holds exactly the parameters a video-only model does.

    The video-only model is the backbone source of the joint warm start, so any other joint parameter would have no
    checkpoint to restore it from.
    """
    del single_device_mesh
    video_only = _joint_model_with_both_experts(
        tiny_metadata_path,
        mot_config=None,
        value_function_config=None,
        predict_actions=False,
        action_gripper_conditioning=False,
        expert_relative_gripper_pose_conditioning=False,
        expert_video_conditioning="none",
        joint_expert_pass="folded",
        value_loss_weight=0.0,
        flow_loss_weight=0.0,
    ).create(jax.random.key(0))
    joint = _joint_model_with_both_experts(tiny_metadata_path).create(jax.random.key(0))

    video_only_shapes = {path: value.shape for path, value in _flat_params(video_only).items()}
    joint_shapes = {path: value.shape for path, value in _flat_params(joint).items()}
    non_expert_joint_shapes = {path: shape for path, shape in joint_shapes.items() if not _is_expert_parameter(path)}

    assert non_expert_joint_shapes == video_only_shapes
    assert any(_is_expert_parameter(path) for path in joint_shapes)


def test_the_config_predicate_for_tokens_outside_the_video_matches_the_ltx_backbone_it_builds(
    tiny_metadata_path, single_device_mesh
):
    """`places_tokens_outside_the_video` decides which checkpoints the token position guard asks a record of, so it
    must say exactly when the backbone builds candidate-action or expert tokens. An LTX observation-token proprio is
    not one of them: it keeps the place it always had."""

    del single_device_mesh
    video_only = {"value_function_config": None, "value_loss_weight": 0.0}
    observation_token_proprio = {
        "video_gripper_conditioning": True,
        "video_gripper_conditioning_mode": "observation_token",
    }
    latent_inputs = {"external_video_latents": True, "include_vae": False}
    configs = {
        "a value readout on the single backbone": _config(tiny_metadata_path, **latent_inputs),
        "a video that attends to candidate actions": _config(
            tiny_metadata_path, **latent_inputs, **video_only, video_conditions_on_actions=True
        ),
        "a flow and a value expert": _joint_model_with_both_experts(tiny_metadata_path),
        "a video-only model": _config(tiny_metadata_path, **latent_inputs, **video_only),
        "an observation-token proprio on a video-only model": _config(
            tiny_metadata_path, **latent_inputs, **video_only, **observation_token_proprio
        ),
    }

    backbones = {name: config.create(jax.random.key(0)).backbone for name, config in configs.items()}
    for name, config in configs.items():
        backbone = backbones[name]
        carries_such_tokens = backbone.candidate_action_token_layout != "none" or backbone.mot_spec is not None
        assert config.places_tokens_outside_the_video == carries_such_tokens, name
        if carries_such_tokens:
            legacy_config = dataclasses.replace(
                config, token_position_convention=_joint_config.LEGACY_TOKEN_POSITION_CONVENTION
            )
            with pytest.raises(ValueError, match="token position convention"):
                _joint_model.JointVideoModel(legacy_config, 0)
    assert backbones["an observation-token proprio on a video-only model"].proprio_token_embed is not None


# =============================================================================
# UMI proprio read as per-token flow-expert inputs
# =============================================================================

_UMI_LAG_SECONDS = (0.1, 0.2, 0.3)
_UMI_PREFIX_HIDDEN_DIM = 16
_GRIPPER_PROPRIO_DIM = 2
UMI_IDENTITY_POSE = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
_UMI_STATE_HISTORY = _joint_config.StateHistorySpec(
    lag_seconds=_UMI_LAG_SECONDS,
    scaling_path="umi_statistics.json",
    encoder_hidden_dim=_UMI_PREFIX_HIDDEN_DIM,
    variant="legacy_by_lag",
)


def _observation_only_mot_config(*, with_value_expert=False, **flow_overrides):
    """The flow expert of `_experts_mot_config`, and its value expert if asked, reading only the observation.

    Neither expert has a video source, so the config is valid under `expert_video_conditioning="none"`.
    """
    from maxdiffusion.models.joint import mot_config as _mot

    flow, value = _experts_mot_config().experts
    experts = [dataclasses.replace(flow, attention_sources=flow.attention_sources[:1], **flow_overrides)]
    if with_value_expert:
        experts.append(dataclasses.replace(value, attention_sources=value.attention_sources[:1]))
    return _mot.MoTSpec(experts=tuple(experts))


def _umi_flow_config(tiny_metadata_path, **overrides) -> _joint_config.JointVideoModelConfig:
    return _config(
        tiny_metadata_path,
        **{
            "value_function_config": None,
            "mot_config": _observation_only_mot_config(),
            "predict_actions": True,
            "action_gripper_conditioning": True,
            "expert_history": _expert_history(state=_UMI_STATE_HISTORY),
            **overrides,
        },
    )


def _flow_expert_params(model) -> dict[str, tuple[int, ...]]:
    """Shapes of the flow expert's parameters, keyed by their path inside the expert."""
    marker = "mot_experts/0/"
    return {
        path.split(marker, 1)[1]: tuple(value.shape) for path, value in _flat_params(model).items() if marker in path
    }


def test_the_umi_settings_derive_the_flow_experts_proprio_prefix(tiny_metadata_path):
    from maxdiffusion.models.joint.mot_config import MoTProprioPrefixSpec

    cfg = _umi_flow_config(tiny_metadata_path)

    (flow,) = cfg.resolved_mot_config.experts
    assert flow.proprio_prefix == MoTProprioPrefixSpec(
        current_dim=_joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM,
        lag_dim=_joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM,
        lag_seconds=_UMI_LAG_SECONDS,
        encoder_hidden_dim=_UMI_PREFIX_HIDDEN_DIM,
    )
    assert flow.num_leading_clean_tokens == 1 + len(_UMI_LAG_SECONDS)
    (authored_flow,) = cfg.mot_config.experts
    assert authored_flow.proprio_prefix is None
    assert cfg.expert_proprio_dim is None


def test_the_proprio_prefix_follows_the_umi_lags_and_hidden_width(tiny_metadata_path):
    state_history = dataclasses.replace(_UMI_STATE_HISTORY, lag_seconds=(0.5, 1.5), encoder_hidden_dim=24)
    cfg = _umi_flow_config(tiny_metadata_path, expert_history=_expert_history(state=state_history))

    (flow,) = cfg.resolved_mot_config.experts
    assert flow.proprio_prefix.lag_seconds == (0.5, 1.5)
    assert flow.proprio_prefix.encoder_hidden_dim == 24
    assert flow.num_leading_clean_tokens == 3


def test_the_state_history_contract_is_version_two_with_a_pad_mask(tiny_metadata_path):
    cfg = _umi_flow_config(tiny_metadata_path)

    expected_contract = _joint_config.StateHistoryLayout("legacy_by_lag", _UMI_LAG_SECONDS).data_contract()
    assert cfg.expert_state_history_contract == expected_contract
    assert cfg.expert_state_history_contract["version"] == 2
    assert cfg.expert_state_history_pad_key == _joint_config.STATE_HISTORY_IS_PAD_KEY


def _value_expert_head():
    return MCValueFunctionConfig(
        network_config=PrecomputedFeaturesNetworkConfig(
            feature_dim=_EXPERT_HIDDEN_DIM, action_horizon=4, action_conditioned=True
        ),
        head_config=RegressionHeadConfig(),
    )


def test_a_value_expert_beside_the_state_history_reads_the_gripper_vector_and_no_prefix(tiny_metadata_path):
    cfg = _umi_flow_config(
        tiny_metadata_path,
        mot_config=_observation_only_mot_config(with_value_expert=True),
        value_function_config=_value_expert_head(),
    )

    flow, value = cfg.resolved_mot_config.experts
    assert flow.proprio_prefix is not None
    assert value.proprio_prefix is None
    assert value.clean_prefix_steps == 0
    assert cfg.expert_proprio_dim == _GRIPPER_PROPRIO_DIM


def test_the_state_history_cannot_name_the_value_expert_as_its_reader(tiny_metadata_path):
    state_only = _expert_history(state=_UMI_STATE_HISTORY)

    with pytest.raises(ValueError, match=r"history tokens are read by the action \(flow\) expert only"):
        _umi_flow_config(
            tiny_metadata_path,
            mot_config=_observation_only_mot_config(with_value_expert=True),
            value_function_config=_value_expert_head(),
            expert_history=dataclasses.replace(state_only, expert="value"),
        )


def _mot_config_with_a_hand_set_proprio_prefix():
    from maxdiffusion.models.joint.mot_config import MoTProprioPrefixSpec

    hand_set = MoTProprioPrefixSpec(current_dim=20, lag_dim=38, lag_seconds=(0.1,), encoder_hidden_dim=8)
    return _observation_only_mot_config(proprio_prefix=hand_set)


def test_a_hand_set_proprio_prefix_is_rejected_with_umi_proprio(tiny_metadata_path):
    mot_config = _mot_config_with_a_hand_set_proprio_prefix()

    with pytest.raises(ValueError, match="leave proprio_prefix unset"):
        _umi_flow_config(tiny_metadata_path, mot_config=mot_config)


def test_a_hand_set_proprio_prefix_is_rejected_without_umi_proprio(tiny_metadata_path):
    mot_config = _mot_config_with_a_hand_set_proprio_prefix()

    with pytest.raises(ValueError, match="leave proprio_prefix unset"):
        _config(tiny_metadata_path, value_function_config=None, mot_config=mot_config, predict_actions=True)


def test_a_umi_model_embeds_the_proprio_prefix_and_builds_no_vector_encoder(tiny_metadata_path, single_device_mesh):
    del single_device_mesh
    cfg = _umi_flow_config(tiny_metadata_path, include_vae=False, external_video_latents=True)

    expert_shapes = _flow_expert_params(cfg.create(jax.random.key(0)))

    assert expert_shapes["proprio_prefix_current_embed/fc1/kernel"] == (
        _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM,
        _UMI_PREFIX_HIDDEN_DIM,
    )
    assert expert_shapes["proprio_prefix_lag_embed/fc1/kernel"] == (
        _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM,
        _UMI_PREFIX_HIDDEN_DIM,
    )
    assert expert_shapes["proprio_prefix_lag_embed/fc2/kernel"] == (_UMI_PREFIX_HIDDEN_DIM, _EXPERT_HIDDEN_DIM)
    assert not [path for path in expert_shapes if path.startswith("proprio_encoder")]


def test_an_own_motion_model_differs_from_the_chronological_one_only_in_the_lag_embeddings_input_width(
    tiny_metadata_path, single_device_mesh
):
    del single_device_mesh

    def expert_shapes_of(variant):
        state_history = _chronological(_UMI_STATE_HISTORY, variant)
        cfg = _umi_flow_config(
            tiny_metadata_path,
            include_vae=False,
            external_video_latents=True,
            expert_history=_expert_history(state=state_history),
        )
        return _flow_expert_params(cfg.create(jax.random.key(0)))

    chronological = expert_shapes_of("chronological")
    own_motion = expert_shapes_of("chronological_own_motion")

    assert own_motion["proprio_prefix_current_embed/fc1/kernel"] == (
        _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM,
        _UMI_PREFIX_HIDDEN_DIM,
    )
    assert own_motion["proprio_prefix_lag_embed/fc1/kernel"] == (
        _joint_config.EXPERT_UMI_PROPRIO_OWN_MOTION_PER_LAG_DIM,
        _UMI_PREFIX_HIDDEN_DIM,
    )
    assert chronological["proprio_prefix_lag_embed/fc1/kernel"] == (
        _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM,
        _UMI_PREFIX_HIDDEN_DIM,
    )
    assert own_motion.keys() == chronological.keys()
    assert {path for path in own_motion if own_motion[path] != chronological[path]} == {
        "proprio_prefix_lag_embed/fc1/kernel"
    }
    removed_parameters = np.prod(chronological["proprio_prefix_lag_embed/fc1/kernel"]) - np.prod(
        own_motion["proprio_prefix_lag_embed/fc1/kernel"]
    )
    assert removed_parameters == 18 * _UMI_PREFIX_HIDDEN_DIM


def test_fresh_proprio_prefix_params_survive_a_destination_only_warm_start(
    tiny_metadata_path, single_device_mesh, monkeypatch
):
    del single_device_mesh
    import flax.traverse_util

    import optimist.training.weight_loaders as _weight_loaders

    source_model = _config(
        tiny_metadata_path,
        value_function_config=None,
        mot_config=_observation_only_mot_config(),
        predict_actions=True,
        action_gripper_conditioning=True,
        include_vae=False,
        external_video_latents=True,
    ).create(jax.random.key(0))
    destination_model = _umi_flow_config(tiny_metadata_path, include_vae=False, external_video_latents=True).create(
        jax.random.key(0)
    )
    source_backbone = jax.tree.map(
        lambda array: np.full(np.shape(array), 7.0, dtype=np.float32),
        nnx.state(source_model, nnx.Param).to_pure_dict()["backbone"],
    )
    destination = {"backbone": nnx.state(destination_model, nnx.Param).to_pure_dict()["backbone"]}

    def restored_checkpoint(path, **kwargs):
        del path, kwargs
        return {"critic": {"params": {"backbone": source_backbone}}}

    monkeypatch.setattr(_weight_loaders._model, "restore_params", restored_checkpoint)
    monkeypatch.setattr(_weight_loaders.download, "maybe_download", lambda path: path)
    # The checkpoint is a stand-in: the token position record of a real one is checked in `weight_loaders_test`.
    monkeypatch.setattr(
        _weight_loaders, "_require_tokens_trained_under_current_token_positions", lambda params_path: None
    )

    loaded = _weight_loaders.JointCheckpointWarmStartWeightLoader(
        params_path="checkpoint_without_the_prefix", restore_destination_only=True
    ).load(destination)

    flat_destination = flax.traverse_util.flatten_dict(destination["backbone"])
    flat_loaded = flax.traverse_util.flatten_dict(loaded["backbone"])
    assert set(flat_loaded) == set(flat_destination)

    def is_proprio_prefix(key) -> bool:
        return any(str(part).startswith("proprio_prefix") for part in key)

    embedder_keys = [key for key in flat_destination if is_proprio_prefix(key) and key[-2] in {"fc1", "fc2"}]
    assert embedder_keys
    for key, value in flat_loaded.items():
        if value is None:
            continue
        if is_proprio_prefix(key):
            np.testing.assert_array_equal(value, flat_destination[key], err_msg=str(key))
        else:
            np.testing.assert_array_equal(value, 7.0, err_msg=str(key))


# =============================================================================
# Training conditions the flow expert with the UMI proprio tokens
# =============================================================================

_UMI_IS_PAD = np.asarray([[False, False, True], [False, False, False]])


def _unified_states(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Unified 16D states: both positions, both unit xyzw quaternions, both gripper openings."""

    def unit_quaternions() -> np.ndarray:
        quaternions = rng.normal(size=(*shape, 4))
        return quaternions / np.linalg.norm(quaternions, axis=-1, keepdims=True)

    return np.concatenate(
        [
            rng.uniform(-0.5, 0.5, size=(*shape, 6)),
            unit_quaternions(),
            unit_quaternions(),
            rng.uniform(0.0, 1.0, size=(*shape, 2)),
        ],
        axis=-1,
    ).astype(np.float32)


def _write_umi_statistics(path, variant: _joint_config.StateHistoryVariant = "legacy_by_lag") -> str:
    """Frozen UMI proprio statistics for `_UMI_LAG_SECONDS`, scaling every feature by two around zero."""
    layout = _joint_config.StateHistoryLayout(variant, _UMI_LAG_SECONDS)
    feature_dim = layout.feature_dim
    _umi_proprio.write_expert_umi_proprio_statistics(
        str(path),
        norm_stats=_normalize.NormStats(
            mean=np.zeros(feature_dim, dtype=np.float32),
            std=np.ones(feature_dim, dtype=np.float32),
            q01=np.full(feature_dim, -2.0, dtype=np.float32),
            q99=np.full(feature_dim, 2.0, dtype=np.float32),
        ),
        layout=layout,
        samples_per_source={(0,): 7},
        catalog_id="catalog",
        norm_stats_path="assets/joint/norm_stats.json",
        valid_counts=None if layout.is_legacy else np.full(feature_dim, 7, dtype=np.int64),
    )
    return str(path)


def _flow_only_mot_config():
    """The flow expert of `_experts_mot_config` alone: it reads the observation and the dataset future."""
    from maxdiffusion.models.joint import mot_config as _mot

    flow, _ = _experts_mot_config().experts
    return _mot.MoTSpec(experts=(flow,))


def _umi_tokens_flow_config(tiny_metadata_path, tmp_path, **overrides) -> _joint_config.JointVideoModelConfig:
    """The action-expert regime: a flow expert reading the dataset future, no video loss, UMI proprio tokens."""
    statistics_path = _write_umi_statistics(tmp_path / "umi_statistics.json")
    state_history = dataclasses.replace(_UMI_STATE_HISTORY, scaling_path=statistics_path)
    return _umi_flow_config(
        tiny_metadata_path,
        **{
            "mot_config": _flow_only_mot_config(),
            "expert_video_conditioning": "dataset_t0",
            "video_loss_weight": 0.0,
            "external_video_latents": True,
            "include_vae": False,
            "expert_history": _expert_history(state=state_history),
            **overrides,
        },
    )


def _umi_transition(cfg, *, state_history_is_pad=_UMI_IS_PAD):
    """Two external-latent samples with a UMI state history whose pad mask is `state_history_is_pad`."""
    rng = np.random.default_rng(7)
    spec = cfg.external_video_latents_spec(batch_size=_BATCH_SIZE)
    transition = _transition(cfg)
    observation = dataclasses.replace(
        transition.observation,
        state=jnp.asarray(_unified_states(rng, (_BATCH_SIZE,))),
        state_history=jnp.asarray(_unified_states(rng, (_BATCH_SIZE, len(_UMI_LAG_SECONDS)))),
        state_history_is_pad=None if state_history_is_pad is None else jnp.asarray(state_history_is_pad),
    )
    return transition.replace(
        observation=observation,
        observation_video=None,
        prediction_video=None,
        observation_latents=_random(50, spec["observation_latents"].shape),
        video_latents=_random(51, spec["video_latents"].shape),
        video_latents_is_pad=jnp.zeros(spec["video_latents_is_pad"].shape, jnp.bool_),
    )


def _flow_input_of(model, transition, *, rng_seed=0):
    """What `_sample_action_flow` hands the flow expert for `transition`, and the conditioning it was built from."""
    inputs = model.prepare_observation_conditioning(transition)
    flow_expert_inputs, *_ = _losses._sample_action_flow(
        model, jax.random.key(rng_seed), transition, inputs, train=True
    )
    (flow_input,) = flow_expert_inputs.values()
    return flow_input, inputs


_PREFIX_ENTRIES = {"proprio_prefix_current", "proprio_prefix_lags", "proprio_prefix_lags_is_pad"}


def _scaled_umi_vector(cfg, state, state_history):
    """The UMI features of `state` and `state_history` under the frozen statistics: what the prefix entries split."""
    spec = cfg.expert_history.state
    statistics = _umi_proprio.load_expert_umi_proprio_statistics(spec.scaling_path, layout=spec.layout)
    center, scale = _umi_proprio.expert_umi_proprio_scaling(statistics.q01, statistics.q99, spec.layout)
    features = _umi_proprio.flat_expert_umi_proprio_features(state, state_history, spec.layout)
    return _umi_proprio.scale_expert_umi_proprio_features(features, center, scale)


def _history_entries(model, state, state_history, state_history_is_pad):
    """The flow expert's proprio entries for a state history, with no action history."""
    return model._expert_history_inputs(
        state=state,
        state_history=state_history,
        state_history_is_pad=state_history_is_pad,
        action_history=None,
        action_history_is_pad=None,
    )


def test_the_prefix_tokens_are_the_scaled_umi_vector_split_into_current_and_lags_in_lag_order(
    tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path)
    model = cfg.create(jax.random.key(0))
    rng = np.random.default_rng(1)
    num_lags = len(_UMI_LAG_SECONDS)
    current_dim = _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM
    lag_dim = _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM
    state = jnp.asarray(_unified_states(rng, (_BATCH_SIZE,)))
    history = _unified_states(rng, (_BATCH_SIZE, num_lags))

    def conditioning(history_rows):
        history_rows = jnp.asarray(history_rows)
        return _scaled_umi_vector(cfg, state, history_rows), _history_entries(
            model, state, history_rows, jnp.asarray(_UMI_IS_PAD)
        )

    vector, entries = conditioning(history)

    assert set(entries) == _PREFIX_ENTRIES
    assert entries["proprio_prefix_current"].shape == (_BATCH_SIZE, current_dim)
    assert entries["proprio_prefix_lags"].shape == (_BATCH_SIZE, num_lags, lag_dim)
    assert entries["proprio_prefix_lags"].dtype == jnp.float32
    np.testing.assert_array_equal(entries["proprio_prefix_current"], vector[:, :current_dim])
    for lag_index in range(num_lags):
        start = current_dim + lag_dim * lag_index
        np.testing.assert_array_equal(entries["proprio_prefix_lags"][:, lag_index], vector[:, start : start + lag_dim])
    np.testing.assert_array_equal(entries["proprio_prefix_lags_is_pad"], _UMI_IS_PAD)
    for lag_index in range(num_lags):
        moved_history = history.copy()
        moved_history[:, lag_index] = _unified_states(rng, (_BATCH_SIZE,))
        _, moved = conditioning(moved_history)
        np.testing.assert_array_equal(moved["proprio_prefix_current"], entries["proprio_prefix_current"])
        moved_lags = np.asarray(moved["proprio_prefix_lags"])
        original_lags = np.asarray(entries["proprio_prefix_lags"])
        lag_changed = [bool(np.any(moved_lags[:, j] != original_lags[:, j])) for j in range(num_lags)]
        assert lag_changed == [j == lag_index for j in range(num_lags)]


def test_the_prefix_tokens_need_a_pad_mask_with_one_flag_per_lag(tiny_metadata_path, tmp_path, single_device_mesh):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path)
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg)
    state = transition.observation.state
    state_history = transition.observation.state_history
    num_lags = len(_UMI_LAG_SECONDS)

    _history_entries(model, state, state_history, jnp.asarray(_UMI_IS_PAD))
    with pytest.raises(ValueError, match="needs state_history_is_pad"):
        _history_entries(model, state, state_history, None)
    with pytest.raises(ValueError, match="state_history_is_pad must have shape"):
        _history_entries(model, state, state_history, jnp.zeros((_BATCH_SIZE, num_lags - 1), dtype=jnp.bool_))
    with pytest.raises(ValueError, match="needs state_history_is_pad"):
        model.compute_loss(_umi_transition(cfg, state_history_is_pad=None), train=False, rng=jax.random.key(1))


def test_the_umi_proprio_needs_the_state_history_of_the_observation_with_a_row_per_lag(
    tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path)
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg)
    observation = transition.observation

    with pytest.raises(ValueError, match="needs the state history"):
        _history_entries(model, observation.state, None, observation.state_history_is_pad)
    without_history = dataclasses.replace(observation, state_history=None, state_history_is_pad=None)
    with pytest.raises(ValueError, match="needs the state history"):
        model.compute_loss(transition.replace(observation=without_history), train=False, rng=jax.random.key(1))
    with pytest.raises(ValueError, match="state_history must have shape"):
        _history_entries(model, observation.state, observation.state_history[:, :1], observation.state_history_is_pad)


def test_training_hands_the_flow_expert_the_prefix_tokens_and_not_the_proprio_vector(
    tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path)
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg)

    flow_input, inputs = _flow_input_of(model, transition)

    assert set(flow_input) == {"noised_input", "diffusion_timestep", *_PREFIX_ENTRIES}
    assert inputs.expert_proprio is None
    observation = transition.observation
    vector = _scaled_umi_vector(cfg, observation.state, observation.state_history)
    assert vector.shape == (
        _BATCH_SIZE,
        _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM
        + _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM * len(_UMI_LAG_SECONDS),
    )
    split_current, split_lags = cfg.expert_history.state.layout.unflatten(vector)
    np.testing.assert_array_equal(flow_input["proprio_prefix_current"], split_current)
    np.testing.assert_array_equal(flow_input["proprio_prefix_lags"], split_lags)
    np.testing.assert_array_equal(flow_input["proprio_prefix_lags_is_pad"], _UMI_IS_PAD)


def _umi_and_action_history(tmp_path) -> _joint_config.ExpertHistoryConfig:
    state_history = dataclasses.replace(
        _UMI_STATE_HISTORY, scaling_path=_write_umi_statistics(tmp_path / "both_umi_statistics.json")
    )
    return _expert_history(action_steps=_HISTORY_STEPS, state=state_history)


def test_the_typed_and_the_dict_adapters_and_training_build_the_same_history_inputs(
    tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path, expert_history=_umi_and_action_history(tmp_path))
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg).replace(
        action_history=_random(80, (_BATCH_SIZE, _HISTORY_STEPS, cfg.action_dim)),
        action_history_is_pad=jnp.asarray([[True, False, False], [False, False, False]]),
    )
    observation = transition.observation
    batch = {
        "state": observation.state,
        "state_history": observation.state_history,
        "state_history_is_pad": observation.state_history_is_pad,
        "action_history": transition.action_history,
        "action_history_is_pad": transition.action_history_is_pad,
    }

    from_transition = model.expert_history_inputs_from_transition(transition)
    from_batch = model.expert_history_inputs_from_batch(batch)
    first_row = model.expert_history_inputs_from_batch(batch, max_rows=1)
    flow_input, _ = _flow_input_of(model, transition)

    entries = _PREFIX_ENTRIES | {"clean_prefix", "clean_prefix_is_pad"}
    assert set(from_transition) == set(from_batch) == set(first_row) == entries
    assert entries <= set(flow_input)
    for name in entries:
        np.testing.assert_array_equal(from_batch[name], from_transition[name], err_msg=name)
        np.testing.assert_array_equal(flow_input[name], from_transition[name], err_msg=name)
        np.testing.assert_array_equal(first_row[name], from_transition[name][:1], err_msg=name)
    assert from_batch["clean_prefix"].shape == (_BATCH_SIZE, _HISTORY_STEPS, cfg.action_dim)


def _umi_flow_and_value_expert_config(tiny_metadata_path, tmp_path, **overrides):
    """A flow expert reading the UMI state history beside a value expert, both reading only the observation."""
    return _umi_tokens_flow_config(
        tiny_metadata_path,
        tmp_path,
        **{
            "mot_config": _observation_only_mot_config(with_value_expert=True),
            "value_function_config": _value_expert_head(),
            "expert_video_conditioning": "none",
            "video_loss_weight": 1.0,
            **overrides,
        },
    )


_CLEAN_PREFIX_ENTRIES = {"clean_prefix", "clean_prefix_is_pad"}


@pytest.mark.parametrize(
    ("case", "entries", "expert_proprio_dim"),
    [
        ("action_history_with_gripper", {"expert_proprio"} | _CLEAN_PREFIX_ENTRIES, _GRIPPER_PROPRIO_DIM),
        ("action_history_without_gripper", _CLEAN_PREFIX_ENTRIES, None),
        ("state_history", _PREFIX_ENTRIES, None),
        ("state_history_beside_a_value_expert", _PREFIX_ENTRIES, _GRIPPER_PROPRIO_DIM),
    ],
)
def test_the_flow_expert_gets_the_gripper_vector_only_when_the_backbone_has_one_and_it_has_no_prefix(
    case, entries, expert_proprio_dim, tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    if case.startswith("action_history"):
        cfg, model = _flow_model(
            tiny_metadata_path,
            history_steps=_HISTORY_STEPS,
            action_gripper_conditioning=case.endswith("with_gripper"),
        )
    elif case.endswith("value_expert"):
        cfg = _umi_flow_and_value_expert_config(tiny_metadata_path, tmp_path)
        model = cfg.create(jax.random.key(0))
    else:
        cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path)
        model = cfg.create(jax.random.key(0))
    rng = np.random.default_rng(3)
    state = jnp.asarray(_unified_states(rng, (_BATCH_SIZE,)))
    history = jnp.asarray(_unified_states(rng, (_BATCH_SIZE, len(_UMI_LAG_SECONDS))))
    action_history = _random(81, (_BATCH_SIZE, _HISTORY_STEPS, cfg.action_dim))

    built = model._expert_history_inputs(
        state=state,
        state_history=history if cfg.expert_history.state is not None else None,
        state_history_is_pad=jnp.asarray(_UMI_IS_PAD) if cfg.expert_history.state is not None else None,
        action_history=action_history if cfg.expert_history.action is not None else None,
        action_history_is_pad=(
            jnp.zeros((_BATCH_SIZE, _HISTORY_STEPS), jnp.bool_) if cfg.expert_history.action is not None else None
        ),
    )

    assert set(built) == entries
    assert cfg.expert_proprio_dim == expert_proprio_dim
    if expert_proprio_dim is None:
        assert model.expert_proprio(state) is None
    else:
        np.testing.assert_array_equal(model.expert_proprio(state), state[:, 14:16])


def test_a_value_expert_beside_the_state_history_trains_beside_the_flow_expert_without_reading_the_history(
    tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    cfg = _umi_flow_and_value_expert_config(tiny_metadata_path, tmp_path)
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg)
    other_history = jnp.asarray(_unified_states(np.random.default_rng(11), (_BATCH_SIZE, len(_UMI_LAG_SECONDS))))
    observation = dataclasses.replace(transition.observation, state_history=other_history)

    flow_input, inputs = _flow_input_of(model, transition)
    _, info = model.compute_loss(transition, train=True, rng=jax.random.key(3))
    _, other_info = model.compute_loss(transition.replace(observation=observation), train=True, rng=jax.random.key(3))

    assert set(flow_input) == {"noised_input", "diffusion_timestep", *_PREFIX_ENTRIES}
    np.testing.assert_array_equal(inputs.expert_proprio, transition.observation.state[:, 14:16])
    for key in ("flow/loss", "value/loss"):
        assert bool(jnp.isfinite(info[key])), key
    np.testing.assert_allclose(np.asarray(other_info["value/loss"]), np.asarray(info["value/loss"]), rtol=1e-6)
    assert float(other_info["flow/loss"]) != pytest.approx(float(info["flow/loss"]))


def _chronological(
    state_history: _joint_config.StateHistorySpec, variant: _joint_config.StateHistoryVariant = "chronological"
) -> _joint_config.StateHistorySpec:
    return dataclasses.replace(state_history, variant=variant)


_CHRONOLOGICAL_VARIANTS = ("chronological", "chronological_own_motion")


@pytest.mark.parametrize("variant", _CHRONOLOGICAL_VARIANTS)
def test_a_chronological_state_history_leads_the_chunk_with_its_rows_oldest_first_and_the_current_state_last(
    tiny_metadata_path, variant
):
    cfg = _umi_flow_config(
        tiny_metadata_path, expert_history=_expert_history(state=_chronological(_UMI_STATE_HISTORY, variant))
    )

    (flow,) = cfg.resolved_mot_config.experts
    offsets = flow.segment_offsets(cfg.action_horizon)

    assert flow.proprio_prefix.order == "chronological"
    assert flow.proprio_prefix.lag_dim == cfg.expert_history.state.layout.lag_dim
    assert flow.proprio_prefix.token_seconds_before_now == (0.3, 0.2, 0.1, 0.0)
    assert (offsets.proprio, offsets.proprio_lags, offsets.proprio_current, offsets.chunk) == (0, 0, 3, 4)
    by_lag_offsets = _umi_flow_config(tiny_metadata_path).resolved_mot_config.experts[0].segment_offsets(4)
    assert (by_lag_offsets.proprio, by_lag_offsets.proprio_current, by_lag_offsets.proprio_lags) == (0, 0, 1)
    assert cfg.expert_state_history_contract["version"] == 3
    assert cfg.expert_state_history_contract["row_order"] == "oldest_first"


@pytest.mark.parametrize("variant", _CHRONOLOGICAL_VARIANTS)
def test_a_chronological_models_prefix_rows_follow_its_history_rows_and_its_features_center_on_the_midpoint(
    tiny_metadata_path, tmp_path, single_device_mesh, variant
):
    del single_device_mesh
    statistics_path = _write_umi_statistics(tmp_path / "chronological_statistics.json", variant)
    state_history = dataclasses.replace(_chronological(_UMI_STATE_HISTORY, variant), scaling_path=statistics_path)
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path, expert_history=_expert_history(state=state_history))
    model = cfg.create(jax.random.key(0))
    rng = np.random.default_rng(1)
    num_lags = len(_UMI_LAG_SECONDS)
    state = jnp.asarray(_unified_states(rng, (_BATCH_SIZE,)))
    history = _unified_states(rng, (_BATCH_SIZE, num_lags))
    layout = state_history.layout

    entries = _history_entries(model, state, jnp.asarray(history), jnp.asarray(_UMI_IS_PAD))

    expected_current, expected_rows = layout.unflatten(_scaled_umi_vector(cfg, state, jnp.asarray(history)))
    assert entries["proprio_prefix_lags"].shape == (_BATCH_SIZE, num_lags, layout.lag_dim)
    np.testing.assert_array_equal(entries["proprio_prefix_current"], expected_current)
    np.testing.assert_array_equal(entries["proprio_prefix_lags"], expected_rows)
    np.testing.assert_array_equal(entries["proprio_prefix_lags_is_pad"], _UMI_IS_PAD)
    for row_index in range(num_lags):
        moved_history = history.copy()
        moved_history[:, row_index] = _unified_states(rng, (_BATCH_SIZE,))
        moved = _history_entries(model, state, jnp.asarray(moved_history), jnp.asarray(_UMI_IS_PAD))
        moved_rows = np.asarray(moved["proprio_prefix_lags"])
        original_rows = np.asarray(entries["proprio_prefix_lags"])
        changed = [bool(np.any(moved_rows[:, j] != original_rows[:, j])) for j in range(num_lags)]
        assert changed == [j == row_index for j in range(num_lags)]
    # A static history is no motion under the by-lag variant's identity center, and half the identity under the
    # midpoint center of the symmetric statistics.
    static = jnp.repeat(state[:, None, :], num_lags, axis=1)
    static_rows = _history_entries(model, state, static, jnp.asarray(_UMI_IS_PAD))["proprio_prefix_lags"]
    half_identity = np.broadcast_to(UMI_IDENTITY_POSE / 2, (_BATCH_SIZE, num_lags, 9))
    np.testing.assert_allclose(np.asarray(static_rows)[:, :, 0:9], half_identity, atol=1e-5)


def test_an_own_motion_models_prefix_tokens_are_the_chronological_models_without_the_inter_gripper_columns(
    tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    rng = np.random.default_rng(2)
    num_lags = len(_UMI_LAG_SECONDS)
    state = jnp.asarray(_unified_states(rng, (_BATCH_SIZE,)))
    history = jnp.asarray(_unified_states(rng, (_BATCH_SIZE, num_lags)))

    def entries_of(variant):
        directory = tmp_path / variant
        statistics_path = _write_umi_statistics(directory / "chronological_statistics.json", variant)
        state_history = dataclasses.replace(_chronological(_UMI_STATE_HISTORY, variant), scaling_path=statistics_path)
        cfg = _umi_tokens_flow_config(
            tiny_metadata_path, directory, expert_history=_expert_history(state=state_history)
        )
        return _history_entries(cfg.create(jax.random.key(0)), state, history, jnp.asarray(_UMI_IS_PAD))

    chronological = entries_of("chronological")
    own_motion = entries_of("chronological_own_motion")

    kept_columns = np.concatenate([np.arange(18), np.arange(36, 38)])
    np.testing.assert_array_equal(own_motion["proprio_prefix_current"], chronological["proprio_prefix_current"])
    np.testing.assert_array_equal(
        own_motion["proprio_prefix_lags"], np.asarray(chronological["proprio_prefix_lags"])[:, :, kept_columns]
    )
    np.testing.assert_array_equal(own_motion["proprio_prefix_lags_is_pad"], chronological["proprio_prefix_lags_is_pad"])


# =============================================================================
# An action expert that reads both histories, by lag and chronologically, with and without a value expert
# =============================================================================

_ACTION_HISTORY_IS_PAD = np.asarray([[True, False, False], [False, False, False]])


def _both_kinds_history(tmp_path, variant: _joint_config.StateHistoryVariant) -> _joint_config.ExpertHistoryConfig:
    """`_HISTORY_STEPS` executed actions in the wrist frame and a state history of `variant`, scaled by statistics
    written for that variant."""
    state_history = dataclasses.replace(
        _UMI_STATE_HISTORY,
        scaling_path=_write_umi_statistics(tmp_path / f"both_{variant}_statistics.json", variant),
        variant=variant,
    )
    action_history = _joint_config.ActionHistorySpec(steps=_HISTORY_STEPS, frame="wrist")
    return _joint_config.ExpertHistoryConfig(action=action_history, state=state_history)


def _with_action_history(transition, cfg, *, seed: int = 80):
    return transition.replace(
        action_history=_random(seed, (_BATCH_SIZE, _HISTORY_STEPS, cfg.action_dim)),
        action_history_is_pad=jnp.asarray(_ACTION_HISTORY_IS_PAD),
    )


@pytest.mark.parametrize("variant", ["legacy_by_lag", *_CHRONOLOGICAL_VARIANTS])
def test_a_flow_expert_reading_both_histories_is_handed_both_token_groups_and_no_gripper_vector(
    variant, tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    history = _both_kinds_history(tmp_path, variant)
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path, expert_history=history)
    model = cfg.create(jax.random.key(0))
    transition = _with_action_history(_umi_transition(cfg), cfg)
    observation = transition.observation

    flow_input, _ = _flow_input_of(model, transition)

    assert set(flow_input) == {"noised_input", "diffusion_timestep", *_PREFIX_ENTRIES, *_CLEAN_PREFIX_ENTRIES}
    expected_current, expected_rows = history.state.layout.unflatten(
        _scaled_umi_vector(cfg, observation.state, observation.state_history)
    )
    np.testing.assert_array_equal(flow_input["proprio_prefix_current"], expected_current)
    np.testing.assert_array_equal(flow_input["proprio_prefix_lags"], expected_rows)
    np.testing.assert_array_equal(flow_input["proprio_prefix_lags_is_pad"], _UMI_IS_PAD)
    np.testing.assert_array_equal(flow_input["clean_prefix"], transition.action_history)
    np.testing.assert_array_equal(flow_input["clean_prefix_is_pad"], _ACTION_HISTORY_IS_PAD)


def test_a_chronological_flow_expert_reads_the_action_steps_then_the_state_rows_oldest_first_then_the_current_state(
    tiny_metadata_path, tmp_path
):
    cfg = _umi_flow_config(tiny_metadata_path, expert_history=_both_kinds_history(tmp_path, "chronological"))
    by_lag = _umi_flow_config(tiny_metadata_path, expert_history=_both_kinds_history(tmp_path, "legacy_by_lag"))

    (flow,) = cfg.resolved_mot_config.experts
    offsets = flow.segment_offsets(cfg.action_horizon)

    assert flow.clean_prefix_steps == _HISTORY_STEPS
    assert flow.proprio_prefix.token_seconds_before_now == (0.3, 0.2, 0.1, 0.0)
    segment_starts = (offsets.clean_prefix, offsets.proprio, offsets.proprio_lags, offsets.proprio_current)
    assert (*segment_starts, offsets.chunk, offsets.total) == (0, 3, 3, 6, 7, 11)
    assert _segment_starts(by_lag) == (0, 3, 4, 7, 11, 11)


@pytest.mark.parametrize("variant", ["legacy_by_lag", *_CHRONOLOGICAL_VARIANTS])
def test_a_value_expert_beside_both_histories_reads_the_gripper_vector_and_neither_history(
    variant, tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    cfg = _umi_flow_and_value_expert_config(
        tiny_metadata_path, tmp_path, expert_history=_both_kinds_history(tmp_path, variant)
    )
    model = cfg.create(jax.random.key(0))
    transition = _with_action_history(_umi_transition(cfg), cfg)
    other_state_history = jnp.asarray(_unified_states(np.random.default_rng(11), (_BATCH_SIZE, len(_UMI_LAG_SECONDS))))
    other = _with_action_history(
        transition.replace(observation=dataclasses.replace(transition.observation, state_history=other_state_history)),
        cfg,
        seed=90,
    )

    flow_input, inputs = _flow_input_of(model, transition)
    _, info = model.compute_loss(transition, train=True, rng=jax.random.key(3))
    _, other_info = model.compute_loss(other, train=True, rng=jax.random.key(3))

    assert cfg.expert_proprio_dim == _GRIPPER_PROPRIO_DIM
    assert set(flow_input) == {"noised_input", "diffusion_timestep", *_PREFIX_ENTRIES, *_CLEAN_PREFIX_ENTRIES}
    np.testing.assert_array_equal(inputs.expert_proprio, transition.observation.state[:, 14:16])
    for key in ("flow/loss", "value/loss"):
        assert bool(jnp.isfinite(info[key])), key
    np.testing.assert_allclose(np.asarray(other_info["value/loss"]), np.asarray(info["value/loss"]), rtol=1e-6)
    assert float(other_info["flow/loss"]) != pytest.approx(float(info["flow/loss"]))


def _sample_transition(model, transition, *, rng_seed=1, **kwargs) -> np.ndarray:
    actions = model.sample_actions(
        jax.random.key(rng_seed), transition, num_steps=_NUM_SAMPLING_STEPS, **kwargs
    ).actions
    return np.asarray(actions)


@pytest.mark.parametrize("variant", ["legacy_by_lag", "chronological"])
def test_text_guidance_and_several_samples_keep_both_histories_with_their_observation(
    variant, tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    cfg = _umi_tokens_flow_config(
        tiny_metadata_path,
        tmp_path,
        mot_config=_observation_only_mot_config(),
        expert_video_conditioning="none",
        video_loss_weight=1.0,
        external_video_latents=False,
        include_vae=True,
        expert_history=_both_kinds_history(tmp_path, variant),
    )
    model = cfg.create(jax.random.key(0))
    action_history = _random(80, (_BATCH_SIZE, _HISTORY_STEPS, cfg.action_dim))
    transition = _value_fn.Transition(
        observation=_umi_sampling_observation(cfg, with_negative_prompt=True),
        action_history=action_history,
        action_history_is_pad=jnp.asarray(_ACTION_HISTORY_IS_PAD),
    )
    num_samples = 2
    noise = jax.random.normal(jax.random.key(9), (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim))
    shared_noise = jnp.repeat(noise, num_samples, axis=0)

    for guidance_scale in (0.0, 1.5):
        guidance = {"future_video_latents": None, "classifier_free_guidance_scale": guidance_scale}
        single = _sample_transition(model, transition, noise=noise, **guidance)
        several = _sample_transition(
            model, transition, noise=shared_noise, samples_per_observation=num_samples, **guidance
        )
        after_hidden_step_change = _sample_transition(
            model, transition.replace(action_history=action_history.at[0, 0].add(5.0)), noise=noise, **guidance
        )
        after_real_step_change = _sample_transition(
            model, transition.replace(action_history=action_history.at[1, -1].add(5.0)), noise=noise, **guidance
        )

        assert several.shape == (_BATCH_SIZE * num_samples, cfg.action_horizon, cfg.action_dim)
        assert np.all(np.isfinite(several))
        for sample_index in range(num_samples):
            np.testing.assert_allclose(several[sample_index::num_samples], single, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(after_hidden_step_change, single, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(after_real_step_change[0], single[0], rtol=1e-4, atol=1e-4)
        assert not np.allclose(after_real_step_change[1], single[1], rtol=1e-4, atol=1e-5)


# =============================================================================
# One trajectory reaches a chronological expert alike from the loader and from a served request
# =============================================================================


class _EvalRigMolmoYamDataset(_molmo_yam_dataset.MolmoYamLeRobotDataset):
    """A loader that projects joints through the evaluation rig's calibration, as the paired client's requests do."""

    _default_eef_calibration = _yam_policy_testing.RIG_EEF_CALIBRATION


_PAIRED_NUM_FRAMES = 40
_FRAME_WITH_A_PADDED_LAG = 7


@pytest.mark.parametrize("variant", _CHRONOLOGICAL_VARIANTS)
def test_a_trajectory_reaches_a_chronological_expert_alike_from_the_loader_and_from_a_served_request(
    tiny_metadata_path, tmp_path, single_device_mesh, variant
):
    del single_device_mesh
    from apps.planner_harness.rig_client import history as _rig_history
    from scripts import compute_expert_proprio_stats as _proprio_stats

    frames_per_second = float(_loader_testing.HISTORY_NATIVE_FPS)
    layout = _joint_config.StateHistoryLayout(variant, _UMI_LAG_SECONDS)
    row_width = layout.lag_dim
    root = tmp_path / "trajectory"
    _loader_testing.write_history_tree(root, (80,))
    loader = _loader_testing.open_history_tree(
        root,
        lags=_UMI_LAG_SECONDS,
        state_history_row_order="oldest_first",
        dataset_class=_EvalRigMolmoYamDataset,
        apply_forward_kinematics=True,
        unified_state_mapping=_unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
        unified_action_space_mapping=_unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
    )

    # The loader's real row order, paired with the valid mask the statistics writer derives from it.
    observations = [loader.assemble_frame_at(0, index)["observation"] for index in range(_PAIRED_NUM_FRAMES)]
    is_pad = np.stack([observation["state_history_is_pad"] for observation in observations])
    valid = _proprio_stats.expert_proprio_feature_valid({"state_history_is_pad": is_pad}, layout)
    lag_frames = [round(lag * frames_per_second) for lag in layout.row_lags]
    assert lag_frames == [9, 6, 3]
    for row_index, frames in enumerate(lag_frames):
        columns = slice(layout.row_start(row_index), layout.row_start(row_index) + row_width)
        row_is_real = np.repeat(~is_pad[:, row_index : row_index + 1], row_width, axis=1)
        np.testing.assert_array_equal(valid[:, columns], row_is_real)
        assert valid[:, columns].sum(axis=0).tolist() == [_PAIRED_NUM_FRAMES - frames] * row_width
    current_columns = slice(layout.current_start, layout.current_start + _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM)
    assert valid[:, current_columns].all()

    statistics_path = tmp_path / "paired_statistics.json"
    _umi_proprio.write_expert_umi_proprio_statistics(
        str(statistics_path),
        norm_stats=_normalize.NormStats(
            mean=np.zeros(layout.feature_dim, dtype=np.float32),
            std=np.ones(layout.feature_dim, dtype=np.float32),
            q01=np.full(layout.feature_dim, -2.0, dtype=np.float32),
            q99=np.full(layout.feature_dim, 2.0, dtype=np.float32),
        ),
        layout=layout,
        samples_per_source={(0,): _PAIRED_NUM_FRAMES},
        catalog_id="catalog",
        norm_stats_path="assets/joint/norm_stats.json",
        valid_counts=valid.sum(axis=0),
    )
    statistics = _umi_proprio.load_expert_umi_proprio_statistics(str(statistics_path), layout=layout)
    rows_valid_counts = statistics.valid_counts[: layout.num_rows * row_width].reshape(layout.num_rows, row_width)
    assert rows_valid_counts[:, 0].tolist() == [31, 34, 37], "the oldest row is the one that is padded the most"

    state_history = dataclasses.replace(_UMI_STATE_HISTORY, scaling_path=str(statistics_path), variant=variant)
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path, expert_history=_expert_history(state=state_history))
    model = cfg.create(jax.random.key(0))

    # Training: the loader's sample at a frame whose oldest lag reaches before the episode.
    trained = loader.assemble_frame_at(0, _FRAME_WITH_A_PADDED_LAG)["observation"]
    np.testing.assert_array_equal(trained["state_history_is_pad"], [True, False, False])

    # Serving: the same trajectory's ticks through the nearest client, the envelope and the serve transform.
    raw = _loader_testing.open_history_tree(root)
    num_ticks = _FRAME_WITH_A_PADDED_LAG + 1
    joints = [raw.assemble_frame_at(0, index)["observation"]["state"] for index in range(num_ticks)]
    tick_times = np.arange(num_ticks) / frames_per_second
    assert layout.sampler == "nearest"
    frame_history = _rig_history.History(1.0, slack_s=0.0)
    for tick_time, tick_joints in zip(tick_times, joints, strict=True):
        frame_history.push(float(tick_time), {"top": np.zeros((1, 1, 3), dtype=np.uint8)}, tick_joints, captured_s=0.0)
    now = float(tick_times[-1])
    client_joints, client_is_pad = frame_history.states_at_lags(now, layout.row_lags, joints[-1])
    forward_kinematics = _yam_kinematics.YamForwardKinematics()

    def client_poses(joint_rows):
        return _yam_kinematics.joints_to_bimanual_eef(
            np.asarray(joint_rows, np.float32), forward_kinematics, _yam_policy_testing.RIG_EEF_CALIBRATION
        )

    request = _yam_policy.build_composited_observation(
        {camera: np.zeros((8, 8, 3), dtype=np.uint8) for camera in _yam_policy.CAMERA_KEYS},
        client_poses(joints[-1]),
        "pick up the block",
        state_history_poses=client_poses(client_joints),
        state_history_lag_seconds=layout.row_lags,
        state_history_is_pad=client_is_pad,
    )
    contract = _yam_inputs.expert_history_serving_contract(cfg, commanded_action_groups=())
    served = _yam_inputs.YamMotInputs(
        composite_height=_yam_policy.YAM_SERVE_COMPOSITE_SIZE[0],
        composite_width=_yam_policy.YAM_SERVE_COMPOSITE_SIZE[1],
        state_mapping=_unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
        state_history_lag_seconds=layout.row_lags,
    )(_yam_inputs.ValidateHistoryRequest(contract)(request))

    for name in ("state", "state_history", "state_history_is_pad"):
        np.testing.assert_array_equal(served[name], trained[name], err_msg=name)

    def entries(sample):
        return _history_entries(
            model,
            jnp.asarray(sample["state"])[None],
            jnp.asarray(sample["state_history"])[None],
            jnp.asarray(sample["state_history_is_pad"])[None],
        )

    from_loader, from_request = entries(trained), entries(served)
    assert from_loader["proprio_prefix_lags"].shape == (1, layout.num_rows, row_width)
    for name in sorted(_PREFIX_ENTRIES):
        np.testing.assert_array_equal(from_request[name], from_loader[name], err_msg=name)
    assert not np.array_equal(from_loader["proprio_prefix_lags"][0, 1], from_loader["proprio_prefix_lags"][0, 2])


@pytest.mark.parametrize(
    ("native_fps", "lag_frames"),
    [
        (25.0, (3, 5, 8, 10, 13, 15, 18, 20, 23, 25, 28, 30, 33, 35, 38)),
        (30000 / 1001, tuple(3 * step for step in range(1, 16))),
    ],
    ids=["25fps_half_frames", "ntsc_30fps"],
)
def test_the_own_motion_pad_flags_follow_the_rounded_frame_of_each_lag_at_off_grid_rates(
    tmp_path, native_fps, lag_frames
):
    """The tenth-of-a-second lags of the UMI experts on datasets at 25 and 29.97 fps, which carry
    no whole number of frames for most of them: from the first frame of an episode to the one past its oldest lag, the
    loader pads a lag exactly while its rounded frame precedes the episode, the statistics leave out those rows at
    the own-motion variant's 20 columns each, and the client's nearest-tick history flags the same lags."""
    from apps.planner_harness.rig_client import history as _rig_history
    from scripts import compute_expert_proprio_stats as _proprio_stats

    lag_seconds = tuple(step / 10 for step in range(1, 16))
    layout = _joint_config.StateHistoryLayout("chronological_own_motion", lag_seconds)
    row_lag_frames = lag_frames[::-1]
    row_width = layout.lag_dim
    assert row_width == 20
    episode_lengths = (80, 100)
    _loader_testing.write_history_tree(tmp_path, episode_lengths, native_fps=native_fps)
    loader = _loader_testing.open_history_tree(
        tmp_path,
        lags=lag_seconds,
        state_history_row_order="oldest_first",
        state_history_lag_rounding="nearest_frame",
    )
    num_checked_frames = lag_frames[-1] + 3
    episode_starts = (0, episode_lengths[0])
    # A frame at `offset` into its episode has a real row for the lag of `frames` frames when `offset >= frames`.
    expected_is_pad = np.array(
        [[offset < frames for frames in row_lag_frames] for offset in range(num_checked_frames)], dtype=np.bool_
    )

    for episode_start, joints in zip(episode_starts, _loader_testing.history_tree_joints(episode_lengths), strict=True):
        observations = [
            loader.assemble_frame_at(0, episode_start + offset)["observation"] for offset in range(num_checked_frames)
        ]
        is_pad = np.stack([observation["state_history_is_pad"] for observation in observations])
        np.testing.assert_array_equal(is_pad, expected_is_pad)
        for offset, observation in enumerate(observations):
            expected_rows = np.stack([joints[max(0, offset - frames)] for frames in row_lag_frames])
            np.testing.assert_array_equal(observation["state_history"], expected_rows)

        valid = _proprio_stats.expert_proprio_feature_valid({"state_history_is_pad": is_pad}, layout)
        assert valid.shape == (num_checked_frames, layout.feature_dim)
        for row_index, frames in enumerate(row_lag_frames):
            columns = slice(layout.row_start(row_index), layout.row_start(row_index) + row_width)
            np.testing.assert_array_equal(
                valid[:, columns], np.repeat(~expected_is_pad[:, row_index : row_index + 1], row_width, axis=1)
            )
            assert valid[:, columns].sum(axis=0).tolist() == [num_checked_frames - frames] * row_width
        current_start = layout.current_start
        assert valid[:, current_start : current_start + _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM].all()

        frame_history = _rig_history.History(10.0, slack_s=0.0)
        for offset in range(num_checked_frames):
            tick_time = offset / native_fps
            frame_history.push(tick_time, {"top": np.zeros((1, 1, 3), dtype=np.uint8)}, joints[offset], captured_s=0.0)
            np.testing.assert_array_equal(
                frame_history.states_at_lags(tick_time, layout.row_lags, joints[offset])[1],
                expected_is_pad[offset],
                err_msg=f"client tick {offset}",
            )


def test_the_dedicated_flow_branch_trains_the_prefix_embeddings(
    tiny_metadata_path, tmp_path, single_device_mesh, monkeypatch
):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path)
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg)
    gradients = _gradients(model, transition, ("flow/loss",))
    flow_branch_calls = []
    original_branch = _losses._run_action_flow_branch

    def recording_branch(*args, **kwargs):
        flow_branch_calls.append(1)
        return original_branch(*args, **kwargs)

    monkeypatch.setattr(_losses, "_run_action_flow_branch", recording_branch)

    per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(3))

    assert len(flow_branch_calls) == 1
    assert per_sample_loss.shape == (_BATCH_SIZE,)
    assert bool(jnp.all(jnp.isfinite(per_sample_loss)))
    assert float(info["flow/loss"]) > 0
    for embed in ("proprio_prefix_current_embed", "proprio_prefix_lag_embed"):
        for layer in ("fc1", "fc2"):
            (gradient,) = [
                value for path, value in gradients.items() if f"mot_experts/0/{embed}/{layer}/kernel" in path
            ]
            assert np.all(np.isfinite(np.asarray(gradient))), (embed, layer)
            assert np.any(np.asarray(gradient) != 0), (embed, layer)


def test_a_padded_lag_never_reaches_the_flow_loss_while_a_real_lag_does(
    tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path)
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg)
    history = np.asarray(transition.observation.state_history)
    padded_lag = int(np.flatnonzero(_UMI_IS_PAD[0])[0])
    assert not _UMI_IS_PAD[1, padded_lag]

    def per_sample_loss(changed_history):
        observation = dataclasses.replace(transition.observation, state_history=jnp.asarray(changed_history))
        loss, _ = model.compute_loss(transition.replace(observation=observation), train=False, rng=jax.random.key(1))
        return np.asarray(loss)

    baseline = per_sample_loss(history)
    garbage_in_padded_lag = history.copy()
    garbage_in_padded_lag[0, padded_lag] = np.nan
    other_real_lag = history.copy()
    other_real_lag[1, padded_lag] = _unified_states(np.random.default_rng(5), ())
    after_garbage = per_sample_loss(garbage_in_padded_lag)
    after_real_change = per_sample_loss(other_real_lag)

    assert np.all(np.isfinite(baseline))
    np.testing.assert_allclose(after_garbage, baseline, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(after_real_change[0], baseline[0], rtol=1e-6, atol=1e-7)
    assert not np.allclose(after_real_change[1], baseline[1], rtol=1e-5, atol=1e-6)


def test_the_folded_flow_forward_runs_with_the_prefix_tokens(
    tiny_metadata_path, tmp_path, single_device_mesh, monkeypatch
):
    """With the video loss on and no video source, the flow expert rides the video forward."""
    del single_device_mesh
    cfg = _umi_tokens_flow_config(
        tiny_metadata_path,
        tmp_path,
        mot_config=_observation_only_mot_config(),
        expert_video_conditioning="none",
        video_loss_weight=1.0,
    )
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg)
    folded_flow_inputs = []
    original_video_branch = _losses._run_video_branch

    def recording_video_branch(*args, **kwargs):
        folded_flow_inputs.append(kwargs["flow_expert_inputs"])
        return original_video_branch(*args, **kwargs)

    def forbidden_flow_branch(*args, **kwargs):
        raise AssertionError("the folded flow expert has no forward of its own")

    monkeypatch.setattr(_losses, "_run_video_branch", recording_video_branch)
    monkeypatch.setattr(_losses, "_run_action_flow_branch", forbidden_flow_branch)

    per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(3))

    (flow_expert_inputs,) = folded_flow_inputs
    (flow_input,) = flow_expert_inputs.values()
    assert set(flow_input) == {"noised_input", "diffusion_timestep", *_PREFIX_ENTRIES}
    assert per_sample_loss.shape == (_BATCH_SIZE,)
    assert bool(jnp.all(jnp.isfinite(per_sample_loss)))
    assert bool(jnp.isfinite(info["flow/loss"]))
    assert float(info["flow/loss"]) > 0


def test_the_flow_subset_gets_its_own_rows_of_the_prefix_tokens(
    tiny_metadata_path, tmp_path, single_device_mesh, monkeypatch
):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path, video_loss_weight=1.0, action_flow_batch_size=1)
    model = cfg.create(jax.random.key(0))
    transition = _umi_transition(cfg)
    inputs = model.prepare_observation_conditioning(transition)

    subset_transition, subset_inputs, row_stride = _losses._action_flow_subset(model, transition, inputs)
    subset_flow_inputs, *_ = _losses._sample_action_flow(
        model, jax.random.key(0), subset_transition, subset_inputs, train=True
    )
    (subset_input,) = subset_flow_inputs.values()
    full_input, _ = _flow_input_of(model, transition)

    assert row_stride == _BATCH_SIZE
    assert set(subset_input) == set(full_input)
    for entry in _PREFIX_ENTRIES:
        assert subset_input[entry].shape[0] == cfg.action_flow_batch_size
        np.testing.assert_array_equal(subset_input[entry], full_input[entry][::row_stride])
    assert not np.array_equal(full_input["proprio_prefix_current"][0], full_input["proprio_prefix_current"][1])

    subset_calls = []
    original_subset = _losses._action_flow_subset

    def recording_subset(*args, **kwargs):
        subset_calls.append(1)
        return original_subset(*args, **kwargs)

    monkeypatch.setattr(_losses, "_action_flow_subset", recording_subset)

    per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(3))

    assert len(subset_calls) == 1
    assert per_sample_loss.shape == (_BATCH_SIZE,)
    assert bool(jnp.all(jnp.isfinite(per_sample_loss)))
    assert bool(jnp.isfinite(info["flow/loss"]))
    assert float(info["flow/loss"]) > 0


def test_the_experts_only_freeze_filter_trains_the_prefix_embeddings(tiny_metadata_path, tmp_path, single_device_mesh):
    del single_device_mesh
    from optimist.training.config.configs import ltx as _ltx_configs

    model = _umi_tokens_flow_config(tiny_metadata_path, tmp_path).create(jax.random.key(0))

    prefix_paths = []
    for path, parameter in nnx.state(model, nnx.Param).flat_state():
        path_string = "/".join(str(part) for part in path)
        if "proprio_prefix_" in path_string:
            prefix_paths.append(path_string)
            assert not _ltx_configs.MOT_EXPERTS_ONLY_FREEZE_FILTER(path, parameter), path_string
    assert any("proprio_prefix_current_embed" in path for path in prefix_paths)
    assert any("proprio_prefix_lag_embed" in path for path in prefix_paths)


_HISTORY_STEPS = 3


def _small_video_attending_flow_expert():
    from maxdiffusion.models.joint import mot_config

    return mot_config.MoTExpertSpec(
        name="flow",
        hidden_dim=16,
        ffn_dim=32,
        attention_sources=(mot_config.MoTSourceSpec(), mot_config.MoTSourceSpec(stream="video")),
        token_inputs=(mot_config.MoTNoisedActionTokenInputSpec(),),
        readouts=(),
        velocity_heads=(mot_config.MoTVelocityHeadSpec(),),
        modulation="adaln",
        timestep_conditioning=mot_config.MoTTimestepConditioningSpec(freq_dim=16),
    )


def _flow_model(tiny_metadata_path, *, history_steps: int, **overrides):
    """A tiny L1-regression action expert reading `history_steps` action-history steps and the dataset future at
    t=0."""
    from maxdiffusion.models.joint import mot_config

    cfg = _config(
        tiny_metadata_path,
        mot_config=mot_config.MoTSpec(experts=(_small_video_attending_flow_expert(),)),
        expert_history=_expert_history(action_steps=history_steps),
        predict_actions=True,
        value_function_config=None,
        video_loss_weight=0.0,
        value_loss_weight=0.0,
        action_objective="l1_regression",
        expert_video_conditioning="dataset_t0",
        **overrides,
    )
    return cfg, cfg.create(jax.random.key(0))


def test_sampling_reads_the_action_history_exactly_as_the_training_forward_does(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    del fake_ltx_vae, single_device_mesh

    cfg, model = _flow_model(tiny_metadata_path, history_steps=_HISTORY_STEPS)
    captured = {}
    original_action_flow_loss = _losses._action_flow_loss

    def action_flow_loss(self, velocity_pred, *args, **kwargs):
        captured["velocity"] = velocity_pred
        return original_action_flow_loss(self, velocity_pred, *args, **kwargs)

    monkeypatch.setattr(_losses, "_action_flow_loss", action_flow_loss)
    history = _random(50, (_BATCH_SIZE, _HISTORY_STEPS, cfg.action_dim))
    transition = _transition(cfg).replace(
        action_history=history, action_history_is_pad=jnp.zeros((_BATCH_SIZE, _HISTORY_STEPS), bool).at[0, 0].set(True)
    )
    model.compute_loss(transition, train=False, rng=jax.random.key(1))
    trained_chunk = -np.asarray(captured["velocity"], dtype=np.float32)
    _, future_latents = model.encode_obs_and_prediction_latents(
        transition.observation_video, transition.prediction_video
    )

    def sample(transition, **kwargs):
        actions = model.sample_actions(jax.random.key(2), transition, future_video_latents=future_latents, **kwargs)
        return np.asarray(actions.actions)

    sampled = sample(transition)
    np.testing.assert_allclose(sampled, trained_chunk, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sample(transition, cache_main_backbone=False), sampled, rtol=1e-4, atol=1e-4)
    # A padded step is hidden from the expert; a real one is read.
    np.testing.assert_allclose(
        sample(transition.replace(action_history=history.at[0, 0].add(5.0))), sampled, rtol=1e-4, atol=1e-4
    )
    assert not np.allclose(sample(transition.replace(action_history=history.at[:, -1].add(5.0))), sampled)
    with pytest.raises(ValueError, match=f"reads {_HISTORY_STEPS} action-history steps"):
        sample(transition.replace(action_history=None, action_history_is_pad=None))
    with pytest.raises(ValueError, match="has 2 steps"):
        sample(
            transition.replace(action_history=history[:, :2], action_history_is_pad=jnp.zeros((_BATCH_SIZE, 2), bool))
        )


def test_joint_denoising_samples_actions_given_the_action_history_the_expert_reads(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    from maxdiffusion.models.joint import mot_config

    cfg = _config(
        tiny_metadata_path,
        mot_config=mot_config.MoTSpec(experts=(_small_video_attending_flow_expert(),)),
        expert_history=_expert_history(action_steps=_HISTORY_STEPS),
        predict_actions=True,
        value_function_config=None,
        video_loss_weight=1.0,
        value_loss_weight=0.0,
        expert_video_conditioning="joint_denoising",
    )
    model = cfg.create(jax.random.key(0))
    history = _random(50, (_BATCH_SIZE, _HISTORY_STEPS, cfg.action_dim))
    history_is_pad = jnp.zeros((_BATCH_SIZE, _HISTORY_STEPS), bool)
    observation = _observation(cfg, 10)
    transition = _value_fn.Transition(
        observation=observation, action_history=history, action_history_is_pad=history_is_pad
    )
    batch = {
        "observation_video": observation.observation_video,
        "text_embeddings": observation.text_embeddings,
        "text_embeddings_mask": observation.text_embeddings_mask,
        "action_history": history,
        "action_history_is_pad": history_is_pad,
    }

    sampled = model.sample_video_and_actions(batch, rng=jax.random.key(3))
    typed = model.sample_actions(jax.random.key(3), transition)
    other_history = model.sample_video_and_actions(
        {**batch, "action_history": history.at[:, -1].add(5.0)}, rng=jax.random.key(3)
    )

    assert sampled.actions.shape == (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim)
    np.testing.assert_array_equal(typed.actions, sampled.actions)
    assert not np.allclose(other_history.actions, sampled.actions)
    with pytest.raises(ValueError, match=f"reads {_HISTORY_STEPS} action-history steps"):
        model.sample_video_and_actions(
            {key: value for key, value in batch.items() if not key.startswith("action_history")}, rng=jax.random.key(3)
        )


@pytest.mark.parametrize("masking", ["arms", "cameras"])
def test_joint_denoising_sampling_hides_the_absent_arms_and_cameras_of_a_transition_as_the_dict_sampler_does(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh, masking
):
    del fake_ltx_vae, single_device_mesh
    from maxdiffusion.models.joint import mot_config

    cfg = _config(
        tiny_metadata_path,
        mot_config=mot_config.MoTSpec(experts=(_small_video_attending_flow_expert(),)),
        predict_actions=True,
        value_function_config=None,
        video_loss_weight=1.0,
        value_loss_weight=0.0,
        expert_video_conditioning="joint_denoising",
        action_dim=_joint_config.UNIFIED_ACTION_DIM,
        camera_tile_layout="fastwam",
        mask_absent_arms=masking == "arms",
        mask_absent_cameras=masking == "cameras",
    )
    model = cfg.create(jax.random.key(0))
    left_arm_dims = _unified_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC.arm_dimension_mask("left")
    observation = _observation(cfg, 10)
    arm_present = jnp.asarray([[False, True], [True, True]])
    camera_present = jnp.asarray([[True, False, True], [True, True, True]])
    transition = _value_fn.Transition(observation=observation, arm_present=arm_present, camera_present=camera_present)
    batch = {
        "observation_video": observation.observation_video,
        "text_embeddings": observation.text_embeddings,
        "text_embeddings_mask": observation.text_embeddings_mask,
        "arm_present": arm_present,
        "camera_present": camera_present,
    }
    all_present = {"arm_present": jnp.ones((_BATCH_SIZE, 2), bool), "camera_present": jnp.ones((_BATCH_SIZE, 3), bool)}

    typed = np.asarray(model.sample_actions(jax.random.key(3), transition).actions)
    from_batch = np.asarray(model.sample_video_and_actions(batch, rng=jax.random.key(3)).actions)
    unmasked = np.asarray(model.sample_video_and_actions({**batch, **all_present}, rng=jax.random.key(3)).actions)

    np.testing.assert_array_equal(typed, from_batch)
    assert not np.allclose(typed[0], unmasked[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(typed[1], unmasked[1], rtol=1e-5, atol=1e-6)
    if masking == "arms":
        assert np.all(typed[0][:, left_arm_dims] == 0.0)
        assert np.any(unmasked[0][:, left_arm_dims] != 0.0)


# =============================================================================
# Sampling conditions the flow expert with the UMI proprio tokens
# =============================================================================

_NUM_FUTURE_LATENTS = 4
_FUTURE_LATENT_SHAPE = (_BATCH_SIZE, _LATENT_CHANNELS, _NUM_FUTURE_LATENTS, _PIXEL_HEIGHT // 32, _PIXEL_WIDTH // 32)
_NUM_SAMPLING_STEPS = 2


def _umi_sampling_observation(cfg, *, state_history_is_pad=_UMI_IS_PAD, with_negative_prompt=False):
    """Two observations with video and a UMI state history whose pad mask is `state_history_is_pad`."""
    rng = np.random.default_rng(7)
    observation = dataclasses.replace(
        _observation(cfg, 10),
        state=jnp.asarray(_unified_states(rng, (_BATCH_SIZE,))),
        state_history=jnp.asarray(_unified_states(rng, (_BATCH_SIZE, len(_UMI_LAG_SECONDS)))),
        state_history_is_pad=None if state_history_is_pad is None else jnp.asarray(state_history_is_pad),
    )
    if with_negative_prompt:
        observation = dataclasses.replace(
            observation,
            negative_text_embeddings=_random(70, (_BATCH_SIZE, cfg.text_seq_len, cfg.text_dim)),
            negative_text_embeddings_mask=observation.text_embeddings_mask,
        )
    return observation


def _sample(model, observation, *, rng_seed=1, **kwargs) -> np.ndarray:
    kwargs.setdefault("future_video_latents", _random(60, _FUTURE_LATENT_SHAPE))
    actions = model.sample_actions(
        jax.random.key(rng_seed), _value_fn.Transition(observation=observation), num_steps=_NUM_SAMPLING_STEPS, **kwargs
    ).actions
    return np.asarray(actions)


@pytest.fixture
def umi_tokens_sampler(tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh):
    """A tokens-mode flow expert that reads the dataset future, with the VAE that encodes its observation video."""
    del fake_ltx_vae, single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path, external_video_latents=False, include_vae=True)
    return cfg.create(jax.random.key(0)), cfg


def test_sampling_hands_the_flow_expert_the_prefix_tokens_and_the_pad_mask(umi_tokens_sampler, monkeypatch):
    model, cfg = umi_tokens_sampler
    recorded = []
    original = _action_sampling._predict_action_velocity

    def recording_velocity(*args, **kwargs):
        conditioning = kwargs["expert_history_inputs"]
        recorded.append({name: (entry.shape, str(entry.dtype)) for name, entry in conditioning.items()})
        return original(*args, **kwargs)

    monkeypatch.setattr(_action_sampling, "_predict_action_velocity", recording_velocity)
    num_lags = len(_UMI_LAG_SECONDS)

    actions = _sample(model, _umi_sampling_observation(cfg))

    assert actions.shape == (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim)
    assert np.all(np.isfinite(actions))
    assert recorded
    for conditioning in recorded:
        assert conditioning == {
            "proprio_prefix_current": ((_BATCH_SIZE, _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM), "float32"),
            "proprio_prefix_lags": (
                (_BATCH_SIZE, num_lags, _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM),
                "float32",
            ),
            "proprio_prefix_lags_is_pad": ((_BATCH_SIZE, num_lags), "bool"),
        }


def test_sampling_refuses_an_observation_without_the_pad_mask(umi_tokens_sampler):
    model, cfg = umi_tokens_sampler
    observation = _umi_sampling_observation(cfg, state_history_is_pad=None)
    batch = {
        "observation_video": observation.observation_video,
        "text_embeddings": observation.text_embeddings,
        "text_embeddings_mask": observation.text_embeddings_mask,
        "state": observation.state,
        "state_history": observation.state_history,
    }

    with pytest.raises(ValueError, match="needs state_history_is_pad"):
        _sample(model, observation)
    with pytest.raises(ValueError, match="needs state_history_is_pad"):
        model.generate_actions(
            batch,
            rng=jax.random.key(1),
            future_video_latents=_random(60, _FUTURE_LATENT_SHAPE),
            num_inference_steps_override=_NUM_SAMPLING_STEPS,
        )
    with pytest.raises(ValueError, match="state_history_is_pad must have shape"):
        model.generate_actions(
            {**batch, "state_history_is_pad": np.zeros((_BATCH_SIZE, len(_UMI_LAG_SECONDS) - 1), np.bool_)},
            rng=jax.random.key(1),
            future_video_latents=_random(60, _FUTURE_LATENT_SHAPE),
            num_inference_steps_override=_NUM_SAMPLING_STEPS,
        )


def test_sampling_refuses_an_observation_without_the_state_history(umi_tokens_sampler):
    model, cfg = umi_tokens_sampler
    observation = _umi_sampling_observation(cfg)
    without_history = dataclasses.replace(observation, state_history=None, state_history_is_pad=None)
    batch = {
        "observation_video": observation.observation_video,
        "text_embeddings": observation.text_embeddings,
        "text_embeddings_mask": observation.text_embeddings_mask,
        "state": observation.state,
    }

    with pytest.raises(ValueError, match="needs the state history"):
        _sample(model, without_history)
    with pytest.raises(ValueError, match="needs the state history"):
        _sample(model, without_history, cache_main_backbone=False)
    with pytest.raises(ValueError, match="needs the state history"):
        model.generate_actions(
            batch,
            rng=jax.random.key(1),
            future_video_latents=_random(60, _FUTURE_LATENT_SHAPE),
            num_inference_steps_override=_NUM_SAMPLING_STEPS,
        )


def _backbone_value_head(value_function_class, **fields):
    """A Q head over the backbone's own readout token, whose width is the tiny backbone's (4 heads of 16)."""
    return value_function_class(
        network_config=PrecomputedFeaturesNetworkConfig(feature_dim=64, action_horizon=4, action_conditioned=True),
        head_config=RegressionHeadConfig(),
        **fields,
    )


def test_scoring_reads_no_state_history(tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh):
    del fake_ltx_vae, single_device_mesh
    cfg = _umi_tokens_flow_config(
        tiny_metadata_path,
        tmp_path,
        external_video_latents=False,
        include_vae=True,
        value_function_config=_backbone_value_head(MCValueFunctionConfig),
    )
    model = cfg.create(jax.random.key(0))
    observation = _umi_sampling_observation(cfg)
    without_history = dataclasses.replace(observation, state_history=None, state_history_is_pad=None)

    def score(scored_observation):
        return model.compute_value(
            scored_observation,
            action=_random(20, (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim)),
            future_video_latents=_random(60, _FUTURE_LATENT_SHAPE),
        )

    values = np.asarray(score(observation))
    assert np.all(np.isfinite(values))
    np.testing.assert_array_equal(np.asarray(score(without_history)), values)


def test_a_padded_lag_never_reaches_the_sampled_actions_while_a_real_lag_does(umi_tokens_sampler):
    model, cfg = umi_tokens_sampler
    observation = _umi_sampling_observation(cfg)
    history = np.asarray(observation.state_history)
    padded_lag = int(np.flatnonzero(_UMI_IS_PAD[0])[0])
    assert not _UMI_IS_PAD[1, padded_lag]

    def actions_after(changed_history):
        return _sample(model, dataclasses.replace(observation, state_history=jnp.asarray(changed_history)))

    baseline = actions_after(history)
    garbage_in_padded_lag = history.copy()
    garbage_in_padded_lag[0, padded_lag] = np.nan
    other_real_lag = history.copy()
    other_real_lag[1, padded_lag] = _unified_states(np.random.default_rng(5), ())
    after_garbage = actions_after(garbage_in_padded_lag)
    after_real_change = actions_after(other_real_lag)

    assert np.all(np.isfinite(baseline))
    np.testing.assert_allclose(after_garbage, baseline, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(after_real_change[0], baseline[0], rtol=1e-6, atol=1e-7)
    assert not np.allclose(after_real_change[1], baseline[1], rtol=1e-5, atol=1e-6)


def test_the_pad_mask_changes_the_sampled_actions_of_the_row_it_hides_lags_in(umi_tokens_sampler):
    model, cfg = umi_tokens_sampler
    observation = _umi_sampling_observation(cfg)
    nothing_hidden = np.zeros_like(_UMI_IS_PAD)

    hidden = _sample(model, observation)
    revealed = _sample(model, dataclasses.replace(observation, state_history_is_pad=jnp.asarray(nothing_hidden)))

    assert not np.allclose(hidden[0], revealed[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(hidden[1], revealed[1], rtol=1e-6, atol=1e-7)


def test_the_cached_and_uncached_expert_forwards_and_the_batch_entry_point_sample_alike(umi_tokens_sampler):
    model, cfg = umi_tokens_sampler
    observation = _umi_sampling_observation(cfg)
    futures = _random(60, _FUTURE_LATENT_SHAPE)
    batch = {
        "observation_video": observation.observation_video,
        "text_embeddings": observation.text_embeddings,
        "text_embeddings_mask": observation.text_embeddings_mask,
        "state": observation.state,
        "state_history": observation.state_history,
        "state_history_is_pad": observation.state_history_is_pad,
    }

    cached = _sample(model, observation, future_video_latents=futures)
    uncached = _sample(model, observation, future_video_latents=futures, cache_main_backbone=False)
    from_batch = np.asarray(
        model.generate_actions(
            batch,
            rng=jax.random.key(1),
            future_video_latents=futures,
            num_inference_steps_override=_NUM_SAMPLING_STEPS,
        ).actions
    )
    first_row_only = np.asarray(
        model.generate_actions(
            batch,
            rng=jax.random.key(1),
            max_actions=1,
            future_video_latents=futures,
            num_inference_steps_override=_NUM_SAMPLING_STEPS,
        ).actions
    )

    np.testing.assert_allclose(uncached, cached, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(from_batch, cached, rtol=1e-5, atol=1e-6)
    assert first_row_only.shape == (1, cfg.action_horizon, cfg.action_dim)
    assert np.all(np.isfinite(first_row_only))


def test_text_guidance_and_several_samples_per_observation_keep_the_proprio_tokens_with_their_observation(
    tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    cfg = _umi_tokens_flow_config(
        tiny_metadata_path,
        tmp_path,
        mot_config=_observation_only_mot_config(),
        expert_video_conditioning="none",
        video_loss_weight=1.0,
        external_video_latents=False,
        include_vae=True,
    )
    model = cfg.create(jax.random.key(0))
    observation = _umi_sampling_observation(cfg, with_negative_prompt=True)
    num_samples = 2
    noise = jax.random.normal(jax.random.key(9), (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim))
    shared_noise = jnp.repeat(noise, num_samples, axis=0)

    for guidance_scale in (0.0, 1.5):
        single = _sample(
            model,
            observation,
            future_video_latents=None,
            noise=noise,
            classifier_free_guidance_scale=guidance_scale,
        )
        several = _sample(
            model,
            observation,
            future_video_latents=None,
            noise=shared_noise,
            classifier_free_guidance_scale=guidance_scale,
            samples_per_observation=num_samples,
        )

        assert several.shape == (_BATCH_SIZE * num_samples, cfg.action_horizon, cfg.action_dim)
        assert np.all(np.isfinite(several))
        for sample_index in range(num_samples):
            np.testing.assert_allclose(several[sample_index::num_samples], single, rtol=1e-4, atol=1e-4)


# =============================================================================
# The serving cache and `generate_actions(max_actions=...)` keep every row's conditioning with the row
#
# The UMI tokens, their per-row pad mask, the per-latent prompts, the text guidance and the arm presence are all
# per-row inputs: a cache built once for the round, or a prefix of the batch, must leave each with its own row.
# =============================================================================


@pytest.fixture
def umi_serving_model(tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh):
    """A tokens-mode UMI flow expert reading two prompts per request, with text guidance on video and actions."""
    del fake_ltx_vae, single_device_mesh
    cfg = _umi_tokens_flow_config(
        tiny_metadata_path,
        tmp_path,
        external_video_latents=False,
        include_vae=True,
        num_latent_text_slots=2,
        classifier_free_guidance_scale=3.0,
        action_classifier_free_guidance_scale=3.0,
    )
    return cfg.create(jax.random.key(0)), cfg


@pytest.fixture
def absent_arm_masking_model(tiny_metadata_path, fake_ltx_vae, single_device_mesh):
    """A flow expert reading the arm-pose proprio of the unified 20D space, which hides the arms a sample lacks."""
    del fake_ltx_vae, single_device_mesh
    cfg = _config(
        tiny_metadata_path,
        value_function_config=None,
        mot_config=_flow_only_mot_config(),
        predict_actions=True,
        expert_video_conditioning="dataset_t0",
        video_loss_weight=0.0,
        action_dim=_joint_config.UNIFIED_ACTION_DIM,
        action_gripper_conditioning=True,
        expert_projected_gravity_conditioning=True,
        expert_relative_gripper_pose_conditioning=True,
        mask_absent_arms=True,
    )
    return cfg.create(jax.random.key(0)), cfg


def _with_two_latent_prompts(observation, cfg):
    """`observation` whose history and prediction latents read either its own prompt or a second, shorter one."""
    second_prompt_mask = jnp.arange(cfg.text_seq_len)[None, :] >= jnp.asarray([[2], [4]])
    return observation.replace(
        latent_text_masks=jnp.stack([observation.text_embeddings_mask, second_prompt_mask], axis=1),
        latent_text_slots=jnp.asarray([[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 0, 1, 1, 1]], jnp.int32),
    )


def _generation_batch(observation) -> dict[str, jax.Array]:
    """The dict batch `generate_actions` reads, from a UMI observation with negative prompts."""
    return {
        "observation_video": observation.observation_video,
        "text_embeddings": observation.text_embeddings,
        "text_embeddings_mask": observation.text_embeddings_mask,
        "negative_text_embeddings": observation.negative_text_embeddings,
        "negative_text_embeddings_mask": observation.negative_text_embeddings_mask,
        "state": observation.state,
        "state_history": observation.state_history,
        "state_history_is_pad": observation.state_history_is_pad,
    }


def _record_sampler_arguments(model, monkeypatch) -> list[dict]:
    """The keyword arguments `generate_actions` hands `_sample_action_chunks`, one dict per call in call order."""
    calls: list[dict] = []
    original = _action_sampling._sample_action_chunks

    def recording(model, rng, **kwargs):
        calls.append(kwargs)
        return original(model, rng, **kwargs)

    monkeypatch.setattr(_action_sampling, "_sample_action_chunks", recording)
    return calls


def test_the_serving_cache_keeps_the_umi_tokens_and_their_pad_mask_with_per_latent_prompts(
    umi_serving_model, monkeypatch
):
    """With text guidance on the video, every cache variant reproduces uncached generation and the experts' chunk of
    UMI tokens whose pad mask differs per row. Serving caches take no text guidance on the actions, which the last
    block pins beside the uncached guided chunk, whose rows keep their own pad mask."""
    model, cfg = umi_serving_model
    observation = _with_two_latent_prompts(_umi_sampling_observation(cfg, with_negative_prompt=True), cfg)
    assert observation.latent_text_slots.shape == (_BATCH_SIZE, len(cfg.latent_covered_offsets))
    assert model.supports_cached_video_generation()
    generation = {"rng": jax.random.key(7), "num_inference_steps_override": _NUM_SAMPLING_STEPS}
    uncached_futures = model.generate_future_latents(observation, **generation, cache_observation_conditioning=False)
    cache = model.prepare_serving_cache(observation)
    cached_futures = model.generate_future_latents(
        observation, **generation, cache_observation_conditioning=True, serving_cache=cache
    )
    assert uncached_futures.shape == _FUTURE_LATENT_SHAPE
    np.testing.assert_allclose(np.asarray(cached_futures), np.asarray(uncached_futures), rtol=1e-4, atol=1e-4)

    def sample(sampled_observation=observation, **kwargs) -> np.ndarray:
        kwargs.setdefault("classifier_free_guidance_scale", 0.0)
        actions = model.sample_actions(
            jax.random.key(2),
            _value_fn.Transition(observation=sampled_observation),
            future_video_latents=uncached_futures,
            num_steps=_NUM_SAMPLING_STEPS,
            **kwargs,
        ).actions
        return np.asarray(actions)

    nothing_hidden = dataclasses.replace(
        observation, state_history_is_pad=jnp.zeros_like(observation.state_history_is_pad)
    )
    experts_cache = model.prepare_serving_cache(observation, experts_only=True)
    uncached_actions = sample()
    uncached_actions_nothing_hidden = sample(nothing_hidden)
    guided_actions = sample(classifier_free_guidance_scale=3.0)
    guided_actions_nothing_hidden = sample(nothing_hidden, classifier_free_guidance_scale=3.0)

    assert uncached_actions.shape == (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim)
    assert np.all(np.isfinite(uncached_actions))
    cached_actions = sample(serving_cache=cache)
    np.testing.assert_allclose(cached_actions, uncached_actions, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sample(serving_cache=experts_cache), uncached_actions, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError, match="no video-generation"):
        model.generate_future_latents(
            observation, **generation, cache_observation_conditioning=True, serving_cache=experts_cache
        )

    def no_encode(*args, **kwargs):
        raise AssertionError("The cache was given the observation latents and must not encode them again.")

    monkeypatch.setattr(type(model), "encode_obs_latents", no_encode)
    reused_cache = model.prepare_serving_cache(
        observation, experts_only=True, observation_latents=cache.observation_latents
    )
    np.testing.assert_allclose(sample(serving_cache=reused_cache), uncached_actions, rtol=1e-4, atol=1e-4)

    unhidden_from_cache = sample(nothing_hidden, serving_cache=cache)
    np.testing.assert_allclose(unhidden_from_cache, uncached_actions_nothing_hidden, rtol=1e-4, atol=1e-4)
    assert not np.allclose(unhidden_from_cache[0], cached_actions[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(unhidden_from_cache[1], cached_actions[1], rtol=1e-5, atol=1e-6)

    # Under text guidance the conditioning of every row is doubled to pair with its negative prompt: lifting the pad
    # mask of row 0 alone must change row 0's guided chunk and leave row 1's as it was.
    assert np.all(np.isfinite(guided_actions))
    assert not np.allclose(guided_actions, uncached_actions, rtol=1e-5, atol=1e-6)
    assert not np.allclose(guided_actions_nothing_hidden[0], guided_actions[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(guided_actions_nothing_hidden[1], guided_actions[1], rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="no text CFG on actions"):
        sample(serving_cache=cache, classifier_free_guidance_scale=3.0)


def test_max_actions_keeps_each_rows_umi_tokens_pad_mask_and_text_guidance_with_the_row(umi_serving_model, monkeypatch):
    """The first `max_actions` rows of a guided batch sample as that prefix does on its own, and the flow expert is
    handed the first row's own UMI tokens and pad mask, which the second row's differ from."""
    model, cfg = umi_serving_model
    batch = _generation_batch(_umi_sampling_observation(cfg, with_negative_prompt=True))
    futures = _random(60, _FUTURE_LATENT_SHAPE)
    first_row = {key: value[:1] for key, value in batch.items()}
    sampler_calls = _record_sampler_arguments(model, monkeypatch)
    generation = {"rng": jax.random.key(1), "num_inference_steps_override": _NUM_SAMPLING_STEPS}

    sliced = model.generate_actions(batch, max_actions=1, future_video_latents=futures, **generation)
    first_row_only = model.generate_actions(first_row, future_video_latents=futures[:1], **generation)
    model.generate_actions(batch, future_video_latents=futures, **generation)

    sliced_conditioning, first_row_conditioning, full_conditioning = (
        call["expert_history_inputs"] for call in sampler_calls
    )
    assert sliced.actions.shape == (1, cfg.action_horizon, cfg.action_dim)
    assert np.all(np.isfinite(np.asarray(sliced.actions)))
    np.testing.assert_allclose(np.asarray(sliced.actions), np.asarray(first_row_only.actions), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(full_conditioning["proprio_prefix_lags_is_pad"]), _UMI_IS_PAD)
    assert set(sliced_conditioning) == set(full_conditioning) == _PREFIX_ENTRIES
    for name, full_entry in full_conditioning.items():
        full_rows = np.asarray(full_entry, dtype=np.float32)
        assert full_rows.shape[0] == _BATCH_SIZE
        assert not np.array_equal(full_rows[0], full_rows[1])
        for prefix_conditioning in (sliced_conditioning, first_row_conditioning):
            np.testing.assert_allclose(
                np.asarray(prefix_conditioning[name], dtype=np.float32), full_rows[:1], rtol=1e-6, atol=1e-7
            )


def test_absent_arms_are_hidden_from_the_experts_proprio_and_left_out_of_the_sampled_chunk_row_by_row(
    absent_arm_masking_model, monkeypatch
):
    """The arm-presence flags travel with the state through `max_actions`: the left arm of the first row is hidden
    from the experts' arm-pose features and sampled as zeros, and the second row, whose arms are both present, reads
    and samples as it does when no arm is marked absent. What the features hold is read from the conditioning the
    sampler is handed, since a freshly initialized proprio encoder may ignore them in the sampled chunk."""
    model, cfg = absent_arm_masking_model
    assert _unified_spaces.ARMS[0] == "left"
    left_arm_dims = _unified_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC.arm_dimension_mask("left")
    observation = _observation(cfg, 10)
    state = np.asarray(_unified_states(np.random.default_rng(7), (_BATCH_SIZE,)))
    batch = {
        "observation_video": observation.observation_video,
        "text_embeddings": observation.text_embeddings,
        "text_embeddings_mask": observation.text_embeddings_mask,
        "state": state,
    }
    masked_batch = {**batch, "arm_present": np.asarray([[False, True], [True, True]])}
    first_row_of_masked_batch = {key: value[:1] for key, value in masked_batch.items()}
    futures = _random(60, _FUTURE_LATENT_SHAPE)
    sampler_calls = _record_sampler_arguments(model, monkeypatch)
    generation = {"rng": jax.random.key(1), "num_inference_steps_override": _NUM_SAMPLING_STEPS}

    masked = model.generate_actions(masked_batch, future_video_latents=futures, **generation)
    unmasked = model.generate_actions(batch, future_video_latents=futures, **generation)
    sliced = model.generate_actions(masked_batch, max_actions=1, future_video_latents=futures, **generation)
    first_row_only = model.generate_actions(first_row_of_masked_batch, future_video_latents=futures[:1], **generation)

    masked_call, unmasked_call, sliced_call, first_row_call = sampler_calls
    masked_actions, unmasked_actions = np.asarray(masked.actions), np.asarray(unmasked.actions)
    assert masked_actions.shape == (_BATCH_SIZE, cfg.action_horizon, cfg.action_dim)
    assert np.all(masked_actions[0][:, left_arm_dims] == 0.0)
    assert np.any(masked_actions[0][:, ~left_arm_dims] != 0.0)
    assert np.any(masked_actions[1][:, left_arm_dims] != 0.0)
    assert not np.allclose(masked_actions[0], unmasked_actions[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(masked_actions[1], unmasked_actions[1], rtol=1e-5, atol=1e-6)

    np.testing.assert_array_equal(np.asarray(masked_call["arm_present"]), masked_batch["arm_present"])
    assert unmasked_call["arm_present"] is None
    np.testing.assert_array_equal(np.asarray(sliced_call["arm_present"]), [[False, True]])
    np.testing.assert_array_equal(np.asarray(first_row_call["arm_present"]), [[False, True]])
    assert np.asarray(sliced.actions).shape == (1, cfg.action_horizon, cfg.action_dim)
    assert np.all(np.asarray(sliced.actions)[0][:, left_arm_dims] == 0.0)
    np.testing.assert_allclose(np.asarray(sliced.actions), np.asarray(first_row_only.actions), rtol=1e-5, atol=1e-6)

    # The features are the two grippers, the gravity direction in each wrist frame, then the right gripper's pose in
    # the left gripper's frame: an absent left arm zeroes its own gravity and, with the arm to relate it to gone, the
    # cross-arm pose.
    masked_proprio = np.asarray(masked_call["expert_history_inputs"]["expert_proprio"])
    unmasked_proprio = np.asarray(unmasked_call["expert_history_inputs"]["expert_proprio"])
    sliced_proprio = np.asarray(sliced_call["expert_history_inputs"]["expert_proprio"])
    left_gravity, right_gravity, cross_arm_pose = slice(2, 5), slice(5, 8), slice(8, 17)
    assert masked_proprio.shape == unmasked_proprio.shape == (_BATCH_SIZE, 17)
    np.testing.assert_array_equal(masked_proprio[0, :2], unmasked_proprio[0, :2])
    np.testing.assert_array_equal(masked_proprio[0, right_gravity], unmasked_proprio[0, right_gravity])
    assert np.all(masked_proprio[0, left_gravity] == 0.0)
    assert np.all(masked_proprio[0, cross_arm_pose] == 0.0)
    assert np.any(unmasked_proprio[0, left_gravity] != 0.0)
    assert np.any(unmasked_proprio[0, cross_arm_pose] != 0.0)
    np.testing.assert_allclose(masked_proprio[1], unmasked_proprio[1], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(sliced_proprio, masked_proprio[:1], rtol=1e-6, atol=1e-7)


# =============================================================================
# The L1 experts read the same prompt rows however many prompts the buffer packs
#
# The L1 experts are trained with one prompt slot: the buffer holds the sample's prompt in slot 0 and zeros past it. A
# serving request packs the episode prompt in slot 0 and the video latents' step prompts in more slots behind it, and
# the experts, which take the buffer and slot 0's mask, must read only slot 0's rows in both.
# =============================================================================

_SLOT_ROWS = ((0, 3), (3, 5), (5, 7))
_SERVING_LATENT_SLOTS = (1, 1, 1, 2, 2, 2, 0)
_SERVING_TEXT_FIELDS = {
    "num_latent_text_slots": 5,
    "latent_text_group_size": 1,
    "latent_text_connector_capacity": 5,
    "latent_text_video_capacity": 5,
    "latent_text_prompts_per_sample": None,
    "latent_text_history_prompts": False,
}
_TRAINING_TEXT_FIELDS = {
    "num_latent_text_slots": 1,
    "latent_text_group_size": 1,
    "latent_text_connector_capacity": 1,
    "latent_text_video_capacity": 1,
    "latent_text_prompts_per_sample": None,
    "latent_text_history_prompts": False,
}


def _l1_expert_config(tiny_metadata_path, **overrides) -> _joint_config.JointVideoModelConfig:
    """The L1 regime: one flow expert regressing the action chunk (L1) from the observation and the dataset future."""
    return _config(
        tiny_metadata_path,
        **{
            "mot_config": _flow_only_mot_config(),
            "value_function_config": None,
            "predict_actions": True,
            "action_objective": "l1_regression",
            "expert_video_conditioning": "dataset_t0",
            "video_loss_weight": 0.0,
            **overrides,
        },
    )


def _slot_masks(num_slots: int) -> np.ndarray:
    """`[batch, num_slots, text_seq_len]` masks of the prompts of `_SLOT_ROWS`, one run of rows per slot."""
    rows = np.arange(_TEXT_SEQ_LEN)
    masks = np.zeros((_BATCH_SIZE, num_slots, _TEXT_SEQ_LEN), dtype=bool)
    for slot, (first_row, end_row) in enumerate(_SLOT_ROWS[:num_slots]):
        masks[:, slot] = (rows >= first_row) & (rows < end_row)
    return masks


def _training_packing(features: jax.Array) -> dict[str, jax.Array]:
    """The buffer of one prompt slot: the first prompt's rows and zeros past them."""
    slot_masks = _slot_masks(1)
    return {
        "text_embeddings": jnp.where(jnp.asarray(slot_masks[:, 0])[..., None], features, 0.0),
        "text_embeddings_mask": jnp.asarray(slot_masks[:, 0]),
        "latent_text_masks": jnp.asarray(slot_masks),
        "latent_text_slots": jnp.zeros((_BATCH_SIZE, _NUM_LATENTS), jnp.int32),
    }


def _serving_packing(features: jax.Array) -> dict[str, jax.Array]:
    """The buffer of a serving request: the episode prompt, then the step prompts, in five slots."""
    slot_masks = np.zeros((_BATCH_SIZE, _SERVING_TEXT_FIELDS["num_latent_text_slots"], _TEXT_SEQ_LEN), dtype=bool)
    slot_masks[:, : len(_SLOT_ROWS)] = _slot_masks(len(_SLOT_ROWS))
    return {
        "text_embeddings": features,
        "text_embeddings_mask": jnp.asarray(slot_masks[:, 0]),
        "latent_text_masks": jnp.asarray(slot_masks),
        "latent_text_slots": jnp.tile(jnp.asarray(_SERVING_LATENT_SLOTS, jnp.int32), (_BATCH_SIZE, 1)),
    }


@pytest.fixture
def l1_expert_samplers(tiny_metadata_path, fake_ltx_vae, single_device_mesh):
    """Two models with the same weights: configured as the L1 experts train (one prompt slot) and as a serve twin."""
    del fake_ltx_vae, single_device_mesh
    fields = {"external_video_latents": False, "include_vae": True}
    training = _l1_expert_config(tiny_metadata_path, **fields, **_TRAINING_TEXT_FIELDS).create(jax.random.key(0))
    serving_config = _l1_expert_config(tiny_metadata_path, **fields, **_SERVING_TEXT_FIELDS)
    serving = serving_config.create(jax.random.key(0))
    nnx.update(serving, nnx.state(training, nnx.Param))
    return training, serving, serving_config


def _l1_observation(cfg, packing: dict[str, jax.Array]) -> _model.Observation:
    return dataclasses.replace(_observation(cfg, 10), **packing)


def test_the_experts_sample_the_same_chunk_from_a_buffer_of_one_prompt_and_one_packing_several(l1_expert_samplers):
    training, serving, cfg = l1_expert_samplers
    features = _random(11, (_BATCH_SIZE, cfg.text_seq_len, cfg.text_dim))

    trained_like = _sample(training, _l1_observation(cfg, _training_packing(features)))
    served = _sample(serving, _l1_observation(cfg, _serving_packing(features)))

    assert np.all(np.isfinite(served))
    np.testing.assert_allclose(served, trained_like, rtol=1e-6, atol=1e-7)


def test_the_experts_read_the_rows_slot_zeros_mask_selects_and_not_the_other_slots(l1_expert_samplers):
    _, serving, cfg = l1_expert_samplers
    features = _random(11, (_BATCH_SIZE, cfg.text_seq_len, cfg.text_dim))
    serving_packing = _serving_packing(features)
    observation = _l1_observation(cfg, serving_packing)

    other_prompts_changed = _l1_observation(
        cfg, {**serving_packing, "text_embeddings": features.at[:, 3:].set(_random(12, features[:, 3:].shape))}
    )
    first_prompt_changed = _l1_observation(
        cfg, {**serving_packing, "text_embeddings": features.at[:, :3].set(_random(13, features[:, :3].shape))}
    )
    other_slots_read = dataclasses.replace(observation, latent_text_slots=jnp.zeros_like(observation.latent_text_slots))

    baseline = _sample(serving, observation)
    assert np.abs(baseline).max() > 0
    np.testing.assert_allclose(_sample(serving, other_prompts_changed), baseline, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(_sample(serving, other_slots_read), baseline, rtol=1e-6, atol=1e-7)
    assert not np.allclose(_sample(serving, first_prompt_changed), baseline, rtol=1e-5, atol=1e-6)


def test_the_experts_prefill_gets_the_buffer_and_exactly_slot_zeros_mask(l1_expert_samplers, monkeypatch):
    _, serving, cfg = l1_expert_samplers
    features = _random(11, (_BATCH_SIZE, cfg.text_seq_len, cfg.text_dim))
    observation = _l1_observation(cfg, _serving_packing(features))
    calls = []
    original = serving.backbone.precompute_main_backbone_kv

    def recording(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(serving.backbone, "precompute_main_backbone_kv", recording)

    _sample(serving, observation)

    (call,) = calls
    np.testing.assert_array_equal(np.asarray(call["cross_attn_mask"]), np.asarray(observation.latent_text_masks[:, 0]))
    np.testing.assert_array_equal(np.asarray(call["cross_attn_context"]), np.asarray(observation.text_embeddings))


@pytest.fixture
def l1_expert_trainers(tiny_metadata_path, single_device_mesh):
    """The same experts under both prompt layouts, reading external latents as the producers feed the trainer."""
    del single_device_mesh
    fields = {"external_video_latents": True, "include_vae": False}
    training_config = _l1_expert_config(tiny_metadata_path, **fields, **_TRAINING_TEXT_FIELDS)
    serving_config = _l1_expert_config(tiny_metadata_path, **fields, **_SERVING_TEXT_FIELDS)
    training = training_config.create(jax.random.key(0))
    serving = serving_config.create(jax.random.key(0))
    nnx.update(serving, nnx.state(training, nnx.Param))
    return training, serving, serving_config


def test_the_l1_loss_is_the_same_for_a_one_slot_buffer_and_for_a_buffer_packing_other_prompts(l1_expert_trainers):
    training, serving, cfg = l1_expert_trainers
    transition = _prompted_latent_transition(cfg)
    features = transition.observation.text_embeddings

    def loss(model, packing):
        observation = dataclasses.replace(transition.observation, **packing)
        per_sample_loss, _ = model.compute_loss(
            transition.replace(observation=observation), train=True, rng=jax.random.key(3)
        )
        return np.asarray(per_sample_loss)

    one_slot = loss(training, _training_packing(features))
    packing_others = loss(serving, _serving_packing(features))

    assert np.all(np.isfinite(one_slot))
    assert np.all(one_slot > 0)
    np.testing.assert_allclose(packing_others, one_slot, rtol=1e-6, atol=1e-7)


@pytest.mark.manual
def test_the_full_size_experts_sample_the_same_chunk_from_both_packings():
    """The L1 experts at full size and with their real weights, on the host that holds the merged serve checkpoint.

    Set `OPTIMIST_PARITY_CONFIG` to the serve config's name, `OPTIMIST_PARITY_CHECKPOINT` to the merged step directory,
    and run with JAX_PLATFORMS=cpu (and `XLA_FLAGS=--xla_force_host_platform_device_count=4` for a twin that splits
    its two guidance rows over two tensor pairs) or on the accelerators, which must be free.
    """
    import os

    from optimist.policies import policy as _policy
    from optimist.policies.policy_config import restore_joint_video_model
    from optimist.training import sharding as _sharding
    import optimist.training.config as _training_config

    config = _training_config.get_config(os.environ["OPTIMIST_PARITY_CONFIG"])
    mesh = _policy.make_inference_mesh(1, int(os.environ.get("OPTIMIST_PARITY_TENSOR_DEVICES", "2")))
    model = restore_joint_video_model(
        config, os.environ["OPTIMIST_PARITY_CHECKPOINT"], mesh=mesh, include_decoder=False
    )
    cfg = model.config
    num_slots = cfg.num_latent_text_slots
    assert num_slots is not None
    assert num_slots > 1
    rng = np.random.default_rng(0)
    seq_len = cfg.text_seq_len
    first_prompt_rows, later_prompts_end = 12, 40
    slot_zero_mask = np.arange(seq_len) < first_prompt_rows
    later_rows = (np.arange(seq_len) >= first_prompt_rows) & (np.arange(seq_len) < later_prompts_end)
    features = jnp.asarray(rng.normal(size=(1, seq_len, cfg.text_dim)), dtype=jnp.bfloat16)
    video = jnp.asarray(
        rng.uniform(-1.0, 1.0, (1, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width)), dtype=jnp.float32
    )
    state = jnp.asarray(rng.uniform(-1.0, 1.0, (1, 16)), dtype=jnp.float32)

    def observation(text_embeddings) -> _model.Observation:
        return _model.Observation(
            images={},
            image_masks={},
            state=state,
            text_embeddings=text_embeddings,
            text_embeddings_mask=jnp.asarray(slot_zero_mask)[None],
            observation_video=video,
        )

    one_prompt = observation(jnp.where(jnp.asarray(slot_zero_mask)[None, :, None], features, 0.0))
    several_prompts = observation(jnp.where(jnp.asarray(slot_zero_mask | later_rows)[None, :, None], features, 0.0))
    future_latents = jnp.asarray(
        rng.normal(size=cfg.external_video_latents_spec(batch_size=1)["video_latents"].shape), dtype=jnp.float32
    )

    def sample(candidate) -> np.ndarray:
        with _sharding.set_mesh(mesh):
            return np.asarray(
                model.sample_actions(
                    jax.random.key(0), _value_fn.Transition(observation=candidate), future_video_latents=future_latents
                ).actions
            )

    np.testing.assert_allclose(sample(several_prompts), sample(one_prompt), rtol=1e-3, atol=1e-3)


# =============================================================================
# The flow expert's parameter tree and token layout
# =============================================================================


def _flow_expert_parameter_tree(model) -> dict[str, tuple[tuple[int, ...], str]]:
    """`(shape, dtype)` of every parameter of the model's first expert, keyed by its path inside the expert."""
    marker = "mot_experts/0/"
    return {
        path.split(marker, 1)[1]: (tuple(value.shape), str(value.dtype))
        for path, value in _flat_params(model).items()
        if marker in path
    }


def _expected_flow_expert_parameters(
    *, prefix_hidden_dim: int | None, vector_proprio_dim: int | None = None
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Every parameter of the one-layer flow expert of `_experts_mot_config` in a bfloat16 tiny model, by its path
    inside the expert, as `(shape, dtype)`.

    The weights are bfloat16, except the layer norms, the timestep-modulation table and the text projection of the
    timestep embedder, which are float32. `prefix_hidden_dim` adds the two MLPs that embed the UMI proprio tokens;
    `vector_proprio_dim` adds the linear encoder of a proprio vector of that width into the text width.
    """
    hidden, ffn, inner = _EXPERT_HIDDEN_DIM, 2 * _EXPERT_HIDDEN_DIM, 4 * 16
    action_dim, freq_dim = 7, 32
    compute, full = "bfloat16", "float32"
    expected: dict[str, tuple[tuple[int, ...], str]] = {}

    def add_linear(path: str, in_features: int, out_features: int, dtype: str = compute) -> None:
        expected[f"{path}/kernel"] = ((in_features, out_features), dtype)
        expected[f"{path}/bias"] = ((out_features,), dtype)

    def add_layer_norm(path: str, features: int) -> None:
        expected[f"{path}/layer_norm/scale"] = ((features,), full)
        expected[f"{path}/layer_norm/bias"] = ((features,), full)

    def add_attention(path: str) -> None:
        add_linear(f"{path}/query", hidden, inner)
        add_linear(f"{path}/key", hidden, inner)
        add_linear(f"{path}/value", hidden, inner)
        add_linear(f"{path}/proj_attn", inner, hidden)
        expected[f"{path}/norm_q/scale"] = ((inner,), compute)
        expected[f"{path}/norm_k/scale"] = ((inner,), compute)

    add_linear("action_token_embed/fc1", action_dim, 4 * hidden)
    add_linear("action_token_embed/fc2", 4 * hidden, hidden)
    add_linear("condition_embedder/time_embedder/linear_1", freq_dim, hidden)
    add_linear("condition_embedder/time_embedder/linear_2", hidden, hidden)
    add_linear("condition_embedder/time_proj", hidden, 6 * hidden)
    add_linear("condition_embedder/text_embedder/linear_1", _TEXT_DIM, hidden, full)
    add_linear("condition_embedder/text_embedder/linear_2", hidden, hidden, full)
    add_linear("velocity_heads/0", hidden, action_dim)
    expected["modulation_table"] = ((1, 1, 6, hidden), full)
    add_attention("layers/0/self_attn")
    add_attention("layers/0/cross_attn")
    add_layer_norm("layers/0/norm2", hidden)
    add_linear("layers/0/ffn/act_fn/proj", hidden, ffn)
    add_linear("layers/0/ffn/proj_out", ffn, hidden)
    if prefix_hidden_dim is not None:
        for name, input_dim in (("proprio_prefix_current_embed", 20), ("proprio_prefix_lag_embed", 38)):
            add_linear(f"{name}/fc1", input_dim, prefix_hidden_dim)
            add_layer_norm(f"{name}/norm", prefix_hidden_dim)
            add_linear(f"{name}/fc2", prefix_hidden_dim, hidden)
    if vector_proprio_dim is not None:
        add_linear("proprio_encoder", vector_proprio_dim, _TEXT_DIM)
    return expected


def _assert_parameter_tree(actual: dict, expected: dict) -> None:
    assert actual == expected, (
        f"missing {sorted(set(expected) - set(actual))}; unexpected {sorted(set(actual) - set(expected))}; "
        f"changed {sorted(path for path in set(actual) & set(expected) if actual[path] != expected[path])}; "
        f"actual tree {sorted(actual.items())}"
    )


@pytest.mark.parametrize("action_objective", ["flow", "l1_regression"])
def test_legacy_umi_tokens_flow_expert_parameters_are_a_plain_flow_expert_plus_two_prefix_mlps(
    tiny_metadata_path, tmp_path, single_device_mesh, action_objective
):
    del single_device_mesh
    cfg = _umi_tokens_flow_config(tiny_metadata_path, tmp_path, dtype="bfloat16", action_objective=action_objective)

    model = cfg.create(jax.random.key(0))

    assert not [path for path in _flat_params(model) if "mot_experts/1/" in path]
    _assert_parameter_tree(
        _flow_expert_parameter_tree(model), _expected_flow_expert_parameters(prefix_hidden_dim=_UMI_PREFIX_HIDDEN_DIM)
    )


def test_parameter_paths_of_an_action_history_flow_expert_are_those_of_a_plain_flow_expert(
    tiny_metadata_path, single_device_mesh
):
    del single_device_mesh
    cfg = _config(
        tiny_metadata_path,
        value_function_config=None,
        mot_config=_flow_only_mot_config(),
        expert_history=_expert_history(action_steps=3),
        predict_actions=True,
        expert_video_conditioning="dataset_t0",
        video_loss_weight=0.0,
        external_video_latents=True,
        include_vae=False,
        dtype="bfloat16",
    )

    model = cfg.create(jax.random.key(0))

    _assert_parameter_tree(_flow_expert_parameter_tree(model), _expected_flow_expert_parameters(prefix_hidden_dim=None))


def test_parameter_paths_of_an_action_history_flow_expert_with_gripper_pose_proprio_add_its_linear_encoder(
    tiny_metadata_path, single_device_mesh
):
    del single_device_mesh
    cfg = _config(
        tiny_metadata_path,
        value_function_config=None,
        mot_config=_flow_only_mot_config(),
        expert_history=_expert_history(action_steps=3),
        predict_actions=True,
        action_gripper_conditioning=True,
        expert_relative_gripper_pose_conditioning=True,
        expert_video_conditioning="dataset_t0",
        video_loss_weight=0.0,
        external_video_latents=True,
        include_vae=False,
        dtype="bfloat16",
    )

    model = cfg.create(jax.random.key(0))

    assert cfg.expert_proprio_dim == 11
    _assert_parameter_tree(
        _flow_expert_parameter_tree(model),
        _expected_flow_expert_parameters(prefix_hidden_dim=None, vector_proprio_dim=11),
    )


def _segment_starts(cfg: _joint_config.JointVideoModelConfig) -> tuple[int, ...]:
    """Where each segment of the flow expert's tokens starts, then the token count: clean action steps, current
    proprio, proprio lags, chunk, readouts, total."""
    (flow,) = cfg.resolved_mot_config.experts
    offsets = flow.segment_offsets(cfg.action_horizon)
    return (
        offsets.clean_prefix,
        offsets.proprio_current,
        offsets.proprio_lags,
        offsets.chunk,
        offsets.readouts,
        offsets.total,
    )


def test_legacy_umi_tokens_lead_the_chunk_after_the_action_history_current_state_first_then_the_lags(
    tiny_metadata_path,
):
    tokens_only = _umi_flow_config(tiny_metadata_path)
    with_action_history = _umi_flow_config(
        tiny_metadata_path, expert_history=_expert_history(action_steps=3, state=_UMI_STATE_HISTORY)
    )

    assert tokens_only.action_horizon == 4
    assert _segment_starts(tokens_only) == (0, 0, 1, 4, 8, 8)
    assert _segment_starts(with_action_history) == (0, 3, 4, 7, 11, 11)


def test_action_history_steps_lead_the_chunk_of_a_flow_expert(tiny_metadata_path):
    cfg = _config(
        tiny_metadata_path,
        value_function_config=None,
        mot_config=_flow_only_mot_config(),
        expert_history=_expert_history(action_steps=3),
        predict_actions=True,
        expert_video_conditioning="dataset_t0",
        video_loss_weight=0.0,
    )

    clean_prefix_start, _, _, chunk_start, readouts_start, num_tokens = _segment_starts(cfg)

    assert (clean_prefix_start, chunk_start, readouts_start, num_tokens) == (0, 3, 7, 7)


def test_the_action_history_derives_the_flow_experts_clean_prefix_steps(tiny_metadata_path):
    cfg = _joint_model_with_both_experts(tiny_metadata_path, expert_history=_expert_history(action_steps=3))

    flow, value = cfg.resolved_mot_config.experts
    authored_flow, authored_value = cfg.mot_config.experts
    assert (flow.clean_prefix_steps, value.clean_prefix_steps) == (3, 0)
    assert (authored_flow.clean_prefix_steps, authored_value.clean_prefix_steps) == (0, 0)
    assert dataclasses.replace(flow, clean_prefix_steps=0) == authored_flow
    assert value == authored_value


# =============================================================================
# Combinations the history settings refuse
# =============================================================================


def test_the_state_history_tokens_need_the_gripper_proprio(tiny_metadata_path):
    _umi_flow_config(tiny_metadata_path)
    with pytest.raises(ValueError, match="requires action_gripper_conditioning"):
        _umi_flow_config(tiny_metadata_path, action_gripper_conditioning=False)


def test_a_value_expert_spec_refuses_a_clean_action_prefix():
    _, value = _experts_mot_config().experts

    dataclasses.replace(value, name="value_without_history", clean_prefix_steps=0)
    with pytest.raises(ValueError, match="clean_prefix_steps needs a flow expert"):
        dataclasses.replace(value, clean_prefix_steps=2)


# =============================================================================
# The flow expert's inputs under each history setting
#
# A batch of observations that differ in every row: states and lag rows, action-history steps and pad masks, and the
# text, observation latents and action targets the expert is trained and sampled with. Each expectation is built in
# numpy from those inputs, so an input that reaches the expert in another row, lag or step, or in another dtype,
# changes a compared value.
# =============================================================================

_SENTINEL_NUM_ROWS = 4
_SENTINEL_ACTION_HISTORY_STEPS = 3
_SENTINEL_ACTION_DIM = 7
_SENTINEL_ACTION_HORIZON = 4
_SENTINEL_STATE_HISTORY_IS_PAD = np.asarray(
    [[False, False, True], [False, True, True], [False, False, False], [True, True, True]]
)
_SENTINEL_ACTION_HISTORY_IS_PAD = np.asarray(
    [[True, False, False], [True, True, False], [False, False, False], [True, True, True]]
)
# The entries of a flow input that hold the UMI features scaled by the frozen statistics.
_UMI_SCALED_ENTRIES = frozenset({"proprio_prefix_current", "proprio_prefix_lags"})


@dataclasses.dataclass(frozen=True)
class _HistoryCase:
    """Which proprio and history inputs a flow expert reads, and the dtype of its model."""

    gripper_conditioning: bool
    relative_gripper_pose: bool
    action_history_steps: int
    state_history: bool
    model_dtype: str


_NO_HISTORY = _HistoryCase(
    gripper_conditioning=True,
    relative_gripper_pose=True,
    action_history_steps=0,
    state_history=False,
    model_dtype="bfloat16",
)
_NO_HISTORY_NO_GRIPPER = _HistoryCase(
    gripper_conditioning=False,
    relative_gripper_pose=False,
    action_history_steps=0,
    state_history=False,
    model_dtype="float32",
)
_ACTION_HISTORY = _HistoryCase(
    gripper_conditioning=True,
    relative_gripper_pose=True,
    action_history_steps=_SENTINEL_ACTION_HISTORY_STEPS,
    state_history=False,
    model_dtype="float32",
)
_LEGACY_STATE_HISTORY = _HistoryCase(
    gripper_conditioning=True,
    relative_gripper_pose=False,
    action_history_steps=0,
    state_history=True,
    model_dtype="float32",
)
_ACTION_AND_LEGACY_STATE_HISTORY = _HistoryCase(
    gripper_conditioning=True,
    relative_gripper_pose=False,
    action_history_steps=_SENTINEL_ACTION_HISTORY_STEPS,
    state_history=True,
    model_dtype="bfloat16",
)


@dataclasses.dataclass(frozen=True)
class _SentinelBatch:
    """`_SENTINEL_NUM_ROWS` observations with their action targets and histories. When the case reads a state history,
    also the UMI proprio their states scale to under the statistics written at `statistics_path`."""

    state: np.ndarray
    state_history: np.ndarray
    state_history_is_pad: np.ndarray
    action_history: np.ndarray
    action_history_is_pad: np.ndarray
    actions: np.ndarray
    statistics_path: str | None
    scaled_umi_features: np.ndarray | None


def _sentinel_gripper_openings(index: int) -> np.ndarray:
    return np.asarray([2 * index + 1, 2 * index + 2], dtype=np.float32) / 32.0


def _sentinel_batch(
    tmp_path,
    case: _HistoryCase,
    *,
    state_history_is_pad: np.ndarray = _SENTINEL_STATE_HISTORY_IS_PAD,
    action_history_is_pad: np.ndarray = _SENTINEL_ACTION_HISTORY_IS_PAD,
) -> _SentinelBatch:
    """Row `r`'s current gripper openings, and then those of its lags, are `(2 n + 1, 2 n + 2) / 32` for the running
    index `n` of `r * (lags + 1)` and on. Every action-history value `21 r + 7 s + d + 1` and every action target
    `28 r + 7 s + d + 1` is unique to its row, step and dimension, and a whole number below 256 that bfloat16 holds.

    A case that reads a state history or the relative gripper pose gets poses on which the features are exact in
    float32; a state history also gets per-column statistics written around them in a file at `statistics_path`.
    """
    rng = np.random.default_rng(3)
    num_lags = len(_UMI_LAG_SECONDS)
    if case.state_history or case.relative_gripper_pose:
        state = _umi_proprio_testing.exact_umi_states(rng, (_SENTINEL_NUM_ROWS,))
        state_history = _umi_proprio_testing.exact_umi_states(rng, (_SENTINEL_NUM_ROWS, num_lags))
    else:
        state = _unified_states(rng, (_SENTINEL_NUM_ROWS,))
        state_history = _unified_states(rng, (_SENTINEL_NUM_ROWS, num_lags))
    for row in range(_SENTINEL_NUM_ROWS):
        first_index = row * (num_lags + 1)
        state[row, 14:16] = _sentinel_gripper_openings(first_index)
        for lag in range(num_lags):
            state_history[row, lag, 14:16] = _sentinel_gripper_openings(first_index + 1 + lag)
    action_history = np.asarray(
        [
            [
                [21.0 * row + 7.0 * step + dimension + 1.0 for dimension in range(_SENTINEL_ACTION_DIM)]
                for step in range(_SENTINEL_ACTION_HISTORY_STEPS)
            ]
            for row in range(_SENTINEL_NUM_ROWS)
        ],
        dtype=np.float32,
    )
    actions = np.asarray(
        [
            [
                [28.0 * row + 7.0 * step + dimension + 1.0 for dimension in range(_SENTINEL_ACTION_DIM)]
                for step in range(_SENTINEL_ACTION_HORIZON)
            ]
            for row in range(_SENTINEL_NUM_ROWS)
        ],
        dtype=np.float32,
    )
    statistics_path, scaled_umi_features = None, None
    if case.state_history:
        features = _umi_proprio_testing.umi_features_reference(state, state_history)
        q01, q99 = _umi_proprio_testing.legacy_umi_statistics_around(features, rng)
        statistics_path = _umi_proprio_testing.write_v1_umi_statistics_json(
            tmp_path / "sentinel_statistics.json", _UMI_LAG_SECONDS, q01, q99
        )
        center, scale = _umi_proprio_testing.umi_scaling_reference(q01, q99, num_lags)
        scaled_umi_features = _umi_proprio_testing.umi_scaled_reference(features, center, scale)
    return _SentinelBatch(
        state=state,
        state_history=state_history,
        state_history_is_pad=np.asarray(state_history_is_pad),
        action_history=action_history,
        action_history_is_pad=np.asarray(action_history_is_pad),
        actions=actions,
        statistics_path=statistics_path,
        scaled_umi_features=scaled_umi_features,
    )


def _relative_gripper_pose_reference(state: np.ndarray) -> np.ndarray:
    """The right gripper's pose in the left gripper's frame, `[position, first two rotation columns]` of each row."""
    state = np.asarray(state, dtype=np.float64)
    rotation = _umi_proprio_testing.umi_rotation_matrix_reference
    return _umi_proprio_testing.umi_relative_pose_reference(
        state[:, 0:3], rotation(state[:, 6:10]), state[:, 3:6], rotation(state[:, 10:14])
    )


def _expected_flow_entries(case: _HistoryCase, batch: _SentinelBatch) -> dict[str, np.ndarray]:
    """What the flow expert of `case` is handed for each observation row, under the names of its flow input and in
    the dtype each has: the UMI tokens in float32 whatever the model dtype, the vector proprio and the clean action
    prefix in the model dtype, the pad masks bool."""
    model_dtype = jnp.dtype(case.model_dtype)
    entries: dict[str, np.ndarray] = {}
    if case.state_history:
        scaled = batch.scaled_umi_features
        assert scaled is not None
        entries["proprio_prefix_current"] = scaled[:, :20]
        entries["proprio_prefix_lags"] = scaled[:, 20:].reshape(_SENTINEL_NUM_ROWS, len(_UMI_LAG_SECONDS), 38)
        entries["proprio_prefix_lags_is_pad"] = batch.state_history_is_pad
    elif case.gripper_conditioning:
        proprio = batch.state[:, 14:16].astype(np.float64)
        if case.relative_gripper_pose:
            proprio = np.concatenate([proprio, _relative_gripper_pose_reference(batch.state)], axis=-1)
        entries["expert_proprio"] = proprio.astype(np.float32).astype(model_dtype)
    if case.action_history_steps:
        entries["clean_prefix"] = batch.action_history.astype(model_dtype)
        entries["clean_prefix_is_pad"] = batch.action_history_is_pad
    return entries


def _history_case_config(
    tiny_metadata_path, statistics_path: str | None, case: _HistoryCase, *, sampling: bool, **overrides
) -> _joint_config.JointVideoModelConfig:
    """A flow expert reading the inputs of `case` and regressing the action chunk. For training it reads the dataset
    future from external latents and trains on every other row of the batch; for sampling it reads the observation
    alone and encodes it itself."""
    state_history = (
        dataclasses.replace(_UMI_STATE_HISTORY, scaling_path=statistics_path) if case.state_history else None
    )
    kwargs = {
        "value_function_config": None,
        "predict_actions": True,
        "action_gripper_conditioning": case.gripper_conditioning,
        "expert_relative_gripper_pose_conditioning": case.relative_gripper_pose,
        "expert_history": _expert_history(action_steps=case.action_history_steps, state=state_history),
        "action_objective": "l1_regression",
        "dtype": case.model_dtype,
        "video_loss_weight": 1.0,
    }
    if sampling:
        kwargs.update(
            mot_config=_observation_only_mot_config(),
            expert_video_conditioning="none",
            external_video_latents=False,
            include_vae=True,
        )
    else:
        kwargs.update(
            mot_config=_flow_only_mot_config(),
            expert_video_conditioning="dataset_t0",
            action_flow_batch_size=_SENTINEL_NUM_ROWS // 2,
            external_video_latents=True,
            include_vae=False,
        )
    kwargs.update(overrides)
    return _config(tiny_metadata_path, **kwargs)


def _sentinel_text_mask(cfg: _joint_config.JointVideoModelConfig, observation_of_row: np.ndarray) -> np.ndarray:
    """Prompt masks that keep every position of the even observations and the first three of the odd ones."""
    sequence_lengths = np.asarray(
        [[cfg.text_seq_len if observation % 2 == 0 else 3] for observation in observation_of_row]
    )
    return np.arange(cfg.text_seq_len)[None, :] < sequence_lengths


def _identifier_text(
    cfg: _joint_config.JointVideoModelConfig, observation_of_row: np.ndarray, sign: float
) -> np.ndarray:
    """Text features filled with `sign * (observation + 1)`, so a row says which observation's prompt it is."""
    identifiers = (sign * (np.asarray(observation_of_row) + 1.0)).astype(np.float32)
    return np.broadcast_to(identifiers[:, None, None], (len(identifiers), cfg.text_seq_len, cfg.text_dim))


def _sentinel_training_transition(
    cfg: _joint_config.JointVideoModelConfig, case: _HistoryCase, batch: _SentinelBatch
) -> _value_fn.Transition:
    """The transition the data loader's batch becomes, with the history keys the loader emits for `case`.

    The pad masks arrive as 0/1 integers, so `Transition.from_batch` is what makes them bool, and is checked as such
    before anything downstream recasts them. Observation latents are filled with `10 * (observation + 1)` and the
    dataset future latents with `16 * (observation + 1)`.
    """
    observation_of_row = np.arange(_SENTINEL_NUM_ROWS)
    latent_spec = cfg.external_video_latents_spec(batch_size=_SENTINEL_NUM_ROWS)
    observation_identifiers = (10.0 * (observation_of_row + 1.0)).astype(np.float32)[:, None, None, None, None]
    future_identifiers = (16.0 * (observation_of_row + 1.0)).astype(np.float32)[:, None, None, None, None]
    loader_batch = {
        "state": batch.state,
        "actions": batch.actions,
        "text_embeddings": _identifier_text(cfg, observation_of_row, 1.0),
        "text_embeddings_mask": _sentinel_text_mask(cfg, observation_of_row),
        "observation_latents": np.broadcast_to(observation_identifiers, latent_spec["observation_latents"].shape),
        "video_latents": np.broadcast_to(future_identifiers, latent_spec["video_latents"].shape),
        "video_latents_is_pad": np.zeros(latent_spec["video_latents_is_pad"].shape, dtype=np.bool_),
    }
    if case.state_history:
        loader_batch["state_history"] = batch.state_history
        loader_batch["state_history_is_pad"] = batch.state_history_is_pad.astype(np.int32)
    if case.action_history_steps:
        loader_batch["action_history"] = batch.action_history
        loader_batch["action_history_is_pad"] = batch.action_history_is_pad.astype(np.int32)
    transition = _value_fn.Transition.from_batch(loader_batch)
    if case.state_history:
        assert transition.observation.state_history_is_pad.dtype == jnp.bool_
        np.testing.assert_array_equal(transition.observation.state_history_is_pad, batch.state_history_is_pad)
    if case.action_history_steps:
        assert transition.action_history_is_pad.dtype == jnp.bool_
        np.testing.assert_array_equal(transition.action_history_is_pad, batch.action_history_is_pad)
    return transition


def _assert_flow_input_rows(
    flow_input: dict, expected_entries: dict[str, np.ndarray], observation_of_row: np.ndarray
) -> None:
    """The flow input holds exactly the entries `expected_entries` names, and its row `i` carries the values, in the
    dtype, that observation `observation_of_row[i]` has. The scaled UMI features are compared within one float32 step
    (see `assert_scaled_within_one_ulp`); every other entry must be equal."""
    assert set(flow_input) == {"noised_input", "diffusion_timestep", *expected_entries}
    assert flow_input["noised_input"].shape[0] == len(observation_of_row)
    for name, per_observation in expected_entries.items():
        expected = per_observation[observation_of_row]
        actual = np.asarray(flow_input[name])
        assert actual.dtype == expected.dtype, name
        if name in _UMI_SCALED_ENTRIES:
            _umi_proprio_testing.assert_scaled_within_one_ulp(actual, expected)
        else:
            np.testing.assert_array_equal(actual.astype(np.float32), expected.astype(np.float32), err_msg=name)


def _assert_conditioning_rows(
    cfg: _joint_config.JointVideoModelConfig,
    *,
    text_emb: jax.Array,
    text_mask: jax.Array,
    obs_latents: jax.Array,
    observation_of_row: np.ndarray,
) -> None:
    """The rows of the training conditioning are the observations `observation_of_row`: their prompts, prompt masks
    and observation latents."""
    text = np.asarray(text_emb).astype(np.float32)
    np.testing.assert_array_equal(text, np.broadcast_to((observation_of_row + 1.0)[:, None, None], text.shape))
    np.testing.assert_array_equal(np.asarray(text_mask), _sentinel_text_mask(cfg, observation_of_row))
    latents = np.asarray(obs_latents).astype(np.float32)
    latent_identifiers = (10.0 * (observation_of_row + 1.0))[:, None, None, None, None]
    np.testing.assert_array_equal(latents, np.broadcast_to(latent_identifiers, latents.shape))


def _assert_objective_inputs(
    cfg: _joint_config.JointVideoModelConfig,
    flow_input: dict,
    action_target: jax.Array,
    batch: _SentinelBatch,
    observation_of_row: np.ndarray,
    *,
    l1_objective: bool,
    noise_key: jax.Array | None = None,
    timesteps: np.ndarray | None = None,
) -> None:
    """The noised chunk and the target the action objective gives each row, for the chunks of `observation_of_row`.

    L1 regression feeds the expert an all-zero chunk at the maximum timestep and trains it towards the chunk itself.
    The flow objective feeds `(1 - sigma) * chunk + sigma * noise` at the row's timestep and trains towards
    `noise - chunk`. With `noise_key`, the key the flow input was sampled with, the noise is what that key draws for
    these rows; without it, it is the noise the target implies, which still ties each row's noised chunk to its own
    chunk and timestep. Both are compared within the rounding of the model dtype: a bfloat16 value is off by up to
    2^-8 of its magnitude, so the target, the noised chunk and the noise implied by the target together stay within
    the 2^-7 of the summed magnitudes that `tolerance` allows.
    """
    model_dtype = jnp.dtype(cfg.dtype)
    chunk = batch.actions[observation_of_row][:, None].astype(model_dtype).astype(np.float32)
    target = np.asarray(action_target).astype(np.float32)
    noised = np.asarray(flow_input["noised_input"]).astype(np.float32)
    timestep = np.asarray(flow_input["diffusion_timestep"])
    if l1_objective:
        np.testing.assert_array_equal(timestep, float(cfg.flow_num_train_timesteps))
        np.testing.assert_array_equal(noised, 0.0)
        np.testing.assert_array_equal(target, chunk)
        return
    if timesteps is not None:
        np.testing.assert_array_equal(timestep, timesteps)
    if noise_key is None:
        noise = target + chunk
    else:
        drawn = jax.random.normal(jax.random.split(noise_key, 3)[0], chunk.shape, dtype=jnp.float32)
        noise = np.asarray(drawn.astype(model_dtype)).astype(np.float32)
    sigma = (timestep / np.float32(cfg.flow_num_train_timesteps))[:, None, None, None]
    tolerance = (2.0**-7 if cfg.dtype == "bfloat16" else 1e-5) * (np.abs(chunk) + np.abs(noise)) + 1e-6
    np.testing.assert_array_less(np.abs(noised - ((1.0 - sigma) * chunk + sigma * noise)), tolerance)
    if noise_key is not None:
        np.testing.assert_array_less(np.abs(target - (noise - chunk)), tolerance)


_FLOW_TRAINING_TIMESTEPS = np.asarray([100.0, 300.0, 500.0, 700.0], dtype=np.float32)


def _sample_flow_rows(
    model, transition: _value_fn.Transition, inputs, rows: np.ndarray, *, l1_objective: bool
) -> tuple[dict, jax.Array]:
    """The flow input and the action target `_sample_action_flow` gives `transition` under the key 0: at the timesteps
    `_FLOW_TRAINING_TIMESTEPS[rows]` for the flow objective, which the L1 objective does not take."""
    timestep_arguments = {} if l1_objective else {"action_timestep": jnp.asarray(_FLOW_TRAINING_TIMESTEPS[rows])}
    flow_expert_inputs, action_target, *_ = _losses._sample_action_flow(
        model, jax.random.key(0), transition, inputs, train=True, **timestep_arguments
    )
    (flow_input,) = flow_expert_inputs.values()
    return flow_input, action_target


def _check_training_rows(model, cfg, case: _HistoryCase, batch: _SentinelBatch, *, l1_objective: bool = True) -> None:
    expected_entries = _expected_flow_entries(case, batch)
    transition = _sentinel_training_transition(cfg, case, batch)
    all_rows = np.arange(_SENTINEL_NUM_ROWS)
    if case.state_history:
        scaled = batch.scaled_umi_features
        assert scaled is not None
        # The features differ below bfloat16 resolution, so casting them to a bfloat16 model's dtype changes them by
        # more than the tolerance they are compared within.
        bfloat16_roundtrip = scaled.astype(jnp.dtype("bfloat16")).astype(np.float32)
        with pytest.raises(AssertionError):
            np.testing.assert_array_max_ulp(bfloat16_roundtrip, scaled, maxulp=1)

    inputs = model.prepare_observation_conditioning(transition)
    subset_transition, subset_inputs, row_stride = _losses._action_flow_subset(model, transition, inputs)
    assert row_stride == 2
    for sampled_transition, sampled_inputs, rows in (
        (transition, inputs, all_rows),
        (subset_transition, subset_inputs, all_rows[::row_stride]),
    ):
        flow_input, action_target = _sample_flow_rows(
            model, sampled_transition, sampled_inputs, rows, l1_objective=l1_objective
        )
        _assert_flow_input_rows(flow_input, expected_entries, rows)
        _assert_conditioning_rows(
            cfg,
            text_emb=sampled_inputs.text_emb,
            text_mask=sampled_inputs.text_mask,
            obs_latents=sampled_inputs.obs_latents,
            observation_of_row=rows,
        )
        _assert_objective_inputs(
            cfg,
            flow_input,
            action_target,
            batch,
            rows,
            l1_objective=l1_objective,
            noise_key=jax.random.key(0),
            timesteps=None if l1_objective else _FLOW_TRAINING_TIMESTEPS[rows],
        )


class _ReachedTheBackboneError(Exception):
    """Raised by a stand-in backbone to stop a loss before its forward."""


def _check_loss_hands_the_backbone_its_rows(
    model, cfg, case: _HistoryCase, batch: _SentinelBatch, monkeypatch, *, l1_objective: bool
) -> None:
    """`compute_loss` on the batch hands the one backbone forward every observation's prompt, observation latents and
    action chunk and, for the strided rows the flow expert trains on, those rows' dataset-future latents, flow input and
    action targets, all of the same observations. The backbone is a stand-in that records its arguments and stops the
    loss before the forward; the flow sampling is recorded, not replaced."""
    transition = _sentinel_training_transition(cfg, case, batch)
    backbone_calls: list[dict[str, Any]] = []
    flow_samples: list[tuple[Any, Any, Any]] = []
    sample_action_flow = _losses._sample_action_flow

    def recording_sample_action_flow(model, rng, sampled_transition, sampled_inputs, **kwargs):
        outputs = sample_action_flow(model, rng, sampled_transition, sampled_inputs, **kwargs)
        flow_samples.append((sampled_transition, sampled_inputs, outputs))
        return outputs

    def stopping_backbone(backbone, **kwargs):
        del backbone
        backbone_calls.append(kwargs)
        raise _ReachedTheBackboneError

    monkeypatch.setattr(_losses, "_sample_action_flow", recording_sample_action_flow)
    monkeypatch.setattr(type(model.backbone), "__call__", stopping_backbone)

    with pytest.raises(_ReachedTheBackboneError):
        model.compute_loss(transition, train=True, rng=jax.random.key(3))

    (backbone_arguments,) = backbone_calls
    ((subset_transition, subset_inputs, flow_outputs),) = flow_samples
    flow_expert_inputs, action_target, *_ = flow_outputs
    all_rows = np.arange(_SENTINEL_NUM_ROWS)
    _assert_conditioning_rows(
        cfg,
        text_emb=backbone_arguments["cross_attn_context"],
        text_mask=backbone_arguments["cross_attn_mask"],
        obs_latents=backbone_arguments["observation_latents"],
        observation_of_row=all_rows,
    )
    np.testing.assert_array_equal(np.asarray(backbone_arguments["actions"]).astype(np.float32), batch.actions[:, None])

    flow_subset = backbone_arguments["action_flow_subset"]
    row_stride = _SENTINEL_NUM_ROWS // cfg.action_flow_batch_size
    subset_rows = all_rows[::row_stride]
    assert flow_subset.row_stride == row_stride
    assert flow_subset.flow_expert_inputs is flow_expert_inputs
    (subset_flow_input,) = flow_expert_inputs.values()
    _assert_flow_input_rows(subset_flow_input, _expected_flow_entries(case, batch), subset_rows)
    _assert_conditioning_rows(
        cfg,
        text_emb=subset_inputs.text_emb,
        text_mask=subset_inputs.text_mask,
        obs_latents=subset_inputs.obs_latents,
        observation_of_row=subset_rows,
    )
    np.testing.assert_array_equal(np.asarray(subset_transition.action).astype(np.float32), batch.actions[subset_rows])
    future_latents = np.asarray(flow_subset.video_latents).astype(np.float32)
    future_identifiers = (16.0 * (subset_rows + 1.0))[:, None, None, None, None]
    np.testing.assert_array_equal(future_latents, np.broadcast_to(future_identifiers, future_latents.shape))
    np.testing.assert_array_equal(np.asarray(flow_subset.timesteps), 0.0)
    _assert_objective_inputs(cfg, subset_flow_input, action_target, batch, subset_rows, l1_objective=l1_objective)


class _SamplerSeams:
    """What a sampler hands the backbone while it runs: each main-backbone cache it builds, each cache it extends with
    the future video, and each cached forward of the flow expert. With `allow_cache_build` off, building a cache
    fails, as it must when the sampler is given one. With `traced_expert_steps` the expert runs inside a scan, where
    its inputs are tracers, so each executed step's flow input is read through a host callback into
    `step_flow_inputs`. `expert_stand_in` replaces the cached expert forward; the arguments it is called with are
    recorded all the same."""

    def __init__(
        self,
        model,
        monkeypatch,
        *,
        allow_cache_build: bool = True,
        traced_expert_steps: bool = False,
        expert_stand_in=None,
    ) -> None:
        self.precompute_calls: list[dict[str, Any]] = []
        self.precompute_returns: list[tuple[Any, Any]] = []
        self.extend_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.extend_returns: list[tuple[Any, Any]] = []
        self.expert_calls: list[dict[str, Any]] = []
        self.step_flow_inputs: list[dict[str, np.ndarray]] = []
        backbone = model.backbone
        precompute = backbone.precompute_main_backbone_kv
        extend = backbone.extend_observation_cache_with_video
        run_expert = backbone.run_flow_expert_from_cached_kv if expert_stand_in is None else expert_stand_in

        def record_step(flow_input) -> None:
            self.step_flow_inputs.append({name: np.asarray(value) for name, value in flow_input.items()})

        def recording_precompute(*args, **kwargs):
            assert allow_cache_build, "The sampler built a main-backbone cache although it was given one."
            self.precompute_calls.append(kwargs)
            self.precompute_returns.append(precompute(*args, **kwargs))
            return self.precompute_returns[-1]

        def recording_extend(*args, **kwargs):
            self.extend_calls.append((args, kwargs))
            self.extend_returns.append(extend(*args, **kwargs))
            return self.extend_returns[-1]

        def recording_run_expert(prepared_inputs, cached_kv, flow_expert_inputs, **kwargs):
            (flow_input,) = flow_expert_inputs.values()
            if traced_expert_steps:
                jax.debug.callback(record_step, flow_input)
                recorded_flow_input = None
            else:
                recorded_flow_input = {name: np.asarray(value) for name, value in flow_input.items()}
            self.expert_calls.append(
                {
                    "prepared_inputs": prepared_inputs,
                    "cached_kv": cached_kv,
                    "flow_input": recorded_flow_input,
                    "kwargs": kwargs,
                }
            )
            return run_expert(prepared_inputs, cached_kv, flow_expert_inputs, **kwargs)

        monkeypatch.setattr(backbone, "precompute_main_backbone_kv", recording_precompute)
        monkeypatch.setattr(backbone, "extend_observation_cache_with_video", recording_extend)
        monkeypatch.setattr(backbone, "run_flow_expert_from_cached_kv", recording_run_expert)


def _sentinel_video_constants(observation_of_row: np.ndarray) -> np.ndarray:
    """The constant that the video of each sentinel observation holds: `(observation - 1.5) / 4`."""
    return ((np.asarray(observation_of_row) - 1.5) / 4.0).astype(np.float32)


def _assert_latents_of_the_videos(
    cfg: _joint_config.JointVideoModelConfig, latents: np.ndarray, observation_of_row: np.ndarray
) -> None:
    """Row `i` of `latents` is the observation latents of the sentinel video of observation `observation_of_row[i]`.

    The stand-in VAE turns a constant video into latents of that constant in every channel and slot, and the encode
    normalizes each channel with the mean and std of the backbone metadata file, which is read here and not through
    the model. Neighboring observations are at least 0.16 apart after the normalization, far outside the tolerance.
    """
    with open(cfg.backbone.backbone_kwargs_path) as metadata_file:
        vae_config = json.load(metadata_file)["vae_config"]
    mean = np.asarray(vae_config["latents_mean"], dtype=np.float32)
    std = np.asarray(vae_config["latents_std"], dtype=np.float32)
    normalised = (_sentinel_video_constants(observation_of_row)[:, None] - mean[None, :]) / std[None, :]
    expected = np.broadcast_to(normalised[:, :, None, None, None], latents.shape)
    if cfg.dtype == "bfloat16":
        np.testing.assert_allclose(latents, expected, rtol=2.0**-7, atol=1e-2)
    else:
        np.testing.assert_allclose(latents, expected, rtol=1e-5, atol=1e-6)


def _assert_cache_holds_the_observations(
    seams: _SamplerSeams,
    cfg: _joint_config.JointVideoModelConfig,
    *,
    observations: np.ndarray,
    halves: int,
    samples_per_observation: int,
) -> None:
    """The one cache the sampler built holds `halves` guidance halves of the `observations`, conditional rows first:
    their prompts, prompt masks and observation latents, each equal to what that observation's own prompt and video
    give. Every cached forward of the flow expert read exactly that cache, with `samples_per_observation` of its rows
    per cached row."""
    (precompute_call,) = seams.precompute_calls
    (precompute_return,) = seams.precompute_returns
    cache_observations = np.tile(observations, halves)

    context = np.asarray(precompute_call["cross_attn_context"]).astype(np.float32)
    identifiers = np.concatenate([observations + 1.0, -(observations + 1.0)])[: len(cache_observations)]
    np.testing.assert_array_equal(context, np.broadcast_to(identifiers[:, None, None], context.shape))
    np.testing.assert_array_equal(
        np.asarray(precompute_call["cross_attn_mask"]), _sentinel_text_mask(cfg, cache_observations)
    )
    _assert_latents_of_the_videos(
        cfg, np.asarray(precompute_call["observation_latents"]).astype(np.float32), cache_observations
    )
    assert precompute_call["proprio"] is None
    assert seams.expert_calls
    for expert_call in seams.expert_calls:
        assert expert_call["prepared_inputs"] is precompute_return[0]
        assert expert_call["cached_kv"] is precompute_return[1]
        assert expert_call["kwargs"]["samples_per_observation"] == samples_per_observation


def _assert_expert_call_sees_the_observations(
    seams: _SamplerSeams,
    cfg: _joint_config.JointVideoModelConfig,
    *,
    observations: np.ndarray,
    halves: int,
    samples_per_observation: int,
    expected_entries: dict[str, np.ndarray],
    observation_of_flow_row: np.ndarray,
) -> None:
    """`_assert_cache_holds_the_observations`, and the one flow expert forward ran on the flow input rows
    `observation_of_flow_row` of `expected_entries`."""
    _assert_cache_holds_the_observations(
        seams, cfg, observations=observations, halves=halves, samples_per_observation=samples_per_observation
    )
    (expert_call,) = seams.expert_calls
    assert len(observation_of_flow_row) == halves * len(observations) * samples_per_observation
    _assert_flow_input_rows(expert_call["flow_input"], expected_entries, observation_of_flow_row)


def _sentinel_sampling_observation(
    cfg: _joint_config.JointVideoModelConfig, case: _HistoryCase, batch: _SentinelBatch, observation_of_row: np.ndarray
) -> _model.Observation:
    """One observation row for each entry of `observation_of_row`, holding that batch observation's state and state
    history, a prompt filled with `+-(observation + 1)` (positive for the prompt, negative for the guidance prompt) and
    a video of the constant `_sentinel_video_constants` gives it."""
    num_rows = len(observation_of_row)
    video_values = _sentinel_video_constants(observation_of_row)
    video_shape = (num_rows, 3, cfg.obs_num_frames, _PIXEL_HEIGHT, _PIXEL_WIDTH)
    text_mask = jnp.asarray(_sentinel_text_mask(cfg, observation_of_row))
    history_fields = {}
    if case.state_history:
        history_fields["state_history"] = jnp.asarray(batch.state_history[observation_of_row])
        history_fields["state_history_is_pad"] = jnp.asarray(batch.state_history_is_pad[observation_of_row])
    return _model.Observation(
        images={},
        image_masks={},
        state=jnp.asarray(batch.state[observation_of_row]),
        text_embeddings=jnp.asarray(_identifier_text(cfg, observation_of_row, 1.0)),
        text_embeddings_mask=text_mask,
        negative_text_embeddings=jnp.asarray(_identifier_text(cfg, observation_of_row, -1.0)),
        negative_text_embeddings_mask=text_mask,
        observation_video=jnp.asarray(np.broadcast_to(video_values[:, None, None, None, None], video_shape)),
        **history_fields,
    )


def _sentinel_action_history_fields(
    case: _HistoryCase, batch: _SentinelBatch, observation_of_row: np.ndarray
) -> dict[str, jax.Array]:
    """The action history and its pad mask of each observation in `observation_of_row`, under the names `Transition`
    and a generation batch give them."""
    if not case.action_history_steps:
        return {}
    return {
        "action_history": jnp.asarray(batch.action_history[observation_of_row]),
        "action_history_is_pad": jnp.asarray(batch.action_history_is_pad[observation_of_row]),
    }


def _sentinel_generation_batch(
    cfg: _joint_config.JointVideoModelConfig, case: _HistoryCase, batch: _SentinelBatch
) -> dict[str, jax.Array]:
    """The dict batch `generate_actions` reads, with a row for every observation of `batch`."""
    observation_of_row = np.arange(_SENTINEL_NUM_ROWS)
    observation = _sentinel_sampling_observation(cfg, case, batch, observation_of_row)
    generation_batch = {
        "observation_video": observation.observation_video,
        "text_embeddings": observation.text_embeddings,
        "text_embeddings_mask": observation.text_embeddings_mask,
        "negative_text_embeddings": observation.negative_text_embeddings,
        "negative_text_embeddings_mask": observation.negative_text_embeddings_mask,
        "state": observation.state,
        **_sentinel_action_history_fields(case, batch, observation_of_row),
    }
    if case.state_history:
        generation_batch["state_history"] = observation.state_history
        generation_batch["state_history_is_pad"] = observation.state_history_is_pad
    return generation_batch


_CASES_WITHOUT_STATE_HISTORY = [
    pytest.param(_NO_HISTORY, id="gripper_pose_proprio_bfloat16"),
    pytest.param(_NO_HISTORY_NO_GRIPPER, id="no_proprio"),
    pytest.param(_ACTION_HISTORY, id="action_history_gripper_pose_proprio"),
]
_CASES_WITH_STATE_HISTORY = [
    pytest.param(_LEGACY_STATE_HISTORY, id="state_history"),
    pytest.param(_ACTION_AND_LEGACY_STATE_HISTORY, id="state_and_action_history_bfloat16"),
]
_GUIDANCE_SCALE = 1.5
_SAMPLES_PER_OBSERVATION = 2


def _check_training_rows_of_a_case(
    case: _HistoryCase, tiny_metadata_path, tmp_path, monkeypatch, *, action_objective: str = "l1_regression"
) -> None:
    batch = _sentinel_batch(tmp_path, case)
    cfg = _history_case_config(
        tiny_metadata_path, batch.statistics_path, case, sampling=False, action_objective=action_objective
    )
    model = cfg.create(jax.random.key(0))
    l1_objective = action_objective == "l1_regression"
    _check_training_rows(model, cfg, case, batch, l1_objective=l1_objective)
    _check_loss_hands_the_backbone_its_rows(model, cfg, case, batch, monkeypatch, l1_objective=l1_objective)


def _check_guided_sampling_rows(case: _HistoryCase, tiny_metadata_path, tmp_path, monkeypatch) -> None:
    """`sample_actions` with text guidance and two chunks per observation: the flow expert runs on one cache of the
    conditional rows and then the unconditional rows of the observations, and on each observation's samples side by
    side, so flow row `i` of the `2 * observations * samples` rows is observation
    `(i % (observations * samples)) // samples`."""
    batch = _sentinel_batch(tmp_path, case)
    cfg = _history_case_config(tiny_metadata_path, batch.statistics_path, case, sampling=True)
    model = cfg.create(jax.random.key(0))
    observation_of_row = np.arange(_SENTINEL_NUM_ROWS)
    transition = _value_fn.Transition(
        observation=_sentinel_sampling_observation(cfg, case, batch, observation_of_row),
        **_sentinel_action_history_fields(case, batch, observation_of_row),
    )
    seams = _SamplerSeams(model, monkeypatch)

    model.sample_actions(
        jax.random.key(1),
        transition,
        classifier_free_guidance_scale=_GUIDANCE_SCALE,
        samples_per_observation=_SAMPLES_PER_OBSERVATION,
    )

    rows_per_half = _SENTINEL_NUM_ROWS * _SAMPLES_PER_OBSERVATION
    flow_rows = np.arange(2 * rows_per_half)
    _assert_expert_call_sees_the_observations(
        seams,
        cfg,
        observations=observation_of_row,
        halves=2,
        samples_per_observation=_SAMPLES_PER_OBSERVATION,
        expected_entries=_expected_flow_entries(case, batch),
        observation_of_flow_row=(flow_rows % rows_per_half) // _SAMPLES_PER_OBSERVATION,
    )


def _check_generated_rows(case: _HistoryCase, tiny_metadata_path, tmp_path, monkeypatch) -> None:
    """`generate_actions` with text guidance on the first two rows of a four-row batch hands the expert those two
    observations, conditional rows first and then unconditional ones."""
    batch = _sentinel_batch(tmp_path, case)
    cfg = _history_case_config(tiny_metadata_path, batch.statistics_path, case, sampling=True)
    model = cfg.create(jax.random.key(0))
    served_rows = 2
    seams = _SamplerSeams(model, monkeypatch)

    model.generate_actions(
        _sentinel_generation_batch(cfg, case, batch),
        rng=jax.random.key(1),
        max_actions=served_rows,
        classifier_free_guidance_scale=_GUIDANCE_SCALE,
    )

    _assert_expert_call_sees_the_observations(
        seams,
        cfg,
        observations=np.arange(served_rows),
        halves=2,
        samples_per_observation=1,
        expected_entries=_expected_flow_entries(case, batch),
        observation_of_flow_row=np.arange(2 * served_rows) % served_rows,
    )


@pytest.mark.parametrize("case", _CASES_WITHOUT_STATE_HISTORY)
def test_training_rows_follow_their_observation(case, tiny_metadata_path, tmp_path, single_device_mesh, monkeypatch):
    del single_device_mesh
    _check_training_rows_of_a_case(case, tiny_metadata_path, tmp_path, monkeypatch)


@pytest.mark.parametrize("case", _CASES_WITHOUT_STATE_HISTORY)
def test_guided_sampling_rows_follow_their_observation(
    case, tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    del fake_ltx_vae, single_device_mesh
    _check_guided_sampling_rows(case, tiny_metadata_path, tmp_path, monkeypatch)


@pytest.mark.parametrize("case", _CASES_WITHOUT_STATE_HISTORY)
def test_generated_rows_follow_their_observation(
    case, tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    del fake_ltx_vae, single_device_mesh
    _check_generated_rows(case, tiny_metadata_path, tmp_path, monkeypatch)


@pytest.mark.parametrize("action_objective", ["l1_regression", "flow"])
@pytest.mark.parametrize("case", _CASES_WITH_STATE_HISTORY)
def test_legacy_training_rows_follow_their_observation(
    case, action_objective, tiny_metadata_path, tmp_path, single_device_mesh, monkeypatch
):
    del single_device_mesh
    _check_training_rows_of_a_case(case, tiny_metadata_path, tmp_path, monkeypatch, action_objective=action_objective)


@pytest.mark.parametrize("case", _CASES_WITH_STATE_HISTORY)
def test_legacy_guided_sampling_rows_follow_their_observation(
    case, tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    del fake_ltx_vae, single_device_mesh
    _check_guided_sampling_rows(case, tiny_metadata_path, tmp_path, monkeypatch)


@pytest.mark.parametrize("case", _CASES_WITH_STATE_HISTORY)
def test_legacy_generated_rows_follow_their_observation(
    case, tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    del fake_ltx_vae, single_device_mesh
    _check_generated_rows(case, tiny_metadata_path, tmp_path, monkeypatch)


def test_legacy_every_euler_step_hands_each_row_its_observations_inputs(
    tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    """Under the flow objective the expert runs once per Euler step inside a scan, so its inputs are read through a
    host callback. Every step reads the cache the sampler built for the observations, row for row, and carries each
    row's own proprio tokens, pad mask and action history; the first step starts from the supplied noise. The expert
    is a stand-in whose velocity is each row's first action-history value, so the second step's input shows which
    row's velocity moved which row's chunk."""
    del fake_ltx_vae, single_device_mesh
    case = dataclasses.replace(_ACTION_AND_LEGACY_STATE_HISTORY, model_dtype="float32")
    batch = _sentinel_batch(tmp_path, case)
    cfg = _history_case_config(tiny_metadata_path, batch.statistics_path, case, sampling=True, action_objective="flow")
    model = cfg.create(jax.random.key(0))
    observation_of_row = np.arange(_SENTINEL_NUM_ROWS)
    transition = _value_fn.Transition(
        observation=_sentinel_sampling_observation(cfg, case, batch, observation_of_row),
        **_sentinel_action_history_fields(case, batch, observation_of_row),
    )
    noise = np.asarray(_random(70, (_SENTINEL_NUM_ROWS, cfg.action_horizon, cfg.action_dim)))

    def first_history_value_velocity(prepared_inputs, cached_kv, flow_expert_inputs, **kwargs):
        del prepared_inputs, cached_kv, kwargs
        (flow_input,) = flow_expert_inputs.values()
        first_history_value = flow_input["clean_prefix"][:, 0, 0]
        return jnp.broadcast_to(first_history_value[:, None, None, None], flow_input["noised_input"].shape)

    seams = _SamplerSeams(model, monkeypatch, traced_expert_steps=True, expert_stand_in=first_history_value_velocity)

    sampled = model.sample_actions(
        jax.random.key(1), transition, noise=noise, num_steps=2, classifier_free_guidance_scale=0.0
    )
    jax.effects_barrier()

    _assert_cache_holds_the_observations(
        seams, cfg, observations=observation_of_row, halves=1, samples_per_observation=1
    )
    steps = seams.step_flow_inputs
    assert len(steps) == 2
    steps.sort(key=lambda step: -float(step["diffusion_timestep"][0]))
    expected_entries = _expected_flow_entries(case, batch)
    for step in steps:
        _assert_flow_input_rows(step, expected_entries, observation_of_row)
        assert np.ptp(step["diffusion_timestep"]) == 0.0
    np.testing.assert_array_equal(steps[0]["noised_input"][:, 0], noise)
    # The two-step schedule at the default shift 5 has sigma = 5u / (1 + 4u) at u = 1, 1/2 and 0, that is 1, 5/6 and 0.
    # The steps are at timesteps 1000 and 1000 * 5/6 and move the chunk by -1/6 and then -5/6 of the velocity.
    for step, timestep in zip(steps, (1000.0, 1000.0 * 5.0 / 6.0), strict=True):
        np.testing.assert_allclose(step["diffusion_timestep"], timestep, rtol=1e-5)
    velocity = batch.action_history[observation_of_row][:, 0, 0]
    np.testing.assert_allclose(
        steps[1]["noised_input"], noise[:, None] - velocity[:, None, None, None] / 6.0, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(np.asarray(sampled.actions), noise - velocity[:, None, None], rtol=1e-5, atol=1e-5)


def _loader_history_pads(local_indices: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The state-history and action-history pad masks the data loader emits for the frames `local_indices` of a 30 fps
    dataset of two 50-frame episodes whose second episode's video shows rows 3 frames late."""
    dataset = object.__new__(_lerobot_rl_dataset.BaseLeRobotRlDataset)
    dataset._state_history_lag_seconds = _UMI_LAG_SECONDS
    dataset._state_history_lag_rounding = "exact"
    dataset._action_history_steps = _SENTINEL_ACTION_HISTORY_STEPS
    dataset._action_fps = None
    dataset._episode_boundaries = [np.asarray([[0, 50], [50, 100]])]
    dataset._handles = [types.SimpleNamespace(video_delay_frames=np.array([0, 3]))]
    state_history_is_pad = np.stack([dataset._state_history_is_pad(0, index, 30.0) for index in local_indices])
    action_history_is_pad = np.stack([dataset._action_history_is_pad(0, index, 30.0) for index in local_indices])
    return state_history_is_pad, action_history_is_pad


def test_legacy_loader_pads_with_a_video_delay_reach_the_flow_expert_as_its_prefix_pad_masks(
    tiny_metadata_path, tmp_path, single_device_mesh
):
    del single_device_mesh
    state_history_is_pad, action_history_is_pad = _loader_history_pads((2, 4, 55, 56))
    np.testing.assert_array_equal(
        state_history_is_pad, [[True, True, True], [False, True, True], [True, True, True], [False, True, True]]
    )
    np.testing.assert_array_equal(
        action_history_is_pad, [[True, True, False], [False, False, False], [True, True, False], [True, False, False]]
    )
    batch = _sentinel_batch(
        tmp_path,
        _ACTION_AND_LEGACY_STATE_HISTORY,
        state_history_is_pad=state_history_is_pad,
        action_history_is_pad=action_history_is_pad,
    )
    cfg = _history_case_config(
        tiny_metadata_path, batch.statistics_path, _ACTION_AND_LEGACY_STATE_HISTORY, sampling=False
    )
    model = cfg.create(jax.random.key(0))

    _check_training_rows(model, cfg, _ACTION_AND_LEGACY_STATE_HISTORY, batch)


def _check_serving_cache_rows(case: _HistoryCase, tiny_metadata_path, tmp_path, monkeypatch) -> None:
    """Two observations are cached once and sampled from in four rows, two rows per observation. The sampler extends
    the experts' cache with the futures of those rows, and runs the flow expert on that extended cache and on each
    row's own inputs, without encoding the video or building a cache again."""
    batch = _sentinel_batch(tmp_path, case)
    cfg = _history_case_config(
        tiny_metadata_path,
        batch.statistics_path,
        case,
        sampling=False,
        video_loss_weight=0.0,
        action_flow_batch_size=None,
        external_video_latents=False,
        include_vae=True,
    )
    model = cfg.create(jax.random.key(0))
    cached_observations = np.arange(2)
    observation_of_row = np.repeat(cached_observations, 2)
    cache = model.prepare_serving_cache(
        _sentinel_sampling_observation(cfg, case, batch, cached_observations), experts_only=True
    )
    transition = _value_fn.Transition(
        observation=_sentinel_sampling_observation(cfg, case, batch, observation_of_row),
        **_sentinel_action_history_fields(case, batch, observation_of_row),
    )
    future_latents = _random(
        60, (len(observation_of_row), _LATENT_CHANNELS, _NUM_FUTURE_LATENTS, _PIXEL_HEIGHT // 32, _PIXEL_WIDTH // 32)
    )
    seams = _SamplerSeams(model, monkeypatch, allow_cache_build=False)

    def refuse_to_encode(*args, **kwargs):
        raise AssertionError("The sampler encoded the observation video although it was given a serving cache.")

    monkeypatch.setattr(model, "encode_obs_latents", refuse_to_encode)

    model.sample_actions(
        jax.random.key(1),
        transition,
        future_video_latents=future_latents,
        serving_cache=cache,
        classifier_free_guidance_scale=0.0,
    )

    cached_text = np.asarray(cache.text_embeddings)
    np.testing.assert_array_equal(
        cached_text, np.broadcast_to((cached_observations + 1.0)[:, None, None], cached_text.shape)
    )
    cached_latents = np.asarray(cache.observation_latents).astype(np.float32)
    _assert_latents_of_the_videos(cfg, cached_latents, cached_observations)
    assert seams.precompute_calls == []
    ((extend_args, extend_kwargs),) = seams.extend_calls
    (extend_return,) = seams.extend_returns
    cached_inputs, cached_kv, obs_latents, video_latents, video_timesteps, text_emb, text_mask = extend_args
    assert cached_inputs is cache.expert_cached_inputs
    assert cached_kv is cache.expert_cached_kv
    np.testing.assert_array_equal(np.asarray(obs_latents).astype(np.float32), np.repeat(cached_latents, 2, axis=0))
    np.testing.assert_array_equal(np.asarray(video_latents), np.asarray(future_latents))
    np.testing.assert_array_equal(np.asarray(video_timesteps), 0.0)
    row_text = np.asarray(text_emb).astype(np.float32)
    np.testing.assert_array_equal(row_text, np.broadcast_to((observation_of_row + 1.0)[:, None, None], row_text.shape))
    np.testing.assert_array_equal(np.asarray(text_mask), _sentinel_text_mask(cfg, observation_of_row))
    assert extend_kwargs["identical_observation_group_size"] == 2
    assert extend_kwargs["proprio"] is None
    (expert_call,) = seams.expert_calls
    assert expert_call["prepared_inputs"] is extend_return[0]
    assert expert_call["cached_kv"] is extend_return[1]
    assert expert_call["kwargs"]["samples_per_observation"] == 1
    _assert_flow_input_rows(expert_call["flow_input"], _expected_flow_entries(case, batch), observation_of_row)


def test_the_serving_cache_keeps_each_rows_action_history_with_the_row(
    tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    del fake_ltx_vae, single_device_mesh
    _check_serving_cache_rows(_ACTION_HISTORY, tiny_metadata_path, tmp_path, monkeypatch)


def test_legacy_serving_cache_keeps_each_rows_state_and_action_history_with_the_row(
    tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    del fake_ltx_vae, single_device_mesh
    case = dataclasses.replace(_ACTION_AND_LEGACY_STATE_HISTORY, model_dtype="float32")
    _check_serving_cache_rows(case, tiny_metadata_path, tmp_path, monkeypatch)


# =============================================================================
# PDD student (`joint/pdd.py`)
# =============================================================================


@pytest.fixture(scope="module")
def negative_prompt_path(tmp_path_factory):
    directory = tmp_path_factory.mktemp("negative_prompt")
    rng = np.random.default_rng(1)
    np.save(directory / "negative.npy", rng.uniform(-1.0, 1.0, (_TEXT_SEQ_LEN, _TEXT_DIM)).astype(np.float32))
    np.save(directory / "negative.mask.npy", np.arange(_TEXT_SEQ_LEN) < 5)
    return str(directory / "negative.npy")


def _pdd_model(tiny_metadata_path, negative_prompt_path):
    pdd = _pdd.PddConfig(
        teacher_params_path="unused",
        negative_text_embeddings_path=negative_prompt_path,
        grid_shift=2.0,
        num_intervals=16,
        min_block_intervals=4,
        max_block_intervals=8,
    )
    model = _config(tiny_metadata_path, value_function_config=None, value_loss_weight=0.0, pdd=pdd).create(
        jax.random.key(0)
    )
    projection = nnx.state(model.backbone.proj_out, nnx.Param).to_pure_dict()
    heads = _pdd.tiled_heads_from_projection(projection["kernel"], projection["bias"], pdd.num_intervals)
    model.pdd_heads.kernel.value = jnp.asarray(heads["kernel"])
    model.pdd_heads.bias.value = jnp.asarray(heads["bias"])
    teacher = model.build_pdd_teacher_backbone()
    nnx.update(teacher, nnx.state(model.backbone, nnx.Param))
    return model, teacher


def _pdd_inputs(model):
    transition = _latent_transition(model, _transition(model.config))
    inputs = model.prepare_observation_conditioning(transition)
    actions = jnp.asarray(transition.action, dtype=jnp.float32)[:, None]
    kwargs = {"actions_for_backbone": actions, "observation_key_keep": None, "video_key_keep": None}
    return transition, inputs, kwargs


def test_pdd_student_at_init_crosses_one_interval_like_the_teacher(
    tiny_metadata_path, fake_ltx_vae, negative_prompt_path, single_device_mesh
):
    """Every head starts as the teacher's output projection, so a one-interval block is the teacher's conditional
    Euler step; this also checks the hidden tokens, the heads and the unpatchify against the backbone's own head."""
    del fake_ltx_vae, single_device_mesh
    model, _ = _pdd_model(tiny_metadata_path, negative_prompt_path)
    transition, inputs, kwargs = _pdd_inputs(model)
    xt = _random(50, transition.video_latents.shape)
    sigma = jnp.asarray([0.9, 0.3])
    velocity = model.backbone(
        observation_latents=inputs.obs_latents,
        actions=kwargs["actions_for_backbone"],
        video_latents=xt,
        timesteps=sigma * 1000.0,
        cross_attn_context=inputs.text_emb,
        cross_attn_mask=inputs.text_mask,
        proprio=inputs.proprio,
        deterministic=True,
        latent_text=inputs.latent_text(),
    ).video_velocity
    hidden = _distillation._pdd_video_hidden(model, model.backbone, inputs, xt, sigma, **kwargs)
    interval_step = jnp.asarray(_pdd.interval_steps(model.config.pdd.sigma_grid()), dtype=jnp.float32)
    weights = _pdd.block_weights(interval_step, jnp.asarray([3, 11]), jnp.asarray([4, 12]))
    advance = _pdd.tokens_to_latents(model.pdd_heads.weighted(hidden, weights), xt.shape)
    expected = interval_step[jnp.asarray([3, 11])][:, None, None, None, None] * velocity
    np.testing.assert_allclose(np.asarray(advance), np.asarray(expected), rtol=1e-4, atol=1e-5)


def test_pdd_teacher_target_is_the_served_guidance_at_each_rows_sigma(
    tiny_metadata_path, fake_ltx_vae, negative_prompt_path, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    model, teacher = _pdd_model(tiny_metadata_path, negative_prompt_path)
    transition, inputs, kwargs = _pdd_inputs(model)
    xt = _random(51, transition.video_latents.shape)
    sigma = jnp.asarray([0.8, 0.05])
    batched = _distillation._pdd_teacher_velocity(model, teacher, inputs, xt, sigma, **kwargs)
    negative, negative_mask = model.load_uncond_embeddings(negative_prompt_path)
    for row in range(_BATCH_SIZE):
        # The serving path: conditional and negative branches stacked, one scalar sigma.
        velocity = teacher(
            observation_latents=jnp.concatenate([inputs.obs_latents[row : row + 1]] * 2),
            actions=jnp.concatenate([kwargs["actions_for_backbone"][row : row + 1]] * 2),
            video_latents=jnp.concatenate([xt[row : row + 1]] * 2),
            timesteps=jnp.full((2,), sigma[row] * 1000.0),
            cross_attn_context=jnp.concatenate([inputs.text_emb[row : row + 1], jnp.asarray(negative)[None]]),
            cross_attn_mask=jnp.concatenate([inputs.text_mask[row : row + 1], jnp.asarray(negative_mask)[None]]),
            proprio=None if inputs.proprio is None else jnp.concatenate([inputs.proprio[row : row + 1]] * 2),
            deterministic=True,
        ).video_velocity
        served = _guidance.combine_video_guidance_branches(
            velocity,
            jnp.concatenate([xt[row : row + 1]] * 2),
            classifier_free_guidance_scale=3.0,
            zero_action_guidance_scale=0.0,
            classifier_free_guidance_rescale=0.7,
            sigma=sigma[row],
        )
        np.testing.assert_allclose(np.asarray(batched[row]), np.asarray(served[0]), rtol=1e-4, atol=1e-5)


def _pdd_loss_and_grads(model, teacher, transition, step):
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def loss_fn(params):
        per_sample, info = nnx.merge(graphdef, params, rest).compute_pdd_loss(
            transition, teacher=teacher, step=step, rng=jax.random.key(3)
        )
        return jnp.mean(per_sample), info

    return jax.value_and_grad(loss_fn, has_aux=True)(params)


def test_pdd_loss_is_finite_in_every_phase_and_reaches_the_heads(
    tiny_metadata_path, fake_ltx_vae, negative_prompt_path, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    model, teacher = _pdd_model(tiny_metadata_path, negative_prompt_path)
    transition = _latent_transition(model, _transition(model.config))
    loss_step = jax.jit(lambda step: _pdd_loss_and_grads(model, teacher, transition, step))
    for step in range(model.config.pdd.num_phases):
        (loss, info), grads = loss_step(jnp.asarray(step))
        assert np.isfinite(float(loss))
        assert float(loss) > 0.0
        assert float(info["pdd_block_start"]) == step * model.config.pdd.min_block_intervals
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(grads))
        head_grad_norm = jnp.sum(jnp.abs(grads["pdd_heads"]["kernel"].value), axis=(1, 2))
        start = step * model.config.pdd.min_block_intervals
        # Only heads the step can draw (the block's first `max_block_intervals`) receive gradient.
        assert float(jnp.sum(head_grad_norm[start : start + model.config.pdd.max_block_intervals])) > 0.0
        outside = np.r_[0:start, start + model.config.pdd.max_block_intervals : model.config.pdd.num_intervals]
        assert float(jnp.sum(head_grad_norm[outside])) == 0.0
        # The teacher's untouched output projection, unused by the student, gets no gradient.
        assert float(jnp.sum(jnp.abs(grads["backbone"]["proj_out"]["kernel"].value))) == 0.0


def test_pdd_loss_decreases_when_overfitting_one_batch(
    tiny_metadata_path, fake_ltx_vae, negative_prompt_path, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    model, teacher = _pdd_model(tiny_metadata_path, negative_prompt_path)
    transition = _latent_transition(model, _transition(model.config))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    @jax.jit
    def sgd_step(params):
        def loss_fn(params):
            per_sample, _ = nnx.merge(graphdef, params, rest).compute_pdd_loss(
                transition, teacher=teacher, step=jnp.asarray(2), rng=jax.random.key(3)
            )
            return jnp.mean(per_sample)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        return loss, jax.tree.map(lambda param, grad: param - 0.05 * grad, params, grads)

    first, params = sgd_step(params)
    for _ in range(10):
        last, params = sgd_step(params)
    assert float(last) < 0.9 * float(first)


def test_pdd_sampler_runs_its_trained_pass_counts_unguided(
    tiny_metadata_path, fake_ltx_vae, negative_prompt_path, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    model, _ = _pdd_model(tiny_metadata_path, negative_prompt_path)
    model = nnx.merge(*nnx.split(model))
    model.config = dataclasses.replace(
        model.config, backbone=dataclasses.replace(model.config.backbone, validation_solver="pdd")
    )
    observation = _observation(model.config, 40)
    samples = {}
    for passes in (2, 4):
        samples[passes] = model.generate_future_latents(
            observation,
            rng=jax.random.key(7),
            classifier_free_guidance_scale=0.0,
            num_inference_steps_override=passes,
        )
        assert samples[passes].shape == (_BATCH_SIZE, _LATENT_CHANNELS, 4, 2, 4)
        assert bool(jnp.all(jnp.isfinite(samples[passes])))
    again = model.generate_future_latents(
        observation,
        rng=jax.random.key(7),
        classifier_free_guidance_scale=0.0,
        num_inference_steps_override=4,
    )
    np.testing.assert_array_equal(np.asarray(again), np.asarray(samples[4]))
    with pytest.raises(ValueError, match="unguided"):
        model.generate_future_latents(
            observation,
            rng=jax.random.key(7),
            classifier_free_guidance_scale=3.0,
            num_inference_steps_override=4,
        )
    with pytest.raises(ValueError, match="trained blocks"):
        model.generate_future_latents(
            observation,
            rng=jax.random.key(7),
            classifier_free_guidance_scale=0.0,
            num_inference_steps_override=8,
        )


def test_pdd_model_trains_only_through_the_pdd_loss(
    tiny_metadata_path, fake_ltx_vae, negative_prompt_path, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    model, _ = _pdd_model(tiny_metadata_path, negative_prompt_path)
    with pytest.raises(ValueError, match="compute_pdd_loss"):
        model.compute_loss(_transition(model.config), train=True, rng=jax.random.key(0))


# =============================================================================
# A model that carries distilled PDD heads (`pdd.distill=False`)
# =============================================================================

_PDD_GRID = {"grid_shift": 2.0, "num_intervals": 16, "min_block_intervals": 4, "max_block_intervals": 8}
_PDD_UNDER_DISTILLATION = _pdd.PddConfig(
    teacher_params_path="unused", negative_text_embeddings_path="unused", **_PDD_GRID
)
_PDD_DISTILLED = _pdd.PddConfig(distill=False, **_PDD_GRID)


def test_a_model_carrying_distilled_pdd_heads_may_have_the_experts_a_student_under_distillation_may_not(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    with pytest.raises(ValueError, match="PDD distills a video-only model"):
        _flow_model(tiny_metadata_path, history_steps=0, pdd=_PDD_UNDER_DISTILLATION)

    config, model = _flow_model(tiny_metadata_path, history_steps=0, pdd=_PDD_DISTILLED)

    assert config.pdd == _PDD_DISTILLED
    assert config.mot_config is not None
    assert config.predict_actions
    inner_dim, channels = model.backbone.proj_out.kernel.value.shape
    assert model.pdd_heads.kernel.value.shape == (_PDD_DISTILLED.num_intervals, inner_dim, channels)
    assert model.pdd_heads.bias.value.shape == (_PDD_DISTILLED.num_intervals, channels)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"value_function_config": None, "video_conditions_on_actions": True},
    ],
    ids=["value_function", "video_action_conditioning"],
)
def test_a_model_carrying_distilled_pdd_heads_still_refuses_what_changes_the_trunk_they_were_distilled_on(
    tiny_metadata_path, overrides
):
    with pytest.raises(ValueError, match="distilled PDD heads"):
        _config(tiny_metadata_path, pdd=_PDD_DISTILLED, **overrides)


def test_a_model_carrying_distilled_pdd_heads_trains_its_experts_through_the_ordinary_loss_and_never_the_heads(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    config, model = _flow_model(tiny_metadata_path, history_steps=0, pdd=_PDD_DISTILLED)
    transition = _transition(config)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def loss_fn(params):
        per_sample, info = nnx.merge(graphdef, params, rest).compute_loss(transition, train=True, rng=jax.random.key(1))
        return jnp.mean(per_sample), info

    (loss, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)

    assert np.isfinite(float(loss))
    assert "flow/loss" in info
    assert sum(float(jnp.sum(jnp.abs(leaf))) for leaf in jax.tree.leaves(grads["backbone"]["mot_experts"])) > 0.0
    for head_parameter in ("kernel", "bias"):
        assert float(jnp.sum(jnp.abs(grads["pdd_heads"][head_parameter].value))) == 0.0
    with pytest.raises(ValueError, match="already distilled"):
        model.compute_pdd_loss(transition, teacher=model.backbone, step=jnp.asarray(0), rng=jax.random.key(0))
    with pytest.raises(ValueError, match="teacher backbone"):
        model.build_pdd_teacher_backbone()


def test_the_pdd_validation_solver_needs_the_pdd_settings_its_heads_come_from(tiny_metadata_path):
    video_only = {"value_function_config": None, "value_loss_weight": 0.0}
    pdd_solver_backbone = dataclasses.replace(
        _config(tiny_metadata_path).backbone, validation_solver="pdd", validation_num_steps=4
    )

    with pytest.raises(ValueError, match=r"validation_solver='pdd'.*no `pdd` settings"):
        _config(tiny_metadata_path, backbone=pdd_solver_backbone, **video_only)
    _config(tiny_metadata_path, backbone=pdd_solver_backbone, pdd=_PDD_DISTILLED, **video_only)


def test_a_pdd_student_under_distillation_refuses_a_feature_only_backbone(tiny_metadata_path):
    video_only = {"value_function_config": None, "value_loss_weight": 0.0}

    with pytest.raises(ValueError, match="needs the full backbone"):
        _config(tiny_metadata_path, pdd=_PDD_UNDER_DISTILLATION, backbone_feature_depth=1, **video_only)
    _config(tiny_metadata_path, pdd=_PDD_UNDER_DISTILLATION, **video_only)


def test_a_feature_only_backbone_carries_distilled_pdd_heads_of_the_full_backbones_shape(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    _, full_model = _flow_model(tiny_metadata_path, history_steps=0, pdd=_PDD_DISTILLED)

    config, feature_only_model = _flow_model(
        tiny_metadata_path, history_steps=0, pdd=_PDD_DISTILLED, backbone_feature_depth=1
    )

    assert config.backbone_feature_depth == 1
    assert feature_only_model.backbone.proj_out is None
    assert full_model.backbone.proj_out is not None
    for head_parameter in ("kernel", "bias"):
        full_heads = getattr(full_model.pdd_heads, head_parameter).value
        feature_only_heads = getattr(feature_only_model.pdd_heads, head_parameter).value
        assert feature_only_heads.shape == full_heads.shape
        assert feature_only_heads.dtype == full_heads.dtype


@pytest.mark.parametrize("pdd", [_PDD_UNDER_DISTILLATION, _PDD_DISTILLED], ids=["distilling", "distilled"])
def test_pdd_does_not_change_the_latent_encoding_fingerprint(tiny_metadata_path, pdd):
    video_only = {"value_function_config": None, "value_loss_weight": 0.0}

    plain = _config(tiny_metadata_path, **video_only)
    with_pdd = _config(tiny_metadata_path, pdd=pdd, **video_only)

    assert with_pdd.video_latent_encoding_fingerprint == plain.video_latent_encoding_fingerprint


# =============================================================================
# Serving MoT experts on the trunk of a PDD student that samples the video
# =============================================================================

# 32 intervals in blocks of 4 to 8 train both the 4-pass and the 8-pass sampler, as the real 256 in blocks of 32 to 64.
_PDD_SERVING_GRID = {"grid_shift": 2.0, "num_intervals": 32, "min_block_intervals": 4, "max_block_intervals": 8}
_PDD_SERVING_PASS_COUNTS = (4, 8)


def _pdd_serving_overrides(tiny_metadata_path) -> dict[str, Any]:
    """The config fields of a model that carries distilled PDD heads and samples its video with them."""
    backbone = dataclasses.replace(
        _config(tiny_metadata_path).backbone, validation_solver="pdd", validation_num_steps=4
    )
    return {"pdd": _pdd.PddConfig(distill=False, **_PDD_SERVING_GRID), "backbone": backbone}


def _with_heads_tiled_from_the_output_projection(config, model):
    """`model` with every PDD head set to its output projection, so the heads advance the latents."""
    projection = nnx.state(model.backbone.proj_out, nnx.Param).to_pure_dict()
    heads = _pdd.tiled_heads_from_projection(projection["kernel"], projection["bias"], config.pdd.num_intervals)
    model.pdd_heads.kernel.value = jnp.asarray(heads["kernel"])
    model.pdd_heads.bias.value = jnp.asarray(heads["bias"])
    return model


def _served_pdd_model(tiny_metadata_path):
    """The tiny action expert (full depth, dataset future at t=0) on a trunk that carries distilled PDD heads and
    samples video with them."""
    config, model = _flow_model(tiny_metadata_path, history_steps=0, **_pdd_serving_overrides(tiny_metadata_path))
    return config, _with_heads_tiled_from_the_output_projection(config, model)


def test_a_model_with_experts_on_a_pdd_trunk_generates_futures_at_each_trained_pass_count_on_the_cache(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    config, model = _served_pdd_model(tiny_metadata_path)
    observation = _observation(config, 40)

    assert model.supports_cached_video_generation()
    futures = {
        passes: model.generate_future_latents(observation, rng=jax.random.key(7), num_inference_steps_override=passes)
        for passes in _PDD_SERVING_PASS_COUNTS
    }

    for future in futures.values():
        assert future.shape == (_BATCH_SIZE, _LATENT_CHANNELS, 4, 2, 4)
        assert bool(jnp.all(jnp.isfinite(future)))
    assert not np.allclose(np.asarray(futures[4]), np.asarray(futures[8]))
    with pytest.raises(ValueError, match="unguided"):
        model.generate_future_latents(observation, rng=jax.random.key(7), classifier_free_guidance_scale=3.0)
    with pytest.raises(ValueError, match="observation cache"):
        model.generate_future_latents(observation, rng=jax.random.key(7), cache_observation_conditioning=False)


def _pdd_futures_from_full_backbone_passes(model, observation, noise, passes):
    """The PDD sampler run without the observation cache, as it once was: every pass a full backbone forward over the
    observation and the video tokens."""
    batch = model.serving_generation_batch(observation)
    observation_latents = model.encode_obs_latents(batch["observation_video"])
    pdd = model.config.pdd
    grid = pdd.sigma_grid()
    interval_step = jnp.asarray(_pdd.interval_steps(grid), dtype=jnp.float32)
    xt = noise
    for start, end in itertools.pairwise(pdd.block_nodes(passes)):
        hidden = model.backbone(
            observation_latents=observation_latents,
            actions=None,
            video_latents=xt.astype(model.dtype),
            timesteps=jnp.full((xt.shape[0],), grid[start] * model.config.backbone.num_train_timesteps),
            cross_attn_context=batch["text_embeddings"],
            cross_attn_mask=batch["text_embeddings_mask"],
            proprio=model.backbone_proprio(batch.get("state")),
            deterministic=True,
            return_video_hidden=True,
        ).video_hidden
        weights = jnp.broadcast_to(_pdd.block_weights(interval_step, start, end), (xt.shape[0], pdd.num_intervals))
        xt = xt + _pdd.tokens_to_latents(model.pdd_heads.weighted(hidden, weights), xt.shape)
    return xt


def test_the_pdd_sampler_on_the_observation_cache_matches_full_backbone_passes(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh
):
    del fake_ltx_vae, single_device_mesh
    config, model = _served_pdd_model(tiny_metadata_path)
    observation = _observation(config, 40)
    noise = _random(5, (_BATCH_SIZE, _LATENT_CHANNELS, 4, 2, 4))
    # GPU matmuls default to TF32, whose rounding alone exceeds the fp32 tolerance below.
    with jax.default_matmul_precision("highest"):
        for passes in _PDD_SERVING_PASS_COUNTS:
            cached = model.generate_latents(
                model.serving_generation_batch(observation),
                rng=jax.random.key(0),
                max_videos=_BATCH_SIZE,
                num_inference_steps_override=passes,
                cache_observation_conditioning=True,
                placeholder_gt_latents=True,
                initial_noise=noise,
            ).predicted
            np.testing.assert_allclose(
                np.asarray(cached),
                np.asarray(_pdd_futures_from_full_backbone_passes(model, observation, noise, passes)),
                rtol=2e-4,
                atol=2e-4,
            )


def test_a_policy_serves_experts_on_a_pdd_trunk_from_one_serving_cache_at_the_pass_count_it_is_given(
    tiny_metadata_path, fake_ltx_vae, single_device_mesh, monkeypatch
):
    del fake_ltx_vae, single_device_mesh
    config, model = _served_pdd_model(tiny_metadata_path)
    observation = _observation(config, 40)
    encode = _joint_model.JointVideoModel.encode_obs_latents
    traced_encodes = []

    def counted_encode(self, observation_video):
        traced_encodes.append(observation_video.shape)
        return encode(self, observation_video)

    monkeypatch.setattr(_joint_model.JointVideoModel, "encode_obs_latents", counted_encode)

    class _TinyRequest(_transforms.DataTransformFn):
        """Stands in for the request transforms with row 0 of the tiny model's observation."""

        def __call__(self, data: dict) -> dict:
            return {
                "observation_video": np.asarray(observation.observation_video[0]),
                "text_embeddings": np.asarray(observation.text_embeddings[0]),
                "text_embeddings_mask": np.asarray(observation.text_embeddings_mask[0]),
                "state": np.asarray(observation.state[0]),
            }

    futures = {}
    for passes in _PDD_SERVING_PASS_COUNTS:
        policy = _mot_policy.MotPolicy(
            model,
            transforms=[_TinyRequest()],
            video_sample_kwargs={"num_inference_steps_override": passes},
            rng=jax.random.key(3),
        )
        traced_encodes.clear()
        prepared = policy.prepare_observation({})
        assert prepared.serving_cache is not None
        futures[passes] = policy.generate_candidate_futures(prepared, 1)
        assert futures[passes].shape == (1, _LATENT_CHANNELS, 4, 2, 4)
        outputs, model_actions = policy.sample_candidate_actions(prepared, futures[passes])
        assert model_actions.shape == (1, config.action_horizon, config.action_dim)
        assert np.all(np.isfinite(model_actions))
        assert len(outputs) == 1
        # Only the serving cache encodes the observation; video generation and the experts read its latents.
        assert len(traced_encodes) == 1
        assert policy.infer({})["actions"].shape == (config.action_horizon, config.action_dim)

    assert not np.allclose(np.asarray(futures[4]), np.asarray(futures[8]))


def test_the_pdd_sampler_reads_per_latent_prompts_and_the_experts_read_the_state_history_on_its_futures(
    tiny_metadata_path, tmp_path, fake_ltx_vae, single_device_mesh
):
    """The combination the served twin runs: PDD heads on a trunk that reads one prompt per latent, and a tokens-mode
    flow expert reading a UMI state history with a pad mask on the futures the sampler generates."""
    del fake_ltx_vae, single_device_mesh
    config = _umi_tokens_flow_config(
        tiny_metadata_path,
        tmp_path,
        external_video_latents=False,
        include_vae=True,
        num_latent_text_slots=2,
        **_pdd_serving_overrides(tiny_metadata_path),
    )
    model = _with_heads_tiled_from_the_output_projection(config, config.create(jax.random.key(0)))
    observation = _with_two_latent_prompts(_umi_sampling_observation(config), config)
    generation = {"rng": jax.random.key(7), "num_inference_steps_override": 4}

    futures = model.generate_future_latents(observation, **generation)
    every_latent_reads_the_first_prompt = observation.replace(
        latent_text_slots=jnp.zeros_like(observation.latent_text_slots)
    )
    first_prompt_only = model.generate_future_latents(every_latent_reads_the_first_prompt, **generation)

    assert model.supports_cached_video_generation()
    assert futures.shape == _FUTURE_LATENT_SHAPE
    assert bool(jnp.all(jnp.isfinite(futures)))
    assert not np.allclose(np.asarray(futures), np.asarray(first_prompt_only))

    def sample(sampled_observation) -> np.ndarray:
        return _sample(model, sampled_observation, future_video_latents=futures)

    actions = sample(observation)
    nothing_hidden = observation.replace(state_history_is_pad=jnp.zeros_like(observation.state_history_is_pad))
    assert actions.shape == (_BATCH_SIZE, config.action_horizon, config.action_dim)
    assert np.all(np.isfinite(actions))
    assert not np.allclose(sample(nothing_hidden), actions)
