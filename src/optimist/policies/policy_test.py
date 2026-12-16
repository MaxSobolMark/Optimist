import dataclasses
import gc
import os
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import weakref

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optimist.policies import policy as _policy
from optimist.policies import policy_config as _policy_config
from optimist.training import checkpoint_markers as _checkpoint_markers
from optimist.training import sharding as _sharding
from optimist.video_prediction.joint import model_testing as _model_testing
from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import normalize as _normalize
from optimist_core import text_embedding_lookup as _text_embedding_lookup
from optimist_core import transforms as _transforms


def _make_data_config(*, use_chunk_wise_delta: bool) -> SimpleNamespace:
    return SimpleNamespace(
        action_history_steps=0,
        asset_id="joint",
        clip_normalized_bounds=None,
        data_transforms=_transforms.Group(),
        model_transforms=_transforms.Group(),
        norm_stats_adapter=None,
        skip_norm_mask=None,
        unified_action_space_mapping=None,
        unified_state_mapping=None,
        use_chunk_wise_delta=use_chunk_wise_delta,
        use_quantile_norm=False,
        quantile_scale_floor=None,
    )


def _make_train_config(data_config: SimpleNamespace, tmp_path) -> SimpleNamespace:
    class DataFactory:
        def create(self, assets_dirs, model_config, *, load_norm_stats=True):
            del assets_dirs, model_config
            assert not load_norm_stats
            return data_config

    # A model without tokens outside the video needs no token position record in the checkpoint.
    model_config = SimpleNamespace(require_current_token_positions=lambda: None, places_tokens_outside_the_video=False)
    return SimpleNamespace(
        serving_model_config=model_config,
        assets_dirs=tmp_path,
        data=DataFactory(),
        model=model_config,
        name="test",
        policy_metadata={},
    )


def _patch_checkpoint_loading(monkeypatch, checkpoint_norm_stats: dict) -> None:
    monkeypatch.setattr(
        _policy_config._checkpoints,
        "load_norm_stats",
        lambda assets_dir, asset_id: checkpoint_norm_stats,
    )


def _serving_transforms(train_config, checkpoint_dir) -> tuple[list, list]:
    """The input and action transforms `create_trained_policy` builds for `train_config`'s checkpoint."""
    data_config, norm_stats = _policy_config.load_serving_data_config_and_norm_stats(train_config, checkpoint_dir)
    return _policy_config.build_serving_transforms(data_config, norm_stats, source_description="test")


def test_create_trained_policy_uses_raw_checkpoint_norm_stats_when_not_chunk_wise_delta(monkeypatch, tmp_path):
    """`use_chunk_wise_delta=False`: the raw "actions" stats flow into Normalize/Unnormalize unchanged."""
    action_stats = _normalize.NormStats(mean=np.zeros(2), std=np.ones(2))
    checkpoint_norm_stats = {"actions": action_stats}
    data_config = _make_data_config(use_chunk_wise_delta=False)
    train_config = _make_train_config(data_config, tmp_path)
    _patch_checkpoint_loading(monkeypatch, checkpoint_norm_stats)

    input_transforms, action_transforms = _serving_transforms(train_config, tmp_path)

    normalize = next(transform for transform in input_transforms if isinstance(transform, _transforms.Normalize))
    assert normalize.norm_stats["actions"] is action_stats
    unnormalize = next(transform for transform in action_transforms if isinstance(transform, _transforms.Unnormalize))
    assert unnormalize.norm_stats["actions"] is action_stats


def test_create_trained_policy_remaps_norm_stats_when_chunk_wise_delta(monkeypatch, tmp_path):
    """`use_chunk_wise_delta=True`: the "actions_chunk_delta" stats are remapped onto the "actions"
    key that Normalize/Unnormalize consume, and skip_dims lands on the remapped array (not on the
    discarded plain "actions" stats)."""
    plain_action_stats = _normalize.NormStats(mean=np.full(2, 10.0), std=np.full(2, 10.0))
    delta_mean = np.array([3.0, 4.0])
    delta_std = np.array([2.0, 2.0])
    delta_action_stats = _normalize.NormStats(mean=delta_mean, std=delta_std)
    checkpoint_norm_stats = {"actions": plain_action_stats, "actions_chunk_delta": delta_action_stats}
    data_config = _make_data_config(use_chunk_wise_delta=True)
    data_config.skip_norm_mask = {"actions": (0,)}
    train_config = _make_train_config(data_config, tmp_path)
    _patch_checkpoint_loading(monkeypatch, checkpoint_norm_stats)

    input_transforms, action_transforms = _serving_transforms(train_config, tmp_path)

    normalize = next(transform for transform in input_transforms if isinstance(transform, _transforms.Normalize))
    remapped = normalize.norm_stats["actions"]
    assert remapped is not plain_action_stats
    assert remapped is not delta_action_stats  # skip_dims rewrites a copy, not the original object
    np.testing.assert_array_equal(remapped.mean, [0.0, 4.0])  # index 0 skipped: mean->0, std->1
    np.testing.assert_array_equal(remapped.std, [1.0, 2.0])
    unnormalize = next(transform for transform in action_transforms if isinstance(transform, _transforms.Unnormalize))
    np.testing.assert_array_equal(unnormalize.norm_stats["actions"].mean, remapped.mean)
    np.testing.assert_array_equal(unnormalize.norm_stats["actions"].std, remapped.std)


def test_create_trained_policy_uses_checkpoint_schema_norm_stats_as_is_when_chunk_wise_delta(monkeypatch, tmp_path):
    """A checkpoint whose stats have no "actions_chunk_delta" key (the CHECKPOINT schema written by
    `checkpoints.py::save_assets`, where "actions" is already delta-space because training's
    `remap_chunk_delta_norm_stats` already ran before saving) is used as-is: no second remap, no
    raise."""
    action_stats = _normalize.NormStats(mean=np.array([3.0, 4.0]), std=np.array([2.0, 2.0]))
    state_stats = _normalize.NormStats(mean=np.zeros(2), std=np.ones(2))
    checkpoint_norm_stats = {
        "actions": action_stats,
        "next_actions": action_stats,
        "state": state_stats,
        "next_state": state_stats,
    }
    data_config = _make_data_config(use_chunk_wise_delta=True)
    train_config = _make_train_config(data_config, tmp_path)
    _patch_checkpoint_loading(monkeypatch, checkpoint_norm_stats)

    input_transforms, action_transforms = _serving_transforms(train_config, tmp_path)

    normalize = next(transform for transform in input_transforms if isinstance(transform, _transforms.Normalize))
    assert normalize.norm_stats["actions"] is action_stats
    unnormalize = next(transform for transform in action_transforms if isinstance(transform, _transforms.Unnormalize))
    assert unnormalize.norm_stats["actions"] is action_stats


def test_decoder_restore_uses_the_asset_backed_validation_path(monkeypatch, tmp_path):
    """A decoder-enabled restore goes through the validation restore, never the strict actor-critic
    one: online-encoding checkpoints can hold only the VAE encoder, so the decoder comes from its
    configured asset."""

    @dataclasses.dataclass(frozen=True)
    class BackboneSpec:
        vae_include_decoder: bool = False

    @dataclasses.dataclass(frozen=True)
    class ModelConfig:
        backbone_feature_depth: int | None = None
        backbone: BackboneSpec = dataclasses.field(default_factory=BackboneSpec)
        dtype: str = "bfloat16"
        places_tokens_outside_the_video: bool = False

        def require_current_token_positions(self) -> None:
            pass

    @dataclasses.dataclass(frozen=True)
    class TrainConfig:
        name: str
        model: ModelConfig

    class Manager:
        closed = False

        def close(self):
            self.closed = True

    manager = Manager()
    checkpointed_module = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
    model_def, restored_params = nnx.split(checkpointed_module)
    restore_spec = SimpleNamespace(critic_model_def=model_def)
    restore_configs = []

    def build_validation_restore_spec(config, init_result):
        restore_configs.append(config)
        return restore_spec

    def fail_strict_restore(*args, **kwargs):
        raise AssertionError("decoder restore must use the asset-backed validation path")

    monkeypatch.setattr(_policy_config._joint_config, "JointVideoModelConfig", ModelConfig)
    monkeypatch.setattr(_policy_config.download, "maybe_download", lambda _: pathlib.Path(tmp_path / "199999"))
    monkeypatch.setattr(_policy_config._init_state, "init_train_state", lambda *args, **kwargs: "init-result")
    monkeypatch.setattr(_policy_config._checkpoints, "build_validation_restore_spec", build_validation_restore_spec)
    monkeypatch.setattr(_policy_config._checkpoints, "open_checkpoint_manager", lambda _: manager)
    monkeypatch.setattr(_policy_config._checkpoints, "restore_validation_state", lambda *args: restored_params)
    monkeypatch.setattr(_policy_config._checkpoints, "restore_model", fail_strict_restore)

    restored_model = _policy_config.restore_joint_video_model(
        TrainConfig(name="generator", model=ModelConfig()),
        tmp_path / "199999",
        mesh=SimpleNamespace(),
        include_decoder=True,
    )

    assert isinstance(restored_model, nnx.Linear)
    np.testing.assert_array_equal(restored_model.kernel.value, checkpointed_module.kernel.value)
    assert restore_configs[0].model.backbone.vae_include_decoder is True
    assert manager.closed


def test_future_generator_decodes_candidates_against_one_shared_observation(monkeypatch, tmp_path):
    @dataclasses.dataclass(frozen=True)
    class ModelConfig:
        video_latent_decode_mode: str = "obs_latents_joint"

    @dataclasses.dataclass(frozen=True)
    class TrainConfig:
        name: str
        model: ModelConfig

    num_candidates, num_frames = 4, 16
    decode_calls = []

    class Model:
        def decode_future_frames_uint8(self, future_latents, observation_video):
            decode_calls.append((future_latents.shape, observation_video.shape))
            return np.zeros((future_latents.shape[0], num_frames, 8, 32, 3), np.uint8)

    monkeypatch.setattr(_policy_config, "restore_joint_video_model", lambda *args, **kwargs: Model())
    monkeypatch.setattr(_policy_config.nnx, "split", lambda model: ("graph-def", model))
    monkeypatch.setattr(_policy_config.nnx, "merge", lambda graphdef, state: state)
    monkeypatch.setattr(_policy_config.jax, "jit", lambda function, **kwargs: function)
    monkeypatch.setattr(_policy_config.jax.sharding, "NamedSharding", lambda mesh, spec: None)

    _, decode = _policy_config._load_future_generator(
        TrainConfig(name="generator", model=ModelConfig()),
        tmp_path / "132500",
        mesh=SimpleNamespace(),
        video_sample_kwargs=None,
        include_decoder=True,
    )
    candidate_latents = np.zeros((num_candidates, 48, 4, 12, 48), np.float32)
    observation = SimpleNamespace(observation_video=np.zeros((1, 3, 9, 192, 768), np.float32))

    frames = decode(candidate_latents, observation)

    assert decode_calls == [(candidate_latents.shape, observation.observation_video.shape)]
    assert isinstance(frames, np.ndarray)
    assert frames.shape == (num_candidates, num_frames, 8, 32, 3)


def test_future_generator_decodes_other_latent_modes_through_the_composite_video(monkeypatch, tmp_path):
    @dataclasses.dataclass(frozen=True)
    class ModelConfig:
        video_latent_decode_mode: str = "anchor_joint"

    @dataclasses.dataclass(frozen=True)
    class TrainConfig:
        name: str
        model: ModelConfig

    composite = np.zeros((2, 4, 8, 32, 3), np.uint8)

    class Model:
        def latents_to_videos_uint8(self, future_latents, *, obs_video):
            del future_latents, obs_video
            return [composite]

    monkeypatch.setattr(_policy_config, "restore_joint_video_model", lambda *args, **kwargs: Model())
    monkeypatch.setattr(_policy_config.nnx, "split", lambda model: ("graph-def", model))
    monkeypatch.setattr(_policy_config.nnx, "merge", lambda graphdef, state: state)

    _, decode = _policy_config._load_future_generator(
        TrainConfig(name="generator", model=ModelConfig()),
        tmp_path / "199999",
        mesh=SimpleNamespace(),
        video_sample_kwargs=None,
        include_decoder=True,
    )

    observation = SimpleNamespace(observation_video=np.zeros((2, 3, 1, 8, 32), np.float32))
    assert decode(np.zeros((2, 4, 1, 2, 8), np.float32), observation) is composite


def test_idm_future_generator_requires_matching_latent_and_conditioning_geometry():
    geometry = {
        "latent_channels": 48,
        "obs_num_frames": 1,
        "obs_latent_descriptors": ("current",),
        "pred_latent_descriptors": ("future",),
        "pred_num_frames": 16,
        "pixel_height": 448,
        "pixel_width": 544,
        "num_cameras": 3,
        "prediction_video_offsets": (0.25, 0.5),
        "text_dim": 4096,
        "text_seq_len": 64,
        "vae_temporal_downsample_factor": 4,
    }
    action_config = SimpleNamespace(**geometry)

    _policy_config.assert_future_generator_geometry_matches(action_config, SimpleNamespace(**geometry))

    mismatched_generator = SimpleNamespace(**{**geometry, "prediction_video_offsets": (0.5, 1.0)})
    with pytest.raises(ValueError, match="prediction_video_offsets"):
        _policy_config.assert_future_generator_geometry_matches(action_config, mismatched_generator)


def _two_dim_action_norm_stats() -> dict:
    return {
        "actions": _normalize.NormStats(
            mean=np.array([1.0, -1.0], dtype=np.float32), std=np.array([2.0, 4.0], dtype=np.float32)
        )
    }


def test_serving_action_chain_applies_model_output_transforms_before_unnormalize():
    data_config = _make_data_config(use_chunk_wise_delta=False)
    data_config.model_transforms = _transforms.Group(outputs=[_transforms.SliceActions(2)])
    _, action_transforms = _policy_config.build_serving_transforms(data_config, _two_dim_action_norm_stats())
    model_actions = np.arange(12, dtype=np.float32).reshape(3, 4)

    decoded = _transforms.compose(action_transforms)({"state": np.zeros(2), "actions": model_actions})["actions"]

    expected = model_actions[:, :2] * np.array([2.0, 4.0]) + np.array([1.0, -1.0])
    np.testing.assert_allclose(decoded, expected, rtol=1e-6)


def test_serving_action_chain_is_unchanged_without_model_output_transforms():
    data_config = _make_data_config(use_chunk_wise_delta=False)
    data_config.data_transforms = _transforms.Group(outputs=[_transforms.SliceActions(1)])
    _, action_transforms = _policy_config.build_serving_transforms(data_config, _two_dim_action_norm_stats())

    assert [type(transform) for transform in action_transforms] == [_transforms.Unnormalize, _transforms.SliceActions]


def test_slice_actions_rejects_narrower_actions():
    with pytest.raises(ValueError, match="action dims"):
        _transforms.SliceActions(4)({"actions": np.zeros((3, 2))})


# =============================================================================
# Candidate sampling
# =============================================================================

MESH_DEVICES = 4


@dataclasses.dataclass(frozen=True)
class _ValueOnlyJointTrainConfig:
    """The `TrainConfig` fields serving reads for a joint model without an action head.

    A dataclass because `create_trained_policy` hands the model it serves back to the config with
    `dataclasses.replace`. A real `TrainConfig` would also need a data factory whose image views satisfy the
    model's video contract, which these tests bypass by returning a resolved data config.
    """

    assets_dirs: pathlib.Path
    data: Any
    model: Any
    name: str
    policy_metadata: dict[str, Any]

    @property
    def serving_model_config(self) -> Any:
        return self.model


def _make_value_only_joint_train_config(
    data_config: SimpleNamespace, model_config, tmp_path
) -> _ValueOnlyJointTrainConfig:
    standalone = _make_train_config(data_config, tmp_path)
    return _ValueOnlyJointTrainConfig(
        assets_dirs=standalone.assets_dirs,
        data=standalone.data,
        model=dataclasses.replace(
            model_config, backbone=dataclasses.replace(model_config.backbone, vae_include_decoder=False)
        ),
        name=standalone.name,
        policy_metadata=standalone.policy_metadata,
    )


def _patch_joint_checkpoint_restore(monkeypatch, tmp_path, model) -> pathlib.Path:
    step_dir = tmp_path / "7"
    step_dir.mkdir()
    _checkpoint_markers.save_token_position_convention(step_dir / "assets")
    monkeypatch.setattr(_policy_config._checkpoints, "restore_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(_policy_config._checkpoints, "load_norm_stats", lambda assets_dir, asset_id: {})
    return step_dir


def test_create_trained_policy_serves_a_value_only_joint_model(monkeypatch, tmp_path):
    tiny_config_path = _model_testing.make_tiny_metadata(tmp_path, latent_channels=16)
    value_model, value_config = _model_testing.TinyJointModelBuilder().build_model(
        monkeypatch, tiny_config_path, **_model_testing.ladder_kwargs("dataset_t0")
    )
    assert not value_config.predict_actions
    train_config = _make_value_only_joint_train_config(
        _make_data_config(use_chunk_wise_delta=False), value_config, tmp_path
    )
    step_dir = _patch_joint_checkpoint_restore(monkeypatch, tmp_path, value_model)

    policy = _policy_config.create_trained_policy(train_config, step_dir)

    assert policy.can_compute_value
    assert not policy.can_sample_actions
    observation = {
        "observation_video": np.zeros(
            (3, value_config.obs_num_frames, value_config.pixel_height, value_config.pixel_width), dtype=np.float32
        ),
        "text_embeddings": np.zeros((value_config.text_seq_len, value_config.text_dim), dtype=np.float32),
        "text_embeddings_mask": np.ones((value_config.text_seq_len,), dtype=bool),
        "state": np.zeros((4,), dtype=np.float32),
    }
    prepared = policy.prepare_observation(observation)
    futures = policy.generate_candidate_futures(prepared, 2)
    chunks = np.zeros((2, value_config.action_horizon, value_config.action_dim), dtype=np.float32)
    values = policy.candidate_values(prepared, chunks, np.asarray(futures))
    assert values.shape == (2,)
    assert np.all(np.isfinite(values))
    with pytest.raises(ValueError, match="value-only"):
        policy.infer(observation)


def test_resolve_serving_norm_stats_matches_the_stats_the_policy_normalizes_with():
    delta_stats = _normalize.NormStats(mean=np.array([3.0, 4.0]), std=np.array([2.0, 2.0]))
    plain_stats = _normalize.NormStats(mean=np.zeros(2), std=np.ones(2))
    video_stats = _normalize.NormStats(mean=np.zeros((3, 2)), std=np.ones((3, 2)))
    raw_schema = {
        "actions": plain_stats,
        "actions_chunk_delta": delta_stats,
        "video_conditioning_actions_chunk_delta": video_stats,
        "state": plain_stats,
    }
    data_config = _make_data_config(use_chunk_wise_delta=True)

    resolved = _policy_config.resolve_serving_norm_stats(data_config, raw_schema)
    _, action_chain = _policy_config.build_serving_transforms(data_config, raw_schema)

    assert resolved["actions"] is delta_stats
    assert resolved["video_conditioning_actions"] is video_stats
    unnormalize = next(transform for transform in action_chain if isinstance(transform, _transforms.Unnormalize))
    assert unnormalize.norm_stats["actions"] is delta_stats
    checkpoint_schema = {"actions": delta_stats, "state": plain_stats}
    assert _policy_config.resolve_serving_norm_stats(data_config, checkpoint_schema) is checkpoint_schema
    assert _policy_config.resolve_serving_norm_stats(data_config, None) is None


def _quantile_norm_stats(num_dims: int, q01: float, q99: float) -> _normalize.NormStats:
    return _normalize.NormStats(
        mean=np.zeros(num_dims), std=np.ones(num_dims), q01=np.full(num_dims, q01), q99=np.full(num_dims, q99)
    )


def _quantile_data_config(*, use_chunk_wise_delta: bool = False) -> SimpleNamespace:
    fields = {
        **vars(_make_data_config(use_chunk_wise_delta=use_chunk_wise_delta)),
        "use_quantile_norm": True,
        "quantile_scale_floor": 1e-3,
        "clip_normalized_bounds": {"state": (-5.0, 5.0), "actions": (-3.0, 3.0)},
        "skip_norm_mask": {"state": tuple(range(16))},
        "per_dataset_norm_stats": None,
    }
    return SimpleNamespace(**fields)


@pytest.mark.parametrize("use_chunk_wise_delta", [False, True])
def test_serving_checks_the_resolved_quantile_statistics_as_training_checks_its_own(use_chunk_wise_delta):
    identity = _quantile_norm_stats(16, -1.0, 1.0)
    actions = _quantile_norm_stats(20, -2.0, 2.0)
    action_key = "actions_chunk_delta" if use_chunk_wise_delta else "actions"
    sound = {action_key: actions, "state": identity}
    if use_chunk_wise_delta:
        sound["actions"] = actions
    scaled_history = {**sound, "state_history": _quantile_norm_stats(16, -2.0, 2.0)}
    data_config = _quantile_data_config(use_chunk_wise_delta=use_chunk_wise_delta)

    assert _policy_config.resolve_serving_norm_stats(data_config, sound) is not None
    _policy_config.build_serving_transforms(data_config, sound)
    with pytest.raises(ValueError, match="statistics of 'state_history' are not the identity"):
        _policy_config.resolve_serving_norm_stats(data_config, scaled_history)
    with pytest.raises(ValueError, match="statistics of 'state_history' are not the identity"):
        _policy_config.build_serving_transforms(data_config, scaled_history)


def test_resolve_serving_norm_stats_applies_the_configs_adapter_first():
    adapted = {"actions": _normalize.NormStats(mean=np.zeros(2), std=np.ones(2))}
    data_config = _make_data_config(use_chunk_wise_delta=False)
    data_config.norm_stats_adapter = lambda stats: adapted

    assert _policy_config.resolve_serving_norm_stats(data_config, {"other": None}) is adapted


def test_serving_data_config_and_stats_are_what_create_trained_policy_builds_from(monkeypatch, tmp_path):
    stats = {"actions": _normalize.NormStats(mean=np.zeros(2), std=np.ones(2))}
    data_config = _make_data_config(use_chunk_wise_delta=False)
    train_config = _make_train_config(data_config, tmp_path)
    _patch_checkpoint_loading(monkeypatch, stats)

    loaded_data_config, loaded_stats = _policy_config.load_serving_data_config_and_norm_stats(train_config, tmp_path)

    assert loaded_data_config is data_config
    assert loaded_stats is stats


# =============================================================================
# Gripper-pose convention guard
# =============================================================================


def _unified_data_config() -> SimpleNamespace:
    data_config = _make_data_config(use_chunk_wise_delta=False)
    data_config.unified_state_mapping = object()
    return data_config


@pytest.mark.parametrize("convention", [None, {"gripper_pose_convention": "fitted_calibration"}, {}])
def test_unified_space_serving_refuses_a_checkpoint_without_the_robot_model_convention(tmp_path, convention):
    train_config = _make_train_config(_unified_data_config(), tmp_path)
    if convention is not None:
        _checkpoint_markers.save_pose_convention(tmp_path / "assets", convention)

    with pytest.raises(ValueError, match="robot-model gripper pose convention"):
        _policy_config.load_serving_data_config_and_norm_stats(train_config, tmp_path)


def test_unified_space_serving_accepts_a_checkpoint_with_the_robot_model_convention(monkeypatch, tmp_path):
    data_config = _unified_data_config()
    train_config = _make_train_config(data_config, tmp_path)
    _checkpoint_markers.save_pose_convention(tmp_path / "assets")
    _patch_checkpoint_loading(monkeypatch, {})

    loaded_data_config, _ = _policy_config.load_serving_data_config_and_norm_stats(train_config, tmp_path)

    assert loaded_data_config is data_config


def test_serving_without_a_unified_mapping_does_not_need_the_convention_record(monkeypatch, tmp_path):
    train_config = _make_train_config(_make_data_config(use_chunk_wise_delta=False), tmp_path)
    _patch_checkpoint_loading(monkeypatch, {})

    _policy_config.load_serving_data_config_and_norm_stats(train_config, tmp_path)


# =============================================================================
# Token position convention guard
# =============================================================================


def _joint_model_config(**overrides):
    """A joint video model config; by default it carries candidate-action tokens (it has a value function)."""
    return _model_testing.joint_model_config(**overrides)


@pytest.mark.parametrize("recorded", [None, _policy_config._joint_config.LEGACY_TOKEN_POSITION_CONVENTION])
def test_serving_refuses_a_checkpoint_without_the_current_token_position_convention(tmp_path, recorded):
    if recorded is not None:
        _checkpoint_markers.save_token_position_convention(tmp_path / "assets", recorded)

    with pytest.raises(ValueError, match="token position convention"):
        _policy_config.require_current_token_positions(SimpleNamespace(name="test"), _joint_model_config(), tmp_path)


def test_serving_accepts_a_checkpoint_with_the_current_token_position_convention(tmp_path):
    _checkpoint_markers.save_token_position_convention(tmp_path / "assets")

    _policy_config.require_current_token_positions(SimpleNamespace(name="test"), _joint_model_config(), tmp_path)


def test_serving_refuses_a_config_recording_the_legacy_token_position_convention(tmp_path):
    _checkpoint_markers.save_token_position_convention(tmp_path / "assets")
    legacy_config = _joint_model_config(
        token_position_convention=_policy_config._joint_config.LEGACY_TOKEN_POSITION_CONVENTION
    )

    with pytest.raises(ValueError, match="token position convention"):
        _policy_config.require_current_token_positions(SimpleNamespace(name="test"), legacy_config, tmp_path)


def test_serving_a_video_model_without_tokens_outside_the_video_needs_no_token_position_record(tmp_path):
    video_only_config = _joint_model_config(value_function_config=None, value_loss_weight=0.0)

    _policy_config.require_current_token_positions(SimpleNamespace(name="test"), video_only_config, tmp_path)


def test_create_trained_policy_refuses_a_joint_checkpoint_without_the_token_position_record_before_restoring(
    monkeypatch, tmp_path
):
    tiny_config_path = _model_testing.make_tiny_metadata(tmp_path, latent_channels=16)
    value_model, value_config = _model_testing.TinyJointModelBuilder().build_model(
        monkeypatch, tiny_config_path, **_model_testing.ladder_kwargs("dataset_t0")
    )
    train_config = _make_value_only_joint_train_config(
        _make_data_config(use_chunk_wise_delta=False), value_config, tmp_path
    )
    step_dir = _patch_joint_checkpoint_restore(monkeypatch, tmp_path, value_model)
    (step_dir / "assets" / _checkpoint_markers.TOKEN_POSITION_CONVENTION_FILENAME).unlink()
    restores = []
    monkeypatch.setattr(
        _policy_config._checkpoints,
        "restore_model",
        lambda *args, **kwargs: restores.append(args) or value_model,
    )

    with pytest.raises(ValueError, match="token position convention"):
        _policy_config.create_trained_policy(train_config, step_dir)
    assert not restores


def test_restore_joint_video_model_refuses_a_checkpoint_without_the_token_position_record(tmp_path):
    train_config = SimpleNamespace(name="generator", model=_joint_model_config())

    with pytest.raises(ValueError, match="token position convention"):
        _policy_config.restore_joint_video_model(train_config, tmp_path, mesh=None, include_decoder=False)


# =============================================================================
# Action-conditioned future generator
# =============================================================================


def test_rows_are_padded_to_the_data_parallel_width_by_repeating_real_rows():
    rows = {"a": np.arange(6, dtype=np.float32).reshape(3, 2), "b": np.arange(3, dtype=np.float32)}

    assert [_sharding.rows_padded_to_multiple(count, 4) for count in (1, 4, 5, 8)] == [4, 4, 8, 8]
    padded = _sharding.repeat_rows_to_count(rows, 8)

    np.testing.assert_array_equal(np.asarray(padded["b"]), [0, 1, 2, 0, 1, 2, 0, 1])
    np.testing.assert_array_equal(np.asarray(padded["a"])[3:6], rows["a"])


# =============================================================================
# FSDP-sharded serving weights beside a replicated actor
# =============================================================================


def test_create_trained_policy_rejects_a_mesh_together_with_inference_device_counts(monkeypatch, tmp_path):
    train_config = _make_train_config(_make_data_config(use_chunk_wise_delta=False), tmp_path)
    _patch_checkpoint_loading(monkeypatch, {})

    for sizes in ({"inference_fsdp_devices": 2}, {"inference_tensor_devices": 2}):
        with pytest.raises(ValueError, match="either `mesh` or the inference_fsdp_devices"):
            _policy_config.create_trained_policy(train_config, tmp_path, mesh=object(), **sizes)


@pytest.mark.parametrize("sizes", [{"num_fsdp_devices": 2}, {"num_tensor_devices": 2}])
def test_make_inference_mesh_rejects_splitting_weights_over_a_single_device(monkeypatch, sizes):
    monkeypatch.setattr(jax, "device_count", lambda: 1)

    with pytest.raises(ValueError, match="on a single device"):
        _policy.make_inference_mesh(**sizes)


def test_hybrid_weight_placement_on_a_multi_device_mesh():
    """Runs in a subprocess because the CPU device count is fixed when the backend initializes."""
    environment = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={MESH_DEVICES}",
    }
    result = subprocess.run(
        [sys.executable, __file__, _HYBRID_PLACEMENT_WORKER],
        env=environment,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert result.returncode == 0, f"hybrid placement worker failed:\n{result.stderr[-4000:]}"


_HYBRID_PLACEMENT_WORKER = "hybrid_placement"


def _spec_axes(array: jax.Array) -> set[str]:
    spec = array.sharding.spec
    return {axis for entry in spec for axis in (entry if isinstance(entry, tuple) else (entry,)) if axis is not None}


def _check_hybrid_weight_placement() -> None:
    assert jax.device_count() == MESH_DEVICES
    with pytest.MonkeyPatch.context() as monkeypatch, tempfile.TemporaryDirectory() as directory:
        tmp_path = pathlib.Path(directory)
        tiny_config_path = _model_testing.make_tiny_metadata(tmp_path, latent_channels=16)
        model, config = _model_testing.TinyJointModelBuilder().build_model(
            monkeypatch, tiny_config_path, **_model_testing.ladder_kwargs("dataset_t0")
        )
        train_config = _make_value_only_joint_train_config(
            _make_data_config(use_chunk_wise_delta=False), config, tmp_path
        )
        step_dir = _patch_joint_checkpoint_restore(monkeypatch, tmp_path, model)
        restore_meshes = []
        fsdp_sharding = _sharding.fsdp_sharding
        # The tiny model has no weight above the default size threshold below which weights stay replicated.
        monkeypatch.setattr(
            _sharding,
            "fsdp_sharding",
            lambda tree, mesh, **kwargs: fsdp_sharding(tree, mesh, **{"min_size_mbytes": 0, **kwargs}),
        )

        def restore_like_the_real_one(
            restore_config, checkpoint_dir, step, mesh, init_rng, *, params_dtype=None, shared_params=None
        ):
            """Place the weights as `init_train_state` does: FSDP over the mesh."""
            del restore_config, checkpoint_dir, step, init_rng, params_dtype
            assert shared_params is None
            restore_meshes.append(mesh)
            graphdef, state = nnx.split(model)
            return nnx.merge(graphdef, jax.device_put(state, _sharding.fsdp_sharding(state, mesh)))

        monkeypatch.setattr(_policy_config._checkpoints, "restore_model", restore_like_the_real_one)

        fsdp_policy = _policy_config.create_trained_policy(train_config, step_dir, inference_fsdp_devices=MESH_DEVICES)
        replicated_policy = _policy_config.create_trained_policy(train_config, step_dir)

        assert dict(restore_meshes[0].shape) == {"batch": 1, "fsdp": MESH_DEVICES, "tensor": 1}
        assert dict(restore_meshes[1].shape) == {"batch": MESH_DEVICES, "fsdp": 1, "tensor": 1}
        fsdp_leaves = jax.tree.leaves(fsdp_policy._frozen_state)
        assert any("fsdp" in _spec_axes(leaf) for leaf in fsdp_leaves), "no weight stayed sharded over fsdp"
        assert all(leaf.sharding.is_fully_replicated for leaf in jax.tree.leaves(replicated_policy._frozen_state))

        observation = {
            "observation_video": np.zeros(
                (3, config.obs_num_frames, config.pixel_height, config.pixel_width), dtype=np.float32
            ),
            "text_embeddings": np.zeros((config.text_seq_len, config.text_dim), dtype=np.float32),
            "text_embeddings_mask": np.ones((config.text_seq_len,), dtype=bool),
            "state": np.zeros((4,), dtype=np.float32),
        }
        num_candidates = 3
        chunks = (
            np.random.default_rng(0)
            .normal(size=(num_candidates, config.action_horizon, config.action_dim))
            .astype(np.float32)
        )
        replicated_prepared = replicated_policy.prepare_observation(observation)
        futures = np.asarray(replicated_policy.generate_candidate_futures(replicated_prepared, num_candidates))
        expected = replicated_policy.candidate_values(replicated_prepared, chunks, futures)
        fsdp_prepared = fsdp_policy.prepare_observation(observation)
        actual = fsdp_policy.candidate_values(fsdp_prepared, chunks, futures)
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        assert fsdp_policy.generate_candidate_futures(fsdp_prepared, num_candidates).shape == futures.shape

    actor_policy = _policy.Policy(_TinyWeightsModel(), mesh=_policy.make_inference_mesh())
    assert all(leaf.sharding.is_fully_replicated for leaf in jax.tree.leaves(actor_policy._frozen_state))
    assert actor_policy._mesh.shape[_sharding.FSDP_AXIS] == 1


def test_a_gcs_step_directory_is_read_in_place_and_never_copied_to_the_cache(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("a gs:// checkpoint must not be copied to the local cache")

    monkeypatch.setattr(_policy_config.download, "maybe_download", forbidden)

    resolved = _policy_config.resolve_checkpoint_dir("gs://bucket/checkpoints/run/42/4000")

    assert resolved.name == "4000"
    assert str(resolved.parent) == "gs://bucket/checkpoints/run/42"
    stats = {"actions": _normalize.NormStats(mean=np.zeros(2), std=np.ones(2))}
    train_config = _make_train_config(_make_data_config(use_chunk_wise_delta=False), tmp_path)
    seen_assets = []
    monkeypatch.setattr(
        _policy_config._checkpoints,
        "load_norm_stats",
        lambda assets_dir, asset_id: seen_assets.append(str(assets_dir)) or stats,
    )
    _, loaded_stats = _policy_config.load_serving_data_config_and_norm_stats(
        train_config, "gs://bucket/checkpoints/run/42/4000"
    )
    assert loaded_stats is stats
    assert seen_assets == ["gs://bucket/checkpoints/run/42/4000/assets"]


def test_a_local_step_directory_still_goes_through_the_cache(monkeypatch, tmp_path):
    downloaded = []
    monkeypatch.setattr(
        _policy_config.download, "maybe_download", lambda url: downloaded.append(url) or pathlib.Path(url)
    )

    assert _policy_config.resolve_checkpoint_dir(tmp_path) == tmp_path
    assert downloaded == [str(tmp_path)]


def test_policy_frees_the_pre_placement_weights_on_a_multi_device_mesh():
    """Runs in a subprocess because the CPU device count is fixed when the backend initializes."""
    environment = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={MESH_DEVICES}",
    }
    result = subprocess.run(
        [sys.executable, __file__, _PLACEMENT_FREES_ORIGINALS_WORKER],
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, f"placement worker failed:\n{result.stderr[-4000:]}"


_PLACEMENT_FREES_ORIGINALS_WORKER = "placement_frees_originals"


class _TinyWeightsModel(nnx.Module):
    """A model with weights and no sampler, for tests of how a `Policy` places weights."""

    def __init__(self):
        self.weight = nnx.Param(jnp.ones((8, 8)))
        self.bias = nnx.Param(jnp.zeros((8,)))

    def sample_actions(self, *args, **kwargs):
        raise AssertionError("not reached")


def _param_arrays(module: nnx.Module) -> list[jax.Array]:
    return jax.tree.leaves(nnx.state(module))


def _check_policy_frees_the_pre_placement_weights() -> None:
    assert jax.device_count() == MESH_DEVICES

    mesh = _policy.make_inference_mesh()
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    restored_sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.asarray(jax.devices()[::-1]), ("restored",)), jax.sharding.PartitionSpec()
    )
    assert restored_sharding != replicated_sharding

    model = _TinyWeightsModel()
    nnx.update(model, jax.device_put(nnx.state(model), restored_sharding))
    model_originals = [weakref.ref(array) for array in _param_arrays(model)]

    policy = _policy.Policy(model, mesh=mesh)
    gc.collect()

    for leaf in _param_arrays(model):
        assert leaf.sharding == replicated_sharding, "the model still holds an array in the restored placement"
    assert policy._model is model
    for placed, held in zip(jax.tree.leaves(policy._frozen_state), _param_arrays(model), strict=True):
        assert placed is held
    assert all(reference() is None for reference in model_originals), "the pre-placement arrays are still referenced"


def test_future_decode_runs_one_row_per_chip_per_call_on_a_multi_device_mesh():
    """Runs in a subprocess because the CPU device count is fixed when the backend initializes."""
    environment = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={MESH_DEVICES}",
    }
    result = subprocess.run(
        [sys.executable, __file__, _CHUNKED_DECODE_WORKER],
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, f"chunked decode worker failed:\n{result.stderr[-4000:]}"


_CHUNKED_DECODE_WORKER = "chunked_decode"


def _check_future_decode_is_chunked_and_row_sharded() -> None:
    from optimist.policies import mot_policy as _mot_policy

    assert jax.device_count() == MESH_DEVICES

    @jax.jit
    def decode(latents: jax.Array) -> jax.Array:
        pixels = latents.sum(axis=(1, 2))[:, None, None, None] * jnp.ones((1, 2, 3, 3))
        return pixels.astype(jnp.uint8)

    for mesh in (_policy.make_inference_mesh(), _policy.make_inference_mesh(num_fsdp_devices=MESH_DEVICES)):
        calls = []

        def decode_chunk(latents: jax.Array, calls=calls) -> np.ndarray:
            calls.append((latents.shape[0], len({shard.device for shard in latents.addressable_shards})))
            assert all(shard.data.shape[0] == 1 for shard in latents.addressable_shards)
            return np.asarray(decode(latents))

        num_futures = 2 * MESH_DEVICES
        latents = jnp.arange(num_futures * 4 * 2, dtype=jnp.float32).reshape(num_futures, 4, 2) % 5
        reference = np.asarray(decode(latents))

        decoded = _mot_policy.decode_futures_in_data_parallel_chunks(decode_chunk, latents, mesh=mesh)
        assert calls == [(MESH_DEVICES, MESH_DEVICES)] * 2
        assert decoded.shape == reference.shape
        np.testing.assert_array_equal(decoded, reference)

        calls.clear()
        decoded = _mot_policy.decode_futures_in_data_parallel_chunks(decode_chunk, latents[:6], mesh=mesh)
        assert calls == [(MESH_DEVICES, MESH_DEVICES)] * 2
        np.testing.assert_array_equal(decoded, reference[:6])


_ENCODER_CONFIG = SimpleNamespace(name="encoder", max_tokens=4)


@pytest.mark.parametrize(
    ("lent_encoder_config", "lends_an_encoder", "refusal"),
    [
        (_ENCODER_CONFIG, True, None),
        (_ENCODER_CONFIG, False, "builds no prompt encoder"),
        (SimpleNamespace(name="another encoder", max_tokens=4), True, "another encoder"),
    ],
)
def test_a_model_sharing_a_policys_weights_reuses_its_prompt_encoder_only_when_built_from_the_same_config(
    lent_encoder_config, lends_an_encoder, refusal
):
    encoded_mask_shapes = []

    def encode_prompt_tokens(batch):
        encoded_mask_shapes.append(batch[_text_embedding_lookup.LATENT_TEXT_MASKS_KEY].shape)
        return batch

    # Built without a tokenizer: only its presence in the input chain is read.
    tokenize = object.__new__(_ltx_prompt_tokens.TokenizeLatentPrompts)
    data_config = SimpleNamespace(data_transforms=SimpleNamespace(inputs=[tokenize]))
    train_config = SimpleNamespace(name="values", data=SimpleNamespace(online_text_encoder=_ENCODER_CONFIG))
    shared_weights = _policy_config.SharedWeights(
        params=nnx.State({}),
        mesh=_policy.make_single_device_mesh(),
        text_encoder_config=lent_encoder_config,
        encode_prompt_tokens=encode_prompt_tokens if lends_an_encoder else None,
    )

    def select_encoder():
        return _policy_config.prompt_token_encoder_for_serving(
            train_config, data_config, jax.devices(), num_latent_text_slots=3, shared_weights=shared_weights
        )

    if refusal is None:
        assert select_encoder() is encode_prompt_tokens
        assert encoded_mask_shapes == [(1, 3, _ENCODER_CONFIG.max_tokens)]
    else:
        with pytest.raises(ValueError, match=refusal):
            select_encoder()
        assert encoded_mask_shapes == []


def test_a_mesh_on_devices_refuses_devices_that_do_not_split_into_tensor_groups():
    with pytest.raises(ValueError, match="do not split into groups of 2"):
        _policy.make_mesh_on_devices(jax.devices()[:1] * 3, num_tensor_devices=2)


if __name__ == "__main__":
    if sys.argv[1:] == [_CHUNKED_DECODE_WORKER]:
        _check_future_decode_is_chunked_and_row_sharded()
    elif sys.argv[1:] == [_HYBRID_PLACEMENT_WORKER]:
        _check_hybrid_weight_placement()
    elif sys.argv[1:] == [_PLACEMENT_FREES_ORIGINALS_WORKER]:
        _check_policy_frees_the_pre_placement_weights()
    else:
        raise ValueError(f"Unknown worker {sys.argv[1:]}.")
