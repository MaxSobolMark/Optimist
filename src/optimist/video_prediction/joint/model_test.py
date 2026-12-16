"""Tests for JointVideoModel and its config, latent, mesh, scheduler and VAE modules.

The `joint.schedulers` parity tests compare the JAX port against a verbatim copy of
FastWAM's torch scheduler (`_test_fixtures/fastwam_scheduler_continuous.py`).

Model-level tests require the optional `maxdiffusion` dependency and build a tiny backbone
against a fake VAE. Tests that use the same tiny configuration share one built model per
test class through the `shared_tiny_model` fixture; a test that perturbs parameters or
patches instance attributes works on an `nnx.clone` of it. The FSDP all-gather compile
check runs in a subprocess and is marked `manual`.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import types
from typing import Any

from flax import nnx
import flax.linen.partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optimist.models import model as _model
import optimist.shared.nnx_utils as nnx_utils
import optimist.training.sharding as training_sharding
import optimist.training.weight_loaders as _weight_loaders
from optimist.value_functions import base_value_functions as _value_fn
from optimist.video_prediction import latent_descriptors as _descriptors
import optimist.video_prediction.backbones.ltx as _ltx_backbone
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
import optimist.video_prediction.joint.action_sampling as _action_sampling
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.latents as _joint_latents
import optimist.video_prediction.joint.losses as _losses
import optimist.video_prediction.joint.mesh as _joint_mesh
import optimist.video_prediction.joint.model as _joint_model
from optimist.video_prediction.joint.model_testing import TinyJointModelBuilder
from optimist.video_prediction.joint.model_testing import build_action_conditioned_model
from optimist.video_prediction.joint.model_testing import candidate_windows
from optimist.video_prediction.joint.model_testing import flow_ladder_kwargs
from optimist.video_prediction.joint.model_testing import flow_mot_kwargs
from optimist.video_prediction.joint.model_testing import install_prefix_mean_vae
from optimist.video_prediction.joint.model_testing import joint_model_config
from optimist.video_prediction.joint.model_testing import ladder_kwargs
from optimist.video_prediction.joint.model_testing import make_tiny_metadata
from optimist.video_prediction.joint.model_testing import mixed_duration_kwargs
from optimist.video_prediction.joint.model_testing import mot_kwargs
from optimist.video_prediction.joint.model_testing import observation_rows
from optimist.video_prediction.joint.model_testing import quarter_second_grid
from optimist.video_prediction.joint.schedulers import Pi05ActionFlowTrainingScheduler
from optimist.video_prediction.joint.schedulers import WanContinuousFlowMatchScheduler
from optimist.video_prediction.joint.schedulers import flow_euler_sigmas
from optimist.video_prediction.joint.umi_proprio_testing import UMI_IDENTITY_POSE
from optimist.video_prediction.joint.umi_proprio_testing import assert_scaled_within_one_ulp
from optimist.video_prediction.joint.umi_proprio_testing import exact_umi_states
from optimist.video_prediction.joint.umi_proprio_testing import legacy_umi_statistics_around
from optimist.video_prediction.joint.umi_proprio_testing import umi_features_reference
from optimist.video_prediction.joint.umi_proprio_testing import umi_scaled_reference
from optimist.video_prediction.joint.umi_proprio_testing import umi_scaling_float64
from optimist.video_prediction.joint.umi_proprio_testing import umi_scaling_reference
from optimist.video_prediction.joint.umi_proprio_testing import write_v1_umi_statistics_json
import optimist.video_prediction.joint.vae as _joint_vae
import optimist.video_prediction.joint.video_sampling as _video_sampling
import optimist_core.array_typing as at
import optimist_core.normalize as _normalize
import optimist_core.transforms as _transforms


@pytest.mark.parametrize("duration", [None, 0.0, 1.0])
def test_cached_generation_rejects_action_conditioning_even_at_zero_duration(duration):
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            backbone_feature_depth=None,
            classifier_free_guidance_scale=0.0,
            zero_action_guidance_scale=0.0,
            video_conditions_on_actions=True,
            proprio_dim=None,
            backbone=types.SimpleNamespace(validation_solver="euler"),
        ),
        backbone=object(),
    )
    model_class = _joint_model.JointVideoModel
    assert not model_class.supports_cached_video_generation(model)
    with pytest.raises(ValueError, match="video_conditions_on_actions=False"):
        model_class.generate_latents.__wrapped__(
            model,
            {},
            rng=None,
            max_videos=1,
            cache_observation_conditioning=True,
            action_conditioning_duration_seconds=duration,
        )
    model.supports_cached_video_generation = lambda: model_class.supports_cached_video_generation(model)
    with pytest.raises(ValueError, match="supports cached video generation"):
        model_class.prepare_serving_cache.__wrapped__(model, None)


def _cache_capable_model(validation_solver: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        config=types.SimpleNamespace(
            video_conditions_on_actions=False,
            proprio_dim=None,
            num_latent_text_slots=None,
            zero_action_guidance_scale=0.0,
            backbone=types.SimpleNamespace(validation_solver=validation_solver),
        )
    )


@pytest.mark.parametrize("validation_solver", ["unipc", "euler", "pdd"])
def test_cached_generation_supports_action_disabled_model(validation_solver):
    assert _joint_model.JointVideoModel.supports_cached_video_generation(_cache_capable_model(validation_solver))


def test_device_decoder_supported_layout_reaches_observation_source_validation():
    model = types.SimpleNamespace(config=types.SimpleNamespace(video_latent_decode_mode="obs_latents_joint"))
    with pytest.raises(ValueError, match="Pass exactly one"):
        _joint_model.JointVideoModel.decode_future_frames_uint8.__wrapped__(model, None)


def test_predict_video_velocity_rescales_guidance_like_ltx():
    """The guided clean-sample estimate is rescaled to the conditional one's spread, then blended."""
    rng = np.random.default_rng(0)
    sample = rng.normal(size=(2, 3, 2, 2, 2)).astype(np.float32)
    conditional_velocity = rng.normal(size=sample.shape).astype(np.float32)
    unconditional_velocity = rng.normal(size=sample.shape).astype(np.float32)
    sigma, guidance_scale, guidance_rescale = 0.6, 3.0, 0.7

    class FakeBackbone:
        def __call__(self, **kwargs):
            del kwargs
            return types.SimpleNamespace(
                video_velocity=jnp.concatenate([conditional_velocity, unconditional_velocity], axis=0)
            )

    guided = _video_sampling._predict_video_velocity(
        FakeBackbone(),
        xt=jnp.concatenate([sample, sample], axis=0),
        t=jnp.full((4, 1), sigma * 1000.0, dtype=jnp.float32),
        obs_latents=jnp.zeros((4, 3, 1, 2, 2), dtype=jnp.float32),
        actions_for_backbone=None,
        text_emb=jnp.zeros((4, 1, 1), dtype=jnp.float32),
        text_mask=jnp.ones((4, 1), dtype=jnp.bool_),
        proprio=None,
        video_action_eligibility_mask=None,
        classifier_free_guidance_scale=guidance_scale,
        classifier_free_guidance_rescale=guidance_rescale,
        sigma=jnp.float32(sigma),
    )

    # diffusers' LTX2Pipeline: delta-form guidance on x0 estimates, then `rescale_noise_cfg` (unbiased std).
    conditional_x0 = sample - sigma * conditional_velocity
    unconditional_x0 = sample - sigma * unconditional_velocity
    guided_x0 = conditional_x0 + (guidance_scale - 1.0) * (conditional_x0 - unconditional_x0)
    axes = (1, 2, 3, 4)
    std_ratio = conditional_x0.std(axis=axes, ddof=1, keepdims=True) / guided_x0.std(axis=axes, ddof=1, keepdims=True)
    expected_x0 = guidance_rescale * guided_x0 * std_ratio + (1.0 - guidance_rescale) * guided_x0
    np.testing.assert_allclose(np.asarray(guided), (sample - expected_x0) / sigma, rtol=1e-5, atol=1e-5)


def test_expert_arm_pose_features_match_scipy():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(0)
    left_rotations = Rotation.random(3, random_state=rng)
    right_rotations = Rotation.random(3, random_state=rng)
    left_positions = rng.uniform(-1.0, 1.0, size=(3, 3))
    right_positions = rng.uniform(-1.0, 1.0, size=(3, 3))
    state = np.concatenate(
        [left_positions, right_positions, left_rotations.as_quat(), right_rotations.as_quat(), np.ones((3, 2))],
        axis=-1,
    )

    projected_gravity, relative_gripper_pose = _joint_model._expert_arm_pose_features(jnp.asarray(state))

    gravity = np.array([0.0, 0.0, -1.0])
    np.testing.assert_allclose(projected_gravity[:, :3], left_rotations.inv().apply(gravity), atol=1e-5)
    np.testing.assert_allclose(projected_gravity[:, 3:], right_rotations.inv().apply(gravity), atol=1e-5)
    np.testing.assert_allclose(
        relative_gripper_pose[:, :3], left_rotations.inv().apply(right_positions - left_positions), atol=1e-5
    )
    relative_rotations = (left_rotations.inv() * right_rotations).as_matrix()
    np.testing.assert_allclose(
        relative_gripper_pose[:, 3:],
        np.concatenate([relative_rotations[:, :, 0], relative_rotations[:, :, 1]], axis=-1),
        atol=1e-5,
    )


# =============================================================================
# Expert UMI proprio: features, scaling and frozen statistics
# =============================================================================


def _random_unit_quaternions(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    quaternions = rng.normal(size=(*shape, 4))
    return quaternions / np.linalg.norm(quaternions, axis=-1, keepdims=True)


def _random_unified_states(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Unified 16D states: both positions, both unit xyzw quaternions, both gripper openings."""
    return np.concatenate(
        [
            rng.uniform(-0.5, 0.5, size=(*shape, 6)),
            _random_unit_quaternions(rng, shape),
            _random_unit_quaternions(rng, shape),
            rng.uniform(0.0, 1.0, size=(*shape, 2)),
        ],
        axis=-1,
    ).astype(np.float32)


def _umi_norm_stats(
    num_lags: int,
    *,
    q01: float = -2.0,
    q99: float = 2.0,
    lag_dim: int = _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM,
) -> _normalize.NormStats:
    feature_dim = _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM + lag_dim * num_lags
    return _normalize.NormStats(
        mean=np.zeros(feature_dim, dtype=np.float32),
        std=np.ones(feature_dim, dtype=np.float32),
        q01=np.full(feature_dim, q01, dtype=np.float32),
        q99=np.full(feature_dim, q99, dtype=np.float32),
    )


def _umi_layout(lag_seconds=(0.1, 0.2), variant="legacy_by_lag") -> _joint_config.StateHistoryLayout:
    return _joint_config.StateHistoryLayout(variant, tuple(lag_seconds))


def _flat_umi_features(state, history, variant="legacy_by_lag") -> jnp.ndarray:
    """`expert_umi_proprio_features` as the flat vector of `variant`'s layout, for as many lags as `history` has."""
    layout = _umi_layout(tuple(0.1 * (rank + 1) for rank in range(history.shape[-2])), variant)
    return _umi_proprio.flat_expert_umi_proprio_features(state, history, layout)


def _write_umi_statistics(path, lag_seconds=(0.1, 0.2), **overrides) -> str:
    arguments = {
        "norm_stats": _umi_norm_stats(len(lag_seconds)),
        "layout": _umi_layout(lag_seconds),
        "samples_per_source": {(0,): 7, (1, 0): 5},
        "catalog_id": "catalog",
        "norm_stats_path": "assets/joint/norm_stats.json",
        **overrides,
    }
    _umi_proprio.write_expert_umi_proprio_statistics(str(path), **arguments)
    return str(path)


def _relative_pose_reference(frame_position, frame_quaternion, other_position, other_quaternion) -> np.ndarray:
    """`[R_A^T (p_B - p_A), first two columns of R_A^T R_B]` for A = frame, B = other, through SciPy."""
    from scipy.spatial.transform import Rotation

    frame = Rotation.from_quat(frame_quaternion)
    other = Rotation.from_quat(other_quaternion)
    relative_rotation = (frame.inv() * other).as_matrix()
    return np.concatenate(
        [frame.inv().apply(other_position - frame_position), relative_rotation[:, :, 0], relative_rotation[:, :, 1]],
        axis=-1,
    )


def _arm_poses(states: np.ndarray):
    left = (states[:, _joint_config.UNIFIED_STATE_LEFT_POSITION_SLICE], states[:, 6:10])
    right = (states[:, _joint_config.UNIFIED_STATE_RIGHT_POSITION_SLICE], states[:, 10:14])
    return left, right


def test_expert_umi_proprio_features_match_scipy():
    rng = np.random.default_rng(0)
    batch_size, num_lags = 3, 2
    state = _random_unified_states(rng, (batch_size,))
    history = _random_unified_states(rng, (batch_size, num_lags))

    features = np.asarray(_flat_umi_features(state, history))

    assert features.shape == (batch_size, 20 + 38 * num_lags)
    left, right = _arm_poses(state)
    current = np.concatenate(
        [
            state[:, 14:16],
            _relative_pose_reference(*left, *right),
            _relative_pose_reference(*right, *left),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(features[:, :20], current, atol=1e-5)
    for lag_index in range(num_lags):
        past = history[:, lag_index]
        past_left, past_right = _arm_poses(past)
        expected_lag = np.concatenate(
            [
                _relative_pose_reference(*left, *past_left),
                _relative_pose_reference(*right, *past_right),
                _relative_pose_reference(*past_left, *past_right),
                _relative_pose_reference(*past_right, *past_left),
                past[:, 14:16],
            ],
            axis=-1,
        )
        start = 20 + 38 * lag_index
        np.testing.assert_allclose(features[:, start : start + 38], expected_lag, atol=1e-5)


def test_expert_umi_proprio_features_ignore_the_base_frame():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(1)
    batch_size, num_lags = 3, 2
    state = _random_unified_states(rng, (batch_size,))
    history = _random_unified_states(rng, (batch_size, num_lags))
    world = Rotation.random(random_state=rng)
    offset = rng.uniform(-1.0, 1.0, size=3)

    def move(states: np.ndarray) -> np.ndarray:
        left, right = _arm_poses(states)
        return np.concatenate(
            [
                world.apply(left[0]) + offset,
                world.apply(right[0]) + offset,
                (world * Rotation.from_quat(left[1])).as_quat(),
                (world * Rotation.from_quat(right[1])).as_quat(),
                states[:, 14:16],
            ],
            axis=-1,
        ).astype(np.float32)

    moved_history = np.stack([move(history[:, lag_index]) for lag_index in range(num_lags)], axis=1)
    features = _flat_umi_features(state, history)
    moved_features = _flat_umi_features(move(state), moved_history)

    np.testing.assert_allclose(np.asarray(moved_features), np.asarray(features), atol=1e-4)


def test_expert_umi_proprio_features_reject_misshapen_inputs():
    state = np.zeros((2, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="unified 16D state"):
        _umi_proprio.expert_umi_proprio_features(np.zeros((2, 14), dtype=np.float32), np.zeros((2, 3, 16)))
    with pytest.raises(ValueError, match="state_history must have shape"):
        _umi_proprio.expert_umi_proprio_features(state, np.zeros((2, 3, 14), dtype=np.float32))
    with pytest.raises(ValueError, match="state_history must have shape"):
        _umi_proprio.expert_umi_proprio_features(state, np.zeros((3, 3, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="state_history must have shape"):
        _umi_proprio.expert_umi_proprio_features(state, np.zeros((2, 16), dtype=np.float32))


@pytest.mark.parametrize("num_lags", [1, 15])
def test_expert_umi_proprio_feature_groups_tile_the_layout_in_order(num_lags):
    groups = _umi_layout(tuple(0.1 * (rank + 1) for rank in range(num_lags))).feature_groups()

    assert groups[0][1].start == 0
    for (_, earlier), (_, later) in itertools.pairwise(groups):
        assert earlier.stop == later.start
    assert groups[-1][1].stop == _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM + (
        _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM * num_lags
    )
    names = [name for name, _ in groups]
    assert len(set(names)) == len(names)
    assert names[:3] == ["gripper", "right_in_left", "left_in_right"]
    assert names[3:8] == [
        "lag1_left_in_current_left",
        "lag1_right_in_current_right",
        "lag1_right_in_left",
        "lag1_left_in_right",
        "lag1_gripper",
    ]
    assert [group.stop - group.start for _, group in groups[:8]] == [2, 9, 9, 9, 9, 9, 9, 2]


def test_expert_umi_proprio_feature_groups_name_the_columns_they_cover():
    rng = np.random.default_rng(2)
    state = _random_unified_states(rng, (2,))
    history = _random_unified_states(rng, (2, 3))
    features = np.asarray(_flat_umi_features(state, history))
    columns = dict(_umi_layout((0.1, 0.2, 0.3)).feature_groups())

    np.testing.assert_allclose(features[:, columns["gripper"]], state[:, 14:16], atol=1e-6)
    np.testing.assert_allclose(features[:, columns["lag2_gripper"]], history[:, 1, 14:16], atol=1e-6)
    left, right = _arm_poses(state)
    past_left, past_right = _arm_poses(history[:, 2])
    np.testing.assert_allclose(
        features[:, columns["lag3_right_in_current_right"]], _relative_pose_reference(*right, *past_right), atol=1e-5
    )
    np.testing.assert_allclose(
        features[:, columns["lag3_left_in_right"]], _relative_pose_reference(*past_right, *past_left), atol=1e-5
    )
    np.testing.assert_allclose(
        features[:, columns["left_in_right"]], _relative_pose_reference(*right, *left), atol=1e-5
    )


@pytest.mark.parametrize("variant", ["legacy_by_lag", "chronological", "chronological_own_motion"])
def test_unflattening_the_umi_features_undoes_the_layout_and_keeps_the_row_order(variant):
    rng = np.random.default_rng(4)
    num_lags = 3
    batch_size = 2
    layout = _umi_layout((0.1, 0.2, 0.3), variant)
    state = _random_unified_states(rng, (batch_size,))
    history = _random_unified_states(rng, (batch_size, num_lags))
    current, all_rows = _umi_proprio.expert_umi_proprio_features(state, history)
    rows = layout.row_features(all_rows)
    features = layout.flatten(current, rows)

    split_current, split_rows = layout.unflatten(features)

    assert split_current.shape == (batch_size, _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM)
    assert split_rows.shape == (batch_size, num_lags, layout.lag_dim)
    np.testing.assert_array_equal(split_current, current)
    np.testing.assert_array_equal(split_rows, rows)
    current_columns = slice(0, 20) if variant == "legacy_by_lag" else slice(-20, None)
    np.testing.assert_array_equal(np.asarray(features)[:, current_columns], current)
    for row_index in range(num_lags):
        moved_history = history.copy()
        moved_history[:, row_index] = _random_unified_states(rng, (batch_size,))
        moved_current, moved_all_rows = _umi_proprio.expert_umi_proprio_features(state, moved_history)
        moved_rows = layout.row_features(moved_all_rows)
        np.testing.assert_array_equal(moved_current, current)
        row_changed = [bool(np.any(np.asarray(moved_rows[:, j]) != np.asarray(rows[:, j]))) for j in range(num_lags)]
        assert row_changed == [j == row_index for j in range(num_lags)]


@pytest.mark.parametrize("variant", ["legacy_by_lag", "chronological", "chronological_own_motion"])
def test_hiding_grippers_removes_every_gripper_opening_and_keeps_the_poses(variant):
    """Without grippers, states that differ only in their gripper openings give the same features, and every other
    feature is left as it was."""
    rng = np.random.default_rng(5)
    layout = _umi_layout((0.1, 0.2, 0.3), variant)
    state = _random_unified_states(rng, (2,))
    history = _random_unified_states(rng, (2, 3))
    other_state, other_history = state.copy(), history.copy()
    other_state[..., 14:16] = rng.uniform(size=(2, 2))
    other_history[..., 14:16] = rng.uniform(size=(2, 3, 2))

    def features(state, history, *, hide):
        current, all_rows = _umi_proprio.expert_umi_proprio_features(state, history)
        rows = layout.row_features(all_rows)
        return layout.without_grippers(current, rows) if hide else (current, rows)

    hidden_current, hidden_rows = features(state, history, hide=True)
    other_current, other_rows = features(other_state, other_history, hide=True)
    np.testing.assert_array_equal(hidden_current, other_current)
    np.testing.assert_array_equal(hidden_rows, other_rows)
    current, rows = features(state, history, hide=False)
    gripper_dim = _joint_config.EXPERT_UMI_PROPRIO_GRIPPER_DIM
    np.testing.assert_array_equal(np.asarray(hidden_current)[..., :gripper_dim], 0.0)
    np.testing.assert_array_equal(np.asarray(hidden_rows)[..., -gripper_dim:], 0.0)
    np.testing.assert_array_equal(np.asarray(hidden_current)[..., gripper_dim:], np.asarray(current)[..., gripper_dim:])
    np.testing.assert_array_equal(np.asarray(hidden_rows)[..., :-gripper_dim], np.asarray(rows)[..., :-gripper_dim])


def test_unflattening_the_umi_features_rejects_a_vector_of_another_width():
    two_lag_width = _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM + 2 * _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM
    features = np.zeros((2, two_lag_width), dtype=np.float32)

    _umi_layout((0.1, 0.2)).unflatten(features)
    with pytest.raises(ValueError, match="for 3 lags must end in"):
        _umi_layout((0.1, 0.2, 0.3)).unflatten(features)


def test_a_chronological_layout_puts_the_oldest_row_first_and_the_current_step_last():
    rng = np.random.default_rng(5)
    num_lags = 3
    state = _random_unified_states(rng, (2,))
    history_by_lag = _random_unified_states(rng, (2, num_lags))
    legacy_current, legacy_rows = _umi_proprio.expert_umi_proprio_features(state, history_by_lag)
    chronological_current, chronological_rows = _umi_proprio.expert_umi_proprio_features(state, history_by_lag[:, ::-1])

    chronological_layout = _umi_layout((0.1, 0.2, 0.3), "chronological")
    chronological = chronological_layout.flatten(chronological_current, chronological_rows)

    assert chronological_layout.row_lags == (0.3, 0.2, 0.1)
    np.testing.assert_array_equal(chronological_current, legacy_current)
    np.testing.assert_array_equal(chronological_rows, np.asarray(legacy_rows)[:, ::-1])
    oldest_first_rows = np.reshape(np.asarray(legacy_rows)[:, ::-1], (2, num_lags * 38))
    np.testing.assert_array_equal(chronological, np.concatenate([oldest_first_rows, legacy_current], axis=-1))


@pytest.mark.parametrize("variant", ["legacy_by_lag", "chronological"])
def test_the_variants_before_own_motion_keep_their_38_wide_rows_and_their_flat_column_order(variant):
    rng = np.random.default_rng(8)
    num_lags = 4
    batch_size = 3
    layout = _umi_layout(tuple(0.1 * (rank + 1) for rank in range(num_lags)), variant)
    state = _random_unified_states(rng, (batch_size,))
    history = _random_unified_states(rng, (batch_size, num_lags))
    current, rows = _umi_proprio.expert_umi_proprio_features(state, history)
    flat_rows = np.reshape(np.asarray(rows), (batch_size, num_lags * 38))
    legacy = variant == "legacy_by_lag"
    expected = np.concatenate([np.asarray(current), flat_rows] if legacy else [flat_rows, np.asarray(current)], axis=-1)

    features = np.asarray(_umi_proprio.flat_expert_umi_proprio_features(state, history, layout))

    assert layout.row_features(rows) is rows
    assert (layout.lag_dim, layout.feature_dim) == (38, 20 + 38 * num_lags)
    np.testing.assert_array_equal(features, expected)
    assert layout.current_start == (0 if legacy else 38 * num_lags)
    assert [layout.row_start(index) for index in range(num_lags)] == [
        (20 if legacy else 0) + 38 * index for index in range(num_lags)
    ]
    groups = dict(layout.feature_groups())
    assert len(groups) == 3 + 5 * num_lags
    assert groups["lag1_gripper"].stop - groups["lag1_gripper"].start == 2
    assert groups["lag1_left_in_right"].stop - groups["lag1_left_in_right"].start == 9


@pytest.mark.parametrize("num_lags", [1, 3, 15])
def test_the_own_motion_features_are_the_chronological_columns_without_the_past_inter_gripper_poses(num_lags):
    rng = np.random.default_rng(6)
    state = _random_unified_states(rng, (3,))
    history = _random_unified_states(rng, (3, num_lags))
    row_width = _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM
    pose = _joint_config.EXPERT_RELATIVE_POSE_DIM
    own_motion_columns = [
        np.concatenate([row * row_width + np.arange(2 * pose), row * row_width + np.arange(4 * pose, row_width)])
        for row in range(num_lags)
    ]
    chronological_current_start = num_lags * row_width
    kept_columns = np.concatenate(
        [*own_motion_columns, chronological_current_start + np.arange(_joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM)]
    )

    chronological = np.asarray(_flat_umi_features(state, history, "chronological"))
    own_motion = np.asarray(_flat_umi_features(state, history, "chronological_own_motion"))

    assert chronological.shape == (3, 20 + 38 * num_lags)
    assert own_motion.shape == (3, 20 + 20 * num_lags)
    np.testing.assert_array_equal(own_motion, chronological[:, kept_columns])
    np.testing.assert_array_equal(own_motion[:, -20:], chronological[:, -20:])


def test_an_own_motion_row_holds_each_arms_past_pose_in_its_current_frame_and_the_past_grippers():
    rng = np.random.default_rng(7)
    state = _random_unified_states(rng, (2,))
    history = _random_unified_states(rng, (2, 2))
    features = np.asarray(_flat_umi_features(state, history, "chronological_own_motion"))
    columns = dict(_umi_layout((0.1, 0.2), "chronological_own_motion").feature_groups())
    left, right = _arm_poses(state)

    # Rows run oldest first: row 0 is the lag of 0.2 s and row 1 the lag of 0.1 s.
    for lag_rank, history_row in ((2, 0), (1, 1)):
        past_left, past_right = _arm_poses(history[:, history_row])
        np.testing.assert_allclose(
            features[:, columns[f"lag{lag_rank}_left_in_current_left"]],
            _relative_pose_reference(*left, *past_left),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            features[:, columns[f"lag{lag_rank}_right_in_current_right"]],
            _relative_pose_reference(*right, *past_right),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            features[:, columns[f"lag{lag_rank}_gripper"]], history[:, history_row, 14:16], atol=1e-6
        )
    np.testing.assert_allclose(features[:, columns["gripper"]], state[:, 14:16], atol=1e-6)
    np.testing.assert_allclose(
        features[:, columns["right_in_left"]], _relative_pose_reference(*left, *right), atol=1e-5
    )
    np.testing.assert_allclose(
        features[:, columns["left_in_right"]], _relative_pose_reference(*right, *left), atol=1e-5
    )


@pytest.mark.parametrize("num_lags", [1, 15])
def test_the_own_motion_feature_groups_tile_the_layout_oldest_lag_first_and_the_current_step_last(num_lags):
    layout = _umi_layout(tuple(0.1 * (rank + 1) for rank in range(num_lags)), "chronological_own_motion")

    groups = layout.feature_groups()

    assert groups[0][1].start == 0
    for (_, earlier), (_, later) in itertools.pairwise(groups):
        assert earlier.stop == later.start
    assert groups[-1][1].stop == layout.feature_dim == 20 + 20 * num_lags
    names = [name for name, _ in groups]
    assert len(set(names)) == len(names)
    assert names[:3] == [
        f"lag{num_lags}_left_in_current_left",
        f"lag{num_lags}_right_in_current_right",
        f"lag{num_lags}_gripper",
    ]
    assert names[-3:] == ["gripper", "right_in_left", "left_in_right"]
    assert [group.stop - group.start for _, group in groups[:3]] == [9, 9, 2]
    assert not [
        name for name in names if name.startswith("lag") and name.endswith(("_right_in_left", "_left_in_right"))
    ]


def test_only_the_own_motion_variant_selects_columns_of_the_history_rows():
    rows = np.arange(2 * 3 * 38, dtype=np.float32).reshape(2, 3, 38)
    layout = _umi_layout((0.1, 0.2, 0.3), "chronological_own_motion")

    selected = np.asarray(layout.row_features(rows))

    assert layout.lag_dim == 20
    assert selected.shape == (2, 3, 20)
    np.testing.assert_array_equal(selected[..., :18], rows[..., :18])
    np.testing.assert_array_equal(selected[..., 18:], rows[..., 36:])
    with pytest.raises(ValueError, match="end in 38 columns"):
        layout.row_features(rows[..., :20])
    current = np.zeros((2, 20), dtype=np.float32)
    with pytest.raises(ValueError, match="rows ending in"):
        layout.flatten(current, rows)
    with pytest.raises(ValueError, match="rows ending in"):
        _umi_layout((0.1, 0.2, 0.3), "chronological").flatten(current, selected)


def test_both_chronological_variants_state_one_data_contract_and_the_by_lag_variant_its_own():
    lag_seconds = (0.1, 0.2)
    chronological = _umi_layout(lag_seconds, "chronological").data_contract()
    by_lag = _umi_layout(lag_seconds).data_contract()

    assert _umi_layout(lag_seconds, "chronological_own_motion").data_contract() == chronological
    assert (chronological["version"], chronological["row_order"]) == (3, "oldest_first")
    assert (by_lag["version"], by_lag["row_order"]) == (2, "most_recent_first")
    assert {key: value for key, value in by_lag.items() if key not in ("version", "row_order")} == {
        key: value for key, value in chronological.items() if key not in ("version", "row_order")
    }


def test_a_static_history_reads_as_no_own_motion_after_the_loaders_normalize_and_clip():
    """Unit quaternions that went through the skip-all `Normalize` are scaled by 1 / (1 + 1e-6), which makes
    R^T R deviate from the identity by O(1e-6); the own-history blocks must still read as "no motion"."""
    rng = np.random.default_rng(3)
    num_lags = 3
    state = _random_unified_states(rng, (4,))
    history = np.repeat(state[:, None, :], num_lags, axis=1)
    norm_stats = {"state": _normalize.NormStats(mean=rng.normal(size=16), std=rng.uniform(0.5, 2.0, size=16))}
    normalize = _transforms.Normalize(norm_stats, skip_dims={"state": tuple(range(16))})
    clip = _transforms.Clip({"state": (-5.0, 5.0)})

    data = clip(normalize({"state": state, "state_history": history}))
    features = np.asarray(_flat_umi_features(data["state"], data["state_history"]))

    assert not np.allclose(data["state"][:, 6:10], state[:, 6:10], rtol=0.0, atol=1e-8)
    for lag_index in range(num_lags):
        start = 20 + 38 * lag_index
        for block_start in (start, start + 9):
            np.testing.assert_allclose(
                features[:, block_start : block_start + 9], np.broadcast_to(UMI_IDENTITY_POSE, (4, 9)), atol=1e-5
            )
        np.testing.assert_allclose(features[:, start + 18 : start + 27], features[:, 2:11], atol=1e-5)
        np.testing.assert_allclose(features[:, start + 27 : start + 36], features[:, 11:20], atol=1e-5)
        np.testing.assert_allclose(features[:, start + 36 : start + 38], features[:, 0:2], atol=1e-5)


@pytest.mark.parametrize(
    ("variant", "scaled_identity"),
    [
        ("legacy_by_lag", np.zeros(9)),
        ("chronological", UMI_IDENTITY_POSE / 2),
        ("chronological_own_motion", UMI_IDENTITY_POSE / 2),
    ],
)
def test_only_the_by_lag_variant_centers_a_static_history_on_no_motion(variant, scaled_identity):
    rng = np.random.default_rng(3)
    state = _random_unified_states(rng, (4,))
    history = np.repeat(state[:, None, :], 2, axis=1)
    layout = _umi_layout((0.1, 0.2), variant)
    quantile = np.full(layout.feature_dim, 2.0)

    center, scale = _umi_proprio.expert_umi_proprio_scaling(-quantile, quantile, layout)
    scaled = np.asarray(
        _umi_proprio.scale_expert_umi_proprio_features(_flat_umi_features(state, history, variant), center, scale)
    )

    for own_motion_columns in layout.own_motion_slices():
        np.testing.assert_allclose(
            scaled[:, own_motion_columns], np.broadcast_to(scaled_identity, (4, 9)), atol=1e-5, err_msg=str(variant)
        )


def test_expert_umi_proprio_scaling_floors_the_scale_and_centers_own_history_on_no_motion():
    lag_seconds = (0.1, 0.2)
    feature_dim = 20 + 38 * len(lag_seconds)
    q01 = np.full(feature_dim, -1.0)
    q99 = np.full(feature_dim, 3.0)
    q99[5] = q01[5]

    center, scale = _umi_proprio.expert_umi_proprio_scaling(q01, q99, _umi_layout(lag_seconds))

    assert center.dtype == np.float32
    assert scale.dtype == np.float32
    assert scale[5] == np.float32(1e-3)
    np.testing.assert_array_equal(np.delete(scale, 5), 2.0)
    np.testing.assert_array_equal(center[:20], np.where(np.arange(20) == 5, -1.0, 1.0))
    for lag_index in range(len(lag_seconds)):
        start = 20 + 38 * lag_index
        np.testing.assert_array_equal(center[start : start + 9], UMI_IDENTITY_POSE)
        np.testing.assert_array_equal(center[start + 9 : start + 18], UMI_IDENTITY_POSE)
        np.testing.assert_array_equal(center[start + 18 : start + 38], 1.0)
    with pytest.raises(ValueError, match="shape"):
        _umi_proprio.expert_umi_proprio_scaling(q01[:-1], q99[:-1], _umi_layout(lag_seconds))


@pytest.mark.parametrize("variant", ["chronological", "chronological_own_motion"])
def test_the_chronological_scaling_centers_every_column_on_its_midpoint_and_floors_the_scale(variant):
    lag_seconds = (0.1, 0.2)
    layout = _umi_layout(lag_seconds, variant)
    feature_dim = layout.feature_dim
    assert feature_dim == (96 if variant == "chronological" else 60)
    q01 = np.full(feature_dim, -1.0)
    q99 = np.full(feature_dim, 3.0)
    q99[5] = q01[5]
    q01[2], q99[2] = 0.0, 0.5

    center, scale = _umi_proprio.expert_umi_proprio_scaling(q01, q99, layout)

    assert center.dtype == np.float32
    assert scale.dtype == np.float32
    np.testing.assert_array_equal(np.delete(center, [2, 5]), 1.0)
    assert center[2] == np.float32(0.25)
    assert center[5] == np.float32(-1.0)
    assert scale[5] == np.float32(1e-3)
    assert scale[2] == np.float32(0.25)
    np.testing.assert_array_equal(np.delete(scale, [2, 5]), 2.0)
    with pytest.raises(ValueError, match="shape"):
        _umi_proprio.expert_umi_proprio_scaling(q01[:-1], q99[:-1], layout)


def test_scaling_maps_the_center_to_zero_and_clips_at_three_scales():
    feature_dim = 20 + 38
    center, scale = _umi_proprio.expert_umi_proprio_scaling(
        np.full(feature_dim, -2.0), np.full(feature_dim, 2.0), _umi_layout((0.1,))
    )

    def scaled(features):
        return np.asarray(_umi_proprio.scale_expert_umi_proprio_features(features, center, scale))

    np.testing.assert_allclose(scaled(center), 0.0, atol=1e-7)
    np.testing.assert_allclose(scaled(center + 0.5 * scale), 0.5, atol=1e-6)
    np.testing.assert_array_equal(scaled(center + 10.0 * scale), 3.0)
    np.testing.assert_array_equal(scaled(center - 10.0 * scale), -3.0)
    assert scaled(np.stack([center, center])).shape == (2, feature_dim)
    with pytest.raises(ValueError, match="do not match"):
        _umi_proprio.scale_expert_umi_proprio_features(center[:-1], center, scale)


def _dot_general_precisions(jaxpr) -> list[Any]:
    """The `precision` of every `dot_general` in a jaxpr, descending into nested jaxprs (pjit, custom_jvp, ...)."""

    def nested(value):
        if hasattr(value, "eqns"):
            yield value
        elif hasattr(getattr(value, "jaxpr", None), "eqns"):
            yield value.jaxpr
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from nested(item)

    precisions = []
    for equation in jaxpr.eqns:
        if equation.primitive.name == "dot_general":
            precisions.append(equation.params["precision"])
        for parameter in equation.params.values():
            for inner in nested(parameter):
                precisions.extend(_dot_general_precisions(inner))
    return precisions


def _is_highest_precision(precision) -> bool:
    highest = jax.lax.Precision.HIGHEST
    return precision in (highest, (highest, highest))


def test_expert_umi_proprio_features_contract_at_the_highest_precision():
    closed_jaxpr = jax.make_jaxpr(_umi_proprio.expert_umi_proprio_features)(
        np.zeros((2, 16), dtype=np.float32), np.zeros((2, 3, 16), dtype=np.float32)
    )
    precisions = _dot_general_precisions(closed_jaxpr.jaxpr)

    assert precisions
    assert all(_is_highest_precision(precision) for precision in precisions), precisions


def test_the_precision_check_flags_a_default_precision_contraction():
    """Control for the test above: the same walk must see a contraction that was not asked for HIGHEST."""
    closed_jaxpr = jax.make_jaxpr(lambda left, right: jnp.einsum("ij,jk->ik", left, right))(
        np.zeros((2, 3), dtype=np.float32), np.zeros((3, 2), dtype=np.float32)
    )
    precisions = _dot_general_precisions(closed_jaxpr.jaxpr)

    assert precisions
    assert not any(_is_highest_precision(precision) for precision in precisions)


def test_umi_statistics_round_trip_through_json_and_the_load_cache(tmp_path):
    path = _write_umi_statistics(tmp_path / "stats.json")

    payload = json.loads((tmp_path / "stats.json").read_text())
    assert set(payload) == {
        "version",
        "layout",
        "state_dim",
        "lag_seconds",
        "feature_dim",
        "q01",
        "q99",
        "mean",
        "std",
        "samples_per_source",
        "catalog_id",
        "norm_stats_path",
    }
    assert payload["version"] == 1
    assert payload["layout"] == "umi_option_a_v1"
    assert payload["state_dim"] == 16
    assert payload["feature_dim"] == 96
    assert payload["samples_per_source"] == [
        {"source_id": [0], "num_samples": 7},
        {"source_id": [1, 0], "num_samples": 5},
    ]
    loaded = _umi_proprio.load_expert_umi_proprio_statistics(path, layout=_umi_layout((0.1, 0.2)))
    source = _umi_norm_stats(2)
    for name in ("q01", "q99", "mean", "std"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(source, name))
        assert getattr(loaded, name).dtype == np.float32
    assert loaded.layout == _umi_layout((0.1, 0.2))
    assert loaded.valid_counts is None
    assert loaded.catalog_id == "catalog"
    assert loaded.norm_stats_path == "assets/joint/norm_stats.json"
    assert _umi_proprio.load_expert_umi_proprio_statistics(path, layout=_umi_layout([0.1, 0.2])) is loaded
    with pytest.raises(ValueError, match="lag_seconds"):
        _umi_proprio.load_expert_umi_proprio_statistics(path, layout=_umi_layout((0.1,)))


@pytest.mark.parametrize("variant", ["legacy_by_lag", "chronological"])
def test_cached_umi_statistics_are_read_only_and_revalidated_on_every_load(tmp_path, monkeypatch, variant):
    path = (
        _write_umi_statistics(tmp_path / "stats.json")
        if variant == "legacy_by_lag"
        else _write_chronological_umi_statistics(tmp_path / "stats.json")
    )
    layout = _umi_layout((0.1, 0.2), variant)
    cache_key = (path, layout.variant, layout.row_lags)
    loaded = _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout)
    columns = ("q01", "q99", "mean", "std") + (() if variant == "legacy_by_lag" else ("valid_counts",))

    for name in columns:
        assert not getattr(loaded, name).flags.writeable, name
        with pytest.raises(ValueError, match="read-only"):
            getattr(loaded, name)[0] = 0
    assert _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout) is loaded

    monkeypatch.setitem(
        _umi_proprio._EXPERT_UMI_PROPRIO_STATISTICS_CACHE, cache_key, dataclasses.replace(loaded, q01=loaded.q99 + 1.0)
    )
    with pytest.raises(ValueError, match="q99 below q01"):
        _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout)
    monkeypatch.setitem(
        _umi_proprio._EXPERT_UMI_PROPRIO_STATISTICS_CACHE,
        cache_key,
        dataclasses.replace(loaded, layout=_umi_layout((0.1, 0.3), variant)),
    )
    with pytest.raises(ValueError, match="asked for under"):
        _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout)
    monkeypatch.setitem(
        _umi_proprio._EXPERT_UMI_PROPRIO_STATISTICS_CACHE,
        cache_key,
        dataclasses.replace(loaded, q99=np.full_like(loaded.q99, np.nan)),
    )
    with pytest.raises(ValueError, match="finite values"):
        _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout)


def test_cached_chronological_statistics_keep_their_valid_counts_valid(tmp_path, monkeypatch):
    path = _write_chronological_umi_statistics(tmp_path / "stats.json")
    layout = _umi_layout((0.1, 0.2), "chronological")
    loaded = _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout)

    monkeypatch.setitem(
        _umi_proprio._EXPERT_UMI_PROPRIO_STATISTICS_CACHE,
        (path, layout.variant, layout.row_lags),
        dataclasses.replace(loaded, valid_counts=np.ones_like(loaded.valid_counts)),
    )

    with pytest.raises(ValueError, match="at least 2"):
        _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout)


def _write_chronological_umi_statistics(path, lag_seconds=(0.1, 0.2), variant="chronological", **overrides) -> str:
    layout = _umi_layout(lag_seconds, variant)
    arguments = {
        "norm_stats": _umi_norm_stats(len(lag_seconds), lag_dim=layout.lag_dim),
        "layout": layout,
        "samples_per_source": {(0,): 7},
        "catalog_id": "catalog",
        "norm_stats_path": "assets/joint/norm_stats.json",
        "valid_counts": np.full(layout.feature_dim, 7, dtype=np.int64),
        **overrides,
    }
    _umi_proprio.write_expert_umi_proprio_statistics(str(path), **arguments)
    return str(path)


def test_chronological_umi_statistics_round_trip_with_their_valid_counts(tmp_path):
    path = _write_chronological_umi_statistics(tmp_path / "stats.json")

    payload = json.loads((tmp_path / "stats.json").read_text())
    loaded = _umi_proprio.load_expert_umi_proprio_statistics(path, layout=_umi_layout((0.1, 0.2), "chronological"))

    assert payload["version"] == 2
    assert payload["layout"] == "umi_option_a_chronological_v1"
    assert payload["row_order"] == "oldest_first"
    assert payload["padded_lags"] == "excluded"
    assert payload["lag_seconds"] == [0.1, 0.2]
    assert payload["valid_counts"] == [7] * 96
    np.testing.assert_array_equal(loaded.valid_counts, np.full(96, 7))
    assert loaded.layout == _umi_layout((0.1, 0.2), "chronological")


def test_each_variant_reads_only_its_own_statistics_version_even_from_one_path(tmp_path):
    by_lag = _umi_layout((0.1, 0.2))
    chronological = _umi_layout((0.1, 0.2), "chronological")
    by_lag_path = _write_umi_statistics(tmp_path / "by_lag.json")
    chronological_path = _write_chronological_umi_statistics(tmp_path / "chronological.json")

    loaded_by_lag = _umi_proprio.load_expert_umi_proprio_statistics(by_lag_path, layout=by_lag)
    loaded_chronological = _umi_proprio.load_expert_umi_proprio_statistics(chronological_path, layout=chronological)
    assert loaded_by_lag.layout == by_lag
    assert loaded_chronological.layout == chronological
    for path, layout in ((by_lag_path, chronological), (chronological_path, by_lag)):
        for _ in range(2):
            with pytest.raises(ValueError, match="version"):
                _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout)


_STATE_HISTORY_VARIANTS = ("legacy_by_lag", "chronological", "chronological_own_motion")


def _write_statistics_of(variant: str, path, **overrides) -> str:
    """Statistics of two lags in the file version of `variant`."""
    if variant == "legacy_by_lag":
        return _write_umi_statistics(path, **overrides)
    return _write_chronological_umi_statistics(path, variant=variant, **overrides)


@pytest.mark.parametrize(
    ("written", "read"),
    [(written, read) for written in _STATE_HISTORY_VARIANTS for read in _STATE_HISTORY_VARIANTS if written != read],
)
def test_no_variant_reads_the_statistics_file_of_another_one(tmp_path, written, read):
    path = _write_statistics_of(written, tmp_path / "stats.json")

    _umi_proprio.load_expert_umi_proprio_statistics(path, layout=_umi_layout((0.1, 0.2), written))
    for _ in range(2):
        with pytest.raises(ValueError, match="version"):
            _umi_proprio.load_expert_umi_proprio_statistics(path, layout=_umi_layout((0.1, 0.2), read))


def test_the_statistics_files_before_own_motion_keep_their_fields_and_their_order(tmp_path):
    _write_statistics_of("legacy_by_lag", tmp_path / "by_lag.json")
    _write_statistics_of("chronological", tmp_path / "chronological.json")
    by_lag = json.loads((tmp_path / "by_lag.json").read_text())
    chronological = json.loads((tmp_path / "chronological.json").read_text())
    tail = ["q01", "q99", "mean", "std", "samples_per_source", "catalog_id", "norm_stats_path"]

    assert list(by_lag) == ["version", "layout", "state_dim", "lag_seconds", "feature_dim", *tail]
    assert list(chronological) == [
        "version",
        "layout",
        "state_dim",
        "lag_seconds",
        "feature_dim",
        "row_order",
        "padded_lags",
        "valid_counts",
        *tail,
    ]
    assert (by_lag["version"], by_lag["layout"]) == (1, "umi_option_a_v1")
    assert (chronological["version"], chronological["layout"]) == (2, "umi_option_a_chronological_v1")


def test_own_motion_umi_statistics_round_trip_with_their_token_widths_and_valid_counts(tmp_path):
    layout = _umi_layout((0.1, 0.2), "chronological_own_motion")
    path = _write_chronological_umi_statistics(tmp_path / "stats.json", variant="chronological_own_motion")

    payload = json.loads((tmp_path / "stats.json").read_text())
    loaded = _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout)

    assert set(payload) == {
        "version",
        "layout",
        "state_dim",
        "lag_seconds",
        "feature_dim",
        "current_dim",
        "lag_dim",
        "row_order",
        "padded_lags",
        "valid_counts",
        "q01",
        "q99",
        "mean",
        "std",
        "samples_per_source",
        "catalog_id",
        "norm_stats_path",
    }
    assert payload["version"] == 3
    assert payload["layout"] == "umi_own_motion_chronological_v1"
    assert (payload["current_dim"], payload["lag_dim"], payload["feature_dim"]) == (20, 20, 60)
    assert payload["row_order"] == "oldest_first"
    assert payload["padded_lags"] == "excluded"
    assert payload["lag_seconds"] == [0.1, 0.2]
    assert payload["valid_counts"] == [7] * 60
    source = _umi_norm_stats(2, lag_dim=20)
    for name in ("q01", "q99", "mean", "std"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(source, name))
        assert getattr(loaded, name).dtype == np.float32
    np.testing.assert_array_equal(loaded.valid_counts, np.full(60, 7))
    assert loaded.layout == layout
    assert not loaded.valid_counts.flags.writeable


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda payload: payload.update(version=2), "version"),
        (lambda payload: payload.update(layout="umi_option_a_chronological_v1"), "layout"),
        (lambda payload: payload.update(state_dim=14), "state_dim"),
        (lambda payload: payload.update(lag_seconds=[0.1, 0.3]), "lag_seconds"),
        (lambda payload: payload.update(feature_dim=96), "feature_dim"),
        (lambda payload: payload.update(current_dim=11), "current_dim"),
        (lambda payload: payload.update(lag_dim=38), "lag_dim"),
        (lambda payload: payload.update(row_order="most_recent_first"), "row_order"),
        (lambda payload: payload.update(padded_lags="included"), "padded_lags"),
        (lambda payload: payload.update(valid_counts=payload["valid_counts"][:-1]), "60 integers"),
        (lambda payload: payload.update(valid_counts=[1] * 60), "at least 2"),
        (lambda payload: payload.pop("lag_dim"), "keys"),
        (lambda payload: payload.pop("valid_counts"), "keys"),
        (lambda payload: payload.update(unexpected=1), "keys"),
    ],
)
def test_own_motion_statistics_loading_rejects_every_inconsistency(tmp_path, edit, match):
    _write_chronological_umi_statistics(tmp_path / "source.json", variant="chronological_own_motion")
    payload = json.loads((tmp_path / "source.json").read_text())
    edit(payload)
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=match):
        _umi_proprio.load_expert_umi_proprio_statistics(
            str(edited), layout=_umi_layout((0.1, 0.2), "chronological_own_motion")
        )


_RECORDED_PROVENANCE = _umi_proprio.ExpertUmiProprioProvenance("c" * 64, "gs://bucket/norm_stats/joint/norm_stats.json")


@pytest.mark.parametrize("variant", _STATE_HISTORY_VARIANTS)
def test_statistics_load_under_the_provenance_they_record(tmp_path, variant):
    path = _write_statistics_of(variant, tmp_path / "stats.json", **_RECORDED_PROVENANCE._asdict())
    layout = _umi_layout((0.1, 0.2), variant)

    loaded = _umi_proprio.load_expert_umi_proprio_statistics(
        path, layout=layout, expected_provenance=_RECORDED_PROVENANCE
    )

    assert (loaded.catalog_id, loaded.norm_stats_path) == _RECORDED_PROVENANCE
    assert _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout) is loaded


@pytest.mark.parametrize("variant", _STATE_HISTORY_VARIANTS)
@pytest.mark.parametrize(
    ("expected", "match"),
    [
        (_RECORDED_PROVENANCE._replace(catalog_id="d" * 64), "catalog_id="),
        (_RECORDED_PROVENANCE._replace(norm_stats_path="gs://bucket/other/joint/norm_stats.json"), "norm_stats_path="),
    ],
    ids=["another_catalog", "another_normalization_statistics"],
)
def test_statistics_are_refused_under_a_provenance_they_do_not_record_whether_read_or_cached(
    tmp_path, variant, expected, match
):
    path = _write_statistics_of(variant, tmp_path / "stats.json", **_RECORDED_PROVENANCE._asdict())
    layout = _umi_layout((0.1, 0.2), variant)

    for _ in range(2):
        with pytest.raises(ValueError, match=match):
            _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout, expected_provenance=expected)
    assert _umi_proprio.load_expert_umi_proprio_statistics(path, layout=layout).catalog_id == "c" * 64


def test_an_own_motion_statistics_file_takes_statistics_and_valid_counts_of_its_own_width(tmp_path):
    with pytest.raises(ValueError, match=r"shape \(60,\)"):
        _write_chronological_umi_statistics(
            tmp_path / "stats.json", variant="chronological_own_motion", norm_stats=_umi_norm_stats(2)
        )
    with pytest.raises(ValueError, match="60 integers"):
        _write_chronological_umi_statistics(
            tmp_path / "stats.json", variant="chronological_own_motion", valid_counts=np.full(96, 7, dtype=np.int64)
        )

    assert not (tmp_path / "stats.json").exists()


@pytest.mark.parametrize(
    ("valid_counts", "match"),
    [
        (np.full(96, 1, dtype=np.int64), "at least 2"),
        (np.full(95, 7, dtype=np.int64), "96 integers"),
        (np.full(96, 7.0), "96 integers"),
        (None, "valid_counts"),
    ],
)
def test_a_chronological_statistics_file_needs_a_valid_count_of_two_or_more_per_column(tmp_path, valid_counts, match):
    with pytest.raises(ValueError, match=match):
        _write_chronological_umi_statistics(tmp_path / "stats.json", valid_counts=valid_counts)

    assert not (tmp_path / "stats.json").exists()


def test_a_by_lag_statistics_file_takes_no_valid_counts(tmp_path):
    with pytest.raises(ValueError, match="records no valid_counts"):
        _write_umi_statistics(tmp_path / "stats.json", valid_counts=np.full(96, 7, dtype=np.int64))


def test_umi_statistics_record_sources_without_selected_samples(tmp_path):
    _write_umi_statistics(tmp_path / "stats.json", samples_per_source={(1, 0): 5, (0,): 0, (0, 1): 3})

    payload = json.loads((tmp_path / "stats.json").read_text())

    assert payload["samples_per_source"] == [
        {"source_id": [0], "num_samples": 0},
        {"source_id": [0, 1], "num_samples": 3},
        {"source_id": [1, 0], "num_samples": 5},
    ]


def test_umi_statistics_are_written_once(tmp_path):
    path = _write_umi_statistics(tmp_path / "stats.json")
    before = (tmp_path / "stats.json").read_text()

    with pytest.raises(FileExistsError, match="new path"):
        _write_umi_statistics(path, norm_stats=_umi_norm_stats(2, q01=-3.0, q99=3.0))

    assert (tmp_path / "stats.json").read_text() == before


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"norm_stats": _normalize.NormStats(mean=np.zeros(5), std=np.ones(5), q01=np.zeros(5), q99=np.ones(5))},
            "shape",
        ),
        ({"norm_stats": _normalize.NormStats(mean=np.zeros(96), std=np.ones(96))}, "quantiles"),
        (
            {
                "norm_stats": _normalize.NormStats(
                    mean=np.full(96, np.nan), std=np.ones(96), q01=np.zeros(96), q99=np.ones(96)
                )
            },
            "non-finite",
        ),
        ({"catalog_id": ""}, "non-empty"),
        ({"norm_stats_path": ""}, "non-empty"),
        ({"samples_per_source": {}}, "samples_per_source"),
        ({"samples_per_source": {(0,): -1}}, "samples_per_source"),
    ],
)
def test_umi_statistics_refuse_to_write_inconsistent_inputs(tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        _write_umi_statistics(tmp_path / "stats.json", **overrides)

    assert not (tmp_path / "stats.json").exists()


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda payload: payload.update(version=2), "version"),
        (lambda payload: payload.update(layout="another_layout"), "layout"),
        (lambda payload: payload.update(state_dim=14), "state_dim"),
        (lambda payload: payload.update(lag_seconds=[0.1, 0.3]), "lag_seconds"),
        (lambda payload: payload.update(feature_dim=95), "feature_dim"),
        (lambda payload: payload.update(q01=payload["q01"][:-1]), "q01"),
        (lambda payload: payload.update(q99=payload["q99"] + [0.0]), "q99"),
        (lambda payload: payload.update(std=[float("inf"), *payload["std"][1:]]), "std"),
        (lambda payload: payload.update(mean=[float("nan"), *payload["mean"][1:]]), "mean"),
        (lambda payload: payload.update(q99=[-10.0, *payload["q99"][1:]]), "q99 below q01"),
        (lambda payload: payload.pop("catalog_id"), "keys"),
        (lambda payload: payload.update(unexpected=1), "keys"),
    ],
)
def test_umi_statistics_loading_rejects_every_inconsistency(tmp_path, edit, match):
    _write_umi_statistics(tmp_path / "source.json")
    payload = json.loads((tmp_path / "source.json").read_text())
    edit(payload)
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=match):
        _umi_proprio.load_expert_umi_proprio_statistics(str(edited), layout=_umi_layout((0.1, 0.2)))


# -----------------------------------------------------------------------------
# UMI proprio features and their scaling against an independent numpy reference
# -----------------------------------------------------------------------------


def _umi_scaling_alternatives(
    features: np.ndarray, q01: np.ndarray, q99: np.ndarray, num_lags: int
) -> dict[str, np.ndarray]:
    """The same scaling with another order or precision, which `assert_scaled_within_one_ulp` must tell apart from
    `umi_scaled_reference` on a fixture built to expose it (see the tests that use each)."""
    center64, scale64 = umi_scaling_float64(q01, q99, num_lags)
    center32, scale32 = center64.astype(np.float32), scale64.astype(np.float32)
    features32 = np.asarray(features, dtype=np.float32)
    bound = np.float32(3.0)
    q01_32, q99_32 = np.asarray(q01, dtype=np.float32), np.asarray(q99, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        statistics_center = (q01_32 + q99_32) / np.float32(2.0)
        statistics_scale = np.maximum((q99_32 - q01_32) / np.float32(2.0), np.float32(1e-3))
        for lag in range(num_lags):
            start = 20 + 38 * lag
            statistics_center[start : start + 9] = UMI_IDENTITY_POSE
            statistics_center[start + 9 : start + 18] = UMI_IDENTITY_POSE
        return {
            "divide before subtracting": np.clip(features32 / scale32 - center32 / scale32, -bound, bound),
            "float64 throughout": np.clip((features32.astype(np.float64) - center64) / scale64, -3.0, 3.0).astype(
                np.float32
            ),
            "statistics in float32": np.clip((features32 - statistics_center) / statistics_scale, -bound, bound),
        }


def test_legacy_umi_features_equal_the_numpy_reference_bit_for_bit_on_exactly_representable_poses():
    rng = np.random.default_rng(10)
    num_rows, num_lags = 6, 3
    state = exact_umi_states(rng, (num_rows,))
    history = exact_umi_states(rng, (num_rows, num_lags))

    features = _flat_umi_features(state, history)
    reference = umi_features_reference(state, history)

    assert features.dtype == jnp.float32
    assert reference.shape == (num_rows, 20 + 38 * num_lags)
    np.testing.assert_array_equal(np.asarray(features), reference.astype(np.float32))
    assert len(np.unique(reference)) > 20
    assert not np.array_equal(reference[:, 20:58], reference[:, 58:96])


def test_legacy_umi_scaling_casts_float64_statistics_once_and_divides_in_float32_within_one_ulp(tmp_path):
    rng = np.random.default_rng(12)
    lag_seconds = (0.1, 0.2)
    num_lags = len(lag_seconds)
    feature_dim = 20 + 38 * num_lags
    q01 = (-rng.uniform(0.5, 3.0, size=feature_dim)).astype(np.float32)
    q99 = rng.uniform(0.5, 3.0, size=feature_dim).astype(np.float32)
    # Column 0's midpoint, 1 + 2^-24, and column 1's, 2^24 + 1, are not float32 numbers; columns 2 to 6 sit around the
    # floor on the half range (well below it, at it, above it, zero, one float32 step below it); column 7's two
    # float32 endpoints sum past the float32 range while their midpoint is finite; columns 20 and 23 are own-history
    # entries, whose center is fixed at no motion.
    q01[0], q99[0] = 1.0, 1.0 + 2.0**-23
    q01[1], q99[1] = 2.0**24, 2.0**24 + 2.0
    q01[2], q99[2] = 0.5, 0.5 + 0.0019
    q01[3], q99[3] = 0.0, np.float32(0.002)
    q01[4], q99[4] = 0.0, np.float32(0.0021)
    q01[5] = q99[5] = 0.25
    q01[6], q99[6] = 0.0, np.nextafter(np.float32(0.002), np.float32(0.0))
    q01[7] = q99[7] = np.float32(3e38)
    q01[20], q99[20] = -3.0, 5.0
    q01[23], q99[23] = 0.2, 0.9
    center_reference, scale_reference = umi_scaling_reference(q01, q99, num_lags)
    assert center_reference[0] == np.float32(1.0)
    assert center_reference[1] == np.float32(2.0**24)
    assert center_reference[7] == np.float32(3e38)
    assert center_reference[20] == 0.0
    assert center_reference[23] == 1.0
    assert scale_reference[1] == 1.0
    assert scale_reference[20] == 4.0
    assert scale_reference[2] == np.float32(1e-3)
    assert scale_reference[4] > np.float32(1e-3)
    assert scale_reference[5] == np.float32(1e-3)
    assert scale_reference[6] == np.float32(1e-3)
    assert scale_reference[7] == np.float32(1e-3)

    features = rng.uniform(-4.0, 4.0, size=(9, feature_dim)).astype(np.float32)
    features[:, 0] = [
        1.0 + step * 2.0**-23 for step in (0.0, 1.0, 2.0, -0.5, 8.0, -(2.0**23), 4.0, -6.0 * 2.0**23, 3.0)
    ]
    features[:, 1] = [2.0**24 + offset for offset in (0.0, 2.0, 4.0, -1.0, 6.0, -(2.0**24), 8.0, -2.0, 10.0)]
    features[:, 7] = np.float32(3e38)
    multiples_of_scale = np.array([0.0, 1.0, -1.0, 2.9999, -2.9999, 3.0, -3.0, 3.0001, -3.0001])
    for column in (2, 3, 4, 5, 6, 20, 23):
        features[:, column] = center_reference[column] + multiples_of_scale * scale_reference[column]
    expected = umi_scaled_reference(features, center_reference, scale_reference)

    statistics_path = write_v1_umi_statistics_json(tmp_path / "statistics.json", lag_seconds, q01, q99)
    layout = _umi_layout(lag_seconds)
    statistics = _umi_proprio.load_expert_umi_proprio_statistics(statistics_path, layout=layout)
    center, scale = _umi_proprio.expert_umi_proprio_scaling(statistics.q01, statistics.q99, layout)
    scaled = _umi_proprio.scale_expert_umi_proprio_features(features, center, scale)

    assert center.dtype == np.float32
    assert scale.dtype == np.float32
    np.testing.assert_array_equal(center, center_reference)
    np.testing.assert_array_equal(scale, scale_reference)
    assert scaled.dtype == jnp.float32
    assert_scaled_within_one_ulp(np.asarray(scaled), expected)
    assert np.any(expected == 3.0)
    assert np.any(expected == -3.0)
    assert np.all(expected[:, 7] == 0.0)
    for alternative in _umi_scaling_alternatives(features, q01, q99, num_lags).values():
        assert alternative.dtype == np.float32
        with pytest.raises(AssertionError):
            np.testing.assert_array_max_ulp(alternative, expected, maxulp=1)


def test_legacy_umi_features_then_scaling_match_the_numpy_pipeline_within_one_ulp(tmp_path):
    rng = np.random.default_rng(11)
    lag_seconds = (0.1, 0.2, 0.3)
    num_rows, num_lags = 8, len(lag_seconds)
    state = exact_umi_states(rng, (num_rows,))
    history = exact_umi_states(rng, (num_rows, num_lags))
    reference_features = umi_features_reference(state, history)
    q01, q99 = legacy_umi_statistics_around(reference_features, rng)
    center_reference, scale_reference = umi_scaling_reference(q01, q99, num_lags)
    expected = umi_scaled_reference(reference_features, center_reference, scale_reference)

    statistics_path = write_v1_umi_statistics_json(tmp_path / "statistics.json", lag_seconds, q01, q99)
    layout = _umi_layout(lag_seconds)
    statistics = _umi_proprio.load_expert_umi_proprio_statistics(statistics_path, layout=layout)
    center, scale = _umi_proprio.expert_umi_proprio_scaling(statistics.q01, statistics.q99, layout)
    scaled = _umi_proprio.scale_expert_umi_proprio_features(_flat_umi_features(state, history), center, scale)

    assert scaled.dtype == jnp.float32
    assert scaled.shape == (num_rows, 20 + 38 * num_lags)
    assert_scaled_within_one_ulp(np.asarray(scaled), expected)
    assert np.any(np.abs(expected) == 3.0)
    assert np.any(np.abs(expected) < 1.0)
    alternatives = _umi_scaling_alternatives(reference_features, q01, q99, num_lags)
    for name in ("divide before subtracting", "float64 throughout"):
        with pytest.raises(AssertionError):
            np.testing.assert_array_max_ulp(alternatives[name], expected, maxulp=1)


def test_predict_video_velocity_rescale_needs_sigma():
    class FakeBackbone:
        def __call__(self, **kwargs):
            del kwargs
            return types.SimpleNamespace(video_velocity=jnp.ones((2, 1, 1, 1, 1), dtype=jnp.float32))

    with pytest.raises(ValueError, match="needs the current sigma"):
        _video_sampling._predict_video_velocity(
            FakeBackbone(),
            xt=jnp.zeros((2, 1, 1, 1, 1), dtype=jnp.float32),
            t=jnp.zeros((2, 1), dtype=jnp.float32),
            obs_latents=jnp.zeros((2, 1, 1, 1, 1), dtype=jnp.float32),
            actions_for_backbone=None,
            text_emb=jnp.zeros((2, 1, 1), dtype=jnp.float32),
            text_mask=jnp.ones((2, 1), dtype=jnp.bool_),
            proprio=None,
            video_action_eligibility_mask=None,
            classifier_free_guidance_scale=3.0,
            classifier_free_guidance_rescale=0.7,
        )


@pytest.mark.parametrize("shift_terminal", [None, 0.1])
def test_flow_euler_sigmas_follow_ltx_dynamic_shift_and_terminal_stretch(shift_terminal):
    num_steps, shift = 30, 2.2
    sigmas = flow_euler_sigmas(num_steps, shift, shift_terminal)

    # diffusers' FlowMatchEulerDiscreteScheduler: exponential time shift with mu = log(shift), then the stretch.
    expected = np.linspace(1.0, 1.0 / num_steps, num_steps)
    expected = np.exp(np.log(shift)) / (np.exp(np.log(shift)) + (1.0 / expected - 1.0))
    if shift_terminal is not None:
        one_minus = 1.0 - expected
        expected = 1.0 - one_minus / (one_minus[-1] / (1.0 - shift_terminal))
    np.testing.assert_allclose(sigmas, np.append(expected, 0.0), rtol=1e-6, atol=1e-7)
    assert sigmas[0] == pytest.approx(1.0)
    if shift_terminal is not None:
        assert sigmas[-2] == pytest.approx(shift_terminal)
    assert np.all(np.diff(sigmas) < 0)


def test_flow_euler_sigmas_take_one_step_straight_to_clean():
    np.testing.assert_array_equal(flow_euler_sigmas(1, 2.2, 0.1), [1.0, 0.0])


@pytest.mark.parametrize(
    ("num_stream_steps", "expected_index", "expected_advances"),
    [(3, [0, 1, 2], [True, True, True]), (2, [0, 0, 1], [False, True, True]), (1, [0, 0, 0], [False, False, True])],
)
def test_spread_schedule_holds_a_shorter_stream_between_its_steps(num_stream_steps, expected_index, expected_advances):
    index, advances = _video_sampling._spread_schedule(num_stream_steps, 3)
    np.testing.assert_array_equal(index, expected_index)
    np.testing.assert_array_equal(advances, expected_advances)


@pytest.mark.parametrize("decode_mode", ["anchor_joint", None])
def test_device_decoder_rejects_unsupported_layout_before_encoding(decode_mode):
    model = types.SimpleNamespace(config=types.SimpleNamespace(video_latent_decode_mode=decode_mode))
    with pytest.raises(ValueError, match="requires video_latent_decode_mode='obs_latents_joint'"):
        _joint_model.JointVideoModel.decode_future_frames_uint8.__wrapped__(model, None, observation_video=object())


def test_predict_video_velocity_combines_text_and_zero_action_guidance():
    """Branches are stacked `[conditional | unconditional | zero-action]` along the batch axis."""
    conditional_velocity, unconditional_velocity, zero_action_velocity = 2.0, 1.0, 0.5
    text_cfg_scale, zero_action_scale = 5.0, 2.0

    class FakeBackbone:
        def __call__(self, **kwargs):
            del kwargs
            return types.SimpleNamespace(
                video_velocity=jnp.asarray(
                    [conditional_velocity, unconditional_velocity, zero_action_velocity], dtype=jnp.float32
                ).reshape(3, 1, 1, 1, 1)
            )

    guided = _video_sampling._predict_video_velocity(
        FakeBackbone(),
        xt=jnp.zeros((3, 1, 1, 1, 1), dtype=jnp.float32),
        t=jnp.zeros((3, 1), dtype=jnp.int32),
        obs_latents=jnp.zeros((3, 1, 1, 1, 1), dtype=jnp.float32),
        actions_for_backbone=jnp.zeros((3, 1, 1, 1), dtype=jnp.float32),
        text_emb=jnp.zeros((3, 1, 1), dtype=jnp.float32),
        text_mask=jnp.ones((3, 1), dtype=jnp.bool_),
        proprio=None,
        video_action_eligibility_mask=jnp.zeros((3, 1), dtype=jnp.float32),
        classifier_free_guidance_scale=text_cfg_scale,
        zero_action_guidance_scale=zero_action_scale,
    )

    expected = (
        unconditional_velocity
        + text_cfg_scale * (conditional_velocity - unconditional_velocity)
        + zero_action_scale * (conditional_velocity - zero_action_velocity)
    )
    np.testing.assert_allclose(np.asarray(guided), np.full((1, 1, 1, 1, 1), expected, dtype=np.float32))


@pytest.mark.parametrize(
    ("vae_activation_dtype", "expected_dtype"),
    [("float32", jnp.float32), ("bfloat16", jnp.bfloat16)],
)
def test_raw_video_input_spec_uses_vae_activation_dtype(vae_activation_dtype, expected_dtype):
    from optimist.value_functions.heads import RegressionHeadConfig
    from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
    from optimist.value_functions.value_function import MCValueFunctionConfig

    config = _joint_config.JointVideoModelConfig(
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=5120, action_horizon=12),
            head_config=RegressionHeadConfig(),
        ),
        backbone=_ltx_backbone.LtxBackboneSpec(vae_activation_dtype=vae_activation_dtype),
    )

    input_spec = config.inputs_spec(batch_size=2)

    assert input_spec["observation_video"].dtype == jnp.dtype(expected_dtype)
    assert input_spec["prediction_video"].dtype == jnp.dtype(expected_dtype)


def test_load_vae_encoder_reads_the_string_keyed_vae_asset(monkeypatch, tmp_path):
    """`load_vae_encoder` maps the asset's string block indices (as Orbax restores them) onto the
    encoder's int indices and drops the decoder half the encode-only VAE lacks."""

    from optimist.training import weight_loaders
    from optimist.value_functions.heads import RegressionHeadConfig
    from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
    from optimist.value_functions.value_function import MCValueFunctionConfig

    class BlockEncoderVae(nnx.Module):
        def __init__(self):
            self.down_blocks = nnx.List([nnx.Linear(2, 2, rngs=nnx.Rngs(index)) for index in range(2)])

    asset = {
        "down_blocks": {
            str(index): {
                "kernel": np.full((2, 2), index + 1.0, dtype=np.float32),
                "bias": np.full((2,), -(index + 1.0), dtype=np.float32),
            }
            for index in range(2)
        },
        "decoder": {"kernel": np.zeros((3, 3), dtype=np.float32)},
    }
    monkeypatch.setattr(_ltx_backbone.LtxBackboneSpec, "build_vae", lambda self, **kwargs: BlockEncoderVae())
    monkeypatch.setattr(weight_loaders._model, "restore_params", lambda *args, **kwargs: asset)
    config = _joint_config.JointVideoModelConfig(
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=64, action_horizon=4),
            head_config=RegressionHeadConfig(),
        ),
        backbone=_ltx_backbone.LtxBackboneSpec(
            backbone_kwargs_path=make_tiny_metadata(tmp_path),
            vae_params_path=str(tmp_path),
        ),
        dtype="float32",
    )

    encoder = _joint_vae.load_vae_encoder(config, None)

    loaded = nnx.state(encoder.vae).to_pure_dict()
    assert set(loaded) == {"down_blocks"}
    assert set(loaded["down_blocks"]) == {0, 1}
    for index in range(2):
        for name in ("kernel", "bias"):
            np.testing.assert_array_equal(loaded["down_blocks"][index][name], asset["down_blocks"][str(index)][name])


class _DecoderVae(nnx.Module):
    """A VAE stand-in with an encoder and a decoder, each a single linear layer."""

    def __init__(self):
        self.encoder = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
        self.decoder = nnx.Linear(2, 2, rngs=nnx.Rngs(1))


def test_the_bfloat16_vae_copy_converts_the_decoder_and_leaves_the_vae_and_encoder_alone():
    vae = _DecoderVae()

    converted = _joint_vae.vae_with_bfloat16_decoder(vae)

    assert converted.decoder.kernel.value.dtype == jnp.bfloat16
    assert converted.decoder.dtype == jnp.bfloat16
    assert converted.encoder.kernel.value.dtype == jnp.float32
    assert vae.decoder.kernel.value.dtype == jnp.float32


def test_the_bfloat16_vae_copy_refuses_a_vae_built_without_its_decoder():
    class _EncoderOnlyVae(nnx.Module):
        def __init__(self):
            self.encoder = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
            self.decoder = None

    with pytest.raises(ValueError, match=r"_EncoderOnlyVae has no decoder.*include_decoder=True"):
        _joint_vae.vae_with_bfloat16_decoder(_EncoderOnlyVae())


# -----------------------------------------------------------------------------
# Schedulers
# -----------------------------------------------------------------------------


def test_flow_match_scheduler_samples_training_timesteps_within_bounds():
    sched = WanContinuousFlowMatchScheduler(shift=5.0, num_train_timesteps=1000)
    ts = np.asarray(sched.sample_training_t(jax.random.key(42), 64))
    # u ∈ [0, 1] and φ(u, shift) ∈ [0, 1] with shift>0, so timestep ∈ [0, num_train_timesteps].
    assert ts.shape == (64,)
    assert np.all(ts >= 0.0)
    assert np.all(ts <= 1000.0 + 1e-6)


class TestPi05ActionFlowTrainingScheduler:
    def test_sample_training_t_matches_pi05(self):
        schedule = Pi05ActionFlowTrainingScheduler(num_train_timesteps=1000)
        rng = jax.random.key(42)

        actual = schedule.sample_training_t(rng, 64)
        expected = (jax.random.beta(rng, 1.5, 1.0, (64,), dtype=jnp.float32) * 0.999 + 0.001) * 1000.0

        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        assert np.all(np.asarray(actual) >= 1.0)
        assert np.all(np.asarray(actual) <= 1000.0)

    def test_noise_target_and_loss_weight_match_pi05(self):
        schedule = Pi05ActionFlowTrainingScheduler(num_train_timesteps=1000)
        clean_actions = jnp.asarray([[[1.0, 3.0]], [[2.0, 4.0]]])
        noise = jnp.asarray([[[5.0, 7.0]], [[6.0, 8.0]]])
        timestep = jnp.asarray([250.0, 750.0])

        noised_actions = schedule.add_noise(clean_actions, noise, timestep)

        np.testing.assert_allclose(
            np.asarray(noised_actions),
            np.asarray([[[2.0, 4.0]], [[5.0, 7.0]]]),
            atol=0.0,
        )
        np.testing.assert_array_equal(
            np.asarray(schedule.training_target(clean_actions, noise, timestep)),
            np.asarray(noise - clean_actions),
        )
        np.testing.assert_array_equal(np.asarray(schedule.training_weight(timestep)), np.ones((2,), dtype=np.float32))


class TestJointVideoModelConfig:
    def _vf(self, feature_dim: int = 5120, action_horizon: int = 12):
        from optimist.value_functions.heads import RegressionHeadConfig
        from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
        from optimist.value_functions.value_function import MCValueFunctionConfig

        return MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=feature_dim, action_horizon=action_horizon),
            head_config=RegressionHeadConfig(),
        )

    def _config_cls(self):
        return _joint_config.JointVideoModelConfig

    def test_token_position_convention_defaults_to_the_current_one(self):
        assert joint_model_config().token_position_convention == _joint_config.TOKEN_POSITION_CONVENTION

    def test_an_unknown_token_position_convention_is_rejected(self):
        with pytest.raises(ValueError, match="token_position_convention must be one of"):
            joint_model_config(token_position_convention="other")

    def test_a_model_with_tokens_outside_the_video_refuses_to_build_under_the_legacy_convention(self):
        cfg = joint_model_config(token_position_convention=_joint_config.LEGACY_TOKEN_POSITION_CONVENTION)

        assert cfg.places_tokens_outside_the_video
        with pytest.raises(ValueError, match="token position convention"):
            cfg.require_current_token_positions()
        with pytest.raises(ValueError, match="token position convention"):
            _joint_model.JointVideoModel(cfg, 0)

    def test_a_video_model_without_such_tokens_is_unaffected_by_the_recorded_convention(self):
        cfg = joint_model_config(
            value_function_config=None,
            value_loss_weight=0.0,
            token_position_convention=_joint_config.LEGACY_TOKEN_POSITION_CONVENTION,
        )

        assert not cfg.places_tokens_outside_the_video
        cfg.require_current_token_positions()

    def test_obs_num_frames_must_match_the_descriptor_history(self):
        history = (_descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.75, -0.5, -0.25, 0.0)), emitted_slots=(0, 1)),)
        cfg = joint_model_config(obs_latent_descriptors=history, obs_num_frames=5)
        assert cfg.obs_history_offsets == (-1.0, -0.75, -0.5, -0.25, 0.0)
        assert cfg.num_obs_latents == 2
        with pytest.raises(ValueError, match="obs_num_frames must equal"):
            joint_model_config(obs_latent_descriptors=history, obs_num_frames=1)

    def test_latent_covered_offsets_list_observation_then_prediction_latents(self):
        history = (_descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.75, -0.5, -0.25, 0.0)), emitted_slots=(0, 1)),)
        grid = quarter_second_grid(8)
        cfg = joint_model_config(
            obs_latent_descriptors=history,
            obs_num_frames=5,
            pred_latent_descriptors=_joint_grid_descriptors(grid),
            prediction_video_offsets=grid,
            pred_num_frames=8,
        )
        assert cfg.latent_covered_offsets == ((-1.0,), (-0.75, -0.5, -0.25, 0.0), *cfg.video_latent_covered_offsets)
        assert len(cfg.latent_covered_offsets) == 4

    def test_successor_observation_latents_encode_the_history_frames_ending_the_prediction_video(self):
        history = (_descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.75, -0.5, -0.25, 0.0)), emitted_slots=(0, 1)),)
        successor_kwargs = {
            "obs_latent_descriptors": history,
            "obs_num_frames": 5,
            "external_video_latents": True,
            "external_successor_observation_latents": True,
        }
        cfg = joint_model_config(**successor_kwargs, prediction_video_offsets=quarter_second_grid(8), pred_num_frames=8)
        prediction_video = jnp.arange(8.0).reshape(1, 1, 8, 1, 1) * jnp.ones((1, 3, 8, 2, 2))

        def encode_first_and_last_frames(video):
            """Stands in for the causal VAE: one latent per history chunk, here its clip's first and last frames."""
            return jnp.stack([video[:, :, 0], video[:, :, -1]], axis=2)

        latents = _joint_latents.encode_successor_observation_latents(
            cfg, encode_first_and_last_frames, prediction_video
        )
        # The successor's history is prediction frames 3..7 (1.0 s to 2.0 s), the history offsets shifted by 2.0 s.
        np.testing.assert_array_equal(np.asarray(latents), np.asarray(prediction_video[:, :, [3, 7]]))

        with pytest.raises(ValueError, match="cannot end with the 5 history frames"):
            joint_model_config(**successor_kwargs, prediction_video_offsets=quarter_second_grid(4), pred_num_frames=4)
        with pytest.raises(ValueError, match="are not the history frames"):
            joint_model_config(
                **successor_kwargs, prediction_video_offsets=(*quarter_second_grid(7), 2.5), pred_num_frames=8
            )

    def test_latent_text_settings_need_per_latent_prompts(self):
        with pytest.raises(ValueError, match="only with num_latent_text_slots"):
            joint_model_config(latent_text_history_prompts=False)

    def test_pred_descriptors_require_an_explicit_grid_covering_every_frame(self):
        grid = quarter_second_grid(8)
        joint = _joint_grid_descriptors(grid)
        with pytest.raises(ValueError, match="one entry per prediction_video frame"):
            joint_model_config(pred_latent_descriptors=joint, pred_num_frames=8)
        with pytest.raises(ValueError, match="one entry per prediction_video frame"):
            joint_model_config(pred_latent_descriptors=joint, prediction_video_offsets=grid)
        cfg = joint_model_config(pred_latent_descriptors=joint, prediction_video_offsets=grid, pred_num_frames=8)
        assert cfg.num_video_latent_frames == 2

    def test_video_latent_coverage_follows_the_grid_or_the_descriptors(self):
        grid = quarter_second_grid(6)
        uniform = joint_model_config(pred_num_frames=6, prediction_video_offsets=grid)
        assert uniform.video_latent_covered_positions == ((0, 1, 2, 3), (4, 5))
        assert uniform.video_latent_covered_offsets == ((0.25, 0.5, 0.75, 1.0), (1.25, 1.5))
        sparse = joint_model_config(
            pred_latent_descriptors=(
                _descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.5, 1.0, 1.5, 2.0)), emitted_slots=(1,)),
            ),
            prediction_video_offsets=quarter_second_grid(8),
            pred_num_frames=8,
        )
        assert sparse.video_latent_covered_positions == ((1, 3, 5, 7),)
        assert sparse.video_latent_covered_offsets == ((0.5, 1.0, 1.5, 2.0),)

    def test_decode_mode_follows_the_prediction_latent_layout(self):
        grid = quarter_second_grid(8)
        assert joint_model_config(pred_num_frames=8).video_latent_decode_mode == "anchor_joint"
        anchored = joint_model_config(**_anchored_history_descriptors())
        assert anchored.video_latent_decode_mode == "obs_latents_joint"
        sparse = joint_model_config(
            pred_latent_descriptors=(
                _descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.5, 1.0, 1.5, 2.0)), emitted_slots=(1,)),
            ),
            prediction_video_offsets=grid,
            pred_num_frames=8,
        )
        assert sparse.video_latent_decode_mode is None

    # --- Mixture-of-Transformers config validation -------------------------------

    def _mot(self, **expert_overrides):
        """A single clean (value) expert MoTSpec (the maxd-owned architecture config)."""
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec

        expert_kwargs = {"name": "value", "hidden_dim": 32, "ffn_dim": 64}
        expert_kwargs.update(expert_overrides)
        return MoTSpec(experts=(MoTExpertSpec(**expert_kwargs),))

    def _flow_mot(self):
        """A single flow (adaln) expert MoTSpec."""
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec
        from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
        from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

        return MoTSpec(
            experts=(
                MoTExpertSpec(
                    name="flow",
                    hidden_dim=32,
                    ffn_dim=64,
                    token_inputs=(MoTNoisedActionTokenInputSpec(),),
                    readouts=(),
                    velocity_heads=(MoTVelocityHeadSpec(),),
                    modulation="adaln",
                    timestep_conditioning=MoTTimestepConditioningSpec(),
                ),
            )
        )

    def test_predict_actions_requires_flow_expert(self):
        # Biconditional: predict_actions=True but no adaln (flow) expert.
        vf = self._vf(feature_dim=32)
        with pytest.raises(ValueError, match="predict_actions"):
            self._config_cls()(value_function_config=vf, mot_config=self._mot(), predict_actions=True)

    def test_flow_expert_requires_predict_actions(self):
        # Biconditional: an adaln (flow) expert present but predict_actions=False.
        with pytest.raises(ValueError, match="predict_actions"):
            self._config_cls()(value_function_config=None, mot_config=self._flow_mot(), predict_actions=False)

    def test_predict_actions_requires_mot_config(self):
        vf = self._vf(feature_dim=32)
        with pytest.raises(ValueError, match="predict_actions=True requires mot_config"):
            self._config_cls()(value_function_config=vf, predict_actions=True)

    def test_mot_value_expert_requires_value_function_config(self):
        # A clean (value) expert is a value path, so value_function_config must be present.
        with pytest.raises(ValueError, match="value_function_config is required"):
            self._config_cls()(value_function_config=None, mot_config=self._mot())

    def test_single_backbone_needs_value_function_config_only_when_training_value(self):
        with pytest.raises(ValueError, match="value_function_config is required"):
            self._config_cls()(value_function_config=None, value_loss_weight=1.0)
        self._config_cls()(value_function_config=None, value_loss_weight=0.0)

    def test_video_conditions_on_actions_requires_offsets(self):
        # A shared token input makes the value expert consistent with video action conditioning,
        # so the missing offsets are the validation error under test.
        from maxdiffusion.models.joint.mot_config import MoTSharedActionTokenInputSpec

        vf = self._vf(feature_dim=32)
        with pytest.raises(ValueError, match="prediction_video_offsets"):
            self._config_cls()(
                value_function_config=vf,
                mot_config=self._mot(token_inputs=(MoTSharedActionTokenInputSpec(),)),
                video_conditions_on_actions=True,
            )

    def test_mot_rejects_value_head_feature_dim_mismatch(self):
        # Under MoT the value head reads the value expert's hidden_dim, not the backbone
        # inner_dim — a stale feature_dim must fail at config time.
        vf = self._vf(feature_dim=5120)
        with pytest.raises(ValueError, match="feature_dim"):
            self._config_cls()(value_function_config=vf, mot_config=self._mot())

    # --- Value expert action input validation ------------------------------------

    @staticmethod
    def _offsets_17():
        return tuple(round(0.1 * (i + 1), 4) for i in range(17))

    def _kv_cache_mot(self):
        # This value expert has no action-token input and reads main-backbone
        # candidate-action K/V.
        from maxdiffusion.models.joint.mot_config import MoTSourceSpec

        return self._mot(token_inputs=(), attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action")))

    def test_main_backbone_action_kv_requires_video_action_conditioning(self):
        vf = self._vf(feature_dim=32)
        with pytest.raises(ValueError, match="video_conditions_on_actions"):
            self._config_cls()(
                value_function_config=vf,
                mot_config=self._kv_cache_mot(),
            )

    def test_value_expert_cannot_combine_action_tokens_and_main_backbone_action_kv(self):
        from maxdiffusion.models.joint.mot_config import MoTSourceSpec

        vf = self._vf(feature_dim=32)
        with pytest.raises(ValueError, match="cannot both carry"):
            self._config_cls()(
                value_function_config=vf,
                mot_config=self._mot(
                    attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action")),
                ),
                video_conditions_on_actions=True,
                prediction_video_offsets=self._offsets_17(),
            )

    def test_video_action_conditioning_requires_shared_value_action_tokens(self):
        vf = self._vf(feature_dim=32)
        with pytest.raises(ValueError, match="shared"):
            self._config_cls()(
                value_function_config=vf,
                mot_config=self._mot(),
                video_conditions_on_actions=True,
                prediction_video_offsets=self._offsets_17(),
            )

    def test_shared_value_action_tokens_require_video_action_conditioning(self):
        from maxdiffusion.models.joint.mot_config import MoTSharedActionTokenInputSpec

        vf = self._vf(feature_dim=32)
        with pytest.raises(ValueError, match="video_conditions_on_actions"):
            self._config_cls()(
                value_function_config=vf,
                mot_config=self._mot(token_inputs=(MoTSharedActionTokenInputSpec(),)),
            )

    def test_video_gripper_conditioning_rejects_full_proprio(self):
        with pytest.raises(ValueError, match="both set the backbone's proprio input"):
            self._config_cls()(value_function_config=self._vf(), video_gripper_conditioning=True, proprio_dim=16)

    def test_flow_expert_future_dropout_requires_a_flow_video_source(self):
        with pytest.raises(ValueError, match="flow expert with a"):
            self._config_cls()(
                value_function_config=None,
                mot_config=self._flow_mot(),
                predict_actions=True,
                flow_expert_future_dropout_probability=0.25,
            )

    def test_expert_arm_pose_features_require_gripper_conditioning(self):
        with pytest.raises(ValueError, match="require action_gripper_conditioning"):
            self._config_cls()(
                value_function_config=None,
                mot_config=self._flow_mot(),
                predict_actions=True,
                expert_relative_gripper_pose_conditioning=True,
            )

    def test_expert_arm_pose_features_require_an_unnormalized_state_pose(self):
        import types

        from optimist.training.config.train_config import validate_expert_arm_pose_contract

        cfg = self._config_cls()(
            value_function_config=None,
            mot_config=self._flow_mot(),
            predict_actions=True,
            action_gripper_conditioning=True,
            expert_projected_gravity_conditioning=True,
        )
        assert cfg.expert_proprio_dim == 8
        with pytest.raises(ValueError, match=r"missing \[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13\]"):
            validate_expert_arm_pose_contract(types.SimpleNamespace(skip_norm_mask={"state": (14, 15)}), cfg)
        validate_expert_arm_pose_contract(types.SimpleNamespace(skip_norm_mask={"state": tuple(range(16))}), cfg)

    def _ltx_flow_config(self, **overrides):
        """An LTX config with a single flow expert named "flow"; `overrides` replace any of its fields."""
        from optimist.training.config.configs import ltx as _ltx_configs

        kwargs = {
            **_ltx_configs._LTX_MODEL_FIELDS,
            "backbone": _ltx_configs._ltx_backbone(_ltx_configs._EUROPE),
            "value_function_config": None,
            "value_loss_weight": 0.0,
            "mot_config": self._flow_mot(),
            "predict_actions": True,
        }
        return self._config_cls()(**{**kwargs, **overrides})

    def _flow_and_value_config(self, **overrides):
        """An LTX config whose MoT has the flow expert "flow" and a value expert named "value"."""
        (flow,) = self._flow_mot().experts
        (value,) = self._mot().experts
        kwargs = {
            "mot_config": dataclasses.replace(self._flow_mot(), experts=(flow, value)),
            "value_function_config": self._vf(feature_dim=32),
        }
        return self._ltx_flow_config(**{**kwargs, **overrides})

    @staticmethod
    def _action_history(steps: int = 46, frame: str = "base", expert: str | None = None):
        return _joint_config.ExpertHistoryConfig(
            action=_joint_config.ActionHistorySpec(steps=steps, frame=frame), expert=expert
        )

    @staticmethod
    def _state_history(variant: _joint_config.StateHistoryVariant = "legacy_by_lag"):
        return _joint_config.StateHistorySpec(
            lag_seconds=(0.1, 0.2), scaling_path="umi_statistics.json", encoder_hidden_dim=8, variant=variant
        )

    def _flow_config_with_action_history(self, steps: int, frame: str = "base"):
        history = self._action_history(steps, frame) if steps else _joint_config.ExpertHistoryConfig()
        return self._ltx_flow_config(expert_history=history)

    @staticmethod
    def _joint_data(**overrides):
        from optimist_data.data_configs.joint import JointLeRobotDataConfig
        from optimist_data.data_configs.joint import JointLeRobotSubSpec
        from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig

        kwargs = {
            "repo_id": "joint",
            "achieved_actions": True,
            "sub_datasets": (JointLeRobotSubSpec(factory=RoboCoinLeRobotDataConfig(discover_root="/tmp/stub")),),
        }
        return JointLeRobotDataConfig(**{**kwargs, **overrides})

    @staticmethod
    def _action_space(chunk_delta_frame: str):
        from optimist_core import unified_state_action_spaces as _state_action_spaces

        return dataclasses.replace(
            _state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC, chunk_delta_frame=chunk_delta_frame
        )

    @pytest.mark.parametrize(
        ("action_history_steps", "read_steps", "message"),
        [
            (46, 0, "no flow expert reads"),
            (0, 46, "carry no action history"),
            (30, 46, "must equal"),
            (46, 30, "must equal"),
        ],
    )
    def test_the_data_action_history_must_be_the_clean_prefix_the_flow_expert_reads(
        self, action_history_steps, read_steps, message
    ):
        from optimist.training.config.train_config import validate_history_contract

        cfg = self._flow_config_with_action_history(read_steps)

        with pytest.raises(ValueError, match=message):
            validate_history_contract(self._joint_data(action_history_steps=action_history_steps), cfg)

    @pytest.mark.parametrize("steps", [0, 46])
    def test_an_action_history_of_the_clean_prefix_length_passes_the_contract(self, steps):
        from optimist.training.config.train_config import validate_history_contract
        from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig

        cfg = self._flow_config_with_action_history(steps)

        validate_history_contract(self._joint_data(action_history_steps=steps), cfg)
        validate_history_contract(YamMotInferenceDataConfig(action_history_steps=steps), cfg)
        validate_history_contract(types.SimpleNamespace(), self._flow_config_with_action_history(0))

    def test_an_action_history_without_a_flow_expert_is_refused(self):
        from optimist.training.config.train_config import validate_history_contract

        cfg = joint_model_config()

        validate_history_contract(types.SimpleNamespace(action_history_steps=0), cfg)
        with pytest.raises(ValueError, match="no flow expert reads"):
            validate_history_contract(types.SimpleNamespace(action_history_steps=4), cfg)

    def test_an_action_history_needs_achieved_actions_in_the_training_data(self):
        from optimist.training.config.train_config import validate_history_contract

        cfg = self._flow_config_with_action_history(46)

        with pytest.raises(ValueError, match="needs achieved_actions=True"):
            validate_history_contract(self._joint_data(achieved_actions=False, action_history_steps=46), cfg)

    @pytest.mark.parametrize("frame", ["base", "wrist"])
    def test_the_action_history_frame_must_be_the_frame_of_the_training_chunk_deltas(self, frame):
        from optimist.training.config.train_config import validate_history_contract

        cfg = self._flow_config_with_action_history(46, frame)
        matching_space = self._action_space(frame)
        other_space = self._action_space("wrist" if frame == "base" else "base")
        matching = self._joint_data(action_history_steps=46, action_space_spec=matching_space)
        mismatching = self._joint_data(action_history_steps=46, action_space_spec=other_space)

        validate_history_contract(matching, cfg)
        with pytest.raises(ValueError, match="must equal the action space's chunk_delta_frame"):
            validate_history_contract(mismatching, cfg)

    @pytest.mark.parametrize(
        ("data_steps", "read_steps", "message"),
        [
            (46, 0, "no flow expert reads"),
            (0, 46, "carry no action history"),
            (30, 46, "must equal"),
        ],
    )
    def test_the_served_action_history_must_be_the_steps_the_flow_expert_reads(self, data_steps, read_steps, message):
        from optimist.training.config.train_config import validate_history_contract
        from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig

        cfg = self._flow_config_with_action_history(read_steps)

        with pytest.raises(ValueError, match=message):
            validate_history_contract(YamMotInferenceDataConfig(action_history_steps=data_steps), cfg)

    @pytest.mark.parametrize("frame", ["base", "wrist"])
    def test_the_served_action_history_frame_must_be_the_frame_of_the_chunk_deltas(self, frame):
        from optimist.training.config.train_config import validate_history_contract
        from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig

        cfg = self._flow_config_with_action_history(46, frame)
        matching_space = self._action_space(frame)
        other_space = self._action_space("wrist" if frame == "base" else "base")
        matching = YamMotInferenceDataConfig(action_history_steps=46, action_space_spec=matching_space)
        mismatching = YamMotInferenceDataConfig(action_history_steps=46, action_space_spec=other_space)

        validate_history_contract(matching, cfg)
        with pytest.raises(ValueError, match="must equal the action space's chunk_delta_frame"):
            validate_history_contract(mismatching, cfg)

    def test_the_served_commanded_action_groups_must_be_groups_of_the_action_space(self):
        from optimist.training.config.train_config import validate_history_contract
        from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig

        cfg = self._flow_config_with_action_history(46)
        grippers = ("left_gripper", "right_gripper")
        unknown_groups = ("left_gripper", "no_such_group")
        served = YamMotInferenceDataConfig(action_history_steps=46, commanded_action_groups=grippers)
        unknown = YamMotInferenceDataConfig(action_history_steps=46, commanded_action_groups=unknown_groups)

        validate_history_contract(served, cfg)
        with pytest.raises(ValueError, match="are not groups of its action space"):
            validate_history_contract(unknown, cfg)

    def test_a_data_factory_that_cannot_carry_a_history_is_refused_when_the_model_reads_an_action_history(self):
        from optimist.training.config.train_config import validate_history_contract

        cfg = self._flow_config_with_action_history(46)

        with pytest.raises(ValueError, match="cannot carry the expert history of the model"):
            validate_history_contract(types.SimpleNamespace(action_history_steps=46), cfg)

    def test_a_data_factory_that_cannot_carry_a_history_is_refused_when_the_model_reads_a_state_history(self):
        from optimist.training.config.train_config import validate_history_contract

        with pytest.raises(ValueError, match="cannot carry the expert history of the model"):
            validate_history_contract(types.SimpleNamespace(), self._umi_config())

    def test_a_state_history_is_carried_by_the_training_and_serving_data_configs(self):
        from optimist.training.config.train_config import validate_history_contract
        from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig

        cfg = self._umi_config()

        validate_history_contract(self._joint_data(), cfg)
        validate_history_contract(YamMotInferenceDataConfig(), cfg)

    @pytest.mark.parametrize("variant", ["chronological", "chronological_own_motion"])
    def test_a_chronological_state_history_is_carried_by_the_training_and_serving_data_configs(self, variant):
        from optimist.training.config.train_config import validate_history_contract
        from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig

        cfg = self._umi_config(variant=variant)

        assert cfg.expert_history.state.layout.variant == variant
        validate_history_contract(self._joint_data(), cfg)
        validate_history_contract(YamMotInferenceDataConfig(), cfg)

    def test_an_unknown_state_history_variant_is_refused(self):
        with pytest.raises(ValueError, match="variant must be one of"):
            self._umi_config(variant="newest_first")

    def test_a_chronological_state_history_resolves_to_an_oldest_first_prefix_and_a_version_three_contract(self):
        cfg = self._umi_config(variant="chronological")

        (flow,) = cfg.resolved_mot_config.experts
        assert flow.proprio_prefix.order == "chronological"
        assert flow.proprio_prefix.lag_seconds == (0.1, 0.2, 0.3)
        contract = cfg.expert_state_history_contract
        assert contract["version"] == 3
        assert contract["row_order"] == "oldest_first"
        assert contract["lag_seconds"] == [0.1, 0.2, 0.3]
        assert contract != self._umi_config().expert_state_history_contract
        assert self._umi_config().resolved_mot_config.experts[0].proprio_prefix.order == "by_lag"

    def test_an_own_motion_state_history_resolves_to_a_chronological_prefix_of_twenty_wide_lag_tokens(self):
        chronological = self._umi_config(variant="chronological")
        cfg = self._umi_config(variant="chronological_own_motion")

        (flow,) = cfg.resolved_mot_config.experts
        (chronological_flow,) = chronological.resolved_mot_config.experts
        assert flow.proprio_prefix.order == "chronological"
        assert (flow.proprio_prefix.current_dim, flow.proprio_prefix.lag_dim) == (20, 20)
        assert chronological_flow.proprio_prefix.lag_dim == 38
        assert dataclasses.replace(flow.proprio_prefix, lag_dim=38) == chronological_flow.proprio_prefix
        assert cfg.expert_state_history_contract == chronological.expert_state_history_contract

    # --- Expert history ----------------------------------------------------------

    def test_a_history_needs_a_mot_config(self):
        with pytest.raises(ValueError, match="mot_config is unset"):
            joint_model_config(expert_history=self._action_history())

    def test_a_history_without_a_flow_expert_to_read_it_is_refused(self):
        with pytest.raises(ValueError, match=r"single flow \(adaln\) expert, but mot_config has none"):
            self._ltx_flow_config(
                mot_config=self._mot(),
                value_function_config=self._vf(feature_dim=32),
                predict_actions=False,
                expert_history=self._action_history(),
            )

    def test_a_named_reader_must_be_an_expert_of_mot_config(self):
        with pytest.raises(ValueError, match="is not an expert of mot_config"):
            self._flow_and_value_config(expert_history=self._action_history(expert="missing"))

    def test_a_reader_is_named_only_beside_a_history(self):
        with pytest.raises(ValueError, match="neither an action nor a state part"):
            self._ltx_flow_config(expert_history=_joint_config.ExpertHistoryConfig(expert="flow"))

    def test_the_value_expert_cannot_read_an_action_history(self):
        with pytest.raises(ValueError, match=r"history tokens are read by the action \(flow\) expert only"):
            self._flow_and_value_config(expert_history=self._action_history(expert="value"))

    def test_a_state_history_cannot_name_the_value_expert_as_its_reader(self):
        history = _joint_config.ExpertHistoryConfig(state=self._state_history(), expert="value")

        with pytest.raises(ValueError, match=r"history tokens are read by the action \(flow\) expert only"):
            self._flow_and_value_config(action_gripper_conditioning=True, expert_history=history)

    def test_a_state_history_beside_a_value_expert_leaves_the_value_expert_the_gripper_vector(self):
        history = _joint_config.ExpertHistoryConfig(state=self._state_history())

        cfg = self._flow_and_value_config(action_gripper_conditioning=True, expert_history=history)

        flow, value = cfg.resolved_mot_config.experts
        assert flow.proprio_prefix is not None
        assert value.proprio_prefix is None
        assert cfg.expert_proprio_dim == 2

    def test_a_state_history_beside_a_value_expert_needs_the_gripper_conditioning_all_the_same(self):
        history = _joint_config.ExpertHistoryConfig(state=self._state_history())

        with pytest.raises(ValueError, match="requires action_gripper_conditioning"):
            self._flow_and_value_config(expert_history=history)

    @pytest.mark.parametrize("steps", [0, -3])
    def test_an_action_history_needs_a_positive_number_of_steps(self, steps):
        with pytest.raises(ValueError, match="must be positive"):
            self._ltx_flow_config(expert_history=self._action_history(steps))

    @pytest.mark.parametrize("with_action_history", [False, True], ids=["without_history", "with_action_history"])
    def test_mot_config_must_leave_clean_prefix_steps_to_the_action_history(self, with_action_history):
        (flow,) = self._flow_mot().experts
        mot_config = dataclasses.replace(self._flow_mot(), experts=(dataclasses.replace(flow, clean_prefix_steps=46),))
        history = self._action_history() if with_action_history else _joint_config.ExpertHistoryConfig()

        with pytest.raises(ValueError, match="leave clean_prefix_steps at 0"):
            self._ltx_flow_config(mot_config=mot_config, expert_history=history)

    def test_mot_config_must_leave_the_proprio_prefix_to_the_state_history(self):
        from maxdiffusion.models.joint.mot_config import MoTProprioPrefixSpec

        (flow,) = self._flow_mot().experts
        proprio_prefix = MoTProprioPrefixSpec(current_dim=20, lag_dim=38, lag_seconds=(0.1,), encoder_hidden_dim=8)
        mot_config = dataclasses.replace(
            self._flow_mot(), experts=(dataclasses.replace(flow, proprio_prefix=proprio_prefix),)
        )

        with pytest.raises(ValueError, match="leave proprio_prefix unset"):
            self._umi_config(mot_config=mot_config)

    def test_naming_the_flow_expert_as_the_reader_resolves_like_naming_none(self):
        named = self._flow_and_value_config(expert_history=self._action_history(expert="flow"))
        unnamed = self._flow_and_value_config(expert_history=self._action_history())

        assert named.resolved_mot_config == unnamed.resolved_mot_config
        (resolved_flow,) = (expert for expert in named.resolved_mot_config.experts if expert.name == "flow")
        assert resolved_flow.clean_prefix_steps == 46

    def test_an_action_history_beside_a_value_expert_reaches_the_flow_expert_only(self):
        cfg = self._flow_and_value_config(expert_history=self._action_history(steps=46))
        flow, value = cfg.mot_config.experts

        assert cfg.resolved_mot_config == dataclasses.replace(
            cfg.mot_config, experts=(dataclasses.replace(flow, clean_prefix_steps=46), value)
        )

    def test_a_state_history_resolves_to_the_proprio_prefix_of_the_flow_expert(self):
        from maxdiffusion.models.joint.mot_config import MoTProprioPrefixSpec

        cfg = self._umi_config(lag_seconds=(0.1, 0.2, 0.3), encoder_hidden_dim=8)
        (flow,) = cfg.mot_config.experts
        proprio_prefix = MoTProprioPrefixSpec(
            current_dim=20, lag_dim=38, lag_seconds=(0.1, 0.2, 0.3), encoder_hidden_dim=8
        )

        assert cfg.resolved_mot_config == dataclasses.replace(
            cfg.mot_config, experts=(dataclasses.replace(flow, proprio_prefix=proprio_prefix),)
        )

    def test_both_histories_resolve_onto_the_one_flow_expert(self):
        from maxdiffusion.models.joint.mot_config import MoTProprioPrefixSpec

        history = _joint_config.ExpertHistoryConfig(
            action=_joint_config.ActionHistorySpec(steps=46, frame="base"), state=self._state_history()
        )
        cfg = self._ltx_flow_config(action_gripper_conditioning=True, expert_history=history)
        (flow,) = cfg.mot_config.experts
        proprio_prefix = MoTProprioPrefixSpec(current_dim=20, lag_dim=38, lag_seconds=(0.1, 0.2), encoder_hidden_dim=8)

        assert cfg.resolved_mot_config == dataclasses.replace(
            cfg.mot_config,
            experts=(dataclasses.replace(flow, clean_prefix_steps=46, proprio_prefix=proprio_prefix),),
        )

    def test_without_a_history_the_resolved_mot_config_is_mot_config(self):
        flow_only = self._ltx_flow_config()
        with_value_expert = self._flow_and_value_config()

        assert flow_only.resolved_mot_config == flow_only.mot_config
        assert with_value_expert.resolved_mot_config == with_value_expert.mot_config
        assert joint_model_config().resolved_mot_config is None

    # --- Expert UMI proprio ------------------------------------------------------

    def _umi_config(
        self,
        *,
        lag_seconds=(0.1, 0.2, 0.3),
        scaling_path="umi_statistics.json",
        encoder_hidden_dim=8,
        variant="legacy_by_lag",
        **overrides,
    ):
        state = _joint_config.StateHistorySpec(
            lag_seconds=lag_seconds, scaling_path=scaling_path, encoder_hidden_dim=encoder_hidden_dim, variant=variant
        )
        history = _joint_config.ExpertHistoryConfig(state=state)
        kwargs = {"action_gripper_conditioning": True, "expert_history": history}
        return self._ltx_flow_config(**{**kwargs, **overrides})

    def test_umi_proprio_has_no_vector_width_and_a_state_history_contract_that_follows_the_lags(self):
        cfg = self._umi_config()

        assert cfg.expert_proprio_dim is None
        assert cfg.state_dim == _joint_config.UNIFIED_STATE_DIM
        contract = cfg.expert_state_history_contract
        assert contract["lag_seconds"] == [0.1, 0.2, 0.3]
        assert contract["state_dim"] == _joint_config.UNIFIED_STATE_DIM
        assert contract["row_order"] == "most_recent_first"
        assert json.loads(json.dumps(contract)) == contract
        assert self._umi_config(lag_seconds=(0.5,)).expert_state_history_contract != contract

    def test_the_state_history_contract_is_the_version_two_dict_the_cache_keys_and_bundles_bind(self):
        cfg = self._umi_config()

        assert cfg.expert_state_history_contract == cfg.expert_history.state.layout.data_contract()
        assert cfg.expert_state_history_contract == {
            "version": 2,
            "lag_seconds": [0.1, 0.2, 0.3],
            "row_order": "most_recent_first",
            "state_dim": _joint_config.UNIFIED_STATE_DIM,
            "episode_start": "padding_mask",
            "is_pad_key": "state_history_is_pad",
            "normalization": "state_stats_and_clip",
        }
        assert list(cfg.expert_state_history_contract) == [
            "version",
            "lag_seconds",
            "row_order",
            "state_dim",
            "episode_start",
            "is_pad_key",
            "normalization",
        ]
        assert _joint_config.STATE_HISTORY_IS_PAD_KEY == "state_history_is_pad"
        assert cfg.expert_state_history_pad_key == "state_history_is_pad"

    def test_a_contract_naming_another_pad_key_is_rejected(self, monkeypatch):
        cfg = self._umi_config()
        monkeypatch.setattr(
            self._config_cls(),
            "expert_state_history_contract",
            property(
                lambda self: {
                    **self.expert_history.state.layout.data_contract(),
                    "is_pad_key": "history_padding",
                }
            ),
        )

        with pytest.raises(ValueError, match=r"history_padding.*state_history_is_pad"):
            _ = cfg.expert_state_history_pad_key

    def test_without_umi_proprio_the_expert_proprio_and_history_contract_are_the_legacy_ones(self):
        cfg = self._config_cls()(
            value_function_config=None,
            mot_config=self._flow_mot(),
            predict_actions=True,
            action_gripper_conditioning=True,
            expert_relative_gripper_pose_conditioning=True,
        )

        assert cfg.expert_state_history_contract is None
        assert cfg.expert_proprio_dim == 2 + _joint_config.EXPERT_RELATIVE_POSE_DIM

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"action_gripper_conditioning": False}, "requires action_gripper_conditioning"),
            ({"expert_projected_gravity_conditioning": True}, "excludes"),
            ({"expert_relative_gripper_pose_conditioning": True}, "excludes"),
            ({"lag_seconds": ()}, "non-empty"),
            ({"lag_seconds": (0.2, 0.1)}, "strictly increasing"),
            ({"lag_seconds": (0.1, 0.1)}, "strictly increasing"),
            ({"lag_seconds": (0.0, 0.1)}, "positive and strictly increasing"),
            ({"lag_seconds": (-0.1, 0.1)}, "positive and strictly increasing"),
            ({"lag_seconds": (float("nan"),)}, "finite, positive and strictly increasing"),
            ({"lag_seconds": (0.1, float("nan"))}, "finite, positive and strictly increasing"),
            ({"lag_seconds": (float("inf"),)}, "finite, positive and strictly increasing"),
            ({"lag_seconds": (0.1, float("inf"))}, "finite, positive and strictly increasing"),
            ({"scaling_path": None}, "scaling_path"),
            ({"scaling_path": ""}, "scaling_path"),
            ({"encoder_hidden_dim": 0}, "must be a positive int"),
            ({"encoder_hidden_dim": None}, "must be a positive int"),
            ({"lag_seconds": None}, "must be a tuple"),
            ({"lag_seconds": [0.1, 0.2]}, "must be a tuple"),
        ],
    )
    def test_umi_proprio_rejects_invalid_settings(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            self._umi_config(**overrides)

    def test_umi_proprio_cannot_be_combined_with_masking_absent_arms(self):
        with pytest.raises(ValueError, match=r"mask_absent_arms cannot be combined with expert_history\.state"):
            self._umi_config(mask_absent_arms=True, action_dim=_joint_config.UNIFIED_ACTION_DIM)

    def test_masking_absent_arms_and_umi_proprio_are_each_accepted_alone(self):
        masking_arm_pose_features = self._config_cls()(
            value_function_config=None,
            mot_config=self._flow_mot(),
            predict_actions=True,
            action_gripper_conditioning=True,
            expert_relative_gripper_pose_conditioning=True,
            mask_absent_arms=True,
            action_dim=_joint_config.UNIFIED_ACTION_DIM,
        )
        umi_proprio = self._umi_config(action_dim=_joint_config.UNIFIED_ACTION_DIM)

        assert masking_arm_pose_features.mask_absent_arms
        assert not umi_proprio.mask_absent_arms

    def test_umi_proprio_accepts_a_hidden_width(self):
        cfg = self._umi_config(encoder_hidden_dim=1024)

        assert cfg.expert_history.state.encoder_hidden_dim == 1024
        (flow,) = cfg.resolved_mot_config.experts
        assert flow.proprio_prefix.encoder_hidden_dim == 1024

    def test_umi_proprio_needs_every_state_dim_unnormalized_while_the_legacy_features_need_only_the_pose(self):
        import types

        from optimist.training.config.train_config import validate_expert_arm_pose_contract

        umi = self._umi_config()
        pose_only = types.SimpleNamespace(skip_norm_mask={"state": tuple(range(14))})
        with pytest.raises(ValueError, match=r"missing \[14, 15\]"):
            validate_expert_arm_pose_contract(pose_only, umi)
        validate_expert_arm_pose_contract(types.SimpleNamespace(skip_norm_mask={"state": tuple(range(16))}), umi)
        legacy = self._config_cls()(
            value_function_config=None,
            mot_config=self._flow_mot(),
            predict_actions=True,
            action_gripper_conditioning=True,
            expert_projected_gravity_conditioning=True,
        )
        validate_expert_arm_pose_contract(pose_only, legacy)

    def test_expert_relative_gripper_pose_rejects_worldengine(self):
        import types

        from optimist.training.config.train_config import validate_expert_arm_pose_contract
        from optimist_data.data_configs.worldengine import WorldEngineLeRobotDataConfig

        def make_config(**arm_pose_flags):
            return self._config_cls()(
                value_function_config=None,
                mot_config=self._flow_mot(),
                predict_actions=True,
                action_gripper_conditioning=True,
                **arm_pose_flags,
            )

        mixture = types.SimpleNamespace(
            sub_datasets=(types.SimpleNamespace(factory=WorldEngineLeRobotDataConfig(discover_root="/worldengine")),),
            skip_norm_mask={"state": tuple(range(16))},
        )
        with pytest.raises(ValueError, match="cannot train on WorldEngine"):
            validate_expert_arm_pose_contract(mixture, make_config(expert_relative_gripper_pose_conditioning=True))
        validate_expert_arm_pose_contract(mixture, make_config(expert_projected_gravity_conditioning=True))

    def test_umi_proprio_rejects_worldengine_like_the_relative_gripper_pose_it_contains(self):
        import types

        from optimist.training.config.train_config import validate_expert_arm_pose_contract
        from optimist_data.data_configs.worldengine import WorldEngineLeRobotDataConfig

        skip_norm_mask = {"state": tuple(range(16))}
        worldengine_mixture = types.SimpleNamespace(
            sub_datasets=(types.SimpleNamespace(factory=WorldEngineLeRobotDataConfig(discover_root="/worldengine")),),
            skip_norm_mask=skip_norm_mask,
        )
        other_mixture = types.SimpleNamespace(
            sub_datasets=(types.SimpleNamespace(factory=types.SimpleNamespace()),), skip_norm_mask=skip_norm_mask
        )

        with pytest.raises(ValueError, match=r"expert_history\.state cannot train on WorldEngine"):
            validate_expert_arm_pose_contract(worldengine_mixture, self._umi_config())
        validate_expert_arm_pose_contract(other_mixture, self._umi_config())

    def test_expert_relative_gripper_pose_requires_pose_logged_abc_episodes(self):
        import types

        from optimist.training.config.train_config import validate_expert_arm_pose_contract
        from optimist_data.data_configs.abc import AbcLeRobotDataConfig

        config = self._config_cls()(
            value_function_config=None,
            mot_config=self._flow_mot(),
            predict_actions=True,
            action_gripper_conditioning=True,
            expert_relative_gripper_pose_conditioning=True,
        )

        def abc_mixture(*, ee_pose_only: bool):
            factory = AbcLeRobotDataConfig(
                discover_root="/abc", apply_forward_kinematics=True, subtask_prompts=True, ee_pose_only=ee_pose_only
            )
            return types.SimpleNamespace(
                sub_datasets=(types.SimpleNamespace(factory=factory),), skip_norm_mask={"state": tuple(range(16))}
            )

        with pytest.raises(ValueError, match="needs ee_pose_only=True on ABC-130k"):
            validate_expert_arm_pose_contract(abc_mixture(ee_pose_only=False), config)
        validate_expert_arm_pose_contract(abc_mixture(ee_pose_only=True), config)

    def test_cross_attention_gripper_mode_requires_gripper_conditioning(self):
        with pytest.raises(ValueError, match="requires video_gripper_conditioning"):
            self._config_cls()(value_function_config=self._vf(), video_gripper_conditioning_mode="cross_attention")

    def test_hiding_absent_grippers_requires_cross_attention_gripper_conditioning(self):
        with pytest.raises(ValueError, match="mask_absent_grippers hides the gripper token"):
            self._config_cls()(value_function_config=self._vf(), mask_absent_grippers=True)
        with pytest.raises(ValueError, match="mask_absent_grippers hides the gripper token"):
            self._config_cls()(
                value_function_config=self._vf(), video_gripper_conditioning=True, mask_absent_grippers=True
            )

    def test_cfg_dropout_requires_unconditional_embedding(self):
        with pytest.raises(ValueError, match="uncond_text_embeddings_path"):
            self._config_cls()(value_function_config=self._vf(), cfg_dropout_prob=0.1)


# -----------------------------------------------------------------------------
# FastWAM scheduler parity
# -----------------------------------------------------------------------------


class TestDirectFastWAMTorchParity:
    """Direct parity against FastWAM's actual torch implementation.

    The fixture under `_test_fixtures/fastwam_scheduler_continuous.py` is a
    verbatim copy of FastWAM's `wan22/schedulers/scheduler_continuous.py`.
    Comparing against it rather than a re-implementation guarantees we're
    not accidentally reproducing the same bug in both ports.
    """

    def _torch_sched(self, shift: float = 5.0, num_train_timesteps: int = 1000):
        from optimist.video_prediction._test_fixtures.fastwam_scheduler_continuous import (
            WanContinuousFlowMatchScheduler,
        )

        return WanContinuousFlowMatchScheduler(num_train_timesteps=num_train_timesteps, shift=shift)

    def test_training_weight_matches_fastwam(self):
        import torch

        torch_sched = self._torch_sched()
        jax_sched = WanContinuousFlowMatchScheduler(shift=5.0, num_train_timesteps=1000)

        for timesteps in [[0.0], [1.0], [500.0], [999.0], [50.0, 250.0, 750.0]]:
            t_np = np.asarray(timesteps, dtype=np.float32)
            torch_out = torch_sched.training_weight(torch.from_numpy(t_np)).cpu().numpy()
            jax_out = np.asarray(jax_sched.training_weight(jnp.asarray(t_np)))
            np.testing.assert_allclose(jax_out, torch_out, atol=1e-5, rtol=1e-5)

    def test_precomputed_constants_match_fastwam(self):
        torch_sched = self._torch_sched()
        jax_sched = WanContinuousFlowMatchScheduler(shift=5.0, num_train_timesteps=1000)
        assert abs(torch_sched._y_min - jax_sched.y_min) < 1e-10
        assert abs(torch_sched._weight_norm_const - jax_sched.weight_norm_const) < 1e-10

    def test_add_noise_matches_fastwam(self):
        import torch

        torch_sched = self._torch_sched()
        jax_sched = WanContinuousFlowMatchScheduler(shift=5.0, num_train_timesteps=1000)

        rng = np.random.default_rng(123)
        x0 = rng.standard_normal((2, 4, 6)).astype(np.float32)
        noise = rng.standard_normal((2, 4, 6)).astype(np.float32)
        timestep = np.array([100.0, 800.0], dtype=np.float32)

        torch_xt = (
            torch_sched.add_noise(torch.from_numpy(x0), torch.from_numpy(noise), torch.from_numpy(timestep))
            .cpu()
            .numpy()
        )
        jax_xt = np.asarray(jax_sched.add_noise(jnp.asarray(x0), jnp.asarray(noise), jnp.asarray(timestep)))
        np.testing.assert_allclose(jax_xt, torch_xt, atol=1e-6, rtol=1e-6)

    def test_training_target_matches_fastwam(self):
        import torch

        torch_sched = self._torch_sched()
        jax_sched = WanContinuousFlowMatchScheduler()
        rng = np.random.default_rng(7)
        x0 = rng.standard_normal((2, 4)).astype(np.float32)
        noise = rng.standard_normal((2, 4)).astype(np.float32)
        t = np.array([100.0, 900.0], dtype=np.float32)

        torch_out = (
            torch_sched.training_target(torch.from_numpy(x0), torch.from_numpy(noise), torch.from_numpy(t))
            .cpu()
            .numpy()
        )
        jax_out = np.asarray(jax_sched.training_target(jnp.asarray(x0), jnp.asarray(noise), jnp.asarray(t)))
        np.testing.assert_allclose(jax_out, torch_out, atol=0.0)

    def test_inference_schedule_matches_fastwam(self):
        import torch

        torch_sched = self._torch_sched()
        jax_sched = WanContinuousFlowMatchScheduler(shift=5.0, num_train_timesteps=1000)

        for n in (5, 20, 35):
            torch_ts, torch_deltas = torch_sched.build_inference_schedule(
                num_inference_steps=n, device=torch.device("cpu"), dtype=torch.float32
            )
            jax_ts, jax_deltas = jax_sched.build_inference_schedule(n)
            np.testing.assert_allclose(np.asarray(jax_ts), torch_ts.cpu().numpy(), atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(np.asarray(jax_deltas), torch_deltas.cpu().numpy(), atol=1e-6, rtol=1e-6)

    def test_step_matches_fastwam(self):
        import torch

        torch_sched = self._torch_sched()
        jax_sched = WanContinuousFlowMatchScheduler()
        rng = np.random.default_rng(99)
        model_out = rng.standard_normal((2, 4)).astype(np.float32)
        sample = rng.standard_normal((2, 4)).astype(np.float32)
        delta = np.float32(-0.25)

        torch_out = (
            torch_sched.step(torch.from_numpy(model_out), torch.tensor(delta), torch.from_numpy(sample)).cpu().numpy()
        )
        jax_out = np.asarray(jax_sched.step(jnp.asarray(model_out), jnp.asarray(delta), jnp.asarray(sample)))
        np.testing.assert_allclose(jax_out, torch_out, atol=1e-6, rtol=1e-6)


# -----------------------------------------------------------------------------
# Pad-masked video-loss reduction
# -----------------------------------------------------------------------------


class TestReduceWithPadMask:
    def test_no_mask_is_temporal_mean(self):
        loss = jnp.asarray(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
        out = _losses._reduce_with_pad_mask(loss, None)
        np.testing.assert_allclose(np.asarray(out), np.array([2.5]), atol=1e-6)

    def test_missing_latent_chunk_is_excluded(self):
        loss = jnp.asarray(np.array([[1.0, 9.0]], dtype=np.float32))
        latent_is_pad = jnp.asarray(np.array([[False, True]], dtype=np.bool_))
        out = _losses._reduce_with_pad_mask(loss, latent_is_pad)
        np.testing.assert_allclose(np.asarray(out), np.array([1.0]), atol=1e-6)

    def test_raw_mask_excludes_chunk_if_any_source_frame_is_padded(self):
        image_is_pad = jnp.asarray(np.array([[False, False, False, False, False, False, False, True]], dtype=np.bool_))
        latent_is_pad = _joint_latents.resolve_video_latent_pad_mask(
            image_is_pad=image_is_pad,
            video_latents_is_pad=None,
            covered_positions_per_latent=((0, 1, 2, 3), (4, 5, 6, 7)),
            expected_shape=(1, 2),
        )
        np.testing.assert_array_equal(np.asarray(latent_is_pad), np.array([[False, True]]))

    def test_precomputed_mask_is_used_directly(self):
        stored_mask = jnp.asarray(np.array([[False, True, True]], dtype=np.bool_))
        latent_is_pad = _joint_latents.resolve_video_latent_pad_mask(
            image_is_pad=None,
            video_latents_is_pad=stored_mask,
            covered_positions_per_latent=((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)),
            expected_shape=(1, 3),
        )
        np.testing.assert_array_equal(np.asarray(latent_is_pad), np.asarray(stored_mask))

    def test_sparse_covered_positions_pad_only_the_latent_touching_the_padded_frame(self):
        image_is_pad = jnp.array([[False, False, False, True, False, False, False, False]])
        latent_is_pad = _joint_latents.resolve_video_latent_pad_mask(
            image_is_pad=image_is_pad,
            video_latents_is_pad=None,
            covered_positions_per_latent=((1, 3, 5, 7), (0, 2, 4, 6)),
            expected_shape=(1, 2),
        )
        np.testing.assert_array_equal(np.asarray(latent_is_pad), np.array([[True, False]]))

    def test_raw_mask_must_cover_every_latent_position(self):
        image_is_pad = jnp.asarray(np.zeros((1, 7), dtype=np.bool_))
        with pytest.raises(ValueError, match="covers 7 raw frames"):
            _joint_latents.resolve_video_latent_pad_mask(
                image_is_pad=image_is_pad,
                video_latents_is_pad=None,
                covered_positions_per_latent=((0, 1, 2, 3), (4, 5, 6, 7)),
                expected_shape=(1, 2),
            )


def test_tensor_only_mesh_shards_expert_ffn_kernel(monkeypatch):
    monkeypatch.setattr(jax.sharding, "NamedSharding", lambda _mesh, spec: spec)
    mesh = types.SimpleNamespace(shape={training_sharding.FSDP_AXIS: 1, training_sharding.TENSOR_AXIS: 2})
    params = {
        "backbone": {
            "ffn": {
                "act_fn": {
                    "proj": {
                        "kernel": jax.ShapeDtypeStruct((4, 8), jnp.float32),
                    }
                }
            }
        }
    }

    shardings = training_sharding.fsdp_sharding(params, mesh, min_size_mbytes=0)

    assert shardings["backbone"]["ffn"]["act_fn"]["proj"]["kernel"] == jax.sharding.PartitionSpec(
        training_sharding.FSDP_AXIS,
        training_sharding.TENSOR_AXIS,
    )


def test_tensor_only_mesh_shards_ltx_block_kernels_megatron_style(monkeypatch):
    monkeypatch.setattr(jax.sharding, "NamedSharding", lambda _mesh, spec: spec)
    mesh = types.SimpleNamespace(shape={training_sharding.FSDP_AXIS: 1, training_sharding.TENSOR_AXIS: 2})

    def kernel(*shape):
        return {"kernel": jax.ShapeDtypeStruct(shape, jnp.float32)}

    params = {
        "blocks": {
            "0": {
                "attn1": {
                    "to_q": kernel(4, 8),
                    "to_k": kernel(4, 8),
                    "to_v": kernel(4, 8),
                    "to_gate_logits": kernel(4, 2),
                    "to_out": kernel(8, 4),
                },
                "ff": {"net_0": kernel(4, 16), "net_2": kernel(16, 4)},
            }
        }
    }

    shardings = training_sharding.fsdp_sharding(params, mesh, min_size_mbytes=0)

    column_parallel = jax.sharding.PartitionSpec(training_sharding.FSDP_AXIS, training_sharding.TENSOR_AXIS)
    row_parallel = jax.sharding.PartitionSpec(training_sharding.TENSOR_AXIS, training_sharding.FSDP_AXIS)
    block = shardings["blocks"]["0"]
    for projection in ("to_q", "to_k", "to_v", "to_gate_logits"):
        assert block["attn1"][projection]["kernel"] == column_parallel, projection
    assert block["attn1"]["to_out"]["kernel"] == row_parallel
    assert block["ff"]["net_0"]["kernel"] == column_parallel
    assert block["ff"]["net_2"]["kernel"] == row_parallel


def test_tensor_only_mesh_rejects_unshardable_expert_ffn_kernel(monkeypatch):
    monkeypatch.setattr(jax.sharding, "NamedSharding", lambda _mesh, spec: spec)
    mesh = types.SimpleNamespace(shape={training_sharding.FSDP_AXIS: 1, training_sharding.TENSOR_AXIS: 2})
    params = {
        "backbone": {
            "ffn": {
                "act_fn": {
                    "proj": {
                        "kernel": jax.ShapeDtypeStruct((4, 7), jnp.float32),
                    }
                }
            }
        }
    }

    with pytest.raises(ValueError, match="Cannot tensor-shard required FFN kernel"):
        training_sharding.fsdp_sharding(params, mesh, min_size_mbytes=0)


def test_tensor_only_mesh_rejects_unrecognized_attention_kernel(monkeypatch):
    monkeypatch.setattr(jax.sharding, "NamedSharding", lambda _mesh, spec: spec)
    mesh = types.SimpleNamespace(shape={training_sharding.FSDP_AXIS: 1, training_sharding.TENSOR_AXIS: 2})
    params = {
        "backbone": {
            "attn": {
                "unknown_projection": {
                    "kernel": jax.ShapeDtypeStruct((4, 8), jnp.float32),
                }
            }
        }
    }

    with pytest.raises(ValueError, match="No tensor-sharding rule matches attention kernel"):
        training_sharding.fsdp_sharding(params, mesh, min_size_mbytes=0)


def _set_nonzero_gripper_token_embed(model) -> None:
    """The gripper token embedder is zero-initialized, which would make every state produce the same token."""
    if model.config.video_gripper_conditioning_mode == "cross_attention":
        kernel = model.backbone.proprio_encoder.kernel
    else:
        kernel = model.backbone.proprio_token_embed.kernel
    kernel.value = jnp.full(kernel.value.shape, 0.1, dtype=kernel.value.dtype)


@pytest.fixture
def single_device_mesh():
    import jax.sharding as _sharding

    devices = np.asarray(jax.devices()[:1]).reshape(1, 1, 1)
    mesh = _sharding.Mesh(devices, ("batch", "fsdp", "tensor"))
    with mesh:
        yield mesh


@pytest.fixture
def tiny_config_path(tmp_path):
    return make_tiny_metadata(tmp_path, latent_channels=16)


def _shared_model_overrides(name: str) -> dict:
    """`build_model` overrides of the tiny configurations that several tests in a class use unchanged."""
    overrides_by_name = {
        "default": dict,
        "stored_latents": lambda: {"external_video_latents": True, "pred_num_frames": 8},
        "mixed_duration": mixed_duration_kwargs,
        "value_expert": mot_kwargs,
        "value_dataset_t0": lambda: ladder_kwargs("dataset_t0"),
        "flow": flow_mot_kwargs,
        "flow_dataset_t0": lambda: flow_ladder_kwargs("dataset_t0"),
        "anchored_history": lambda: {"install_vae": install_prefix_mean_vae, **_anchored_history_descriptors()},
        "anchored_history_external_latents": lambda: {
            "install_vae": install_prefix_mean_vae,
            "external_video_latents": True,
            **_anchored_history_descriptors(),
        },
    }
    return overrides_by_name[name]()


@pytest.fixture(scope="class")
def shared_tiny_model(tmp_path_factory):
    """Returns `get(name) -> (model, config)` for a named tiny configuration, built once per test class.

    A shared model must not be mutated: a test that perturbs parameters or patches instance
    attributes works on `nnx.clone(model)`.
    """
    import maxdiffusion.models.ltx2.autoencoder_kl_ltx2 as autoencoder_module

    config_path = make_tiny_metadata(tmp_path_factory.mktemp("shared_tiny_backbone"))
    built_models = {}
    with pytest.MonkeyPatch.context() as class_monkeypatch:
        # Recorded first, so the context restores the real class however later patches interleave.
        class_monkeypatch.setattr(
            autoencoder_module, "LTX2VideoAutoencoderKL", autoencoder_module.LTX2VideoAutoencoderKL
        )

        def get(name: str):
            if name not in built_models:
                built_models[name] = TinyJointModelBuilder().build_model(
                    class_monkeypatch, config_path, **_shared_model_overrides(name)
                )
            return built_models[name]

        yield get


class TestJointModelForward(TinyJointModelBuilder):
    """End-to-end compute_loss / generate_latents / compute_value tests of the tiny model.

    Exercises the scheduler/backbone wiring, per-frame pad-masked loss reduction, the
    readout-token → value head path, and the Euler sampling loop.
    """

    def test_sample_actions_without_flow_head_fails(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("default")
        observation = _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((1, 4), dtype=jnp.float32),
            text_embeddings=jnp.zeros((1, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((1, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (1, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
        )

        with pytest.raises(ValueError, match="sample_actions requires predict_actions=True"):
            model.sample_actions(jax.random.key(0), _value_fn.Transition(observation=observation))

    def test_compute_loss_runs_with_cfg_dropout(self, monkeypatch, tiny_config_path, tmp_path, single_device_mesh):
        """Real MC value loss on the readout tokens, with every prompt dropped to the unconditional one."""
        del single_device_mesh
        uncond_path = self.write_uncond_embeddings(tmp_path, 8, 64, mask=np.ones(8, dtype=bool))
        model, cfg = self.build_model(
            monkeypatch,
            tiny_config_path,
            uncond_text_embeddings_path=uncond_path,
            cfg_dropout_prob=1.0,
        )

        transition = make_tiny_transition(cfg, b=2)

        per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(1))

        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert float(info["cfg/dropout_fraction"]) == 1.0
        assert "video/loss" in info
        assert "joint/total_loss" in info

    def test_value_loss_mask_only_removes_value_objective(self, monkeypatch, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        shared_model, cfg = shared_tiny_model("default")
        model = nnx.clone(shared_model)
        transition = make_tiny_transition(cfg, b=2)

        def fixed_value_loss(*args, **kwargs):
            del args, kwargs
            return jnp.asarray([3.0, 5.0], dtype=jnp.float32), {}

        assert model.value_function is not None
        monkeypatch.setattr(model.value_function, "compute_loss", fixed_value_loss)
        excluded_loss, excluded_info = model.compute_loss(
            dataclasses.replace(transition, value_loss_mask=jnp.asarray([False, False])),
            train=False,
            rng=jax.random.key(7),
        )
        partially_masked_loss, partially_masked_info = model.compute_loss(
            dataclasses.replace(transition, value_loss_mask=jnp.asarray([True, False])),
            train=False,
            rng=jax.random.key(7),
        )

        np.testing.assert_allclose(partially_masked_loss - excluded_loss, np.array([3.0, 0.0]), atol=1e-5)
        assert float(excluded_info["value/loss"]) == 0.0
        assert float(partially_masked_info["value/loss"]) == 3.0
        assert float(partially_masked_info["value/eligible_fraction"]) == 0.5

    def test_zero_value_loss_weight_skips_value_branches(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        from optimist.models.model import Observation
        from optimist.value_functions.base_value_functions import Transition

        model, cfg = self.build_model(monkeypatch, tiny_config_path, value_loss_weight=0.0)

        def unexpected_branch(*args, **kwargs):
            del args, kwargs
            raise AssertionError("zero-weight value branch must not run")

        monkeypatch.setattr(model.value_function, "compute_loss", unexpected_branch)

        batch_size = 2
        observation = Observation(
            images={},
            image_masks={},
            state=jnp.zeros((batch_size, 4), dtype=jnp.float32),
            text_embeddings=jnp.zeros((batch_size, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((batch_size, cfg.text_seq_len), dtype=jnp.bool_),
        )
        transition = Transition(
            observation=observation,
            action=jnp.zeros((batch_size, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
            reward=jnp.zeros((batch_size,), dtype=jnp.float32),
            next_observation=None,
            next_action=jnp.zeros((batch_size, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
            mc_return=jnp.zeros((batch_size,), dtype=jnp.float32),
            termination=jnp.zeros((batch_size,), dtype=jnp.bool_),
            truncation=jnp.zeros((batch_size,), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (batch_size, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            prediction_video=jnp.zeros(
                (batch_size, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            image_is_pad=jnp.zeros((batch_size, cfg.pred_num_frames), dtype=jnp.bool_),
        )

        per_sample_loss, info = model.compute_loss(transition, train=False, rng=jax.random.key(1))

        assert per_sample_loss.shape == (batch_size,)
        assert "value/loss" not in info
        assert set(info) == {"video/loss", "video/per_instance_loss_mean", "joint/total_loss"}

    @pytest.mark.parametrize(
        ("video_gripper_conditioning", "video_gripper_conditioning_mode", "cfg_scale"),
        [
            (False, "observation_token", 0.0),
            (False, "observation_token", 5.0),
            (True, "observation_token", 5.0),
            (True, "cross_attention", 5.0),
        ],
    )
    def test_cached_video_conditioning_matches_full_forward(
        self,
        monkeypatch,
        tiny_config_path,
        shared_tiny_model,
        single_device_mesh,
        video_gripper_conditioning,
        video_gripper_conditioning_mode,
        cfg_scale,
    ):
        del single_device_mesh
        if video_gripper_conditioning:
            model, cfg = self.build_model(
                monkeypatch,
                tiny_config_path,
                video_gripper_conditioning=True,
                video_gripper_conditioning_mode=video_gripper_conditioning_mode,
            )
            _set_nonzero_gripper_token_embed(model)
        else:
            model, cfg = shared_tiny_model("default")
        batch = {
            "observation_video": jnp.zeros((2, 3, 1, cfg.pixel_height, cfg.pixel_width)),
            "prediction_video": jnp.zeros((2, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width)),
            "text_embeddings": jnp.ones((2, cfg.text_seq_len, cfg.text_dim)),
            "text_embeddings_mask": jnp.ones((2, cfg.text_seq_len), dtype=jnp.bool_),
            "negative_text_embeddings": jnp.zeros((2, cfg.text_seq_len, cfg.text_dim)),
            "negative_text_embeddings_mask": jnp.ones((2, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((2, cfg.action_horizon, cfg.action_dim)),
        }
        if video_gripper_conditioning:
            # Rows of one identical-observation group share their state.
            batch["state"] = jnp.broadcast_to(jnp.linspace(-1.0, 1.0, 16), (2, 16))
        kwargs = {
            "rng": jax.random.key(42),
            "max_videos": 2,
            "classifier_free_guidance_scale": cfg_scale,
            "num_inference_steps_override": 2,
            "action_conditioning_duration_seconds": 0.0,
        }
        # GPU matmuls default to TF32, whose rounding alone exceeds the fp32 tolerance below.
        with jax.default_matmul_precision("highest"):
            reference = model.generate_latents(batch, **kwargs)
            cached = model.generate_latents(
                batch, **kwargs, cache_observation_conditioning=True, identical_observation_group_size=2
            ).predicted
        assert reference.predicted.shape[:2] == (2, cfg.latent_channels)
        assert reference.gt.shape == reference.predicted.shape
        assert cached.shape == reference.predicted.shape
        np.testing.assert_allclose(cached, reference.predicted, rtol=2e-4, atol=2e-4)
        assert not np.array_equal(cached[0], cached[1])

    def test_serving_cache_over_several_observations_matches_per_group_caching(
        self, shared_tiny_model, single_device_mesh
    ):
        """Under CFG the serving cache holds conditional and unconditional rows for every observation."""
        del single_device_mesh
        model, cfg = shared_tiny_model("default")
        cfg_scale = 5.0
        num_observations, group_size = 2, 2
        observation = _model.Observation.from_dict(
            {
                "observation_video": jax.random.uniform(
                    jax.random.key(0),
                    (num_observations, 3, 1, cfg.pixel_height, cfg.pixel_width),
                    minval=-1.0,
                    maxval=1.0,
                ),
                "text_embeddings": jax.random.normal(
                    jax.random.key(1), (num_observations, cfg.text_seq_len, cfg.text_dim)
                ),
                "text_embeddings_mask": jnp.ones((num_observations, cfg.text_seq_len), dtype=jnp.bool_),
                "negative_text_embeddings": jnp.zeros((num_observations, cfg.text_seq_len, cfg.text_dim)),
                "negative_text_embeddings_mask": jnp.ones((num_observations, cfg.text_seq_len), dtype=jnp.bool_),
                "state": jnp.zeros((num_observations, 16)),
            }
        )
        grouped = jax.tree.map(lambda leaf: jnp.repeat(leaf, group_size, axis=0), observation)
        kwargs = {
            "rng": jax.random.key(42),
            "classifier_free_guidance_scale": cfg_scale,
            "num_inference_steps_override": 2,
            "cache_observation_conditioning": True,
            "identical_observation_group_size": group_size,
        }
        serving_cache = model.prepare_serving_cache(observation, classifier_free_guidance_scale=cfg_scale)

        from_serving_cache = model.generate_future_latents(grouped, serving_cache=serving_cache, **kwargs)
        per_group = model.generate_future_latents(grouped, **kwargs)

        np.testing.assert_allclose(from_serving_cache, per_group, rtol=2e-4, atol=2e-4)
        assert not np.allclose(from_serving_cache[0], from_serving_cache[group_size])
        with pytest.raises(ValueError, match="one group"):
            model.generate_future_latents(
                grouped, serving_cache=serving_cache, **{**kwargs, "identical_observation_group_size": 1}
            )

    @pytest.mark.parametrize("video_gripper_conditioning_mode", ["observation_token", "cross_attention"])
    def test_video_gripper_conditioning_reads_only_the_gripper_dims(
        self, monkeypatch, tiny_config_path, single_device_mesh, video_gripper_conditioning_mode
    ):
        del single_device_mesh
        model, cfg = self.build_model(
            monkeypatch,
            tiny_config_path,
            video_gripper_conditioning=True,
            video_gripper_conditioning_mode=video_gripper_conditioning_mode,
        )
        _set_nonzero_gripper_token_embed(model)
        if video_gripper_conditioning_mode == "cross_attention":
            assert model.backbone.proprio_token_embed is None
            assert model.backbone.proprio_encoder.kernel.value.shape[0] == 2
        else:
            assert model.backbone.proprio_encoder is None
            assert model.backbone.proprio_token_embed.kernel.value.shape[0] == 2
        state = jnp.broadcast_to(jnp.linspace(-1.0, 1.0, 16), (2, 16))
        batch = {
            "observation_video": jnp.zeros((2, 3, 1, cfg.pixel_height, cfg.pixel_width)),
            "prediction_video": jnp.zeros((2, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width)),
            "text_embeddings": jnp.ones((2, cfg.text_seq_len, cfg.text_dim)),
            "text_embeddings_mask": jnp.ones((2, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((2, cfg.action_horizon, cfg.action_dim)),
            "state": state,
        }
        kwargs = {"rng": jax.random.key(42), "max_videos": 2, "num_inference_steps_override": 2}

        # GPU matmuls default to TF32, whose rounding can swallow the single gripper token's effect.
        with jax.default_matmul_precision("highest"):
            reference = model.generate_latents(batch, **kwargs).predicted
            other_arm_state = model.generate_latents({**batch, "state": state.at[:, :14].set(0.5)}, **kwargs).predicted
            other_gripper_state = model.generate_latents(
                {**batch, "state": state.at[:, 14:].set(0.5)}, **kwargs
            ).predicted

        np.testing.assert_array_equal(other_arm_state, reference)
        assert not np.allclose(other_gripper_state, reference)
        with pytest.raises(ValueError, match="must carry `state`"):
            model.generate_latents({key: value for key, value in batch.items() if key != "state"}, **kwargs)

    def _capture_cfg_text_mask(
        self,
        monkeypatch,
        model,
        cfg,
        batch_size,
        prompt_mask,
        *,
        negative_mask=None,
    ):
        """Run one CFG generation step, returning the doubled mask the backbone saw."""

        captured_text_masks = []

        def capture_text_mask(
            backbone,
            xt,
            timestep,
            observation_latents,
            actions,
            text_embeddings,
            step_text_mask,
            proprio,
            video_action_eligibility_mask,
            classifier_free_guidance_scale=0.0,
            zero_action_guidance_scale=0.0,
            *,
            classifier_free_guidance_rescale=0.0,
            sigma=None,
            video_action_token_mask=None,
            observation_cache=None,
            identical_observation_group_size=1,
            latent_text=None,
            observation_key_keep=None,
            video_key_keep=None,
        ):
            del (
                backbone,
                classifier_free_guidance_rescale,
                sigma,
                timestep,
                observation_latents,
                actions,
                text_embeddings,
                proprio,
                video_action_eligibility_mask,
                classifier_free_guidance_scale,
                zero_action_guidance_scale,
                video_action_token_mask,
                observation_cache,
                identical_observation_group_size,
                latent_text,
                observation_key_keep,
                video_key_keep,
            )
            captured_text_masks.append(step_text_mask)
            half = xt.shape[0] // 2
            return jnp.zeros_like(xt[:half])

        monkeypatch.setattr(_video_sampling, "_predict_video_velocity", capture_text_mask)
        batch = {
            "observation_video": jnp.zeros(
                (batch_size, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "prediction_video": jnp.zeros(
                (batch_size, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((batch_size, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": prompt_mask,
            "actions": jnp.zeros((batch_size, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        }
        if negative_mask is not None:
            batch["negative_text_embeddings"] = jnp.zeros(
                (batch_size, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32
            )
            batch["negative_text_embeddings_mask"] = negative_mask
        model.generate_latents(
            batch,
            rng=jax.random.key(2),
            max_videos=batch_size,
            num_inference_steps_override=1,
        )
        assert len(captured_text_masks) == 1
        return np.asarray(captured_text_masks[0])

    def test_generate_latents_cfg_masks_uncond_half_with_uncond_mask(
        self, monkeypatch, tiny_config_path, tmp_path, single_device_mesh
    ):
        """Under CFG the unconditional half must carry the uncond embedding's own mask.

        The uncond (empty-prompt) encoding is dense across the whole context window,
        while a real prompt's tail is zero padding. Reusing the prompt mask for the
        uncond half hides real uncond tokens according to an unrelated prompt's
        length, corrupting `v_uncond` — and CFG then amplifies that error by the
        guidance scale.
        """
        del single_device_mesh
        batch_size = 2
        uncond_path = self.write_uncond_embeddings(tmp_path, 8, 64, mask=np.ones(8, dtype=bool))
        model, cfg = self.build_model(
            monkeypatch,
            tiny_config_path,
            uncond_text_embeddings_path=uncond_path,
            classifier_free_guidance_scale=2.0,
        )
        # A short prompt: only the first three positions are valid.
        prompt_mask = jnp.tile(
            jnp.arange(cfg.text_seq_len) < 3,
            (batch_size, 1),
        )

        captured = self._capture_cfg_text_mask(monkeypatch, model, cfg, batch_size, prompt_mask)

        assert captured.shape == (batch_size * 2, cfg.text_seq_len)
        np.testing.assert_array_equal(captured[:batch_size], np.asarray(prompt_mask))
        np.testing.assert_array_equal(captured[batch_size:], np.ones((batch_size, cfg.text_seq_len), dtype=bool))

    def test_generate_latents_cfg_requires_uncond_mask(
        self, monkeypatch, tiny_config_path, tmp_path, single_device_mesh
    ):
        del single_device_mesh
        batch_size = 2
        uncond_path = self.write_uncond_embeddings(tmp_path, 8, 64)
        model, cfg = self.build_model(
            monkeypatch,
            tiny_config_path,
            uncond_text_embeddings_path=uncond_path,
            classifier_free_guidance_scale=2.0,
        )
        prompt_mask = jnp.tile(jnp.arange(cfg.text_seq_len) < 3, (batch_size, 1))

        with pytest.raises(FileNotFoundError, match=r"uncond\.mask\.npy"):
            self._capture_cfg_text_mask(monkeypatch, model, cfg, batch_size, prompt_mask)

    def _capture_latent_text(self, monkeypatch, model, cfg, batch_size, latent_text_entries):
        """Run one CFG generation step with `latent_text_entries` in the batch; return the `latent_text` seen."""
        captured = []

        def capture(*args, classifier_free_guidance_scale=0.0, latent_text=None, **kwargs):
            del kwargs
            captured.append(latent_text)
            xt = args[1]
            num_guidance_branches = 1 + int(classifier_free_guidance_scale > 0.0)
            return jnp.zeros_like(xt[: xt.shape[0] // num_guidance_branches])

        monkeypatch.setattr(_video_sampling, "_predict_video_velocity", capture)
        batch = {
            "observation_video": jnp.zeros(
                (batch_size, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "prediction_video": jnp.zeros(
                (batch_size, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((batch_size, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((batch_size, cfg.text_seq_len), dtype=bool),
            "actions": jnp.zeros((batch_size, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
            **latent_text_entries,
        }
        model.generate_latents(batch, rng=jax.random.key(2), max_videos=batch_size, num_inference_steps_override=1)
        assert len(captured) == 1
        return captured[0]

    def test_generate_latents_conditions_each_latent_on_its_prompt(
        self, monkeypatch, tiny_config_path, tmp_path, single_device_mesh
    ):
        """The guided branch reads each latent's own prompt; the unconditional branch gives every latent the
        negative prompt in slot 0, as a dropped prompt does in training. Without per-latent prompts no
        `latent_text` reaches the backbone, and the two per-latent keys must come together."""
        del single_device_mesh
        batch_size = 2
        negative_mask = np.arange(8) < 5
        uncond_path = self.write_uncond_embeddings(tmp_path, 8, 64, mask=negative_mask)
        model, cfg = self.build_model(
            monkeypatch,
            tiny_config_path,
            uncond_text_embeddings_path=uncond_path,
            classifier_free_guidance_scale=2.0,
        )
        num_slots = 3
        latent_text_masks = jax.random.bernoulli(jax.random.key(0), 0.5, (batch_size, num_slots, cfg.text_seq_len))
        latent_text_slots = jnp.asarray([[0, 0, 1, 2, 2], [0, 1, 1, 1, 1]], dtype=jnp.int32)

        latent_text = self._capture_latent_text(
            monkeypatch,
            model,
            cfg,
            batch_size,
            {"latent_text_masks": latent_text_masks, "latent_text_slots": latent_text_slots},
        )

        assert latent_text.per_sample
        masks = np.asarray(latent_text.masks)
        slots = np.asarray(latent_text.latent_slots)
        assert masks.shape == (2 * batch_size, num_slots, cfg.text_seq_len)
        np.testing.assert_array_equal(masks[:batch_size], np.asarray(latent_text_masks))
        np.testing.assert_array_equal(masks[batch_size:, 0], np.tile(negative_mask, (batch_size, 1)))
        assert not masks[batch_size:, 1:].any()
        np.testing.assert_array_equal(slots[:batch_size], np.asarray(latent_text_slots))
        assert not slots[batch_size:].any()

        assert self._capture_latent_text(monkeypatch, model, cfg, batch_size, {}) is None
        with pytest.raises(ValueError, match="must be provided together"):
            self._capture_latent_text(
                monkeypatch, model, cfg, batch_size, {"latent_text_slots": jnp.zeros((batch_size, 5), dtype=jnp.int32)}
            )

    def test_generate_latents_rejects_missing_prompt_mask(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        batch_size = 2
        model, cfg = self.build_model(
            monkeypatch,
            tiny_config_path,
            classifier_free_guidance_scale=2.0,
        )
        negative_mask = jnp.tile(jnp.arange(cfg.text_seq_len) < 3, (batch_size, 1))

        with pytest.raises(ValueError, match=r"text_embeddings_mask.*non-None"):
            self._capture_cfg_text_mask(
                monkeypatch,
                model,
                cfg,
                batch_size,
                None,
                negative_mask=negative_mask,
            )

    def test_latents_to_videos_uint8_shape(self, shared_tiny_model):
        model, cfg = shared_tiny_model("default")
        latents = jnp.zeros((1, cfg.latent_channels, 1, cfg.pixel_height // 8, cfg.pixel_width // 8), dtype=jnp.float32)
        obs_video = jnp.zeros((1, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32)
        videos = model.latents_to_videos_uint8(latents, obs_video=obs_video)
        assert isinstance(videos, list)
        assert len(videos) == 1
        vid = videos[0]
        assert vid.dtype == np.uint8
        assert vid.ndim == 5
        assert vid.shape[0] == 1
        assert vid.shape[2] == cfg.pixel_height
        assert vid.shape[3] == cfg.pixel_width
        assert vid.shape[4] == 3

    def test_compute_value_readout_token_path(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("default")
        b = 2
        obs = _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((b, 4), dtype=jnp.float32),
            text_embeddings=jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
        )
        action = jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32)
        val = model.compute_value(obs, action=action)
        # Single (non-ensemble) regression head → exactly one scalar per sample.
        assert val.shape == (b,)


# -----------------------------------------------------------------------------
# Generation from stored video latents
# -----------------------------------------------------------------------------


class TestStoredVideoLatents(TinyJointModelBuilder):
    """Generation from precomputed prediction latents, as latent-queue bundles carry them."""

    def _stored_video_latents_generate_batch(self, cfg, *, video_latents, b):
        return {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "video_latents": video_latents,
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        }

    def test_generate_latents_accepts_stored_video_latents(self, shared_tiny_model, single_device_mesh):
        """`video_latents` in the batch (in place of `prediction_video`) must produce the same
        `predicted` latents as VAE-encoding `prediction_video` on-device: at
        `classifier_free_guidance_scale=0.0` (the default), `gt_latents` only seeds the sampler's
        noise SHAPE — its values never reach the backbone forward — so matching shapes under an
        identical rng give bit-identical predictions regardless of which branch supplied them.
        `out.gt` must equal the stored latents verbatim.

        Uses non-zero, arbitrary `video_latents` rather than deriving them from
        the VAE encode: the fake VAE's `encode()` always returns zeros regardless
        of input (see `install_fake_vae`), so a store-derived latent would make this parity
        check trivially true even if the stored-latents branch silently dropped or mis-scaled the
        caller's values.
        """
        del single_device_mesh
        model, cfg = shared_tiny_model("stored_latents")
        b = 2
        t_lat = cfg.pred_num_frames // cfg.vae_temporal_downsample_factor
        h_lat = cfg.pixel_height // 8
        w_lat = cfg.pixel_width // 8
        video_latents = jax.random.normal(
            jax.random.key(7), (b, cfg.latent_channels, t_lat, h_lat, w_lat), dtype=jnp.float32
        )
        stored_batch = self._stored_video_latents_generate_batch(cfg, video_latents=video_latents, b=b)
        raw_batch = dict(stored_batch)
        del raw_batch["video_latents"]
        raw_batch["prediction_video"] = jnp.zeros(
            (b, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
        )

        stored_out = model.generate_latents(stored_batch, rng=jax.random.key(2), max_videos=b)
        raw_out = model.generate_latents(raw_batch, rng=jax.random.key(2), max_videos=b)

        np.testing.assert_array_equal(np.asarray(stored_out.predicted), np.asarray(raw_out.predicted))
        np.testing.assert_array_equal(np.asarray(stored_out.gt), np.asarray(video_latents))

    def test_generate_latents_requires_prediction_video_or_video_latents(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("stored_latents")
        b = 1
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        }
        with pytest.raises(KeyError, match="video_latents") as exc_info:
            model.generate_latents(batch, rng=jax.random.key(0), max_videos=b)
        assert "prediction_video" in str(exc_info.value)

    def test_generate_latents_stored_video_latents_require_external_video_latents(
        self, shared_tiny_model, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = shared_tiny_model("default")
        b = 1
        ds = cfg.vae_temporal_downsample_factor
        t_lat = (cfg.pred_num_frames + ds - 1) // ds
        h_lat = cfg.pixel_height // 8
        w_lat = cfg.pixel_width // 8
        video_latents = jnp.zeros((b, cfg.latent_channels, t_lat, h_lat, w_lat), dtype=jnp.float32)
        batch = self._stored_video_latents_generate_batch(cfg, video_latents=video_latents, b=b)

        with pytest.raises(ValueError, match="external_video_latents is off"):
            model.generate_latents(batch, rng=jax.random.key(0), max_videos=b)

    def test_generate_latents_stored_video_latents_wrong_frame_count_raises(
        self, shared_tiny_model, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = shared_tiny_model("stored_latents")
        b = 1
        h_lat = cfg.pixel_height // 8
        w_lat = cfg.pixel_width // 8
        t_lat_correct = cfg.pred_num_frames // cfg.vae_temporal_downsample_factor
        video_latents = jnp.zeros((b, cfg.latent_channels, t_lat_correct + 1, h_lat, w_lat), dtype=jnp.float32)
        batch = self._stored_video_latents_generate_batch(cfg, video_latents=video_latents, b=b)

        with pytest.raises(ValueError, match="pred_num_frames"):
            model.generate_latents(batch, rng=jax.random.key(0), max_videos=b)


# -----------------------------------------------------------------------------
# Shared training transitions
# -----------------------------------------------------------------------------


def make_tiny_transition(cfg, *, b: int = 2):
    """A zero-filled training transition for the tiny joint model, with the RL next state s' as one frame."""
    from optimist.models.model import Observation
    from optimist.value_functions.base_value_functions import Transition

    obs = Observation(
        images={},
        image_masks={},
        state=jnp.zeros((b, 4), dtype=jnp.float32),
        text_embeddings=jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
        text_embeddings_mask=jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
    )
    return Transition(
        observation=obs,
        action=jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        reward=jnp.zeros((b,), dtype=jnp.float32),
        next_observation=None,
        next_action=jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        mc_return=jnp.zeros((b,), dtype=jnp.float32),
        termination=jnp.zeros((b,), dtype=jnp.bool_),
        truncation=jnp.zeros((b,), dtype=jnp.bool_),
        observation_video=jnp.zeros((b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32),
        prediction_video=jnp.zeros((b, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32),
        image_is_pad=jnp.zeros((b, cfg.pred_num_frames), dtype=jnp.bool_),
        next_observation_video=jnp.zeros((b, 3, 1, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32),
    )


def make_rl_transition(cfg, *, b: int = 2):
    """`make_tiny_transition` with a next observation and an s' video of `obs_num_frames` frames."""
    from optimist.models.model import Observation

    next_observation = Observation(
        images={},
        image_masks={},
        state=jnp.zeros((b, 4), dtype=jnp.float32),
        text_embeddings=jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
        text_embeddings_mask=jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
    )
    return make_tiny_transition(cfg, b=b).replace(
        next_observation=next_observation,
        next_observation_video=jnp.zeros(
            (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
        ),
    )


def _uniform_chunk_offsets(prediction_video_offsets: tuple[float, ...], ds: int) -> tuple[tuple[float, ...], ...]:
    """Offsets covered by each latent when the grid is encoded in consecutive `ds`-frame chunks."""
    return tuple(
        tuple(prediction_video_offsets[position] for position in chunk)
        for chunk in _descriptors.uniform_chunk_positions(len(prediction_video_offsets), ds)
    )


def _eligibility_mask_from_durations(durations_seconds, *, prediction_video_offsets, ds, patch_t, h_patch, w_patch):
    """The eligibility mask for per-sample windows on a grid encoded in consecutive `ds`-frame chunks."""
    return _joint_latents.video_action_eligibility_mask(
        durations_seconds,
        covered_offsets_per_latent=_uniform_chunk_offsets(prediction_video_offsets, ds),
        patch_t=patch_t,
        h_patch=h_patch,
        w_patch=w_patch,
    )


# -----------------------------------------------------------------------------
# Video → action attention eligibility
# -----------------------------------------------------------------------------


class TestVideoActionEligibilityMask:
    """Unit tests for `latents.video_action_eligibility_mask` on a uniformly chunked grid.

    Cover boundary inclusivity, fps-driven per-sample variation, the promotion of
    eligible raw frames to the latent chunks covering them, spatial broadcasting
    (eligibility constant over h_patch * w_patch within a temporal slot), and
    sparse descriptor coverage.
    """

    def _fn(self):
        def build_mask(
            fps, *, prediction_video_offsets, action_horizon, vae_temporal_downsample_factor, patch_t, h_patch, w_patch
        ):
            return _eligibility_mask_from_durations(
                jnp.float32(action_horizon) / fps.astype(jnp.float32),
                prediction_video_offsets=prediction_video_offsets,
                ds=vae_temporal_downsample_factor,
                patch_t=patch_t,
                h_patch=h_patch,
                w_patch=w_patch,
            )

        return build_mask

    def test_sparse_covered_offsets_use_the_earliest_covered_offset(self):
        # 0.5 s sits exactly on the latent's first offset; the boundary is inclusive.
        mask = _joint_latents.video_action_eligibility_mask(
            jnp.array([0.5, 0.25], dtype=jnp.float32),
            covered_offsets_per_latent=((0.5, 1.0, 1.5, 2.0),),
            patch_t=1,
            h_patch=1,
            w_patch=2,
        )
        np.testing.assert_array_equal(np.asarray(mask), np.array([[1.0, 1.0], [0.0, 0.0]]))

    def test_explicit_durations_select_zero_two_or_six_latents(self):
        mask = _eligibility_mask_from_durations(
            jnp.array([0.0, 1.0, 3.0], dtype=jnp.float32),
            prediction_video_offsets=tuple((i + 1) / 8 for i in range(24)),
            ds=4,
            patch_t=1,
            h_patch=1,
            w_patch=1,
        )
        np.testing.assert_array_equal(
            np.asarray(mask),
            np.array(
                [
                    [0, 0, 0, 0, 0, 0],
                    [1, 1, 0, 0, 0, 0],
                    [1, 1, 1, 1, 1, 1],
                ],
                dtype=np.float32,
            ),
        )

    def test_four_latent_offsets_align_three_quarter_second_conditioning(self):
        mask = _eligibility_mask_from_durations(
            jnp.array([0.0, 0.75, 3.0], dtype=jnp.float32),
            prediction_video_offsets=tuple((i + 1) * 3.0 / 16 for i in range(16)),
            ds=4,
            patch_t=1,
            h_patch=1,
            w_patch=1,
        )
        np.testing.assert_array_equal(
            np.asarray(mask),
            np.array(
                [
                    [0, 0, 0, 0],
                    [1, 0, 0, 0],
                    [1, 1, 1, 1],
                ],
                dtype=np.float32,
            ),
        )

    def test_per_sample_variation_in_batch(self):
        # action_horizon=30 over offsets [0.5, 1.0, ..., 4.5] encoded in 4-frame chunks (3 latents):
        #   fps=12  -> 2.5 s window, offsets up to 2.5 s (raw[4] starts latent 1) -> latents 0 and 1.
        #   fps=30  -> 1.0 s window, offsets 0.5 and 1.0 sit in latent 0 -> latent 0 only.
        #   fps=60  -> 0.5 s window equals the first offset; the boundary is inclusive -> latent 0.
        #   fps=120 -> 0.25 s window precedes every offset -> nothing eligible.
        offsets = tuple(round((i + 1) / 2.0, 4) for i in range(9))
        mask = self._fn()(
            jnp.array([12.0, 30.0, 60.0, 120.0], dtype=jnp.float32),
            prediction_video_offsets=offsets,
            action_horizon=30,
            vae_temporal_downsample_factor=4,
            patch_t=1,
            h_patch=1,
            w_patch=1,
        )
        assert mask.dtype == jnp.float32
        np.testing.assert_array_equal(
            np.asarray(mask),
            np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        )

    def test_spatial_broadcast(self):
        # Eligibility is constant within a temporal slot: each latent's flag repeats over its H*W tokens.
        offsets = tuple(round((i + 1) / 2.0, 4) for i in range(9))
        h_patch, w_patch = 3, 5
        mask = self._fn()(
            jnp.array([30.0], dtype=jnp.float32),
            prediction_video_offsets=offsets,
            action_horizon=30,
            vae_temporal_downsample_factor=4,
            patch_t=1,
            h_patch=h_patch,
            w_patch=w_patch,
        )
        assert mask.shape == (1, 3 * h_patch * w_patch)
        np.testing.assert_array_equal(
            np.asarray(mask[0]).reshape(3, h_patch * w_patch),
            np.repeat(np.array([[1.0], [0.0], [0.0]]), h_patch * w_patch, axis=1),
        )


class TestVideoConditioningActionSequence:
    """Video conditioned on a separate action sequence longer than the policy chunk.

    The single backbone carries the sequence on its action stream as one readout-free candidate.
    Duration mixtures pick a prefix of it per sample, and generation honors a requested duration.
    """

    def _build(self, monkeypatch, tiny_config_path, **overrides):
        return TinyJointModelBuilder().build_model(monkeypatch, tiny_config_path, **overrides)

    def _mixed_duration_batch(self, cfg, batch_size, fps=8.0):
        return {
            "observation_video": jnp.zeros(
                (batch_size, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "prediction_video": jnp.zeros(
                (batch_size, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((batch_size, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((batch_size, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((batch_size, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
            "video_conditioning_actions": jnp.arange(
                batch_size * cfg.video_conditioning_action_horizon * cfg.action_dim, dtype=jnp.float32
            ).reshape(batch_size, cfg.video_conditioning_action_horizon, cfg.action_dim),
            "fps": jnp.full((batch_size,), fps, dtype=jnp.float32),
        }

    def _capture_backbone_inputs(self, monkeypatch):
        """Record the actions and masks each denoising step hands the backbone."""
        captured: list[dict] = []

        def capture(
            backbone,
            xt,
            timestep,
            observation_latents,
            actions,
            text_embeddings,
            text_mask,
            proprio,
            video_action_eligibility_mask,
            classifier_free_guidance_scale=0.0,
            zero_action_guidance_scale=0.0,
            *,
            classifier_free_guidance_rescale=0.0,
            sigma=None,
            video_action_token_mask=None,
            observation_cache=None,
            identical_observation_group_size=1,
            latent_text=None,
            observation_key_keep=None,
            video_key_keep=None,
        ):
            num_guidance_branches = (
                1 + int(classifier_free_guidance_scale > 0.0) + int(zero_action_guidance_scale > 0.0)
            )
            del (
                backbone,
                classifier_free_guidance_rescale,
                sigma,
                timestep,
                observation_latents,
                text_embeddings,
                text_mask,
                proprio,
                classifier_free_guidance_scale,
                zero_action_guidance_scale,
                observation_cache,
                identical_observation_group_size,
                latent_text,
                observation_key_keep,
                video_key_keep,
            )
            captured.append(
                {
                    "actions": actions,
                    "eligibility_mask": video_action_eligibility_mask,
                    "token_mask": video_action_token_mask,
                }
            )
            return jnp.zeros_like(xt[: xt.shape[0] // num_guidance_branches])

        monkeypatch.setattr(_video_sampling, "_predict_video_velocity", capture)
        return captured

    def test_zero_action_guidance_adds_a_full_zero_action_branch_to_text_cfg_for_no_action_generation(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **mixed_duration_kwargs(),
            classifier_free_guidance_scale=5.0,
        )
        captured = self._capture_backbone_inputs(monkeypatch)
        batch_size = 2
        batch = self._mixed_duration_batch(cfg, batch_size)
        batch["negative_text_embeddings"] = jnp.zeros_like(batch["text_embeddings"])
        batch["negative_text_embeddings_mask"] = jnp.ones_like(batch["text_embeddings_mask"])

        model.generate_latents(
            batch,
            rng=jax.random.key(2),
            max_videos=batch_size,
            num_inference_steps_override=1,
            action_conditioning_duration_seconds=0.0,
            zero_action_guidance_scale=1.5,
        )

        # Branches are stacked `[conditional | unconditional | zero-action]` along the batch axis.
        actions = np.asarray(captured[0]["actions"])
        assert actions.shape[0] == batch_size * 3
        conditional_actions, unconditional_actions, zero_actions = np.split(actions, 3)
        conditional_token_mask, unconditional_token_mask, zero_action_token_mask = np.split(
            np.asarray(captured[0]["token_mask"]), 3
        )
        conditional_eligibility, unconditional_eligibility, zero_action_eligibility = np.split(
            np.asarray(captured[0]["eligibility_mask"]), 3
        )
        np.testing.assert_array_equal(conditional_actions, np.asarray(batch["video_conditioning_actions"])[:, None])
        np.testing.assert_array_equal(unconditional_actions, conditional_actions)
        np.testing.assert_array_equal(zero_actions, np.zeros_like(zero_actions))
        assert not conditional_token_mask.any()
        assert not unconditional_token_mask.any()
        assert zero_action_token_mask.all()
        assert not conditional_eligibility.any()
        assert not unconditional_eligibility.any()
        np.testing.assert_array_equal(zero_action_eligibility, np.ones_like(zero_action_eligibility))

    def test_zero_action_guidance_rejects_action_conditioned_generation(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("mixed_duration")

        with pytest.raises(ValueError, match=r"only valid.*action_conditioning_duration_seconds=0\.0"):
            model.generate_latents(
                self._mixed_duration_batch(cfg, 2),
                rng=jax.random.key(2),
                max_videos=2,
                action_conditioning_duration_seconds=0.5,
                zero_action_guidance_scale=1.0,
            )

    def test_training_video_loss_metrics_are_split_by_action_conditioning_duration(
        self, monkeypatch, shared_tiny_model, single_device_mesh
    ):
        del single_device_mesh
        shared_model, cfg = shared_tiny_model("mixed_duration")
        model = nnx.clone(shared_model)
        transition = make_tiny_transition(cfg, b=4)
        per_sample_video_loss = jnp.asarray([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32)

        def fixed_video_branch(_model, rng, transition, inputs, **kwargs):
            del transition, inputs, kwargs
            return _losses._VideoBranchOutput(
                rng=rng,
                per_sample_video_loss=per_sample_video_loss,
                video_loss=jnp.mean(per_sample_video_loss),
                conditioning_durations_seconds=jnp.asarray([0.0, 0.5, 1.0, 0.0], dtype=jnp.float32),
                backbone_output=None,
            )

        monkeypatch.setattr(_losses, "_run_video_branch", fixed_video_branch)

        _, info = model.compute_loss(transition, train=True, rng=jax.random.key(2))

        np.testing.assert_allclose(info["video/loss_action_conditioning_0s"], 4.5)
        np.testing.assert_allclose(info["video/loss_action_conditioning_0_5s"], 2.0)
        np.testing.assert_allclose(info["video/loss_action_conditioning_1s"], 4.0)

    @pytest.mark.parametrize(
        ("duration", "expected_valid_tokens", "expected_eligible_fraction"),
        [(None, 8, 1.0), (0.5, 4, 0.5), (0.0, 0, 0.0)],
    )
    def test_generate_latents_honors_action_conditioning_duration(
        self,
        monkeypatch,
        shared_tiny_model,
        single_device_mesh,
        duration,
        expected_valid_tokens,
        expected_eligible_fraction,
    ):
        """The requested duration decides how much of the plan the video may attend to.

        It sets both how many action tokens survive and how far into the video their influence
        reaches. `None` means the longest duration the model trained on (1.0 s), which is also what
        `compute_loss(train=False)` uses; 0.0 hides the actions entirely. Whatever the duration, the
        whole video-conditioning sequence reaches the backbone as one readout-free candidate, not the
        policy chunk.
        """
        del single_device_mesh
        model, cfg = shared_tiny_model("mixed_duration")
        assert model.backbone.candidate_action_token_layout == "actions"
        assert model.backbone.action_horizon == cfg.video_conditioning_action_horizon
        assert model.backbone.readout_token is None
        assert model.backbone.action_token_embed is None
        assert model.backbone.main_backbone_action_token_embed is not None
        captured = self._capture_backbone_inputs(monkeypatch)
        batch_size = 2
        batch = self._mixed_duration_batch(cfg, batch_size)

        model.generate_latents(
            batch,
            rng=jax.random.key(2),
            max_videos=batch_size,
            num_inference_steps_override=1,
            action_conditioning_duration_seconds=duration,
        )

        assert len(captured) == 1
        np.testing.assert_array_equal(
            np.asarray(captured[0]["actions"]), np.asarray(batch["video_conditioning_actions"])[:, None]
        )
        token_mask = np.asarray(captured[0]["token_mask"])
        assert token_mask.shape == (batch_size, cfg.video_conditioning_action_horizon)
        np.testing.assert_array_equal(token_mask.sum(axis=1), np.full((batch_size,), expected_valid_tokens))
        # The kept tokens are the leading ones, matching the prefix of the action window.
        assert bool(token_mask[:, :expected_valid_tokens].all())
        eligibility = np.asarray(captured[0]["eligibility_mask"])
        np.testing.assert_allclose(eligibility.mean(axis=1), expected_eligible_fraction)

    def test_generate_latents_eligibility_follows_the_descriptors_under_mixed_durations(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """Two interleaved sparse latents both start inside a 0.5 s window, so both are eligible;
        uniform `ds`-frame chunking of the same grid would mark only the first."""
        del single_device_mesh
        interleaved = (
            _descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.125, 0.375, 0.625, 0.875)), emitted_slots=(1,)),
            _descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.25, 0.5, 0.75, 1.0)), emitted_slots=(1,)),
        )
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **mixed_duration_kwargs(),
            pred_latent_descriptors=interleaved,
        )
        assert cfg.video_latent_covered_offsets == ((0.125, 0.375, 0.625, 0.875), (0.25, 0.5, 0.75, 1.0))
        captured = self._capture_backbone_inputs(monkeypatch)

        model.generate_latents(
            self._mixed_duration_batch(cfg, 2),
            rng=jax.random.key(2),
            max_videos=2,
            num_inference_steps_override=1,
            action_conditioning_duration_seconds=0.5,
        )

        eligibility = np.asarray(captured[0]["eligibility_mask"])
        np.testing.assert_allclose(eligibility.mean(axis=1), 1.0)

    def test_generate_latents_eligibility_follows_the_frame_rate(
        self, monkeypatch, shared_tiny_model, single_device_mesh
    ):
        """A faster dataset packs the same action tokens into less time, and eligibility shrinks.

        The conditioning window is a fixed number of dataset frames. At twice the training frame
        rate the whole window describes only the first half of the video, so the back half must not
        be marked as covered even though every action token is supplied.
        """
        del single_device_mesh
        model, cfg = shared_tiny_model("mixed_duration")
        captured = self._capture_backbone_inputs(monkeypatch)
        batch_size = 2

        model.generate_latents(
            self._mixed_duration_batch(cfg, batch_size, fps=16.0),
            rng=jax.random.key(2),
            max_videos=batch_size,
            num_inference_steps_override=1,
            action_conditioning_duration_seconds=1.0,
        )

        token_mask = np.asarray(captured[0]["token_mask"])
        np.testing.assert_array_equal(
            token_mask.sum(axis=1), np.full((batch_size,), cfg.video_conditioning_action_horizon)
        )
        eligibility = np.asarray(captured[0]["eligibility_mask"])
        np.testing.assert_allclose(eligibility.mean(axis=1), 0.5)

    def test_generate_latents_requires_the_video_conditioning_actions(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("mixed_duration")
        batch = self._mixed_duration_batch(cfg, 2)
        del batch["video_conditioning_actions"]

        with pytest.raises(KeyError, match="video_conditioning_actions"):
            model.generate_latents(batch, rng=jax.random.key(2), max_videos=2)

    def test_generate_latents_rejects_a_duration_the_model_cannot_honor(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("mixed_duration")

        with pytest.raises(ValueError, match="action_conditioning_duration_seconds"):
            model.generate_latents(
                self._mixed_duration_batch(cfg, 2),
                rng=jax.random.key(2),
                max_videos=2,
                action_conditioning_duration_seconds=2.0,
            )

    def test_video_loss_runs_on_the_whole_sequence(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("mixed_duration")
        transition = make_tiny_transition(cfg, b=2).replace(
            fps=jnp.full((2,), 8.0, dtype=jnp.float32),
            video_conditioning_actions=self._mixed_duration_batch(cfg, 2)["video_conditioning_actions"],
        )

        per_sample_loss, _ = model.compute_loss(transition, train=True, rng=jax.random.key(2))

        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))

    def test_video_conditioning_sequence_rejects_the_value_loss(self, monkeypatch, tiny_config_path):
        with pytest.raises(ValueError, match="requires value_loss_weight=0"):
            self._build(monkeypatch, tiny_config_path, **{**mixed_duration_kwargs(), "value_loss_weight": 1.0})

    def test_mot_rejects_a_sequence_longer_than_the_action_chunk(self, monkeypatch, tiny_config_path):
        with pytest.raises(ValueError, match="must equal action_horizon"):
            self._build(
                monkeypatch,
                tiny_config_path,
                **{**TestJointModelMoT._shared_mot_kwargs(), **mixed_duration_kwargs()},
            )

    # ------------------------------------------------------------------
    # Action-conditioned future generation (one future per candidate chunk)
    # ------------------------------------------------------------------

    def test_visible_action_steps_scale_the_window_by_the_longest_trained_duration(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, _ = build_action_conditioned_model(monkeypatch, tiny_config_path)

        assert [model.video_action_conditioning_visible_steps(d) for d in (0.0, 0.25, 0.5, 1.0)] == [0, 2, 4, 8]
        assert model.config.video_action_conditioning_visible_steps(0.5) == 4
        with pytest.raises(ValueError, match="must lie in"):
            model.config.video_action_conditioning_visible_steps(1.01)

    def test_a_placeholder_future_equals_encoding_a_zero_future_and_needs_neither_source(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = build_action_conditioned_model(monkeypatch, tiny_config_path)
        batch = self._mixed_duration_batch(cfg, 2)
        kwargs = {
            "rng": jax.random.key(5),
            "max_videos": 2,
            "num_inference_steps_override": 2,
            "action_conditioning_duration_seconds": 0.5,
        }

        encoded_zero_future = model.generate_latents(batch, **kwargs)
        del batch["prediction_video"]
        placeholder = model.generate_latents(batch, placeholder_gt_latents=True, **kwargs)

        np.testing.assert_array_equal(np.asarray(placeholder.predicted), np.asarray(encoded_zero_future.predicted))
        assert placeholder.gt.shape == encoded_zero_future.gt.shape
        with pytest.raises(KeyError, match="prediction_video"):
            model.generate_latents(batch, **kwargs)
        batch["prediction_video"] = jnp.zeros(
            (2, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
        )
        with pytest.raises(ValueError, match="placeholder_gt_latents"):
            model.generate_latents(batch, placeholder_gt_latents=True, **kwargs)

    def test_observation_sharing_without_the_cache_encodes_once_and_matches_independent_rows(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = build_action_conditioned_model(monkeypatch, tiny_config_path)
        observation = observation_rows(cfg, 3)
        windows = candidate_windows(cfg, 3)
        generation_batch = model.serving_generation_batch(observation)
        generation_batch["video_conditioning_actions"] = windows
        generation_batch["fps"] = jnp.full((3,), 8.0, dtype=jnp.float32)
        kwargs = {
            "rng": jax.random.key(5),
            "max_videos": 3,
            "num_inference_steps_override": 2,
            "action_conditioning_duration_seconds": 0.5,
            "placeholder_gt_latents": True,
        }

        grouped = model.generate_latents(generation_batch, identical_observation_group_size=3, **kwargs)
        ungrouped = model.generate_latents(generation_batch, identical_observation_group_size=1, **kwargs)

        np.testing.assert_array_equal(np.asarray(grouped.predicted), np.asarray(ungrouped.predicted))


# -----------------------------------------------------------------------------
# Mixture-of-Transformers wiring through the optimist wrapper
# -----------------------------------------------------------------------------


class TestJointModelMoT:
    """MoT-mode wiring: backbone class selection, readout-key routing, end-to-end
    compute_loss / compute_value / generate_latents smoke, and target-EMA
    coverage of expert params.

    Same maxdiffusion environment dependency as `TinyJointModelBuilder`.
    """

    def test_the_config_predicate_for_tokens_outside_the_video_matches_the_backbone_it_builds(
        self, monkeypatch, tmp_path
    ):
        tiny_config_path = make_tiny_metadata(tmp_path, latent_channels=16)
        cases = {"value readout on the single backbone": {}, "value expert": mot_kwargs()}
        for name, kwargs in cases.items():
            model, config = TinyJointModelBuilder().build_model(monkeypatch, tiny_config_path, **kwargs)
            backbone = model.backbone
            carries_such_tokens = backbone.candidate_action_token_layout != "none" or backbone.mot_spec is not None
            assert config.places_tokens_outside_the_video == carries_such_tokens, name
            legacy_config = dataclasses.replace(
                config, token_position_convention=_joint_config.LEGACY_TOKEN_POSITION_CONVENTION
            )
            with pytest.raises(ValueError, match="token position convention"):
                _joint_model.JointVideoModel(legacy_config, 0)

    @staticmethod
    def _ladder_obs(cfg, b=2):
        return _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((b, 4), dtype=jnp.float32),
            text_embeddings=jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
        )

    @staticmethod
    def _shared_mot_kwargs(hidden_dim=32):
        """build_model overrides for a video-conditioned token-mode value expert.

        Under video_conditions_on_actions the token-mode value expert must consume the base
        backbone's shared action embedder (MoTSharedActionTokenInputSpec) rather than a private
        one, so the value expert carries a shared token input.
        """
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTSharedActionTokenInputSpec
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
                    token_inputs=(MoTSharedActionTokenInputSpec(),),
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
        return {"mot_config": mot_config, "value_function_config": vf}

    def _build(self, monkeypatch, tiny_config_path, **overrides):
        return TinyJointModelBuilder().build_model(monkeypatch, tiny_config_path, **overrides)

    def test_no_mot_backbone_has_no_experts(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh

        model, _ = self._build(monkeypatch, tiny_config_path)
        assert model.backbone.mot_experts is None
        assert model.backbone.readout_token is not None
        assert model.value_function is not None

    def test_mot_compute_loss_runs(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("value_expert")
        transition = make_tiny_transition(cfg)
        per_sample_loss, info = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "video/loss" in info
        assert "joint/total_loss" in info

    def test_mot_partial_depth_compute_loss_runs(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, **mot_kwargs(num_layers=1))
        transition = make_tiny_transition(cfg)
        per_sample_loss, _ = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        assert len(model.backbone.mot_experts[0].layers) == 1
        assert model.backbone.num_layers == 2
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))

    def test_mot_partial_depth_exceeding_backbone_depth_is_rejected(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        with pytest.raises(ValueError, match="exceeds the backbone depth"):
            self._build(monkeypatch, tiny_config_path, **mot_kwargs(num_layers=3))

    @staticmethod
    def _mc_vf_for_mot(hidden_dim=32):
        from optimist.value_functions.heads import RegressionHeadConfig
        from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
        from optimist.value_functions.value_function import MCValueFunctionConfig

        return MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(
                feature_dim=hidden_dim, action_horizon=4, action_conditioned=True
            ),
            head_config=RegressionHeadConfig(),
        )

    def test_mot_value_plus_flow_cotrain_compute_loss_runs(self, monkeypatch, tiny_config_path, single_device_mesh):
        """A value expert and a flow-BC action expert co-trained with no video loss: the flow folds into the
        value forward, and the value loss, flow loss and fusion canary all come through."""
        del single_device_mesh
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec
        from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
        from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

        hidden = 32
        value = MoTExpertSpec(name="value", hidden_dim=hidden, ffn_dim=2 * hidden)
        flow = MoTExpertSpec(
            name="flow",
            hidden_dim=hidden,
            ffn_dim=2 * hidden,
            token_inputs=(MoTNoisedActionTokenInputSpec(),),
            readouts=(),
            velocity_heads=(MoTVelocityHeadSpec(),),
            modulation="adaln",
            timestep_conditioning=MoTTimestepConditioningSpec(freq_dim=32),
        )
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            mot_config=MoTSpec(experts=(value, flow)),
            predict_actions=True,
            value_function_config=self._mc_vf_for_mot(hidden),
            video_loss_weight=0.0,
            mask_padded_actions=False,
        )
        transition = make_rl_transition(cfg, b=2)
        per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(4))
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "value/loss" in info
        assert "flow/loss" in info
        assert "flow/fusion_canary" in info
        assert jnp.isfinite(info["flow/fusion_canary"])

    def test_mot_value_plus_partial_depth_flow_cotrain_compute_loss_runs(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """A full-depth value expert and K=1 flow expert co-train in one MoT forward."""
        del single_device_mesh

        hidden = 32
        kwargs = mot_kwargs(hidden)
        (value,) = kwargs["mot_config"].experts
        (flow,) = flow_mot_kwargs(hidden, num_layers=1)["mot_config"].experts
        kwargs.update(
            mot_config=dataclasses.replace(kwargs["mot_config"], experts=(value, flow)),
            predict_actions=True,
            value_function_config=self._mc_vf_for_mot(hidden),
            video_loss_weight=0.0,
            mask_padded_actions=False,
        )
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **kwargs,
        )
        transition = make_rl_transition(cfg, b=2)
        per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(4))
        assert len(model.backbone.mot_experts[0].layers) == 2
        assert len(model.backbone.mot_experts[1].layers) == 1
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "value/loss" in info
        assert "flow/loss" in info

    # --- expert_video_conditioning ladder (model forward) ------------------------

    def test_expert_video_conditioning_none_never_samples_tmax_noise(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """Mode 'none' (the default) draws no extra RNG: the tmax-noise sampler, the only
        mode-dependent RNG draw, never fires in compute_loss or compute_value, so 'none' reaches the
        shared value-arm rng split with the pre-ladder stream."""
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, video_loss_weight=0.0, **mot_kwargs())
        assert cfg.expert_video_conditioning == "none"
        noise_calls: list[int] = []
        original_sampler = model.sample_tmax_noise_latents

        def _spy(rng, obs_latents):
            noise_calls.append(1)
            return original_sampler(rng, obs_latents)

        monkeypatch.setattr(model, "sample_tmax_noise_latents", _spy)

        loss, info = model.compute_loss(make_tiny_transition(cfg), train=False, rng=jax.random.key(7))
        action = jnp.zeros((2, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32)
        value = model.compute_value(self._ladder_obs(cfg), action=action)

        assert not noise_calls
        assert jnp.all(jnp.isfinite(loss))
        assert "value/loss" in info
        assert jnp.all(jnp.isfinite(value))

    def test_expert_video_conditioning_noise_tmax_compute_loss(self, monkeypatch, tiny_config_path, single_device_mesh):
        """noise_tmax samples the video slot model-side; distinct rng gives distinct conditioning."""
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, **ladder_kwargs("noise_tmax"))
        sampled: list[jnp.ndarray] = []
        original_sampler = model.sample_tmax_noise_latents

        def _spy(rng, obs_latents):
            out = original_sampler(rng, obs_latents)
            sampled.append(out)
            return out

        monkeypatch.setattr(model, "sample_tmax_noise_latents", _spy)

        transition = make_tiny_transition(cfg)
        loss_a, _ = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        loss_b, _ = model.compute_loss(transition, train=False, rng=jax.random.key(2))

        assert jnp.all(jnp.isfinite(loss_a))
        assert jnp.all(jnp.isfinite(loss_b))
        # The sampler fired on each forward (the noise_tmax branch threading latents + timestep ran).
        assert len(sampled) == 2
        # Distinct rng → distinct sampled conditioning noise.
        assert not jnp.array_equal(sampled[0], sampled[1])

    def test_expert_video_conditioning_dataset_t0_compute_loss(self, shared_tiny_model, single_device_mesh):
        """dataset_t0 VAE-encodes the dataset future frames; a missing prediction_video fails fast."""
        del single_device_mesh

        model, cfg = shared_tiny_model("value_dataset_t0")
        transition = make_tiny_transition(cfg)
        loss, info = model.compute_loss(transition, train=False, rng=jax.random.key(3))
        assert jnp.all(jnp.isfinite(loss))
        assert "value/loss" in info

        transition_no_pred = dataclasses.replace(transition, prediction_video=None)
        with pytest.raises(AssertionError, match=r"requires Transition\.prediction_video"):
            model.compute_loss(transition_no_pred, train=False, rng=jax.random.key(3))

    def test_dataset_t0_training_corrupts_future_per_example_and_evaluation_stays_clean(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{
                **ladder_kwargs("dataset_t0"),
                "expert_video_conditioning_noise_probability": 0.5,
            },
        )
        transition = make_tiny_transition(cfg)
        transition = dataclasses.replace(
            transition,
            observation_latents=model.encode_composite_video(
                jnp.asarray(transition.observation_video, dtype=model.dtype)
            ),
        )
        inputs = model.prepare_observation_conditioning(transition)
        clean_future = model.encode_video_latents(
            jnp.asarray(transition.observation_video, dtype=model.dtype),
            jnp.asarray(transition.prediction_video, dtype=model.dtype),
        )
        bernoulli_shapes = []

        def _select_first_example(_rng, probability, shape):
            assert probability == 0.5
            bernoulli_shapes.append(shape)
            return jnp.array([True, False])

        monkeypatch.setattr(jax.random, "bernoulli", _select_first_example)
        rng = jax.random.key(9)
        conditioned_future, timesteps, rng_out = model.expert_conditioning_latents(rng, transition, inputs, train=True)

        assert bernoulli_shapes == [(2,)]
        assert float(timesteps[0]) > 0.0
        assert float(timesteps[1]) == 0.0
        assert not jnp.array_equal(conditioned_future[0], clean_future[0])
        assert jnp.array_equal(conditioned_future[1], clean_future[1])
        assert not jnp.array_equal(rng_out, rng)

        bernoulli_shapes.clear()
        evaluation_future, evaluation_timesteps, evaluation_rng = model.expert_conditioning_latents(
            rng, transition, inputs, train=False
        )
        assert not bernoulli_shapes
        assert jnp.array_equal(evaluation_future, clean_future)
        assert jnp.array_equal(evaluation_timesteps, jnp.zeros((2,), dtype=model.dtype))
        assert jnp.array_equal(evaluation_rng, rng)

    def test_expert_video_conditioning_dataset_t0_prefers_precomputed_video_latents(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """`dataset_t0` reads `transition.video_latents` directly when a latent-queue bundle
        supplied them, and only VAE-encodes `prediction_video` when they are absent — the same
        precomputed-vs-encode branch `_run_video_branch` already takes for the video-pretrain
        path. Both branches must stay RNG-free (dataset_t0 is deterministic end to end).
        """
        del single_device_mesh

        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{**ladder_kwargs("dataset_t0"), "external_video_latents": True},
        )
        encode_calls: list[int] = []
        original_encode = model.encode_video_latents

        def _spy_encode(obs_video, pred_video):
            encode_calls.append(1)
            return original_encode(obs_video, pred_video)

        monkeypatch.setattr(model, "encode_video_latents", _spy_encode)

        transition = make_tiny_transition(cfg)
        ds = cfg.vae_temporal_downsample_factor
        t_lat = cfg.pred_num_frames // ds
        latent_shape = (2, cfg.latent_channels, t_lat, cfg.pixel_height // 8, cfg.pixel_width // 8)
        precomputed = jnp.full(latent_shape, 3.0, dtype=jnp.float32)
        transition_with_latents = dataclasses.replace(transition, video_latents=precomputed)
        # `prepare_observation_conditioning` reads `transition.observation_latents` directly
        # (unlike `compute_loss`, it does not encode it lazily), so tests calling it standalone
        # must pre-populate that field exactly as `compute_loss` does.
        transition_with_latents = dataclasses.replace(
            transition_with_latents,
            observation_latents=model.encode_composite_video(
                jnp.asarray(transition_with_latents.observation_video, dtype=model.dtype)
            ),
        )
        inputs_with_latents = model.prepare_observation_conditioning(transition_with_latents)

        rng_in = jax.random.key(0)
        video_latents, timesteps, rng_out = model.expert_conditioning_latents(
            rng_in, transition_with_latents, inputs_with_latents, train=False
        )
        assert not encode_calls, "precomputed video_latents present: the VAE encoder must not run"
        assert jnp.array_equal(video_latents, precomputed.astype(model.dtype))
        assert jnp.array_equal(timesteps, jnp.zeros((2,), dtype=model.dtype))
        assert jnp.array_equal(rng_out, rng_in)  # dataset_t0 draws no rng on either path

        transition_no_latents = dataclasses.replace(
            transition,
            observation_latents=model.encode_composite_video(
                jnp.asarray(transition.observation_video, dtype=model.dtype)
            ),
        )
        inputs_no_latents = model.prepare_observation_conditioning(transition_no_latents)
        video_latents_encoded, _, rng_out_encoded = model.expert_conditioning_latents(
            rng_in, transition_no_latents, inputs_no_latents, train=False
        )
        assert encode_calls, "absent video_latents: the VAE encoder must run"
        assert jnp.all(jnp.isfinite(video_latents_encoded))
        assert jnp.array_equal(rng_out_encoded, rng_in)

    def test_dataset_t0_conditioning_moves_value(self, shared_tiny_model, single_device_mesh):
        """The video source routes the future latents into the value: distinct latents move the value.

        Routed through compute_value's origin-agnostic `future_video_latents` input, which assigns
        the video slot with no VAE encode (the fake VAE zeroes every encode, so the move must be
        observed on the un-encoded latents).
        """
        del single_device_mesh
        model, cfg = shared_tiny_model("value_dataset_t0")
        b = 2
        obs = self._ladder_obs(cfg, b=b)
        action = jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32)
        latent_shape = (b, cfg.latent_channels, 1, cfg.pixel_height // 8, cfg.pixel_width // 8)
        val_zeros = model.compute_value(
            obs, action=action, future_video_latents=jnp.zeros(latent_shape, dtype=jnp.float32)
        )
        val_ones = model.compute_value(
            obs, action=action, future_video_latents=jnp.ones(latent_shape, dtype=jnp.float32)
        )
        assert jnp.all(jnp.isfinite(val_zeros))
        assert jnp.all(jnp.isfinite(val_ones))
        assert not jnp.array_equal(val_zeros, val_ones)

    def test_compute_value_inference_seam(self, monkeypatch, tiny_config_path, shared_tiny_model, single_device_mesh):
        """compute_value mirrors the ladder: 'none' unchanged; dataset_t0 requires supplied latents;
        noise_tmax requires a caller-supplied rng (the noise is never drawn from a fixed key)."""
        del single_device_mesh
        b = 2
        model_none, cfg = shared_tiny_model("value_expert")
        obs = self._ladder_obs(cfg, b=b)
        action = jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32)
        value_none = model_none.compute_value(obs, action=action)
        # Single (non-ensemble) regression head → exactly one scalar per sample.
        assert value_none.shape == (b,)
        assert jnp.all(jnp.isfinite(value_none))

        model_ds, cfg = shared_tiny_model("value_dataset_t0")
        with pytest.raises(ValueError, match="future_video_latents"):
            model_ds.compute_value(obs, action=action)
        future = jnp.zeros((b, cfg.latent_channels, 1, cfg.pixel_height // 8, cfg.pixel_width // 8), dtype=jnp.float32)
        assert jnp.all(jnp.isfinite(model_ds.compute_value(obs, action=action, future_video_latents=future)))

        model_nt, cfg = self._build(monkeypatch, tiny_config_path, **ladder_kwargs("noise_tmax"))
        with pytest.raises(ValueError, match="requires an rng"):
            model_nt.compute_value(obs, action=action)
        assert jnp.all(jnp.isfinite(model_nt.compute_value(obs, action=action, rng=jax.random.key(0))))

    def test_predict_values_for_trajectory_dataset_t0_runs_end_to_end(self, shared_tiny_model, single_device_mesh):
        """Regression test for the value-validation launch blocker under
        `expert_video_conditioning='dataset_t0'`: `generate_validation_plots` ->
        `predict_values_for_trajectory` -> `_compute_value` used to call `compute_value` with no
        `future_video_latents`, which this model rejects in `dataset_t0` mode (see
        `test_compute_value_inference_seam` above). `predict_values_for_trajectory` must instead
        VAE-encode the trajectory's own `prediction_video` and thread it through — exercised here
        against the real model + fake VAE (not a hand-authored stub), so a drift in the
        `future_video_latents` kwarg name, the `model.config.expert_video_conditioning` attribute
        path, or `encode_prediction_video_latents`'s argument order fails here too: obs and pred
        carry different frame counts (1 vs `cfg.pred_num_frames`), so a swapped argument order would
        surface as a shape mismatch downstream rather than passing silently.
        """
        del single_device_mesh
        from optimist.training import validation as _validation

        model, cfg = shared_tiny_model("value_dataset_t0")
        traj_len = 5
        traj = {
            "state": np.zeros((traj_len, 4), dtype=np.float32),
            "next_state": np.zeros((traj_len, 4), dtype=np.float32),
            "actions": np.zeros((traj_len, cfg.action_horizon, cfg.action_dim), dtype=np.float32),
            "next_actions": np.zeros((traj_len, cfg.action_horizon, cfg.action_dim), dtype=np.float32),
            "reward": np.zeros((traj_len,), dtype=np.float32),
            "mc_return": np.arange(traj_len, dtype=np.float32),
            "termination": np.zeros((traj_len,), dtype=bool),
            "truncation": np.zeros((traj_len,), dtype=bool),
            "text_embeddings": np.zeros((traj_len, cfg.text_seq_len, cfg.text_dim), dtype=np.float32),
            "text_embeddings_mask": np.ones((traj_len, cfg.text_seq_len), dtype=bool),
            "observation_video": np.zeros(
                (traj_len, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=np.float32
            ),
            "prediction_video": np.zeros(
                (traj_len, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=np.float32
            ),
        }

        predicted_values = _validation.predict_values_for_trajectory(model, traj, data_sharding=None, val_batch_size=3)

        assert len(predicted_values) == traj_len
        assert all(np.isfinite(v) for v in predicted_values)

    def test_predict_values_for_trajectory_dataset_t0_prefers_precomputed_video_latents(
        self, monkeypatch, shared_tiny_model, single_device_mesh
    ):
        """A `_rdvid`-family trajectory built from a latent-queue bundle carries `video_latents` and no
        `prediction_video` (the store strips that view — see `_effective_image_views`). Exercised
        against the real model + fake VAE, like the sibling test above, so a drift in the
        `Transition.video_latents` field name or `_compute_value`'s precomputed-vs-encode branch
        fails here too. Spies `encode_prediction_video_latents` to confirm the on-device encode never
        runs when the store already supplied the latents.
        """
        del single_device_mesh
        from optimist.training import validation as _validation

        model, cfg = shared_tiny_model("value_dataset_t0")
        traj_len = 5
        # The exact shape `encode_prediction_video_latents` produces for this config, reused as the
        # trajectory's precomputed store output so this test only exercises the precomputed-vs-encode
        # dispatch, not the encode itself (already covered by the sibling test above).
        video_latents = model.encode_prediction_video_latents(
            np.zeros((traj_len, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=np.float32),
            np.zeros((traj_len, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=np.float32),
        )
        # Class-level, not instance-level: `_compute_value` is `@nnx.jit`, which reconstructs the
        # model from a graphdef/state split inside the trace — an instance-attribute monkeypatch
        # would not survive that reconstruction, so the spy has to live on the type instead (the
        # same pattern `test_generate_actions_none_feeds_no_video_tokens` uses for a jit-traced spy).
        encode_calls: list[int] = []
        original_encode = type(model).encode_prediction_video_latents

        def _spy_encode(self, *args, **kwargs):
            encode_calls.append(1)
            return original_encode(self, *args, **kwargs)

        monkeypatch.setattr(type(model), "encode_prediction_video_latents", _spy_encode)

        traj = {
            "state": np.zeros((traj_len, 4), dtype=np.float32),
            "next_state": np.zeros((traj_len, 4), dtype=np.float32),
            "actions": np.zeros((traj_len, cfg.action_horizon, cfg.action_dim), dtype=np.float32),
            "next_actions": np.zeros((traj_len, cfg.action_horizon, cfg.action_dim), dtype=np.float32),
            "reward": np.zeros((traj_len,), dtype=np.float32),
            "mc_return": np.arange(traj_len, dtype=np.float32),
            "termination": np.zeros((traj_len,), dtype=bool),
            "truncation": np.zeros((traj_len,), dtype=bool),
            "text_embeddings": np.zeros((traj_len, cfg.text_seq_len, cfg.text_dim), dtype=np.float32),
            "text_embeddings_mask": np.ones((traj_len, cfg.text_seq_len), dtype=bool),
            "observation_video": np.zeros(
                (traj_len, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=np.float32
            ),
            "video_latents": np.asarray(video_latents),
        }

        predicted_values = _validation.predict_values_for_trajectory(model, traj, data_sharding=None, val_batch_size=3)

        assert len(predicted_values) == traj_len
        assert all(np.isfinite(v) for v in predicted_values)
        assert not encode_calls, "the store already supplied video_latents; the on-device encode must not run"

    def test_mot_video_conditions_on_actions_generate_latents_runs(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """generate_latents velocity forward: real actions + the eligibility mask are threaded
        (non-None) under MoT when the flag is on."""
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **self._shared_mot_kwargs(),
            video_conditions_on_actions=True,
            prediction_video_offsets=tuple(round(0.1 * (i + 1), 4) for i in range(4)),
        )
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "prediction_video": jnp.zeros(
                (b, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
            "fps": jnp.full((b,), 30.0, dtype=jnp.float32),
        }
        out = model.generate_latents(batch, rng=jax.random.key(2), max_videos=b)
        assert out.predicted.shape[0] == b
        assert out.predicted.shape[1] == cfg.latent_channels

    def test_mot_vco_flow_only_forward_actions_none_runs(self, monkeypatch, tiny_config_path, single_device_mesh):
        """The flow-only carve-out at the optimist level: with video_conditions_on_actions on and a
        value+flow MoT spec, `sample_actions` drives the flow-expert-only forward
        (`actions=None`, `video_latents=None`, and flow expert inputs present). The
        action-required assertion must not fire because main-backbone candidate-action
        tokens are not built and the value expert is skipped."""
        del single_device_mesh
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
        from maxdiffusion.models.joint.mot_config import MoTSharedActionTokenInputSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec
        from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
        from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

        hidden = 32
        # Under video_conditions_on_actions the token-mode value expert consumes the base backbone's
        # shared action embedder (MoTSharedActionTokenInputSpec).
        value = MoTExpertSpec(
            name="value",
            hidden_dim=hidden,
            ffn_dim=2 * hidden,
            token_inputs=(MoTSharedActionTokenInputSpec(),),
        )
        flow = MoTExpertSpec(
            name="flow",
            hidden_dim=hidden,
            ffn_dim=2 * hidden,
            token_inputs=(MoTNoisedActionTokenInputSpec(),),
            readouts=(),
            velocity_heads=(MoTVelocityHeadSpec(),),
            modulation="adaln",
            timestep_conditioning=MoTTimestepConditioningSpec(freq_dim=32),
        )
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            mot_config=MoTSpec(experts=(value, flow)),
            predict_actions=True,
            value_function_config=self._mc_vf_for_mot(hidden),
            video_conditions_on_actions=True,
            prediction_video_offsets=tuple(round(0.1 * (i + 1), 4) for i in range(4)),
        )
        b = 2
        observation = _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((b, 1), dtype=jnp.float32),
            text_embeddings=jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
        )
        actions = model.sample_actions(jax.random.key(3), _value_fn.Transition(observation=observation))
        assert actions.actions.shape == (b, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(actions.actions))

    def test_mot_shared_token_compute_loss_runs(self, monkeypatch, tiny_config_path, single_device_mesh):
        """The value expert consumes the main backbone's shared action embedder.

        Exercises the online forward under MoT + video_conditions_on_actions end-to-end: main-backbone
        candidate-action tokens are built, video queries attend their K/V, and the eligibility mask
        (from Transition.fps) rides the forward next to the shared-token value forward.
        """
        del single_device_mesh
        kwargs = self._shared_mot_kwargs(hidden_dim=32)
        kwargs["value_function_config"] = self._mc_vf_for_mot(32)
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **kwargs,
            video_conditions_on_actions=True,
            prediction_video_offsets=tuple(round(0.1 * (i + 1), 4) for i in range(4)),
        )
        b = 2
        transition = make_rl_transition(cfg, b=b).replace(fps=jnp.full((b,), 30.0, dtype=jnp.float32))
        per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(0))
        assert per_sample_loss.shape == (b,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "video/loss" in info
        assert "value/loss" in info

    def test_mot_kv_cache_compute_loss_runs(self, monkeypatch, tiny_config_path, single_device_mesh):
        """The value expert reads main-backbone candidate-action K/V."""
        del single_device_mesh
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTSourceSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec

        hidden = 32
        mot_config = MoTSpec(
            experts=(
                MoTExpertSpec(
                    name="value",
                    hidden_dim=hidden,
                    ffn_dim=2 * hidden,
                    token_inputs=(),
                    attention_sources=(MoTSourceSpec(), MoTSourceSpec(stream="action")),
                ),
            )
        )
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            mot_config=mot_config,
            value_function_config=self._mc_vf_for_mot(hidden),
            video_conditions_on_actions=True,
            prediction_video_offsets=tuple(round(0.1 * (i + 1), 4) for i in range(4)),
        )
        b = 2
        transition = make_rl_transition(cfg, b=b).replace(fps=jnp.full((b,), 30.0, dtype=jnp.float32))
        per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(0))
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "value/loss" in info

    # --- Flow (BC) expert ------------------------------------------------------

    @pytest.mark.parametrize(("mode", "include_value"), [("none", False), ("dataset_t0", True)])
    def test_action_gripper_conditioning_training_and_sampling(
        self, monkeypatch, tiny_config_path, single_device_mesh, mode, include_value
    ):
        """Experts read only the two gripper dims of the 16D state, in training, in cached, uncached and
        multi-sample action sampling, in `generate_actions`, and in value scoring.

        The flow expert here has one layer of the two-layer backbone (partial depth), and the
        dataset_t0 case feeds it the dataset future through a video attention source.
        """
        del single_device_mesh
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec

        kwargs = flow_mot_kwargs(num_layers=1) if mode == "none" else flow_ladder_kwargs(mode, num_layers=1)
        if include_value:
            (flow,) = kwargs["mot_config"].experts
            value = MoTExpertSpec(
                name="value",
                hidden_dim=64,
                ffn_dim=128,
                attention_sources=flow.attention_sources,
                num_layers=1,
            )
            kwargs["mot_config"] = MoTSpec(experts=(flow, value))
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **kwargs,
            action_gripper_conditioning=True,
            expert_video_conditioning_noise_probability=0.5 if mode == "dataset_t0" else 0.0,
        )
        assert model.backbone.proprio_encoder is None
        # Exercise a learned encoder: its zero initialization intentionally ignores state initially.
        for expert in model.backbone.mot_experts:
            expert.proprio_encoder.kernel[...] = jax.random.normal(
                jax.random.key(20), expert.proprio_encoder.kernel.shape
            )
        transition = make_tiny_transition(cfg)
        state = jnp.zeros((2, 16)).at[:, 14:16].set(jnp.array([[0.1, 0.8], [0.9, 0.2]]))
        observation = dataclasses.replace(transition.observation, state=state)
        transition = dataclasses.replace(transition, observation=observation)
        loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(1))
        assert jnp.all(jnp.isfinite(loss))
        assert "flow/loss" in info
        assert "flow/fusion_canary" in info
        assert ("value/loss" in info) == include_value
        future_latents = model.encode_composite_video(transition.prediction_video) if mode == "dataset_t0" else None
        observation = dataclasses.replace(
            observation,
            observation_video=transition.observation_video,
            negative_text_embeddings=jnp.ones_like(observation.text_embeddings),
            negative_text_embeddings_mask=observation.text_embeddings_mask,
        )

        def sample(obs, *, cached=True, samples=1):
            return model.sample_actions(
                jax.random.key(3),
                _value_fn.Transition(observation=obs),
                num_steps=2,
                classifier_free_guidance_scale=2.0,
                cache_main_backbone=cached,
                samples_per_observation=samples,
                future_video_latents=future_latents,
            ).actions

        actions = sample(observation)
        batch = {
            key: getattr(observation, key)
            for key in (
                "state",
                "observation_video",
                "text_embeddings",
                "text_embeddings_mask",
                "negative_text_embeddings",
                "negative_text_embeddings_mask",
            )
        }
        generated = model.generate_actions(
            batch,
            rng=jax.random.key(3),
            classifier_free_guidance_scale=2.0,
            num_inference_steps_override=2,
            future_video_latents=future_latents,
        )
        np.testing.assert_array_equal(actions, generated.actions)
        np.testing.assert_allclose(actions, sample(observation, cached=False), rtol=1e-5, atol=1e-5)
        changed_pose = dataclasses.replace(observation, state=state.at[:, :14].set(3.0))
        np.testing.assert_array_equal(actions, sample(changed_pose))
        changed_grippers = dataclasses.replace(observation, state=state.at[:, 14:16].set(1.0 - state[:, 14:16]))
        assert not np.allclose(actions, sample(changed_grippers), rtol=1e-6, atol=1e-6)
        if include_value:

            def score(obs):
                return model.compute_value(obs, action=transition.action, future_video_latents=future_latents)

            values = score(observation)
            np.testing.assert_array_equal(values, score(changed_pose))
            assert not np.allclose(values, score(changed_grippers), rtol=1e-6, atol=1e-6)
            with pytest.raises(ValueError, match="unified 16D state"):
                score(dataclasses.replace(observation, state=jnp.zeros((2, 14))))
            if mode == "dataset_t0":

                def joint_loss(candidate):
                    return jnp.mean(candidate.compute_loss(transition, train=True, rng=jax.random.key(1))[0])

                _, gradients = nnx.value_and_grad(joint_loss)(model)
                for expert_index in range(2):
                    expert_gradients = jax.tree.leaves(gradients["backbone"]["mot_experts"][expert_index])
                    assert all(jnp.all(jnp.isfinite(gradient)) for gradient in expert_gradients)
                    assert any(jnp.any(gradient != 0) for gradient in expert_gradients)
        if mode == "none":
            repeated = _model.repeat_observation(observation, 3)
            np.testing.assert_allclose(sample(observation, samples=3), sample(repeated), rtol=1e-5, atol=1e-5)
        with pytest.raises(ValueError, match="unified 16D state"):
            sample(dataclasses.replace(observation, state=jnp.zeros((2, 14))))

    def test_a_value_only_expert_reads_the_gripper_dims_through_the_backbones_proprio_input(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """Without a flow expert there is no `expert_proprio_dim`, so the value expert's own proprio encoder takes the
        backbone's proprio, which under `video_gripper_conditioning` is the two gripper dims and nothing else."""
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **ladder_kwargs("dataset_t0"),
            video_gripper_conditioning=True,
            video_gripper_conditioning_mode="cross_attention",
        )
        (value_expert,) = model.backbone.mot_experts
        assert cfg.expert_proprio_dim is None
        assert value_expert.proprio_encoder.kernel.shape[0] == cfg.backbone_proprio_dim == 2
        transition = make_tiny_transition(cfg)
        state = jnp.zeros((2, 16)).at[:, 14:16].set(jnp.array([[0.1, 0.8], [0.9, 0.2]]))
        # The only loss here is the value loss. Changing one gripper per row tests both inputs
        # independently and avoids cancellation when the two examples swap predictions.
        changed_grippers = state.at[0, 14].set(0.9).at[1, 15].set(0.8)
        changed_pose = state.at[:, :14].set(3.0)

        def value_losses(candidate_state):
            observation = dataclasses.replace(transition.observation, state=candidate_state)
            candidate = dataclasses.replace(transition, observation=observation)
            losses, _ = model.compute_loss(candidate, train=True, rng=jax.random.key(1))
            assert losses.shape == (2,)
            assert jnp.all(jnp.isfinite(losses))
            return losses

        # GPU matmuls default to TF32, whose rounding can swallow a small gripper effect.
        with jax.default_matmul_precision("highest"):
            # The encoder is zero-initialized, so the state is ignored until it learns.
            np.testing.assert_array_equal(value_losses(changed_grippers), value_losses(state))

            value_expert.proprio_encoder.kernel[...] = jax.random.normal(
                jax.random.key(20), value_expert.proprio_encoder.kernel.shape
            )
            reference = value_losses(state)
            np.testing.assert_array_equal(value_losses(changed_pose), reference)
            assert jnp.all(value_losses(changed_grippers) != reference)

    def test_expert_arm_pose_conditioning_reads_relative_arm_poses(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        from scipy.spatial.transform import Rotation

        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **flow_mot_kwargs(num_layers=1),
            action_gripper_conditioning=True,
            expert_projected_gravity_conditioning=True,
            expert_relative_gripper_pose_conditioning=True,
        )
        (flow_expert,) = model.backbone.mot_experts
        assert cfg.expert_proprio_dim == 17
        assert flow_expert.proprio_encoder.kernel.shape[0] == cfg.expert_proprio_dim
        # Exercise a learned encoder: its zero initialization intentionally ignores state initially.
        flow_expert.proprio_encoder.kernel[...] = jax.random.normal(
            jax.random.key(20), flow_expert.proprio_encoder.kernel.shape
        )
        transition = make_tiny_transition(cfg)
        rng = np.random.default_rng(0)
        positions = rng.uniform(-0.5, 0.5, size=(2, 2, 3))
        rotations = [Rotation.random(2, random_state=rng) for _ in range(2)]

        def state_of(arm_positions, arm_rotations):
            return jnp.asarray(
                np.concatenate(
                    [
                        arm_positions[0],
                        arm_positions[1],
                        arm_rotations[0].as_quat(),
                        arm_rotations[1].as_quat(),
                        np.array([[0.1, 0.8], [0.9, 0.2]]),
                    ],
                    axis=-1,
                ),
                dtype=jnp.float32,
            )

        observation = dataclasses.replace(transition.observation, state=state_of(positions, rotations))
        loss, _ = model.compute_loss(
            dataclasses.replace(transition, observation=observation), train=True, rng=jax.random.key(1)
        )
        assert jnp.all(jnp.isfinite(loss))
        observation = dataclasses.replace(
            observation,
            observation_video=transition.observation_video,
            negative_text_embeddings=jnp.ones_like(observation.text_embeddings),
            negative_text_embeddings_mask=observation.text_embeddings_mask,
        )

        def sample(state):
            return model.sample_actions(
                jax.random.key(3),
                _value_fn.Transition(observation=dataclasses.replace(observation, state=state)),
                num_steps=2,
                classifier_free_guidance_scale=2.0,
            ).actions

        actions = sample(observation.state)
        # A yaw of the base frame plus a translation keeps gravity and the arms' relative pose.
        base_yaw = Rotation.from_euler("z", 1.2)
        moved_positions = base_yaw.apply(positions.reshape(4, 3)).reshape(2, 2, 3) + np.array([0.3, -0.2, 0.1])
        moved_rotations = [base_yaw * arm_rotations for arm_rotations in rotations]
        np.testing.assert_allclose(actions, sample(state_of(moved_positions, moved_rotations)), rtol=1e-4, atol=1e-4)
        tilted_rotations = [Rotation.from_euler("x", 0.5) * rotations[0], rotations[1]]
        assert not np.allclose(actions, sample(state_of(positions, tilted_rotations)), rtol=1e-4, atol=1e-4)

    def test_flow_expert_future_dropout_hides_only_the_future(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **flow_ladder_kwargs("dataset_t0", num_layers=1),
            flow_expert_future_dropout_probability=0.25,
        )
        (flow_expert,) = model.backbone.mot_experts
        # Zero-initialized heads would make every velocity zero; perturb the expert so outputs depend on inputs.
        expert_params = nnx.state(flow_expert, nnx.Param)
        nnx.update(
            flow_expert,
            jax.tree.map(lambda param: param + 0.05 * jax.random.normal(jax.random.key(7), param.shape), expert_params),
        )
        with nn_partitioning.axis_rules(_joint_mesh.MAXDIFFUSION_LOGICAL_AXIS_RULES):
            transition = make_tiny_transition(cfg)
            loss, _ = model.compute_loss(transition, train=True, rng=jax.random.key(1))
            assert jnp.all(jnp.isfinite(loss))
            transition = transition.replace(
                observation_latents=model.encode_composite_video(
                    jnp.asarray(transition.observation_video, dtype=model.dtype)
                )
            )
            inputs = model.prepare_observation_conditioning(transition)
            candidate_actions = jnp.asarray(transition.action, dtype=model.dtype)[:, None, :, :]
            noised = jax.random.normal(jax.random.key(0), candidate_actions.shape, dtype=candidate_actions.dtype)
            diffusion_timestep = jnp.full((inputs.batch_size,), 250.0, dtype=jnp.float32)
            batch_size, channels, _, latent_height, latent_width = inputs.obs_latents.shape
            future_shape = (batch_size, channels, 2, latent_height, latent_width)

            def velocity(future_latents, future_visible):
                flow_input = {"noised_input": noised, "diffusion_timestep": diffusion_timestep}
                if future_visible is not None:
                    flow_input["future_visible"] = jnp.asarray(future_visible)
                return np.asarray(
                    model.backbone(
                        observation_latents=inputs.obs_latents,
                        actions=None,
                        video_latents=future_latents,
                        timesteps=jnp.zeros((inputs.batch_size,), dtype=model.dtype),
                        cross_attn_context=inputs.text_emb,
                        cross_attn_mask=inputs.text_mask,
                        proprio=inputs.proprio,
                        flow_expert_inputs={"flow": flow_input},
                        deterministic=True,
                        return_block_diagnostics=False,
                    ).action_velocity
                )

            zero_future = jnp.zeros(future_shape, dtype=inputs.obs_latents.dtype)
            other_future = jax.random.normal(jax.random.key(3), future_shape, dtype=inputs.obs_latents.dtype)
            hidden_then_visible = [False, True]
            with_zero_future = velocity(zero_future, hidden_then_visible)
            with_other_future = velocity(other_future, hidden_then_visible)
            all_visible = velocity(other_future, [True, True])
            no_dropout_input = velocity(other_future, None)
        np.testing.assert_array_equal(with_zero_future[0], with_other_future[0])
        assert not np.allclose(with_zero_future[1], with_other_future[1])
        np.testing.assert_array_equal(all_visible, no_dropout_input)
        np.testing.assert_array_equal(with_other_future[1], no_dropout_input[1])

    def test_mot_flow_compute_loss_runs(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        from maxdiffusion.models.joint.experts import MoTFlowExpert

        model, cfg = shared_tiny_model("flow")
        assert model.value_function is None
        assert model.flow_expert_name == "flow"
        assert isinstance(model.backbone.mot_experts[0], MoTFlowExpert)
        transition = make_tiny_transition(cfg)
        per_sample_loss, info = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "flow/loss" in info
        # The value branch is not invoked for a flow-only config.
        assert "value/loss" not in info
        # Fusion-NaN canary: the flow forward (video_latents=None) consumes the
        # per-stage non-finite total into a returned info key (proving the isfinite reductions
        # survive XLA DCE), finite on clean inputs.
        assert "flow/fusion_canary" in info
        canary = info["flow/fusion_canary"]
        assert canary.shape == ()
        assert canary.dtype == jnp.float32
        assert jnp.isfinite(canary)

    def test_mot_flow_partial_depth_compute_loss_and_generate_actions_run(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, **flow_mot_kwargs(num_layers=1))
        transition = make_tiny_transition(cfg)
        per_sample_loss, _ = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        batch = {
            "observation_video": jnp.zeros(
                (2, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((2, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((2, cfg.text_seq_len), dtype=jnp.bool_),
        }
        actions = model.generate_actions(batch, rng=jax.random.key(3), max_actions=2)
        assert len(model.backbone.mot_experts[0].layers) == 1
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert actions.actions.shape == (2, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(actions.actions))

    def test_l1_regression_trains_the_negated_velocity_at_the_all_zero_input(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh

        model, cfg = self._build(monkeypatch, tiny_config_path, **flow_mot_kwargs(), action_objective="l1_regression")
        captured = {}
        original_sample_action_flow = _losses._sample_action_flow

        def sample_action_flow(self, *args, **kwargs):
            outputs = original_sample_action_flow(self, *args, **kwargs)
            captured["inputs"], captured["target"], captured["weight"], captured["masks"] = outputs
            return outputs

        monkeypatch.setattr(_losses, "_sample_action_flow", sample_action_flow)
        transition = make_tiny_transition(cfg)
        per_sample_loss, _ = model.compute_loss(transition, train=True, rng=jax.random.key(1))
        assert captured["masks"].dim_is_scored is None

        # The transition's action_mask is the loss's scored-dimension mask.
        action_mask = jnp.ones((2, cfg.action_dim), dtype=bool).at[0, -1].set(False)
        model.compute_loss(transition.replace(action_mask=action_mask), train=True, rng=jax.random.key(1))
        np.testing.assert_array_equal(captured["masks"].dim_is_scored, action_mask)

        flow_inputs = captured["inputs"][model.flow_expert_name]
        np.testing.assert_array_equal(flow_inputs["noised_input"], 0.0)
        np.testing.assert_array_equal(flow_inputs["diffusion_timestep"], cfg.flow_num_train_timesteps)
        np.testing.assert_allclose(
            captured["target"][:, 0], np.asarray(transition.action, dtype=np.float32), rtol=1e-2, atol=1e-2
        )
        np.testing.assert_array_equal(captured["weight"], 1.0)
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))

        # The loss is the L1 distance between the negated velocity and the clean chunk, over unpadded steps.
        target = jnp.ones((1, 1, 2, 3))
        velocity = -jnp.concatenate([jnp.full((1, 1, 3), 1.5), jnp.full((1, 1, 3), 3.0)], axis=1)
        unmasked = _losses._ActionLossMasks(step_is_pad=None, dim_is_scored=None)
        loss = _losses._action_flow_loss(model, velocity, target, jnp.ones((1,)), unmasked).flow_loss
        assert float(loss) == pytest.approx(1.25)
        first_step_only = _losses._ActionLossMasks(step_is_pad=jnp.array([[False, True]]), dim_is_scored=None)
        first_step_loss = _losses._action_flow_loss(model, velocity, target, jnp.ones((1,)), first_step_only).flow_loss
        assert float(first_step_loss) == pytest.approx(0.5)

    def test_l1_regression_samples_the_negated_velocity_of_one_all_zero_forward(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh

        model, cfg = self._build(monkeypatch, tiny_config_path, **flow_mot_kwargs(), action_objective="l1_regression")
        calls = []
        original_predict = _action_sampling._predict_action_velocity

        def predict_action_velocity(self, action_xt, action_t, *args, **kwargs):
            velocity, action_xt_out = original_predict(self, action_xt, action_t, *args, **kwargs)
            calls.append((np.asarray(action_xt), np.asarray(action_t), np.asarray(velocity)))
            return velocity, action_xt_out

        monkeypatch.setattr(_action_sampling, "_predict_action_velocity", predict_action_velocity)
        batch = {
            "observation_video": jnp.zeros(
                (2, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((2, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((2, cfg.text_seq_len), dtype=jnp.bool_),
        }
        actions = model.generate_actions(batch, rng=jax.random.key(3), max_actions=2, cache_main_backbone=False)

        [(action_xt, action_t, velocity)] = calls
        np.testing.assert_array_equal(action_xt, 0.0)
        np.testing.assert_array_equal(action_t, cfg.flow_num_train_timesteps)
        np.testing.assert_allclose(np.asarray(actions.actions), -velocity, rtol=1e-6)

    def test_l1_regression_needs_a_flow_expert_and_no_joint_denoising(self):
        with pytest.raises(ValueError, match="set predict_actions"):
            _joint_config.JointVideoModelConfig(action_objective="l1_regression")
        with pytest.raises(ValueError, match="needs action_objective='flow'"):
            _joint_config.JointVideoModelConfig(
                **{**flow_ladder_kwargs("joint_denoising"), "video_loss_weight": 1.0},
                action_objective="l1_regression",
            )

    def test_mot_flow_expert_augments_main_backbone_value_path(self, monkeypatch, tiny_config_path, single_device_mesh):
        """A sole flow expert co-trains with the main backbone's value tokens and readout."""
        del single_device_mesh
        from optimist.value_functions.heads import RegressionHeadConfig
        from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
        from optimist.value_functions.value_function import MCValueFunctionConfig

        value_function_config = MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(
                feature_dim=64,
                action_horizon=4,
                action_conditioned=True,
            ),
            head_config=RegressionHeadConfig(),
        )
        kwargs = flow_mot_kwargs()
        kwargs["value_function_config"] = value_function_config
        model, cfg = self._build(monkeypatch, tiny_config_path, **kwargs)

        assert model.backbone.candidate_action_token_layout == "actions_and_readout"
        assert model.backbone.action_token_embed is not None
        assert model.backbone.readout_token is not None
        assert len(model.backbone.mot_experts) == 1

        transition = make_tiny_transition(cfg)
        per_sample_loss, info = model.compute_loss(transition, train=False, rng=jax.random.key(2))

        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "value/loss" in info
        assert "flow/loss" in info
        assert jnp.isfinite(info["flow/fusion_canary"])

    def test_joint_video_flow_cotrain_uses_one_backbone_forward(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        kwargs = flow_mot_kwargs()
        kwargs["video_loss_weight"] = 1.0
        model, cfg = self._build(monkeypatch, tiny_config_path, **kwargs)
        transition = make_tiny_transition(cfg)

        def unexpected_dedicated_flow_forward(*args, **kwargs):
            del args, kwargs
            raise AssertionError("joint video and action flow must share the video backbone forward")

        monkeypatch.setattr(_losses, "_run_action_flow_branch", unexpected_dedicated_flow_forward)
        per_sample_loss, info = model.compute_loss(transition, train=False, rng=jax.random.key(2))

        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "video/loss" in info
        assert "flow/loss" in info
        assert jnp.isfinite(info["flow/fusion_canary"])

    def test_fused_vs_split_backbone_parity(self, monkeypatch, tiny_config_path, single_device_mesh):
        """The single fused forward equals, to float rounding,
        running the experts as SEPARATE forwards — the equivalence the single-forward fusion claims
        ("no extra backbone forward"). Holds because obs K/V is video-independent (obs attends to obs
        only), the flow expert's RoPE positions derive from H_lat/W_lat/expert_index only, and
        experts read obs K/V but obs/video never attend back into expert tokens. The fused and split
        calls pass the same flow-expert noised input and diffusion timestep, with deterministic=True and
        return_block_diagnostics=False on every call (the diagnostics flag perturbs XLA fusion)."""
        del single_device_mesh
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec
        from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
        from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

        from optimist.value_functions.heads import RegressionHeadConfig
        from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
        from optimist.value_functions.value_function import MCValueFunctionConfig
        from optimist.video_prediction.joint.mesh import MAXDIFFUSION_LOGICAL_AXIS_RULES

        hidden = 32
        value = MoTExpertSpec(name="value", hidden_dim=hidden, ffn_dim=2 * hidden)
        flow = MoTExpertSpec(
            name="flow",
            hidden_dim=hidden,
            ffn_dim=2 * hidden,
            token_inputs=(MoTNoisedActionTokenInputSpec(),),
            readouts=(),
            velocity_heads=(MoTVelocityHeadSpec(),),
            modulation="adaln",
            timestep_conditioning=MoTTimestepConditioningSpec(freq_dim=32),
        )
        vf = MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(
                feature_dim=hidden, action_horizon=4, action_conditioned=True
            ),
            head_config=RegressionHeadConfig(),
        )
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            mot_config=MoTSpec(experts=(value, flow)),
            predict_actions=True,
            value_function_config=vf,
            video_loss_weight=0.0,
            mask_padded_actions=False,
        )
        with nn_partitioning.axis_rules(MAXDIFFUSION_LOGICAL_AXIS_RULES):
            transition = make_tiny_transition(cfg)
            transition = transition.replace(
                observation_latents=model.encode_composite_video(
                    jnp.asarray(transition.observation_video, dtype=model.dtype)
                )
            )
            inputs = model.prepare_observation_conditioning(transition)
            candidate_actions = jnp.asarray(transition.action, dtype=model.dtype)[:, None, :, :]
            noised = jax.random.normal(jax.random.PRNGKey(0), candidate_actions.shape, dtype=candidate_actions.dtype)
            diff_t = jnp.full((inputs.batch_size,), 250.0, dtype=jnp.float32)
            flow_expert_inputs = {"flow": {"noised_input": noised, "diffusion_timestep": diff_t}}
            common = {
                "observation_latents": inputs.obs_latents,
                "timesteps": jnp.zeros((inputs.batch_size,), dtype=model.dtype),
                "cross_attn_context": inputs.text_emb,
                "cross_attn_mask": inputs.text_mask,
                "proprio": inputs.proprio,
                "deterministic": True,
                "return_block_diagnostics": False,
            }
            # fold_flow_into_value (video=None): the fused forward's readout/velocity match the
            # value-only and flow-only split forwards.
            fused = model.backbone(
                actions=candidate_actions,
                video_latents=None,
                flow_expert_inputs=flow_expert_inputs,
                **common,
            )
            split_value = model.backbone(actions=candidate_actions, video_latents=None, **common)
            split_flow = model.backbone(
                actions=None,
                video_latents=None,
                flow_expert_inputs=flow_expert_inputs,
                **common,
            )
            # fold_flow_into_video (video present): the flow velocity is still bitwise-equal to the
            # video=None flow forward — proving the flow path is video-independent. A zeros video
            # latent at the obs latent's spatial shape suffices (content is irrelevant).
            b, c, _, h_lat, w_lat = inputs.obs_latents.shape
            video_latents = jnp.zeros((b, c, 2, h_lat, w_lat), dtype=inputs.obs_latents.dtype)
            fused_with_video = model.backbone(
                actions=candidate_actions,
                video_latents=video_latents,
                flow_expert_inputs=flow_expert_inputs,
                **common,
            )
        tolerance = {"rtol": 1e-5, "atol": 1e-6}
        np.testing.assert_allclose(
            np.asarray(fused.readout_features), np.asarray(split_value.readout_features), **tolerance
        )
        np.testing.assert_allclose(
            np.asarray(fused.action_velocity), np.asarray(split_flow.action_velocity), **tolerance
        )
        np.testing.assert_allclose(
            np.asarray(fused_with_video.action_velocity), np.asarray(split_flow.action_velocity), **tolerance
        )

    def test_fusion_canary_sums_self_attn_intra_term(self):
        """The fusion canary must sum the per-stage `intra_*` non-finite counts, NOT just the
        post_mlp `block_expert_nonfinite` total — a NaN at the self-attn stage lands ONLY in an
        `intra_*` key. Unit-test the recipe directly so the self-attn term is provably included
        (the finite-on-clean canary tests, always 0.0, cannot show this)."""
        diagnostics = {
            "block_obs_nonfinite": jnp.zeros((), dtype=jnp.int32),
            "block_value_nonfinite": jnp.zeros((), dtype=jnp.int32),
            "block_expert_nonfinite": jnp.zeros((), dtype=jnp.int32),  # post_mlp-only total: stays 0
            "intra_b00_flow_post_self_attn_nonfinite": jnp.asarray(7, dtype=jnp.int32),
        }
        canary = _losses._fusion_canary(diagnostics)
        assert float(canary) == 7.0  # the self-attn intra term is summed in

    def test_mot_flow_cached_and_uncached_sampling_match(self, shared_tiny_model, single_device_mesh):
        # Exercises the real Euler lax.scan over build_inference_schedule / step — the
        # action inference path (noise -> action; the noise-x0 / negative-delta pairing).
        del single_device_mesh
        model, cfg = shared_tiny_model("flow")
        b = 2
        observation = _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((b, 1), dtype=jnp.float32),
            text_embeddings=jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
        )
        num_samples = 3
        transition = _value_fn.Transition(observation=_model.repeat_observation(observation, num_samples))
        noise = jax.random.normal(
            jax.random.key(4),
            (b * num_samples, cfg.action_horizon, cfg.action_dim),
        )
        cached_actions = model.sample_actions(
            jax.random.key(3),
            transition,
            cache_main_backbone=True,
            noise=noise,
        )
        assert cached_actions.actions.shape == (
            b * num_samples,
            cfg.action_horizon,
            cfg.action_dim,
        )
        assert jnp.all(jnp.isfinite(cached_actions.actions))

        uncached_actions = model.sample_actions(
            jax.random.key(3),
            transition,
            cache_main_backbone=False,
            noise=noise,
        )
        np.testing.assert_allclose(
            np.asarray(uncached_actions.actions),
            np.asarray(cached_actions.actions),
            rtol=1e-4,
            atol=5e-4,
        )

    def test_missing_camera_keys_in_actions_values_and_serving_cache(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """Rows 1 and 2 change only a missing camera's observation or future. Row 3 changes a visible tile.

        The tile-local VAE makes this a direct perturbation of only the selected latent keys. The real loader
        substitutes gray before encoding a missing view, since the production VAE can mix neighboring pixels.
        """
        del single_device_mesh
        from optimist.training import validation

        flow = flow_ladder_kwargs("dataset_t0")
        value = ladder_kwargs("dataset_t0")
        flow["mot_config"] = dataclasses.replace(
            flow["mot_config"], experts=flow["mot_config"].experts + value["mot_config"].experts
        )
        flow["value_function_config"] = value["value_function_config"]
        model, cfg = self._build(
            monkeypatch, tiny_config_path, **flow, action_objective="l1_regression", install_vae=install_prefix_mean_vae
        )
        model.config = dataclasses.replace(cfg, mask_absent_cameras=True, camera_tile_layout="fastwam")
        observation = self._ladder_obs(cfg, b=4)
        video = observation.observation_video.at[1, :, :, 16:, :32].set(0.8)
        video = video.at[3, :, :, :16, :].set(0.8)
        observation = dataclasses.replace(
            observation,
            observation_video=video,
            negative_text_embeddings=jnp.ones_like(observation.text_embeddings),
            negative_text_embeddings_mask=observation.text_embeddings_mask,
        )
        present = jnp.asarray([[True, False, True]] * 4)
        transition = _value_fn.Transition(observation=observation, camera_present=present)
        future = jnp.zeros((4, cfg.latent_channels, 1, 4, 8), dtype=jnp.float32).at[2, :, :, 2:, :4].set(0.8)
        rng = jax.random.key(31)
        sample = {"num_steps": 1, "future_video_latents": future}
        actions = model.sample_actions(rng, transition, cache_main_backbone=False, **sample).actions
        batch = {
            "state": observation.state,
            "observation_video": video,
            "text_embeddings": observation.text_embeddings,
            "text_embeddings_mask": observation.text_embeddings_mask,
            "negative_text_embeddings": observation.negative_text_embeddings,
            "negative_text_embeddings_mask": observation.negative_text_embeddings_mask,
            "camera_present": present,
        }
        generated = model.generate_actions(
            batch, rng=rng, max_actions=3, future_video_latents=future, classifier_free_guidance_scale=1.5
        ).actions
        np.testing.assert_allclose(generated[:2], generated[1:], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(actions[:2], actions[1:3], atol=1e-5, rtol=1e-5)
        assert not np.array_equal(actions[0], actions[3])
        cache = model.prepare_serving_cache(observation, camera_present=present, classifier_free_guidance_scale=1.5)
        cached_actions, cached_values = model.sample_actions_and_values(rng, transition, serving_cache=cache, **sample)
        np.testing.assert_allclose(cached_actions.actions, actions, atol=5e-4, rtol=1e-4)

        # Fixed actions isolate changes to Q from changes to the action sampler.
        fixed_actions = jnp.zeros_like(actions)
        score = {"camera_present": present, "future_video_latents": future}
        values = model.compute_value(observation, fixed_actions, **score)
        np.testing.assert_allclose(values[:2], values[1:3], atol=1e-5, rtol=1e-5)
        assert values[0] != values[3]
        np.testing.assert_allclose(
            model.compute_value(observation, fixed_actions, serving_cache=cache, **score), values, atol=5e-4, rtol=1e-4
        )
        np.testing.assert_allclose(
            cached_values, model.compute_value(observation, actions, **score), atol=5e-4, rtol=1e-4
        )
        trajectory = {
            **batch,
            "actions": fixed_actions,
            "video_latents": future,
            "next_actions": fixed_actions,
            "next_state": observation.state,
            "mc_return": jnp.zeros(4),
            "reward": jnp.zeros(4),
            "termination": jnp.zeros(4, bool),
            "truncation": jnp.zeros(4, bool),
        }
        plotted = validation.predict_values_for_trajectory(model, trajectory, data_sharding=None, val_batch_size=4)
        np.testing.assert_allclose(plotted, values, atol=5e-4, rtol=1e-4)

        all_present = transition.replace(camera_present=jnp.ones_like(present))
        visible = model.sample_actions(rng, all_present, **sample).actions
        assert not np.array_equal(visible[0], visible[1])
        assert not np.array_equal(visible[0], visible[2])
        model.config = cfg
        ignored = model.sample_actions(rng, transition, **sample).actions
        np.testing.assert_allclose(ignored, visible, atol=5e-4, rtol=1e-4)

    def test_missing_camera_validation_preserves_action_history_and_presence(
        self, shared_tiny_model, monkeypatch, single_device_mesh
    ):
        del single_device_mesh
        from optimist.training import validation

        model, cfg = shared_tiny_model("flow")
        batch = {
            "actions": jnp.ones((1, cfg.action_horizon, cfg.action_dim)),
            "state": jnp.zeros((1, 4)),
            "action_history": jnp.ones((1, 2, cfg.action_dim)),
            "action_history_is_pad": jnp.asarray([[True, False]]),
            "camera_present": jnp.asarray([[True, False, True]]),
            "arm_present": jnp.asarray([[False, True]]),
        }

        def sample(self, rng, transition, **kwargs):
            for key in ("camera_present", "arm_present", "action_history", "action_history_is_pad"):
                np.testing.assert_array_equal(getattr(transition, key), batch[key])
            return _model.Actions(actions=jnp.repeat(transition.action_history[:, -1:], cfg.action_horizon, axis=1))

        monkeypatch.setattr(type(model), "sample_actions", sample)
        model_def, params = nnx.split(model)
        state = types.SimpleNamespace(model_def=model_def, params=params)
        metrics = validation.action_generation_metrics_step(state, batch, jax.random.key(32))
        assert metrics["action_l1"] == 0

    def test_sample_actions_matches_generate_actions(self, shared_tiny_model, single_device_mesh):
        """The typed seam (`sample_actions`) and the dict-batch seam
        (`generate_actions`) must sample bit-identically off the same rng and inputs."""
        del single_device_mesh
        model, cfg = shared_tiny_model("flow")
        b = 2
        obs = self._ladder_obs(cfg, b=b)
        transition = _value_fn.Transition(observation=obs)
        batch = {
            "observation_video": obs.observation_video,
            "text_embeddings": obs.text_embeddings,
            "text_embeddings_mask": obs.text_embeddings_mask,
        }
        typed_actions = model.sample_actions(jax.random.key(3), transition)
        dict_actions = model.generate_actions(batch, rng=jax.random.key(3), max_actions=b)
        assert dict_actions.actions.shape == (b, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(dict_actions.actions))
        np.testing.assert_array_equal(np.asarray(typed_actions.actions), np.asarray(dict_actions.actions))

    def test_generate_actions_cached_matches_uncached_under_dataset_t0(self, shared_tiny_model, single_device_mesh):
        """The `precompute_main_backbone_kv(video_latents=, timesteps=)` cache path must match the
        uncached per-step forward under `dataset_t0`, where the video-token slot is populated (not
        just mode "none", which `test_mot_flow_cached_and_uncached_sampling_match` already covers)."""
        del single_device_mesh
        model, cfg = shared_tiny_model("flow_dataset_t0")
        b = 2
        obs = self._ladder_obs(cfg, b=b)
        batch = {
            "observation_video": obs.observation_video,
            "text_embeddings": obs.text_embeddings,
            "text_embeddings_mask": obs.text_embeddings_mask,
        }
        future_video_latents = model.encode_prediction_video_latents(
            obs.observation_video,
            jnp.zeros((b, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32),
        )
        cached_actions = model.generate_actions(
            batch,
            rng=jax.random.key(3),
            max_actions=b,
            future_video_latents=future_video_latents,
            cache_main_backbone=True,
        )
        uncached_actions = model.generate_actions(
            batch,
            rng=jax.random.key(3),
            max_actions=b,
            future_video_latents=future_video_latents,
            cache_main_backbone=False,
        )
        np.testing.assert_allclose(
            np.asarray(uncached_actions.actions),
            np.asarray(cached_actions.actions),
            rtol=1e-4,
            atol=5e-4,
        )

    def test_flow_sampling_from_a_serving_cache_over_several_observations_matches_per_group_caching(
        self, shared_tiny_model, single_device_mesh
    ):
        """The experts read the conditional rows of a CFG-built serving cache, one group per observation."""
        del single_device_mesh
        model, cfg = shared_tiny_model("flow_dataset_t0")
        num_observations, group_size = 2, 2
        observation = dataclasses.replace(
            self._ladder_obs(cfg, b=num_observations),
            observation_video=jax.random.uniform(
                jax.random.key(0),
                (num_observations, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width),
                minval=-1.0,
                maxval=1.0,
            ),
            text_embeddings=jax.random.normal(jax.random.key(1), (num_observations, cfg.text_seq_len, cfg.text_dim)),
            negative_text_embeddings=jnp.zeros((num_observations, cfg.text_seq_len, cfg.text_dim)),
            negative_text_embeddings_mask=jnp.ones((num_observations, cfg.text_seq_len), dtype=jnp.bool_),
        )
        grouped = jax.tree.map(lambda leaf: jnp.repeat(leaf, group_size, axis=0), observation)
        future_video_latents = model.encode_prediction_video_latents(
            grouped.observation_video,
            jax.random.uniform(
                jax.random.key(2),
                (num_observations * group_size, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width),
                minval=-1.0,
                maxval=1.0,
            ),
        )
        transition = _value_fn.Transition(observation=grouped)
        serving_cache = model.prepare_serving_cache(observation, classifier_free_guidance_scale=5.0)

        def sample(**kwargs):
            return model.sample_actions(
                jax.random.key(3), transition, num_steps=2, future_video_latents=future_video_latents, **kwargs
            ).actions

        np.testing.assert_allclose(
            sample(serving_cache=serving_cache),
            sample(identical_observation_group_size=group_size),
            rtol=1e-4,
            atol=5e-4,
        )

    def test_sample_actions_uses_uncond_embeddings_when_cfg_scale_positive_without_negatives(
        self, monkeypatch, tiny_config_path, tmp_path, single_device_mesh
    ):
        """cfg_scale > 0 on an Observation carrying no negatives must fall back to the config's
        `uncond_text_embeddings_path` store, mirroring `generate_actions`, rather than raising."""
        del single_device_mesh
        uncond_path = TinyJointModelBuilder.write_uncond_embeddings(tmp_path, 8, 64, mask=np.ones(8, dtype=bool))
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **flow_mot_kwargs(),
            uncond_text_embeddings_path=uncond_path,
            action_classifier_free_guidance_scale=2.0,
        )
        b = 2
        obs = self._ladder_obs(cfg, b=b)
        transition = _value_fn.Transition(observation=obs)
        actions = model.sample_actions(jax.random.key(5), transition)
        assert actions.actions.shape == (b, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(actions.actions))

    def test_action_cfg_scale_independent_of_video_cfg_scale(self, monkeypatch, tiny_config_path, single_device_mesh):
        """`action_classifier_free_guidance_scale` is a separate knob from the video
        `classifier_free_guidance_scale`: a config with the video scale set > 0 must NOT double
        the action-sampling batch while the action knob stays at its 0.0 default, and must double
        it once the action knob is set > 0 — verified by spying on the velocity predictor's
        batch size, with `cache_main_backbone=False` so the un-doubled/doubled batch reaches
        `_predict_action_velocity` directly rather than being folded into a cached K/V."""
        del single_device_mesh
        model_no_action_cfg, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **flow_mot_kwargs(),
            classifier_free_guidance_scale=5.0,
        )
        model_action_cfg, _ = self._build(
            monkeypatch,
            tiny_config_path,
            **flow_mot_kwargs(),
            # video scale left at 0.0 here (unlike model_no_action_cfg above) so this arm's
            # doubling can only be explained by action_classifier_free_guidance_scale, not by
            # accidentally falling back to reading the video knob.
            classifier_free_guidance_scale=0.0,
            action_classifier_free_guidance_scale=2.0,
        )
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            "negative_text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "negative_text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
        }

        captured_batch_sizes: list[int] = []
        original_predict = _action_sampling._predict_action_velocity

        def _spy_predict(self, action_xt, *args, **kwargs):
            captured_batch_sizes.append(action_xt.shape[0])
            return original_predict(self, action_xt, *args, **kwargs)

        monkeypatch.setattr(_action_sampling, "_predict_action_velocity", _spy_predict)

        actions_no_action_cfg = model_no_action_cfg.generate_actions(
            batch, rng=jax.random.key(3), max_actions=b, cache_main_backbone=False
        )
        assert captured_batch_sizes, "the action-flow step was never invoked"
        assert all(batch_size == b for batch_size in captured_batch_sizes)
        assert actions_no_action_cfg.actions.shape == (b, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(actions_no_action_cfg.actions))

        captured_batch_sizes.clear()
        actions_action_cfg = model_action_cfg.generate_actions(
            batch, rng=jax.random.key(3), max_actions=b, cache_main_backbone=False
        )
        assert captured_batch_sizes, "the action-flow step was never invoked"
        assert all(batch_size == 2 * b for batch_size in captured_batch_sizes)
        assert actions_action_cfg.actions.shape == (b, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(actions_action_cfg.actions))

    def test_flow_dataset_t0_reports_training_corruption_metrics(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """The flow (adaln) expert takes a video attention source and the flow arm feeds it.

        The action-flow loss runs through its own dedicated forward rather than the value/video
        one, so the conditioning ladder has to be threaded there too; without it the backbone
        asserts that a "video" attention source requires video_latents on the forward. Training
        corrupts the future and reports it; evaluation stays clean.
        """
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{
                **flow_ladder_kwargs("dataset_t0"),
                "expert_video_conditioning_noise_probability": 1.0,
            },
        )
        transition = make_tiny_transition(cfg)

        _, train_info = model.compute_loss(transition, train=True, rng=jax.random.key(1))
        assert float(train_info["flow/video_conditioning_noisy_fraction"]) == 1.0
        assert float(train_info["flow/video_conditioning_timestep_mean"]) > 0.0

        # Evaluation conditions on the clean dataset future through the flow arm's own forward.
        evaluation_loss, evaluation_info = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        assert evaluation_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(evaluation_loss))
        assert "flow/loss" in evaluation_info
        assert "flow/fusion_canary" in evaluation_info
        assert "value/loss" not in evaluation_info
        assert float(evaluation_info["flow/video_conditioning_noisy_fraction"]) == 0.0
        assert float(evaluation_info["flow/video_conditioning_timestep_mean"]) == 0.0

    @pytest.mark.parametrize("source_gradient", ["live", "stop_gradient"])
    def test_action_flow_trains_on_a_subset_of_the_video_batch(
        self, monkeypatch, tiny_config_path, single_device_mesh, source_gradient
    ):
        """The video loss reads the whole batch and the flow expert, conditioned on the clean dataset future, every
        other sample; its loss reaches the backbone exactly when its attention sources are live."""
        del single_device_mesh
        from maxdiffusion.models.joint.mot_config import MoTSourceSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec

        kwargs = flow_ladder_kwargs("dataset_t0")
        (flow,) = kwargs["mot_config"].experts
        flow = dataclasses.replace(
            flow,
            attention_sources=(
                MoTSourceSpec(gradient=source_gradient),
                MoTSourceSpec(stream="video", gradient=source_gradient),
            ),
        )
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{**kwargs, "mot_config": MoTSpec(experts=(flow,)), "video_loss_weight": 1.0, "action_flow_batch_size": 2},
        )
        transition = make_tiny_transition(cfg, b=4)
        transition = dataclasses.replace(
            transition, action=jnp.arange(4, dtype=jnp.float32)[:, None, None] * jnp.ones_like(transition.action)
        )
        per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(1))
        assert per_sample_loss.shape == (4,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        np.testing.assert_allclose(
            jnp.mean(per_sample_loss), info["video/per_instance_loss_mean"] + info["flow/loss"], rtol=1e-5
        )
        assert float(info["flow/video_conditioning_timestep_mean"]) == 0.0

        observation_latents = model.encode_obs_latents(transition.observation_video)
        inputs = model.prepare_observation_conditioning(
            dataclasses.replace(transition, observation_latents=observation_latents)
        )
        subset_transition, subset_inputs, row_stride = _losses._action_flow_subset(model, transition, inputs)
        assert row_stride == 2
        np.testing.assert_array_equal(subset_transition.action[:, 0, 0], [0.0, 2.0])
        assert subset_inputs.batch_size == 2
        assert subset_inputs.obs_latents.shape[0] == 2

        def action_flow_loss(candidate):
            return candidate.compute_loss(transition, train=True, rng=jax.random.key(1))[1]["flow/loss"]

        gradients = nnx.grad(action_flow_loss)(model)
        backbone_gradients = {key: value for key, value in gradients["backbone"].items() if key != "mot_experts"}
        reaches_backbone = any(jnp.any(gradient != 0) for gradient in jax.tree.leaves(backbone_gradients))
        assert reaches_backbone == (source_gradient == "live")

    def test_action_flow_subset_must_divide_the_batch(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{**flow_ladder_kwargs("dataset_t0"), "video_loss_weight": 1.0, "action_flow_batch_size": 3},
        )
        with pytest.raises(ValueError, match="must divide the batch size 4"):
            model.compute_loss(make_tiny_transition(cfg, b=4), train=True, rng=jax.random.key(1))

    def test_action_flow_subset_config_needs_video_and_action_losses(self):
        from optimist.video_prediction.joint.config import JointVideoModelConfig

        kwargs = flow_ladder_kwargs("dataset_t0")
        with pytest.raises(ValueError, match="need action_flow_batch_size"):
            JointVideoModelConfig(**{**kwargs, "video_loss_weight": 1.0})
        with pytest.raises(ValueError, match="action_flow_batch_size trains video and action flow together"):
            JointVideoModelConfig(**{**kwargs, "video_loss_weight": 0.0, "action_flow_batch_size": 2})

    @pytest.mark.parametrize("video_source_gradient", ["live", "stop_gradient"])
    def test_joint_denoising_trains_actions_on_the_video_loss_forward(
        self, monkeypatch, tiny_config_path, single_device_mesh, video_source_gradient
    ):
        """One forward carries both losses, and the action loss reaches the backbone through the noisy video exactly
        when the expert's video source is live (its observation source is stopped)."""
        del single_device_mesh
        from maxdiffusion.models.joint.mot_config import MoTSourceSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec

        kwargs = flow_ladder_kwargs("joint_denoising")
        (flow,) = kwargs["mot_config"].experts
        flow = dataclasses.replace(
            flow,
            attention_sources=(
                MoTSourceSpec(gradient="stop_gradient"),
                MoTSourceSpec(stream="video", gradient=video_source_gradient),
            ),
        )
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{**kwargs, "mot_config": MoTSpec(experts=(flow,)), "video_loss_weight": 1.0},
        )
        transition = make_tiny_transition(cfg, b=4)
        per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(1))
        assert per_sample_loss.shape == (4,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        np.testing.assert_allclose(
            jnp.mean(per_sample_loss), info["video/per_instance_loss_mean"] + info["flow/loss"], rtol=1e-5
        )
        loss_by_video_sigma_keys = [key for key in info if key.startswith("flow/loss_video_sigma_")]
        assert len(loss_by_video_sigma_keys) == 4
        assert 0.0 <= float(info["flow/video_sigma_below_0_1_fraction"]) <= 1.0

        def action_flow_loss(candidate):
            return candidate.compute_loss(transition, train=True, rng=jax.random.key(1))[1]["flow/loss"]

        gradients = nnx.grad(action_flow_loss)(model)
        backbone_gradients = {key: value for key, value in gradients["backbone"].items() if key != "mot_experts"}
        reaches_backbone = any(jnp.any(gradient != 0) for gradient in jax.tree.leaves(backbone_gradients))
        assert reaches_backbone == (video_source_gradient == "live")

    @pytest.mark.parametrize("coupling", ["independent", "tied"])
    def test_joint_denoising_ties_the_action_timestep_to_the_video_timestep_only_when_coupled(
        self, monkeypatch, tiny_config_path, single_device_mesh, coupling
    ):
        del single_device_mesh

        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{
                **flow_ladder_kwargs("joint_denoising"),
                "video_loss_weight": 1.0,
                "action_timestep_coupling": coupling,
            },
        )
        captured = {}
        original_sample_action_flow = _losses._sample_action_flow
        original_run_video_branch = _losses._run_video_branch

        def sample_action_flow(self, *args, **kwargs):
            outputs = original_sample_action_flow(self, *args, **kwargs)
            captured["action_timestep"] = outputs[0][self.flow_expert_name]["diffusion_timestep"]
            return outputs

        def run_video_branch(self, *args, **kwargs):
            captured["video_timestep"] = kwargs["timestep"]
            return original_run_video_branch(self, *args, **kwargs)

        monkeypatch.setattr(_losses, "_sample_action_flow", sample_action_flow)
        monkeypatch.setattr(_losses, "_run_video_branch", run_video_branch)
        model.compute_loss(make_tiny_transition(cfg, b=4), train=True, rng=jax.random.key(1))

        assert captured["video_timestep"].shape == (4,)
        if coupling == "tied":
            np.testing.assert_allclose(captured["action_timestep"], captured["video_timestep"], rtol=1e-6)
        else:
            assert not np.allclose(captured["action_timestep"], captured["video_timestep"])

    def test_joint_denoising_sampler_one_step_is_one_training_forward(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """With one step per stream, the sampler takes pure noise in both streams through the forward the model
        trained on, at full noise, and steps each straight to clean: noise minus the predicted velocity."""
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{**flow_ladder_kwargs("joint_denoising"), "video_loss_weight": 1.0, "validation_solver": "euler"},
        )
        rows = 2
        batch = {
            "observation_video": jax.random.uniform(
                jax.random.key(7), (rows, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width)
            ),
            "text_embeddings": jax.random.normal(jax.random.key(8), (rows, cfg.text_seq_len, cfg.text_dim)),
            "text_embeddings_mask": jnp.ones((rows, cfg.text_seq_len), dtype=jnp.bool_),
        }
        samples = model.sample_video_and_actions(
            batch, rng=jax.random.key(5), num_video_steps=1, num_action_steps=1, classifier_free_guidance_scale=0.0
        )

        video_noise_rng, action_noise_rng = jax.random.split(jax.random.key(5))
        obs_latents = model.encode_obs_latents(batch["observation_video"])
        _, channels, _, height, width = obs_latents.shape
        video_noise = jax.random.normal(video_noise_rng, (rows, channels, cfg.num_video_latent_frames, height, width))
        action_noise = jax.random.normal(action_noise_rng, (rows, cfg.action_horizon, cfg.action_dim))
        output = model.backbone(
            observation_latents=obs_latents,
            actions=None,
            video_latents=video_noise,
            timesteps=cfg.backbone.generation_timesteps(
                video_noise.shape, cfg.backbone.num_train_timesteps, rows, model.backbone.patch_size
            ),
            cross_attn_context=batch["text_embeddings"],
            cross_attn_mask=batch["text_embeddings_mask"],
            proprio=None,
            deterministic=True,
            flow_expert_inputs={
                model.flow_expert_name: {
                    "noised_input": action_noise[:, None],
                    "diffusion_timestep": jnp.full((rows,), 1000.0),
                }
            },
        )
        np.testing.assert_allclose(samples.video_latents, video_noise - output.video_velocity, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            samples.actions, action_noise - model.action_velocity(output)[:, 0], rtol=1e-5, atol=1e-5
        )

    def test_joint_denoising_sampler_runs_unequal_schedules_with_video_guidance(
        self, monkeypatch, tiny_config_path, single_device_mesh, tmp_path
    ):
        del single_device_mesh
        uncond_path = TinyJointModelBuilder.write_uncond_embeddings(tmp_path, 8, 64, mask=np.ones(8, dtype=bool))
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{
                **flow_ladder_kwargs("joint_denoising"),
                "video_loss_weight": 1.0,
                "validation_solver": "euler",
                "uncond_text_embeddings_path": str(uncond_path),
            },
        )
        rows = 2
        batch = {
            "observation_video": jnp.zeros((rows, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width)),
            "text_embeddings": jax.random.normal(jax.random.key(8), (rows, cfg.text_seq_len, cfg.text_dim)),
            "text_embeddings_mask": jnp.ones((rows, cfg.text_seq_len), dtype=jnp.bool_),
        }
        samples = model.sample_video_and_actions(
            batch, rng=jax.random.key(5), num_video_steps=3, num_action_steps=2, classifier_free_guidance_scale=2.0
        )
        assert samples.video_latents.shape[0] == rows
        assert samples.actions.shape == (rows, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(samples.video_latents))
        assert jnp.all(jnp.isfinite(samples.actions))

    def test_joint_denoising_sample_actions_routes_to_the_joint_sampler(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{**flow_ladder_kwargs("joint_denoising"), "video_loss_weight": 1.0, "validation_solver": "euler"},
        )
        observation = self._ladder_obs(cfg, b=2)
        typed_actions = model.sample_actions(jax.random.key(3), _value_fn.Transition(observation=observation))
        batch = {
            "observation_video": observation.observation_video,
            "text_embeddings": observation.text_embeddings,
            "text_embeddings_mask": observation.text_embeddings_mask,
        }
        joint_samples = model.sample_video_and_actions(batch, rng=jax.random.key(3))
        np.testing.assert_array_equal(typed_actions.actions, joint_samples.actions)
        with pytest.raises(ValueError, match="does not take samples_per_observation"):
            model.sample_actions(
                jax.random.key(3), _value_fn.Transition(observation=observation), samples_per_observation=2
            )

    def test_joint_denoising_sampler_needs_the_joint_mode(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, _ = self._build(monkeypatch, tiny_config_path, **flow_ladder_kwargs("dataset_t0"))
        with pytest.raises(ValueError, match="requires expert_video_conditioning='joint_denoising'"):
            model.sample_video_and_actions({}, rng=jax.random.key(0))

    def test_joint_denoising_needs_the_future_video(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch, tiny_config_path, **{**flow_ladder_kwargs("joint_denoising"), "video_loss_weight": 1.0}
        )
        transition = dataclasses.replace(make_tiny_transition(cfg, b=4), prediction_video=None, video_latents=None)
        with pytest.raises(ValueError, match="must have prediction_video or video_latents"):
            model.compute_loss(transition, train=True, rng=jax.random.key(1))

    def test_joint_denoising_config_rejects_missing_losses_and_unsupported_settings(self):
        from optimist.video_prediction.joint.config import JointVideoModelConfig

        kwargs = {**flow_ladder_kwargs("joint_denoising"), "video_loss_weight": 1.0}
        JointVideoModelConfig(**kwargs)
        with pytest.raises(ValueError, match="trains video and actions in one forward"):
            JointVideoModelConfig(**{**kwargs, "video_loss_weight": 0.0})
        with pytest.raises(ValueError, match="does not support action_flow_batch_size"):
            JointVideoModelConfig(**{**kwargs, "action_flow_batch_size": 2})
        with pytest.raises(ValueError, match="does not support flow_expert_future_dropout_probability"):
            JointVideoModelConfig(**{**kwargs, "flow_expert_future_dropout_probability": 0.25})
        with pytest.raises(ValueError, match="applies only to expert_video_conditioning='joint_denoising'"):
            JointVideoModelConfig(
                **{
                    **flow_ladder_kwargs("dataset_t0"),
                    "video_loss_weight": 0.0,
                    "action_timestep_coupling": "tied",
                }
            )

    def test_prompt_packing_groups_must_stay_on_one_device(self):
        import types

        from optimist.training import sharding as training_sharding

        model = types.SimpleNamespace(config=types.SimpleNamespace(latent_text_group_size=4))
        with training_sharding.set_mesh(training_sharding.make_mesh(num_fsdp_devices=1)):
            _losses._check_latent_text_groups_stay_on_device(model, 8, "batch")
            with pytest.raises(ValueError, match="must divide each device's share of the batch"):
                _losses._check_latent_text_groups_stay_on_device(model, 6, "batch")

    def test_mot_value_dataset_t0_partial_depth_compute_loss_runs(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **ladder_kwargs("dataset_t0", num_layers=1),
        )
        transition = make_tiny_transition(cfg)
        per_sample_loss, info = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        assert len(model.backbone.mot_experts[0].layers) == 1
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "value/loss" in info

    def test_feature_only_partial_depth_omits_unused_backbone_and_video_head(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh

        from optimist.training.config.configs import ltx as _ltx_configs

        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **{
                **flow_ladder_kwargs("dataset_t0", num_layers=1),
                "backbone_feature_depth": 1,
                "action_horizon": 90,
            },
        )
        assert len(model.backbone.blocks) == 1
        assert len(model.backbone.mot_experts[0].layers) == 1
        assert model.backbone.action_horizon == 90
        assert model.backbone.norm_out is None
        assert model.backbone.proj_out is None
        assert model.backbone.scale_shift_table is None
        for path, parameter in nnx.state(model, nnx.Param).flat_state():
            path_string = "/".join(str(part) for part in path)
            is_expert_parameter = "backbone/mot_experts/" in path_string
            assert _ltx_configs.MOT_EXPERTS_ONLY_FREEZE_FILTER(path, parameter) is not is_expert_parameter
        # Polyak target experts are not frozen either: a frozen one would be rounded through bfloat16 at init.
        assert not _ltx_configs.MOT_EXPERTS_ONLY_FREEZE_FILTER(
            ("backbone", "mot_target_experts", 0, "kernel"), nnx.Param(jnp.zeros(()))
        )

        transition = make_tiny_transition(cfg)
        per_sample_loss, info = model.compute_loss(transition, train=True, rng=jax.random.key(1))
        assert per_sample_loss.shape == (2,)
        assert jnp.all(jnp.isfinite(per_sample_loss))
        assert "flow/loss" in info

        with pytest.raises(ValueError, match="feature-only partial-depth backbone"):
            model.generate_latents({}, rng=jax.random.key(2), max_videos=1)

    def test_flow_dataset_t0_requires_prediction_video(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh

        model, cfg = shared_tiny_model("flow_dataset_t0")
        transition = dataclasses.replace(make_tiny_transition(cfg), prediction_video=None)
        with pytest.raises(AssertionError, match=r"requires Transition\.prediction_video"):
            model.compute_loss(transition, train=False, rng=jax.random.key(1))

    def test_flow_expert_video_conditioning_none_keeps_the_flow_rng_stream(
        self, monkeypatch, shared_tiny_model, single_device_mesh
    ):
        """Mode 'none' (the default) leaves the FLOW arm's rng stream exactly where it was before the ladder.

        The flow arm consults the conditioning ladder before sampling the action noise, so a stray
        rng draw there would silently reshuffle every existing BC run. This anchors the key that
        actually reaches `_sample_action_flow` against the pre-ladder stream, and checks that the
        tmax-noise sampler never fires.
        """
        del single_device_mesh
        shared_model, cfg = shared_tiny_model("flow")
        assert cfg.expert_video_conditioning == "none"
        model = nnx.clone(shared_model)

        noise_calls: list[int] = []
        original_sampler = model.sample_tmax_noise_latents

        def _spy_tmax(rng, obs_latents):
            noise_calls.append(1)
            return original_sampler(rng, obs_latents)

        monkeypatch.setattr(model, "sample_tmax_noise_latents", _spy_tmax)

        flow_keys: list[jnp.ndarray] = []
        original_sample_flow = _losses._sample_action_flow

        def _spy_flow(model, rng, transition, inputs, *, train):
            flow_keys.append(rng)
            return original_sample_flow(model, rng, transition, inputs, train=train)

        monkeypatch.setattr(_losses, "_sample_action_flow", _spy_flow)

        loss, info = model.compute_loss(make_tiny_transition(cfg), train=False, rng=jax.random.key(7))

        assert not noise_calls
        assert jnp.all(jnp.isfinite(loss))
        assert "flow/loss" in info
        # The pre-ladder stream: compute_loss splits its rng once, and the flow arm consumes the
        # second half.
        assert len(flow_keys) == 1
        expected_flow_key = jax.random.split(jax.random.key(7))[1]
        assert jnp.array_equal(jax.random.key_data(flow_keys[0]), jax.random.key_data(expected_flow_key))

    def test_generate_actions_none_feeds_no_video_tokens(self, monkeypatch, shared_tiny_model, single_device_mesh):
        """Mode 'none' (the default) draws no tmax noise and feeds no video tokens to the action forward.

        The structural invariant has teeth that output checks lack: this fixture is float32
        throughout, so replacing the empty slot with concrete zeros would move no output bit while
        still changing the attention token count.
        """
        del single_device_mesh
        shared_model, cfg = shared_tiny_model("flow")
        model = nnx.clone(shared_model)
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
        }

        noise_calls: list[int] = []
        original_sampler = model.sample_tmax_noise_latents

        def _spy_tmax(rng, obs_latents):
            noise_calls.append(1)
            return original_sampler(rng, obs_latents)

        monkeypatch.setattr(model, "sample_tmax_noise_latents", _spy_tmax)

        step_kwargs: list[dict] = []
        original_predict = _action_sampling._predict_action_velocity

        def _spy_predict(self, *args, **kwargs):
            step_kwargs.append(kwargs)
            return original_predict(self, *args, **kwargs)

        monkeypatch.setattr(_action_sampling, "_predict_action_velocity", _spy_predict)

        actions = model.generate_actions(batch, rng=jax.random.key(3), max_actions=b)

        assert not noise_calls
        assert jnp.all(jnp.isfinite(actions.actions))
        assert step_kwargs, "the action-flow step was never invoked"
        for captured in step_kwargs:
            assert captured["video_latents"] is None
            assert captured["video_timesteps"] is None

    def test_generate_actions_dataset_t0_requires_future_latents(self, shared_tiny_model, single_device_mesh):
        """Deployment must never silently teacher-force the batch's ground-truth futures."""
        del single_device_mesh
        model, cfg = shared_tiny_model("flow_dataset_t0")
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
        }
        with pytest.raises(ValueError, match="future_video_latents"):
            model.generate_actions(batch, rng=jax.random.key(3), max_actions=b)

        latent_shape = (b, cfg.latent_channels, 1, cfg.pixel_height // 8, cfg.pixel_width // 8)
        actions = model.generate_actions(
            batch,
            rng=jax.random.key(3),
            max_actions=b,
            future_video_latents=jnp.zeros(latent_shape, dtype=jnp.float32),
        )
        assert actions.actions.shape == (b, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(actions.actions))

    def test_generate_actions_rejects_future_latents_when_unused(
        self, monkeypatch, tiny_config_path, shared_tiny_model, single_device_mesh
    ):
        """Modes that consume no external futures reject them rather than ignoring them."""
        del single_device_mesh
        model_none, cfg = shared_tiny_model("flow")
        model_tmax, _ = self._build(monkeypatch, tiny_config_path, **flow_ladder_kwargs("noise_tmax"))
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
        }
        latent_shape = (b, cfg.latent_channels, 1, cfg.pixel_height // 8, cfg.pixel_width // 8)
        for model in (model_none, model_tmax):
            with pytest.raises(ValueError, match="consumes no external future latents"):
                model.generate_actions(
                    batch,
                    rng=jax.random.key(3),
                    max_actions=b,
                    future_video_latents=jnp.zeros(latent_shape, dtype=jnp.float32),
                )

        # noise_tmax samples its own conditioning model-side, so it needs no argument.
        actions = model_tmax.generate_actions(batch, rng=jax.random.key(3), max_actions=b)
        assert jnp.all(jnp.isfinite(actions.actions))

    def test_flow_dataset_t0_conditioning_moves_actions(self, shared_tiny_model, single_device_mesh):
        """The video source really routes the future latents into the sampled actions.

        Injected through the origin-agnostic `future_video_latents` seam rather than through
        `prediction_video` pixels: the fake VAE zeroes every encode, so a pixel perturbation would
        be invisible on the far side of the encode.
        """
        del single_device_mesh
        model, cfg = shared_tiny_model("flow_dataset_t0")
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
        }
        latent_shape = (b, cfg.latent_channels, 1, cfg.pixel_height // 8, cfg.pixel_width // 8)
        actions_zeros = model.generate_actions(
            batch,
            rng=jax.random.key(5),
            max_actions=b,
            future_video_latents=jnp.zeros(latent_shape, dtype=jnp.float32),
        )
        actions_ones = model.generate_actions(
            batch,
            rng=jax.random.key(5),
            max_actions=b,
            future_video_latents=jnp.ones(latent_shape, dtype=jnp.float32),
        )
        assert jnp.all(jnp.isfinite(actions_zeros.actions))
        assert jnp.all(jnp.isfinite(actions_ones.actions))
        assert not jnp.array_equal(actions_zeros.actions, actions_ones.actions)

    def test_generate_actions_cfg_doubles_video_latents(self, monkeypatch, shared_tiny_model, single_device_mesh):
        """Under CFG the futures are duplicated across the cond/uncond halves.

        They are structural conditioning, identical in both halves like the observation latents —
        only the text condition differs. Passing them to the cond half alone would make the "uncond"
        branch a different model (a different token count) rather than a text-drop. Runs with
        `cache_main_backbone=False` so the per-step forward is observed directly — with caching on,
        the video tokens are folded into `precompute_main_backbone_kv` once and never reach the
        per-step `_predict_action_velocity` call this test spies on.
        """
        del single_device_mesh
        model, cfg = shared_tiny_model("flow_dataset_t0")
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            # The tiny config sets no uncond_text_embeddings_path, so CFG needs batch negatives.
            "negative_text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "negative_text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
        }
        latent_shape = (b, cfg.latent_channels, 1, cfg.pixel_height // 8, cfg.pixel_width // 8)

        captured: list[dict] = []
        original_predict = _action_sampling._predict_action_velocity

        def _spy_predict(self, *args, **kwargs):
            captured.append(kwargs)
            return original_predict(self, *args, **kwargs)

        monkeypatch.setattr(_action_sampling, "_predict_action_velocity", _spy_predict)

        actions = model.generate_actions(
            batch,
            rng=jax.random.key(5),
            max_actions=b,
            classifier_free_guidance_scale=2.0,
            future_video_latents=jnp.ones(latent_shape, dtype=jnp.float32),
            cache_main_backbone=False,
        )

        assert captured, "the action-flow step was never invoked"
        assert captured[0]["video_latents"].shape[0] == 2 * b
        assert captured[0]["video_timesteps"].shape == (2 * b,)
        # The CFG combine slices back to the un-doubled batch.
        assert actions.actions.shape == (b, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(actions.actions))

    def test_encode_prediction_video_latents_matches_training_encode(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """The diagnostic's teacher-forcing encode is the exact encode training runs.

        Uses the content-dependent prefix-mean VAE and random frames: with the zero-returning fake
        VAE any two encodes of the right shape would compare equal.
        """
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **flow_ladder_kwargs("dataset_t0"),
            install_vae=install_prefix_mean_vae,
        )
        b = 2
        obs_video = jax.random.uniform(
            jax.random.key(0), (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), minval=-1.0, maxval=1.0
        )
        pred_video = jax.random.uniform(
            jax.random.key(1), (b, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), minval=-1.0, maxval=1.0
        )

        latents = model.encode_prediction_video_latents(obs_video, pred_video)
        assert latents.shape == (b, cfg.latent_channels, 1, cfg.pixel_height // 8, cfg.pixel_width // 8)
        assert not jnp.allclose(latents, latents[:, :, :, :1, :1])
        assert jnp.array_equal(latents, model._encode_observation_and_prediction_video(obs_video, pred_video)[1])

    def test_flow_idm_param_tree_matches_flow_bc(self, shared_tiny_model, single_device_mesh):
        """A video attention source only ROUTES the base backbone's already-projected video K/V,
        so it adds no parameters: the IDM flow config's parameter tree is identical to the plain
        flow-BC config's, and checkpoints stay interchangeable between the two in both directions.
        """
        del single_device_mesh
        idm, _ = shared_tiny_model("flow_dataset_t0")
        flow_bc, _ = shared_tiny_model("flow")

        def _leaf_shapes(model):
            return {
                jax.tree_util.keystr(key_path): leaf.shape
                for key_path, leaf in jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.Param))[0]
            }

        assert _leaf_shapes(idm) == _leaf_shapes(flow_bc)

    def test_samples_per_observation_draws_n_candidates_from_one_observation(
        self, shared_tiny_model, single_device_mesh
    ):
        """`samples_per_observation=N` on a single (unreplicated) observation must produce the
        same shape as replicating that observation N-wide and drawing one sample each — the
        contract `BestOfNMotPolicy`'s fast path relies on under `expert_video_conditioning="none"`."""
        del single_device_mesh
        model, cfg = shared_tiny_model("flow")
        observation = _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((1, 1), dtype=jnp.float32),
            text_embeddings=jnp.zeros((1, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((1, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (1, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
        )
        num_samples = 3
        transition = _value_fn.Transition(observation=observation)
        actions = model.sample_actions(jax.random.key(5), transition, samples_per_observation=num_samples)
        assert actions.actions.shape == (num_samples, cfg.action_horizon, cfg.action_dim)
        assert jnp.all(jnp.isfinite(actions.actions))
        # Distinct samples, not num_samples copies of one draw.
        assert not np.allclose(np.asarray(actions.actions[0]), np.asarray(actions.actions[1]))

    def test_samples_per_observation_rejects_uncached_backbone(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("flow")
        observation = _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((1, 1), dtype=jnp.float32),
            text_embeddings=jnp.zeros((1, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((1, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (1, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
        )
        transition = _value_fn.Transition(observation=observation)
        with pytest.raises(ValueError, match="cache_main_backbone=True"):
            model.sample_actions(jax.random.key(5), transition, samples_per_observation=2, cache_main_backbone=False)

    def test_samples_per_observation_rejects_future_video_latents(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("flow_dataset_t0")
        obs = self._ladder_obs(cfg, b=1)
        future_video_latents = model.encode_prediction_video_latents(
            obs.observation_video,
            jnp.zeros((1, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32),
        )
        transition = _value_fn.Transition(observation=obs)
        with pytest.raises(ValueError, match="future_video_latents"):
            model.sample_actions(
                jax.random.key(5),
                transition,
                samples_per_observation=2,
                future_video_latents=future_video_latents,
            )

    def test_samples_per_observation_rejects_noise_tmax(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, **flow_ladder_kwargs("noise_tmax"))
        obs = self._ladder_obs(cfg, b=1)
        transition = _value_fn.Transition(observation=obs)
        with pytest.raises(ValueError, match="noise_tmax"):
            model.sample_actions(jax.random.key(5), transition, samples_per_observation=2)

    def test_expert_depth_truncation_kwargs_gate(self, shared_tiny_model, single_device_mesh):
        """`expert_depth_truncation_kwargs` fires only for a MoT backbone whose layout is not
        "actions_and_readout" and whose video head goes unread (video_loss_weight == 0, or the video loss
        runs in its own forward under joint_expert_pass="separate"); every other combination is a no-op."""
        del single_device_mesh
        flow_model, flow_cfg = shared_tiny_model("flow")
        assert flow_model.expert_depth_truncation_kwargs() == {"truncate_to_expert_depth": True}

        flow_layout = flow_model.backbone.candidate_action_token_layout
        assert flow_layout != "actions_and_readout"

        def truncation_kwargs(*, mot_config, video_loss_weight, layout, joint_expert_pass="folded"):
            model = types.SimpleNamespace(
                config=types.SimpleNamespace(
                    mot_config=mot_config, video_loss_weight=video_loss_weight, joint_expert_pass=joint_expert_pass
                ),
                backbone=types.SimpleNamespace(candidate_action_token_layout=layout),
            )
            return _joint_model.JointVideoModel.expert_depth_truncation_kwargs(model)

        mot_config = flow_cfg.mot_config
        assert truncation_kwargs(mot_config=mot_config, video_loss_weight=1.0, layout=flow_layout) == {}
        assert truncation_kwargs(mot_config=None, video_loss_weight=0.0, layout=flow_layout) == {}
        assert truncation_kwargs(mot_config=mot_config, video_loss_weight=0.0, layout="actions_and_readout") == {}
        assert truncation_kwargs(
            mot_config=mot_config, video_loss_weight=1.0, layout=flow_layout, joint_expert_pass="separate"
        ) == {"truncate_to_expert_depth": True}
        assert (
            truncation_kwargs(
                mot_config=mot_config,
                video_loss_weight=1.0,
                layout="actions_and_readout",
                joint_expert_pass="separate",
            )
            == {}
        )

    def test_generate_future_latents_shape_and_guards(
        self, monkeypatch, tiny_config_path, shared_tiny_model, single_device_mesh
    ):
        """`generate_future_latents` takes a typed `Observation` (the same contract
        `sample_actions`/`compute_value` use, not a dict batch) and, under a dataset_t0 flow
        config, its futures have the exact geometry `dataset_t0` experts were trained on
        (`encode_prediction_video_latents`'s output shape). A mixed-duration source video model
        uses its zero-duration observation-only branch."""
        del single_device_mesh
        model, cfg = shared_tiny_model("flow_dataset_t0")
        b = 2
        obs = self._ladder_obs(cfg, b=b)
        pred_video = jnp.zeros((b, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32)
        futures = model.generate_future_latents(obs, rng=jax.random.key(2))
        assert futures.shape == model.encode_prediction_video_latents(obs.observation_video, pred_video).shape
        assert jnp.all(jnp.isfinite(futures))

        vco_model, _ = self._build(
            monkeypatch,
            tiny_config_path,
            **{
                **flow_ladder_kwargs("dataset_t0"),
                "video_conditions_on_actions": True,
                "video_conditioning_action_horizon": cfg.action_horizon,
                "video_action_conditioning_durations_seconds": (0.0, 1.0),
                "video_action_conditioning_probabilities": (0.5, 0.5),
                "prediction_video_offsets": tuple(round(0.1 * (i + 1), 4) for i in range(cfg.pred_num_frames)),
            },
        )
        mixed_action_futures = vco_model.generate_future_latents(obs, rng=jax.random.key(0))
        assert mixed_action_futures.shape == futures.shape
        assert jnp.all(jnp.isfinite(mixed_action_futures))

    def test_generate_future_latents_accepts_video_sample_kwargs_with_iid_noise_per_row(
        self, shared_tiny_model, single_device_mesh
    ):
        """`MotPolicy`/`BestOfNMotPolicy` splat `video_sample_kwargs` straight into
        `generate_future_latents(observation, rng=video_rng, **video_sample_kwargs)`, so the dict's
        key must be a real keyword-only parameter of this method (regression test for the
        `num_steps` vs `num_inference_steps_override` mismatch that raised `TypeError` at serving
        time). The futures match the dataset_t0 value expert's training geometry, and identical
        input rows do not produce identical futures: the noise `xt` draw inside `generate_latents`
        is one call over the whole batch axis, i.i.d. per row, not a single draw broadcast across
        the batch."""
        del single_device_mesh
        model, cfg = shared_tiny_model("value_dataset_t0")
        num_rows = 3
        obs = self._ladder_obs(cfg, b=num_rows)
        video_sample_kwargs = {"num_inference_steps_override": 1}
        futures = model.generate_future_latents(obs, rng=jax.random.key(0), **video_sample_kwargs)
        expected_shape = model.encode_prediction_video_latents(
            obs.observation_video,
            jnp.zeros((num_rows, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32),
        ).shape
        assert futures.shape == expected_shape
        assert jnp.all(jnp.isfinite(futures))
        assert not jnp.array_equal(futures[0], futures[1])
        assert not jnp.array_equal(futures[1], futures[2])
        assert not jnp.array_equal(futures[0], futures[2])

    def test_action_generation_metrics_step_reports_l1_mse_and_per_dim(self, shared_tiny_model, single_device_mesh):
        """The trainer's action-generation diagnostic returns a deterministic metric
        set — scalar action_l1/action_mse plus exactly one per-dim key per action
        dim — even though the sampled actions themselves are not deterministic.
        Reuses the flow-only MoT smoke config and action-sampling batch (with an
        action target added). Exercises the real `action_generation_metrics_step`: CFG-off
        `sample_actions` + the L1/MSE/per-dim assembly + the TrainState plumbing."""
        del single_device_mesh
        import optax

        import optimist.training.utils as training_utils
        from optimist.training.validation import action_generation_metrics_step

        model, cfg = shared_tiny_model("flow")
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "state": jnp.zeros((b, 1), dtype=jnp.float32),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        }
        model_def, params = nnx.split(model)
        state = training_utils.TrainState(
            step=jnp.asarray(0, dtype=jnp.int32),
            params=params,
            model_def=model_def,
            opt_state=optax.identity().init(params),
            tx=optax.identity(),
            ema_decay=None,
        )
        metrics = action_generation_metrics_step(state, batch, jax.random.key(0))

        assert metrics["action_l1"].shape == ()
        assert metrics["action_mse"].shape == ()
        assert jnp.isfinite(metrics["action_l1"])
        assert jnp.isfinite(metrics["action_mse"])
        per_dim_keys = sorted(k for k in metrics if k.startswith("action_l1_per_dim/"))
        assert per_dim_keys == [f"action_l1_per_dim/dim{i:02d}" for i in range(cfg.action_dim)]
        assert all(jnp.isfinite(metrics[k]) for k in per_dim_keys)

    def test_action_generation_metrics_step_teacher_forces_dataset_futures(self, shared_tiny_model, single_device_mesh):
        """The trainer's diagnostic teacher-forces the dataset futures under dataset_t0.

        `compute_sampling_loss` refuses to derive the futures itself, so the diagnostic has to
        supply them via `_teacher_forced_future_video_latents`; a config that conditions on futures
        but whose batch omits the view must fail loudly rather than score a differently-conditioned
        model.
        """
        del single_device_mesh
        import optax

        import optimist.training.utils as training_utils
        from optimist.training.validation import action_generation_metrics_step

        model, cfg = shared_tiny_model("flow_dataset_t0")
        b = 2
        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "state": jnp.zeros((b, 1), dtype=jnp.float32),
            "prediction_video": jnp.zeros(
                (b, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        }
        model_def, params = nnx.split(model)
        state = training_utils.TrainState(
            step=jnp.asarray(0, dtype=jnp.int32),
            params=params,
            model_def=model_def,
            opt_state=optax.identity().init(params),
            tx=optax.identity(),
            ema_decay=None,
        )
        metrics = action_generation_metrics_step(state, batch, jax.random.key(0))

        assert metrics["action_l1"].shape == ()
        assert jnp.isfinite(metrics["action_l1"])
        assert jnp.isfinite(metrics["action_mse"])
        per_dim_keys = sorted(k for k in metrics if k.startswith("action_l1_per_dim/"))
        assert per_dim_keys == [f"action_l1_per_dim/dim{i:02d}" for i in range(cfg.action_dim)]

        batch_without_futures = {k: v for k, v in batch.items() if k != "prediction_video"}
        with pytest.raises(ValueError, match="expert_video_conditioning='dataset_t0'"):
            action_generation_metrics_step(state, batch_without_futures, jax.random.key(0))

    def test_action_generation_metrics_step_prefers_precomputed_video_latents(
        self, monkeypatch, shared_tiny_model, single_device_mesh
    ):
        """A `_rdvid`-family batch built from a latent-queue bundle carries `video_latents` and no
        `prediction_video` (the store strips that view — see `_effective_image_views`). The trainer's
        diagnostic must still teacher-force the dataset futures through this door, without calling
        the on-device encode `test_action_generation_metrics_step_teacher_forces_dataset_futures`
        exercises.
        """
        del single_device_mesh
        import optax

        import optimist.training.utils as training_utils
        from optimist.training.validation import action_generation_metrics_step

        model, cfg = shared_tiny_model("flow_dataset_t0")
        b = 2
        # The exact shape `encode_prediction_video_latents` produces for this config, reused as the
        # batch's precomputed store output so this test only exercises the precomputed-vs-encode
        # dispatch, not the encode itself (already covered by the sibling test above).
        video_latents = model.encode_prediction_video_latents(
            jnp.zeros((b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32),
            jnp.zeros((b, 3, cfg.pred_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32),
        )
        # Class-level, not instance-level: `action_generation_metrics_step` does `nnx.merge(
        # state.model_def, state.params)`, reconstructing a fresh model instance from the split
        # below — an instance-attribute monkeypatch would not survive that reconstruction, so the
        # spy has to live on the type instead (the same pattern
        # `test_generate_actions_none_feeds_no_video_tokens` uses for a similarly-reconstructed model).
        encode_calls: list[int] = []
        original_encode = type(model).encode_prediction_video_latents

        def _spy_encode(self, *args, **kwargs):
            encode_calls.append(1)
            return original_encode(self, *args, **kwargs)

        monkeypatch.setattr(type(model), "encode_prediction_video_latents", _spy_encode)

        batch = {
            "observation_video": jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
            "state": jnp.zeros((b, 1), dtype=jnp.float32),
            "video_latents": video_latents,
            "text_embeddings": jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        }
        model_def, params = nnx.split(model)
        state = training_utils.TrainState(
            step=jnp.asarray(0, dtype=jnp.int32),
            params=params,
            model_def=model_def,
            opt_state=optax.identity().init(params),
            tx=optax.identity(),
            ema_decay=None,
        )
        metrics = action_generation_metrics_step(state, batch, jax.random.key(0))

        assert metrics["action_l1"].shape == ()
        assert jnp.isfinite(metrics["action_l1"])
        assert not encode_calls, "the store already supplied video_latents; the on-device encode must not run"

    def test_mot_flow_mask_requires_action_is_pad(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, **flow_mot_kwargs(mask_padded_actions=True))
        transition = make_tiny_transition(cfg)  # no action_is_pad
        with pytest.raises(ValueError, match="action_is_pad is None"):
            model.compute_loss(transition, train=False, rng=jax.random.key(1))

    def test_mot_flow_compute_value_requires_value_expert(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        from optimist.models.model import Observation

        model, cfg = shared_tiny_model("flow")
        b = 2
        obs = Observation(
            images={},
            image_masks={},
            state=jnp.zeros((b, 4), dtype=jnp.float32),
            text_embeddings=jnp.zeros((b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((b, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=jnp.zeros(
                (b, 3, cfg.obs_num_frames, cfg.pixel_height, cfg.pixel_width), dtype=jnp.float32
            ),
        )
        action = jnp.zeros((b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32)
        with pytest.raises(ValueError, match="value_function_config"):
            model.compute_value(obs, action=action)

    def test_reduce_action_flow_mse_masks_padded_steps(self):
        # A partially padded chunk is still supervised on its non-padded steps
        # (per-step valid-weighted mean), not dropped.

        pred = jnp.zeros((1, 4, 2), dtype=jnp.float32)
        # per-step MSE = [0, 1, 1, 1] (step 0 has zero error, steps 1..3 error 1).
        target = jnp.ones((1, 4, 2), dtype=jnp.float32).at[0, 0, :].set(0.0)
        unmasked = _losses._ActionLossMasks(step_is_pad=None, dim_is_scored=None)
        assert float(_losses._reduce_action_flow_mse(pred, target, unmasked)[0]) == pytest.approx(0.75)
        # Only step 0 valid (steps 1..3 padded) -> loss is step 0's (0.0).
        only_step0_valid = _losses._ActionLossMasks(
            step_is_pad=jnp.array([[False, True, True, True]]), dim_is_scored=None
        )
        assert float(_losses._reduce_action_flow_mse(pred, target, only_step0_valid)[0]) == pytest.approx(0.0)
        # Only steps 1..3 valid (step 0 padded) -> loss is their mean (1.0).
        steps123_valid = _losses._ActionLossMasks(
            step_is_pad=jnp.array([[True, False, False, False]]), dim_is_scored=None
        )
        assert float(_losses._reduce_action_flow_mse(pred, target, steps123_valid)[0]) == pytest.approx(1.0)

    def test_action_losses_average_only_scored_dimensions(self):
        # Each step's loss is the mean over the sample's scored dimensions; an unscored dimension's error never
        # counts, and every dimension scored equals no mask at all.

        pred = jnp.zeros((2, 3, 4), dtype=jnp.float32)
        # Dimension 3 carries a large error; dimensions 0..2 an error of 1 (sample 0) or 2 (sample 1).
        target = jnp.concatenate(
            [jnp.ones((2, 3, 3)) * jnp.array([1.0, 2.0])[:, None, None], jnp.full((2, 3, 1), 10.0)], axis=2
        )
        step_is_pad = jnp.array([[False, False, True], [False, False, False]])
        last_dim_unscored = jnp.array([[True, True, True, False], [True, True, True, False]])
        masked = _losses._ActionLossMasks(step_is_pad=step_is_pad, dim_is_scored=last_dim_unscored)
        np.testing.assert_allclose(_losses._reduce_action_l1(pred, target, masked), [1.0, 2.0])
        np.testing.assert_allclose(_losses._reduce_action_flow_mse(pred, target, masked), [1.0, 4.0])
        all_scored = _losses._ActionLossMasks(step_is_pad=step_is_pad, dim_is_scored=jnp.ones((2, 4), dtype=bool))
        unmasked = _losses._ActionLossMasks(step_is_pad=step_is_pad, dim_is_scored=None)
        np.testing.assert_allclose(
            _losses._reduce_action_l1(pred, target, all_scored),
            _losses._reduce_action_l1(pred, target, unmasked),
            rtol=1e-6,
        )
        # A sample with no scored dimension contributes zero loss rather than NaN.
        nothing_scored = _losses._ActionLossMasks(step_is_pad=None, dim_is_scored=jnp.zeros((2, 4), dtype=bool))
        np.testing.assert_array_equal(_losses._reduce_action_l1(pred, target, nothing_scored), [0.0, 0.0])


# -----------------------------------------------------------------------------
# Joint training with a separate expert pass
# -----------------------------------------------------------------------------


class TestJointExpertPassSeparate:
    """`joint_expert_pass="separate"`: the video loss trains the whole backbone while the experts run their own
    expert-only forward on the same parameters, as a frozen-backbone expert recipe does.

    The tiny backbone has two blocks and its experts reach only the first, so the expert pass must stop
    after block 0 while the video pass uses both.
    """

    HIDDEN_DIM = 32

    @staticmethod
    def _experts_mot_config(
        *, video_source: bool, with_value: bool = True, with_flow: bool = True, gradient: str = "stop_gradient"
    ):
        """A flow and a value expert reading the first backbone block through `gradient` sources."""
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
        from maxdiffusion.models.joint.mot_config import MoTSourceSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec
        from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
        from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

        hidden_dim = TestJointExpertPassSeparate.HIDDEN_DIM
        sources = (MoTSourceSpec(stream="obs", gradient=gradient),)
        if video_source:
            sources += (MoTSourceSpec(stream="video", gradient=gradient),)
        flow = MoTExpertSpec(
            name="flow",
            hidden_dim=hidden_dim,
            ffn_dim=2 * hidden_dim,
            attention_sources=sources,
            token_inputs=(MoTNoisedActionTokenInputSpec(),),
            readouts=(),
            velocity_heads=(MoTVelocityHeadSpec(),),
            modulation="adaln",
            timestep_conditioning=MoTTimestepConditioningSpec(freq_dim=32),
            num_layers=1,
        )
        value = MoTExpertSpec(
            name="value", hidden_dim=hidden_dim, ffn_dim=2 * hidden_dim, attention_sources=sources, num_layers=1
        )
        experts = (flow,) * with_flow + (value,) * with_value
        return MoTSpec(experts=experts)

    @staticmethod
    def _value_function_config():
        from optimist.value_functions.heads import RegressionHeadConfig
        from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
        from optimist.value_functions.value_function import MCValueFunctionConfig

        return MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(
                feature_dim=TestJointExpertPassSeparate.HIDDEN_DIM, action_horizon=4, action_conditioned=True
            ),
            head_config=RegressionHeadConfig(),
        )

    @classmethod
    def _separate_kwargs(cls, **overrides):
        return {
            "mot_config": cls._experts_mot_config(video_source=True),
            "value_function_config": cls._value_function_config(),
            "predict_actions": True,
            "mask_padded_actions": False,
            "expert_video_conditioning": "dataset_t0",
            "joint_expert_pass": "separate",
            "external_video_latents": True,
            "video_loss_weight": 1.0,
            **overrides,
        }

    @classmethod
    def _video_only_kwargs(cls):
        """The video-only reference: the same experts with their losses off, so only the folded video forward trains."""
        return {
            "mot_config": cls._experts_mot_config(video_source=False),
            "value_function_config": cls._value_function_config(),
            "predict_actions": True,
            "mask_padded_actions": False,
            "external_video_latents": True,
            "video_loss_weight": 1.0,
            "value_loss_weight": 0.0,
            "flow_loss_weight": 0.0,
        }

    @classmethod
    def _frozen_backbone_kwargs(cls):
        """The frozen-backbone expert recipe: a feature-only backbone, no video loss, clean futures."""
        return {
            **cls._separate_kwargs(joint_expert_pass="folded", video_loss_weight=0.0),
            "backbone_feature_depth": 1,
        }

    def _build(self, monkeypatch, tiny_config_path, **overrides):
        return TinyJointModelBuilder().build_model(monkeypatch, tiny_config_path, **overrides)

    @staticmethod
    def _transition(cfg, *, b: int = 2):
        """A batch with random external latents and actions, so every loss has a nonzero gradient."""
        keys = jax.random.split(jax.random.key(11), 4)
        spec = cfg.external_video_latents_spec(batch_size=b)
        transition = make_tiny_transition(cfg, b=b)
        text = jax.random.normal(keys[3], (b, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32)
        return dataclasses.replace(
            transition,
            observation=dataclasses.replace(transition.observation, text_embeddings=text),
            action=jax.random.normal(keys[2], (b, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
            observation_latents=jax.random.normal(keys[0], spec["observation_latents"].shape, dtype=jnp.float32),
            video_latents=jax.random.normal(keys[1], spec["video_latents"].shape, dtype=jnp.float32),
            video_latents_is_pad=jnp.zeros(spec["video_latents_is_pad"].shape, dtype=jnp.bool_),
        )

    @staticmethod
    def _copy_shared_params(source, destination) -> None:
        """Copy every parameter `destination` has from `source`; the destination may have fewer."""
        from flax import nnx

        source_params = dict(nnx.to_flat_state(nnx.state(source, nnx.Param)))
        copied = [(path, source_params[path]) for path, _ in nnx.to_flat_state(nnx.state(destination, nnx.Param))]
        nnx.update(destination, nnx.from_flat_state(copied))

    @staticmethod
    def _gradients(model, transition, loss_keys: tuple[str, ...], rng):
        """Gradient of the sum of the named `compute_loss` info entries, as `{param path: array}`."""
        from flax import nnx

        def loss_function(candidate):
            _, info = candidate.compute_loss(transition, train=True, rng=rng)
            return sum(info[key] for key in loss_keys)

        gradients = nnx.grad(loss_function)(model)
        return {"/".join(str(part) for part in path): variable[...] for path, variable in nnx.to_flat_state(gradients)}

    @staticmethod
    def _is_expert_parameter(path: str) -> bool:
        return "mot_experts" in path or path.startswith("value_function")

    def test_default_pass_is_folded(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, _ = self._build(monkeypatch, tiny_config_path)
        assert model.config.joint_expert_pass == "folded"

    def test_expert_losses_never_update_the_backbone_and_video_loss_updates_it(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, **self._separate_kwargs())
        transition = self._transition(cfg)
        rng = jax.random.key(3)

        expert_gradients = self._gradients(model, transition, ("flow/loss", "value/loss"), rng)
        video_gradients = self._gradients(model, transition, ("video/loss",), rng)

        backbone_paths = [path for path in expert_gradients if not self._is_expert_parameter(path)]
        assert backbone_paths
        for path in backbone_paths:
            np.testing.assert_array_equal(expert_gradients[path], 0, err_msg=path)
        expert_paths = [path for path in expert_gradients if self._is_expert_parameter(path)]
        assert any(np.any(np.asarray(expert_gradients[path]) != 0) for path in expert_paths if "mot_experts/0" in path)
        assert any(np.any(np.asarray(expert_gradients[path]) != 0) for path in expert_paths if "mot_experts/1" in path)
        assert any(np.any(np.asarray(expert_gradients[path]) != 0) for path in expert_paths if "value_function" in path)

        for path in expert_paths:
            np.testing.assert_array_equal(video_gradients[path], 0, err_msg=path)
        assert any(np.any(np.asarray(video_gradients[path]) != 0) for path in backbone_paths)

    def test_live_sources_would_let_the_expert_losses_update_the_backbone(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """The control for the zero-gradient test above: it is the stop-gradient sources that cut the backflow."""
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **self._separate_kwargs(mot_config=self._experts_mot_config(video_source=True, gradient="live")),
        )
        gradients = self._gradients(model, self._transition(cfg), ("flow/loss", "value/loss"), jax.random.key(3))
        backbone_paths = [path for path in gradients if not self._is_expert_parameter(path)]
        assert any(np.any(np.asarray(gradients[path]) != 0) for path in backbone_paths)

    def test_gripper_conditioning_reaches_each_pass_through_its_own_encoder(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """The backbone conditions the video forward on the gripper dims, and the experts theirs on the same dims."""
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **self._separate_kwargs(),
            video_gripper_conditioning=True,
            video_gripper_conditioning_mode="cross_attention",
            action_gripper_conditioning=True,
        )
        _set_nonzero_gripper_token_embed(model)
        for expert in model.backbone.mot_experts:
            expert.proprio_encoder.kernel[...] = jax.random.normal(
                jax.random.key(20), expert.proprio_encoder.kernel.shape
            )
        transition = self._transition(cfg)
        grippers = jnp.array([[0.1, 0.8], [0.9, 0.2]])

        def with_grippers(values):
            state = jnp.zeros((2, 16)).at[:, 14:16].set(values)
            observation = dataclasses.replace(transition.observation, state=state)
            return dataclasses.replace(transition, observation=observation)

        rng = jax.random.key(4)
        _, info = model.compute_loss(with_grippers(grippers), train=True, rng=rng)
        _, changed_info = model.compute_loss(with_grippers(1.0 - grippers), train=True, rng=rng)
        for key in ("video/loss", "flow/loss", "value/loss"):
            assert float(info[key]) != float(changed_info[key]), key

        expert_gradients = self._gradients(model, with_grippers(grippers), ("flow/loss", "value/loss"), rng)
        video_gradients = self._gradients(model, with_grippers(grippers), ("video/loss",), rng)
        np.testing.assert_array_equal(expert_gradients["backbone/proprio_encoder/kernel"], 0)
        assert np.any(np.asarray(video_gradients["backbone/proprio_encoder/kernel"]) != 0)
        for expert_index in range(2):
            path = f"backbone/mot_experts/{expert_index}/proprio_encoder/kernel"
            assert np.any(np.asarray(expert_gradients[path]) != 0)
            np.testing.assert_array_equal(video_gradients[path], 0)

    def test_video_loss_trains_blocks_beyond_the_experts_reach(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, **self._separate_kwargs())
        assert len(model.backbone.blocks) == 2
        assert all(len(expert.layers) == 1 for expert in model.backbone.mot_experts)
        assert model.backbone.proj_out is not None
        gradients = self._gradients(model, self._transition(cfg), ("video/loss",), jax.random.key(3))
        beyond_reach = [path for path in gradients if path.startswith("backbone/blocks/1/")]
        assert beyond_reach
        assert any(np.any(np.asarray(gradients[path]) != 0) for path in beyond_reach)

    def test_passes_split_the_rng_and_match_the_single_purpose_configs(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """Each pass equals the config that trains only it, on the key `compute_loss` hands that pass."""
        del single_device_mesh
        separate, cfg = self._build(monkeypatch, tiny_config_path, **self._separate_kwargs())
        video_only, _ = self._build(monkeypatch, tiny_config_path, **self._video_only_kwargs())
        frozen_backbone, _ = self._build(monkeypatch, tiny_config_path, **self._frozen_backbone_kwargs())
        self._copy_shared_params(separate, video_only)
        self._copy_shared_params(separate, frozen_backbone)
        transition = self._transition(cfg)
        rng = jax.random.key(5)
        video_rng, expert_rng = jax.random.split(rng)

        _, separate_info = separate.compute_loss(transition, train=True, rng=rng)
        _, video_only_info = video_only.compute_loss(transition, train=True, rng=video_rng)
        _, frozen_info = frozen_backbone.compute_loss(transition, train=True, rng=expert_rng)

        np.testing.assert_allclose(separate_info["video/loss"], video_only_info["video/loss"], rtol=1e-5)
        np.testing.assert_allclose(separate_info["flow/loss"], frozen_info["flow/loss"], rtol=1e-5)
        np.testing.assert_allclose(separate_info["value/loss"], frozen_info["value/loss"], rtol=1e-5)
        assert float(separate_info["video/loss"]) > 0
        assert float(separate_info["flow/loss"]) > 0

    def test_total_loss_sums_the_weighted_pass_losses(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **self._separate_kwargs(video_loss_weight=0.5, flow_loss_weight=2.0, value_loss_weight=3.0),
        )
        per_sample_loss, info = model.compute_loss(self._transition(cfg), train=True, rng=jax.random.key(1))
        expected = 0.5 * info["video/loss"] + 2.0 * info["flow/loss"] + 3.0 * info["value/loss"]
        np.testing.assert_allclose(jnp.mean(per_sample_loss), expected, rtol=1e-5)

    def test_video_forward_idles_the_experts_and_the_expert_forward_stops_at_their_depth(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        from maxdiffusion.models.ltx2.transformer_ltx2_joint import JointLtxDiT

        model, cfg = self._build(monkeypatch, tiny_config_path, **self._separate_kwargs())
        calls: list[dict[str, Any]] = []
        original_call = JointLtxDiT.__call__

        def recording_call(self, *args, **kwargs):
            calls.append(kwargs)
            return original_call(self, *args, **kwargs)

        monkeypatch.setattr(JointLtxDiT, "__call__", recording_call)
        model.compute_loss(self._transition(cfg), train=True, rng=jax.random.key(1))

        video_calls = [kwargs for kwargs in calls if not kwargs.get("truncate_to_expert_depth", False)]
        expert_calls = [kwargs for kwargs in calls if kwargs.get("truncate_to_expert_depth", False)]
        assert len(video_calls) == 1
        assert len(expert_calls) == 1
        assert video_calls[0]["actions"] is None
        assert video_calls[0]["flow_expert_inputs"] is None
        assert expert_calls[0]["actions"] is not None
        assert set(expert_calls[0]["flow_expert_inputs"]) == {"flow"}

    def test_flow_only_experts_run_in_their_own_forward(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **self._separate_kwargs(
                mot_config=self._experts_mot_config(video_source=True, with_value=False),
                value_function_config=None,
            ),
        )
        _, info = model.compute_loss(self._transition(cfg), train=True, rng=jax.random.key(1))
        assert float(info["video/loss"]) > 0
        assert float(info["flow/loss"]) > 0
        assert "value/loss" not in info

    def test_validation_pass_keeps_the_expert_losses(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, **self._separate_kwargs())
        _, info = model.compute_loss(self._transition(cfg), train=False, rng=jax.random.key(1))
        assert {"video/loss", "flow/loss", "value/loss"} <= set(info)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"video_loss_weight": 0.0}, "requires video_loss_weight > 0"),
            ({"mot_config": None, "value_function_config": None, "predict_actions": False}, "requires a mot_config"),
            ({"value_loss_weight": 0.0, "flow_loss_weight": 0.0}, "requires an expert objective"),
            ({"video_conditions_on_actions": True}, "video_conditions_on_actions=True"),
            ({"cfg_dropout_prob": 0.5, "uncond_text_embeddings_path": "uncond.npy"}, "cfg_dropout_prob > 0"),
            ({"backbone_feature_depth": 1}, "requires the full-depth backbone"),
            ({"value_function_config": "iql_readout"}, "only a Monte-Carlo value objective"),
        ],
    )
    def test_unsupported_combinations_are_rejected(
        self, monkeypatch, tiny_config_path, single_device_mesh, overrides, message
    ):
        del single_device_mesh
        from optimist.value_functions.heads import RegressionHeadConfig
        from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
        from optimist.value_functions.value_function import IQLReadoutValueFunctionConfig

        overrides = dict(overrides)
        if overrides.get("value_function_config") == "iql_readout":
            overrides["value_function_config"] = IQLReadoutValueFunctionConfig(
                network_config=PrecomputedFeaturesNetworkConfig(
                    feature_dim=self.HIDDEN_DIM, action_horizon=4, action_conditioned=True
                ),
                head_config=RegressionHeadConfig(),
            )
        with pytest.raises(ValueError, match=message):
            self._build(monkeypatch, tiny_config_path, **self._separate_kwargs(**overrides))

    def test_folded_still_rejects_a_video_loss_with_expert_conditioning(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        with pytest.raises(ValueError, match="unless joint_expert_pass='separate'"):
            self._build(monkeypatch, tiny_config_path, **self._separate_kwargs(joint_expert_pass="folded"))

    def test_value_readout_on_the_main_backbone_is_rejected(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        with pytest.raises(ValueError, match="value readout on the main backbone"):
            self._build(
                monkeypatch,
                tiny_config_path,
                **self._separate_kwargs(
                    mot_config=self._experts_mot_config(video_source=True, with_value=False),
                ),
            )

    def test_single_purpose_configs_are_accepted(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        for kwargs in (self._video_only_kwargs(), self._frozen_backbone_kwargs()):
            model, _ = self._build(monkeypatch, tiny_config_path, **kwargs)
            assert model.config.joint_expert_pass == "folded"


# -----------------------------------------------------------------------------
# Gripper flow loss
# -----------------------------------------------------------------------------


GRIPPER_ACTION_DIM = 20
GRIPPER_STATE_DIM = 16
GRIPPER_EVENT_WINDOW = 2


def _gripper_chunk(
    commanded_per_step: list[list[float]], achieved: list[float], *, action_horizon: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """One unified 20D action chunk and 16D state whose gripper dims are the given values.

    `commanded_per_step` is `[action_horizon][2]` (left, right); `achieved` is `[2]`.
    """
    actions = np.zeros((1, action_horizon, GRIPPER_ACTION_DIM), dtype=np.float32)
    actions[0, :, 18:20] = np.asarray(commanded_per_step, dtype=np.float32)
    state = np.zeros((1, GRIPPER_STATE_DIM), dtype=np.float32)
    state[0, 14:16] = np.asarray(achieved, dtype=np.float32)
    return actions, state


class TestGripperEventMask:
    @staticmethod
    def _mask(commanded, achieved, *, pad=None, window=GRIPPER_EVENT_WINDOW) -> bool:
        actions, state = _gripper_chunk(commanded, achieved)
        pad_array = None if pad is None else jnp.asarray([pad])
        return bool(_losses._gripper_event_mask(jnp.asarray(actions), jnp.asarray(state), pad_array, window)[0])

    def test_unified_gripper_slices_come_from_the_specs(self):
        assert slice(14, 16) == _joint_config.UNIFIED_STATE_GRIPPER_SLICE
        assert slice(18, 20) == _joint_config.UNIFIED_ACTION_GRIPPER_SLICE
        assert _joint_config.UNIFIED_STATE_DIM == GRIPPER_STATE_DIM
        assert _joint_config.UNIFIED_ACTION_DIM == GRIPPER_ACTION_DIM

    def test_crossing_inside_the_window_is_an_event(self):
        held = [0.9, 0.9]
        released = [0.1, 0.9]
        assert self._mask([held, released, held, held], achieved=[0.9, 0.9])

    def test_crossing_after_the_window_is_not_an_event(self):
        held = [0.9, 0.9]
        released = [0.1, 0.9]
        assert not self._mask([held, held, released, released], achieved=[0.9, 0.9])

    def test_either_arm_counts(self):
        held = [0.9, 0.9]
        assert self._mask([held, [0.9, 0.2], held, held], achieved=[0.9, 0.9])

    def test_command_already_on_the_other_side_of_the_state_is_an_event(self):
        closed = [0.9, 0.9]
        assert self._mask([closed] * 4, achieved=[0.1, 0.9])

    def test_command_matching_the_state_is_not_an_event(self):
        opened = [0.1, 0.1]
        assert not self._mask([opened] * 4, achieved=[0.2, 0.3])

    def test_padded_steps_are_excluded(self):
        held = [0.9, 0.9]
        released = [0.1, 0.9]
        commanded = [held, released, held, held]
        assert not self._mask(commanded, achieved=[0.9, 0.9], pad=[False, True, True, True])
        assert self._mask(commanded, achieved=[0.9, 0.9], pad=[False, False, True, True])

    def test_the_threshold_itself_is_on_the_open_side(self):
        assert not self._mask([[0.5, 0.5]] * 4, achieved=[0.5, 0.5])
        assert self._mask([[0.5, 0.5]] * 4, achieved=[0.9, 0.9])

    def test_rejects_wrong_widths_and_windows(self):
        actions, state = _gripper_chunk([[0.0, 0.0]] * 4, [0.0, 0.0])
        with pytest.raises(ValueError, match="20D actions"):
            _losses._gripper_event_mask(jnp.asarray(actions[..., :7]), jnp.asarray(state), None, 2)
        with pytest.raises(ValueError, match="16D state"):
            _losses._gripper_event_mask(jnp.asarray(actions), jnp.asarray(state[:, :7]), None, 2)
        with pytest.raises(ValueError, match="window_steps"):
            _losses._gripper_event_mask(jnp.asarray(actions), jnp.asarray(state), None, 5)


class TestGripperFlowLossConfig:
    def _config(self, **overrides):
        kwargs = {
            "value_function_config": None,
            "mot_config": TestJointVideoModelConfig()._flow_mot(),
            "predict_actions": True,
            "action_dim": GRIPPER_ACTION_DIM,
            "action_horizon": 4,
            "action_gripper_conditioning": True,
        }
        return _joint_config.JointVideoModelConfig(**{**kwargs, **overrides})

    def test_defaults_leave_the_loss_unchanged(self):
        cfg = self._config()
        assert cfg.gripper_flow_loss_weight == 0.0
        assert cfg.gripper_event_flow_loss_multiplier == 1.0
        assert cfg.gripper_event_window_steps is None

    def test_accepts_both_knobs(self):
        cfg = self._config(
            gripper_flow_loss_weight=0.5, gripper_event_flow_loss_multiplier=1.5, gripper_event_window_steps=3
        )
        assert cfg.gripper_event_window_steps == 3

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"gripper_flow_loss_weight": -0.1}, "non-negative"),
            ({"gripper_event_flow_loss_multiplier": 0.0, "gripper_event_window_steps": 2}, "must be positive"),
            ({"gripper_event_flow_loss_multiplier": 1.5}, "gripper_event_window_steps must be set"),
            ({"gripper_event_window_steps": 2}, "gripper_event_window_steps must be set"),
            (
                {"gripper_event_flow_loss_multiplier": 1.5, "gripper_event_window_steps": 0},
                r"must be in \[1, action_horizon=4\]",
            ),
            (
                {"gripper_event_flow_loss_multiplier": 1.5, "gripper_event_window_steps": 5},
                r"must be in \[1, action_horizon=4\]",
            ),
            ({"gripper_flow_loss_weight": 0.5, "action_dim": 7}, "unified 20D action space"),
            ({"gripper_flow_loss_weight": 0.5, "flow_loss_weight": 0.0}, "flow_loss_weight > 0"),
            ({"gripper_flow_loss_weight": 0.5, "action_objective": "l1_regression"}, "does not train as a velocity"),
            (
                {
                    "gripper_event_flow_loss_multiplier": 1.5,
                    "gripper_event_window_steps": 2,
                    "action_objective": "l1_regression",
                },
                "does not train as a velocity",
            ),
            (
                {
                    "gripper_event_flow_loss_multiplier": 1.5,
                    "gripper_event_window_steps": 2,
                    "action_gripper_conditioning": False,
                },
                "action_gripper_conditioning or video_gripper_conditioning",
            ),
            (
                {"gripper_flow_loss_weight": 0.5, "action_gripper_conditioning": False},
                "action_gripper_conditioning or video_gripper_conditioning",
            ),
        ],
    )
    def test_rejects_invalid_combinations(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            self._config(**overrides)


class TestExpertVideoModeExclusivity:
    """`joint_expert_pass="separate"`, `action_flow_batch_size` and `expert_video_conditioning="joint_denoising"` are
    three ways to train the experts beside the video loss; a config picks at most one."""

    @staticmethod
    def _kwargs(mode: str, **overrides):
        return {**flow_ladder_kwargs(mode), "video_loss_weight": 1.0, **overrides}

    def test_each_mode_is_accepted_alone(self):
        _joint_config.JointVideoModelConfig(**self._kwargs("dataset_t0", joint_expert_pass="separate"))
        _joint_config.JointVideoModelConfig(**self._kwargs("dataset_t0", action_flow_batch_size=2))
        _joint_config.JointVideoModelConfig(**self._kwargs("joint_denoising"))

    def test_separate_excludes_the_flow_subset(self):
        with pytest.raises(ValueError, match="both give the experts a forward of their own"):
            _joint_config.JointVideoModelConfig(
                **self._kwargs("dataset_t0", joint_expert_pass="separate", action_flow_batch_size=2)
            )

    def test_joint_denoising_needs_the_folded_pass(self):
        with pytest.raises(ValueError, match="does not support joint_expert_pass='separate'"):
            _joint_config.JointVideoModelConfig(**self._kwargs("joint_denoising", joint_expert_pass="separate"))

    def test_gripper_flow_loss_is_refused_on_the_flow_subset(self):
        kwargs = self._kwargs(
            "dataset_t0",
            action_flow_batch_size=2,
            action_dim=GRIPPER_ACTION_DIM,
            action_horizon=4,
            action_gripper_conditioning=True,
        )
        _joint_config.JointVideoModelConfig(**kwargs)
        with pytest.raises(ValueError, match="not defined for action_flow_batch_size"):
            _joint_config.JointVideoModelConfig(**kwargs, gripper_flow_loss_weight=0.5)
        with pytest.raises(ValueError, match="not defined for action_flow_batch_size"):
            _joint_config.JointVideoModelConfig(
                **kwargs, gripper_event_flow_loss_multiplier=2.0, gripper_event_window_steps=2
            )


class TestGripperFlowLoss:
    """The gripper flow term and the event multiplier, scored on a tiny backbone with a 20D action space."""

    FLOW_LOSS_WEIGHT = 1.0
    GRIPPER_LOSS_WEIGHT = 0.5
    EVENT_MULTIPLIER = 3.0

    def _build(self, monkeypatch, tiny_config_path, **overrides):
        kwargs = {
            **flow_mot_kwargs(num_layers=1),
            "action_dim": GRIPPER_ACTION_DIM,
            "action_gripper_conditioning": True,
            "flow_loss_weight": self.FLOW_LOSS_WEIGHT,
            **overrides,
        }
        return TinyJointModelBuilder().build_model(monkeypatch, tiny_config_path, **kwargs)

    @staticmethod
    def _with_event_and_non_event_samples(transition):
        """Sample 0 holds a closed gripper; sample 1 releases it at step 1, inside the event window."""
        batch_size = transition.action.shape[0]
        assert batch_size == 2
        actions = np.asarray(transition.action).copy()
        actions[:, :, 18:20] = 0.9
        actions[1, 1:, 18] = 0.1
        state = np.zeros((batch_size, GRIPPER_STATE_DIM), dtype=np.float32)
        state[:, 14:16] = 0.9
        observation = dataclasses.replace(transition.observation, state=jnp.asarray(state))
        replacements = {"observation": observation, "action": jnp.asarray(actions)}
        if transition.next_observation is not None:
            replacements["next_observation"] = dataclasses.replace(
                transition.next_observation, state=jnp.asarray(state)
            )
        return dataclasses.replace(transition, **replacements)

    def test_zero_weight_gripper_term_is_the_unchanged_base_loss(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, _ = self._build(monkeypatch, tiny_config_path)
        keys = jax.random.split(jax.random.key(0), 3)
        velocity = jax.random.normal(keys[0], (2, 4, GRIPPER_ACTION_DIM))
        target = jax.random.normal(keys[1], (2, 1, 4, GRIPPER_ACTION_DIM))
        timestep_weight = jnp.asarray([0.5, 2.0])
        unmasked = _losses._ActionLossMasks(step_is_pad=None, dim_is_scored=None)
        terms = _losses._action_flow_loss(model, velocity, target, timestep_weight, unmasked)
        expected = timestep_weight * _losses._reduce_action_flow_mse(velocity, target[:, 0], unmasked)
        np.testing.assert_array_equal(terms.per_sample_flow_loss, expected)
        np.testing.assert_array_equal(terms.per_sample_base_loss, expected)
        np.testing.assert_array_equal(terms.flow_loss, jnp.mean(expected))
        assert terms.gripper_loss is None

    def test_gripper_term_is_the_masked_mse_over_the_gripper_dims(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, _ = self._build(monkeypatch, tiny_config_path, gripper_flow_loss_weight=self.GRIPPER_LOSS_WEIGHT)
        keys = jax.random.split(jax.random.key(1), 2)
        velocity = np.asarray(jax.random.normal(keys[0], (2, 4, GRIPPER_ACTION_DIM)))
        target = np.asarray(jax.random.normal(keys[1], (2, 1, 4, GRIPPER_ACTION_DIM)))
        timestep_weight = np.asarray([0.5, 2.0], dtype=np.float32)
        action_is_pad = np.asarray([[False, False, False, False], [False, False, True, True]])
        loss_masks = _losses._ActionLossMasks(step_is_pad=jnp.asarray(action_is_pad), dim_is_scored=None)
        terms = _losses._action_flow_loss(
            model, jnp.asarray(velocity), jnp.asarray(target), jnp.asarray(timestep_weight), loss_masks
        )

        squared_error = (velocity - target[:, 0]) ** 2
        valid = ~action_is_pad

        def masked_mean_over_steps(per_step):
            return (per_step * valid).sum(axis=1) / valid.sum(axis=1)

        base = timestep_weight * masked_mean_over_steps(squared_error.mean(axis=-1))
        gripper = timestep_weight * masked_mean_over_steps(squared_error[..., 18:20].mean(axis=-1))
        np.testing.assert_allclose(terms.per_sample_base_loss, base, rtol=1e-5)
        np.testing.assert_allclose(terms.flow_loss, base.mean(), rtol=1e-5)
        np.testing.assert_allclose(terms.gripper_loss, gripper.mean(), rtol=1e-5)
        np.testing.assert_allclose(terms.per_sample_flow_loss, base + self.GRIPPER_LOSS_WEIGHT * gripper, rtol=1e-5)

    def test_gripper_term_scores_no_dims_of_a_sample_whose_gripper_actions_are_unscored(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, _ = self._build(monkeypatch, tiny_config_path, gripper_flow_loss_weight=self.GRIPPER_LOSS_WEIGHT)
        keys = jax.random.split(jax.random.key(4), 2)
        velocity = jax.random.normal(keys[0], (2, 4, GRIPPER_ACTION_DIM))
        target = jax.random.normal(keys[1], (2, 1, 4, GRIPPER_ACTION_DIM))
        dim_is_scored = np.ones((2, GRIPPER_ACTION_DIM), dtype=bool)
        dim_is_scored[0, 18:20] = False
        loss_masks = _losses._ActionLossMasks(step_is_pad=None, dim_is_scored=jnp.asarray(dim_is_scored))
        terms = _losses._action_flow_loss(model, velocity, target, jnp.ones((2,)), loss_masks)

        squared_error = np.asarray((velocity - target[:, 0]) ** 2)
        np.testing.assert_allclose(terms.per_sample_base_loss[0], squared_error[0, :, :18].mean(), rtol=1e-5)
        np.testing.assert_allclose(terms.per_sample_base_loss[1], squared_error[1].mean(), rtol=1e-5)
        np.testing.assert_allclose(terms.gripper_loss, squared_error[1, :, 18:20].mean() / 2, rtol=1e-5)

    def test_default_knobs_log_no_gripper_metrics(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path)
        transition = self._with_event_and_non_event_samples(make_tiny_transition(cfg))
        _, info = model.compute_loss(transition, train=True, rng=jax.random.key(1))
        assert "flow/loss" in info
        assert not [key for key in info if key.startswith(("flow/gripper", "flow/loss_", "flow/weighted"))]

    def test_gripper_term_adds_to_the_flow_loss_and_leaves_base_unchanged(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        control, cfg = self._build(monkeypatch, tiny_config_path)
        treated, _ = self._build(monkeypatch, tiny_config_path, gripper_flow_loss_weight=self.GRIPPER_LOSS_WEIGHT)
        TestJointExpertPassSeparate._copy_shared_params(control, treated)
        transition = self._with_event_and_non_event_samples(make_tiny_transition(cfg))
        rng = jax.random.key(2)
        control_total, control_info = control.compute_loss(transition, train=True, rng=rng)
        treated_total, treated_info = treated.compute_loss(transition, train=True, rng=rng)
        np.testing.assert_allclose(treated_info["flow/loss"], control_info["flow/loss"], rtol=1e-6)
        expected_extra = self.FLOW_LOSS_WEIGHT * self.GRIPPER_LOSS_WEIGHT * 2 * float(treated_info["flow/gripper_loss"])
        np.testing.assert_allclose(jnp.sum(treated_total - control_total), expected_extra, rtol=1e-4)
        np.testing.assert_allclose(
            treated_info["flow/weighted_loss"],
            treated_info["flow/loss"] + self.GRIPPER_LOSS_WEIGHT * treated_info["flow/gripper_loss"],
            rtol=1e-5,
        )

    def _assert_multiplier_only_reweights_the_flow_term(self, control, treated, transition):
        TestJointExpertPassSeparate._copy_shared_params(control, treated)
        rng = jax.random.key(3)
        control_total, control_info = control.compute_loss(transition, train=True, rng=rng)
        treated_total, treated_info = treated.compute_loss(transition, train=True, rng=rng)

        non_flow_keys = [key for key in control_info if key.startswith(("value/", "video/")) and key in treated_info]
        assert "value/loss" in non_flow_keys
        for key in non_flow_keys:
            np.testing.assert_allclose(treated_info[key], control_info[key], rtol=1e-6, err_msg=key)
        np.testing.assert_allclose(treated_info["flow/loss"], control_info["flow/loss"], rtol=1e-6)

        assert float(treated_info["flow/gripper_event_fraction"]) == pytest.approx(0.5)
        per_sample_difference = np.asarray(treated_total - control_total)
        assert per_sample_difference[0] == pytest.approx(0.0, abs=1e-6)
        # With two samples the control's weighted mean is (flow_0 + flow_1) / 2 and the treated one
        # (flow_0 + k * flow_1) / 2, so the event sample's flow loss is their difference.
        event_flow_loss = (
            float(treated_info["flow/weighted_loss"] - control_info["flow/weighted_loss"])
            / (self.EVENT_MULTIPLIER - 1.0)
            * 2.0
        )
        assert event_flow_loss > 0
        np.testing.assert_allclose(
            per_sample_difference[1],
            (self.EVENT_MULTIPLIER - 1.0) * self.FLOW_LOSS_WEIGHT * event_flow_loss,
            rtol=1e-4,
        )
        assert float(treated_info["flow/loss_event_windows"]) > 0
        assert float(treated_info["flow/loss_non_event_windows"]) > 0
        np.testing.assert_allclose(
            treated_info["flow/loss"],
            0.5 * (treated_info["flow/loss_event_windows"] + treated_info["flow/loss_non_event_windows"]),
            rtol=1e-5,
        )

    def _knobs(self, *, reweight_events: bool) -> dict[str, Any]:
        knobs: dict[str, Any] = {"gripper_flow_loss_weight": self.GRIPPER_LOSS_WEIGHT}
        if reweight_events:
            knobs["gripper_event_flow_loss_multiplier"] = self.EVENT_MULTIPLIER
            knobs["gripper_event_window_steps"] = GRIPPER_EVENT_WINDOW
        return knobs

    def test_multiplier_reweights_only_the_flow_term_in_the_folded_forward(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec

        hidden = 32
        (flow,) = flow_mot_kwargs(hidden, num_layers=1)["mot_config"].experts
        value = MoTExpertSpec(
            name="value", hidden_dim=hidden, ffn_dim=2 * hidden, attention_sources=flow.attention_sources, num_layers=1
        )
        kwargs = {
            "mot_config": MoTSpec(experts=(flow, value)),
            "value_function_config": TestJointModelMoT._mc_vf_for_mot(hidden),
            "video_loss_weight": 0.0,
        }
        control, cfg = self._build(monkeypatch, tiny_config_path, **kwargs, **self._knobs(reweight_events=False))
        treated, _ = self._build(monkeypatch, tiny_config_path, **kwargs, **self._knobs(reweight_events=True))
        transition = self._with_event_and_non_event_samples(make_rl_transition(cfg, b=2))
        self._assert_multiplier_only_reweights_the_flow_term(control, treated, transition)

    def test_multiplier_reweights_only_the_flow_term_in_the_separate_pass(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        kwargs = TestJointExpertPassSeparate._separate_kwargs()
        control, cfg = self._build(monkeypatch, tiny_config_path, **kwargs, **self._knobs(reweight_events=False))
        treated, _ = self._build(monkeypatch, tiny_config_path, **kwargs, **self._knobs(reweight_events=True))
        transition = self._with_event_and_non_event_samples(TestJointExpertPassSeparate._transition(cfg))
        self._assert_multiplier_only_reweights_the_flow_term(control, treated, transition)

    def test_multiplier_ignores_events_on_padded_steps_in_the_dedicated_flow_branch(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        kwargs = {"mask_padded_actions": True}
        control, cfg = self._build(monkeypatch, tiny_config_path, **kwargs, **self._knobs(reweight_events=False))
        treated, _ = self._build(monkeypatch, tiny_config_path, **kwargs, **self._knobs(reweight_events=True))
        TestJointExpertPassSeparate._copy_shared_params(control, treated)
        flow_branch_calls = []
        original_branch = _losses._run_action_flow_branch

        def recording_branch(model, *args, **branch_kwargs):
            flow_branch_calls.append(model)
            return original_branch(model, *args, **branch_kwargs)

        monkeypatch.setattr(_losses, "_run_action_flow_branch", recording_branch)
        transition = self._with_event_and_non_event_samples(make_tiny_transition(cfg))
        rng = jax.random.key(4)

        def per_sample_difference(action_is_pad):
            padded_transition = dataclasses.replace(transition, action_is_pad=jnp.asarray(action_is_pad))
            control_total, _ = control.compute_loss(padded_transition, train=True, rng=rng)
            treated_total, treated_info = treated.compute_loss(padded_transition, train=True, rng=rng)
            return np.asarray(treated_total - control_total), treated_info

        # Sample 1 releases at steps 1-3; its step 1 is inside the event window and not padded.
        event_difference, event_info = per_sample_difference([[False, False, True, True], [False, False, False, True]])
        assert float(event_info["flow/gripper_event_fraction"]) == pytest.approx(0.5)
        assert event_difference[0] == pytest.approx(0.0, abs=1e-6)
        assert event_difference[1] > 0
        assert float(event_info["flow/loss_event_windows"]) > 0

        # The same release with every step from 1 on padded is no event, so the multiplier changes nothing.
        padded_difference, padded_info = per_sample_difference([[False, False, True, True], [False, True, True, True]])
        assert float(padded_info["flow/gripper_event_fraction"]) == 0.0
        assert float(padded_info["flow/loss_event_windows"]) == 0.0
        np.testing.assert_allclose(padded_difference, 0.0, atol=1e-6)
        assert len(flow_branch_calls) == 4


# -----------------------------------------------------------------------------
# Latent descriptors
# -----------------------------------------------------------------------------


def _quarter_second_frames(*frame_indices: int) -> tuple[float, ...]:
    """Offsets of the given frame indices on a 0.25 s grid (negative indices are history)."""
    return tuple(round(index * 0.25, 4) for index in frame_indices)


def _joint_grid_descriptors(grid: tuple[float, ...]) -> tuple[_descriptors.VaeEncodeDescriptor, ...]:
    """The `joint` scheme's encode as a descriptor: one pass over the anchor frame and `grid` in 4-frame chunks."""
    tiles = tuple(grid[start : start + 4] for start in range(0, len(grid), 4))
    return (_descriptors.VaeEncodeDescriptor(chunks=((0.0,), *tiles), emitted_slots=tuple(range(1, len(tiles) + 1))),)


def _anchored_history_descriptors():
    """Obs and pred descriptors that share one causal pass starting at frame -8.

    Three obs latents ([-8], [-7..-4], [-3..0]) and four pred latents ([1..4] .. [13..16]).
    """
    obs_chunks = (
        _quarter_second_frames(-8),
        _quarter_second_frames(-7, -6, -5, -4),
        _quarter_second_frames(-3, -2, -1, 0),
    )
    pred_tiles = tuple(_quarter_second_frames(*range(start, start + 4)) for start in (1, 5, 9, 13))
    return {
        "obs_latent_descriptors": (_descriptors.VaeEncodeDescriptor(chunks=obs_chunks, emitted_slots=(0, 1, 2)),),
        "pred_latent_descriptors": (
            _descriptors.VaeEncodeDescriptor(chunks=(*obs_chunks, *pred_tiles), emitted_slots=(3, 4, 5, 6)),
        ),
        "obs_num_frames": 9,
        "pred_num_frames": 16,
        "prediction_video_offsets": _quarter_second_frames(*range(1, 17)),
    }


_TWO_LATENT_HISTORY = (
    _descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.75, -0.5, -0.25, 0.0)), emitted_slots=(0, 1)),
)
_UNION_HISTORY = (
    _descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.75, -0.5, -0.25, 0.0)), emitted_slots=(1,)),
    _descriptors.VaeEncodeDescriptor(chunks=((0.0,),), emitted_slots=(0,)),
)


class TestLatentDescriptorEncoding(TinyJointModelBuilder):
    """Descriptor encode identities, and end-to-end runs of the tiny backbone under descriptor
    configs, against the prefix-mean fake VAE."""

    def _build(self, monkeypatch, tiny_config_path, **overrides):
        return self.build_model(monkeypatch, tiny_config_path, install_vae=install_prefix_mean_vae, **overrides)

    def _transition(self, cfg, *, batch_size=2):
        observation = _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((batch_size, 4), dtype=jnp.float32),
            text_embeddings=jnp.zeros((batch_size, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((batch_size, cfg.text_seq_len), dtype=jnp.bool_),
        )
        return _value_fn.Transition(
            observation=observation,
            action=jnp.zeros((batch_size, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
            reward=jnp.zeros((batch_size,), dtype=jnp.float32),
            next_observation=None,
            next_action=jnp.zeros((batch_size, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
            mc_return=jnp.zeros((batch_size,), dtype=jnp.float32),
            termination=jnp.zeros((batch_size,), dtype=jnp.bool_),
            truncation=jnp.zeros((batch_size,), dtype=jnp.bool_),
            observation_video=self.random_video(9, batch_size=batch_size, num_frames=cfg.obs_num_frames, cfg=cfg),
            prediction_video=self.random_video(10, batch_size=batch_size, num_frames=cfg.pred_num_frames, cfg=cfg),
            image_is_pad=jnp.zeros((batch_size, cfg.pred_num_frames), dtype=jnp.bool_),
        )

    def test_default_obs_descriptor_matches_single_frame_encode(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path)
        obs_video = self.random_video(0, batch_size=2, num_frames=1, cfg=cfg)
        np.testing.assert_array_equal(
            np.asarray(model.encode_obs_latents(obs_video)), np.asarray(model.encode_composite_video(obs_video))
        )

    def test_history_descriptor_slots_match_manual_encode(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch, tiny_config_path, obs_latent_descriptors=_TWO_LATENT_HISTORY, obs_num_frames=5
        )
        obs_video = self.random_video(1, batch_size=2, num_frames=5, cfg=cfg)
        emitted = model.encode_obs_latents(obs_video)
        # The descriptor window is the full loaded history; both slots are emitted.
        manual = model.encode_composite_video(obs_video)
        assert emitted.shape[2] == 2
        np.testing.assert_array_equal(np.asarray(emitted), np.asarray(manual[:, :, :2]))

    def test_multiple_descriptors_gather_from_the_shared_history(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(monkeypatch, tiny_config_path, obs_latent_descriptors=_UNION_HISTORY, obs_num_frames=5)
        assert cfg.obs_history_offsets == (-1.0, -0.75, -0.5, -0.25, 0.0)
        obs_video = self.random_video(2, batch_size=2, num_frames=5, cfg=cfg)
        emitted = model.encode_obs_latents(obs_video)
        assert emitted.shape[2] == 2
        # The first descriptor's window is all five loaded frames; slot 1 is emitted.
        manual_first = model.encode_composite_video(obs_video)[:, :, 1:2]
        # The second descriptor encodes the anchor frame at offset 0.0 s (tensor position 4) alone.
        manual_second = model.encode_composite_video(obs_video[:, :, 4:5])
        np.testing.assert_array_equal(np.asarray(emitted[:, :, 0:1]), np.asarray(manual_first))
        np.testing.assert_array_equal(np.asarray(emitted[:, :, 1:2]), np.asarray(manual_second))

    def test_joint_encode_as_descriptors_matches_the_joint_scheme(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        grid = quarter_second_grid(8)
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            pred_latent_descriptors=_joint_grid_descriptors(grid),
            prediction_video_offsets=grid,
            pred_num_frames=8,
        )
        obs_video = self.random_video(5, batch_size=2, num_frames=1, cfg=cfg)
        pred_video = self.random_video(6, batch_size=2, num_frames=8, cfg=cfg)
        descriptor_latents = model.encode_video_latents(obs_video, pred_video)
        _, scheme_latents = model._encode_observation_and_prediction_video(obs_video, pred_video)
        np.testing.assert_array_equal(np.asarray(descriptor_latents), np.asarray(scheme_latents))

    def test_sparse_pred_descriptor_matches_manual_window(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            pred_latent_descriptors=(
                _descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.5, 1.0, 1.5, 2.0)), emitted_slots=(1,)),
            ),
            prediction_video_offsets=quarter_second_grid(8),
            pred_num_frames=8,
        )
        obs_video = self.random_video(7, batch_size=2, num_frames=1, cfg=cfg)
        pred_video = self.random_video(8, batch_size=2, num_frames=8, cfg=cfg)
        descriptor_latents = model.encode_video_latents(obs_video, pred_video)
        window = jnp.concatenate([obs_video, pred_video[:, :, jnp.array([1, 3, 5, 7])]], axis=2)
        manual = model.encode_composite_video(window)[:, :, 1:2]
        np.testing.assert_array_equal(np.asarray(descriptor_latents), np.asarray(manual))

    def test_compute_loss_is_unchanged_by_joint_encode_as_descriptors(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model_default, cfg_default = self._build(monkeypatch, tiny_config_path, pred_num_frames=8)
        loss_default, _ = model_default.compute_loss(self._transition(cfg_default), train=False, rng=jax.random.key(1))
        grid = quarter_second_grid(8)
        model_preset, cfg_preset = self._build(
            monkeypatch,
            tiny_config_path,
            pred_latent_descriptors=_joint_grid_descriptors(grid),
            prediction_video_offsets=grid,
            pred_num_frames=8,
        )
        loss_preset, _ = model_preset.compute_loss(self._transition(cfg_preset), train=False, rng=jax.random.key(1))
        np.testing.assert_array_equal(np.asarray(loss_default), np.asarray(loss_preset))

    def test_compute_loss_runs_with_history_latents(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            obs_latent_descriptors=_TWO_LATENT_HISTORY,
            obs_num_frames=5,
            pred_num_frames=8,
        )
        per_sample_loss, info = model.compute_loss(self._transition(cfg), train=False, rng=jax.random.key(1))
        assert per_sample_loss.shape == (2,)
        assert np.isfinite(np.asarray(per_sample_loss)).all()
        assert "video/loss" in info

    def test_shared_encode_matches_the_separate_obs_and_prediction_encodes(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("anchored_history")
        obs_video = self.random_video(41, batch_size=2, num_frames=9, cfg=cfg)
        pred_video = self.random_video(42, batch_size=2, num_frames=16, cfg=cfg)
        obs_latents, pred_latents = model.encode_obs_and_prediction_latents(obs_video, pred_video)
        np.testing.assert_array_equal(np.asarray(obs_latents), np.asarray(model.encode_obs_latents(obs_video)))
        np.testing.assert_array_equal(
            np.asarray(pred_latents), np.asarray(model.encode_video_latents(obs_video, pred_video))
        )

    def test_standalone_vae_encoder_matches_the_model_encode(self, shared_tiny_model, single_device_mesh):
        """`VaeEncoder` over the model's VAE and latent stats reproduces the model's own encode exactly."""
        del single_device_mesh
        model, cfg = shared_tiny_model("anchored_history")
        obs_video = self.random_video(45, batch_size=2, num_frames=9, cfg=cfg)
        pred_video = self.random_video(46, batch_size=2, num_frames=16, cfg=cfg)
        encoder = _joint_vae.VaeEncoder(
            cfg.backbone, model.vae, *_joint_vae.channel_first_latent_stats(model._latent_stats), model.dtype
        )

        producer_latents = _joint_latents.encode_obs_and_prediction_latents(
            cfg, encoder.encode_composite_video, obs_video, pred_video
        )

        online_latents = model.encode_obs_and_prediction_latents(obs_video, pred_video)
        for producer, online in zip(producer_latents, online_latents, strict=True):
            np.testing.assert_array_equal(np.asarray(producer), np.asarray(online))

    @pytest.mark.parametrize("train", [False, True])
    def test_external_latents_reproduce_the_raw_video_loss(self, shared_tiny_model, single_device_mesh, train):
        """A latent-queue batch (producer encode plus latent pad mask) trains exactly like raw video."""
        del single_device_mesh
        model, cfg = shared_tiny_model("anchored_history")
        transition = dataclasses.replace(
            self._transition(cfg), image_is_pad=jnp.asarray([[False] * 16, [False] * 12 + [True] * 4])
        )
        raw_loss, _ = model.compute_loss(transition, train=train, rng=jax.random.key(1))

        observation_latents, video_latents = model.encode_obs_and_prediction_latents(
            jnp.asarray(transition.observation_video, dtype=model.dtype),
            jnp.asarray(transition.prediction_video, dtype=model.dtype),
        )
        external_model, external_cfg = shared_tiny_model("anchored_history_external_latents")
        external_transition = dataclasses.replace(
            transition,
            observation_video=None,
            prediction_video=None,
            observation_latents=observation_latents,
            video_latents=video_latents,
            video_latents_is_pad=_joint_latents.video_latents_pad_mask(external_cfg, transition.image_is_pad),
        )
        external_loss, _ = external_model.compute_loss(external_transition, train=train, rng=jax.random.key(1))

        np.testing.assert_array_equal(np.asarray(external_loss), np.asarray(raw_loss))

    def test_external_latents_require_latents_in_the_batch(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("anchored_history_external_latents")
        with pytest.raises(ValueError, match="external_video_latents=True requires"):
            model.compute_loss(self._transition(cfg), train=True, rng=jax.random.key(1))

    def test_external_latents_must_match_the_configured_latent_grid(self, shared_tiny_model, single_device_mesh):
        del single_device_mesh
        model, cfg = shared_tiny_model("anchored_history_external_latents")
        spec = cfg.external_video_latents_spec(batch_size=2)
        latent_height, latent_width = cfg.latent_grid
        coarser_grid = (latent_height // 2, latent_width // 2)
        transition = dataclasses.replace(
            self._transition(cfg),
            observation_video=None,
            prediction_video=None,
            observation_latents=jnp.zeros((*spec["observation_latents"].shape[:3], *coarser_grid)),
            video_latents=jnp.zeros((*spec["video_latents"].shape[:3], *coarser_grid)),
            video_latents_is_pad=jnp.zeros(spec["video_latents_is_pad"].shape, dtype=jnp.bool_),
        )
        with pytest.raises(ValueError, match="vae_spatial_downsample_factor=8"):
            model.compute_loss(transition, train=True, rng=jax.random.key(1))

    def test_shared_encode_rejects_descriptors_that_do_not_continue_the_obs_encode(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch, tiny_config_path, obs_latent_descriptors=_TWO_LATENT_HISTORY, obs_num_frames=5
        )
        obs_video = self.random_video(43, batch_size=2, num_frames=5, cfg=cfg)
        pred_video = self.random_video(44, batch_size=2, num_frames=cfg.pred_num_frames, cfg=cfg)
        with pytest.raises(ValueError, match="continue the observation encode"):
            model.encode_obs_and_prediction_latents(obs_video, pred_video)

    def test_compute_loss_encodes_history_once_when_the_prediction_continues_it(
        self, monkeypatch, shared_tiny_model, single_device_mesh
    ):
        """With anchored descriptors the loss runs one VAE pass over history plus future and is
        bit-identical to encoding the observation and prediction windows separately."""
        del single_device_mesh
        shared_model, cfg = shared_tiny_model("anchored_history")
        model = nnx.clone(shared_model)
        transition = self._transition(cfg)

        encoded_frame_counts: list[int] = []
        encode_composite_video = model.encode_composite_video

        def recording_encode(
            video: at.Float[at.Array, "*b 3 frames height width"],
        ) -> at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]:
            encoded_frame_counts.append(int(video.shape[2]))
            return encode_composite_video(video)

        monkeypatch.setattr(model, "encode_composite_video", recording_encode)
        loss_shared, _ = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        # One pass over the 9 history frames plus the 16 future frames; no separate obs encode.
        assert encoded_frame_counts == [25], encoded_frame_counts

        model_separate = nnx.clone(shared_model)
        monkeypatch.setattr(
            model_separate,
            "encode_obs_and_prediction_latents",
            lambda obs_video, pred_video: (
                model_separate.encode_obs_latents(obs_video),
                model_separate.encode_video_latents(obs_video, pred_video),
            ),
        )
        loss_separate, _ = model_separate.compute_loss(transition, train=False, rng=jax.random.key(1))
        np.testing.assert_array_equal(np.asarray(loss_shared), np.asarray(loss_separate))

    @pytest.mark.parametrize("expert", ["value", "flow"])
    def test_dataset_t0_expert_loss_encodes_history_once(
        self, monkeypatch, tiny_config_path, single_device_mesh, expert
    ):
        """The experts' dataset future comes from the observation encode's single pass rather than a
        second pass over the history, with a loss bit-identical to encoding the windows separately."""
        del single_device_mesh
        expert_kwargs = ladder_kwargs("dataset_t0") if expert == "value" else flow_ladder_kwargs("dataset_t0")
        kwargs = {**expert_kwargs, **_anchored_history_descriptors()}
        model, cfg = self._build(monkeypatch, tiny_config_path, **kwargs)
        transition = self._transition(cfg)

        encoded_frame_counts: list[int] = []
        encode_composite_video = model.encode_composite_video

        def recording_encode(
            video: at.Float[at.Array, "*b 3 frames height width"],
        ) -> at.Float[at.Array, "*b latent_channels latent_frames latent_height latent_width"]:
            encoded_frame_counts.append(int(video.shape[2]))
            return encode_composite_video(video)

        monkeypatch.setattr(model, "encode_composite_video", recording_encode)
        loss_shared, info = model.compute_loss(transition, train=False, rng=jax.random.key(1))
        assert f"{expert}/loss" in info
        assert encoded_frame_counts == [25], encoded_frame_counts

        model_separate, _ = self._build(monkeypatch, tiny_config_path, **kwargs)
        monkeypatch.setattr(
            model_separate,
            "encode_obs_and_prediction_latents",
            lambda obs_video, pred_video: (
                model_separate.encode_obs_latents(obs_video),
                model_separate.encode_video_latents(obs_video, pred_video),
            ),
        )
        loss_separate, _ = model_separate.compute_loss(transition, train=False, rng=jax.random.key(1))
        np.testing.assert_array_equal(np.asarray(loss_shared), np.asarray(loss_separate))

    def test_generate_latents_runs_with_history_latents(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch, tiny_config_path, obs_latent_descriptors=_UNION_HISTORY, obs_num_frames=5, pred_num_frames=8
        )
        batch = {
            "observation_video": self.random_video(11, batch_size=2, num_frames=5, cfg=cfg),
            "prediction_video": self.random_video(12, batch_size=2, num_frames=8, cfg=cfg),
            "text_embeddings": jnp.zeros((2, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            "text_embeddings_mask": jnp.ones((2, cfg.text_seq_len), dtype=jnp.bool_),
            "actions": jnp.zeros((2, cfg.action_horizon, cfg.action_dim), dtype=jnp.float32),
        }
        output = model.generate_latents(batch, rng=jax.random.key(2), max_videos=1)
        assert output.predicted.shape[2] == cfg.num_video_latent_frames == 2
        assert np.isfinite(np.asarray(output.predicted)).all()

    def test_sample_actions_conditions_on_every_obs_latent(self, monkeypatch, tiny_config_path, single_device_mesh):
        """`sample_actions` must build obs conditioning from the latent descriptors as `compute_loss`
        does. Encoding the loaded frames directly can yield the same latent count over the wrong
        windows, so no shape check would catch it."""
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            **flow_mot_kwargs(hidden_dim=64),
            obs_latent_descriptors=_UNION_HISTORY,
            obs_num_frames=5,
        )
        assert cfg.num_obs_latents == 2

        obs_latents_per_encode_call: list[int] = []
        encode_obs_latents = model.encode_obs_latents

        def recording_encode(*args, **kwargs):
            latents = encode_obs_latents(*args, **kwargs)
            obs_latents_per_encode_call.append(int(latents.shape[2]))
            return latents

        monkeypatch.setattr(model, "encode_obs_latents", recording_encode)
        observation = _model.Observation(
            images={},
            image_masks={},
            state=jnp.zeros((2, 1), dtype=jnp.float32),
            text_embeddings=jnp.zeros((2, cfg.text_seq_len, cfg.text_dim), dtype=jnp.float32),
            text_embeddings_mask=jnp.ones((2, cfg.text_seq_len), dtype=jnp.bool_),
            observation_video=self.random_video(13, batch_size=2, num_frames=5, cfg=cfg),
        )
        actions = model.sample_actions(jax.random.key(4), _value_fn.Transition(observation=observation))
        assert obs_latents_per_encode_call == [cfg.num_obs_latents]
        assert jnp.all(jnp.isfinite(actions.actions))

    def test_anchored_history_layout_is_one_causal_pass_from_the_anchor(self, shared_tiny_model, single_device_mesh):
        """Both descriptors of the anchored recipe must agree with a single fresh-cache encode of
        frames -8..16: the obs one because a causal VAE's early slots do not see later frames, the
        pred one by construction. Shape checks cannot see this: an unanchored encode emits the
        same four prediction latents over the same pixels."""
        del single_device_mesh
        model, cfg = shared_tiny_model("anchored_history")
        assert cfg.obs_history_offsets == _quarter_second_frames(*range(-8, 1))
        assert cfg.num_obs_latents == 3
        assert cfg.num_video_latent_frames == 4

        obs_video = self.random_video(21, batch_size=2, num_frames=9, cfg=cfg)
        pred_video = self.random_video(22, batch_size=2, num_frames=16, cfg=cfg)

        # 25 frames at ds=4 give 7 slots.
        anchored = model.encode_composite_video(jnp.concatenate([obs_video, pred_video], axis=2))
        assert anchored.shape[2] == 7
        np.testing.assert_array_equal(np.asarray(model.encode_obs_latents(obs_video)), np.asarray(anchored[:, :, :3]))
        pred_latents = model.encode_video_latents(obs_video, pred_video)
        np.testing.assert_array_equal(np.asarray(pred_latents), np.asarray(anchored[:, :, 3:7]))

        # Restarting the cache at the anchor frame yields four prediction latents of the same
        # shape over the same pixels, and different values.
        unanchored = model.encode_composite_video(jnp.concatenate([obs_video[:, :, -1:], pred_video], axis=2))
        assert unanchored.shape[2] == 5
        assert not np.allclose(np.asarray(pred_latents), np.asarray(unanchored[:, :, 1:5]))

    def test_anchored_descriptors_decode_behind_every_obs_latent(
        self, monkeypatch, shared_tiny_model, single_device_mesh
    ):
        """A layout matching neither preset still decodes: one pass over obs plus prediction latents,
        returning only the predicted frames."""
        del single_device_mesh
        shared_model, cfg = shared_tiny_model("anchored_history")
        model = nnx.clone(shared_model)
        obs_video = self.random_video(31, batch_size=2, num_frames=9, cfg=cfg)
        pred_video = self.random_video(32, batch_size=2, num_frames=16, cfg=cfg)
        pred_latents = model.encode_video_latents(obs_video, pred_video)

        decoded_latent_counts: list[int] = []
        decode_composite_latents = model.decode_composite_latents

        def recording_decode(latents):
            decoded_latent_counts.append(int(latents.shape[2]))
            return decode_composite_latents(latents)

        monkeypatch.setattr(model, "decode_composite_latents", recording_decode)
        (video,) = model.latents_to_videos_uint8(pred_latents, obs_video=obs_video)
        # One decode over the three obs latents plus the four prediction latents.
        assert decoded_latent_counts == [7]
        assert video.dtype == np.uint8
        # 25 decoded frames (1 + 6 * ds) minus the 9 context frames the obs latents cover.
        assert video.shape[1] == 16, video.shape

    def test_decode_rejects_descriptors_without_a_faithful_inverse(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self._build(
            monkeypatch,
            tiny_config_path,
            pred_latent_descriptors=(
                _descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.5, 1.0, 1.5, 2.0)), emitted_slots=(1,)),
            ),
            prediction_video_offsets=quarter_second_grid(8),
            pred_num_frames=8,
        )
        with pytest.raises(ValueError, match="cannot faithfully invert"):
            model.latents_to_videos_uint8(
                jnp.zeros((2, cfg.latent_channels, 1, 4, 8), dtype=jnp.float32),
                obs_video=self.random_video(33, batch_size=2, num_frames=1, cfg=cfg),
            )


# A real LTX-2 video VAE small enough for the CPU, downsampling 4x in time and 8x in space like the tiny model's fake
# VAE: a 2x2 patchify and two spatiotemporal stages.
_TINY_LTX_VAE_CONFIG = {
    "latent_channels": 16,
    "patch_size": 2,
    "block_out_channels": [8, 16],
    "down_block_types": ["LTX2VideoDownBlock3D", "LTX2VideoDownBlock3D"],
    "spatio_temporal_scaling": [True, True],
    "layers_per_block": [1, 1, 1],
    "downsample_type": ["spatiotemporal", "spatiotemporal"],
    "decoder_block_out_channels": [8, 16],
    "decoder_layers_per_block": [1, 1, 1],
    "decoder_spatio_temporal_scaling": [True, True],
    "decoder_inject_noise": [False, False, False],
    "upsample_residual": [True, True],
    "upsample_factor": [2, 2],
    "upsample_type": ["spatiotemporal", "spatiotemporal"],
}


class TestDiagnosticFutureDecode(TinyJointModelBuilder):
    """Diagnostic future decoding on a real tiny VAE.

    A separate class from `TestLatentDescriptorEncoding` because that class's shared models keep a fake VAE installed
    until the class ends, and these tests need the real decoder's weights and dtypes.
    """

    def test_diagnostic_future_decode_runs_the_decoder_in_bfloat16_and_leaves_the_model_untouched(
        self, monkeypatch, tmp_path, single_device_mesh
    ):
        del single_device_mesh
        from flax import nnx

        tiny_vae_path = make_tiny_metadata(tmp_path, vae_config_overrides=_TINY_LTX_VAE_CONFIG)
        model, cfg = self.build_model(
            monkeypatch, tiny_vae_path, install_vae=lambda monkeypatch, cfg: None, **_anchored_history_descriptors()
        )
        obs_video = self.random_video(41, batch_size=1, num_frames=9, cfg=cfg)
        pred_latents = jnp.asarray(
            np.random.default_rng(42).normal(
                size=(2, cfg.latent_channels, 4, cfg.pixel_height // 8, cfg.pixel_width // 8)
            ),
            dtype=jnp.float32,
        )
        pred_latents_before = np.asarray(pred_latents)
        decoder_dtypes_before = {
            str(path): variable.get_value().dtype
            for path, variable in nnx.iter_graph(model.vae.decoder)
            if isinstance(variable, nnx.Param)
        }
        assert set(decoder_dtypes_before.values()) == {jnp.dtype(jnp.float32)}

        frames = model.decode_future_frames_uint8(pred_latents, obs_video)

        observation_latents = model.encode_composite_video(obs_video)
        joint_latents = jnp.concatenate([jnp.repeat(observation_latents, 2, axis=0), pred_latents], axis=2)
        float32_pixels = model.decode_composite_latents(joint_latents)[:, :, 9:]
        float32_frames = np.asarray(
            (jnp.clip((jnp.transpose(float32_pixels, (0, 2, 3, 4, 1)) + 1.0) * 0.5, 0.0, 1.0) * 255.0).astype(jnp.uint8)
        )
        assert frames.dtype == jnp.uint8
        assert frames.shape == float32_frames.shape
        assert frames.shape[0] == 2
        assert frames.shape[2:] == (cfg.pixel_height, cfg.pixel_width, 3)
        mean_absolute_difference_levels = float(
            np.mean(np.abs(np.asarray(frames).astype(np.float32) - float32_frames.astype(np.float32)))
        )
        print(f"bf16 vs fp32 decode: mean abs diff {mean_absolute_difference_levels:.4f} uint8 levels")
        assert mean_absolute_difference_levels < 4.0
        assert np.asarray(frames).std() > 0.0

        np.testing.assert_array_equal(np.asarray(pred_latents), pred_latents_before)
        decoder_dtypes_after = {
            str(path): variable.get_value().dtype
            for path, variable in nnx.iter_graph(model.vae.decoder)
            if isinstance(variable, nnx.Param)
        }
        assert decoder_dtypes_after == decoder_dtypes_before
        assert model.vae.decoder.conv_in.conv.dtype == jnp.dtype(jnp.float32)

    def test_diagnostic_future_decode_from_cached_observation_latents_matches_and_needs_no_more_memory(
        self, monkeypatch, tmp_path, single_device_mesh
    ):
        """Decoding from cached observation latents gives the frames of decoding from the observation video, with no
        more temporary memory, and the bfloat16 decode stays within a few uint8 levels of the float32 one.

        The bfloat16 decode's memory saving is not asserted: the CPU backend the tests run on upcasts bfloat16
        convolutions to float32 after optimization, so there the bfloat16 program can need more temporary memory.
        """
        del single_device_mesh
        from flax import nnx

        tiny_vae_path = make_tiny_metadata(tmp_path, vae_config_overrides=_TINY_LTX_VAE_CONFIG)
        model, cfg = self.build_model(
            monkeypatch, tiny_vae_path, install_vae=lambda monkeypatch, cfg: None, **_anchored_history_descriptors()
        )
        obs_video = self.random_video(41, batch_size=1, num_frames=9, cfg=cfg)
        latents = jnp.asarray(
            np.random.default_rng(42).normal(
                size=(1, cfg.latent_channels, 4, cfg.pixel_height // 8, cfg.pixel_width // 8)
            ),
            dtype=jnp.float32,
        )
        graphdef, state = nnx.split(model)
        observation_latents = model.encode_composite_video(obs_video)

        def decode_from_video(state, latents, observation_video):
            return nnx.merge(graphdef, state).decode_future_frames_uint8(latents, observation_video)

        def decode_from_latents(state, latents, observation_latents):
            return nnx.merge(graphdef, state).decode_future_frames_uint8(
                latents, observation_latents=observation_latents
            )

        def compile_and_run(decode, observation_argument):
            compiled = jax.jit(decode).lower(state, latents, observation_argument).compile()
            return compiled.memory_analysis(), np.asarray(compiled(state, latents, observation_argument))

        bfloat16_analysis, bfloat16_frames = compile_and_run(decode_from_video, obs_video)
        cached_analysis, cached_frames = compile_and_run(decode_from_latents, observation_latents)
        monkeypatch.setattr(_joint_vae, "vae_with_bfloat16_decoder", lambda vae: vae)
        jax.clear_caches()
        _, float32_frames = compile_and_run(decode_from_video, obs_video)
        assert cached_analysis.temp_size_in_bytes <= bfloat16_analysis.temp_size_in_bytes
        assert bfloat16_frames.dtype == np.uint8
        assert bfloat16_frames.shape == float32_frames.shape
        mean_absolute_difference_levels = np.mean(
            np.abs(bfloat16_frames.astype(np.float32) - float32_frames.astype(np.float32))
        )
        assert mean_absolute_difference_levels < 4.0
        np.testing.assert_array_equal(cached_frames, bfloat16_frames)


def test_a_batch_carries_the_state_history_only_on_the_current_observation():
    rng = np.random.default_rng(0)
    batch = {"state": _random_unified_states(rng, (2,))}

    without_history, _ = _value_fn._extract_observations_from_batch(batch)
    assert without_history.state_history is None

    history = _random_unified_states(rng, (2, 3))
    transition_batch = {
        **batch,
        "state_history": history,
        "next_state": _random_unified_states(rng, (2,)),
        "reward": np.zeros((2,), dtype=np.float32),
        "next_actions": np.zeros((2, 4, 7), dtype=np.float32),
        "mc_return": np.zeros((2,), dtype=np.float32),
        "termination": np.zeros((2,), dtype=bool),
        "truncation": np.zeros((2,), dtype=bool),
    }
    observation, next_observation = _value_fn._extract_observations_from_batch(transition_batch)
    np.testing.assert_array_equal(observation.state_history, history)
    assert next_observation is not None
    assert next_observation.state_history is None


def test_the_state_history_pad_mask_travels_with_the_state_history_into_the_observation():
    rng = np.random.default_rng(0)
    state = _random_unified_states(rng, (2,))
    history = _random_unified_states(rng, (2, 3))
    is_pad = np.asarray([[False, True, True], [False, False, True]])

    restored = _model.Observation.from_dict({"state": state, "state_history": history, "state_history_is_pad": is_pad})

    np.testing.assert_array_equal(restored.state_history_is_pad, is_pad)
    assert _model.Observation.from_dict({"state": state, "state_history": history}).state_history_is_pad is None


def test_a_batch_carries_the_state_history_pad_mask_as_bool_on_the_current_observation_only():
    rng = np.random.default_rng(0)
    is_pad = np.asarray([[False, True, True], [False, False, True]])
    batch = {
        "state": _random_unified_states(rng, (2,)),
        "state_history": _random_unified_states(rng, (2, 3)),
        "state_history_is_pad": is_pad.astype(np.int32),
        "next_state": _random_unified_states(rng, (2,)),
        "reward": np.zeros((2,), dtype=np.float32),
        "next_actions": np.zeros((2, 4, 7), dtype=np.float32),
        "mc_return": np.zeros((2,), dtype=np.float32),
        "termination": np.zeros((2,), dtype=bool),
        "truncation": np.zeros((2,), dtype=bool),
    }

    observation, next_observation = _value_fn._extract_observations_from_batch(batch)

    assert observation.state_history_is_pad.dtype == jnp.bool_
    np.testing.assert_array_equal(observation.state_history_is_pad, is_pad)
    assert next_observation is not None
    assert next_observation.state_history_is_pad is None
    legacy_batch = {key: value for key, value in batch.items() if key != "state_history_is_pad"}
    assert _value_fn._extract_observations_from_batch(legacy_batch)[0].state_history_is_pad is None


def test_the_pad_key_of_the_padding_mask_contract_names_the_observation_field_and_the_batch_entry():
    rng = np.random.default_rng(0)
    pad_key = str(_joint_config.StateHistoryLayout("legacy_by_lag", (0.1, 0.2)).data_contract()["is_pad_key"])
    batch = {
        "state": _random_unified_states(rng, (1,)),
        "state_history": _random_unified_states(rng, (1, 2)),
        pad_key: np.asarray([[False, True]]),
    }

    observation_from_dict = _model.Observation.from_dict(batch)
    observation_from_batch, _ = _value_fn._extract_observations_from_batch(batch)

    for observation in (observation_from_dict, observation_from_batch):
        np.testing.assert_array_equal(getattr(observation, pad_key), batch[pad_key])


# -----------------------------------------------------------------------------
# Absent-camera and absent-arm masking
# -----------------------------------------------------------------------------


def test_camera_tile_slots_follow_each_tile_layout():
    np.testing.assert_array_equal(_joint_model.camera_tile_slots("row", 2, 6), [[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2]])
    np.testing.assert_array_equal(
        _joint_model.camera_tile_slots("fastwam", 4, 4),
        [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 2, 2], [1, 1, 2, 2]],
    )
    with pytest.raises(ValueError, match="divisible by 3"):
        _joint_model.camera_tile_slots("row", 2, 4)
    with pytest.raises(ValueError, match="even latent grid"):
        _joint_model.camera_tile_slots("fastwam", 3, 4)


def test_camera_token_keep_hides_every_frame_of_an_absent_tile_in_backbone_token_order():
    camera_present = jnp.asarray([[False, True, True], [True, True, False]])
    keep = np.asarray(_joint_model.camera_token_keep(camera_present, "row", 2, 2, 3))
    # Tokens are time-major, then height, then width; each latent column is one camera's tile here.
    grid = keep.reshape(2, 2, 2, 3)
    assert not grid[0, :, :, 0].any()
    assert grid[0, :, :, 1:].all()
    assert not grid[1, :, :, 2].any()
    assert grid[1, :, :, :2].all()


def test_video_loss_over_present_cells_ignores_absent_tiles():
    squared_error = jax.random.uniform(jax.random.key(0), (2, 4, 3, 2, 3))
    present = jnp.asarray([[[False, True, True]] * 2, [[True, True, True]] * 2])
    loss = _losses.mean_over_present_cells(squared_error, present)
    np.testing.assert_allclose(loss[0], jnp.mean(squared_error[0][:, :, :, 1:], axis=(0, 2, 3)), rtol=1e-6)
    np.testing.assert_allclose(loss[1], jnp.mean(squared_error[1], axis=(0, 2, 3)), rtol=1e-6)
    changed = squared_error.at[0, :, :, :, 0].set(100.0)
    np.testing.assert_allclose(_losses.mean_over_present_cells(changed, present), loss, rtol=1e-6)
    np.testing.assert_array_equal(
        _losses.mean_over_present_cells(squared_error, None), jnp.mean(squared_error, axis=(1, 3, 4))
    )


def test_absent_camera_masking_rejects_whole_composite_crops():
    from optimist.value_functions.heads import RegressionHeadConfig
    from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
    from optimist.value_functions.value_function import MCValueFunctionConfig

    value_function = MCValueFunctionConfig(
        network_config=PrecomputedFeaturesNetworkConfig(feature_dim=5120, action_horizon=12),
        head_config=RegressionHeadConfig(),
    )
    with pytest.raises(ValueError, match="mask_absent_cameras needs each camera's tile in a fixed place"):
        _joint_config.JointVideoModelConfig(
            value_function_config=value_function, mask_absent_cameras=True, video_augmentation="dreamzero"
        )
    _joint_config.JointVideoModelConfig(
        value_function_config=value_function, mask_absent_cameras=True, video_augmentation="dreamzero_color"
    )


def test_absent_arm_action_keep_drops_only_the_absent_arms_dimensions():
    keep = np.asarray(_joint_model.absent_arm_action_keep(jnp.asarray([[False, True], [True, True], [True, False]])))

    left = np.zeros(20, dtype=bool)
    left[[0, 1, 2, 6, 7, 8, 9, 10, 11, 18]] = True
    np.testing.assert_array_equal(keep[0], ~left)
    np.testing.assert_array_equal(keep[1], np.ones(20, dtype=bool))
    np.testing.assert_array_equal(keep[2], left)


def test_expert_arm_pose_features_zero_what_an_absent_arm_defines():
    rng = np.random.default_rng(0)
    state = np.zeros((2, 16), np.float32)
    state[:, :6] = rng.normal(size=(2, 6))
    quats = rng.normal(size=(2, 2, 4))
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    state[:, 6:10], state[:, 10:14] = quats[:, 0], quats[:, 1]

    gravity, relative_pose = _joint_model._expert_arm_pose_features(
        jnp.asarray(state), jnp.asarray([[False, True], [True, True]])
    )
    unmasked_gravity, unmasked_pose = _joint_model._expert_arm_pose_features(jnp.asarray(state))

    np.testing.assert_array_equal(np.asarray(gravity[0, :3]), 0.0)
    np.testing.assert_allclose(np.asarray(gravity[0, 3:]), np.asarray(unmasked_gravity[0, 3:]))
    np.testing.assert_array_equal(np.asarray(relative_pose[0]), 0.0)
    np.testing.assert_allclose(np.asarray(gravity[1]), np.asarray(unmasked_gravity[1]))
    np.testing.assert_allclose(np.asarray(relative_pose[1]), np.asarray(unmasked_pose[1]))


class TestIqlValueExperts(TinyJointModelBuilder):
    """IQL on readout-only value experts that read no actions: Q over the observation and the future video, V over
    the observation alone, and Q's Polyak target (`IQLReadoutValueFunctionConfig`)."""

    @staticmethod
    def _iql_kwargs() -> dict[str, Any]:
        from maxdiffusion.models.joint.mot_config import MoTExpertSpec
        from maxdiffusion.models.joint.mot_config import MoTSourceSpec
        from maxdiffusion.models.joint.mot_config import MoTSpec

        from optimist.value_functions.heads import RegressionHeadConfig
        from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
        from optimist.value_functions.value_function import IQLReadoutValueFunctionConfig

        hidden_dim = 32
        q_expert = MoTExpertSpec(
            name=_joint_config.IQL_Q_EXPERT_NAME,
            hidden_dim=hidden_dim,
            ffn_dim=2 * hidden_dim,
            attention_sources=(
                MoTSourceSpec(gradient="stop_gradient"),
                MoTSourceSpec(stream="video", gradient="stop_gradient"),
            ),
            token_inputs=(),
        )
        v_expert = dataclasses.replace(
            q_expert,
            name=_joint_config.IQL_V_EXPERT_NAME,
            attention_sources=(MoTSourceSpec(gradient="stop_gradient"),),
        )
        target_q_expert = dataclasses.replace(
            q_expert, name=_joint_config.IQL_TARGET_Q_EXPERT_NAME, polyak_target_of=q_expert.name
        )
        return {
            "mot_config": MoTSpec(experts=(q_expert, v_expert, target_q_expert)),
            "value_function_config": IQLReadoutValueFunctionConfig(
                network_config=PrecomputedFeaturesNetworkConfig(feature_dim=hidden_dim, action_horizon=4),
                head_config=RegressionHeadConfig(),
                expectile=0.7,
                discount=0.9,
                target_decay=0.5,
            ),
            "expert_video_conditioning": "dataset_t0",
            "video_loss_weight": 0.0,
        }

    @staticmethod
    def _transition(cfg, *, seed: int = 0):
        transition = make_tiny_transition(cfg)
        batch_size = transition.reward.shape[0]
        latent_spec = cfg.external_video_latents_spec(batch_size=batch_size)["observation_latents"]
        keys = jax.random.split(jax.random.key(seed), 3)
        return transition.replace(
            observation_video=jax.random.normal(keys[0], transition.observation_video.shape),
            prediction_video=jax.random.normal(keys[1], transition.prediction_video.shape),
            next_observation_video=None,
            next_observation=transition.observation,
            next_observation_latents=jax.random.normal(keys[2], latent_spec.shape, dtype=jnp.float32),
            reward=jnp.array([0.0, 1.0], dtype=jnp.float32),
            termination=jnp.array([False, True]),
            goal_relabelled=jnp.array([True, False]),
        )

    @staticmethod
    def _randomize_parameters(model) -> None:
        """Give the experts and heads small random parameters: their zero-initialized readouts and output layers
        would otherwise make every value 0 whatever the inputs. The Polyak targets get values of their own, so a
        mix-up of Q and its target shows."""
        experts_and_heads = nnx.All(
            nnx.Param, nnx_utils.PathRegex(".*(?:mot_experts|mot_target_experts|value_function).*")
        )
        state = nnx.state(model, experts_and_heads)
        leaves, treedef = jax.tree.flatten(state)
        keys = jax.random.split(jax.random.key(5), len(leaves))
        nnx.update(
            model,
            jax.tree.unflatten(
                treedef,
                [0.2 * jax.random.normal(key, leaf.shape, leaf.dtype) for key, leaf in zip(keys, leaves, strict=True)],
            ),
        )

    def test_compute_loss_bootstraps_only_continuing_transitions_from_the_successor(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self.build_model(monkeypatch, tiny_config_path, **self._iql_kwargs())
        self._randomize_parameters(model)
        transition = self._transition(cfg)
        loss, info = model.compute_loss(transition, train=False, rng=jax.random.key(3))
        assert loss.shape == (2,)
        assert jnp.all(jnp.isfinite(loss))
        for key in ("value/q_loss", "value/v_loss", "value/relabelled_fraction", "value/successor_fusion_canary"):
            assert key in info
        assert float(info["value/successor_fusion_canary"]) == 0.0

        other_successor = self._transition(cfg, seed=7).next_observation_latents
        other_loss, _ = model.compute_loss(
            transition.replace(next_observation_latents=other_successor), train=False, rng=jax.random.key(3)
        )
        # Sample 0 continues, so its target moves with the successor; sample 1 terminates.
        assert not np.isclose(float(loss[0]), float(other_loss[0]), rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(float(loss[1]), float(other_loss[1]), rtol=1e-5, atol=1e-7)

    def test_a_raw_successor_video_gives_the_loss_of_its_encoded_latents(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self.build_model(monkeypatch, tiny_config_path, **self._iql_kwargs())
        self._randomize_parameters(model)
        transition = self._transition(cfg)
        successor_video = jax.random.normal(jax.random.key(9), transition.observation_video.shape)
        successor_latents = model.encode_obs_latents(jnp.asarray(successor_video, dtype=model.dtype))

        loss_from_latents, _ = model.compute_loss(
            transition.replace(next_observation_latents=successor_latents), train=False, rng=jax.random.key(3)
        )
        loss_from_video, _ = model.compute_loss(
            transition.replace(next_observation_latents=None, next_observation_video=successor_video),
            train=False,
            rng=jax.random.key(3),
        )

        np.testing.assert_allclose(loss_from_video, loss_from_latents, rtol=1e-5, atol=1e-7)

    def test_gradients_train_q_and_v_and_leave_the_targets_alone(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        del single_device_mesh
        model, cfg = self.build_model(monkeypatch, tiny_config_path, **self._iql_kwargs())
        self._randomize_parameters(model)
        transition = self._transition(cfg)
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)

        def total_loss(params):
            loss, _ = nnx.merge(graphdef, params, rest).compute_loss(transition, train=False, rng=jax.random.key(3))
            return jnp.sum(loss)

        gradients = jax.grad(total_loss)(params)

        def largest(tree) -> float:
            return max(float(jnp.max(jnp.abs(leaf))) for leaf in jax.tree.leaves(tree))

        for expert_gradients in gradients["backbone"]["mot_experts"].values():
            assert largest(expert_gradients) > 0
        assert largest(gradients["backbone"]["mot_target_experts"]) == 0.0
        assert largest(gradients["value_function"]["head"]) > 0
        assert largest(gradients["value_function"]["v_head"]) > 0
        assert largest(gradients["value_function"]["target_q_readout_head"]) == 0.0

    def test_post_step_update_moves_the_target_expert_toward_q(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, _ = self.build_model(monkeypatch, tiny_config_path, **self._iql_kwargs())
        q_expert = model.backbone.mot_experts[0]
        (target_expert,) = model.backbone.mot_target_experts
        assert q_expert.spec.name == _joint_config.IQL_Q_EXPERT_NAME
        before = jax.tree.leaves(nnx.state(target_expert, nnx.Param))
        for online, target in zip(jax.tree.leaves(nnx.state(q_expert, nnx.Param)), before, strict=True):
            np.testing.assert_array_equal(np.asarray(online), np.asarray(target))

        nnx.update(q_expert, jax.tree.map(lambda leaf: leaf + 1.0, nnx.state(q_expert, nnx.Param)))
        model.post_step_update()
        # target_decay is 0.5, so the target moves halfway.
        for old, new in zip(before, jax.tree.leaves(nnx.state(target_expert, nnx.Param)), strict=True):
            np.testing.assert_allclose(np.asarray(new), np.asarray(old) + 0.5, rtol=1e-5, atol=1e-5)

    def test_target_parameters_are_never_trainable(self, monkeypatch, tiny_config_path, single_device_mesh):
        del single_device_mesh
        model, _ = self.build_model(monkeypatch, tiny_config_path, **self._iql_kwargs())
        target_paths = [
            "/".join(str(part) for part in path)
            for path, _ in nnx.state(model, nnx_utils.EMA_TARGET_PARAM_FILTER).flat_state()
        ]
        assert any(path.startswith("backbone/mot_target_experts/") for path in target_paths)
        assert any(path.startswith("value_function/target_q_readout_head/") for path in target_paths)
        assert not any("mot_experts" in path or "v_head" in path for path in target_paths)

    def test_a_video_only_warm_start_leaves_the_experts_and_their_targets_fresh_and_equal(
        self, monkeypatch, tiny_config_path, single_device_mesh
    ):
        """The registered IQL config warm-starts from a video-only checkpoint, which holds neither."""
        del single_device_mesh
        model, _ = self.build_model(monkeypatch, tiny_config_path, **self._iql_kwargs())
        destination = nnx.state(model, nnx.Param).to_pure_dict()
        source = {
            "backbone": {key: value for key, value in destination["backbone"].items() if not key.startswith("mot_")}
        }
        if "vae" in destination:
            source["vae"] = destination["vae"]
        monkeypatch.setattr(
            _weight_loaders._model, "restore_params", lambda path, **kwargs: {"critic": {"params": source}}
        )
        monkeypatch.setattr(_weight_loaders.download, "maybe_download", lambda path: path)
        loader = _weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path="video_only", restore_destination_only=True
        )

        loaded = loader.load(destination)

        online_experts = loaded["backbone"]["mot_experts"]
        (target_expert,) = loaded["backbone"]["mot_target_experts"].values()
        jax.tree.map(np.testing.assert_array_equal, online_experts, destination["backbone"]["mot_experts"])
        jax.tree.map(np.testing.assert_array_equal, next(iter(online_experts.values())), target_expert)

    def test_config_rejects_experts_that_do_not_fit_iql(self):
        from maxdiffusion.models.joint.mot_config import MoTSpec

        kwargs = self._iql_kwargs()
        q_expert, v_expert, target_q_expert = kwargs["mot_config"].experts
        base = {
            "backbone": _ltx_backbone.LtxBackboneSpec(),
            "action_dim": 4,
            "action_horizon": 4,
            **{key: value for key, value in kwargs.items() if key != "mot_config"},
        }
        with pytest.raises(ValueError, match="needs exactly the MoT experts"):
            _joint_config.JointVideoModelConfig(**base, mot_config=MoTSpec(experts=(q_expert, v_expert)))
        video_reading_v = dataclasses.replace(v_expert, attention_sources=q_expert.attention_sources)
        with pytest.raises(ValueError, match="the observation alone"):
            _joint_config.JointVideoModelConfig(
                **base, mot_config=MoTSpec(experts=(q_expert, video_reading_v, target_q_expert))
            )
