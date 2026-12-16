import dataclasses
import json

import numpy as np
import pytest

from optimist.policies import yam_policy
from optimist.policies.policy_config import build_serving_transforms
from optimist.policies.yam_policy_testing import INTERIOR_JOINTS
from optimist.policies.yam_policy_testing import poses_of
from optimist.training.config.configs import maxdiffusion_mot_config_available
from optimist.video_prediction import text_encoder_testing as _text_encoder_testing
from optimist.video_prediction.backbones import ltx_testing as _ltx_testing
from optimist.video_prediction.joint import model_testing
import optimist.video_prediction.joint.config as _joint_config
from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import text_embedding_lookup as _text_embedding_lookup
from optimist_core import yam_inputs as _yam_inputs
from optimist_core.normalize import NormStats
from optimist_core.text_embedding_lookup import PromptAllowlist
import optimist_core.transforms as _transforms
from optimist_data.data_configs.joint import JointLeRobotDataConfig
from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig

# A valid gripper pose for the requests whose state no assertion reads.
_PLACEHOLDER_POSE = yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE


def test_yam_history_serving_transforms_preserve_ordered_camera_frames(tmp_path):
    model_config = _ltx_testing.joint_model_config("unused.json")
    data = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path)).create(
        tmp_path, model_config, load_norm_stats=False
    )
    num_history_frames = model_config.obs_num_frames - 1
    observation = {
        "observation/state": _PLACEHOLDER_POSE.copy(),
        **{key: np.full((16, 16, 3), 200, dtype=np.uint8) for key in yam_policy.CAMERA_KEYS.values()},
        **{
            key: np.stack([np.full((16, 16, 3), index, np.uint8) for index in range(num_history_frames)])
            for key in yam_policy.HISTORY_CAMERA_KEYS.values()
        },
    }
    validate_history, yam_inputs = data.data_transforms.inputs[:2]
    assert isinstance(validate_history, _yam_inputs.ValidateHistoryRequest)
    transformed = yam_inputs(validate_history(observation))
    history = transformed["observation_history_video"]
    current = transformed["observation_video"]
    assert history.shape[1] + current.shape[1] == model_config.obs_num_frames
    # Constant camera frames survive the training composite layout in temporal order.
    for index in range(num_history_frames):
        np.testing.assert_allclose(history[:, index], index / 127.5 - 1, atol=1e-6)
    np.testing.assert_allclose(current, 200 / 127.5 - 1, atol=1e-6)


def _joint_model_config(*, predict_actions: bool) -> _joint_config.JointVideoModelConfig:
    """Sampling actions requires a MoT flow expert."""
    if not predict_actions:
        return _joint_config.JointVideoModelConfig(pixel_height=448, pixel_width=544, value_loss_weight=0.0)
    if not maxdiffusion_mot_config_available():
        pytest.skip("requires the optional MaxDiffusion package")
    return model_testing.joint_model_config(pixel_height=448, pixel_width=544, **model_testing.flow_mot_kwargs())


@pytest.mark.parametrize(("predict_actions", "expects_inverse_delta"), [(True, True), (False, False)])
def test_yam_mot_serving_inverts_chunk_deltas_only_for_models_that_sample_actions(
    tmp_path, predict_actions, expects_inverse_delta
):
    data_config = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path)).create(
        tmp_path, _joint_model_config(predict_actions=predict_actions), load_norm_stats=False
    )

    has_inverse_delta = any(
        isinstance(transform, _transforms.InverseChunkWiseDeltaActions)
        for transform in data_config.data_transforms.outputs
    )
    assert has_inverse_delta is expects_inverse_delta
    assert data_config.use_chunk_wise_delta


def _joint_action_model_config() -> _joint_config.JointVideoModelConfig:
    return dataclasses.replace(_joint_model_config(predict_actions=True), action_dim=14)


def test_yam_mot_serving_of_joint_actions_adds_the_deltas_onto_the_requests_measured_joints(tmp_path):
    from optimist_core import unified_state_action_spaces as _spaces

    factory = YamMotInferenceDataConfig(
        text_embeddings_dir=str(tmp_path),
        action_space_spec=_spaces.YAM_JOINT_ACTION_SPEC,
        skip_norm_mask={"actions": (6, 13), "state": (14, 15)},
        joint_actions=True,
    )
    data_config = factory.create(tmp_path, _joint_action_model_config(), load_norm_stats=False)
    norm_stats = {
        "state": NormStats(mean=np.zeros(16), std=np.ones(16)),
        "actions": NormStats(mean=np.full(14, 0.5), std=np.full(14, 2.0)),
    }
    _, output_chain = build_serving_transforms(data_config, norm_stats)

    assert [type(t) for t in data_config.data_transforms.inputs[1:3]] == [
        _yam_inputs.YamMotInputs,
        _yam_inputs.YamJointChunkReference,
    ]
    assert data_config.unified_action_space_mapping is None
    normalized_chunk = np.tile(np.linspace(-1.0, 1.0, 14, dtype=np.float32), (3, 1))
    outputs = {
        "actions": normalized_chunk.copy(),
        "state": np.zeros(16, np.float32),
        _yam_inputs.CHUNK_DELTA_REFERENCE_KEY: INTERIOR_JOINTS.astype(np.float32),
    }
    for transform in output_chain:
        outputs = transform(outputs)

    arm_dims = [dim for dim in range(14) if dim not in (6, 13)]
    unnormalized = normalized_chunk * 2.0 + 0.5
    np.testing.assert_allclose(
        outputs["actions"][:, arm_dims], unnormalized[:, arm_dims] + INTERIOR_JOINTS[arm_dims], atol=1e-5
    )
    np.testing.assert_allclose(outputs["actions"][:, [6, 13]], normalized_chunk[:, [6, 13]], atol=1e-5)
    assert _yam_inputs.CHUNK_DELTA_REFERENCE_KEY not in outputs


def test_yam_mot_serving_of_joint_actions_needs_the_joint_action_space():
    with pytest.raises(ValueError, match="YAM_JOINT_ACTION_SPEC"):
        YamMotInferenceDataConfig(joint_actions=True)


def test_yam_mot_serving_checks_the_history_of_a_request_before_any_other_transform_reads_it(tmp_path):
    model_config = _joint_model_config(predict_actions=False)
    factory = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path))

    data_config = factory.create(tmp_path, model_config, load_norm_stats=False)

    first_input, second_input = data_config.data_transforms.inputs[:2]
    assert isinstance(first_input, _yam_inputs.ValidateHistoryRequest)
    assert first_input.contract == _yam_inputs.expert_history_serving_contract(
        model_config, commanded_action_groups=factory.commanded_action_groups
    )
    assert first_input.contract == {"version": _yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION, "segments": []}
    assert isinstance(second_input, _yam_inputs.YamMotInputs)


def _serving_clip_transforms(data_config) -> list[_transforms.Clip]:
    input_chain, _ = build_serving_transforms(data_config, {})
    return [transform for transform in input_chain if isinstance(transform, _transforms.Clip)]


def test_yam_mot_serving_leaves_inputs_unclipped_by_default(tmp_path):
    data_config = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path)).create(
        tmp_path, _joint_model_config(predict_actions=True), load_norm_stats=False
    )

    assert data_config.clip_normalized_bounds is None
    assert _serving_clip_transforms(data_config) == []


def test_yam_mot_serving_clips_right_after_normalization_when_bounds_are_set(tmp_path):
    bounds = {"state": (-5.0, 5.0), "actions": (-5.0, 5.0)}
    data_config = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path), clip_normalized_bounds=bounds).create(
        tmp_path, _joint_model_config(predict_actions=False), load_norm_stats=False
    )

    input_chain, _ = build_serving_transforms(data_config, {})
    normalize_position = next(i for i, t in enumerate(input_chain) if isinstance(t, _transforms.Normalize))
    assert isinstance(input_chain[normalize_position + 1], _transforms.Clip)
    assert input_chain[normalize_position + 1].clip_bounds["actions"] == (-5.0, 5.0)
    assert data_config.clip_normalized_bounds == bounds


def test_yam_mot_serving_normalizes_with_the_floored_quantile_scheme_the_checkpoint_trained_under(tmp_path):
    bounds = {"state": (-5.0, 5.0), "actions": (-3.0, 3.0)}
    quantile = YamMotInferenceDataConfig(
        text_embeddings_dir=str(tmp_path), clip_normalized_bounds=bounds, normalization_scheme="quantile"
    ).create(tmp_path, _joint_model_config(predict_actions=True), load_norm_stats=False)
    zscore = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path)).create(
        tmp_path, _joint_model_config(predict_actions=True), load_norm_stats=False
    )

    assert (quantile.use_quantile_norm, quantile.quantile_scale_floor) == (True, 1e-3)
    assert (zscore.use_quantile_norm, zscore.quantile_scale_floor) == (False, None)


def test_yam_mot_serving_refuses_a_quantile_scheme_whose_action_clip_is_not_three(tmp_path):
    factory = YamMotInferenceDataConfig(
        text_embeddings_dir=str(tmp_path),
        clip_normalized_bounds={"state": (-5.0, 5.0), "actions": (-5.0, 5.0)},
        normalization_scheme="quantile",
    )

    with pytest.raises(ValueError, match="clips 'actions' at"):
        factory.create(tmp_path, _joint_model_config(predict_actions=True), load_norm_stats=False)


def test_yam_mot_serving_refuses_an_unknown_normalization_scheme():
    with pytest.raises(ValueError, match="normalization_scheme must be 'zscore' or 'quantile', got 'quantiles'"):
        YamMotInferenceDataConfig(normalization_scheme="quantiles")


@pytest.mark.parametrize("bounds", [None, {"state": (-5.0, 5.0)}], ids=["none", "state_only"])
def test_yam_mot_serving_refuses_a_quantile_scheme_without_an_action_clip(tmp_path, bounds):
    factory = YamMotInferenceDataConfig(
        text_embeddings_dir=str(tmp_path), clip_normalized_bounds=bounds, normalization_scheme="quantile"
    )

    with pytest.raises(ValueError, match=r"no bound for \['actions'\]"):
        factory.create(tmp_path, _joint_model_config(predict_actions=True), load_norm_stats=False)


def test_yam_mot_serving_applies_the_floor_to_the_normalize_and_unnormalize_it_builds(tmp_path):
    bounds = {"state": (-5.0, 5.0), "actions": (-3.0, 3.0)}
    data_config = YamMotInferenceDataConfig(
        text_embeddings_dir=str(tmp_path), clip_normalized_bounds=bounds, normalization_scheme="quantile"
    ).create(tmp_path, _joint_model_config(predict_actions=True), load_norm_stats=False)

    input_chain, output_chain = build_serving_transforms(data_config, {})

    (normalize,) = [transform for transform in input_chain if isinstance(transform, _transforms.Normalize)]
    (unnormalize,) = [transform for transform in output_chain if isinstance(transform, _transforms.Unnormalize)]
    assert (normalize.use_quantiles, normalize.quantile_scale_floor) == (True, 1e-3)
    assert (unnormalize.use_quantiles, unnormalize.quantile_scale_floor) == (True, 1e-3)


def test_yam_mot_serving_accepts_every_store_prompt_unless_a_subset_is_named(tmp_path):
    model_config = _joint_model_config(predict_actions=True)

    unrestricted = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path)).create(
        tmp_path, model_config, load_norm_stats=False
    )
    restricted = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path), allowed_prompts=("pick up",)).create(
        tmp_path, model_config, load_norm_stats=False
    )

    def has_allowlist(data_config) -> bool:
        return any(isinstance(t, PromptAllowlist) for t in data_config.data_transforms.inputs)

    assert not has_allowlist(unrestricted)
    assert has_allowlist(restricted)


def test_per_latent_prompt_requests_are_validated_against_the_served_model_layout(tmp_path):
    model = _prompt_serving_model()
    data = YamMotInferenceDataConfig().create(tmp_path, model, load_norm_stats=False)
    (validator,) = [
        transform
        for transform in data.data_transforms.inputs
        if isinstance(transform, _transforms.ValidateLatentTextInputs)
    ]
    num_latents = len(model.latent_covered_offsets)
    seq_len = model.text_seq_len
    current = (np.ones((seq_len, 4), dtype=np.float32), np.arange(seq_len) < 3)
    following = (np.full((seq_len, 4), 2.0, dtype=np.float32), np.arange(seq_len) < 4)
    request = _text_embedding_lookup.pack_latent_prompt_embeddings(
        [current, following],
        [0] * (num_latents - 2) + [1, 1],
        num_slots=model.num_latent_text_slots,
        seq_len=seq_len,
    )

    assert validator(dict(request)).keys() == request.keys()
    with pytest.raises(ValueError, match="latent_text_slots must be"):
        validator({**request, "latent_text_slots": request["latent_text_slots"][:-1]})
    history_reads_next_prompt = request["latent_text_slots"].copy()
    history_reads_next_prompt[0] = 1
    with pytest.raises(ValueError, match="history latents"):
        validator({**request, "latent_text_slots": history_reads_next_prompt})


def test_a_model_without_per_latent_prompts_gets_no_per_latent_prompt_validation(tmp_path):
    model_config = _joint_model_config(predict_actions=False)

    data = YamMotInferenceDataConfig().create(tmp_path, model_config, load_norm_stats=False)

    assert model_config.num_latent_text_slots is None
    assert not any(isinstance(t, _transforms.ValidateLatentTextInputs) for t in data.data_transforms.inputs)


def _registered_config(name: str):
    from optimist.training import config as _config

    if name not in _config._CONFIGS_DICT:
        if maxdiffusion_mot_config_available():
            pytest.fail(f"{name} is not a registered config")
        pytest.skip("maxdiffusion extra not installed; MoT configs unregistered")
    return _config._CONFIGS_DICT[name]


def _umi_serve_config():
    """A serve twin of experts that read a UMI state history."""
    from optimist.training.config.configs import ltx as _ltx_configs

    return _registered_config(_ltx_configs.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)


def test_an_action_model_with_per_latent_prompts_validates_them_exactly_when_it_reads_no_prompt_store(tmp_path):
    model = _umi_serve_config().model
    assert model.predict_actions
    assert model.num_latent_text_slots is not None
    client_packed = YamMotInferenceDataConfig()

    def has_validator(factory) -> bool:
        data = factory.create(tmp_path, model, load_norm_stats=False)
        return any(isinstance(t, _transforms.ValidateLatentTextInputs) for t in data.data_transforms.inputs)

    assert has_validator(client_packed)
    assert not has_validator(dataclasses.replace(client_packed, text_embeddings_dir=str(tmp_path)))
    with pytest.raises(ValueError, match="allowed_prompts needs text_embeddings_dir"):
        has_validator(dataclasses.replace(client_packed, allowed_prompts=("pick up",)))


def _yam_mot_inputs(data_config) -> _yam_inputs.YamMotInputs:
    (inputs,) = [t for t in data_config.data_transforms.inputs if isinstance(t, _yam_inputs.YamMotInputs)]
    return inputs


def test_serving_inputs_read_the_state_history_at_the_models_lags_only_for_umi_experts(tmp_path):
    config = _umi_serve_config()
    state_history = config.model.expert_history.state
    assert state_history is not None
    data = config.data.create(tmp_path, config.model, load_norm_stats=False)
    assert _yam_mot_inputs(data).state_history_lag_seconds == tuple(state_history.layout.row_lags)

    plain_model = _joint_model_config(predict_actions=False)
    plain_data = YamMotInferenceDataConfig(text_embeddings_dir=str(tmp_path)).create(
        tmp_path, plain_model, load_norm_stats=False
    )
    assert plain_model.expert_history.state is None
    assert _yam_mot_inputs(plain_data).state_history_lag_seconds is None


def _state_history_serving_chain(data_config, norm_stats) -> list[_transforms.DataTransformFn]:
    """The serving chain's state path: the YAM inputs, then Normalize and Clip (the prompt checks need encoders)."""
    input_chain, _ = build_serving_transforms(data_config, norm_stats)
    return [
        t for t in input_chain if isinstance(t, (_yam_inputs.YamMotInputs, _transforms.Normalize, _transforms.Clip))
    ]


def _run_chain(chain, data: dict) -> dict:
    for transform in chain:
        data = transform(data)
    return data


def _umi_request(inputs: _yam_inputs.YamMotInputs, poses: np.ndarray, history: np.ndarray) -> dict:
    return {
        yam_policy.COMPOSITE_KEY: np.zeros((inputs.composite_height, inputs.composite_width, 3), dtype=np.uint8),
        "observation/state": poses,
        _yam_inputs.STATE_HISTORY_KEY: history,
        _yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY: np.asarray(inputs.state_history_lag_seconds),
        _yam_inputs.STATE_HISTORY_IS_PAD_KEY: np.zeros(len(inputs.state_history_lag_seconds), dtype=np.bool_),
        "prompt": "take apart the blocks",
    }


def _checkpoint_schema_stats(*, state_half_range: float) -> dict[str, NormStats]:
    def stats(dim: int, half_range: float) -> NormStats:
        return NormStats(
            mean=np.zeros(dim),
            std=np.full(dim, half_range),
            q01=np.full(dim, -half_range),
            q99=np.full(dim, half_range),
        )

    return {"state": stats(16, state_half_range), "actions": stats(20, 1.0), "next_actions": stats(20, 1.0)}


def test_served_umi_state_history_is_mapped_normalized_and_clipped_like_the_state(tmp_path):
    config = _umi_serve_config()
    data = config.data.create(tmp_path, config.model, load_norm_stats=False)
    inputs = _yam_mot_inputs(data)
    num_lags = len(inputs.state_history_lag_seconds)
    joints = INTERIOR_JOINTS
    history = poses_of(np.stack([joints + 0.01 * (row + 1) for row in range(num_lags)]))
    poses = poses_of(joints)

    # Every state dim is skipped, so serving's normalization of the state and its history is the identity.
    identity_chain = _state_history_serving_chain(data, _checkpoint_schema_stats(state_half_range=1e-3))
    outputs = _run_chain(identity_chain, _umi_request(inputs, poses, history))
    assert outputs["state_history"].shape == (num_lags, 16)
    for row in range(num_lags):
        as_current = _run_chain(identity_chain, _umi_request(inputs, history[row], history))
        np.testing.assert_allclose(outputs["state_history"][row], as_current["state"], atol=1e-6)
        np.testing.assert_allclose(
            outputs["state_history"][row], inputs(_umi_request(inputs, history[row], history))["state"], atol=1e-5
        )

    # A z-scored twin may scale the state: narrow statistics push the history far past the clip bounds, which hold it.
    unskipped = dataclasses.replace(
        data,
        skip_norm_mask={"actions": data.skip_norm_mask["actions"]},
        clip_normalized_bounds={**data.clip_normalized_bounds, "state": (-5.0, 5.0)},
        use_quantile_norm=False,
        quantile_scale_floor=None,
    )
    narrow = _checkpoint_schema_stats(state_half_range=1e-3)
    clipped_chain = _state_history_serving_chain(unskipped, narrow)
    unclipped_chain = [t for t in clipped_chain if not isinstance(t, _transforms.Clip)]
    assert len(unclipped_chain) == len(clipped_chain) - 1
    unclipped = _run_chain(unclipped_chain, _umi_request(inputs, poses, history))["state_history"]
    clipped = _run_chain(clipped_chain, _umi_request(inputs, poses, history))["state_history"]
    assert np.abs(unclipped).max() > 5.0
    np.testing.assert_array_equal(clipped, np.clip(unclipped, -5.0, 5.0))
    assert np.isin(5.0, np.abs(clipped))


def test_yam_serving_builds_the_action_history_like_the_training_chunks(tmp_path):
    from optimist.policies import yam_policy as _yam_policy
    from optimist_core import unified_state_action_spaces as _spaces

    model_config = _joint_model_config(predict_actions=True)
    grippers = ("left_gripper", "right_gripper")
    factory = YamMotInferenceDataConfig(
        text_embeddings_dir=str(tmp_path), action_history_steps=3, commanded_action_groups=grippers
    )
    data = factory.create(tmp_path, model_config, load_norm_stats=False)
    assert data.action_history_steps == 3
    validate_history, yam_inputs, history_inputs, chunk_delta = data.data_transforms.inputs[:4]
    assert isinstance(validate_history, _yam_inputs.ValidateHistoryRequest)
    assert isinstance(yam_inputs, _yam_inputs.YamMotInputs)
    assert isinstance(history_inputs, _yam_inputs.YamActionHistoryInputs)
    assert isinstance(chunk_delta, _transforms.ChunkWiseDeltaActions)

    joints = INTERIOR_JOINTS
    commanded = joints.copy()
    commanded[list(_yam_policy.GRIPPER_INDICES)] = (0.9, 0.1)

    # The arm holds its pose while the commanded grippers differ from the measured ones.
    request = {
        "observation/state": poses_of(joints),
        _yam_policy.COMPOSITE_KEY: np.zeros((model_config.pixel_height, model_config.pixel_width, 3), np.uint8),
        _yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY: np.repeat(poses_of(joints)[None], 3, axis=0),
        _yam_inputs.ACTION_HISTORY_COMMANDED_POSES_KEY: np.repeat(poses_of(commanded)[None], 3, axis=0),
        _yam_inputs.ACTION_HISTORY_IS_PAD_KEY: np.array([True, False, False]),
        "prompt": "x",
    }
    lifted = history_inputs(yam_inputs(dict(request)))
    out = chunk_delta(lifted)

    chunk_mapping = _spaces.achieved_action_mapping(
        factory.unified_state_mapping, factory.unified_action_space_mapping, commanded_action_groups=grippers
    )
    # The loader's chunk row: the reached pose from the measured joints, the grippers from the commanded ones.
    absolute_row = chunk_mapping.apply_mapping_np(np.concatenate([poses_of(joints), poses_of(commanded)])[None])[0]
    measured_gripper_row = chunk_mapping.apply_mapping_np(np.concatenate([poses_of(joints), poses_of(joints)])[None])[0]
    expected = _transforms.chunk_wise_delta_actions(
        np.repeat(absolute_row[None], 3, axis=0), lifted["state"], factory.action_space_spec, factory.state_space_spec
    )
    np.testing.assert_allclose(out["action_history"], expected, atol=1e-5)
    np.testing.assert_array_equal(out["action_history_is_pad"], [True, False, False])
    for group in factory.action_space_spec.dimensions:
        span = slice(group.start_idx, group.end_idx)
        if group.name.endswith("_position"):
            # A held pose is no motion relative to the state.
            np.testing.assert_allclose(out["action_history"][:, span], 0.0, atol=1e-5)
        if group.name in grippers:
            assert not np.allclose(absolute_row[span], measured_gripper_row[span])
    for key in (_yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY, _yam_inputs.ACTION_HISTORY_IS_PAD_KEY):
        assert key not in out
    with pytest.raises(ValueError, match="history steps"):
        history_inputs({**request, _yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY: np.zeros((2, 16), np.float32)})
    with pytest.raises(ValueError, match="gripper poses"):
        history_inputs({**request, _yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY: np.repeat(joints[None], 3, axis=0)})


def test_yam_serving_normalizes_and_clips_inputs_as_its_training_config_does(tmp_path):
    from optimist.training import config as _config

    serve_configs = [
        config for config in _config._CONFIGS_DICT.values() if isinstance(config.data, YamMotInferenceDataConfig)
    ]
    if not serve_configs:
        if maxdiffusion_mot_config_available():
            pytest.fail("no YAM serve configs are registered")
        pytest.skip("maxdiffusion extra not installed; MoT configs unregistered")
    for serve in serve_configs:
        trainers = [
            config
            for config in _config._CONFIGS_DICT.values()
            if serve.name.startswith(f"{config.name}_") and isinstance(config.data, JointLeRobotDataConfig)
        ]
        assert trainers, serve.name
        trained = max(trainers, key=lambda config: len(config.name))
        served = serve.data.create(tmp_path, serve.model, load_norm_stats=False)
        assert served.clip_normalized_bounds == trained.data.clip_normalized_bounds, serve.name
        assert served.skip_norm_mask == trained.data.skip_norm_mask, serve.name
        assert served.action_history_steps == trained.data.action_history_steps, serve.name


# =============================================================================
# Serving requests whose prompts the server builds, packs and (in `MotPolicy`) encodes
# =============================================================================


def _prompt_serving_model(**overrides) -> _joint_config.JointVideoModelConfig:
    """Five-slot layout: three history latents and four prediction latents, five slots, the tiny encoder's 8 tokens."""
    return _ltx_testing.joint_model_config(
        "unused.json",
        **{"num_latent_text_slots": 5, "latent_text_history_prompts": False, **overrides},
    )


def _prompt_serving_factory(encoder, **overrides) -> YamMotInferenceDataConfig:
    fields = {
        "online_text_encoder": encoder,
        "latent_prompt_fps": 30.0,
        "skip_latent_prompts": ("End",),
        "history_reads_current_step_slot": True,
        **overrides,
    }
    return YamMotInferenceDataConfig(**fields)


def _prompt_request(inputs: _yam_inputs.YamMotInputs, **fields) -> dict:
    return {
        yam_policy.COMPOSITE_KEY: np.zeros((inputs.composite_height, inputs.composite_width, 3), dtype=np.uint8),
        "observation/state": _PLACEHOLDER_POSE.copy(),
        "prompt": "w1 w2",
        **fields,
    }


def _prompt_chain(data_config) -> list[_transforms.DataTransformFn]:
    """The serving chain as far as the model batch: inputs, the server's prompt steps, Normalize and Clip."""
    input_chain, _ = build_serving_transforms(data_config, _checkpoint_schema_stats(state_half_range=1.0))
    return input_chain


def test_a_server_that_builds_the_prompts_chains_the_schedule_the_packing_the_check_and_the_echo(tmp_path):
    model = _prompt_serving_model()

    data = _prompt_serving_factory(_text_encoder_testing.write_encoder(tmp_path)).create(
        tmp_path, model, load_norm_stats=False
    )

    chain = data.data_transforms.inputs
    assert [type(transform) for transform in chain] == [
        _yam_inputs.ValidateHistoryRequest,
        _yam_inputs.YamMotInputs,
        _text_embedding_lookup.ScheduledLatentPrompts,
        _ltx_prompt_tokens.TokenizeLatentPrompts,
        _transforms.ValidateLatentTextInputs,
        _ltx_prompt_tokens.EchoLatentPromptSlots,
    ]
    _, _, scheduled, tokenized, validator, _ = chain
    assert scheduled.latent_prompt_frame_offsets == model.latent_prompt_frame_offsets
    assert scheduled.fps == 30.0
    assert scheduled.skip_prompts == ("End",)
    assert tokenized.num_slots == model.num_latent_text_slots
    assert validator.text_key == "text_token_ids"
    assert validator.history_reads_one_slot
    assert not validator.history_prompts


def test_a_schedule_changes_the_slots_the_latents_read_and_reaches_the_echo_through_the_whole_serving_chain(tmp_path):
    encoder = _text_encoder_testing.write_encoder(tmp_path)
    data = _prompt_serving_factory(encoder).create(tmp_path, _prompt_serving_model(), load_norm_stats=False)
    chain = _prompt_chain(data)
    inputs = _yam_mot_inputs(data)
    schedule = [
        {"start_s": -1.0, "end_s": 1.0, "prompt": "w3"},
        {"start_s": 1.0, "end_s": 9.0, "prompt": "w4"},
    ]

    scheduled = _run_chain(chain, _prompt_request(inputs, prompt_schedule=schedule))
    unscheduled = _run_chain(chain, _prompt_request(inputs))

    # The history latents read the step at frame 0 ("w3"), which holds slot 1 because slot 0 is the episode prompt.
    np.testing.assert_array_equal(scheduled["latent_text_slots"], [1, 1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(unscheduled["latent_text_slots"], [0] * 7)
    assert "prompt_schedule" not in scheduled
    assert scheduled["prompt"] == "w1 w2"
    assert "text_embeddings" not in scheduled
    assert scheduled["text_token_ids"].shape == (8,)
    echo = json.loads(scheduled["latent_prompt_echo"])
    assert echo["latent_prompts_read"] == ["w3", "w3", "w3", "w3", "w4", "w4", "w4"]
    assert echo["experts_prompt"] == "w1 w2"
    assert echo["slot_prompts"][:3] == ["w1 w2", "w3", "w4"]
    assert echo["overflow_latents"] == []
    assert json.loads(unscheduled["latent_prompt_echo"])["schedule_windows"] is None


def test_the_one_slot_history_check_is_what_lets_a_current_step_through(tmp_path):
    model = _prompt_serving_model()
    encoder = _text_encoder_testing.write_encoder(tmp_path)
    schedule = [{"start_s": -1.0, "end_s": 9.0, "prompt": "w3"}]
    strict = _prompt_serving_factory(encoder, history_reads_current_step_slot=False).create(
        tmp_path, model, load_norm_stats=False
    )
    relaxed = _prompt_serving_factory(encoder, history_reads_current_step_slot=True).create(
        tmp_path, model, load_norm_stats=False
    )

    with pytest.raises(ValueError, match="history latents must read slot 0"):
        _run_chain(_prompt_chain(strict), _prompt_request(_yam_mot_inputs(strict), prompt_schedule=schedule))
    _run_chain(_prompt_chain(relaxed), _prompt_request(_yam_mot_inputs(relaxed), prompt_schedule=schedule))


def test_the_clients_own_packing_keeps_the_default_slot_zero_history_check_unless_the_twin_relaxes_it(tmp_path):
    model = _prompt_serving_model()

    def validator_of(factory):
        data = factory.create(tmp_path, model, load_norm_stats=False)
        (check,) = [t for t in data.data_transforms.inputs if isinstance(t, _transforms.ValidateLatentTextInputs)]
        assert not any(
            isinstance(t, (_text_embedding_lookup.ScheduledLatentPrompts, _ltx_prompt_tokens.TokenizeLatentPrompts))
            for t in data.data_transforms.inputs
        )
        return check

    default = validator_of(YamMotInferenceDataConfig())
    relaxed = validator_of(YamMotInferenceDataConfig(history_reads_current_step_slot=True))

    assert default.text_key == "text_embeddings"
    assert not default.history_reads_one_slot
    assert relaxed.history_reads_one_slot


def test_the_prompt_settings_of_a_server_that_builds_the_prompts_are_checked(tmp_path):
    model = _prompt_serving_model()
    encoder = _text_encoder_testing.write_encoder(tmp_path)

    def create(factory, model_config=model):
        return factory.create(tmp_path, model_config, load_norm_stats=False)

    with pytest.raises(ValueError, match="two sources of prompt features"):
        create(_prompt_serving_factory(encoder, text_embeddings_dir=str(tmp_path)))
    with pytest.raises(ValueError, match="positive latent_prompt_fps"):
        create(_prompt_serving_factory(encoder, latent_prompt_fps=None))
    with pytest.raises(ValueError, match="positive latent_prompt_fps"):
        create(_prompt_serving_factory(encoder, latent_prompt_fps=0.0))
    longer_context = _prompt_serving_model(backbone=dataclasses.replace(model.backbone, text_seq_len=16))
    with pytest.raises(ValueError, match="packs 8 tokens, but the model reads 16"):
        create(_prompt_serving_factory(encoder), longer_context)
    with pytest.raises(ValueError, match="needs a model that reads per-latent prompts"):
        create(_prompt_serving_factory(encoder), _ltx_testing.joint_model_config("unused.json"))
    with pytest.raises(ValueError, match="apply only with an online_text_encoder"):
        create(YamMotInferenceDataConfig(latent_prompt_fps=30.0))
    with pytest.raises(ValueError, match="apply only with an online_text_encoder"):
        create(YamMotInferenceDataConfig(skip_latent_prompts=("End",)))


def _start_frame_step_factory(encoder, **overrides) -> YamMotInferenceDataConfig:
    return _prompt_serving_factory(
        encoder,
        video_leading_prompt="start_frame_step",
        forbid_slot_zero_latents=True,
        forbid_prompt_overflow=True,
        expert_prompt_skip=("mistake", "adjust"),
        **overrides,
    )


def test_the_guards_of_a_video_that_must_not_read_the_experts_prompt_reach_the_serving_chain(tmp_path):
    model = _prompt_serving_model()
    encoder = _text_encoder_testing.write_encoder(tmp_path)

    data = _start_frame_step_factory(encoder).create(tmp_path, model, load_norm_stats=False)

    _, _, scheduled, tokenized, validator, _ = data.data_transforms.inputs
    assert scheduled.leading == "start_frame_step"
    assert scheduled.refused_expert_prompts == ("mistake", "adjust")
    assert tokenized.forbid_overflow
    assert validator.forbid_slot_zero_latents
    assert validator.plan_key == _text_embedding_lookup.LATENT_PROMPT_PLAN_KEY


def test_a_server_that_does_not_ask_for_the_guards_builds_the_chain_it_did_before(tmp_path):
    data = _prompt_serving_factory(_text_encoder_testing.write_encoder(tmp_path)).create(
        tmp_path, _prompt_serving_model(), load_norm_stats=False
    )

    _, _, scheduled, tokenized, validator, _ = data.data_transforms.inputs
    assert scheduled.leading == "episode_prompt"
    assert scheduled.refused_expert_prompts == ()
    assert not tokenized.forbid_overflow
    assert not validator.forbid_slot_zero_latents
    assert validator.plan_key is None


def test_the_guard_settings_are_checked(tmp_path):
    model = _prompt_serving_model()
    encoder = _text_encoder_testing.write_encoder(tmp_path)

    def create(factory):
        return factory.create(tmp_path, model, load_norm_stats=False)

    for overrides in (
        {"video_leading_prompt": "start_frame_step"},
        {"forbid_slot_zero_latents": True},
        {"forbid_prompt_overflow": True},
        {"expert_prompt_skip": ("mistake",)},
        {"one_prompt_for_every_latent": True},
    ):
        with pytest.raises(ValueError, match="apply only with an online_text_encoder"):
            create(YamMotInferenceDataConfig(**overrides))
    with pytest.raises(ValueError, match="needs video_leading_prompt='start_frame_step'"):
        create(_prompt_serving_factory(encoder, forbid_slot_zero_latents=True))
    with pytest.raises(ValueError, match="cannot read the step at the current frame"):
        create(
            _prompt_serving_factory(encoder, one_prompt_for_every_latent=True, video_leading_prompt="start_frame_step")
        )


def test_a_server_of_a_model_trained_on_one_prompt_builds_the_chain_that_repeats_the_request_prompt(tmp_path):
    data = _prompt_serving_factory(
        _text_encoder_testing.write_encoder(tmp_path), one_prompt_for_every_latent=True
    ).create(tmp_path, _prompt_serving_model(), load_norm_stats=False)

    _, _, scheduled, *_ = data.data_transforms.inputs
    assert scheduled.one_prompt_for_every_latent
    with pytest.raises(ValueError, match="only repeat the request's prompt"):
        scheduled({"prompt": "Now: a. Next: b.", "prompt_schedule": [{"start_s": 0.0, "end_s": 1.0, "prompt": "c"}]})


def _guarded_serving(tmp_path, **fields):
    data = _start_frame_step_factory(_text_encoder_testing.write_encoder(tmp_path)).create(
        tmp_path, _prompt_serving_model(), load_norm_stats=False
    )
    chain = _prompt_chain(data)
    return chain, _prompt_request(_yam_mot_inputs(data), **fields)


def test_a_schedule_reaches_the_video_through_slots_other_than_the_experts_prompts(tmp_path):
    chain, request = _guarded_serving(
        tmp_path,
        prompt_schedule=[
            {"start_s": -1.0, "end_s": 1.0, "prompt": "w3"},
            {"start_s": 1.0, "end_s": 9.0, "prompt": "w4"},
        ],
    )

    served = _run_chain(chain, request)

    np.testing.assert_array_equal(served["latent_text_slots"], [1, 1, 1, 1, 2, 2, 2])
    echo = json.loads(served["latent_prompt_echo"])
    assert echo["experts_prompt"] == echo["episode_prompt"] == "w1 w2"
    assert echo["latent_prompts_read"] == ["w3", "w3", "w3", "w3", "w4", "w4", "w4"]
    assert echo["video_leading_prompt"] == "w3"
    assert echo["overflow_latents"] == []


def test_without_a_schedule_the_chain_gives_every_latent_the_experts_prompt(tmp_path):
    chain, request = _guarded_serving(tmp_path)

    served = _run_chain(chain, request)

    np.testing.assert_array_equal(served["latent_text_slots"], [0] * 7)
    echo = json.loads(served["latent_prompt_echo"])
    assert echo["latent_prompts_read"] == ["w1 w2"] * 7
    assert echo["video_leading_prompt"] == "w1 w2"
    assert echo["schedule_windows"] is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"prompt_schedule": [{"start_s": -1.0, "end_s": 9.0, "prompt": "w1  w2"}]},
            "once case and punctuation are folded",
        ),
        ({"prompt_schedule": [{"start_s": 0.01, "end_s": 9.0, "prompt": "w3"}]}, "covers frame 0"),
        ({"prompt_schedule": [{"start_s": -1.0, "end_s": 9.0, "prompt": "End"}]}, "texts training skips"),
        (
            {
                "prompt_schedule": [
                    {"start_s": -1.0, "end_s": 1.0, "prompt": "w3 w4"},
                    {"start_s": 1.0, "end_s": 9.0, "prompt": "w5 w6"},
                ]
            },
            "finds no free slot or text rows",
        ),
        ({"prompt": "mistake"}, "never trained on"),
        (
            {"prompt": "Adjust", "prompt_schedule": [{"start_s": -1.0, "end_s": 9.0, "prompt": "w3"}]},
            "never trained on",
        ),
    ],
    ids=["collision", "gap-at-frame-0", "skipped-frame-0", "no-rows-left", "meta-label", "meta-label-with-schedule"],
)
def test_a_request_that_would_give_the_video_a_prompt_training_never_gave_it_is_refused_by_the_chain(
    tmp_path, fields, message
):
    chain, request = _guarded_serving(tmp_path, **fields)

    with pytest.raises(ValueError, match=message):
        _run_chain(chain, request)
