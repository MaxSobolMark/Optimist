"""Tests for the joint video+action (MoT) serving policy."""

import dataclasses

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optimist.models import model as _model
from optimist.policies import mot_policy as _mot_policy
from optimist.policies.mot_policy_testing import ACTION_DIM
from optimist.policies.mot_policy_testing import ACTION_HORIZON
from optimist.policies.mot_policy_testing import NUM_LATENT_TEXT_SLOTS
from optimist.policies.mot_policy_testing import NUM_LATENTS
from optimist.policies.mot_policy_testing import PROMPT_SCHEDULE
from optimist.policies.mot_policy_testing import SCHEDULE_PROTOCOL_METADATA
from optimist.policies.mot_policy_testing import STATE_DIM
from optimist.policies.mot_policy_testing import WIRE_ACTION_ORDER
from optimist.policies.mot_policy_testing import DummyBatchedCachedFlowModel
from optimist.policies.mot_policy_testing import DummyBatchedCachedJointModel
from optimist.policies.mot_policy_testing import DummyCachedJointModel
from optimist.policies.mot_policy_testing import DummyJointModel
from optimist.policies.mot_policy_testing import DummyValueJointModel
from optimist.policies.mot_policy_testing import FakeHistoryInputs
from optimist.policies.mot_policy_testing import FakeLatentTextLookup
from optimist.policies.mot_policy_testing import FakeMotInputs
from optimist.policies.mot_policy_testing import FakeMotOutputs
from optimist.policies.mot_policy_testing import FakeTextEmbeddingLookup
from optimist.policies.mot_policy_testing import KeepRequestKeys
from optimist.policies.mot_policy_testing import make_echoing_policy
from optimist.policies.mot_policy_testing import make_history_policy
from optimist.policies.mot_policy_testing import make_norm_stats
from optimist.policies.mot_policy_testing import make_obs
from optimist.policies.mot_policy_testing import make_policy
from optimist.policies.mot_policy_testing import make_prompt_policy
from optimist.policies.mot_policy_testing import make_schedule_policy
from optimist.policies.mot_policy_testing import scheduled_latent_prompts
from optimist.training import sharding as _sharding
from optimist.value_functions import base_value_functions as _base_vf
from optimist.video_prediction.joint import config as _joint_config
from optimist.video_prediction.joint import model_testing as _model_testing
from optimist_core import array_typing as at
from optimist_core import text_embedding_lookup as _text_embedding_lookup
from optimist_core import transforms as _transforms
from optimist_core import unified_state_action_spaces as _spaces
from optimist_core import yam_inputs as _yam_inputs


def test_infer_end_to_end():
    norm_stats = make_norm_stats()
    policy = make_policy(norm_stats)
    obs = make_obs()

    outputs = policy.infer(obs)

    assert outputs["actions"].shape == (ACTION_HORIZON, ACTION_DIM)
    assert "infer_ms" in outputs["policy_timing"]

    # The dummy model echoes the normalized state into the (normalized) actions; reproduce the
    # expected wire-format actions by hand.
    state_stats, action_stats = norm_stats["state"], norm_stats["actions"]
    normalized_state = (obs["observation/state"] - state_stats.mean) / (state_stats.std + 1e-6)
    unnormalized_actions = normalized_state[:ACTION_DIM] * (action_stats.std + 1e-6) + action_stats.mean
    expected = np.tile(unnormalized_actions[None], (ACTION_HORIZON, 1))
    expected = expected[..., WIRE_ACTION_ORDER]

    np.testing.assert_allclose(outputs["actions"], expected, rtol=1e-4, atol=1e-5)


def test_batched_yam_joint_deltas_use_each_requests_measured_joints():
    class JointDeltaModel(DummyJointModel):
        def sample_actions(self, rng, transition, **kwargs):
            rows = transition.observation.state.shape[0]
            return _model.Actions(actions=jnp.full((rows, ACTION_HORIZON, _yam_inputs.YAM_JOINT_DIM), 0.25))

    policy = _mot_policy.MotPolicy(
        JointDeltaModel(),
        transforms=[
            KeepRequestKeys(FakeMotInputs(), (_yam_inputs.REQUEST_JOINTS_KEY,)),
            _yam_inputs.YamJointChunkReference(),
            FakeTextEmbeddingLookup(),
        ],
        action_transforms=[
            _transforms.InverseChunkWiseDeltaActions(
                action_space=_spaces.YAM_JOINT_ACTION_SPEC,
                state_space=_spaces.YAM_JOINT_STATE_SPEC,
                reference_key=_yam_inputs.CHUNK_DELTA_REFERENCE_KEY,
            )
        ],
        batch_size=4,
    )
    # The gripper pose is identical across requests. Only the measured joint vectors differ.
    observation = make_obs()
    joints = np.arange(28, dtype=np.float32).reshape(2, 14) / 32
    requests = [{**observation, _yam_inputs.REQUEST_JOINTS_KEY: row} for row in joints]
    expected = np.repeat(joints[:, None, :], ACTION_HORIZON, axis=1) + 0.25
    expected[..., [6, 13]] = 0.25  # Gripper outputs are absolute.
    individual = np.stack([policy.infer(request)["actions"] for request in requests])
    np.testing.assert_array_equal(individual, expected)
    np.testing.assert_array_equal(policy.sample_actions(requests).actions, expected)


def test_infer_missing_state_raises():
    @dataclasses.dataclass(frozen=True)
    class _DropState(_transforms.DataTransformFn):
        def __call__(self, data: dict) -> dict:
            return {key: value for key, value in data.items() if key != "state"}

    policy = _mot_policy.MotPolicy(
        DummyJointModel(),
        transforms=[
            FakeMotInputs(),
            FakeTextEmbeddingLookup(),
            _DropState(),
        ],
    )
    with pytest.raises(ValueError, match="state"):
        policy.infer(make_obs())


def test_infer_missing_text_embeddings_raises():
    policy = _mot_policy.MotPolicy(
        DummyJointModel(),
        transforms=[
            FakeMotInputs(),
        ],
    )
    with pytest.raises(ValueError, match="text_embeddings"):
        policy.infer(make_obs())


def test_infer_none_mode_matches_direct_sample_actions_call():
    """`expert_video_conditioning="none"` must still consume exactly the one rng split `infer()`
    always made before `future_video_latents` existed, and the resulting actions must match
    calling the baked `sample_actions` closure directly with `future_video_latents=None` — the
    value `infer()` passes explicitly in this mode.
    """
    norm_stats = make_norm_stats()
    policy = make_policy(norm_stats)
    seed = jax.random.key(123)
    policy._rng = seed
    obs = make_obs()

    outputs = policy.infer(obs)

    assert set(outputs["policy_timing"]) == {"infer_ms"}
    expected_carry_rng, expected_sample_rng = jax.random.split(seed)
    assert bool(jnp.all(jax.random.key_data(policy._rng) == jax.random.key_data(expected_carry_rng)))

    inputs = policy._input_transform(jax.tree.map(lambda x: x, obs))
    batched = {
        key: jnp.asarray(inputs[key])[jnp.newaxis, ...] for key in _mot_policy._OBSERVATION_BATCH_KEYS if key in inputs
    }
    observation = _model.Observation.from_dict(batched)
    transition = _base_vf.Transition(observation=observation)
    direct_actions = policy._sample_actions(expected_sample_rng, transition, None)
    expected_outputs = policy._action_transform(
        {
            "actions": np.asarray(direct_actions.actions[0, ...], dtype=np.float32),
            "state": np.asarray(inputs["state"], dtype=np.float32),
        }
    )

    np.testing.assert_array_equal(outputs["actions"], expected_outputs["actions"])


def test_infer_noise_tmax_runs_no_video_stage():
    """`noise_tmax` needs no futures closure: the model samples its own conditioning noise inside
    `sample_actions` from the rng `infer()` already threads through, so `infer()` should consume
    exactly one rng split (like `none`) and report no video-stage timing."""
    norm_stats = make_norm_stats()
    model = DummyJointModel(expert_video_conditioning="noise_tmax")
    policy = make_policy(norm_stats, model=model)
    assert policy._generate_future_latents is None
    seed = jax.random.key(7)
    policy._rng = seed

    outputs = policy.infer(make_obs())

    assert set(outputs["policy_timing"]) == {"infer_ms"}
    expected_carry_rng, _ = jax.random.split(seed)
    assert bool(jnp.all(jax.random.key_data(policy._rng) == jax.random.key_data(expected_carry_rng)))


def test_infer_dataset_t0_chains_generated_futures_into_actions():
    """`dataset_t0` must run a video-generation stage before `sample_actions`, feed its output
    in as `future_video_latents`, and report the two stages' timings separately."""
    norm_stats = make_norm_stats()
    model = DummyJointModel(expert_video_conditioning="dataset_t0")
    policy = make_policy(norm_stats, model=model)
    assert policy._generate_future_latents is not None
    obs = make_obs()

    outputs_1 = policy.infer(obs)
    outputs_2 = policy.infer(obs)

    for outputs in (outputs_1, outputs_2):
        assert outputs["actions"].shape == (ACTION_HORIZON, ACTION_DIM)
        timing = outputs["policy_timing"]
        assert set(timing) == {"infer_ms", "video_generation_ms", "action_generation_ms"}
        # Sub-stage timings are non-overlapping intervals inside the total, plus whatever host
        # overhead (rng splits, dict assembly) falls between/around them.
        assert timing["infer_ms"] >= timing["video_generation_ms"] + timing["action_generation_ms"] - 1e-6

    # `generate_future_latents` draws fresh i.i.d. noise each call (rng advances between the two
    # `infer()` calls), so if the futures actually reached `sample_actions` the two calls' action
    # values must differ even though the observation is identical.
    assert not np.allclose(outputs_1["actions"], outputs_2["actions"])


# Two observations of three candidates are six rows: a batch of 6 holds them exactly, a batch of 8 pads.
@pytest.mark.parametrize("batch_size", [6, 8])
def test_paired_output_preserves_actions_and_future_alignment(batch_size):
    policy = make_policy(
        make_norm_stats(),
        model=DummyJointModel(expert_video_conditioning="dataset_t0"),
        batch_size=batch_size,
    )
    observations = [observation for observation in (make_obs(), make_obs()) for _ in range(3)]
    rng = jax.random.key(17)
    paired = policy.sample_actions(observations, rng=rng)
    assert paired.actions.shape == (6, ACTION_HORIZON, ACTION_DIM)
    assert paired.future_video_latents is not None
    assert paired.future_video_latents.shape == (6, 3, 4, 4)
    assert np.unique(paired.future_video_latents[:, 0, 0, 0]).size == 6
    # One independent future per row gives every (observation, candidate) its own chunk.
    assert np.unique(paired.actions[:, 0, 0]).size == 6
    # Dummy actions of one observation differ only by the sum of their conditioning latents.
    latent_sum = paired.future_video_latents.sum(axis=(1, 2, 3)).reshape(2, 3)
    first_actions = paired.actions[:, 0, 0].reshape(2, 3)
    action_delta = first_actions - first_actions[:, :1]
    latent_delta = latent_sum - latent_sum[:, :1]
    # The output transform applies the action standard deviation after model sampling.
    scale = make_norm_stats()["actions"].std[WIRE_ACTION_ORDER[0]]
    np.testing.assert_allclose(action_delta, latent_delta * scale, rtol=1e-5, atol=1e-5)


def test_conditioning_sharing_rejects_a_group_spanning_different_observations():
    policy = make_policy(
        make_norm_stats(),
        model=DummyJointModel(expert_video_conditioning="dataset_t0"),
        batch_size=2,
        identical_observation_group_size=2,
    )
    with pytest.raises(ValueError, match="different observations"):
        policy.sample_actions([make_obs(), make_obs()], rng=jax.random.key(7))


def test_dataset_t0_can_use_an_external_full_depth_future_generator():
    class PartialDepthDummy(DummyJointModel):
        def generate_future_latents(self, *args, **kwargs):
            del args, kwargs
            raise AssertionError("The partial-depth model's video generator must not run.")

    generated_batch_sizes = []

    def generate_future_latents(rng, observation):
        del rng
        batch_size = observation.observation_video.shape[0]
        generated_batch_sizes.append(batch_size)
        return jnp.ones((batch_size, 3, 4, 4), dtype=jnp.float32)

    policy = make_policy(
        make_norm_stats(),
        model=PartialDepthDummy(expert_video_conditioning="dataset_t0"),
        generate_future_latents=generate_future_latents,
        batch_size=2,
    )

    actions = policy.sample_actions([make_obs()] * 2, rng=jax.random.key(5)).actions

    assert actions.shape == (2, ACTION_HORIZON, ACTION_DIM)
    assert generated_batch_sizes == [2]


def test_diagnostic_futures_for_flow_bc_never_condition_actions_and_leave_them_bit_identical():
    """Flow-BC path (`expert_video_conditioning="none"`) with diagnostic future generation on:
    futures come from the video backbone purely as diagnostics — `sample_actions` asserts it
    never receives them — and the diagnostic video stage draws from its own RNG stream, so the
    rng-dependent sampled actions are bit-identical to a policy without the flag."""

    class _RngEchoModel(DummyJointModel):
        """Actions are a pure function of `rng`, so equality across policies pins the RNG stream."""

        def sample_actions(self, rng, transition, *, future_video_latents=None, **kwargs):
            del kwargs
            assert future_video_latents is None, "flow-BC diagnostics must not condition actions on futures"
            batch_size = transition.observation.observation_video.shape[0]
            return _model.Actions(actions=jax.random.normal(rng, (batch_size, ACTION_HORIZON, ACTION_DIM)))

    norm_stats = make_norm_stats()
    diagnostic_policy = make_policy(
        norm_stats,
        model=_RngEchoModel(expert_video_conditioning="none"),
        enable_diagnostic_future_generation=True,
    )
    control_policy = make_policy(norm_stats, model=_RngEchoModel(expert_video_conditioning="none"))
    obs = make_obs()

    diagnostics = diagnostic_policy.infer_with_diagnostics(obs, decode_future=True)
    assert diagnostics.future_video_latents is not None
    assert diagnostics.future_video is not None
    assert diagnostics.future_video.shape == (2, 4, 4, 3)
    assert "video_generation_ms" in dict(diagnostics.policy_timing)

    control_output = control_policy.infer(obs)
    np.testing.assert_array_equal(np.asarray(diagnostics.selected_actions), control_output["actions"])

    # Plain `infer()` (decode_future=False) never runs the video stage on a flow-BC policy, and the
    # earlier diagnostic call must not have advanced the action RNG stream.
    plain_output = diagnostic_policy.infer(obs)
    assert "video_generation_ms" not in plain_output["policy_timing"]
    diagnostic_policy.reset()
    control_policy.reset()
    np.testing.assert_array_equal(diagnostic_policy.infer(obs)["actions"], control_policy.infer(obs)["actions"])


def test_video_sample_kwargs_rejected_outside_dataset_t0():
    model = DummyJointModel(expert_video_conditioning="none")
    with pytest.raises(ValueError, match="video_sample_kwargs"):
        _mot_policy.MotPolicy(model, video_sample_kwargs={"num_inference_steps_override": 5})


def test_video_sample_kwargs_empty_dict_is_noop_outside_dataset_t0():
    """An empty dict (what a caller's null-defaulted config knobs collapse to when unset) must not
    raise — only an actual override would be silently ignored outside `dataset_t0`."""
    model = DummyJointModel(expert_video_conditioning="none")
    _mot_policy.MotPolicy(model, video_sample_kwargs={})


def test_history_frames_reach_the_video_stages():
    norm_stats = make_norm_stats()
    model = DummyJointModel(expert_video_conditioning="dataset_t0")
    mot_inputs = FakeMotInputs()
    policy = _mot_policy.MotPolicy(
        model,
        transforms=[
            mot_inputs,
            FakeHistoryInputs(num_history_frames=2),
            FakeTextEmbeddingLookup(),
            _transforms.Normalize(norm_stats),
        ],
        action_transforms=[_transforms.Unnormalize(norm_stats), FakeMotOutputs()],
    )

    prepared = policy.prepare_observation(make_obs())

    assert prepared.observation_history_video is not None
    assert prepared.observation_history_video.shape == (3, 2, 32, 32)
    assert prepared.observation.observation_video.shape == (1, 3, 1, 32, 32)
    generation = prepared.generation_observation
    assert generation.observation_video.shape == (1, 3, 3, 32, 32)
    np.testing.assert_array_equal(
        np.asarray(generation.observation_video[0, :, :2]), prepared.observation_history_video
    )
    np.testing.assert_array_equal(np.asarray(generation.observation_video[0, :, 2:]), prepared.observation_video)
    np.testing.assert_array_equal(np.asarray(generation.state), np.asarray(prepared.observation.state))

    latents = policy.generate_future(prepared)
    assert latents.shape == (1, 3, 6, 4), "the video stage must condition on history + current frame"
    assert policy.decode_future(prepared, latents).shape == (4, 4, 4, 3), "the decode must see the same frames"
    outputs, model_chunk = policy.sample_actions_from_future(prepared, latents)
    assert model_chunk.shape == (1, ACTION_HORIZON, ACTION_DIM)
    assert outputs["actions"].shape[0] == ACTION_HORIZON


_ACTION_HISTORY_STEPS = 3


class _DummyActionHistoryModel(DummyJointModel):
    """Adds each row's action history (sum over steps and dims, padded steps left out) to its chunk, and requires
    the history on every row."""

    def sample_actions(self, rng, transition, **kwargs):
        sampled = super().sample_actions(rng, transition, **kwargs)
        num_rows = transition.observation.observation_video.shape[0]
        assert transition.action_history.shape == (num_rows, _ACTION_HISTORY_STEPS, ACTION_DIM)
        assert transition.action_history_is_pad.shape == (num_rows, _ACTION_HISTORY_STEPS)
        unpadded = jnp.where(transition.action_history_is_pad[..., None], 0.0, transition.action_history)
        return _model.Actions(actions=sampled.actions + jnp.sum(unpadded, axis=(1, 2))[:, None, None])


# The first history step of a request, by its prompt (the request field the input transforms carry through).
_HISTORY_FIRST_STEP_BY_PROMPT = {"first history": 1.0, "second history": 2.0}


class _FakeActionHistoryInputs(_transforms.DataTransformFn):
    """Adds an action history whose first step depends on the request's prompt, standing in for
    `yam_policy.YamActionHistoryInputs`."""

    def __call__(self, data: dict) -> dict:
        history = np.zeros((_ACTION_HISTORY_STEPS, ACTION_DIM), np.float32)
        history[0] = _HISTORY_FIRST_STEP_BY_PROMPT[data["prompt"]]
        history[1] = 0.5
        is_pad = np.array([False, False, True])
        return {**data, "action_history": history, "action_history_is_pad": is_pad}


def _make_action_history_policy(batch_size: int | None = None) -> _mot_policy.MotPolicy:
    norm_stats = make_norm_stats()
    mot_inputs = FakeMotInputs()
    return _mot_policy.MotPolicy(
        _DummyActionHistoryModel(),
        transforms=[
            mot_inputs,
            _FakeActionHistoryInputs(),
            FakeTextEmbeddingLookup(),
            _transforms.Normalize(norm_stats),
        ],
        action_transforms=[_transforms.Unnormalize(norm_stats), FakeMotOutputs()],
        batch_size=batch_size,
    )


def test_every_candidate_reads_its_requests_action_history():
    base = make_obs()
    policy = _make_action_history_policy()
    prepared = policy.prepare_observation({**base, "prompt": "first history"})
    assert prepared.action_history.shape == (1, _ACTION_HISTORY_STEPS, ACTION_DIM)

    _, model_actions = policy.sample_candidate_actions(prepared, jnp.zeros((3, 3, 4, 4)))
    shifted = policy.prepare_observation({**base, "prompt": "second history"})
    _, shifted_actions = policy.sample_candidate_actions(shifted, jnp.zeros((3, 3, 4, 4)))

    assert model_actions.shape == (3, ACTION_HORIZON, ACTION_DIM)
    # Each candidate's chunk moved by the change in its history's unpadded sum.
    np.testing.assert_allclose(shifted_actions - model_actions, ACTION_DIM * 1.0, rtol=1e-6)
    _, single_chunk = policy.sample_actions_from_future(prepared, jnp.zeros((1, 3, 4, 4)))
    np.testing.assert_allclose(single_chunk[0], model_actions[0], rtol=1e-6)


def test_batched_sampling_reads_each_requests_own_action_history():
    base = make_obs()
    requests = [{**base, "prompt": prompt} for prompt in _HISTORY_FIRST_STEP_BY_PROMPT]
    # A compiled batch larger than the request count pads the batch with repeated transitions.
    policy = _make_action_history_policy(batch_size=3)

    sampled = policy.sample_actions(requests).actions

    assert sampled.shape[0] == 2
    assert not np.allclose(sampled[0], sampled[1])
    for request, row in zip(requests, sampled, strict=True):
        single, _ = policy.sample_actions_from_future(policy.prepare_observation(request), None)
        np.testing.assert_allclose(row, single["actions"], rtol=1e-6)


def test_prepared_observations_carry_the_action_history_together_with_its_padding():
    observation = make_policy(make_norm_stats()).prepare_observation(make_obs()).observation
    with pytest.raises(ValueError, match="given together"):
        _mot_policy.PreparedObservation(
            inputs={},
            observation=observation,
            observation_video=np.zeros((3, 1, 32, 32), np.float32),
            action_history=jnp.zeros((1, _ACTION_HISTORY_STEPS, ACTION_DIM)),
        )


class _DummyLatentTextModel(DummyJointModel):
    """A joint model that reads per-latent prompts: its actions carry the sum of the slots it was given."""

    def __init__(self, num_latent_text_slots: int | None = NUM_LATENT_TEXT_SLOTS):
        super().__init__()
        self.config.num_latent_text_slots = num_latent_text_slots

    def sample_actions(self, rng, transition, **kwargs):
        observation = transition.observation
        sampled = super().sample_actions(rng, transition, **kwargs)
        if self.config.num_latent_text_slots is None:
            assert observation.latent_text_masks is None
            return sampled
        assert observation.latent_text_masks.shape == (1, NUM_LATENT_TEXT_SLOTS, 8)
        assert observation.latent_text_slots.shape == (1, NUM_LATENTS)
        return _model.Actions(actions=sampled.actions + jnp.sum(observation.latent_text_slots))


def _make_latent_text_policy(model: nnx.Module, lookup: _transforms.DataTransformFn) -> _mot_policy.MotPolicy:
    mot_inputs = FakeMotInputs()
    norm_stats = make_norm_stats()
    return _mot_policy.MotPolicy(
        model,
        transforms=[mot_inputs, lookup, _transforms.Normalize(norm_stats)],
        action_transforms=[_transforms.Unnormalize(norm_stats), FakeMotOutputs()],
    )


def test_per_latent_prompts_reach_a_model_that_reads_them():
    policy = _make_latent_text_policy(_DummyLatentTextModel(), FakeLatentTextLookup())

    prepared = policy.prepare_observation(make_obs())

    observation = prepared.generation_observation
    assert observation.latent_text_masks.shape == (1, NUM_LATENT_TEXT_SLOTS, 8)
    assert observation.latent_text_masks.dtype == jnp.bool_
    np.testing.assert_array_equal(np.asarray(observation.latent_text_slots), [[0, 0, 0, 0, 0, 1, 1]])
    np.testing.assert_array_equal(
        np.asarray(observation.latent_text_masks[0, 0]), np.asarray(observation.text_embeddings_mask[0])
    )
    assert policy.infer(make_obs())["actions"].shape == (ACTION_HORIZON, ACTION_DIM)


def test_a_model_that_reads_per_latent_prompts_rejects_requests_without_them():
    policy = _make_latent_text_policy(_DummyLatentTextModel(), FakeTextEmbeddingLookup())

    with pytest.raises(ValueError, match=r"per-latent prompts.*missing \['latent_text_masks', 'latent_text_slots'\]"):
        policy.infer(make_obs())
    with pytest.raises(ValueError, match="per-latent prompts"):
        policy.sample_actions([make_obs()])


def test_a_model_that_reads_one_prompt_rejects_per_latent_prompts():
    policy = _make_latent_text_policy(_DummyLatentTextModel(num_latent_text_slots=None), FakeLatentTextLookup())

    with pytest.raises(ValueError, match="one prompt per request"):
        policy.infer(make_obs())


_STATE_HISTORY_LAGS = (0.1, 0.2)
_PAD_MASK = np.asarray([False, True])


class _DummyStateHistoryModel(DummyJointModel):
    """A joint model whose experts read a UMI state history: its actions carry the history's sum and the count of
    its padded lags."""

    def __init__(self, *, reads_state_history: bool = True):
        super().__init__()
        state_history = _joint_config.StateHistorySpec(
            lag_seconds=_STATE_HISTORY_LAGS,
            scaling_path="umi_statistics.json",
            encoder_hidden_dim=8,
            variant="legacy_by_lag",
        )
        self.config.expert_history = _joint_config.ExpertHistoryConfig(
            state=state_history if reads_state_history else None
        )

    def sample_actions(self, rng, transition, **kwargs):
        observation = transition.observation
        sampled = super().sample_actions(rng, transition, **kwargs)
        if self.config.expert_history.state is None:
            assert observation.state_history is None
            return sampled
        batch_size = observation.observation_video.shape[0]
        assert observation.state_history.shape == (batch_size, len(_STATE_HISTORY_LAGS), STATE_DIM)
        assert observation.state_history_is_pad.shape == (batch_size, len(_STATE_HISTORY_LAGS))
        assert observation.state_history_is_pad.dtype == jnp.bool_
        shift = jnp.sum(observation.state_history, axis=(1, 2)) + jnp.sum(observation.state_history_is_pad, axis=1)
        return _model.Actions(actions=sampled.actions + shift[:, None, None])


@dataclasses.dataclass(frozen=True)
class _FakeStateHistoryInputs(_transforms.DataTransformFn):
    """Adds the unified state history `YamMotInputs` produces from a request's gripper-pose history, and `pad_mask`."""

    num_lags: int = len(_STATE_HISTORY_LAGS)
    pad_mask: np.ndarray | None = None

    def __call__(self, data: dict) -> dict:
        history = np.arange(self.num_lags * STATE_DIM, dtype=np.float32).reshape(self.num_lags, STATE_DIM) / 100.0
        outputs = {**data, "state_history": history}
        if self.pad_mask is not None:
            outputs["state_history_is_pad"] = self.pad_mask
        return outputs


def _make_state_history_policy(model: nnx.Module, *, history_inputs: bool = True, num_lags=None, pad_mask=_PAD_MASK):
    transforms = [
        FakeMotInputs(),
        FakeTextEmbeddingLookup(),
    ]
    if history_inputs:
        transforms.append(_FakeStateHistoryInputs(num_lags=num_lags or len(_STATE_HISTORY_LAGS), pad_mask=pad_mask))
    return _mot_policy.MotPolicy(model, transforms=transforms)


def _expected_history() -> np.ndarray:
    return np.asarray(_FakeStateHistoryInputs()({})["state_history"])


def test_the_state_history_and_its_pad_mask_are_batched_tiled_and_concatenated_with_the_observation():
    policy = _make_state_history_policy(_DummyStateHistoryModel())

    prepared = policy.prepare_observation(make_obs())
    np.testing.assert_array_equal(np.asarray(prepared.observation.state_history), _expected_history()[None])
    np.testing.assert_array_equal(np.asarray(prepared.generation_observation.state_history), _expected_history()[None])
    np.testing.assert_array_equal(np.asarray(prepared.observation.state_history_is_pad), _PAD_MASK[None])
    np.testing.assert_array_equal(np.asarray(prepared.generation_observation.state_history_is_pad), _PAD_MASK[None])

    outputs, model_actions = policy.sample_candidate_actions(prepared, jnp.zeros((3, 3, 4, 4, 4)))
    assert len(outputs) == 3
    expected_shift = _expected_history().sum() + _PAD_MASK.sum()
    state = np.asarray(prepared.observation.state[0, :ACTION_DIM])
    np.testing.assert_allclose(model_actions, np.broadcast_to(state + expected_shift, model_actions.shape), rtol=1e-6)

    both = policy.prepare_observations([make_obs(), make_obs()])
    assert both.generation_observation.state_history.shape == (2, len(_STATE_HISTORY_LAGS), STATE_DIM)
    assert both.generation_observation.state_history_is_pad.shape == (2, len(_STATE_HISTORY_LAGS))

    assert policy.infer(make_obs())["actions"].shape == (ACTION_HORIZON, ACTION_DIM)
    assert policy.sample_actions([make_obs(), make_obs()]).actions.shape == (2, ACTION_HORIZON, ACTION_DIM)


def test_a_model_that_reads_a_state_history_refuses_requests_without_one():
    policy = _make_state_history_policy(_DummyStateHistoryModel(), history_inputs=False)

    with pytest.raises(ValueError, match="must produce 'state_history'"):
        policy.infer(make_obs())
    with pytest.raises(ValueError, match="must produce 'state_history'"):
        policy.sample_actions([make_obs()])


def test_a_state_history_with_the_wrong_number_of_lags_is_refused():
    policy = _make_state_history_policy(_DummyStateHistoryModel(), num_lags=3)

    with pytest.raises(ValueError, match=r"must have shape \(2, 16\)"):
        policy.infer(make_obs())


def test_a_model_that_reads_no_state_history_refuses_one():
    policy = _make_state_history_policy(_DummyStateHistoryModel(reads_state_history=False))

    with pytest.raises(ValueError, match="reads no state history"):
        policy.infer(make_obs())
    with pytest.raises(ValueError, match="reads no state history"):
        policy.sample_actions([make_obs()])


def test_a_model_that_reads_a_state_history_refuses_requests_without_its_pad_mask():
    policy = _make_state_history_policy(_DummyStateHistoryModel(), pad_mask=None)

    with pytest.raises(ValueError, match="must produce 'state_history_is_pad'"):
        policy.infer(make_obs())
    with pytest.raises(ValueError, match="must produce 'state_history_is_pad'"):
        policy.sample_actions([make_obs()])


@pytest.mark.parametrize("pad_mask", [np.asarray([True]), np.asarray([0, 1]), np.zeros((2, 1), dtype=np.bool_)])
def test_a_misshaped_or_non_bool_pad_mask_is_refused(pad_mask):
    policy = _make_state_history_policy(_DummyStateHistoryModel(), pad_mask=pad_mask)

    with pytest.raises(ValueError, match="must be a bool array of shape"):
        policy.infer(make_obs())


def test_a_model_that_reads_no_state_history_refuses_a_pad_mask():
    policy = _make_state_history_policy(_DummyStateHistoryModel(reads_state_history=False), pad_mask=_PAD_MASK)

    with pytest.raises(ValueError, match="reads no state history"):
        policy.infer(make_obs())


def test_batched_sampling_reports_no_futures_outside_dataset_t0():
    policy = make_policy(make_norm_stats(), model=DummyJointModel(expert_video_conditioning="none"))
    sampled = policy.sample_actions([make_obs()] * 2, rng=jax.random.key(3))
    assert sampled.actions.shape == (2, ACTION_HORIZON, ACTION_DIM)
    assert sampled.future_video_latents is None


def test_without_history_the_generation_observation_is_the_observation():
    policy = make_policy(make_norm_stats())
    prepared = policy.prepare_observation(make_obs())
    assert prepared.observation_history_video is None
    np.testing.assert_array_equal(
        np.asarray(prepared.generation_observation.observation_video),
        np.asarray(prepared.observation.observation_video),
    )


def test_infer_with_diagnostics_populates_observation_video():
    """`observation_video` must be exactly the post-input-transform composite the model saw:
    same values as `inputs["observation_video"]`, cast to float32, batch dim absent."""
    norm_stats = make_norm_stats()
    policy = make_policy(norm_stats)
    obs = make_obs()

    diagnostics = policy.infer_with_diagnostics(obs, decode_future=False)

    inputs = policy._input_transform(jax.tree.map(lambda x: x, obs))
    expected = np.asarray(inputs["observation_video"], dtype=np.float32)
    assert diagnostics.observation_video is not None
    assert diagnostics.observation_video.shape == (3, 1, 32, 32)
    assert diagnostics.observation_video.dtype == np.float32
    np.testing.assert_array_equal(diagnostics.observation_video, expected)
    assert np.all(diagnostics.observation_video >= -1.0)
    assert np.all(diagnostics.observation_video <= 1.0)


def test_decode_future_latents_batches_and_matches_expected_pixels():
    """The public `decode_future_latents` must batch `latents`/`observation_video`, build a
    minimal valid `Observation`, and return the decoder's output with the batch dim stripped."""
    norm_stats = make_norm_stats()
    policy = make_policy(
        norm_stats,
        model=DummyJointModel(expert_video_conditioning="none"),
        enable_diagnostic_future_generation=True,
    )
    assert policy._decode_future_latents is not None

    latents = np.random.default_rng(0).normal(size=(3, 4, 4, 4)).astype(np.float32)
    observation_video = np.random.default_rng(1).uniform(-1, 1, size=(3, 1, 32, 32)).astype(np.float32)

    decoded = policy.decode_future_latents(latents, observation_video)

    # `DummyJointModel.latents_to_videos_uint8` (see above) reads only the latents' mean and the
    # leading batch dim it was called with (1, stripped by `decode_future_latents`), and emits one
    # 4x4 frame more than the single observation frame.
    expected_pixel = np.uint8(np.clip(np.abs(np.mean(latents)) * 100.0, 0, 255))
    assert decoded.shape == (2, 4, 4, 3)
    assert decoded.dtype == np.uint8
    np.testing.assert_array_equal(decoded, np.full((2, 4, 4, 3), expected_pixel, dtype=np.uint8))


def test_decode_future_latents_keeps_dumped_latents_in_float32():
    """Dumped `future_video_latents` are float32, which is also the dtype the live path hands the
    decoder, so decoding must not re-cast them to the model's bfloat16 compute dtype: that visibly
    changes the decoded pixels.

    Spies on `policy._decode_future_latents` directly (a plain closure attribute, not `nnx`
    module state): `nnx.merge(graphdef, state)` reconstructs a fresh model object on every call,
    so a mutation on `model` itself would never be visible here.
    """
    norm_stats = make_norm_stats()
    model = DummyJointModel(expert_video_conditioning="none", dtype="bfloat16")
    policy = make_policy(norm_stats, model=model, enable_diagnostic_future_generation=True)
    assert policy._decode_future_latents is not None

    captured_dtypes = []

    def spy_decode_future_latents(future_latents, observation):
        del observation
        captured_dtypes.append(future_latents.dtype)
        return np.zeros((1, 2, 4, 4, 3), dtype=np.uint8)

    policy._decode_future_latents = spy_decode_future_latents

    dumped_latents_float32 = np.random.default_rng(0).normal(size=(3, 4, 4, 4)).astype(np.float32)
    observation_video = np.zeros((3, 1, 32, 32), dtype=np.float32)

    policy.decode_future_latents(dumped_latents_float32, observation_video)

    assert captured_dtypes == [jnp.float32]


def test_decode_future_latents_raises_without_decoder():
    norm_stats = make_norm_stats()
    policy = make_policy(norm_stats, model=DummyJointModel(expert_video_conditioning="none"))
    assert policy._decode_future_latents is None

    latents = np.zeros((3, 4, 4, 4), dtype=np.float32)
    observation_video = np.zeros((3, 1, 32, 32), dtype=np.float32)
    with pytest.raises(RuntimeError, match="No decoder was constructed"):
        policy.decode_future_latents(latents, observation_video)


def test_video_sample_kwargs_baked_into_futures_closure():
    """`video_sample_kwargs` must reach `generate_future_latents`, independent of the
    action-stage `sample_kwargs` closure."""
    norm_stats = make_norm_stats()
    obs = make_obs()
    seed = jax.random.key(99)

    default_policy = make_policy(norm_stats, model=DummyJointModel(expert_video_conditioning="dataset_t0"))
    default_policy._rng = seed
    default_outputs = default_policy.infer(obs)

    scaled_policy = make_policy(
        norm_stats,
        model=DummyJointModel(expert_video_conditioning="dataset_t0"),
        video_sample_kwargs={"num_inference_steps_override": 100},
    )
    scaled_policy._rng = seed
    scaled_outputs = scaled_policy.infer(obs)

    assert not np.allclose(default_outputs["actions"], scaled_outputs["actions"])


def test_candidate_decode_passes_the_observation_once(monkeypatch):
    norm_stats = make_norm_stats()
    policy = make_policy(norm_stats, model=DummyJointModel(expert_video_conditioning="dataset_t0"))
    prepared = policy.prepare_observation(make_obs())
    latents = policy.generate_candidate_futures(prepared, 3)
    seen = {}
    original = policy._decode_future_latents

    def spy(
        future_latents: at.Float[jax.Array, "k c t w"], observation: _model.Observation
    ) -> at.UInt8[np.ndarray, "k frames height width 3"]:
        seen["observations"] = int(observation.observation_video.shape[0])
        return original(future_latents, observation)

    monkeypatch.setattr(policy, "_decode_future_latents", spy)
    frames = policy.decode_candidate_futures(prepared, latents)
    assert seen["observations"] == 1
    assert frames.shape[0] == 3
    assert frames.dtype == np.uint8


def _make_value_only_policy() -> _mot_policy.MotPolicy:
    norm_stats = make_norm_stats()
    mot_inputs = FakeMotInputs()
    return _mot_policy.MotPolicy(
        DummyValueJointModel(),
        transforms=[mot_inputs, FakeTextEmbeddingLookup(), _transforms.Normalize(norm_stats)],
        value_only=True,
    )


def test_value_only_policy_scores_candidates_but_samples_no_actions():
    policy = _make_value_only_policy()
    assert policy.can_compute_value
    assert not policy.can_sample_actions
    prepared = policy.prepare_observation(make_obs())
    latents = policy.generate_candidate_futures(prepared, 3)
    model_actions = np.ones((3, ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
    prepared_round = policy.prepare_observations([make_obs(), make_obs()])
    round_latents = policy.generate_candidate_futures_for_all(prepared_round, 3)

    values = policy.candidate_values(prepared, model_actions, np.asarray(latents))

    assert values.shape == (3,)
    for operation in (
        lambda: policy.infer(make_obs()),
        lambda: policy.infer_with_diagnostics(make_obs()),
        lambda: policy.sample_actions([make_obs()]),
        lambda: policy.sample_actions_from_future(prepared, latents[:1]),
        lambda: policy.sample_candidate_actions(prepared, latents),
        lambda: policy.sample_candidate_actions_and_values(prepared, latents),
        lambda: policy.sample_candidate_actions_and_values_for_all(prepared_round, round_latents),
    ):
        with pytest.raises(ValueError, match="value-only"):
            operation()


def test_value_only_policy_requires_a_value_head():
    with pytest.raises(ValueError, match="value head"):
        _mot_policy.MotPolicy(DummyJointModel(expert_video_conditioning="dataset_t0"), value_only=True)


def test_fused_action_sampling_and_scoring_matches_the_separate_stages():
    """Fused and separate stages agree for the deterministic dummy action sampler."""
    norm_stats = make_norm_stats()
    separate = make_policy(norm_stats, model=DummyValueJointModel())
    fused = make_policy(norm_stats, model=DummyValueJointModel())
    assert separate.can_compute_value
    observation = make_obs()
    prepared = separate.prepare_observation(observation)
    latents = separate.generate_candidate_futures(prepared, 3)

    outputs, model_actions = separate.sample_candidate_actions(prepared, latents)
    values = separate.candidate_values(prepared, model_actions, np.asarray(latents))
    fused_outputs, fused_model_actions, fused_values = fused.sample_candidate_actions_and_values(
        fused.prepare_observation(observation), latents
    )

    np.testing.assert_allclose(fused_model_actions, model_actions, rtol=1e-6)
    np.testing.assert_allclose(fused_values, values, rtol=1e-5)
    assert fused_values.shape == (3,)
    for fused_output, output in zip(fused_outputs, outputs, strict=True):
        assert fused_output.keys() == output.keys()
        for key in output:
            np.testing.assert_allclose(fused_output[key], output[key], rtol=1e-6)


def test_serving_cache_is_built_once_per_request_and_read_by_every_stage():
    norm_stats = make_norm_stats()
    policy = make_policy(norm_stats, model=DummyCachedJointModel())
    plain = make_policy(norm_stats, model=DummyValueJointModel())
    observation = make_obs()

    prepared = policy.prepare_observation(observation)
    assert prepared.serving_cache is not None
    marker = float(prepared.serving_cache.observation_latents[0])
    assert marker == pytest.approx(float(jnp.mean(prepared.generation_observation.observation_video)))

    latents = policy.generate_candidate_futures(prepared, 3)
    plain_latents = plain.generate_candidate_futures(plain.prepare_observation(observation), 3)
    np.testing.assert_allclose(np.asarray(latents), np.asarray(plain_latents) + marker, rtol=1e-5, atol=1e-6)

    outputs, model_actions, values = policy.sample_candidate_actions_and_values(prepared, latents)
    _, plain_model_actions, _ = plain.sample_candidate_actions_and_values(
        plain.prepare_observation(observation), latents
    )
    assert len(outputs) == 3
    np.testing.assert_allclose(model_actions, plain_model_actions + marker, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(values, np.full(3, 1000.0 + marker), rtol=1e-6)

    frames = policy.decode_candidate_futures(prepared, latents)
    assert frames.shape == (3, 2, 4, 4, 3)
    assert np.all(frames == 7)

    released = prepared.without_backbone_cache()
    assert released.serving_cache.cached_inputs is None
    assert released.serving_cache.cached_kv == ()
    assert np.all(policy.decode_candidate_futures(released, latents) == 7)


def test_a_batched_round_samples_each_observations_candidates_without_a_value_head(monkeypatch):
    norm_stats = make_norm_stats()
    policy = make_policy(norm_stats, model=DummyBatchedCachedFlowModel())
    plain = make_policy(norm_stats, model=DummyJointModel(expert_video_conditioning="dataset_t0"))
    assert not policy.can_compute_value
    observations = [make_obs() for _ in range(3)]
    prepared = policy.prepare_observations(observations)
    markers = np.asarray(prepared.serving_cache.observation_latents)
    # Three observations of two candidates take eight candidate rows each to fill eight devices evenly.
    monkeypatch.setattr(policy, "_data_parallel_width", 8)
    latents = policy.generate_candidate_futures_for_all(prepared, 2)

    outputs, model_actions = policy.sample_candidate_actions_for_all(prepared, latents)

    assert [len(candidates) for candidates in outputs] == [2, 2, 2]
    assert model_actions.shape[:2] == (3, 2)
    for index, observation in enumerate(observations):
        _, plain_model_actions = plain.sample_candidate_actions(plain.prepare_observation(observation), latents[index])
        np.testing.assert_allclose(model_actions[index], plain_model_actions + markers[index], rtol=1e-5, atol=1e-5)


def test_batched_sampling_without_a_value_head_needs_generated_futures():
    policy = make_policy(make_norm_stats(), model=DummyJointModel(expert_video_conditioning="none"))
    prepared = policy.prepare_observations([make_obs() for _ in range(2)])

    with pytest.raises(ValueError, match="dataset_t0"):
        policy.sample_candidate_actions_for_all(prepared, jnp.zeros((2, 3, 3, 4, 4)))


def test_batched_sampling_without_a_value_head_needs_a_future_for_every_observation():
    policy = make_policy(make_norm_stats(), model=DummyBatchedCachedFlowModel())
    prepared = policy.prepare_observations([make_obs() for _ in range(3)])
    latents = policy.generate_candidate_futures_for_all(prepared, 2)

    with pytest.raises(ValueError, match="3 observations but futures for 2"):
        policy.sample_candidate_actions_for_all(prepared, latents[:2])


def test_a_batched_round_serves_each_observation_from_its_own_cache_rows():
    norm_stats = make_norm_stats()
    policy = make_policy(norm_stats, model=DummyBatchedCachedJointModel())
    plain = make_policy(norm_stats, model=DummyValueJointModel())
    observations = [make_obs() for _ in range(3)]

    prepared = policy.prepare_observations(observations)
    markers = np.asarray(prepared.serving_cache.observation_latents)
    assert markers.shape == (3,)
    for member, marker in zip(prepared.members, markers, strict=True):
        assert member.serving_cache is None
        assert marker == pytest.approx(float(jnp.mean(member.generation_observation.observation_video)), abs=1e-6)

    latents = policy.generate_candidate_futures_for_all(prepared, 2)
    assert latents.shape[:2] == (3, 2)
    np.testing.assert_allclose(np.asarray(latents), np.broadcast_to(markers[:, None, None, None, None], latents.shape))

    outputs, model_actions, values = policy.sample_candidate_actions_and_values_for_all(prepared, latents)
    assert [len(candidates) for candidates in outputs] == [2, 2, 2]
    np.testing.assert_allclose(values, 1000.0 + np.broadcast_to(markers[:, None], (3, 2)), rtol=1e-6)
    for index, observation in enumerate(observations):
        _, plain_model_actions, _ = plain.sample_candidate_actions_and_values(
            plain.prepare_observation(observation), latents[index]
        )
        np.testing.assert_allclose(model_actions[index], plain_model_actions + markers[index], rtol=1e-5, atol=1e-5)


def test_a_batched_round_generates_every_row_when_the_model_builds_no_serving_cache():
    policy = make_policy(make_norm_stats(), model=DummyValueJointModel())
    prepared = policy.prepare_observations([make_obs() for _ in range(3)])
    assert prepared.serving_cache is None

    latents = policy.generate_candidate_futures_for_all(prepared, 2)
    assert latents.shape[:2] == (3, 2)
    outputs, model_actions, values = policy.sample_candidate_actions_and_values_for_all(prepared, latents)
    assert [len(candidates) for candidates in outputs] == [2, 2, 2]
    assert model_actions.shape[:2] == (3, 2)
    assert values.shape == (3, 2)


def test_padding_preserves_each_requests_future_chunk_score_and_native_outputs(monkeypatch):
    """Two groups of three need one extra candidate each. No padding may leak into the next request."""
    policy = make_policy(make_norm_stats(), model=DummyValueJointModel())
    monkeypatch.setattr(policy, "_data_parallel_width", 8)
    prepared = policy.prepare_observations([make_obs(), make_obs()])

    # The dummy generator draws noise only. One draw of all eight rows exposes the exact padded order.
    full = policy.generate_candidate_futures(prepared.members[0], 8)
    policy.reset()
    latents = policy.generate_candidate_futures_for_all(prepared, 3)
    np.testing.assert_array_equal(latents, np.stack([full[:3], full[4:7]]))
    plain, plain_actions = policy.sample_candidate_actions_for_all(prepared, latents)
    fused, fused_actions, scores = policy.sample_candidate_actions_and_values_for_all(prepared, latents)
    np.testing.assert_array_equal(plain_actions, fused_actions)
    assert scores.shape == (2, 3)
    for index, member in enumerate(prepared.members):
        native, model_actions = policy.sample_candidate_actions(member, latents[index])
        values = policy.candidate_values(member, model_actions, np.asarray(latents[index]))
        np.testing.assert_allclose(fused_actions[index], model_actions, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(scores[index], values, rtol=1e-5, atol=1e-5)
        for expected, first, second in zip(native, plain[index], fused[index], strict=True):
            np.testing.assert_allclose(first["actions"], expected["actions"], rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(second["actions"], first["actions"])


def test_batched_rounds_pad_candidates_until_every_stage_divides_the_batch_axis(monkeypatch):
    policy = make_policy(make_norm_stats(), model=DummyBatchedCachedJointModel())
    monkeypatch.setattr(policy, "_data_parallel_width", 8)
    # Eight observations of four candidates fill eight devices at every stage as they are.
    assert policy._padded_candidate_count(4, 2, num_observations=8) == 4
    assert policy._padded_candidate_count(4, 1, num_observations=8) == 4
    # Three observations need 4 candidates' two-row futures (24 rows) but 8 one-row chunks (24 rows).
    assert policy._padded_candidate_count(4, 2, num_observations=3) == 4
    assert policy._padded_candidate_count(4, 1, num_observations=3) == 8


def test_fused_action_sampling_and_scoring_needs_a_value_head():
    policy = make_policy(make_norm_stats(), model=DummyJointModel(expert_video_conditioning="dataset_t0"))
    prepared = policy.prepare_observation(make_obs())
    latents = policy.generate_candidate_futures(prepared, 2)
    with pytest.raises(ValueError, match="value head"):
        policy.sample_candidate_actions_and_values(prepared, latents)


@pytest.mark.parametrize("batch_size", [None, 4])
def test_batched_sampling_uses_ordered_history(batch_size):
    policy = make_history_policy(batch_size=batch_size)
    observations = [make_obs(), make_obs()]
    paired = policy.sample_actions(observations, rng=jax.random.key(7))
    assert paired.future_video_latents.shape == (2, 3, 6, 4)
    for index, observation in enumerate(observations):
        prepared = policy.prepare_observation(observation)
        video = np.asarray(prepared.generation_observation.observation_video[0])
        signal = np.mean(video * np.arange(1, 4)[None, :, None, None])
        expected = (
            np.asarray(prepared.observation.state[0, :ACTION_DIM]) + paired.future_video_latents[index].sum() + signal
        )
        np.testing.assert_allclose(paired.actions[index], np.tile(expected, (ACTION_HORIZON, 1)), atol=2e-5)


def test_history_diagnostics_preserve_the_exact_input_frames():
    policy = make_history_policy()
    observation = make_obs()
    prepared = policy.prepare_observation(observation)
    diagnostics = policy.infer_with_diagnostics(observation)
    np.testing.assert_array_equal(diagnostics.observation_history_video, prepared.observation_history_video)
    np.testing.assert_array_equal(diagnostics.observation_video, prepared.observation_video)
    assert not diagnostics.observation_history_video.flags.writeable


def test_candidate_values_receive_the_same_history_as_action_sampling():
    policy = make_history_policy()
    prepared = policy.prepare_observation(make_obs())
    latents = policy.generate_future(prepared)
    _, actions = policy.sample_actions_from_future(prepared, latents)
    expected_video = np.asarray(prepared.generation_observation.observation_video)
    calls = []

    def score(observation, candidate_actions, future_video_latents, serving_cache):
        calls.append(observation.observation_video.shape[0])
        assert serving_cache is None
        np.testing.assert_array_equal(observation.observation_video, expected_video)
        np.testing.assert_array_equal(candidate_actions, actions)
        np.testing.assert_array_equal(future_video_latents, latents)
        return jnp.asarray([0.75], dtype=jnp.float32)

    policy._compute_candidate_values = score
    np.testing.assert_array_equal(policy.candidate_values(prepared, actions, latents), [0.75])
    assert calls == [1]


def _make_value_policy_on_a_wide_batch_axis(batch_axis_size: int) -> _mot_policy.MotPolicy:
    """A value policy whose batch axis claims `batch_axis_size` devices, so padding is exercised on one CPU device."""
    policy = make_policy(make_norm_stats(), model=DummyValueJointModel())
    policy._data_parallel_width = batch_axis_size
    return policy


def test_candidate_values_score_every_candidate_in_one_padded_call():
    policy = _make_value_policy_on_a_wide_batch_axis(4)
    prepared = policy.prepare_observation(make_obs())
    latents = policy.generate_candidate_futures(prepared, 5)
    model_actions = np.arange(5 * ACTION_HORIZON * ACTION_DIM, dtype=np.float32).reshape(5, ACTION_HORIZON, ACTION_DIM)
    expected = np.asarray(
        [
            policy.compute_value(prepared, latents[index : index + 1], model_actions[index : index + 1])
            for index in range(5)
        ]
    )
    real_scorer = policy._compute_candidate_values
    calls = []

    def spy(observation, candidate_actions, future_video_latents, serving_cache):
        calls.append((observation.observation_video.shape[0], candidate_actions, future_video_latents))
        return real_scorer(observation, candidate_actions, future_video_latents, serving_cache)

    policy._compute_candidate_values = spy
    values = policy.candidate_values(prepared, model_actions, np.asarray(latents))

    assert len(calls) == 1
    padded_rows, padded_actions, padded_latents = calls[0]
    assert padded_rows == 8
    np.testing.assert_array_equal(np.asarray(padded_actions)[:5], model_actions)
    np.testing.assert_array_equal(np.asarray(padded_actions)[5:], model_actions[:3])
    np.testing.assert_array_equal(np.asarray(padded_latents)[5:], np.asarray(latents)[:3])
    assert values.shape == (5,)
    np.testing.assert_allclose(values, expected, rtol=1e-5)


def test_one_shared_future_is_tiled_across_the_candidates():
    policy = _make_value_policy_on_a_wide_batch_axis(4)
    prepared = policy.prepare_observation(make_obs())
    shared_future = policy.generate_candidate_futures(prepared, 1)
    model_actions = np.ones((3, ACTION_HORIZON, ACTION_DIM), dtype=np.float32)

    values = policy.candidate_values(prepared, model_actions, np.asarray(shared_future))

    expected = policy.compute_value(prepared, shared_future, model_actions[:1])
    np.testing.assert_allclose(values, np.full((3,), expected), rtol=1e-5)


def test_candidate_values_reject_a_future_count_that_matches_neither_one_nor_the_candidates():
    policy = _make_value_policy_on_a_wide_batch_axis(1)
    prepared = policy.prepare_observation(make_obs())
    latents = policy.generate_candidate_futures(prepared, 2)
    model_actions = np.ones((3, ACTION_HORIZON, ACTION_DIM), dtype=np.float32)

    with pytest.raises(ValueError, match="2 candidate futures"):
        policy.candidate_values(prepared, model_actions, np.asarray(latents))


def test_candidate_values_without_a_value_head_raise():
    policy = make_policy(make_norm_stats())
    prepared = policy.prepare_observation(make_obs())

    with pytest.raises(ValueError, match="value head"):
        policy.candidate_values(prepared, np.ones((1, ACTION_HORIZON, ACTION_DIM), dtype=np.float32), None)


def test_cached_batched_scoring_matches_uncached_row_by_row_scores(monkeypatch, tmp_path):
    tiny_config_path = _model_testing.make_tiny_metadata(tmp_path, latent_channels=16)
    model, config = _model_testing.TinyJointModelBuilder().build_model(
        monkeypatch, tiny_config_path, **_model_testing.ladder_kwargs("dataset_t0")
    )
    policy = _mot_policy.MotPolicy(model, value_only=True)
    observation = {
        "observation_video": np.random.default_rng(0)
        .uniform(-1, 1, size=(3, config.obs_num_frames, config.pixel_height, config.pixel_width))
        .astype(np.float32),
        "text_embeddings": np.ones((config.text_seq_len, config.text_dim), dtype=np.float32),
        "text_embeddings_mask": np.ones((config.text_seq_len,), dtype=bool),
        "state": np.zeros((4,), dtype=np.float32),
    }
    prepared = policy.prepare_observation(observation)
    assert prepared.serving_cache is not None
    rng = np.random.default_rng(1)
    num_candidates = 3
    futures = rng.normal(size=(num_candidates, *policy.generate_future(prepared).shape[1:])).astype(np.float32)
    chunks = rng.normal(size=(num_candidates, config.action_horizon, config.action_dim)).astype(np.float32)

    batched = policy.candidate_values(prepared, chunks, futures)

    uncached = [
        policy.compute_value(prepared, jnp.asarray(futures[index : index + 1]), chunks[index : index + 1])
        for index in range(num_candidates)
    ]
    assert len(set(np.round(batched, 5))) == num_candidates
    np.testing.assert_allclose(batched, uncached, rtol=1e-4, atol=1e-5)


# =============================================================================
# Requests whose prompts the server builds: packed tokens it encodes, and the echo of what they came to
# =============================================================================


@dataclasses.dataclass(frozen=True)
class _FakePackedPromptTokens(_transforms.DataTransformFn):
    """What the input transforms leave for a server that encodes the prompts: packed token ids, not features."""

    def __call__(self, data: dict) -> dict:
        slot_masks = np.zeros((NUM_LATENT_TEXT_SLOTS, 8), dtype=bool)
        slot_masks[0, :3] = True
        slot_masks[1, 3:6] = True
        return {
            **data,
            "text_token_ids": np.arange(8, dtype=np.int32),
            "text_embeddings_mask": slot_masks[0].copy(),
            "latent_text_masks": slot_masks,
            "latent_text_slots": np.asarray([0, 0, 0, 0, 0, 1, 1], dtype=np.int32),
        }


class _PromptDependentTokens(_FakePackedPromptTokens):
    """Packed token ids that differ between prompts of different lengths, so distinct prompts encode separately."""

    def __call__(self, data: dict) -> dict:
        packed = super().__call__(data)
        return {**packed, "text_token_ids": packed["text_token_ids"] + len(data["prompt"])}


class _RecordingPromptEncoder:
    """Stands in for `OnlineLtxTextEncoder.attach_packed_text_embeddings`, remembering what it was called with."""

    def __init__(self):
        self.batches: list[dict[str, np.ndarray]] = []
        self.active_meshes: list[object] = []

    def __call__(self, batch: dict) -> dict:
        self.batches.append({key: np.asarray(value) for key, value in batch.items()})
        self.active_meshes.append(_sharding._MeshState.active_mesh)
        token_ids = jnp.asarray(batch["text_token_ids"])
        features = jnp.broadcast_to(token_ids[..., None].astype(jnp.bfloat16), (*token_ids.shape, 32))
        return {**{key: value for key, value in batch.items() if key != "text_token_ids"}, "text_embeddings": features}


def test_the_prompt_encoder_gets_the_one_request_unbatched_outside_the_mesh_and_its_features_reach_the_model():
    encoder = _RecordingPromptEncoder()
    policy = make_prompt_policy(_DummyLatentTextModel(), _FakePackedPromptTokens(), encode_prompt_tokens=encoder)

    prepared = policy.prepare_observation(make_obs())

    (batch,) = encoder.batches
    assert set(batch) == {"text_token_ids", "latent_text_masks"}
    assert batch["text_token_ids"].shape == (1, 8)
    assert batch["latent_text_masks"].shape == (1, NUM_LATENT_TEXT_SLOTS, 8)
    assert encoder.active_meshes == [None]
    assert "text_token_ids" not in prepared.inputs
    assert isinstance(prepared.inputs["text_embeddings"], np.ndarray)
    observation = prepared.generation_observation
    assert observation.text_embeddings.shape == (1, 8, 32)
    np.testing.assert_array_equal(np.asarray(observation.text_embeddings[0, :, 0], dtype=np.float32), np.arange(8))
    np.testing.assert_array_equal(np.asarray(observation.latent_text_slots), [[0, 0, 0, 0, 0, 1, 1]])


@pytest.mark.parametrize(
    ("serve", "num_requests"),
    [
        (lambda policy: policy.infer(make_obs()), 1),
        (lambda policy: policy.sample_actions([make_obs()]), 1),
        (lambda policy: policy.prepare_observations([make_obs(), {**make_obs(), "prompt": "pick up the pen"}]), 2),
    ],
    ids=["infer", "sample_actions", "prepare_observations"],
)
def test_every_entry_point_encodes_each_requests_prompts_once_outside_the_mesh(serve, num_requests):
    encoder = _RecordingPromptEncoder()
    policy = make_prompt_policy(_DummyLatentTextModel(), _PromptDependentTokens(), encode_prompt_tokens=encoder)

    serve(policy)

    assert len(encoder.batches) == num_requests
    assert all(batch["text_token_ids"].shape == (1, 8) for batch in encoder.batches)
    assert encoder.active_meshes == [None] * num_requests


def test_a_repeated_prompt_reuses_its_encoding_and_a_new_one_is_encoded():
    encoder = _RecordingPromptEncoder()
    policy = make_prompt_policy(
        _DummyLatentTextModel(), _PromptDependentTokens(), encode_prompt_tokens=_mot_policy.CachedPromptEncoder(encoder)
    )

    first = policy.prepare_observation(make_obs())
    again = policy.prepare_observation(make_obs())
    assert len(encoder.batches) == 1
    np.testing.assert_array_equal(first.inputs["text_embeddings"], again.inputs["text_embeddings"])

    policy.prepare_observation({**make_obs(), "prompt": "pick up the pen"})
    assert len(encoder.batches) == 2


def test_the_prompt_cache_forgets_its_oldest_answer_beyond_its_size():
    calls = []
    cached = _mot_policy.CachedPromptEncoder(lambda batch: calls.append(batch["ids"][0]) or {"out": batch["ids"]}, 2)

    for ids in ([1], [2], [1], [3], [2]):
        cached({"ids": np.asarray(ids)})

    assert calls == [1, 2, 3, 2]


def test_a_policy_that_encodes_prompts_refuses_requests_the_transforms_left_without_tokens():
    policy = make_prompt_policy(
        _DummyLatentTextModel(), FakeLatentTextLookup(), encode_prompt_tokens=_RecordingPromptEncoder()
    )

    with pytest.raises(ValueError, match=r"packed prompts.*missing \['text_token_ids'\]"):
        policy.infer(make_obs())


def test_a_policy_without_an_encoder_does_not_touch_the_prompts_and_still_needs_the_features():
    policy = make_prompt_policy(_DummyLatentTextModel(), _FakePackedPromptTokens())

    with pytest.raises(ValueError, match=r"missing \['text_embeddings'\]"):
        policy.infer(make_obs())


def test_a_requests_echo_is_in_its_reply_and_a_clients_own_packing_has_none():
    echoing = make_echoing_policy(_DummyLatentTextModel())
    plain = _make_latent_text_policy(_DummyLatentTextModel(), FakeLatentTextLookup())

    reply = echoing.infer(make_obs())
    diagnostics = echoing.infer_with_diagnostics(make_obs(), decode_future=False)

    assert reply["latent_prompt_echo"] == {
        "experts_prompt": "pick up the cheese",
        "latent_slots": [0, 0, 0, 0, 0, 1, 1],
        "overflow_latents": [],
    }
    assert diagnostics.latent_prompt_echo == reply["latent_prompt_echo"]
    assert "latent_prompt_echo" not in plain.infer(make_obs())
    assert plain.infer_with_diagnostics(make_obs(), decode_future=False).latent_prompt_echo is None
    assert _mot_policy.latent_prompt_echo({"state": 1}) is None


# =============================================================================
# A request uses the server's prompt schedule or the prompts a client packed, never the other path's
# =============================================================================


def _packed_prompt_request() -> dict:
    """A request carrying the prompt arrays a client packs, with values the fake lookups never produce."""
    slot_masks = np.zeros((NUM_LATENT_TEXT_SLOTS, 8), dtype=bool)
    slot_masks[0, :4] = True
    slot_masks[1, 4:7] = True
    return {
        **make_obs(),
        "text_embeddings": np.arange(8 * 32, dtype=np.float32).reshape(8, 32),
        "text_embeddings_mask": slot_masks[0].copy(),
        "latent_text_masks": slot_masks,
        "latent_text_slots": np.asarray([1, 1, 0, 0, 1, 0, 1], dtype=np.int32),
    }


def _make_packed_prompt_policy(model: nnx.Module) -> _mot_policy.MotPolicy:
    """A server that reads the prompt arrays the request carries: no transform builds or fabricates them."""
    mot_inputs = FakeMotInputs()
    norm_stats = make_norm_stats()
    return _mot_policy.MotPolicy(
        model,
        transforms=[
            KeepRequestKeys(mot_inputs, _text_embedding_lookup.CLIENT_PACKED_TEXT_KEYS),
            _transforms.Normalize(norm_stats),
        ],
        action_transforms=[_transforms.Unnormalize(norm_stats), FakeMotOutputs()],
    )


# The request-serving entry points of a `MotPolicy`; `prepare_observations` serves the request as a batch of two.
_PROMPT_PATH_ENTRY_POINTS = {
    "infer": lambda policy, request: policy.infer(request),
    "infer_with_diagnostics": lambda policy, request: policy.infer_with_diagnostics(request, decode_future=False),
    "prepare_observation": lambda policy, request: policy.prepare_observation(request),
    "prepare_observations": lambda policy, request: policy.prepare_observations([request, request]),
    "sample_actions": lambda policy, request: policy.sample_actions([request]),
}


@pytest.mark.parametrize("serve", list(_PROMPT_PATH_ENTRY_POINTS.values()), ids=list(_PROMPT_PATH_ENTRY_POINTS))
def test_a_server_that_builds_prompts_from_a_schedule_serves_a_request_with_one(serve):
    policy = make_schedule_policy(_DummyLatentTextModel())

    serve(policy, {**make_obs(), "prompt_schedule": PROMPT_SCHEDULE})


def test_a_prompt_schedule_reaches_the_latents_of_the_server_that_builds_their_prompts_from_it():
    policy = make_schedule_policy(_DummyLatentTextModel())

    scheduled = policy.prepare_observation({**make_obs(), "prompt_schedule": PROMPT_SCHEDULE})
    unscheduled = policy.prepare_observation(make_obs())

    assert list(scheduled.inputs["latent_prompts"]) == ["reach for the cheese"] * NUM_LATENTS
    assert list(unscheduled.inputs["latent_prompts"]) == ["pick up the cheese"] * NUM_LATENTS


@pytest.mark.parametrize("serve", list(_PROMPT_PATH_ENTRY_POINTS.values()), ids=list(_PROMPT_PATH_ENTRY_POINTS))
@pytest.mark.parametrize("key", [*_text_embedding_lookup.CLIENT_PACKED_TEXT_KEYS, _mot_policy.EXPERT_PROMPT_KEY])
def test_a_server_that_builds_prompts_from_a_schedule_refuses_prompts_a_client_packed(serve, key):
    policy = make_schedule_policy(_DummyLatentTextModel())

    with pytest.raises(ValueError, match=rf"reads no prompts a client packed.*\['{key}'\]"):
        serve(policy, {**make_obs(), key: np.ones((4, 8), np.float32)})


@pytest.mark.parametrize("serve", list(_PROMPT_PATH_ENTRY_POINTS.values()), ids=list(_PROMPT_PATH_ENTRY_POINTS))
def test_a_server_that_reads_packed_prompts_serves_a_request_with_them(serve):
    policy = _make_packed_prompt_policy(_DummyLatentTextModel())

    serve(policy, _packed_prompt_request())


def test_a_server_that_reads_packed_prompts_hands_the_model_the_arrays_the_client_packed():
    policy = _make_packed_prompt_policy(_DummyLatentTextModel())
    request = _packed_prompt_request()

    observation = policy.prepare_observation(request).generation_observation

    np.testing.assert_array_equal(np.asarray(observation.text_embeddings[0]), request["text_embeddings"])
    np.testing.assert_array_equal(np.asarray(observation.text_embeddings_mask[0]), request["text_embeddings_mask"])
    np.testing.assert_array_equal(np.asarray(observation.latent_text_masks[0]), request["latent_text_masks"])
    np.testing.assert_array_equal(np.asarray(observation.latent_text_slots[0]), request["latent_text_slots"])


@pytest.mark.parametrize("serve", list(_PROMPT_PATH_ENTRY_POINTS.values()), ids=list(_PROMPT_PATH_ENTRY_POINTS))
def test_a_server_that_reads_packed_prompts_refuses_a_prompt_schedule_instead_of_dropping_it(serve):
    policy = _make_packed_prompt_policy(_DummyLatentTextModel())

    with pytest.raises(ValueError, match="which it would drop unread"):
        serve(policy, {**_packed_prompt_request(), "prompt_schedule": PROMPT_SCHEDULE})


def test_a_schedule_transform_inside_a_composite_still_makes_the_server_refuse_packed_prompts():
    nested = make_prompt_policy(
        _DummyLatentTextModel(),
        _transforms.compose([scheduled_latent_prompts()]),
        FakeLatentTextLookup(),
        metadata=SCHEDULE_PROTOCOL_METADATA,
    )

    nested.check_prompt_path({"prompt_schedule": PROMPT_SCHEDULE})
    with pytest.raises(ValueError, match="reads no prompts a client packed"):
        nested.check_prompt_path({"text_embeddings": np.ones((8, 32), np.float32)})


def test_transforms_that_build_prompts_from_a_schedule_need_the_protocol_in_the_metadata():
    with pytest.raises(ValueError, match="publishes no prompt_schedule_protocol"):
        make_prompt_policy(_DummyLatentTextModel(), scheduled_latent_prompts(), FakeLatentTextLookup())


def test_a_published_protocol_needs_transforms_that_build_prompts_from_a_schedule():
    with pytest.raises(ValueError, match="no ScheduledLatentPrompts"):
        make_prompt_policy(_DummyLatentTextModel(), FakeLatentTextLookup(), metadata=SCHEDULE_PROTOCOL_METADATA)
