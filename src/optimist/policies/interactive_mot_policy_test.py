"""Tests for the human-in-the-loop MoT serving wrapper."""

import json
import pickle
import socket

import jax
import numpy as np
import pytest

from optimist.models import model as _model
from optimist.policies import interactive_mot_policy as _interactive
from optimist.policies.mot_policy_testing import NUM_LATENT_TEXT_SLOTS
from optimist.policies.mot_policy_testing import PROMPT_SCHEDULE
from optimist.policies.mot_policy_testing import DummyBatchedCachedFlowModel
from optimist.policies.mot_policy_testing import DummyBatchedCachedJointModel
from optimist.policies.mot_policy_testing import DummyCachedJointModel
from optimist.policies.mot_policy_testing import DummyJointModel
from optimist.policies.mot_policy_testing import DummyValueJointModel
from optimist.policies.mot_policy_testing import FakePromptEcho
from optimist.policies.mot_policy_testing import FakeTextEmbeddingLookup
from optimist.policies.mot_policy_testing import make_echoing_policy
from optimist.policies.mot_policy_testing import make_history_policy
from optimist.policies.mot_policy_testing import make_norm_stats
from optimist.policies.mot_policy_testing import make_obs
from optimist.policies.mot_policy_testing import make_policy
from optimist.policies.mot_policy_testing import make_prompt_policy
from optimist.policies.mot_policy_testing import make_schedule_policy
from optimist.serving import mirroring as _mirroring
from optimist.training import sharding as _sharding
from optimist.value_functions import base_value_functions as _base_vf
from optimist_core import array_typing as at


def _make_interactive(tmp_path=None, **kwargs) -> tuple[_interactive.InteractiveMotPolicy, object]:
    norm_stats = make_norm_stats()
    inner = make_policy(
        norm_stats,
        model=DummyJointModel(expert_video_conditioning="dataset_t0"),
    )
    return _interactive.InteractiveMotPolicy(inner, dump_dir=tmp_path, **kwargs), inner


def _generate_obs(**extra) -> dict:
    return {**make_obs(), _interactive.MODE_KEY: _interactive.GENERATE, **extra}


def test_generate_returns_one_future_and_chunk_per_candidate():
    policy, _inner = _make_interactive(num_candidates=3)
    reply = policy.infer(_generate_obs())

    assert reply["futures"].shape[0] == 3
    assert reply["futures"].dtype == np.uint8
    assert reply["observation_frames"].dtype == np.uint8
    assert reply["observation_frames"].ndim == 4
    assert reply["observation_frames"].shape[0] == 1
    assert reply["candidate_actions"].shape[:1] == (3,)
    assert reply["values"] is None
    assert isinstance(reply["session_id"], str)
    # Distinct futures give distinct chunks under dataset_t0 (the dummy folds the latents in).
    assert not np.allclose(reply["candidate_actions"][0], reply["candidate_actions"][1])
    # The fixture's output transform does not pass "state" through; the reply
    # mirrors whatever the inner policy's own `infer` would carry.
    assert ("state" in reply) == ("state" in _inner.infer(make_obs()))


def test_generate_can_leave_the_observation_frames_out_of_the_reply():
    policy, _inner = _make_interactive(num_candidates=2)
    reply = policy.infer(_generate_obs(return_observation_frames=False, decode_futures=False))

    assert "observation_frames" not in reply
    assert "futures" not in reply
    assert reply["candidate_actions"].shape[:1] == (2,)
    chosen = policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": reply["session_id"], "candidate_index": 1}
    )
    np.testing.assert_array_equal(chosen["actions"], reply["candidate_actions"][1])


def test_generate_runs_each_stage_once_for_the_whole_candidate_batch(monkeypatch):
    policy, inner = _make_interactive(num_candidates=3)
    calls = {"generate": [], "decode": [], "sample": []}
    original_generate, original_decode, original_sample = (
        inner._generate_future_latents,
        inner._decode_future_latents,
        inner._sample_actions,
    )

    def counting_generate(rng: at.KeyArrayLike, observation: _model.Observation) -> at.Float[jax.Array, "k c t w"]:
        calls["generate"].append(int(observation.observation_video.shape[0]))
        return original_generate(rng, observation)

    def counting_decode(
        latents: at.Float[jax.Array, "k c t w"], observation: _model.Observation
    ) -> at.UInt8[np.ndarray, "k frames height width 3"]:
        calls["decode"].append(int(latents.shape[0]))
        return original_decode(latents, observation)

    def counting_sample(
        rng: at.KeyArrayLike,
        transition: _base_vf.Transition,
        latents: at.Float[jax.Array, "k c t w"],
        noise: at.Float[jax.Array, "k ah ad"] | None = None,
        *,
        serving_cache: object | None = None,
    ) -> _model.Actions:
        calls["sample"].append(int(transition.observation.observation_video.shape[0]))
        return original_sample(rng, transition, latents, noise, serving_cache=serving_cache)

    monkeypatch.setattr(inner, "_generate_future_latents", counting_generate)
    monkeypatch.setattr(inner, "_decode_future_latents", counting_decode)
    monkeypatch.setattr(inner, "_sample_actions", counting_sample)
    reply = policy.infer(_generate_obs())
    assert calls["generate"] == [3]
    assert calls["sample"] == [3]
    # Decoding keeps at most one future per data-parallel shard resident per call, so the batch is decoded in
    # data-parallel-width chunks.
    decode_width = _sharding.data_parallel_width(inner._mesh)
    assert calls["decode"] == [decode_width] * -(-3 // decode_width)
    assert reply["futures"].shape[0] == 3
    assert len({np.asarray(chunk).tobytes() for chunk in reply["candidate_actions"]}) == 3


def test_an_expert_prompt_prepares_the_experts_observation_after_the_video_is_generated(monkeypatch):
    policy, inner = _make_interactive(num_candidates=2)
    prepared_from, experts_only_flags, sampled_from = [], [], []
    original_prepare, original_sample = inner.prepare_observation, inner.sample_candidate_actions
    expert_prompt = {"text_embeddings": np.ones((4, 8), np.float32), "text_embeddings_mask": np.ones(4, bool)}

    def recording_prepare(observation: dict, *, experts_only: bool = False, observation_latents=None, timing=None):
        del observation_latents, timing
        prepared_from.append(sorted(observation))
        experts_only_flags.append(experts_only)
        prepared = original_prepare({key: value for key, value in observation.items() if key not in expert_prompt})
        prepared.inputs["recorded_index"] = len(prepared_from) - 1
        return prepared

    def recording_sample(prepared, latents):
        sampled_from.append(prepared.inputs["recorded_index"])
        return original_sample(prepared, latents)

    monkeypatch.setattr(inner, "prepare_observation", recording_prepare)
    monkeypatch.setattr(inner, "sample_candidate_actions", recording_sample)
    reply = policy.infer(_generate_obs(**{_interactive.EXPERT_PROMPT_KEY: expert_prompt}))

    video_keys, expert_keys = prepared_from
    assert _interactive.EXPERT_PROMPT_KEY not in video_keys
    assert "text_embeddings" not in video_keys
    assert set(expert_keys) == set(video_keys) | set(expert_prompt)
    # The experts' observation builds only the experts' cache: no video is generated from it.
    assert experts_only_flags == [False, True]
    assert sampled_from == [1]
    assert reply["candidate_actions"].shape[0] == 2
    assert "expert_prepare_ms" in reply["policy_timing"]


def test_an_expert_prompt_reuses_the_video_observation_latents(monkeypatch):
    """The experts' observation has the request's frames: its experts-only cache takes the video cache's latents
    instead of encoding them again."""
    inner = make_policy(make_norm_stats(), model=DummyCachedJointModel())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=1)
    calls = []
    original_prepare_serving_cache = DummyCachedJointModel.prepare_serving_cache

    def recording_prepare_serving_cache(self, observation, **kwargs):
        calls.append((kwargs["experts_only"], kwargs["observation_latents"] is not None))
        return original_prepare_serving_cache(self, observation, **kwargs)

    monkeypatch.setattr(DummyCachedJointModel, "prepare_serving_cache", recording_prepare_serving_cache)
    expert_prompt = {"text_embeddings": np.ones((4, 8), np.float32), "text_embeddings_mask": np.ones(4, bool)}
    reply = policy.infer(_generate_obs(**{_interactive.EXPERT_PROMPT_KEY: expert_prompt}))

    assert calls == [(False, False), (True, True)]
    assert reply["candidate_actions"].shape[0] == 1


def test_an_expert_prompt_must_hold_the_prompt_arrays():
    policy, _inner = _make_interactive()
    with pytest.raises(ValueError, match="expert_prompt"):
        policy.infer(_generate_obs(**{_interactive.EXPERT_PROMPT_KEY: {"text_embeddings": np.ones((4, 8))}}))


def test_choose_returns_the_generated_chunk_in_infer_format():
    policy, _inner = _make_interactive(num_candidates=2)
    generated = policy.infer(_generate_obs())
    chosen = policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": generated["session_id"], "candidate_index": 1}
    )

    np.testing.assert_array_equal(chosen["actions"], generated["candidate_actions"][1])
    assert chosen["candidate_index"] == 1
    assert set(chosen) >= {"actions", "policy_timing"}


def test_choose_best_commits_the_highest_valued_candidate_in_the_generate_reply(tmp_path):
    policy, _inner = _make_interactive(
        tmp_path,
        num_candidates=3,
        compute_candidate_values=lambda observation, actions, latents: np.array([0.2, 0.9, 0.5], np.float32),
    )

    reply = policy.infer(_generate_obs(**{_interactive.CHOOSE_BEST_KEY: True}))

    assert reply["chosen_index"] == 1
    assert reply["value"] == pytest.approx(0.9)
    np.testing.assert_array_equal(reply["actions"], reply["candidate_actions"][1])
    manifest = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert [entry["candidate_index"] for entry in manifest] == [1]


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        ([np.nan, 1.0], "non-finite candidate values"),
        ([1.0, np.inf], "non-finite candidate values"),
        ([1.0, -np.inf], "non-finite candidate values"),
        ([[1.0, 0.0]], "one value per candidate"),
    ],
)
def test_invalid_external_scores_cannot_replace_a_session_or_commit_a_choice(tmp_path, scores, message):
    policy, _ = _make_interactive(tmp_path, num_candidates=2, compute_candidate_values=lambda *_: scores)
    first = policy.infer(_generate_obs(session_id="same", compute_values=False, decode_futures=False))
    files = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match=message):
        policy.infer(_generate_obs(session_id="same", choose_best=True, decode_futures=False))
    assert set(tmp_path.iterdir()) == files
    chosen = policy.infer({_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": "same", "candidate_index": 1})
    np.testing.assert_array_equal(chosen["actions"], first["candidate_actions"][1])


def _corrupt_last_candidate(field, last_output, model_actions, values):
    model_actions, values = model_actions.copy(), values.copy()
    last_output["actions"] = last_output["actions"].copy()
    arrays = {"actions": last_output["actions"], "model_actions": model_actions, "values": values}
    arrays[field].flat[-1] = np.nan
    return model_actions, values


@pytest.mark.parametrize("field", ["actions", "model_actions", "values"])
def test_invalid_fused_candidates_cannot_be_chosen_later(tmp_path, monkeypatch, field):
    inner = make_policy(make_norm_stats(), model=DummyValueJointModel())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=2, dump_dir=tmp_path)
    sample = inner.sample_candidate_actions_and_values

    def corrupt(*args):
        outputs, model_actions, values = sample(*args)
        model_actions, values = _corrupt_last_candidate(field, outputs[-1], model_actions, values)
        return outputs, model_actions, values

    monkeypatch.setattr(inner, "sample_candidate_actions_and_values", corrupt)
    with pytest.raises(ValueError, match="non-finite"):
        policy.infer(_generate_obs(session_id="invalid", decode_futures=False))
    assert not list(tmp_path.iterdir())
    with pytest.raises(KeyError, match="Unknown or expired"):
        policy.infer({_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": "invalid", "candidate_index": 0})


@pytest.mark.parametrize(
    ("actions", "message"),
    [(np.full((2, 20), -np.inf), "non-finite candidate actions"), (np.zeros(20), "one action chunk per candidate")],
)
def test_choose_best_rejects_invalid_unscored_actions(monkeypatch, actions, message):
    policy, inner = _make_interactive(num_candidates=1)
    monkeypatch.setattr(
        inner, "sample_candidate_actions", lambda *_: ([{"actions": actions}], np.zeros((1, 2, 20), np.float32))
    )
    with pytest.raises(ValueError, match=message):
        policy.infer(_generate_obs(choose_best=True, compute_values=False, decode_futures=False))


def test_choose_best_runs_the_only_candidate_without_values():
    policy, _inner = _make_interactive(num_candidates=1)

    reply = policy.infer(_generate_obs(**{_interactive.CHOOSE_BEST_KEY: True, _interactive.COMPUTE_VALUES_KEY: False}))

    assert reply["chosen_index"] == 0
    assert "value" not in reply
    np.testing.assert_array_equal(reply["actions"], reply["candidate_actions"][0])
    assert {"prepare_ms", "input_transform_ms", "prompt_encode_ms", "serving_cache_ms"} <= set(reply["policy_timing"])


def test_choose_best_among_several_candidates_needs_values():
    policy, _inner = _make_interactive(num_candidates=3)

    with pytest.raises(ValueError, match="choose_best"):
        policy.infer(_generate_obs(**{_interactive.CHOOSE_BEST_KEY: True, _interactive.COMPUTE_VALUES_KEY: False}))


def test_num_candidates_in_the_request_overrides_the_default():
    policy, _inner = _make_interactive(num_candidates=3)
    reply = policy.infer(_generate_obs(num_candidates=1))
    assert reply["futures"].shape[0] == 1
    assert reply["candidate_actions"].shape[0] == 1


def test_request_without_mode_is_served_by_the_inner_policy():
    policy, inner = _make_interactive()
    obs = make_obs()
    inner.reset()
    expected = inner.infer(obs)
    inner.reset()
    reply = policy.infer(obs)
    np.testing.assert_array_equal(reply["actions"], expected["actions"])


def test_choose_rejects_unknown_session_and_bad_index():
    policy, _inner = _make_interactive(num_candidates=2)
    generated = policy.infer(_generate_obs())
    with pytest.raises(KeyError):
        policy.infer({_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": "nope", "candidate_index": 0})
    with pytest.raises(IndexError):
        policy.infer(
            {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": generated["session_id"], "candidate_index": 2}
        )
    with pytest.raises(ValueError, match="interactive_mode"):
        policy.infer({**make_obs(), _interactive.MODE_KEY: "pick"})


def test_invalid_controls_and_expired_futures_do_not_reach_the_follower():
    policy, _ = _make_interactive(num_candidates=1, max_sessions=1)
    expired = policy.infer(_generate_obs(decode_futures=False))["session_id"]
    policy.infer(_generate_obs(decode_futures=False))
    connection, peer = socket.socketpair()
    with connection, peer:
        connection.settimeout(2)
        peer.settimeout(2)
        leader = _mirroring.MirrorLeaderPolicy(
            policy,
            [connection],
            runs_on_devices=_interactive.runs_on_devices,
            preflight=policy.preflight,
            on_fatal=lambda: pytest.fail("invalid controls must not stop the group"),
        )
        with pytest.raises(KeyError, match="expired"):
            leader.infer({_interactive.MODE_KEY: _interactive.FUTURES, "session_id": expired})
        for request in (
            _generate_obs(num_candidates=0),
            _generate_obs(num_candidates=True),
            _generate_obs(session_id=""),
            _generate_obs(decode_futures="false"),
            {_interactive.MODE_KEY: _interactive.GENERATE},
            {**_generate_obs(), 1: "bad key"},
            {**_generate_obs(), "image:jpeg": [b""]},
            {**_generate_obs(), "image": 1, "image:jpeg": b"duplicate"},
            {_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "observations": []},
            {_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "observations": [make_obs(), {}]},
            {_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "observations": [make_obs()], "num_candidates": -1},
        ):
            with pytest.raises(ValueError, match=r"num_candidates|session_id|decode_futures|observation"):
                leader.infer(request)
        peer.settimeout(0)
        with pytest.raises(BlockingIOError):
            peer.recv(1)
        peer.settimeout(2)

        # Two valid requests must still share the same session and stream after the refusals.
        _mirroring.send_message(peer, pickle.dumps("ok"))
        reply = leader.infer(_generate_obs(session_id=None, decode_futures=False))
        forwarded = pickle.loads(_mirroring.recv_message(peer))
        assert forwarded["session_id"] == reply["session_id"]
        _mirroring.send_message(peer, pickle.dumps("ok"))
        request = {_interactive.MODE_KEY: _interactive.FUTURES, "session_id": reply["session_id"]}
        assert leader.infer(request)["futures"].shape[0] == 1
        assert pickle.loads(_mirroring.recv_message(peer)) == request


def test_old_sessions_expire_after_max_sessions():
    policy, _inner = _make_interactive(num_candidates=1, max_sessions=2)
    first = policy.infer(_generate_obs())["session_id"]
    policy.infer(_generate_obs())
    policy.infer(_generate_obs())
    with pytest.raises(KeyError, match="expired"):
        policy.infer({_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": first, "candidate_index": 0})


def test_replacing_a_session_keeps_the_new_candidates_until_they_expire():
    policy, _inner = _make_interactive(num_candidates=1, max_sessions=2)
    for name in ("reused", "other"):
        policy.infer(_generate_obs(session_id=name, decode_futures=False))
    replacement = policy.infer(_generate_obs(session_id="reused", num_candidates=2, decode_futures=False))
    policy.infer(_generate_obs(session_id="newest", decode_futures=False))

    choose = {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": "reused", "candidate_index": 1}
    np.testing.assert_array_equal(policy.infer(choose)["actions"], replacement["candidate_actions"][1])
    with pytest.raises(KeyError, match="expired"):
        policy.infer({**choose, "session_id": "other", "candidate_index": 0})


def test_finishing_a_deferred_decode_cannot_replace_newer_actions(monkeypatch):
    policy, inner = _make_interactive(num_candidates=1)
    policy.infer(_generate_obs(session_id="shared", decode_futures=False))
    decode = inner.decode_candidate_futures
    replacement = {}

    def replace_during_decode(prepared, latents):
        # Reproduce a second generate request between fetching the session and caching its decoded frames.
        replacement.update(policy.infer(_generate_obs(session_id="shared", num_candidates=2, decode_futures=False)))
        return decode(prepared, latents)

    monkeypatch.setattr(inner, "decode_candidate_futures", replace_during_decode)
    old = policy.infer({_interactive.MODE_KEY: _interactive.FUTURES, "session_id": "shared"})
    assert old["futures"].shape[0] == 1
    chosen = policy.infer({_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": "shared", "candidate_index": 1})
    np.testing.assert_array_equal(chosen["actions"], replacement["candidate_actions"][1])


def test_candidate_values_are_computed_and_returned():
    seen = {}

    def compute_values(observation, model_actions, latents):
        seen["prompt"] = observation["prompt"]
        seen["shapes"] = (model_actions.shape, latents.shape)
        return np.arange(model_actions.shape[0], dtype=np.float32)

    policy, _inner = _make_interactive(num_candidates=3, compute_candidate_values=compute_values)
    reply = policy.infer(_generate_obs())
    np.testing.assert_array_equal(reply["values"], [0.0, 1.0, 2.0])
    assert seen["shapes"][0][0] == 3
    assert seen["shapes"][1][0] == 3
    assert seen["prompt"] == _generate_obs()["prompt"]
    chosen = policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": reply["session_id"], "candidate_index": 2}
    )
    assert chosen["value"] == 2.0


def test_a_request_that_asks_for_no_values_skips_the_scorer():
    calls = []
    policy, _inner = _make_interactive(
        num_candidates=3, compute_candidate_values=lambda *arguments: calls.append(arguments)
    )

    reply = policy.infer({**_generate_obs(), _interactive.COMPUTE_VALUES_KEY: False})

    assert calls == []
    assert reply["values"] is None
    assert reply["candidate_actions"].shape[0] == 3
    chosen = policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": reply["session_id"], "candidate_index": 1}
    )
    assert "actions" in chosen


@pytest.mark.parametrize(
    ("prompt", "now_prompt"),
    [
        ("Now: pick up the cup. Next: place it on the plate.", "Now: pick up the cup."),
        ("Now: fold the shirt.", "Now: fold the shirt."),
        ("  Now: fold the shirt. Next: done.  ", "Now: fold the shirt."),
    ],
)
def test_the_value_prompt_keeps_only_the_current_step(prompt, now_prompt):
    assert _interactive.now_step_prompt(prompt) == now_prompt


@pytest.mark.parametrize("prompt", ["pick up the cup", "Now: . Next: lift.", "Now: pick up the cup Next: lift."])
def test_the_value_prompt_refuses_a_prompt_without_a_current_step(prompt):
    with pytest.raises(ValueError, match="now/next prompt"):
        _interactive.now_step_prompt(prompt)


class _RecordingValuePolicy:
    can_sample_actions = False
    can_compute_value = True
    policy_uses_generated_future = True

    def __init__(self):
        self.prepared_observations = []

    def prepare_observation(self, observation):
        self.prepared_observations.append(observation)
        return "prepared"

    def candidate_values(self, prepared, model_candidate_actions, future_video_latents):
        assert prepared == "prepared"
        return model_candidate_actions.sum(axis=(1, 2)) + future_video_latents.sum(axis=(1, 2, 3, 4))


def test_the_value_scorer_reads_the_request_with_its_current_step_prompt_and_no_prompt_schedule():
    value_policy = _RecordingValuePolicy()
    scorer = _interactive.ValuePolicyCandidateScorer(
        value_policy,
        action_only_request_keys=frozenset({"observation/state_history"}),
    )
    request = {
        **make_obs(),
        "prompt": "Now: lift the lid. Next: put it down.",
        "prompt_schedule": PROMPT_SCHEDULE,
        "observation/state_history": np.zeros((4, 16), np.float32),
    }
    model_actions = np.stack([np.full((2, 3), candidate, np.float32) for candidate in range(3)])
    latents = np.ones((3, 1, 1, 1, 2), np.float32)

    values = scorer(request, model_actions, latents)

    np.testing.assert_allclose(values, [2.0, 8.0, 14.0])
    (value_observation,) = value_policy.prepared_observations
    assert value_observation["prompt"] == "Now: lift the lid."
    assert "prompt_schedule" not in value_observation
    assert "observation/state_history" not in value_observation
    assert "observation/state_history" in request
    assert request["prompt_schedule"] == PROMPT_SCHEDULE


@pytest.mark.parametrize(
    ("attribute", "value"),
    [("can_sample_actions", True), ("can_compute_value", False), ("policy_uses_generated_future", False)],
)
def test_the_value_scorer_refuses_a_policy_that_is_not_a_value_only_future_reader(attribute, value):
    value_policy = _RecordingValuePolicy()
    setattr(value_policy, attribute, value)
    with pytest.raises(ValueError, match="ValuePolicyCandidateScorer"):
        _interactive.ValuePolicyCandidateScorer(value_policy)


def test_dumps_candidates_on_generate_and_a_standard_record_on_choose(tmp_path):
    policy, _inner = _make_interactive(tmp_path, num_candidates=2)
    generated = policy.infer(_generate_obs(prompt="pick up the pen"))
    policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": generated["session_id"], "candidate_index": 1}
    )

    candidates = np.load(tmp_path / "candidates_00000.npz")
    assert candidates["futures"].shape[0] == 2
    assert candidates["future_video_latents"].shape[0] == 2
    assert str(candidates["prompt"]) == "pick up the pen"
    np.testing.assert_array_equal(candidates["candidate_actions"], generated["candidate_actions"])
    assert np.isnan(candidates["values"]).all()

    record = np.load(tmp_path / "request_00000.npz")
    np.testing.assert_array_equal(record["actions"], generated["candidate_actions"][1])
    np.testing.assert_array_equal(record["future_video_latents"], candidates["future_video_latents"][1])

    manifest = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert manifest[0]["candidate_index"] == 1
    assert manifest[0]["candidates_file"] == "candidates_00000.npz"
    assert manifest[0]["file"] == "request_00000.npz"
    candidates_manifest = [
        json.loads(line) for line in (tmp_path / "candidates_manifest.jsonl").read_text().splitlines()
    ]
    assert candidates_manifest[0]["num_candidates"] == 2


def test_dump_indices_resume_from_an_existing_dump_dir(tmp_path):
    policy, _inner = _make_interactive(tmp_path, num_candidates=1)
    generated = policy.infer(_generate_obs())
    policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": generated["session_id"], "candidate_index": 0}
    )

    resumed, _inner = _make_interactive(tmp_path, num_candidates=1)
    generated = resumed.infer(_generate_obs())
    resumed.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": generated["session_id"], "candidate_index": 0}
    )
    assert (tmp_path / "candidates_00001.npz").exists()
    assert (tmp_path / "request_00001.npz").exists()


def test_requires_a_policy_that_can_generate_futures():
    inner = make_policy(make_norm_stats())
    with pytest.raises(ValueError, match="generate futures"):
        _interactive.InteractiveMotPolicy(inner)


def test_candidate_and_choice_dumps_preserve_observation_history(tmp_path):
    inner = make_history_policy()
    policy = _interactive.InteractiveMotPolicy(inner, dump_dir=tmp_path, num_candidates=2)
    observation = _generate_obs()
    prepared = inner.prepare_observation(observation)
    generated = policy.infer(observation)
    policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": generated["session_id"], "candidate_index": 1}
    )
    for name in ("candidates_00000.npz", "request_00000.npz"):
        with np.load(tmp_path / name, allow_pickle=False) as record:
            np.testing.assert_array_equal(record["observation_history_video"], prepared.observation_history_video)
            np.testing.assert_array_equal(record["observation_video"], prepared.observation_video)


def test_a_value_headed_policy_scores_candidates_in_the_fused_program():
    norm_stats = make_norm_stats()
    inner = make_policy(norm_stats, model=DummyValueJointModel())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=3)

    reply = policy.infer(_generate_obs())

    assert reply["values"].shape == (3,)
    assert np.all(np.isfinite(reply["values"]))
    # The dummy value head folds each candidate's own future in, so distinct futures score differently.
    assert np.unique(reply["values"]).size == 3
    assert "value_ms" not in reply["policy_timing"]
    assert reply["policy_timing"]["action_generation_ms"] > 0


def test_a_value_headed_policy_skips_its_value_head_when_the_request_asks_for_no_values():
    inner = make_policy(make_norm_stats(), model=DummyValueJointModel())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=3)

    reply = policy.infer({**_generate_obs(), _interactive.COMPUTE_VALUES_KEY: False})

    assert reply["values"] is None
    assert reply["candidate_actions"].shape[0] == 3


def test_generate_batch_pads_rounds_to_the_fixed_size_and_answers_only_the_requested(monkeypatch):
    inner = make_policy(make_norm_stats(), model=DummyBatchedCachedJointModel())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=2, batch_observations=4)
    round_sizes = []
    prepare_observations = inner.prepare_observations
    monkeypatch.setattr(
        inner,
        "prepare_observations",
        lambda observations: round_sizes.append(len(observations)) or prepare_observations(observations),
    )
    observations = [make_obs() for _ in range(3)]

    reply = policy.infer({_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "observations": observations})

    assert round_sizes == [4]
    assert reply["candidate_actions"].shape[:2] == (3, 2)
    markers = np.asarray(prepare_observations(observations).serving_cache.observation_latents)
    np.testing.assert_allclose(reply["values"], 1000.0 + np.broadcast_to(markers[:, None], (3, 2)), rtol=1e-6)
    assert {"prepare_ms", "video_generation_ms", "action_generation_ms"} <= reply["policy_timing"].keys()
    assert policy.metadata["batch_observations"] == 4
    with pytest.raises(ValueError, match="rounds of 4"):
        policy.infer({_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "observations": [make_obs()] * 5})


@pytest.mark.parametrize("field", ["actions", "model_actions", "values"])
def test_batch_checks_real_candidates_before_decoding_and_ignores_padding(monkeypatch, field):
    inner = make_policy(make_norm_stats(), model=DummyBatchedCachedJointModel())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=2, batch_observations=2)
    sample = inner.sample_candidate_actions_and_values_for_all

    def corrupt_last_observation(*args):
        outputs, model_actions, values = sample(*args)
        model_actions, values = _corrupt_last_candidate(field, outputs[-1][-1], model_actions, values)
        return outputs, model_actions, values

    monkeypatch.setattr(inner, "sample_candidate_actions_and_values_for_all", corrupt_last_observation)
    decoded = []
    decode = inner.decode_futures_for_members

    def track_decode(members, latents):
        decoded.append((len(members), len(latents)))
        return decode(members, latents)

    monkeypatch.setattr(inner, "decode_futures_for_members", track_decode)
    request = {_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "decode_futures": True}
    with pytest.raises(ValueError, match="non-finite"):
        policy.infer({**request, "observations": [make_obs(), make_obs()]})
    assert not decoded
    reply = policy.infer({**request, "observations": [make_obs()]})
    assert np.isfinite(reply["values"]).all()
    assert np.isfinite(reply["candidate_actions"]).all()
    assert decoded == [(1, 1)]


@pytest.mark.parametrize("jpeg", [False, True])
def test_padded_batch_decodes_only_requested_futures_in_request_order(jpeg):
    inner = make_policy(make_norm_stats(), model=DummyBatchedCachedJointModel())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=2, batch_observations=4)
    observations = [make_obs(), make_obs()]
    for obs, intensity in zip(observations, (0, 128), strict=True):
        for key in ("observation/image", "observation/image_right", "observation/wrist_image"):
            obs[key].fill(intensity)
    options = {_interactive.FUTURES_DOWNSCALE_KEY: 2}
    if jpeg:
        options[_interactive.FRAME_ENCODING_KEY] = _interactive.JPEG
    request = {
        _interactive.MODE_KEY: _interactive.GENERATE_BATCH,
        "observations": observations,
        "decode_futures": True,
        **options,
    }
    decoded = policy.infer(request)
    reversed_reply = policy.infer({**request, "observations": observations[::-1]})
    if jpeg:
        assert reversed_reply["futures_jpeg"] == decoded["futures_jpeg"][::-1]
        frames = np.stack([_interactive.decode_candidate_futures_jpeg(item) for item in decoded["futures_jpeg"]])
    else:
        np.testing.assert_array_equal(reversed_reply["futures"], decoded["futures"][::-1])
        frames = decoded["futures"]
    assert frames.shape[:2] == (2, 2)
    assert frames.shape[-3:] == (2, 2, 3)
    assert not np.array_equal(frames[0], frames[1])
    actions_only = policy.infer({**request, "decode_futures": False})
    assert "futures" not in actions_only
    assert "futures_jpeg" not in actions_only
    np.testing.assert_array_equal(actions_only["candidate_actions"], decoded["candidate_actions"])


def test_generate_batch_refuses_a_request_that_asks_it_to_choose():
    policy = _interactive.InteractiveMotPolicy(
        make_policy(make_norm_stats(), model=DummyBatchedCachedJointModel()), num_candidates=2
    )

    with pytest.raises(ValueError, match="commits nothing"):
        policy.infer(
            {
                _interactive.MODE_KEY: _interactive.GENERATE_BATCH,
                "observations": [make_obs()],
                _interactive.CHOOSE_BEST_KEY: True,
            }
        )


def test_generate_batch_refuses_a_request_that_asks_for_no_values():
    policy = _interactive.InteractiveMotPolicy(
        make_policy(make_norm_stats(), model=DummyBatchedCachedJointModel()), num_candidates=2
    )

    with pytest.raises(ValueError, match="compute_values=False"):
        policy.infer(
            {
                _interactive.MODE_KEY: _interactive.GENERATE_BATCH,
                "observations": [make_obs()],
                _interactive.COMPUTE_VALUES_KEY: False,
            }
        )


def test_generate_batch_without_a_value_head_replies_the_chunks_with_no_values():
    inner = make_policy(make_norm_stats(), model=DummyBatchedCachedFlowModel())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=2, batch_observations=4)
    observations = [make_obs() for _ in range(3)]

    reply = policy.infer({_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "observations": observations})

    assert reply["values"] is None
    assert reply["candidate_actions"].shape[:2] == (3, 2)
    assert {"prepare_ms", "video_generation_ms", "action_generation_ms"} <= reply["policy_timing"].keys()
    assert _interactive.LATENT_PROMPT_ECHOES_KEY not in reply
    # Each observation's chunks are the ones its own cache rows sample, whatever the padding of the round.
    prepared = inner.prepare_observations(observations)
    latents = inner.generate_candidate_futures_for_all(prepared, 2)
    expected_outputs, _ = inner.sample_candidate_actions_for_all(prepared, latents)
    expected_actions = np.stack(
        [np.stack([candidate["actions"] for candidate in candidates]) for candidates in expected_outputs]
    )
    np.testing.assert_allclose(reply["candidate_actions"], expected_actions, rtol=1e-5, atol=1e-5)


def test_jpeg_frame_encoding_replaces_the_pixel_arrays_in_the_reply():
    policy, _inner = _make_interactive(num_candidates=2)
    obs = _generate_obs()
    raw = policy.infer(obs)
    encoded = policy.infer({**obs, _interactive.FRAME_ENCODING_KEY: _interactive.JPEG})

    assert "futures" not in encoded
    assert "observation_frames" not in encoded
    assert [len(frames) for frames in encoded["futures_jpeg"]] == [raw["futures"].shape[1]] * 2
    assert all(isinstance(data, bytes) for frames in encoded["futures_jpeg"] for data in frames)
    assert encoded["policy_timing"]["frame_encode_ms"] >= 0.0
    futures = _interactive.decode_candidate_futures_jpeg(encoded["futures_jpeg"])
    assert futures.shape == raw["futures"].shape
    assert futures.dtype == np.uint8
    observation_frames = _interactive.decode_frames_jpeg(encoded["observation_frames_jpeg"])
    assert observation_frames.shape == raw["observation_frames"].shape
    # Both requests condition on the same frames, so the server's encoding is exactly the codec applied
    # to the raw reply's frames (the dummy's frames are noise, so a pixel tolerance would say little).
    np.testing.assert_array_equal(
        observation_frames,
        _interactive.decode_frames_jpeg(_interactive.encode_frames_jpeg(raw["observation_frames"])),
    )


def test_jpeg_frame_encoding_applies_to_deferred_futures_too():
    policy, _inner = _make_interactive(num_candidates=2)
    generated = policy.infer(_generate_obs(decode_futures=False))
    assert "futures" not in generated
    assert "futures_jpeg" not in generated

    reply = policy.infer(
        {
            _interactive.MODE_KEY: _interactive.FUTURES,
            "session_id": generated["session_id"],
            _interactive.FRAME_ENCODING_KEY: _interactive.JPEG,
        }
    )
    assert "futures" not in reply
    futures = _interactive.decode_candidate_futures_jpeg(reply["futures_jpeg"])
    assert futures.shape[0] == 2
    assert reply["policy_timing"]["video_decode_ms"] > 0


def test_unknown_frame_encoding_is_refused():
    policy, _inner = _make_interactive(num_candidates=1)
    with pytest.raises(ValueError, match="frame_encoding"):
        policy.infer(_generate_obs(**{_interactive.FRAME_ENCODING_KEY: "png"}))


def test_jpeg_codec_round_trips_shapes_and_content():
    rng = np.random.default_rng(0)
    smooth = np.linspace(0, 255, 4 * 8 * 8 * 3, dtype=np.float32).reshape(4, 8, 8, 3).astype(np.uint8)
    futures = np.stack([smooth, np.flip(smooth, axis=1)])
    decoded = _interactive.decode_candidate_futures_jpeg(_interactive.encode_candidate_futures_jpeg(futures))
    assert decoded.shape == futures.shape
    assert np.abs(decoded.astype(np.int16) - futures.astype(np.int16)).mean() < 6.0
    with pytest.raises(ValueError, match="frame counts"):
        _interactive.decode_candidate_futures_jpeg([[b"x"], [b"x", b"y"]])
    with pytest.raises(ValueError, match="shape"):
        _interactive.encode_frames_jpeg(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8))


def test_downscale_frames_area_averages_each_block():
    frames = np.zeros((2, 4, 6, 3), dtype=np.uint8)
    frames[0, :2, :2] = 200  # one full 2x2 block
    frames[0, 2, 2] = 100  # a quarter of another block
    scaled = _interactive.downscale_frames(frames, 2)
    assert scaled.shape == (2, 2, 3, 3)
    assert scaled[0, 0, 0].tolist() == [200, 200, 200]
    assert scaled[0, 1, 1].tolist() == [25, 25, 25]
    np.testing.assert_array_equal(_interactive.downscale_frames(frames, 1), frames)


def test_downscale_rejects_factors_that_do_not_divide_the_frame():
    with pytest.raises(ValueError, match="do not divide"):
        _interactive.downscale_frames(np.zeros((1, 5, 6, 3), dtype=np.uint8), 2)


# =============================================================================
# The echo of the prompts a server built, in every kind of reply
# =============================================================================


def _make_echoing_interactive(**kwargs) -> _interactive.InteractiveMotPolicy:
    """An interactive policy over a model that reads per-latent prompts (a candidate batch repeats every row)."""
    model = DummyJointModel(expert_video_conditioning="dataset_t0")
    model.config.num_latent_text_slots = NUM_LATENT_TEXT_SLOTS
    return _interactive.InteractiveMotPolicy(make_echoing_policy(model), **kwargs)


_EXPECTED_ECHO = {
    "experts_prompt": "pick up the cheese",
    "latent_slots": [0, 0, 0, 0, 0, 1, 1],
    "overflow_latents": [],
}


def test_the_echo_is_in_the_generate_the_choose_and_the_futures_replies():
    policy = _make_echoing_interactive(num_candidates=2)

    generated = policy.infer(_generate_obs(decode_futures=False))
    chosen = policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": generated["session_id"], "candidate_index": 0}
    )
    futures = policy.infer({_interactive.MODE_KEY: _interactive.FUTURES, "session_id": generated["session_id"]})

    assert generated["latent_prompt_echo"] == _EXPECTED_ECHO
    assert chosen["latent_prompt_echo"] == _EXPECTED_ECHO
    assert futures["latent_prompt_echo"] == _EXPECTED_ECHO


def test_the_echo_is_in_the_reply_of_a_request_served_without_an_interactive_mode():
    policy = _make_echoing_interactive()

    assert policy.infer(make_obs())["latent_prompt_echo"] == _EXPECTED_ECHO


def test_replies_to_requests_without_an_echo_carry_none():
    policy, _inner = _make_interactive(num_candidates=2)

    generated = policy.infer(_generate_obs(decode_futures=False))
    chosen = policy.infer(
        {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": generated["session_id"], "candidate_index": 0}
    )

    assert "latent_prompt_echo" not in generated
    assert "latent_prompt_echo" not in chosen


def test_a_batched_round_carries_the_echo_of_each_requested_observation():
    model = DummyBatchedCachedJointModel()
    inner = make_prompt_policy(model, FakeTextEmbeddingLookup(), FakePromptEcho())
    policy = _interactive.InteractiveMotPolicy(inner, num_candidates=2, batch_observations=4)
    observations = [{**make_obs(), "prompt": f"prompt {index}"} for index in range(3)]

    reply = policy.infer({_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "observations": observations})

    assert [echo["experts_prompt"] for echo in reply[_interactive.LATENT_PROMPT_ECHOES_KEY]] == [
        "prompt 0",
        "prompt 1",
        "prompt 2",
    ]


# =============================================================================
# A request uses the server's prompt schedule or the prompts a client packed, never the other path's
# =============================================================================


def _make_schedule_interactive(**kwargs) -> tuple[_interactive.InteractiveMotPolicy, object]:
    """An interactive policy over a server that builds each latent's prompt from the request's prompt schedule."""
    model = DummyJointModel(expert_video_conditioning="dataset_t0")
    model.config.num_latent_text_slots = NUM_LATENT_TEXT_SLOTS
    inner = make_schedule_policy(model)
    return _interactive.InteractiveMotPolicy(inner, **kwargs), inner


def _forbid_preparing_observations(monkeypatch, inner) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("The request must be refused before any observation is prepared.")

    monkeypatch.setattr(inner, "prepare_observation", refuse)
    monkeypatch.setattr(inner, "prepare_observations", refuse)


def test_generate_serves_a_prompt_schedule_on_a_server_that_builds_prompts_from_one():
    policy, _inner = _make_schedule_interactive(num_candidates=2)

    reply = policy.infer(
        _generate_obs(prompt_schedule=PROMPT_SCHEDULE, decode_futures=False, return_observation_frames=False)
    )

    assert reply["candidate_actions"].shape[0] == 2


def test_generate_refuses_an_expert_prompt_on_a_schedule_server_before_preparing_anything(monkeypatch):
    policy, inner = _make_schedule_interactive(num_candidates=2)
    _forbid_preparing_observations(monkeypatch, inner)
    expert_prompt = {"text_embeddings": np.ones((4, 8), np.float32), "text_embeddings_mask": np.ones(4, bool)}

    with pytest.raises(ValueError, match=r"reads no prompts a client packed.*\['expert_prompt'\]"):
        policy.infer(_generate_obs(**{_interactive.EXPERT_PROMPT_KEY: expert_prompt}))


def test_generate_refuses_a_prompt_schedule_on_a_packed_prompt_server_before_preparing_anything(monkeypatch):
    policy, inner = _make_interactive(num_candidates=2)
    _forbid_preparing_observations(monkeypatch, inner)

    with pytest.raises(ValueError, match="which it would drop unread"):
        policy.infer(_generate_obs(prompt_schedule=PROMPT_SCHEDULE))


@pytest.mark.parametrize(
    ("make_policy", "incompatible_member", "message"),
    [
        (
            _make_schedule_interactive,
            {"text_embeddings": np.ones((8, 32), np.float32)},
            r"reads no prompts a client packed.*\['text_embeddings'\]",
        ),
        (_make_interactive, {"prompt_schedule": PROMPT_SCHEDULE}, "which it would drop unread"),
    ],
    ids=["server_that_builds_prompts_from_a_schedule", "server_that_reads_packed_prompts"],
)
def test_generate_batch_refuses_a_member_that_mixes_the_prompt_paths(make_policy, incompatible_member, message):
    policy, _inner = make_policy(num_candidates=1)
    observations = [make_obs(), {**make_obs(), **incompatible_member}]

    with pytest.raises(ValueError, match=message):
        policy.infer({_interactive.MODE_KEY: _interactive.GENERATE_BATCH, "observations": observations})
