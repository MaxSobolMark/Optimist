"""Tests for the server-side MoT diagnostic dump wrapper (`DumpingMotPolicy`)."""

import json

import numpy as np

from optimist.policies import mot_dump as _mot_dump
from optimist.policies import mot_policy as _mot_policy

_ACTION_HORIZON = 4
_ACTION_DIM = 12
_STATE_DIM = 16


class _FakeInnerPolicy:
    """Stands in for a `MotPolicy`: `infer_with_diagnostics` returns synthetic diagnostics whose
    values encode the call index, so a test can tell which call produced which dump.
    """

    def __init__(self, *, include_state: bool = True):
        self._include_state = include_state
        self.calls: list[dict] = []
        self.diagnostics_returned: list[_mot_policy.MotPolicyDiagnostics] = []
        self.reset_calls = 0

    @property
    def metadata(self) -> dict:
        return {"fake": True}

    def reset(self) -> None:
        self.reset_calls += 1

    def infer_with_diagnostics(self, obs: dict, *, decode_future: bool) -> _mot_policy.MotPolicyDiagnostics:
        assert decode_future is False, "DumpingMotPolicy must never request a decoded future (off the hot path)."
        self.calls.append(obs)
        index = len(self.calls) - 1
        diagnostics = _mot_policy.MotPolicyDiagnostics(
            selected_actions=np.full((_ACTION_HORIZON, _ACTION_DIM), float(index), dtype=np.float32),
            candidate_actions=np.zeros((1, _ACTION_HORIZON, _ACTION_DIM), dtype=np.float32),
            model_candidate_actions=np.zeros((1, _ACTION_HORIZON, _ACTION_DIM), dtype=np.float32),
            selected_index=0,
            q_values=None,
            future_video_latents=np.full((3, 4, 4, 4), float(index), dtype=np.float32),
            future_video=None,
            policy_timing={"infer_ms": float(index)},
            transformed_state=(np.full((_STATE_DIM,), float(index), dtype=np.float32) if self._include_state else None),
            observation_video=np.full((3, 1, 8, 8), float(index) / 10.0, dtype=np.float32),
        )
        self.diagnostics_returned.append(diagnostics)
        return diagnostics


def _make_obs(prompt: str = "do the thing") -> dict:
    return {"prompt": prompt}


def _expected_mot_policy_outputs(diagnostics: _mot_policy.MotPolicyDiagnostics) -> dict:
    """What `MotPolicy.infer` builds from `diagnostics`, spelled out independently of
    `outputs_from_diagnostics` so this test does not just re-check its own implementation."""
    outputs = {
        "actions": np.array(diagnostics.selected_actions, copy=True),
        "policy_timing": dict(diagnostics.policy_timing),
    }
    if diagnostics.transformed_state is not None:
        outputs["state"] = np.array(diagnostics.transformed_state, copy=True)
    return outputs


def test_infer_reset_and_metadata_match_the_inner_policy(tmp_path):
    inner = _FakeInnerPolicy()
    dumping = _mot_dump.DumpingMotPolicy(inner, dump_dir=tmp_path / "dump")

    outputs = dumping.infer(_make_obs("prompt zero"))
    dumping.reset()
    dumping.close()

    expected = _expected_mot_policy_outputs(inner.diagnostics_returned[0])
    assert set(outputs) == set(expected)
    np.testing.assert_array_equal(outputs["actions"], expected["actions"])
    assert outputs["policy_timing"] == expected["policy_timing"]
    np.testing.assert_array_equal(outputs["state"], expected["state"])
    assert dumping.metadata == {"fake": True}
    assert inner.reset_calls == 1


def test_dump_files_and_manifest_have_expected_keys_shapes_dtypes(tmp_path):
    inner = _FakeInnerPolicy()
    dump_dir = tmp_path / "dump"
    dumping = _mot_dump.DumpingMotPolicy(inner, dump_dir)

    dumping.infer(_make_obs("prompt zero"))
    dumping.infer(_make_obs("prompt one"))
    dumping.close()

    files = sorted(dump_dir.glob("request_*.npz"))
    assert [f.name for f in files] == ["request_00000.npz", "request_00001.npz"]

    with np.load(files[0], allow_pickle=False) as data:
        assert set(data.files) == {
            "future_video_latents",
            "observation_video",
            "state",
            "actions",
            "prompt",
            "wall_time_recv",
            "policy_timing",
            "request_index",
        }
        assert data["future_video_latents"].dtype == np.float32
        assert data["future_video_latents"].shape == (3, 4, 4, 4)
        np.testing.assert_array_equal(data["future_video_latents"], np.zeros((3, 4, 4, 4), dtype=np.float32))

        assert data["observation_video"].dtype == np.float32
        assert data["observation_video"].shape == (3, 1, 8, 8)

        assert data["state"].dtype == np.float32
        assert data["state"].shape == (_STATE_DIM,)
        np.testing.assert_array_equal(data["state"], np.zeros((_STATE_DIM,), dtype=np.float32))

        assert data["actions"].dtype == np.float32
        assert data["actions"].shape == (_ACTION_HORIZON, _ACTION_DIM)

        assert data["prompt"].ndim == 0
        assert data["prompt"].dtype.kind == "U"
        assert str(data["prompt"]) == "prompt zero"

        assert np.asarray(data["wall_time_recv"]).dtype == np.float64
        assert float(data["wall_time_recv"]) > 0.0

        policy_timing = json.loads(str(data["policy_timing"]))
        assert policy_timing == {"infer_ms": 0.0}

        assert int(data["request_index"]) == 0

    with np.load(files[1], allow_pickle=False) as data:
        assert int(data["request_index"]) == 1
        assert str(data["prompt"]) == "prompt one"
        np.testing.assert_array_equal(data["future_video_latents"], np.ones((3, 4, 4, 4), dtype=np.float32))

    manifest_lines = (dump_dir / "manifest.jsonl").read_text().splitlines()
    assert len(manifest_lines) == 2
    first, second = (json.loads(line) for line in manifest_lines)
    assert first == {
        "request_index": 0,
        "wall_time_recv": first["wall_time_recv"],
        "prompt": "prompt zero",
        "file": "request_00000.npz",
    }
    assert second["request_index"] == 1
    assert second["prompt"] == "prompt one"
    assert second["file"] == "request_00001.npz"


def test_resumes_request_index_from_existing_dump_dir(tmp_path):
    """A server restarted into a `dump_dir` that already holds requests (e.g. the same `DUMP_DIR`
    reused later the same day) must continue numbering after the highest existing index, rather
    than restarting at 0 and clobbering `request_00000.npz`."""
    dump_dir = tmp_path / "dump"
    dump_dir.mkdir()
    np.savez(dump_dir / "request_00000.npz", request_index=np.int64(0))
    np.savez(dump_dir / "request_00003.npz", request_index=np.int64(3))

    inner = _FakeInnerPolicy()
    dumping = _mot_dump.DumpingMotPolicy(inner, dump_dir)
    assert dumping._next_request_index == 4

    dumping.infer(_make_obs())
    dumping.close()

    assert (dump_dir / "request_00004.npz").exists()
    # Pre-existing files untouched.
    with np.load(dump_dir / "request_00000.npz") as data:
        assert int(data["request_index"]) == 0


def test_missing_transformed_state_dumped_as_nan16(tmp_path):
    inner = _FakeInnerPolicy(include_state=False)
    dump_dir = tmp_path / "dump"
    dumping = _mot_dump.DumpingMotPolicy(inner, dump_dir)

    outputs = dumping.infer(_make_obs())
    dumping.close()

    assert "state" not in outputs

    with np.load(dump_dir / "request_00000.npz") as data:
        assert data["state"].shape == (_STATE_DIM,)
        assert data["state"].dtype == np.float32
        assert np.all(np.isnan(data["state"]))


def test_write_failure_does_not_break_infer_and_still_returns_actions(tmp_path):
    inner = _FakeInnerPolicy()
    dump_dir = tmp_path / "dump"
    dumping = _mot_dump.DumpingMotPolicy(inner, dump_dir)
    # Owner-writable dir with the write bit removed: the writer thread cannot create the .npz,
    # but this must not surface as an exception from infer() or close().
    dump_dir.chmod(0o500)
    try:
        outputs = dumping.infer(_make_obs())
        dumping.close()
    finally:
        dump_dir.chmod(0o700)

    assert outputs["actions"].shape == (_ACTION_HORIZON, _ACTION_DIM)
    np.testing.assert_array_equal(outputs["actions"], np.zeros((_ACTION_HORIZON, _ACTION_DIM), dtype=np.float32))
    assert list(dump_dir.glob("request_*.npz")) == []
    assert not (dump_dir / "manifest.jsonl").exists()


def test_close_drains_queue_and_requests_are_numbered_in_order(tmp_path):
    """`close()` must block until every previously queued record has actually been written, and
    request indices count up from 0 in call order."""
    inner = _FakeInnerPolicy()
    dump_dir = tmp_path / "dump"
    dumping = _mot_dump.DumpingMotPolicy(inner, dump_dir)

    for _ in range(8):
        dumping.infer(_make_obs())
    dumping.close()

    files = sorted(dump_dir.glob("request_*.npz"))
    assert len(files) == 8
    indices = []
    for path in files:
        with np.load(path) as data:
            indices.append(int(data["request_index"]))
    assert indices == list(range(8))
    assert len((dump_dir / "manifest.jsonl").read_text().splitlines()) == 8


def test_history_dump_round_trips_the_live_decoder_conditioning(tmp_path):
    from optimist.policies import mot_policy_testing as fixtures

    inner = fixtures.make_history_policy()
    observation = fixtures.make_obs()
    prepared = inner.prepare_observation(observation)
    dumping = _mot_dump.DumpingMotPolicy(inner, tmp_path)
    dumping.infer(observation)
    dumping.close()
    with np.load(tmp_path / "request_00000.npz", allow_pickle=False) as data:
        record = dict(data)
    conditioning_video = np.concatenate([record["observation_history_video"], record["observation_video"]], axis=1)
    np.testing.assert_array_equal(record["observation_video"], prepared.observation_video)
    np.testing.assert_array_equal(conditioning_video, prepared.generation_observation.observation_video[0])
    decoded = inner.decode_future_latents(record["future_video_latents"], conditioning_video)
    live = inner.decode_future(prepared, record["future_video_latents"][None])
    np.testing.assert_array_equal(decoded, live)
    assert len(decoded) == 4
