"""Verify the exported trial through the same alignment and JPEG reader as the planner console."""

import base64
import datetime as dt
import io
import json

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import pytest

from apps.planner_harness.console import replay
from apps.planner_harness.console import sources
from optimist.inference.recording import ReplayRecorder

_STATE = np.array([0.25, 0, 0.12, 0, 0, 0, 1, 0.7] * 2, dtype=np.float32)


def _submit(recorder, plan_id, timestamp, valid_until, *, chosen=1, ranked=True):
    recorder(
        plan_id=plan_id,
        timestamp=timestamp,
        valid_until=valid_until,
        request={"prompt": "Now: Lift the cloth.", "observation/state": _STATE},
        prediction={
            "actions": np.full((90, 20), 0.9, np.float32),
            "candidate_index": chosen,
            "scores": np.array([0.1, 0.5, 0.5, 0.3], np.float32) if ranked else None,
            "future": np.broadcast_to(np.array([240, 12, 5], np.uint8), (32, 192, 768, 3)),
        },
    )


def _observe(recorder, timestamp, *, missing=False):
    frame = np.broadcast_to(np.array([5, 12, 240], np.uint8), (360, 640, 3))
    images = dict.fromkeys(("top", "left_wrist", "right_wrist"), frame)
    recorder.observe(timestamp=timestamp, state=_STATE, images_rgb=None if missing else images)


def _pixels(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        return np.asarray(image)[0, 0]


def test_run_watch_lists_and_decodes_a_completed_offline_episode(tmp_path):
    watch = sources.RunWatch(tmp_path, sources.RigFiles("local"))
    name = "short-replay"
    with ReplayRecorder(tmp_path / name, synthetic=True) as recorder:
        _observe(recorder, 0.0)
        _submit(recorder, 0, 1.5, 3.0, chosen=0, ranked=False)
        _observe(recorder, 1.5)
        _observe(recorder, 1.6)
        _observe(recorder, 1.7, missing=True)
        assert watch.runs() == []

    [run] = watch.runs()
    assert run["name"] == name
    assert run["mode"] == "replay"
    assert "synthetic" in run["instruction"]
    assert dt.datetime.fromisoformat(run["started"]).tzinfo is not None
    snapshot = watch.snapshot(name)
    assert snapshot["run"]["mode"] == "replay"
    assert snapshot["moves"] == []
    assert snapshot["episodes"] == [{"index": 1, "start": 0.0, "end": 1.7, "last_chunk": None}]
    [plan] = watch.debug(name, episode=1)["plans"]
    assert (plan["plan_id"], plan["chosen"], plan["num_candidates"]) == (0, 0, 1)
    assert plan["prompt"] == "Now: Lift the cloth."
    assert "session_id" not in plan
    first, gap = watch.debug(name, episode=1, plan_id=plan["plan_id"])["frames"]
    assert first["capture_time_s"] == 1.6
    np.testing.assert_allclose(_pixels(first["imagined"]), [240, 12, 5], atol=10)
    np.testing.assert_allclose(_pixels(first["actual"]), [5, 12, 240], atol=10)
    assert gap["actual"] is None
    assert gap["imagined"]
    assert gap["note"]


def test_rejects_directory_name_inaccessible_to_watch(tmp_path):
    with pytest.raises(ValueError, match="trial name"):
        ReplayRecorder(tmp_path / "name with spaces", synthetic=True)


def test_console_replay_keeps_measurements_separate_and_stops_at_replan_and_expiry(tmp_path):
    root = tmp_path / "replay"
    with ReplayRecorder(root, synthetic=False, calibration_id="fixed", calibration_sha256="a" * 64) as recorder:
        _observe(recorder, 0.0)
        _submit(recorder, 0, 1.5, 2.5)
        _observe(recorder, 1.5)
        _observe(recorder, 1.6)
        _observe(recorder, 1.7, missing=True)
        _submit(recorder, 1, 1.75, 1.95)
        _observe(recorder, 1.75)
        _observe(recorder, 1.85)
        _observe(recorder, 1.95)
        _observe(recorder, 2.05)
    rollout = root / "rig"
    assert json.loads((root / "run.json").read_text())["rig_rollout"] == str(rollout)
    meta = json.loads((rollout / "episodes/episode_001/episode.json").read_text())
    assert meta["end_wall_s"] == 2.05
    trial = json.loads((rollout / "rollout_replay.json").read_text())
    assert trial["calibration_sha256"] == "a" * 64
    assert [event["valid_until"] for event in trial["events"]] == [2.5, 1.95]
    ticks = rollout / "rollout_replay_ticks.npz"
    with np.load(ticks, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["plan_id"], [-1, 0, 0, 0, 1, 1, -1, -1])
        assert (arrays["state"] == _STATE).all()
        assert np.isnan(arrays["commanded"]).all()
    requests = (rollout / "rollout_replay_requests.json").read_bytes()
    np.testing.assert_allclose(json.loads(requests)[0]["candidate_values"], [0.1, 0.5, 0.5, 0.3])
    plans = replay.timeline(ticks.read_bytes(), requests, b"", 1, trial=trial)
    assert [plan["chosen"] for plan in plans] == [1, 1]
    assert [len(plan["frames"]) for plan in plans] == [2, 1]
    assert plans[0]["frames"][0]["capture_time_s"] == 1.6
    archive = (rollout / "rollout_replay_candidates/req_0000_r0.npz").read_bytes()
    video = imageio.get_reader(str(rollout / "rollout_replay.mp4"))
    try:
        frames = dict(enumerate(video))
    finally:
        video.close()
    first, gap = replay.pairs(plans[0], archive, frames, trial=trial)
    np.testing.assert_allclose(_pixels(first["imagined"]), [240, 12, 5], atol=10)
    np.testing.assert_allclose(_pixels(first["actual"]), [5, 12, 240], atol=10)
    assert gap["actual"] is None
    assert gap["imagined"]
    assert gap["note"]


def test_wrong_choice_does_not_publish_a_trial(tmp_path):
    root = tmp_path / "replay"
    with pytest.raises(ValueError, match="Candidate index"), ReplayRecorder(root, synthetic=True) as recorder:
        _submit(recorder, 0, 2, 3, chosen=2)
    assert not (root / "run.json").exists()


def test_prediction_must_match_the_source_tick(tmp_path):
    root = tmp_path / "replay"
    with ReplayRecorder(root, synthetic=True) as recorder:
        _submit(recorder, 0, 2, 3)
        with pytest.raises(ValueError, match="source observation"):
            _observe(recorder, 2.1)
        _observe(recorder, 2.0)
    with np.load(root / "rig/rollout_replay_ticks.npz") as ticks:
        np.testing.assert_array_equal(ticks["observation_time_s"], [2.0])
