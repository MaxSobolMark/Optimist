"""Offline alignment of recorded rig ticks and the executed candidate's prediction frames."""

import base64
import io
import json

import numpy as np
from PIL import Image
import pytest

from apps.planner_harness.console import replay


def _npz(**fields) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **fields)
    return buffer.getvalue()


def _request(plan_id=7, **fields):
    return {
        "episode": 2,
        "request_id": plan_id,
        "accepted": True,
        "target_rate_hz": 30,
        "prompt": "move",
        "num_candidates": 2,
        "chosen_index": 1,
        "session_id": "trial",
        "observation_time_s": 55.0,
        **fields,
    }


def _plans(times, *, requests=None, chunks=(), trial=None, **columns):
    n = len(times)
    fields = {
        "episode": [2] * n,
        "plan_id": [7] * n,
        "run_state": [1] * n,
        "observation_time_s": 60.0 + np.arange(n) / 30,
        "plan_time_s": np.array(times, np.float32),
        "video_frame_index": np.arange(n) + 15,
        **columns,
    }
    return replay.timeline(
        _npz(**fields),
        json.dumps(requests if requests is not None else [_request()]).encode(),
        b"\n".join(json.dumps(chunk).encode() for chunk in chunks),
        2,
        trial=trial,
    )


def test_replay_starts_after_observation_and_ends_at_last_target_despite_settling():
    times = np.arange(180) / 50
    (plan,) = _plans(times, chunks=[{"rig_request": 7, "executed_steps": 45, "moved_s": 1.467}])
    assert plan["plan_id"] == 7
    assert plan["chosen"] == 1
    assert plan["prompt"] == "move"
    assert plan["end_s"] == pytest.approx(44 / 30)
    assert [p["index"] for p in plan["frames"]] == list(range(15))
    first = plan["frames"][0]
    assert first["time_s"] == 3 / 32
    assert first["video"] == 20
    assert first["capture_time_s"] == pytest.approx(60 + 5 / 30)
    assert first["skew_s"] == pytest.approx(0.10 - 3 / 32)
    json.dumps(plan, allow_nan=False)


def test_replay_preserves_skipped_prefix_and_stops_before_takeover_or_pause():
    plans = _plans(
        [0, 0.09, 0.19, 0.45, 0.47, 0.57, 0.65, 0.76, 0.84, 0.95],
        plan_id=[7, 7, 7, 9, 9, 9, 9, 9, 9, 9],
        run_state=[1, 1, 1, 1, 1, 1, 2, 1, 1, 1],
        video_frame_index=[10, 11, 12, -1, 14, 15, -1, 17, 18, 19],
        requests=[_request(9), _request(7)],
        chunks=[{"rig_request": 9, "executed_steps": 18, "moved_s": 0.567}, {"rig_request": 7, "planned_steps": 90}],
    )
    assert [p["plan_id"] for p in plans] == [7, 9]
    assert [(p["index"], p["video"]) for p in plans[0]["frames"]] == [(0, 11), (1, 12)]
    assert [(p["index"], p["video"]) for p in plans[1]["frames"]] == [(4, 14), (5, -1)]


def test_replay_requires_an_accepted_executed_optimist_plan_in_this_episode():
    requests = [
        _request(1, accepted=False),
        _request(2, dream=True),
        _request(3, episode=3),
        _request(4),
        _request(5),
        _request(6),
        _request(7, reject_reason="stale"),
    ]
    assert (
        _plans(
            [0, 0.1] * 9,
            plan_id=np.repeat([-2, -1, 1, 2, 3, 4, 5, 6, 7], 2),
            episode=np.repeat([2, 2, 2, 2, 2, 2, 2, 3, 2], 2),
            requests=requests,
            chunks=[{"rig_request": 4, "executed_steps": 0}, {"rig_request": 5, "rejection": "declined"}],
        )
        == []
    )


def test_gaps_are_not_filled_from_dropped_or_repeated_captures_or_a_stall_overshoot():
    (plan,) = _plans(
        [0, 0.094, 0.188, 0.85, 0.21, 0.375, 0.47],
        observation_time_s=[100.0, 100.1, 100.1000001, 101.0, 101.02, 101.2, 101.3],
        video_frame_index=[5, 6, 7, 8, 9, -1, 11],
    )
    frames = plan["frames"]
    assert [p["video"] for p in frames] == [6, 9, -1, -1, 11]
    assert frames[2]["skew_s"] is None
    assert frames[2]["note"]
    assert frames[3]["note"]


def test_trial_duration_fallback_and_stale_camera_at_takeover():
    (plan,) = _plans(
        [0, 0.094, 0.188, 0.28, 0.38],
        observation_time_s=[61.0, 61.0, 61.0, 61.1, 61.2],
        trial={"actions_per_chunk": 7, "action_rate_hz": 30},
        requests=[_request(target_rate_hz=None)],
    )
    assert [frame["video"] for frame in plan["frames"]] == [-1, -1]


def _jpeg(color, size=(768, 192)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG")
    return buffer.getvalue()


def _archive(frames=32, *, chosen=1, session="trial", truncate=False, size=(768, 192)):
    grid = [[_jpeg((255, 0, 0))] * frames, [_jpeg((0, i * 5, 0), size) for i in range(frames)]]
    data = b"".join(jpeg for candidate in grid for jpeg in candidate)
    return _npz(
        chosen_index=chosen,
        session_id=session,
        futures_jpeg_sizes=np.array([[len(jpeg) for jpeg in candidate] for candidate in grid], dtype=np.int64),
        futures_jpeg=np.frombuffer(data[:-1] if truncate else data, np.uint8),
    )


def _pixels(encoded):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))))


def test_pairs_selects_exact_archived_jpeg_and_crops_policy_roles_without_the_extra_camera():
    (plan,) = _plans([0.45, 0.47, 0.57])
    # At .47 s, index 4 of the second candidate. Only this MP4 frame survived.
    video = np.zeros((360, 4 * 640, 3), dtype=np.uint8)
    for i in range(3):
        video[:, i * 640 : i * 640 + 320, i] = 255
    video[:, 3 * 640 :] = 255
    trial = {
        "camera_crop_geometry": "tile_aspect",
        "request_format": {
            "composite_size": [192, 768],
            "tile_layout": "row",
            "camera_crop_windows": {role: [0, 0, 0.5, 2 / 3] for role in ("top", "left_wrist", "right_wrist")},
        },
    }
    matched, missing = replay.pairs(plan, _archive(), {16: video}, trial=trial)
    assert matched["note"] is None
    assert base64.b64decode(matched["imagined"]) == _jpeg((0, 20, 0))
    actual = _pixels(matched["actual"])
    assert actual.shape == (192, 768, 3)
    np.testing.assert_allclose(actual[96, [128, 384, 640]], 255 * np.eye(3), atol=3)
    assert missing["actual"] is None
    assert missing["note"]


@pytest.mark.parametrize("archive", [None, _archive(0)], ids=["absent", "empty"])
def test_no_forecast_does_not_hide_real_footage(archive):
    (plan,) = _plans([0, 0.10])
    (frame,) = replay.pairs(plan, archive, {16: np.zeros((360, 1920, 3), np.uint8)})
    assert frame["imagined"] is None
    assert frame["actual"]
    assert "future unavailable" in frame["note"]


@pytest.mark.parametrize(
    "kwargs", [{"frames": 31}, {"chosen": 0}, {"session": "other"}, {"truncate": True}, {"size": (32, 32)}]
)
def test_mismatched_or_corrupt_archive_is_never_paired(kwargs):
    (plan,) = _plans([0, 0.10])
    with pytest.raises(ValueError, match=r"candidate|session|JPEG"):
        replay.pairs(plan, _archive(**kwargs), {})
