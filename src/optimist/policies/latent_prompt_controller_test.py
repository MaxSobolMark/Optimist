"""Tests for the arm-motion and frame helpers and the Liquid decisions client."""

import io
import json
from typing import Any
import urllib.error

import numpy as np
from PIL import Image
import pytest

from optimist.policies import latent_prompt_controller as planner

# =============================================================================
# Arm motion and frames
# =============================================================================


def test_motion_summary_names_each_arms_motion() -> None:
    start = [planner.ArmState("left arm", (0.0, 0.0, 0.0), 1.0), planner.ArmState("right arm", (0.1, 0.0, 0.0), 1.0)]
    end = [planner.ArmState("left arm", (0.0, 0.0, 0.05), 0.5), planner.ArmState("right arm", (0.1, 0.0, 0.0), 1.0)]

    assert planner.motion_summary(start, end) == "left arm: moved 5 cm (5 cm up), gripper closed; right arm: still"


def test_encode_frame_lays_the_frames_side_by_side_at_the_tile_height() -> None:
    frames = [np.full((100, 200, 3), 255, np.uint8), np.zeros((50, 50, 3), np.uint8)]

    picture = Image.open(io.BytesIO(planner.encode_frame(frames, tile_height=60)))

    assert picture.size == (120 + 60, 60)
    assert np.asarray(picture)[:, :110].mean() > 240
    assert np.asarray(picture)[:, 130:].mean() < 15


# =============================================================================
# Liquid's decisions API
# =============================================================================


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body
        self.status = 200
        self.headers = {"Content-Type": "application/json"}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exception: Any) -> bool:
        return False


def _http_error(code: int, body: bytes = b'{"error": "slow down"}', **headers: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://liquid.test", code, "error", headers, io.BytesIO(body))


def _liquid(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, replies: list[Any], **kwargs: Any
) -> tuple[Any, list, list]:
    """A `LiquidDecisions` whose HTTP calls are answered by `replies` (an exception is raised); returns it, the
    requests made as `(request, timeout)` and the seconds slept."""
    key_file = tmp_path / "liquid_key"
    key_file.write_text("test-liquid-key\n")
    requests: list[tuple[Any, float]] = []
    sleeps: list[float] = []

    def urlopen(request: Any, timeout: float) -> _FakeResponse:
        requests.append((request, timeout))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(planner.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(planner.time, "sleep", sleeps.append)
    return planner.LiquidDecisions(api_key_file=str(key_file), **kwargs), requests, sleeps


_LIQUID_ANSWERS = {"q": {"choice": "a", "confidence": 0.9, "probabilities": {"a": 0.9, "b": 0.1}}}


def test_liquid_decisions_wait_out_a_rate_limit_and_record_the_call(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [
        _http_error(429, **{"Retry-After": "0.5"}),
        _http_error(429, **{"Retry-After": "1"}),
        _FakeResponse(json.dumps({"answers": _LIQUID_ANSWERS}).encode()),
    ]
    decisions, requests, sleeps = _liquid(tmp_path, monkeypatch, replies, timeout_s=7.0)
    payload = {"state": {"opening": "Open."}, "images": [planner._JPEG_DATA_URL + "AAAA"]}

    answers = decisions(payload, {"q": {"type": "choice"}})

    assert answers == _LIQUID_ANSWERS
    assert sleeps == [0.5, 1.0]
    assert [timeout for _, timeout in requests] == [7.0, 7.0, 7.0]
    request = requests[0][0]
    assert request.full_url == "https://api.liquid.ai/decisions/v1/systemone"
    assert request.get_header("Authorization") == "Bearer test-liquid-key"
    assert json.loads(request.data) == {"model": "d1.2-ultra", **payload, "questions": {"q": {"type": "choice"}}}
    (record,) = decisions.records
    assert record["response_headers"] == {"Content-Type": "application/json"}
    assert record["endpoint"] == request.full_url
    assert (record["http_status"], record["rate_limited"], record["request_bytes"]) == (200, 2, len(request.data))
    assert "error" not in record
    assert record["seconds"] >= 0
    assert "test-liquid-key" not in json.dumps(record)


def test_liquid_decisions_stop_after_the_rate_limit_attempts(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [_http_error(429, **{"Retry-After": "2"}) for _ in range(3)]
    decisions, requests, sleeps = _liquid(tmp_path, monkeypatch, replies, rate_limit_attempts=3)

    with pytest.raises(RuntimeError, match="still rate limited after 3 attempts"):
        decisions({}, {})

    assert (len(requests), sleeps) == (3, [2.0, 2.0, 2.0])
    assert decisions.records[0]["error"] == "rate limited"


def test_a_rate_limit_without_a_retry_after_waits_two_seconds(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [_http_error(429), _FakeResponse(json.dumps({"answers": _LIQUID_ANSWERS}).encode())]
    decisions, _, sleeps = _liquid(tmp_path, monkeypatch, replies)

    assert decisions({}, {}) == _LIQUID_ANSWERS
    assert sleeps == [2.0]


@pytest.mark.parametrize(
    "error",
    [_http_error(500), _http_error(429, b'{"error": "model_unavailable"}', **{"Retry-After": "1"})],
)
def test_liquid_decisions_do_not_retry_other_failures(
    error: urllib.error.HTTPError, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    decisions, requests, sleeps = _liquid(tmp_path, monkeypatch, [error])

    with pytest.raises(RuntimeError, match=f"HTTP {error.code}"):
        decisions({}, {})

    assert (len(requests), sleeps) == (1, [])
    assert decisions.records[0]["error"] == f"HTTP {error.code}"


def test_liquid_decisions_need_a_key_file_that_holds_a_key(tmp_path: Any) -> None:
    with pytest.raises(FileNotFoundError, match="No Liquid API key"):
        planner.LiquidDecisions(api_key_file=str(tmp_path / "missing"))({}, {})
    empty = tmp_path / "empty"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="is empty"):
        planner.LiquidDecisions(api_key_file=str(empty))({}, {})


def test_a_gate_picture_over_liquids_patch_budget_is_refused() -> None:
    wide = io.BytesIO()
    Image.new("RGB", (6000, 2000)).save(wide, "JPEG")

    with pytest.raises(ValueError, match="patches"):
        planner.liquid_gate_payload("Fold the T-shirt.", wide.getvalue())
