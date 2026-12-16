"""What the rig client's planner side sends a VLM about the robot, and Liquid's decisions API.

`ArmState` and `motion_summary` describe how the arms moved between two observations; `encode_frame` lays camera frames
side by side as one JPEG. `LiquidDecisions` calls Liquid's System One decisions API, and `liquid_gate_payload` builds
the request a Liquid check of the current frame sends (`apps/planner_harness/rig_client/link.py`).
"""

import base64
from collections.abc import Sequence
import dataclasses
import io
import json
import math
import pathlib
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

# =============================================================================
# Arm motion and frames
# =============================================================================


@dataclasses.dataclass(frozen=True)
class ArmState:
    """One arm's gripper position (meters, in a frame whose z axis points up) and gripper opening (1 = open)."""

    name: str
    position_m: tuple[float, float, float]
    gripper_opening: float


def motion_summary(
    start: Sequence[ArmState], end: Sequence[ArmState], *, still_m: float = 0.015, gripper_change: float = 0.15
) -> str:
    """One line on how each arm moved between two states: distance, vertical motion and gripper change."""
    parts = []
    for before, after in zip(start, end, strict=True):
        delta = np.asarray(after.position_m) - np.asarray(before.position_m)
        distance = float(np.linalg.norm(delta))
        words = []
        if distance >= still_m:
            move = f"moved {100 * distance:.0f} cm"
            if abs(delta[2]) >= still_m:
                move += f" ({100 * abs(delta[2]):.0f} cm {'up' if delta[2] > 0 else 'down'})"
            words.append(move)
        opening_change = after.gripper_opening - before.gripper_opening
        if opening_change <= -gripper_change:
            words.append("gripper closed")
        elif opening_change >= gripper_change:
            words.append("gripper opened")
        parts.append(f"{before.name}: {', '.join(words) if words else 'still'}")
    return "; ".join(parts)


def encode_frame(frames_rgb: Sequence[np.ndarray], *, tile_height: int = 240, quality: int = 85) -> bytes:
    """Side-by-side JPEG of camera frames (uint8 `[h, w, 3]` each), each resized to `tile_height`."""
    from PIL import Image

    tiles = []
    for frame in frames_rgb:
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
        width = round(image.width * tile_height / image.height)
        tiles.append(image.resize((width, tile_height), Image.Resampling.BILINEAR))
    canvas = Image.new("RGB", (sum(tile.width for tile in tiles), tile_height))
    offset = 0
    for tile in tiles:
        canvas.paste(tile, (offset, 0))
        offset += tile.width
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


# =============================================================================
# Liquid's decisions API
# =============================================================================

_DEFAULT_LIQUID_MODEL = "d1.2-ultra"


_LIQUID_ENDPOINT = "https://api.liquid.ai/decisions/v1/systemone"
# Liquid refuses a request whose pictures cover more than this many 32x32-pixel patches in all (HTTP 422).
_LIQUID_MAX_PATCHES = 10_000
_LIQUID_PATCH_PIXELS = 32
_JPEG_DATA_URL = "data:image/jpeg;base64,"


@dataclasses.dataclass(frozen=True)
class LiquidDecisions:
    """Liquid's System One decisions API (`POST /decisions/v1/systemone`): typed questions over a JSON `state` and up
    to 8 pictures, one REST call each. Returns the answers.

    The API key is read from `api_key_file` at every call, so a key dropped in while the client runs is picked up; it
    is never recorded. A rate-limited call is retried after the server's `Retry-After`, up to `rate_limit_attempts`
    times.
    """

    api_key_file: str
    model: str = _DEFAULT_LIQUID_MODEL
    endpoint: str = _LIQUID_ENDPOINT
    timeout_s: float = 30.0
    rate_limit_attempts: int = 5
    # One record per call since the last `records.clear()`, oldest first: when and on which thread it started, the size
    # of its request, how many times it was rate limited, the final HTTP status and headers, the reply's text, its
    # failure and its seconds. Neither the pictures nor the key are kept: nothing writes them out, and a long
    # episode's would pile up.
    records: list[dict[str, Any]] = dataclasses.field(default_factory=list, compare=False, repr=False)

    def __call__(self, payload: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
        path = pathlib.Path(self.api_key_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"No Liquid API key at {path}: put the key (one line) there.")
        api_key = path.read_text().strip()
        if not api_key:
            raise ValueError(f"The Liquid API key file {path} is empty.")
        body = json.dumps({"model": self.model, **payload, "questions": questions}).encode()
        record: dict[str, Any] = {
            "started_at": time.time(),
            "endpoint": self.endpoint,
            "request_bytes": len(body),
            "rate_limited": 0,
            "thread": threading.get_ident(),
        }
        self.records.append(record)
        started = time.monotonic()
        try:
            for _ in range(self.rate_limit_attempts):
                request = urllib.request.Request(
                    self.endpoint,
                    data=body,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                        raw = response.read()
                        record["http_status"] = response.status
                        record["response_headers"] = dict(response.headers.items())
                    record["response_body"] = raw.decode(errors="replace")
                    return json.loads(raw)["answers"]
                except urllib.error.HTTPError as error:
                    text = error.read().decode(errors="replace")
                    record["http_status"] = error.code
                    record["response_headers"] = dict(error.headers.items()) if error.headers else {}
                    record["response_body"] = text
                    if error.code == 429 and "model_unavailable" not in text:
                        record["rate_limited"] += 1
                        time.sleep(float(error.headers.get("Retry-After", "2") if error.headers else "2"))
                        continue
                    record["error"] = f"HTTP {error.code}"
                    raise RuntimeError(f"Liquid decisions HTTP {error.code}: {text}") from error
            record["error"] = "rate limited"
            raise RuntimeError(f"Liquid decisions: still rate limited after {self.rate_limit_attempts} attempts.")
        except Exception as error:
            record.setdefault("error", repr(error))
            raise
        finally:
            record["seconds"] = round(time.monotonic() - started, 3)


def liquid_patch_count(width: int, height: int) -> int:
    """The 32x32-pixel patches Liquid counts for a picture of `width` x `height`."""
    return math.ceil(width / _LIQUID_PATCH_PIXELS) * math.ceil(height / _LIQUID_PATCH_PIXELS)


_GATE_STATE = (
    "The image shows a two-armed robot now, from three cameras side by side: the top camera, then the left wrist "
    "camera, then the right wrist camera. The robot's left arm is on the left of the top camera image.\n"
    'The robot\'s task: "{task}".'
)


def _gate_picture_patches(frame_jpeg: bytes) -> int:
    """The patches of the gate picture. Raises ValueError when it is over Liquid's patch budget, which would refuse
    the request."""
    from PIL import Image

    width, height = Image.open(io.BytesIO(frame_jpeg)).size
    if (patches := liquid_patch_count(width, height)) > _LIQUID_MAX_PATCHES:
        raise ValueError(
            f"The gate picture is {width} x {height} pixels, {patches} patches, over {_LIQUID_MAX_PATCHES}."
        )
    return patches


def liquid_gate_payload(task: str, frame_jpeg: bytes) -> dict[str, Any]:
    """The gate questions' request body apart from the model and questions: a plain-text `state` that says what the
    one picture shows and what the robot's task is, and `frame_jpeg` (the newest 360 px strip: top, left wrist and
    right wrist cameras side by side) as the only picture, at full size. Raises ValueError when the picture is over Liquid's patch budget."""
    _gate_picture_patches(frame_jpeg)
    return {
        "state": _GATE_STATE.format(task=task),
        "images": [_JPEG_DATA_URL + base64.b64encode(frame_jpeg).decode()],
    }
