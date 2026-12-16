"""Pair a rig request's chosen LTX future with recorded frames while its plan ran.

The control tick pairs a camera observation with the command about to be sent. The
recording has no exact monotonic command timestamp. Skew measures sampling error on
the plan clock, not camera latency. Capture timestamps remain available separately.
"""

import base64
import io
import itertools
import json
import math

import numpy as np
from PIL import Image

from apps.planner_harness import config as _config
from apps.planner_harness.rig_client import recording as _recording
from optimist_core import video_observation as _video

# The released LTX layout decodes four eight-frame prediction latents, excluding the observation.
_FUTURE_FRAMES = 32
_PERIOD = _recording.FUTURE_SPAN_S / _FUTURE_FRAMES
_TICK_FIELDS = ("episode", "plan_id", "run_state", "plan_time_s", "observation_time_s", "video_frame_index")


def _end_time(request: dict, chunk: dict, trial: dict, last_time: float) -> float:
    """An async chunk's reported count includes skipped rows. It is an endpoint, not a duration from takeover."""
    rate = request.get("target_rate_hz") or trial.get("action_rate_hz")
    steps = chunk.get("executed_steps")
    if steps is None:
        steps = chunk.get("planned_steps", trial.get("actions_per_chunk"))
    end = last_time
    if steps is not None and rate is not None:
        if not math.isfinite(rate) or rate <= 0 or steps < 0:
            raise ValueError("Invalid target rate or step count in replay")
        end = min(end, max(int(steps) - 1, 0) / rate)
    if chunk.get("moved_s") is not None:
        moved = float(chunk["moved_s"])
        if not math.isfinite(moved) or moved < 0:
            raise ValueError("Invalid chunk movement time in replay")
        # moved_s is rounded to milliseconds. Use the exact endpoint when the two agree.
        if rate is None or chunk.get("executed_steps") is None or moved < end - 0.0005:
            end = min(end, moved)
    return end


def _samples(ticks: dict, rows: np.ndarray, start: float, end: float) -> list[dict]:
    # Keep the first tick that saw each camera capture. A parked camera can supply
    # the same observation to many ticks, with tiny wall-clock conversion jitter.
    times = ticks["plan_time_s"][rows]
    videos = ticks["video_frame_index"][rows]
    captures = ticks["observation_time_s"][rows]
    fresh = np.isfinite(captures)
    latest = np.maximum.accumulate(np.where(fresh, captures, -np.inf))
    fresh[1:] &= captures[1:] > latest[:-1] + 1e-5
    if rows[0] > 0:
        previous = ticks["observation_time_s"][rows[0] - 1]
        if np.isfinite(previous):
            fresh &= captures > previous + 1e-5
    usable = np.flatnonzero(fresh & (videos >= 0) & (times <= end))
    frames = []
    for index in range(_FUTURE_FRAMES):
        offset = (index + 1) * _PERIOD
        if not start <= offset <= end:
            continue
        # Half-open cells prevent a tie from assigning the same tick to adjacent predictions.
        nearby = usable[(times[usable] >= offset - _PERIOD / 2) & (times[usable] < offset + _PERIOD / 2)]
        sample = {"index": index, "time_s": offset, "video": -1, "skew_s": None, "capture_time_s": None, "note": None}
        if nearby.size:
            row = nearby[np.argmin(np.abs(times[nearby] - offset))]
            sample.update(
                video=int(videos[row]), skew_s=float(times[row]) - offset, capture_time_s=float(captures[row])
            )
        else:
            sample["note"] = "No fresh recorded frame near this plan time"
        frames.append(sample)
    return frames


def timeline(
    ticks_npz: bytes, requests_json: bytes, chunks_jsonl: bytes, episode: int, *, trial: dict | None = None
) -> list[dict]:
    """Return executed prediction points in command order, retaining gaps where recording dropped a frame."""
    with np.load(io.BytesIO(ticks_npz), allow_pickle=False) as archive:
        ticks = {key: archive[key] for key in _TICK_FIELDS}
    ids = ticks["plan_id"]
    if ids.ndim != 1 or any(field.shape != ids.shape for field in ticks.values()):
        raise ValueError("Replay tick columns must be equally sized vectors")
    requests = {}
    for request in json.loads(requests_json):
        if request["episode"] == episode:
            plan_id = request["request_id"]
            if plan_id in requests:
                raise ValueError(f"Duplicate request {plan_id}")
            requests[plan_id] = request
    chunks = {}
    for line in chunks_jsonl.splitlines():
        if line.strip():
            chunk = json.loads(line)
            chunks[chunk["rig_request"]] = chunk

    # Establish boundaries before excluding dropped frames. Pausing, changing
    # episode or replacing the plan ends a run, even if that tick has no video.
    running = (ticks["episode"] == episode) & (ticks["run_state"] == _recording.RUN_STATES["run"]) & (ids >= 0)
    active = np.where(running, ids, -1)
    boundaries = np.flatnonzero(np.diff(active, prepend=-1, append=-1))
    plans = []
    seen = set()
    for first, stop in itertools.pairwise(boundaries):
        plan_id = int(active[first])
        if plan_id < 0 or plan_id in seen:
            continue
        seen.add(plan_id)
        request = requests.get(plan_id)
        chunk = chunks.get(plan_id, {})
        if (
            not request
            or not request.get("accepted")
            or request.get("dream")
            or request.get("reject_reason")
            or request.get("error")
            or chunk.get("rejection")
            or request.get("chosen_index") is None
        ):
            continue
        rows = np.arange(first, stop)
        times = ticks["plan_time_s"][rows]
        if not np.isfinite(times).all():
            raise ValueError(f"Invalid plan clock for request {plan_id}")
        # A stall inside observe() can advance one tick before the next tick
        # shifts the plan origin. Drop that overshoot, retaining the corrected clock.
        rows = rows[times <= np.minimum.accumulate(times[::-1])[::-1]]
        times = ticks["plan_time_s"][rows]
        start = float(times[0])
        end = _end_time(request, chunk, trial or {}, float(times[-1]))
        frames = _samples(ticks, rows, start, end)
        if frames:
            plans.append(
                {
                    "plan_id": plan_id,
                    "chosen": int(request["chosen_index"]),
                    "frames": frames,
                    "start_s": start,
                    "end_s": end,
                    "session_id": request.get("session_id"),
                    "prompt": request.get("prompt"),
                    "num_candidates": request.get("num_candidates"),
                    "observation_time_s": request.get("observation_time_s"),
                    "target_rate_hz": request.get("target_rate_hz") or (trial or {}).get("action_rate_hz"),
                }
            )
    return plans


def _chosen_jpegs(plan: dict, candidate_npz: bytes | None) -> list[bytes]:
    if not candidate_npz:
        return []
    with np.load(io.BytesIO(candidate_npz), allow_pickle=False) as archive:
        chosen = int(archive["chosen_index"].item())
        if chosen != plan["chosen"]:
            raise ValueError("Archived candidate does not match the recorded choice")
        if plan.get("session_id") is not None and archive["session_id"].item() != plan["session_id"]:
            raise ValueError("Archived candidate belongs to a different policy session")
        sizes, data = archive["futures_jpeg_sizes"], archive["futures_jpeg"]
        if sizes.ndim != 2 or sizes.shape[1] not in (0, _FUTURE_FRAMES) or not 0 <= chosen < sizes.shape[0]:
            raise ValueError("Invalid candidate or unsupported future frame grid")
        if plan.get("num_candidates") is not None and sizes.shape[0] != plan["num_candidates"]:
            raise ValueError("Candidate count differs from the recorded request")
        if (
            sizes.dtype.kind not in "iu"
            or data.dtype != np.uint8
            or data.ndim != 1
            or np.any(sizes < 0)
            or sum(map(int, sizes.flat)) != data.size
        ):
            raise ValueError("Invalid candidate JPEG sizes")
        offset = int(sizes[:chosen].sum())
        frames = []
        for length in sizes[chosen]:
            end = offset + int(length)
            frames.append(data[offset:end].tobytes())
            offset = end
        return frames


def _actual_jpeg(image: np.ndarray, trial: dict) -> bytes:
    """Reapply the recorded policy crop to the MP4 panels. Extra cameras follow the three policy views."""
    h, w = _recording.VIDEO_PANEL_SIZE
    if image.ndim != 3 or image.shape[0] != h or image.shape[1] < 3 * w or image.shape[1] % w or image.shape[2] != 3:
        raise ValueError("Unexpected recorded camera panel shape")
    fmt = trial.get("request_format", {})
    height, width = fmt.get("composite_size", (192, 768))
    if fmt.get("tile_layout", "row") != "row" or width != 4 * height:
        raise ValueError("Replay requires the three-camera LTX row layout")
    tiles = _video.camera_tile_shapes(height, width, "row")
    geometry = trial.get("camera_crop_geometry")
    windows, scales = fmt.get("camera_crop_windows"), fmt.get("camera_crop_scales")
    panels = []
    for index, (role, tile) in enumerate(zip(_config.CAMERA_ROLES, tiles, strict=True)):
        panel = image[:, index * w : (index + 1) * w]
        if fmt.get("source_frame_size"):
            panel = _video.resize_frame(panel, *fmt["source_frame_size"])
        if windows is not None:
            panel = _video.crop_frame_to_window(panel, tuple(windows[role]))
        elif scales is not None:
            if geometry is None:
                raise ValueError("Recorded crop scales need the server crop geometry")
            top, left, height, width = _video.mean_camera_crop_window(
                panel.shape[:2], tile, scales[index], bottom_biased=index > 0, geometry=geometry
            )
            panel = panel[top : top + height, left : left + width]
        panels.append(_video.resize_frame(panel, *tile))
    composite = np.concatenate(panels, axis=1)
    buffer = io.BytesIO()
    Image.fromarray(composite).save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def pairs(
    plan: dict, candidate_npz: bytes | None, video_frames: dict[int, np.ndarray], *, trial: dict | None = None
) -> list[dict]:
    """Attach the chosen JPEG and the matching recorded view as base64 strings. Missing sides remain null."""
    futures = _chosen_jpegs(plan, candidate_npz)
    rendered = []
    for frame in plan["frames"]:
        notes = [frame["note"]] if frame.get("note") else []
        imagined = futures[frame["index"]] if futures else None
        if imagined:
            with Image.open(io.BytesIO(imagined)) as prediction:
                if prediction.format != "JPEG" or prediction.width != 4 * prediction.height:
                    raise ValueError("Expected a three-camera LTX prediction in a 4:1 JPEG")
                prediction.load()
        else:
            notes.append("Chosen future unavailable")
        image = video_frames.get(frame["video"]) if frame["video"] >= 0 else None
        if image is None and not frame.get("note"):
            notes.append("Recorded video frame unavailable")
        if image is not None and not (trial or {}).get("request_format"):
            notes.append("Crop settings unavailable, showing full views")
        actual = _actual_jpeg(image, trial or {}) if image is not None else None
        rendered.append(
            dict(
                frame,
                imagined=base64.b64encode(imagined).decode("ascii") if imagined else None,
                actual=base64.b64encode(actual).decode("ascii") if actual else None,
                note=" · ".join(notes) or None,
            )
        )
    return rendered
