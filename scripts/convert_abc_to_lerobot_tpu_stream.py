#!/usr/bin/env python3
"""Stream-convert the gated XDOF/ABC-130k MCAP dataset into a LeRobot v2.1 dataset on a TPU pod.

ABC-130k ships one ``episode.mcap`` per episode under ``data/{train,val}/<task>/episode_<uuid>/`` on
the (gated) HuggingFace Hub. Each MCAP holds three or four ``foxglove.CompressedVideo`` camera streams
plus ``RobotState``/``GripperState`` proprio streams. This converter, per episode, streams the single
MCAP into ``/dev/shm``, builds one FastWAM composite mp4 and one proprio parquet, and uploads both to
GCS — never landing more than a handful of episodes locally (the full dataset is ~21 TB).

Per episode:
  1. download ``episode.mcap`` (HF bearer-authed) into /dev/shm,
  2. extract the composite cameras' Annex-B streams — top + left-wrist + right-wrist. RealSense
     stations expose ``/top-camera`` (mono H.264); ZED-X stations expose ``/top-left-camera`` (H.265)
     — we use the left eye as the top tile. Wrists are H.264 on both. We branch on each stream's
     ``format`` field (never hard-code the codec) per the dataset's data-format spec,
  3. match each wrist by nearest log time to each retained top-camera row (100 ms maximum error),
     then composite into one 544x448 (HxW) mp4 with the canonical FastWAM scale+stack graph + x264 CRF 23
     (identical to ``scripts/encode_composite_videos.py``), and/or downscale each camera on its own
     to ``ABC_PER_CAMERA_{HEIGHT,WIDTH}`` so the loader can composite at any resolution instead of
     being pinned to the baked layout (``ABC_EMIT_COMPOSITE`` / ``ABC_EMIT_PER_CAMERA``),
  4. decode the 14D joint state + 14D action ([L arm joint1-6, L gripper, R arm joint1-6, R gripper]),
     nearest-neighbour aligned onto the top-camera frame timeline,
  5. write a per-episode parquet (LeRobot v2.1 columns) + a per-episode meta sidecar (length, task,
     per-feature stats) used by ``--finalize`` to assemble ``meta/``,
  6. upload composite + parquet + sidecar to GCS.

Output (LeRobot v2.1 read paths used by ``lerobot_rl_dataset``; the composite path when the spec sets
``composite_videos_dir``, the per-camera path otherwise):
    gs://<bucket>/<dst_prefix>/
        videos/chunk-NNN/composite_448x544/episode_NNNNNN.mp4
        videos/chunk-NNN/observation.images.{top,left,right}/episode_NNNNNN.mp4
        data/chunk-NNN/episode_NNNNNN.parquet
        meta/episode_sidecars/episode_NNNNNN.json
        meta/{info.json,episodes.jsonl,tasks.jsonl,episodes_stats.jsonl}   (written by --finalize)

Deterministic global ``episode_index``: all hosts share one cached listing sorted by ``(split, task, uuid)``,
and assign ``episode_index = position``. Multi-host fan-out:
``episode_index % NUM_SHARDS == agent-worker-number``. Idempotent per artifact: only the enabled
outputs an episode is missing get built, so a video-only backfill over an already-converted dataset
skips the proprio decode and the annotation fetch entirely.

Start a new prefix for timestamp-aligned videos. Retries reuse any existing outputs without realigning them.
Set HF_TOKEN and ABC_BUCKET on each pod host. Use a destination bucket name without the gs:// prefix.
Run on every host from the repository root, adjusting NUM_SHARDS to match the host count::

    NUM_SHARDS=4 NUM_WORKERS=48 .venv/bin/python scripts/convert_abc_to_lerobot_tpu_stream.py

    # after all shards finish, assemble meta/ (any single host):
    .venv/bin/python scripts/convert_abc_to_lerobot_tpu_stream.py --finalize
"""

from __future__ import annotations

import argparse
from collections.abc import Container, Iterable
import concurrent.futures
from fractions import Fraction
import http.client
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING, BinaryIO
import urllib.error
import urllib.request

import numpy as np

# google.cloud.storage is imported lazily inside main()/finalize() so --local-mcap validation runs in
# environments without it. `from __future__ import annotations` keeps `storage.Bucket` hints as strings.
if TYPE_CHECKING:
    from google.cloud import storage

REPO_ID = "XDOF/ABC-130k"
HF_BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
HF_API_TREE = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main"

DST_PREFIX = os.environ.get("ABC_DST_PREFIX", "lerobot/abc_130k")
HEIGHT, WIDTH = 448, 544
CRF, PRESET = 23, "medium"
CHUNKS_SIZE = 1000

# Output fps. KNOWN LIMITATION: some RealSense stations capture cameras at ~60 Hz (16,637 episodes; the
# ZED-X stations and the other RealSense ones at ~30 Hz), but the proprio parquet stores real-seconds
# timestamps. Hardcoding 30 here mislabels the ~60 Hz episodes, so timestamp-based video decode lands on
# the wrong frame (~2x off). Correct handling needs per-episode fps (top-camera median dt) or resampling to
# one rate; both require re-conversion. `AbcLeRobotDataConfig.exclude_mistimed_episodes` drops them.
FPS = 30

# Composite tiles, in FastWAM order: top-full, bottom-left, bottom-right. The top topic is resolved
# per-episode (mono vs ZED-X stereo-left); wrists are fixed.
TOP_TOPICS = ("/top-camera", "/top-left-camera")  # first present wins
LEFT_WRIST_TOPIC = "/left-wrist-camera"
RIGHT_WRIST_TOPIC = "/right-wrist-camera"

# Per-camera outputs let the loader composite at any resolution instead of being pinned to the baked
# 448x544 layout, which is what `composite_videos=False` reads. 640x400 keeps the sources' native 1.6
# aspect and covers every current composite tile (top 544x224, wrists 272x224) with headroom, at
# roughly 3x the composite's bytes. Loader-facing keys are `MOLMO_YAM_CAMERA_KEYS`, whose loader
# ABC reuses, in the same FastWAM order as the topics above.
PER_CAMERA_HEIGHT = int(os.environ.get("ABC_PER_CAMERA_HEIGHT", "400"))
PER_CAMERA_WIDTH = int(os.environ.get("ABC_PER_CAMERA_WIDTH", "640"))
CAMERA_KEYS = ("top", "left", "right")
EMIT_COMPOSITE = os.environ.get("ABC_EMIT_COMPOSITE", "1") == "1"
EMIT_PER_CAMERA = os.environ.get("ABC_EMIT_PER_CAMERA", "0") == "1"

ARM_STATE = {"left": "/left-arm-state", "right": "/right-arm-state"}
ARM_ACTION = {"left": "/left-arm-action", "right": "/right-arm-action"}
EE_STATE = {"left": "/left-ee-state", "right": "/right-ee-state"}
EE_ACTION = {"left": "/left-ee-action", "right": "/right-ee-action"}
INSTRUCTION_TOPIC = "/instruction"

NUM_SHARDS = int(os.environ.get("NUM_SHARDS", "1"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "8"))
OVERWRITE = os.environ.get("OVERWRITE", "0") == "1"
HF_TOKEN = os.environ.get("HF_TOKEN")
DOWNLOAD_RETRIES = 4
SHM_ROOT = Path("/dev/shm/abc_convert")

STATE_DIM = 14  # [L joint1-6, L gripper, R joint1-6, R gripper] — matches molmo_yam
ACTION_DIM = 14
EE_POSE_DIM = 32  # [L 4x4 row-major (16), R 4x4 row-major (16)] world-frame end-effector pose
VEL_DIM = 14  # [L velocity (7: 6 joints + gripper), R velocity (7)]
TORQUE_DIM = 14  # [L torque (7), R torque (7)]

_VECTOR_WIDTHS = {
    "observation.state": STATE_DIM,
    "action": ACTION_DIM,
    "observation.ee_pose": EE_POSE_DIM,
    "action.ee_pose": EE_POSE_DIM,
    "observation.velocity": VEL_DIM,
    "observation.torque": TORQUE_DIM,
}
_INDEX_COLUMNS = ("frame_index", "episode_index", "index", "task_index")

# RobotState / GripperState protobuf field numbers (from the YAM data-format spec).
_PB_POSITION, _PB_VELOCITY, _PB_TORQUE, _PB_POSE = 2, 3, 5, 6
# foxglove.CameraCalibration field numbers (verified by decoding a real message): width/height are
# fixed32 (wire type 5), distortion_model is a string, D is 5 coeffs, K is the 3x3 intrinsic matrix.
_CAL_WIDTH, _CAL_HEIGHT, _CAL_DISTORTION_MODEL, _CAL_D, _CAL_K = 2, 3, 4, 5, 6


# =============================================================================
# HF Hub I/O
# =============================================================================


def _hf_headers() -> dict[str, str]:
    if not HF_TOKEN:
        raise SystemExit("HF_TOKEN env var is required (XDOF/ABC-130k is gated).")
    return {"Authorization": f"Bearer {HF_TOKEN}"}


def _hf_get_json(url: str) -> tuple[list[dict], str | None]:
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r), r.headers.get("Link")


def _hf_list(path: str) -> list[dict]:
    """Recursively list the HF repo tree under ``path`` (following pagination)."""
    url = f"{HF_API_TREE}/{path}?recursive=true"
    out: list[dict] = []
    while url:
        entries, link = _hf_get_json(url)
        out.extend(entries)
        if link and 'rel="next"' in link:
            part = next(p for p in link.split(",") if 'rel="next"' in p)
            url = part[part.find("<") + 1 : part.find(">")]
        else:
            url = None
    return out


def _hf_download_bytes(rel_path: str) -> bytes:
    url = f"{HF_BASE}/{rel_path}"
    last_err: Exception | None = None
    for attempt in range(DOWNLOAD_RETRIES):
        try:
            req = urllib.request.Request(url, headers=_hf_headers())
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionError) as e:
            # IncompleteRead/ConnectionError: HF/CDN drops a large transfer (the 458 MB ZED-X mcaps)
            # mid-stream — transient, retry like a timeout.
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"HF download failed after {DOWNLOAD_RETRIES} tries: {rel_path}: {last_err}")


# =============================================================================
# Episode enumeration (deterministic global episode_index)
# =============================================================================


def enumerate_episodes(bucket: storage.Bucket | None = None) -> list[dict]:
    """Return every episode as ``{episode_index, split, task, uuid, mcap_path}``, globally ordered.

    The first writer freezes the sorted listing. Never replace it on retries: a changed upstream
    listing can shift episode IDs and folder-derived task IDs.
    """
    cache_blob = f"{DST_PREFIX}/meta/episode_index.json" if bucket is not None else None
    if bucket is not None and bucket.blob(cache_blob).exists():
        return json.loads(bucket.blob(cache_blob).download_as_bytes())

    records: list[tuple[int, str, str, str, str]] = []
    annotated_dirs: set[str] = set()
    for split_rank, split in enumerate(("train", "val")):
        for entry in _hf_list(f"data/{split}"):
            if entry["type"] != "file":
                continue
            path = entry["path"]
            if path.endswith("/annotation.mcap"):
                annotated_dirs.add(path[: -len("/annotation.mcap")])
                continue
            if not path.endswith("/episode.mcap"):
                continue
            # data/<split>/<task>/episode_<uuid>/episode.mcap
            parts = path.split("/")
            task, ep_dir = parts[2], parts[3]
            uuid = ep_dir[len("episode_") :]
            records.append((split_rank, split, task, uuid, path))
    records.sort(key=lambda r: (r[0], r[2], r[3]))
    episodes = []
    for i, (_rank, split, task, uuid, path) in enumerate(records):
        ep_dir = path[: -len("/episode.mcap")]
        episodes.append(
            {
                "episode_index": i,
                "split": split,
                "task": task,
                "uuid": uuid,
                "mcap_path": path,
                "annotation_path": f"{ep_dir}/annotation.mcap" if ep_dir in annotated_dirs else None,
            }
        )
    if bucket is not None:
        from google.api_core.exceptions import PreconditionFailed

        index = bucket.blob(cache_blob)
        try:
            index.upload_from_string(json.dumps(episodes), content_type="application/json", if_generation_match=0)
        except PreconditionFailed:
            if json.loads(index.download_as_bytes()) != episodes:
                raise ValueError("concurrent ABC episode listings disagree") from None
    return episodes


def _selection(episodes: list[dict], excluded: frozenset[int]) -> tuple[list[dict], dict[str, int]]:
    """Task IDs use the full frozen folder set even when entire tasks are explicitly excluded."""
    if not EMIT_COMPOSITE and not EMIT_PER_CAMERA:
        raise ValueError("enable at least one video output")
    if not episodes or len(excluded) >= len(episodes) or any(i < 0 or i >= len(episodes) for i in excluded):
        raise ValueError("empty ABC selection or unknown excluded episode index")
    task_indices = validate_episode_index(episodes)
    return [ep for ep in episodes if ep["episode_index"] not in excluded], task_indices


def validate_episode_index(episodes: list[dict]) -> dict[str, int]:
    """Validate the full source listing and recover the task IDs assigned by workers."""
    previous = None
    for i, ep in enumerate(episodes):
        key = (ep["split"], ep["task"], ep["uuid"])
        if (
            type(ep["episode_index"]) is not int
            or ep["episode_index"] != i
            or ep["split"] not in ("train", "val")
            or not ep["task"].strip()
            or not ep["uuid"].strip()
            or (previous is not None and key <= previous)
        ):
            raise ValueError(f"invalid or duplicate ABC episode index entry at {i}")
        previous = key
    folders = sorted({ep["task"] for ep in episodes})
    return {task: i for i, task in enumerate(folders)}


# =============================================================================
# MCAP parsing (hand-rolled — avoids the mcap/protobuf libs in the TPU venv)
# =============================================================================


def _records(buf: bytes, off: int, end: int | None = None):
    end = len(buf) if end is None else end
    while off + 9 <= end:
        opcode = buf[off]
        (length,) = struct.unpack_from("<Q", buf, off + 1)
        yield opcode, off + 9, length
        off += 9 + length


def _read_mcap_string(buf: bytes, off: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<I", buf, off)
    off += 4
    return buf[off : off + n].decode("utf-8", "replace"), off + n


def _varint(buf: bytes, off: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        byte = buf[off]
        off += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, off
        shift += 7


def _pb_field(data: bytes, target_field: int):
    """Return the raw bytes of the first occurrence of ``target_field`` (wire type 2), else None."""
    off = 0
    while off < len(data):
        tag, off = _varint(data, off)
        field, wire = tag >> 3, tag & 7
        if wire == 2:
            ln, off = _varint(data, off)
            val = data[off : off + ln]
            off += ln
            if field == target_field:
                return val
        elif wire == 0:
            _, off = _varint(data, off)
        elif wire == 5:
            off += 4
        elif wire == 1:
            off += 8
        else:
            break
    return None


def _pb_doubles_field(data: bytes, field: int):
    """Decode a packed-repeated-double protobuf field (wire type 2), or None if absent."""
    raw = _pb_field(data, field)
    if raw is None:
        return None
    n = len(raw) // 8
    return list(struct.unpack_from(f"<{n}d", raw, 0))


def _pb_fixed32_field(data: bytes, target_field: int):
    """Decode a fixed32 protobuf field (wire type 5), or None if absent."""
    off = 0
    while off < len(data):
        tag, off = _varint(data, off)
        field, wire = tag >> 3, tag & 7
        if wire == 5:
            val = struct.unpack_from("<I", data, off)[0]
            off += 4
            if field == target_field:
                return val
        elif wire == 2:
            ln, off = _varint(data, off)
            off += ln
        elif wire == 0:
            _, off = _varint(data, off)
        elif wire == 1:
            off += 8
        else:
            break
    return None


def _pb_string(data: bytes, field: int = 2):
    raw = _pb_field(data, field)
    return raw.decode("utf-8", "replace") if raw is not None else None


def parse_episode_mcap(buf: bytes) -> dict:
    """Parse one episode.mcap into camera streams + proprio streams + instruction.

    Returns a dict with, per topic, a list of ``(log_time_ns, payload)`` where the payload is the
    CompressedVideo packet bytes for camera topics and the position vector for proprio topics, plus
    the resolved top-camera topic, its per-frame ``format`` (h264/h265), and the instruction string.
    """
    size = len(buf)
    # Resolve channel ids -> topic from the summary section.
    summary_start = struct.unpack_from("<Q", buf[size - 37 :], 9)[0]
    cid_to_topic: dict[int, str] = {}
    for opcode, coff, _clen in _records(buf, summary_start, size - 8):
        if opcode == 0x04:  # Channel
            cid = struct.unpack_from("<H", buf, coff)[0]
            topic, _ = _read_mcap_string(buf, coff + 4)
            cid_to_topic[cid] = topic
    topic_to_cid = {t: c for c, t in cid_to_topic.items()}

    top_topic = next((t for t in TOP_TOPICS if t in topic_to_cid), None)
    if top_topic is None:
        raise ValueError(f"no top camera topic found; topics={sorted(topic_to_cid)}")
    camera_topics = {top_topic, LEFT_WRIST_TOPIC, RIGHT_WRIST_TOPIC}
    info_topics = {f"{cam}-info" for cam in camera_topics}
    arm_topics = set(ARM_STATE.values()) | set(ARM_ACTION.values())
    ee_topics = set(EE_STATE.values()) | set(EE_ACTION.values())

    cameras: dict[str, list[tuple[int, bytes]]] = {t: [] for t in camera_topics}
    cam_format: dict[str, str] = {}
    calibration: dict[str, dict] = {}
    # Per arm topic: position (6 joints) + velocity (7) + torque (7) + pose (16, 4x4). Per ee topic:
    # gripper position (1). Each is an independent (log_time, vector) stream resampled onto frames.
    positions: dict[str, list[tuple[int, list[float]]]] = {t: [] for t in arm_topics | ee_topics}
    velocities: dict[str, list[tuple[int, list[float]]]] = {t: [] for t in arm_topics}
    torques: dict[str, list[tuple[int, list[float]]]] = {t: [] for t in arm_topics}
    poses: dict[str, list[tuple[int, list[float]]]] = {t: [] for t in arm_topics}
    instruction: str | None = None

    want = camera_topics | info_topics | arm_topics | ee_topics | {INSTRUCTION_TOPIC}
    want_cids = {topic_to_cid[t]: t for t in want if t in topic_to_cid}
    import zstandard

    dctx = zstandard.ZstdDecompressor()
    for opcode, coff, _clen in _records(buf, 8):
        if opcode != 0x06:  # Chunk
            continue
        o = coff + 8 + 8 + 8 + 4
        (comp_len,) = struct.unpack_from("<I", buf, o)
        o += 4
        comp = buf[o : o + comp_len].decode()
        o += comp_len
        (records_len,) = struct.unpack_from("<Q", buf, o)
        o += 8
        raw = buf[o : o + records_len]
        chunk = dctx.decompress(raw, max_output_size=256 * 1024 * 1024) if comp == "zstd" else raw
        for mop, moff, mlen in _records(chunk, 0):
            if mop != 0x05:  # Message
                continue
            cid = struct.unpack_from("<H", chunk, moff)[0]
            topic = want_cids.get(cid)
            if topic is None:
                continue
            log_time = struct.unpack_from("<Q", chunk, moff + 6)[0]
            payload = chunk[moff + 22 : moff + mlen]
            if topic in camera_topics:
                packet = _pb_field(payload, 3)  # CompressedVideo.data
                if packet:
                    cameras[topic].append((log_time, packet))
                    if topic not in cam_format:
                        fmt = _pb_field(payload, 4)  # CompressedVideo.format
                        cam_format[topic] = fmt.decode("utf-8", "replace") if fmt else "h264"
            elif topic in info_topics:
                cam = topic[: -len("-info")]
                if cam not in calibration:
                    calibration[cam] = {
                        "width": _pb_fixed32_field(payload, _CAL_WIDTH),
                        "height": _pb_fixed32_field(payload, _CAL_HEIGHT),
                        "distortion_model": _pb_string(payload, _CAL_DISTORTION_MODEL),
                        "K": _pb_doubles_field(payload, _CAL_K),
                        "D": _pb_doubles_field(payload, _CAL_D),
                    }
            elif topic == INSTRUCTION_TOPIC:
                if instruction is None:
                    instruction = _pb_string(payload)
            elif topic in arm_topics:
                pos = _pb_doubles_field(payload, _PB_POSITION)
                if pos is not None:
                    positions[topic].append((log_time, pos))
                    poses[topic].append((log_time, _pb_doubles_field(payload, _PB_POSE) or [0.0] * 16))
                    velocities[topic].append((log_time, _pb_doubles_field(payload, _PB_VELOCITY) or [0.0] * 7))
                    torques[topic].append((log_time, _pb_doubles_field(payload, _PB_TORQUE) or [0.0] * 7))
            elif topic in ee_topics:
                pos = _pb_doubles_field(payload, _PB_POSITION)
                if pos is not None:
                    positions[topic].append((log_time, pos))

    for stream in (cameras, positions, velocities, torques, poses):
        for topic in stream:
            stream[topic].sort(key=lambda x: x[0])
    return {
        "cameras": cameras,
        "cam_format": cam_format,
        "top_topic": top_topic,
        "positions": positions,
        "velocities": velocities,
        "torques": torques,
        "poses": poses,
        "calibration": calibration,
        "instruction": instruction or "",
    }


def parse_annotations(buf: bytes, ref_times: np.ndarray) -> list[dict]:
    """Decode ``/subtask-annotation`` from an annotation.mcap into frame-mapped subtask segments.

    Each annotation marks where a subtask begins (absolute ns, same clock as episode.mcap); a segment
    spans from its frame to the next annotation's frame (last → end). Returns
    ``[{start_frame, end_frame, action_text}, ...]`` on the composite timeline.
    """
    size = len(buf)
    summary_start = struct.unpack_from("<Q", buf[size - 37 :], 9)[0]
    cid_to_topic: dict[int, str] = {}
    for opcode, coff, _clen in _records(buf, summary_start, size - 8):
        if opcode == 0x04:
            cid = struct.unpack_from("<H", buf, coff)[0]
            topic, _ = _read_mcap_string(buf, coff + 4)
            cid_to_topic[cid] = topic

    events: list[tuple[int, str]] = []
    import zstandard

    dctx = zstandard.ZstdDecompressor()

    def handle(b: bytes, moff: int, mlen: int) -> None:
        cid = struct.unpack_from("<H", b, moff)[0]
        if cid_to_topic.get(cid) != "/subtask-annotation":
            return
        log_time = struct.unpack_from("<Q", b, moff + 6)[0]
        label = _pb_string(b[moff + 22 : moff + mlen])
        if label:
            events.append((log_time, label))

    for opcode, coff, clen in _records(buf, 8):
        if opcode == 0x05:
            handle(buf, coff, clen)
        elif opcode == 0x06:
            o = coff + 8 + 8 + 8 + 4
            (comp_len,) = struct.unpack_from("<I", buf, o)
            o += 4
            comp = buf[o : o + comp_len].decode()
            o += comp_len
            (records_len,) = struct.unpack_from("<Q", buf, o)
            o += 8
            chunk = dctx.decompress(buf[o : o + records_len]) if comp == "zstd" else buf[o : o + records_len]
            for mop, moff, mlen in _records(chunk, 0):
                if mop == 0x05:
                    handle(chunk, moff, mlen)

    events.sort()
    n_frames = len(ref_times)
    starts = [int(np.searchsorted(ref_times, ts)) for ts, _ in events]
    segments = []
    for i, (_, label) in enumerate(events):
        start = min(max(starts[i], 0), n_frames)
        end = starts[i + 1] if i + 1 < len(events) else n_frames
        end = min(max(end, start), n_frames)
        if end > start:
            segments.append({"start_frame": start, "end_frame": end, "action_text": label})
    return segments


# =============================================================================
# Composite + proprio assembly
# =============================================================================


def _wrap_stream(packets: list[tuple[int, bytes]], fmt: str, out_path: Path, fps: int) -> None:
    """Wrap a camera's Annex-B packets into an mp4 (stream copy) at the given fps."""
    annexb = out_path.with_suffix(".annexb")
    with open(annexb, "wb") as f:
        f.writelines(pkt for _, pkt in packets)
    demux = "hevc" if fmt == "h265" else "h264"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-r",
            str(fps),
            "-f",
            demux,
            "-i",
            str(annexb),
            "-c",
            "copy",
            str(out_path),
        ],
        f"wrap {out_path.name}",
    )
    annexb.unlink(missing_ok=True)


def _run_ffmpeg(cmd: list[str], label: str) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({label}): {result.stderr.strip()[:500]}")


def _composite_filter() -> str:
    """FastWAM scale+stack: top tile full-width, two wrist tiles below (mirrors
    ``encode_composite_videos._build_filter_graph``). Inputs are stacked frame-by-frame, so the caller
    aligns each wrist to the top camera before compositing."""
    half_h, half_w = HEIGHT // 2, WIDTH // 2
    return (
        f"[0:v]scale={WIDTH}:{half_h}:flags=bilinear[top];"
        f"[1:v]scale={half_w}:{half_h}:flags=bilinear[bl];"
        f"[2:v]scale={half_w}:{half_h}:flags=bilinear[br];"
        "[bl][br]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[out]"
    )


def _nearest_indices(times: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Select the earlier sample on a tie in a nonempty, time-ordered stream."""
    right = np.searchsorted(times, targets)
    left = np.maximum(right - 1, 0)
    right = np.minimum(right, len(times) - 1)
    return np.where(targets - times[left] <= times[right] - targets, left, right)


def _align_wrist(source: Path, indices: np.ndarray, expected_frames: int) -> Path:
    """Decode in order. A skipped or repeated frame must still respect inter-frame codec dependencies."""
    import av

    aligned = source.with_suffix(".aligned.mp4")
    with av.open(str(source)) as reader, av.open(str(aligned), "w") as writer:
        video = reader.streams.video[0]
        video.thread_count = 1
        output = writer.add_stream("libx264", rate=FPS, options={"crf": "0", "preset": "ultrafast"})
        output.width, output.height = video.width, video.height
        output.pix_fmt = video.pix_fmt
        output.thread_count = 1
        decoded = row = 0
        for frame in reader.decode(video):
            while row < len(indices) and indices[row] == decoded:
                frame.time_base = Fraction(1, FPS)
                frame.pts = row
                for packet in output.encode(frame):
                    writer.mux(packet)
                row += 1
            decoded += 1
        if decoded != expected_frames or row != len(indices):
            raise ValueError(f"{source.name}: decoded {decoded} of {expected_frames} frames, matched {row} rows")
        for packet in output.encode():
            writer.mux(packet)
    return aligned


def wrap_cameras(parsed: dict, tmp_dir: Path) -> tuple[list[Path], int]:
    """Keep the historical row count and align both wrist videos to the same top frames as proprio."""
    order = [parsed["top_topic"], LEFT_WRIST_TOPIC, RIGHT_WRIST_TOPIC]
    cameras = parsed["cameras"]
    n_target = min(len(cameras[topic]) for topic in order)
    if n_target == 0:
        raise ValueError("empty camera stream")
    targets = np.array([t for t, _ in cameras[order[0]][:n_target]], dtype=np.int64)
    identity = np.arange(n_target)
    selections = [identity]
    for topic in order[1:]:
        times = np.array([t for t, _ in cameras[topic]], dtype=np.int64)
        indices = _nearest_indices(times, targets)
        skew = np.abs(times[indices] - targets)
        if np.max(skew) > 100_000_000:
            raise ValueError(f"{topic} exceeds 100 ms at row {np.argmax(skew)} (nearest frame {np.max(skew)} ns away)")
        selections.append(indices)

    wrapped: list[Path] = []
    for position, (topic, indices) in enumerate(zip(order, selections, strict=True)):
        path = tmp_dir / f"cam{position}.mp4"
        _wrap_stream(cameras[topic], parsed["cam_format"].get(topic, "h264"), path, FPS)
        if not np.array_equal(indices, identity):
            path = _align_wrist(path, indices, len(cameras[topic]))
        wrapped.append(path)
    return wrapped, n_target


def build_per_camera(wrapped: list[Path], n_target: int, tmp_dir: Path, keys: Container[str]) -> dict[str, Path]:
    """Downscale the requested wrapped cameras to the storage resolution, keyed by loader camera."""
    outputs: dict[str, Path] = {}
    for key, source in zip(CAMERA_KEYS, wrapped, strict=True):
        if key not in keys:
            continue
        out = tmp_dir / f"{key}.mp4"
        _run_ffmpeg(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-threads",
                "1",
                "-i",
                str(source),
                "-vf",
                f"scale={PER_CAMERA_WIDTH}:{PER_CAMERA_HEIGHT}:flags=bilinear",
                "-frames:v",
                str(n_target),
                "-c:v",
                "libx264",
                "-preset",
                PRESET,
                "-crf",
                str(CRF),
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-an",
                "-movflags",
                "+faststart",
                str(out),
            ],
            f"per-camera {key}",
        )
        frames = _probe_frame_count(out)
        if frames != n_target:
            raise RuntimeError(f"per-camera {key} frame count {frames} != target {n_target}")
        outputs[key] = out
    return outputs


def build_composite(wrapped: list[Path], n_target: int, tmp_dir: Path) -> tuple[Path, int]:
    """Composite the wrapped cameras into one 544x448 mp4. Returns (path, frame_count)."""
    out = tmp_dir / "composite.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-filter_complex_threads", "1"]
    for w in wrapped:
        cmd += ["-threads", "1", "-i", str(w)]
    cmd += [
        "-filter_complex",
        _composite_filter(),
        "-map",
        "[out]",
        "-frames:v",
        str(n_target),
        "-c:v",
        "libx264",
        "-preset",
        PRESET,
        "-crf",
        str(CRF),
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-an",
        "-movflags",
        "+faststart",
        str(out),
    ]
    _run_ffmpeg(cmd, "composite")
    n_frames = _probe_frame_count(out)
    if n_frames != n_target:
        raise RuntimeError(f"composite frame count {n_frames} != target {n_target}")
    return out, n_frames


def _probe_frame_count(mp4: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(result.stdout.strip())


def _nn_resample(stream: list[tuple[int, list[float]]], ref_times: np.ndarray, dim: int) -> np.ndarray:
    """Nearest-neighbour sample a proprio stream onto ``ref_times`` (top-camera frame log-times).

    The result is coerced to exactly ``dim`` columns (zero-pad if short, truncate if long) so the
    column shape is uniform across station types — e.g. RealSense arm velocity/torque carry 7 values
    (6 joints + gripper actuator) while ZED-X carries 6 (joints only); the missing gripper slot
    becomes 0.
    """
    n = len(ref_times)
    if not stream:
        return np.zeros((n, dim), dtype=np.float32)
    src_times = np.array([t for t, _ in stream], dtype=np.int64)
    src_dim = len(stream[0][1])
    src_vals = np.array([v for _, v in stream], dtype=np.float32)
    sampled = src_vals[_nearest_indices(src_times, ref_times)]
    if src_dim == dim:
        return sampled
    out = np.zeros((n, dim), dtype=np.float32)
    out[:, : min(src_dim, dim)] = sampled[:, : min(src_dim, dim)]
    return out


def assemble_proprio(parsed: dict, n_frames: int) -> dict:
    """Resample all proprio streams onto the top camera's first N frames (nearest-neighbour).

    Returns numpy arrays aligned 1:1 with composite frames:
      state[N,14], action[N,14]            joints+gripper, [L arm6, L grip, R arm6, R grip]
      ee_pose_state[N,32], ee_pose_action[N,32]   world-frame 4x4 (16) per arm, [L, R]
      velocity[N,14], torque[N,14]         observation streams, [L (7), R (7)]  (7 = 6 joints + gripper)
      timestamps[N], ref_times[N]
    """
    top_times_all = np.array([t for t, _ in parsed["cameras"][parsed["top_topic"]]], dtype=np.int64)
    ref_times = top_times_all[:n_frames]

    def joints_grip(arm_streams, ee_streams, side):
        for topic in (arm_streams[side], ee_streams[side]):
            if not parsed["positions"][topic]:
                raise ValueError(f"no position samples for {topic}")
        arm = _nn_resample(parsed["positions"][arm_streams[side]], ref_times, 6)
        ee = _nn_resample(parsed["positions"][ee_streams[side]], ref_times, 1)
        return np.concatenate([arm, ee], axis=1)

    state = np.concatenate(
        [joints_grip(ARM_STATE, EE_STATE, "left"), joints_grip(ARM_STATE, EE_STATE, "right")], axis=1
    )
    action = np.concatenate(
        [joints_grip(ARM_ACTION, EE_ACTION, "left"), joints_grip(ARM_ACTION, EE_ACTION, "right")], axis=1
    )
    ee_pose_state = np.concatenate(
        [_nn_resample(parsed["poses"][ARM_STATE[s]], ref_times, 16) for s in ("left", "right")], axis=1
    )
    ee_pose_action = np.concatenate(
        [_nn_resample(parsed["poses"][ARM_ACTION[s]], ref_times, 16) for s in ("left", "right")], axis=1
    )
    velocity = np.concatenate(
        [_nn_resample(parsed["velocities"][ARM_STATE[s]], ref_times, 7) for s in ("left", "right")], axis=1
    )
    torque = np.concatenate(
        [_nn_resample(parsed["torques"][ARM_STATE[s]], ref_times, 7) for s in ("left", "right")], axis=1
    )
    timestamps = ((ref_times - ref_times[0]) / 1e9).astype(np.float32)
    return {
        "state": state.astype(np.float32),
        "action": action.astype(np.float32),
        "ee_pose_state": ee_pose_state.astype(np.float32),
        "ee_pose_action": ee_pose_action.astype(np.float32),
        "velocity": velocity.astype(np.float32),
        "torque": torque.astype(np.float32),
        "timestamps": timestamps,
        "ref_times": ref_times,
    }


def write_parquet(proprio: dict, episode_index: int, task_index: int, out_path: Path) -> None:
    """Write the per-frame LeRobot v2.1 parquet. `observation.state`/`action` (14D joints+gripper) are
    the cotraining-primary keys (match molmo_yam); ee_pose/velocity/torque are auxiliary per-frame
    columns the base loader ignores unless a config requests them."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = len(proprio["timestamps"])

    def col(arr):
        return pa.array(list(arr), type=pa.list_(pa.float32()))

    table = pa.table(
        {
            "observation.state": col(proprio["state"]),
            "action": col(proprio["action"]),
            "observation.ee_pose": col(proprio["ee_pose_state"]),
            "action.ee_pose": col(proprio["ee_pose_action"]),
            "observation.velocity": col(proprio["velocity"]),
            "observation.torque": col(proprio["torque"]),
            "timestamp": pa.array(proprio["timestamps"], type=pa.float32()),
            "frame_index": pa.array(np.arange(n, dtype=np.int64)),
            "episode_index": pa.array(np.full(n, episode_index, dtype=np.int64)),
            "index": pa.array(np.arange(n, dtype=np.int64)),  # position within the episode, kept by --finalize
            "task_index": pa.array(np.full(n, task_index, dtype=np.int64)),
        }
    )
    pq.write_table(table, out_path)


def _feature_stats(arr: np.ndarray) -> dict:
    return {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(arr.shape[0])],
    }


# =============================================================================
# Per-episode driver
# =============================================================================


def _gcs_paths(episode_index: int) -> dict[str, str]:
    """Destination blobs for one episode, limited to the artifacts this run is configured to emit."""
    chunk = episode_index // CHUNKS_SIZE
    videos = f"{DST_PREFIX}/videos/chunk-{chunk:03d}"
    paths = {
        "parquet": f"{DST_PREFIX}/data/chunk-{chunk:03d}/episode_{episode_index:06d}.parquet",
        "sidecar": f"{DST_PREFIX}/meta/episode_sidecars/episode_{episode_index:06d}.json",
    }
    if EMIT_COMPOSITE:
        paths["video"] = f"{videos}/composite_{HEIGHT}x{WIDTH}/episode_{episode_index:06d}.mp4"
    if EMIT_PER_CAMERA:
        for key in CAMERA_KEYS:
            paths[f"camera_{key}"] = f"{videos}/observation.images.{key}/episode_{episode_index:06d}.mp4"
    return paths


def process_episode(bucket: storage.Bucket, ep: dict, task_index: int, *, published: tuple[int, str] | None) -> str:
    paths = _gcs_paths(ep["episode_index"])
    missing = {name: blob for name, blob in paths.items() if not bucket.blob(blob).exists()}
    if not missing:
        return "skip-exists"
    if published is not None and ("parquet" in missing or "sidecar" in missing):
        raise ValueError(f"cannot repair a published episode in place: {ep['episode_index']}")
    existing = None
    if "sidecar" not in missing:
        existing = json.loads(bucket.blob(paths["sidecar"]).download_as_bytes())
        validate_sidecar(ep, task_index, existing)
        if published is not None:
            if (existing["length"], existing["task"]) != published:
                raise ValueError(f"sidecar disagrees with published episode {ep['episode_index']}")
            _validate_parquet(bucket.blob(paths["parquet"]), existing)

    with tempfile.TemporaryDirectory(prefix=f"ep_{ep['episode_index']:06d}_", dir=SHM_ROOT) as temp_dir:
        work = Path(temp_dir)
        buf = _hf_download_bytes(ep["mcap_path"])
        parsed = parse_episode_mcap(buf)
        del buf
        wrapped, n_frames = wrap_cameras(parsed, work)

        if not parsed["instruction"].strip():
            raise ValueError(f"blank task for episode {ep['episode_index']}")
        if existing is not None and (existing["length"] != n_frames or existing["task"] != parsed["instruction"]):
            raise ValueError(f"source changed for episode {ep['episode_index']}")
        if "video" in missing:
            composite_path, _ = build_composite(wrapped, n_frames, work)
            bucket.blob(missing["video"]).upload_from_filename(
                str(composite_path), content_type="video/mp4", if_generation_match=0
            )
            composite_path.unlink()
        wanted = {key for key in CAMERA_KEYS if f"camera_{key}" in missing}
        for key, path in build_per_camera(wrapped, n_frames, work, wanted).items():
            bucket.blob(missing[f"camera_{key}"]).upload_from_filename(
                str(path), content_type="video/mp4", if_generation_match=0
            )

        # The proprio decode and the annotation fetch feed only the parquet and the sidecar, so a
        # video-only backfill over an already-converted dataset skips both.
        if not ({"parquet", "sidecar"} & set(missing)):
            return "ok"
        proprio = assemble_proprio(parsed, n_frames)
        parquet_path = work / "episode.parquet"
        write_parquet(proprio, ep["episode_index"], task_index, parquet_path)

        # Subtask language: present only for annotated episodes (~33% of train); [] otherwise.
        action_config: list[dict] = []
        if ep.get("annotation_path"):
            action_config = parse_annotations(_hf_download_bytes(ep["annotation_path"]), proprio["ref_times"])

        sidecar = {
            "episode_index": ep["episode_index"],
            "length": int(n_frames),
            "task": parsed["instruction"],
            "task_index": task_index,
            "split": ep["split"],
            "uuid": ep["uuid"],
            "action_config": action_config,
            "camera_intrinsics": parsed["calibration"],
            "stats": {
                "observation.state": _feature_stats(proprio["state"]),
                "action": _feature_stats(proprio["action"]),
                "observation.ee_pose": _feature_stats(proprio["ee_pose_state"]),
                "action.ee_pose": _feature_stats(proprio["ee_pose_action"]),
                "observation.velocity": _feature_stats(proprio["velocity"]),
                "observation.torque": _feature_stats(proprio["torque"]),
            },
        }
        # A retry that repairs just one half must not pair a fresh conversion with different rows.
        if "parquet" not in missing:
            import pyarrow.parquet as pq

            with bucket.blob(paths["parquet"]).open("rb") as source:
                if not pq.ParquetFile(source).read().equals(pq.ParquetFile(parquet_path).read()):
                    raise ValueError(f"existing parquet differs for episode {ep['episode_index']}")
        elif existing is not None and existing != sidecar:
            raise ValueError(f"existing sidecar differs for episode {ep['episode_index']}")
        if "parquet" in missing:
            bucket.blob(missing["parquet"]).upload_from_filename(str(parquet_path), if_generation_match=0)
        if "sidecar" in missing:
            bucket.blob(missing["sidecar"]).upload_from_string(
                json.dumps(sidecar), content_type="application/json", if_generation_match=0
            )
        return "ok"


# =============================================================================
# Finalize: assemble meta/ from per-episode sidecars
# =============================================================================


def _video_feature(height: int, width: int) -> dict:
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channel"],
        "video_info": {"video.fps": float(FPS), "video.codec": "h264", "video.pix_fmt": "yuv420p"},
    }


def _info_json(total_episodes: int, total_frames: int, task_count: int, total_chunks: int) -> dict:
    videos = {}
    if EMIT_COMPOSITE:
        videos[f"observation.images.composite_{HEIGHT}x{WIDTH}"] = _video_feature(HEIGHT, WIDTH)
    if EMIT_PER_CAMERA:
        for key in CAMERA_KEYS:
            videos[f"observation.images.{key}"] = _video_feature(PER_CAMERA_HEIGHT, PER_CAMERA_WIDTH)
    return {
        "codebase_version": "v2.1",
        "robot_type": "yam_bimanual",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": task_count,
        "total_videos": total_episodes * len(videos),
        "total_chunks": total_chunks,
        "chunks_size": CHUNKS_SIZE,
        "fps": FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            **{name: {"dtype": "float32", "shape": [width], "names": None} for name, width in _VECTOR_WIDTHS.items()},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            **{name: {"dtype": "int64", "shape": [1], "names": None} for name in _INDEX_COLUMNS},
            **videos,
        },
    }


def validate_sidecar(ep: dict, task_index: int, row: dict) -> None:
    i = ep["episode_index"]
    if (
        any(type(row.get(k)) is not int for k in ("episode_index", "task_index", "length"))
        or any(row.get(k) != ep[k] for k in ("episode_index", "uuid", "split"))
        or row["task_index"] != task_index
        or row["length"] <= 0
    ):
        raise ValueError(f"sidecar disagrees with episode index or has invalid length for episode {i}")
    if not isinstance(row.get("task"), str) or not row["task"].strip():
        raise ValueError(f"blank task for episode {i}")


def _validate_parquet(blob: storage.Blob, row: dict) -> None:
    with blob.open("rb", chunk_size=65536) as source:
        validate_parquet(source, row)


def validate_parquet(source: BinaryIO, row: dict) -> None:
    """Check the physical schema and every frame's indices against the expected episode."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Read the physical types from the footer before projecting just the index columns.
    # Vectors are variable-length Arrow lists, so their row widths are not in the schema.
    required = {
        **dict.fromkeys(_VECTOR_WIDTHS, pa.list_(pa.float32())),
        "timestamp": pa.float32(),
        **dict.fromkeys(_INDEX_COLUMNS, pa.int64()),
    }
    episode = row["episode_index"]
    parquet = pq.ParquetFile(source)
    schema = parquet.schema_arrow
    for name, dtype in required.items():
        column = schema.get_field_index(name)
        if column < 0 or schema.field(column).type != dtype:
            raise ValueError(f"episode {episode}: invalid parquet schema, expected one {name} column of type {dtype}")
    table = parquet.read(columns=list(_INDEX_COLUMNS), use_threads=False)
    if len(table) != row["length"]:
        raise ValueError(f"episode {episode}: invalid parquet length")
    positions = np.arange(row["length"])
    for name in _INDEX_COLUMNS:
        col = table[name]
        expected = positions if name in ("frame_index", "index") else row[name]
        if col.null_count or not np.all(col.to_numpy() == expected):
            raise ValueError(f"episode {episode}: invalid parquet {name}")


def _publish_metadata(bucket: storage.Bucket, documents: dict[str, str], info: dict) -> None:
    """Create info.json last. Resume an interrupted publish only if every existing file matches."""
    prefix = f"{DST_PREFIX}/meta/"
    published = bucket.blob(prefix + "info.json").exists()
    pending = {}
    for name, text in (*documents.items(), ("info.json", json.dumps(info, indent=2))):
        blob = bucket.blob(prefix + name)
        if blob.exists():
            if blob.download_as_bytes() != text.encode():
                raise ValueError(f"refusing to replace different metadata at {blob.name}")
        elif published:
            raise ValueError(f"published dataset missing {blob.name}")
        else:
            pending[name] = text
    for name, text in pending.items():
        bucket.blob(prefix + name).upload_from_string(text, if_generation_match=0)


def finalize(bucket: storage.Bucket, excluded: frozenset[int] = frozenset()) -> None:
    index = json.loads(bucket.blob(f"{DST_PREFIX}/meta/episode_index.json").download_as_bytes())
    episodes, task_indices = _selection(index, excluded)
    prefix = f"{DST_PREFIX}/meta/episode_sidecars/"
    sidecar_blobs = {b.name: b for b in bucket.list_blobs(prefix=prefix)}
    expected = {_gcs_paths(ep["episode_index"])["sidecar"] for ep in episodes}
    missing = expected - sidecar_blobs.keys()
    extra = sidecar_blobs.keys() - expected
    if missing or extra:
        raise ValueError(
            f"sidecar mismatch: {len(missing)} missing {sorted(missing)[:5]}, {len(extra)} unexpected {sorted(extra)[:5]}"
        )
    videos = {
        b.name
        for b in bucket.list_blobs(prefix=f"{DST_PREFIX}/videos/", fields="items(name,size),nextPageToken")
        if b.size
    }

    def read_episode(ep: dict) -> dict:
        paths = _gcs_paths(ep["episode_index"])
        for key, path in paths.items():
            if key not in ("parquet", "sidecar") and path not in videos:
                raise ValueError(f"missing or empty video {path}")
        row = json.loads(sidecar_blobs[paths["sidecar"]].download_as_bytes())
        validate_sidecar(ep, task_indices[ep["task"]], row)
        _validate_parquet(bucket.blob(paths["parquet"]), row)
        return row

    print(f"[finalize] checking {len(episodes)} episodes...", flush=True)
    tasks: dict[int, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        sidecars = list(pool.map(read_episode, episodes))
    for row in sidecars:
        task_id, task = row["task_index"], row["task"]
        if tasks.setdefault(task_id, task) != task:
            raise ValueError(f"conflicting instructions for task_index {task_id}")
    if len(set(tasks.values())) != len(tasks):
        raise ValueError("duplicate instruction for different task indices")
    total_frames = sum(s["length"] for s in sidecars)

    episodes_lines = []
    stats_lines = []
    intrinsics_lines = []
    num_annotated = 0
    for s in sidecars:
        action_config = s.get("action_config", [])
        num_annotated += 1 if action_config else 0
        # episodes.jsonl carries the standard LeRobot fields plus action_config (subtask segments,
        # [] for unannotated episodes); the loader ignores the extra key, the clip-index builder uses it.
        episodes_lines.append(
            json.dumps(
                {
                    "episode_index": s["episode_index"],
                    "tasks": [s["task"]],
                    "length": s["length"],
                    "action_config": action_config,
                }
            )
        )
        stats_lines.append(json.dumps({"episode_index": s["episode_index"], "stats": s["stats"]}))
        intrinsics_lines.append(
            json.dumps(
                {
                    "episode_index": s["episode_index"],
                    "camera_intrinsics": s.get("camera_intrinsics", {}),
                }
            )
        )
    tasks_lines = [json.dumps({"task_index": i, "task": tasks[i]}) for i in sorted(tasks)]
    chunks = {ep["episode_index"] // CHUNKS_SIZE for ep in episodes}
    info = _info_json(len(sidecars), total_frames, len(tasks), len(chunks))
    _publish_metadata(
        bucket,
        {
            "episodes.jsonl": "\n".join(episodes_lines) + "\n",
            "episodes_stats.jsonl": "\n".join(stats_lines) + "\n",
            "tasks.jsonl": "\n".join(tasks_lines) + "\n",
            "camera_intrinsics.jsonl": "\n".join(intrinsics_lines) + "\n",
        },
        info,
    )
    print(
        f"[finalize] wrote meta/: {len(sidecars)} episodes ({num_annotated} with subtask annotations), "
        f"{total_frames} frames, {len(tasks)} tasks",
        flush=True,
    )


# =============================================================================
# Multi-host driver
# =============================================================================


def _worker_index() -> int:
    if "WORKER_INDEX" in os.environ:
        return int(os.environ["WORKER_INDEX"])
    req = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number",
        headers={"Metadata-Flavor": "Google"},
    )
    return int(urllib.request.urlopen(req, timeout=10).read().decode().strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true", help="Assemble meta/ from sidecars and exit.")
    parser.add_argument(
        "--local-mcap",
        type=str,
        default=None,
        help="Convert one local episode.mcap to ./abc_local_out/ and exit (validation).",
    )
    parser.add_argument(
        "--exclude-episode-index",
        type=int,
        action="append",
        default=[],
        help="Explicitly omit one unavailable index, repeat as needed on workers and finalizer.",
    )
    args = parser.parse_args()
    excluded = frozenset(args.exclude_episode_index)

    if args.local_mcap:
        _local_convert(Path(args.local_mcap))
        return

    bucket_name = os.environ.get("ABC_BUCKET", "").strip()
    if not bucket_name or "/" in bucket_name:
        parser.error("set ABC_BUCKET to the destination bucket name without gs:// or a path")

    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    if args.finalize:
        finalize(bucket, excluded)
        return
    _run_worker(bucket, excluded)


def _published_rows(
    bucket: storage.Bucket, episodes: list[dict], task_indices: dict[str, int]
) -> dict[int, tuple[int, str]]:
    """An existing publication allows only video backfills for the original selection."""
    prefix = f"{DST_PREFIX}/meta/"
    info = json.loads(bucket.blob(prefix + "info.json").download_as_bytes())
    if len(episodes) != info["total_episodes"]:
        raise ValueError("episode selection differs from published dataset")
    return validate_published_rows(
        episodes,
        task_indices,
        info,
        bucket.blob(prefix + "tasks.jsonl").download_as_bytes().splitlines(),
        bucket.blob(prefix + "episodes.jsonl").download_as_bytes().splitlines(),
    )


def validate_published_rows(
    episodes: list[dict],
    task_indices: dict[str, int],
    info: dict,
    task_lines: Iterable[bytes],
    episode_lines: Iterable[bytes],
) -> dict[int, tuple[int, str]]:
    """Join published episode IDs to the source folders, preserving holes in both ID spaces."""
    tasks = {}
    for line in task_lines:
        task = json.loads(line)
        task_id, text = task["task_index"], task["task"]
        if type(task_id) is not int or task_id in tasks:
            raise ValueError("invalid or duplicate published task index")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"blank published task {task_id}")
        tasks[task_id] = text
    if len(tasks) != info["total_tasks"] or len(set(tasks.values())) != len(tasks):
        raise ValueError("inconsistent published task count or duplicate instruction")
    expected = {ep["episode_index"]: task_indices[ep["task"]] for ep in episodes}
    rows = {}
    used = set()
    for line in episode_lines:
        row = json.loads(line)
        i = row["episode_index"]
        if type(i) is not int or i in rows or i not in expected:
            raise ValueError(f"published episode {i} disagrees with selection or is duplicated")
        task_id = expected[i]
        if task_id not in tasks or row["tasks"] != [tasks[task_id]]:
            raise ValueError(f"published episode {i} disagrees with folder-derived task index {task_id}")
        if type(row["length"]) is not int or row["length"] <= 0:
            raise ValueError(f"invalid length for episode {i}")
        rows[i] = (row["length"], tasks[task_id])
        used.add(task_id)
    if not rows or len(rows) != info["total_episodes"] or used != tasks.keys():
        raise ValueError("published episode count or task coverage disagrees with metadata")
    if sum(length for length, _ in rows.values()) != info["total_frames"]:
        raise ValueError("published episode lengths disagree with total_frames")
    return rows


def _run_worker(bucket: storage.Bucket, excluded: frozenset[int]) -> None:
    # SHARD_OFFSET lets two pods share one NUM_SHARDS space: pod-0 launches with SHARD_OFFSET=0 and
    # pod-1 with SHARD_OFFSET=4 (each host's agent-worker-number is 0..3), giving global shards 0..7.
    shard = _worker_index() + int(os.environ.get("SHARD_OFFSET", "0"))
    if not 0 <= shard < NUM_SHARDS or NUM_WORKERS <= 0:
        raise ValueError(f"invalid shard {shard}/{NUM_SHARDS} or NUM_WORKERS={NUM_WORKERS}")
    if OVERWRITE:
        raise ValueError("OVERWRITE is unsafe for a multi-file episode. Use a fresh ABC_DST_PREFIX.")
    SHM_ROOT.mkdir(parents=True, exist_ok=True)
    published = {}
    if bucket.blob(f"{DST_PREFIX}/meta/info.json").exists():
        index = json.loads(bucket.blob(f"{DST_PREFIX}/meta/episode_index.json").download_as_bytes())
        episodes, task_to_index = _selection(index, excluded)
        published = _published_rows(bucket, episodes, task_to_index)
    else:
        episodes, task_to_index = _selection(enumerate_episodes(bucket), excluded)
    mine = [e for e in episodes if e["episode_index"] % NUM_SHARDS == shard]
    limit = int(os.environ.get("LIMIT", "0"))
    if limit > 0:
        mine = mine[:limit]  # smoke-test slice; with a large NUM_SHARDS this strides across all tasks
    print(
        f"[worker {shard}/{NUM_SHARDS}] {len(episodes)} episodes total, {len(mine)} assigned, {NUM_WORKERS} workers",
        flush=True,
    )

    counts: dict[str, int] = {}
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        futures = {
            pool.submit(
                process_episode, bucket, e, task_to_index[e["task"]], published=published.get(e["episode_index"])
            ): e
            for e in mine
        }
        for done, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            try:
                status = fut.result()
            except Exception as e:
                status = "error"
                print(f"[worker {shard}] ERROR {futures[fut]['episode_index']}: {e}", file=sys.stderr, flush=True)
            counts[status] = counts.get(status, 0) + 1
            if done % 25 == 0 or done == len(mine):
                rate = done / (time.time() - started)
                print(
                    f"[worker {shard}] {done}/{len(mine)} ({rate:.2f} ep/s) {dict(sorted(counts.items()))}", flush=True
                )
    if counts.get("error"):
        raise RuntimeError(f"worker {shard}: {counts['error']} episodes failed")
    print(f"[worker {shard}] FINISHED {dict(sorted(counts.items()))}", flush=True)


def _local_convert(mcap_path: Path) -> None:
    """Convert one local episode.mcap to ./abc_local_out/ for validation (no GCS, no HF)."""
    out_dir = Path("abc_local_out")
    out_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as temp_dir:
        work = Path(temp_dir)
        buf = mcap_path.read_bytes()
        parsed = parse_episode_mcap(buf)
        wrapped, n_frames = wrap_cameras(parsed, work)
        composite_path, _ = build_composite(wrapped, n_frames, work)
        proprio = assemble_proprio(parsed, n_frames)
        write_parquet(proprio, 0, 0, out_dir / "episode_000000.parquet")
        shutil.copy(composite_path, out_dir / "episode_000000.mp4")
        for key, path in build_per_camera(wrapped, n_frames, work, CAMERA_KEYS).items():
            shutil.copy(path, out_dir / f"episode_000000_{key}.mp4")
    # Subtask annotations from a sibling annotation.mcap, if present.
    ann_path = mcap_path.parent / "annotation.mcap"
    action_config = parse_annotations(ann_path.read_bytes(), proprio["ref_times"]) if ann_path.is_file() else []
    print(f"top_topic={parsed['top_topic']} formats={parsed['cam_format']}")
    print(f"instruction={parsed['instruction']!r}")
    print(
        f"n_frames={n_frames} state={proprio['state'].shape} action={proprio['action'].shape} "
        f"ee_pose={proprio['ee_pose_state'].shape} velocity={proprio['velocity'].shape} torque={proprio['torque'].shape}"
    )
    print(f"state[0]={np.round(proprio['state'][0], 4).tolist()}")
    print(f"camera_intrinsics keys={list(parsed['calibration'])}")
    for cam, cal in parsed["calibration"].items():
        print(
            f"  {cam}: {cal['width']}x{cal['height']} model={cal['distortion_model']} K[:3]={[round(x, 2) for x in (cal['K'] or [])[:3]]}"
        )
    print(f"action_config ({len(action_config)} subtasks):")
    for seg in action_config:
        print(f"  [{seg['start_frame']:5d}-{seg['end_frame']:5d}] {seg['action_text']!r}")
    print("camera frame counts: " + ", ".join(f"{t}={len(parsed['cameras'][t])}" for t in parsed["cameras"]))
    print(f"wrote {out_dir}/episode_000000.mp4 + .parquet")


if __name__ == "__main__":
    main()
