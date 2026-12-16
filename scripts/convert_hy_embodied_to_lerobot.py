#!/usr/bin/env python3
"""Convert Tencent's Hy-Embodied-0.5-VLA-Data into LeRobot v2.1 datasets, streaming from Hugging Face.

The release (`tencent/Hy-Embodied-0.5-VLA-Data`, pinned to `REVISION`) is 22 Lance tables of about 100 hours each.
Every row is one 30 Hz frame of one episode: `observation_state` (per hand x, y, z, qx, qy, qz, qw, gripper; left hand
first), `action` (the two gripper values again), `task_index` (a per-frame task label from the release's 993), and one
240x424 JPEG per camera (`cam_high`, the fixed top-down camera; `cam_left_wrist`; `cam_right_wrist`). Each table
becomes one LeRobot v2.1 dataset of the same name:
  - Episodes. Numbered by position (0..N-1) in the order of the release's `episode_index`, which the table's rows
    hold contiguously. The release's metadata lists 169 episodes (tables 006, 014, 019) that have no rows; they are
    planned as skipped. Episodes are located by their rows, never by the metadata's `dataset_from_index`, which counts
    those missing episodes.
  - Cameras. Each camera is encoded to H.264 at its own 240x424, frame i = row i. Every encoded frame is compared with
    a thumbnail of its source frame, so a dropped or shifted frame fails the episode. A JPEG that does not decode
    fully keeps the previous readable frame in the video and is marked in `observation.unreadable_frame`; a frame that
    repeats the previous one byte for byte is marked in `observation.repeated_frame`.
  - Rows. Every source row: `observation.state` and `action` as released, `task_index` as released (`meta/tasks.jsonl`
    lists all 993 labels under their release index), and `timestamp` = frame_index / 30.

Steps:
    plan      reads each table's `episode_index`, `frame_index` and `task_index` columns, checks that every episode's
              rows are contiguous and in frame order, and writes `<output>/_conversion/plan/<table>.json`
    convert   converts the given slots (runs of consecutive episodes of one table of about `ROWS_PER_SLOT` rows), or a
              machine's share of them (balanced by rows, longest first); an episode whose sidecar exists from this
              converter version is skipped, so a slot can be rerun after a preemption
    finalize  checks every planned episode was written, by a listing, and writes each table's `meta/` and a manifest

Run with an environment that has `pylance` (for example `uv run --no-project --with pylance --with av ...`); the
Hugging Face token, if any, is read from `HF_TOKEN`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import concurrent.futures
import dataclasses
import hashlib
import heapq
import io
import json
import logging
import multiprocessing
import os
import subprocess
import tempfile
import time
from typing import Any

import av
import cv2
from etils import epath
import imageio_ffmpeg
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

# Written into every episode's sidecar; a rerun redoes episodes written by another version.
CONVERTER_VERSION = 2
REPO_ID = "tencent/Hy-Embodied-0.5-VLA-Data"
REVISION = "80cb414b241823a9a276fe3bb67831cd088cb1c5"
TABLES = tuple(f"table_{index:03d}" for index in range(22))
FPS = 30
HEIGHT, WIDTH = 240, 424
# Release column -> LeRobot camera key.
CAMERAS = {
    "observation_images_cam_high": "cam_high",
    "observation_images_cam_left_wrist": "cam_left_wrist",
    "observation_images_cam_right_wrist": "cam_right_wrist",
}
SCALAR_COLUMNS = ("episode_index", "frame_index", "timestamp", "task_index", "observation_state", "action")
STATE_NAMES = [
    f"{hand}_{name}" for hand in ("left", "right") for name in ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper")
]
# A slot is a run of consecutive episodes of about this many rows (~1.5 min on one core); a longer episode is one slot.
ROWS_PER_SLOT = 2000
SLOTS_PER_WORKER = 2
CRF = 18
PRESET = "veryfast"
KEYFRAME_INTERVAL = FPS
THUMBNAIL_SHAPE = (24, 32)
MAX_FRAME_ERROR = 12.0
SHIFT_FRAMES = 2
SHIFT_MARGIN = 0.5
SHIFT_RATIO = 0.8
MAX_TIMESTAMP_ERROR_S = 1e-3
# Hugging Face reads: a rate limit lasts one fixed 5-minute window; dropped connections are retried sooner.
MAX_ATTEMPTS = 8
# Rows of one camera read per request (~7 MB of JPEGs).
FETCH_ROWS = 256
RATE_LIMIT_WINDOW_SECONDS = 300
RETRY_SECONDS = 20
TRANSIENT_ERROR_MARKERS = ("temporary", "error sending request", "timed out", "Connection reset", "502", "503", "504")


def require_pinned_revision() -> None:
    """Raise unless the release's main branch is still `REVISION`: Lance's Hugging Face reader takes no revision, so
    tables are read from main and the pin is checked instead."""
    from huggingface_hub import HfApi

    main = HfApi().dataset_info(REPO_ID, revision="main").sha
    if main != REVISION:
        raise RuntimeError(f"{REPO_ID} main is now {main}, not the pinned {REVISION}")


def table_uri(table: str, source_root: str | None = None) -> str:
    """The table's Lance dataset on Hugging Face, or under `source_root` when the release is read from a copy (whose
    files the copy checked against the release's SHA-256s)."""
    if source_root is not None:
        return f"{source_root.rstrip('/')}/{table}/{table}.lance"
    return f"hf://datasets/{REPO_ID}/{table}/{table}.lance"


def open_table(table: str, source_root: str | None = None):
    """The table's Lance dataset: over Hugging Face (main, checked against `REVISION` by `require_pinned_revision`),
    resolving each data file's URL once to stay within the hub's request quota, or from a copy under `source_root`."""
    import lance

    if source_root is not None:
        return lance.dataset(table_uri(table, source_root))
    options = {"hf_enable_resolve_cache": "true"}
    if os.environ.get("HF_TOKEN"):
        options["hf_token"] = os.environ["HF_TOKEN"]
    return lance.dataset(table_uri(table), storage_options=options)


# =============================================================================
# Plan
# =============================================================================


def plan_episodes(
    episode_index: np.ndarray, frame_index: np.ndarray, metadata_lengths: dict[int, int]
) -> tuple[list[dict], list[dict]]:
    """Episodes of one table from its rows, in row order: each episode's release index, first row and length.

    Raises unless every episode's rows are contiguous, start at frame 0, count up by one, and match the length in
    the release's metadata. Episodes the metadata lists without rows come back as skipped.
    """
    if len(episode_index) == 0:
        raise ValueError("the table has no rows")
    starts = np.concatenate([[0], np.flatnonzero(np.diff(episode_index) != 0) + 1])
    ends = np.concatenate([starts[1:], [len(episode_index)]])
    source_indices = episode_index[starts]
    if len(np.unique(source_indices)) != len(source_indices):
        raise ValueError("an episode's rows are not contiguous")
    if not (np.diff(source_indices) > 0).all():
        raise ValueError("the rows are not in episode order")
    episodes = []
    for position, (start, end, source) in enumerate(zip(starts, ends, source_indices, strict=True)):
        frames = frame_index[start:end]
        if frames[0] != 0 or not (np.diff(frames) == 1).all():
            raise ValueError(f"episode {source}: frame_index does not run 0..{end - start - 1}")
        if metadata_lengths.get(int(source)) != end - start:
            raise ValueError(f"episode {source}: {end - start} rows, metadata {metadata_lengths.get(int(source))}")
        episodes.append({"position": position, "source_episode_index": int(source), "row_start": int(start),
                         "length": int(end - start)})  # fmt: skip
    present = set(source_indices.tolist())
    skipped = [
        {"source_episode_index": index, "length": length, "reason": "listed in the release's metadata, no rows"}
        for index, length in sorted(metadata_lengths.items())
        if index not in present
    ]
    return episodes, skipped


def slots(episodes_by_table: dict[str, list[dict]]) -> list[tuple[str, int, int]]:
    """Every slot as (table, first position, end position), tables in order: runs of consecutive episodes that stop
    once they reach `ROWS_PER_SLOT` rows, so one long episode is a slot of its own and no slot keeps one process busy
    much longer than the longest episode."""
    result = []
    for table, episodes in sorted(episodes_by_table.items()):
        start, rows = 0, 0
        for position, episode in enumerate(episodes):
            rows += episode["length"]
            if rows >= ROWS_PER_SLOT:
                result.append((table, start, position + 1))
                start, rows = position + 1, 0
        if start < len(episodes):
            result.append((table, start, len(episodes)))
    return result


def slot_rows(episodes_by_table: dict[str, list[dict]], slot: tuple[str, int, int]) -> int:
    table, start, end = slot
    return sum(episode["length"] for episode in episodes_by_table[table][start:end])


def machine_slots(episodes_by_table: dict[str, list[dict]], num_machines: int) -> list[list[int]]:
    """Slot indices per machine. A machine reads few tables, since each process opens every table it reads and each
    open lists the table's versions through the hub's API (500 calls per 5 minutes per address): with at least as many
    machines as tables, each table goes to its own `num_machines / num_tables` machines; with fewer, each machine
    takes `num_tables / num_machines` whole tables. Within a group, longest slots first, each to its machine with the
    fewest rows so far. Each machine's list is longest first, the order its processes take them."""
    tables = sorted(episodes_by_table)
    if num_machines % len(tables) == 0:
        machines_per_table = num_machines // len(tables)
        groups = [
            ([table], range(position * machines_per_table, (position + 1) * machines_per_table))
            for position, table in enumerate(tables)
        ]
    elif len(tables) % num_machines == 0:
        tables_per_machine = len(tables) // num_machines
        groups = [
            (tables[machine * tables_per_machine : (machine + 1) * tables_per_machine], range(machine, machine + 1))
            for machine in range(num_machines)
        ]
    else:
        raise ValueError(f"{num_machines} machines do not split evenly over {len(tables)} tables")
    all_slots = slots(episodes_by_table)
    rows = [slot_rows(episodes_by_table, slot) for slot in all_slots]
    assigned: list[list[int]] = [[] for _ in range(num_machines)]
    for group_tables, machines in groups:
        load = [(0, machine) for machine in machines]
        group_slots = [index for index, slot in enumerate(all_slots) if slot[0] in group_tables]
        for index in sorted(group_slots, key=lambda i: (-rows[i], i)):
            machine_load, machine = heapq.heappop(load)
            assigned[machine].append(index)
            heapq.heappush(load, (machine_load + rows[index], machine))
    return assigned


def plan(args: argparse.Namespace) -> None:
    from huggingface_hub import HfFileSystem
    import pandas as pd

    require_pinned_revision()
    output_root = epath.Path(args.output_root)
    plan_dir = output_root / "_conversion" / "plan"
    plan_dir.mkdir(parents=True, exist_ok=True)

    def plan_table(table: str) -> str:
        dataset = with_retries(lambda: open_table(table), table)
        columns = with_retries(
            lambda: dataset.to_table(columns=["episode_index", "frame_index"]).to_pandas(), f"{table} rows"
        )
        metadata_path = f"hf://datasets/{REPO_ID}@{REVISION}/{table}/meta/episodes/chunk-000/file-000.parquet"
        metadata = pd.read_parquet(io.BytesIO(HfFileSystem().read_bytes(metadata_path)))
        lengths = dict(zip(metadata["episode_index"].astype(int), metadata["length"].astype(int), strict=True))
        episodes, skipped = plan_episodes(
            columns["episode_index"].to_numpy(), columns["frame_index"].to_numpy(), lengths
        )
        (plan_dir / f"{table}.json").write_text(json.dumps({"table": table, "revision": REVISION,
                                                            "episodes": episodes, "skipped": skipped}))  # fmt: skip
        return f"{table} {len(episodes)} episodes {sum(e['length'] for e in episodes)} rows {len(skipped)} skipped"

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for line in pool.map(plan_table, args.tables or TABLES):
            print(line, flush=True)


def load_plan(output_root: epath.Path, tables: Sequence[str] = TABLES) -> dict[str, dict]:
    return {table: json.loads((output_root / "_conversion" / "plan" / f"{table}.json").read_text()) for table in tables}


# =============================================================================
# Convert
# =============================================================================


@dataclasses.dataclass(frozen=True)
class SourceEpisode:
    """One episode's rows as read from the release."""

    scalars: dict[str, np.ndarray]
    images: dict[str, list[bytes]]


def with_retries[T](read: Callable[[], T], what: str) -> T:
    """`read()`, retried on the hub's transient failures: a rate limit waits out its 5-minute window, a dropped
    connection waits `RETRY_SECONDS`. Other errors and the last attempt's error propagate."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return read()
        except (OSError, ValueError) as error:
            message = str(error)
            rate_limited = "RateLimited" in message
            transient = rate_limited or any(marker in message for marker in TRANSIENT_ERROR_MARKERS)
            if not transient or attempt == MAX_ATTEMPTS - 1:
                raise
            wait = RATE_LIMIT_WINDOW_SECONDS if rate_limited else RETRY_SECONDS
            logging.warning("%s: attempt %d failed (%s), retrying in %d s", what, attempt + 1, message[:200], wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def fetch_episode(dataset, episode: dict) -> SourceEpisode:
    """The episode's rows, read in runs of `FETCH_ROWS` rows per camera. The hub drops long responses under load, so
    each run is a short read retried on its own instead of one read of up to a gigabyte retried whole."""
    rows = list(range(episode["row_start"], episode["row_start"] + episode["length"]))
    name = f"episode {episode['source_episode_index']}"
    table = with_retries(lambda: dataset.take(rows, columns=list(SCALAR_COLUMNS)), name)
    scalars = {}
    for column in SCALAR_COLUMNS:
        values = table.column(column).to_numpy(zero_copy_only=False)
        scalars[column] = np.stack(values) if values.dtype == object else values
    images = {}
    for column in CAMERAS:
        images[column] = []
        for start in range(0, len(rows), FETCH_ROWS):
            run = rows[start : start + FETCH_ROWS]
            images[column] += with_retries(
                lambda run=run, column=column: dataset.take(run, columns=[column]).column(0).to_pylist(),
                f"{name} {column} rows {start}..{start + len(run) - 1}",
            )
    return SourceEpisode(scalars=scalars, images=images)


def decode_jpeg(data: bytes) -> np.ndarray | None:
    """The frame as RGB, or None when the JPEG does not decode completely (truncated or corrupt data)."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            frame = np.asarray(image.convert("RGB"))
    except (OSError, SyntaxError, ValueError):
        return None
    return frame if frame.shape == (HEIGHT, WIDTH, 3) else None


def thumbnail(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, THUMBNAIL_SHAPE[::-1], interpolation=cv2.INTER_AREA).astype(np.float32)


def encode_camera(images: Sequence[bytes], workdir: str, name: str) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a camera's JPEGs to H.264; returns the video, which frames repeat the previous one byte for byte, which
    did not decode (shown as the previous readable frame; before the first readable frame, the first readable frame),
    and the thumbnails of the frames encoded. Frames are decoded and piped to the encoder one at a time, so memory
    does not grow with the episode's length."""
    repeated = np.array([index > 0 and images[index] == images[index - 1] for index in range(len(images))])
    unreadable = np.zeros(len(images), dtype=bool)
    first_readable = None
    for data in images:
        first_readable = decode_jpeg(data)
        if first_readable is not None:
            break
    if first_readable is None:
        raise ValueError(f"{name}: no frame decodes")
    target = os.path.join(workdir, f"{name}.mp4")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", PRESET, "-crf", str(CRF), "-pix_fmt", "yuv420p", "-threads", "1",
        "-g", str(KEYFRAME_INTERVAL), "-keyint_min", str(KEYFRAME_INTERVAL), "-sc_threshold", "0",
        "-an", "-movflags", "+faststart", target,
    ]  # fmt: skip
    thumbnails = np.zeros((len(images), *THUMBNAIL_SHAPE), dtype=np.float32)
    previous = first_readable
    with tempfile.TemporaryFile() as stderr:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=stderr)
        assert encoder.stdin is not None
        try:
            for index, data in enumerate(images):
                frame = decode_jpeg(data)
                unreadable[index] = frame is None
                shown = previous if frame is None else frame
                previous = shown
                thumbnails[index] = thumbnail(shown)
                encoder.stdin.write(shown.tobytes())
        finally:
            encoder.stdin.close()
            code = encoder.wait()
        if code != 0:
            stderr.seek(0)
            raise RuntimeError(f"{name}: ffmpeg failed: {stderr.read().decode()[-2000:]}")
    with open(target, "rb") as file:
        return file.read(), repeated, unreadable, thumbnails


def check_video(video: bytes, thumbnails: np.ndarray, name: str) -> float:
    """Decode the video and check that frame i is source frame i; returns the mean absolute difference.

    A frame far from its source frame (MAX_FRAME_ERROR) fails, and so does a video that matches its source clearly
    better when shifted by up to SHIFT_FRAMES frames either way: consecutive frames can differ by less than any fixed
    threshold, but a lost or doubled frame in a moving video makes a shifted comparison the closest.
    """
    with av.open(io.BytesIO(video)) as container:
        stream = container.streams.video[0]
        decoded = np.stack([thumbnail(frame.to_ndarray(format="rgb24")) for frame in container.decode(stream)])
    if len(decoded) != len(thumbnails):
        raise RuntimeError(f"{name}: the video has {len(decoded)} frames for {len(thumbnails)} rows")
    errors = np.abs(decoded - thumbnails).mean(axis=(1, 2))
    if errors.max() > MAX_FRAME_ERROR:
        raise RuntimeError(f"{name}: encoded frame {int(errors.argmax())} is {errors.max():.1f} from its source frame")
    rows = len(thumbnails)
    if rows <= 2 * SHIFT_FRAMES:
        return float(errors.mean())
    window = slice(SHIFT_FRAMES, rows - SHIFT_FRAMES)
    aligned = float(errors[window].mean())
    for shift in (offset for offset in range(-SHIFT_FRAMES, SHIFT_FRAMES + 1) if offset):
        shifted_window = slice(SHIFT_FRAMES + shift, rows - SHIFT_FRAMES + shift)
        shifted = float(np.abs(decoded[shifted_window] - thumbnails[window]).mean())
        if shifted < aligned - SHIFT_MARGIN and shifted < SHIFT_RATIO * aligned:
            raise RuntimeError(f"{name}: the video matches its source better shifted by {shift} frames "
                               f"({shifted:.2f} against {aligned:.2f}): a shifted or lost frame")  # fmt: skip
    return float(errors.mean())


def feature_stats(array: np.ndarray) -> dict:
    array = np.asarray(array, dtype=np.float64)
    array = array.reshape(len(array), int(np.prod(array.shape[1:], dtype=np.int64)))
    return {
        "min": np.nanmin(array, axis=0).tolist(),
        "max": np.nanmax(array, axis=0).tolist(),
        "mean": np.nanmean(array, axis=0).tolist(),
        "std": np.nanstd(array, axis=0).tolist(),
        "count": [int(array.shape[0])],
    }


def chunk_name(position: int) -> str:
    return f"chunk-{position // 1000:03d}"


def sidecar_path(output_root: epath.Path, table: str, position: int) -> epath.Path:
    return output_root / "_conversion" / "episodes" / table / f"episode_{position:06d}.json"


def convert_episode(
    output_root: epath.Path, table: str, episode: dict, fetch: Callable[[dict], SourceEpisode], frame_offset: int
) -> bool:
    """Write one planned episode: three videos, a data file, and a sidecar written last. Returns False when this
    converter version already wrote it."""
    position = episode["position"]
    name = f"{table} episode {position} (release episode {episode['source_episode_index']})"
    sidecar = sidecar_path(output_root, table, position)
    if sidecar.exists():
        written = json.loads(sidecar.read_text())
        if (
            written.get("converter_version") == CONVERTER_VERSION
            and written["source_episode_index"] == episode["source_episode_index"]
        ):
            return False
    rows = episode["length"]
    source = fetch(episode)
    scalars = source.scalars
    if not (scalars["episode_index"] == episode["source_episode_index"]).all():
        raise RuntimeError(f"{name}: rows of episodes {np.unique(scalars['episode_index'])[:5]}")
    if not (scalars["frame_index"] == np.arange(rows)).all():
        raise RuntimeError(f"{name}: frame_index does not run 0..{rows - 1}")
    timestamp_error = float(np.abs(scalars["timestamp"] - np.arange(rows) / FPS).max())
    if timestamp_error > MAX_TIMESTAMP_ERROR_S:
        raise RuntimeError(f"{name}: timestamps are {timestamp_error:.4f} s off frame_index / {FPS}")
    state = np.asarray(scalars["observation_state"], dtype=np.float32)
    action = np.asarray(scalars["action"], dtype=np.float32)
    if state.shape != (rows, 16) or action.shape != (rows, 2):
        raise RuntimeError(f"{name}: state {state.shape}, action {action.shape}")
    videos, repeated, unreadable, frame_error = {}, {}, {}, {}
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as workdir:
        for column, key in CAMERAS.items():
            images = source.images[column]
            if len(images) != rows:
                raise RuntimeError(f"{name} {key}: {len(images)} images for {rows} rows")
            video, repeated[key], unreadable[key], thumbnails = encode_camera(images, workdir, key)
            frame_error[key] = check_video(video, thumbnails, f"{name} {key}")
            videos[key] = video
    out = output_root / table
    chunk = chunk_name(position)
    keys = list(CAMERAS.values())
    table_data = pa.table(
        {
            "observation.state": pa.array(list(state), type=pa.list_(pa.float32())),
            "action": pa.array(list(action), type=pa.list_(pa.float32())),
            "observation.repeated_frame": pa.array(list(np.stack([repeated[k] for k in keys], axis=1)), type=pa.list_(pa.bool_())),
            "observation.unreadable_frame": pa.array(list(np.stack([unreadable[k] for k in keys], axis=1)), type=pa.list_(pa.bool_())),
            "timestamp": pa.array(np.arange(rows) / FPS, type=pa.float32()),
            "frame_index": pa.array(np.arange(rows, dtype=np.int64)),
            "episode_index": pa.array(np.full(rows, position, dtype=np.int64)),
            "index": pa.array(frame_offset + np.arange(rows, dtype=np.int64)),
            "task_index": pa.array(np.asarray(scalars["task_index"], dtype=np.int64)),
        }
    )  # fmt: skip
    for key, video in videos.items():
        target = out / "videos" / chunk / f"observation.images.{key}" / f"episode_{position:06d}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(video)
    buffer = io.BytesIO()
    pq.write_table(table_data, buffer)
    target = out / "data" / chunk / f"episode_{position:06d}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(buffer.getvalue())
    task_indices = np.asarray(scalars["task_index"], dtype=np.int64)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps({
        "converter_version": CONVERTER_VERSION,
        "source_episode_index": episode["source_episode_index"],
        "length": rows,
        "task_indices": sorted({int(index) for index in task_indices}),
        "stats": {"observation.state": feature_stats(state), "action": feature_stats(action),
                  "timestamp": feature_stats(np.arange(rows)[:, None] / FPS)},
        "repeated_frames": {key: int(repeated[key].sum()) for key in keys},
        "unreadable_frames": {key: np.flatnonzero(unreadable[key]).tolist() for key in keys},
        "mean_frame_error": frame_error,
        "video_bytes": {key: len(video) for key, video in videos.items()},
        "video_sha256": {key: hashlib.sha256(video).hexdigest() for key, video in videos.items()},
        "parquet_bytes": len(buffer.getvalue()),
    }))  # fmt: skip
    return True


def frame_offsets(episodes: list[dict]) -> list[int]:
    return np.concatenate([[0], np.cumsum([episode["length"] for episode in episodes])[:-1]]).astype(int).tolist()


# Each worker process keeps its tables open: opening one costs hub requests, and a process converts many slots.
_OPEN_TABLES: dict[str, Any] = {}


def convert_slot(
    output_root: epath.Path, source_root: str | None, table: str, episodes: list[dict], offsets: list[int]
) -> int:
    """Convert one slot's `episodes` of `table` (their first rows in the table's output at `offsets`), read from the
    release or its copy under `source_root`, fetching the next episode while the current one encodes."""

    def written(episode: dict) -> bool:
        path = sidecar_path(output_root, table, episode["position"])
        return path.exists() and json.loads(path.read_text()).get("converter_version") == CONVERTER_VERSION

    todo = [(episode, offset) for episode, offset in zip(episodes, offsets, strict=True) if not written(episode)]
    if not todo:
        return 0
    if table not in _OPEN_TABLES:
        _OPEN_TABLES[table] = with_retries(lambda: open_table(table, source_root), table)
    dataset = _OPEN_TABLES[table]
    done = 0
    with concurrent.futures.ThreadPoolExecutor(1) as prefetcher:
        next_source = prefetcher.submit(fetch_episode, dataset, todo[0][0])
        for index, (episode, offset) in enumerate(todo):
            source = next_source.result()
            if index + 1 < len(todo):
                next_source = prefetcher.submit(fetch_episode, dataset, todo[index + 1][0])
            done += convert_episode(output_root, table, episode, lambda _, s=source: s, offset)
    return done


def convert(args: argparse.Namespace) -> None:
    require_pinned_revision()
    output_root = epath.Path(args.output_root)
    plan_by_table = load_plan(output_root)
    episodes_by_table = {table: plan["episodes"] for table, plan in plan_by_table.items()}
    offsets_by_table = {table: frame_offsets(episodes) for table, episodes in episodes_by_table.items()}
    all_slots = slots(episodes_by_table)
    if args.slots is not None:
        indices = args.slots
    else:
        indices = machine_slots(episodes_by_table, args.num_machines)[args.machine_index]
    # Longest first, so the longest slots never start last.
    chosen = sorted((all_slots[index] for index in indices), key=lambda s: -slot_rows(episodes_by_table, s))
    print(f"{len(chosen)} slots, {sum(slot_rows(episodes_by_table, s) for s in chosen)} rows", flush=True)
    started = time.time()
    failed = []
    count = 0
    # The readers' memory and threads grow with every read (~350 threads and ~180 MB per slot), until
    # the machine can no longer start ffmpeg or a thread. So the slots run in batches of `SLOTS_PER_WORKER` per worker,
    # each batch in a fresh pool whose workers exit with it. (`max_tasks_per_child` would do this per worker, but its
    # pool stopped replacing workers after quick tasks.) Spawned, not forked: the parent has used gcsfs, whose event
    # loop does not survive a fork.
    batch_size = args.processes * SLOTS_PER_WORKER
    for batch_start in range(0, len(chosen), batch_size):
        with concurrent.futures.ProcessPoolExecutor(
            args.processes, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(
                    convert_slot,
                    output_root,
                    args.source_root,
                    table,
                    episodes_by_table[table][start:end],
                    offsets_by_table[table][start:end],
                ): (table, start, end)
                for table, start, end in chosen[batch_start : batch_start + batch_size]
            }
            for future in concurrent.futures.as_completed(futures):
                count += 1
                slot = futures[future]
                try:
                    converted = future.result()
                except Exception:
                    logging.exception("slot %s failed", slot)
                    failed.append(slot)
                    continue
                print(
                    f"{time.time() - started:.0f}s slot {slot} converted {converted} ({count}/{len(chosen)})",
                    flush=True,
                )
    if failed:
        raise RuntimeError(f"{len(failed)} slots failed: {failed}")


# =============================================================================
# Finalize
# =============================================================================


def info_json(num_episodes: int, num_frames: int, num_tasks: int) -> dict:
    def vector(names: list[str]) -> dict:
        return {"dtype": "float32", "shape": [len(names)], "names": names}

    keys = list(CAMERAS.values())
    features = {
        "observation.state": vector(STATE_NAMES),
        "action": vector(["left_gripper", "right_gripper"]),
        "observation.repeated_frame": {"dtype": "bool", "shape": [len(keys)], "names": keys},
        "observation.unreadable_frame": {"dtype": "bool", "shape": [len(keys)], "names": keys},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for key in keys:
        features[f"observation.images.{key}"] = {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 3],
            "names": ["height", "width", "channel"],
            "video_info": {"video.fps": FPS, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
        }
    return {
        "codebase_version": "v2.1",
        "robot_type": "hy_embodied_fingertip_umi",
        "total_episodes": num_episodes,
        "total_frames": num_frames,
        "total_tasks": num_tasks,
        "total_videos": num_episodes * len(keys),
        "total_chunks": (num_episodes + 999) // 1000,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{num_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
        "source": {"repo_id": REPO_ID, "revision": REVISION},
    }


def expected_files(episodes: list[dict]) -> set[str]:
    files = set()
    for episode in episodes:
        position = episode["position"]
        files.add(f"data/{chunk_name(position)}/episode_{position:06d}.parquet")
        files |= {
            f"videos/{chunk_name(position)}/observation.images.{key}/episode_{position:06d}.mp4"
            for key in CAMERAS.values()
        }
    return files


def finalize_table(
    output_root: epath.Path, table: str, task_text: dict[int, str], source_task_text: dict[int, str]
) -> list[str]:
    """Check that every planned episode of `table` was written by this converter version, by a listing, and write the
    table's `meta/`: `tasks.jsonl` holds the prompts (`task_text`, English) under the release's task indices and
    `tasks_source.jsonl` the release's own labels (`source_task_text`). Returns the table's manifest lines."""
    if set(task_text) != set(source_task_text):
        raise ValueError(f"prompts for task indices {sorted(set(task_text) ^ set(source_task_text))[:5]} are missing")
    planned = load_plan(output_root, [table])[table]
    episodes = planned["episodes"]
    out = output_root / table
    sidecars = [sidecar_path(output_root, table, episode["position"]) for episode in episodes]
    with concurrent.futures.ThreadPoolExecutor(64) as pool:
        read = list(pool.map(lambda path: json.loads(path.read_text()) if path.exists() else None, sidecars))
    missing = [episode["position"] for episode, sidecar in zip(episodes, read, strict=True) if sidecar is None]
    if missing:
        raise RuntimeError(f"{table}: {len(missing)} planned episodes were not converted, e.g. {missing[:5]}")
    converted = [sidecar for sidecar in read if sidecar is not None]
    for episode, sidecar in zip(episodes, converted, strict=True):
        if (
            sidecar["converter_version"] != CONVERTER_VERSION
            or sidecar["source_episode_index"] != episode["source_episode_index"]
            or sidecar["length"] != episode["length"]
        ):
            raise RuntimeError(f"{table} episode {episode['position']}: sidecar from another plan or version")
    written = {
        str(path.relative_to(out))
        for pattern in ("data/chunk-*/episode_*.parquet", "videos/chunk-*/*/episode_*.mp4")
        for path in out.glob(pattern)
    }
    expected = expected_files(episodes)
    if written != expected:
        raise RuntimeError(f"{table}: files differ from the plan: {sorted(written ^ expected)[:5]}")
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    num_frames = sum(episode["length"] for episode in episodes)
    (meta / "info.json").write_text(json.dumps(info_json(len(episodes), num_frames, len(task_text)), indent=2))
    for name, texts in (("tasks.jsonl", task_text), ("tasks_source.jsonl", source_task_text)):
        (meta / name).write_text("".join(
            json.dumps({"task_index": index, "task": text}, ensure_ascii=False) + "\n"
            for index, text in sorted(texts.items())
        ))  # fmt: skip
    (meta / "episodes.jsonl").write_text("".join(
        json.dumps({
            "episode_index": episode["position"],
            "tasks": [task_text[index] for index in sidecar["task_indices"]],
            "length": episode["length"],
            "source_table": table,
            "source_episode_index": episode["source_episode_index"],
            "repeated_frames": sidecar["repeated_frames"],
            "unreadable_frames": sidecar["unreadable_frames"],
        }, ensure_ascii=False) + "\n"
        for episode, sidecar in zip(episodes, converted, strict=True)
    ))  # fmt: skip
    (meta / "episodes_stats.jsonl").write_text("".join(
        json.dumps({"episode_index": episode["position"], "stats": sidecar["stats"]}) + "\n"
        for episode, sidecar in zip(episodes, converted, strict=True)
    ))  # fmt: skip
    print(table, len(episodes), "episodes", f"{num_frames / FPS / 3600:.1f} h", len(planned["skipped"]), "skipped")
    return [
        json.dumps({"kept": True, "table": table, "episode_index": episode["position"],
                    "source_episode_index": episode["source_episode_index"]})
        for episode in episodes
    ] + [json.dumps({"kept": False, "table": table, **skipped}) for skipped in planned["skipped"]]  # fmt: skip


def finalize(args: argparse.Namespace) -> None:
    from huggingface_hub import HfFileSystem
    import pandas as pd

    output_root = epath.Path(args.output_root)
    tasks_path = f"hf://datasets/{REPO_ID}@{REVISION}/table_000/meta/tasks.parquet"
    tasks = pd.read_parquet(io.BytesIO(HfFileSystem().read_bytes(tasks_path))).reset_index()
    source_task_text = dict(zip(tasks["task_index"].astype(int).tolist(), tasks["task"].tolist(), strict=True))
    translations = json.loads(epath.Path(args.translations).read_text())
    missing = sorted(set(source_task_text.values()) - set(translations))
    if missing:
        raise ValueError(f"{len(missing)} release labels have no translation, e.g. {missing[:3]}")
    task_text = {index: translations[label] for index, label in source_task_text.items()}
    manifest = []
    for table in args.tables or TABLES:
        manifest += finalize_table(output_root, table, task_text, source_task_text)
    (output_root / "manifest.jsonl").write_text("\n".join(manifest) + "\n")


def parse_slots(text: str) -> list[int]:
    """`3,7,10-12` -> [3, 7, 10, 11, 12]."""
    indices = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        indices += list(range(int(first), int(last or first) + 1))
    return indices


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="step", required=True)
    for step in ("plan", "convert", "finalize", "slots"):
        sub = subparsers.add_parser(step)
        sub.add_argument("--output-root", required=True)
        if step in ("plan", "finalize"):
            sub.add_argument("--tables", nargs="*", default=None)
        if step == "finalize":
            sub.add_argument(
                "--translations", required=True, help="JSON object from each release label to its English prompt."
            )
        if step == "convert":
            sub.add_argument("--slots", type=parse_slots, default=None, help="Slot indices, e.g. 3,7,10-12.")
            sub.add_argument("--machine-index", type=int, default=None)
            sub.add_argument("--num-machines", type=int, default=None)
            sub.add_argument("--processes", type=int, default=os.cpu_count())
            sub.add_argument(
                "--source-root",
                default=None,
                help="Read the tables from a SHA-256-checked copy of the release (e.g. gs://bucket/prefix), not the hub.",
            )
    args = parser.parse_args()
    if args.step == "convert" and (args.slots is None) == (args.machine_index is None or args.num_machines is None):
        parser.error("convert takes either --slots or both --machine-index and --num-machines")
    if args.step == "slots":
        plan_by_table = load_plan(epath.Path(args.output_root))
        episodes_by_table = {table: plan["episodes"] for table, plan in plan_by_table.items()}
        all_slots = slots(episodes_by_table)
        print(json.dumps({"num_slots": len(all_slots), "rows": [slot_rows(episodes_by_table, s) for s in all_slots]}))
        return
    {"plan": plan, "convert": convert, "finalize": finalize}[args.step](args)


if __name__ == "__main__":
    main()
