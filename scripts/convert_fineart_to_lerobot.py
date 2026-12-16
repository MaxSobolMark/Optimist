#!/usr/bin/env python3
"""Convert FineART (Trossen Stationary AI) into one LeRobot v2.1 dataset that the standard layout reads correctly.

The release (`lerobot/FineART`, copied to a bucket without its worm's-eye camera) is LeRobot v3.0: 40,543 episodes
packed into 211 data files, one H.264 640x360 video per episode per camera, labelled 30 fps. The conversion fixes what
keeps it from being read as is:
  - Row rate. About six hundred episodes hold three rows per video frame: their timestamps step by 1/90 s while their
    videos run at 30 fps. Their rows are joint readings at 90 Hz, so every third row, the one recorded with each video
    frame, is kept. Episodes whose timestamps sit on neither grid are skipped. (In the release no 90 Hz episode
    passes the video checks below: their videos hold one frame per 90 Hz row, or drift.)
  - Video length. Every video starts with the episode's first row, but about a third of the videos have one frame more
    than the kept rows, at the end (a camera that starts a fraction of a frame before the joint log: the image then
    trails the joints by about 0.5 frames instead of 0.3, never by a whole frame), and a few percent have more, up to
    1.5% more frames than rows: those cameras ran faster than the joint log, so frame k drifts away from row k. A video
    with `MAX_TRAILING_FRAMES` extra frames at most is cut to the kept rows; an episode with any longer or any shorter
    video is skipped.
  - Duplicates. About 500 recordings appear under two to four episode numbers, with identical joint readings (and in
    26 of them different task titles); each episode records the first copy it repeats (`duplicate_of`) and whether
    the copies' titles disagree (`duplicate_titles_disagree`), and the loader keeps only first copies whose titles
    agree.
  - Blank frames. Nearly every video opens with one black frame; each episode records the first frame where every
    camera shows an image (`first_clear_frame` in `meta/episodes.jsonl`), and the loader keeps windows off the
    frames before it.
  - Video timing. Some videos stamp their frames 1/90 s apart although they hold one frame per kept row; they are
    restamped 1/30 s apart. Videos that need cutting or restamping are re-encoded (`REENCODE_CRF`); all others are
    copied unchanged. The bird's-eye camera trails the joints by about one frame more than the wrist cameras; that is
    left as recorded.
  - Actions. The release's action is the next row's measured state (`action[t] == state[t + 1]`; there is no leader
    command), checked for every episode. Kept rows get the same definition at 30 Hz: the next kept row's state, and
    the last row its own.
  - Language. Each row repeats the episode's subtask annotations (`language_persistent`); they are stored once per
    episode in `meta/episodes.jsonl` (`subtasks`: start time in seconds and text) and dropped from the rows.
  - Instructions. Each episode's instruction is its task's title; the titles that are not commands or that misstate
    what the episodes do are rewritten (`INSTRUCTION_REWRITES`), and the release's title is kept in the episode's
    `source`.
  - Layout. One parquet per episode, episodes renumbered contiguously; frame i of every video is row i.
  - Column names. `observation.state` and `action` hold, per arm, the WidowX AI's six joints (radians) and the finger
    opening (metres, 0 closed to 0.04 open); the release names them as if the arm had five joints and two gripper
    values.

Four steps, so that the work runs on every host of a pod:
    measure    reads this host's share of the source data files and every video of their episodes (demuxed, and
               decoded only up to the first clear frame); writes one line per episode to
               `<output>/_conversion/measure/`
    plan       checks every source episode was measured and writes `<output>/_conversion/plan.json`
    convert    writes this host's share of the planned episodes (`--num-shards`, the host's worker index)
    finalize   checks every planned episode was written and writes `meta/` and the manifest

Output: `<output>/FineART/{data,videos,meta}`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import hashlib
import io
import json
import os
import pathlib
import subprocess
import tempfile
from typing import Literal
import urllib.request

import av
from etils import epath
from google.cloud import storage
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATASET_NAME = "FineART"
CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
FPS = 30
# Row rates (Hz) the release's timestamps run at, and how many rows each video frame spans at each (the first is kept).
ROW_STRIDES = {30: 1, 90: 3}
TIMESTAMP_TOLERANCE_S = 1e-3
FRAME_STEP_TOLERANCE_S = 1e-4
# Extra frames a video may have beyond the kept rows (cut from its end); more means its camera's clock drifted.
MAX_TRAILING_FRAMES = 1
# x264 quality of the videos that are cut or restamped: well above the training re-encode's.
REENCODE_CRF = 15
# The cameras' first frame is black in nearly every episode. Frames darker than this are blank; an episode whose
# videos open with more blank frames than `MAX_LEADING_BLANK_FRAMES` is skipped, and the rest record how many each
# opens with (`first_clear_frame`), so that no training window reads them. The threshold is a mean 8-bit gray level.
BLANK_BRIGHTNESS = 8.0
MAX_LEADING_BLANK_FRAMES = 15
JOINT_NAMES = (
    *(f"left_joint_{index}" for index in range(6)),
    "left_finger",
    *(f"right_joint_{index}" for index in range(6)),
    "right_finger",
)

# The release's task titles that are not plain commands (labels, shorthand, typos) or that misstate what the episodes
# do, and the instructions written for them from the episodes' subtask annotations.
INSTRUCTION_REWRITES: dict[str, str] = {
    "Apply microfiber cloth": "Spray the device and wipe it with the microfiber cloth",
    "Build produce basket": "Put the produce into the basket",
    "Coiling cords": "Coil the cords",
    "Fold Laundry from Bin": "Fold the laundry from the bin",
    "Insert USB": "Plug in the charger cables and adapters",
    "Pack school essentials": "Pack the school supplies into the supply box",
    "Pick & Place candle stick holders": "Put the candle holders on the shelf",
    "Pick & Place Cloths": "Put the clothes into the bins",
    "Pick & Place Dice": "Put the dice into the bin",
    "Pick & Place donuts": "Put the donuts on the plates",
    "Pick & Place First Aid Supplies": "Put the first aid supplies into the bins",
    "Pick & Place food coloring": "Put the food coloring bottles into the bin",
    "Pick & Place Food Item": "Put the items into the bins",
    "Pick & Place Fruit": "Put the strainer bowl on the shelf and fill it with fruit",
    "Pick & Place Garden tools in Gardening bag": "Put the garden tools into the gardening bag",
    "Pick & Place hat": "Put the caps into the bins",
    "Pick & place jewel cases by type": "Sort the CD cases into the bins by type",
    "Pick & Place Kitchen Items": "Put the kitchen items into the bins",
    "Pick & Place Kitchen Sink Supplies": "Put the kitchen sink supplies into the bins",
    "Pick & Place Makeup Brushes": "Put the makeup brushes into the organizer",
    "Pick & Place Makeup Supplies": "Put the makeup brushes into the organizer",
    "Pick & Place Markers": "Put the markers into the bins",
    "Pick & place medical supplies in basket/bin": "Put the medical supplies into the bins",
    "Pick & Place Medicine items": "Put the medical supplies into the bins",
    "Pick & Place Mini bowls": "Stack the mini bowls on the shelf",
    "Pick & Place Mini shaped plates": "Stack the shaped plates on the shelf",
    "Pick & Place Nail Polish": "Put the nail polish bottles into the bin",
    "Pick & Place Office Desk Supplies": "Put the desk supplies into the bins",
    "Pick & Place Office items": "Put the items into the bins",
    "Pick & Place Paint Supplies": "Put the paint supplies into the containers",
    "Pick & Place School Supplies": "Put the school supplies into the bins",
    "Pick & place school supplies into a supply box": "Put the school supplies into the supply box",
    "Pick & place silicon tubes, Sealant and Lysol wipes": "Put the sealant tubes into the bins",
    "Pick & Place Sports Items": "Put the sports items into the bins",
    "Pick & Place Tea": "Put the tea bags into the wooden organizer",
    "Pick & Place Toothbrushes": "Put the toothbrushes into the bins",
    "Pick & Place toothbrushing station": "Put the toothbrushes and mouthwash into the organizer",
    "Pick & Place Toys": "Put the toys into the bins",
    "Pick & Place Travel size toiletries": "Put the travel-size toiletries into the bins",
    "Pick & Place USB Port": "Put the cables into the bins",
    "Pick & Place Utensil": "Put the spoon and fork into the bowl and the straw into the cup",
    "Pick and place flowers into a vace then onto a shelf": "Put the flowers into the vases and the vases on the shelf",
    "Pick and place Granola Bars by type": "Sort the granola bars into the bins by type",
    "Pick and place items into bin": "Put the items into the bins",
    "Pick and place medicine bottles into bin by pill shape (circle, oval)": (
        "Sort the pill bottles into the bins by pill shape"
    ),
    "Pick and place plate/cup/fork/spoon on tray": "Put the plate, cup, fork and spoon on the tray",
    "Pick and place slides into the shelf": "Put the slides on the shelf",
    "Pick and place Stapler, Stapler remover, tape": "Put the stapler, staple remover and tape into the bins",
    "Pick and place Stevia / Truvia into bins": "Put the sweetener packets into the containers",
    "Pick and place USB-C Cables": "Put the USB-C cables into the bin",
    "Pick and placing Produce into tupperware": "Put the produce into the container",
    "Place canned beverage on shelf": "Put the soda cans on the shelf",
    "Place coffee mugs": "Put the coffee mugs on the shelf",
    "place trash/remove bag and relplace": "Put the trash into the trash bin and replace the trash bag",
    "prefit tool cases": "Unpack and repack the tool case",
    "Put items in baskets/containers": "Put the makeup brushes into the organizer",
    "Roll microfiber towels into tight, uniform cylinder then place into a basket": (
        "Roll the microfiber towels into tight cylinders and put them into the bin"
    ),
    "Roll towel into tight, uniform cylinder": "Roll the towel into a tight, uniform cylinder",
    "Screw lightbulb": "Screw the lightbulb into the lamp, then unscrew it",
    "Set table place": "Set a place setting on the table",
    "Set up tray": "Set up the tray with the dishes and cutlery",
    "Shelf spices": "Put the spices on the shelf",
    "Sort & place blocks by color": "Sort the blocks into the bins by color",
    "Sort candy by brand, put in halloween buckets": "Sort the candy into the Halloween buckets by brand",
    "Sort crayons/erasers/pens/pencils in bins": "Sort the crayons, erasers, pens and pencils into the bins",
    "Sort dishes": "Put the plates into the dish rack",
    "Sort Halloween decoration": "Sort the Halloween decorations into the bins",
    "Sort items": "Put the makeup brushes into the organizer",
    "Sort Items/Unsort Items": "Sort the items",
    "Sort microfiber towel by color & place in baskets": "Sort the microfiber towels into the bins by color",
    "Sort pens & pencils": "Sort the pens and pencils into the bins",
    "Sort popcorn bags into baskets": "Put the popcorn bags into the bin",
    "Sort silverware by color (type)": "Sort the silverware into the bins by color",
    "Sort towels by color in basket": "Sort the towels into the bins by color",
    "sort vases onto shelf": "Sort the vases onto the shelf",
    "Stack small to large cups/mugs on shelf": "Put the cups and mugs on the shelf",
    "wrap mug": "Wrap the mugs in bubble wrap and put them into the box",
    "Ziptie cables": "Zip-tie the cables, put them into the cable duct and close it",
}


def _jsonl(path: epath.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source_episodes(source_root: epath.Path) -> list[dict]:
    """The release's episodes in index order: routing, length and task title."""
    table = pq.read_table(
        io.BytesIO((source_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet").read_bytes())
    )
    rows = table.to_pylist()
    if [row["episode_index"] for row in rows] != list(range(len(rows))):
        raise ValueError("the release's episode index does not number its episodes 0..N-1")
    episodes = []
    for row in rows:
        (task,) = row["tasks"]
        videos = {}
        for key in CAMERA_KEYS:
            prefix = f"videos/observation.images.{key}"
            if row[f"{prefix}/from_timestamp"] != 0.0:
                raise ValueError(f"episode {row['episode_index']}: {key} does not start its video file")
            videos[key] = (
                f"{prefix}/chunk-{row[f'{prefix}/chunk_index']:03d}/file-{row[f'{prefix}/file_index']:03d}.mp4"
            )
        episodes.append(
            {
                "source_index": row["episode_index"],
                "length": row["length"],
                "task": task,
                "data_file": f"data/chunk-{row['data/chunk_index']:03d}/file-{row['data/file_index']:03d}.parquet",
                "videos": videos,
            }
        )
    return episodes


def leading_blank_frames(data: bytes) -> int:
    """How many of a video's first frames are blank (mean brightness below `BLANK_BRIGHTNESS`), up to
    `MAX_LEADING_BLANK_FRAMES` + 1."""
    count = 0
    with av.open(io.BytesIO(data)) as container:
        for frame in container.decode(video=0):
            if frame.to_ndarray(format="gray").mean() >= BLANK_BRIGHTNESS or count > MAX_LEADING_BLANK_FRAMES:
                break
            count += 1
    return count


def video_header(data: bytes) -> dict:
    """One video's frame count (its packets: one per frame in these H.264 files), the spacing and start of its frame
    times, its pixel aspect ratio ("1", "3/4", or None when the stream does not say), and its leading blank frames."""
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        times = sorted(float(packet.pts * stream.time_base) for packet in container.demux(stream) if packet.size)
        aspect = stream.sample_aspect_ratio
    steps = np.diff(times)
    return {
        "frames": len(times),
        "first_time_s": times[0] if times else None,
        "frame_step_s": float(np.median(steps)) if len(steps) else None,
        "frame_step_spread_s": float(steps.max() - steps.min()) if len(steps) else None,
        "pixel_aspect": None if aspect is None else str(aspect),
        "leading_blank_frames": leading_blank_frames(data),
    }


def row_stride(timestamps: np.ndarray) -> int | None:
    """Rows per video frame: 1 or 3 when the timestamps sit on the 30 or 90 Hz grid from 0, else None."""
    for rate, stride in ROW_STRIDES.items():
        if np.abs(timestamps - np.arange(len(timestamps)) / rate).max() <= TIMESTAMP_TOLERANCE_S:
            return stride
    return None


def episode_arrays(table: pa.Table) -> dict[str, np.ndarray]:
    return {
        "state": np.stack(table.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32),
        "action": np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(np.float32),
        "timestamp": np.asarray(table.column("timestamp").to_numpy(), dtype=np.float64),
        "frame_index": np.asarray(table.column("frame_index").to_numpy()),
    }


def measure_episode(episode: dict, table: pa.Table, videos: dict[str, bytes]) -> dict:
    """What `plan` needs to decide whether one source episode is kept: its row stride and kept rows, subtasks, video
    headers, whether its action is the next row's state, and the problems in its rows (`data_problems`).

    `table` holds the episode's rows and `videos` maps camera key to video file bytes.
    """
    arrays = episode_arrays(table)
    rows = len(arrays["state"])
    result = {"source_index": episode["source_index"], "rows": rows}
    language = table.column("language_persistent")[0].as_py() or []
    result["subtasks"] = [
        {"start_s": float(entry["timestamp"]), "text": entry["content"]}
        for entry in sorted(language, key=lambda entry: entry["timestamp"])
    ]
    result["videos"] = {key: video_header(data) for key, data in videos.items()}
    # The release's action is the next row's state; any episode where it is not would carry a real command.
    result["action_is_next_state"] = bool(np.array_equal(arrays["action"][:-1], arrays["state"][1:]))
    problems = []
    if rows != episode["length"]:
        problems.append(f"{rows} rows, the index says {episode['length']}")
    if not np.array_equal(arrays["frame_index"], np.arange(rows)):
        problems.append("frame_index is not 0..N-1")
    events = table.column("language_events")[0].as_py() or []
    if events:
        problems.append(f"{len(events)} language events")
    if not np.isfinite(arrays["state"]).all():
        problems.append("non-finite state")
    stride = row_stride(arrays["timestamp"])
    if stride is None:
        problems.append("timestamps on neither the 30 nor the 90 Hz grid")
    else:
        result["stride"] = stride
        result["kept_rows"] = len(range(0, rows, stride))
    result["data_problems"] = problems
    return result


def video_plan(header: dict, kept_rows: int) -> tuple[Literal["copy", "rewrite"], None] | tuple[None, str]:
    """How one video becomes the converted episode's: ("copy" or "rewrite", None), or (None, why it cannot)."""
    extra = header["frames"] - kept_rows
    if header["first_time_s"] != 0.0:
        return None, f"first frame at {header['first_time_s']} s"
    if extra < 0:
        return None, f"{header['frames']} frames for {kept_rows} rows"
    if extra > MAX_TRAILING_FRAMES:
        if header["frames"] == 3 * kept_rows:
            return None, f"one frame per 90 Hz row ({header['frames']} frames for {kept_rows} kept rows)"
        return None, f"{extra} frames beyond the {kept_rows} rows (camera clock drift)"
    if header["leading_blank_frames"] > MAX_LEADING_BLANK_FRAMES:
        return None, f"more than {MAX_LEADING_BLANK_FRAMES} blank frames at the start"
    if header["frame_step_spread_s"] is not None and header["frame_step_spread_s"] > FRAME_STEP_TOLERANCE_S:
        return None, f"frame times spread by {header['frame_step_spread_s']} s"
    step = header["frame_step_s"]
    if step is not None and abs(step - 1 / FPS) <= FRAME_STEP_TOLERANCE_S:
        return ("copy" if extra == 0 else "rewrite"), None
    if step is not None and abs(step - 1 / 90) <= FRAME_STEP_TOLERANCE_S:
        return "rewrite", None
    return None, f"frames {step} s apart"


def worker_index() -> int:
    if "WORKER_INDEX" in os.environ:
        return int(os.environ["WORKER_INDEX"])
    request = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number",
        headers={"Metadata-Flavor": "Google"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return int(response.read().decode().strip())


def _episodes_by_data_file(episodes: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for episode in episodes:
        grouped.setdefault(episode["data_file"], []).append(episode)
    return dict(sorted(grouped.items()))


def _episode_table(table: pa.Table, source_index: int) -> pa.Table:
    return table.filter(pc.equal(table.column("episode_index"), source_index))


def _measure_name(data_file: str) -> str:
    return data_file.removeprefix("data/").replace("/", "_").replace(".parquet", ".jsonl")


def measure(args: argparse.Namespace) -> None:
    source_root, output_root = epath.Path(args.source_root), epath.Path(args.output_root)
    grouped = _episodes_by_data_file(source_episodes(source_root))
    mine = list(grouped.items())[worker_index() :: args.num_shards]
    out = output_root / "_conversion" / "measure"
    out.mkdir(parents=True, exist_ok=True)
    for data_file, episodes in mine:
        table = pq.read_table(io.BytesIO((source_root / data_file).read_bytes()))

        def one(episode: dict, table: pa.Table = table) -> dict:
            videos = {key: (source_root / path).read_bytes() for key, path in episode["videos"].items()}
            return measure_episode(episode, _episode_table(table, episode["source_index"]), videos)

        with concurrent.futures.ThreadPoolExecutor(args.num_workers) as pool:
            results = list(pool.map(one, episodes))
        (out / _measure_name(data_file)).write_text("".join(json.dumps(result) + "\n" for result in results))
        print(f"measured {data_file}: {len(results)} episodes", flush=True)


def plan(args: argparse.Namespace) -> None:
    source_root, output_root = epath.Path(args.source_root), epath.Path(args.output_root)
    episodes = source_episodes(source_root)
    measured = {}
    for data_file in _episodes_by_data_file(episodes):
        path = output_root / "_conversion" / "measure" / _measure_name(data_file)
        if not path.exists():
            raise RuntimeError(f"{data_file} was not measured")
        measured.update({result["source_index"]: result for result in _jsonl(path)})
    if sorted(measured) != list(range(len(episodes))):
        raise RuntimeError(f"measured {len(measured)} of {len(episodes)} episodes")
    planned, skipped = [], []
    for episode in episodes:
        result = measured[episode["source_index"]]
        reasons = list(result["data_problems"])
        if not result["action_is_next_state"]:
            # The converter redefines the action as the next kept state, which would discard a real command.
            reasons.append("action is not the next row's state")
        video_actions = {}
        if not reasons:
            for key, header in result["videos"].items():
                handling, reason = video_plan(header, result["kept_rows"])
                if reason is not None:
                    reasons.append(f"{key}: {reason}")
                video_actions[key] = handling
        if reasons:
            skipped.append({"source_index": episode["source_index"], "reason": "; ".join(reasons)})
            continue
        planned.append(
            {
                **episode,
                "stride": result["stride"],
                "kept_rows": result["kept_rows"],
                "subtasks": result["subtasks"],
                "video_actions": video_actions,
                "pixel_aspects": {key: header["pixel_aspect"] for key, header in result["videos"].items()},
                "first_clear_frame": max(header["leading_blank_frames"] for header in result["videos"].values()),
            }
        )
    out = output_root / "_conversion" / "plan.json"
    out.write_text(json.dumps({"source_root": args.source_root, "episodes": planned, "skipped": skipped}))
    print(f"planned {len(planned)} episodes, skipped {len(skipped)}", flush=True)


def feature_stats(array: np.ndarray) -> dict:
    array = np.asarray(array, dtype=np.float64)
    array = array.reshape(len(array), int(np.prod(array.shape[1:], dtype=np.int64)))
    return {
        "min": array.min(axis=0).tolist(),
        "max": array.max(axis=0).tolist(),
        "mean": array.mean(axis=0).tolist(),
        "std": array.std(axis=0).tolist(),
        "count": [int(array.shape[0])],
    }


def kept_row_columns(arrays: dict[str, np.ndarray], stride: int) -> dict[str, np.ndarray]:
    """The columns of the rows recorded with each video frame, with the action redefined as the next kept row's state
    (the last row's action is its own state)."""
    state = arrays["state"][::stride]
    action = np.concatenate([state[1:], state[-1:]], axis=0)
    rows = len(state)
    return {
        "observation.state": state,
        "action": action,
        "timestamp": (np.arange(rows) / FPS).astype(np.float32),
        "frame_index": np.arange(rows, dtype=np.int64),
    }


def _fixed_size_list(values: np.ndarray) -> pa.Array:
    return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), values.shape[1])


def copy_video(source: epath.Path, target: epath.Path) -> None:
    """Copy one video unchanged; between gs:// paths the bucket copies it without the bytes leaving storage."""
    if str(source).startswith("gs://") and str(target).startswith("gs://"):
        source_bucket, source_name = str(source).removeprefix("gs://").split("/", 1)
        target_bucket, target_name = str(target).removeprefix("gs://").split("/", 1)
        client = _storage_client()
        bucket = client.bucket(source_bucket)
        bucket.copy_blob(bucket.blob(source_name), client.bucket(target_bucket), target_name)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


@functools.cache
def _storage_client() -> storage.Client:
    return storage.Client()


def rewrite_video(data: bytes, frames: int) -> bytes:
    """Re-encode a video's first `frames` frames, stamped 1/30 s apart from 0, keeping its pixel aspect ratio."""
    with tempfile.TemporaryDirectory() as directory:
        source, target = pathlib.Path(directory) / "source.mp4", pathlib.Path(directory) / "target.mp4"
        source.write_bytes(data)
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-threads", "1", "-i", str(source),
            "-vf", f"setpts=N/({FPS}*TB)", "-frames:v", str(frames), "-vsync", "passthrough",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(REENCODE_CRF), "-threads", "1",
            "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(target),
        ]  # fmt: skip
        subprocess.run(command, check=True, capture_output=True)
        written = target.read_bytes()
    before, after = video_header(data), video_header(written)
    if after["frames"] != frames or after["first_time_s"] != 0.0:
        raise RuntimeError(f"re-encode wrote {after['frames']} frames from {after['first_time_s']} s, not {frames}")
    if after["frame_step_s"] is None or abs(after["frame_step_s"] - 1 / FPS) > FRAME_STEP_TOLERANCE_S:
        raise RuntimeError(f"re-encode stamped frames {after['frame_step_s']} s apart")
    # A stream that does not state its pixel aspect has square pixels, which the re-encode may state as "1".
    allowed_aspects = {None, "1"} if before["pixel_aspect"] is None else {before["pixel_aspect"]}
    if after["pixel_aspect"] not in allowed_aspects:
        raise RuntimeError(
            f"re-encode changed the pixel aspect from {before['pixel_aspect']} to {after['pixel_aspect']}"
        )
    return written


def convert_episode(source_root: epath.Path, output_root: epath.Path, episode: dict, table: pa.Table) -> None:
    """Write one planned episode under its new number (`episode["position"]`), and its row statistics as a sidecar.

    The sidecar is written last and names the source episode and the plan it was written for, so a restarted
    conversion skips exactly the episodes this plan already wrote, and redoes any other."""
    position = episode["position"]
    sidecar = output_root / "_conversion" / "episodes" / f"episode_{position:06d}.json"
    if sidecar.exists() and _written_for(_read_json(sidecar), episode):
        return
    out = output_root / DATASET_NAME
    chunk = f"chunk-{position // 1000:03d}"
    arrays = episode_arrays(_episode_table(table, episode["source_index"]))
    if row_stride(arrays["timestamp"]) != episode["stride"] or len(arrays["state"]) != episode["length"]:
        raise ValueError(
            f"episode {position} (source {episode['source_index']}): the source rows changed since the plan"
        )
    kept = kept_row_columns(arrays, episode["stride"])
    num_kept_rows = len(kept["frame_index"])
    columns = {
        "observation.state": _fixed_size_list(kept["observation.state"]),
        "action": _fixed_size_list(kept["action"]),
        "timestamp": pa.array(kept["timestamp"]),
        "frame_index": pa.array(kept["frame_index"]),
        "episode_index": pa.array(np.full(num_kept_rows, position, dtype=np.int64)),
        "index": pa.array(episode["frame_offset"] + np.arange(num_kept_rows, dtype=np.int64)),
        "task_index": pa.array(np.full(num_kept_rows, episode["task_index"], dtype=np.int64)),
    }
    for key, path in episode["videos"].items():
        target_video = out / "videos" / chunk / f"observation.images.{key}" / f"episode_{position:06d}.mp4"
        if episode["video_actions"][key] == "copy":
            copy_video(source_root / path, target_video)
        else:
            target_video.parent.mkdir(parents=True, exist_ok=True)
            target_video.write_bytes(rewrite_video((source_root / path).read_bytes(), num_kept_rows))
    buffer = io.BytesIO()
    pq.write_table(pa.table(columns), buffer)
    target = out / "data" / chunk / f"episode_{position:06d}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(buffer.getvalue())
    stats = {key: feature_stats(kept[key]) for key in ("observation.state", "action", "timestamp", "frame_index")}
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(
        json.dumps(
            {
                "source_index": episode["source_index"],
                "plan_digest": episode["plan_digest"],
                "length": num_kept_rows,
                "stats": stats,
            }
        )
    )


def _written_for(sidecar: dict, episode: dict) -> bool:
    """Whether a converted episode's sidecar records this planned episode, under the same plan."""
    return (
        sidecar.get("source_index") == episode["source_index"]
        and sidecar.get("plan_digest") == episode["plan_digest"]
        and sidecar.get("length") == episode["kept_rows"]
    )


def task_indices(episodes: list[dict]) -> dict[str, int]:
    """Instruction text to task index, numbered in order of first appearance."""
    indices: dict[str, int] = {}
    for episode in episodes:
        indices.setdefault(instruction(episode["task"]), len(indices))
    return indices


def instruction(title: str) -> str:
    return INSTRUCTION_REWRITES.get(title, title)


def _planned(output_root: epath.Path) -> dict:
    """The plan, with every episode's position, frame offset and task index, and the digest that identifies the plan
    and the instructions it is written with."""
    plan_text = (output_root / "_conversion" / "plan.json").read_text()
    planned = json.loads(plan_text)
    digest = hashlib.sha256((plan_text + json.dumps(INSTRUCTION_REWRITES, sort_keys=True)).encode()).hexdigest()
    tasks = task_indices(planned["episodes"])
    lengths = [episode["kept_rows"] for episode in planned["episodes"]]
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int).tolist()
    for position, (episode, offset) in enumerate(zip(planned["episodes"], offsets, strict=True)):
        episode.update(
            position=position,
            frame_offset=offset,
            task_index=tasks[instruction(episode["task"])],
            plan_digest=digest,
        )
    planned["tasks"] = tasks
    return planned


def convert(args: argparse.Namespace) -> None:
    output_root = epath.Path(args.output_root)
    planned = _planned(output_root)
    source_root = epath.Path(planned["source_root"])
    grouped = _episodes_by_data_file(planned["episodes"])
    mine = list(grouped.items())[worker_index() :: args.num_shards]
    for data_file, episodes in mine:
        table = pq.read_table(io.BytesIO((source_root / data_file).read_bytes()))
        with concurrent.futures.ThreadPoolExecutor(args.num_workers) as pool:
            futures = [pool.submit(convert_episode, source_root, output_root, episode, table) for episode in episodes]
            for future in futures:
                future.result()
        print(f"converted {data_file}: {len(episodes)} episodes", flush=True)


def info_json(episodes: list[dict], num_tasks: int) -> dict:
    video = {
        "dtype": "video",
        "shape": [360, 640, 3],
        "names": ["height", "width", "channel"],
        "video_info": {"video.fps": FPS, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
    }
    joints = {"dtype": "float32", "shape": [len(JOINT_NAMES)], "names": list(JOINT_NAMES)}
    total_frames = sum(episode["kept_rows"] for episode in episodes)
    return {
        "codebase_version": "v2.1",
        "robot_type": "trossen_stationary_ai",
        "total_episodes": len(episodes),
        "total_frames": total_frames,
        "total_tasks": num_tasks,
        "total_videos": len(episodes) * len(CAMERA_KEYS),
        "total_chunks": (len(episodes) + 999) // 1000,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": joints,
            "action": joints,
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            **{f"observation.images.{key}": video for key in CAMERA_KEYS},
        },
    }


def duplicate_recordings(source_root: epath.Path, episodes: list[dict]) -> dict[int, tuple[int, bool]]:
    """Planned episodes that repeat an earlier one's recording: position -> (position of the first copy, whether the
    copies' task titles disagree), with the first copy itself listed when its titles disagree.

    Copies share their joint readings exactly, so they are found by their rows' count and the release's per-episode
    statistics of the state (minimum, maximum, mean and standard deviation of every column).
    """
    table = pq.read_table(
        io.BytesIO((source_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet").read_bytes()),
        columns=[
            "episode_index",
            "length",
            *(f"stats/observation.state/{name}" for name in ("min", "max", "mean", "std")),
        ],
    )
    fingerprints = {
        row["episode_index"]: (
            row["length"],
            *(tuple(row[f"stats/observation.state/{name}"]) for name in ("min", "max", "mean", "std")),
        )
        for row in table.to_pylist()
    }
    groups: dict[tuple, list[int]] = {}
    for position, episode in enumerate(episodes):
        groups.setdefault(fingerprints[episode["source_index"]], []).append(position)
    duplicates = {}
    for positions in groups.values():
        if len(positions) < 2:
            continue
        disagree = len({episodes[position]["task"] for position in positions}) > 1
        for position in positions[1:]:
            duplicates[position] = (positions[0], disagree)
        if disagree:
            duplicates[positions[0]] = (positions[0], True)
    return duplicates


def _read_json(path: epath.Path) -> dict:
    return json.loads(path.read_text())


def finalize(args: argparse.Namespace) -> None:
    output_root = epath.Path(args.output_root)
    planned = _planned(output_root)
    episodes = planned["episodes"]
    out = output_root / DATASET_NAME
    sidecar_paths = [
        output_root / "_conversion" / "episodes" / f"episode_{position:06d}.json" for position in range(len(episodes))
    ]
    with concurrent.futures.ThreadPoolExecutor(64) as pool:
        present = list(pool.map(lambda path: path.exists(), sidecar_paths))
    missing = [position for position, exists in enumerate(present) if not exists]
    if missing:
        raise RuntimeError(f"{len(missing)} planned episodes were not converted, e.g. {missing[:5]}")
    written = {
        str(path.relative_to(out))
        for pattern in (
            "data/chunk-*/episode_*.parquet",
            *(f"videos/chunk-*/observation.images.{key}/episode_*.mp4" for key in CAMERA_KEYS),
        )
        for path in out.glob(pattern)
    }
    expected = {
        f"data/chunk-{position // 1000:03d}/episode_{position:06d}.parquet" for position in range(len(episodes))
    } | {
        f"videos/chunk-{position // 1000:03d}/observation.images.{key}/episode_{position:06d}.mp4"
        for position in range(len(episodes))
        for key in CAMERA_KEYS
    }
    if written != expected:
        raise RuntimeError(f"files differ from the plan: {sorted(written ^ expected)[:5]}")
    with concurrent.futures.ThreadPoolExecutor(64) as pool:
        converted = list(pool.map(_read_json, sidecar_paths))
    stale = [
        position
        for position, (episode, sidecar) in enumerate(zip(episodes, converted, strict=True))
        if not _written_for(sidecar, episode)
    ]
    if stale:
        raise RuntimeError(f"{len(stale)} converted episodes were written for another plan or source, e.g. {stale[:5]}")
    duplicates = duplicate_recordings(epath.Path(planned["source_root"]), episodes)
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(json.dumps(info_json(episodes, len(planned["tasks"])), indent=2))
    (meta / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": index, "task": text}) + "\n" for text, index in planned["tasks"].items())
    )
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "episode_index": episode["position"],
                    "tasks": [instruction(episode["task"])],
                    "length": episode["kept_rows"],
                    "source": {
                        "index": episode["source_index"],
                        "task": episode["task"],
                        "data_file": episode["data_file"],
                        "videos": episode["videos"],
                        "rows_per_frame": episode["stride"],
                        "video_actions": episode["video_actions"],
                    },
                    "pixel_aspects": episode["pixel_aspects"],
                    "first_clear_frame": episode["first_clear_frame"],
                    "duplicate_of": duplicates.get(episode["position"], (None, False))[0],
                    "duplicate_titles_disagree": duplicates.get(episode["position"], (None, False))[1],
                    "subtasks": episode["subtasks"],
                }
            )
            + "\n"
            for episode in episodes
        )
    )
    (meta / "episodes_stats.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": position, "stats": sidecar["stats"]}) + "\n"
            for position, sidecar in enumerate(converted)
        )
    )
    manifest = [
        {
            "source_index": episode["source_index"],
            "kept": True,
            "episode_index": episode["position"],
            "rows_per_frame": episode["stride"],
        }
        for episode in episodes
    ] + [
        {"source_index": skipped["source_index"], "kept": False, "reason": skipped["reason"]}
        for skipped in planned["skipped"]
    ]
    manifest.sort(key=lambda entry: entry["source_index"])
    (output_root / "manifest.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in manifest))
    print(f"{DATASET_NAME}: {len(episodes)} episodes, {len(planned['skipped'])} skipped", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    measure_parser = commands.add_parser("measure")
    measure_parser.add_argument("--source-root", required=True)
    measure_parser.add_argument("--output-root", required=True)
    measure_parser.add_argument("--num-shards", type=int, required=True)
    measure_parser.add_argument("--num-workers", type=int, default=16)
    plan_parser = commands.add_parser("plan")
    plan_parser.add_argument("--source-root", required=True)
    plan_parser.add_argument("--output-root", required=True)
    convert_parser = commands.add_parser("convert")
    convert_parser.add_argument("--output-root", required=True)
    convert_parser.add_argument("--num-shards", type=int, required=True)
    convert_parser.add_argument("--num-workers", type=int, default=16)
    finalize_parser = commands.add_parser("finalize")
    finalize_parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    handlers = {"measure": measure, "plan": plan, "convert": convert, "finalize": finalize}
    handlers[args.command](args)


if __name__ == "__main__":
    main()
