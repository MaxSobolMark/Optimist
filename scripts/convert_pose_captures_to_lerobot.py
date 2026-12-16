# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Convert hand-collected YAM initial poses into a LeRobot video-validation dataset.

`capture_poses.py` records one still from each of three cameras plus the joint trajectory the
operator then walks the arms through. The camera videos are encoded at Molmo YAM's stored 640x360
resolution before the normal data loader assembles the model's 544x448 composite view. This matches
the resampling history of the closest training dataset without the obsolete 224x224 intermediate.

The observation is necessarily static because no future camera frames are recorded. Validation
takes the first retained frame from each episode. Its observation state is the captured pose and
its first action is the first resampled recorded action. Later state rows trail the action rows by
one step. A short take is padded at the end with its terminal pose so the mixed-action model's full
90-step conditioning window is present in the dataset rather than being repeated implicitly by the
loader.

The dataset rate is fixed at the model's 30 Hz training rate. Capture labels become instructions
automatically; a trailing numeric instance marker such as `"pick up the plate (2)"` is removed.
`--instruction STEM=TEXT` remains available for exceptional overrides. Conversion also writes
`meta/prompts.json`, ready for `encode_ltx25_text_features.py`.

Usage:
    uv run scripts/convert_pose_captures_to_lerobot.py \\
        --captures-dir ~/pose_captures \\
        --out-dir /work/project/datasets/yam_pose_validation
"""

import argparse
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 30
ACTION_CONDITIONING_HORIZON = 90
SOURCE_FRAME_HEIGHT = 360
SOURCE_FRAME_WIDTH = 640
CHUNKS_SIZE = 1000
ROBOT_TYPE = "yam"
CODEBASE_VERSION = "v2.1"
_INSTANCE_SUFFIX = re.compile(r"\s+\(\d+\)\s*$")

# Sidecar image suffix -> LeRobot video key. The YAM validation camera layout names these without
# the `observation.images.` prefix.
CAMERA_KEYS = {
    "base_0_rgb": "observation.images.top",
    "left_wrist_0_rgb": "observation.images.left_wrist",
    "right_wrist_0_rgb": "observation.images.right_wrist",
}


def _encode_still(image_path: pathlib.Path, out_path: pathlib.Path, num_frames: int) -> None:
    """Encode one still at Molmo YAM's stored resolution and the model's 30 Hz data rate."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-framerate",
            str(FPS),
            "-i",
            str(image_path),
            "-vf",
            f"scale={SOURCE_FRAME_WIDTH}:{SOURCE_FRAME_HEIGHT}:flags=bilinear",
            "-frames:v",
            str(num_frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        check=True,
    )


def _decoded_frame_count(video_path: pathlib.Path) -> int:
    """Return the decoded frame count reported by ffprobe."""
    completed = subprocess.run(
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
            "default=nokey=1:noprint_wrappers=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(completed.stdout.strip())


def _resample(states: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Interpolate a broker-rate take onto the model's uniform 30 Hz grid."""
    if states.ndim != 2 or states.shape[1] != 14:
        raise ValueError(f"actions_14d must have shape [samples, 14], got {states.shape}.")
    if timestamps.ndim != 1 or len(timestamps) != len(states):
        raise ValueError(f"timestamps_s must have shape [{len(states)}], got {timestamps.shape}.")
    if not np.isfinite(states).all() or not np.isfinite(timestamps).all():
        raise ValueError("actions_14d and timestamps_s must contain only finite values.")
    if len(timestamps) < 2 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps_s must contain at least two strictly increasing samples.")

    timestamps = timestamps - timestamps[0]
    duration = float(timestamps[-1])
    target = np.arange(0.0, duration + 1e-9, 1.0 / FPS, dtype=np.float64)
    return np.stack([np.interp(target, timestamps, states[:, dim]) for dim in range(states.shape[1])], axis=1).astype(
        np.float32
    )


def build_episode_series(sidecar: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Return aligned 30 Hz state/action series and the terminal padding length."""
    actions = sidecar.get("actions")
    if not actions or not actions.get("actions_14d"):
        raise ValueError("capture has no recorded actions; record the motion that should follow this initial pose")
    if not actions.get("motion_detected"):
        raise ValueError("capture recorded no motion above threshold; re-record it")

    recorded = _resample(
        np.asarray(actions["actions_14d"], dtype=np.float32),
        np.asarray(actions["timestamps_s"], dtype=np.float64),
    )
    pose = np.asarray(actions["pose_state_14d"], dtype=np.float32)
    if pose.shape != (14,) or not np.isfinite(pose).all():
        raise ValueError(f"pose_state_14d must contain 14 finite values, got shape {pose.shape}.")

    tail_pad = max(0, ACTION_CONDITIONING_HORIZON - len(recorded))
    action_series = np.concatenate([recorded, np.repeat(recorded[-1][None], tail_pad, axis=0)])
    state_series = np.concatenate([pose[None], action_series[:-1]])
    return state_series, action_series, tail_pad


def _instruction(sidecar: dict, stem: str, overrides: dict[str, str]) -> str:
    if stem in overrides:
        return overrides[stem]
    instruction = sidecar.get("instruction")
    if instruction is not None:
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"{stem}: instruction must be a non-empty string.")
        return instruction.strip()
    label = sidecar.get("label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{stem}: capture needs a non-empty label or an --instruction override.")
    return _INSTANCE_SUFFIX.sub("", label).strip()


def _prompt_key(instruction: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", instruction.lower()).strip("_")[:80] or "prompt"
    digest = hashlib.sha256(instruction.encode()).hexdigest()[:8]
    return f"{slug}_{digest}"


def _image_dimensions(image_path: pathlib.Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        if image.mode != "RGB":
            raise ValueError(f"{image_path} must be an RGB image, got mode {image.mode!r}.")
        width, height = image.size
    return height, width


def _parse_instruction_overrides(entries: list[str]) -> dict[str, str]:
    instructions: dict[str, str] = {}
    for entry in entries:
        stem, separator, text = entry.partition("=")
        if not separator or not stem or not text.strip():
            raise SystemExit(f"--instruction needs STEM=TEXT, got {entry!r}")
        if stem in instructions:
            raise SystemExit(f"duplicate --instruction for {stem!r}")
        instructions[stem] = text.strip()
    return instructions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--instruction",
        action="append",
        default=[],
        metavar="STEM=TEXT",
        help="Override the sidecar instruction or label for one capture.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    instructions = _parse_instruction_overrides(args.instruction)
    captures_dir = pathlib.Path(args.captures_dir).expanduser().resolve()
    out_dir = pathlib.Path(args.out_dir).expanduser().resolve()
    if out_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{out_dir} exists; pass --overwrite to rebuild it")
        shutil.rmtree(out_dir)

    sidecar_paths = sorted(captures_dir.glob("*.json"))
    if not sidecar_paths:
        raise SystemExit(f"no capture sidecars under {captures_dir}")
    unknown_overrides = sorted(set(instructions) - {path.stem for path in sidecar_paths})
    if unknown_overrides:
        raise SystemExit(f"--instruction names captures that do not exist: {', '.join(unknown_overrides)}")

    task_indices: dict[str, int] = {}
    episodes_meta = []
    source_camera_dimensions: dict[str, tuple[int, int]] = {}
    global_index = 0
    total_frames = 0

    for episode_index, sidecar_path in enumerate(sidecar_paths):
        sidecar = json.loads(sidecar_path.read_text())
        try:
            state_series, action_series, tail_pad = build_episode_series(sidecar)
            instruction = _instruction(sidecar, sidecar_path.stem, instructions)
        except ValueError as error:
            raise SystemExit(f"{sidecar_path}: {error}") from error
        num_frames = len(action_series)
        task_index = task_indices.setdefault(instruction, len(task_indices))
        chunk = episode_index // CHUNKS_SIZE

        for suffix, video_key in CAMERA_KEYS.items():
            image_path = captures_dir / f"{sidecar_path.stem}_{suffix}.png"
            if not image_path.is_file():
                raise SystemExit(f"missing camera still {image_path}")
            try:
                dimensions = _image_dimensions(image_path)
            except ValueError as error:
                raise SystemExit(str(error)) from error
            previous_dimensions = source_camera_dimensions.setdefault(video_key, dimensions)
            if dimensions != previous_dimensions:
                raise SystemExit(
                    f"{image_path} is {dimensions[1]}x{dimensions[0]}, but {video_key} was already "
                    f"{previous_dimensions[1]}x{previous_dimensions[0]}"
                )

            video_path = out_dir / f"videos/chunk-{chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            _encode_still(image_path, video_path, num_frames)
            decoded = _decoded_frame_count(video_path)
            if decoded != num_frames:
                raise SystemExit(f"{video_path} decoded {decoded} frames, expected {num_frames}")

        table = pa.table(
            {
                "observation.state": pa.array(state_series.tolist(), type=pa.list_(pa.float32())),
                "action": pa.array(action_series.tolist(), type=pa.list_(pa.float32())),
                "timestamp": pa.array((np.arange(num_frames) / FPS).astype(np.float32)),
                "frame_index": pa.array(np.arange(num_frames, dtype=np.int64)),
                "episode_index": pa.array(np.full(num_frames, episode_index, dtype=np.int64)),
                "index": pa.array(np.arange(global_index, global_index + num_frames, dtype=np.int64)),
                "task_index": pa.array(np.full(num_frames, task_index, dtype=np.int64)),
            }
        )
        data_path = out_dir / f"data/chunk-{chunk:03d}/episode_{episode_index:06d}.parquet"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, data_path)

        episodes_meta.append({"episode_index": episode_index, "tasks": [instruction], "length": num_frames})
        global_index += num_frames
        total_frames += num_frames

        num_recorded = num_frames - tail_pad
        layout = f"recorded {num_recorded} + tail pad {tail_pad}; first retained action is frame 0"
        print(
            f"[{sidecar_path.stem}] {num_frames} frames @ {FPS}fps ({layout}); task {task_index} {instruction!r}",
            flush=True,
        )

    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    features = {
        "observation.state": {"dtype": "float32", "shape": [14], "names": None},
        "action": {"dtype": "float32", "shape": [14], "names": None},
        **{
            video_key: {
                "dtype": "video",
                "shape": [3, SOURCE_FRAME_HEIGHT, SOURCE_FRAME_WIDTH],
                "names": ["channels", "height", "width"],
                "info": {"video.fps": float(FPS), "video.codec": "h264", "video.pix_fmt": "yuv420p"},
            }
            for video_key in CAMERA_KEYS.values()
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    (meta_dir / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": CODEBASE_VERSION,
                "robot_type": ROBOT_TYPE,
                "total_episodes": len(episodes_meta),
                "total_frames": total_frames,
                "total_tasks": len(task_indices),
                "total_videos": len(episodes_meta) * len(CAMERA_KEYS),
                "total_chunks": math.ceil(len(episodes_meta) / CHUNKS_SIZE),
                "chunks_size": CHUNKS_SIZE,
                "fps": FPS,
                "splits": {"train": f"0:{len(episodes_meta)}"},
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": features,
            },
            indent=2,
        )
    )
    with (meta_dir / "episodes.jsonl").open("w") as handle:
        for record in episodes_meta:
            handle.write(json.dumps(record) + "\n")
    with (meta_dir / "tasks.jsonl").open("w") as handle:
        for task, index in sorted(task_indices.items(), key=lambda item: item[1]):
            handle.write(json.dumps({"task_index": index, "task": task}) + "\n")
    prompt_manifest = {_prompt_key(task): task for task in task_indices}
    (meta_dir / "prompts.json").write_text(json.dumps(prompt_manifest, indent=2, sort_keys=True) + "\n")

    print(f"wrote {len(episodes_meta)} episodes / {total_frames} frames to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
