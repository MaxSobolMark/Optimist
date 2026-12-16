#!/usr/bin/env python3
"""Convert RealSource World (Realman RS-02) into LeRobot v2.1 datasets that the standard layout reads correctly.

The release (`RealmanRobot/RealSource-World`, copied to a bucket) is LeRobot v2.1 already, one dataset per task
folder, at 30 fps with H.264 1280x720 videos from the head camera and both wrist cameras. The conversion fixes what
keeps it from being read as is:
  - Pairing. `meta/episodes.jsonl` numbers the episodes 0..N-1 and lists each one's videos under its own number, but in
    two task folders the data files skip numbers (Organize_the_toys has none for 1279-1311 and 1324-1325, Arrange the
    items on the conference table none for 0-23), so the data file under an episode's number is another recording.
    Every episode is paired with the data file at its position in number order, which is its own file wherever the
    numbers have no gaps; the conversion fails wherever the data file's row count, the index's length and every
    video's frame count (its video packets: one per frame in these H.264 files) do not all agree.
  - Missing files. An episode the index lists without one of its videos is skipped. A missing data file fails the plan:
    data files pair by position, so their count must match the index's.
  - Layout. Kept episodes are renumbered contiguously; the cameras become `cam_high_rgb`, `cam_left_wrist_rgb` and
    `cam_right_wrist_rgb`; videos are copied byte for byte (frame i of each video is row i of the data file).
  - Metadata. Each episode's success rating, quality labels and annotated steps (`meta/sub_tasks.jsonl`) and its camera
    calibration (`meta/camera.json`, which the head-camera motion measurement uses to mask out the arms) go into
    `meta/episodes.jsonl`; `info.json` states the real codec (the release's says AV1).
  - Instructions. Each episode's instruction is its task folder's title; the titles that are garbled or not commands
    are rewritten (`INSTRUCTION_REWRITES`, checked against the annotated steps and the videos), and the release's
    title is kept in the episode's `source`.
  - Head-camera motion. The head camera rides on the lift, and the head's pan and tilt joints and the wheeled base are
    not recorded, so how the head camera moves is measured from its video (`head_camera_path`) and stored per row as
    `observation.head_camera_path`; the loader drops every training window in which it moves.

Every source row is kept: the state's 71 values (joints, grippers, lift height, wrist force/torque, joint velocities and
accelerations, end-effector poses) and the action's 17 (leader joints, grippers, lift command).

Four steps, so that the work runs on every host of a pod:
    plan                 reads every task folder's metadata and data-file listing; writes
                         `<output>/_conversion/plan.json`
    convert              copies this host's share of the planned episodes (`--num-shards`, the host's worker index)
    measure-head-motion  adds `observation.head_camera_path` to this host's share of the converted episodes
    finalize             checks every planned episode was written and measured, and writes each dataset's `meta/` and
                         the manifest

Output: `<output>/RealSource_<task>/{data,videos,meta}`; task folders nested one level deeper (the long unannotated
tasks) take their inner folder's name.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import concurrent.futures
import functools
import io
import json
import os
import re
import urllib.request

import av
import cv2
from etils import epath
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import optimist_core.array_typing as at
import optimist_core.robot_models as robot_models
import optimist_data.realsource_lerobot_dataset as realsource_dataset

SOURCE_CAMERAS = ("head_camera", "left_hand_camera", "right_hand_camera")
CAMERA_KEYS = ("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb")
FPS = 30
TIMESTAMP_TOLERANCE_S = 1e-3
_EPISODE_FILE = re.compile(r"episode_(\d+)\.(parquet|mp4)$")

# The release's task titles that are garbled or not commands, and the instructions written for them.
INSTRUCTION_REWRITES = {
    "Cable Plugging able": "Plug the ethernet cable into the server's network port",
    "Cleaning and organizing of books": "Clean and organize the books",
    "Conveyor belt sorts and separates different parts": "Sort the parts from the conveyor belt",
    "Dishwasher cleans tableware": "Load the tableware into the dishwasher",
    "Fruit shelving and arrangement": "Shelve and arrange the fruit",
    "Storage and arrangement of clothes on the bed": "Put away the clothes on the bed",
    "Storage and arrangement of clothes on the sofa": "Put away the clothes on the sofa",
    "Making steamed potatoes": "Steam the potatoes",
    "Steaming rice in a rice cooker": "Steam rice in the rice cooker",
}

# Head-camera motion is measured between frames this far apart, on frames scaled by MOTION_SCALE.
MOTION_STEP_FRAMES = 3
MOTION_SCALE = 0.5
# A measurement is still when this share of the tracked background features moved under STILL_PX (scaled pixels) from
# the keyframe, which is replaced every KEYFRAME_STEPS measurements (1.5 s).
STILL_PX = 0.3
STILL_FRACTION = 0.4
MIN_TRACKED_FEATURES = 20
KEYFRAME_STEPS = 15
# The image corners whose motion is stored, as fractions of the width and height.
_CORNER_FRACTIONS = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
# The release has no meshes for the gripper body or the wrist camera, so the arm mask adds a 7 cm-radius cylinder along
# link 7's +z out to 0.26 m, past the finger pads, and a 5 cm-radius sphere at each wrist camera (link 7 +x on the left
# arm, -x on the right). Distances in metres, in link 7's frame.
_TOOL_RING_ANGLES = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
_TOOL_POINTS = np.array(
    [
        (radius * np.cos(angle), radius * np.sin(angle), z)
        for z in np.linspace(0.0, 0.26, 14)
        for radius in (0.0, 0.035, 0.07)
        for angle in _TOOL_RING_ANGLES
    ]
)
_SPHERE_DIRECTIONS = np.random.default_rng(0).normal(size=(200, 3))
_CAMERA_POINTS = 0.05 * _SPHERE_DIRECTIONS / np.linalg.norm(_SPHERE_DIRECTIONS, axis=1, keepdims=True)
_WRIST_CAMERA_IN_LINK7 = {"left": (0.1332, 0.0, -0.025), "right": (-0.1332, 0.0, -0.025)}


def dataset_name(task_folder: str) -> str:
    return "RealSource_" + task_folder.rsplit("/", 1)[-1]


def file_number(path: str) -> int:
    match = _EPISODE_FILE.search(path)
    if match is None:
        raise ValueError(f"{path} is not an episode file")
    return int(match.group(1))


def task_folders(source_root: epath.Path) -> list[str]:
    """Every folder under `source_root`, at depth one or two, that holds a LeRobot dataset."""
    folders = []
    for child in sorted(source_root.iterdir(), key=lambda path: path.name):
        if (child / "meta" / "info.json").exists():
            folders.append(child.name)
        elif child.is_dir():
            folders += [
                f"{child.name}/{inner.name}"
                for inner in sorted(child.iterdir(), key=lambda path: path.name)
                if (inner / "meta" / "info.json").exists()
            ]
    return folders


def _jsonl(path: epath.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plan_task(source_root: epath.Path, task_folder: str) -> dict:
    """The planned episodes of one task folder, in the index's order, and the skipped ones with their reasons.

    The index's k-th episode is paired with the k-th data file in number order; `convert_episode` checks each pairing
    against the data file's row count and the videos' frame counts. An annotation whose frame count disagrees with the
    index fails here.
    """
    root = source_root / task_folder
    indexed_episodes = _jsonl(root / "meta" / "episodes.jsonl")
    if [episode["episode_index"] for episode in indexed_episodes] != list(range(len(indexed_episodes))):
        raise ValueError(f"{task_folder}: the index does not number its episodes 0..{len(indexed_episodes) - 1}")
    data_files = sorted(
        (str(path.relative_to(root)) for path in root.glob("data/chunk-*/episode_*.parquet")), key=file_number
    )
    if len(data_files) != len(indexed_episodes):
        raise ValueError(f"{task_folder}: {len(data_files)} data files for {len(indexed_episodes)} indexed episodes")
    videos_present = {str(path.relative_to(root)) for path in root.glob("videos/chunk-*/*/episode_*.mp4")}
    annotations = {}
    if (root / "meta" / "sub_tasks.jsonl").exists():
        annotations = {entry["episode_index"]: entry for entry in _jsonl(root / "meta" / "sub_tasks.jsonl")}
    calibration = json.loads((root / "meta" / "camera.json").read_text())
    planned, skipped = [], []
    for position, (episode, data_file) in enumerate(zip(indexed_episodes, data_files, strict=True)):
        videos = [episode["videos"][f"observation.images.{camera}"] for camera in SOURCE_CAMERAS]
        missing = [video for video in videos if video not in videos_present]
        if missing:
            skipped.append({"index": position, "reason": f"no video file {missing}"})
            continue
        annotation = annotations.get(position)
        if annotation is not None and annotation["total_frames"] != episode["length"]:
            raise ValueError(f"{task_folder} episode {position}: annotated {annotation['total_frames']} frames")
        (task,) = episode["tasks"]
        planned.append(
            {
                "source_index": position,
                "data_file": data_file,
                "videos": videos,
                "length": episode["length"],
                "task": task,
                "success_rating": None if annotation is None else annotation["success_rating"],
                "quality_assessments": None if annotation is None else annotation["quality_assessments"],
                "task_steps": [] if annotation is None else annotation["task_steps"],
                "camera_calibration": calibration[f"episode_{position:06d}"],
            }
        )
    return {"task_folder": task_folder, "dataset": dataset_name(task_folder), "episodes": planned, "skipped": skipped}


def plan(args: argparse.Namespace) -> None:
    source_root = epath.Path(args.source_root)
    folders = task_folders(source_root)
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        tasks = list(pool.map(lambda folder: plan_task(source_root, folder), folders))
    names = [task["dataset"] for task in tasks]
    if len(set(names)) != len(names):
        raise ValueError(f"task folders map to the same dataset name: {names}")
    out = epath.Path(args.output_root) / "_conversion" / "plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source_root": args.source_root, "tasks": tasks}))
    planned = sum(len(task["episodes"]) for task in tasks)
    skipped = sum(len(task["skipped"]) for task in tasks)
    print(f"planned {planned} episodes in {len(tasks)} datasets, skipped {skipped}")


def video_frame_count(data: bytes) -> int:
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        return sum(1 for packet in container.demux(stream) if packet.size)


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


def convert_episode(
    source_root: epath.Path, output_root: epath.Path, folder_plan: dict, position: int, frame_offset: int
) -> None:
    """Write one planned episode under its new number `position`: check its rows, timestamps and video frame counts
    against the index, copy its videos, renumber its `episode_index`, `index` and `task_index` columns, and record its
    row statistics in a sidecar."""
    episode = folder_plan["episodes"][position]
    root = source_root / folder_plan["task_folder"]
    out = output_root / folder_plan["dataset"]
    chunk = f"chunk-{position // 1000:03d}"
    # The data file written below has no head-camera motion, so an earlier measurement of it no longer holds.
    (output_root / "_conversion" / folder_plan["dataset"] / f"head_motion_{position:06d}.json").unlink(missing_ok=True)
    table = pq.read_table(io.BytesIO((root / episode["data_file"]).read_bytes()))
    rows = table.num_rows
    name = f"{folder_plan['dataset']} episode {position} (source {episode['source_index']}, {episode['data_file']})"
    if rows != episode["length"]:
        raise ValueError(f"{name}: {rows} rows, the index says {episode['length']}")
    timestamps = np.asarray(table.column("timestamp").to_pylist(), dtype=np.float64)
    if np.abs(timestamps - np.arange(rows) / FPS).max() > TIMESTAMP_TOLERANCE_S:
        raise ValueError(f"{name}: timestamps leave the {FPS} fps grid")
    if table.column("frame_index").to_pylist() != list(range(rows)):
        raise ValueError(f"{name}: frame_index is not 0..{rows - 1}")
    videos = {key: (root / video).read_bytes() for key, video in zip(CAMERA_KEYS, episode["videos"], strict=True)}
    for key, data in videos.items():
        frames = video_frame_count(data)
        if frames != rows:
            raise ValueError(f"{name}: {key} has {frames} frames for {rows} rows")
    for key, data in videos.items():
        target = out / "videos" / chunk / f"observation.images.{key}" / f"episode_{position:06d}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    for column, values in (
        ("episode_index", np.full(rows, position, dtype=np.int64)),
        ("index", frame_offset + np.arange(rows, dtype=np.int64)),
        ("task_index", np.zeros(rows, dtype=np.int64)),
    ):
        table = table.set_column(table.schema.get_field_index(column), column, pa.array(values))
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    target = out / "data" / chunk / f"episode_{position:06d}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(buffer.getvalue())
    stats = {
        column: feature_stats(np.stack(table.column(column).to_numpy(zero_copy_only=False)))
        for column in ("observation.state", "action")
    }
    stats.update({column: feature_stats(table.column(column).to_numpy()) for column in ("timestamp", "frame_index")})
    sidecar = output_root / "_conversion" / folder_plan["dataset"] / f"episode_{position:06d}.json"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps({"length": rows, "stats": stats}))


# =============================================================================
# Head-camera motion
# =============================================================================


@functools.cache
def _arm_vertices(side: str) -> list[at.Float[np.ndarray, "vertices 3"]]:
    return [mesh.vertices for mesh in realsource_dataset.arm_model(side).visual_meshes(decimation_cell_m=0.01)]


def arm_mask(
    state_row: at.Float[np.ndarray, " values"], calibration: dict, shape: tuple[int, int]
) -> at.UInt8[np.ndarray, "height width"]:
    """255 at the pixels where either arm, its gripper or its wrist camera can appear in the head image scaled by
    MOTION_SCALE (`shape` is its height and width), 0 elsewhere.

    The arms are posed from the recorded joints and projected through the episode's calibration: `*_arm_to_eye` is the
    head camera's pose in that arm's base frame (checked by projecting recorded grasp points onto the grippers).
    """
    intrinsics = calibration["camera_parameters"]["head"]["720P"]
    camera_matrix, distortion = np.array(intrinsics["MTX"]), np.array(intrinsics["DIST"])
    mask = np.zeros(shape, np.uint8)
    for side, joints, gripper in (
        ("left", realsource_dataset.LEFT_JOINTS, realsource_dataset.LEFT_GRIPPER),
        ("right", realsource_dataset.RIGHT_JOINTS, realsource_dataset.RIGHT_GRIPPER),
    ):
        arm = realsource_dataset.arm_model(side)
        # Building the vertices the first time poses the arm at home, so they come before the arm is posed.
        vertices_by_geom = _arm_vertices(side)
        transforms = arm.geom_transforms(state_row[joints], float(state_row[gripper]))
        points = [
            vertices @ transform[:, :3].T + transform[:, 3]
            for transform, vertices in zip(transforms, vertices_by_geom, strict=True)
        ]
        # The arm's MuJoCo state holds the pose `geom_transforms` set just above.
        flange = arm.data.body(arm.spec.grasp_frame.flange_body)
        rotation, origin = flange.xmat.reshape(3, 3), flange.xpos
        points += [
            _TOOL_POINTS @ rotation.T + origin,
            (_CAMERA_POINTS + _WRIST_CAMERA_IN_LINK7[side]) @ rotation.T + origin,
        ]
        extrinsics = calibration["hand_eye"][f"{side}_arm_to_eye"]
        camera_in_base = robot_models.base_transform(np.array(extrinsics["T"]).ravel(), np.array(extrinsics["R"]))
        base_to_camera = np.linalg.inv(camera_in_base)
        in_camera = np.concatenate(points) @ base_to_camera[:3, :3].T + base_to_camera[:3, 3]
        in_camera = in_camera[in_camera[:, 2] > 0.05]
        # Points outside the field of view would land anywhere through the distortion polynomial.
        ratio = in_camera[:, :2] / in_camera[:, 2:]
        in_camera = in_camera[(np.abs(ratio[:, 0]) < 1.3) & (np.abs(ratio[:, 1]) < 0.9)]
        if len(in_camera):
            pixels, _ = cv2.projectPoints(in_camera, np.zeros(3), np.zeros(3), camera_matrix, distortion)
            for u, v in (pixels.reshape(len(in_camera), 2) * MOTION_SCALE).astype(int):
                cv2.circle(mask, (int(u), int(v)), 5, 255, -1)
    return cv2.dilate(mask, np.ones((21, 21), np.uint8))


def _track(
    keyframe: at.UInt8[np.ndarray, "height width"],
    current: at.UInt8[np.ndarray, "height width"],
    keyframe_points: at.Float[np.ndarray, "points 1 2"],
    current_mask: at.UInt8[np.ndarray, "height width"] | None,
) -> tuple[at.Float[np.ndarray, "tracked 2"], at.Float[np.ndarray, "tracked 2"]]:
    """Track `keyframe_points` from `keyframe` into `current` (pyramidal Lucas-Kanade): the start and end positions of
    the points tracked successfully whose end lands outside `current_mask` (nonzero = arm)."""
    if len(keyframe_points) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    end, status, _ = cv2.calcOpticalFlowPyrLK(keyframe, current, keyframe_points, None, winSize=(21, 21), maxLevel=3)
    keep = status.ravel() == 1
    start, end = keyframe_points[keep].reshape(int(keep.sum()), 2), end[keep].reshape(int(keep.sum()), 2)
    if current_mask is not None and len(end):
        x = np.clip(end[:, 0].round().astype(int), 0, current_mask.shape[1] - 1)
        y = np.clip(end[:, 1].round().astype(int), 0, current_mask.shape[0] - 1)
        outside = current_mask[y, x] == 0
        start, end = start[outside], end[outside]
    return start, end


def relative_motion(
    start: at.Float[np.ndarray, "features 2"], end: at.Float[np.ndarray, "features 2"]
) -> at.Float[np.ndarray, "3 3"] | None:
    """The homogeneous image motion that takes the keyframe's background features `start` to `end`.

    Identity when enough features stayed put: a moving camera moves every one of them, while a large moving object (a
    shirt being hung) can outnumber the static ones in a fit of the whole image's motion. Otherwise a similarity
    (translation, rotation and scale) fitted with RANSAC; None when too few features can be tracked to tell.
    """
    if len(start) < MIN_TRACKED_FEATURES:
        return None
    if (np.linalg.norm(end - start, axis=1) < STILL_PX).mean() >= STILL_FRACTION:
        return np.eye(3)
    model, inliers = cv2.estimateAffinePartial2D(start, end, method=cv2.RANSAC, ransacReprojThreshold=1.0)
    if model is None or int(inliers.sum()) < MIN_TRACKED_FEATURES // 2:
        return None
    return np.vstack([model, (0.0, 0.0, 1.0)])


def head_camera_path(
    video: bytes,
    rows: int,
    excluded_pixels: Callable[[int, tuple[int, int]], at.UInt8[np.ndarray, "height width"]] | None = None,
) -> at.Float[np.ndarray, "rows 8"]:
    """How far each corner of the head image has moved since the episode's first frame, per row: (x, y) of the
    top-left, top-right, bottom-left and bottom-right corners, in full-resolution pixels.

    Every MOTION_STEP_FRAMES frames, background features are tracked from a keyframe up to KEYFRAME_STEPS measurements
    old, so slow motion adds up against the keyframe instead of hiding under the still threshold at each step, and the
    fitted similarity moves the corners, so rotation and zoom count as well as translation. Each row holds the path at
    the last measured frame at or before it. A measurement whose motion cannot be told leaves NaN on its rows (the
    loader treats them as moving) and starts a new keyframe; the path then resumes from the last measured motion, so
    motion during the gap is not added. `excluded_pixels(frame_index, scaled_shape)` returns the pixels to leave out
    (nonzero: the arms).
    """
    path = np.zeros((rows, 2 * len(_CORNER_FRACTIONS)))
    motion = np.eye(3)
    keyframe = keyframe_points = keyframe_motion = None
    keyframe_age = 0
    corners = None
    with av.open(io.BytesIO(video)) as container:
        container.streams.video[0].thread_type = "AUTO"
        for index, frame in enumerate(container.decode(video=0)):
            if index % MOTION_STEP_FRAMES:
                continue
            gray = cv2.resize(
                frame.to_ndarray(format="gray"), None, fx=MOTION_SCALE, fy=MOTION_SCALE, interpolation=cv2.INTER_AREA
            )
            if corners is None:
                corners = np.array(
                    [
                        (x_fraction * gray.shape[1], y_fraction * gray.shape[0], 1.0)
                        for x_fraction, y_fraction in _CORNER_FRACTIONS
                    ]
                )
            mask = None if excluded_pixels is None else excluded_pixels(index, gray.shape)
            step_rows = slice(index, min(index + MOTION_STEP_FRAMES, rows))
            if keyframe is not None:
                keyframe_age += 1
                relative = relative_motion(*_track(keyframe, gray, keyframe_points, mask))
                if relative is None:
                    path[step_rows] = np.nan
                    keyframe = None
                    continue
                motion = relative @ keyframe_motion
            moved = (corners @ motion.T)[:, :2] - corners[:, :2]
            path[step_rows] = moved.reshape(moved.size) / MOTION_SCALE
            if keyframe is None or keyframe_age >= KEYFRAME_STEPS:
                allowed = None if mask is None else cv2.bitwise_not(mask)
                points = cv2.goodFeaturesToTrack(gray, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=allowed)
                keyframe, keyframe_motion, keyframe_age = gray, motion, 0
                keyframe_points = np.zeros((0, 1, 2), np.float32) if points is None else points
    return path


def measure_head_motion_episode(output_root: epath.Path, folder_plan: dict, position: int) -> None:
    """Add `observation.head_camera_path` to one converted episode and record its statistics."""
    episode = folder_plan["episodes"][position]
    out = output_root / folder_plan["dataset"]
    chunk = f"chunk-{position // 1000:03d}"
    parquet = out / "data" / chunk / f"episode_{position:06d}.parquet"
    table = pq.read_table(io.BytesIO(parquet.read_bytes()))
    state = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64)
    head_video = out / "videos" / chunk / f"observation.images.{CAMERA_KEYS[0]}" / f"episode_{position:06d}.mp4"
    calibration = episode["camera_calibration"]
    path = head_camera_path(
        head_video.read_bytes(), table.num_rows, lambda index, shape: arm_mask(state[index], calibration, shape)
    )
    column_name = realsource_dataset.HEAD_CAMERA_PATH_COLUMN
    column = pa.array(list(path.astype(np.float32)), type=pa.list_(pa.float32()))
    if column_name in table.column_names:
        table = table.set_column(table.schema.get_field_index(column_name), column_name, column)
    else:
        table = table.append_column(column_name, column)
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    parquet_data = buffer.getvalue()
    parquet.write_bytes(parquet_data)
    unmeasured = np.isnan(path).any(axis=1)
    sidecar = output_root / "_conversion" / folder_plan["dataset"] / f"head_motion_{position:06d}.json"
    sidecar.write_text(
        json.dumps(
            {
                "unmeasured_rows": int(unmeasured.sum()),
                "parquet_bytes": len(parquet_data),
                "stats": feature_stats(path[~unmeasured] if (~unmeasured).any() else np.zeros((1, path.shape[1]))),
            }
        )
    )


def measure_head_motion(args: argparse.Namespace) -> None:
    output_root = epath.Path(args.output_root)
    planned = json.loads((output_root / "_conversion" / "plan.json").read_text())
    jobs = [
        (folder_plan, position) for folder_plan in planned["tasks"] for position in range(len(folder_plan["episodes"]))
    ]
    mine = jobs[worker_index() :: args.num_shards]
    # Processes, not threads: the measurement is CPU-bound Python and OpenCV, and the cached arm models hold MuJoCo
    # state that each measurement poses, which threads would share.
    with concurrent.futures.ProcessPoolExecutor(args.num_workers) as pool:
        futures = [
            pool.submit(measure_head_motion_episode, output_root, folder_plan, position)
            for folder_plan, position in mine
        ]
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            future.result()
            if done % 100 == 0:
                print(f"{done}/{len(mine)} episodes", flush=True)
    print(f"done: {len(mine)} episodes", flush=True)


def _frame_offsets(folder_plan: dict) -> list[int]:
    return (
        np.concatenate([[0], np.cumsum([episode["length"] for episode in folder_plan["episodes"]])[:-1]])
        .astype(int)
        .tolist()
    )


def worker_index() -> int:
    if "WORKER_INDEX" in os.environ:
        return int(os.environ["WORKER_INDEX"])
    request = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number",
        headers={"Metadata-Flavor": "Google"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return int(response.read().decode().strip())


def convert(args: argparse.Namespace) -> None:
    output_root = epath.Path(args.output_root)
    planned = json.loads((output_root / "_conversion" / "plan.json").read_text())
    source_root = epath.Path(planned["source_root"])
    jobs = [
        (folder_plan, position, offset)
        for folder_plan in planned["tasks"]
        for position, offset in enumerate(_frame_offsets(folder_plan))
    ]
    mine = jobs[worker_index() :: args.num_shards]
    with concurrent.futures.ThreadPoolExecutor(args.num_workers) as pool:
        futures = [pool.submit(convert_episode, source_root, output_root, *job) for job in mine]
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            future.result()
            if done % 100 == 0:
                print(f"{done}/{len(mine)} episodes", flush=True)
    print(f"done: {len(mine)} episodes", flush=True)


def info_json(source_info: dict, episodes: list[dict]) -> dict:
    video = {
        "dtype": "video",
        "shape": [720, 1280, 3],
        "names": ["height", "width", "channel"],
        "video_info": {"video.fps": FPS, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
    }
    features = {key: source_info["features"][key] for key in ("observation.state", "action")}
    features.update(
        {
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            realsource_dataset.HEAD_CAMERA_PATH_COLUMN: {
                "dtype": "float32",
                "shape": [8],
                "names": [
                    f"{corner}_{axis}_px"
                    for corner in ("top_left", "top_right", "bottom_left", "bottom_right")
                    for axis in ("x", "y")
                ],
            },
            **{f"observation.images.{key}": video for key in CAMERA_KEYS},
        }
    )
    return {
        "codebase_version": "v2.1",
        "robot_type": "RS-02",
        "total_episodes": len(episodes),
        "total_frames": sum(episode["length"] for episode in episodes),
        "total_tasks": 1,
        "total_videos": len(episodes) * len(CAMERA_KEYS),
        "total_chunks": (len(episodes) + 999) // 1000,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def _read_json(path: epath.Path) -> dict:
    return json.loads(path.read_text())


def finalize(args: argparse.Namespace) -> None:
    output_root = epath.Path(args.output_root)
    planned = json.loads((output_root / "_conversion" / "plan.json").read_text())
    source_root = epath.Path(planned["source_root"])
    manifest = []
    for folder_plan in planned["tasks"]:
        out = output_root / folder_plan["dataset"]
        episodes = folder_plan["episodes"]
        source_titles = {episode["task"] for episode in episodes}
        if len(source_titles) != 1:
            raise ValueError(f"{folder_plan['dataset']}: episodes carry several tasks {sorted(source_titles)}")
        sidecars = {path.name: path for path in (output_root / "_conversion" / folder_plan["dataset"]).glob("*_*.json")}
        missing = [position for position in range(len(episodes)) if f"episode_{position:06d}.json" not in sidecars]
        if missing:
            raise RuntimeError(
                f"{folder_plan['dataset']}: {len(missing)} planned episodes were not converted, e.g. {missing[:5]}"
            )
        unmeasured = [
            position for position in range(len(episodes)) if f"head_motion_{position:06d}.json" not in sidecars
        ]
        if unmeasured:
            raise RuntimeError(
                f"{folder_plan['dataset']}: {len(unmeasured)} episodes lack the head-camera motion, "
                f"e.g. {unmeasured[:5]}"
            )
        written = {
            str(path.relative_to(out))
            for pattern in ("data/chunk-*/episode_*.parquet", "videos/chunk-*/*/episode_*.mp4")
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
            raise RuntimeError(
                f"{folder_plan['dataset']}: files differ from the plan: {sorted(written ^ expected)[:5]}"
            )
        sidecar_paths = [sidecars[f"episode_{position:06d}.json"] for position in range(len(episodes))]
        motion_paths = [sidecars[f"head_motion_{position:06d}.json"] for position in range(len(episodes))]
        # A measurement holds only for the data file it wrote: a data file rewritten since has another size.
        parquet_paths = [
            out / "data" / f"chunk-{position // 1000:03d}" / f"episode_{position:06d}.parquet"
            for position in range(len(episodes))
        ]
        with concurrent.futures.ThreadPoolExecutor(32) as pool:
            converted = list(pool.map(_read_json, sidecar_paths))
            motions = list(pool.map(_read_json, motion_paths))
            sizes = list(pool.map(lambda path: path.stat().length, parquet_paths))
        stale = [
            position
            for position, (size, motion) in enumerate(zip(sizes, motions, strict=True))
            if size != motion["parquet_bytes"]
        ]
        if stale:
            raise RuntimeError(
                f"{folder_plan['dataset']}: {len(stale)} data files changed since their head-camera motion, "
                f"e.g. {stale[:5]}"
            )
        for sidecar, motion in zip(converted, motions, strict=True):
            sidecar["stats"][realsource_dataset.HEAD_CAMERA_PATH_COLUMN] = motion["stats"]
        for position, (episode, sidecar) in enumerate(zip(episodes, converted, strict=True)):
            if sidecar["length"] != episode["length"]:
                raise RuntimeError(f"{folder_plan['dataset']} episode {position}: converted {sidecar['length']} rows")
        source_info = json.loads((source_root / folder_plan["task_folder"] / "meta" / "info.json").read_text())
        (source_title,) = source_titles
        instruction = INSTRUCTION_REWRITES.get(source_title, source_title)
        meta = out / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "info.json").write_text(json.dumps(info_json(source_info, episodes), indent=2))
        (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": instruction}) + "\n")
        (meta / "episodes.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "episode_index": position,
                        "tasks": [instruction],
                        "length": episode["length"],
                        "source": {
                            "task_folder": folder_plan["task_folder"],
                            "task": episode["task"],
                            "index": episode["source_index"],
                            "data_file": episode["data_file"],
                            "videos": episode["videos"],
                        },
                        "success_rating": episode["success_rating"],
                        "quality_assessments": episode["quality_assessments"],
                        "task_steps": episode["task_steps"],
                        "camera_calibration": episode["camera_calibration"],
                    }
                )
                + "\n"
                for position, episode in enumerate(episodes)
            )
        )
        (meta / "episodes_stats.jsonl").write_text(
            "".join(
                json.dumps({"episode_index": position, "stats": sidecar["stats"]}) + "\n"
                for position, sidecar in enumerate(converted)
            )
        )
        manifest += [
            json.dumps(
                {
                    "task_folder": folder_plan["task_folder"],
                    "source_index": episode["source_index"],
                    "kept": True,
                    "episode_index": position,
                    "data_file": episode["data_file"],
                }
            )
            for position, episode in enumerate(episodes)
        ]
        manifest += [
            json.dumps(
                {
                    "task_folder": folder_plan["task_folder"],
                    "source_index": skipped["index"],
                    "kept": False,
                    "reason": skipped["reason"],
                }
            )
            for skipped in folder_plan["skipped"]
        ]
        print(f"{folder_plan['dataset']}: {len(episodes)} episodes, {len(folder_plan['skipped'])} skipped", flush=True)
    (output_root / "manifest.jsonl").write_text("\n".join(manifest) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser("plan")
    plan_parser.add_argument("--source-root", required=True)
    plan_parser.add_argument("--output-root", required=True)
    convert_parser = commands.add_parser("convert")
    convert_parser.add_argument("--output-root", required=True)
    convert_parser.add_argument("--num-shards", type=int, required=True)
    convert_parser.add_argument("--num-workers", type=int, default=16)
    motion_parser = commands.add_parser("measure-head-motion")
    motion_parser.add_argument("--output-root", required=True)
    motion_parser.add_argument("--num-shards", type=int, required=True)
    motion_parser.add_argument("--num-workers", type=int, default=16)
    finalize_parser = commands.add_parser("finalize")
    finalize_parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    handlers = {"plan": plan, "convert": convert, "measure-head-motion": measure_head_motion, "finalize": finalize}
    handlers[args.command](args)


if __name__ == "__main__":
    main()
