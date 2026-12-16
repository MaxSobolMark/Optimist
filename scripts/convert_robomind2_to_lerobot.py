#!/usr/bin/env python3
# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Convert RoboMIND 2.0 (AgileX, AgileX mobile and Franka) HDF5 episodes into LeRobot v2.1 datasets on a TPU pod.

RoboMIND 2.0 stores one `trajectory.hdf5` per episode. Each holds the cameras as per-row JPEGs
(`camera_observations/color_images/<camera>`), the robot (`puppet/*_align`) and the teleoperation leader
(`master/*_align`) with one row per recorder tick, and the language instruction as an attribute of `metadata`.
Timestamps are whole seconds, so times within a second come from a row's position in its second.

What is kept, per episode (anything else is skipped and recorded with its reason in the manifest):
  - The three training cameras exist (head and both wrists). Franka's four-camera rig has no wrist cameras, and a
    task can mix rigs, so this is decided per episode.
  - No training camera is frozen (fewer than 5 new images per second).
  - AgileX: the PiPER arm. Sessions recorded with AgileX's earlier arm (third joint positive, gripper read in other
    units) do not match the arm model and are skipped.
  - The timing can be recovered: the recorder writes a steady number of rows per whole second. Episodes whose rows
    per second jump (bursts and stalls) cannot be timed within a second and are skipped.
  - At least 15 frames per second (Franka), 24 new images per second from AgileX's head camera, and no camera stall
    longer than 0.5 s. Other cameras only need to be not frozen: a slow wrist camera is kept.
  - Every timestamp second follows the previous one or repeats it: a skipped or backward second cannot be timed.
  - Valid robot joint readings: within 2 pi, no single-row spike (a reading that leaves and returns while its neighbors
    agree), no one-row jump faster than the arms can move except across a camera stall, and AgileX grippers within
    their range. Readings that fail these are sensor glitches, which forward kinematics would turn into finite but
    impossible poses.
  - AgileX mobile: the base's measured pose and velocity, which the loader needs to drop windows where the head camera
    moves with the base.

Timelines:
  - AgileX: the cameras run at 30 fps while the recorder ticks at 40-100 Hz and copies in each camera's latest image.
    The output runs on the recorder's clock at 30 fps: rows are spaced evenly within their whole second (accurate to
    one recorder tick, 10-25 ms) and each 1/30 s tick takes the latest row, with its arm state, leader command and
    each camera's latest image. The partly recorded first and last seconds cannot be timed this way (spread over a
    full second, their motion slows down); the loader never samples them. Where a camera stalls (delivers no new
    image for a while) its video holds the last image, as the camera did; stalls are recorded per episode as
    `camera_stalls` so the loader can keep training examples out of them.
  - Franka: every row is one synchronized capture of all cameras and the arms, at 15-31 rows per second depending on
    the episode. Rows are kept as they are and the episode's own rate (rows per whole second, averaged over its full
    seconds) is recorded in the episode metadata as `fps`.

Output (one LeRobot v2.1 dataset per task, per task and rate for Franka; `robomind2_lerobot_dataset` reads them):
    gs://<bucket>/<prefix>/<setup>/RoboMIND2_<Robot>_<task>/
        data/chunk-000/episode_NNNNNN.parquet
        videos/chunk-000/observation.images.cam_{high,left_wrist,right_wrist}_rgb/episode_NNNNNN.mp4
        meta/{info.json,episodes.jsonl,tasks.jsonl,episodes_stats.jsonl}
Episodes are first converted into a staging area keyed by their source session (`convert`, every pod host in
parallel); `finalize` then numbers each task's kept episodes contiguously, moves their files into place and writes
`meta/`.
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Sequence
import concurrent.futures
import dataclasses
import fractions
import hashlib
import io
import json
import os
import pathlib
import subprocess
import tempfile
import time
import urllib.request

import av
from av.video.stream import VideoStream
import h5py
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

# =============================================================================
# Setups
# =============================================================================

CAMERA_KEYS = ("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb")
# Recorded rows per whole second may differ from the median second by this fraction before the timing within a
# second is considered unrecoverable.
MAX_ROWS_PER_SECOND_DEVIATION = 0.2
MIN_ROWS_PER_SECOND = 15.0
# A training camera showing fewer new frames per second than this is frozen.
FROZEN_CAMERA_FRAMES_PER_SECOND = 5.0
MIN_DURATION_S = 2.0
# A camera stalls while its latest image is older than STALL_PERIODS frame periods (a normal image is at most about
# one period plus one recorder tick old). Stalls are recorded per episode so the loader can keep training examples out
# of them; an episode stalling longer than MAX_STALL_S, or whose AgileX head camera delivers fewer than
# MIN_HEAD_CAMERA_FPS new images per second, is skipped.
STALL_PERIODS = 2.5
MAX_STALL_S = 0.5
MIN_HEAD_CAMERA_FPS = 24.0
# Joint-reading glitch thresholds (rad), per output row. The arms move at most ~3 rad/s (~0.1 rad per row at 30 fps);
# normal recordings stay under 0.3 rad per row and show no single-row spikes above 0.02 rad.
MAX_JOINT_READING = 2 * np.pi
MAX_JOINT_STEP = 0.3
MAX_JOINT_SPIKE = 0.05
AGILEX_GRIPPER_READING_RANGE = (-0.02, 0.08)
CRF = 23
# Free space kept in the work area (`/dev/shm` on the pod: the boot disks write at ~30 MB/s) for the host's other users.
WORK_MARGIN_BYTES = 40 << 30
MEMORY_MARGIN_BYTES = 30 << 30


@dataclasses.dataclass(frozen=True)
class Setup:
    """One RoboMIND 2.0 robot setup: where its episodes live and how they map onto the output."""

    name: str
    robot: str  # The second token of the output dataset names, from which the loader reads the setup.
    repos: tuple[str, ...]
    cameras: tuple[str, str, str]  # Source cameras for CAMERA_KEYS, in order.
    num_arm_joints: int
    recorder_clock: bool  # Resample the recorder's rows to 30 fps; otherwise keep every row at its measured rate.
    piper_arm_required: bool
    mobile_base: bool = False  # Keep the base's measured pose and velocity (`observation.base_{pose,velocity}`).


SETUPS: dict[str, Setup] = {
    "agilex": Setup(
        name="agilex",
        robot="AgileX",
        repos=("RoboMIND2.0-Agilex",),
        cameras=("camera_front", "camera_left", "camera_right"),
        num_arm_joints=6,
        recorder_clock=True,
        piper_arm_required=True,
    ),
    "agilex_mobile": Setup(
        name="agilex_mobile",
        robot="AgileXMobile",
        repos=("RoboMIND2.0-Agilex-mobile",),
        cameras=("camera_front", "camera_left", "camera_right"),
        num_arm_joints=6,
        recorder_clock=True,
        piper_arm_required=True,
        mobile_base=True,
    ),
    "franka": Setup(
        name="franka",
        robot="Franka",
        repos=tuple(f"RoboMIND2.0-Franka-Part-{part}" for part in range(1, 6)),
        cameras=("camera_top", "camera_wrist_left", "camera_wrist_right"),
        num_arm_joints=7,
        recorder_clock=False,
        piper_arm_required=False,
    ),
}
AGILEX_OUTPUT_FPS = 30.0
# AgileX's earlier arm reads its third joint positive and its gripper in units reaching 0.1-3.8; the PiPER arm's
# third joint is at most ~0.03 rad past zero and its gripper opening at most ~0.07 m.
PIPER_MAX_THIRD_JOINT = 0.1
PIPER_MAX_GRIPPER = 0.5


def setup_for_repo(repo: str) -> Setup:
    matches = [setup for setup in SETUPS.values() if repo in setup.repos]
    if len(matches) != 1:
        raise ValueError(f"{repo} belongs to {len(matches)} setups")
    return matches[0]


def dataset_name(setup: Setup, task: str, fps: float) -> str:
    """The output dataset of a task; Franka's are split by rate (`fps`, 0.1 fps steps) since each dataset has one."""
    if setup.recorder_clock:
        return f"RoboMIND2_{setup.robot}_{task}"
    return f"RoboMIND2_{setup.robot}_{task}_{fps:.1f}fps"


def joint_names(setup: Setup) -> list[str]:
    """`observation.state` / `action` names: each arm's joints in radians, then its gripper."""
    names = []
    for side in ("left", "right"):
        names += [f"{side}_arm_joint_{index}_rad" for index in range(1, setup.num_arm_joints + 1)]
        names.append(f"{side}_gripper_open")
    return names


# =============================================================================
# One episode
# =============================================================================


class SkippedEpisodeError(Exception):
    """An episode left out of the output; the message is the reason recorded in the manifest."""


@dataclasses.dataclass(frozen=True)
class Timeline:
    """The source row each output row takes, the output rate, and each camera's stalls."""

    rows: np.ndarray
    fps: float
    camera_stalls: dict[str, list[tuple[int, int]]]  # Per camera, [start, end) output rows showing a stale image.


def row_times(timestamps: np.ndarray) -> np.ndarray:
    """Each row's time in seconds from the episode start, its rows spaced evenly within their whole second."""
    # Relative seconds: at Unix-epoch scale float64 resolves only ~2e-7 s, enough to misorder rows against ticks.
    seconds = np.floor(np.asarray(timestamps, dtype=np.float64)).astype(np.int64)
    seconds = seconds - seconds[0]
    times = np.empty(len(seconds))
    for second in np.unique(seconds):
        rows = np.flatnonzero(seconds == second)
        times[rows] = second + (np.arange(len(rows)) + 0.5) / len(rows)
    return times


def full_second_row_counts(timestamps: np.ndarray) -> np.ndarray:
    """Rows per whole second, the partial first and last seconds excluded; raises SkippedEpisodeError when any count
    deviates from the median by more than MAX_ROWS_PER_SECOND_DEVIATION (rows cannot then be spaced evenly)."""
    seconds = np.floor(np.asarray(timestamps, dtype=np.float64)).astype(np.int64)
    counts = np.unique(seconds, return_counts=True)[1][1:-1]
    if len(counts) < 2:
        raise SkippedEpisodeError(f"too short to time: {len(counts)} full seconds")
    median = float(np.median(counts))
    deviation = float(np.max(np.abs(counts - median)) / median)
    if deviation > MAX_ROWS_PER_SECOND_DEVIATION:
        raise SkippedEpisodeError(f"recorder rows per second jump {counts.min()}-{counts.max()} (median {median:g})")
    return counts


def new_frame_mask(frames: Sequence[bytes]) -> np.ndarray:
    """True for rows whose JPEG differs from the previous row's (the first row is new)."""
    digests = [hashlib.md5(frame).digest() for frame in frames]
    return np.array([True] + [a != b for a, b in zip(digests[1:], digests[:-1], strict=True)])


def _stall_spans(stalled: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) output-row ranges of each run of True."""
    edges = np.diff(np.concatenate([[0], stalled.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True))


def build_timeline(setup: Setup, timestamps: np.ndarray, new_frame_masks: dict[str, np.ndarray]) -> Timeline:
    """The rows to keep, the output rate and each camera's stalls; raises SkippedEpisodeError when unusable."""
    counts = full_second_row_counts(timestamps)
    if setup.recorder_clock:
        # The recorder's clock (see the module docstring's timelines).
        fps = AGILEX_OUTPUT_FPS
        times = row_times(timestamps)
        ticks = np.arange(times[0], times[-1] + 1e-9, 1.0 / fps)
        rows = np.searchsorted(times, ticks + 1e-9, side="right") - 1
        seconds = np.floor(np.asarray(timestamps, dtype=np.float64)).astype(np.int64)
        full = (seconds > seconds[0]) & (seconds < seconds[-1])
        head_fps = float(np.sum(new_frame_masks[CAMERA_KEYS[0]] & full)) / int(seconds[-1] - seconds[0] - 1)
        if head_fps < MIN_HEAD_CAMERA_FPS:
            raise SkippedEpisodeError(
                f"head camera at {head_fps:.2f} new images per second, under {MIN_HEAD_CAMERA_FPS:g}"
            )
    else:
        rows_per_second = float(np.mean(counts))
        if rows_per_second < MIN_ROWS_PER_SECOND:
            raise SkippedEpisodeError(f"{rows_per_second:.2f} frames per second, under {MIN_ROWS_PER_SECOND:g}")
        # Rounded to 0.1 fps, within the measurement's own error (~0.4%, from whole-second timestamps), so that each
        # task's episodes fall into a few LeRobot datasets of one rate each (LeRobot times frames by its dataset rate).
        fps = round(rows_per_second, 1)
        rows = np.arange(len(timestamps))
        times = ticks = rows / fps
    stalls = {}
    for key, mask in new_frame_masks.items():
        latest_new_row = np.maximum.accumulate(np.where(mask, np.arange(len(mask)), 0))
        age = ticks - times[latest_new_row[rows]]
        spans = _stall_spans(age > STALL_PERIODS / fps)
        longest_stall_s = max((end - start for start, end in spans), default=0) / fps
        if longest_stall_s > MAX_STALL_S:
            raise SkippedEpisodeError(f"{key} stalls for {longest_stall_s:.2f} s")
        stalls[key] = spans
    return Timeline(rows=rows, fps=fps, camera_stalls=stalls)


@dataclasses.dataclass(frozen=True)
class Episode:
    """One converted episode: per-row arrays over the kept rows, and its camera JPEGs per kept row."""

    instruction: str
    fps: float
    state: np.ndarray  # [T, D] robot joints and grippers
    action: np.ndarray  # [T, D] leader joints and grippers
    gripper_state: np.ndarray  # [T, 2]
    gripper_action: np.ndarray  # [T, 2]
    source_rows: np.ndarray  # [T]
    camera_stalls: dict[str, list[tuple[int, int]]]
    frames: dict[str, list[bytes]]  # CAMERA_KEYS -> T JPEGs
    base_pose: np.ndarray | None = None  # [T, 7] measured x, y, z (m) and xyzw quaternion; mobile setups only
    base_velocity: np.ndarray | None = None  # [T, 6] measured linear (m/s) and angular (rad/s) velocity


def joint_reading_glitch(
    joints: np.ndarray, camera_stalls: dict[str, list[tuple[int, int]]], gripper: np.ndarray | None
) -> str | None:
    """Why the robot's per-row joint readings `[T, J]` (and AgileX grippers `[T, 2]`) are not trustworthy, or None.

    A one-row jump next to a camera stall is the catch-up after a recording gap, which the loader keeps out of samples.
    """
    largest_reading = np.abs(joints).max()
    if largest_reading > MAX_JOINT_READING:
        return f"joint reading {largest_reading:.4g} rad"
    if gripper is not None and (
        gripper.min() < AGILEX_GRIPPER_READING_RANGE[0] or gripper.max() > AGILEX_GRIPPER_READING_RANGE[1]
    ):
        return f"gripper reading {gripper.min():.4g}-{gripper.max():.4g}"
    before, here, after = joints[:-2], joints[1:-1], joints[2:]
    excursion = np.minimum(np.abs(here - before), np.abs(here - after))
    spike = (np.sign(here - before) == np.sign(here - after)) & (np.abs(after - before) < 0.5 * excursion)
    if (spike & (excursion > MAX_JOINT_SPIKE)).any():
        return f"single-row joint spike of {excursion[spike].max():.3g} rad"
    near_stall = np.zeros(len(joints), dtype=bool)
    for spans in camera_stalls.values():
        for start, end in spans:
            near_stall[max(0, start - 1) : end + 2] = True
    step = np.abs(np.diff(joints, axis=0)).max(axis=1)
    jumps = (step > MAX_JOINT_STEP) & ~near_stall[1:]
    if jumps.any():
        return f"joint jump of {step[jumps].max():.3g} rad in one row"
    return None


def _dataset(node: h5py.Group, key: str) -> h5py.Dataset:
    item = node[key]
    assert isinstance(item, h5py.Dataset), key
    return item


def _group(node: h5py.Group, key: str) -> h5py.Group:
    item = node[key]
    assert isinstance(item, h5py.Group), key
    return item


def _read_arm_joints_and_grippers(group: h5py.Group, setup: Setup) -> tuple[np.ndarray, np.ndarray]:
    """[N, 2 * (joints + 1)] joints and grippers in `joint_names` order, and the [N, 2] grippers."""
    blocks, grippers = [], []
    for side in ("left", "right"):
        joints = np.asarray(_dataset(group, f"arm_{side}_position_align/data")[()], dtype=np.float64)
        joints = joints[:, : setup.num_arm_joints]
        gripper = np.asarray(_dataset(group, f"end_effector_{side}_position_align/data")[()], dtype=np.float64)
        gripper = gripper.reshape(len(gripper))
        if len(gripper) != len(joints):
            raise SkippedEpisodeError(f"{side} gripper has {len(gripper)} rows for {len(joints)} joint rows")
        blocks += [joints, gripper[:, None]]
        grippers.append(gripper)
    return np.concatenate(blocks, axis=1), np.stack(grippers, axis=1)


def read_episode(path: str | os.PathLike, setup: Setup) -> Episode:
    """Read, check and select the rows of one source episode. Raises SkippedEpisodeError with the reason."""
    with h5py.File(path, "r") as source:
        if "camera_observations/timestamp" not in source:
            raise SkippedEpisodeError("no camera timestamps")
        timestamps = np.asarray(_dataset(source, "camera_observations/timestamp")[()], dtype=np.float64)
        num_rows = len(timestamps)
        if not np.isin(np.diff(np.floor(timestamps).astype(np.int64)), (0, 1)).all():
            raise SkippedEpisodeError("timestamps skip or go back a second")
        images = _group(source, "camera_observations/color_images")
        missing = [camera for camera in setup.cameras if camera not in images]
        if missing:
            raise SkippedEpisodeError(f"missing cameras {missing}")
        duration = float(timestamps[-1] - timestamps[0] + 1)
        if duration < MIN_DURATION_S:
            raise SkippedEpisodeError(f"{duration:g} s long")
        frames = {}
        for key, camera in zip(CAMERA_KEYS, setup.cameras, strict=True):
            data = _dataset(images, camera)
            if len(data) != num_rows:
                raise SkippedEpisodeError(f"{camera} has {len(data)} frames for {num_rows} rows")
            frames[key] = [np.asarray(data[row]).tobytes() for row in range(num_rows)]
        state, gripper_state = _read_arm_joints_and_grippers(_group(source, "puppet"), setup)
        action, gripper_action = _read_arm_joints_and_grippers(_group(source, "master"), setup)
        instruction = str(_group(source, "metadata").attrs.get("language_instruction", "")).strip()
        base_pose = base_velocity = None
        if setup.mobile_base:
            base_pose = np.asarray(_dataset(source, "puppet/chassis_pose_align/data")[()], dtype=np.float64)
            base_velocity = np.asarray(_dataset(source, "puppet/chassis_twist_align/data")[()], dtype=np.float64)
            if len(base_pose) != num_rows or len(base_velocity) != num_rows:
                raise SkippedEpisodeError(f"{len(base_pose)} base pose rows for {num_rows} camera rows")
            if not (np.isfinite(base_pose).all() and np.isfinite(base_velocity).all()):
                raise SkippedEpisodeError("non-finite base pose or velocity")
    if len(state) != num_rows or len(action) != num_rows:
        raise SkippedEpisodeError(f"{len(state)} robot and {len(action)} leader rows for {num_rows} camera rows")
    if not (np.isfinite(state).all() and np.isfinite(action).all()):
        raise SkippedEpisodeError("non-finite joint or gripper values")
    if not instruction:
        raise SkippedEpisodeError("no language instruction")
    if setup.piper_arm_required:
        third_joints = state[:, [2, 2 + setup.num_arm_joints + 1]]
        if third_joints.max() > PIPER_MAX_THIRD_JOINT or gripper_state.max() > PIPER_MAX_GRIPPER:
            raise SkippedEpisodeError("AgileX's earlier arm (not the PiPER arm model)")
    new_frame_masks = {key: new_frame_mask(frames[key]) for key in CAMERA_KEYS}
    for key in CAMERA_KEYS:
        new_per_second = float(new_frame_masks[key].sum()) / duration
        if new_per_second < FROZEN_CAMERA_FRAMES_PER_SECOND:
            raise SkippedEpisodeError(f"{key} frozen: {new_per_second:.2f} new frames per second")
    timeline = build_timeline(setup, timestamps, new_frame_masks)
    rows = timeline.rows
    gripper_columns = [setup.num_arm_joints, 2 * setup.num_arm_joints + 1]
    glitch = joint_reading_glitch(
        np.delete(state[rows], gripper_columns, axis=1),
        timeline.camera_stalls,
        gripper_state[rows] if setup.piper_arm_required else None,
    )
    if glitch is not None:
        raise SkippedEpisodeError(glitch)
    return Episode(
        instruction=instruction,
        fps=timeline.fps,
        state=state[rows].astype(np.float32),
        action=action[rows].astype(np.float32),
        gripper_state=gripper_state[rows].astype(np.float32),
        gripper_action=gripper_action[rows].astype(np.float32),
        source_rows=rows,
        camera_stalls=timeline.camera_stalls,
        frames={key: [frames[key][row] for row in rows] for key in CAMERA_KEYS},
        base_pose=None if base_pose is None else base_pose[rows].astype(np.float32),
        base_velocity=None if base_velocity is None else base_velocity[rows].astype(np.float32),
    )


# =============================================================================
# Writing
# =============================================================================


def encode_video(jpegs: Sequence[bytes], fps: float, out_path: pathlib.Path) -> tuple[int, int]:
    """Encode one camera's JPEGs as an H.264 MP4 at `fps`, one video frame per row. Returns (height, width)."""
    first = Image.open(io.BytesIO(jpegs[0]))
    width, height = first.width // 2 * 2, first.height // 2 * 2
    rate = fractions.Fraction(fps).limit_denominator(10000)
    with av.open(str(out_path), "w") as container:
        stream = container.add_stream(
            "libx264",
            rate=rate,
            options={"crf": str(CRF), "preset": "medium", "movflags": "+faststart", "threads": "4"},
        )
        assert isinstance(stream, VideoStream)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for jpeg in jpegs:
            image = Image.open(io.BytesIO(jpeg)).convert("RGB")
            if image.size != (width, height):
                image = image.crop((0, 0, width, height))
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return height, width


def write_parquet(episode: Episode, out_path: pathlib.Path) -> None:
    """Per-row LeRobot columns; `episode_index`, `index` and `task_index` are placeholders until `finalize` numbers
    the episodes."""
    num_rows = len(episode.state)
    table = pa.table(
        {
            "observation.state": _float_list_column(episode.state),
            "action": _float_list_column(episode.action),
            "gripper_open_scale_state": _float_list_column(episode.gripper_state),
            "gripper_open_scale_action": _float_list_column(episode.gripper_action),
            "timestamp": pa.array(np.arange(num_rows) / episode.fps, type=pa.float32()),
            "frame_index": pa.array(np.arange(num_rows, dtype=np.int64)),
            "episode_index": pa.array(np.zeros(num_rows, dtype=np.int64)),
            "index": pa.array(np.arange(num_rows, dtype=np.int64)),
            "task_index": pa.array(np.zeros(num_rows, dtype=np.int64)),
        }
    )
    if episode.base_pose is not None:
        assert episode.base_velocity is not None
        table = with_base_columns(table, episode.base_pose, episode.base_velocity)
    pq.write_table(table, out_path)


def with_base_columns(table: pa.Table, base_pose: np.ndarray, base_velocity: np.ndarray) -> pa.Table:
    """`table` with the mobile base's per-row `observation.base_pose` [7] and `observation.base_velocity` [6]."""
    if len(base_pose) != table.num_rows or len(base_velocity) != table.num_rows:
        raise ValueError(f"{len(base_pose)} base rows for {table.num_rows} rows")
    for name, values in (("observation.base_pose", base_pose), ("observation.base_velocity", base_velocity)):
        table = table.append_column(name, _float_list_column(values))
    return table


def _float_list_column(rows: np.ndarray) -> pa.Array:
    """A parquet column holding each row of `rows` as a float32 list."""
    return pa.array(list(np.asarray(rows, np.float32)), type=pa.list_(pa.float32()))


def feature_stats(array: np.ndarray) -> dict:
    array = np.asarray(array, dtype=np.float64)
    return {
        "min": array.min(axis=0).tolist(),
        "max": array.max(axis=0).tolist(),
        "mean": array.mean(axis=0).tolist(),
        "std": array.std(axis=0).tolist(),
        "count": [int(array.shape[0])],
    }


def convert_episode(source_path: str | os.PathLike, setup: Setup, out_dir: pathlib.Path) -> dict:
    """Convert one episode into `out_dir` (parquet, one MP4 per camera, `episode.json`); returns its sidecar."""
    episode = read_episode(source_path, setup)
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes = {key: encode_video(episode.frames[key], episode.fps, out_dir / f"{key}.mp4") for key in CAMERA_KEYS}
    write_parquet(episode, out_dir / "episode.parquet")
    stats = {
        "observation.state": feature_stats(episode.state),
        "action": feature_stats(episode.action),
        "gripper_open_scale_state": feature_stats(episode.gripper_state),
        "gripper_open_scale_action": feature_stats(episode.gripper_action),
    }
    if episode.base_pose is not None:
        stats["observation.base_pose"] = feature_stats(episode.base_pose)
        stats["observation.base_velocity"] = feature_stats(episode.base_velocity)
    sidecar = {
        "length": len(episode.state),
        "fps": episode.fps,
        "task": episode.instruction,
        "camera_shapes": {key: list(shape) for key, shape in shapes.items()},
        "camera_stalls": {key: [list(span) for span in spans] for key, spans in episode.camera_stalls.items()},
        "first_source_row": int(episode.source_rows[0]),
        "last_source_row": int(episode.source_rows[-1]),
        "stats": stats,
    }
    (out_dir / "episode.json").write_text(json.dumps(sidecar))
    return sidecar


# =============================================================================
# Fleet driver: staging by source session, then finalize
# =============================================================================


@dataclasses.dataclass(frozen=True)
class Source:
    repo: str
    path: str  # data/<robot>/<task>/success_episodes/<session>/data/trajectory.hdf5
    size: int

    @property
    def task(self) -> str:
        return self.path.split("/")[2]

    @property
    def session(self) -> str:
        return self.path.split("/")[-3]

    @property
    def setup(self) -> Setup:
        return setup_for_repo(self.repo)

    @property
    def staging_key(self) -> str:
        return f"{self.setup.name}/{self.repo}/{self.task}/{self.session}"


def modelscope_url(source: Source) -> str:
    return f"https://modelscope.cn/api/v1/datasets/X-Humanoid/{source.repo}/repo?Revision=master&FilePath={source.path}"


def read_manifest(path: str) -> list[Source]:
    """Sources from the download manifest (`<host>\\t<repo>\\t<path>\\t<size>` lines), in a fixed order."""
    sources = []
    for line in pathlib.Path(path).read_text().splitlines():
        _, repo, source_path, size = line.split("\t")
        sources.append(Source(repo=repo, path=source_path, size=int(size)))
    return sorted(sources, key=lambda source: (source.repo, source.path))


def _gsutil(*arguments: str) -> None:
    subprocess.run(["gsutil", "-q", *arguments], check=True)


def _exists(uri: str) -> bool:
    return subprocess.run(["gsutil", "-q", "stat", uri], check=False).returncode == 0


def _available_memory_bytes() -> int:
    with open("/proc/meminfo") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def _wait_for_space(work_root: pathlib.Path, size: int) -> None:
    """Wait until the work area and the host's memory have room for the episode, with margins for other users.

    On a training pod the work area is `/dev/shm`, which is memory too: the episode's copy there plus its decoded
    frames take about three times its size, and the host's training process must keep its own.
    """
    while True:
        stats = os.statvfs(work_root)
        room_on_disk = stats.f_bavail * stats.f_frsize > 2 * size + WORK_MARGIN_BYTES
        if room_on_disk and _available_memory_bytes() > 3 * size + MEMORY_MARGIN_BYTES:
            return
        time.sleep(10)


def convert_source(
    source: Source, raw_root: str, staging_root: str, work_root: pathlib.Path, *, require_raw: bool = False
) -> str:
    """Fetch one raw episode (the bucket copy, else ModelScope), convert it and upload the result or its skip reason
    to the staging area."""
    staging = f"{staging_root}/{source.staging_key}"
    if _exists(f"{staging}/episode.json") or _exists(f"{staging}/skipped.json"):
        return "exists"
    raw = f"{raw_root}/{source.repo}/{source.path}"
    if require_raw and not _exists(raw):
        return "not downloaded yet"
    _wait_for_space(work_root, source.size)
    with tempfile.TemporaryDirectory(dir=work_root, ignore_cleanup_errors=True) as work_directory:
        work = pathlib.Path(work_directory)
        local = work / "trajectory.hdf5"
        if _exists(raw):
            _gsutil("cp", raw, str(local))
        else:
            subprocess.run(["curl", "-sfL", "--retry", "5", "-o", str(local), modelscope_url(source)], check=True)
        if local.stat().st_size != source.size:
            raise RuntimeError(f"{source.path}: {local.stat().st_size} bytes, the listing says {source.size}")
        out_dir = work / "out"
        try:
            convert_episode(local, source.setup, out_dir)
        except SkippedEpisodeError as skipped:
            (work / "skipped.json").write_text(json.dumps({"reason": str(skipped), "source": source.path}))
            _gsutil("cp", str(work / "skipped.json"), f"{staging}/skipped.json")
            return f"skipped: {skipped}"
        # The sidecar goes last: its presence marks a complete episode.
        files = [path for path in out_dir.iterdir() if path.name != "episode.json"]
        _gsutil("-m", "cp", *map(str, files), f"{staging}/")
        _gsutil("cp", str(out_dir / "episode.json"), f"{staging}/episode.json")
        return "ok"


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
    sources = read_manifest(args.manifest)
    if args.only_setups:
        only_setups = set(args.only_setups.split(","))
        sources = [source for source in sources if source.setup.name in only_setups]
    host_sources = sources[worker_index() :: args.num_shards]
    if args.limit:
        host_sources = host_sources[: args.limit]
    work_root = pathlib.Path(args.work_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    outcomes = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(args.num_workers) as pool:
        futures = {
            pool.submit(
                convert_source, source, args.raw_root, args.staging_root, work_root, require_raw=args.require_raw
            ): source
            for source in host_sources
        }
        for future in concurrent.futures.as_completed(futures):
            # An unexpected error fails only its episode: it is logged here, retried by the next pass, and `finalize`
            # refuses to run while any source is neither converted nor skipped with a reason.
            try:
                outcome = future.result()
            except Exception as error:
                outcome = f"FAILED: {type(error).__name__}: {error}"
            outcomes[outcome.split(":")[0]] += 1
            print(f"{futures[future].staging_key}: {outcome}", flush=True)
    print(f"done: {dict(outcomes)}", flush=True)


def _video_feature(shape: Sequence[int], fps: float) -> dict:
    return {
        "dtype": "video",
        "shape": [shape[0], shape[1], 3],
        "names": ["height", "width", "channel"],
        "video_info": {"video.fps": fps, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
    }


def info_json(setup: Setup, sidecars: Sequence[dict]) -> dict:
    names = joint_names(setup)
    vector = {"dtype": "float32", "shape": [len(names)], "names": names}
    gripper_names = ["left_gripper_open_scale", "right_gripper_open_scale"]
    rates = {sidecar["fps"] for sidecar in sidecars}
    if len(rates) != 1:
        raise ValueError(f"one dataset holds episodes at {sorted(rates)} fps")
    (fps,) = rates
    return {
        "codebase_version": "v2.1",
        "robot_type": setup.robot,
        "total_episodes": len(sidecars),
        "total_frames": sum(sidecar["length"] for sidecar in sidecars),
        "total_tasks": len({sidecar["task"] for sidecar in sidecars}),
        "total_videos": len(sidecars) * len(CAMERA_KEYS),
        "total_chunks": 1,
        "chunks_size": max(len(sidecars), 1),
        "fps": fps,
        "splits": {"train": f"0:{len(sidecars)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": vector,
            "action": vector,
            "gripper_open_scale_state": {"dtype": "float32", "shape": [2], "names": gripper_names},
            "gripper_open_scale_action": {"dtype": "float32", "shape": [2], "names": gripper_names},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            **(
                {
                    "observation.base_pose": {
                        "dtype": "float32",
                        "shape": [7],
                        "names": ["x", "y", "z", "qx", "qy", "qz", "qw"],
                    },
                    "observation.base_velocity": {
                        "dtype": "float32",
                        "shape": [6],
                        "names": ["vx", "vy", "vz", "wx", "wy", "wz"],
                    },
                }
                if setup.mobile_base
                else {}
            ),
            **{
                f"observation.images.{key}": _video_feature(sidecars[0]["camera_shapes"][key], fps)
                for key in CAMERA_KEYS
            },
        },
    }


def _read_bytes(path: str) -> bytes:
    """The bytes of a local or `gs://` file."""
    if path.startswith("gs://"):
        bucket, name = _split_uri(path)
        return _storage_client().bucket(bucket).blob(name).download_as_bytes()
    return pathlib.Path(path).read_bytes()


def _storage_client():
    from google.cloud import storage

    return storage.Client()


def _split_uri(uri: str) -> tuple[str, str]:
    bucket, _, prefix = uri.removeprefix("gs://").partition("/")
    return bucket, prefix


def finalize(args: argparse.Namespace) -> None:
    """Number each task's kept episodes, move them out of staging into their datasets, and write `meta/`.

    Reconciles against the manifest first: every source of the setup must have a staged episode or a skip reason.
    `--exclude` names staged episodes to leave out, by staging key, with the reason recorded in the manifest.
    `--base-pose-backfill` adds the mobile base columns to episodes staged before the converter kept them: an npz with
    `<staging key>/base_pose`, `/base_velocity` (one row per staged row) and `/arm_check` (the robot's arm joints at
    every 10th row, which must match the staged parquet so the rows are known to line up).
    """
    setup = SETUPS[args.setup]
    exclude: dict[str, str] = json.loads(_read_bytes(args.exclude)) if args.exclude else {}
    backfill = np.load(io.BytesIO(_read_bytes(args.base_pose_backfill))) if args.base_pose_backfill else None
    if backfill is not None and not setup.mobile_base:
        raise ValueError(f"{setup.name} has no mobile base to backfill")
    sources = [source for source in read_manifest(args.manifest) if source.setup is setup]
    client = _storage_client()
    staging_bucket_name, staging_prefix = _split_uri(args.staging_root)
    out_bucket_name, out_prefix = _split_uri(args.output_root)
    staging_bucket, out_bucket = client.bucket(staging_bucket_name), client.bucket(out_bucket_name)
    staged = {
        blob.name: blob
        for blob in client.list_blobs(staging_bucket_name, prefix=f"{staging_prefix}/{setup.name}/")
        if blob.name.endswith(("/episode.json", "/skipped.json"))
    }
    missing = [
        source.staging_key
        for source in sources
        if f"{staging_prefix}/{source.staging_key}/episode.json" not in staged
        and f"{staging_prefix}/{source.staging_key}/skipped.json" not in staged
    ]
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(sources)} {setup.name} sources are not staged, e.g. {missing[:3]}")

    def load(source: Source) -> tuple[Source, dict | None, dict | None]:
        base = f"{staging_prefix}/{source.staging_key}"
        if f"{base}/episode.json" in staged:
            return source, json.loads(staged[f"{base}/episode.json"].download_as_bytes()), None
        return source, None, json.loads(staged[f"{base}/skipped.json"].download_as_bytes())

    with concurrent.futures.ThreadPoolExecutor(64) as pool:
        loaded = list(pool.map(load, sources))
    kept_keys = {source.staging_key for source, sidecar, _ in loaded if sidecar is not None}
    unknown = [key for key in exclude if key.startswith(f"{setup.name}/") and key not in kept_keys]
    if unknown:
        raise ValueError(f"{len(unknown)} excluded keys are not staged {setup.name} episodes, e.g. {unknown[:3]}")
    by_dataset: dict[str, list[tuple[Source, dict]]] = collections.defaultdict(list)
    manifest_lines = []
    for source, staged_sidecar, staged_skip in loaded:
        excluded = staged_sidecar is not None and source.staging_key in exclude
        sidecar = None if excluded else staged_sidecar
        skipped = {"reason": exclude[source.staging_key]} if excluded else staged_skip
        manifest_lines.append(
            json.dumps({"source": f"{source.repo}/{source.path}", "kept": sidecar is not None, **(skipped or {})})
        )
        if sidecar is not None:
            by_dataset[dataset_name(setup, source.task, sidecar["fps"])].append((source, sidecar))

    def move(name: str, index: int, source: Source, sidecar: dict, frame_offset: int, task_index: int) -> dict:
        """Copy one episode into its dataset as `index`; returns the stats of any backfilled columns."""
        base = f"{staging_prefix}/{source.staging_key}"
        root = f"{out_prefix}/{setup.name}/{name}"
        for key in CAMERA_KEYS:
            staging_bucket.copy_blob(
                staging_bucket.blob(f"{base}/{key}.mp4"),
                out_bucket,
                f"{root}/videos/chunk-000/observation.images.{key}/episode_{index:06d}.mp4",
            )
        table = pq.read_table(io.BytesIO(staging_bucket.blob(f"{base}/episode.parquet").download_as_bytes()))
        num_rows = table.num_rows
        if num_rows != sidecar["length"]:
            raise RuntimeError(f"{base}: {num_rows} parquet rows, the sidecar says {sidecar['length']}")
        backfilled_stats = {}
        if setup.mobile_base and "observation.base_pose" not in table.column_names:
            if backfill is None:
                raise RuntimeError(f"{base} has no base pose columns and no --base-pose-backfill was given")
            key = source.staging_key
            state = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False))
            gripper_columns = [setup.num_arm_joints, 2 * setup.num_arm_joints + 1]
            if not np.array_equal(np.delete(state[::10], gripper_columns, axis=1), backfill[f"{key}/arm_check"]):
                raise RuntimeError(f"{key}: the backfilled base rows do not line up with the staged arm readings")
            base_pose, base_velocity = backfill[f"{key}/base_pose"], backfill[f"{key}/base_velocity"]
            table = with_base_columns(table, base_pose, base_velocity)
            backfilled_stats = {
                "observation.base_pose": feature_stats(base_pose),
                "observation.base_velocity": feature_stats(base_velocity),
            }
        numbering = {
            "episode_index": np.full(num_rows, index, dtype=np.int64),
            "index": frame_offset + np.arange(num_rows, dtype=np.int64),
            "task_index": np.full(num_rows, task_index, dtype=np.int64),
        }
        for column_name, values in numbering.items():
            table = table.set_column(table.schema.get_field_index(column_name), column_name, pa.array(values))
        buffer = io.BytesIO()
        pq.write_table(table, buffer)
        out_bucket.blob(f"{root}/data/chunk-000/episode_{index:06d}.parquet").upload_from_string(buffer.getvalue())
        return backfilled_stats

    for name, episodes in sorted(by_dataset.items()):
        episodes.sort(key=lambda item: item[0].session)
        sidecars = [sidecar for _, sidecar in episodes]
        offsets = np.concatenate([[0], np.cumsum([sidecar["length"] for sidecar in sidecars])[:-1]])
        tasks = sorted({sidecar["task"] for sidecar in sidecars})
        task_indices = [tasks.index(sidecar["task"]) for sidecar in sidecars]
        with concurrent.futures.ThreadPoolExecutor(32) as pool:
            futures = [
                pool.submit(move, name, index, source, sidecar, int(offset), task_index)
                for index, ((source, sidecar), offset, task_index) in enumerate(
                    zip(episodes, offsets, task_indices, strict=True)
                )
            ]
            backfilled_stats = [future.result() for future in futures]
        meta_root = f"{out_prefix}/{setup.name}/{name}/meta"
        meta = {
            "info.json": json.dumps(info_json(setup, sidecars), indent=2),
            "tasks.jsonl": "".join(
                json.dumps({"task_index": task_index, "task": task}) + "\n" for task_index, task in enumerate(tasks)
            ),
            "episodes.jsonl": "".join(
                json.dumps(
                    {
                        "episode_index": index,
                        "tasks": [sidecar["task"]],
                        "length": sidecar["length"],
                        "fps": sidecar["fps"],
                        "source_session": source.session,
                        "camera_stalls": sidecar["camera_stalls"],
                    }
                )
                + "\n"
                for index, (source, sidecar) in enumerate(episodes)
            ),
            "episodes_stats.jsonl": "".join(
                json.dumps({"episode_index": index, "stats": {**sidecar["stats"], **backfilled_stats[index]}}) + "\n"
                for index, sidecar in enumerate(sidecars)
            ),
        }
        for file_name, text in meta.items():
            out_bucket.blob(f"{meta_root}/{file_name}").upload_from_string(text)
        print(f"{name}: {len(episodes)} episodes", flush=True)
    out_bucket.blob(f"{out_prefix}/{setup.name}/manifest.jsonl").upload_from_string("\n".join(manifest_lines) + "\n")
    kept = sum(len(episodes) for episodes in by_dataset.values())
    print(f"{setup.name}: kept {kept} of {len(sources)} episodes in {len(by_dataset)} datasets", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    convert_parser = commands.add_parser("convert", help="Convert this host's share of the sources into staging.")
    convert_parser.add_argument("--manifest", required=True)
    convert_parser.add_argument("--raw-root", default="gs://YOUR-EU-DATA/robomind2_raw")
    convert_parser.add_argument("--staging-root", required=True, help="GCS prefix for staged episodes.")
    convert_parser.add_argument("--work-dir", default="/dev/shm/robomind2_convert")
    convert_parser.add_argument("--num-shards", type=int, default=64)
    convert_parser.add_argument("--num-workers", type=int, default=8)
    convert_parser.add_argument("--only-setups", default="")
    convert_parser.add_argument(
        "--limit", type=int, default=0, help="Convert at most this many of this host's sources."
    )
    convert_parser.add_argument(
        "--require-raw",
        action="store_true",
        help="Leave sources whose bucket copy has not landed yet for a later pass.",
    )
    finalize_parser = commands.add_parser("finalize", help="Number, move and describe one setup's staged episodes.")
    finalize_parser.add_argument("--manifest", required=True)
    finalize_parser.add_argument("--setup", choices=sorted(SETUPS), required=True)
    finalize_parser.add_argument("--staging-root", required=True, help="Same GCS prefix as in convert.")
    finalize_parser.add_argument("--output-root", required=True, help="GCS prefix for the published datasets.")
    finalize_parser.add_argument(
        "--exclude", default="", help="JSON map from staging key to the reason to leave it out."
    )
    finalize_parser.add_argument("--base-pose-backfill", default="", help="npz of base columns for older staging.")
    args = parser.parse_args()
    if not args.staging_root.startswith("gs://") or not _split_uri(args.staging_root)[0].strip():
        parser.error("--staging-root must start with gs://<bucket>")
    if args.command == "finalize" and (
        not args.output_root.startswith("gs://") or not _split_uri(args.output_root)[0].strip()
    ):
        parser.error("--output-root must start with gs://<bucket>")
    {"convert": convert, "finalize": finalize}[args.command](args)


if __name__ == "__main__":
    main()
