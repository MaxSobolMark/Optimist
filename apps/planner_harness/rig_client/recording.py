"""What the rig client records of a trial, under its out dir, for the rollout visualizer and the eval console.

One trial (one client run) is one recording, `rollout_<stamp>*`, holding all of its episodes:

- `rollout_<stamp>_ticks.npz`: one row per control tick (`TICK_FIELDS`): the robot's state, the commanded target, the
  running plan (its request id, or -1, and the time into it), the run state (`RUN_STATES`), the episode (-1 between
  episodes) and the tick's frame in the mp4 (-1 when dropped).
- `rollout_<stamp>.json`: the trial's settings, the robot and its calibration, and its events (episode starts and
  ends with their outcomes, homing as `reset`, operator input, rejected chunks, settle waits).
- `rollout_<stamp>_requests.json` and `.npz`: every policy request, from the observation it was built from to whether
  its chunk ran (`RequestRecord`). The npz holds the arrays: the observed state, the served actions (NaN-padded to the
  model's horizon), the robot targets they decoded to and the state history the request carried. A server's unified
  20D actions go in `actions` and a joint-action server's 14D joint targets in `joint_actions`, each NaN for the
  requests that went to the other kind of server.
- `rollout_<stamp>.mp4`: the three cameras side by side at 640x360 each (then any extra cameras the robot names in
  `extra_camera_roles`), one frame per tick, at x264 CRF `--video-crf` (the encoder's default 23 when not given; 12 is
  near-lossless) and preset `--video-preset`.
- `rollout_<stamp>_request_frames/req_NNNN_<camera>.png` (and `_h<i>_` history frames): what each request saw.
- `rollout_<stamp>_candidates/req_NNNN_r0.npz`: each request's generated candidates (actions, values, imagined
  futures as the server's JPEG frames), and `index.jsonl`, one line per written set ({request, chosen, candidates,
  frames, time}), which the console reads to find them.

The client writes the ticks, trial log and requests after each episode's outcome and again when the trial ends
(also after a crash or Ctrl-C). It writes the video, frames and candidate sets as they come, off the control loop.

With `--review-videos` each episode also gets `episodes/episode_NNN/review.mp4` (`render_review_video`, in a
background process once its outcome is in, or by hand: `python -m apps.planner_harness.rig_client.recording OUT_DIR
STAMP EPISODE`): the cameras as the policy saw them over the chosen candidate's imagined future, synced, under the
command the chunk ran (Now/Next, PolicyUntil and its chunk, the settings), with idle time cut and the rest at 2x. A stall
(the control loop recorded no ticks, e.g. while the client waited for a camera that dropped out) gets a one-second card
saying how long it lasted.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import dataclasses
import json
import logging
import math
import os
import pathlib
import queue
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from apps.planner_harness.rig_client import policy as _policy
from apps.planner_harness.rig_client import robot as _robot

if TYPE_CHECKING:
    # JAX-based; the planner console imports this module without JAX.
    from optimist_core import array_typing as at

logger = logging.getLogger(__name__)

FORMAT_VERSION = 4
# A tick's run state: between episodes the arms hold, in an episode they run plans, and a paused episode holds.
RUN_STATES = {"idle": 0, "run": 1, "paused": 2}
# The plan id of the sweep that gives an episode's first request a moving history (see `RigClient`).
HISTORY_SWEEP_PLAN_ID = -2
# The served model's action horizon, which the requests file pads every chunk's actions to.
ACTION_HORIZON = 90
UNIFIED_ACTION_DIM = 20
UNIFIED_STATE_DIM = 16
# Each camera's panel (height, width) in the trial's mp4.
VIDEO_PANEL_SIZE = (360, 640)


# Where the wait between two chunks of an episode goes, in the order the console's latency chart shows it: settling
# and waiting for a fresh frame, the checker, the planner side's decision, the policy server's video and action
# generation and the rest of its request (transfer, input transforms), the client building the request and decoding
# the reply into joint targets (`client` for both, from a client that timed them together), and whatever is left
# (the planner side's messaging, retries after a rejected chunk, the control loop picking up the reply).
LATENCY_PARTS = ("settle", "checker", "planner", "policy_prepare", "policy_video", "policy_action",
                 "policy_server_other", "policy_network", "policy_encode", "policy_other", "build", "decode", "client",
                 "other")  # fmt: skip


def chunk_latency(
    gap_s: float,
    *,
    settle_s: float | None,
    planner_s: float | None,
    checker_s: float | None,
    decide_s: float | None,
    policy_s: float | None,
    client_elapsed_s: float | None,
    policy_timing: dict[str, Any] | None,
    build_s: float | None = None,
    decode_s: float | None = None,
) -> dict[str, float]:
    """How the `gap_s` seconds between the previous chunk's last target and the start of a chunk divide into
    LATENCY_PARTS (from its request's times, `RequestRecord`'s fields of the same names), plus the gap (`gap_s`).
    Without `build_s` and `decode_s` (an older client's request) the client's work is one part, `client`."""
    # A server may leave a time out (Dream-1's gateway sends none for some requests): it counts as not reported.
    timing = {key: value / 1000 for key, value in (policy_timing or {}).items()
              if key.endswith("_ms") and isinstance(value, (int, float))}  # fmt: skip
    video_s, action_s = timing.get("video_generation_ms", 0.0), timing.get("action_generation_ms", 0.0)
    planner_s, policy_s, elapsed_s = planner_s or 0.0, policy_s or 0.0, client_elapsed_s or 0.0
    parts = {
        "settle": settle_s or 0.0,
        "checker": checker_s or 0.0,
        "planner": decide_s or 0.0,
        "policy_video": video_s,
        "policy_action": action_s,
    }
    if "round_trip_ms" in timing:
        # The server's own stages, then its handling outside the model (its whole `server_timing` when it reports
        # one, else nothing beyond the model's `infer_ms`), the rest of the round trip (the network, the tunnel, the
        # server decoding and packing messages), and this side's encoding and unpacking.
        prepare_s = timing.get("prepare_ms", 0.0)
        model_s = timing.get("infer_ms", prepare_s + video_s + action_s)
        server_s = timing.get("server_total_ms", model_s)
        parts["policy_prepare"] = prepare_s
        parts["policy_server_other"] = server_s - prepare_s - video_s - action_s
        parts["policy_network"] = timing["round_trip_ms"] - server_s
        parts["policy_encode"] = timing.get("client_encode_ms", 0.0) + timing.get("client_unpack_ms", 0.0)
    else:
        parts["policy_other"] = policy_s - video_s - action_s
    if build_s is None or decode_s is None:
        parts["client"] = elapsed_s - planner_s - policy_s
    else:
        parts["build"], parts["decode"] = build_s, decode_s
    parts["other"] = gap_s - sum(parts.values())
    return {**{key: round(value, 3) for key, value in parts.items()}, "gap_s": round(gap_s, 3)}


@dataclasses.dataclass
class RequestRecord:
    """One policy request, from the observation it was built from to the control loop's verdict on its chunk.

    The send-side fields are fixed by the request thread; `arrive_*`, `accepted` and `reject_reason` by the control
    loop when it takes the result, at the first tick after the request finished.
    """

    request_id: int
    episode: int
    # The operator generation it was sent under; operator input since makes the result stale.
    generation: int
    send_tick: int
    send_wall_time: float
    observation_time_s: float
    obs_state: at.Float[np.ndarray, " d"]
    obs_state_unified: at.Float[np.ndarray, 16]
    history_offsets_s: list[float]
    history_capture_times_s: list[float]
    state_history: at.Float[np.ndarray, "lags d"] | None = None
    state_history_is_pad: at.Bool[np.ndarray, " lags"] | None = None
    # The planner's step (Now), the one after it (Next, None on the task's last) and the text the policy read.
    now: str | None = None
    next_step: str | None = None
    prompt: str | None = None
    # Whether the planner's step is a PolicyUntil loop's, and how many of its chunks ran before this one.
    until: str | None = None
    until_completed: int | None = None
    num_candidates: int = 0
    actions: at.Float[np.ndarray, "horizon 20"] | None = None
    targets: at.Float[np.ndarray, "steps d"] | None = None
    # The targets per second: the policy's action rate, or Dream-1's 20 Hz.
    target_rate_hz: float | None = None
    # Whether a Dream-1 bridge answered (on the task prompt alone, with tool poses rather than unified actions).
    dream: bool = False
    converged: at.Bool[np.ndarray, "steps 2"] | None = None
    candidate_values: list[float] | None = None
    chosen_index: int | None = None
    session_id: str | None = None
    # The server's `policy_timing` for the request: milliseconds per stage (`infer_ms`, `prepare_ms`, ...).
    policy_timing: dict[str, Any] | None = None
    # How the request's camera frames travelled (`config.Server.request_frames`).
    request_frames: str | None = None
    # Seconds spent, from the arms settling before the request to the chunk being decoded: settling and waiting for
    # a fresh frame (`settle_s`), the planner side (`planner_s`: the checker's `checker_s` and the decision's
    # `decide_s` within it), building the request (`build_s`), the policy server (`policy_s`), decoding its reply into
    # joint targets (`decode_s`), and the whole request (`client_elapsed_s`).
    settle_s: float | None = None
    planner_s: float | None = None
    checker_s: float | None = None
    decide_s: float | None = None
    build_s: float | None = None
    policy_s: float | None = None
    decode_s: float | None = None
    client_elapsed_s: float | None = None
    error: str | None = None
    accepted: bool = False
    reject_reason: str | None = None
    arrive_tick: int | None = None
    arrive_wall_time: float | None = None
    arrive_state: at.Float[np.ndarray, " d"] | None = None

    def summary(self) -> dict[str, Any]:
        """The record's JSON part (everything but the arrays the npz holds)."""
        arrays = ("obs_state", "obs_state_unified", "state_history", "actions", "targets", "converged", "arrive_state")
        summary = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)
                   if field.name not in arrays}  # fmt: skip
        if self.state_history_is_pad is not None:
            summary["state_history_is_pad"] = self.state_history_is_pad.tolist()
        # The visualizer's names for the plan a request installs and the rounds of candidates it generated.
        summary["plan_id"] = self.request_id
        summary["candidate_rounds"] = 1 if self.num_candidates else 0
        return summary


# =============================================================================
# Writers that run off the control loop


class ArtifactWriter:
    """Runs file-writing jobs on one background thread, so a slow disk never stalls the control loop."""

    def __init__(self) -> None:
        self._jobs: queue.Queue[Callable[[], None] | None] = queue.Queue()
        self.failures = 0
        self._thread = threading.Thread(target=self._drain, name="artifacts", daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        while (job := self._jobs.get()) is not None:
            try:
                job()
            except Exception:
                self.failures += 1
                logger.exception("Writing a rollout artifact failed.")

    def submit(self, job: Callable[[], None]) -> None:
        self._jobs.put(job)

    def close(self, timeout_s: float = 60.0) -> None:
        self._jobs.put(None)
        self._thread.join(timeout=timeout_s)


class PlayableMp4Writer:
    """A fragmented mp4 (a keyframe and a self-contained fragment every half second), which plays up to its last
    fragment while the trial still runs or after the client was killed; `close` remuxes it into a regular faststart mp4
    by stream copy. `crf` sets x264's constant quality (lower is better; 12 is near-lossless) and `preset` its speed
    (slower presets make smaller files at the same quality: at CRF 12, veryfast is under half ultrafast's size)."""

    def __init__(self, path: pathlib.Path, fps: float, crf: int | None = None, preset: str = "ultrafast") -> None:
        import imageio.v2 as imageio

        self._path = pathlib.Path(path)
        # Flush completed fragments even when a short, nearly static trial fits in the output buffer.
        quality = [] if crf is None else ["-crf", str(crf)]
        self._writer = imageio.get_writer(
            str(self._path), fps=fps, macro_block_size=None, codec="libx264",
            ffmpeg_params=["-preset", preset, *quality, "-g", str(max(1, round(fps / 2))),
                           "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                           "-flush_packets", "1"],
        )  # fmt: skip

    def append_data(self, frame: np.ndarray) -> None:
        self._writer.append_data(frame)

    def close(self) -> None:
        self._writer.close()
        if not self._path.exists() or self._path.stat().st_size == 0:
            return
        import imageio_ffmpeg

        remuxed = self._path.with_name(self._path.stem + ".remux.mp4")
        result = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(self._path), "-c", "copy",
             "-movflags", "+faststart", str(remuxed)],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        if result.returncode == 0 and remuxed.exists() and remuxed.stat().st_size > 0:
            os.replace(remuxed, self._path)
        else:
            # The fragmented file already plays; keep it rather than lose the trial's video.
            logger.warning("Remuxing %s failed; keeping the fragmented mp4. %s", self._path, result.stderr[-500:])
            remuxed.unlink(missing_ok=True)


class VideoRecorder:
    """Encodes the cameras (`roles`, in order) side by side on a background thread. `record` only queues the frames' references,
    so a stalled encoder never slows the loop holding the robot; frames are dropped rather than queued without bound."""

    def __init__(self, path: pathlib.Path, fps: float, roles: tuple[str, ...], *, panel_size: tuple[int, int] = VIDEO_PANEL_SIZE,
                 writer_factory: Callable[[pathlib.Path, float], Any] = PlayableMp4Writer) -> None:  # fmt: skip
        self._queue: queue.Queue[dict[str, np.ndarray] | None] = queue.Queue(maxsize=16)
        self._path, self._fps, self._roles, self._panel_size = path, fps, roles, panel_size
        self._writer_factory = writer_factory
        self._failed = threading.Event()
        self.written = self.dropped = 0
        self._next_index = 0
        self._thread = threading.Thread(target=self._encode, name="video", daemon=True)
        self._thread.start()

    def _encode(self) -> None:
        import cv2

        writer = None
        try:
            writer = self._writer_factory(self._path, self._fps)
        except Exception:
            logger.exception("Could not start the video encoder for %s.", self._path)
            self._failed.set()
        height, width = self._panel_size
        try:
            while (images := self._queue.get()) is not None:
                if self._failed.is_set():
                    continue
                try:
                    panels = [cv2.resize(np.ascontiguousarray(images[role]), (width, height),
                                         interpolation=cv2.INTER_AREA) for role in self._roles]  # fmt: skip
                    writer.append_data(np.concatenate(panels, axis=1))
                    self.written += 1
                except Exception:
                    logger.exception("The video encoder failed; no more frames go to %s.", self._path)
                    self._failed.set()
        finally:
            if writer is not None:
                writer.close()

    def record(self, images_rgb: dict[str, np.ndarray]) -> int:
        """Queue one tick's frames; returns the mp4 frame they land at, or -1 when dropped."""
        if self._failed.is_set():
            self.dropped += 1
            return -1
        try:
            self._queue.put_nowait(images_rgb)
        except queue.Full:
            self.dropped += 1
            return -1
        self._next_index += 1
        return self._next_index - 1

    def close(self) -> str:
        self._queue.put(None)
        self._thread.join(timeout=60)
        return f"{self._path} ({self.written} frames written, {self.dropped} dropped)"


def save_request_frames(directory: pathlib.Path, request_id: int, images_rgb: dict[str, np.ndarray],
                        history: list[dict[str, np.ndarray]], size: tuple[int, int] | None) -> None:  # fmt: skip
    """`req_NNNN_<camera>.png` for a request's current frames and `req_NNNN_h<i>_<camera>.png` for its history frames
    (oldest first), reduced to `size` (height, width) as the request reduces them."""
    from PIL import Image

    from optimist_core import yam_inputs

    def write(frame: np.ndarray, name: str) -> None:
        frame = np.ascontiguousarray(frame)
        Image.fromarray(frame if size is None else yam_inputs.resize_frame(frame, *size)).save(directory / name)

    prefix = f"req_{request_id:04d}"
    for role, frame in images_rgb.items():
        write(frame, f"{prefix}_{role}.png")
    for index, frames in enumerate(history):
        for role, frame in frames.items():
            write(frame, f"{prefix}_h{index}_{role}.png")


def save_candidate_set(path: pathlib.Path, candidates: _policy.Candidates, chosen: int, prompt: str) -> None:
    """A generated set as `req_NNNN_r0.npz`: the futures as the server's JPEG frames, one flat byte buffer
    `futures_jpeg` plus a [candidates, frames] table of each frame's size `futures_jpeg_sizes` (zero frame columns
    without futures), so a set is never re-compressed; absent values are NaNs."""
    count = len(candidates.actions)
    if candidates.futures_jpeg is None:
        sizes, data = np.zeros((count, 0), dtype=np.int64), np.zeros(0, dtype=np.uint8)
    else:
        sizes = np.array([[len(frame) for frame in frames] for frames in candidates.futures_jpeg], dtype=np.int64)
        data = np.frombuffer(b"".join(f for frames in candidates.futures_jpeg for f in frames), dtype=np.uint8)
    temporary = pathlib.Path(f"{path}.partial")
    with temporary.open("wb") as file:
        np.savez_compressed(
            file, futures_jpeg=data, futures_jpeg_sizes=sizes, candidate_actions=candidates.actions,
            values=np.full(count, np.nan, np.float32) if candidates.values is None else candidates.values,
            observation_frames=np.zeros((0, 0, 0, 3), dtype=np.uint8), session_id=np.array(candidates.session_id),
            prompt=np.array(prompt), chosen_index=np.array(chosen),
        )  # fmt: skip
    os.replace(temporary, path)


class CandidateArchive:
    """Each request's candidate set, written once its imagined futures are in. Sets are generated without futures,
    which a second connection to the same server decodes afterwards on a background thread while the arms execute;
    with `fetch` off the set is written at once without them."""

    def __init__(self, directory: pathlib.Path, writer: ArtifactWriter, *, fetch: bool) -> None:
        self.directory = pathlib.Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._writer, self._fetch = writer, fetch
        self._pending: Counter[str] = Counter()
        self._pending_lock = threading.Lock()
        self._jobs: queue.Queue[tuple[int, _policy.Candidates, int, str, _policy.PolicyServer] | None] = queue.Queue()
        self._connection: _policy.PolicyServer | None = None
        self._thread = threading.Thread(target=self._run, name="futures", daemon=True) if fetch else None
        if self._thread is not None:
            self._thread.start()

    def fetching(self, address: str) -> bool:
        """Whether this server has a queued or running decode. Disk writes do not use the server."""
        with self._pending_lock:
            return self._pending[address] > 0

    def add(self, request_id: int, candidates: _policy.Candidates, chosen: int, prompt: str,
            server: _policy.PolicyServer) -> None:  # fmt: skip
        """Archive `candidates`, generated on `server` (whose session the futures are fetched from)."""
        if self._fetch and candidates.futures_jpeg is None:
            # Reserve at enqueue time, before the request worker hands its chunk to the control loop.
            with self._pending_lock:
                self._pending[server.address] += 1
            self._jobs.put((request_id, candidates, chosen, prompt, server))
        else:
            self._writer.submit(lambda: self._write(request_id, candidates, chosen, prompt))

    def _write(self, request_id: int, candidates: _policy.Candidates, chosen: int, prompt: str) -> None:
        save_candidate_set(self.directory / f"req_{request_id:04d}_r0.npz", candidates, chosen, prompt)
        frames = 0 if candidates.futures_jpeg is None else len(candidates.futures_jpeg[0])
        line = {"request": request_id, "chosen": chosen, "candidates": len(candidates.actions), "frames": frames,
                "time": time.time()}  # fmt: skip
        with (self.directory / "index.jsonl").open("a") as index:
            index.write(json.dumps(line) + "\n")

    def _run(self) -> None:
        while (job := self._jobs.get()) is not None:
            request_id, candidates, chosen, prompt, server = job
            try:
                if self._connection is None or (self._connection.address, self._connection.client_id) != (
                    server.address,
                    server.client_id,
                ):
                    self._connection = server.reconnect()
                candidates = dataclasses.replace(candidates, futures_jpeg=self._connection.futures_jpeg(
                    candidates.session_id))  # fmt: skip
            except Exception as error:
                # The server closes a connection after an error; the next fetch opens a new one.
                logger.warning("Fetching the futures of request %d failed: %s", request_id, error)
                self._connection = None
            finally:
                with self._pending_lock:
                    self._pending[server.address] -= 1
                    if not self._pending[server.address]:
                        del self._pending[server.address]
            self._writer.submit(lambda r=request_id, c=candidates, k=chosen, p=prompt: self._write(r, c, k, p))

    def close(self, timeout_s: float = 120.0) -> None:
        """Wait for the futures still being fetched (they decode in a few seconds each)."""
        if self._thread is not None:
            self._jobs.put(None)
            self._thread.join(timeout=timeout_s)


# =============================================================================
# The trial's recording


TICK_FIELDS = ("tick", "wall_time", "observation_time_s", "state", "commanded", "plan_id", "plan_time_s", "run_state",
               "episode", "video_frame_index")  # fmt: skip


class TrialRecorder:
    """Collects a trial's ticks, events and requests and writes them, with the video and artifacts, under `out_dir`."""

    def __init__(self, out_dir: pathlib.Path, stamp: str, *, state_dim: int, joint_actions: bool,
                 roles: tuple[str, ...], video_fps: float, fetch_futures: bool,
                 video_writer_factory: Callable[[pathlib.Path, float], Any] = PlayableMp4Writer) -> None:  # fmt: skip
        """`state_dim` is the robot's state and target width; with `joint_actions` (a robot taking joint targets) a
        server may also serve actions of that width (its arms' own joints), kept apart from unified actions."""
        self.out_dir, self.stamp, self.state_dim = pathlib.Path(out_dir), stamp, state_dim
        self.joint_action_dim = state_dim if joint_actions else 0
        if self.joint_action_dim == UNIFIED_ACTION_DIM:
            raise ValueError(f"Joint actions of width {UNIFIED_ACTION_DIM} cannot be told from unified actions.")
        self.prefix = self.out_dir / f"rollout_{stamp}"
        self.frames_dir = self.out_dir / f"rollout_{stamp}_request_frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.writer = ArtifactWriter()
        self.candidates = CandidateArchive(self.out_dir / f"rollout_{stamp}_candidates", self.writer,
                                           fetch=fetch_futures)  # fmt: skip
        self.video = VideoRecorder(self.out_dir / f"rollout_{stamp}.mp4", video_fps, roles,
                                   writer_factory=video_writer_factory)  # fmt: skip
        self.ticks: dict[str, list] = {name: [] for name in TICK_FIELDS}
        self.events: list[dict[str, Any]] = []
        self.requests: list[RequestRecord] = []

    def tick(self, **row: Any) -> None:
        if set(row) != set(TICK_FIELDS):
            raise ValueError(f"A tick row has fields {sorted(TICK_FIELDS)}, got {sorted(row)}.")
        for name, value in row.items():
            self.ticks[name].append(value)

    def event(self, tick: int, **fields: Any) -> None:
        self.events.append({"tick": tick, "wall_time": time.time(), **fields})

    def save_frames(self, request_id: int, images_rgb: dict[str, np.ndarray], history: list[dict[str, np.ndarray]],
                    size: tuple[int, int] | None) -> None:  # fmt: skip
        self.writer.submit(lambda: save_request_frames(self.frames_dir, request_id, images_rgb, history, size))

    def snapshot(self, settings: dict[str, Any]) -> None:
        """Write the ticks, trial log and requests so far for the console and optional review video."""
        self._write_ticks()
        self._write_log(settings)
        self._write_requests()

    def close(self, settings: dict[str, Any]) -> None:
        """Write the ticks, the trial log and the requests, then finish the video and the artifacts. Each step runs
        even when an earlier one failed (a second Ctrl-C included), so a crash still leaves what can be written."""
        steps = (("ticks", self._write_ticks), ("trial log", lambda: self._write_log(settings)),
                 ("requests", self._write_requests), ("candidate sets", self.candidates.close),
                 ("artifacts", self.writer.close), ("video", lambda: logger.info("Video: %s", self.video.close())))  # fmt: skip
        for name, step in steps:
            try:
                step()
            except BaseException:
                logger.exception("Could not write the %s of %s.", name, self.prefix)

    def _write_ticks(self) -> None:
        ticks = self.ticks
        _write_atomically(
            f"{self.prefix}_ticks.npz",
            tick=np.asarray(ticks["tick"], np.int32), wall_time=np.asarray(ticks["wall_time"], np.float64),
            observation_time_s=np.asarray(ticks["observation_time_s"], np.float64),
            state=_stack(ticks["state"], (self.state_dim,), np.float32),
            commanded=_stack(ticks["commanded"], (self.state_dim,), np.float32),
            plan_id=np.asarray(ticks["plan_id"], np.int32), plan_time_s=np.asarray(ticks["plan_time_s"], np.float32),
            run_state=np.asarray(ticks["run_state"], np.int8), episode=np.asarray(ticks["episode"], np.int16),
            video_frame_index=np.asarray(ticks["video_frame_index"], np.int32),
        )  # fmt: skip

    def _write_log(self, settings: dict[str, Any]) -> None:
        wall_times = self.ticks["wall_time"]
        elapsed = wall_times[-1] - wall_times[0] if len(wall_times) > 1 else 0.0
        log = {"format_version": FORMAT_VERSION, **settings, "events": self.events, "num_ticks": len(wall_times),
               "loop_hz_measured": (len(wall_times) - 1) / elapsed if elapsed > 0 else 0.0,
               "rejected_chunks": sum(1 for record in self.requests if record.reject_reason)}  # fmt: skip
        _write_atomically(f"{self.prefix}.json", json.dumps(log, indent=2, default=_json_default))

    def _write_requests(self) -> None:
        records = self.requests
        _write_atomically(f"{self.prefix}_requests.json",
                          json.dumps([record.summary() for record in records], indent=2, default=_json_default))  # fmt: skip
        steps = max((len(r.targets) for r in records if r.targets is not None), default=0)
        lags = max((len(r.state_history) for r in records if r.state_history is not None), default=0)
        dim = self.state_dim
        _write_atomically(
            f"{self.prefix}_requests.npz",
            obs_state=_stack([r.obs_state for r in records], (dim,), np.float32),
            obs_state_unified=_stack([r.obs_state_unified for r in records], (UNIFIED_STATE_DIM,), np.float32),
            actions=_actions_of_width(records, UNIFIED_ACTION_DIM, self.joint_action_dim),
            joint_actions=_actions_of_width(records, self.joint_action_dim, self.joint_action_dim),
            targets=_stack([_padded(r.targets, (steps, dim)) for r in records], (steps, dim), np.float32),
            converged=_stack([_padded(r.converged, (steps, 2), fill=False) for r in records], (steps, 2), bool),
            arrive_state=_stack([_padded(r.arrive_state, (dim,)) for r in records], (dim,), np.float32),
            state_history=_stack([_padded(r.state_history, (lags, dim)) for r in records], (lags, dim), np.float32),
        )  # fmt: skip


def _write_atomically(path: str, text: str | None = None, **arrays: np.ndarray) -> None:
    """Write `text`, or `arrays` as an npz, to a temporary file and rename it to `path`, so that a reader (the review
    video's renderer, while the client rewrites the recording) never sees a half-written file."""
    temporary = f"{path}.partial"
    with open(temporary, "w" if text is not None else "wb") as file:
        if text is not None:
            file.write(text)
        else:
            np.savez(file, **arrays)
    os.replace(temporary, path)


def _actions_of_width(
    records: list[RequestRecord], width: int, joint_action_dim: int
) -> at.Float[np.ndarray, "requests horizon width"]:
    """Every request's served actions of `width` (NaN-padded to `ACTION_HORIZON`), NaN for a request whose actions have
    the other width or that has none. Served actions are unified or, on a robot taking joint targets, its
    `joint_action_dim` joints."""
    widths = {np.shape(r.actions)[-1] for r in records if r.actions is not None}
    if unknown := widths - {UNIFIED_ACTION_DIM, joint_action_dim}:
        raise ValueError(f"Served actions of width {sorted(unknown)}: neither unified nor joint actions.")
    rows = [
        _padded(
            r.actions if r.actions is not None and np.shape(r.actions)[-1] == width else None, (ACTION_HORIZON, width)
        )
        for r in records
    ]
    return _stack(rows, (ACTION_HORIZON, width), np.float32)


def _padded(array: np.ndarray | None, shape: tuple[int, ...], *, fill: float | bool = np.nan) -> np.ndarray:
    """`array` cut or padded with `fill` to `shape` along its first axis (all `fill` when absent)."""
    padded = np.full(shape, fill, dtype=bool if isinstance(fill, bool) else np.float32)
    if array is not None:
        count = min(len(array), shape[0])
        padded[:count] = np.asarray(array)[:count]
    return padded


def _stack(rows: list, row_shape: tuple[int, ...], dtype) -> np.ndarray:
    return np.stack(rows).astype(dtype) if rows else np.zeros((0, *row_shape), dtype=dtype)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pathlib.Path):
        return str(value)
    raise TypeError(f"Cannot write a {type(value).__name__} to JSON.")


# =============================================================================
# The review video

REVIEW_FPS = 30
# The imagined future spans the 3 s after the request, its frames evenly spread (frame k at (k + 1) * 3 / frames s).
FUTURE_SPAN_S = 3.0
# A tick counts as moving when, within a centred window, a gripper moves at least IDLE_M, rotates at least IDLE_RAD,
# or opens or closes at least IDLE_OPENING (of full travel), as measured; idle stretches shorter than MIN_IDLE_S stay.
IDLE_M = 0.002
IDLE_RAD = 0.02
IDLE_OPENING = 0.01
IDLE_WINDOW_S = 0.3
MIN_IDLE_S = 0.2
# A gap between consecutive ticks longer than this is a stall: the control loop recorded nothing.
STALL_S = 1.0
_TILE_W, _TILE_H = 512, 384
_LABEL_H, _BANNER_H = 28, 198
_VIDEO_W = 3 * _TILE_W
_VIDEO_H = _BANNER_H + 2 * (_LABEL_H + _TILE_H)
_BACKGROUND, _INK, _DIM = (17, 21, 27), (230, 236, 242), (150, 160, 172)
_ACCENT, _UNTIL, _GOOD, _BAD = (121, 192, 255), (240, 198, 116), (63, 185, 80), (248, 81, 73)
_FONTS = pathlib.Path("/usr/share/fonts/truetype/dejavu")


def _font(size: int, *, bold: bool = False):
    from PIL import ImageFont

    path = _FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size)


def moving_ticks(states: at.Float[np.ndarray, "ticks 16"], times_s: at.Float[np.ndarray, " ticks"]) -> np.ndarray:
    """Which ticks show motion (bimanual_eef states): a gripper position, orientation or opening changing in a centred
    window, plus idle gaps shorter than `MIN_IDLE_S`."""
    positions = np.concatenate([states[:, 0:3], states[:, 8:11]], axis=1)
    quaternions = (states[:, 3:7].astype(np.float64), states[:, 11:15].astype(np.float64))
    quat_norms = tuple(np.linalg.norm(q, axis=1, keepdims=True) for q in quaternions)
    unit_quats = tuple(np.divide(q, np.where(n > 0, n, 1.0)) for q, n in zip(quaternions, quat_norms, strict=True))
    quat_valid = tuple(n[:, 0] > 0 for n in quat_norms)
    cos_idle = math.cos(IDLE_RAD / 2.0)
    openings = states[:, [7, 15]]
    count = len(states)
    starts = np.searchsorted(times_s, times_s - IDLE_WINDOW_S / 2)
    ends = np.searchsorted(times_s, times_s + IDLE_WINDOW_S / 2, side="right")
    keep = np.zeros(count, dtype=bool)
    for index in range(count):
        window = slice(starts[index], max(ends[index], starts[index] + 1))
        moved = max(np.ptp(positions[window, :3], axis=0).max(), np.ptp(positions[window, 3:], axis=0).max())
        rotated = False
        for unit, valid in zip(unit_quats, quat_valid, strict=True):
            window_quats = unit[window][valid[window]]
            if len(window_quats) > 1 and float(np.abs(window_quats @ window_quats[0]).min()) <= cos_idle:
                rotated = True
                break
        keep[index] = moved >= IDLE_M or rotated or np.ptp(openings[window], axis=0).max() >= IDLE_OPENING
    index = 0
    while index < count:
        if keep[index]:
            index += 1
            continue
        end = index
        while end < count and not keep[end]:
            end += 1
        if index > 0 and end < count and times_s[end] - times_s[index] < MIN_IDLE_S:
            keep[index:end] = True
        index = end
    return keep


def review_stride(times_s: at.Float[np.ndarray, " ticks"], speed: float) -> int:
    """How many ticks apart the review's frames are for `speed`x playback at REVIEW_FPS, from the control loop's typical
    tick interval: stalls (long tick gaps) leave it unchanged, where an average over the episode would slow the video."""
    intervals = np.diff(times_s)
    if not len(intervals):
        return 1
    loop_hz = 1.0 / max(float(np.median(intervals)), 1e-6)
    return max(1, round(speed * loop_hz / REVIEW_FPS))


def stalls_s(times_s: at.Float[np.ndarray, " ticks"]) -> at.Float[np.ndarray, " ticks"]:
    """Per tick, how long the control loop recorded nothing before it (0 unless that gap exceeds STALL_S)."""
    gaps = np.diff(times_s, prepend=times_s[:1])
    return np.where(gaps > STALL_S, gaps, 0.0)


def _future_frames(candidates_dir: pathlib.Path, request_id: int) -> list[bytes] | None:
    """The chosen candidate's imagined frames (JPEG composites) of a request, or None when none were saved."""
    path = candidates_dir / f"req_{request_id:04d}_r0.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        sizes, chosen, buffer = data["futures_jpeg_sizes"], int(data["chosen_index"]), data["futures_jpeg"].tobytes()
    if sizes.shape[1] == 0:
        return None
    offsets = np.concatenate([[0], np.cumsum(sizes.reshape(-1))])
    first = chosen * sizes.shape[1]
    return [buffer[offsets[first + k] : offsets[first + k + 1]] for k in range(sizes.shape[1])]


def _wrap(text: str, width: int) -> list[str]:
    import textwrap

    return textwrap.wrap(text, width)


def _draw_banner(draw, task: str, record: dict | None, settings: str, clock: str, speed: float) -> None:
    small, middle, big = _font(17), _font(21), _font(26, bold=True)
    draw.text((18, 10), f"Task: {task}", font=small, fill=_DIM)
    request = "" if record is None else f"request {record['request_id']}  ·  "
    draw.text((_VIDEO_W - 18, 10), f"{request}{clock}  ·  {speed:g}x, idle cut", font=small, fill=_DIM, anchor="ra")
    if record is None:
        draw.text((18, 44), "Before the first chunk", font=big, fill=_INK)
    else:
        y = 38
        for line in _wrap(f"Now: {record.get('now') or record.get('prompt') or ''}", 95)[:2]:
            draw.text((18, y), line, font=big, fill=_INK)
            y += 32
        next_step = record.get("next_step")
        dream = bool(record.get("dream"))
        next_line = "Next: (none: Dream-1 reads the task alone)" if dream else f"Next: {next_step or '(final step)'}"
        for line in _wrap(next_line, 120)[:1]:
            draw.text((18, y), line, font=middle, fill=_DIM)
            y += 34
        if record.get("until"):
            label = f"PolicyUntil · chunk {int(record.get('until_completed') or 0) + 1} · until: {record['until']}"
            colour = _UNTIL
        elif dream:
            label, colour = "Dream-1 baseline · task prompt only", _ACCENT
        else:
            label, colour = "Policy · single chunk", _ACCENT
        draw.text((18, y), label[:150], font=_font(19, bold=True), fill=colour)
    if settings:
        draw.text((18, _BANNER_H - 26), f"Settings: {settings}"[:170], font=small, fill=_DIM)


def _wait_for_futures(candidates_dir: pathlib.Path, records: dict[int, dict], plan_ids: np.ndarray,
                      timeout_s: float) -> None:  # fmt: skip
    """Wait up to `timeout_s` for the candidate sets of the episode's chunks, which the client writes once their
    imagined futures are fetched (behind the arms)."""
    wanted = {int(plan_id) for plan_id in np.unique(plan_ids)
              if int(plan_id) in records and records[int(plan_id)].get("num_candidates")
              and not records[int(plan_id)].get("dream")}  # fmt: skip
    deadline = time.monotonic() + timeout_s
    index = candidates_dir / "index.jsonl"
    while True:
        written = set()
        if index.exists():
            written = {json.loads(line)["request"] for line in index.read_text().splitlines() if line.strip()}
        if wanted <= written or time.monotonic() > deadline:
            if missing := wanted - written:
                logger.warning("Rendering without the futures of requests %s.", sorted(missing))
            return
        time.sleep(2.0)


def _imagined_frame_for(plan_time_s: float, num_frames: int, plan_duration_s: float | None = None) -> tuple[int, str]:
    """The 0-based imagined frame index for `plan_time_s` and its status note, clamped to the executed chunk duration
    so settling ticks hold the last executed imagined frame instead of advancing into unexecuted future frames."""
    spacing = FUTURE_SPAN_S / num_frames
    clamped_s = plan_time_s if plan_duration_s is None else min(plan_time_s, plan_duration_s)
    index = int(np.clip(round(clamped_s / spacing) - 1, 0, num_frames - 1))
    if plan_duration_s is not None and plan_time_s > plan_duration_s:
        suffix = " (chunk ended; holding its last executed frame)"
    elif plan_time_s > FUTURE_SPAN_S:
        suffix = " (imagination ended; holding its last frame)"
    else:
        suffix = ""
    return index, suffix


def render_review_video(out_dir: pathlib.Path, stamp: str, episode: int, *, speed: float = 2.0,
                        out_path: pathlib.Path | None = None, futures_timeout_s: float = 180.0) -> pathlib.Path:  # fmt: skip
    """Render one episode's review video from the trial's recording (see the module docstring), once its chunks'
    imagined futures are written or `futures_timeout_s` has passed; returns its path."""
    import cv2
    import imageio_ffmpeg
    from PIL import Image
    from PIL import ImageDraw

    from apps.planner_harness.rig_client import client as _client
    from optimist_core import video_observation

    out_dir = pathlib.Path(out_dir)
    prefix = out_dir / f"rollout_{stamp}"
    log = json.loads(pathlib.Path(f"{prefix}.json").read_text())
    if log["robot"]["state_space"] != "bimanual_eef":
        raise ValueError("The review video's idle cut reads gripper poses: it renders bimanual_eef trials only.")
    with np.load(f"{prefix}_ticks.npz") as recorded:
        ticks = dict(recorded)
    rows = np.flatnonzero((ticks["episode"] == episode) & (ticks["video_frame_index"] >= 0))
    if not len(rows):
        raise ValueError(f"Episode {episode} has no recorded ticks in {prefix}_ticks.npz.")
    records = {
        record["request_id"]: record for record in json.loads(pathlib.Path(f"{prefix}_requests.json").read_text())
    }
    episode_dir = out_dir / "episodes" / f"episode_{episode:03d}"
    meta = json.loads((episode_dir / "episode.json").read_text())
    chunks_path = episode_dir / "chunks.jsonl"
    chunk_durations: dict[int, float] = {}
    if chunks_path.exists():
        for line in chunks_path.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("rejection") is None and "moved_s" in entry:
                chunk_durations[int(entry["rig_request"])] = float(entry["moved_s"])
    outcome_path = episode_dir / "outcome.json"
    outcome = json.loads(outcome_path.read_text())["outcome"] if outcome_path.exists() else None
    settings = next((event.get("settings", "") for event in log["events"] if event.get("episode_start") == episode), "")
    request_format = _client.RequestFormat(**{key: tuple(value) if isinstance(value, list) else value
                                              for key, value in log["request_format"].items()})  # fmt: skip
    if request_format.camera_crop_windows is not None:
        request_format = dataclasses.replace(request_format, camera_crop_windows={
            role: tuple(window) for role, window in request_format.camera_crop_windows.items()})  # fmt: skip
    layout = _client.crop_layout(request_format, log.get("camera_crop_geometry"),
                                 dict.fromkeys(_robot.CAMERA_ROLES, VIDEO_PANEL_SIZE))  # fmt: skip
    _wait_for_futures(pathlib.Path(f"{prefix}_candidates"), records, ticks["plan_id"][rows], futures_timeout_s)
    times_s = ticks["wall_time"][rows]
    keep = moving_ticks(ticks["state"][rows], times_s)
    stride = review_stride(times_s, speed)
    shown_positions = np.flatnonzero(keep)[::stride]
    shown = rows[shown_positions]
    wanted = {int(ticks["video_frame_index"][row]): row for row in shown}
    # Each shown frame's card: the stalls since the previous shown frame, summed.
    stalled = np.cumsum(stalls_s(times_s))
    stall_before = dict(zip(shown.tolist(), np.diff(stalled[shown_positions], prepend=0.0).tolist(), strict=True))

    out_path = pathlib.Path(out_path or episode_dir / "review.mp4")
    partial = out_path.with_name(out_path.stem + ".partial.mp4")
    encoder = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{_VIDEO_W}x{_VIDEO_H}", "-r", str(REVIEW_FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    futures: dict[int, list[np.ndarray] | None] = {}
    label_font = _font(17, bold=True)
    blank = np.zeros((_TILE_H, _TILE_W, 3), np.uint8)
    video = cv2.VideoCapture(f"{prefix}.mp4")
    written = 0
    try:
        frame_index = -1
        last_wanted = max(wanted)
        while frame_index < last_wanted:
            ok, frame_bgr = video.read()
            if not ok:
                break
            frame_index += 1
            if frame_index not in wanted:
                continue
            row = wanted[frame_index]
            if stall_before[row] > 0:
                card = Image.new("RGB", (_VIDEO_W, _VIDEO_H), _BACKGROUND)
                card_draw = ImageDraw.Draw(card)
                stall_s = stall_before[row]
                card_draw.text((_VIDEO_W // 2, _VIDEO_H // 2 - 24), f"Stalled {int(stall_s) // 60}:{int(stall_s) % 60:02d}",
                               font=_font(54, bold=True), fill=_UNTIL, anchor="mm")  # fmt: skip
                card_draw.text((_VIDEO_W // 2, _VIDEO_H // 2 + 30),
                               "The control loop recorded nothing (e.g. it waited for a camera frame)",
                               font=_font(22), fill=_DIM, anchor="mm")  # fmt: skip
                for _ in range(REVIEW_FPS):
                    encoder.stdin.write(card.tobytes())
            frame = frame_bgr[:, :, ::-1]
            real = []
            for index, role in enumerate(_robot.CAMERA_ROLES):
                panel = frame[:, index * VIDEO_PANEL_SIZE[1] : (index + 1) * VIDEO_PANEL_SIZE[1]]
                window = None if layout is None else layout[role]["window"]
                if window is not None:
                    panel = video_observation.crop_frame_to_window(panel, tuple(window))
                real.append(cv2.resize(np.ascontiguousarray(panel), (_TILE_W, _TILE_H), interpolation=cv2.INTER_AREA))
            plan_id = int(ticks["plan_id"][row])
            record = records.get(plan_id)
            canvas = Image.new("RGB", (_VIDEO_W, _VIDEO_H), _BACKGROUND)
            draw = ImageDraw.Draw(canvas)
            elapsed = ticks["wall_time"][row] - ticks["wall_time"][rows[0]]
            clock = f"{int(elapsed) // 60}:{int(elapsed) % 60:02d} into the episode"
            last_record = record or _latest_record(records, ticks, rows, row)
            _draw_banner(draw, meta.get("task", ""), last_record, settings, clock, speed)
            real_y = _BANNER_H + _LABEL_H
            imagined_y = real_y + _TILE_H + _LABEL_H
            for index, tile in enumerate(real):
                canvas.paste(Image.fromarray(tile), (index * _TILE_W, real_y))
            draw.text((18, _BANNER_H + 5), "REAL (as the policy sees it)", font=label_font, fill=_INK)
            tiles, note = [blank] * 3, "IMAGINED · none for this moment"
            if plan_id == HISTORY_SWEEP_PLAN_ID:
                note = "History sweep before the first request"
            elif record is not None:
                if plan_id not in futures:
                    jpegs = _future_frames(pathlib.Path(f"{prefix}_candidates"), plan_id)
                    futures[plan_id] = None if jpegs is None else [
                        cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for jpeg in jpegs]  # fmt: skip
                frames = futures[plan_id]
                plan_time_s = float(ticks["plan_time_s"][row])
                if frames:
                    rate_hz = float(record.get("target_rate_hz") or log["action_rate_hz"])
                    fallback_duration_s = max(int(log["actions_per_chunk"]) - 1, 0) / rate_hz
                    plan_duration_s = chunk_durations.get(plan_id, fallback_duration_s)
                    spacing = FUTURE_SPAN_S / len(frames)
                    k, suffix = _imagined_frame_for(plan_time_s, len(frames), plan_duration_s)
                    tile_w = frames[k].shape[1] // 3
                    tiles = [cv2.resize(np.ascontiguousarray(frames[k][:, i * tile_w : (i + 1) * tile_w]),
                                        (_TILE_W, _TILE_H), interpolation=cv2.INTER_CUBIC) for i in range(3)]  # fmt: skip
                    note = f"IMAGINED at request {plan_id} · +{(k + 1) * spacing:.2f} s{suffix}"
                elif record.get("dream"):
                    note = "IMAGINED · Dream-1 returns no imagined future"
            for index, tile in enumerate(tiles):
                canvas.paste(Image.fromarray(tile), (index * _TILE_W, imagined_y))
            draw.text((18, real_y + _TILE_H + 5), note, font=label_font, fill=_ACCENT)
            encoder.stdin.write(canvas.tobytes())
            written += 1
        if outcome:
            card = Image.new("RGB", (_VIDEO_W, _VIDEO_H), _BACKGROUND)
            draw = ImageDraw.Draw(card)
            draw.text((_VIDEO_W // 2, _VIDEO_H // 2 - 30), f"Outcome: {outcome}", font=_font(54, bold=True),
                      fill=_GOOD if outcome == "success" else _BAD, anchor="mm")  # fmt: skip
            duration = times_s[-1] - times_s[0]
            draw.text((_VIDEO_W // 2, _VIDEO_H // 2 + 30), f"{duration:.0f} s on the rig · {meta.get('task', '')}",
                      font=_font(22), fill=_DIM, anchor="mm")  # fmt: skip
            for _ in range(2 * REVIEW_FPS):
                encoder.stdin.write(card.tobytes())
    finally:
        video.release()
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {partial}")
    if not written:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"No frames of episode {episode} could be read from {prefix}.mp4.")
    os.replace(partial, out_path)
    logger.info("Review video %s: %d frames (%.0f s) from %d ticks (%.0f%% moving).", out_path, written,
                written / REVIEW_FPS, len(rows), 100 * keep.mean())  # fmt: skip
    return out_path


def _latest_record(records: dict[int, dict], ticks, rows: np.ndarray, row: int) -> dict | None:
    """The record of the last chunk that ran before `row` in the episode (the command still in force while the arms
    hold between chunks)."""
    earlier = ticks["plan_id"][rows[rows <= row]]
    ran = [int(plan_id) for plan_id in earlier if int(plan_id) in records]
    return records[ran[-1]] if ran else None


def aspire_review(
    prefix: pathlib.Path,
    episode: pathlib.Path,
    states: at.Float[np.ndarray, "ticks 16"],
    times: at.Float[np.ndarray, " ticks"],
    indices: at.Int[np.ndarray, " ticks"],
    frame_count: int,
    fps: float,
) -> dict:
    """Cut an ASPIRE session's camera recording (`fps` frames a second) down to one episode's measured motion
    (`states` in the bimanual_eef layout, one per tick, with each tick's frame in the mp4) and play it at 2x as
    `review.mp4` in `episode`; an episode whose arms never moved gets no video. The cut seeks to the episode's first
    moving frame and decodes only through its last, instead of the whole session."""
    moving = moving_ticks(states, times)
    changes = np.flatnonzero(np.diff(moving.astype(int), prepend=0, append=0))
    bounds = np.append(indices, frame_count)
    spans = [
        (int(bounds[a]), int(bounds[b]))
        for a, b in zip(changes[::2], changes[1::2], strict=True)
        if bounds[b] > bounds[a]
    ]
    if not spans:
        return {"motion_frame_spans": [], "motion_frames": 0, "review": None}
    filters = episode / "review.ffscript"
    # Frame numbers count from the seek point, which sits half a frame before the first moving frame so rounding
    # cannot skip it.
    offset, stop = spans[0][0], spans[-1][1]
    selection = "+".join(f"between(n,{a - offset},{b - 1 - offset})" for a, b in spans)
    filters.write_text(f"select='{selection}',setpts=N/({2 * fps:g}*TB)")
    import imageio_ffmpeg

    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
         "-ss", f"{max(0.0, (offset - 0.5) / fps):.6f}", "-t", f"{(stop - offset + 1) / fps:.6f}",
         "-i", str(prefix.with_suffix(".mp4")), "-filter_script:v", str(filters), "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(episode / "review.mp4")],
        check=True,
    )  # fmt: skip
    return {
        "motion_frame_spans": spans,
        "motion_frames": sum(b - a for a, b in spans),
        "review": "review.mp4",
        "review_speed": 2,
    }


def aspire_reviews(prefix: pathlib.Path) -> None:
    """Render the review video of every episode listed in `<prefix>_reviews.json`, recording each result (or error)
    in the session manifest's `episodes` as it finishes. `AspireRecording.close` starts this detached, so ending a
    session does not wait for the videos."""
    jobs = json.loads(pathlib.Path(f"{prefix}_reviews.json").read_text())
    ticks = np.load(f"{prefix}_ticks.npz")
    # A dropped frame (-1) shows the frame before it.
    frames = np.maximum(np.maximum.accumulate(ticks["video_frame_index"]), 0)
    manifest = prefix.with_suffix(".json")
    fps = json.loads(manifest.read_text())["video_fps"]
    for job in jobs["episodes"]:
        first, last = job["first_tick"], job["last_tick"]
        try:
            result = aspire_review(prefix, pathlib.Path(job["episode_dir"]), ticks["state"][first:last],
                                   ticks["wall_time"][first:last], frames[first:last], job["frame_end"], fps)  # fmt: skip
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            result = {"review_error": str(error)}
        meta = json.loads(manifest.read_text())
        meta["episodes"][str(job["episode"])] = result
        _write_atomically(str(manifest), json.dumps(meta, indent=2, default=_json_default))


def aspire_reviews_argv(prefix: pathlib.Path) -> list[str]:
    """The detached renderer's command. Its line names the rollout directory right after the module, as the rig
    client's review renders do, which is what the console's upload waits on before it archives the rollout."""
    import sys

    return [sys.executable, "-m", "apps.planner_harness.rig_client.recording", str(prefix), "--aspire-reviews"]


def _start_aspire_reviews(prefix: pathlib.Path, jobs: list[dict]) -> subprocess.Popen:
    pathlib.Path(f"{prefix}_reviews.json").write_text(json.dumps({"episodes": jobs}, indent=2))
    with open(f"{prefix}_reviews.log", "w") as log:
        return subprocess.Popen(aspire_reviews_argv(prefix), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                start_new_session=True)  # fmt: skip


# The outcomes an ASPIRE episode can be labelled with (the rig client's `outcome.json` values).
ASPIRE_OUTCOMES = ("success", "failure", "unlabelled")


class AspireRecording:
    """One ASPIRE session's recording on the rig, written by its tool service (`tool_service.py`) under `directory`:

    - `rollout_<name>.mp4`: every camera side by side, one frame per control tick (`VideoRecorder`);
    - `rollout_<name>_ticks.npz`: per tick its wall time, observation time, gripper poses (the bimanual_eef layout),
      frame in the mp4 (-1 when dropped) and episode (-1 between episodes);
    - `rollout_<name>.json`: the session's settings, the cameras and, once closed, each episode's review cut;
    - `episodes/episode_NNN/`: as the rig client writes them, `episode.json` (ticks, wall times and the arms' motion
      time), `chunks.jsonl` (one line per finished motion: a chunk, a supervised move or a homing) and `outcome.json`,
      plus `review.mp4`, the episode's motion at 2x, rendered in the background once the session closes (none
      without motion).

    Motion between episodes (homing) counts toward no episode."""

    def __init__(self, directory: pathlib.Path, *, roles: tuple[str, ...], fps: float, settings: dict[str, Any],
                 writer_factory: Callable[[pathlib.Path, float], Any] = PlayableMp4Writer) -> None:  # fmt: skip
        self.directory = pathlib.Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "episodes").mkdir()
        self.prefix = self.directory / f"rollout_{self.directory.name}"
        self.fps = fps
        self.meta: dict[str, Any] = {"settings": settings, "cameras": list(roles), "video_fps": fps,
                                     "status": "recording"}  # fmt: skip
        self._write_meta()
        self.video = VideoRecorder(self.prefix.with_suffix(".mp4"), fps, roles, writer_factory=writer_factory)
        self.ticks: dict[str, list] = {name: [] for name in ("wall_time", "observation_time_s", "state",
                                                             "video_frame_index", "episode")}  # fmt: skip
        self.current: dict[str, Any] | None = None
        self.finished: list[dict[str, Any]] = []
        self._motions: dict[str, dict[str, Any]] = {}
        self.review_process: subprocess.Popen | None = None

    def _write_meta(self) -> None:
        _write_atomically(str(self.prefix.with_suffix(".json")), json.dumps(self.meta, indent=2, default=_json_default))

    def tick(self, observation: _robot.Observation, eef_state: at.Float[np.ndarray, 16], wall_s: float) -> None:
        self.ticks["wall_time"].append(wall_s)
        self.ticks["observation_time_s"].append(observation.time_s)
        self.ticks["state"].append(np.asarray(eef_state, np.float32))
        self.ticks["video_frame_index"].append(self.video.record(observation.images_rgb))
        self.ticks["episode"].append(-1 if self.current is None else self.current["index"])

    def episode_dir(self, index: int) -> pathlib.Path:
        return self.directory / "episodes" / f"episode_{index:03d}"

    def start(self, index: int, info: dict[str, Any], wall_s: float) -> None:
        if self.current is not None:
            raise RuntimeError(f"Episode {index} started while episode {self.current['index']} runs.")
        self.episode_dir(index).mkdir(parents=True, exist_ok=False)
        self.current = {"index": index, "task": info.get("instruction"), "settings": info.get("planner"),
                        "planner": info.get("planner"), "effort": info.get("planner_effort"),
                        "rig": info.get("harness"), "start_tick": len(self.ticks["wall_time"]), "start_wall_s": wall_s,
                        "motion_s": 0.0}  # fmt: skip
        self._write_episode()

    def end(self, index: int, wall_s: float) -> None:
        if self.current is None or self.current["index"] != index:
            raise RuntimeError(f"Episode {index} ended but is not the running episode.")
        self.current.update(end_tick=max(len(self.ticks["wall_time"]) - 1, self.current["start_tick"]),
                            end_wall_s=wall_s)  # fmt: skip
        self._write_episode()
        self.finished.append(self.current)
        self.current = None

    def label(self, index: int, outcome: str) -> None:
        if outcome not in ASPIRE_OUTCOMES:
            raise ValueError(f"Episode outcomes are {', '.join(ASPIRE_OUTCOMES)}, not {outcome!r}.")
        if not any(data["index"] == index for data in self.finished):
            raise RuntimeError(f"Episode {index} has not ended, so it cannot be labelled.")
        (self.episode_dir(index) / "outcome.json").write_text(
            json.dumps({"outcome": outcome, "labelled_at": time.time()})
        )

    def motion_started(self, action_id: str, kind: str, wall_s: float) -> None:
        self._motions[action_id] = {"action_id": action_id, "kind": kind, "start_wall_s": wall_s,
                                    "episode": None if self.current is None else self.current["index"]}  # fmt: skip

    def motion_finished(self, action_id: str, executed_steps: int, wall_s: float) -> None:
        motion = self._motions.pop(action_id)
        episode = motion.pop("episode")
        motion.update(wall_s=wall_s, moved_s=wall_s - motion["start_wall_s"], executed_steps=executed_steps)
        if episode is None or self.current is None or self.current["index"] != episode:
            return
        with (self.episode_dir(episode) / "chunks.jsonl").open("a") as chunks:
            chunks.write(json.dumps(motion) + "\n")
        self.current["motion_s"] += motion["moved_s"]
        self._write_episode()

    def _write_episode(self) -> None:
        _write_atomically(str(self.episode_dir(self.current["index"]) / "episode.json"), json.dumps(self.current))

    def close(self, wall_s: float) -> None:
        """End a running episode, finish the video and write the ticks and the settings file, each step running even
        when an earlier one failed, then start rendering the episodes' review videos in a detached process
        (`review_process`), whose results replace each episode's "rendering" in the settings file."""
        if self.current is not None:
            self.end(self.current["index"], wall_s)
        self.meta["video"] = self.video.close()
        ticks = self.ticks
        jobs = []
        try:
            if not ticks["wall_time"]:
                raise RuntimeError("The session recorded no observation.")
            wall = np.asarray(ticks["wall_time"], np.float64)
            frames = np.asarray(ticks["video_frame_index"], np.int64)
            np.savez_compressed(f"{self.prefix}_ticks.npz", tick=np.arange(len(wall)), wall_time=wall,
                                state=np.stack(ticks["state"]),
                                observation_time_s=np.asarray(ticks["observation_time_s"], np.float64),
                                video_frame_index=frames, episode=np.asarray(ticks["episode"], np.int16))  # fmt: skip
            # A dropped frame (-1) shows the frame before it.
            frames = np.maximum(np.maximum.accumulate(frames), 0)
            for data in self.finished:
                first, last = data["start_tick"], data["end_tick"] + 1
                jobs.append({"episode": data["index"], "episode_dir": str(self.episode_dir(data["index"])),
                             "first_tick": first, "last_tick": last,
                             "frame_end": int(frames[last]) if last < len(frames) else self.video.written})  # fmt: skip
            self.meta.update(episodes={str(job["episode"]): {"review": "rendering"} for job in jobs},
                             observations=len(wall), start_wall_s=float(wall[0]), end_wall_s=float(wall[-1]),
                             max_observation_gap_s=float(np.diff(wall).max(initial=0)))  # fmt: skip
        except Exception as error:
            logger.exception("Could not finish the ASPIRE recording in %s.", self.directory)
            self.meta["finalization_error"] = str(error)
            jobs = []
        self.meta["status"] = "partial" if "finalization_error" in self.meta else "complete"
        self._write_meta()
        if jobs:
            self.review_process = _start_aspire_reviews(self.prefix, jobs)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Render an episode's review video from a rig client recording.")
    parser.add_argument("out_dir", type=pathlib.Path, help="The trial's out dir (holding rollout_<stamp>*).")
    parser.add_argument("stamp")
    parser.add_argument("episode", type=int)
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--futures-timeout-s", type=float, default=180.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(
        render_review_video(
            args.out_dir,
            args.stamp,
            args.episode,
            speed=args.speed,
            out_path=args.out,
            futures_timeout_s=args.futures_timeout_s,
        )
    )
    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[2] == "--aspire-reviews":
        aspire_reviews(pathlib.Path(sys.argv[1]))
    else:
        raise SystemExit(main())
