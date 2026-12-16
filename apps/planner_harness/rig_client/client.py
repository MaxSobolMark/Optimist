"""The rig client: drives any two-armed robot (a `robot.Robot` adapter) under the planner harness.

    python -m apps.planner_harness.rig_client.client live --robot my_rig:make_robot    (the launcher starts this)
    python -m apps.planner_harness.rig_client.client check --robot my_rig:make_robot --server-address HOST:PORT
    python -m apps.planner_harness.rig_client.client reset --robot my_rig:make_robot
    python -m apps.planner_harness.rig_client.client setup --robot my_rig:make_robot      (the console's Setup page)

`setup` runs the setup checks, then streams the cameras and arms to the console's Setup page and runs its arm test
(`preflight/setup_mode.py`). `check` needs no launcher: it reads 1.5 s of observations, builds one request and asks the
server for candidates, printing what it sent and got back, with no motion, which is the first thing to run on a new
rig. `live` runs episodes with the planner; its console (the terminal, or the eval console's pipe) speaks the
"episodes" protocol:

- between episodes: Enter starts one (homing the arms first when `--home-before-start` asks for a home and none was
  done since the last episode), `task TEXT` sets the task, `r` homes the arms, `rest` puts them down in the
  robot's parking pose (for robots that have one), `q` ends the trial (after putting the arms down, with
  `--rest-at-end`);
- in an episode: `p` pauses (Enter resumes), `q` ends it, `task TEXT` switches the planner's task now;
- anywhere: `set NAME VALUE` (server, n, chunks here; planner, effort, checker, until, failcheck,
  showchecks, nowonly, steps on the planner side) and `settings`;
- after each episode, "Episode outcome:" takes s (success), f (failure) or Enter (unlabelled).

The client owns the control loop. Every tick it reads the robot's newest observation, pushes it to the request history
and commands one target sampled from the running plan on its own clock. When a plan has run out and the arms have
settled (and a camera frame from after its last target is in), a request goes out on a worker thread while the arms
hold: the planner decides a Now/Next text from the current views (or a PolicyUntil loop repeats one after its checks),
the client builds the server's request (a composite of the three cropped views, 16 history composites over 1.5 s, and
the arms' gripper poses with the state history the server's contract asks for: a joint robot's joints by forward
kinematics of the rig's arms, or the poses the robot reports, see `state_bridge.py`), the server generates N
candidate chunks, the one with the highest value is chosen, and its first `--actions-per-chunk` actions become the
next plan once they pass the safety checks. A rejected chunk is asked for again, up to `--rejected-chunk-retries` in a
row, before the episode pauses. Everything is recorded as `recording.py` describes.
"""

import argparse
import concurrent.futures
import contextlib
import dataclasses
import functools
import importlib
import itertools
import json
import logging
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time

import numpy as np

from apps.planner_harness import config as _config
from apps.planner_harness.rig_client import dream as _dream
from apps.planner_harness.rig_client import history as _history
from apps.planner_harness.rig_client import link as _link
from apps.planner_harness.rig_client import pacing as _pacing
from apps.planner_harness.rig_client import policy as _policy
from apps.planner_harness.rig_client import recording as _recording
from apps.planner_harness.rig_client import robot as _robot
from apps.planner_harness.rig_client import state_bridge as _bridge
from optimist.policies import latent_prompt_controller as _planner_text
from optimist.policies import yam_policy
from optimist_core import prompt_style
from optimist_core import video_observation
from optimist_core import yam_inputs

logger = logging.getLogger(__name__)

PLANNER_SETTINGS = ("planner", "effort", "checker", "until", "failcheck", "showchecks", "nowonly", "steps")
# A tick that took longer than this stalled (a long console line, a slow observe): the running plan's clock is shifted
# by the stall so the plan resumes where it paused instead of jumping ahead.
STALL_THRESHOLD_S = 0.2
# Additional time a ready request may yield to a video decode on the same policy server.
FUTURES_WAIT_S = 2.0
# How fast the arms may still move and count as settled, per state space, when --settle-speed is not given: rad/s of
# the fastest arm joint, m/s of the faster gripper.
DEFAULT_SETTLE_SPEEDS = {"joints": 0.05, "bimanual_eef": 0.02}
STALE_REJECTION = "stale: superseded by operator input"


# =============================================================================
# Operator console


class LineConsole:
    """Operator lines from stdin on a daemon thread. `interrupt` is set the moment a `p` or `q` line arrives (the
    setup mode's arm test stops on it); the line itself still queues. End of input queues a `q`."""

    def __init__(self, stream=None) -> None:
        self._lines: queue.Queue[str] = queue.Queue()
        self.interrupt = threading.Event()
        self._stream = stream or sys.stdin
        threading.Thread(target=self._read, name="console", daemon=True).start()

    def _read(self) -> None:
        for raw in self._stream:
            line = raw.strip()
            self._lines.put(line)
            if line in ("p", "q"):
                self.interrupt.set()
        self._lines.put("q")
        self.interrupt.set()

    def poll(self) -> str | None:
        try:
            return self._lines.get_nowait()
        except queue.Empty:
            return None

    def wait(self, prompt: str = "") -> str:
        if prompt:
            print(prompt, end="", flush=True)
        return self._lines.get()

    def discard_pending(self) -> list[str]:
        """Drop and return every line typed so far (keys pressed while the arms homed must not act afterwards)."""
        dropped = []
        while (line := self.poll()) is not None:
            dropped.append(line)
        return dropped


# =============================================================================
# Server contract and request


def state_history_contract(metadata: dict) -> tuple[float, ...] | None:
    """The lags (seconds before now, oldest first) of the state history the server's experts read; None for a server
    whose experts read no history."""
    served = yam_policy.expert_history_from_server_metadata(metadata)
    if served.action_steps:
        raise ValueError("The server reads an action history; this client sends states only.")
    if served.state_row_seconds is None:
        return None
    (segment,) = metadata["expert_history_contract"]["segments"]
    if segment["row_order"] != "oldest_first" or served.state_sampler != "nearest":
        raise ValueError(f"Unsupported state history layout: {segment}")
    return served.state_row_seconds


# The training windows' scales (top, left wrist, right wrist), which `crop_layout` reports even when crops are off.
TRAINING_CROP_SCALES = (0.65, 0.95, 0.95)


@dataclasses.dataclass(frozen=True)
class RequestFormat:
    """What the served model's requests look like; must match what it trained on."""

    composite_size: tuple[int, int] = (192, 768)
    tile_layout: str = "row"
    camera_crop_scales: tuple[float, float, float] | None = TRAINING_CROP_SCALES
    source_frame_size: tuple[int, int] | None = yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE
    history_frames: int = _history.DEFAULT_HISTORY_FRAMES
    history_seconds: float = _history.DEFAULT_HISTORY_SECONDS
    # The rig's own crop windows (role -> fractions [left, top, width, height], the console's Setup page places them),
    # used instead of the training windows `camera_crop_scales` gives.
    camera_crop_windows: dict[str, tuple[float, float, float, float]] | None = None

    @property
    def crops(self) -> bool:
        return self.camera_crop_scales is not None or self.camera_crop_windows is not None

    @property
    def history_offsets_s(self) -> list[float]:
        return _history.history_offsets_s(self.history_seconds, self.history_frames)


def request_format_from(args: argparse.Namespace) -> RequestFormat:
    """The request format of the client's arguments, with the rig's crop windows (HARNESS_CAMERA_CROPS) if set."""
    windows = json.loads(os.environ.get("HARNESS_CAMERA_CROPS") or "null")
    return RequestFormat(
        composite_size=tuple(args.composite_size),
        tile_layout=args.tile_layout,
        camera_crop_scales=None if args.no_crops or windows else tuple(args.camera_crop_scales),
        source_frame_size=None if args.no_source_resize else tuple(args.source_frame_size),
        history_frames=args.history_frames,
        history_seconds=args.history_seconds,
        camera_crop_windows={role: tuple(window) for role, window in windows.items()} if windows else None,
    )


def crop_layout(request_format: RequestFormat, geometry: str | None,
                frame_shapes: dict[str, tuple[int, int]]) -> dict[str, dict] | None:  # fmt: skip
    """Each camera's crop as the console shows it: its tile (height, width), the width / height ratio a window must
    have in fractions of the frame, the training window, and the window in use (None: the whole frame). None for a
    server whose model takes uncropped cameras."""
    if geometry is None:
        return None
    tiles = video_observation.camera_tile_shapes(*request_format.composite_size, request_format.tile_layout)
    layout = {}
    for index, (role, tile) in enumerate(zip(_robot.CAMERA_ROLES, tiles, strict=True)):
        working = request_format.source_frame_size or frame_shapes[role]
        scales = request_format.camera_crop_scales or TRAINING_CROP_SCALES
        training = video_observation.mean_camera_crop_fractions(
            working, tile, scales[index], bottom_biased=role != "top", geometry=geometry
        )
        if request_format.camera_crop_windows is not None:
            window = request_format.camera_crop_windows[role]
        else:
            window = training if request_format.camera_crop_scales is not None else None
        layout[role] = {
            "tile": list(tile),
            "aspect": video_observation.crop_window_aspect(working, tile, geometry),
            "training": [round(value, 5) for value in training],
            "window": None if window is None else [round(float(value), 5) for value in window],
        }
    return layout


def planner_views(images_rgb: dict[str, np.ndarray], layout: dict[str, dict] | None) -> list[np.ndarray]:
    """What the planner and the checker see of each camera (top, left wrist, right wrist): the policy's crop window at
    the camera's own resolution, or the whole frame for a server whose model takes uncropped cameras."""
    views = []
    for role in _robot.CAMERA_ROLES:
        window = None if layout is None else layout[role]["window"]
        frame = images_rgb[role]
        views.append(frame if window is None else video_observation.crop_frame_to_window(frame, tuple(window)))
    return views


class RoleMappedRobot:
    """A robot whose cameras are relabelled: `roles` maps each role to the camera the adapter reports under another
    (the console's Setup page sets it when the adapter's labels are wrong)."""

    def __init__(self, robot: _robot.Robot, roles: dict[str, str]) -> None:
        if sorted(roles) != sorted(_robot.CAMERA_ROLES) or sorted(roles.values()) != sorted(_robot.CAMERA_ROLES):
            raise ValueError(f"Camera roles must map {_robot.CAMERA_ROLES} onto each other, got {roles}.")
        self._robot, self._roles = robot, dict(roles)

    def observe(self) -> _robot.Observation:
        observation = self._robot.observe()
        images = {name: image for name, image in observation.images_rgb.items() if name not in self._roles}
        images.update({role: observation.images_rgb[source] for role, source in self._roles.items()})
        return _robot.Observation(time_s=observation.time_s, images_rgb=images, state=observation.state)

    def __getattr__(self, name: str):
        return getattr(self._robot, name)


class Server:
    """A connected policy server with what its metadata says: the bridge to its state space and its history."""

    def __init__(self, name: str, address: str, robot: _robot.Robot, *, arms: _config.RigArms | None,
                 request_format: RequestFormat, max_joint_step: float = _bridge.DEFAULT_MAX_JOINT_STEP,
                 max_gripper_step: float = _bridge.DEFAULT_MAX_GRIPPER_STEP, request_frames: str = "raw",
                 end_to_end: bool = False) -> None:  # fmt: skip
        self.name, self.address = name, address
        # An end-to-end server reads the episode's task as its only instruction: no planner or checker runs for it.
        self.end_to_end = end_to_end
        self.connection = _policy.PolicyServer(address, request_frames=request_frames)
        metadata = self.connection.metadata
        # A Dream-1 bridge reads the task prompt, its own frame window and the arms' state (`RequestWorker._run_dream`):
        # their joints when it runs Dream natively on these arms, else their gripper poses (`dream.embodiment`).
        self.arms = arms
        self.dream = _dream.is_dream(metadata)
        self.dream_embodiment: str | None = None
        # A server that executes asynchronously (`pacing.py`) is asked for its next chunk while the current one runs.
        execution = _pacing.AsyncExecution.from_metadata(metadata)
        self.pacer = None if execution is None else _pacing.Pacer(execution)
        if self.dream:
            self.lags, self.crop_geometry = None, None
            self.dream_embodiment = _dream.embodiment(metadata, robot.state_space, None if arms is None else arms.name)
            if robot.state_space == "joints":
                if arms is None:
                    raise ValueError("A robot taking joint targets needs the rig file's arms (or --arms).")
                self.bridge = _bridge.JointBridge(_bridge.bimanual_arms(arms), joint_actions=self.dream_native,
                                                  max_joint_step=max_joint_step, max_gripper_step=max_gripper_step)  # fmt: skip
            else:
                self.bridge = _bridge.EefBridge()
            return
        published = metadata.get("prompt_style")
        if published != dict(prompt_style.NOW_NEXT_FLORA_V2.published):
            raise ValueError(f"Server {name} does not read Now/Next prompts (its prompt_style is {published!r}).")
        self.lags = state_history_contract(metadata)
        if self.lags is not None and max(self.lags) > request_format.history_seconds + 1e-9:
            raise ValueError(f"Server {name}'s state history reaches {max(self.lags)} s back, past the client's "
                             f"{request_format.history_seconds} s history.")  # fmt: skip
        self.crop_geometry = video_observation.camera_crop_geometry_from_server_metadata(
            metadata, crops_requested=request_format.crops
        )
        self.bridge = _bridge.make_bridge(robot.state_space, metadata, arms, max_joint_step=max_joint_step,
                                          max_gripper_step=max_gripper_step)  # fmt: skip

    @property
    def dream_native(self) -> bool:
        """Whether this Dream-1 bridge runs Dream natively on these arms, on their own joints."""
        return self.dream_embodiment not in (None, _dream.OTHER_EMBODIMENT)

    @property
    def starts_at_rest(self) -> bool:
        """Whether its episodes start from the arms' rest with the grippers open rather than the rig's home: Dream-1
        on its own arms, as Dream's station starts every run from a YAM's joint zeros, grippers open."""
        return self.dream_native

    def dream_request(self, frames: list[dict[str, np.ndarray]], frame_times_s: list[float], state: np.ndarray,
                      commanded: np.ndarray, prompt: str, episode: str, shift_m: np.ndarray) -> dict:  # fmt: skip
        """A Dream request (`dream.request`) in this server's embodiment: natively the measured joints `state` and the
        target last `commanded`, else the gripper poses shifted into Dream's YAM world by `shift_m`."""
        dream_commanded = None
        if self.dream_native:
            arms = self.bridge.arms
            dream_state, dream_commanded = _dream.native_state(state, arms), _dream.native_commanded(commanded, arms)
        else:
            dream_state = _dream.pose_state(self.bridge.unified_state(state), shift_m)
        return _dream.request(frames, frame_times_s, dream_state, prompt, episode, self.dream_embodiment,
                              dream_commanded)  # fmt: skip

    def dream_chunk(self, reply: dict, state: np.ndarray, shift_m: np.ndarray) -> _bridge.DecodedChunk:
        """A Dream reply's rows as the robot's targets at Dream's 20 Hz, checked from the measured `state` like any
        chunk: joint rows as they are, natively, else gripper poses through the bridge."""
        if self.dream_native:
            # As Dream's station keeps its commands inside the joint limits: Dream's rows press past them (a docked
            # YAM has two joints per arm on their lower limit, 0 rad, and Dream pushes them a few hundredths further),
            # and the arms stop at the limit anyway, so the rows are held to it rather than the chunk refused.
            rows = self.bridge.arms.hold_to_limits(_dream.native_plan(reply, self.bridge.arms))
            return self.bridge.decode(rows, state)
        return self.bridge.decode_states(_dream.pose_plan(reply, shift_m), state)


@dataclasses.dataclass(frozen=True)
class HistoryInputs:
    """What a request carries of the past, read off the history at one history time: the frames nearest each of the
    request format's offsets (oldest first) with their capture times, and the states at the server's lags with the
    lags that reach before the episode's first sample (both None for a server that reads no state history).
    `reduced_frames` are the same frames reduced to the policy's source frame size as they arrived, for a history
    that reduces its frames (`History.reduced_frames_at`), else None."""

    frames: list[dict[str, np.ndarray]]
    capture_times_s: list[float]
    states: np.ndarray | None
    states_are_pad: np.ndarray | None
    reduced_frames: list[dict[str, concurrent.futures.Future[np.ndarray]]] | None = None


def history_inputs(history: _history.History, history_time: float, current: _robot.Observation, server: Server,
                   request_format: RequestFormat) -> HistoryInputs | None:  # fmt: skip
    """The history a request sent at `history_time` carries, or None while the history does not reach back far
    enough."""
    offsets = request_format.history_offsets_s
    if server.dream:
        # Dream reads its own window (`RigClient._submit`); these frames are only the recording's, so none is waited for.
        frames, capture_times = history.frames_at(history_time, offsets, clamp_to_start=True)
        return HistoryInputs(frames, capture_times, None, None, None)
    if not history.covers(history_time, offsets):
        return None
    frames, capture_times = history.frames_at(history_time, offsets)
    reduced = history.reduced_frames_at(history_time, offsets) if history.reduces_frames else None
    states = states_are_pad = None
    if server.lags is not None:
        states, states_are_pad = history.states_at_lags(history_time, server.lags, current.state)
    return HistoryInputs(frames, capture_times, states, states_are_pad, reduced)


# Threads that reduce camera frames to the policy's source frame size. The cameras send 1920x1080 frames and a request
# carries 51 of them (the current frame and 16 history frames per camera), half a second's work one after another.
# PIL releases the GIL while it resamples, so they shrink in parallel, with the same pixels. The history's frames are
# reduced as the control loop pushes them, which it does only while the arms move or settle, so a request finds them
# done and reduces only its 3 current frames, beside the planner side's turn when it stages its observation. A burst
# of all 51 beside that turn starved the check's own work of the GIL (measured on the YAM rig: the check request left
# the client 0.5 s later).
RESIZE_WORKERS = 8


def reduce_request_frames(current: _robot.Observation, past: HistoryInputs, size: tuple[int, int] | None,
                          pool: concurrent.futures.Executor) -> tuple[_robot.Observation, HistoryInputs]:  # fmt: skip
    """`current` and `past` with every camera frame reduced to `size` (height, width) as `build_request` reduces them
    (`yam_inputs.resize_frame`), on `pool`; unchanged for a request format with no source frame size. History frames
    the history already reduced as they arrived (`past.reduced_frames`) are taken from it."""
    if size is None:
        return current, past
    reduce = functools.partial(pool.submit, yam_inputs.resize_frame, height=size[0], width=size[1])
    current_futures = {role: reduce(frame) for role, frame in current.images_rgb.items()}
    past_futures = past.reduced_frames
    if past_futures is None:
        past_futures = [{role: reduce(frame) for role, frame in frames.items()} for frames in past.frames]
    return (dataclasses.replace(current, images_rgb={role: future.result() for role, future in current_futures.items()}),
            dataclasses.replace(past, frames=[{role: future.result() for role, future in futures.items()}
                                              for futures in past_futures], reduced_frames=None))  # fmt: skip


# The request key `yam_policy.build_composited_observation` puts the prompt under: all a staged request adds.
PROMPT_KEY = "prompt"


def build_request(server: Server, current: _robot.Observation, past: HistoryInputs, prompt: str | None,
                  request_format: RequestFormat) -> dict:  # fmt: skip
    """The policy request for `current` and `past` (reduced frames) with `prompt`; without one (None), the request's
    observation alone, which a staging server takes ahead of the prompt (`stage_observation`)."""
    rows = server.bridge.request_state(np.concatenate([past.states, current.state[None]])
                                       if past.states is not None else current.state)  # fmt: skip
    history_images = {role: np.stack([frames[role] for frames in past.frames]) for role in _robot.CAMERA_ROLES}
    request = yam_policy.build_composited_observation(
        current.images_rgb,
        rows[-1],
        prompt,
        composite_size=request_format.composite_size,
        source_frame_size=request_format.source_frame_size,
        tile_layout=request_format.tile_layout,
        camera_crop_scales=request_format.camera_crop_scales,
        camera_crop_geometry=server.crop_geometry,
        camera_crop_windows=request_format.camera_crop_windows,
        history_images_rgb=history_images,
        state_history_poses=None if past.states is None else rows[:-1],
        state_history_lag_seconds=server.lags,
        state_history_is_pad=past.states_are_pad,
    )
    if prompt is None:
        del request[PROMPT_KEY]
    return {**request, **server.bridge.request_fields(current.state)}


def stage_observation(server: Server, current: _robot.Observation, past: HistoryInputs,
                      request_format: RequestFormat, pool: concurrent.futures.Executor
                      ) -> tuple[tuple[_robot.Observation, HistoryInputs], str]:  # fmt: skip
    """Reduce a request's frames, build its observation and send it to `server` ahead of the prompt
    (`PolicyServer.stage`); returns the reduced frames and the staged observation's id."""
    reduced = reduce_request_frames(current, past, request_format.source_frame_size, pool)
    return reduced, server.connection.stage(build_request(server, *reduced, None, request_format))


def start_pose_from_env() -> np.ndarray | None:
    """Where every episode starts, as the launcher passes the Setup page's start pose (HARNESS_START_POSE); none: the
    adapter's own home."""
    spec = os.environ.get("HARNESS_START_POSE")
    return None if not spec else np.asarray(json.loads(spec), dtype=np.float32)


def start_pose_problem(robot: _robot.Robot, server: "Server", pose: np.ndarray) -> str | None:
    """Why the arms cannot start an episode at `pose`, or None: the robot must be able to move there (`move_to`) and
    the pose must be one of its states the arms' checks pass (joint limits, unit quaternions)."""
    if not hasattr(robot, "move_to"):
        return f"the {robot.name}'s adapter cannot move to a start pose (it offers no move_to())"
    expected = _bridge.state_dim(robot.state_space, server.arms)
    if pose.shape != (expected,):
        return f"a start pose for this robot has {expected} numbers ({robot.state_space}), got {pose.shape[0]}"
    return server.bridge.check(pose[None], np.ones((1, 2), dtype=bool), pose)


def go_to_start(robot: _robot.Robot, pose: np.ndarray | None) -> None:
    """Move the arms to where episodes start: the Setup page's start pose, else the adapter's own home."""
    if pose is None:
        robot.home()
    else:
        robot.move_to(pose)


def rig_arms(args: argparse.Namespace) -> _config.RigArms | None:
    """The rig's arms: --arms (a JSON file holding a rig file's `arms`), else the launcher's HARNESS_ARMS (the rig
    file's), else none."""
    if args.arms is not None:
        return _config.RigArms.from_json(json.loads(pathlib.Path(args.arms).expanduser().read_text()))
    spec = os.environ.get("HARNESS_ARMS")
    return _config.RigArms.from_json(json.loads(spec)) if spec else None


def arm_states(unified_state: np.ndarray) -> list[_planner_text.ArmState]:
    """Both arms' gripper positions and openings (unified 16D state), for the planner's readout."""
    state = np.asarray(unified_state, dtype=np.float64)
    return [
        _planner_text.ArmState("left arm", tuple(state[0:3]), float(np.clip(state[14], 0, 1))),
        _planner_text.ArmState("right arm", tuple(state[3:6]), float(np.clip(state[15], 0, 1))),
    ]


# =============================================================================
# Requests, off the control loop


@dataclasses.dataclass
class Plan:
    """Targets the control loop is following, `1 / rate_hz` apart from `start_s` (time.monotonic) on: the policy's
    action rate, or Dream-1's 20 Hz rows. A chunk that took over from a running one past its first rows
    (`pacing.rows_to_skip`) starts before it took over (`install_s`; None: at its start)."""

    plan_id: int
    targets: np.ndarray
    start_s: float
    duration_s: float
    rate_hz: float
    install_s: float | None = None
    # Whether the planner side has heard how the chunk ended (sweeps are not the planner's, so they never report).
    reported: bool = False
    # Where the wait before this chunk went (`chunk_latency`), for a chunk that followed another in its episode.
    latency: dict[str, float] | None = None

    @property
    def took_over_s(self) -> float:
        return self.start_s if self.install_s is None else self.install_s


@dataclasses.dataclass(frozen=True)
class RequestInputs:
    record: _recording.RequestRecord
    server: Server
    current: _robot.Observation
    past: HistoryInputs
    episode_time_s: float
    num_candidates: int
    # Capture the task with this request's frames and session, before the operator can switch tasks.
    task: str
    # The target the arms were last commanded as the request went out.
    commanded: np.ndarray | None = None
    # A Dream-1 request's frames (`dream.frame_offsets_s`), their times in the episode and its session key.
    dream_frames: list[dict[str, np.ndarray]] | None = None
    dream_frame_times_s: list[float] | None = None
    dream_episode: str | None = None


@dataclasses.dataclass
class RequestResult:
    record: _recording.RequestRecord
    chunk: _bridge.DecodedChunk | None = None
    # The chunk's targets per second.
    rate_hz: float | None = None
    episode_finished: bool = False
    superseded: bool = False


def _log_policy_view(link, views: dict[str, np.ndarray], prompt: str) -> None:
    try:
        link.record_policy_view(views, prompt)
    except Exception as error:  # the console's copy of the views must never fail the request
        logger.warning("Could not log the policy's views for the console: %s", error)


class RequestWorker:
    """Runs one request at a time on a thread: the planner's decision, the policy's best of N and the chunk's decode.

    The control loop submits when a request is due and takes the result at a later tick; meanwhile the arms hold.
    """

    def __init__(self, client: "RigClient") -> None:
        self._client = client
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._result: RequestResult | None = None
        self._previous_arms: list[_planner_text.ArmState] | None = None
        # One thread, so a request's staging never overlaps an earlier one's on the same connection.
        self._stage_executor = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="stage")

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._thread is not None and self._result is None

    @property
    def can_submit(self) -> bool:
        """A finished request still occupies the worker until the control loop takes its result."""
        with self._lock:
            return self._thread is None

    def submit(self, inputs: RequestInputs) -> None:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("A request is still out.")
            self._thread = threading.Thread(target=self._run, args=(inputs,), name="request", daemon=True)
            self._thread.start()

    def take(self) -> RequestResult | None:
        with self._lock:
            result, self._result = self._result, None
            if result is not None:
                self._thread = None
            return result

    def join(self, timeout_s: float) -> RequestResult | None:
        """Wait up to `timeout_s` for the request out, if any, and take its result."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_s)
        return self.take()

    def start_episode(self) -> None:
        self._previous_arms = None

    def _run(self, inputs: RequestInputs) -> None:
        client, record, current = self._client, inputs.record, inputs.current
        result = RequestResult(record)
        started = time.monotonic()
        size = client.request_format.source_frame_size
        reduced: tuple[_robot.Observation, HistoryInputs] | None = None

        try:
            server = inputs.server
            if server.dream:
                self._run_dream(inputs, result)
                return
            shapes = {role: current.images_rgb[role].shape[:2] for role in _robot.CAMERA_ROLES}
            layout = crop_layout(client.request_format, server.crop_geometry, shapes)
            client.link.views_cropped = layout is not None and any(entry["window"] for entry in layout.values())
            # The observation travels while the planner side decides on the prompt: it is all of the request but the
            # prompt, and the bulk of its bytes.
            staging = None
            if server.connection.stages_observations:
                staging = self._stage_executor.submit(stage_observation, server, current, inputs.past,
                                                      client.request_format, client.resize_pool)  # fmt: skip
            frames = planner_views(current.images_rgb, layout)
            if server.end_to_end:
                plan = client.link.task_plan(inputs.episode_time_s)
                # With no planner turn to show them, the console shows the frames the policy gets.
                views = dict(zip(_robot.CAMERA_ROLES, frames, strict=True))
                self._stage_executor.submit(_log_policy_view, client.link, views, plan.prompt)
            else:
                arms = arm_states(record.obs_state_unified)
                motion = (
                    None if self._previous_arms is None else _planner_text.motion_summary(self._previous_arms, arms)
                )
                plan = client.link.observe(inputs.episode_time_s, frames, motion=motion, arms=arms)
                self._previous_arms = arms
            client.link.record_frame(inputs.episode_time_s, frames[0])
            active = client.link.active
            record.now, record.next_step, record.prompt = plan.now, plan.next_step, plan.prompt
            record.until = None if active is None else active.reply["until"]
            record.until_completed = None if active is None else active.completed
            record.planner_s = time.monotonic() - started
            record.checker_s, record.decide_s = (
                client.link.last_timing["checker_s"],
                client.link.last_timing["decide_s"],
            )

            # With staging, the build is the wait for the staged observation beyond the planner side's turn.
            build_started = time.monotonic()
            stage_id = None
            if staging is None:
                reduced = reduce_request_frames(current, inputs.past, size, client.resize_pool)
                request = build_request(server, *reduced, plan.prompt, client.request_format)
            else:
                reduced, stage_id = staging.result()
                request = {PROMPT_KEY: plan.prompt}
            record.build_s = time.monotonic() - build_started
            policy_started = time.monotonic()
            choice = server.connection.generate_and_choose(request, inputs.num_candidates, staged=stage_id)
            candidates, chosen, actions = choice.candidates, choice.index, choice.actions
            if not np.isfinite(actions).all():
                raise ValueError("The chosen chunk's actions are not finite.")
            record.policy_s = time.monotonic() - policy_started
            record.policy_timing = choice.policy_timing
            record.request_frames = server.connection.request_frames
            client.recorder.candidates.add(record.request_id, candidates, chosen, plan.prompt, server.connection)
            record.num_candidates = len(candidates.actions)
            record.candidate_values = None if candidates.values is None else candidates.values.tolist()
            record.chosen_index, record.session_id = chosen, candidates.session_id
            record.actions = actions
            decode_started = time.monotonic()
            result.chunk = server.bridge.decode(actions[: client.args.actions_per_chunk], current.state)
            record.decode_s = time.monotonic() - decode_started
            result.rate_hz = record.target_rate_hz = client.args.action_rate_hz
            record.targets, record.converged = result.chunk.targets, result.chunk.converged
        except _link.EpisodeFinishedError:
            result.episode_finished = True
            record.error = "the planner ended the episode"
        except _link.SupersededError as error:
            result.superseded = True
            record.error = f"superseded: {error}"
        except Exception as error:
            logger.exception("Request %d failed.", record.request_id)
            record.error = f"{type(error).__name__}: {error}"
        finally:
            record.client_elapsed_s = time.monotonic() - started
            with self._lock:
                self._result = result
            # The request's frames for the visualizer are written once the request is done (while its chunk runs), so
            # the writing never competes with a request in flight; a request that ended before its frames were reduced
            # (a Dream request, or the planner ended the episode) saves them as they came.
            reduced_current, reduced_past = reduced or (current, inputs.past)
            seen = [{role: frames[role] for role in _robot.CAMERA_ROLES}
                    for frames in [reduced_current.images_rgb, *reduced_past.frames]]  # fmt: skip
            client.recorder.save_frames(record.request_id, seen[0], seen[1:], size)

    def _run_dream(self, inputs: RequestInputs, result: RequestResult) -> None:
        """A Dream-1 request: the task prompt (no planner, checker or candidates), the frame window and the arms'
        state; its rows become a plan at Dream's 20 Hz, anchored on the observed state at time 0."""
        client, record, current, server = self._client, inputs.record, inputs.current, inputs.server
        record.now = record.prompt = inputs.task
        record.dream, record.planner_s = True, 0.0
        client.link.record_frame(inputs.episode_time_s, current.images_rgb["top"])
        # The console shows the frames Dream gets, at its size; logged beside the request, off its critical path.
        views = {role: _dream.resized(current.images_rgb[role]) for role in _robot.CAMERA_ROLES}
        self._stage_executor.submit(_log_policy_view, client.link, views, inputs.task)
        request = server.dream_request(inputs.dream_frames, inputs.dream_frame_times_s, current.state,
                                       inputs.commanded, inputs.task, inputs.dream_episode, client.dream_shift_m)  # fmt: skip
        policy_started = time.monotonic()
        reply = inputs.server.connection.infer(request)
        record.policy_s = time.monotonic() - policy_started
        timing = dict(reply.get("dream_timing") or {})
        timing.update({key: reply.get(key) for key in ("dream_mode", "dream_reset", "dream_frames_fed",
                                                        "dream_bridge_s")})  # fmt: skip
        record.policy_timing = timing
        record.session_id, record.num_candidates, record.chosen_index = reply.get("dream_session_id"), 1, 0
        result.chunk = server.dream_chunk(reply, current.state, client.dream_shift_m)
        result.rate_hz = record.target_rate_hz = _dream.ACTION_HZ
        record.targets, record.converged = result.chunk.targets, result.chunk.converged


# =============================================================================
# The trial


@dataclasses.dataclass
class RigSettings:
    server: str
    candidates: int
    chunks: int
    # Whether homing backs the arms off so that the next episode starts with the history sweep (`RigClient._home`).
    seed_history: bool = False

    def label(self) -> str:
        best_of = f"best of {self.candidates} by value" if self.candidates > 1 else "one candidate"
        seeding = "on" if self.seed_history else "off"
        return f"server {self.server}, {best_of}, PolicyUntil cap {self.chunks}, history seeding {seeding}"


class RigClient:
    """A live trial: the control loop, its episodes and their recording."""

    def __init__(self, args: argparse.Namespace, robot: _robot.Robot, console: LineConsole, *,
                 video_writer_factory=None) -> None:  # fmt: skip
        self.args = args
        self.robot = robot
        self.console = console
        self.request_format = request_format_from(args)
        # The rig file's servers by name (`config.Server` fields), as the launcher passes them.
        self.servers: dict[str, dict] = json.loads(os.environ.get("HARNESS_SERVERS", "{}"))
        self.settings = RigSettings(
            server=os.environ.get("HARNESS_SERVER") or args.server_address,
            candidates=int(os.environ.get("HARNESS_CANDIDATES", args.candidates)),
            chunks=int(os.environ.get("HARNESS_UNTIL_MAX_CHUNKS", "5")),
            # A launcher says whether to seed; a client run by hand seeds whenever it has a sweep.
            seed_history=os.environ.get("HARNESS_SEED_HISTORY", "1" if args.history_sweep_s > 0 else "0") == "1",
        )
        if self.settings.seed_history and args.history_sweep_s <= 0:
            raise ValueError("History seeding needs --history-sweep-s > 0, the sweep's duration.")
        self.out_dir = pathlib.Path(args.out_dir).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.arms = rig_arms(args)
        self.server = self._connect(self.settings.server)
        self.start_pose = start_pose_from_env()
        if self.start_pose is not None and (problem := start_pose_problem(robot, self.server, self.start_pose)):
            raise ValueError(f"The Setup page's start pose cannot be used: {problem}.")
        self._apply_speed_limits()
        self.settle_speed = args.settle_speed if args.settle_speed is not None else DEFAULT_SETTLE_SPEEDS[
            robot.state_space]  # fmt: skip
        if self.settle_speed <= 0:
            raise ValueError("--settle-speed must be positive: a request waits for the arms to stop after a plan.")
        if args.history_sweep_s > 0 and args.history_sweep_m <= 0:
            raise ValueError("--history-sweep-s needs --history-sweep-m > 0.")
        tokenizer = _load_tokenizer(args.tokenizer)
        self.link = _link.PlannerLink(self.out_dir, max_chunks=self.settings.chunks, tokenizer=tokenizer,
                                      rig_checker=os.environ.get("HARNESS_CHECKER", "") if os.environ.get(
                                          "HARNESS_RIG_CHECKER") == "1" else None,
                                      liquid_key_file=args.liquid_key_file)  # fmt: skip
        self.task = os.environ.get("HARNESS_TASK", args.task or "")
        self.stamp = time.strftime("%Y%m%dT%H%M%S")
        self.recorder = _recording.TrialRecorder(
            self.out_dir, self.stamp, state_dim=_bridge.state_dim(robot.state_space, self.arms),
            joint_actions=robot.state_space == "joints",
            roles=_robot.CAMERA_ROLES + tuple(getattr(robot, "extra_camera_roles", ())), video_fps=args.video_fps,
            fetch_futures=not args.no_fetch_futures,
            video_writer_factory=video_writer_factory or functools.partial(
                _recording.PlayableMp4Writer, crf=args.video_crf, preset=args.video_preset),
        )  # fmt: skip
        self.resize_pool = concurrent.futures.ThreadPoolExecutor(RESIZE_WORKERS, thread_name_prefix="resize")
        self.worker = RequestWorker(self)
        self.history = self._new_history()
        self.history_clock = 0.0
        # Where a Dream-1 request's frame times start (the history time the episode started at), its session key, and
        # the history time the session began: its window holds only frames from then on.
        self.dream_shift_m = np.asarray(args.dream_shift_m, dtype=np.float64)
        self.episode_history_start = 0.0
        self.dream_episode = ""
        self.dream_session_start = 0.0
        self.control_period_s = 1.0 / args.control_hz

        self.state = "idle"
        self.generation = 0
        self.episode_index = 0
        self.episode_dir: pathlib.Path | None = None
        self.episode_started_s = 0.0
        self.episode_meta: dict[str, object] = {}
        self.awaiting_outcome = False
        self.homed_since_episode = False
        self.sweep_due = False
        self.plan: Plan | None = None
        self.request_count = 0
        self.consecutive_rejections = 0
        self.consecutive_errors = 0
        self.commanded: np.ndarray | None = None
        # Settling: consecutive ticks the arms moved slower than the settle speed, and when the current wait began.
        self.slow_ticks = 0
        self.arms_slow = False
        self.settle_wait_start_s: float | None = None
        self.previous_observation: _robot.Observation | None = None
        self.plan_ran_last_tick = False
        # The time.monotonic time the last plan's last target was commanded: a request needs frames from after it.
        self.last_target_s: float | None = None
        # When the last chunk of this episode finished moving (time.monotonic), unless a pause or the episode's end
        # cut it: the start of the wait a chunk's `latency` divides up.
        self.previous_plan_end_s: float | None = None
        self.waiting_logged: str | None = None
        self._fetch_wait: tuple[int, str, float] | None = None
        # The server whose crops the planner side last recorded (for the console's pictures).
        self._crops_reported: str | None = None

    def _new_history(self) -> _history.History:
        """An empty history whose frames are reduced to the policy's source frame size as they arrive."""
        size = self.request_format.source_frame_size
        reduce_frame = None
        if size is not None:
            reduce_frame = functools.partial(self.resize_pool.submit, yam_inputs.resize_frame, height=size[0],
                                             width=size[1])  # fmt: skip
        return _history.History(max(self.args.history_seconds, _dream.HISTORY_SECONDS),
                                reduce_frame=reduce_frame)  # fmt: skip

    def _apply_speed_limits(self) -> None:
        """Lift the robot's own speed limits for Dream-1, which runs best with its rows followed as planned at 20 Hz,
        and keep them for every other server (robots without the `set_speed_limits` hook keep theirs)."""
        set_speed_limits = getattr(self.robot, "set_speed_limits", None)
        if set_speed_limits is not None:
            set_speed_limits(on=not self.server.dream)
            print(f"Robot speed limits {'off (Dream-1)' if self.server.dream else 'on'}.", flush=True)

    def _connect(self, name_or_address: str) -> Server:
        entry = self.servers.get(name_or_address, {"address": name_or_address})
        server = Server(name_or_address, entry["address"], self.robot, arms=self.arms,
                        request_format=self.request_format, max_joint_step=self.args.max_joint_step,
                        max_gripper_step=self.args.max_gripper_step,
                        request_frames=entry.get("request_frames", "raw"),
                        end_to_end=entry.get("end_to_end", False))  # fmt: skip
        if server.starts_at_rest and not (hasattr(self.robot, "rest") and hasattr(self.robot, "open_grippers")):
            raise ValueError(f"Server {name_or_address}'s episodes start from the arms' rest, and the {self.robot.name} "
                             "offers no rest() and open_grippers().")  # fmt: skip
        return server

    # ------------------------------------------------------------- settings

    def apply_setting(self, line: str) -> None:
        words = line.split()
        if words == ["settings"]:
            print(f"Rig: {self.settings.label()}", flush=True)
            print("Planner side: " + _link.forward_settings({})["settings"], flush=True)
            return
        if len(words) != 3:
            print("Use: set NAME VALUE, or settings", flush=True)
            return
        _, name, value = words
        changes = {name: value}
        try:
            if name == "server":
                previous, self.server = self.server, self._connect(value)
                if self.server.starts_at_rest != previous.starts_at_rest:
                    self.homed_since_episode = False
                self._apply_speed_limits()
                self.settings.server = value
                # A policy request can start before a separate "set n" arrives from the console.
                if value in self.servers and not self.servers[value].get("values"):
                    self.settings.candidates = 1
                    changes["n"] = "1"
                self._crops_reported = None
            elif name == "n":
                if not value.isdigit() or not 1 <= int(value) <= 16:
                    raise ValueError("set n takes 1 to 16 candidates")
                server = self.servers.get(self.settings.server)
                if int(value) > 1 and server is not None and not server.get("values"):
                    raise ValueError(f"Server {self.settings.server} returns no values and takes one plan")
                self.settings.candidates = int(value)
            elif name == "chunks":
                if not value.isdigit() or not 1 <= int(value) <= 50:
                    raise ValueError("set chunks takes 1 to 50")
                self.settings.chunks = self.link.max_chunks = int(value)
            elif name == "seed":
                if value not in ("on", "off"):
                    raise ValueError("set seed takes on or off")
                if value == "on" and self.args.history_sweep_s <= 0:
                    raise ValueError("this rig's client has no history sweep (--history-sweep-s)")
                self.settings.seed_history = value == "on"
                # A back-off already done for a sweep that is now off is not swept forward again.
                self.sweep_due = self.sweep_due and self.settings.seed_history
                print("History seeding takes effect at the next homing (r homes now).", flush=True)
            elif name in PLANNER_SETTINGS:
                reply = _link.forward_settings({name: value})
                if reply["errors"]:
                    raise ValueError("; ".join(reply["errors"]))
                if name == "until" and value == "off":
                    self.link.interrupt("PolicyUntil turned off")
                if name == "failcheck":
                    self.link.fail_checks = value == "on"
                if name == "checker":
                    self.link.set_checker(value)
                print("Planner side: " + reply["settings"], flush=True)
                return
            else:
                raise ValueError(f"unknown setting {name}")
        except Exception as error:
            print(f"Refused: {error}", flush=True)
            return
        _link.forward_settings(changes)
        print(f"Rig: {self.settings.label()} from the next request", flush=True)

    def _set_task(self, text: str, tick: int) -> None:
        text = " ".join(text.split())
        if not text:
            print("Type the task after `task`.", flush=True)
            return
        # The planner can cancel a decision, but a policy reply may already be in flight.
        if self.state != "idle" and (text != self.task or self.server.dream):
            self.generation += 1
        self.task = text
        self.link.set_task(text)
        _link.forward_settings({"task": text})
        print(f"Task: {text}", flush=True)
        if self.server.dream and self.state != "idle":
            # Dream also stops the running chunk and starts a fresh frame window for the new prompt.
            if self.plan is not None:
                self._cut_plan(tick)
            self._new_dream_session(f"{self.stamp}-{self.episode_index}-task{self.generation}")

    def _new_dream_session(self, key: str) -> None:
        self.dream_episode = key
        self.dream_session_start = self.history_clock

    def _set_instructions(self, encoded: str) -> None:
        """Give the planner side the operator's new standing instructions, sent as one JSON string so that they may
        span lines; an empty string clears them. The planner starts a fresh transcript on them at its next turn."""
        try:
            text = json.loads(encoded)
        except json.JSONDecodeError:
            text = None
        if not isinstance(text, str):
            print("Refused: send the instructions as one JSON string after `instructions`.", flush=True)
            return
        reply = _link.forward_settings({"instructions": text.strip()})
        if reply["errors"]:
            print(f"Refused: {'; '.join(reply['errors'])}", flush=True)
            return
        print(
            "Planner instructions " + ("updated" if text.strip() else "cleared") + " from the planner's next turn.",
            flush=True,
        )

    def _report_crops(self, current: _robot.Observation) -> None:
        """Tell the planner side where each camera's policy crop is, once per server, for the console's pictures."""
        if self._crops_reported == self.server.address:
            return
        shapes = {role: current.images_rgb[role].shape[:2] for role in _robot.CAMERA_ROLES}
        layout = crop_layout(self.request_format, self.server.crop_geometry, shapes)
        crops = None if layout is None else {role: entry["window"] for role, entry in layout.items()}
        tiles = None if layout is None else {role: entry["tile"] for role, entry in layout.items()}
        source = self.request_format.source_frame_size
        try:
            _link.decide({"kind": "rig_info", "policy_crops": crops, "policy_tiles": tiles,
                          "policy_source_frame_size": None if source is None else list(source)})  # fmt: skip
        except (OSError, RuntimeError) as error:
            print(f"Could not record the policy crops: {error}", flush=True)
        self._crops_reported = self.server.address

    # --------------------------------------------------------------- console

    def _handle(self, line: str, tick: int) -> bool:
        """One console line; returns True when the trial ends."""
        self.recorder.event(tick, input=line, state=self.state)
        if self.awaiting_outcome:
            self._label_outcome(line, tick)
            return False
        if line.startswith("task "):
            self._set_task(line[5:], tick)
        elif line.startswith("instructions "):
            self._set_instructions(line[len("instructions ") :])
        elif line.startswith("set ") or line == "settings":
            self.apply_setting(line)
        elif self.state == "idle":
            if line == "q":
                if self.args.rest_at_end and getattr(self.robot, "rest", None) is not None:
                    print("Resting...", flush=True)
                    self.recorder.event(tick, rest=True)
                    self.robot.rest()
                    print("At rest.", flush=True)
                return True
            if line in ("r", "reset"):
                self._home(tick)
            elif line == "rest":
                self._rest(tick)
            elif line == "":
                self._start_episode(tick)
            else:
                print(f"Unknown command {line!r}.", flush=True)
        elif line == "q":
            self._end_episode(tick, "operator ended the episode")
        elif self.state == "run" and line == "p":
            self._pause(tick, "the operator paused")
            print("Paused: Enter resumes, q ends the episode, task TEXT changes the task.", flush=True)
        elif self.state == "paused" and line == "":
            self.state = "run"
            self.generation += 1
            self.settle_wait_start_s = None
            print("Resumed.", flush=True)
        else:
            print(f"Unknown command {line!r} ({self.state}).", flush=True)
        return False

    def _idle_prompt(self) -> None:
        home = " (homes the arms first)" if self.args.home_before_start and not self.homed_since_episode else ""
        print(f"Press Enter to start episode {self.episode_index + 1}{home} (task: {self.task or 'none yet'}). "
              "task TEXT sets it, set NAME VALUE / settings, r homes the arms, q ends the trial.", flush=True)  # fmt: skip

    def _label_outcome(self, answer: str, tick: int) -> None:
        outcome = {"s": "success", "f": "failure"}.get(answer.lower(), "unlabelled")
        self.awaiting_outcome = False
        labelled_at = time.time()
        self.recorder.event(tick, outcome=outcome, episode=self.episode_index)
        # The console can inspect a labelled episode before the trial ends, with or without a review video.
        try:
            self.recorder.snapshot(self._trial_settings())
            saved = True
        except Exception:
            logger.exception("Could not snapshot the recording for episode %d.", self.episode_index)
            saved = False
        (self.episode_dir / "outcome.json").write_text(json.dumps({"outcome": outcome, "labelled_at": labelled_at}))
        print(f"Episode {self.episode_index}: {outcome}", flush=True)
        if saved and self.args.review_videos:
            self._render_review_video(self.episode_index)
        self._idle_prompt()

    # -------------------------------------------------------------- episodes

    def _home(self, tick: int) -> None:
        """Move the arms to where the server's episodes start: the rig's home, or the arms' rest with the grippers open
        (`Server.starts_at_rest`). With a history sweep, back them off along the grippers' approach so the next
        episode's sweep ends at the start pose. Keys typed meanwhile are dropped: a queued Enter must not start an
        episode before the operator has seen where the arms stopped."""
        self.recorder.event(tick, reset=True)
        if self.server.starts_at_rest:
            print(f"Homing to the arms' rest, where {self.settings.server} starts...", flush=True)
            self.robot.rest()
            self.robot.open_grippers()
        else:
            print("Homing..." if self.start_pose is None else "Moving to the start pose...", flush=True)
            go_to_start(self.robot, self.start_pose)
        self.sweep_due = False
        if self.settings.seed_history:
            state = self.robot.observe().state
            backoff = self.server.bridge.approach_sweep(state, -self.args.history_sweep_m, self._sweep_steps())
            if backoff.problem:
                print(f"Cannot back off for the history sweep ({backoff.problem}); the next episode starts without "
                      "one.", flush=True)  # fmt: skip
            else:
                _robot.follow_plan(self.robot, backoff.targets, self.args.action_rate_hz, threading.Event(),
                                   sample=self.server.bridge.sample, control_hz=self.args.control_hz)  # fmt: skip
                self.sweep_due = True
        for ignored in self.console.discard_pending():
            print(f"Ignored {ignored!r}: it was typed before homing finished.", flush=True)
            self.recorder.event(tick, ignored_during_reset=ignored)
        self.commanded = self.robot.observe().state.copy()
        self.plan = None
        # Frames from before homing must not reach a request.
        self.history = self._new_history()
        self.homed_since_episode = True
        print("Homed.", flush=True)
        self._idle_prompt()

    def _rest(self, tick: int) -> None:
        """Put the arms down in the robot's parking pose; the next episode's start homes them first. Keys typed
        meanwhile are dropped, as while homing."""
        rest = getattr(self.robot, "rest", None)
        if rest is None:
            print(f"The {self.robot.name} has no rest pose.", flush=True)
            return
        print("Resting...", flush=True)
        self.recorder.event(tick, rest=True)
        rest()
        for ignored in self.console.discard_pending():
            print(f"Ignored {ignored!r}: it was typed before the arms were down.", flush=True)
            self.recorder.event(tick, ignored_during_reset=ignored)
        self.commanded = self.robot.observe().state.copy()
        self.plan = None
        self.sweep_due = False
        self.history = self._new_history()
        self.homed_since_episode = False
        print("At rest.", flush=True)
        self._idle_prompt()

    def _render_review_video(self, episode: int) -> None:
        """Render the episode from the latest snapshot in a background process, logging to its review.log."""
        try:
            with (self.out_dir / "episodes" / f"episode_{episode:03d}" / "review.log").open("w") as review_log:
                subprocess.Popen(
                    [sys.executable, "-m", "apps.planner_harness.rig_client.recording", str(self.out_dir), self.stamp,
                     str(episode)],
                    stdout=review_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                )  # fmt: skip
        except Exception as error:
            print(f"Could not start the review video of episode {episode}: {error}", flush=True)

    def _sweep_steps(self) -> int:
        return round(self.args.history_sweep_s * self.args.action_rate_hz) + 1

    def _start_episode(self, tick: int) -> None:
        if not self.task:
            print("Set the task first: task TEXT", flush=True)
            return
        if self.args.home_before_start and not self.homed_since_episode:
            self._home(tick)
        sweep = None
        if self.sweep_due:
            state = self.robot.observe().state
            sweep = self.server.bridge.approach_sweep(state, self.args.history_sweep_m, self._sweep_steps())
            if sweep.problem:
                print(f"The history sweep is unsafe ({sweep.problem}); not starting. Home again: r", flush=True)
                self.recorder.event(tick, rejected=sweep.problem, request_id=_recording.HISTORY_SWEEP_PLAN_ID)
                return
        self.episode_index += 1
        self.episode_dir = self.out_dir / "episodes" / f"episode_{self.episode_index:03d}"
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        # Wall-clock start and (from _end_episode) end, for the console's episode timer.
        self.episode_meta = {"task": self.task, "index": self.episode_index, "rollout": self.stamp, "start_tick": tick,
                             "settings": self.settings.label(), "start_wall_s": time.time()}  # fmt: skip
        (self.episode_dir / "episode.json").write_text(json.dumps(self.episode_meta))
        self.link.start_episode(self.task)
        self.worker.start_episode()
        self.state = "run"
        self.generation += 1
        self.consecutive_rejections = self.consecutive_errors = 0
        self.settle_wait_start_s = None
        self.episode_started_s = time.monotonic()
        # The parked arms' history stopped advancing once it was full, so it may show the scene as it was before the
        # operator laid it out: the first request waits for a window captured from here on.
        self.history = self._new_history()
        self.episode_history_start = self.history_clock
        self._new_dream_session(f"{self.stamp}-{self.episode_index}")
        self.plan = None
        self.previous_plan_end_s = None
        if sweep is not None:
            now = time.monotonic()
            self.plan = Plan(_recording.HISTORY_SWEEP_PLAN_ID, sweep.targets, now,
                             yam_policy.plan_duration_s(len(sweep.targets), self.args.action_rate_hz),
                             self.args.action_rate_hz, reported=True)  # fmt: skip
            self.last_target_s = now + self.plan.duration_s
            self.sweep_due = False
        self.recorder.event(tick, episode_start=self.episode_index, task=self.task, settings=self.settings.label())
        print(f"Episode {self.episode_index} running · settings: {self.settings.label()} · task: {self.task}",
              flush=True)  # fmt: skip

    def _pause(self, tick: int, reason: str) -> None:
        self._cut_plan(tick)
        self.state = "paused"
        self.generation += 1
        self.link.interrupt(reason)

    def _end_episode(self, tick: int, reason: str, *, reanchor: bool = True) -> None:
        self._cut_plan(tick, reanchor=reanchor)
        self.link.interrupt(reason)
        self.state = "idle"
        self.generation += 1
        self.homed_since_episode = False
        (self.episode_dir / "planner_log.json").write_text(json.dumps(self.link.log(), default=float, indent=1))
        self.episode_meta["end_wall_s"] = time.time()
        (self.episode_dir / "episode.json").write_text(json.dumps(self.episode_meta))
        self.recorder.event(tick, episode_end=self.episode_index, reason=reason)
        print(f"Episode {self.episode_index} ended: {reason}", flush=True)
        self.awaiting_outcome = True
        print("Episode outcome: s (success), f (failure) or Enter (unlabelled): ", end="", flush=True)

    def _reanchor_robot(self) -> None:
        reanchor = getattr(self.robot, "reanchor", None)
        if reanchor is not None:
            self.commanded = reanchor()

    def _cut_plan(self, tick: int, *, reanchor: bool = True) -> None:
        """Stop the running plan where it is (pause or episode end), telling the planner side how much of it ran."""
        plan, self.plan = self.plan, None
        self.previous_plan_end_s = None
        if plan is not None:
            assert self.last_target_s is not None
            self.last_target_s = min(self.last_target_s, time.monotonic())
            if not plan.reported:
                elapsed_s = time.monotonic() - plan.start_s
                executed = min(len(plan.targets), int(elapsed_s * plan.rate_hz) + 1)
                self._report_chunk(tick, plan, executed, None)
        if reanchor:
            self._reanchor_robot()

    def _report_chunk(self, tick: int, plan: Plan, executed: int, problem: str | None) -> None:
        """Tell the planner side how a chunk ended and log it in the episode's chunks.jsonl (the console's chunk
        times)."""
        plan.reported = True
        self.link.chunk_executed(executed, len(plan.targets), problem)
        record = {"rig_request": plan.plan_id, "tick": tick, "planned_steps": len(plan.targets),
                  "executed_steps": executed, "rejection": problem, "server": self.settings.server,
                  "moved_s": round(max(executed - 1, 0) / plan.rate_hz, 3), "wall_s": round(time.time(), 3)}  # fmt: skip
        if plan.latency is not None:
            record["latency"] = plan.latency
        with (self.episode_dir / "chunks.jsonl").open("a") as chunks:
            chunks.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------ control loop

    def _track_settling(self, current: _robot.Observation) -> None:
        """Whether the arms have moved slower than the settle speed for a while, from consecutive observations (two
        under 5 ms apart turn encoder jitter into a huge speed, so they neither extend nor reset the count)."""
        previous = self.previous_observation
        if previous is not None and current.time_s - previous.time_s > 0.005:
            speed = self.server.bridge.motion_speed(previous.state, current.state, current.time_s - previous.time_s)
            self.arms_slow = speed <= self.settle_speed
            self.slow_ticks = self.slow_ticks + 1 if self.arms_slow else 0
            self.previous_observation = current
        elif previous is None:
            self.previous_observation = current

    def _advance_history(self, current: _robot.Observation, now_wall: float, previous_wall: float | None) -> float:
        """Advance the history clock unless the arms are parked and the history already covers the request window,
        push the observation, and return the history time. The clock of a server that executes asynchronously never
        stops: like Dream's station, it sees the frames of a hold at their own times."""
        parked = self.server.pacer is None and not self.plan_ran_last_tick and self.arms_slow
        offsets = _dream.frame_offsets_s() if self.server.dream else self.request_format.history_offsets_s
        covered = self.history.covers(self.history_clock, offsets)
        if previous_wall is not None and not (parked and covered):
            self.history_clock += now_wall - previous_wall
        latest = self.history.latest_time
        if latest is None or self.history_clock > latest:
            self.history.push(self.history_clock, current.images_rgb, current.state, current.time_s)
        return self.history_clock

    def _wait(self, reason: str) -> None:
        if self.waiting_logged != reason:
            print(f"Waiting for {reason} before requesting.", flush=True)
            self.waiting_logged = reason

    def _request_ready(self, current: _robot.Observation, now: float) -> bool:
        """Whether the next request may go out: the arms settled (or the settle timeout passed), a frame captured after
        the last plan's last target, and a history that reaches back far enough."""
        if self.settle_wait_start_s is None:
            self.settle_wait_start_s = now
        waited_s = now - self.settle_wait_start_s
        if self.slow_ticks < self.args.settle_ticks:
            if waited_s < self.args.settle_timeout_s:
                return False
            if self.waiting_logged != "settle timeout":
                print(f"Arms still moving faster than {self.settle_speed} {waited_s:.2f} s after the plan; requesting "
                      "anyway.", flush=True)  # fmt: skip
                self.waiting_logged = "settle timeout"
        if self.last_target_s is not None and current.time_s <= self.last_target_s:
            self._wait("a camera frame from after the last target")
            return False
        return True

    def _submit(self, tick: int, current: _robot.Observation, history_time: float) -> None:
        past = history_inputs(self.history, history_time, current, self.server, self.request_format)
        if past is None:
            self._wait(f"{self.args.history_seconds} s of camera history")
            return
        # Recheck on the next tick with fresh frames. Never block the loop or queue an old request.
        address = self.server.connection.address
        if not self.server.dream and self.recorder.candidates.fetching(address):
            now = time.monotonic()
            if self._fetch_wait is None or self._fetch_wait[:2] != (self.generation, address):
                self._fetch_wait = (self.generation, address, now)
                self._wait("the previous request's video decode")
            elif now - self._fetch_wait[2] >= FUTURES_WAIT_S:
                reason = f"Video fetch on {address} still pending after {FUTURES_WAIT_S:g} s waiting to plan"
                self.recorder.event(tick, futures_timeout=address)
                self._pause(tick, reason)
                print(f"Paused. {reason}. Enter resumes, q ends the episode.", flush=True)
            return
        self._fetch_wait = None
        dream_frames = dream_times = None
        if self.server.dream:
            # Dream's client keeps only the frames handed to it since its session began, so a session's first request
            # carries fewer than the full window (the current frame alone at first), never padded.
            offsets = [offset for offset in _dream.frame_offsets_s()
                       if history_time + offset >= self.dream_session_start - 1e-6]  # fmt: skip
            dream_frames, _ = self.history.frames_at(history_time, offsets, clamp_to_start=True)
            dream_times = [history_time - self.episode_history_start + offset for offset in offsets]
        self.waiting_logged = None
        self.request_count += 1
        self._report_crops(current)
        record = _recording.RequestRecord(
            request_id=self.request_count, episode=self.episode_index, generation=self.generation, send_tick=tick,
            send_wall_time=time.time(), observation_time_s=current.time_s, obs_state=current.state.copy(),
            obs_state_unified=self.server.bridge.unified_state(current.state),
            history_offsets_s=self.request_format.history_offsets_s, history_capture_times_s=past.capture_times_s,
            state_history=past.states, state_history_is_pad=past.states_are_pad,
        )  # fmt: skip
        self.worker.submit(RequestInputs(record, self.server, current, past, current.time_s - self.episode_started_s,
                                         self.settings.candidates, self.task, self.commanded.copy(), dream_frames,
                                         dream_times, self.dream_episode))  # fmt: skip
        if self.settle_wait_start_s is not None:
            waited_s = time.monotonic() - self.settle_wait_start_s
            record.settle_s = waited_s
            self.recorder.event(tick, request_id=record.request_id, settle_wait_s=round(waited_s, 3))
        self.settle_wait_start_s = None

    def _take(self, tick: int, current: _robot.Observation) -> None:
        """The control loop's verdict on a finished request."""
        result = self.worker.take()
        if result is None:
            return
        record = result.record
        record.arrive_tick, record.arrive_wall_time, record.arrive_state = tick, time.time(), current.state.copy()
        self.recorder.requests.append(record)
        if record.generation != self.generation:
            record.reject_reason = STALE_REJECTION
        elif result.episode_finished and self.args.planner_done == "pause":
            self._pause(tick, "the planner said the task is done")
            self.recorder.event(tick, planner_done=self.episode_index)
            print("Paused: the planner says the task is done. Enter resumes, q ends the episode, task TEXT changes the "
                  "task.", flush=True)  # fmt: skip
        elif result.episode_finished:
            self._end_episode(tick, "the planner ended the episode")
        elif result.superseded:
            pass
        elif record.error is not None:
            self.consecutive_errors += 1
            if self.consecutive_errors > self.args.error_retries:
                self._end_episode(tick, f"request {record.request_id} failed: {record.error}")
            else:
                print(f"Request {record.request_id} failed ({record.error}); retrying "
                      f"({self.consecutive_errors} of {self.args.error_retries}).", flush=True)  # fmt: skip
        else:
            self.consecutive_errors = 0
            chunk = result.chunk
            now = time.monotonic()
            pacer = self.server.pacer
            skipped = 0
            if pacer is not None:
                pacer.record(record.client_elapsed_s)
                skipped = self._rows_to_skip(record.observation_time_s, now, result.rate_hz)
                if skipped >= len(chunk.targets):
                    record.reject_reason = "it landed after its last row was due"
                    self.recorder.event(tick, rejected=record.reject_reason, request_id=record.request_id)
                    print(f"Chunk {record.request_id} discarded: {record.reject_reason}.", flush=True)
                    return
            # Checked again from where the arms are now, which may differ from the state the chunk was decoded from. A
            # chunk that takes over a running one joins the target the arms were last commanded (where an asynchronous
            # server anchors it), not the measured joints, which trail that target while the arms move: it is checked
            # from there alone.
            if pacer is None:
                problem = chunk.problem or self.server.bridge.check(chunk.targets, chunk.converged, current.state)
            else:
                problem = self.server.bridge.check(chunk.targets[skipped:], chunk.converged[skipped:], self.commanded)
            if problem is None:
                record.accepted = True
                self.consecutive_rejections = 0
                duration_s = yam_policy.plan_duration_s(len(chunk.targets), result.rate_hz)
                latency = None
                if self.previous_plan_end_s is not None:
                    latency = _recording.chunk_latency(
                        now - self.previous_plan_end_s,
                        settle_s=record.settle_s,
                        planner_s=record.planner_s,
                        checker_s=record.checker_s,
                        decide_s=record.decide_s,
                        policy_s=record.policy_s,
                        build_s=record.build_s,
                        decode_s=record.decode_s,
                        client_elapsed_s=record.client_elapsed_s,
                        policy_timing=record.policy_timing,
                    )
                replaced = self.plan
                if replaced is not None and not replaced.reported:
                    executed = min(len(replaced.targets), int((now - replaced.start_s) * replaced.rate_hz) + 1)
                    self._report_chunk(tick, replaced, executed, None)
                start_s = now - skipped / result.rate_hz
                self.plan = Plan(record.request_id, chunk.targets, start_s, duration_s, result.rate_hz, install_s=now,
                                 latency=latency)  # fmt: skip
                self.previous_plan_end_s = None
                self.last_target_s = start_s + duration_s
                print(f"Chunk {record.request_id}: {record.prompt!r} ({len(chunk.targets)} steps, planner "
                      f"{record.planner_s:.1f} s, policy {record.policy_s:.1f} s)", flush=True)  # fmt: skip
            else:
                record.reject_reason = problem
                self.consecutive_rejections += 1
                self.recorder.event(tick, rejected=problem, request_id=record.request_id)
                self._report_chunk(tick, Plan(record.request_id, chunk.targets, 0.0, 0.0, result.rate_hz), 0, problem)
                if self.consecutive_rejections > self.args.rejected_chunk_retries:
                    self.consecutive_rejections = 0
                    self._pause(tick, f"{self.args.rejected_chunk_retries + 1} chunks rejected in a row")
                    print(f"Chunk {record.request_id} rejected ({problem}) and the episode paused: Enter resumes, q "
                          "ends it.", flush=True)  # fmt: skip
                else:
                    print(f"Chunk {record.request_id} rejected ({problem}); asking again ({self.consecutive_rejections}"
                          f" of {self.args.rejected_chunk_retries}).", flush=True)  # fmt: skip

    def _rows_to_skip(self, observed_s: float, now: float, rate_hz: float) -> int:
        """Rows of a chunk observed at `observed_s` that are past as it takes over now (`pacing.rows_to_skip`): the
        arms ran the plan they were following between the observation and now, or the part of it left then."""
        plan, moving_s = self.plan, 0.0
        if plan is not None:
            moving_s = max(0.0, min(now, plan.start_s + plan.duration_s) - max(observed_s, plan.took_over_s))
        return _pacing.rows_to_skip(observed_s, now, moving_s, rate_hz)

    def _run_tick(self, tick: int, current: _robot.Observation, history_time: float) -> None:
        now = time.monotonic()
        plan = self.plan
        if plan is not None and now - plan.start_s >= plan.duration_s and not plan.reported:
            self._report_chunk(tick, plan, len(plan.targets), None)
            self.previous_plan_end_s = plan.start_s + plan.duration_s
        self._take(tick, current)
        if self.state != "run":
            return
        plan = self.plan
        plan_running = plan is not None and now - plan.start_s < plan.duration_s
        pacer = self.server.pacer
        if plan_running:
            self.settle_wait_start_s = None
            if pacer is not None and self.worker.can_submit:
                executed_rows = (now - plan.took_over_s) * plan.rate_hz
                remaining_rows = (plan.duration_s - (now - plan.start_s)) * plan.rate_hz
                if pacer.refill_due(executed_rows, remaining_rows, plan.rate_hz):
                    self._submit(tick, current, history_time)
        # A server that executes asynchronously is asked again as soon as its chunk runs out, as Dream's station does;
        # the others once the arms have settled.
        elif self.worker.can_submit and (pacer is not None or self._request_ready(current, now)):
            if plan is not None:
                self.plan = None
                self._reanchor_robot()
            self._submit(tick, current, history_time)

    def run(self) -> None:
        print(f"Rig client on {self.robot.name} ({self.robot.state_space}) · {self.settings.label()}", flush=True)
        self._idle_prompt()
        previous_tick_s = previous_wall = None
        tick = -1
        try:
            for tick in itertools.count():
                tick_started = time.monotonic()
                if (
                    previous_tick_s is not None
                    and self.plan is not None
                    and (tick_started - previous_tick_s > STALL_THRESHOLD_S)
                ):
                    shift_s = tick_started - previous_tick_s - self.control_period_s
                    self.plan.start_s += shift_s
                    if self.plan.install_s is not None:
                        self.plan.install_s += shift_s
                    self.last_target_s = self.plan.start_s + self.plan.duration_s
                    print(f"The control loop stalled {shift_s:.2f} s; the plan resumes where it paused.", flush=True)
                previous_tick_s = tick_started
                ended = False
                while not ended and (line := self.console.poll()) is not None:
                    ended = self._handle(line, tick)
                if ended:
                    break
                current = self.robot.observe()
                if self.commanded is None:
                    self.commanded = current.state.copy()
                now_wall = time.time()
                self._track_settling(current)
                history_time = self._advance_history(current, now_wall, previous_wall)
                previous_wall = now_wall
                if self.state == "run":
                    self._run_tick(tick, current, history_time)
                else:
                    self._take(tick, current)
                plan = self.plan
                plan_time_s = float("nan")
                if self.state == "run" and plan is not None:
                    plan_time_s = time.monotonic() - plan.start_s
                    self.commanded = self.server.bridge.sample(plan.targets, plan_time_s, plan.rate_hz)
                self.plan_ran_last_tick = plan is not None and plan_time_s < plan.duration_s
                self.recorder.tick(
                    tick=tick, wall_time=now_wall, observation_time_s=current.time_s, state=current.state.copy(),
                    commanded=self.commanded.copy(), plan_id=-1 if np.isnan(plan_time_s) else plan.plan_id,
                    plan_time_s=plan_time_s, run_state=_recording.RUN_STATES[self.state],
                    episode=self.episode_index if self.state != "idle" else -1,
                    video_frame_index=self.recorder.video.record(current.images_rgb),
                )  # fmt: skip
                self.robot.command(self.commanded)
                time.sleep(max(0.0, self.control_period_s - (time.monotonic() - tick_started)))
        except KeyboardInterrupt:
            print("Interrupted; holding.", flush=True)
        except _robot.RobotFaultError as fault:
            print(f"Robot fault: {fault}", flush=True)
        finally:
            self._finish(tick)

    def _finish(self, tick: int) -> None:
        if self.state != "idle":
            self._end_episode(tick, "the trial ended", reanchor=False)
            self.awaiting_outcome = False
        self.link.interrupt("the trial ended")
        pending = self.worker.join(timeout_s=10.0)
        if pending is not None:
            pending.record.reject_reason = "the trial ended"
            self.recorder.requests.append(pending.record)
        try:
            self.robot.hold()
        finally:
            self.recorder.close(self._trial_settings())

    def _trial_settings(self) -> dict:
        return {
            "robot": {"name": self.robot.name, "state_space": self.robot.state_space},
            "arms": None if self.arms is None else self.arms.to_json(),
            "action_rate_hz": self.args.action_rate_hz,
            "actions_per_chunk": self.args.actions_per_chunk,
            "request_format": dataclasses.asdict(self.request_format),
            "camera_crop_geometry": self.server.crop_geometry,
            "settle_speed": self.settle_speed,
            "server": self.settings.server,
            "args": vars(self.args),
        }


# =============================================================================
# Check mode and entry point


def collect_history(robot: _robot.Robot, request_format: RequestFormat, rate_hz: float = 15.0
                    ) -> tuple[_history.History, _robot.Observation]:  # fmt: skip
    """Observations over the request's history window at `rate_hz`, with the robot standing still, keyed by their
    capture times; returns the history and the newest observation."""
    history = _history.History(request_format.history_seconds)
    deadline = time.monotonic() + request_format.history_seconds + 0.2
    while True:
        current = robot.observe()
        if history.latest_time is None or current.time_s > history.latest_time:
            history.push(current.time_s, current.images_rgb, current.state, current.time_s)
        if time.monotonic() >= deadline:
            return history, current
        time.sleep(1.0 / rate_hz)


def check(args: argparse.Namespace, robot: _robot.Robot) -> None:
    """1.5 s of observations, one request, N candidates, no motion: what a new rig should run first."""
    request_format = request_format_from(args)
    server = Server(args.server_address, args.server_address, robot, arms=rig_arms(args),
                    request_format=request_format)  # fmt: skip
    print(f"Server {args.server_address} takes {robot.state_space} state and Now/Next prompts; state history lags "
          f"{server.lags}", flush=True)  # fmt: skip
    if server.dream:
        check_dream(args, robot, server)
        return
    history, current = collect_history(robot, request_format)
    past = history_inputs(history, current.time_s, current, server, request_format)
    request = build_request(server, current, past, prompt_style.now_next_prompt(args.task, None), request_format)
    shapes = {key: getattr(value, "shape", value) for key, value in request.items()}
    print("Request: " + json.dumps(shapes, default=str), flush=True)
    candidates = server.connection.generate(request, args.candidates)
    chunk = server.bridge.decode(candidates.actions[0][: args.actions_per_chunk], current.state)
    print(f"{len(candidates.actions)} candidates, values {candidates.values}; candidate 1's first target "
          f"{np.round(chunk.targets[0], 4).tolist()} (current state {np.round(current.state, 4).tolist()}); "
          f"safety: {chunk.problem or 'ok'}", flush=True)  # fmt: skip


def check_dream(args: argparse.Namespace, robot: _robot.Robot, server: Server) -> None:
    """`check` against a Dream-1 bridge: one request on the task prompt, no motion."""
    request_format = dataclasses.replace(request_format_from(args), history_seconds=_dream.HISTORY_SECONDS)
    history, current = collect_history(robot, request_format)
    offsets = _dream.frame_offsets_s()
    frames, _ = history.frames_at(current.time_s, offsets)
    shift_m = np.asarray(args.dream_shift_m)
    request = server.dream_request(frames, [_dream.HISTORY_SECONDS + offset for offset in offsets], current.state,
                                   current.state, args.task, f"check-{time.time():.0f}", shift_m)  # fmt: skip
    print(f"Dream request ({server.dream_embodiment}): {len(offsets)} frames per camera, state "
          f"{json.dumps(request['dream_state'], default=str)}", flush=True)  # fmt: skip
    reply = server.connection.infer(request)
    chunk = server.dream_chunk(reply, current.state, shift_m)
    print(f"Dream answered {len(chunk.targets)} rows at {_dream.ACTION_HZ:g} Hz; first row "
          f"{np.round(chunk.targets[0], 4).tolist()} (current state {np.round(current.state, 4).tolist()}); largest "
          f"change from it over the chunk {np.abs(chunk.targets - current.state).max():.3f}; safety: "
          f"{chunk.problem or 'ok'}; timing {reply.get('dream_timing')}", flush=True)  # fmt: skip


def _load_tokenizer(path: str | None):
    if not path:
        return None
    import tokenizers

    class Tokenizer:
        def __init__(self) -> None:
            self._tokenizer = tokenizers.Tokenizer.from_file(str(pathlib.Path(path).expanduser()))
            self._tokenizer.no_padding()
            self._tokenizer.no_truncation()

        def count_tokens(self, prompt: str) -> int:
            return len(self._tokenizer.encode(prompt.strip(), add_special_tokens=True).ids)

    return Tokenizer()


def load_robot(spec: str, robot_args: list[str]) -> _robot.Robot:
    """`module:factory` called with `name=value` arguments (values read as JSON when they parse, else text)."""
    module_name, _, attribute = spec.partition(":")
    if not attribute:
        raise ValueError(f"--robot takes module:factory, got {spec!r}.")
    robot = getattr(importlib.import_module(module_name), attribute)(**_robot.robot_kwargs(robot_args))
    if not isinstance(robot, _robot.Robot):
        raise TypeError(f"{spec} returned a {type(robot).__name__}, which lacks the Robot methods (see robot.py).")
    if robot.state_space not in _bridge.STATE_SPACES:
        raise ValueError(f"{spec}: state_space must be one of {_bridge.STATE_SPACES}, got {robot.state_space!r}.")
    return robot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "mode",
        choices=("live", "check", "reset", "setup", "service"),
        help="service: the rig side of an ASPIRE session (tool_service.py).",
    )
    parser.add_argument("extra", nargs="*", help="Ignored (rig-specific arguments other clients take).")
    parser.add_argument("--robot", required=True, help="The robot adapter, module:factory (see robot.py).")
    parser.add_argument("--robot-arg", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--arms", default=None,
                        help="A JSON file holding the rig's arms (a rig file's `arms`). Default: the rig file's.")  # fmt: skip
    parser.add_argument("--server-address", default="127.0.0.1:8130", help="check mode, or live without a launcher.")
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--task", default="", help="The first episode's task (the launcher passes HARNESS_TASK).")
    parser.add_argument("--out-dir", default=None, help="Default: HARNESS_ROLLOUTS/HARNESS_NAME/HARNESS_RUN_ID.")
    parser.add_argument(
        "--rig-rollout", type=pathlib.Path, help="service mode: the session's recording directory (none: no recording)."
    )
    parser.add_argument("--liquid-key-file", default="~/.config/liquid/api_key",
                        help="Liquid's API key, for the rig's own checker (`set checker liquid`).")  # fmt: skip
    request = parser.add_argument_group("request format (must match what the served model trained on)")
    request.add_argument("--composite-size", type=int, nargs=2, default=(192, 768), metavar=("H", "W"))
    request.add_argument("--tile-layout", default="row")
    request.add_argument("--camera-crop-scales", type=float, nargs=3, default=TRAINING_CROP_SCALES,
                         metavar=("TOP", "LEFT", "RIGHT"))  # fmt: skip
    request.add_argument("--no-crops", action="store_true")
    request.add_argument("--source-frame-size", type=int, nargs=2, default=yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE,
                         metavar=("H", "W"))  # fmt: skip
    request.add_argument("--no-source-resize", action="store_true")
    request.add_argument("--history-frames", type=int, default=_history.DEFAULT_HISTORY_FRAMES)
    request.add_argument("--history-seconds", type=float, default=_history.DEFAULT_HISTORY_SECONDS)
    control = parser.add_argument_group("control")
    control.add_argument("--action-rate-hz", type=float, default=30.0, help="The policy's action rate.")
    control.add_argument("--actions-per-chunk", type=int, default=45, help="Actions executed of each 90-action chunk.")
    control.add_argument("--control-hz", type=float, default=50.0,
                         help="The control loop's highest rate; a robot whose command blocks sets a lower one.")  # fmt: skip
    control.add_argument("--settle-speed", type=float, default=None,
                         help="Arms slower than this count as settled: rad/s of the fastest arm joint for a robot "
                              "taking joint targets, m/s of the faster gripper otherwise. Default: 0.05 rad/s, "
                              "0.02 m/s.")  # fmt: skip
    control.add_argument("--settle-ticks", type=int, default=6, help="Consecutive slow ticks that count as settled.")
    control.add_argument("--settle-timeout-s", type=float, default=2.0,
                         help="Request anyway when the arms have not settled this long after a plan.")  # fmt: skip
    control.add_argument("--history-sweep-s", type=float, default=0.0,
                         help="After homing, back the grippers off and sweep them forward over this long at the start "
                              "of the next episode, so its first request's history shows them moving (0: off).")  # fmt: skip
    control.add_argument("--history-sweep-m", type=float, default=0.05, help="How far the history sweep moves (m).")
    control.add_argument("--rest-at-end", action="store_true",
                         help="Ending the trial between episodes (q) puts the arms down first, on robots with a rest "
                              "pose.")  # fmt: skip
    control.add_argument("--home-before-start", action="store_true",
                         help="Every episode starts from a home done since the last one; Enter homes first when none was.")  # fmt: skip
    control.add_argument("--rejected-chunk-retries", type=int, default=20,
                         help="Rejected chunks asked for again in a row before the episode pauses.")  # fmt: skip
    control.add_argument("--planner-done", choices=("end", "pause"), default="end",
                         help="What the planner's Done does: end the episode, or pause it (the arms hold) for the "
                              "operator to resume or end.")  # fmt: skip
    control.add_argument("--error-retries", type=int, default=3,
                         help="Failed requests retried in a row before the episode ends.")  # fmt: skip
    control.add_argument("--max-joint-step", type=float, default=_bridge.DEFAULT_MAX_JOINT_STEP,
                         help="A joint chunk's largest arm-joint step (rad).")  # fmt: skip
    control.add_argument("--max-gripper-step", type=float, default=_bridge.DEFAULT_MAX_GRIPPER_STEP,
                         help="A joint chunk's largest gripper step (fraction of travel).")  # fmt: skip
    dream = parser.add_argument_group("Dream-1 (a server whose metadata says policy_backend: dream)")
    dream.add_argument("--dream-shift-m", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"),
                       help="On arms Dream does not run natively: added to the robot's positions to put the left "
                            "arm's base at the origin of Dream's YAM world, whose right base is 0.75 m to the left "
                            "one's right.")  # fmt: skip
    control.add_argument("--video-fps", type=float, default=60.0,
                         help="The recording's frame rate (one frame per tick; set it near the measured loop rate).")  # fmt: skip
    control.add_argument("--video-crf", type=int, default=None,
                         help="The recording's x264 quality (lower is better, 12 near-lossless). Default: the "
                              "encoder's 23.")  # fmt: skip
    control.add_argument("--video-preset", default="ultrafast",
                         help="The recording's x264 preset: slower ones make smaller files at the same quality and "
                              "cost more CPU.")  # fmt: skip
    control.add_argument("--review-videos", action="store_true",
                         help="Render each episode's review video (episodes/episode_NNN/review.mp4) once its outcome "
                              "is in, in a background process.")  # fmt: skip
    control.add_argument("--no-fetch-futures", action="store_true",
                         help="Skip decoding the candidates' futures (the console then shows none).")  # fmt: skip
    control.add_argument("--tokenizer", help="The video model's tokenizer.json, for the rig's token-budget check.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    if flags := [item for item in args.extra if item.startswith("-")]:
        # A flag that lands here (a typo, or two flags in one argv item) would be silently ignored.
        raise SystemExit(f"Unknown client flags {flags}: each flag must be its own argument.")
    if args.out_dir is None:
        args.out_dir = os.path.join(
            os.path.expanduser(os.environ.get("HARNESS_ROLLOUTS") or "~/.local/share/planner_harness/rollouts"),
            os.environ.get("HARNESS_NAME", "ladder"),
            os.environ.get("HARNESS_RUN_ID", time.strftime("%Y%m%dT%H%M%S")),
        )
    replies = None
    if args.mode == "service":
        # Imported here: the tool service is built on this module.
        from apps.planner_harness.rig_client import tool_service

        # Before the robot loads: its libraries may print to stdout, which carries the service's replies.
        replies = tool_service.protocol_stream()
    robot = load_robot(args.robot, args.robot_arg)
    roles = json.loads(os.environ.get("HARNESS_CAMERA_ROLES") or "null")
    if roles and any(role != source for role, source in roles.items()):
        robot = RoleMappedRobot(robot, roles)
    try:
        if args.mode == "service":
            try:
                return tool_service.serve(args, robot, replies)
            finally:
                with contextlib.suppress(Exception):
                    robot.hold()
        if args.mode == "reset":
            robot.home()
            print("Homed.", flush=True)
            return 0
        if args.mode == "check":
            check(args, robot)
            return 0
        if args.mode == "setup":
            # Imported here: the setup mode is built on this module's request and server code.
            from apps.planner_harness.preflight import setup_mode

            return setup_mode.run(args, robot, LineConsole())
        RigClient(args, robot, LineConsole()).run()
        return 0
    finally:
        robot.close()


if __name__ == "__main__":
    raise SystemExit(main())
