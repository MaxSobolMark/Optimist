"""The rig side of ASPIRE: the one owner of the robot for a whole session, on any robot the rig client drives.

    <the rig file's client command> service <the rig file's client args> --rig-rollout DIR

`aspire.py` starts the service over ssh with the rig file's own client command (`client.py`'s `service` mode), so it
runs with the regular client's environment, rig lock and robot adapter, and talks to it in JSON lines on stdin and
stdout: each request {"id", "op", ...} gets one reply {"id", "ok", "result" or "error"}. Arrays travel as {"npy":
base64 .npy bytes} and images as base64 JPEG or PNG. `stop` and `clear_stop` take effect at once, whatever else is
running; every other op runs in order on a worker thread:

- `observe` {cameras}: the named cameras' newest frames and the arms' state they show (`arm_poses`);
- `state`: the arms' measured state and the absolute 20D action that holds them there; `cameras`: the newest frames
  of the three policy cameras;
- `imagine` {now, next, n}, with a policy server: the server's n candidate chunks ([n, 90, 20] absolute unified
  actions, 30 Hz) for the Now/Next text, their values when n > 1, and their imagined futures, from the request the
  regular rig client would build now (the same composites, crops, state history and Now/Next checks). A `stop`
  drops an imagination under way, and one the server leaves unanswered for `IMAGINE_TIMEOUT_S` fails;
- `execute` {actions}: run absolute unified 20D actions at the action rate from the first, then wait for the arms to
  settle and hold, returning the measured trajectory. A chunk must pass the robot's state bridge (a finite chunk with
  unit quaternions; for a robot taking joint targets, inverse kinematics within the joint limits and step caps), re-checked from where
  the arms are when it starts, and the robot's own limits apply; the regular client's 0.15 m per-step cap does not;
- `move` {arm, delta_m | position_m and quaternion_wxyz | opening, start, preflight}: one supervised move, at most
  `MAX_MOVE_M` and `MAX_TURN_DEG`, played slowly as a chunk through the same checks and stopped when the gripper falls
  far behind and stopped moving (`MAX_TRACKING_ERROR_M`), which ends it early as "blocked", not reached; `preflight` checks it without moving, and `start` (the arms' unified state when it
  was previewed) refuses it once the arms have moved since;
- `home`; and `start_episode` {index, info}, `end_episode` {index} and `label_episode` {index, outcome}, which delimit
  the recording's episodes (`recording.AspireRecording`); a new episode starts a fresh history.

The ready message names the robot, its cameras, its frame and limits for the agent's instructions, and whether it
offers `imagine` (with a policy server, HARNESS_SERVER_ADDRESS).

The control loop observes every tick, records it when there is a recording, and commands only while a chunk, move or
homing runs; idle, the arms hold their last target.

The request history covers moving time only. Its clock runs while a chunk or move is commanded and while the arms or
grippers measurably move (the tail of a chunk as they settle), and stands still otherwise: the 1.5 s of history a
request carries is the last 1.5 s of motion, however long the agent thought in between. Frames and states enter
together, from one observation (whose adapter pairs each frame with the state it shows), timed by their capture
clock. Each episode's history starts with one frame of the scene before any motion, and a request reaching back
before that frame repeats it (states are flagged as padding), as training clamps a window at its episode's start.
"""

import base64
import concurrent.futures
import contextlib
import dataclasses
import functools
import io
import json
import logging
import math
import os
import queue
import sys
import threading
import time
import uuid

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Slerp

from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import history as _history
from apps.planner_harness.rig_client import link as _link
from apps.planner_harness.rig_client import policy as _policy
from apps.planner_harness.rig_client import recording as _recording
from apps.planner_harness.rig_client import robot as _robot
from apps.planner_harness.rig_client import state_bridge as _bridge
from optimist.policies import yam_policy
from optimist_core import bimanual_arms as _bimanual_arms
from optimist_core import prompt_style
from optimist_core import serial_chain as _serial_chain
from optimist_core import unified_state_action_spaces as _spaces

logger = logging.getLogger(__name__)

# A gripper opening (0 closed to 1 open) changing faster than this per second counts as motion.
GRIPPER_MOVING_SPEED = 0.25
# The largest gap between two observations the history clock adds while moving: a stalled loop (a long observe) must
# not open a hole in the history.
MAX_CLOCK_STEP_S = 0.1
# The longest chunk `execute` runs, in actions (20 s at 30 Hz).
MAX_EXECUTE_ACTIONS = 600
# Futures span the chunk's first 3 s: frame i of F shows the scene (i + 1) * 3 / F s after the request.
FUTURE_SPAN_S = 3.0
# How long `imagine` waits for the policy server (candidates and their futures). An imagination takes seconds; one
# unanswered this long is lost (a stuck host or a dropped tunnel), and waiting on would hold every later op behind it.
IMAGINE_TIMEOUT_S = 90.0
_GRIPPERS = (7, 15)

ARMS = ("left", "right")
# The unified 16D state's slices per arm: position, quaternion (x, y, z, w), opening.
_UNIFIED_POSITION = (slice(0, 3), slice(3, 6))
_UNIFIED_QUATERNION = (slice(6, 10), slice(10, 14))
_UNIFIED_OPENING = (14, 15)
# One supervised move goes at most this far and turns at most this much.
MAX_MOVE_M = 0.08
MAX_TURN_DEG = 90.0
# How fast a supervised move plays: metres a second, degrees a second and opening (0 to 1) a second.
MOVE_SPEEDS = (0.03, 30.0, 0.4)
# A supervised move stops when a gripper is blocked: farther than `MAX_TRACKING_ERROR_M` from every pose the move had
# it at within the last `MAX_TRACKING_LAG_S` while it moved less than `MIN_TRACKING_PROGRESS_M` over that time. A
# robot's controller may trail a moving target and follow it slowly (a YAM's joint followers lifted a gripper at a
# third of a 3 cm/s move), and that alone is not a block.
MAX_TRACKING_ERROR_M = 0.012
MAX_TRACKING_LAG_S = 0.5
MIN_TRACKING_PROGRESS_M = 0.003
# How long a move waits for the arms to come to rest before it starts.
SETTLE_WAIT_S = 3.0
# How close the arms must still be to where a move was previewed from: metres, degrees, opening.
START_TOLERANCE = (0.003, 2.0, 0.03)
# How close a finished move must end to its goal to count as reached: metres, degrees, opening.
REACHED_TOLERANCE = (0.005, 3.0, 0.05)


def encode_array(array: np.ndarray) -> dict:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return {"npy": base64.b64encode(buffer.getvalue()).decode("ascii")}


def decode_array(value: dict) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(value["npy"])), allow_pickle=False)


def image_base64(image_rgb: np.ndarray, image_format: str = "JPEG", quality: int = 90) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).save(buffer, image_format, quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def unified_actions(unified_states: np.ndarray) -> np.ndarray:
    """Unified 16D states (positions, xyzw quaternions, grippers) -> the absolute 20D actions that hold them."""
    states = np.atleast_2d(np.asarray(unified_states, dtype=np.float64))
    rotations = _spaces.quat_xyzw_to_rot6d_np(np.stack([states[:, 6:10], states[:, 10:14]], axis=1))
    return np.concatenate([states[:, 0:6], rotations[:, 0], rotations[:, 1], states[:, 14:16]], axis=1).astype(
        np.float32
    )


def arm_poses(unified_state: np.ndarray) -> dict:
    """Both grippers' poses as the agent reads them: position (m), orientation (quaternion w, x, y, z) and opening (0
    closed to 1 open)."""
    state = np.asarray(unified_state, dtype=np.float64)
    return {
        arm: {
            "position_m": state[_UNIFIED_POSITION[index]].round(4).tolist(),
            "quaternion_wxyz": np.roll(state[_UNIFIED_QUATERNION[index]], 1).round(4).tolist(),
            "opening": round(float(state[_UNIFIED_OPENING[index]]), 3),
        }
        for index, arm in enumerate(ARMS)
    }


def move_path(start: np.ndarray, arm: str, position_m: np.ndarray, quaternion_xyzw: np.ndarray, opening: float,
              rate_hz: float) -> np.ndarray:  # fmt: skip
    """Unified 16D states `1 / rate_hz` apart taking one gripper from `start` to a pose and opening at `MOVE_SPEEDS`
    (straight line, shortest rotation, opening linear), the other arm held; the first row is `start`."""
    index = ARMS.index(arm)
    start = np.asarray(start, dtype=np.float64)
    begin = Rotation.from_quat(start[_UNIFIED_QUATERNION[index]])
    end = Rotation.from_quat(quaternion_xyzw)
    distance = float(np.linalg.norm(position_m - start[_UNIFIED_POSITION[index]]))
    turn_deg = float(np.rad2deg((end * begin.inv()).magnitude()))
    opening_change = abs(opening - float(start[_UNIFIED_OPENING[index]]))
    seconds = max(distance / MOVE_SPEEDS[0], turn_deg / MOVE_SPEEDS[1], opening_change / MOVE_SPEEDS[2])
    steps = max(1, math.ceil(seconds * rate_hz))
    fractions = np.linspace(0.0, 1.0, steps + 1)
    path = np.repeat(start[None], steps + 1, axis=0)
    path[:, _UNIFIED_POSITION[index]] = start[_UNIFIED_POSITION[index]] + fractions[:, None] * (
        position_m - start[_UNIFIED_POSITION[index]]
    )
    path[:, _UNIFIED_QUATERNION[index]] = Slerp([0.0, 1.0], Rotation.concatenate([begin, end]))(fractions).as_quat()
    path[:, _UNIFIED_OPENING[index]] = start[_UNIFIED_OPENING[index]] + fractions * (
        opening - start[_UNIFIED_OPENING[index]]
    )
    return path


def pose_errors(reached: np.ndarray, goal: np.ndarray, arm: str) -> tuple[float, float, float]:
    """How far one gripper's unified pose is from a goal: metres, degrees and opening."""
    index = ARMS.index(arm)
    position = float(np.linalg.norm(reached[_UNIFIED_POSITION[index]] - goal[_UNIFIED_POSITION[index]]))
    turn = (
        Rotation.from_quat(reached[_UNIFIED_QUATERNION[index]])
        * Rotation.from_quat(goal[_UNIFIED_QUATERNION[index]]).inv()
    )
    opening = abs(float(reached[_UNIFIED_OPENING[index]] - goal[_UNIFIED_OPENING[index]]))
    return position, float(np.rad2deg(turn.magnitude())), opening


def check_move_size(start: np.ndarray, goal: np.ndarray, arm: str) -> tuple[float, float]:
    """The distance and turn from `start` to `goal` for `arm`, or an error when they exceed one move's
    `MAX_MOVE_M` and `MAX_TURN_DEG`."""
    distance, turn_deg, _ = pose_errors(start, goal, arm)
    if distance > MAX_MOVE_M + 1e-6:
        raise ValueError(f"The target is {1000 * distance:.0f} mm from the gripper; one move goes at most "
                         f"{1000 * MAX_MOVE_M:.0f} mm. Reach it in several moves.")  # fmt: skip
    if turn_deg > MAX_TURN_DEG + 1e-6:
        raise ValueError(f"The target orientation is {turn_deg:.0f} degrees from the gripper's; one move turns at "
                         f"most {MAX_TURN_DEG:.0f} degrees. Reach it in several moves.")  # fmt: skip
    return distance, turn_deg


def agent_bridge(state_space: str, arms: _bimanual_arms.BimanualArms | None, args) -> _bridge.Bridge:
    """The bridge the agent's chunks and moves go through: unified 20D actions to the robot's targets, with the
    robot's own checks (for a robot taking joint targets, inverse kinematics of its `arms` within the joint limits and
    step caps) and no cap on an eef robot's step, since the agent composes its own chunks."""
    if state_space == "joints":
        if arms is None:
            raise ValueError("A robot taking joint targets needs the rig file's arms: its joints become gripper poses "
                             "through their kinematics.")  # fmt: skip
        return _bridge.JointBridge(arms, max_joint_step=args.max_joint_step, max_gripper_step=args.max_gripper_step)
    if state_space == "bimanual_eef":
        return _bridge.EefBridge(max_position_step_m=math.inf)
    raise ValueError(f"Unknown state space {state_space!r}.")


class StoppedError(RuntimeError):
    """The operator stopped the episode (or the session ended) while motion or an imagination was due."""


# =============================================================================
# The moving-only history


class MovingHistory:
    """The request history on a clock that runs only while the arms move (see the module docstring).

    `observe` takes every observation the control loop reads, with whether motion is being commanded, and pushes it
    when the clock moved. It also tracks settling: `slow_ticks` counts consecutive observations whose measured speed
    stayed at or under `settle_speed` (two under 5 ms apart neither extend nor reset it, as in the rig client).
    """

    def __init__(self, window_s: float, bridge, settle_speed: float) -> None:
        self.history = _history.History(window_s)
        self.clock = 0.0
        self._bridge = bridge
        self._settle_speed = settle_speed
        self._previous: _robot.Observation | None = None
        self._last_capture_s: float | None = None
        self.measured_moving = False
        self.slow_ticks = 0

    def _measure(self, current: _robot.Observation) -> None:
        previous = self._previous
        if previous is None:
            self._previous = current
            return
        seconds = current.time_s - previous.time_s
        if seconds <= 0.005:
            return
        speed = self._bridge.motion_speed(previous.state, current.state, seconds)
        gripper_speed = max(abs(float(current.state[i] - previous.state[i])) for i in self._gripper_indices) / seconds
        self.measured_moving = speed > self._settle_speed or gripper_speed > GRIPPER_MOVING_SPEED
        self.slow_ticks = 0 if speed > self._settle_speed else self.slow_ticks + 1
        self._previous = current

    @property
    def _gripper_indices(self) -> tuple[int, int]:
        return self._bridge.arms.gripper_indices if isinstance(self._bridge, _bridge.JointBridge) else _GRIPPERS

    def observe(self, current: _robot.Observation, *, commanded: bool) -> bool:
        """Advance the clock by the time since the last observation if the arms are moving, push the observation when
        the clock moved past the newest entry, and return whether they are moving."""
        self._measure(current)
        moving = commanded or self.measured_moving
        if self.history.latest_time is None:
            self.history.push(0.0, current.images_rgb, current.state, current.time_s)
        elif moving and self._last_capture_s is not None and current.time_s > self._last_capture_s:
            self.clock += min(current.time_s - self._last_capture_s, MAX_CLOCK_STEP_S)
            if self.clock > self.history.latest_time:
                self.history.push(self.clock, current.images_rgb, current.state, current.time_s)
        if self._last_capture_s is None or current.time_s > self._last_capture_s:
            self._last_capture_s = current.time_s
        return moving

    def inputs(self, current: _robot.Observation, server: _client.Server,
               request_format: _client.RequestFormat) -> tuple[_client.HistoryInputs, dict]:  # fmt: skip
        """A request's history at the clock's newest time, clamped at the episode's first frame, and how much of it
        is real: the moving seconds behind it and how many frames repeat the first."""
        offsets = request_format.history_offsets_s
        frames, capture_times = self.history.frames_at(self.clock, offsets, clamp_to_start=True)
        states = states_are_pad = None
        if server.lags is not None:
            states, states_are_pad = self.history.states_at_lags(self.clock, server.lags, current.state)
        # The episode's first frame sits at history time 0, so an offset reaching before 0 repeats it.
        padded = sum(self.clock + offset < -1e-9 for offset in offsets)
        info = {
            "moving_seconds": round(self.clock, 3),
            "history_seconds": request_format.history_seconds,
            "frames": len(offsets),
            "frames_before_first_motion": int(padded),
            "state_rows_padded": None if states_are_pad is None else int(np.sum(states_are_pad)),
        }
        return _client.HistoryInputs(frames, capture_times, states, states_are_pad), info


# =============================================================================
# The service


@dataclasses.dataclass
class Motion:
    """A chunk the control loop is following: robot-layout targets `1 / rate_hz` apart from `start_s` on. A supervised
    move (`stop_when_blocked`) also ends early, as "blocked", when a gripper stalls far behind it
    (`MAX_TRACKING_ERROR_M`)."""

    targets: np.ndarray
    rate_hz: float
    done: concurrent.futures.Future
    kind: str = "chunk"
    action_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    stop_when_blocked: bool = False
    start_s: float | None = None
    end_s: float | None = None
    times_s: list[float] = dataclasses.field(default_factory=list)
    states: list[np.ndarray] = dataclasses.field(default_factory=list)


class ToolService:
    """One session's rig: the control loop (`run`, on the calling thread), the op worker and the stop line. `server`
    is the policy server `imagine` asks, or None; `recording` records the session when given."""

    def __init__(self, args, robot: _robot.Robot, bridge: _bridge.Bridge, request_format: _client.RequestFormat, *,
                 arms: _bimanual_arms.BimanualArms | None = None, server: _client.Server | None = None,
                 recording: _recording.AspireRecording | None = None, output=None, clock=time.monotonic) -> None:  # fmt: skip
        """`arms` are the rig's arms (`state_bridge.bimanual_arms`), which check an eef robot's moves by inverse
        kinematics: a joint robot's bridge holds them already, and an eef robot has them when its rig file gives
        them."""
        self.args = args
        self.robot = robot
        self.bridge = bridge
        self.arms = bridge.arms if isinstance(bridge, _bridge.JointBridge) else arms
        self.server = server
        self.request_format = request_format
        self.recording = recording
        self.clock = clock
        if bridge.state_space != robot.state_space:
            raise ValueError(f"A {bridge.state_space} bridge cannot drive a {robot.state_space} robot.")
        if server is not None and server.dream:
            raise ValueError(f"Server {server.name} is Dream-1, which takes no Now/Next text.")
        if server is not None and getattr(server.bridge, "joint_actions", False):
            raise ValueError(f"Server {server.name} returns joint targets; the agent composes unified 20D actions.")
        self.control_period_s = 1.0 / args.control_hz
        self.settle_speed = args.settle_speed if args.settle_speed is not None else _client.DEFAULT_SETTLE_SPEEDS[
            robot.state_space]  # fmt: skip
        self.history = self._new_history()
        self._output = output or sys.stdout
        self._output_lock = threading.Lock()
        self._ops: queue.Queue = queue.Queue()
        # Set when an imagination was abandoned: its connection may still carry the lost reply, so the next one
        # connects afresh.
        self._server_connection_abandoned = False
        self._control: queue.Queue = queue.Queue()
        self.stopped = threading.Event()
        self.closing = threading.Event()
        self._motion: Motion | None = None
        self._current: _robot.Observation | None = None
        self._resize_pool = concurrent.futures.ThreadPoolExecutor(_client.RESIZE_WORKERS, thread_name_prefix="resize")

    def _new_history(self) -> MovingHistory:
        return MovingHistory(self.request_format.history_seconds, self.bridge, self.settle_speed)

    @property
    def camera_roles(self) -> tuple[str, ...]:
        return (*_robot.CAMERA_ROLES, *getattr(self.robot, "extra_camera_roles", ()))

    def capabilities(self) -> dict:
        """What the robot and its rig file describe to the agent, and whether it can imagine with a policy server."""
        frame = "The frame has x forward, y to the left, z up."
        if self.arms is not None:
            bases = {arm: np.round(self.arms.mounts[arm].base_position, 3).tolist() for arm in ARMS}
            frame += f" The left arm's base is at {bases['left']} m and the right arm's at {bases['right']} m."
        limits = ""
        if isinstance(self.bridge, _bridge.JointBridge):
            limits = (f"Each chunk must solve in inverse kinematics within the arms' joint limits, with no arm joint "
                      f"moving more than {self.bridge.max_joint_step:g} rad and no gripper more than "
                      f"{self.bridge.max_gripper_step:g} of its travel between two actions.")  # fmt: skip
        return {
            "robot": self.robot.name,
            "state_space": self.robot.state_space,
            "cameras": list(self.camera_roles),
            "frame": getattr(self.robot, "frame_description", frame),
            "limits": getattr(self.robot, "limits_description", limits),
            "imagine": self.server is not None,
            "server": None if self.server is None else self.server.name,
            "control_hz": self.args.control_hz,
            "action_rate_hz": self.args.action_rate_hz,
            "history_seconds": self.request_format.history_seconds,
        }

    # ------------------------------------------------------------ messages

    def send(self, message: dict) -> None:
        line = json.dumps(message, allow_nan=False)
        with self._output_lock:
            self._output.write(line + "\n")
            self._output.flush()

    def handle_line(self, line: str) -> None:
        """One request line: stop and clear_stop at once, everything else queued for the worker."""
        request = json.loads(line)
        op = request.get("op")
        if op == "stop":
            self.stopped.set()
            self.send({"id": request.get("id"), "ok": True, "result": {"stopped": True}})
        elif op == "clear_stop":
            self.stopped.clear()
            self.send({"id": request.get("id"), "ok": True, "result": {"stopped": False}})
        else:
            self._ops.put(request)

    def read_input(self, stream) -> None:
        for line in stream:
            if line.strip():
                try:
                    self.handle_line(line)
                except (json.JSONDecodeError, AttributeError) as error:
                    self.send({"id": None, "ok": False, "error": f"unreadable request: {error}"})
        self.stopped.set()
        self.closing.set()
        self._ops.put(None)

    def work(self) -> None:
        handlers = {"observe": self.op_observe, "state": self.op_state, "cameras": self.op_cameras,
                    "imagine": self.op_imagine, "execute": self.op_execute, "move": self.op_move,
                    "home": self.op_home, "start_episode": self.op_start_episode,
                    "end_episode": self.op_end_episode, "label_episode": self.op_label_episode}  # fmt: skip
        while (request := self._ops.get()) is not None:
            handler = handlers.get(request.get("op"))
            try:
                if handler is None:
                    raise ValueError(f"Unknown op {request.get('op')!r} (known: {sorted(handlers)}).")
                self.send({"id": request.get("id"), "ok": True, "result": handler(request)})
            except Exception as error:
                logger.exception("Op %s failed.", request.get("op"))
                self.send({"id": request.get("id"), "ok": False, "error": f"{type(error).__name__}: {error}"})

    def _on_control(self, function, *arguments):
        """Run `function` on the control thread between ticks and return its result."""
        done: concurrent.futures.Future = concurrent.futures.Future()
        self._control.put((function, arguments, done))
        return done.result()

    # ------------------------------------------------------------ observing

    def _state_result(self, state: np.ndarray) -> dict:
        unified = self.bridge.unified_state(state)
        return {"state_unified": unified.tolist(), "hold_action": unified_actions(unified)[0].tolist()}

    def op_observe(self, request: dict) -> dict:
        cameras = request.get("cameras") or list(_robot.CAMERA_ROLES)
        unknown = sorted(set(cameras) - set(self.camera_roles))
        if unknown:
            raise ValueError(f"Unknown cameras {unknown}; this rig has {list(self.camera_roles)}.")
        current = self._on_control(lambda: self._current)
        unified = self.bridge.unified_state(current.state)
        return {"time_s": current.time_s, "arms": arm_poses(unified), "state_unified": unified.tolist(),
                "images": {role: image_base64(current.images_rgb[role]) for role in cameras}}  # fmt: skip

    def op_state(self, request: dict) -> dict:
        del request
        current = self._on_control(lambda: self._current)
        return {"time_s": current.time_s, **self._state_result(current.state),
                "moving_history_seconds": round(self.history.clock, 3)}  # fmt: skip

    def op_cameras(self, request: dict) -> dict:
        del request
        current = self._on_control(lambda: self._current)
        return {"time_s": current.time_s,
                "images": {role: image_base64(current.images_rgb[role]) for role in _robot.CAMERA_ROLES}}  # fmt: skip

    def op_imagine(self, request: dict) -> dict:
        if self.server is None:
            raise ValueError("This session has no policy server to imagine with.")
        now = str(request.get("now") or "").strip()
        next_step = request.get("next")
        next_step = None if next_step is None or not str(next_step).strip() else str(next_step).strip()
        count = int(request.get("n", 1))
        if not 1 <= count <= 16:
            raise ValueError("n takes 1 to 16 candidates.")
        problems = _link.policy_text_problems(now, next_step, None)
        problems += prompt_style.lint_flora_step(now, name="now")
        if next_step is not None:
            problems += prompt_style.lint_flora_step(next_step, name="next")
        if problems:
            raise ValueError("The Now/Next text breaks the training format: " + " ".join(problems))
        prompt = prompt_style.now_next_prompt(now, next_step)

        def snapshot():
            current = self._current
            past, info = self.history.inputs(current, self.server, self.request_format)
            return current, past, info

        current, past, info = self._on_control(snapshot)
        started = time.monotonic()
        reduced = _client.reduce_request_frames(current, past, self.request_format.source_frame_size,
                                                self._resize_pool)  # fmt: skip
        observation = _client.build_request(self.server, *reduced, prompt, self.request_format)

        def ask(connection: _policy.PolicyServer):
            candidates = connection.generate(observation, count)
            return candidates, connection.futures_jpeg(candidates.session_id) or []

        candidates, futures = self._ask_server(ask)
        frames = len(futures[0]) if futures else 0
        return {
            "prompt": prompt,
            "session_id": candidates.session_id,
            "actions": encode_array(candidates.actions),
            "values": None if candidates.values is None else candidates.values.tolist(),
            "futures_jpeg": [[base64.b64encode(frame).decode("ascii") for frame in candidate] for candidate in futures],
            "future_times_s": [round((index + 1) * FUTURE_SPAN_S / frames, 4) for index in range(frames)],
            "composite_jpeg": image_base64(observation[yam_policy.COMPOSITE_KEY]),
            "history_jpeg": [image_base64(frame) for frame in observation[yam_policy.HISTORY_COMPOSITE_KEY]],
            "history": info,
            "observation_time_s": current.time_s,
            **self._state_result(current.state),
            "seconds": round(time.monotonic() - started, 3),
        }

    def _ask_server(self, ask):
        """`ask(connection)` against the policy server, on its own thread so that it can be given up: when the operator
        stops the episode (`StoppedError`, so ending an episode never waits on the server) or after
        `IMAGINE_TIMEOUT_S` (`TimeoutError`). An abandoned request's thread finishes whenever its reply comes, on a
        connection nothing uses again."""
        if self._server_connection_abandoned:
            old = self.server.connection
            self.server.connection = _policy.PolicyServer(old.address, request_frames=old.request_frames)
            self._server_connection_abandoned = False
        connection = self.server.connection
        answer: concurrent.futures.Future = concurrent.futures.Future()

        def run() -> None:
            try:
                answer.set_result(ask(connection))
            except BaseException as error:
                answer.set_exception(error)

        threading.Thread(target=run, name="imagine", daemon=True).start()
        deadline = time.monotonic() + IMAGINE_TIMEOUT_S
        while True:
            with contextlib.suppress(concurrent.futures.TimeoutError):
                return answer.result(timeout=0.05)
            if self.stopped.is_set():
                self._server_connection_abandoned = True
                raise StoppedError("The operator stopped the episode, so the imagination was dropped.")
            if time.monotonic() > deadline:
                self._server_connection_abandoned = True
                raise TimeoutError(f"The policy server {self.server.name} did not answer within "
                                   f"{IMAGINE_TIMEOUT_S:g} s, so the imagination was dropped; imagine again.")  # fmt: skip

    # ------------------------------------------------------------ motion

    def _current_state(self) -> np.ndarray:
        return self._current.state.copy()

    def _settled_state(self) -> np.ndarray:
        """The robot's state once the arms have been still for `--settle-ticks` (a move right after a chunk or a
        homing waits for them), or an error after `SETTLE_WAIT_S`."""
        deadline = self.clock() + SETTLE_WAIT_S
        while True:
            state, slow_ticks = self._on_control(lambda: (self._current_state(), self.history.slow_ticks))
            if slow_ticks >= self.args.settle_ticks:
                return state
            if self.clock() > deadline:
                raise ValueError(f"The arms are still moving after {SETTLE_WAIT_S:g} s; wait for them to stop.")
            time.sleep(self.control_period_s)

    def _run(self, motion: Motion) -> dict:
        self._control.put((self._start_motion, (motion,), None))
        return motion.done.result()

    def op_execute(self, request: dict) -> dict:
        actions = np.asarray(decode_array(request["actions"]), dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 20:
            raise ValueError(f"execute takes absolute unified actions [steps, 20], got {actions.shape}.")
        if not 1 <= len(actions) <= MAX_EXECUTE_ACTIONS:
            raise ValueError(f"execute takes 1 to {MAX_EXECUTE_ACTIONS} actions ({len(actions)} given).")
        if not np.isfinite(actions).all():
            raise ValueError("The actions are not all finite.")
        chunk = self.bridge.decode(actions, self._on_control(self._current_state))
        if chunk.problem is not None:
            raise ValueError(f"Chunk rejected: {chunk.problem}.")
        return self._run(Motion(chunk.targets, self.args.action_rate_hz, concurrent.futures.Future()))

    def _goal(self, arm: str, start: np.ndarray, position_m, quaternion_wxyz, opening) -> np.ndarray:
        """The unified state with one gripper at a new pose and opening (each part None keeps the current one)."""
        if arm not in ARMS:
            raise ValueError(f"Choose the left or right arm, not {arm!r}.")
        index = ARMS.index(arm)
        goal = start.copy()
        if position_m is not None:
            position = np.asarray(position_m, dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("A position is three finite coordinates in metres.")
            goal[_UNIFIED_POSITION[index]] = position
        if quaternion_wxyz is not None:
            wxyz = np.asarray(quaternion_wxyz, dtype=float)
            if wxyz.shape != (4,) or not np.isfinite(wxyz).all() or abs(np.linalg.norm(wxyz) - 1) > 0.001:
                raise ValueError("An orientation is a unit quaternion in w, x, y, z order.")
            goal[_UNIFIED_QUATERNION[index]] = np.roll(wxyz / np.linalg.norm(wxyz), -1)
        if opening is not None:
            if not 0 <= float(opening) <= 1:
                raise ValueError("A gripper opening runs from 0 (closed) to 1 (open).")
            goal[_UNIFIED_OPENING[index]] = float(opening)
        return goal

    def _path_to(self, arm: str, start_state: np.ndarray, goal: np.ndarray) -> tuple[_bridge.DecodedChunk, str | None]:
        """The chunk taking one gripper from where it is to its pose in `goal` (`move_path`), and why it cannot run,
        or None: the state bridge's checks, then the robot's own reach check when it has one."""
        index = ARMS.index(arm)
        start = self.bridge.unified_state(start_state).astype(np.float64)
        path = move_path(start, arm, goal[_UNIFIED_POSITION[index]], goal[_UNIFIED_QUATERNION[index]],
                         float(goal[_UNIFIED_OPENING[index]]), self.args.action_rate_hz)  # fmt: skip
        chunk = self.bridge.decode(unified_actions(path), start_state)
        problem = chunk.problem
        if problem is None and isinstance(self.bridge, _bridge.EefBridge):
            problem = self._eef_reach_problem(arm, chunk.targets[-1])
        return chunk, problem

    def _eef_reach_problem(self, arm: str, target: np.ndarray) -> str | None:
        """Why an eef robot cannot put `arm` at its pose in the 16D `target`, or None: the robot's own refusal
        (`target_problem`), then inverse kinematics of the rig's arms, seeded from the measured joints when the robot
        reports them (`joint_state`, first checked against the poses measured with them) and from spread seeds."""
        target_problem = getattr(self.robot, "target_problem", None)
        if target_problem is not None and (problem := target_problem(target, arm)) is not None:
            return problem
        if self.arms is None:
            return None
        index = ARMS.index(arm)
        arm_slice = self.arms.arm_slices[arm]
        joint_state = getattr(self.robot, "joint_state", None)
        if joint_state is None:
            seed = np.where(np.isfinite(self.arms.joint_limits), self.arms.joint_limits, 0.0).mean(axis=1)
        else:
            joints, poses = joint_state()
            _bridge.check_arms_match_poses(self.arms, joints, poses)
            seed = np.asarray(joints, dtype=np.float64)[arm_slice]
        _, converged = self.arms.solve_arm(
            arm, target[_bridge.EEF_POSITIONS[index]], target[_bridge.EEF_QUATERNIONS[index]], seed,
            _serial_chain.restart_seeds(seed, self.arms.joint_limits),
        )  # fmt: skip
        return None if converged else f"inverse kinematics finds no joints putting the {arm} gripper at that pose"

    def op_move(self, request: dict) -> dict:
        arm = request["arm"]
        if arm not in ARMS:
            raise ValueError(f"Choose the left or right arm, not {arm!r}.")
        delta, position, quaternion, opening = (request.get(key) for key in ("delta_m", "position_m",
                                                                             "quaternion_wxyz", "opening"))  # fmt: skip
        if (delta is not None) + (position is not None) + (opening is not None) != 1:
            raise ValueError("A move is one of a translation, a target pose or a gripper opening.")
        if quaternion is not None and position is None:
            raise ValueError("A target orientation goes with a target position.")
        start_state = self._settled_state()
        start = self.bridge.unified_state(start_state).astype(np.float64)
        if request.get("start") is not None:
            previewed = np.asarray(request["start"], dtype=np.float64)
            for name in ARMS:
                errors = pose_errors(start, previewed, name)
                if any(error > limit for error, limit in zip(errors, START_TOLERANCE, strict=True)):
                    raise ValueError("The arms moved after the preview. Request a fresh one.")
        if delta is not None:
            delta = np.asarray(delta, dtype=float)
            if delta.shape != (3,) or not np.isfinite(delta).all():
                raise ValueError("A translation is three finite coordinates in metres.")
            position = start[_UNIFIED_POSITION[ARMS.index(arm)]] + delta
        goal = self._goal(arm, start, position, quaternion, opening)
        distance, turn_deg = check_move_size(start, goal, arm)
        chunk, problem = self._path_to(arm, start_state, goal)
        if problem is not None:
            raise ValueError(f"The move cannot run: {problem}.")
        summary = {"arm": arm, "start": start.tolist(), "goal": goal.tolist(), "start_pose": arm_poses(start)[arm],
                   "goal_pose": arm_poses(goal)[arm], "distance_m": round(distance, 4), "turn_deg": round(turn_deg, 1),
                   "seconds": round((len(chunk.targets) - 1) / self.args.action_rate_hz, 2)}  # fmt: skip
        if request.get("preflight"):
            return {"executed": False, **summary}
        done = self._run(Motion(chunk.targets, self.args.action_rate_hz, concurrent.futures.Future(), kind="move",
                                action_id=str(request.get("action_id") or uuid.uuid4().hex),
                                stop_when_blocked=True))  # fmt: skip
        reached = np.asarray(done["state_unified"], dtype=np.float64)
        errors = pose_errors(reached, goal, arm)
        return {"executed": True, **summary, "ended": done["ended"], "arms": arm_poses(reached),
                "reached": done["ended"].startswith("finished") and all(
                    error <= limit for error, limit in zip(errors, REACHED_TOLERANCE, strict=True)),
                "position_error_m": round(errors[0], 4), "orientation_error_deg": round(errors[1], 2),
                "opening_error": round(errors[2], 3)}  # fmt: skip

    def op_home(self, request: dict) -> dict:
        del request

        def home() -> dict:
            if self.stopped.is_set():
                raise StoppedError("The operator stopped the episode; motion is off until the next one.")
            action_id = uuid.uuid4().hex
            if self.recording is not None:
                self.recording.motion_started(action_id, "home", time.time())
            try:
                _client.go_to_start(self.robot, _client.start_pose_from_env())
            finally:
                self.robot.hold()
                if self.recording is not None:
                    self.recording.motion_finished(action_id, 0, time.time())
            self.history = self._new_history()
            return {"homed": True}

        return self._on_control(home)

    # ------------------------------------------------------------ episodes

    def op_start_episode(self, request: dict) -> dict:
        def start() -> dict:
            self.history = self._new_history()
            if self.recording is not None:
                self.recording.start(int(request["index"]), request.get("info") or {}, time.time())
            return {"episode": request["index"]}

        return self._on_control(start)

    def op_end_episode(self, request: dict) -> dict:
        def end() -> dict:
            if self.recording is not None:
                self.recording.end(int(request["index"]), time.time())
            return {"episode": request["index"]}

        return self._on_control(end)

    def op_label_episode(self, request: dict) -> dict:
        if self.recording is not None:
            self._on_control(self.recording.label, int(request["index"]), str(request["outcome"]))
        return {"episode": request["index"], "outcome": request["outcome"]}

    # ------------------------------------------------------------ motion on the control thread

    def _start_motion(self, motion: Motion) -> None:
        if self.stopped.is_set():
            motion.done.set_exception(
                StoppedError("The operator stopped the episode; motion is off until the next one.")
            )
            return
        try:
            converged = np.ones((len(motion.targets), 2), bool)
            problem = self.bridge.check(motion.targets, converged, self._current.state)
        except Exception as error:
            motion.done.set_exception(error)
            return
        if problem is not None:
            motion.done.set_exception(ValueError(f"Chunk rejected from where the arms are now: {problem}."))
            return
        if self.recording is not None:
            self.recording.motion_started(motion.action_id, motion.kind, time.time())
        motion.start_s = self.clock()
        self._motion = motion

    def _finish_motion(self, *, reason: str, error: Exception | None = None) -> None:
        motion, self._motion = self._motion, None
        try:
            self.robot.hold()
        except Exception as hold_error:
            error = error or hold_error
        elapsed = motion.times_s[-1] if motion.times_s else 0.0
        executed = min(len(motion.targets), math.floor(elapsed * motion.rate_hz + 1e-6) + 1)
        if self.recording is not None:
            self.recording.motion_finished(motion.action_id, executed, time.time())
        if error is not None:
            motion.done.set_exception(error)
            return
        duration_s = yam_policy.plan_duration_s(len(motion.targets), motion.rate_hz)
        unified = (np.stack([self.bridge.unified_state(state) for state in motion.states])
                   if motion.states else np.zeros((0, 16), np.float32))  # fmt: skip
        motion.done.set_result({
            "ended": reason,
            "actions_given": len(motion.targets),
            "actions_commanded": executed,
            "planned_seconds": round(duration_s, 3),
            "elapsed_seconds": round(elapsed, 3),
            "measured_times_s": encode_array(np.asarray(motion.times_s, np.float32)),
            "measured_actions": encode_array(unified_actions(unified) if len(unified) else np.zeros((0, 20))),
            **self._state_result(self._current.state),
        })  # fmt: skip

    def _blocked_error_m(self, motion: Motion, plan_time: float) -> float | None:
        """How far a blocked gripper is from the nearest pose the move had it at within the last `MAX_TRACKING_LAG_S`
        (metres), or None when neither is blocked (see `MAX_TRACKING_ERROR_M`)."""
        measured = self.bridge.unified_state(self._current.state)
        times = [*np.arange(max(0.0, plan_time - MAX_TRACKING_LAG_S), plan_time, 1.0 / motion.rate_hz), plan_time]
        commanded = [self.bridge.unified_state(self.bridge.sample(motion.targets, time_s, motion.rate_hz))
                     for time_s in times]  # fmt: skip
        earlier = None
        if plan_time >= MAX_TRACKING_LAG_S:
            index = int(np.argmin(np.abs(np.asarray(motion.times_s) - (plan_time - MAX_TRACKING_LAG_S))))
            earlier = self.bridge.unified_state(motion.states[index])
        for position in _UNIFIED_POSITION:
            error_m = min(float(np.linalg.norm(pose[position] - measured[position])) for pose in commanded)
            if error_m <= MAX_TRACKING_ERROR_M or earlier is None:
                continue
            if float(np.linalg.norm(measured[position] - earlier[position])) < MIN_TRACKING_PROGRESS_M:
                return error_m
        return None

    def _tick_motion(self, now: float) -> None:
        motion = self._motion
        if self.stopped.is_set():
            self._finish_motion(reason="stopped by the operator")
            return
        plan_time = now - motion.start_s
        duration_s = yam_policy.plan_duration_s(len(motion.targets), motion.rate_hz)
        target = self.bridge.sample(motion.targets, plan_time, motion.rate_hz)
        motion.times_s.append(plan_time)
        motion.states.append(self._current.state.copy())
        if motion.stop_when_blocked:
            error_m = self._blocked_error_m(motion, plan_time)
            if error_m is not None:
                # The move ends where the arms are and reports it (not reached); a robot that is merely imprecise
                # stalls like this too, so the session goes on.
                self._finish_motion(reason=f"blocked: a gripper stopped {1000 * error_m:.0f} mm from where the move "
                                    "had it, and the arms hold there")  # fmt: skip
                return
        if plan_time >= duration_s:
            if motion.end_s is None:
                motion.end_s = now
                self.history.slow_ticks = 0
            settled = self.history.slow_ticks >= self.args.settle_ticks
            if settled or now - motion.end_s >= self.args.settle_timeout_s:
                self._finish_motion(reason="finished" if settled else "finished (arms still moving at the timeout)")
                return
        try:
            self.robot.command(target)
        except _robot.RobotFaultError as fault:
            self.stopped.set()
            self._finish_motion(reason="robot fault", error=RuntimeError(f"Robot fault: {fault}. Motion is off until "
                                                                         "the next episode."))  # fmt: skip

    def run(self) -> None:
        """The control loop: observe every tick, record it, follow the running chunk, and run control-thread work."""
        self._current = self.robot.observe()
        self.history.observe(self._current, commanded=False)
        threading.Thread(target=self.work, name="ops", daemon=True).start()
        self.send({"ready": self.capabilities()})
        while not self.closing.is_set() or self._motion is not None:
            tick_started = self.clock()
            while self._motion is None:
                try:
                    function, arguments, done = self._control.get_nowait()
                except queue.Empty:
                    break
                try:
                    result = function(*arguments)
                    if done is not None:
                        done.set_result(result)
                except Exception as error:
                    if done is None:
                        raise
                    done.set_exception(error)
            current = self.robot.observe()
            self._current = current
            self.history.observe(current, commanded=self._motion is not None)
            if self.recording is not None:
                self.recording.tick(current, self.bridge.request_state(current.state)[0], time.time())
            if self._motion is not None:
                self._tick_motion(self.clock())
            time.sleep(max(0.0, self.control_period_s - (self.clock() - tick_started)))

    def close(self) -> None:
        self._resize_pool.shutdown(wait=False)
        if self.recording is not None:
            self.recording.close(time.time())


def protocol_stream() -> io.TextIOWrapper:
    """The service's reply stream: a copy of stdout, with stdout itself pointed at stderr. The robot's libraries print
    to stdout (the xArm env on every reset, C code too), and a stray line there would break the JSON-line protocol."""
    sys.stdout.flush()
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return replies


def serve(args, robot: _robot.Robot, output) -> int:
    """The rig client's `service` mode: serve one ASPIRE session on `robot` until stdin closes, replying on `output`,
    then put the arms down when the rig file asks (`--rest-at-end`, on a robot with a rest pose). The policy server is
    HARNESS_SERVER_ADDRESS's (none: no `imagine`), and `--rig-rollout` the recording's directory (none: no
    recording)."""
    request_format = _client.request_format_from(args)
    rig_arms = _client.rig_arms(args)
    arms = None if rig_arms is None else _bridge.bimanual_arms(rig_arms)
    server = None
    if address := os.environ.get("HARNESS_SERVER_ADDRESS"):
        server = _client.Server(os.environ.get("HARNESS_SERVER", address), address, robot, arms=rig_arms,
                                request_format=request_format)  # fmt: skip
    set_speed_limits = getattr(robot, "set_speed_limits", None)
    if set_speed_limits is not None:
        set_speed_limits(on=True)
    recording = None
    if args.rig_rollout is not None:
        roles = (*_robot.CAMERA_ROLES, *getattr(robot, "extra_camera_roles", ()))
        settings = json.loads(os.environ.get("HARNESS_ASPIRE_SETTINGS") or "{}")
        recording = _recording.AspireRecording(
            args.rig_rollout.expanduser(), roles=roles, fps=args.control_hz, settings=settings,
            writer_factory=functools.partial(_recording.PlayableMp4Writer, crf=args.video_crf,
                                             preset=args.video_preset))  # fmt: skip
    service = ToolService(args, robot, agent_bridge(robot.state_space, arms, args), request_format, arms=arms,
                          server=server, recording=recording, output=output)  # fmt: skip
    threading.Thread(target=service.read_input, args=(sys.stdin,), name="input", daemon=True).start()
    try:
        service.run()
        if args.rest_at_end and getattr(robot, "rest", None) is not None:
            # As the rig client ends a trial: the arms fold down rather than hold where the session left them.
            print("Resting the arms...", file=sys.stderr, flush=True)
            robot.rest()
    finally:
        service.close()
    return 0
