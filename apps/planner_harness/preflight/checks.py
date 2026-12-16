"""The setup checks: what code and numbers can tell about a rig's integration, before anyone looks at the robot.

They run against the rig's own Robot adapter and policy server, the same way the rig client uses them, and each says
what it measured and, when it fails, the usual fix. Two places run them: the console's Setup page (through the client's
`setup` mode) and the command an integrator's coding agent runs while it writes the adapter
(`python -m apps.planner_harness.preflight`). The motion-free checks never move the robot; the motion checks hold the
pose, then run the arm test (`arm_test.py`) and measure how the arms followed it.
"""

import dataclasses
import itertools
import socket
import threading
import time
from typing import Any

import numpy as np

from apps.planner_harness import config as _config
from apps.planner_harness.preflight import arm_test as _arm_test
from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import history as _history
from apps.planner_harness.rig_client import robot as _robot
from apps.planner_harness.rig_client import state_bridge as _bridge

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"
SAMPLE_S = 2.0

# Each check: id -> (group, title, the usual fix when it fails).
CHECKS = {
    "server": (
        "Connection",
        "Policy server",
        "Start the server, or correct its address in the rig file. The message says which part of the server's "
        "metadata this client cannot use.",
    ),
    "observe": (
        "Cameras",
        "Observations",
        "Robot.observe() must return an Observation with all three cameras (top, left_wrist, right_wrist) as "
        "uint8 RGB [height, width, 3] and the state.",
    ),
    "image_content": (
        "Cameras",
        "Image content",
        "A camera returns a blank, black or white picture: check that the adapter reads the right "
        "device and returns the frame it captured, not a buffer before the first frame arrives.",
    ),
    "letterbox": (
        "Cameras",
        "Padding",
        "A camera's picture has black bars: return the camera's own frame. The client resizes and crops itself.",
    ),
    "frames_update": (
        "Cameras",
        "Fresh frames",
        "A camera returns the same picture on every call: the adapter must return the newest frame, "
        "not a cached one (check its capture thread).",
    ),
    "observe_rate": (
        "Cameras",
        "Observation rate",
        "Robot.observe() is too slow for the history the policy reads: return the newest frames and "
        "state without waiting for new ones (capture on background threads).",
    ),
    "clock": (
        "Timing",
        "Timestamps",
        "Observation.time_s must be seconds on one steady clock (time.monotonic()), increasing with each observation.",
    ),
    "state_shape": (
        "State",
        "State layout",
        "The state must be 16 finite values for bimanual_eef (per arm: position, quaternion x y z w, "
        "gripper), or for joints per arm its joint angles then its gripper (the rig file's arms).",
    ),
    "units": (
        "State",
        "Units",
        "Positions must be metres (a gripper is well within 2 m of the left arm's base), not millimetres.",
    ),
    "quaternions": ("State", "Orientations", "Each arm's orientation must be a unit quaternion in x, y, z, w order."),
    "grippers": ("State", "Gripper range", "Gripper openings must run from 0 (closed) to 1 (open)."),
    "arm_order": (
        "State",
        "Arm order",
        "The left arm comes first in the state and sits on +y (the robot's left): the left gripper's y must "
        "be greater than the right's. Swap the arms' blocks in the adapter or fix the frame's y axis.",
    ),
    "state_at_rest": (
        "State",
        "State at rest",
        "The state moves while the arms are still: the arms drifted during the check, or the adapter "
        "reports a noisy or stale state.",
    ),
    "policy_reply": ("Inference", "Policy reply", "The server refused the request or failed: its message says why."),
    "chunk_anchored": (
        "Inference",
        "Chunk starts at the arms",
        "The policy's first action is far from where the arms are: the state the adapter reports is in "
        "a different frame or layout than the policy reads (see the State checks).",
    ),
    "chunk_speed": (
        "Inference",
        "Chunk speed",
        "The policy asked for a fast jump between two actions: on a rig whose state checks pass this "
        "usually means the views or the state confused the model; look at Setup's crops and cameras.",
    ),
    "values": (
        "Inference",
        "Values for best of N",
        "This server is listed with best of N, which picks by value, but returned no values: point the rig "
        "file at a server with a value expert or set its candidates to 1.",
    ),
    "hold": (
        "Motion",
        "Hold",
        "Commanding the arms' own pose moved them: the adapter's targets are in a different frame or layout from "
        "its state, or command() does not reach its targets.",
    ),
    "arm_tracking": (
        "Motion",
        "Arm test tracking",
        "The arms did not follow the arm test's path: check the adapter's command() (target "
        "layout, gains) and that the arm that moved was the one commanded.",
    ),
}


@dataclasses.dataclass(frozen=True)
class Result:
    id: str
    status: str
    detail: str

    def as_json(self) -> dict[str, Any]:
        group, title, fix = CHECKS[self.id]
        return {"id": self.id, "group": group, "title": title, "status": self.status, "detail": self.detail,
                "fix": fix if self.status in (FAIL, WARN) else ""}  # fmt: skip


@dataclasses.dataclass
class Target:
    """What the checks run against: the robot (the adapter, camera roles applied), the server the rig uses by default
    and the client's request format."""

    robot: _robot.Robot
    server_name: str
    server_address: str
    request_format: _client.RequestFormat
    arms: _config.RigArms | None
    candidates: int = 1
    record_hz: float = 15.0
    action_rate_hz: float = 30.0


@dataclasses.dataclass
class Report:
    results: list[Result]
    server: _client.Server | None = None
    samples: list[_robot.Observation] = dataclasses.field(default_factory=list)

    @property
    def failed(self) -> list[str]:
        return [result.id for result in self.results if result.status == FAIL]


def _eef_unified(state: np.ndarray) -> np.ndarray:
    """A bimanual_eef robot's state (per arm: position, quaternion, gripper) in the unified 16D layout."""
    return np.concatenate([state[0:3], state[8:11], state[3:7], state[11:15], state[[7, 15]]])


def _sample(robot: _robot.Robot, rate_hz: float, seconds: float) -> tuple[list[_robot.Observation], list[float]]:
    observations, walls = [], []
    started = time.monotonic()
    while time.monotonic() - started < seconds or len(observations) < 3:
        tick = time.monotonic()
        observations.append(robot.observe())
        walls.append(time.monotonic())
        time.sleep(max(0.0, 1.0 / rate_hz - (time.monotonic() - tick)))
    return observations, walls


def _camera_checks(samples: list[_robot.Observation]) -> list[Result]:
    results, blank = [], set()
    problems = []
    for role in _robot.CAMERA_ROLES:
        frame = samples[-1].images_rgb[role].astype(np.float32)
        mean, spread = frame.mean(), frame.std()
        if spread < 0.5 or mean < 3 or mean > 252:
            blank.add(role)
            problems.append(f"{role} is {'black' if mean < 3 else 'white' if mean > 252 else 'one flat colour'}")
    results.append(Result("image_content", FAIL if problems else PASS,
                          "; ".join(problems) or "all three cameras show a picture"))  # fmt: skip
    padded = []
    for role in _robot.CAMERA_ROLES:
        if role in blank:
            continue
        frame = samples[-1].images_rgb[role]
        height, width = frame.shape[:2]
        band_rows, band_columns = max(1, height // 25), max(1, width // 25)
        edges = {"top": frame[:band_rows], "bottom": frame[-band_rows:], "left": frame[:, :band_columns],
                 "right": frame[:, -band_columns:]}  # fmt: skip
        bars = [side for side, band in edges.items() if band.max() < 8]
        if bars:
            padded.append(f"{role} ({', '.join(bars)})")
    results.append(Result("letterbox", WARN if padded else PASS,
                          f"black bars on {'; '.join(padded)}" if padded else "no black bars"))  # fmt: skip
    frozen = []
    for role in _robot.CAMERA_ROLES:
        if role in blank:
            continue
        frames = [sample.images_rgb[role] for sample in samples]
        repeats = sum(np.array_equal(a, b) for a, b in itertools.pairwise(frames))
        if repeats > (len(frames) - 1) / 2:
            frozen.append(f"{role} repeated {repeats} of {len(frames) - 1} frames")
    results.append(Result("frames_update", FAIL if frozen else PASS,
                          "; ".join(frozen) or f"every camera changes between observations ({len(samples)} sampled)"))  # fmt: skip
    return results


def _timing_checks(robot: _robot.Robot, samples: list[_robot.Observation], walls: list[float],
                   record_hz: float) -> list[Result]:  # fmt: skip
    started = time.monotonic()
    calls = 6
    for _ in range(calls):
        robot.observe()
    rate = calls / (time.monotonic() - started)
    results = [Result("observe_rate", PASS if rate >= record_hz else FAIL,
                      f"{rate:.0f} observations per second (the client's history needs {record_hz:.0f})")]  # fmt: skip
    times = np.array([sample.time_s for sample in samples])
    steps = np.diff(times)
    ratio = (times[-1] - times[0]) / max(walls[-1] - walls[0], 1e-6)
    if (steps <= 0).any():
        results.append(Result("clock", FAIL, "time_s went backwards or repeated between observations"))
    elif not 0.8 <= ratio <= 1.25:
        results.append(Result("clock", FAIL, f"time_s advanced {ratio:.3g} s per second of wall time"))
    else:
        results.append(Result("clock", PASS, f"time_s advances {ratio:.2f} s per second"))
    return results


def _state_checks(
    robot: _robot.Robot, samples: list[_robot.Observation], server: _client.Server | None, arms: _config.RigArms | None
) -> list[Result]:
    states = [np.asarray(sample.state, dtype=np.float64) for sample in samples]
    size = _bridge.state_dim(robot.state_space, arms)
    shape_ok = all(state.shape == (size,) and np.isfinite(state).all() for state in states)
    results = [Result("state_shape", PASS if shape_ok else FAIL,
                      f"{size} finite values ({robot.state_space})" if shape_ok
                      else f"expected {size} finite values for {robot.state_space}, got {states[-1].shape}")]  # fmt: skip
    if not shape_ok:
        return results
    if robot.state_space == "bimanual_eef":
        unified = [_eef_unified(state) for state in states]
    elif server is not None:
        unified = [server.bridge.unified_state(state) for state in states]
    else:
        reason = "needs the policy server, whose state bridge turns the joints into poses (see Policy server)"
        return results + [Result(check, SKIP, reason) for check in ("units", "quaternions", "grippers", "arm_order",
                                                                   "state_at_rest")]  # fmt: skip
    current = unified[-1]
    farthest = float(np.abs(current[0:6]).max())
    results.append(Result("units", PASS if farthest <= 2.0 else FAIL,
                          f"the farthest gripper coordinate is {farthest:.3g} from the left arm's base"
                          + ("" if farthest <= 2.0 else " (millimetres?)")))  # fmt: skip
    norms = np.linalg.norm(np.stack([current[6:10], current[10:14]]), axis=1)
    unit = bool(np.all(np.abs(norms - 1.0) < 0.01))
    results.append(Result("quaternions", PASS if unit else FAIL,
                          f"quaternion lengths {norms.round(3).tolist()}" + ("" if unit else " (must be 1)")))  # fmt: skip
    grippers = current[14:16]
    in_range = bool(np.all((grippers >= -0.05) & (grippers <= 1.05)))
    results.append(Result("grippers", PASS if in_range else FAIL,
                          f"left {grippers[0]:.2f}, right {grippers[1]:.2f} (0 closed, 1 open)"))  # fmt: skip
    left_y, right_y = current[1], current[4]
    results.append(Result("arm_order", PASS if left_y > right_y else FAIL,
                          f"left gripper at y {left_y:.3f}, right at y {right_y:.3f}"))  # fmt: skip
    positions = np.stack([state[0:6] for state in unified])
    drift = float(np.abs(positions - positions.mean(axis=0)).max())
    results.append(Result("state_at_rest", PASS if drift <= 0.003 else WARN,
                          f"positions varied by {drift * 1000:.1f} mm over {SAMPLE_S:.0f} s"))  # fmt: skip
    return results


def _inference_checks(
    target: Target, server: _client.Server, samples: list[_robot.Observation], walls: list[float]
) -> list[Result]:
    # The history runs on the sampling's own clock, so a fault of the robot's clock fails the clock check alone.
    history = _history.History(SAMPLE_S + 2.0)
    for sample, wall in zip(samples, walls, strict=True):
        history.push(wall, sample.images_rgb, sample.state, sample.time_s)
    current = samples[-1]
    try:
        past = _client.history_inputs(history, walls[-1], current, server, target.request_format)
        if past is None:
            raise ValueError(f"{SAMPLE_S} s of observations do not cover the {target.request_format.history_seconds} s "
                             "history a request carries")  # fmt: skip
        request = _client.build_request(server, current, past, "Hold still.", target.request_format)
        started = time.monotonic()
        candidates = server.connection.generate(request, target.candidates)
        latency = time.monotonic() - started
    except Exception as error:
        return [Result("policy_reply", FAIL, f"{type(error).__name__}: {error}")]
    results = [Result("policy_reply", PASS, f"{len(candidates.actions)} candidate(s) in {latency:.1f} s")]
    actions = np.asarray(candidates.actions[0], dtype=np.float64)
    unified = server.bridge.unified_state(current.state)
    offset = max(np.linalg.norm(actions[0, 0:3] - unified[0:3]), np.linalg.norm(actions[0, 3:6] - unified[3:6]))
    results.append(Result("chunk_anchored", PASS if offset <= 0.03 else FAIL,
                          f"the first action is {offset * 100:.1f} cm from the arms"))  # fmt: skip
    steps = np.diff(actions[:, 0:6].reshape(len(actions), 2, 3), axis=0)
    fastest = float(np.linalg.norm(steps, axis=2).max()) if len(actions) > 1 else 0.0
    results.append(Result("chunk_speed", PASS if fastest <= 0.01 else WARN,
                          f"the largest move between two actions is {fastest * 1000:.1f} mm"))  # fmt: skip
    if target.candidates > 1:
        ok = candidates.values is not None
        results.append(Result("values", PASS if ok else FAIL,
                              "values for every candidate" if ok else "no values returned"))  # fmt: skip
    return results


def motion_free(target: Target) -> Report:
    """Every check that needs no motion. The camera, timing and state checks need only the robot; the rest need the
    server too."""
    server, results = None, []
    try:
        # The websocket client waits for a server that is down; a refused connection should fail the check instead.
        host, _, port = target.server_address.rpartition(":")
        socket.create_connection((host, int(port)), timeout=5).close()
        server = _client.Server(target.server_name, target.server_address, target.robot,
                                arms=target.arms, request_format=target.request_format)  # fmt: skip
        results.append(Result("server", PASS, f"{target.server_name} at {target.server_address} takes "
                              f"{target.robot.state_space} state, Now/Next prompts and the client's crops"))  # fmt: skip
    except Exception as error:
        results.append(Result("server", FAIL, f"{target.server_name} at {target.server_address}: {error}"))
    try:
        samples, walls = _sample(target.robot, target.record_hz, SAMPLE_S)
    except Exception as error:
        results.append(Result("observe", FAIL, f"{type(error).__name__}: {error}"))
        return Report(results, server)
    shapes = ", ".join(f"{role} {samples[-1].images_rgb[role].shape[1]}x{samples[-1].images_rgb[role].shape[0]}"
                       for role in _robot.CAMERA_ROLES)  # fmt: skip
    results.append(Result("observe", PASS, f"{len(samples)} observations: {shapes}"))
    results += _camera_checks(samples)
    results += _timing_checks(target.robot, samples, walls, target.record_hz)
    results += _state_checks(target.robot, samples, server, target.arms)
    if server is not None and not any(r.status == FAIL for r in results if CHECKS[r.id][0] == "State"):
        results += _inference_checks(target, server, samples, walls)
    else:
        reason = "needs the server" if server is None else "needs the State checks to pass"
        results += [Result(check, SKIP, reason) for check in ("policy_reply", "chunk_anchored", "chunk_speed")]
    return Report(results, server, samples)


class _Follower:
    """Samples the arms' unified state while the motion checks run, one list per phase."""

    def __init__(self, robot: _robot.Robot, server: _client.Server, rate_hz: float = 30.0) -> None:
        self._robot, self._server, self._period = robot, server, 1.0 / rate_hz
        self.phases: list[list[np.ndarray]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="follower", daemon=True)

    def next_phase(self) -> None:
        self.phases.append([])

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            if self.phases:
                self.phases[-1].append(self._server.bridge.unified_state(self._robot.observe().state))

    def __enter__(self) -> "_Follower":
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def robot_targets(server: _client.Server, actions: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Unified actions -> the robot's targets through the server's state bridge, refused when unsafe to run."""
    chunk = server.bridge.decode(actions, state)
    if chunk.problem:
        raise ValueError(f"The arm test's motion is unsafe to run: {chunk.problem}")
    return chunk.targets


def follow(target: Target, server: _client.Server, targets: np.ndarray, stop: threading.Event) -> int:
    """Command `targets` at the policy's action rate, as the control loop does a plan."""
    return _robot.follow_plan(target.robot, targets, target.action_rate_hz, stop, sample=server.bridge.sample)


def with_motion(target: Target, server: _client.Server, say, stop: threading.Event | None = None) -> list[Result]:
    """Hold the current pose for a second, then run the arm test; both measured against what was commanded."""
    stop = stop or threading.Event()
    robot = target.robot
    start_state = robot.observe().state
    start = server.bridge.unified_state(start_state)
    steps = round(target.action_rate_hz)
    say("Holding the arms' pose for a second")
    hold = np.repeat(_arm_test.hold_action(start)[None], steps, axis=0)
    follow(target, server, robot_targets(server, hold, start_state), stop)
    time.sleep(0.3)
    after = server.bridge.unified_state(robot.observe().state)
    drift = max(np.linalg.norm(after[0:3] - start[0:3]), np.linalg.norm(after[3:6] - start[3:6]))
    results = [Result("hold", PASS if drift <= 0.005 else FAIL, f"the arms moved {drift * 1000:.1f} mm while holding")]
    if drift > 0.005:
        return [*results, Result("arm_tracking", SKIP, "needs Hold to pass")]
    test = _arm_test.phases(after, target.action_rate_hz)
    _arm_test.check_steps(test, after)
    with _Follower(robot, server) as follower:

        def say_phase(text: str) -> None:
            follower.next_phase()
            say(text)

        def to_targets(actions: np.ndarray) -> np.ndarray:
            return robot_targets(server, actions, robot.observe().state)

        finished = _arm_test.run(test, to_targets, lambda t: follow(target, server, t, stop), say_phase, stop)
        time.sleep(0.3)
    robot.hold()
    if not finished:
        return [*results, Result("arm_tracking", SKIP, "the arm test was stopped")]
    report = _arm_test.tracking(test, follower.phases)
    worst_path = max((v for k, v in report.items() if k.endswith("_path_m")), default=0.0)
    worst_still = max((v for k, v in report.items() if k.endswith("_other_arm_m")), default=0.0)
    ok = worst_path <= 0.015 and worst_still <= 0.005
    results.append(Result("arm_tracking", PASS if ok else FAIL,
                          f"the moving arm stayed within {worst_path * 1000:.1f} mm of its path; the other arm moved "
                          f"{worst_still * 1000:.1f} mm"))  # fmt: skip
    return results
