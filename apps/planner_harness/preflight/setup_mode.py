"""The rig client's `setup` mode: what the console's Setup page shows and runs, never the policy.

It runs the motion-free setup checks, then streams the cameras and the arms' state, and runs the arm test when the
page asks. It speaks lines on stdout, which the console reads through the launcher:

- `Setup check {json}` per check, then `Setup checks done {json}` with the failed ids;
- `Setup layout {json}`: each camera's frame size and crop (`client.crop_layout`);
- `Setup frame ROLE BASE64-JPEG` and `Setup state {json}` about twice a second;
- `Arm test: ...` as the arm test runs (it homes the arms first), ending with `Arm test: done`, `Arm test: stopped` or `Arm test refused: ...`.

Its console takes `arm_test`, `p` (stop the arm test: the arms hold), `home` (to where episodes start), `start_pose
JSON` (the Setup page's new start pose, or null), `go_start` (move there, answering `Start pose: reached` or `Start
pose refused: ...`) and `q` (end setup). `Setup state` lines carry the robot's measured state too, for the page to
capture as a start pose.
"""

import argparse
import base64
import io
import json
import os
import sys
import threading

import numpy as np
from PIL import Image

from apps.planner_harness.preflight import arm_test as _arm_test
from apps.planner_harness.preflight import checks as _checks
from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import robot as _robot

FRAME_PERIOD_S = 0.5
# Streamed frames are scaled down to this width: enough to place a crop, small enough for a pipe.
FRAME_WIDTH = 640


class Lines:
    """Whole lines on stdout from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __call__(self, line: str) -> None:
        with self._lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()


def _jpeg(frame: np.ndarray) -> str:
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    if image.width > FRAME_WIDTH:
        image = image.resize((FRAME_WIDTH, round(image.height * FRAME_WIDTH / image.width)), Image.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def _stream(robot: _robot.Robot, server: _client.Server | None, say: Lines, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            observation = robot.observe()
            for role in _robot.CAMERA_ROLES:
                say(f"Setup frame {role} {_jpeg(observation.images_rgb[role])}")
            if server is not None:
                unified = server.bridge.unified_state(observation.state)
                say("Setup state " + json.dumps({"unified": np.round(unified, 4).tolist(),
                                                 "state": np.round(observation.state, 4).tolist()}))  # fmt: skip
        except Exception as error:
            say(f"Setup stream error: {type(error).__name__}: {error}")
        stop.wait(FRAME_PERIOD_S)


def target_from(args: argparse.Namespace, robot: _robot.Robot) -> _checks.Target:
    """The checks' target as the launcher started the client: its default server (HARNESS_SERVER) and best of N."""
    servers = json.loads(os.environ.get("HARNESS_SERVERS") or "{}")
    name = os.environ.get("HARNESS_SERVER") or args.server_address
    return _checks.Target(
        robot=robot,
        server_name=name,
        server_address=servers.get(name, {}).get("address", name),
        request_format=_client.request_format_from(args),
        arms=_client.rig_arms(args),
        candidates=int(os.environ.get("HARNESS_CANDIDATES", args.candidates)),
        action_rate_hz=args.action_rate_hz,
    )


def _arm_test_run(target: _checks.Target, server: _client.Server, say: Lines, stop: threading.Event,
                  start: np.ndarray | None = None) -> None:  # fmt: skip
    """Move the arms to where episodes start (`start`, else the adapter's home), then run the arm test from there: its
    circles are planned around the start pose, and other poses (the folded rest pose above all) leave the solver no
    room."""
    robot = target.robot
    say("Arm test: homing the arms first")
    _client.go_to_start(robot, start)
    if stop.is_set():
        robot.hold()
        say("Arm test: stopped")
        return
    state = robot.observe().state
    unified = server.bridge.unified_state(state)
    test = _arm_test.phases(unified, target.action_rate_hz)
    _arm_test.check_steps(test, unified)

    def to_targets(actions: np.ndarray) -> np.ndarray:
        return _checks.robot_targets(server, actions, robot.observe().state)

    finished = _arm_test.run(test, to_targets, lambda t: _checks.follow(target, server, t, stop), say, stop)
    robot.hold()
    say("Arm test: done" if finished else "Arm test: stopped")


def run(args: argparse.Namespace, robot: _robot.Robot, console: _client.LineConsole) -> int:
    say = Lines()
    target = target_from(args, robot)
    say(f"Setup: checking {robot.name} with server {target.server_name} ({target.server_address})")
    report = _checks.motion_free(target)
    for result in report.results:
        say("Setup check " + json.dumps(result.as_json()))
    say("Setup checks done " + json.dumps({"failed": report.failed}))
    server = report.server
    if report.samples:
        current = report.samples[-1]
        shapes = {role: current.images_rgb[role].shape[:2] for role in _robot.CAMERA_ROLES}
        geometry = None if server is None else server.crop_geometry
        layout = {
            "frames": {role: list(shape) for role, shape in shapes.items()},
            "crops": _client.crop_layout(target.request_format, geometry, shapes) if server is not None else None,
            "server_ok": server is not None,
        }
        say("Setup layout " + json.dumps(layout))
    start = _client.start_pose_from_env()
    stop_stream = threading.Event()
    streamer = threading.Thread(target=_stream, args=(robot, server, say, stop_stream), name="stream", daemon=True)
    streamer.start()
    try:
        while True:
            line = console.wait()
            if line == "q":
                return 0
            if line in ("p", ""):
                continue
            if line == "home":
                _client.go_to_start(robot, start)
                say("Homed.")
            elif line.startswith("start_pose "):
                value = json.loads(line.removeprefix("start_pose "))
                start = None if value is None else np.asarray(value, dtype=np.float32)
                say("Start pose: set" if start is not None else "Start pose: cleared, the adapter's home is used")
            elif line == "go_start":
                problem = None if start is None or server is None else _client.start_pose_problem(robot, server, start)
                if start is None or server is None or problem:
                    say(
                        f"Start pose refused: {problem or ('no start pose is set' if start is None else 'the checks failed')}."
                    )
                    continue
                say("Start pose: moving there")
                try:
                    _client.go_to_start(robot, start)
                    say("Start pose: reached")
                except Exception as error:
                    robot.hold()
                    say(f"Start pose refused: {type(error).__name__}: {error}")
            elif line == "arm_test":
                if report.failed or server is None:
                    say("Arm test refused: fix the failing checks first (" + ", ".join(report.failed) + ").")
                    continue
                console.interrupt.clear()
                try:
                    _arm_test_run(target, server, say, console.interrupt, start)
                except Exception as error:
                    robot.hold()
                    say(f"Arm test refused: {type(error).__name__}: {error}")
            else:
                say(f"Unknown setup command {line!r}.")
    finally:
        stop_stream.set()
        streamer.join(timeout=2)
        robot.hold()
