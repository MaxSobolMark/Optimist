"""The robot adapter: the only code a new rig has to write to run the planner harness.

The rig client (`client.py`) owns the control loop. Every tick it reads the robot's newest observation (three RGB
cameras plus the arms' state) and commands one target, sampled from the running plan on the client's clock; timing,
interpolation, safety checks, settling, history and recording all live in the client. A robot is two arms with
parallel grippers, and its adapter picks how it is commanded (`state_space`):

- `"joints"`: state and targets are joint vectors, per arm (left first) its joint angles in the chain order of its
  URDF, then its gripper opening (0 closed .. 1 open). The client turns them into the gripper poses the servers read,
  and the returned actions back into joint targets, through the rig file's `arms` (`config.RigArms`: the arm's URDF
  chain, its tool on the tip link and where each base sits), which such a rig must give. The YAM pair is one.
- `"bimanual_eef"`: state and targets are gripper poses, 16 values: left position (3, metres), left orientation
  (quaternion x, y, z, w), left gripper opening (0 closed .. 1 open), then the same for the right arm. Poses are the
  robot's own tool center (between the closed fingertips) with the gripper axes of the unified space (x along the
  approach, y along the jaw line, z completing the frame), in the rig frame (x forward, z up), so the rig's arm
  spacing is in the poses themselves. The client sends the poses as they are (`state_bridge.py`), and the policy's
  actions come back as targets in this same layout; expressing the robot's poses in this frame and these axes is the
  adapter's job. The xArm pair is one. A rig file's `arms` is optional here and gives ASPIRE its reach check.

Adding a robot is its adapter (this contract) and its rig file (cameras, `arms`, servers); nothing else names it.
Point the rig file's client command at your adapter with `--robot my_package.my_rig:make_robot` and pass it settings
with `--robot-arg name=value`; the factory is called as `make_robot(**robot_args)`.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import numpy as np

from apps.planner_harness import config as _config

if TYPE_CHECKING:
    # JAX-based; the planner console imports this module without JAX.
    from optimist_core import array_typing as at

StateSpace = Literal["joints", "bimanual_eef"]
CAMERA_ROLES = _config.CAMERA_ROLES


def robot_kwargs(robot_args: list[str]) -> dict:
    """`--robot-arg` items (`name=value`) as the factory's keyword arguments, values read as JSON when they parse,
    else as text."""
    kwargs = {}
    for item in robot_args:
        key, _, raw = item.partition("=")
        try:
            kwargs[key] = json.loads(raw)
        except json.JSONDecodeError:
            kwargs[key] = raw
    return kwargs


# The width of a `"bimanual_eef"` robot's state and targets.
EEF_DIM = 16


class RobotFaultError(RuntimeError):
    """The robot cannot go on safely (its cameras stopped, its driver is gone). The client ends the trial on it,
    leaving the arms on their last target, and reports the message."""


@dataclasses.dataclass(frozen=True)
class Observation:
    """One moment on the rig: RGB frames by camera role (any size; the client resizes) and the arms' state."""

    time_s: float
    images_rgb: dict[str, at.UInt8[np.ndarray, "height width 3"]]
    state: at.Float[np.ndarray, " d"]

    def __post_init__(self) -> None:
        missing = set(CAMERA_ROLES) - set(self.images_rgb)
        if missing:
            raise ValueError(f"The observation lacks cameras {sorted(missing)} (needs {CAMERA_ROLES}).")
        for role in CAMERA_ROLES:
            image = self.images_rgb[role]
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"Camera {role} must be uint8 [height, width, 3], got {image.dtype} {image.shape}.")


@runtime_checkable
class Robot(Protocol):
    """What the rig client needs from a robot. `observe` may be called from another thread (the console's Setup page
    streams it) while `command` runs, so it must be thread-safe. A robot with a parking pose may also offer
    `rest()`, which moves the arms there slowly and returns once there; the client's `rest` command uses it, and with
    `open_grippers()`, which opens both grippers fully where the arms are, it is where an episode of a policy that starts
    from the arms' rest starts (Dream-1 on its own arms, as Dream's station starts from a YAM's joint zeros). A robot
    that can move to any of its states may offer `move_to(state)`, which moves the arms there slowly and returns once
    there; the console's Setup page then sets where episodes start, and the client moves there instead of calling
    `home()`. A robot whose driver caps its speed may offer `set_speed_limits(*, on)`, which the client calls with `on=False` while it
    runs Dream-1 (whose rows run best followed as planned) and with `on=True` for every other server. A robot whose
    driver integrates target poses internally (and can therefore lag behind an obstacle or workspace clamp) may offer
    `reanchor()`, which resets its internal target to the measured pose and returns the matching hold target; the
    client calls it once a finished plan has settled and when a plan is cut.

    ASPIRE sessions (`tool_service.py`) run on this contract alone; a robot may add to what its agent gets:
    `frame_description` and `limits_description`, text telling the agent the arms' frame and the robot's own motion
    limits; `target_problem(target, arm)`, why the robot itself would refuse or clip `arm`'s part of a 16D gripper-pose
    `target` (its controller's workspace box, say) or None, which the reach check adds to the arms' kinematics;
    and `joint_state()`, a `"bimanual_eef"` robot's measured joints in the `"joints"` layout with the 16D gripper poses
    measured with them, which seed the reach check's inverse kinematics and check the rig file's `arms` against the
    robot."""

    state_space: StateSpace
    # How the planner's arm readout names the robot ("xArm 7 pair"); shown in logs only.
    name: str

    def observe(self) -> Observation:
        """The newest camera frames and the state they show, without waiting for new ones. `time_s` is when the
        frames were captured, in seconds on `time.monotonic()`'s clock."""
        ...

    def command(self, target: np.ndarray) -> None:
        """Send one control tick's target (a joint vector or a [16] gripper pose, see the module docstring), which the robot
        tracks until the next. A robot whose driver paces itself may block for up to one control period; otherwise
        return at once and the client paces the ticks."""
        ...

    def hold(self) -> None:
        """Hold the current pose (the trial ended or the client is stopping)."""
        ...

    def home(self) -> None:
        """Move to the rig's start pose, grippers open, slowly, returning once there."""
        ...

    def close(self) -> None: ...


def follow_plan(
    robot: Robot,
    targets: np.ndarray,
    action_rate_hz: float,
    stop: threading.Event,
    *,
    sample,
    control_hz: float = 50.0,
) -> int:
    """Command `targets` (one every `1 / action_rate_hz` s) as a plan, sampling it with `sample(targets, plan_time_s,
    action_rate_hz)` (a state bridge's `sample`) once per control tick until it ends or `stop` is set. Returns how many
    of the targets were reached in plan time: all of them unless stopped. For moves outside the control loop (the
    setup checks' arm test and holds, and backing off before a history sweep)."""
    targets = np.asarray(targets)
    duration_s = max(len(targets) - 1, 0) / action_rate_hz
    started = time.monotonic()
    while True:
        tick_started = time.monotonic()
        plan_time_s = tick_started - started
        if stop.is_set():
            return min(len(targets), int(plan_time_s * action_rate_hz) + 1)
        robot.command(sample(targets, plan_time_s, action_rate_hz))
        if plan_time_s >= duration_s:
            return len(targets)
        time.sleep(max(0.0, 1.0 / control_hz - (time.monotonic() - tick_started)))


# =============================================================================
# A robot without hardware, for trying the harness end to end


# Integration faults the fake robot can play, each the mistake one setup check (`preflight/checks.py`) is there to
# catch: the fault's name -> that check's id.
FAULTS = {
    "swapped_arms": "arm_order",
    "millimetres": "units",
    "unnormalized_quaternions": "quaternions",
    "blank_left_wrist": "image_content",
    "frozen_top": "frames_update",
    "slow_observe": "observe_rate",
    "millisecond_clock": "clock",
}


class FakeRobot:
    """A two-armed robot that reaches every target at once and draws its grippers as dots on noisy camera frames.

    It lets the whole loop run with no hardware: the planner sees moving dots, the policy (the fake policy server or a
    real one) gets well-formed requests, and its commands are counted. `fault` (one of `FAULTS`) makes it
    misbehave the way a wrong adapter would, for testing the setup checks. `step_delay_s` makes each command block
    that long, like a driver that paces itself.
    """

    name = "fake robot"
    state_space: StateSpace = "bimanual_eef"

    def __init__(self, image_height: int = 360, image_width: int = 640, step_delay_s: float = 0.0,
                 fault: str = "") -> None:  # fmt: skip
        if fault and fault not in FAULTS:
            raise ValueError(f"Unknown fault {fault!r}; the fake robot plays {sorted(FAULTS)}.")
        self._lock = threading.Lock()
        self._size = (int(image_height), int(image_width))
        self._step_delay_s = float(step_delay_s)
        self._fault = fault
        self._rng = np.random.default_rng(0)
        self._frozen_top: np.ndarray | None = None
        # Both grippers forward of their bases, 0.11 m up, pitched down, open; the right base 0.75 m to the right.
        self._home = np.array(
            [0.2973, 0.0, 0.11, 0.0, 0.3894, 0.0, 0.9211, 1.0, 0.2973, -0.75, 0.11, 0.0, 0.3894, 0.0, 0.9211, 1.0],
            dtype=np.float64,
        )
        for quaternion in (slice(3, 7), slice(11, 15)):
            self._home[quaternion] /= np.linalg.norm(self._home[quaternion])
        self._state = self._home.copy()
        self.commands = 0

    def _frame(self, state: np.ndarray, view: str) -> np.ndarray:
        height, width = self._size
        frame = np.full((height, width, 3), {"top": 70, "left_wrist": 50, "right_wrist": 60}[view], dtype=np.int16)
        for offset, color in ((0, (230, 80, 60)), (8, (60, 120, 230))):
            x, y = state[offset], state[offset + 1]
            column = int(np.clip(width * (0.15 - y) / 1.05, 4, width - 5))
            row = int(np.clip(height - x * height / 0.8, 4, height - 5))
            radius = 4 + int(8 * state[offset + 7])
            frame[max(row - radius, 0) : row + radius, max(column - radius, 0) : column + radius] = color
        # A camera's sensor noise: real frames never repeat exactly.
        frame += self._rng.integers(-2, 3, size=(height, width, 1), dtype=np.int16)
        return np.clip(frame, 0, 255).astype(np.uint8)

    def _reported(self, state: np.ndarray) -> np.ndarray:
        """The state as a faulty adapter would report it."""
        state = state.copy()
        if self._fault == "swapped_arms":
            state = np.concatenate([state[8:16], state[0:8]])
        elif self._fault == "millimetres":
            state[[0, 1, 2, 8, 9, 10]] *= 1000.0
        elif self._fault == "unnormalized_quaternions":
            state[3:7] *= 2.0
            state[11:15] *= 2.0
        return state

    def observe(self) -> Observation:
        if self._fault == "slow_observe":
            time.sleep(0.2)
        with self._lock:
            state = self._state.copy()
            images = {view: self._frame(state, view) for view in CAMERA_ROLES}
            if self._fault == "blank_left_wrist":
                images["left_wrist"] = np.zeros_like(images["left_wrist"])
            if self._fault == "frozen_top":
                if self._frozen_top is None:
                    self._frozen_top = images["top"]
                images["top"] = self._frozen_top
        time_s = time.monotonic() * (1000.0 if self._fault == "millisecond_clock" else 1.0)
        return Observation(time_s=time_s, images_rgb=images, state=self._reported(state))

    def command(self, target: np.ndarray) -> None:
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (EEF_DIM,):
            raise ValueError(f"The fake robot takes [{EEF_DIM}] eef targets, got {target.shape}.")
        reached = target.copy()
        if self._fault == "swapped_arms":
            reached = np.concatenate([target[8:16], target[0:8]])
        elif self._fault == "millimetres":
            reached[[0, 1, 2, 8, 9, 10]] /= 1000.0
        with self._lock:
            self._state = reached
        self.commands += 1
        if self._step_delay_s:
            time.sleep(self._step_delay_s)

    def hold(self) -> None:
        pass

    def home(self) -> None:
        with self._lock:
            self._state = self._home.copy()

    def rest(self) -> None:
        self.home()

    def close(self) -> None:
        pass
