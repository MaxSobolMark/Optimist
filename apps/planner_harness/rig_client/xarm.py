"""The xArm 7 pair's robot adapter: the xArm team's `RMPDualXArmsEnv` behind the `robot.Robot` contract.

    --robot apps.planner_harness.rig_client.xarm:make_robot --robot-arg env_root=/path/to/dual_xarms_sim
        [--robot-arg camera_latency_s=0.1] [--robot-arg gripper_delay_s=0.067]

The pair is a `bimanual_eef` robot. Its state is each arm's measured tool center (the rig's 0.215 m TCP past
`link_eef`) and measured gripper, turned into the shared 16D gripper poses by the same mapping the xArm training data
went through (`XARM_REAL_STATE_TO_BIMANUAL_EEF_16D`: gripper axes from `link_eef`, pulse positions 80 closed to 843
open as 0..1). Positions stay in the env's world frame, centred between the arm bases with x forward, y to the left
arm and z up, as in training; the experts read relative poses, so the origin does not matter, and the arm spacing is
the rig's own. Targets go back through the inverse mapping and reach the env as the per-step deltas it integrates
onto its commanded pose, which it clamps to `max_linear_velocity` and `max_angular_velocity` (unless the client lifts
the limits for Dream-1, `set_speed_limits`) and clips to its workspace box.

`command` sends one step and returns the env's next observation, so the env's own rate limiter paces the client's
loop at `control_hz`. `observe` returns the newest observation, reading a fresh one first when nothing was commanded
for a control period (the client's `check` and the console's Setup page observe without commanding). Both raise
`RobotFaultError` when the broker publishes nothing for `stall_timeout_s`, since the env waits for it forever.

Two measured rig delays are corrected here:

- The broker pairs each camera frame with the robot state nearest the time `camera_server.py` sent it, after capture
  and readout, so every frame shows the scene about `camera_latency_s` before its state (about 0.1 s, from
  cross-correlating image motion with TCP speed in the October 2026 rollouts). `observe` pairs the newest frames with
  the state recorded that long before, and stamps them with that time.
- The arms follow a target about 0.12 s late and the grippers about 0.05 s late (November 2026 rollouts), so each
  gripper target is sent `gripper_delay_s` after the arm target it came with, and the fingers act where the chunk has
  the arm.

Reporting measured poses also covers the rig's unreachable targets: RMPflow keeps the arms off the table, the camera
post and each other, and the env clips targets to its box, so the arms can stop short of a target. The client settles
on the measured motion and anchors the next chunk where the arms stopped.
"""

import collections
from collections.abc import Callable
import contextlib
import fcntl
import math
import os
import pathlib
import queue
import sys
import threading
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from apps.planner_harness.rig_client import robot as _robot
from optimist_core import array_typing as at
from optimist_core import unified_state_action_spaces as _spaces

ARMS = ("left", "right")
# The env's cameras by the client's roles: right/top is the overhead view the training data used. The other overhead
# camera, left/top, goes to the recording only, as `overhead_left`.
CAMERA_SOURCES = {"top": "right/top", "left_wrist": "left/wrist", "right_wrist": "right/wrist"}
EXTRA_CAMERA_SOURCES = {"overhead_left": "left/top"}
# The env integrates a gripper action g as `target = measured - 80 g` and ignores |g| <= 0.05 (the gripper holds).
GRIPPER_ACTION_SCALE = 80.0
# One arm's slices of the shared 16D layout: position (3), quaternion xyzw (4), opening (1).
_ARM_SLICES = (slice(0, 8), slice(8, 16))
_STATE_HISTORY_S = 1.0
# Open handles of the rig locks this process holds; the lock lasts as long as its handle.
_HELD_LOCKS: list[Any] = []


def eef_state(
    tcp_poses: at.Float[np.ndarray, "2 7"], grippers: at.Float[np.ndarray, "2"]
) -> at.Float[np.ndarray, "16"]:
    """The env's per-arm TCP poses (xyz, quaternion wxyz) and gripper pulse positions -> the shared 16D gripper poses
    (per arm position, quaternion xyzw, opening 0..1), through the xArm training data's mapping."""
    tcp_poses = np.asarray(tcp_poses, dtype=np.float64)
    source = np.concatenate(
        [
            np.concatenate([tcp_poses[arm, :3], np.roll(tcp_poses[arm, 3:7], -1), [float(grippers[arm])]])
            for arm in range(len(ARMS))
        ]
    )
    unified = _spaces.XARM_REAL_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(source[None])
    return _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_inverse_mapping_np(unified)[0].astype(np.float32)


def env_target(target: at.Float[np.ndarray, "16"]) -> tuple[at.Float[np.ndarray, "2 7"], at.Float[np.ndarray, "2"]]:
    """Inverse of `eef_state`: shared 16D gripper poses -> per-arm TCP poses (xyz, quaternion wxyz) and gripper pulse
    positions."""
    unified = _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(np.asarray(target, dtype=np.float64)[None])
    source = _spaces.XARM_REAL_STATE_TO_BIMANUAL_EEF_16D.apply_inverse_mapping_np(unified)[0]
    arms = [source[arm_slice] for arm_slice in _ARM_SLICES]
    tcp_poses = np.stack([np.concatenate([arm[:3], np.roll(arm[3:7], 1)]) for arm in arms])
    return tcp_poses, np.array([arm[7] for arm in arms])


def env_action(
    target_tcp_poses: at.Float[np.ndarray, "2 7"],
    commanded_tcp_poses: at.Float[np.ndarray, "2 7"],
    target_grippers: at.Float[np.ndarray, "2"] | None,
    measured_grippers: at.Float[np.ndarray, "2"],
) -> at.Float[np.ndarray, "14"]:
    """The 14D env action that moves the env's commanded TCP poses to `target_tcp_poses` (per arm dxyz, then the
    rotation as xyz Euler angles applied before the old one, then the gripper), the exact inverse of
    `RMPDualXArmsEnv.step`. `target_grippers` None holds the grippers."""
    action = []
    for arm in range(len(ARMS)):
        target, commanded = target_tcp_poses[arm], commanded_tcp_poses[arm]
        rotation = (
            Rotation.from_quat(target[3:7], scalar_first=True)
            * Rotation.from_quat(commanded[3:7], scalar_first=True).inv()
        )
        gripper = 0.0
        if target_grippers is not None:
            gripper = (float(measured_grippers[arm]) - float(target_grippers[arm])) / GRIPPER_ACTION_SCALE
        action.append(np.concatenate([target[:3] - commanded[:3], rotation.as_euler("xyz"), [gripper]]))
    return np.concatenate(action).astype(np.float32)


class XarmRobot:
    """The xArm 7 pair behind its `RMPDualXArmsEnv`."""

    name = "xArm 7 pair"
    state_space: _robot.StateSpace = "bimanual_eef"
    extra_camera_roles = tuple(EXTRA_CAMERA_SOURCES)
    # The arms' frame as ASPIRE's agent reads it (`tool_service.ToolService.capabilities`).
    frame_description = "The origin is centred between the two arm bases, x forward, y toward the left arm, z up."

    def __init__(
        self,
        env: Any,
        *,
        control_hz: float,
        camera_latency_s: float = 0.1,
        gripper_delay_s: float = 0.067,
        max_target_distance_m: float = 0.25,
        stall_timeout_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        limits_description: str = "",
    ) -> None:
        if camera_latency_s < 0 or gripper_delay_s < 0:
            raise ValueError(f"Delays must be >= 0, got camera {camera_latency_s} s and gripper {gripper_delay_s} s.")
        # The env's own limits as ASPIRE's agent reads them.
        self.limits_description = limits_description
        self._env = env
        self._control_period_s = 1.0 / control_hz
        self._camera_latency_s = camera_latency_s
        self._gripper_delay_s = gripper_delay_s
        self._max_target_distance_m = max_target_distance_m
        self._stall_timeout_s = stall_timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        # (time, 16D state) of every observation read in the last `_STATE_HISTORY_S`, oldest first.
        self._states: collections.deque[tuple[float, np.ndarray]] = collections.deque()
        self._images: dict[str, np.ndarray] | None = None
        # (time, gripper pulse targets) of the commands sent in the last `gripper_delay_s` and the newest older one.
        self._gripper_commands: collections.deque[tuple[float, np.ndarray]] = collections.deque()
        with self._lock:
            self._attach()

    # ------------------------------------------------------------ env access (callers hold the lock)

    def _await_broker(self) -> None:
        """Raise RobotFaultError unless the broker has a message waiting within `stall_timeout_s`."""
        if not self._env.robot_state_sub.poll(timeout=int(self._stall_timeout_s * 1000)):
            raise _robot.RobotFaultError(
                f"no observation from the xArm broker for {self._stall_timeout_s:g} s: server.py, camera_server.py or "
                "the xArm bridge stopped, or an E-stop is pressed. The arms hold their last target."
            )

    def _record(self, raw: dict[str, Any]) -> None:
        now = self._clock()
        state = eef_state(
            np.stack([raw["state"][f"{arm}/tcp_pose"] for arm in ARMS]),
            np.array([float(np.asarray(raw["state"][f"{arm}/gripper_pos"]).reshape(-1)[0]) for arm in ARMS]),
        )
        self._states.append((now, state))
        while len(self._states) > 1 and self._states[0][0] < now - _STATE_HISTORY_S:
            self._states.popleft()
        self._images = {
            role: raw["images"][source] for role, source in {**CAMERA_SOURCES, **EXTRA_CAMERA_SOURCES}.items()
        }

    def _read(self) -> None:
        self._await_broker()
        self._record(self._env.read_observation())

    def _attach(self) -> None:
        """Adopt the measured TCP poses as the env's commanded ones: from here a zero action holds the arms where they
        are, and targets are servoed from there."""
        self._read()
        states = self._env.robot_states
        self._env.left_target_tcp_pose = np.array(states["left/tcp_pose"], dtype=np.float32)
        self._env.right_target_tcp_pose = np.array(states["right/tcp_pose"], dtype=np.float32)
        self._gripper_commands.clear()

    def _delayed_grippers(self, now: float) -> np.ndarray | None:
        """The grippers of the newest command sent `gripper_delay_s` ago, to the nearest control period (4 periods at
        60 Hz), None when there is none."""
        commands = self._gripper_commands
        sent_by = now - self._gripper_delay_s + 0.5 * self._control_period_s
        while len(commands) > 1 and commands[1][0] <= sent_by:
            commands.popleft()
        if not commands or commands[0][0] > sent_by:
            return None
        return commands[0][1]

    # ------------------------------------------------------------ the Robot contract

    def observe(self) -> _robot.Observation:
        with self._lock:
            if self._clock() - self._states[-1][0] > self._control_period_s:
                self._read()
            scene_time = self._states[-1][0] - self._camera_latency_s
            times = np.array([moment for moment, _ in self._states])
            state = self._states[int(np.argmin(np.abs(times - scene_time)))][1]
            images = {role: frame[:, :, ::-1] for role, frame in self._images.items()}
        return _robot.Observation(time_s=scene_time, images_rgb=images, state=state.copy())

    def latest_state(self) -> np.ndarray:
        """The newest measured state, not the one paired with the camera frames (`observe`), for tracking checks."""
        with self._lock:
            if self._clock() - self._states[-1][0] > self._control_period_s:
                self._read()
            return self._states[-1][1].copy()

    def command(self, target: np.ndarray, *, gripper_mask: tuple[bool, bool] = (True, True)) -> None:
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (_robot.EEF_DIM,) or not np.isfinite(target).all():
            raise ValueError(f"The xArm pair takes finite [{_robot.EEF_DIM}] eef targets, got {target}.")
        tcp_poses, grippers = env_target(target)
        with self._lock:
            states = self._env.robot_states
            for arm_index, arm in enumerate(ARMS):
                distance = float(np.linalg.norm(tcp_poses[arm_index, :3] - states[f"{arm}/tcp_pose"][:3]))
                if distance > self._max_target_distance_m:
                    raise _robot.RobotFaultError(
                        f"the {arm} arm's target is {distance:.3f} m from its measured pose (more than "
                        f"{self._max_target_distance_m} m): a frame or units mismatch, or an arm blocked far short of "
                        "its targets."
                    )
            now = self._clock()
            self._gripper_commands.append((now, grippers))
            action = env_action(
                tcp_poses,
                np.stack([self._env.left_target_tcp_pose, self._env.right_target_tcp_pose]),
                self._delayed_grippers(now),
                np.array([float(np.asarray(states[f"{arm}/gripper_pos"]).reshape(-1)[0]) for arm in ARMS]),
            )
            for index, enabled in enumerate(gripper_mask):
                if not enabled:
                    action[7 * index + 6] = 0.0
            self._await_broker()
            raw, *_ = self._env.step(action)
            self._record(raw)

    def target_problem(self, target: np.ndarray, arm: str) -> str | None:
        """Why the env would clip `arm`'s pose in the 16D `target` to its workspace box, or None. The arms' own reach
        is the rig file's `arms` (`tool_service`)."""
        from dual_xarms_sim.rmp_env import _LEFT_CARTESIAN_BOUNDS
        from dual_xarms_sim.rmp_env import _RIGHT_CARTESIAN_BOUNDS

        index = ARMS.index(arm)
        tcp_poses, _ = env_target(target)
        low, high = (_LEFT_CARTESIAN_BOUNDS, _RIGHT_CARTESIAN_BOUNDS)[index]
        if np.any(tcp_poses[index, :3] < low) or np.any(tcp_poses[index, :3] > high):
            return f"the {arm} tool center would leave the station's workspace box"
        return None

    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        """The measured joints in the `"joints"` layout (per arm its 7 joint angles, then its opening) and the 16D
        gripper poses measured with them."""
        with self._lock:
            states = self._env.robot_states
            joints = [np.asarray(states[f"{arm}/joint_qpos"], dtype=np.float64).reshape(-1) for arm in ARMS]
            poses = eef_state(
                np.stack([states[f"{arm}/tcp_pose"] for arm in ARMS]),
                np.array([float(np.asarray(states[f"{arm}/gripper_pos"]).reshape(-1)[0]) for arm in ARMS]),
            )
        vector = np.concatenate([joints[0], poses[7:8], joints[1], poses[15:16]])
        return vector, poses

    def set_speed_limits(self, *, on: bool) -> None:
        """Whether `command` clamps each step to the env's velocity limits (homing always does)."""
        with self._lock:
            self._env.step_speed_limits = on

    def reanchor(self) -> np.ndarray:
        """Adopt the measured TCP poses as the env's commanded poses and return the matching 16D state, so holding
        between chunks stops pulling toward an unreachable target and the next chunk starts where the arms stopped."""
        with self._lock:
            self._attach()
            return self._states[-1][1].copy()

    def hold(self) -> None:
        """Hold the arms where they are (not at a target they may still be moving to)."""
        with self._lock:
            self._attach()
            self._env.step(np.zeros(2 * 7, dtype=np.float32))

    def home(self) -> None:
        """The env's homing (both arms to its home pose, grippers open, at most 0.8 of the linear velocity limit)."""
        with self._lock:
            self._await_broker()
            self._env.reset()
            self._attach()

    def close(self) -> None:
        # The env's own `close` joins its display thread, which never returns.
        self._env.action_cmd_pub.close()
        self._env.robot_state_sub.close()


# =============================================================================
# The env


def drop_oldest_when_full(frames_queue: queue.Queue) -> None:
    """Make the env's display queue drop its oldest frame instead of raising queue.Full.

    `RMPDualXArmsEnv._compute_observation` puts one display frame per broker message it reads without blocking, so
    after a pause (an inference, homing) one read can put more frames than the queue holds and raise queue.Full out of
    `step` or `reset`. Only the env's preview window reads these frames, so old ones can go."""
    put = frames_queue.put

    def put_dropping_oldest(item: Any, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        while True:
            try:
                return put(item, block=False)
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    frames_queue.get_nowait()

    frames_queue.put = put_dropping_oldest


class _SilentProgressBar:
    """Stands in for the `tqdm` bar `RMPDualXArmsEnv` redraws every step over the operator's console."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: None


def wait_for_broker(address: str, timeout_s: float) -> None:
    """Fail fast when the rig's broker (`server.py`) is not publishing arm states, which the env would wait for
    forever."""
    import zmq

    subscriber = zmq.Context.instance().socket(zmq.SUB)
    subscriber.setsockopt(zmq.RCVHWM, 1)
    subscriber.setsockopt_string(zmq.SUBSCRIBE, "")
    subscriber.connect(address)
    try:
        if not subscriber.poll(timeout=int(timeout_s * 1000)):
            raise RuntimeError(
                f"No robot observations on {address} within {timeout_s:g} s. Start the rig first: server.py, "
                "camera_server.py and bidex_teleop_xarm_7.py --headless (tmux session 'xarm'), with the E-stops "
                "released."
            )
        robot_state = subscriber.recv_json().get("robot_state") or {}
        missing = [f"{arm}/tcp_pose" for arm in ARMS if f"{arm}/tcp_pose" not in robot_state]
        if missing:
            raise RuntimeError(f"The broker publishes no {missing}: the xArm bridge is not running or an E-stop is on.")
    finally:
        subscriber.close(linger=0)


def hold_rig_lock(lock_file: str) -> None:
    """Take `lock_file` for the rest of this process, or raise when another client holds it, so two clients never
    drive the arms at once."""
    path = pathlib.Path(lock_file).expanduser()
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"Another client is driving the xArm rig (it holds {path}).") from None
    _HELD_LOCKS.append(handle)


def use_desktop_display() -> None:
    """Point the env's preview window (an OpenCV Qt window) at the logged-in desktop, or, with nobody logged in, at
    Qt's offscreen platform: without a display Qt aborts the whole process."""
    if os.environ.get("DISPLAY"):
        return
    runtime = pathlib.Path(f"/run/user/{os.getuid()}")
    wayland_auths = sorted(runtime.glob(".mutter-Xwaylandauth.*"), key=lambda path: path.stat().st_mtime)
    if wayland_auths:
        os.environ.update(DISPLAY=":0", XAUTHORITY=str(wayland_auths[-1]))
    elif (runtime / "gdm" / "Xauthority").exists():
        os.environ.update(DISPLAY=":1", XAUTHORITY=str(runtime / "gdm" / "Xauthority"))
    else:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"


def make_robot(
    env_root: str,
    lock_file: str | None = None,
    broker_address: str = "tcp://127.0.0.1:5005",
    control_hz: float = 60,
    max_linear_velocity: float = 0.5,
    max_angular_velocity: float = 2 * math.pi / 3,
    camera_latency_s: float = 0.1,
    gripper_delay_s: float = 0.067,
    max_target_distance_m: float = 0.25,
) -> XarmRobot:
    """The xArm pair through the `RMPDualXArmsEnv` of the `dual_xarms_sim` checkout at `env_root`, stepping at `control_hz` with its target clamped to
    `max_linear_velocity` (m/s) and `max_angular_velocity` (rad/s), holding `lock_file` while it runs. Connecting
    adopts the arms' current pose; it does not move them."""
    if lock_file is not None:
        hold_rig_lock(lock_file)
    wait_for_broker(broker_address, timeout_s=5.0)
    use_desktop_display()
    sys.path.insert(0, str(pathlib.Path(env_root).expanduser()))
    from dual_xarms_sim import rmp_env

    class RigEnv(rmp_env.RMPDualXArmsEnv):
        # Whether `step` clamps the target's motion to the velocity limits; `reset` clamps it either way.
        step_speed_limits = True

        def read_observation(self) -> dict[str, Any]:
            """Read the broker's newest message (the env's own read, which waits for one)."""
            return self._compute_observation()

        def step(self, action: np.ndarray):
            if self.step_speed_limits:
                return super().step(action)
            limits = self._MAX_LINEAR_VELOCITY, self._MAX_ANGULAR_VELOCITY
            self._MAX_LINEAR_VELOCITY = self._MAX_ANGULAR_VELOCITY = math.inf
            try:
                return super().step(action)
            finally:
                self._MAX_LINEAR_VELOCITY, self._MAX_ANGULAR_VELOCITY = limits

    rmp_env.tqdm = _SilentProgressBar
    env = RigEnv(
        control_freq=round(float(control_hz)),
        max_linear_velocity=float(max_linear_velocity),
        max_angular_velocity=float(max_angular_velocity),
    )
    drop_oldest_when_full(env.frames_queue)
    return XarmRobot(
        env,
        control_hz=float(control_hz),
        camera_latency_s=float(camera_latency_s),
        gripper_delay_s=float(gripper_delay_s),
        max_target_distance_m=float(max_target_distance_m),
        limits_description=(
            f"The robot keeps its own limits: at most {max_linear_velocity:g} m/s and "
            f"{math.degrees(max_angular_velocity):.0f} degrees/s, its workspace box, and a fault that stops the arms "
            f"when a target lies more than {max_target_distance_m:g} m from where the arm is (motion is then off for "
            "the rest of the episode)."
        ),
    )
