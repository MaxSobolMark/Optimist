"""The YAM pair's robot adapter: the broker env of `yam_teleop` (`YAMBimanualEnv`) behind the `robot.Robot` contract.

    --robot apps.planner_harness.rig_client.yam:make_robot --robot-arg env_config=/path/to/env.yaml
        [--robot-arg reset_pose_file=/path/to/reset_pose.json] [--robot-arg gripper_max_open=1.0]

`command` sends one target and waits for the broker's next synced observation, which paces the control loop at the
broker's rate. When none comes within a second (the camera node or the broker stopped) it raises `RobotFaultError`;
so do `home` and `rest` when the broker is silent before they start, since the env's own moves wait for frames
forever. `observe` returns the newest synced observation the broker has published, so it stays fresh while nothing is
commanded. Cameras keep the broker's names (`top`, `left_wrist`, `right_wrist`); a rig whose USB enumeration swapped
them is relabelled by the console's Setup page (`HARNESS_CAMERA_ROLES`). Frames are the broker's BGR arrays seen as
RGB through a reversed channel stride, so a tick copies no pixels.

`home` drives the env's own reset to its home position (the reset pose file's `state_14d`, when given, which must leave
every joint room to move) and then reopens the grippers, which the env's reset always closes, over
`gripper_open_ramp_s`. `rest` parks the arms folded at the base (the env's `return_to_rest`), and `open_grippers` opens
both grippers fully where the arms are.
"""

import json
import math
import pathlib
import tempfile
import threading
import time
from typing import Any

import numpy as np
import yaml

from apps.planner_harness.rig_client import robot as _robot
from optimist.policies import yam_policy
from optimist_core import array_typing as at
from optimist_core import yam_inputs
from optimist_core import yam_kinematics

_OBSERVATION_TIMEOUT_MS = 2000
# How long `command` waits for the broker's next observation before calling the cameras stopped.
_STALL_TIMEOUT_MS = 1000
# How long `move_to` holds the target for the arms to settle on it before returning anyway.
_CONVERGE_TIMEOUT_S = 3.0


def joints_of(raw: dict[str, Any]) -> at.Float[np.ndarray, "14"]:
    """A broker observation's 14 joints: per arm (left first) its 6 joint angles, then its gripper opening."""
    robot = raw["robot"]
    return np.concatenate(
        [robot["left/joint_pos"], robot["left/gripper_pos"], robot["right/joint_pos"], robot["right/gripper_pos"]]
    ).astype(np.float32)


def observation_of(raw: dict[str, Any]) -> _robot.Observation:
    """A broker observation as the client reads it: RGB views of the BGR frames, capture time on the monotonic clock
    (the broker stamps frames in wall-clock nanoseconds; an unstamped observation counts as captured now)."""
    camera_ns = (raw.get("timestamps") or {}).get("camera_ns")
    time_s = time.monotonic() if camera_ns is None else time.monotonic() - (time.time() - int(camera_ns) / 1e9)
    images = {role: raw["images"][role][:, :, ::-1] for role in _robot.CAMERA_ROLES}
    return _robot.Observation(time_s=time_s, images_rgb=images, state=joints_of(raw))


_STALLED = (
    f"no camera frame from the broker for {_STALL_TIMEOUT_MS / 1000:g} s: the camera node or sync_broker stopped. "
    "The arms hold their last target; restart the nodes before the next session."
)


class YamRobot:
    """A YAM pair behind its broker env."""

    name = "YAM pair"
    state_space: _robot.StateSpace = "joints"

    def __init__(self, env: Any, *, gripper_open: float, gripper_open_ramp_s: float, move_step: float = 0.01,
                 move_tolerance: float = 0.05) -> None:  # fmt: skip
        if gripper_open_ramp_s <= 0:
            raise ValueError(f"gripper_open_ramp_s must be positive, got {gripper_open_ramp_s}.")
        self._env = env
        self._gripper_open = gripper_open
        self._gripper_open_ramp_s = gripper_open_ramp_s
        # `move_to`'s largest joint change per control tick (radians) and how near the arms must come before it returns,
        # as the env config's reset_max_delta and reset_tolerance make its homing move.
        self._move_step, self._move_tolerance = move_step, move_tolerance
        self._lock = threading.Lock()
        self._raw: dict[str, Any] | None = None

    def _latest(self) -> dict[str, Any]:
        """The newest synced observation: whatever the broker has published since the last read (the last one of
        them), else the last one read. The lock also keeps the env's sockets to one thread at a time."""
        with self._lock:
            while (raw := self._env.poll_broker_obs(timeout_ms=0)) is not None:
                self._raw = raw
            if self._raw is None:
                self._raw = self._env.poll_broker_obs(timeout_ms=_OBSERVATION_TIMEOUT_MS)
                if self._raw is None:
                    raise RuntimeError("No broker observation within 2 s: are camera_node and sync_broker running?")
            return self._raw

    def observe(self) -> _robot.Observation:
        return observation_of(self._latest())

    def command(self, target: np.ndarray) -> None:
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (yam_inputs.YAM_JOINT_DIM,):
            raise ValueError(f"A YAM pair takes [{yam_inputs.YAM_JOINT_DIM}] joint targets, got {target.shape}.")
        with self._lock:
            self._env.send_command(target)
            raw = self._env.poll_broker_obs(timeout_ms=_STALL_TIMEOUT_MS)
            if raw is None:
                raise _robot.RobotFaultError(_STALLED)
            self._raw = raw

    def hold(self) -> None:
        """Nothing to do: the followers hold the last commanded target."""

    def _require_live_broker(self) -> None:
        with self._lock:
            raw = self._env.poll_broker_obs(timeout_ms=_STALL_TIMEOUT_MS)
            if raw is None:
                raise _robot.RobotFaultError(_STALLED)
            self._raw = raw

    def home(self) -> None:
        self._require_live_broker()
        with self._lock:
            raw, _ = self._env.reset()
        self._open_grippers_from(joints_of(raw))

    def move_to(self, state: np.ndarray) -> None:
        """Move slowly to `state` (14 joints, the grippers' openings in it), returning once there: the env's own
        interpolated move and hold, as its reset makes them."""
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (yam_policy.YAM_JOINT_DIM,):
            raise ValueError(f"A YAM pair's start pose is [{yam_policy.YAM_JOINT_DIM}] joints, got {state.shape}.")
        reason = yam_policy.check_reset_pose_has_solver_room(state, yam_kinematics.parse_joint_limits())
        if reason is not None:
            raise ValueError(f"A poor pose to start from: {reason}")
        self._require_live_broker()
        start = self.observe().state.astype(np.float64)
        steps = max(1, math.ceil(float(np.abs(state - start).max()) / self._move_step))
        for step in range(1, steps + 1):
            self.command(start + (state - start) * step / steps)
        arm_joints = [index for index in range(yam_policy.YAM_JOINT_DIM) if index not in yam_policy.GRIPPER_INDICES]
        deadline = time.monotonic() + _CONVERGE_TIMEOUT_S
        while time.monotonic() < deadline:
            if float(np.abs(self.observe().state[arm_joints] - state[arm_joints]).max()) <= self._move_tolerance:
                return
            self.command(state)

    def open_grippers(self) -> None:
        """Open both grippers fully where the arms are, over `gripper_open_ramp_s`."""
        self._open_grippers_from(self.observe().state.astype(np.float64))

    def _open_grippers_from(self, start: np.ndarray) -> None:
        commanded = start.copy()
        started = time.monotonic()
        while True:
            fraction = min((time.monotonic() - started) / self._gripper_open_ramp_s, 1.0)
            for gripper in yam_policy.GRIPPER_INDICES:
                commanded[gripper] = start[gripper] + fraction * (self._gripper_open - start[gripper])
            self.command(commanded)
            if fraction >= 1.0:
                return

    def rest(self) -> None:
        """Fold the arms down at the base (the env config's `rest_position`, grippers open), slowly, returning once
        there. The followers then hold that pose.

        The env's move reads the broker itself, so the observation cached before it shows the pose the arms left;
        a fresh one replaces it, or a caller holding `observe().state` would drive the arms straight back."""
        self._require_live_broker()
        with self._lock:
            self._env.return_to_rest()
        self._require_live_broker()

    def close(self) -> None:
        self._env.close()


def make_robot(
    env_config: str,
    reset_pose_file: str | None = None,
    gripper_max_open: float | None = None,
    reset_max_delta: float | None = None,
    gripper_open_ramp_s: float = 1.5,
) -> YamRobot:
    """The YAM pair of the broker env `env_config`, with its home position taken from `reset_pose_file`, its gripper
    clamp (and the opening homing reopens to) from `gripper_max_open` (the linear grippers reach 1.0; the env config
    carries the original grippers' 0.85), and its homing step from `reset_max_delta` (radians per waypoint)."""
    from yam_teleop.env import YAMBimanualEnv

    settings = yaml.safe_load(pathlib.Path(env_config).expanduser().read_text())
    gripper_open = float(settings["rest_position"][yam_policy.GRIPPER_INDICES[0]])
    overrides: dict[str, Any] = {}
    if gripper_max_open is not None:
        if not 0.0 < gripper_max_open <= 1.0:
            raise ValueError(f"gripper_max_open must be in (0, 1], got {gripper_max_open}.")
        overrides["gripper_max_open"] = gripper_open = float(gripper_max_open)
    if reset_max_delta is not None:
        overrides["reset_max_delta"] = float(reset_max_delta)
    if reset_pose_file is not None:
        pose = np.asarray(json.loads(pathlib.Path(reset_pose_file).expanduser().read_text())["state_14d"], np.float64)
        if pose.shape != (yam_inputs.YAM_JOINT_DIM,):
            raise ValueError(f"{reset_pose_file} has a {pose.shape} state_14d, expected (14,).")
        if (
            reason := yam_policy.check_reset_pose_has_solver_room(pose, yam_kinematics.parse_joint_limits())
        ) is not None:
            raise ValueError(f"{reset_pose_file} is a poor pose to start from: {reason}")
        overrides["home_position"] = pose.tolist()
    if overrides:
        # A copy with these fields changed, rather than a second config: yam_teleop owns the ports and poses in it.
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="yam_env_", delete=False) as copy:
            yaml.safe_dump({**settings, **overrides}, copy)
        env_config = copy.name
    return YamRobot(YAMBimanualEnv(env_config), gripper_open=gripper_open, gripper_open_ramp_s=gripper_open_ramp_s,
                    move_step=float(overrides.get("reset_max_delta", settings.get("reset_max_delta", 0.01))),
                    move_tolerance=float(settings.get("reset_tolerance", 0.05)))  # fmt: skip
