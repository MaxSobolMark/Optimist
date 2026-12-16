import sys
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from apps.planner_harness.rig_client import robot as _robot
from apps.planner_harness.rig_client import xarm

# The env's home TCP poses (xyz, quaternion wxyz): grippers pointing straight down, arms 0.76 m apart.
HOME_TCP_POSES = np.array(
    [
        [0.0742, 0.3809, 0.1977, -2.79e-05, 0.99991, -9.18e-05, -0.01358],
        [0.0742, -0.3809, 0.1977, -2.79e-05, 0.99991, -9.18e-05, -0.01358],
    ]
)
OPEN, CLOSED = 843.0, 80.0
CONTROL_HZ = 60.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeEnv:
    """`RMPDualXArmsEnv` as the adapter uses it: each read advances the clock one control period, `step` integrates
    its action onto the commanded poses as the env does, and the arms reach their commanded poses at once unless
    `blocked`."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.measured = HOME_TCP_POSES.copy()
        self.grippers = np.array([OPEN, OPEN])
        self.left_target_tcp_pose = self.right_target_tcp_pose = None
        self.robot_states: dict = {}
        self.broker_alive = True
        self.blocked = False
        self.actions: list[np.ndarray] = []
        self.reads = 0
        self.robot_state_sub = self
        self.action_cmd_pub = self

    def poll(self, timeout: int) -> bool:
        del timeout
        return self.broker_alive

    def close(self) -> None:
        pass

    def read_observation(self) -> dict:
        self.clock.now += 1.0 / CONTROL_HZ
        self.reads += 1
        self.robot_states = {f"{arm}/tcp_pose": self.measured[index].astype(np.float32) for index, arm in
                             enumerate(xarm.ARMS)}  # fmt: skip
        self.robot_states.update({f"{arm}/gripper_pos": np.array([self.grippers[index]], np.float32) for index, arm
                                  in enumerate(xarm.ARMS)})  # fmt: skip
        images = {source: np.full((360, 640, 3), self.reads % 256, np.uint8) for source in
                  ("left/top", "right/top", "left/wrist", "right/wrist")}  # fmt: skip
        return {"state": dict(self.robot_states), "images": images}

    def step(self, action: np.ndarray):
        self.actions.append(action)
        for index, target in enumerate((self.left_target_tcp_pose, self.right_target_tcp_pose)):
            arm_action = action[7 * index : 7 * (index + 1)]
            rotation = Rotation.from_euler("xyz", arm_action[3:6]) * Rotation.from_quat(target[3:7], scalar_first=True)
            target[3:7] = rotation.as_quat(scalar_first=True)
            target[:3] += arm_action[:3]
            if abs(arm_action[6]) > 0.05:
                self.grippers[index] = np.clip(self.grippers[index] - 80.0 * arm_action[6], 80, 840)
            if not self.blocked:
                self.measured[index] = target
        return self.read_observation(), 0.0, False, False, {}

    def reset(self):
        self.measured = HOME_TCP_POSES.copy()
        self.grippers[:] = 840.0
        return self.read_observation(), {}


def _robot_on_fake_env() -> tuple[xarm.XarmRobot, FakeEnv]:
    clock = FakeClock()
    env = FakeEnv(clock)
    return xarm.XarmRobot(env, control_hz=CONTROL_HZ, clock=clock), env


def test_home_pose_has_the_shared_gripper_axes_and_round_trips():
    state = xarm.eef_state(HOME_TCP_POSES, np.array([OPEN, CLOSED]))

    left, right = state[0:8], state[8:16]
    assert left[1] > right[1]
    for arm in (left, right):
        axes = Rotation.from_quat(arm[3:7]).as_matrix()
        np.testing.assert_allclose(axes[:, 0], [0, 0, -1], atol=0.03)  # approach points down
        np.testing.assert_allclose(axes[:, 1], [0, 1, 0], atol=0.03)  # jaw opens along y
    np.testing.assert_allclose([left[7], right[7]], [1.0, 0.0], atol=1e-6)
    tcp_poses, grippers = xarm.env_target(state)
    np.testing.assert_allclose(tcp_poses[:, :3], HOME_TCP_POSES[:, :3], atol=1e-6)
    for recovered, original in zip(tcp_poses[:, 3:], HOME_TCP_POSES[:, 3:], strict=True):
        assert abs(abs(np.dot(recovered, original / np.linalg.norm(original))) - 1.0) < 1e-6
    np.testing.assert_allclose(grippers, [OPEN, CLOSED], atol=1e-4)


def test_command_reaches_the_target_and_sends_the_gripper_after_its_delay():
    robot, env = _robot_on_fake_env()
    target = robot.observe().state.copy()
    target[0] += 0.01
    target[7] = 0.0

    robot.command(target)

    np.testing.assert_allclose(env.left_target_tcp_pose[:3], HOME_TCP_POSES[0, :3] + [0.01, 0, 0], atol=1e-5)
    assert env.actions[-1][6] == 0.0
    for _ in range(3):
        robot.command(target)
    assert env.actions[-1][6] == 0.0
    robot.command(target)  # 4 control periods (0.067 s) after the first
    assert env.actions[-1][6] == pytest.approx((OPEN - CLOSED) / 80.0, abs=1e-3)


def test_observe_pairs_the_newest_frames_with_the_state_one_camera_latency_earlier():
    robot, env = _robot_on_fake_env()
    target = robot.observe().state.copy()
    states = []
    for _ in range(20):
        target[0] += 0.001
        robot.command(target)
        states.append((env.clock.now, xarm.eef_state(env.measured, env.grippers)))

    observation = robot.observe()

    assert observation.time_s == pytest.approx(env.clock.now - 0.1)
    assert observation.images_rgb["top"][0, 0, 0] == env.reads % 256
    expected_time, expected_state = min(states, key=lambda moment: abs(moment[0] - observation.time_s))
    assert abs(expected_time - observation.time_s) < 0.5 / CONTROL_HZ
    np.testing.assert_allclose(observation.state, expected_state, atol=1e-6)


def test_the_speed_limit_switch_reaches_the_env_and_the_spare_overhead_camera_is_observed():
    robot, env = _robot_on_fake_env()

    robot.set_speed_limits(on=False)
    assert env.step_speed_limits is False
    robot.set_speed_limits(on=True)
    assert env.step_speed_limits is True
    assert robot.extra_camera_roles == ("overhead_left",)
    assert robot.observe().images_rgb["overhead_left"].shape == (360, 640, 3)


def test_a_target_far_from_the_arm_faults_without_moving_it():
    robot, env = _robot_on_fake_env()
    target = robot.observe().state.copy()
    target[2] += 0.3

    with pytest.raises(_robot.RobotFaultError, match="left arm's target"):
        robot.command(target)
    assert env.actions == []


def test_a_silent_broker_faults():
    robot, env = _robot_on_fake_env()
    target = robot.observe().state.copy()
    env.broker_alive = False
    env.clock.now += 1.0

    with pytest.raises(_robot.RobotFaultError, match="no observation"):
        robot.command(target)
    with pytest.raises(_robot.RobotFaultError, match="no observation"):
        robot.observe()


def test_hold_stops_at_the_measured_pose_of_a_blocked_arm():
    robot, env = _robot_on_fake_env()
    env.blocked = True
    target = robot.observe().state.copy()
    target[2] -= 0.05
    robot.command(target)
    assert env.left_target_tcp_pose[2] < env.measured[0, 2] - 0.04

    robot.hold()

    np.testing.assert_allclose(env.left_target_tcp_pose, env.measured[0], atol=1e-5)
    np.testing.assert_allclose(env.actions[-1], 0.0)


def test_reanchor_resets_blocked_target_pose_and_returns_measured_hold_target():
    robot, env = _robot_on_fake_env()
    env.blocked = True
    target = robot.observe().state.copy()
    target[2] -= 0.05
    target[7] = 0.0
    robot.command(target)
    assert env.left_target_tcp_pose[2] < env.measured[0, 2] - 0.04

    anchored = robot.reanchor()

    np.testing.assert_allclose(env.left_target_tcp_pose, env.measured[0], atol=1e-5)
    np.testing.assert_allclose(anchored, xarm.eef_state(env.measured, env.grippers), atol=1e-5)
    robot.command(anchored)
    np.testing.assert_allclose(env.actions[-1], 0.0, atol=1e-5)


def test_a_second_client_cannot_take_the_rig_lock(tmp_path):
    lock_file = str(tmp_path / "control.lock")
    xarm.hold_rig_lock(lock_file)

    with pytest.raises(RuntimeError, match="Another client"):
        xarm.hold_rig_lock(lock_file)


def _station_limits(monkeypatch) -> None:
    rmp_env = types.ModuleType("dual_xarms_sim.rmp_env")
    rmp_env._LEFT_CARTESIAN_BOUNDS = rmp_env._RIGHT_CARTESIAN_BOUNDS = (np.full(3, -2.0), np.full(3, 2.0))
    package = types.ModuleType("dual_xarms_sim")
    package.rmp_env = rmp_env
    monkeypatch.setitem(sys.modules, "dual_xarms_sim", package)
    monkeypatch.setitem(sys.modules, "dual_xarms_sim.rmp_env", rmp_env)


def test_a_pose_outside_the_station_box_is_the_robots_own_refusal(monkeypatch):
    _station_limits(monkeypatch)
    robot, env = _robot_on_fake_env()
    target = xarm.eef_state(env.measured, env.grippers).copy()
    assert robot.target_problem(target, "right") is None
    target[8 + 2] += 5.0
    assert "workspace box" in robot.target_problem(target, "right")
    assert not env.actions


def test_the_measured_joints_come_with_the_poses_measured_with_them():
    robot, env = _robot_on_fake_env()
    env.robot_states.update({f"{arm}/joint_qpos": np.arange(7.0) + index for index, arm in enumerate(xarm.ARMS)})
    joints, poses = robot.joint_state()
    assert joints.shape == (16,)
    np.testing.assert_array_equal(joints[:7], np.arange(7.0))
    np.testing.assert_array_equal(joints[8:15], np.arange(7.0) + 1)
    np.testing.assert_allclose(poses, xarm.eef_state(env.measured, env.grippers), atol=1e-6)
    np.testing.assert_array_equal(joints[[7, 15]], poses[[7, 15]])
