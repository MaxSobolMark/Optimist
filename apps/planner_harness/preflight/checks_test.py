import socket
import threading
import time

import numpy as np
import pytest

from apps.planner_harness import config as _config
from apps.planner_harness.preflight import arm_test as _arm_test
from apps.planner_harness.preflight import checks as _checks
from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import fake_policy
from apps.planner_harness.rig_client import robot as _robot
from optimist.serving import websocket_policy_server

ARMS = _config.RigArms.from_json({
    "name": "yam", "urdf": "third_party/i2rt_yam/yam.urdf", "base_link": "base_link", "tip_link": "link_6",
    "grasp_point_in_tip": [0, 0, 0.2], "approach_in_tip": [0, 0, 1], "jaw_in_tip": [1, 0, 0],
    "left_base": {"position": [0, 0, 0]}, "right_base": {"position": [0, -0.75, 0]},
})  # fmt: skip


@pytest.fixture(scope="module")
def server_address() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = websocket_policy_server.WebsocketPolicyServer(
        fake_policy.FakePolicy(), host="127.0.0.1", port=port, metadata=fake_policy.metadata()
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    deadline = time.monotonic() + 10.0
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1.0).close()
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
    return f"127.0.0.1:{port}"


def _target(robot: _robot.Robot, address: str, candidates: int = 2) -> _checks.Target:
    return _checks.Target(robot=robot, server_name="fake", server_address=address,
                          request_format=_client.RequestFormat(), arms=ARMS, candidates=candidates)  # fmt: skip


def test_a_correct_adapter_passes_every_motion_free_check(server_address):
    report = _checks.motion_free(_target(_robot.FakeRobot(), server_address))
    statuses = {result.id: result.status for result in report.results}
    assert report.failed == [], [result for result in report.results if result.status == _checks.FAIL]
    assert set(statuses) == {check for check in _checks.CHECKS if check not in ("hold", "arm_tracking")}


@pytest.mark.parametrize("fault", sorted(_robot.FAULTS))
def test_each_adapter_fault_fails_its_own_check_only(server_address, fault):
    report = _checks.motion_free(_target(_robot.FakeRobot(fault=fault), server_address))
    assert report.failed == [_robot.FAULTS[fault]], [r for r in report.results if r.status == _checks.FAIL]


def test_an_unreachable_server_fails_the_server_check_and_skips_inference():
    report = _checks.motion_free(_target(_robot.FakeRobot(), "127.0.0.1:1"))
    statuses = {result.id: result.status for result in report.results}
    assert report.failed == ["server"]
    assert statuses["policy_reply"] == _checks.SKIP
    assert statuses["arm_order"] == _checks.PASS


def test_the_arm_test_moves_each_arm_round_its_circle_and_the_other_holds(server_address):
    target = _target(_robot.FakeRobot(step_delay_s=0.003), server_address)
    report = _checks.motion_free(target)
    results = _checks.with_motion(target, report.server, lambda text: None)
    assert [(result.id, result.status) for result in results] == [("hold", "pass"), ("arm_tracking", "pass")]


def _home_unified() -> np.ndarray:
    state = _robot.FakeRobot().observe().state
    return np.concatenate([state[0:3], state[8:11], state[3:7], state[11:15], state[[7, 15]]])


def test_the_arm_test_circles_turn_clockwise_from_where_the_person_watches():
    start = _home_unified()
    test = _arm_test.phases(start, 30.0)
    assert [phase.name for phase in test] == ["left_circle", "left_gripper", "right_circle", "right_gripper"]
    _arm_test.check_steps(test, start)
    left = test[0].actions[:, 0:3] - test[0].actions[:, 0:3].mean(axis=0)
    # Seen from above (+z towards the viewer), clockwise is a negative turn about +z.
    turn = np.cross(left[:-1, :2], left[1:, :2])
    assert (turn <= 1e-12).all()
    assert np.ptp(test[0].actions[:, 2]) < 1e-9
    right = test[2].actions[:, 3:6] - test[2].actions[:, 3:6].mean(axis=0)
    # Seen from behind looking along +x, clockwise is a positive turn about +x (y towards z).
    turn = np.cross(right[:-1, 1:3], right[1:, 1:3])
    assert (turn >= -1e-12).all()
    assert np.ptp(test[2].actions[:, 3]) < 1e-9
    # The circle above the right gripper never dips below where it started.
    assert test[2].actions[:, 5].min() >= start[5] - 1e-9
    # One arm at a time: the left arm holds while the right one moves, and the reverse.
    np.testing.assert_allclose(test[0].actions[:, 3:6], np.repeat(start[None, 3:6], len(test[0].actions), axis=0))
    np.testing.assert_allclose(test[2].actions[:, 0:3], np.repeat(test[1].actions[-1:, 0:3], len(test[2].actions), 0))
    gripper = test[1].actions[:, 18]
    assert gripper.min() == pytest.approx(0.0)
    assert gripper[-1] == pytest.approx(1.0)
    assert np.argmin(gripper) < len(gripper) - 1


def test_the_arm_test_refuses_a_fast_step():
    test = _arm_test.phases(_home_unified(), 30.0, radius_m=0.2, circle_s=0.5)
    with pytest.raises(ValueError, match="in one step"):
        _arm_test.check_steps(test, _home_unified())


_CAMERA_VALUES = {"top": 10, "left_wrist": 20, "right_wrist": 30}


class _LabelledCameras:
    """A robot whose every camera shows a flat frame of its own value, so a relabelling is visible."""

    state_space = "bimanual_eef"

    def observe(self) -> _robot.Observation:
        images = {role: np.full((4, 6, 3), value, np.uint8) for role, value in _CAMERA_VALUES.items()}
        return _robot.Observation(time_s=1.0, images_rgb=images, state=np.arange(16.0))


def test_role_mapping_relabels_the_cameras_and_passes_everything_else_through():
    robot = _LabelledCameras()
    roles = {"top": "left_wrist", "left_wrist": "right_wrist", "right_wrist": "top"}
    observation = _client.RoleMappedRobot(robot, roles).observe()
    assert {role: int(image[0, 0, 0]) for role, image in observation.images_rgb.items()} == {
        role: _CAMERA_VALUES[source] for role, source in roles.items()
    }
    np.testing.assert_array_equal(observation.state, np.arange(16.0))
    assert observation.time_s == 1.0
    assert _client.RoleMappedRobot(robot, roles).state_space == "bimanual_eef"
    with pytest.raises(ValueError, match="onto each other"):
        _client.RoleMappedRobot(robot, {"top": "top", "left_wrist": "top", "right_wrist": "right_wrist"})


def test_the_planner_sees_each_camera_cropped_to_the_policys_window_at_full_resolution():
    images = {role: np.zeros((720, 1280, 3), np.uint8) for role in _robot.CAMERA_ROLES}
    windows = {"top": [0.25, 0.1, 0.5, 0.8], "left_wrist": [0.0, 0.0, 1.0, 1.0], "right_wrist": [0.1, 0.2, 0.6, 0.5]}
    layout = {role: {"window": window} for role, window in windows.items()}
    shapes = [view.shape for view in _client.planner_views(images, layout)]
    assert shapes == [(576, 640, 3), (720, 1280, 3), (360, 768, 3)]
    assert [view.shape for view in _client.planner_views(images, None)] == [(720, 1280, 3)] * 3


def test_the_setup_arm_test_homes_the_arms_before_it_starts(server_address):
    from apps.planner_harness.preflight import setup_mode

    robot = _robot.FakeRobot(step_delay_s=0.003)
    displaced = robot.observe().state.copy()
    displaced[[0, 8]] += 0.05
    robot.command(displaced)
    events = []
    home = robot.home
    robot.home = lambda: (events.append("home"), home())
    target = _target(robot, server_address)
    report = _checks.motion_free(target)
    lines = []
    setup_mode._arm_test_run(
        target, report.server, lambda text: (events.append(text), lines.append(text)), threading.Event()
    )
    assert events[:2] == ["Arm test: homing the arms first", "home"]
    assert lines[-1] == "Arm test: done"
