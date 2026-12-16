"""The ASPIRE tool service on fake robots (a bimanual_eef pair and a YAM pair), with the fake policy in process."""

import collections
import io
import itertools
import json
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from apps.planner_harness import config as _config
from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import fake_policy
from apps.planner_harness.rig_client import policy as _policy
from apps.planner_harness.rig_client import recording as _recording
from apps.planner_harness.rig_client import robot as _robot
from apps.planner_harness.rig_client import state_bridge as _bridge
from apps.planner_harness.rig_client import tool_service
from optimist.policies import yam_policy
from optimist.policies import yam_policy_testing as _yam_policy_testing

YAM_RIG = _config.RigArms.from_json({
    "name": "yam", "urdf": "third_party/i2rt_yam/yam.urdf", "base_link": "base_link", "tip_link": "link_6",
    "grasp_point_in_tip": [0, 0, 0.136], "approach_in_tip": [0, 0, 1], "jaw_in_tip": [1, 0, 0],
    "left_base": {"position": [0, 0, 0]}, "right_base": {"position": [0, -0.75, 0]},
})  # fmt: skip


def _observation(time_s: float, value: int, state: np.ndarray) -> _robot.Observation:
    images = {role: np.full((4, 4, 3), value, np.uint8) for role in _robot.CAMERA_ROLES}
    return _robot.Observation(time_s=time_s, images_rgb=images, state=state.astype(np.float32))


def _home_state() -> np.ndarray:
    return _robot.FakeRobot().observe().state.astype(np.float64)


def test_the_history_clock_runs_only_while_the_arms_move_and_clamps_at_the_first_frame():
    history = tool_service.MovingHistory(1.5, _bridge.EefBridge(), settle_speed=0.02)
    state = _home_state()
    ticks = itertools.count()

    def tick(value: int, *, commanded: bool) -> None:
        history.observe(_observation(10.0 + next(ticks) / 60, value, state), commanded=commanded)

    tick(1, commanded=False)
    for _ in range(100):
        tick(2, commanded=False)
    assert history.clock == 0.0
    frames, _ = history.history.frames_at(history.clock, [-1.5, -0.1], clamp_to_start=True)
    assert [int(frame["top"][0, 0, 0]) for frame in frames] == [1, 1]
    # A commanded chunk: frames 100..109, each with the state it shows.
    for index in range(10):
        state[0] += 0.001
        tick(100 + index, commanded=True)
    assert history.clock == pytest.approx(10 / 60)
    # The agent thinks for ten seconds while the arms are still: the clock stays.
    for _ in range(600):
        tick(7, commanded=False)
    assert history.clock == pytest.approx(10 / 60)
    # The arms move again without a command: measured motion counts too.
    for index in range(3):
        state[8] += 0.01
        tick(200 + index, commanded=False)
    assert history.clock == pytest.approx(13 / 60)

    lags = type("Server", (), {"lags": (0.5, 0.0)})()
    past, info = history.inputs(_observation(30.0, 9, state), lags,
                                _client.RequestFormat(history_frames=4, history_seconds=0.2))  # fmt: skip
    seen = [int(frame["top"][0, 0, 0]) for frame in past.frames]
    assert all(100 <= value <= 109 for value in seen)
    assert seen == sorted(set(seen))
    assert info["frames_before_first_motion"] == 0
    assert past.states_are_pad.tolist() == [True, False]
    np.testing.assert_allclose(past.states[1], state)
    _, info = history.inputs(_observation(30.0, 9, state), lags, _client.RequestFormat(history_frames=4))
    assert info["frames_before_first_motion"] == 4
    assert info["moving_seconds"] == pytest.approx(13 / 60, abs=1e-3)


class _LocalServer(_policy.PolicyServer):
    """The fake policy in process, behind the policy server's interface."""

    def __init__(self, policy: fake_policy.FakePolicy) -> None:
        self.address, self.client_id, self.metadata, self._policy = "local:0", "test", fake_policy.metadata(), policy
        self.request_frames = "raw"

    def infer(self, request: dict) -> dict:
        return self._policy.infer(request)


class _Lines:
    def __init__(self) -> None:
        self.lines: queue.Queue = queue.Queue()

    def write(self, text: str) -> None:
        for line in text.splitlines():
            self.lines.put(json.loads(line))

    def flush(self) -> None:
        pass


class _FakeYam:
    """A YAM pair that reaches every joint target at once, its cameras plain frames."""

    name = "fake YAM pair"
    state_space = "joints"

    def __init__(self) -> None:
        self.joints = _yam_policy_testing.INTERIOR_JOINTS.astype(np.float64).copy()
        self.commands = 0

    def observe(self) -> _robot.Observation:
        images = {role: np.full((36, 64, 3), 80, np.uint8) for role in _robot.CAMERA_ROLES}
        return _robot.Observation(time_s=time.monotonic(), images_rgb=images, state=self.joints.astype(np.float32))

    def command(self, target: np.ndarray) -> None:
        self.joints = np.asarray(target, dtype=np.float64).copy()
        self.commands += 1

    def hold(self) -> None:
        pass

    def home(self) -> None:
        pass

    def close(self) -> None:
        pass


class _LaggingYam(_FakeYam):
    """A YAM pair whose followers reach each joint target `lag_ticks` control ticks late, or never (`stuck`)."""

    def __init__(self, lag_ticks: int, *, stuck: bool = False) -> None:
        super().__init__()
        self._pending: collections.deque[np.ndarray] = collections.deque()
        self._lag_ticks = lag_ticks
        self._stuck = stuck

    def command(self, target: np.ndarray) -> None:
        self.commands += 1
        self._pending.append(np.asarray(target, dtype=np.float64).copy())
        if len(self._pending) > self._lag_ticks:
            reached = self._pending.popleft()
            if not self._stuck:
                self.joints = reached


class _SlowYam(_FakeYam):
    """A YAM pair whose followers close `fraction` of the gap to the target each control tick: they keep moving, but
    at the test's 100 Hz loop trail a 3 cm/s move by about 15 mm, as the real followers trailed a lift."""

    def __init__(self, fraction: float) -> None:
        super().__init__()
        self._fraction = fraction

    def command(self, target: np.ndarray) -> None:
        self.commands += 1
        self.joints = self.joints + self._fraction * (np.asarray(target, dtype=np.float64) - self.joints)


class _FakeEefYam:
    """A YAM pair behind a controller that takes gripper poses (as an xArm's does), reporting its joints too."""

    name = "fake eef YAM pair"
    state_space = "bimanual_eef"

    def __init__(self, target_problem=None) -> None:
        self.arms = _bridge.bimanual_arms(YAM_RIG)
        self.joints = _yam_policy_testing.INTERIOR_JOINTS.astype(np.float64).copy()
        if target_problem is not None:
            self.target_problem = target_problem

    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.joints.copy(), self.arms.gripper_poses(self.joints)

    def observe(self) -> _robot.Observation:
        images = {role: np.full((36, 64, 3), 80, np.uint8) for role in _robot.CAMERA_ROLES}
        poses = self.arms.gripper_poses(self.joints).astype(np.float32)
        return _robot.Observation(time_s=time.monotonic(), images_rgb=images, state=poses)

    def command(self, target: np.ndarray) -> None:
        joints, _ = self.arms.joint_targets(np.asarray(target, np.float64)[None], self.joints)
        self.joints = joints[0]

    def hold(self) -> None:
        pass

    def home(self) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.fixture
def start_service(monkeypatch):
    """Start a tool service on a robot (the fake bimanual_eef robot by default), with the fake policy unless
    `server=False`; returns (service, robot, policy, call)."""
    started = []

    def start(
        robot=None,
        *,
        server: bool = True,
        recording: _recording.AspireRecording | None = None,
        arms: _config.RigArms | None = None,
    ):
        policy = fake_policy.FakePolicy()
        monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
        args = _client.build_parser().parse_args([
            "service", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--history-frames", "4",
            "--settle-ticks", "2", "--control-hz", "100",
        ])  # fmt: skip
        robot = robot or _robot.FakeRobot(image_height=36, image_width=64)
        arms = arms or (YAM_RIG if robot.state_space == "joints" else None)
        model = None if arms is None else _bridge.bimanual_arms(arms)
        request_format = _client.request_format_from(args)
        policy_server = None
        if server:
            policy_server = _client.Server("fake", "local:0", robot, arms=arms, request_format=request_format)
        output = _Lines()
        rig = tool_service.ToolService(args, robot, tool_service.agent_bridge(robot.state_space, model, args),
                                       request_format, arms=model, server=policy_server, recording=recording,
                                       output=output)  # fmt: skip
        thread = threading.Thread(target=rig.run, daemon=True)
        thread.start()
        ready = output.lines.get(timeout=10)["ready"]
        ids = itertools.count(1)

        def call(op: str, **fields) -> dict:
            request_id = next(ids)
            rig.handle_line(json.dumps({"id": request_id, "op": op, **fields}))
            while True:
                reply = output.lines.get(timeout=60)
                if reply.get("id") == request_id:
                    return reply

        started.append((rig, thread))
        rig.test_thread = thread
        return rig, robot, policy, call, ready

    yield start
    for rig, thread in started:
        rig.closing.set()
        rig.stopped.set()
        thread.join(timeout=10)
        rig.close()


def test_imagine_then_execute_a_composed_chunk_and_the_history_keeps_only_the_motion(start_service):
    _, _, policy, call, ready = start_service()
    assert ready["imagine"]
    reply = call("imagine", now="Pick up the towel with the left hand.", next="Fold the towel in half with both hands.",
                 n=2)  # fmt: skip
    assert reply["ok"], reply
    result = reply["result"]
    actions = tool_service.decode_array(result["actions"])
    assert actions.shape == (2, fake_policy.ACTION_HORIZON, 20)
    assert len(result["values"]) == 2
    assert len(result["futures_jpeg"]) == 2
    assert len(result["futures_jpeg"][0]) == fake_policy.FUTURE_FRAMES
    assert result["future_times_s"][-1] == pytest.approx(3.0)
    assert (
        result["prompt"] == "Now: Pick up the towel with the left hand. Next: Fold the towel in half with both hands."
    )
    assert result["history"]["moving_seconds"] == 0.0
    assert result["history"]["frames_before_first_motion"] == 4
    generate = next(request for request in policy.requests if request.get("interactive_mode") == "generate")
    assert generate["prompt"] == result["prompt"]

    # A chunk 0.2 m from the arms at its first step: over the policy chunks' 0.15 m cap, which this service drops.
    hold = np.asarray(result["hold_action"], np.float32)
    chunk = np.repeat(hold[None], 15, axis=0)
    chunk[:, 0] += 0.2
    reply = call("execute", actions=tool_service.encode_array(chunk))
    assert reply["ok"], reply
    done = reply["result"]
    assert done["ended"] == "finished"
    assert done["actions_commanded"] == 15
    assert done["state_unified"][0] == pytest.approx(hold[0] + 0.2, abs=1e-4)
    measured = tool_service.decode_array(done["measured_actions"])
    assert measured.shape[1] == 20
    assert measured[-1, 0] == pytest.approx(hold[0] + 0.2, abs=1e-4)

    moving = call("state")["result"]["moving_history_seconds"]
    assert 14 / 30 <= moving < 14 / 30 + 0.5
    time.sleep(0.5)
    reply = call("imagine", now="Pick up the towel with the left hand.", n=1)
    assert reply["result"]["history"]["moving_seconds"] == pytest.approx(moving, abs=1e-3)
    assert reply["result"]["values"] is None
    assert len(reply["result"]["history_jpeg"]) == 4


def test_imagine_refuses_text_outside_the_training_format(start_service):
    _, _, _, call, _ = start_service()
    reply = call("imagine", now="left arm: Pick up the towel.", next=None)
    assert not reply["ok"]
    assert "training format" in reply["error"]


def _stop_pending_request(rig):
    """Either the control thread or the stop handler can send its reply first."""
    rig.handle_line(json.dumps({"id": 100, "op": "stop"}))
    replies = {}
    while 99 not in replies or 100 not in replies:
        reply = rig._output.lines.get(timeout=10)
        replies[reply.get("id")] = reply
    assert replies[100]["ok"]
    return replies[99]


def test_a_stop_or_a_silent_server_drops_an_imagination_and_the_next_one_connects_afresh(start_service, monkeypatch):
    rig, _, policy, call, _ = start_service()
    answer = policy.infer
    entered = threading.Event()
    released = threading.Event()

    def silent(request: dict) -> dict:
        entered.set()
        released.wait(30)
        return answer(request)

    policy.infer = silent
    lost = rig.server.connection
    rig.handle_line(json.dumps({"id": 99, "op": "imagine", "now": "Pick up the towel with the left hand.", "n": 1}))
    assert entered.wait(timeout=10)
    started = time.monotonic()
    reply = _stop_pending_request(rig)
    assert not reply["ok"]
    assert "StoppedError" in reply["error"]
    assert call("end_episode", index=1)["ok"]
    assert time.monotonic() - started < 2.0

    call("clear_stop")
    monkeypatch.setattr(tool_service, "IMAGINE_TIMEOUT_S", 0.3)
    reply = call("imagine", now="Pick up the towel with the left hand.", n=1)
    assert not reply["ok"]
    assert "did not answer within 0.3 s" in reply["error"]
    assert rig.server.connection is not lost

    policy.infer = answer
    released.set()
    timed_out = rig.server.connection
    assert call("imagine", now="Pick up the towel with the left hand.", n=1)["ok"]
    assert rig.server.connection is not timed_out


def test_a_stop_cuts_a_running_chunk_and_refuses_motion_until_cleared(start_service, monkeypatch):
    rig, robot, _, call, _ = start_service()
    commanded = threading.Event()
    command = robot.command

    def observe_command(target):
        command(target)
        commanded.set()

    monkeypatch.setattr(robot, "command", observe_command)
    hold = np.asarray(call("state")["result"]["hold_action"], np.float32)
    chunk = np.repeat(hold[None], 300, axis=0)
    chunk[:, 1] += np.linspace(0.0, 0.1, 300)
    request = {"id": 99, "op": "execute", "actions": tool_service.encode_array(chunk)}
    rig.handle_line(json.dumps(request))
    assert commanded.wait(timeout=10)
    reply = _stop_pending_request(rig)
    assert reply["result"]["ended"] == "stopped by the operator"
    assert 0 < reply["result"]["actions_commanded"] < 300
    stopped_at = robot.commands
    refused = call("execute", actions=tool_service.encode_array(chunk[:5]))
    assert not refused["ok"]
    assert "stopped" in refused["error"]
    assert robot.commands == stopped_at
    call("clear_stop")
    assert call("execute", actions=tool_service.encode_array(chunk[:5]))["ok"]
    assert robot.commands > stopped_at


def test_execute_rejects_malformed_chunks(start_service):
    _, _, _, call, _ = start_service()
    hold = np.asarray(call("state")["result"]["hold_action"], np.float32)
    bad = np.repeat(hold[None], 3, axis=0)
    bad[1, 0] = np.nan
    assert "finite" in call("execute", actions=tool_service.encode_array(bad))["error"]
    assert "[steps, 20]" in call("execute", actions=tool_service.encode_array(hold[None, :19]))["error"]


def _turned(quaternion_wxyz: list[float], degrees: float) -> list[float]:
    start = Rotation.from_quat(quaternion_wxyz, scalar_first=True)
    return (Rotation.from_euler("z", degrees, degrees=True) * start).as_quat(scalar_first=True).tolist()


def test_a_supervised_move_is_previewed_then_run_and_refused_when_it_must_be(start_service):
    _, _, _, call, _ = start_service(server=False)
    observed = call("observe", cameras=["top", "left_wrist"])["result"]
    assert sorted(observed["images"]) == ["left_wrist", "top"]
    left = observed["arms"]["left"]

    preview = call("move", arm="left", delta_m=[0.02, 0.0, 0.01], preflight=True)["result"]
    assert not preview["executed"]
    assert preview["goal_pose"]["position_m"] == pytest.approx(np.add(left["position_m"], [0.02, 0, 0.01]), abs=1e-4)
    assert call("observe", cameras=["top"])["result"]["arms"]["left"] == left

    moved = call("move", arm="left", delta_m=[0.02, 0.0, 0.01], start=preview["start"])["result"]
    assert moved["executed"], moved
    assert moved["reached"], moved
    assert moved["arms"]["left"]["position_m"] == pytest.approx(preview["goal_pose"]["position_m"], abs=1e-3)
    assert moved["arms"]["right"] == observed["arms"]["right"]
    stale = call("move", arm="left", delta_m=[0.01, 0.0, 0.0], start=preview["start"])
    assert "moved after the preview" in stale["error"]

    assert "at most 80 mm" in call("move", arm="left", delta_m=[0.09, 0.0, 0.0])["error"]
    here = moved["arms"]["left"]
    turned_too_far = call("move", arm="left", position_m=here["position_m"],
                          quaternion_wxyz=_turned(here["quaternion_wxyz"], 120))  # fmt: skip
    assert "at most 90 degrees" in turned_too_far["error"]
    turned = call("move", arm="left", position_m=here["position_m"],
                  quaternion_wxyz=_turned(here["quaternion_wxyz"], 45))["result"]  # fmt: skip
    assert turned["reached"]
    assert turned["turn_deg"] == pytest.approx(45, abs=0.5)
    closed = call("move", arm="right", opening=0.2)["result"]
    assert closed["reached"]
    assert closed["arms"]["right"]["opening"] == pytest.approx(0.2, abs=0.01)
    assert "a translation, a target pose or a gripper opening" in call("move", arm="right")["error"]

    assert "no policy server" in call("imagine", now="Pick up the towel with the left hand.")["error"]


def test_a_yam_pair_moves_and_checks_reach_through_inverse_kinematics(start_service):
    robot = _FakeYam()
    _, _, _, call, ready = start_service(robot)
    assert "left arm's base" in ready["frame"]
    assert "0.75" in ready["frame"]
    assert "joint limits" in ready["limits"]
    left = call("observe", cameras=["top"])["result"]["arms"]["left"]

    reachable = call("move", arm="left", position_m=np.add(left["position_m"], [0.03, 0.0, 0.0]).tolist(),
                     preflight=True)  # fmt: skip
    assert reachable["ok"], reachable
    assert not reachable["result"]["executed"]
    far = call("move", arm="left", position_m=np.add(left["position_m"], [1.0, 0.0, 0.0]).tolist(), preflight=True)
    assert "at most 80 mm" in far["error"]

    moved = call("move", arm="left", delta_m=[0.03, 0.0, -0.02])["result"]
    assert moved["reached"], moved
    assert moved["arms"]["left"]["position_m"] == pytest.approx(np.add(left["position_m"], [0.03, 0, -0.02]),
                                                                 abs=2e-3)  # fmt: skip
    assert robot.commands > 0

    hold = np.asarray(call("state")["result"]["hold_action"], np.float32)
    chunk = np.repeat(hold[None], 10, axis=0)
    chunk[:, 2] += np.linspace(0.0, 0.02, 10)
    done = call("execute", actions=tool_service.encode_array(chunk))["result"]
    assert done["ended"] == "finished"
    assert done["state_unified"][2] == pytest.approx(hold[2] + 0.02, abs=2e-3)


def test_an_eef_robots_reach_check_is_its_arms_kinematics_and_its_own_refusals(start_service):
    robot = _FakeEefYam(target_problem=lambda target, arm: "past the right arm's reach" if arm == "right" else None)
    _, _, _, call, _ = start_service(robot, server=False, arms=YAM_RIG)
    arms = call("observe", cameras=["top"])["result"]["arms"]
    left = call("move", arm="left", position_m=np.add(arms["left"]["position_m"], [0.0, 0.0, 0.02]).tolist(),
                preflight=True)  # fmt: skip
    assert left["ok"], left
    right = call("move", arm="right", position_m=np.add(arms["right"]["position_m"], [0.0, 0.0, 0.02]).tolist(),
                 preflight=True)  # fmt: skip
    assert "past the right arm's reach" in right["error"]
    assert "past the right arm's reach" in call("move", arm="right", delta_m=[0.0, 0.0, 0.02])["error"]


def test_the_session_recording_keeps_each_episodes_motion_and_outcome(start_service, tmp_path: pathlib.Path):
    roles = (*_robot.CAMERA_ROLES,)
    recording = _recording.AspireRecording(tmp_path / "rollout", roles=roles, fps=100.0, settings={"task": "Pack."})
    rig, _, _, call, _ = start_service(server=False, recording=recording)
    assert call("home")["ok"]
    info = {"instruction": "Pack.", "planner": "opus", "planner_effort": "low", "harness": "aspire_optimist"}
    assert call("start_episode", index=1, info=info)["ok"]
    assert call("move", arm="left", delta_m=[0.0, 0.0, 0.03])["result"]["reached"]
    hold = np.asarray(call("state")["result"]["hold_action"], np.float32)
    chunk = np.repeat(hold[None], 20, axis=0)
    chunk[:, 1] += np.linspace(0.0, 0.03, 20)
    assert call("execute", actions=tool_service.encode_array(chunk))["ok"]
    assert call("end_episode", index=1)["ok"]
    assert "has not ended" in call("label_episode", index=2, outcome="success")["error"]
    assert call("label_episode", index=1, outcome="success")["ok"]
    rig.closing.set()
    rig.test_thread.join(timeout=10)
    rig.close()
    rig.recording = None
    assert recording.review_process.wait(timeout=120) == 0

    episode = tmp_path / "rollout" / "episodes" / "episode_001"
    data = json.loads((episode / "episode.json").read_text())
    assert (data["index"], data["task"], data["rig"]) == (1, "Pack.", "aspire_optimist")
    assert data["end_wall_s"] > data["start_wall_s"]
    chunks = [json.loads(line) for line in (episode / "chunks.jsonl").read_text().splitlines()]
    assert [chunk["kind"] for chunk in chunks] == ["move", "chunk"]
    assert data["motion_s"] == pytest.approx(sum(chunk["moved_s"] for chunk in chunks))
    assert json.loads((episode / "outcome.json").read_text())["outcome"] == "success"
    ticks = np.load(tmp_path / "rollout" / "rollout_rollout_ticks.npz")
    assert set(np.unique(ticks["episode"])) == {-1, 1}
    meta = json.loads((tmp_path / "rollout" / "rollout_rollout.json").read_text())
    assert meta["status"] == "complete", meta
    assert meta["episodes"]["1"]["motion_frames"] > 0
    assert (episode / "review.mp4").stat().st_size > 0


def test_unified_actions_hold_the_state_they_encode():
    state = _bridge.EefBridge().unified_state(_home_state())
    action = tool_service.unified_actions(state)[0]
    decoded = _bridge.EefBridge().decode(action[None], _home_state())
    np.testing.assert_allclose(decoded.targets[0], _home_state(), atol=1e-5)
    assert yam_policy.plan_duration_s(1, 30.0) == 0.0


def test_only_replies_reach_the_protocol_stream_whatever_the_robots_libraries_print():
    script = (
        "import os\n"
        "from apps.planner_harness.rig_client import tool_service\n"
        "replies = tool_service.protocol_stream()\n"
        "print('the env resets')\n"
        "os.write(1, b'a C library writes\\n')\n"
        "replies.write('{\"ok\": true}\\n')\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONWARNINGS": "ignore"}, check=True)  # fmt: skip
    assert done.stdout == '{"ok": true}\n'
    assert "the env resets" in done.stderr
    assert "a C library writes" in done.stderr


def test_an_eef_robot_whose_arms_disagree_with_its_poses_is_refused_a_move(start_service):
    robot = _FakeEefYam()
    wrong = _config.RigArms.from_json({**YAM_RIG.to_json(), "right_base": {"position": [0.0, -0.70, 0.0]}})
    _, _, _, call, _ = start_service(robot, server=False, arms=wrong)
    arms = call("observe", cameras=["top"])["result"]["arms"]
    answer = call("move", arm="left", position_m=np.add(arms["left"]["position_m"], [0.0, 0.0, 0.02]).tolist(),
                  preflight=True)  # fmt: skip
    assert "check their URDF, tool and bases" in answer["error"]


def test_a_move_tolerates_a_late_or_slow_robot_and_ends_early_for_a_stalled_gripper(start_service):
    # Late: 10 ticks (0.1 s at the test's 100 Hz loop) behind the move, past the old two-tick allowance but not still
    # for long enough to look blocked on a loaded test machine.
    _, robot, _, call, _ = start_service(_LaggingYam(10), server=False)
    moved = call("move", arm="right", delta_m=[0.0, 0.0, 0.04])
    assert moved["ok"], moved
    assert robot.commands > 0

    _, _, _, call, _ = start_service(_SlowYam(0.02), server=False)
    slow = call("move", arm="right", delta_m=[0.0, 0.0, 0.04])
    assert slow["ok"], slow

    _, _, _, call, _ = start_service(_LaggingYam(30, stuck=True), server=False)
    blocked = call("move", arm="right", delta_m=[0.0, 0.0, 0.04])["result"]
    assert blocked["ended"].startswith("blocked: a gripper stopped")
    assert not blocked["reached"]
    assert call("state")["ok"], "a blocked move ends the move, not the session"


@pytest.mark.parametrize("rest_at_end", [True, False])
def test_a_session_ends_with_the_arms_at_rest_when_the_rig_asks(monkeypatch, rest_at_end):
    rested = []
    robot = _robot.FakeRobot(image_height=36, image_width=64)
    monkeypatch.setattr(robot, "rest", lambda: rested.append(True))
    monkeypatch.delenv("HARNESS_SERVER_ADDRESS", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    args = _client.build_parser().parse_args([
        "service", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--control-hz", "100",
        *(["--rest-at-end"] if rest_at_end else []),
    ])  # fmt: skip
    assert tool_service.serve(args, robot, _Lines()) == 0
    assert rested == ([True] if rest_at_end else [])
