"""The rig client's control loop on the fake robot, with the fake policy in process and a scripted planner."""

import concurrent.futures
import functools
import itertools
import json
import pathlib
import queue
import threading
import time
import types
from unittest import mock

import numpy as np
import pytest

from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import fake_policy
from apps.planner_harness.rig_client import history as _history
from apps.planner_harness.rig_client import link as _link
from apps.planner_harness.rig_client import policy as _policy
from apps.planner_harness.rig_client import recording as _recording
from apps.planner_harness.rig_client import robot as _robot
from optimist.policies import yam_policy
from optimist_client import websocket_client_policy
from optimist_core import yam_inputs


def test_history_reads_frames_and_states_on_its_own_clock():
    history = _history.History(window_s=1.0)
    frames = [{"top": np.full((2, 2, 3), index, np.uint8)} for index in range(30)]
    for index in range(30):
        history.push(index * 0.1, frames[index], np.full(3, index, np.float32), captured_s=100.0 + index)
    offsets = _history.history_offsets_s(1.0, 4)
    assert offsets == [-1.0, -0.75, -0.5, -0.25]
    assert history.covers(2.92, offsets)
    assert not history.covers(2.9, [-1.5])
    picked, captured = history.frames_at(2.92, offsets)
    assert [int(frame["top"][0, 0, 0]) for frame in picked] == [19, 22, 24, 27]
    assert captured == [119.0, 122.0, 124.0, 127.0]
    history.mark_episode_start()
    states, pads = history.states_at_lags(2.9, [0.5, 0.0], np.zeros(3))
    np.testing.assert_array_equal(states, np.zeros((2, 3)))
    assert pads.all()
    history.push(3.0, frames[0], np.full(3, 7.0, np.float32), captured_s=0.0)
    states, pads = history.states_at_lags(3.0, [0.5, 0.0], np.zeros(3))
    np.testing.assert_array_equal(states, np.full((2, 3), 7.0))
    assert pads.tolist() == [True, False]
    with pytest.raises(ValueError, match="must increase"):
        history.push(3.0, frames[0], np.zeros(3), captured_s=0.0)


class _LocalServer(_policy.PolicyServer):
    """The fake policy in process, behind the policy server's interface."""

    def __init__(self, policy: fake_policy.FakePolicy) -> None:
        self.address, self.client_id, self.metadata, self._policy = "local:0", "test", fake_policy.metadata(), policy
        self.request_frames = "raw"

    def infer(self, request: dict) -> dict:
        return self._policy.infer(request)

    def reconnect(self) -> "_LocalServer":
        return self


class _ProtocolServer(_policy.PolicyServer):
    """Answers generate and choose like an interactive server with the given metadata, recording each request."""

    def __init__(self, metadata: dict) -> None:
        self.metadata, self.requests = metadata, []
        self.request_frames = "raw"

    def infer(self, request: dict) -> dict:
        self.requests.append(request)
        if request["interactive_mode"] == "choose":
            return {"actions": np.full((2, 20), request["candidate_index"], np.float32)}
        candidates = np.arange(3, dtype=np.float32)[:, None, None] * np.ones((3, 2, 20), np.float32)
        reply = {"candidate_actions": candidates, "values": np.array([0.1, 0.9, 0.3], np.float32), "session_id": "s",
                 "policy_timing": {"infer_ms": 900.0}}  # fmt: skip
        if request.get("choose_best"):
            reply.update(chosen_index=1, actions=candidates[1])
        return reply


def _protocol_request() -> dict:
    return {"observation/composite_rgb": np.zeros((8, 16, 3), np.uint8),
            "observation/history/composite_rgb": np.zeros((4, 8, 16, 3), np.uint8)}  # fmt: skip


def test_a_server_that_chooses_commits_best_of_n_in_one_round_trip_with_raw_frames():
    server = _ProtocolServer({"chooses_best_in_generate": True, "decodes_jpeg_frame_stacks": True})

    choice = server.generate_and_choose(_protocol_request(), 3)

    (request,) = server.requests
    assert request["choose_best"] is True
    assert isinstance(request["observation/composite_rgb"], np.ndarray)
    assert isinstance(request["observation/history/composite_rgb"], np.ndarray)
    assert choice.index == 1
    np.testing.assert_array_equal(choice.actions, np.ones((2, 20), np.float32))
    assert choice.policy_timing == {"infer_ms": 900.0}


def test_an_older_server_gets_a_choose_after_generate():
    server = _ProtocolServer({})

    choice = server.generate_and_choose(_protocol_request(), 3)

    generate, choose = server.requests
    assert "choose_best" not in generate
    assert (choose["interactive_mode"], choose["candidate_index"]) == ("choose", 1)
    assert choice.index == 1
    np.testing.assert_array_equal(choice.actions, np.ones((2, 20), np.float32))


@pytest.mark.parametrize(
    ("field", "invalid", "message"),
    [
        ("candidate_actions", np.full((3, 2, 20), np.inf), "non-finite candidate actions"),
        ("values", [0.1, np.nan, 0.3], "non-finite candidate values"),
        ("values", [0.1, 0.9], "one value per candidate"),
    ],
)
def test_invalid_candidates_never_reach_choose(monkeypatch, field, invalid, message):
    server = _ProtocolServer({})
    infer = server.infer
    monkeypatch.setattr(server, "infer", lambda request: {**infer(request), field: invalid})
    with pytest.raises(RuntimeError, match=message):
        server.generate_and_choose(_protocol_request(), 3)
    assert [request["interactive_mode"] for request in server.requests] == ["generate"]


class _ScriptedPlanner:
    """The planner side for the loop: the same Now/Next for `chunks` requests, then Done."""

    def __init__(self, chunks: int) -> None:
        self.chunks, self.observed, self.executed = chunks, 0, []
        self.policy_views: list[tuple[dict, str]] = []
        self.active = None
        self.views_cropped = False
        self.last_timing = {"checker_s": 0.0, "decide_s": 0.0}

    def observe(self, time_s, frames_rgb, *, motion=None, arms=(), cancel=None) -> _link.NowNextPlan:
        del frames_rgb, motion, arms, cancel
        self.observed += 1
        if self.observed > self.chunks:
            raise _link.EpisodeFinishedError("done")
        return _link.NowNextPlan(time_s, "Fold the towel in half.", None)

    def chunk_executed(self, executed_steps: int, planned_steps: int, problem: str | None = None) -> None:
        self.executed.append((executed_steps, planned_steps, problem))

    def start_episode(self, task: str) -> None: ...
    def record_frame(self, time_s: float, top_rgb: np.ndarray) -> None: ...

    def record_policy_view(self, frames: dict, prompt: str) -> None:
        self.policy_views.append((frames, prompt))

    def interrupt(self, reason: str) -> None: ...
    def set_task(self, task: str) -> None: ...
    def log(self) -> list:
        return []


class _Console:
    def __init__(self) -> None:
        self.lines: queue.Queue[str] = queue.Queue()
        self.interrupt = threading.Event()

    def poll(self) -> str | None:
        try:
            return self.lines.get_nowait()
        except queue.Empty:
            return None

    def wait(self, prompt: str = "") -> str:
        return self.lines.get()

    def discard_pending(self) -> list[str]:
        return []


class _NoVideo:
    def __init__(self, path: pathlib.Path, fps: float) -> None:
        self.frames = 0

    def append_data(self, frame: np.ndarray) -> None:
        self.frames += 1

    def close(self) -> None: ...


def _wait_for(condition, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("Timed out.")
        time.sleep(0.02)


@pytest.mark.parametrize("outcome", ["success", "failure", "pause", "timeout"])
def test_video_fetch_yields_to_fresh_planning_or_pauses(tmp_path, monkeypatch, outcome):
    started, release = threading.Event(), threading.Event()
    server = _LocalServer(fake_policy.FakePolicy())

    def fetch(session_id):
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("test did not release the fetch")
        if outcome == "failure":
            raise RuntimeError("decode failed")
        return [[b"frame"]]

    monkeypatch.setattr(server, "futures_jpeg", fetch)
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: server)
    args = _client.build_parser().parse_args(
        ["live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path)]
    )
    rig = _client.RigClient(args, _robot.FakeRobot(), _Console(), video_writer_factory=_NoVideo)
    rig.link = _ScriptedPlanner(chunks=1)
    rig.state, rig.slow_ticks = "run", args.settle_ticks
    sent = []
    monkeypatch.setattr(rig.worker, "submit", sent.append)
    monkeypatch.setattr(rig, "_report_crops", lambda current: None)
    monkeypatch.setattr(_client, "history_inputs", lambda *args: _client.HistoryInputs([], [], None, None))
    now = 10.0
    monkeypatch.setattr(_client, "time", types.SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    archive = rig.recorder.candidates
    try:
        archive.add(0, _policy.Candidates(np.zeros((1, 2, 20)), None, "s"), 0, "task", server)
        assert archive.fetching(server.address)
        assert not archive.fetching("other:0")
        assert started.wait(timeout=5)
        original = rig.robot.observe()
        rig.commanded = original.state.copy()
        rig._run_tick(1, original, now)
        assert not sent
        assert rig.state == "run"
        if outcome == "pause":
            rig._handle("p", 2)
        elif outcome == "timeout":
            now += _client.FUTURES_WAIT_S
            rig._run_tick(2, rig.robot.observe(), now)
            assert rig.recorder.events[-1]["futures_timeout"] == server.address
        release.set()
        _wait_for(lambda: not archive.fetching(server.address))
        if outcome in ("pause", "timeout"):
            assert rig.state == "paused"
            assert not sent
            rig._handle("", 3)
        now += 0.1
        fresh = rig.robot.observe()
        rig._run_tick(4, fresh, now)
        (request,) = sent
        assert request.current is fresh
        assert request.record.generation == rig.generation
        assert rig.consecutive_errors == 0
    finally:
        release.set()
        rig.recorder.close({})
        rig.resize_pool.shutdown()
    with np.load(archive.directory / "req_0000_r0.npz") as saved:
        assert saved["futures_jpeg_sizes"].shape == (1, 0 if outcome == "failure" else 1)


def test_finished_request_still_occupies_worker_until_taken(monkeypatch):
    worker = _client.RequestWorker(None)

    def publish(result):
        with worker._lock:
            worker._result = result

    monkeypatch.setattr(worker, "_run", publish)
    result = object()
    worker.submit(result)
    _wait_for(lambda: not worker.busy)
    assert not worker.can_submit
    assert worker.take() is result
    assert worker.can_submit


def test_the_planners_done_can_pause_the_episode_for_the_operator(tmp_path, monkeypatch):
    policy = fake_policy.FakePolicy()
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--history-seconds", "1.5", "--history-frames", "4", "--actions-per-chunk", "6", "--settle-ticks", "2",
        "--task", "Fold the towel in half.", "--planner-done", "pause",
    ])  # fmt: skip
    console = _Console()
    rig = _client.RigClient(args, _robot.FakeRobot(), console, video_writer_factory=_NoVideo)
    rig.link = _ScriptedPlanner(chunks=1)
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    console.lines.put("")
    _wait_for(lambda: rig.state == "paused")
    assert not rig.awaiting_outcome
    console.lines.put("q")
    _wait_for(lambda: rig.awaiting_outcome)
    console.lines.put("")
    console.lines.put("q")
    thread.join(timeout=60)
    assert not thread.is_alive()

    log = json.loads(pathlib.Path(tmp_path / f"rollout_{rig.stamp}.json").read_text())
    assert [event["reason"] for event in log["events"] if "episode_end" in event] == ["operator ended the episode"]
    assert any("planner_done" in event for event in log["events"])


@pytest.mark.parametrize(("review", "failed"), [(False, False), (True, False), (True, True)])
def test_first_episode_label_snapshots_before_trial_close(tmp_path, monkeypatch, caplog, review, failed):
    server = _LocalServer(fake_policy.FakePolicy())
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: server)
    args = _client.build_parser().parse_args(
        ["live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path)]
    )
    args.review_videos = review
    rig = _client.RigClient(args, _robot.FakeRobot(), _Console(), video_writer_factory=_NoVideo)
    snapshot = mock.Mock(wraps=rig.recorder.snapshot, side_effect=OSError("disk full") if failed else None)
    monkeypatch.setattr(rig.recorder, "snapshot", snapshot)
    renderer = mock.Mock()
    monkeypatch.setattr(_client, "subprocess", renderer)
    try:
        rig.episode_index = 1
        rig.episode_dir = tmp_path / "episodes" / "episode_001"
        rig.episode_dir.mkdir(parents=True)
        rig.awaiting_outcome = True
        state = rig.robot.observe().state
        rig.recorder.requests.append(
            _recording.RequestRecord(
                request_id=1,
                episode=1,
                generation=0,
                send_tick=0,
                send_wall_time=1.0,
                observation_time_s=1.0,
                obs_state=state,
                obs_state_unified=rig.server.bridge.unified_state(state),
                history_offsets_s=[],
                history_capture_times_s=[],
            )
        )
        rig._handle("s", 1)
        snapshot.assert_called_once()
        assert renderer.Popen.call_count == int(review and not failed)
        assert json.loads((rig.episode_dir / "outcome.json").read_text())["outcome"] == "success"
        if failed:
            assert "disk full" in caplog.text
        else:
            prefix = rig.recorder.prefix
            assert json.loads(prefix.with_suffix(".json").read_text())["events"][-1]["outcome"] == "success"
            assert json.loads(pathlib.Path(f"{prefix}_requests.json").read_text())[0]["episode"] == 1
            with np.load(f"{prefix}_requests.npz") as saved:
                np.testing.assert_allclose(saved["obs_state"][0], state)
            assert pathlib.Path(f"{prefix}_ticks.npz").is_file()
    finally:
        rig.recorder.close(rig._trial_settings())
        rig.resize_pool.shutdown()


def _run_two_chunk_episode(
    tmp_path: pathlib.Path, monkeypatch, server: _LocalServer
) -> tuple[_client.RigClient, _ScriptedPlanner]:
    """A best-of-2 episode of two chunks on the fake robot against `server`, ended as a success."""
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: server)
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--candidates", "2", "--history-seconds", "1.5", "--history-frames", "4", "--actions-per-chunk", "6",
        "--settle-ticks", "2", "--task", "Fold the towel in half.",
    ])  # fmt: skip
    console = _Console()
    rig = _client.RigClient(args, _robot.FakeRobot(), console, video_writer_factory=_NoVideo)
    planner = rig.link = _ScriptedPlanner(chunks=2)
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    console.lines.put("")
    _wait_for(lambda: rig.awaiting_outcome)
    console.lines.put("s")
    console.lines.put("q")
    thread.join(timeout=60)
    assert not thread.is_alive()
    return rig, planner


def test_an_episode_runs_best_of_n_chunks_until_the_planner_is_done(tmp_path, monkeypatch):
    rig, planner = _run_two_chunk_episode(tmp_path, monkeypatch, _LocalServer(fake_policy.FakePolicy()))

    assert planner.executed == [(6, 6, None), (6, 6, None)]
    (episode,) = (tmp_path / "episodes").iterdir()
    assert json.loads((episode / "outcome.json").read_text())["outcome"] == "success"
    chunks = [json.loads(line) for line in (episode / "chunks.jsonl").read_text().splitlines()]
    assert [chunk["rig_request"] for chunk in chunks] == [1, 2]
    meta = json.loads((episode / "episode.json").read_text())
    assert meta["start_wall_s"] <= chunks[0]["wall_s"] <= chunks[-1]["wall_s"] <= meta["end_wall_s"]
    # The first chunk of an episode follows no chunk; the second logs where the wait since the first went.
    assert "latency" not in chunks[0]
    # The in-process fake policy has no round trip to time, so its policy time stays one part.
    unsplit = {"client", "policy_prepare", "policy_server_other", "policy_network", "policy_encode"}
    assert set(chunks[1]["latency"]) == {*_recording.LATENCY_PARTS, "gap_s"} - unsplit
    assert chunks[1]["latency"]["gap_s"] > 0

    prefix = tmp_path / f"rollout_{rig.stamp}"
    requests = json.loads(pathlib.Path(f"{prefix}_requests.json").read_text())
    assert [request["accepted"] for request in requests] == [True, True, False]
    assert requests[2]["error"] == "the planner ended the episode"
    for request in requests[:2]:
        assert request["chosen_index"] == int(np.argmax(request["candidate_values"]))
        assert request["prompt"] == "Now: Fold the towel in half."
    arrays = np.load(f"{prefix}_requests.npz")
    assert arrays["targets"].shape == (3, 6, _robot.EEF_DIM)
    assert arrays["actions"].shape == (3, 90, 20)
    # The fake robot reports gripper poses, so no server may give it joint actions.
    assert arrays["joint_actions"].shape == (3, 90, 0)
    assert np.isnan(arrays["joint_actions"]).all(), "a unified-action server's requests have no joint actions"

    index = [json.loads(line) for line in (prefix.parent / f"rollout_{rig.stamp}_candidates" / "index.jsonl")
             .read_text().splitlines()]  # fmt: skip
    assert sorted(line["request"] for line in index) == [1, 2]
    assert all(line["candidates"] == 2 and line["frames"] == fake_policy.FUTURE_FRAMES for line in index)

    ticks = np.load(f"{prefix}_ticks.npz")
    running = ticks["run_state"] == 1
    assert set(ticks["episode"][running]) == {1}
    assert set(ticks["episode"][~running]) == {-1}
    assert set(ticks["plan_id"][ticks["plan_id"] >= 0]) == {1, 2}
    log = json.loads(pathlib.Path(f"{prefix}.json").read_text())
    assert log["format_version"] == 4
    assert log["robot"]["state_space"] == "bimanual_eef"
    assert [event["episode_start"] for event in log["events"] if "episode_start" in event] == [1]
    assert [event["outcome"] for event in log["events"] if "outcome" in event] == ["success"]


class _TaskOnlyLink(_link.PlannerLink):
    """The planner link of an end-to-end trial: asking the planner fails the test, and the console's views are kept."""

    def __init__(self, out_dir: pathlib.Path) -> None:
        super().__init__(out_dir, max_chunks=5)
        self.policy_views: list[tuple[dict, str]] = []

    def observe(self, time_s, frames_rgb, *, motion=None, arms=(), cancel=None) -> _link.NowNextPlan:
        raise AssertionError("A request to an end-to-end server asked the planner.")

    def record_policy_view(self, frames: dict, prompt: str) -> None:
        self.policy_views.append((frames, prompt))


@pytest.mark.parametrize("switch_task", [False, True], ids=["unchanged", "late_reply"])
def test_an_end_to_end_server_reads_the_episodes_task_as_its_one_step(tmp_path, monkeypatch, switch_task):
    server = _LocalServer(fake_policy.FakePolicy())
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: server)
    monkeypatch.setenv("HARNESS_SERVERS", json.dumps({"finetune": {"address": "local:0", "end_to_end": True}}))
    monkeypatch.setenv("HARNESS_SERVER", "finetune")
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--history-seconds", "1.5", "--history-frames", "4", "--actions-per-chunk", "6", "--settle-ticks", "2",
        "--task", "put shirt on hanger and place hanger on rack",
    ])  # fmt: skip
    console = _Console()
    rig = _client.RigClient(args, _robot.FakeRobot(), console, video_writer_factory=_NoVideo)
    link = rig.link = _TaskOnlyLink(tmp_path)
    new_task = "fold the towel in half"
    if switch_task:
        monkeypatch.setattr(_client._link, "forward_settings", lambda changes: {})
        generate = server.generate_and_choose

        def delayed_reply(request, num_candidates, *, staged=None):
            reply = generate(request, num_candidates, staged=staged)
            if rig.request_count == 1:
                # The policy has chosen a chunk. Only deliver it once the operator has changed the task.
                console.lines.put(f"task {new_task}")
                _wait_for(lambda: link.task == new_task)
            return reply

        monkeypatch.setattr(server, "generate_and_choose", delayed_reply)
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    console.lines.put("")
    _wait_for(lambda: len(link.policy_views) >= 2 and any(record.accepted for record in rig.recorder.requests))
    console.lines.put("q")
    _wait_for(lambda: rig.awaiting_outcome)
    console.lines.put("f")
    console.lines.put("q")
    thread.join(timeout=60)
    assert not thread.is_alive()

    requests = json.loads(pathlib.Path(tmp_path / f"rollout_{rig.stamp}_requests.json").read_text())
    accepted = [request for request in requests if request["accepted"]]
    assert accepted
    # As a policy trained on the episode's instruction read it: one step, no Next.
    initial = "Now: put shirt on hanger and place hanger on rack."
    expected = f"Now: {new_task}." if switch_task else initial
    assert {request["prompt"] for request in accepted} == {expected}
    assert {prompt for _, prompt in link.policy_views} == {initial, expected}
    if switch_task:
        stale = requests[0]
        assert stale["prompt"] == initial
        assert stale["error"] is None
        assert stale["reject_reason"] == _client.STALE_REJECTION
        with np.load(tmp_path / f"rollout_{rig.stamp}_ticks.npz") as ticks:
            assert stale["request_id"] not in ticks["plan_id"]
            assert accepted[0]["request_id"] in ticks["plan_id"]
    assert set(link.policy_views[0][0]) == set(_robot.CAMERA_ROLES)


def test_an_episodes_first_request_carries_only_frames_from_after_its_start(tmp_path, monkeypatch):
    policy = fake_policy.FakePolicy()
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--history-seconds", "1.5", "--history-frames", "4", "--actions-per-chunk", "6", "--settle-ticks", "2",
        "--history-sweep-s", "0", "--task", "Fold the towel in half.",
    ])  # fmt: skip
    console = _Console()
    rig = _client.RigClient(args, _robot.FakeRobot(), console, video_writer_factory=_NoVideo)
    rig.link = _ScriptedPlanner(chunks=1)
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    # The operator rearranges the scene while the arms stand parked: the idle history fills and stops advancing.
    _wait_for(lambda: rig.history.covers(rig.history_clock, rig.request_format.history_offsets_s))
    time.sleep(1.0)
    console.lines.put("")
    _wait_for(lambda: rig.awaiting_outcome)
    console.lines.put("s")
    console.lines.put("q")
    thread.join(timeout=60)
    assert not thread.is_alive()

    prefix = tmp_path / f"rollout_{rig.stamp}"
    events = json.loads(pathlib.Path(f"{prefix}.json").read_text())["events"]
    (start_tick,) = [event["tick"] for event in events if "episode_start" in event]
    ticks = np.load(f"{prefix}_ticks.npz")
    (start_time_s,) = ticks["observation_time_s"][ticks["tick"] == start_tick]
    first_request = json.loads(pathlib.Path(f"{prefix}_requests.json").read_text())[0]
    assert min(first_request["history_capture_times_s"]) >= start_time_s


def test_starting_an_episode_that_needs_a_home_homes_the_arms_first(tmp_path, monkeypatch):
    policy = fake_policy.FakePolicy()
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--history-seconds", "1.5", "--history-frames", "4", "--actions-per-chunk", "6", "--settle-ticks", "2",
        "--task", "Fold the towel in half.", "--home-before-start",
    ])  # fmt: skip
    robot = _robot.FakeRobot()
    homes = []
    monkeypatch.setattr(robot, "home", lambda: homes.append(time.monotonic()))
    console = _Console()
    rig = _client.RigClient(args, robot, console, video_writer_factory=_NoVideo)
    rig.link = _ScriptedPlanner(chunks=1)
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    console.lines.put("")
    _wait_for(lambda: rig.awaiting_outcome)
    console.lines.put("s")
    console.lines.put("q")
    thread.join(timeout=60)
    assert not thread.is_alive()

    assert len(homes) == 1
    events = json.loads(pathlib.Path(tmp_path / f"rollout_{rig.stamp}.json").read_text())["events"]
    kinds = [kind for event in events for kind in ("reset", "episode_start") if kind in event]
    assert kinds == ["reset", "episode_start"]


def test_rest_puts_the_arms_down_the_next_episode_homes_them_and_ending_the_trial_rests_them(tmp_path, monkeypatch):
    policy = fake_policy.FakePolicy()
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--history-seconds", "1.5", "--history-frames", "4", "--actions-per-chunk", "6", "--settle-ticks", "2",
        "--task", "Fold the towel in half.", "--home-before-start", "--rest-at-end",
    ])  # fmt: skip
    robot = _robot.FakeRobot()
    moves = []
    monkeypatch.setattr(robot, "home", lambda: moves.append("home"))
    monkeypatch.setattr(robot, "rest", lambda: moves.append("rest"))
    console = _Console()
    rig = _client.RigClient(args, robot, console, video_writer_factory=_NoVideo)
    rig.link = _ScriptedPlanner(chunks=1)
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    for line in ("r", "rest", ""):
        console.lines.put(line)
    _wait_for(lambda: rig.awaiting_outcome)
    console.lines.put("s")
    console.lines.put("q")
    thread.join(timeout=60)
    assert not thread.is_alive()

    assert moves == ["home", "rest", "home", "rest"]


class _StalledBrokerEnv:
    """A broker env whose camera stream stops after `frames` observations."""

    def __init__(self, frames: int) -> None:
        self.frames, self.sent = frames, []

    def _raw(self) -> dict:
        image = np.zeros((4, 4, 3), np.uint8)
        joints = {f"{arm}/joint_pos": np.zeros(6) for arm in ("left", "right")}
        grippers = {f"{arm}/gripper_pos": np.zeros(1) for arm in ("left", "right")}
        return {"robot": {**joints, **grippers}, "images": dict.fromkeys(_robot.CAMERA_ROLES, image)}

    def poll_broker_obs(self, timeout_ms: int = 0) -> dict | None:
        if self.frames <= 0:
            return None
        self.frames -= 1
        return self._raw()

    def send_command(self, action: np.ndarray) -> None:
        self.sent.append(action)


def test_a_stalled_camera_stream_is_a_robot_fault_not_a_hang():
    from apps.planner_harness.rig_client import yam

    robot = yam.YamRobot(_StalledBrokerEnv(frames=1), gripper_open=1.0, gripper_open_ramp_s=1.0)
    robot.command(np.zeros(14, np.float32))
    with pytest.raises(_robot.RobotFaultError, match="camera node or sync_broker stopped"):
        robot.command(np.zeros(14, np.float32))
    with pytest.raises(_robot.RobotFaultError):
        robot.home()


def test_a_robot_fault_ends_the_trial_and_is_reported(tmp_path, monkeypatch, capsys):
    policy = fake_policy.FakePolicy()
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--history-seconds", "1.5", "--history-frames", "4", "--actions-per-chunk", "6", "--settle-ticks", "2",
        "--task", "Fold the towel in half.",
    ])  # fmt: skip
    robot = _robot.FakeRobot()
    commands = []

    def command(target):
        commands.append(target)
        if len(commands) > 20:
            raise _robot.RobotFaultError("cameras stopped")

    monkeypatch.setattr(robot, "command", command)
    rig = _client.RigClient(args, robot, _Console(), video_writer_factory=_NoVideo)
    rig.link = _ScriptedPlanner(chunks=100)
    rig.console.lines.put("")
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    thread.join(timeout=60)
    assert not thread.is_alive()

    assert "Robot fault: cameras stopped" in capsys.readouterr().out
    events = json.loads(pathlib.Path(tmp_path / f"rollout_{rig.stamp}.json").read_text())["events"]
    assert [event["reason"] for event in events if "episode_end" in event] == ["the trial ended"]


def test_a_flag_the_client_does_not_know_is_refused_not_ignored():
    with pytest.raises(SystemExit, match="each flag must be its own argument"):
        _client.main(
            ["live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--home-before-start --rest-at-end"]
        )


class _RestingBrokerEnv(_StalledBrokerEnv):
    """A broker env whose arms start raised; `return_to_rest` folds them, and a poll that does not wait sees nothing
    new (the env's own move read the frames published meanwhile)."""

    def __init__(self) -> None:
        super().__init__(frames=1000)
        self.joints = np.full(6, 0.8)

    def _raw(self) -> dict:
        raw = super()._raw()
        raw["robot"].update({f"{arm}/joint_pos": self.joints.copy() for arm in ("left", "right")})
        return raw

    def poll_broker_obs(self, timeout_ms: int = 0) -> dict | None:
        return None if timeout_ms == 0 else super().poll_broker_obs(timeout_ms)

    def return_to_rest(self) -> None:
        self.joints = np.zeros(6)


def test_after_resting_the_yam_adapter_observes_the_rest_pose_not_the_pose_it_left():
    from apps.planner_harness.rig_client import yam

    env = _RestingBrokerEnv()
    robot = yam.YamRobot(env, gripper_open=1.0, gripper_open_ramp_s=1.0)
    robot.command(np.zeros(14, np.float32))
    assert robot.observe().state[0] == pytest.approx(0.8)
    robot.rest()
    np.testing.assert_allclose(robot.observe().state[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], 0.0)


def test_the_requests_file_keeps_unified_and_joint_actions_apart():
    unified, joint = np.ones((90, 20), np.float32), np.full((45, 14), 2.0, np.float32)
    records = [
        types.SimpleNamespace(actions=unified),
        types.SimpleNamespace(actions=joint),
        types.SimpleNamespace(actions=None),
    ]

    unified_rows = _recording._actions_of_width(records, _recording.UNIFIED_ACTION_DIM, 14)
    joint_rows = _recording._actions_of_width(records, 14, 14)

    np.testing.assert_array_equal(unified_rows[0], unified)
    assert np.isnan(unified_rows[1:]).all()
    np.testing.assert_array_equal(joint_rows[1, :45], joint)
    assert np.isnan(joint_rows[1, 45:]).all()
    assert np.isnan(joint_rows[[0, 2]]).all()
    with pytest.raises(ValueError, match="width"):
        _recording._actions_of_width([types.SimpleNamespace(actions=np.ones((90, 7)))], 20, 14)


def test_switching_to_an_unscored_server_resets_the_live_request_and_run_record(tmp_path, monkeypatch, capsys):
    policy = fake_policy.FakePolicy()
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
    servers = {"scored": {"address": "fake:1", "values": True}, "plain": {"address": "fake:2"}}
    monkeypatch.setenv("HARNESS_SERVERS", json.dumps(servers))
    monkeypatch.setenv("HARNESS_SERVER", "scored")
    monkeypatch.setenv("HARNESS_CANDIDATES", "4")
    changes = []
    monkeypatch.setattr(_link, "forward_settings", changes.append)
    args = _client.build_parser().parse_args(
        ["live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path)]
    )
    rig = _client.RigClient(args, _robot.FakeRobot(), _Console(), video_writer_factory=_NoVideo)
    assert rig.settings.candidates == 4
    rig.apply_setting("set server plain")
    assert rig.settings.candidates == 1
    assert changes == [{"server": "plain", "n": "1"}]
    rig.apply_setting("set n 4")
    assert "Refused: Server plain" in capsys.readouterr().out
    assert rig.settings.candidates == 1
    assert len(changes) == 1
    rig.apply_setting("set server scored")
    rig.apply_setting("set n 2")
    assert rig.settings.candidates == 2
    assert changes[-1] == {"n": "2"}


def test_history_seeding_follows_the_launchers_switch_and_a_live_set(tmp_path, monkeypatch, capsys):
    policy = fake_policy.FakePolicy()
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
    monkeypatch.setenv("HARNESS_SEED_HISTORY", "0")
    monkeypatch.setattr(_link, "forward_settings", lambda changes: {"settings": "", "errors": []})
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--history-sweep-s", "0.5", "--task", "Fold the towel in half.",
    ])  # fmt: skip
    rig = _client.RigClient(args, _robot.FakeRobot(), _Console(), video_writer_factory=_NoVideo)
    assert not rig.settings.seed_history
    rig._home(0)
    assert not rig.sweep_due, "with seeding off, homing does not back the arms off for a sweep"

    rig.apply_setting("set seed on")
    rig._home(0)
    assert rig.sweep_due
    rig.apply_setting("set seed off")
    assert not rig.sweep_due, "a back-off done for a sweep that is now off is not swept forward"
    rig.apply_setting("set seed maybe")
    out = capsys.readouterr().out
    assert "History seeding takes effect at the next homing" in out
    assert "Refused: set seed takes on or off" in out
    assert "history seeding off" in rig.settings.label()


_ASYNC = {"async_execution": {"execution_horizon": 30, "sync_above_ms": 900.0}}


class _DreamServer(_policy.PolicyServer):
    """A Dream-1 bridge on other arms whose answer moves the left gripper 2 mm forward per row from the poses it was
    sent (row 0 at them). `on_request` sees each request as it arrives."""

    def __init__(self, metadata: dict | None = None, on_request=None) -> None:
        self.address, self.client_id, self.requests = "dream:0", "test", []
        self.metadata = {"policy_backend": "dream", **(metadata or {})}
        self.on_request = on_request

    def infer(self, request: dict) -> dict:
        if self.on_request is not None:
            self.on_request(request)
        self.requests.append(request)
        state, per_key = request["dream_state"], {}
        for side in ("left", "right"):
            xyz = np.tile(state[f"state.{side}_eef_xyz"], (48, 1)).astype(np.float64)
            if side == "left":
                xyz[:, 0] += 0.002 * np.arange(48)
            per_key[f"action.{side}_eef_xyz"] = xyz
            per_key[f"action.{side}_eef_rot6"] = np.tile(state[f"state.{side}_eef_rot6"], (48, 1))
            per_key[f"action.{side}_grip"] = np.tile(state[f"state.{side}_grip"], (48, 1))
        return {"per_key": per_key, "dream_timing": {"rtt_ms": 400.0}, "dream_session_id": "session"}


def _run_dream_episode(tmp_path, monkeypatch, server, robot, *, min_requests: int, extra_args=(), on_rig=None):
    """Run one Dream-1 episode on `robot` until `server` has had `min_requests` requests; return the rig client."""
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: server)
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--settle-ticks", "2", "--task", "Fold the towel in half.", *extra_args,
    ])  # fmt: skip
    console = _Console()
    rig = _client.RigClient(args, robot, console, video_writer_factory=_NoVideo)
    rig.link = _ScriptedPlanner(chunks=0)
    if on_rig is not None:
        on_rig(rig)
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    console.lines.put("")
    _wait_for(lambda: len(server.requests) >= min_requests)
    console.lines.put("q")
    _wait_for(lambda: rig.awaiting_outcome)
    console.lines.put("f")
    console.lines.put("q")
    thread.join(timeout=60)
    assert not thread.is_alive()
    return rig


def _requests_and_arrays(tmp_path, rig) -> tuple[list[dict], dict]:
    prefix = tmp_path / f"rollout_{rig.stamp}"
    return json.loads(pathlib.Path(f"{prefix}_requests.json").read_text()), np.load(f"{prefix}_requests.npz")


def _episode_chunks(tmp_path) -> list[dict]:
    chunks = next((tmp_path / "episodes").iterdir()).joinpath("chunks.jsonl").read_text().splitlines()
    return [json.loads(line) for line in chunks]


def test_a_dream_episode_runs_its_rows_at_20_hz_on_the_task_prompt_without_speed_limits(tmp_path, monkeypatch):
    server = _DreamServer()
    robot = _robot.FakeRobot()
    speed_limits = []
    robot.set_speed_limits = lambda *, on: speed_limits.append(on)
    rig = _run_dream_episode(tmp_path, monkeypatch, server, robot, min_requests=3,
                             extra_args=("--dream-shift-m", "0.1", "-0.375", "0"))  # fmt: skip

    assert speed_limits == [False]
    assert rig.link.observed == 0, "Dream-1 reads the task prompt; the planner is never asked"
    # The console shows each request's views, at Dream's size, with its prompt.
    assert len(rig.link.policy_views) >= 3
    frames, prompt = rig.link.policy_views[0]
    assert prompt == "Fold the towel in half."
    assert {role: frame.shape for role, frame in frames.items()} == dict.fromkeys(_robot.CAMERA_ROLES, (360, 640, 3))
    times = []
    for request in server.requests:
        assert request["prompt"] == "Fold the towel in half."
        assert request["dream_embodiment"] == "other_embodiment"
        assert "dream_commanded" not in request
        assert request["dream_episode"] == server.requests[0]["dream_episode"]
        assert sorted(request["dream_frames"]) == ["video.overhead", "video.wrist_l", "video.wrist_r"]
        np.testing.assert_allclose(np.diff(request["dream_frame_times"]), 0.2, atol=1e-9)
        times.append(request["dream_frame_times"][-1])
    # The session's window starts with it: the first request carries the current frame alone, a later one all nine.
    assert all(len(frames) == 1 for frames in server.requests[0]["dream_frames"].values())
    assert all(len(frames) == 9 for frames in server.requests[-1]["dream_frames"].values())
    assert np.all(np.diff(times) > 0)

    records, arrays = _requests_and_arrays(tmp_path, rig)
    accepted = [record for record in records if record["accepted"]]
    assert len(accepted) >= 2
    assert all(record["dream"] and record["target_rate_hz"] == 20.0 for record in accepted)
    first = [record["accepted"] for record in records].index(True)
    targets, observed = arrays["targets"][first], arrays["obs_state"][first]
    assert targets.shape == (48, _robot.EEF_DIM)
    np.testing.assert_allclose(targets[0], observed, atol=1e-5)
    np.testing.assert_allclose(targets[:, 0] - observed[0], 0.002 * np.arange(48), atol=1e-5)
    np.testing.assert_allclose(targets[:, 8:], np.tile(observed[8:], (48, 1)), atol=1e-5)
    finished = [chunk for chunk in _episode_chunks(tmp_path) if chunk["executed_steps"] == chunk["planned_steps"]]
    assert finished, "a bridge that asks for no asynchronous execution runs each chunk whole, stop and go"
    assert all(chunk["planned_steps"] == 48 for chunk in finished)
    assert all(chunk["moved_s"] == 2.35 for chunk in finished)


def test_an_asynchronous_dream_chunk_is_asked_for_while_the_last_runs_and_takes_over_its_tail(tmp_path, monkeypatch):
    # Keep the request worker and control loop on separate threads. Only the rig clock advances in ticks:
    # wait for the worker to receive each request and to finish at its deadline, regardless of host load.
    now = 0.0
    reply_due = None

    def on_request(request: dict) -> None:
        nonlocal reply_due
        reply_due = now + 6 / 32
        _wait_for(lambda: now >= reply_due)

    def install_clock(rig: _client.RigClient) -> None:
        observe = rig.robot.observe

        def camera_frame() -> _robot.Observation:
            frame = observe()
            return _robot.Observation(now, frame.images_rgb, frame.state)

        def advance(seconds: float) -> None:
            nonlocal now, reply_due
            if rig.worker.busy:
                _wait_for(lambda: reply_due is not None or not rig.worker.busy)
            now += seconds
            if reply_due is not None and now >= reply_due:
                _wait_for(lambda: not rig.worker.busy)
                reply_due = None

        clock = types.SimpleNamespace(monotonic=lambda: now, time=lambda: now, sleep=advance)
        monkeypatch.setattr(_client, "time", clock)
        monkeypatch.setattr(rig.robot, "observe", camera_frame)

    rig = _run_dream_episode(
        tmp_path,
        monkeypatch,
        _DreamServer(_ASYNC, on_request=on_request),
        _robot.FakeRobot(),
        min_requests=4,
        extra_args=("--control-hz", "32"),
        on_rig=install_clock,
    )
    records, _ = _requests_and_arrays(tmp_path, rig)
    accepted = [record for record in records if record["accepted"]]
    assert len(accepted) >= 3
    # Six ticks of latency at 32 Hz cost 3.75 Dream rows at 20 Hz. Ask four rows ahead of the 30-row horizon:
    # the first tick reaching row 26 is tick 42. On takeover, skip the four rows already past.
    with np.load(tmp_path / f"rollout_{rig.stamp}_ticks.npz") as ticks:
        for previous, current in itertools.pairwise(accepted[:3]):
            send, arrive = current["send_tick"], current["arrive_tick"]
            assert send - previous["arrive_tick"] == 42
            assert arrive - send == 6
            np.testing.assert_array_equal(ticks["plan_id"][send:arrive], previous["request_id"])
            assert ticks["plan_id"][arrive] == current["request_id"]
            assert ticks["plan_time_s"][arrive] == pytest.approx(4 / 20)


def test_a_new_task_mid_episode_starts_a_fresh_dream_session_from_an_empty_window(tmp_path, monkeypatch):
    interrupted_id = None

    def switch_during_preparation(rig: _client.RigClient) -> None:
        def record_frame(time_s: float, top_rgb: np.ndarray) -> None:
            nonlocal interrupted_id
            if len(rig.recorder.requests) >= 2 and interrupted_id is None:
                # Hold the worker after it has the old frames, before it sends them to the bridge.
                interrupted_id = rig.request_count
                previous_session = rig.dream_episode
                rig.console.lines.put("task Fold the towel in thirds.")
                _wait_for(lambda: rig.dream_episode != previous_session)

        monkeypatch.setattr(rig.link, "record_frame", record_frame)

    server = _DreamServer(_ASYNC)
    # No planner side runs here to hear about the new task.
    monkeypatch.setattr(_client._link, "forward_settings", lambda changes: {})
    rig = _run_dream_episode(
        tmp_path, monkeypatch, server, _robot.FakeRobot(), min_requests=5, on_rig=switch_during_preparation
    )

    records, _ = _requests_and_arrays(tmp_path, rig)
    interrupted = next(record for record in records if record["request_id"] == interrupted_id)
    assert interrupted["error"] is None
    assert interrupted["reject_reason"] == _client.STALE_REJECTION
    assert not interrupted["accepted"]
    with np.load(tmp_path / f"rollout_{rig.stamp}_ticks.npz") as ticks:
        assert interrupted_id not in ticks["plan_id"]
        assert any(
            record["accepted"]
            and record["prompt"] == "Fold the towel in thirds."
            and record["request_id"] in ticks["plan_id"]
            for record in records
        )

    sessions = list(dict.fromkeys(request["dream_episode"] for request in server.requests))
    assert len(sessions) == 2
    first_after = next(request for request in server.requests if request["dream_episode"] == sessions[1])
    assert first_after["prompt"] == "Fold the towel in thirds."
    assert all(len(frames) <= 2 for frames in first_after["dream_frames"].values()), "it starts from an empty window"
    assert all(request["prompt"] == "Fold the towel in half." for request in server.requests
               if request["dream_episode"] == sessions[0])  # fmt: skip


class _NativeDreamServer(_policy.PolicyServer):
    """A Dream-1 bridge that runs Dream natively on YAMs, answering each arm's joints held where they were sent with
    the left arm's first joint moving 0.01 rad per row."""

    def __init__(self) -> None:
        self.address, self.client_id, self.requests = "dream:0", "test", []
        self.metadata = {"policy_backend": "dream", "dream_embodiments": ["yam", "other_embodiment"]}

    def infer(self, request: dict) -> dict:
        self.requests.append(request)
        state = request["dream_state"]
        chunks = {}
        for side in ("left", "right"):
            row = np.concatenate([state[f"state.{side}_arm"], state[f"state.{side}_gripper"]]).astype(np.float64)
            chunks[f"q_{side[0]}_chunk"] = np.tile(row, (48, 1))
        chunks["q_l_chunk"][:, 0] += 0.01 * np.arange(48)
        return {**chunks, "dream_timing": {"rtt_ms": 400.0}, "dream_session_id": "session"}


class _FakeYam:
    """A YAM pair that reaches every joint target at once; its rest is a pose of its own (joints moved 0.1 rad), where
    `open_grippers` opens both grippers fully."""

    name = "fake YAM pair"
    state_space = "joints"

    def __init__(self) -> None:
        from optimist.policies import yam_policy_testing

        self.joints = yam_policy_testing.INTERIOR_JOINTS.astype(np.float64).copy()
        self.moves: list[str] = []

    def rest(self) -> None:
        self.moves.append("rest")
        self.joints = self.joints + 0.1

    def open_grippers(self) -> None:
        self.moves.append("open_grippers")
        self.joints[[6, 13]] = 1.0

    def observe(self) -> _robot.Observation:
        images = {role: np.full((36, 64, 3), 80, np.uint8) for role in _robot.CAMERA_ROLES}
        return _robot.Observation(time_s=time.monotonic(), images_rgb=images, state=self.joints.astype(np.float32))

    def command(self, target: np.ndarray) -> None:
        self.joints = np.asarray(target, dtype=np.float64).copy()

    def hold(self) -> None: ...

    def home(self) -> None:
        self.moves.append("home")

    def close(self) -> None: ...


def test_dream_runs_natively_on_yams_on_their_own_joints_from_their_rest(tmp_path, monkeypatch):
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({
        "name": "yam", "urdf": "third_party/i2rt_yam/yam.urdf", "base_link": "base_link", "tip_link": "link_6",
        "grasp_point_in_tip": [0, 0, 0.136], "approach_in_tip": [0, 0, 1], "jaw_in_tip": [1, 0, 0],
        "left_base": {"position": [0, 0, 0]}, "right_base": {"position": [0, -0.75, 0]},
    }))  # fmt: skip
    server = _NativeDreamServer()
    robot = _FakeYam()
    start = robot.joints + 0.1
    start[[6, 13]] = 1.0
    rig = _run_dream_episode(tmp_path, monkeypatch, server, robot, min_requests=2,
                             extra_args=("--arms", str(arms), "--home-before-start"))  # fmt: skip

    assert robot.moves == ["rest", "open_grippers"], "as Dream's station, each episode starts from rest, grippers open"
    first = server.requests[0]
    assert first["dream_embodiment"] == "yam"
    state = first["dream_state"]
    np.testing.assert_allclose(state["state.left_arm"], start[0:6], atol=1e-6)
    np.testing.assert_allclose(state["state.left_gripper"], start[6:7], atol=1e-6)
    np.testing.assert_allclose(state["state.right_arm"], start[7:13], atol=1e-6)
    np.testing.assert_allclose(state["state.right_gripper"], start[13:14], atol=1e-6)
    assert sorted(first["dream_commanded"]) == ["q_l_chunk", "q_r_chunk"]
    np.testing.assert_allclose(first["dream_commanded"]["q_l_chunk"], start[0:6], atol=1e-6)
    np.testing.assert_allclose(first["dream_commanded"]["q_r_chunk"], start[7:13], atol=1e-6)
    records, arrays = _requests_and_arrays(tmp_path, rig)
    first_accepted = [record["accepted"] for record in records].index(True)
    targets = arrays["targets"][first_accepted]
    assert targets.shape == (48, 14)
    np.testing.assert_allclose(targets[:, 0] - start[0], 0.01 * np.arange(48), atol=1e-5)
    np.testing.assert_allclose(targets[:, 1:], np.tile(start[1:], (48, 1)), atol=1e-5)


def test_the_review_videos_speed_ignores_stalls_and_marks_them():
    # 60 Hz ticks with a 5-minute stall in the middle: 2x playback at 30 fps still shows every fourth tick.
    times = np.concatenate([np.arange(600) / 60.0, 310.0 + np.arange(600) / 60.0])

    assert _recording.review_stride(times, 2.0) == 4
    stalls = _recording.stalls_s(times)
    assert np.flatnonzero(stalls).tolist() == [600]
    assert stalls[600] == pytest.approx(310.0 - 599 / 60.0)


def test_the_review_videos_idle_cut_keeps_motion_and_short_pauses():
    times = np.arange(300) / 60.0
    states = np.zeros((300, 16))
    states[60:120, 0] = np.linspace(0.0, 0.05, 60)
    states[120:, 0] = 0.05
    states[129:135, 0] += np.linspace(0.0, 0.01, 6)
    states[135:, 0] = 0.06

    keep = _recording.moving_ticks(states, times)

    assert keep[70:110].all()
    assert not keep[:40].any()
    assert not keep[160:].any()


def test_the_review_videos_idle_cut_keeps_in_place_wrist_rotation():
    from scipy.spatial.transform import Rotation

    times = np.arange(240) / 60.0
    states = np.zeros((240, 16))
    states[:, 6] = 1.0
    states[:, 14] = 1.0
    for index, angle in enumerate(np.linspace(0.0, np.deg2rad(45.0), 60), start=60):
        states[index, 3:7] = Rotation.from_euler("x", angle).as_quat()
    states[120:, 3:7] = states[119, 3:7]

    keep = _recording.moving_ticks(states, times)

    assert keep[70:110].all()
    assert not keep[:40].any()
    assert not keep[150:].any()


def test_review_imagined_frame_clamps_to_the_executed_chunk_duration():
    index, suffix = _recording._imagined_frame_for(0.75, num_frames=16, plan_duration_s=1.467)
    assert index == 3
    assert suffix == ""

    index, suffix = _recording._imagined_frame_for(2.05, num_frames=16, plan_duration_s=1.467)
    assert index == 7
    assert "last executed frame" in suffix


def test_rig_client_reanchors_after_a_settled_plan_before_requesting(tmp_path, monkeypatch):
    policy = fake_policy.FakePolicy()
    monkeypatch.setattr(_client._policy, "PolicyServer", lambda address, request_frames: _LocalServer(policy))
    args = _client.build_parser().parse_args([
        "live", "--robot", "apps.planner_harness.rig_client.robot:FakeRobot", "--out-dir", str(tmp_path),
        "--history-seconds", "1.5", "--history-frames", "4", "--actions-per-chunk", "6", "--settle-ticks", "2",
        "--task", "Fold the towel in half.",
    ])  # fmt: skip
    robot = _robot.FakeRobot()
    reanchors = []
    robot.reanchor = lambda: (reanchors.append(robot.observe().state.copy()), reanchors[-1])[1]
    console = _Console()
    rig = _client.RigClient(args, robot, console, video_writer_factory=_NoVideo)
    rig.link = _ScriptedPlanner(chunks=2)
    thread = threading.Thread(target=rig.run, daemon=True)
    thread.start()
    console.lines.put("")
    _wait_for(lambda: rig.awaiting_outcome)
    console.lines.put("s")
    console.lines.put("q")
    thread.join(timeout=60)
    assert not thread.is_alive()

    assert len(reanchors) >= 2


def test_a_chunks_latency_splits_the_wait_since_the_previous_chunk():
    times = {"settle_s": 0.4, "planner_s": 1.0, "checker_s": 0.6, "decide_s": 0.3, "policy_s": 1.5,
             "client_elapsed_s": 3.0, "policy_timing": {"video_generation_ms": 700.0, "action_generation_ms": 200.0}}  # fmt: skip
    split = _recording.chunk_latency(3.6, **times, build_s=0.2, decode_s=0.25)
    assert (split["build"], split["decode"], split["other"]) == (0.2, 0.25, 0.35)
    assert "client" not in split
    # The policy's round trip, split by this side's and the server's timings (seconds: model 0.9 of a server total
    # of 1.0, inside a round trip of 1.4).
    transport = {"prepare_ms": 50.0, "infer_ms": 950.0, "server_total_ms": 1000.0, "round_trip_ms": 1400.0,
                 "client_encode_ms": 30.0, "client_unpack_ms": 10.0, "request_bytes": 7.5e6}  # fmt: skip
    timed = _recording.chunk_latency(3.6, **{**times, "policy_timing": {**times["policy_timing"], **transport}})
    assert {key: timed[key] for key in ("policy_prepare", "policy_server_other", "policy_network", "policy_encode")} == {
        "policy_prepare": 0.05, "policy_server_other": 0.05, "policy_network": 0.4, "policy_encode": 0.04,
    }  # fmt: skip
    assert "policy_other" not in timed
    # An older client's request, which timed the build and the decode together.
    latency = _recording.chunk_latency(3.6, **times)
    assert latency == {"settle": 0.4, "checker": 0.6, "planner": 0.3, "policy_video": 0.7, "policy_action": 0.2,
                       "policy_other": 0.6, "client": 0.5, "other": 0.3, "gap_s": 3.6}  # fmt: skip
    # A time the server left out (Dream-1's gateway sends none for some requests) counts as not reported.
    unreported = {**times, "policy_timing": {**times["policy_timing"], "serve_infer_ms": None, "gateway_ms": None}}
    assert _recording.chunk_latency(3.6, **unreported) == latency


def test_frames_reduced_in_parallel_make_the_same_request_composites():
    rng = np.random.default_rng(0)

    def frames() -> dict[str, np.ndarray]:
        return {role: rng.integers(0, 256, (540, 960, 3), dtype=np.uint8) for role in _robot.CAMERA_ROLES}

    current = _robot.Observation(time_s=1.0, images_rgb=frames(), state=np.zeros(14, np.float32))
    past = _client.HistoryInputs(frames=[frames() for _ in range(3)], capture_times_s=[0.0, 0.3, 0.6], states=None,
                                 states_are_pad=None)  # fmt: skip
    size = yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        reduced, reduced_past = _client.reduce_request_frames(current, past, size, pool)
    assert reduced.images_rgb["top"].shape == (*size, 3)
    assert reduced_past.capture_times_s == past.capture_times_s

    def composites(observation: _robot.Observation, history: _client.HistoryInputs) -> dict:
        stacks = {role: np.stack([f[role] for f in history.frames]) for role in _robot.CAMERA_ROLES}
        return yam_policy.build_composited_observation(
            observation.images_rgb, np.zeros(16, np.float32), "Now: Fold the towel.", composite_size=(192, 768),
            source_frame_size=size, tile_layout="row", history_images_rgb=stacks,
        )  # fmt: skip

    expected, got = composites(current, past), composites(reduced, reduced_past)
    np.testing.assert_array_equal(got[yam_policy.COMPOSITE_KEY], expected[yam_policy.COMPOSITE_KEY])
    np.testing.assert_array_equal(got[yam_policy.HISTORY_COMPOSITE_KEY], expected[yam_policy.HISTORY_COMPOSITE_KEY])


def test_a_recorder_refuses_joint_actions_it_could_not_tell_from_unified_ones(tmp_path: pathlib.Path):
    with pytest.raises(ValueError, match="cannot be told from unified actions"):
        _recording.TrialRecorder(tmp_path, "stamp", state_dim=_recording.UNIFIED_ACTION_DIM, joint_actions=True,
                                 roles=_robot.CAMERA_ROLES, video_fps=10.0, fetch_futures=False)  # fmt: skip


class _FrameWriter:
    """A video writer that only counts frames."""

    def __init__(self, path, fps) -> None:
        del path, fps
        self.frames = 0

    def append_data(self, frame) -> None:
        del frame
        self.frames += 1

    def close(self) -> None:
        pass


def _aspire_tick(recording: _recording.AspireRecording, wall_s: float, x: float) -> None:
    state = _robot.FakeRobot().observe().state.astype(np.float32)
    state[0] = x
    images = {role: np.zeros((36, 64, 3), np.uint8) for role in _robot.CAMERA_ROLES}
    recording.tick(_robot.Observation(time_s=wall_s, images_rgb=images, state=state), state, wall_s)


def test_an_aspire_session_records_each_episode_with_its_own_motion_and_outcome(tmp_path: pathlib.Path):
    info = {
        "instruction": "Pack the items.",
        "planner": "claude-opus",
        "planner_effort": "high",
        "harness": "aspire_optimist",
    }
    recording = _recording.AspireRecording(tmp_path / "rollout", roles=_robot.CAMERA_ROLES, fps=10.0, settings={},
                                           writer_factory=_FrameWriter)  # fmt: skip
    episodes = tmp_path / "rollout" / "episodes"
    recording.motion_started("homing", "home", 1.0)
    recording.motion_finished("homing", 0, 3.0)
    recording.start(1, info, 100.0)
    recording.motion_started("reach", "move", 101.0)
    _aspire_tick(recording, 101.0, 0.0)
    recording.motion_finished("reach", 15, 102.5)
    with pytest.raises(RuntimeError, match="has not ended"):
        recording.label(1, "success")
    recording.end(1, 110.0)
    recording.label(1, "success")
    recording.motion_started("homing again", "home", 111.0)
    recording.motion_finished("homing again", 0, 115.0)
    recording.start(2, info, 120.0)
    recording.end(2, 125.0)
    with pytest.raises(ValueError, match="outcomes are"):
        recording.label(2, "great")

    first = json.loads((episodes / "episode_001/episode.json").read_text())
    assert (first["index"], first["motion_s"]) == (1, 1.5)
    assert (first["start_wall_s"], first["end_wall_s"], first["task"]) == (100.0, 110.0, "Pack the items.")
    chunks = [json.loads(line) for line in (episodes / "episode_001/chunks.jsonl").read_text().splitlines()]
    assert [(chunk["action_id"], chunk["kind"]) for chunk in chunks] == [("reach", "move")]
    assert json.loads((episodes / "episode_001/outcome.json").read_text())["outcome"] == "success"
    second = json.loads((episodes / "episode_002/episode.json").read_text())
    assert second["motion_s"] == 0.0
    assert not (episodes / "episode_002/outcome.json").exists()


def test_an_aspire_recording_refuses_overlapping_episodes(tmp_path: pathlib.Path):
    recording = _recording.AspireRecording(tmp_path / "rollout", roles=_robot.CAMERA_ROLES, fps=10.0, settings={},
                                           writer_factory=_FrameWriter)  # fmt: skip
    recording.start(1, {"instruction": "t", "planner": "p"}, 0.0)
    with pytest.raises(RuntimeError, match="while episode 1 runs"):
        recording.start(2, {}, 1.0)
    with pytest.raises(RuntimeError, match="not the running episode"):
        recording.end(2, 1.0)


def test_history_frames_reduced_as_they_arrive_make_the_same_request_composites():
    rng = np.random.default_rng(1)

    def frames() -> dict[str, np.ndarray]:
        # Channel-reversed views, as the YAM adapter hands over its BGR frames.
        return {role: rng.integers(0, 256, (540, 960, 3), dtype=np.uint8)[:, :, ::-1] for role in _robot.CAMERA_ROLES}

    size = yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE
    offsets = _history.history_offsets_s(1.0, 4)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        reduce_frame = functools.partial(pool.submit, yam_inputs.resize_frame, height=size[0], width=size[1])
        reducing, plain = _history.History(1.0, reduce_frame=reduce_frame), _history.History(1.0)
        assert reducing.reduces_frames
        assert not plain.reduces_frames
        for index in range(12):
            pushed = frames()
            for history in (reducing, plain):
                history.push(index * 0.1, pushed, np.zeros(14, np.float32), captured_s=float(index))
        current = _robot.Observation(time_s=1.2, images_rgb=frames(), state=np.zeros(14, np.float32))
        picked, captured = reducing.frames_at(1.1, offsets)
        past = _client.HistoryInputs(picked, captured, None, None, reducing.reduced_frames_at(1.1, offsets))
        reduced, reduced_past = _client.reduce_request_frames(current, past, size, pool)
        expected, expected_past = _client.reduce_request_frames(
            current, _client.HistoryInputs(*plain.frames_at(1.1, offsets), None, None), size, pool
        )
    assert reduced_past.reduced_frames is None
    for got_frames, expected_frames in zip(
        [reduced.images_rgb, *reduced_past.frames], [expected.images_rgb, *expected_past.frames], strict=True
    ):
        for role in _robot.CAMERA_ROLES:
            assert got_frames[role].shape == (*size, 3)
            np.testing.assert_array_equal(got_frames[role], expected_frames[role])
    with pytest.raises(ValueError, match="reduces no frames"):
        plain.reduced_frames_at(1.1, offsets)


class _StagingLocalServer(_LocalServer):
    """The fake policy behind a server that takes each request's observation ahead of its prompt."""

    def __init__(self, policy: fake_policy.FakePolicy) -> None:
        super().__init__(policy)
        self.metadata = {**self.metadata, websocket_client_policy.STAGES_OBSERVATIONS_METADATA_KEY: True}
        self.staged: dict[str, dict] = {}
        self.requests: list[dict] = []

    def stage(self, observation: dict) -> str:
        stage_id = str(len(self.staged) + 1)
        self.staged[stage_id] = observation
        return stage_id

    def infer(self, request: dict) -> dict:
        self.requests.append(request)
        if websocket_client_policy.STAGED_OBSERVATION_KEY in request:
            rest = dict(request)
            observation = self.staged[rest.pop(websocket_client_policy.STAGED_OBSERVATION_KEY)]
            assert not set(rest) & set(observation)
            request = {**observation, **rest}
        return super().infer(request)


def test_a_staging_server_gets_each_observation_ahead_of_its_prompt(tmp_path, monkeypatch):
    server = _StagingLocalServer(fake_policy.FakePolicy())

    _, planner = _run_two_chunk_episode(tmp_path, monkeypatch, server)

    assert planner.executed == [(6, 6, None), (6, 6, None)]
    # Every request staged its observation first; a third may have staged before the planner ended the episode.
    assert len(server.staged) in (2, 3)
    for observation in server.staged.values():
        assert _client.PROMPT_KEY not in observation
        assert observation[yam_policy.COMPOSITE_KEY].dtype == np.uint8
    generates = [request for request in server.requests if request.get("interactive_mode") == "generate"]
    assert [request[websocket_client_policy.STAGED_OBSERVATION_KEY] for request in generates] == ["1", "2"]
    assert all(request[_client.PROMPT_KEY] == "Now: Fold the towel in half." for request in generates)
    assert not any(yam_policy.COMPOSITE_KEY in request for request in generates)


def test_a_start_pose_is_checked_against_the_robot_and_moved_to_in_place_of_home():
    import types as _types

    from apps.planner_harness import config as _config
    from apps.planner_harness.rig_client import state_bridge as _bridge

    arms = _config.RigArms.from_json({
        "name": "yam", "urdf": "third_party/i2rt_yam/yam.urdf", "base_link": "base_link", "tip_link": "link_6",
        "grasp_point_in_tip": [0, 0, 0.136], "approach_in_tip": [0, 0, 1], "jaw_in_tip": [1, 0, 0],
        "left_base": {"position": [0, 0, 0]}, "right_base": {"position": [0, -0.75, 0]},
    })  # fmt: skip
    server = _types.SimpleNamespace(arms=arms, bridge=_bridge.JointBridge(_bridge.bimanual_arms(arms)))
    robot = _FakeYam()
    pose = robot.joints.astype(np.float32)
    assert (
        _client.start_pose_problem(robot, server, pose)
        == "the fake YAM pair's adapter cannot move to a start pose (it offers no move_to())"
    )
    robot.move_to = lambda state: robot.moves.append(("move_to", np.asarray(state).tolist()))
    assert _client.start_pose_problem(robot, server, pose) is None
    assert "14 numbers" in _client.start_pose_problem(robot, server, pose[:7])
    outside = pose.copy()
    outside[0] = 50.0
    assert _client.start_pose_problem(robot, server, outside) is not None

    _client.go_to_start(robot, pose)
    _client.go_to_start(robot, None)
    assert robot.moves == [("move_to", pose.tolist()), "home"]
