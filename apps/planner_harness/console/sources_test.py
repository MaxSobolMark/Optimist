import base64
import datetime
import http.client
import http.server
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest

from apps.planner_harness import config as _config
from apps.planner_harness import launcher as _launcher
from apps.planner_harness.console import server as _server
from apps.planner_harness.console import sources
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import task_graph
from apps.planner_harness.planner import task_graph_test
from apps.planner_harness.preflight import record as _record
from apps.planner_harness.rig_client import policy as _policy
from apps.planner_harness.rig_client import recording as _recording

RIG = pathlib.Path(__file__).parents[1] / "rigs" / "example.json"
# A stand-in for the launcher and its rig client: the console lines it prints and the keys it answers.
FAKE_TRIAL = r"""
import os, sys, time
print("Trial files  /tmp/runs/20261205T000000Z-test", flush=True)
episode = 1
print(f"Press Enter to start episode {episode}", flush=True)
running = False
for line in sys.stdin:
    line = line.rstrip("\n")
    print("got " + repr(line), flush=True)
    if not running and line == "":
        running = True
        print(f"Episode {episode} running · settings: server fake", flush=True)
        print("Chunk req_0001 rejected (IK found no joint solution for the left arm at 3 of 90 steps (first at step 5));"
              " asking again (1 of 20).", flush=True)
    elif running and line == "p":
        print("Paused: Enter resumes, q ends the episode, task TEXT changes the task.", flush=True)
        line = sys.stdin.readline().rstrip("\n")
        print("got " + repr(line), flush=True)
        print("Resumed." if line == "" else f"Unknown command {line!r} (paused).", flush=True)
    elif running and line == "q":
        # A test holds the episode's end while the file FAKE_TRIAL_HOLD names exists (a rig still busy).
        while os.environ.get("FAKE_TRIAL_HOLD") and os.path.exists(os.environ["FAKE_TRIAL_HOLD"]):
            time.sleep(0.05)
        running = False
        sys.stdout.write("Episode outcome: s (success), f (failure) or Enter (unlabelled): ")
        sys.stdout.flush()
        print("labelled " + repr(sys.stdin.readline().strip()), flush=True)
        episode += 1
        print(f"Press Enter to start episode {episode}", flush=True)
    elif not running and line == "q":
        break
"""


# A stand-in for the launcher's setup mode: the setup client's lines, and its answer to the arm test.
FAKE_SETUP = r"""
import json, sys
print("Setup check " + json.dumps({"id": "server", "status": "pass"}), flush=True)
print("Setup checks done " + json.dumps({"failed": []}), flush=True)
print("Setup layout " + json.dumps({"frames": {"top": [360, 640], "left_wrist": [360, 640], "right_wrist": [360, 640]},
      "crops": {role: {"tile": [192, 256], "aspect": 0.75, "training": [0.2, 0.1, 0.6, 0.8], "window": None}
                for role in ("top", "left_wrist", "right_wrist")}, "server_ok": True}), flush=True)
print("Setup frame top /9j/", flush=True)
for line in sys.stdin:
    line = line.strip()
    if line == "arm_test":
        print("Arm test: left arm: a flat circle, clockwise from above", flush=True)
        print("Arm test: done", flush=True)
    elif line == "q":
        break
"""


def _set_up(rig_path: pathlib.Path) -> None:
    """Write a finished Setup record for the rig file."""
    rig = _config.load_rig(rig_path)
    record = _record.note_checks(rig, {}, [])
    for item in _record.ITEMS:
        record = _record.confirm(rig, record, item)
    _record.save(rig_path, record)


@pytest.fixture
def rig_path(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "rig.json"
    path.write_text(RIG.read_text())
    return path


@pytest.fixture
def session(tmp_path: pathlib.Path, rig_path: pathlib.Path, monkeypatch) -> sources.Session:
    _set_up(rig_path)
    models = tmp_path / "models.json"
    models.write_text(
        json.dumps(
            {
                "defaults": {"planner": "scripted", "checker": "scripted"},
                "models": {
                    "scripted": {"kind": "scripted"},
                    "effortful": {"kind": "scripted", "efforts": ["low", "high"]},
                },
            }
        )
    )
    monkeypatch.setattr(_launcher, "DATA_HOME", tmp_path / "home")

    def popen(argv, **kwargs):
        return subprocess.Popen([sys.executable, "-c", FAKE_TRIAL], **kwargs)

    built = sources.Session(rig_path, models, tmp_path / "runs", tmp_path / "indexes", popen=popen)
    yield built
    built.stop()
    providers.set_catalog({})


def _settings(**changes) -> dict:
    return {"task": "Fold the towel.", "planner": "scripted", "checker": "scripted", "server": "fake", **changes}


def _wait(session: sources.Session, **expected) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        state = session.state()
        if all(state[key] == value for key, value in expected.items()):
            return state
        time.sleep(0.05)
    raise AssertionError(f"The session never reached {expected}: {session.state()}")


def test_options_describe_the_rig_and_the_catalog(session: sources.Session):
    options = session.options()
    assert {model["name"] for model in options["models"]} == {"scripted", "effortful"}
    assert options["default_server"] == "fake"
    assert options["defaults"]["planner"] == "scripted"
    assert options["planner_instructions"] == _config.DEFAULT_PLANNER_INSTRUCTIONS
    assert options["task_presets"] == []


@pytest.mark.parametrize("example", ["yam_example.json", "xarm_example.json"])
def test_robot_examples_offer_planner_efforts_with_one_unscored_plan(example, tmp_path, monkeypatch):
    rig_path = tmp_path / example
    rig_path.write_text(RIG.with_name(example).read_text())
    models = tmp_path / "models.json"
    models.write_text((RIG.parents[1] / "models.json").read_text())
    monkeypatch.setattr(_launcher, "DATA_HOME", tmp_path / "home")
    session = sources.Session(rig_path, models, tmp_path / "runs", tmp_path / "indexes")
    try:
        options = session.options()
        (server,) = options["servers"]
        assert not server["values"]
        efforts = []
        for level in options["levels"]:
            assert not level["unavailable"]
            settings = {"task": "Fold the towel.", **level["settings"]}
            argv = session.launcher_argv(settings)
            assert argv[argv.index("--server") + 1] == server["name"]
            assert argv[argv.index("--candidates") + 1] == "1"
            efforts.append(argv[argv.index("--effort") + 1])
            with pytest.raises(ValueError, match="returns no values"):
                session.launcher_argv({**settings, "candidates": 2})
        assert efforts == ["low", "medium", "high"]
    finally:
        session.stop()
        providers.set_catalog({})


def test_launcher_argv_carries_the_settings(session: sources.Session):
    argv = session.launcher_argv(_settings(planner="effortful", effort="high", until=False, candidates=3))
    assert argv[1:4] == ["-m", "apps.planner_harness.launcher", "live"]
    flags = dict(zip(argv[4::2], argv[5::2], strict=False))
    assert flags["--planner"] == "effortful"
    assert flags["--effort"] == "high"
    assert flags["--until"] == "off"
    assert flags["--server"] == "fake"
    assert flags["--candidates"] == "3"
    assert "--pick" not in flags
    assert flags["--task"] == "Fold the towel."
    assert flags["--instructions"] == ""


def test_launcher_argv_carries_the_operators_planner_instructions(session: sources.Session):
    argv = session.launcher_argv(_settings(instructions="  Prefer a hand-over to a long reach.\n"))
    assert argv[argv.index("--instructions") + 1] == "Prefer a hand-over to a long reach."


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"task": "  "}, "Type a task"),
        ({"planner": "missing"}, "not in the model catalog"),
        ({"planner": "effortful", "effort": "max"}, "takes effort"),
        ({"checker": "liquid"}, "has no liquid checker"),
        ({"server": "elsewhere"}, "policy servers"),
        ({"server": "pdd", "candidates": 2}, "returns no values"),
    ],
)
def test_launcher_argv_refuses_settings_the_trial_would_refuse(session: sources.Session, changes, message):
    with pytest.raises(ValueError, match=message):
        session.launcher_argv(_settings(**changes))


def test_a_session_ends_only_after_its_final_output_is_available(session: sources.Session, monkeypatch):
    drain = threading.Event()
    read = session._read

    def delayed_read(process):
        drain.wait(timeout=30)
        read(process)

    monkeypatch.setattr(session, "_read", delayed_read)
    session.start(_settings())
    try:
        session.send("quit")
        assert session._process.wait(timeout=10) == 0
        assert session.state()["running"]
        with pytest.raises(RuntimeError, match="already running"):
            session.start(_settings())
    finally:
        drain.set()
    state = _wait(session, running=False)
    assert state["exit_code"] == 0
    assert "got 'q'" in state["log"]


def test_a_session_runs_an_episode_labels_it_and_ends(session: sources.Session):
    session.start(_settings())
    state = _wait(session, phase="between")
    assert state["run_name"] == "20261205T000000Z-test"
    with pytest.raises(RuntimeError, match="No episode is running"):
        session.send("end_rollout")
    session.send("run")
    _wait(session, phase="running")
    with pytest.raises(RuntimeError, match="end it first"):
        session.send("quit")
    session.send("end_rollout")
    _wait(session, awaiting="outcome")
    with pytest.raises(RuntimeError, match="Answer the outcome question first"):
        session.send("run")
    assert session.send("yes") == "Marked a success"
    _wait(session, phase="between", awaiting=None)
    assert session.send("set", "n 3") == "Sent: set n 3"
    with pytest.raises(ValueError, match="1 to 16"):
        session.send("set", "n 99")
    with pytest.raises(ValueError, match="not in the model catalog"):
        session.send("set", "checker missing")
    session.send("quit")
    state = _wait(session, running=False)
    assert state["exit_code"] == 0
    log = "\n".join(state["log"])
    # The outcome prompt ends without a newline, so the answer's echo shares its line.
    assert "Episode outcome: s (success), f (failure) or Enter (unlabelled): labelled 's'" in log
    assert "got 'set n 3'" in log
    assert (_launcher.DATA_HOME / "task_history").read_text() == "Fold the towel.\n"


def test_an_episode_is_graded_against_its_tasks_rubric_and_graded_again(session: sources.Session, tmp_path):
    run_name = "20261205T000000Z-test"
    rollout = tmp_path / "rollout"
    (rollout / "episodes" / "episode_001").mkdir(parents=True)
    (rollout / "episodes" / "episode_001" / "episode.json").write_text(
        json.dumps({"task": "Fold the towel.", "index": 1, "settings": "server fake"})
    )
    (tmp_path / "runs" / run_name).mkdir(parents=True)
    (tmp_path / "runs" / run_name / "run.json").write_text(
        json.dumps({"rig_host": "local", "rig_rollout": str(rollout)})
    )
    stages = [{"name": "picked up the towel", "progress": 0.5}, {"name": "folded it", "progress": 1}]
    assert session.save_rubric("  Fold the  towel. ", stages) == "Rubric saved: 2 stages"
    assert session.options()["rubrics"] == {"Fold the towel.": [{"name": "picked up the towel", "progress": 0.5},
                                                                {"name": "folded it", "progress": 1.0}]}  # fmt: skip
    session.start(_settings())
    _wait(session, phase="between")
    with pytest.raises(RuntimeError, match="No episode is waiting"):
        session.send("grade", json.dumps({"stage": 0, "outcome": "success"}))
    session.send("run")
    _wait(session, phase="running")
    session.send("end_rollout")
    _wait(session, awaiting="outcome")
    with pytest.raises(ValueError, match="not one of the rubric's 2 stages"):
        session.send("grade", json.dumps({"stage": 2, "outcome": "success"}))
    assert session.send("grade", json.dumps({"stage": 0, "outcome": "failure"})) == (
        "Episode 1: picked up the towel (progress 0.5), failure"
    )
    state = _wait(session, phase="between", awaiting=None)
    assert "labelled 'f'" in "\n".join(state["log"])
    grade = json.loads((rollout / "episodes" / "episode_001" / "grade.json").read_text())
    assert (grade["task"], grade["stage"], grade["progress"], grade["outcome"]) == (
        "Fold the towel.",
        0,
        0.5,
        "failure",
    )
    assert grade["settings"] == {"planner": "scripted", "effort": None, "rig": "server fake"}

    listed = session.grades(run_name)
    assert [(e["index"], e["outcome"], e["grade"]["progress"]) for e in listed["episodes"]] == [(1, "failure", 0.5)]
    assert [(row["graded"], row["mean_progress"]) for row in listed["summary"]] == [(1, 0.5)]

    assert session.regrade(run_name, 1, 1, "success") == "Episode 1 regraded: folded it, success"
    regraded = session.grades(run_name)["episodes"][0]
    assert (regraded["grade"]["progress"], regraded["outcome"]) == (1.0, "success")
    assert json.loads((rollout / "episodes" / "episode_001" / "outcome.json").read_text())["outcome"] == "success"
    with pytest.raises(ValueError, match="has no episode 2"):
        session.regrade(run_name, 2, None, "failure")
    with pytest.raises(ValueError, match="No trial"):
        session.grades("../elsewhere")


class _RecordingUploads:
    def __init__(self) -> None:
        self.runs: list[str] = []
        self.labels: list[tuple[str, dict[str, bytes]]] = []

    def request(self, run_name: str) -> None:
        self.runs.append(run_name)

    def request_labels(self, run_name: str, files: dict[str, bytes]) -> None:
        self.labels.append((run_name, files))


def test_a_trial_keeps_its_whole_transcript_and_goes_for_upload_when_it_ends(session: sources.Session, tmp_path):
    run_dir = tmp_path / "runs" / "20261205T000000Z-test"
    run_dir.mkdir(parents=True)
    session.uploads = recorder = _RecordingUploads()
    session.start(_settings())
    _wait(session, phase="between")
    session.send("run")
    _wait(session, phase="running")
    session.send("end_rollout")
    _wait(session, awaiting="outcome")
    session.send("yes")
    _wait(session, phase="between", awaiting=None)
    session.send("quit")
    _wait(session, running=False)
    deadline = time.monotonic() + 10
    while not recorder.runs and time.monotonic() < deadline:
        time.sleep(0.05)
    assert recorder.runs == ["20261205T000000Z-test"]

    stamped = (run_dir / "transcript.log").read_text().splitlines()
    stamps, lines = zip(*(line.split(" ", 1) for line in stamped), strict=True)
    assert all(datetime.datetime.fromisoformat(stamp).tzinfo is not None for stamp in stamps)
    # The lines printed before the launcher named the run directory are there too, in order.
    assert lines[0].startswith("$ ")
    assert lines[1] == "Trial files  /tmp/runs/20261205T000000Z-test"
    assert "Episode outcome: s (success), f (failure) or Enter (unlabelled): labelled 's'" in lines
    assert lines[-1] == "[console] the trial exited with code 0"


def test_a_regrade_after_the_trial_sends_the_rewritten_files_for_upload(session: sources.Session, tmp_path):
    run_name = "20261205T000000Z-test"
    rollout = tmp_path / "rollout"
    (rollout / "episodes" / "episode_001").mkdir(parents=True)
    (rollout / "episodes" / "episode_001" / "episode.json").write_text(
        json.dumps({"task": "Fold the towel.", "index": 1})
    )
    run_dir = tmp_path / "runs" / run_name
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"rig_host": "local", "rig_rollout": str(rollout)}))
    (run_dir / "exit.json").write_text(json.dumps({"returncode": 0}))
    session.uploads = recorder = _RecordingUploads()
    session.save_rubric("Fold the towel.", [{"name": "folded it", "progress": 1}])

    session.regrade(run_name, 1, None, "failure")

    [(name, files)] = recorder.labels
    assert name == run_name
    assert sorted(files) == ["episodes/episode_001/grade.json", "episodes/episode_001/outcome.json"]
    for relative, data in files.items():
        assert (rollout / relative).read_bytes() == data


def test_a_command_shows_as_under_way_until_the_session_acts_on_it(
    session: sources.Session, tmp_path: pathlib.Path, monkeypatch
):
    hold = tmp_path / "hold"
    hold.touch()
    monkeypatch.setenv("FAKE_TRIAL_HOLD", str(hold))
    session.start(_settings())
    _wait(session, phase="between")
    session.send("run")
    _wait(session, phase="running", sent=None)
    assert session.send("end_rollout") == "Ending the episode"
    time.sleep(0.3)
    sent = session.state()["sent"]
    assert sent["label"] == "Ending the episode"
    assert sent["rig"] is None
    assert 0 <= time.time() - sent["since"] < 5
    hold.unlink()
    _wait(session, awaiting="outcome", sent=None)
    session.send("skip")
    _wait(session, phase="between", awaiting=None)
    session.send("quit")
    _wait(session, running=False, sent=None)


def test_rig_activity_names_the_oldest_rig_call_under_way(tmp_path: pathlib.Path, monkeypatch):
    events = tmp_path / "events.jsonl"
    assert sources.rig_activity(events) is None

    def write(*entries: dict) -> None:
        with events.open("a") as file:
            for minute, entry in entries:
                file.write(json.dumps({"time": f"2026-12-12T20:{minute:02d}:00+00:00", **entry}) + "\n")

    write((1, {"event": "aspire_episode_start"}), (2, {"event": "aspire_tool_start", "tool": "python", "id": "a"}))
    assert sources.rig_activity(events)["what"] == "the agent's python tool"
    write((3, {"event": "aspire_rig_call_start", "op": "imagine", "number": 1,
               "message": "Optimist imagining 5 candidates"}))  # fmt: skip
    write((4, {"event": "aspire_operator_end"}))
    busy = sources.rig_activity(events)
    assert busy["what"] == "Optimist imagining 5 candidates"
    assert busy["since"] == datetime.datetime(2026, 12, 12, 20, 3, tzinfo=datetime.UTC).timestamp()
    write((5, {"event": "aspire_rig_call", "op": "imagine", "number": 1}),
          (5, {"event": "aspire_tool_error", "tool": "python", "id": "a"}))  # fmt: skip
    assert sources.rig_activity(events) is None
    write((6, {"event": "aspire_home_start"}))
    monkeypatch.setattr(sources, "_RIG_ACTIVITY_TAIL_BYTES", len(events.read_bytes().splitlines()[-1]) + 10)
    assert sources.rig_activity(events)["what"] == "Homing the arms"
    write((7, {"event": "aspire_home_end"}))
    assert sources.rig_activity(events) is None


def test_play_resumes_a_paused_episode(session: sources.Session):
    session.start(_settings())
    _wait(session, phase="between")
    session.send("run")
    _wait(session, phase="running")
    assert session.send("hold") == "Pause"
    _wait(session, paused=True)
    assert session.send("hold") == "Resume"
    state = _wait(session, paused=False)
    assert "Resumed." in state["log"]
    session.send("end_rollout")
    _wait(session, awaiting="outcome")
    session.send("skip")
    _wait(session, phase="between", awaiting=None)
    session.send("quit")
    _wait(session, running=False)


def test_a_session_lists_this_episodes_rejected_chunks_and_takes_new_planner_instructions(session: sources.Session):
    session.start(_settings(instructions="Prefer the right arm."))
    state = _wait(session, phase="between")
    assert (state["instructions"], state["rejection_count"]) == ("Prefer the right arm.", 0)
    session.send("run")
    state = _wait(session, phase="running", rejection_count=1)
    assert state["rejections"] == ["IK found no joint solution for the left arm at 3 of 90 steps (first at step 5)"]
    instructions = "Prefer a hand-over.\nKeep reaches short."
    assert session.send("instructions", f"  {instructions} ").startswith("Planner instructions sent")
    expected_line = "instructions " + json.dumps(instructions)
    state = _wait(session, instructions=instructions)
    deadline = time.monotonic() + 10
    while f"got {expected_line!r}" not in state["log"] and time.monotonic() < deadline:
        time.sleep(0.05)
        state = session.state()
    assert f"got {expected_line!r}" in state["log"]
    session.send("end_rollout")
    _wait(session, awaiting="outcome")
    session.send("skip")
    _wait(session, phase="between", awaiting=None)
    session.send("run")
    _wait(session, phase="running")
    deadline = time.monotonic() + 10
    while sum("Chunk req_0001 rejected" in line for line in session.state()["log"]) < 2:
        assert time.monotonic() < deadline, "the second episode's rejection never arrived"
        time.sleep(0.05)
    assert session.state()["rejection_count"] == 1, "each episode counts its own rejections"
    session.send("end_rollout")
    _wait(session, awaiting="outcome")
    session.send("skip")
    _wait(session, phase="between", awaiting=None)
    session.send("quit")
    _wait(session, running=False)


def test_each_request_replays_the_chosen_future_of_its_chunk_or_the_most_recent_one(tmp_path: pathlib.Path):
    candidates_dir = tmp_path / "rig" / "rollout_live_candidates"
    candidates_dir.mkdir(parents=True)
    written_s = 1_800_000_000.0
    frame_jpeg = [[cv2.imencode(".jpg", np.full((4, 8, 3), 60 * c + 20 * f, np.uint8))[1].tobytes() for f in (0, 1)]
                  for c in (0, 1)]  # fmt: skip
    candidates = _policy.Candidates(np.zeros((2, 90, 20), np.float32), np.array([0.1, 0.9]), "s", frame_jpeg)
    _recording.save_candidate_set(candidates_dir / "req_0001_r0.npz", candidates, chosen=1, prompt="Now: fold.")
    (candidates_dir / "index.jsonl").write_text(
        json.dumps({"request": 1, "chosen": 1, "candidates": 2, "frames": 2, "time": written_s}) + "\n"
    )
    run_dir = tmp_path / "runs" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"rig_rollout": str(tmp_path / "rig")}))
    watch = sources.RunWatch(tmp_path / "runs", sources.RigFiles("local"))
    chunks = watch._rig_chunks("run", str(tmp_path / "rig"))

    def at(seconds: float) -> str:
        return datetime.datetime.fromtimestamp(seconds, datetime.UTC).isoformat()

    decision = {"request": 1, "kind": "decision", "time": at(written_s - 5)}
    check = {"request": 2, "kind": "check", "verdict": "yes", "time": at(written_s + 5)}
    watch._match_chunks({1: decision, 2: check}, chunks)
    assert decision["future"] == {
        "latest": False, "rig_request": 1, "candidate": 1, "frames": 2, "candidates": 2, "file": "future_1_1.jpg"
    }  # fmt: skip
    assert check["future"] == {**decision["future"], "latest": True}
    strip = cv2.imdecode(np.frombuffer(watch.future_strip("run", 1, 1), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert strip.shape == (8, 8)
    np.testing.assert_allclose(strip[:4].mean(), 60, atol=3)
    np.testing.assert_allclose(strip[4:].mean(), 80, atol=3)


def test_debug_serves_only_the_selected_completed_episode_and_chosen_plan(tmp_path: pathlib.Path):
    rollout = tmp_path / "rig's recordings"
    directory = rollout / "episodes" / "episode_001"
    directory.mkdir(parents=True)
    run_dir = tmp_path / "runs" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"rig_rollout": str(rollout)}))
    meta = {"index": 1, "rollout": "test", "start_tick": 2}
    (directory / "episode.json").write_text(json.dumps(meta))
    watch = sources.RunWatch(tmp_path / "runs", sources.RigFiles())
    with pytest.raises(ValueError, match="after the episode ends"):
        watch.debug("run", 1)
    (directory / "episode.json").write_text(json.dumps({**meta, "end_wall_s": 10}))
    with pytest.raises(FileNotFoundError, match="snapshot"):
        watch.debug("run", 1)

    np.savez(
        rollout / "rollout_test_ticks.npz",
        tick=[2, 3, 4],
        episode=[1] * 3,
        plan_id=[7] * 3,
        run_state=[_recording.RUN_STATES["run"]] * 3,
        plan_time_s=[0.0, 0.094, 0.188],
        observation_time_s=[5.0, 5.094, 5.188],
        video_frame_index=[0, 1, 2],
    )
    request = {
        "episode": 1,
        "request_id": 7,
        "chosen_index": 1,
        "accepted": True,
        "target_rate_hz": 30,
        "session_id": "s",
        "num_candidates": 2,
    }
    (rollout / "rollout_test_requests.json").write_text(json.dumps([request]))
    (rollout / "rollout_test.json").write_text(json.dumps({"request_format": {"composite_size": [96, 384]}}))
    (directory / "chunks.jsonl").write_text(json.dumps({"rig_request": 7, "executed_steps": 7, "moved_s": 0.2}))
    missing = watch.debug("run", 1, 7)["frames"]
    assert len(missing) == 2
    assert all(f["actual"] is None and f["imagined"] is None for f in missing)

    path = rollout / "rollout_test_candidates" / "req_0007_r0.npz"
    path.parent.mkdir()
    futures = [
        [cv2.imencode(".jpg", np.full((96, 384, 3), c * 100 + i, np.uint8))[1].tobytes() for i in range(32)]
        for c in range(2)
    ]
    candidates = _policy.Candidates(np.zeros((2, 7, 20), np.float32), np.array([0.1, 0.9]), "s", futures)
    _recording.save_candidate_set(path, candidates, chosen=1, prompt="Fold.")
    writer = _recording.PlayableMp4Writer(rollout / "rollout_test.mp4", 30)
    try:
        for level in (20, 100, 180):
            writer.append_data(np.full((360, 1920, 3), level, np.uint8))
    finally:
        writer.close()

    # The watch-only HTTP handler needs no session, credentials or connected robot.
    with http.server.HTTPServer(("127.0.0.1", 0), _server.make_handler(watch)) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)

        def get(query: str, expected_status: int = 200) -> dict:
            client.request("GET", f"/api/agent/debug?run=run&episode=1{query}")
            response = client.getresponse()
            result = json.loads(response.read())
            assert response.status == expected_status, result
            return result

        try:
            (plan,) = get("")["plans"]
            assert (plan["plan_id"], plan["chosen"]) == (7, 1)
            assert "session_id" not in plan
            assert [(f["index"], f["video"]) for f in plan["frames"]] == [(0, 1), (1, 2)]
            assert not get("&plan=8", 400)["ok"]
            frames = get("&plan=7")["frames"]
            path.write_bytes(path.read_bytes()[:16])
            assert not get("&plan=7", 400)["ok"]
        finally:
            client.close()
            server.shutdown()
            thread.join()
    assert len(frames) == 2
    for i, frame in enumerate(frames):
        assert base64.b64decode(frame["imagined"]) == futures[1][i]
        actual = cv2.imdecode(np.frombuffer(base64.b64decode(frame["actual"]), np.uint8), cv2.IMREAD_COLOR)
        assert actual.shape == (96, 384, 3)
        assert actual.mean() == pytest.approx((100, 180)[i], abs=6)


def test_remote_video_reader_seeks_and_transfers_only_requested_frames(tmp_path: pathlib.Path, monkeypatch):
    path = tmp_path / "rig's video.mp4"
    writer = _recording.PlayableMp4Writer(path, 30)
    try:
        for i in range(70):
            writer.append_data(np.full((32, 64, 3), (i % 3 * 80, 20, 10), np.uint8))
    finally:
        writer.close()
    # Exercise the exact SSH command, including shell quoting, against a local shell.
    robot = sources.RigFiles("unused")
    robot._prefix = ["bash", "-c"]
    monkeypatch.setenv("PATH", f"{pathlib.Path(sys.executable).parent}:{os.environ['PATH']}")
    frames = robot.video_frames(str(path), {-1, 62, 66})
    assert set(frames) == {62, 66}
    np.testing.assert_allclose(frames[62].mean(axis=(0, 1)), (160, 20, 10), atol=6)
    np.testing.assert_allclose(frames[66].mean(axis=(0, 1)), (0, 20, 10), atol=6)


def test_latency_reads_successive_snapshots_before_trial_exit(tmp_path: pathlib.Path):
    watch = sources.RunWatch(tmp_path / "runs", sources.RigFiles())
    for count in (1, 2):
        (tmp_path / "rollout_test_requests.json").write_text(json.dumps([{"request_id": i} for i in range(count)]))
        requests, _ = watch._trial_logs("run", str(tmp_path))
        assert list(requests) == list(range(count))


def test_rig_episodes_time_each_episode_from_its_record_or_else_its_chunks(tmp_path: pathlib.Path):
    episodes_dir = tmp_path / "rig" / "episodes"

    def write_episode(index: int, meta: dict, chunks: list[tuple[float, float]], *, labelled: bool) -> None:
        episode_dir = episodes_dir / f"episode_{index:03d}"
        episode_dir.mkdir(parents=True)
        (episode_dir / "episode.json").write_text(json.dumps({"index": index, "start_tick": 0, **meta}))
        (episode_dir / "chunks.jsonl").write_text(
            "".join(json.dumps({"wall_s": wall, "moved_s": moved}) + "\n" for wall, moved in chunks)
        )
        if labelled:
            (episode_dir / "outcome.json").write_text(json.dumps({"outcome": "unlabelled"}))

    write_episode(1, {}, [(110.0, 1.5), (120.0, 1.5)], labelled=True)
    write_episode(2, {"start_wall_s": 200.0, "end_wall_s": 290.0}, [(210.0, 1.5)], labelled=False)
    write_episode(3, {"start_wall_s": 300.0}, [(305.0, 1.5)], labelled=False)
    watch = sources.RunWatch(tmp_path / "runs", sources.RigFiles("local"))
    moves, episodes = watch._rig_episodes("run", str(tmp_path / "rig"))
    assert moves == [[110.0, 1.5], [120.0, 1.5], [210.0, 1.5], [305.0, 1.5]]
    assert episodes == [
        {"index": 1, "start": 108.5, "end": 120.0, "last_chunk": 120.0},
        {"index": 2, "start": 200.0, "end": 290.0, "last_chunk": 210.0},
        {"index": 3, "start": 300.0, "end": None, "last_chunk": 305.0},
    ]
    assert watch._rig_episodes("other", str(tmp_path / "missing")) == ([], [])


def test_a_paused_episode_is_reported_until_it_resumes(session: sources.Session):
    with session._lock:
        session._phase = "running"
        for index, line in enumerate(["Paused: Enter resumes, q ends the episode.", "Resumed."]):
            session._note(line, index)
            assert session._paused == (index == 0)


def test_the_skill_update_after_an_aspire_episode_is_reported_until_the_next_episode(session: sources.Session):
    lines = [
        ("Updating the task skill from this episode...", "updating"),
        ("Skill lid-snap v2: Press the corners before the middle.", "updated"),
        ("Press Enter to start episode 3 (task: Close the lid.). q ends the session.", "updated"),
        ("Episode 3 running · settings: ASPIRE m low, auto-accept · task: Close the lid.", None),
        ("Updating the task skill from this episode...", "updating"),
        ("Skill update failed, the skill stays as it was: timed out", "failed"),
    ]
    with session._lock:
        for index, (line, state) in enumerate(lines):
            session._note(line, index)
            assert (session._skill or {}).get("state") == state, line
        assert "timed out" in session._skill["message"]


def test_a_refused_live_setting_puts_back_the_value_it_replaced(session: sources.Session):
    with session._lock:
        session._settings = {"task": "Fold.", "live_n": "4", "live_effort": "high"}
        session._set_answers.extend([("n", "1"), ("effort", None)])
        session._note_set_answer("Rig: server pddbon, best of 4 by value, PolicyUntil cap 5 from the next request")
        session._note_set_answer("Refused: The planner claude-opus takes effort low, medium, high.")
        assert session._settings == {"task": "Fold.", "live_n": "4"}
        assert not session._set_answers


def _setup_session(tmp_path: pathlib.Path, rig_path: pathlib.Path, monkeypatch) -> sources.Session:
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"defaults": {"planner": "scripted", "checker": "scripted"},
                                  "models": {"scripted": {"kind": "scripted"}}}))  # fmt: skip
    monkeypatch.setattr(_launcher, "DATA_HOME", tmp_path / "home")

    def popen(argv, **kwargs):
        script = FAKE_SETUP if "setup" in argv else FAKE_TRIAL
        return subprocess.Popen([sys.executable, "-c", script], **kwargs)

    return sources.Session(rig_path, models, tmp_path / "runs", tmp_path / "indexes", popen=popen)


def test_a_rig_not_set_up_refuses_trials_until_setup_confirms_everything(tmp_path, rig_path, monkeypatch):
    session = _setup_session(tmp_path, rig_path, monkeypatch)
    try:
        with pytest.raises(RuntimeError, match="Finish Setup first"):
            session.start(_settings())
        session.start_setup()
        state = _wait(session, running=True, mode="setup")
        deadline = time.monotonic() + 10
        while not (session.state()["setup"] or {}).get("layout") and time.monotonic() < deadline:
            time.sleep(0.05)
        state = session.state()
        assert state["setup"]["checks_done"]
        assert state["setup"]["frames"] == ["top"]
        assert not any(line.startswith("Setup frame") for line in state["log"])
        assert session.setup_frame("top") == bytes.fromhex("ffd8ff")
        assert session.setup_status()["checks"]["failed"] == []
        session.send("arm_test")
        deadline = time.monotonic() + 10
        while session.state()["setup"]["arm"] != "done" and time.monotonic() < deadline:
            time.sleep(0.05)
        with pytest.raises(ValueError, match="must be yes"):
            session.setup_confirm("arm_test", {"left_first": True})
        session.setup_confirm("arm_test", dict.fromkeys(_record.ARM_TEST_QUESTIONS, True))
        with pytest.raises(ValueError, match="policy's shape"):
            session.setup_crops({role: [0.1, 0.1, 0.5, 0.5] for role in _config.CAMERA_ROLES})
        session.setup_crops({role: [0.1, 0.1, 0.3, 0.4] for role in _config.CAMERA_ROLES})
        for item in ("cameras", "colors"):
            session.setup_confirm(item)
        assert session.setup_status()["complete"]
        assert _config.load_rig(rig_path).camera_crops["top"] == (0.1, 0.1, 0.3, 0.4)
        session.send("quit")
        _wait(session, running=False)
        session.start(_settings())
        _wait(session, phase="between", mode="trial")
    finally:
        session.stop()
        providers.set_catalog({})


def test_swapping_cameras_asks_for_the_cameras_and_crops_again(tmp_path, rig_path):
    _set_up(rig_path)
    rig = _config.load_rig(rig_path)
    record = _record.set_roles(rig, _record.load(rig_path), {"top": "top", "left_wrist": "right_wrist",
                                                              "right_wrist": "left_wrist"})  # fmt: skip
    _record.save(rig_path, record)
    status = _record.status(rig, record)
    assert not status["complete"]
    assert sorted(status["confirmed"]) == ["colors"]
    assert _config.load_rig(rig_path).camera_roles["left_wrist"] == "right_wrist"


def _turn(run_dir: pathlib.Path, request: int, turn: str, files: dict[str, str | bytes]) -> None:
    turn_dir = run_dir / f"request-{request:04d}" / turn
    turn_dir.mkdir(parents=True)
    for name, content in files.items():
        (turn_dir / name).write_bytes(content if isinstance(content, bytes) else content.encode())


def test_a_requests_model_turns_read_back_exactly_as_sent_and_answered(tmp_path: pathlib.Path):
    run_dir = tmp_path / "runs" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text("{}")
    picture = b"\xff\xd8 picture"
    transcript = [{"role": "system", "content": ["Plan."]},
                  {"role": "user", "content": ["Fold the towel.", "camera: top", "[attached frame 1]"]}]  # fmt: skip
    _turn(run_dir, 2, "claude-01", {
        "prompt.txt": "Answer the last request.\n" + json.dumps(transcript) + "\n\nOpen frame_1.jpeg.",
        "attachment-frame_1.jpeg": picture, "reply.json": '{"name": "Done"}', "thinking.txt": "It is folded.",
        "status.json": '{"model": "claude-opus", "elapsed_s": 3.2}', "stdout.log": "{}",
    })  # fmt: skip
    data_url = "data:image/jpeg;base64," + base64.b64encode(picture).decode()
    chat = {"model": "inkling", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Is it folded?"}, {"type": "image_url", "image_url": {"url": data_url}}]}]}  # fmt: skip
    response = {"choices": [{"message": {"content": '{"answer": "yes"}', "reasoning": "Looks folded."}}]}
    _turn(run_dir, 3, "inkling-01", {"request.json": json.dumps(chat), "response.json": json.dumps(response),
                                     "status.json": '{"model": "inkling", "seconds": 1.0}'})  # fmt: skip
    watch = sources.RunWatch(tmp_path / "runs")

    cli = watch.turn_exchange("run", 2, "claude-01")
    assert [message["role"] for message in cli["messages"]] == ["instructions", "system", "user", "instructions"]
    assert cli["messages"][2]["parts"][-1] == {"type": "image", "file": "attachment-frame_1.jpeg"}
    assert (cli["reply"], cli["reasoning"], cli["logs"]) == ('{"name": "Done"}', "It is folded.", ["stdout.log"])
    assert watch.turn_file("run", 2, "claude-01", "attachment-frame_1.jpeg", None) == (picture, "image/jpeg")

    checker = watch.turn_exchange("run", 3, "inkling-01")
    assert checker["messages"] == [{"role": "user", "parts": [{"type": "text", "text": "Is it folded?"},
                                                              {"type": "image", "image": 0}]}]  # fmt: skip
    assert (checker["reply"], checker["reasoning"], checker["settings"]) == (
        '{"answer": "yes"}',
        "Looks folded.",
        {"model": "inkling"},
    )
    assert watch.turn_file("run", 3, "inkling-01", None, 0) == (picture, "image/jpeg")
    with pytest.raises(KeyError):
        watch.turn_exchange("run", 3, "../inkling-01")
    assert watch.turn_file("run", 3, "inkling-01", "../../run.json", None) is None


def test_a_check_whose_checker_saw_one_camera_names_it_among_all_three(tmp_path):
    request_dir = tmp_path / "request-0004"
    request_dir.mkdir()
    (request_dir / "decision.json").write_text(json.dumps({"answer": "no", "model": "inkling", "view": "right_wrist"}))
    seen = {"kind": "verify", "question": "Are the gripper's fingers closed on the red tin?", "images": {
        "top": "", "left_wrist": "", "right_wrist": ""}}  # fmt: skip
    view = sources._checker_view(request_dir)
    assert sources._seen_by(seen, view)["roles"] == ["top", "left_wrist", "right_wrist"]
    assert sources._seen_by(seen, view)["view"] == "right_wrist"
    assert sources._seen_by(seen, None)["view"] is None


def test_the_arms_moves_between_episodes_are_reported_until_the_client_prompts_again(session: sources.Session):
    lines = [
        "Press Enter to start episode 1 (homes the arms first) (task: Fold.). task TEXT sets it, r homes the arms.",
        "Homing...",
        "Homed.",
        "Press Enter to start episode 1 (task: Fold.). task TEXT sets it, r homes the arms.",
        "Resting...",
        "Press Enter to start episode 1 (homes the arms first) (task: Fold.). task TEXT sets it, r homes the arms.",
    ]
    homing, resting = "Homing the arms…", "Putting the arms down…"
    expected = [(True, None), (True, homing), (True, homing), (False, None), (False, resting), (True, None)]
    with session._lock:
        for index, (line, (needs_home, moving)) in enumerate(zip(lines, expected, strict=True)):
            session._note(line, index)
            assert (session._needs_home, session._moving) == (needs_home, moving)


def test_policy_tile_crops_and_resizes_each_camera_as_the_client_does(tmp_path):
    # A white 4:3 block exactly where the policy's top window is, on a black 16:9 camera picture: the tile the policy
    # is given is that block alone, with no black at its edges.
    window = [0.2, 0.1, 0.6, 0.8]
    picture = np.zeros((1080, 1920, 3), np.uint8)
    picture[108:972, 384:1536] = 255
    jpeg = base64.b64encode(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()).decode()
    run_dir = tmp_path / "runs" / "run"
    for request, cropped in ((1, False), (2, True)):
        (run_dir / f"request-{request:04d}").mkdir(parents=True)
        (run_dir / f"request-{request:04d}" / "observation.json").write_text(
            json.dumps({"images": {"top": jpeg}, "cropped": cropped})
        )
    record = {
        "policy_crops": {"top": window},
        "policy_tiles": {"top": [192, 256]},
        "policy_source_frame_size": [360, 640],
    }
    (run_dir / "run.json").write_text(json.dumps(record))
    watch = sources.RunWatch(tmp_path / "runs")

    tile = cv2.imdecode(np.frombuffer(watch.policy_tile("run", 1, "top"), np.uint8), cv2.IMREAD_COLOR)
    assert tile.shape == (192, 256, 3)
    assert min(tile[0].mean(), tile[-1].mean(), tile[:, 0].mean(), tile[:, -1].mean()) > 200
    # A picture the request saw already cropped is only resized: the whole black-and-white frame stays in view.
    whole = cv2.imdecode(np.frombuffer(watch.policy_tile("run", 2, "top"), np.uint8), cv2.IMREAD_COLOR)
    assert whole.shape == (192, 256, 3)
    assert whole[0].mean() < 30
    assert watch.policy_tile("run", 1, "left_wrist") is None
    (run_dir / "run.json").write_text(json.dumps({"policy_crops": {"top": window}}))
    assert watch.policy_tile("run", 1, "top") is None


def test_launcher_argv_runs_a_task_graph_only_for_a_task_that_has_one(session: sources.Session):
    with pytest.raises(ValueError, match="has no task graph"):
        session.launcher_argv(_settings(graph=True))
    session.graphs.put(task_graph.parse_graph(task_graph_test.graph_json(task="Fold the towel.")))
    argv = session.launcher_argv(_settings(graph=True))
    assert argv[argv.index("--graph") + 1] == "on"
    assert session.launcher_argv(_settings())[argv.index("--graph") + 1] == "off"
    assert session.options()["graph_tasks"] == ["Fold the towel."]


def _event(request: int, event: str, epoch: float) -> dict:
    stamp = datetime.datetime.fromtimestamp(epoch, datetime.UTC).isoformat(timespec="milliseconds")
    return {"time": stamp, "request": request, "event": event}


def test_the_wait_between_chunks_is_split_where_recorded_and_estimated_otherwise(tmp_path: pathlib.Path):
    run_dir, rollout = tmp_path / "runs" / "20261209T000000Z-lat", tmp_path / "rollout"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"rig_rollout": str(rollout), "planner": "claude-opus"}))
    # Episode 1, from an older client: chunk 2 starts 4 s after chunk 1 ends (moving 1.5 s until 105.5); a check ran
    # 1 s of the gap and a planner decision 1.5 s.
    events = [_event(2, "checker_start", 100.5), _event(2, "until_verdict", 101.5), _event(3, "observation", 101.6),
              _event(3, "policy_prompt", 103.1)]  # fmt: skip
    (run_dir / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    old = [{"rig_request": 1, "executed_steps": 46, "planned_steps": 46, "moved_s": 1.5, "wall_s": 100.0},
           {"rig_request": 3, "executed_steps": 46, "planned_steps": 46, "moved_s": 1.5, "wall_s": 105.5}]  # fmt: skip
    recorded = {"settle": 0.2, "checker": 0.5, "planner": 0.0, "policy_video": 0.7, "policy_action": 0.2,
                "policy_other": 0.4, "client": 0.6, "other": 0.4, "gap_s": 3.0}  # fmt: skip
    new = [{**old[0], "wall_s": 200.0}, {**old[1], "wall_s": 205.0, "latency": recorded},
           {"rig_request": 5, "executed_steps": 0, "planned_steps": 46, "rejection": "too far", "moved_s": 0.0,
            "wall_s": 206.0}]  # fmt: skip
    for index, rows in ((1, old), (2, new)):
        (rollout / "episodes" / f"episode_{index:03d}").mkdir(parents=True)
        (rollout / "episodes" / f"episode_{index:03d}" / "chunks.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    watch = sources.RunWatch(tmp_path / "runs", sources.RigFiles("local"))

    estimated = watch.latency("20261209T000000Z-lat", episode=1)
    assert (estimated["gaps"], estimated["estimated"], estimated["mean_gap_s"]) == (1, 1, 4.0)
    shares = {part["key"]: round(part["seconds"], 3) for part in estimated["parts"]}
    assert shares == {"checker": 1.0, "planner": 1.5, sources.ESTIMATED_REST: 1.5}

    both = watch.latency("20261209T000000Z-lat")
    assert (both["episodes"], both["gaps"], both["estimated"], both["mean_gap_s"]) == ([1, 2], 2, 1, 3.5)
    seconds = {part["key"]: round(part["seconds"], 3) for part in both["parts"]}
    assert seconds["policy_video"] == 0.35
    assert seconds["checker"] == 0.75
    assert round(sum(part["share"] for part in both["parts"]), 6) == 1.0
    assert next(p for p in both["parts"] if p["key"] == "planner")["label"] == "Planner decision (claude-opus)"

    # Once the trial ends, its request log splits the older client's wait too.
    request = {"request_id": 3, "planner_s": 2.6, "policy_s": 0.9, "client_elapsed_s": 3.6,
               "policy_timing": {"video_generation_ms": 500.0, "action_generation_ms": 100.0}}  # fmt: skip
    (rollout / "rollout_20261209T000000_requests.json").write_text(json.dumps([request]))
    (rollout / "rollout_20261209T000000.json").write_text(
        json.dumps({"events": [{"tick": 5, "request_id": 3, "settle_wait_s": 0.3}]})
    )
    logged = watch.latency("20261209T000000Z-lat", episode=1)
    assert logged["estimated"] == 0
    assert {part["key"]: round(part["seconds"], 3) for part in logged["parts"]} == {
        "settle": 0.3, "checker": 1.0, "planner": 1.6, "policy_video": 0.5, "policy_action": 0.1,
        "policy_other": 0.3, "client": 0.1, "other": 0.1,
    }  # fmt: skip


# A stand-in for `aspire.py`'s episode session: its prompts, and the lines it answers.
FAKE_ASPIRE = r"""
import sys
episode, running = 0, False
def prompt():
    print(f"Press Enter to start episode {episode + 1} (homes the arms first) (task: Pack.). r homes the arms, "
          "q ends the session.", flush=True)
prompt()
for line in sys.stdin:
    line = line.rstrip("\n")
    if not running and line == "":
        print("Homing...", flush=True)
        print("Home reached", flush=True)
        episode, running = episode + 1, True
        print(f"Episode {episode} running · settings: ASPIRE model low, supervised · task: Pack.", flush=True)
    elif running and line == "q":
        running = False
        print(f"Episode {episode} ended: operator ended the episode", flush=True)
        sys.stdout.write("Episode outcome: s (success), f (failure) or Enter (unlabelled): ")
        sys.stdout.flush()
        print(f"Episode {episode}: " + {"s": "success", "f": "failure"}.get(sys.stdin.readline().strip(), "unlabelled"),
              flush=True)
        prompt()
    elif not running and line == "q":
        break
"""


def _claude_on_path(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Puts a stand-in `claude` first on PATH, for the console's check that Claude Code is installed."""
    directory = tmp_path / "claude_bin"
    directory.mkdir(exist_ok=True)
    (directory / "claude").write_text("#!/bin/sh\n")
    (directory / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")


def test_an_aspire_session_runs_labelled_episodes_like_the_rig_client(
    tmp_path: pathlib.Path, rig_path: pathlib.Path, monkeypatch
):
    harness = "aspire_optimist"
    _set_up(rig_path)
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"defaults": {"planner": "scripted"}, "models": {"scripted": {"kind": "scripted"}}}))
    monkeypatch.setattr(_launcher, "DATA_HOME", tmp_path / "home")

    def popen(argv, **kwargs):
        return subprocess.Popen([sys.executable, "-c", FAKE_ASPIRE], **kwargs)

    session = sources.Session(rig_path, models, tmp_path / "runs", tmp_path / "indexes", popen=popen)
    aspire_argv = [
        "python",
        "-m",
        "apps.planner_harness.aspire_optimist",
        "--provider",
        "claude_cli",
        "--model",
        "model",
    ]
    aspire_argv += ["--effort", "low", "--task", "Pack.", "--instructions", ""]
    monkeypatch.setattr(session, "launcher_argv", lambda settings: list(aspire_argv))
    try:
        session.start({"harness": harness, "task": "Pack.", "planner": "scripted", "effort": "low"})
        state = _wait(session, phase="between", needs_home=True)
        assert state["mode"] == "aspire"
        run = json.loads((tmp_path / "runs" / state["run_name"] / "run.json").read_text())
        assert run["harness"] == harness
        assert run["rig_rollout"].endswith(f"/aspire/{state['run_name']}")
        # The console finds the episodes' files by this name: "local" for a rig client on this computer.
        assert run["rig_host"] == (session.rig.client.ssh or "local")
        with pytest.raises(ValueError, match="ASPIRE sessions take"):
            session.send("hold")
        session.send("run")
        _wait(session, phase="running")
        with pytest.raises(RuntimeError, match="end it first"):
            session.send("quit")
        session.send("end_rollout")
        assert _wait(session, awaiting="outcome")["episode_end"] == "operator ended the episode"
        assert session.send("no") == "Marked a failure"
        _wait(session, phase="between", awaiting=None)
        session.send("quit")
        state = _wait(session, running=False)
        assert state["exit_code"] == 0
        assert "Episode 1: failure" in "\n".join(state["log"])
        assert (tmp_path / "runs" / state["run_name"] / "stopped").exists()
    finally:
        session.stop()
        providers.set_catalog({})


def test_an_optimist_session_runs_aspire_optimist_on_the_chosen_server_with_the_step_index(
    tmp_path: pathlib.Path, monkeypatch
):
    rig = json.loads(RIG.read_text())
    rig_file = tmp_path / "rig.json"
    rig_file.write_text(json.dumps(rig))
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"models": {"opus": {"kind": "claude_cli", "model": "claude-opus-5-5"}}}))
    home = tmp_path / "aspire_home"
    (home / "aspire-env/bin").mkdir(parents=True)
    (home / "aspire-env/bin/python").touch()
    monkeypatch.setattr(sources._config, "ASPIRE_HOME", home)
    session = sources.Session(rig_file, models, tmp_path / "runs", tmp_path / "indexes")
    settings = {"harness": "aspire_optimist", "task": "Pack.", "planner": "opus", "effort": "low", "server": "fake"}
    try:
        (tmp_path / "no_claude").mkdir()
        monkeypatch.setenv("PATH", str(tmp_path / "no_claude"))
        monkeypatch.setenv("HOME", str(tmp_path / "no_claude"))
        with pytest.raises(ValueError, match="Claude Code is not installed"):
            session.launcher_argv(settings)
        _claude_on_path(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match=r"flora\.sqlite"):
            session.launcher_argv(settings)
        (home / "flora.sqlite").touch()
        argv = session.launcher_argv(settings)
        assert argv[1:3] == ["-m", "apps.planner_harness.aspire_optimist"]
        assert argv[argv.index("--server") + 1] == "fake"
        assert argv[argv.index("--rig") + 1] == str(rig_file)
        assert argv[argv.index("--index-dir") + 1] == str(home)
        with pytest.raises(ValueError, match="policy servers"):
            session.launcher_argv({**settings, "server": "nope"})
        ablated = session.launcher_argv({**settings, "ablations": {"optimist_actions": "waypoints",
                                                                   "optimist_video": "summary"}})  # fmt: skip
        assert "--no-segment-object" not in ablated
        assert ablated[ablated.index("--optimist-actions") + 1] == "waypoints"
        assert ablated[ablated.index("--optimist-video") + 1] == "summary"
        without = session.launcher_argv({**settings, "ablations": {"optimist": False, "segment_object": False}})
        assert without[1:3] == ["-m", "apps.planner_harness.aspire_optimist"]
        assert "--no-optimist" in without
        assert "--demonstration" not in argv
        video = tmp_path / "demo.mp4"
        with pytest.raises(ValueError, match="No mp4"):
            session.launcher_argv({**settings, "demonstration": str(video)})
        video.touch()
        demonstrated = session.launcher_argv({**settings, "demonstration": f"  {video}  "})
        assert demonstrated[demonstrated.index("--demonstration") + 1] == str(video)
        assert "--no-segment-object" in without
        assert "--optimist-actions" not in without
        with pytest.raises(ValueError, match="sessions with Optimist"):
            session.launcher_argv({**settings, "ablations": {"optimist": False, "optimist_actions": "none"}})
        with pytest.raises(ValueError, match="frames, summary or none"):
            session.launcher_argv({**settings, "ablations": {"optimist_video": "some"}})
        with pytest.raises(ValueError, match="Unknown ablations"):
            session.launcher_argv({**settings, "ablations": {"depth": False}})
    finally:
        providers.set_catalog({})


def test_an_aspire_session_learns_into_a_new_or_continued_skill_lineage(tmp_path: pathlib.Path, monkeypatch):
    rig = json.loads(RIG.read_text())
    rig_file = tmp_path / "rig.json"
    rig_file.write_text(json.dumps(rig))
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"models": {"opus": {"kind": "claude_cli", "model": "claude-opus-5-5"}}}))
    home = tmp_path / "aspire_home"
    (home / "aspire-env/bin").mkdir(parents=True)
    (home / "aspire-env/bin/python").touch()
    monkeypatch.setattr(sources._config, "ASPIRE_HOME", home)
    monkeypatch.setattr(sources._skills, "SKILLS_HOME", tmp_path / "skills")
    _claude_on_path(tmp_path, monkeypatch)
    session = sources.Session(rig_file, models, tmp_path / "runs", tmp_path / "indexes")
    settings = {"harness": "aspire_optimist", "task": "Pack.", "planner": "opus", "effort": "low", "server": "fake"}
    (home / "flora.sqlite").touch()
    try:
        assert "--learning" not in session.launcher_argv({**settings, "learning": {"mode": "off"}})
        argv = session.launcher_argv({**settings, "learning": {"mode": "new", "name": ""}})
        assert json.loads(argv[argv.index("--learning") + 1]) == {"mode": "new", "name": "Pack."}
        lineage = sources._skills.create(tmp_path / "skills", "packing", "Pack.", harness="aspire_optimist")
        argv = session.launcher_argv({**settings, "learning": {"mode": "continue", "lineage": lineage, "version": 0}})
        assert json.loads(argv[argv.index("--learning") + 1])["lineage"] == "packing"
        with pytest.raises(ValueError, match="no version 3"):
            session.launcher_argv({**settings, "learning": {"mode": "continue", "lineage": lineage, "version": 3}})
        no_optimist = {**settings, "ablations": {"optimist": False}}
        code = sources._skills.create(tmp_path / "skills", "packing", "Pack.", harness="aspire_code")
        argv = session.launcher_argv({**no_optimist, "learning": {"mode": "continue", "lineage": code}})
        assert json.loads(argv[argv.index("--learning") + 1])["lineage"] == code
        with pytest.raises(ValueError, match="belongs to ASPIRE with Optimist"):
            session.launcher_argv({**no_optimist, "learning": {"mode": "continue", "lineage": lineage}})
        with pytest.raises(ValueError, match="belongs to ASPIRE code kernel without Optimist"):
            session.launcher_argv({**no_optimist, "ablations": {}, "learning": {"mode": "continue", "lineage": code}})
        with pytest.raises(FileNotFoundError):
            session.launcher_argv({**settings, "learning": {"mode": "continue", "lineage": "missing"}})
    finally:
        providers.set_catalog({})


def test_an_optimist_trial_shows_each_code_call_its_rig_calls_and_the_agents_words(tmp_path: pathlib.Path):
    run_dir = tmp_path / "runs" / "20261210T000000Z-opt"
    record = run_dir / "request-0002"
    (record / "rig_calls" / "01-imagine").mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"harness": "aspire_optimist", "instruction": "Pack."}))
    code = "im = rig.imagine('Pick up the tin.', 'Put it in the box.', n=2)\nrig.execute(im.best().actions[:30])"
    start, picture = 1_800_000_000.0, b"\xff\xd8 picture"

    def event(at: float, kind: str, **fields) -> dict:
        return {"time": datetime.datetime.fromtimestamp(start + at, datetime.UTC).isoformat(), "event": kind,
                "episode": 1, **fields}  # fmt: skip

    events = [
        event(1.0, "aspire_tool_start", request=1, tool="observe", arguments={}),
        event(1.5, "aspire_tool_end", request=1, tool="observe"),
        event(4.0, "aspire_tool_start", request=2, tool="python", arguments={"code": code}),
        event(
            4.1,
            "aspire_rig_call_start",
            request=2,
            op="imagine",
            number=1,
            now="Pick up the tin.",
            next="Put it in the box.",
            n=2,
            message="Optimist imagining 2 candidates",
        ),
        event(
            4.6,
            "aspire_rig_call",
            request=2,
            op="imagine",
            number=1,
            values=[0.2, 0.7],
            prompt="Now: Pick up the tin. Next: Put it in the box.",
            message="Optimist imagined 2 candidate(s)",
        ),
        event(
            4.7,
            "aspire_rig_call_start",
            request=2,
            op="execute",
            number=2,
            actions=30,
            message="Executing 30 actions (1.0 s)",
        ),
    ]
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (record / "input.json").write_text(json.dumps({"tool": "python", "arguments": {"code": code}}))
    summary = {"op": "imagine", "arguments": {"now": "Pick up the tin.", "next": "Put it in the box.", "n": 2},
               "prompt": "Now: Pick up the tin. Next: Put it in the box.", "values": [0.2, 0.7]}  # fmt: skip
    (record / "rig_calls" / "01-imagine.json").write_text(json.dumps(summary))
    for name in ("composite.jpg", "history-00.jpg", "future-c0-00.jpg", "future-c0-01.jpg", "future-c1-00.jpg"):
        (record / "rig_calls" / "01-imagine" / name).write_bytes(picture)
    transcript = [
        (0.5, {"type": "tool_use", "name": "mcp__cap__observe", "input": {}}),
        (2.0, {"type": "tool_use", "name": "ToolSearch", "input": {}}),
        (3.0, {"type": "text", "text": "I'll ask Optimist for two futures."}),
        (3.9, {"type": "tool_use", "name": "mcp__cap__python", "input": {"code": code}}),
    ]
    (run_dir / "transcript.jsonl").write_text("".join(
        json.dumps({"wall_s": start + at, "episode": 1, "entry": {"type": "assistant", "message": {"content": [block]}}})
        + "\n" for at, block in transcript))  # fmt: skip
    watch = sources.RunWatch(tmp_path / "runs")

    snapshot = watch.snapshot(None)
    running = next(r for r in snapshot["requests"] if r["request"] == 2)
    assert snapshot["status"]["text"] == "Executing 30 actions (1.0 s)"
    assert (running["running"], running["code"], running["prompt"]) == (True, code, summary["prompt"])
    assert [(c["op"], c["running"]) for c in running["calls"]] == [("imagine", False), ("execute", True)]
    assert running["calls"][0]["values"] == [0.2, 0.7]

    call = watch.aspire_call(None, 2)
    assert (call["finished"], call["arguments"]["code"]) == (False, code)
    imagine = call["rig_calls"][0]
    assert imagine["futures"] == [["rig_calls/01-imagine/future-c0-00.jpg", "rig_calls/01-imagine/future-c0-01.jpg"],
                                  ["rig_calls/01-imagine/future-c1-00.jpg"]]  # fmt: skip
    assert imagine["composite"] == "rig_calls/01-imagine/composite.jpg"
    assert watch.aspire_file(None, 2, imagine["futures"][1][0]) == (picture, "image/jpeg")
    assert watch.aspire_file(None, 2, "../run.json") is None
    assert watch.aspire_file(None, 2, "rig_calls/../../run.json") is None

    actions = np.zeros((30, 20), np.float32)
    actions[:, 4] = np.linspace(0.0, 0.03, 30)
    np.savez_compressed(record / "rig_calls" / "02-execute.npz", actions=actions, measured_actions=actions[::2],
                        measured_times_s=np.arange(15) / 15.0)  # fmt: skip
    (record / "rig_calls" / "02-execute.json").write_text(json.dumps({"op": "execute", "ended": "finished",
                                                                      "actions_given": 30, "actions_commanded": 30}))  # fmt: skip
    (record / "image-1.jpg").write_bytes(picture)
    reply = {"stdout": "[0.2, 0.7]\n", "error": None, "images": ["best candidate"]}
    (record / "result.json").write_text(json.dumps({"content": [{"type": "text", "text": json.dumps(reply)},
                                                                {"type": "image", "path": "image-1.jpg"}]}))  # fmt: skip
    with (run_dir / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(event(6.0, "aspire_rig_call", request=2, op="execute", number=2, ended="finished",
                                      commanded=30, actions=30, message="Executed 30 of 30 actions: finished")) + "\n")  # fmt: skip
        stream.write(json.dumps(event(6.1, "aspire_tool_end", request=2, tool="python")) + "\n")

    snapshot = watch.snapshot(None)
    done = next(r for r in snapshot["requests"] if r["request"] == 2)
    assert (done["running"], done["seconds"], snapshot["status"]["text"]) == (False, 2.1, "Agent thinking")
    call = watch.aspire_call(None, 2)
    assert (call["finished"], call["stdout"], call["images"]) == (
        True, "[0.2, 0.7]\n", [{"file": "image-1.jpg", "label": "best candidate"}])  # fmt: skip
    plot = call["rig_calls"][1]["plot"]
    assert plot["commanded"]["right_xyz"][-1][1] == pytest.approx(0.03)
    assert len(plot["measured"]["t"]) == 15

    narration = watch.aspire_narration(None)
    assert [(item["kind"], item["text"], item["request"]) for item in narration] == [
        ("tool", "observe", 1),
        ("tool", "ToolSearch", None),
        ("text", "I'll ask Optimist for two futures.", 2),
        ("tool", "python", 2),
    ]


def test_a_codex_agents_messages_and_tool_calls_read_back_from_its_json_stream(tmp_path: pathlib.Path):
    run_dir = tmp_path / "runs" / "20261210T000000Z-codex"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"harness": "aspire_optimist"}))
    start = 1_800_000_000.0
    stamp = datetime.datetime.fromtimestamp(start + 2.0, datetime.UTC).isoformat()
    tool_start = {"time": stamp, "event": "aspire_tool_start", "request": 1, "tool": "python", "episode": 1}
    (run_dir / "events.jsonl").write_text(json.dumps(tool_start) + "\n")
    call = {"type": "mcp_tool_call", "server": "cap", "tool": "python", "arguments": {"code": "rig.state()"}}
    entries = [
        (0.5, {"type": "turn.started"}),
        (1.0, {"type": "item.completed", "item": {"type": "agent_message", "text": "I'll read the arm state."}}),
        (1.9, {"type": "item.started", "item": {**call, "status": "in_progress"}}),
        (2.5, {"type": "item.completed", "item": {**call, "status": "completed"}}),
        (3.0, {"type": "item.completed", "item": {"type": "agent_message", "text": "Done."}}),
    ]
    (run_dir / "transcript.jsonl").write_text(
        "".join(json.dumps({"wall_s": start + at, "episode": 1, "entry": entry}) + "\n" for at, entry in entries)
    )

    narration = sources.RunWatch(tmp_path / "runs").aspire_narration(None)
    assert [(item["kind"], item["text"], item["request"]) for item in narration] == [
        ("text", "I'll read the arm state.", 1),
        ("tool", "python", 1),
        ("text", "Done.", None),
    ]
