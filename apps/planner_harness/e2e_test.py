"""The whole harness offline: launcher, broker, the generic rig client on the fake robot, and the fake policy server,
with the scripted planner and checker. Slow (it starts JAX-free but optimist-importing subprocesses), so manual."""

import json
import os
import pathlib
import select
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

from apps.planner_harness.console import sources as _sources

PACKAGE_DIR = pathlib.Path(__file__).parent
REPO_ROOT = PACKAGE_DIR.parents[1]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _Console:
    """Reads a child's output until a text appears (prompts end without a newline)."""

    def __init__(self, process: subprocess.Popen) -> None:
        self.process = process
        self.output = ""

    def expect(self, text: str, timeout_s: float = 120.0) -> None:
        deadline = time.monotonic() + timeout_s
        while text not in self.output:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self.process.poll() is not None:
                raise AssertionError(f"Never saw {text!r}. Output:\n{self.output[-4000:]}")
            ready, _, _ = select.select([self.process.stdout], [], [], min(remaining, 1.0))
            if ready:
                self.output += os.read(self.process.stdout.fileno(), 65536).decode(errors="replace")

    def send(self, line: str) -> None:
        self.process.stdin.write((line + "\n").encode())
        self.process.stdin.flush()


@pytest.mark.manual
def test_an_offline_trial_runs_a_policy_until_loop_and_finishes(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    port = _free_port()
    long_temp = tmp_path / ("scratch-" * 15)
    long_temp.mkdir()
    environment = {**os.environ, "TMPDIR": str(long_temp), "PYTHONUNBUFFERED": "1", "JAX_PLATFORMS": "cpu"}
    server = subprocess.Popen(
        [sys.executable, "-m", "apps.planner_harness.rig_client.fake_policy", "--port", str(port)],
        cwd=REPO_ROOT, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        rig = json.loads((PACKAGE_DIR / "rigs" / "example.json").read_text())
        rig["client"]["rollouts"] = "~/rollouts"
        rig["servers"] = [{"name": "fake", "address": f"127.0.0.1:{port}", "candidates": 2, "values": True}]
        rig["default_server"] = "fake"
        rig.pop("effort_grid")
        rig_path = tmp_path / "rig.json"
        rig_path.write_text(json.dumps(rig))
        trial = subprocess.Popen(
            [sys.executable, "-m", "apps.planner_harness.launcher", "live", "--rig", str(rig_path),
             "--task", "Fold the towel in half.", "--runs-dir", str(tmp_path / "runs"),
             "--index-dir", str(tmp_path / "no_indexes"), "--planner", "scripted", "--checker", "scripted"],
            cwd=REPO_ROOT, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip
        console = _Console(trial)
        try:
            console.expect("Press Enter to start episode")
            console.send("")
            console.expect("Episode outcome:")
            console.send("s")
            console.expect("Press Enter to start episode 2")
            # Review the first episode while the trial is still open, without requesting a rendered review video.
            (live_run,) = (tmp_path / "runs").iterdir()
            watch = _sources.RunWatch(tmp_path / "runs", _sources.RigFiles())
            snapshot = watch.snapshot(live_run.name)
            assert snapshot["episodes"][0]["end"] is not None
            first = watch.debug(live_run.name, 1)["plans"][0]
            # The fragmented MP4 and background candidate fetch can finish after the outcome was entered.
            deadline = time.monotonic() + 10
            while True:
                frames = watch.debug(live_run.name, 1, first["plan_id"])["frames"]
                if any(frame["actual"] and frame["imagined"] for frame in frames):
                    break
                assert time.monotonic() < deadline, [f["note"] for f in frames]
                time.sleep(0.25)
            console.send("q")
            assert trial.wait(timeout=60) == 0, console.output[-4000:]
        finally:
            if trial.poll() is None:
                trial.kill()
    finally:
        server.terminate()
        server.wait(timeout=30)
    (run_dir,) = (tmp_path / "runs").iterdir()
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    kinds = [event["event"] for event in events]
    assert "policy_prompt" in kinds
    assert "done" in kinds
    verdicts = [
        event["answer"] for event in events if event["event"] == "until_verdict" and event.get("role") != "failure"
    ]
    assert verdicts[-1] == "yes"
    (episode,) = (tmp_path / "rollouts").glob("*/*/episodes/episode_*")
    assert json.loads((episode / "outcome.json").read_text())["outcome"] == "success"
    chunks = [json.loads(line) for line in (episode / "chunks.jsonl").read_text().splitlines()]
    assert chunks
    for chunk in chunks:
        assert chunk["moved_s"] == round((chunk["executed_steps"] - 1) / 30.0, 3)
    # Best of 2 ran the higher-valued candidate, and its set went to the archive the console reads.
    (requests_path,) = (tmp_path / "rollouts").glob("*/*/rollout_*_requests.json")
    accepted = [request for request in json.loads(requests_path.read_text()) if request["accepted"]]
    for request in accepted:
        assert request["chosen_index"] == int(np.argmax(request["candidate_values"]))
    (index_path,) = (tmp_path / "rollouts").glob("*/*/rollout_*_candidates/index.jsonl")
    index = [json.loads(line) for line in index_path.read_text().splitlines()]
    watch = _sources.RunWatch(tmp_path / "runs", _sources.RigFiles())
    future = watch.snapshot(run_dir.name)["future"]
    assert watch.future_strip(run_dir.name, future["rig_request"], future["candidate"])
    assert sorted(line["request"] for line in index) == sorted(chunk["rig_request"] for chunk in chunks)
