import base64
import json
import pathlib
import time

import pytest

from apps.planner_harness.console import sources
from apps.planner_harness.console import task_review
from apps.planner_harness.planner import guide
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import task_graph
from apps.planner_harness.planner import task_graph_test

TASK = task_graph_test.TASK
PROMPT = "Now: Pick up the white marker from the table with the left arm."
QUESTION = "Are the gripper's fingers closed on the white marker?"
JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/"
    "wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AKp//2Q=="
)


def _write(path: pathlib.Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value) if isinstance(value, bytes) else path.write_text(json.dumps(value))


def _trial(tmp_path: pathlib.Path) -> pathlib.Path:
    """One trial of one successful episode: a two-chunk until loop on the left wrist camera, then Done."""
    run, rollout = tmp_path / "runs" / "20261209T002643Z-test", tmp_path / "rollout"
    _write(run / "run.json", {"mode": "live", "rig_host": "local", "rig_rollout": str(rollout),
                              "instructions": "Lift the arm after placing.", "planner": "claude-opus"})  # fmt: skip
    events = [{"event": "observation", "request": 1, "episode": "u1"}, {"event": "until_verdict", "request": 2},
              {"event": "observation", "request": 4, "episode": "u1"}]  # fmt: skip
    (run / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    _write(run / "request-0001" / "decision.json", {"prompt": PROMPT})
    _write(run / "request-0001" / "observation.json", {"images": {"top": base64.b64encode(JPEG).decode()}})
    _write(run / "request-0001" / "claude-opus-01" / "status.json", {"role": "planner"})
    (run / "request-0001" / "claude-opus-01" / "thinking.txt").write_text("The nearest marker first.")
    _write(run / "request-0004" / "decision.json", {"done": True})
    episode = rollout / "episodes" / "episode_001"
    _write(episode / "episode.json", {"task": TASK, "index": 1, "settings": "server pdd"})
    _write(episode / "outcome.json", {"outcome": "success"})
    checks = [{"until_check": {"chunk": n, "artifacts": f"until_checks/u1/after_000{n}", "answer": answer}}
              for n, answer in ((1, "no"), (2, "yes"))]  # fmt: skip
    _write(episode / "planner_log.json", [
        {"time_s": 0, "now": "Pick up the white marker from the table with the left arm.", "next": None,
         "prompt": PROMPT, "view": "left_wrist", "until": QUESTION},
        checks[0], {"time_s": 4, "tool": "PolicyUntil", "continued": 1}, checks[1],
        {"until_result": {"reason": "yes", "completed_chunks": 2}}, {"time_s": 8, "done": True},
    ])  # fmt: skip
    for number in (1, 2):
        for camera in task_review.CAMERAS:
            _write(rollout / "until_checks" / "u1" / f"after_000{number}" / f"input_{camera}.jpg", JPEG)
    return run


class Model(providers.Provider):
    """Says yes to every reference question and bakes the test graph."""

    def __init__(self) -> None:
        super().__init__("opus")
        self.prompts: list[str] = []

    def ask(self, prompt, schema, images, *, effort, role, artifacts):
        self.prompts.append(prompt)
        if "answer" in schema["properties"]:
            assert [pathlib.Path(image).name for image in images] == ["top.jpg", "left_wrist.jpg", "right_wrist.jpg"]
            return {"answer": "yes"}
        raw = task_graph_test.graph_json()
        return {"start": raw["start"], "steps": raw["steps"], "notes": "", "lessons": ["A general lesson."],
                "decision_steps": [{"episode": "20261209T002643Z-test/1", "steps": ["grasp", None]}]}  # fmt: skip


@pytest.fixture
def review(tmp_path: pathlib.Path):
    _trial(tmp_path)
    model = Model()
    providers.set_catalog({"opus": model})
    guide.configure("YAM", "The rig client supplies three RGB views.")
    built = task_review.TaskReview(sources.RigFiles("local"), tmp_path / "runs", "local",
                                   task_graph.GraphStore(tmp_path / "graphs"), tmp_path / "references",
                                   model="opus", default_instructions="Rig default.")  # fmt: skip
    built.model_under_test = model
    yield built
    providers.set_catalog({})


def _finish(review: task_review.TaskReview) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        job = review.view(TASK)["job"]
        if job["state"] != "running":
            assert job["state"] == "done", job
            return job
        time.sleep(0.05)
    raise AssertionError("The job never finished.")


def test_an_episode_joins_the_rigs_log_with_the_planners_notes(review: task_review.TaskReview):
    (episode,) = review.episodes()
    assert (episode["id"], episode["task"], episode["outcome"]) == ("20261209T002643Z-test/1", TASK, "success")
    grasp, done = episode["decisions"]
    assert grasp["note"] == "The nearest marker first."
    assert [check["answer"] for check in grasp["checks_detail"]] == ["no", "yes"]
    assert (grasp["ended"], done["done"]) == ("yes", True)
    assert review.tasks() == [{"task": TASK, "episodes": 1, "outcomes": {"success": 1}, "graph": None,
                               "last": "20261209T002643Z-test"}]  # fmt: skip


def test_reference_answers_grade_the_checker_per_graph_step(review: task_review.TaskReview):
    review.start_bake(TASK, "rollouts", ["20261209T002643Z-test/1"])
    _finish(review)
    assert review.graphs.lessons() == ["A general lesson."]
    assert "Lift the arm after placing." in review.model_under_test.prompts[0]

    review.start_references(TASK, limit=None)
    _finish(review)
    view = review.view(TASK)
    (row,) = view["accuracy"]
    assert (row["group"], row["checks"], row["graded"], row["agree"], row["missed_yes"], row["early_yes"]) == (
        "grasp", 2, 2, 1, 1, 0,
    )  # fmt: skip
    assert view["graph"]["source"]["kind"] == "rollouts"
    assert QUESTION in review.model_under_test.prompts[-1]
    with pytest.raises(ValueError, match="already has a reference"):
        review.start_references(TASK, limit=5)


def test_a_bake_without_rollouts_uses_the_rigs_instructions(review: task_review.TaskReview):
    review.start_bake("Stack the cups.", "task_only", [])
    deadline = time.monotonic() + 20
    while review.view("Stack the cups.")["job"]["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert review.view("Stack the cups.")["job"]["state"] == "done"
    assert "Rig default." in review.model_under_test.prompts[0]
    assert review.graphs.get("Stack the cups.").source["kind"] == "task_only"
    assert review.graphs.lessons() == []
