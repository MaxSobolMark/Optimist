import json
import pathlib

import pytest

from apps.planner_harness.planner import task_graph

TASK = "Place the 3 markers into the blue cup in the middle of the table."


def _step(step_id: str, **changes) -> dict:
    step = {
        "id": step_id,
        "now": "Pick up the white marker from the table with the left arm.",
        "next": "Put the white marker into the blue cup with the left arm.",
        "view": "left_wrist",
        "until": "Are the gripper's fingers closed on the white marker?",
        "fail_if": None,
        "on_yes": "place",
        "on_limit": step_id,
        "on_failure": None,
        "max_visits": 2,
        "on_exhausted": "done",
        "why": "Every episode starts with this grasp.",
    }
    return {**step, **changes}


def graph_json(**changes) -> dict:
    steps = [
        _step("grasp"),
        _step(
            "place",
            now="Put the white marker into the blue cup with the left arm.",
            next=None,
            view="top",
            until="Is the white marker inside the blue cup?",
            on_yes="done",
            on_limit="place",
        ),
    ]
    raw = {"task": TASK, "step_style": "flora", "start": "grasp", "steps": steps, "notes": "",
           "source": {"kind": "rollouts", "episodes": ["run/1"]}, "decision_steps": {"run/1": ["grasp", None]}}  # fmt: skip
    return {**raw, **changes}


def _loop_end(reason: str) -> dict:
    return {"previous_until_result": {"reason": reason}}


def test_a_graph_round_trips_through_its_store(tmp_path: pathlib.Path):
    store = task_graph.GraphStore(tmp_path)
    graph = task_graph.parse_graph(graph_json())
    path = store.put(graph)
    assert path.parent == tmp_path
    assert path.name.startswith("place_the_3_markers")
    assert store.get("  Place the 3 markers into the blue cup  in the middle of the table. ") == graph
    assert store.tasks() == [TASK]
    assert store.get("Another task.") is None
    store.put_lessons(["  The checker sees grasps\nfrom the wrist camera. ", " "], from_task=TASK)
    assert store.lessons() == ["The checker sees grasps from the wrist camera."]
    assert store.tasks() == [TASK]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"start": "missing"}, "start 'missing' is not a step id"),
        ({"steps": [_step("grasp", on_yes="nowhere")]}, "on_yes 'nowhere' is not a step id"),
        ({"steps": [_step("grasp", view="side")]}, "view must be one of"),
        ({"steps": [_step("grasp", fail_if="Is the marker on the floor?")]}, "fail_if and on_failure together"),
        ({"steps": [_step("grasp", max_visits=0)]}, "max_visits"),
        ({"steps": [_step("Grasp")]}, "lowercase"),
        ({"steps": [_step("grasp", now="Now: grasp the marker.")]}, "Invalid step"),
        ({"source": {}}, "source must say"),
        ({"decision_steps": {"run/1": ["lift"]}}, "steps that do not exist"),
    ],
)
def test_a_graph_that_cannot_run_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        task_graph.parse_graph(graph_json(**change))


def test_the_runner_follows_each_loop_end_to_its_edge():
    runner = task_graph.GraphRunner(task_graph.parse_graph(graph_json()))
    first = runner.next({})
    assert (first.kind, first.step.id) == ("step", "grasp")
    # The checker's cap without a yes retries the grasp (its on_limit), an uncertain answer runs it again too, and
    # the third run is beyond max_visits, so the graph goes to on_exhausted.
    assert runner.next(_loop_end("chunk cap reached")).step.id == "grasp"
    exhausted = runner.next(_loop_end("uncertain"))
    assert exhausted.kind == "done"
    assert "already ran 2 time(s)" in exhausted.reason

    runner = task_graph.GraphRunner(task_graph.parse_graph(graph_json()))
    runner.next({})
    assert runner.next(_loop_end("yes")).step.id == "place"
    assert runner.next(_loop_end("yes")).kind == "done"


def test_exhausted_steps_that_lead_to_each_other_end_the_episode():
    steps = [_step("grasp", on_yes="grasp", max_visits=1, on_exhausted="retry"),
             _step("retry", max_visits=1, on_yes="grasp", on_exhausted="grasp")]  # fmt: skip
    runner = task_graph.GraphRunner(task_graph.parse_graph(graph_json(steps=steps)))
    runner.next({})
    assert runner.next(_loop_end("yes")).step.id == "retry"
    assert runner.next(_loop_end("yes")).kind == "done"


def test_a_step_becomes_the_rigs_policy_until_command():
    step = task_graph.parse_graph(graph_json()).step("grasp")
    reply = task_graph.step_reply(step, now_only=False)
    assert reply["prompt"] == ("Now: Pick up the white marker from the table with the left arm. "
                               "Next: Put the white marker into the blue cup with the left arm.")  # fmt: skip
    assert (reply["view"], reply["until"], reply["graph_step"]) == ("left_wrist", step.until, "grasp")
    assert "fail_if" not in reply
    now_only = task_graph.step_reply(step, now_only=True)
    assert now_only["next"] is None
    assert now_only["planned_next"] == step.next
    assert now_only["prompt"] == "Now: Pick up the white marker from the table with the left arm."


def test_the_planner_can_take_over_and_hand_back():
    steps = [_step("grasp", on_limit="planner"), *graph_json()["steps"][1:]]
    graph = task_graph.parse_graph(graph_json(steps=steps))
    assert task_graph.handoff_steps(graph) == ["grasp"]
    runner = task_graph.GraphRunner(graph)
    runner.next({})
    assert runner.next(_loop_end("chunk cap reached")).kind == "planner"
    assert runner.resume("place").step.id == "place"
    with pytest.raises(ValueError, match="no step 'lift'"):
        runner.resume("lift")


def test_the_check_command_reads_a_graph_file(tmp_path: pathlib.Path, capsys):
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(graph_json()))
    assert task_graph.main(["check", str(path)]) == 0
    assert "OK: 2 steps" in capsys.readouterr().out
