import copy

import pytest

from apps.planner_harness.planner import bake
from apps.planner_harness.planner import guide
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import task_graph
from apps.planner_harness.planner import task_graph_test

EPISODE = {
    "id": "20261209T002643Z-nj1oal1s/1",
    "outcome": "success",
    "stage": "3 markers",
    "progress": 1.0,
    "decisions": [
        {"now": "Pick up the white marker from the table with the left arm.", "next": "Put it in the cup.",
         "view": "left_wrist", "until": "Are the gripper's fingers closed on the white marker?", "fail_if": None,
         "checks": ["no", "yes"], "ended": "yes", "note": "Starting with the nearest marker."},
        {"done": True},
    ],
}  # fmt: skip


class Baker(providers.Provider):
    """Answers bake prompts with the replies it is given, in order, and keeps the prompts."""

    def __init__(self, replies: list[dict]) -> None:
        super().__init__("baker")
        self.replies, self.prompts = list(replies), []

    def ask(self, prompt, schema, images, *, effort, role, artifacts):
        self.prompts.append(prompt)
        return self.replies.pop(0)


@pytest.fixture(autouse=True)
def _rig():
    guide.configure("YAM", "The rig client supplies three RGB views.")
    yield
    providers.set_catalog({})


def _reply(**changes) -> dict:
    raw = task_graph_test.graph_json()
    reply = {"start": raw["start"], "steps": raw["steps"], "notes": "Three grasps and placements.",
             "decision_steps": [{"episode": EPISODE["id"], "steps": ["grasp", None]}],
             "lessons": ["Wrist cameras show grasps plainly."]}  # fmt: skip
    return {**copy.deepcopy(reply), **changes}


def test_a_bake_from_episodes_writes_the_graph_and_rewrites_the_lessons():
    baker = Baker([_reply()])
    providers.set_catalog({"baker": baker})
    graph, lessons = bake.bake(task_graph_test.TASK, [EPISODE], model="baker", effort="high",
                               lessons=["Earlier lesson."], instructions="Lift the arm after placing.")  # fmt: skip
    assert graph.source["kind"] == "rollouts"
    assert graph.source["episodes"] == [EPISODE["id"]]
    assert graph.decision_steps == {EPISODE["id"]: ["grasp", None]}
    assert lessons == ["Wrist cameras show grasps plainly."]
    prompt = baker.prompts[0]
    assert "answers: no yes | ended: yes" in prompt
    assert "planner's note: Starting with the nearest marker." in prompt
    assert "- Earlier lesson." in prompt
    assert "Lift the arm after placing." in prompt


def test_a_refused_reply_goes_back_to_the_model_with_the_problem():
    planner_edge = _reply()
    planner_edge["steps"][0]["on_limit"] = task_graph.PLANNER
    baker = Baker([planner_edge, _reply(decision_steps=[]), _reply()])
    providers.set_catalog({"baker": baker})
    graph, _ = bake.bake(task_graph_test.TASK, [EPISODE], model="baker", effort="high", lessons=[])
    assert graph.step("grasp").on_limit == "grasp"
    assert "hand decisions to 'planner'" in baker.prompts[1]
    assert "decision_steps must list exactly the episodes" in baker.prompts[2]


def test_a_bake_without_episodes_keeps_the_lessons_and_says_so():
    baker = Baker([_reply(decision_steps=[], lessons=["Something new."])])
    providers.set_catalog({"baker": baker})
    graph, lessons = bake.bake(task_graph_test.TASK, [], model="baker", effort="high", lessons=["Earlier lesson."])
    assert graph.source["kind"] == "task_only"
    assert graph.decision_steps == {}
    assert lessons == ["Earlier lesson."]
    assert "No episodes of this task have run yet" in baker.prompts[0]


def test_a_model_that_never_writes_a_valid_graph_fails_the_bake():
    broken = _reply(start="missing")
    providers.set_catalog({"baker": Baker([broken] * (bake.REPAIR_ATTEMPTS + 1))})
    with pytest.raises(RuntimeError, match="never produced a valid task graph"):
        bake.bake(task_graph_test.TASK, [EPISODE], model="baker", effort="high", lessons=[])
