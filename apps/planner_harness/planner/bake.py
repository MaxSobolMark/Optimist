"""Baking a task graph: one call to a strong model that writes a task's plan down as a `task_graph.TaskGraph`.

From earlier episodes, the model reads each episode's decisions (the commands the planner sent, its short notes, the
checker's camera, question and answers after every chunk, how each loop ended) and its outcome and grade, and writes
the graph the planner kept following, with the recoveries that worked. It also says which step each earlier decision
corresponds to (`decision_steps`, which the console's checker-accuracy table groups by) and rewrites the general
lessons kept across tasks (`GraphStore.lessons`), adding what these episodes taught.

From the task alone (no episodes yet), the model writes the graph from the task, the policy's step conventions and
those lessons. Such a graph is a guess: the console marks it so.

Graphs never hand decisions to the planner model when baked; a person (or their coding agent) adds `planner` edges by
editing the graph file (`change_request_prompt`).
"""

import json
import pathlib
import time
from typing import Any

from apps.planner_harness.planner import guide
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import settings as _settings
from apps.planner_harness.planner import task_graph

REPAIR_ATTEMPTS = 2
MAX_LESSONS = 25
_TARGET = {"type": "string"}
_OPTIONAL_TEXT = {"type": ["string", "null"]}
STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "now": {"type": "string"},
        "next": _OPTIONAL_TEXT,
        "view": {"type": "string", "enum": list(task_graph.VIEWS)},
        "until": {"type": "string"},
        "fail_if": _OPTIONAL_TEXT,
        "on_yes": _TARGET,
        "on_limit": _TARGET,
        "on_failure": _OPTIONAL_TEXT,
        "max_visits": {"type": "integer"},
        "on_exhausted": _TARGET,
        "why": {"type": "string"},
    },
    "required": [
        "id",
        "now",
        "next",
        "view",
        "until",
        "fail_if",
        "on_yes",
        "on_limit",
        "on_failure",
        "max_visits",
        "on_exhausted",
        "why",
    ],
    "additionalProperties": False,
}
BAKE_SCHEMA = {
    "type": "object",
    "properties": {
        "start": {"type": "string"},
        "steps": {"type": "array", "items": STEP_SCHEMA},
        "notes": {"type": "string"},
        "decision_steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"episode": {"type": "string"}, "steps": {"type": "array", "items": _OPTIONAL_TEXT}},
                "required": ["episode", "steps"],
                "additionalProperties": False,
            },
        },
        "lessons": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["start", "steps", "notes", "decision_steps", "lessons"],
    "additionalProperties": False,
}

_GRAPH_RULES = f"""\
## The task graph

In a graph trial no planner model runs: the graph alone sends the policy its commands, and the checker (a small, fast
vision model) answers each step's until question after every policy chunk. Each step is one PolicyUntil command:

- id: lowercase letters, digits and underscores, naming what the step does (grasp_first_marker).
- now and next: the policy's Now and Next steps, written as the step conventions above require (next may be null for
  the last step). Prefer wording that worked in the episodes.
- view: the camera the checker sees: top, left_wrist, right_wrist, or {task_graph.BOTH_WRISTS} (both wrist pictures at
  once, for a step where both grippers must hold something; ask about "both grippers").
- until: the checker's yes/no question that marks the step done, written as the question guide above says.
- fail_if and on_failure: optional (both null, or both set): a failure question the checker also asks after every
  chunk, and the step to go to when it answers yes. Use one only for a failure the episodes show the checker can see
  and a step of the graph recovers from.
- on_yes: where to go when the checker says yes; on_limit: where to go when the loop ran the rig's chunk cap without
  a yes (the checker can miss a milestone that was reached, so this may be the next step, or the same step to try
  again); max_visits: how many loops the step may run in one episode (1 to {task_graph.MAX_VISITS_LIMIT}); on_exhausted:
  where to go once it has run them all. Any other loop end (an uncertain answer, a checker error, a rejected chunk) runs
  the same step again, counting toward max_visits.
- Targets are step ids or "{task_graph.DONE}" (end the episode). Never use "{task_graph.PLANNER}": a graph is baked
  without any handoff to the planner model.
- why: one or two sentences for the person reading the graph: why the step is there and what the episodes showed
  about it (how often the checker's question worked, which wording failed).

Write the steps in the order an episode meets them, and give start. Keep the graph as small as the task allows: one
step per motion with a visible endpoint, plus the recovery steps the episodes needed (regrasping something dropped,
retrying a placement). Retracting the arms at the end is usually its own last step."""

_LESSONS_RULES = f"""\
## Lessons

lessons is the full, rewritten list of general lessons for baking task graphs, kept across tasks: what holds for this
robot, its policy and its checker whatever the task (for example how reliably the checker sees grasps from a wrist
camera, which kinds of until questions it misses, how many chunks a placement usually takes). Keep the earlier
lessons below unless these episodes contradict them, merge duplicates, add what these episodes taught, and never
include anything specific to this task. At most {MAX_LESSONS} lessons, one or two sentences each."""


def _model_context(step_style: str) -> str:
    settings = _settings.Settings(until=True, fail_check=True, steps=step_style)
    return guide.model_context(settings)


def episode_digest(episode: dict[str, Any]) -> str:
    """One earlier episode as the baking model reads it. `episode` holds `id`, `outcome`, an optional `stage` and
    `progress` (its grade) and `decisions`: each {now, next, view, until, fail_if, note (the planner's), checks (the
    checker's answers after each chunk), ended (how the loop ended)} or {done: true}."""
    grade = ""
    if episode.get("stage") is not None or episode.get("progress") is not None:
        grade = f" (furthest stage {episode.get('stage') or 'none'!r}, progress {episode.get('progress') or 0:g})"
    lines = [f"Episode {episode['id']}: {episode['outcome']}{grade}"]
    for number, decision in enumerate(episode["decisions"], start=1):
        if decision.get("done"):
            lines.append(f"  {number}. Done (the planner ended the episode)")
            continue
        command = f"Now {decision['now']!r}" + (f", Next {decision['next']!r}" if decision.get("next") else "")
        if decision.get("until"):
            answers = " ".join(decision.get("checks") or []) or "none"
            command += f" | checker on {decision.get('view')}: {decision['until']!r} | answers: {answers}"
            command += f" | ended: {decision.get('ended') or 'not recorded'}"
            if decision.get("fail_if"):
                command += f" | failure question: {decision['fail_if']!r}"
        else:
            command += " (a single chunk, no checker)"
        lines.append(f"  {number}. {command}")
        if decision.get("note"):
            lines.append(f"     planner's note: {' '.join(decision['note'].split())[:600]}")
    return "\n".join(lines)


def bake_prompt(
    task: str,
    episodes: list[dict[str, Any]],
    lessons: list[str],
    *,
    step_style: str,
    instructions: str,
    frames: int,
) -> str:
    """The baking model's prompt; with no `episodes` it writes the graph from the task alone. `frames` start-of-episode
    top-camera pictures are attached."""
    parts = [
        "You turn a robot task into a task graph: the fixed sequence of commands a planner would send a bimanual "
        f"{guide.rig().robot}'s learned manipulation policy for this task, with where to go after each one, so that "
        "later episodes of the task run without the planner.",
        f"Task: {task_graph.task_key(task)}",
        "# How the policy is commanded\n\n" + _model_context(step_style),
        _GRAPH_RULES,
    ]
    if instructions.strip():
        parts.append("## The operator's instructions for this task\n\n" + instructions.strip())
    if lessons:
        parts.append(
            "## Lessons from earlier bakes (general; apply them)\n\n" + "\n".join(f"- {lesson}" for lesson in lessons)
        )
    if frames:
        parts.append(
            "The attached pictures ("
            + ", ".join(f"[attached frame {number}]" for number in range(1, frames + 1))
            + ") show the top camera at the start of earlier episodes: the scene the graph starts from. The robot's "
            "left arm is on the picture's left."
        )
    if episodes:
        parts.append(
            f"## The task's earlier episodes ({len(episodes)})\n\n"
            "Each line is one planner decision: the command, the checker's camera and question, its answers after "
            "each chunk, and how the loop ended (yes, the chunk cap, a failure check, an operator's stop). Outcomes "
            "are the operator's labels. The checker is often wrong, so read the next decisions to see whether a "
            "milestone was really reached. Follow what successful episodes did, and avoid what failing ones got "
            "stuck on.\n\n" + "\n\n".join(episode_digest(episode) for episode in episodes)
        )
        parts.append(
            "decision_steps lists, for every episode above (by its id), one entry per decision in order: the id of "
            "the graph step that decision corresponds to, or null for a decision no step corresponds to (a Done, "
            "or a command the graph does not keep)."
        )
        parts.append(_LESSONS_RULES)
        parts.append("notes: a short paragraph on how the task goes, where episodes failed and what the graph does "
                     "about it.")  # fmt: skip
    else:
        parts.append(
            "No episodes of this task have run yet: write the graph from the task, the conventions above and the "
            "lessons. Leave decision_steps empty and return lessons unchanged. notes: a short paragraph on the plan "
            "and what you are least sure of."
        )
    return "\n\n".join(parts)


def bake(
    task: str,
    episodes: list[dict[str, Any]],
    *,
    model: str,
    effort: str,
    lessons: list[str],
    step_style: str = "flora",
    instructions: str = "",
    start_frames: tuple[pathlib.Path, ...] = (),
) -> tuple[task_graph.TaskGraph, list[str]]:
    """Have catalog model `model` bake `task`'s graph (from `episodes`, or from the task alone when there are none);
    returns the graph and the rewritten lessons (the earlier ones, unchanged, for a bake without episodes). A reply
    that does not make a valid graph goes back to the model with the problem, up to REPAIR_ATTEMPTS times."""
    prompt = bake_prompt(task, episodes, lessons, step_style=step_style, instructions=instructions,
                         frames=len(start_frames))  # fmt: skip
    source = {
        "kind": "rollouts" if episodes else "task_only",
        "model": model,
        "effort": effort,
        "baked_at": time.time(),
        "episodes": [episode["id"] for episode in episodes],
    }
    asked, error = prompt, ""
    for _ in range(REPAIR_ATTEMPTS + 1):
        reply = providers.ask(model, asked, BAKE_SCHEMA, start_frames, effort=effort, role="baker")
        try:
            graph = _graph_from_reply(task, reply, step_style, source, episodes)
        except ValueError as problem:
            error = str(problem)
            asked = (
                f"{prompt}\n\n## Your previous answer was refused\n\n{error}\n\nYour previous answer:\n"
                f"{json.dumps(reply, ensure_ascii=False)}\n\nFix the problem and answer again in full."
            )
            continue
        new_lessons = [" ".join(lesson.split()) for lesson in reply["lessons"] if lesson.strip()][:MAX_LESSONS]
        return graph, new_lessons if episodes else list(lessons)
    raise RuntimeError(f"The {model} bake never produced a valid task graph: {error}")


def _graph_from_reply(
    task: str, reply: dict, step_style: str, source: dict, episodes: list[dict[str, Any]]
) -> task_graph.TaskGraph:
    decision_steps = {entry["episode"]: entry["steps"] for entry in reply.get("decision_steps") or []}
    if episodes:
        expected = {episode["id"]: len(episode["decisions"]) for episode in episodes}
        if set(decision_steps) != set(expected):
            raise ValueError(
                f"decision_steps must list exactly the episodes {sorted(expected)}; got {sorted(decision_steps)}."
            )
        wrong = {key: (len(decision_steps[key]), count) for key, count in expected.items()
                 if len(decision_steps[key]) != count}  # fmt: skip
        if wrong:
            raise ValueError(
                "decision_steps needs one entry per decision: "
                + "; ".join(f"{key} has {got}, not {count}" for key, (got, count) in wrong.items())
            )
    graph = task_graph.parse_graph(
        {
            "task": task,
            "step_style": step_style,
            "start": reply["start"],
            "steps": reply["steps"],
            "notes": reply["notes"],
            "source": source,
            "decision_steps": decision_steps if episodes else {},
        }
    )
    handoffs = task_graph.handoff_steps(graph)
    if handoffs:
        raise ValueError(f"Steps {handoffs} hand decisions to {task_graph.PLANNER!r}; a baked graph never does.")
    return graph


def change_request_prompt(graph_path: str, host: str, task: str) -> str:
    """A prompt for a coding agent that changes a task graph by hand (for example to add handoffs to the planner)."""
    where = "this computer" if host == "local" else f"the robot computer ({host})"
    return (
        f"I want to change the task graph of the robot task {task_graph.task_key(task)!r}. The graph is the JSON file "
        f"{graph_path} on {where}. Its format and how a trial runs it are described in the docstrings of "
        "apps/planner_harness/planner/task_graph.py in the Optimist repository. Each step is one "
        "PolicyUntil command for the policy, with the checker's camera and until question, and edges (on_yes, "
        "on_limit, on_failure, on_exhausted) to another step, 'done', or 'planner' (hand the decisions to the "
        "planner model, which takes control back with its ResumeGraph tool). The step texts must pass the rig's "
        "FLORA step rules.\n\nThe change I want: <describe it here>\n\nEdit the file in place, keep the source and "
        "decision_steps fields as they are, and check the result with `python -m "
        f"apps.planner_harness.planner.task_graph check {graph_path}` from the repository root before you finish."
    )
