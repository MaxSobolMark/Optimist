"""Task graphs: a task's plan baked into fixed steps, so a trial can run without the planner model.

A task graph is what the planner did for one task, written down once (`bake.py` has a model write it from the
task's earlier episodes, or from the task alone): an ordered set of steps, each one PolicyUntil command (Now, Next,
the checker's camera and until question, optionally a failure question) and where to go when its loop ends. In a
trial with the graph setting on, the broker answers every decision from the graph (`GraphRunner`) and only the checker
model runs; nothing calls the planner unless a step's edge says `planner`.

A step's loop ends one of four ways, and the step names the target for each:

- `on_yes`: the checker answered yes to the until question;
- `on_limit`: the loop ran the rig's chunk cap without a yes;
- `on_failure`: the checker answered yes to the failure question (only for a step with `fail_if`);
- any other end (an uncertain answer, a checker error, a rejected or cut-short chunk, the operator pausing) runs the
  same step again.

A target is another step's id, `done` (end the episode) or `planner` (hand the decision to the planner model, which
may give control back with its ResumeGraph tool). Each step runs at most `max_visits` loops per episode; the next time
it would run, the graph goes to its `on_exhausted` target instead.

Graphs live in the console's data directory, one JSON file per task (`GraphStore`), next to `lessons.json`: the
general lessons every bake from earlier episodes adds to, which a bake without episodes reads.
"""

import collections
import dataclasses
import hashlib
import json
import pathlib
import re
import time
from typing import Any

from apps.planner_harness.planner import agent
from apps.planner_harness.planner import guide
from optimist_core import prompt_style

DONE = "done"
PLANNER = "planner"
# A step's checker camera: one of the planner's, or both wrist cameras at once (the checker sees the two pictures).
BOTH_WRISTS = "both_wrists"
VIEWS = (*guide.CHECK_VIEWS, BOTH_WRISTS)
VIEW_CAMERAS = {**{view: (view,) for view in guide.CHECK_VIEWS}, BOTH_WRISTS: ("left_wrist", "right_wrist")}
STEP_STYLES = ("flora", "argus")
SOURCES = ("rollouts", "task_only")
# How a PolicyUntil loop ended (`link.PlannerLink._finish` reasons) -> the edge of its step that the graph follows.
LOOP_ENDS = {"yes": "on_yes", "chunk cap reached": "on_limit", "failure check": "on_failure"}
MAX_VISITS_LIMIT = 20
_STEP_ID = re.compile(r"^[a-z][a-z0-9_]{0,47}$")


@dataclasses.dataclass(frozen=True)
class Step:
    """One PolicyUntil command of a task graph and where each way its loop ends leads (module docstring)."""

    id: str
    now: str
    next: str | None
    view: str
    until: str
    fail_if: str | None
    on_yes: str
    on_limit: str
    on_failure: str | None
    max_visits: int
    on_exhausted: str
    # Why the step is there and what the episodes showed about it, for the person reading the graph.
    why: str = ""


@dataclasses.dataclass(frozen=True)
class TaskGraph:
    task: str
    step_style: str
    start: str
    steps: tuple[Step, ...]
    # The baking model's summary of how the task goes and where it fails.
    notes: str
    # How the graph was made: {kind (rollouts or task_only), model, effort, baked_at, episodes: ["<trial>/<index>"]}.
    source: dict[str, Any]
    # For a graph baked from episodes, the step each earlier decision corresponds to, by "<trial>/<index>" and the
    # decision's position in the episode (None for a decision the graph has no step for).
    decision_steps: dict[str, list[str | None]] = dataclasses.field(default_factory=dict)

    def step(self, step_id: str) -> Step:
        found = next((step for step in self.steps if step.id == step_id), None)
        if found is None:
            raise ValueError(f"The task graph has no step {step_id!r}.")
        return found

    def to_json(self) -> dict[str, Any]:
        record = dataclasses.asdict(self)
        record["steps"] = [dataclasses.asdict(step) for step in self.steps]
        return record


def task_key(task: str) -> str:
    """A task's text as graphs are filed under it: the same words with single spaces."""
    return " ".join(task.split())


def _required_text(raw: dict, key: str, where: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {key} must be nonempty text.")
    return " ".join(value.split())


def _optional_text(raw: dict, key: str, where: str) -> str | None:
    return None if raw.get(key) is None else _required_text(raw, key, where)


def _target(raw: dict, key: str, where: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{where}: {key} must name a step id, {DONE!r} or {PLANNER!r}.")
    return value


def parse_step(raw: Any, step_style: str) -> Step:
    if not isinstance(raw, dict):
        raise ValueError("Each step is an object.")
    step_id = raw.get("id")
    if not isinstance(step_id, str) or not _STEP_ID.match(step_id) or step_id in (DONE, PLANNER):
        raise ValueError(
            f"Step id {step_id!r}: use lowercase letters, digits and underscores (not {DONE!r} or {PLANNER!r})."
        )
    where = f"Step {step_id}"
    now, after = _required_text(raw, "now", where), _optional_text(raw, "next", where)
    problems = agent.step_problems(now, after, step_style)
    if problems:
        raise ValueError(f"{where}: {'; '.join(problems)}")
    if raw.get("view") not in VIEWS:
        raise ValueError(f"{where}: view must be one of {', '.join(VIEWS)}.")
    fail_if = _optional_text(raw, "fail_if", where)
    if (fail_if is None) != (raw.get("on_failure") is None):
        raise ValueError(f"{where}: give fail_if and on_failure together, or neither.")
    max_visits = raw.get("max_visits")
    if type(max_visits) is not int or not 1 <= max_visits <= MAX_VISITS_LIMIT:
        raise ValueError(f"{where}: max_visits must be a whole number from 1 to {MAX_VISITS_LIMIT}.")
    return Step(
        id=step_id, now=now, next=after, view=raw["view"], until=_required_text(raw, "until", where),
        fail_if=fail_if, on_yes=_target(raw, "on_yes", where), on_limit=_target(raw, "on_limit", where),
        on_failure=None if fail_if is None else _target(raw, "on_failure", where), max_visits=max_visits,
        on_exhausted=_target(raw, "on_exhausted", where), why=" ".join(str(raw.get("why") or "").split()),
    )  # fmt: skip


def parse_graph(raw: Any) -> TaskGraph:
    """A task graph from its JSON form; raises ValueError naming the first problem (a bad step text, an edge to a step
    that does not exist, ...)."""
    if not isinstance(raw, dict):
        raise ValueError("A task graph is an object.")
    task = task_key(str(raw.get("task") or ""))
    if not task:
        raise ValueError("The task graph names no task.")
    step_style = raw.get("step_style")
    if step_style not in STEP_STYLES:
        raise ValueError(f"step_style must be one of {', '.join(STEP_STYLES)}.")
    if not isinstance(raw.get("steps"), list) or not raw["steps"]:
        raise ValueError("The task graph has no steps.")
    steps = tuple(parse_step(step, step_style) for step in raw["steps"])
    ids = [step.id for step in steps]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Two steps share an id: {sorted(i for i in ids if ids.count(i) > 1)}.")
    targets = {*ids, DONE, PLANNER}
    for step in steps:
        for edge in ("on_yes", "on_limit", "on_failure", "on_exhausted"):
            target = getattr(step, edge)
            if target is not None and target not in targets:
                raise ValueError(f"Step {step.id}: {edge} {target!r} is not a step id, {DONE!r} or {PLANNER!r}.")
    if raw.get("start") not in ids:
        raise ValueError(f"start {raw.get('start')!r} is not a step id.")
    source = raw.get("source")
    if not isinstance(source, dict) or source.get("kind") not in SOURCES:
        raise ValueError(f"source must say how the graph was made: kind one of {', '.join(SOURCES)}.")
    decision_steps = raw.get("decision_steps") or {}
    for episode, assigned in decision_steps.items():
        unknown = [step for step in assigned if step is not None and step not in ids]
        if unknown:
            raise ValueError(f"decision_steps of {episode} name steps that do not exist: {unknown}.")
    return TaskGraph(
        task=task, step_style=step_style, start=raw["start"], steps=steps, notes=str(raw.get("notes") or ""),
        source=source, decision_steps={key: list(value) for key, value in decision_steps.items()},
    )  # fmt: skip


def handoff_steps(graph: TaskGraph) -> list[str]:
    """The steps with an edge to the planner model (none in a freshly baked graph)."""
    return [
        step.id
        for step in graph.steps
        if PLANNER in (step.on_yes, step.on_limit, step.on_exhausted, step.on_failure if step.fail_if else None)
    ]


# =============================================================================
# Storage


class GraphStore:
    """The console's task graphs (one JSON file per task, named after its words and a hash of its text) and the general
    lessons from earlier bakes (`lessons.json`), under one directory."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = pathlib.Path(root).expanduser()

    def path(self, task: str) -> pathlib.Path:
        task = task_key(task)
        if not task:
            raise ValueError("A task graph needs a task.")
        words = re.sub(r"[^a-z0-9]+", "_", task.lower()).strip("_")[:60]
        return self.root / f"{words}-{hashlib.sha1(task.encode()).hexdigest()[:8]}.json"

    def get(self, task: str) -> TaskGraph | None:
        path = self.path(task)
        if not path.exists():
            return None
        graph = parse_graph(json.loads(path.read_text()))
        if graph.task != task_key(task):
            raise ValueError(f"{path} holds the graph of another task: {graph.task!r}.")
        return graph

    def put(self, graph: TaskGraph) -> pathlib.Path:
        return self._write(self.path(graph.task), graph.to_json())

    def tasks(self) -> list[str]:
        """The tasks that have a graph."""
        lessons = self.lessons_path()
        return [
            task_key(json.loads(path.read_text())["task"])
            for path in sorted(self.root.glob("*.json"))
            if path != lessons
        ]

    def lessons_path(self) -> pathlib.Path:
        return self.root / "lessons.json"

    def lessons(self) -> list[str]:
        path = self.lessons_path()
        return list(json.loads(path.read_text())["lessons"]) if path.exists() else []

    def put_lessons(self, lessons: list[str], *, from_task: str) -> None:
        cleaned = [" ".join(lesson.split()) for lesson in lessons if lesson.strip()]
        self._write(self.lessons_path(), {"lessons": cleaned, "updated": time.time(), "from_task": task_key(from_task)})

    def _write(self, path: pathlib.Path, record: dict) -> pathlib.Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_suffix(".tmp")
        staging.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
        staging.replace(path)
        return path


# =============================================================================
# Running a graph


@dataclasses.dataclass(frozen=True)
class Move:
    """What the graph does at a decision: run `step`, end the episode (`done`), or hand the decision to the planner
    model (`planner`); `reason` says why, for the trial's log."""

    kind: str
    reason: str
    step: Step | None = None


class GraphRunner:
    """One episode's walk through a task graph: each decision reads how the last step's loop ended (the rig's
    `previous_until_result`) and follows that step's edge."""

    def __init__(self, graph: TaskGraph) -> None:
        self.graph = graph
        self.current: Step | None = None
        self.visits: collections.Counter[str] = collections.Counter()

    def next(self, observation: dict[str, Any]) -> Move:
        """The move for a decision, given the rig's observation (its JSON state)."""
        if self.current is None:
            return self._go(self.graph.start, "the task starts here")
        result = observation.get("previous_until_result")
        reason = str(result.get("reason")) if isinstance(result, dict) else ""
        edge = LOOP_ENDS.get(reason)
        if edge is None:
            return self._go(self.current.id, f"its loop ended without a verdict ({reason or 'no loop result'})")
        if edge == "on_failure" and self.current.fail_if is None:
            raise ValueError(f"Step {self.current.id} has no failure question, but its loop ended on a failure check.")
        target = getattr(self.current, edge)
        return self._go(target, f"step {self.current.id} ended: {reason}")

    def resume(self, step_id: str) -> Move:
        """Take control back from the planner model at `step_id`."""
        self.graph.step(step_id)
        return self._go(step_id, "the planner handed control back")

    def _go(self, target: str, reason: str) -> Move:
        seen = []
        while target not in (DONE, PLANNER):
            step = self.graph.step(target)
            if self.visits[target] < step.max_visits:
                self.visits[target] += 1
                self.current = step
                return Move("step", reason, step)
            seen.append(target)
            reason += f"; step {target} already ran {step.max_visits} time(s), so it goes to {step.on_exhausted}"
            if step.on_exhausted in seen:
                return Move(DONE, reason + "; every step on that path is used up")
            target = step.on_exhausted
        return Move(target, reason)


def step_reply(step: Step, *, now_only: bool) -> dict[str, Any]:
    """A step as the broker's decision for the rig: a PolicyUntil command, as the planner's Tools would write it."""
    sent_next = None if now_only else step.next
    reply = {
        "now": step.now,
        "next": sent_next,
        "example_id": 0,
        "prompt": prompt_style.now_next_prompt(step.now, sent_next),
        "view": step.view,
        "until": step.until,
        "graph_step": step.id,
    }
    if now_only:
        reply["planned_next"] = step.next
    if step.fail_if is not None:
        reply["fail_if"] = step.fail_if
    return reply


def describe(graph: TaskGraph) -> str:
    """The graph as plain text, for the planner model when a step hands it a decision."""
    lines = [f"Task graph for: {graph.task}", f"Starts at {graph.start}."]
    lines.extend(
        f"- {step.id}: Now {step.now!r}" + (f", Next {step.next!r}" if step.next else "")
        + f"; until ({step.view}) {step.until!r} -> {step.on_yes}; at the chunk cap -> {step.on_limit}"
        + (f"; failure {step.fail_if!r} -> {step.on_failure}" if step.fail_if else "")
        + f"; after {step.max_visits} loop(s) -> {step.on_exhausted}"
        for step in graph.steps
    )  # fmt: skip
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Check a task graph file (the format in this module's docstring).")
    parser.add_argument("command", choices=("check",))
    parser.add_argument("path", type=pathlib.Path)
    args = parser.parse_args(argv)
    graph = parse_graph(json.loads(args.path.expanduser().read_text()))
    handoffs = handoff_steps(graph)
    print(f"OK: {len(graph.steps)} steps for {graph.task!r}, starting at {graph.start}"
          + (f"; steps handing decisions to the planner: {', '.join(handoffs)}" if handoffs else ""))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
