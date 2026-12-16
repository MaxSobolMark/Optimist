"""Progress grades for episodes: per-task rubrics of ordered stages, and the grade the console stores per episode.

A rubric is a task's stages in the order an episode reaches them, each with the cumulative progress an episode earns by
reaching it (above 0, at most 1, increasing along the stages). Grading an episode picks the furthest stage it reached
(or none, progress 0) together with a success, failure or unlabelled outcome.

The console keeps rubrics by task text in `rubrics.json` in its data directory. Each grade goes to `grade.json` in the
episode's directory on the rig computer (next to the client's `episode.json` and `outcome.json`), with the stages it
was graded against, so the grade keeps its meaning when the task's rubric changes later.
"""

from collections.abc import Sequence
import dataclasses
import json
import pathlib
import statistics
import time
from typing import Any

OUTCOMES = ("success", "failure", "unlabelled")


@dataclasses.dataclass(frozen=True)
class Stage:
    """One stage of a rubric: what the episode did, and the cumulative progress reaching it earns."""

    name: str
    progress: float


def parse_stages(raw: Any) -> tuple[Stage, ...]:
    """A rubric from its JSON form (a list of `{"name", "progress"}`); raises ValueError for one that cannot grade."""
    if not isinstance(raw, list):
        raise ValueError("A rubric is a list of stages.")
    stages = []
    for position, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Stage {position} is not a name and a progress.")
        name = " ".join(str(entry.get("name", "")).split())
        if not name:
            raise ValueError(f"Stage {position} has no name.")
        try:
            progress = float(entry["progress"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Stage {position} ({name}) needs a progress between 0 and 1.") from error
        if not 0 < progress <= 1:
            raise ValueError(f"Stage {position} ({name}): progress {progress:g} is not above 0 and at most 1.")
        if stages and progress <= stages[-1].progress:
            raise ValueError(
                f"Stage {position} ({name}): progress {progress:g} must be above the previous stage's "
                f"{stages[-1].progress:g}, since each stage includes the ones before it."
            )
        stages.append(Stage(name, progress))
    if len({stage.name for stage in stages}) != len(stages):
        raise ValueError("Two stages have the same name.")
    return tuple(stages)


def task_key(task: str) -> str:
    """A task's text as rubrics are filed under it: the same words with single spaces."""
    return " ".join(task.split())


def stages_json(stages: Sequence[Stage]) -> list[dict[str, Any]]:
    return [dataclasses.asdict(stage) for stage in stages]


class RubricStore:
    """The console's rubrics, by task text, in one JSON file."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = pathlib.Path(path).expanduser()

    def all(self) -> dict[str, list[dict[str, Any]]]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text())

    def get(self, task: str) -> tuple[Stage, ...] | None:
        raw = self.all().get(task_key(task))
        return None if raw is None else parse_stages(raw)

    def put(self, task: str, stages: Sequence[Stage]) -> None:
        """Save a task's rubric; no stages removes it."""
        task = task_key(task)
        if not task:
            raise ValueError("Set a task before writing its rubric.")
        rubrics = self.all()
        if stages:
            rubrics[task] = stages_json(stages)
        else:
            rubrics.pop(task, None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        staging = self.path.with_suffix(".tmp")
        staging.write_text(json.dumps(rubrics, indent=1))
        staging.replace(self.path)


def grade_record(
    *, task: str, stages: Sequence[Stage], stage: int | None, outcome: str, settings: dict[str, Any]
) -> dict[str, Any]:
    """An episode's `grade.json`: `stage` is the index of the furthest stage reached in `stages`, or None for none."""
    if not stages:
        raise ValueError(f"The task has no rubric to grade against: {task!r}.")
    if stage is not None and not 0 <= stage < len(stages):
        raise ValueError(f"Stage {stage} is not one of the rubric's {len(stages)} stages.")
    if outcome not in OUTCOMES:
        raise ValueError(f"The outcome is one of {', '.join(OUTCOMES)}.")
    return {
        "task": task_key(task),
        "rubric": stages_json(stages),
        "stage": stage,
        "stage_name": None if stage is None else stages[stage].name,
        "progress": 0.0 if stage is None else stages[stage].progress,
        "outcome": outcome,
        "settings": settings,
        "graded_at": time.time(),
    }


def settings_label(settings: dict[str, Any] | None) -> str:
    """How an episode's settings read in the summary: the planner side, then the rig side (server, best of N, ...)."""
    if not settings:
        return "settings not recorded"
    planner = settings.get("planner")
    planner_side = f"{planner} ({settings.get('effort') or 'default effort'})" if planner else ""
    return " · ".join(part for part in (planner_side, settings.get("rig") or "") if part) or "settings not recorded"


def summarize(episodes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean progress and success count per task and settings, over the graded episodes."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for episode in episodes:
        grade = episode.get("grade")
        if grade is not None:
            groups.setdefault((grade["task"], settings_label(grade.get("settings"))), []).append(grade)
    return [
        {
            "task": task,
            "settings": label,
            "graded": len(grades),
            "mean_progress": statistics.fmean(grade["progress"] for grade in grades),
            "successes": sum(grade["outcome"] == "success" for grade in grades),
            "labelled": sum(grade["outcome"] != "unlabelled" for grade in grades),
        }
        for (task, label), grades in groups.items()
    ]
