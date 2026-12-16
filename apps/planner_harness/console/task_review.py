"""The console's Tasks page: every episode of a task across trials, its task graph, and how often the checker was right.

Episodes come from the rig computer (each trial's `episodes/episode_NNN/`: `episode.json`, `outcome.json`,
`grade.json` and the client's `planner_log.json`, which holds every decision and the checker's answer after every
chunk) joined with the planner side's trial directory (the planner's short note per decision, and the episode's id,
which names its checks' pictures under `until_checks/<episode id>/`).

Two background jobs run per task, one at a time:

- **bake**: a strong model writes the task's graph (`bake.py`) from the chosen episodes, or from the task alone.
- **grade checks**: the same model answers each until check's question again, at high effort, from all three camera
  pictures the checker's request saved, as a reference for the checker's answer. References are kept per check under
  the console's data directory and never asked twice. The accuracy table compares the two per graph step (the step the
  bake assigned each decision to), or per until question for a task without a graph.
"""

import base64
import collections
from collections.abc import Callable
import concurrent.futures
import json
import pathlib
import statistics
import tempfile
import threading
import time
import traceback
from typing import Any, Protocol

from apps.planner_harness.planner import bake as _bake
from apps.planner_harness.planner import providers as _providers
from apps.planner_harness.planner import task_graph as _task_graph

EPISODE_FILES = ("episode", "outcome", "grade", "planner_log")
CAMERAS = ("top", "left_wrist", "right_wrist")
REFERENCE_ANSWERS = ("yes", "no", "unclear")
REFERENCE_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": list(REFERENCE_ANSWERS)}},
    "required": ["answer"],
    "additionalProperties": False,
}
REFERENCE_EFFORT = "high"
# Reference answers asked at once: each is one CLI process of the model on this computer.
REFERENCE_WORKERS = 4
EPISODES_CACHE_S = 20.0
START_FRAMES = 2


def reference_prompt(question: str, view: str | None) -> str:
    shown = (
        "the checker was shown only the "
        + " and ".join(camera.replace("_", " ") for camera in _task_graph.VIEW_CAMERAS[view])
        + " camera picture(s); you see all three, so use them all"
        if view in _task_graph.VIEW_CAMERAS
        else "the checker was shown these pictures"
    )
    return (
        "You are grading a fast robot checker. A two-armed robot works at a table; the pictures are its cameras at one "
        "moment: [attached frame 1] the top camera (the robot's left arm on the picture's left), [attached frame 2] "
        "the left wrist camera and [attached frame 3] the right wrist camera, each wrist camera looking past its own "
        f"gripper's fingers. The checker was asked the question below about this moment ({shown}).\n\n"
        f"Question: {question}\n\nAnswer what is true now in the scene: yes or no. Answer unclear only when no "
        "picture shows enough to tell."
    )


class RigFileReader(Protocol):
    """How the page reads the rig computer's files (`sources.RigFiles`)."""

    def read(self, path: str) -> bytes: ...

    def episode_files(self, rollout: str, kinds: tuple[str, ...]) -> dict[int, dict[str, Any]]: ...


def _episode_id(run: str, index: int) -> str:
    return f"{run}/{index}"


class TaskReview:
    """The Tasks page's data and jobs for one rig (its trials in `runs_dir`, its rig files through `files`)."""

    def __init__(
        self,
        files: RigFileReader,
        runs_dir: pathlib.Path,
        host: str,
        graphs: _task_graph.GraphStore,
        references_dir: pathlib.Path,
        *,
        model: str,
        default_instructions: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._files = files
        self.runs_dir = pathlib.Path(runs_dir).expanduser()
        self.host = host
        self.graphs = graphs
        self.references_dir = pathlib.Path(references_dir).expanduser()
        self.model = model
        self.default_instructions = default_instructions
        self._clock = clock
        self._lock = threading.Lock()
        self._cache: tuple[float, list[dict[str, Any]]] | None = None
        self._jobs: dict[str, dict[str, Any]] = {}

    # ----------------------------------------------------------- episodes

    def _trials(self) -> list[tuple[str, dict[str, Any]]]:
        trials = []
        for path in sorted(self.runs_dir.glob("*/run.json")):
            info = json.loads(path.read_text())
            if info.get("mode") == "live" and info.get("rig_host") == self.host and info.get("rig_rollout"):
                trials.append((path.parent.name, info))
        return trials

    def episodes(self, *, fresh: bool = False) -> list[dict[str, Any]]:
        """Every episode of the rig's trials, oldest first (cached for EPISODES_CACHE_S)."""
        with self._lock:
            if not fresh and self._cache and self._clock() - self._cache[0] < EPISODES_CACHE_S:
                return self._cache[1]
        found = []
        for run, info in self._trials():
            found += self._trial_episodes(run, info)
        with self._lock:
            self._cache = (self._clock(), found)
        return found

    def _trial_episodes(self, run: str, info: dict[str, Any]) -> list[dict[str, Any]]:
        files = self._files.episode_files(info["rig_rollout"], EPISODE_FILES)
        planner_side = _planner_requests(self.runs_dir / run)
        episodes = []
        for index in sorted(files):
            record = files[index]
            if "episode" not in record:
                continue
            log = record.get("planner_log") or []
            uuid = _uuid_of(log) or (planner_side.order[index - 1] if index <= len(planner_side.order) else None)
            if uuid is not None and index <= len(planner_side.order) and planner_side.order[index - 1] != uuid:
                raise RuntimeError(
                    f"Trial {run} episode {index}: its checks name episode {uuid}, but the planner saw "
                    f"{planner_side.order[index - 1]} as episode {index}."
                )
            requests = planner_side.requests.get(uuid, []) if uuid else []
            grade = record.get("grade") or {}
            episodes.append({
                "id": _episode_id(run, index), "run": run, "index": index, "rollout": info["rig_rollout"],
                "task": _task_graph.task_key(grade.get("task") or record["episode"].get("task", "")),
                "outcome": grade.get("outcome") or (record.get("outcome") or {}).get("outcome") or "unlabelled",
                "stage": grade.get("stage_name"), "progress": grade.get("progress"),
                "settings": record["episode"].get("settings"), "instructions": info.get("instructions") or "",
                "planner": info.get("planner"), "graph": bool(info.get("graph")),
                "decisions": _decisions(log, requests),
                "start_request": requests[0]["request"] if requests else None,
            })  # fmt: skip
        return episodes

    def tasks(self) -> list[dict[str, Any]]:
        """Each task with episodes, newest first: its episode counts by outcome and whether it has a graph."""
        by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for episode in self.episodes():
            by_task[episode["task"]].append(episode)
        rows = []
        for task, episodes in by_task.items():
            graph = self.graphs.get(task)
            counts = collections.Counter(episode["outcome"] for episode in episodes)
            rows.append({"task": task, "episodes": len(episodes), "outcomes": dict(counts),
                         "graph": None if graph is None else graph.source["kind"],
                         "last": episodes[-1]["run"]})  # fmt: skip
        rows.extend(
            {"task": task, "episodes": 0, "outcomes": {}, "graph": "task_only", "last": ""}
            for task in self.graphs.tasks()
            if task not in by_task
        )
        return sorted(rows, key=lambda row: row["last"], reverse=True)

    # --------------------------------------------------------------- view

    def view(self, task: str) -> dict[str, Any]:
        task = _task_graph.task_key(task)
        episodes = [episode for episode in self.episodes() if episode["task"] == task]
        graph = self.graphs.get(task)
        references = self._references(episodes)
        assigned = graph.decision_steps if graph else {}
        for episode in episodes:
            steps = assigned.get(episode["id"])
            for number, decision in enumerate(episode["decisions"]):
                decision["step"] = steps[number] if steps and number < len(steps) else None
                for check in decision.get("checks_detail", []):
                    check["reference"] = references.get(f"{episode['run']}/{check['artifacts']}")
        with self._lock:
            job = dict(self._jobs.get(task) or {}) or None
        elapsed = [r["elapsed_s"] for r in references.values() if r.get("elapsed_s")]
        return {
            "task": task,
            "episodes": episodes,
            "graph": None
            if graph is None
            else {
                **graph.to_json(),
                "path": str(self.graphs.path(task)),
                "handoffs": _task_graph.handoff_steps(graph),
            },
            "accuracy": accuracy(episodes, by_step=graph is not None),
            "checks": sum(len(d.get("checks_detail", [])) for e in episodes for d in e["decisions"]),
            "graded": sum(
                1 for e in episodes for d in e["decisions"] for c in d.get("checks_detail", []) if c.get("reference")
            ),
            "seconds_per_reference": round(statistics.median(elapsed), 1) if elapsed else None,
            "reference_workers": REFERENCE_WORKERS,
            "lessons": self.graphs.lessons(),
            "job": job,
            "change_prompt": _bake.change_request_prompt(str(self.graphs.path(task)), self.host, task),
            "model": self.model,
        }

    # ---------------------------------------------------------------- jobs

    def _start_job(self, task: str, kind: str, work: Callable[[dict[str, Any]], str]) -> str:
        with self._lock:
            running = self._jobs.get(task)
            if running and running["state"] == "running":
                raise RuntimeError(f"A {running['kind']} job is already running for this task.")
            job = {"kind": kind, "state": "running", "message": "Starting…", "started": self._clock(), "done": 0,
                   "total": 0}  # fmt: skip
            self._jobs[task] = job

        def run() -> None:
            try:
                message = work(job)
                state = "done"
            except Exception as error:
                message, state = f"{type(error).__name__}: {error}", "failed"
                traceback.print_exc()
            with self._lock:
                job.update(state=state, message=message, finished=self._clock())
                self._cache = None

        threading.Thread(target=run, name=f"task-{kind}", daemon=True).start()
        return f"Started: {kind}"

    def start_bake(self, task: str, source: str, episode_ids: list[str]) -> str:
        """Bake `task`'s graph from the episodes named by id (source "rollouts"), or from the task alone ("task_only")."""
        task = _task_graph.task_key(task)
        if source not in _task_graph.SOURCES:
            raise ValueError(f"Bake from one of {', '.join(_task_graph.SOURCES)}.")
        chosen = []
        if source == "rollouts":
            by_id = {episode["id"]: episode for episode in self.episodes(fresh=True) if episode["task"] == task}
            missing = [episode_id for episode_id in episode_ids if episode_id not in by_id]
            if missing or not episode_ids:
                raise ValueError(f"Pick episodes of this task to bake from (not found: {missing}).")
            chosen = [by_id[episode_id] for episode_id in episode_ids]
        instructions = "\n".join(dict.fromkeys(e["instructions"] for e in chosen if e["instructions"]))
        instructions = instructions if chosen else self.default_instructions

        def work(job: dict[str, Any]) -> str:
            job["message"] = (f"{self.model} is writing the graph from {len(chosen)} episodes" if chosen
                              else f"{self.model} is writing the graph from the task alone")  # fmt: skip
            with tempfile.TemporaryDirectory() as tmp:
                frames = self._start_frames(chosen, pathlib.Path(tmp))
                graph, lessons = _bake.bake(
                    task, [_bake_episode(episode) for episode in chosen], model=self.model, effort="high",
                    lessons=self.graphs.lessons(), instructions=instructions, start_frames=frames,
                )  # fmt: skip
            self.graphs.put(graph)
            if chosen:
                self.graphs.put_lessons(lessons, from_task=task)
            return f"Baked {len(graph.steps)} steps" + (f" and {len(lessons)} lessons" if chosen else "")

        return self._start_job(task, "bake", work)

    def _start_frames(self, episodes: list[dict[str, Any]], into: pathlib.Path) -> tuple[pathlib.Path, ...]:
        """The top camera at the start of up to START_FRAMES episodes (successes first), from the planner's requests."""
        frames = []
        ordered = sorted(episodes, key=lambda e: e["outcome"] != "success")
        for episode in ordered:
            if len(frames) == START_FRAMES or episode["start_request"] is None:
                continue
            path = self.runs_dir / episode["run"] / f"request-{episode['start_request']:04d}" / "observation.json"
            top = json.loads(path.read_text())["images"].get("top")
            if top is None:
                continue
            frames.append(into / f"start_{len(frames) + 1}.jpg")
            frames[-1].write_bytes(base64.b64decode(top))
        return tuple(frames)

    def start_references(self, task: str, limit: int | None) -> str:
        """Ask the reference model about the task's ungraded until checks: all of them, or `limit` spread evenly."""
        task = _task_graph.task_key(task)
        episodes = [episode for episode in self.episodes(fresh=True) if episode["task"] == task]
        known = self._references(episodes)
        pending = [
            (episode, decision, check)
            for episode in episodes
            for decision in episode["decisions"]
            for check in decision.get("checks_detail", [])
            if f"{episode['run']}/{check['artifacts']}" not in known
        ]
        if not pending:
            raise ValueError("Every until check of this task already has a reference answer.")
        if limit is not None and limit < len(pending):
            pending = [pending[round(i * (len(pending) - 1) / max(limit - 1, 1))] for i in range(limit)]

        def work(job: dict[str, Any]) -> str:
            job.update(total=len(pending), message=f"{self.model} is answering {len(pending)} checks")
            failures = []

            def one(item: tuple[dict, dict, dict]) -> None:
                episode, decision, check = item
                try:
                    self._reference(episode, decision, check)
                except Exception as error:
                    failures.append(f"{check['artifacts']}: {error}")
                with self._lock:
                    job["done"] += 1

            with concurrent.futures.ThreadPoolExecutor(REFERENCE_WORKERS) as pool:
                list(pool.map(one, pending))
            if failures:
                raise RuntimeError(f"{len(failures)} of {len(pending)} references failed; first: {failures[0]}")
            return f"Graded {len(pending)} checks"

        return self._start_job(task, "grade checks", work)

    def _reference_path(self, run: str, artifacts: str) -> pathlib.Path:
        return self.references_dir / run / f"{artifacts}.json"

    def _references(self, episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        found = {}
        for run in {episode["run"] for episode in episodes}:
            for path in (self.references_dir / run).glob("until_checks/*/*.json"):
                found[f"{run}/{path.relative_to(self.references_dir / run).with_suffix('')}"] = json.loads(
                    path.read_text()
                )
        return found

    def _reference(self, episode: dict[str, Any], decision: dict[str, Any], check: dict[str, Any]) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pictures = []
            for camera in CAMERAS:
                pictures.append(pathlib.Path(tmp) / f"{camera}.jpg")
                pictures[-1].write_bytes(
                    self._files.read(f"{episode['rollout']}/{check['artifacts']}/input_{camera}.jpg")
                )
            started = time.monotonic()
            reply = _providers.ask(self.model, reference_prompt(decision["until"], decision.get("view")),
                                   REFERENCE_SCHEMA, pictures, effort=REFERENCE_EFFORT, role="reference")  # fmt: skip
        if reply.get("answer") not in REFERENCE_ANSWERS:
            raise ValueError(f"Invalid reference answer: {reply}")
        record = {"answer": reply["answer"], "question": decision["until"], "view": decision.get("view"),
                  "checker_answer": check["answer"], "model": self.model, "effort": REFERENCE_EFFORT,
                  "elapsed_s": round(time.monotonic() - started, 2), "at": time.time()}  # fmt: skip
        path = self._reference_path(episode["run"], check["artifacts"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1))


# =============================================================================
# Reading the trial files


class _PlannerSide:
    """A trial's planner-side record: its episodes in the order they started, and each episode's decision requests
    ({request, prompt, done, note}) in order."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.requests: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)


def _planner_requests(run_dir: pathlib.Path) -> _PlannerSide:
    side = _PlannerSide()
    events = run_dir / "events.jsonl"
    if not events.exists():
        return side
    for line in events.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line being written
        if event.get("event") != "observation":
            continue
        episode = event["episode"]
        if episode not in side.order:
            side.order.append(episode)
        request_dir = run_dir / f"request-{int(event['request']):04d}"
        decision = _read(request_dir / "decision.json") or {}
        if "error" in decision or not decision:
            continue
        notes = [
            (turn / "thinking.txt").read_text(errors="replace").strip()
            for turn in sorted(request_dir.glob("*-[0-9][0-9]"))
            if (turn / "thinking.txt").exists() and (_read(turn / "status.json") or {}).get("role") == "planner"
        ]
        side.requests[episode].append({"request": int(event["request"]), "prompt": decision.get("prompt"),
                                       "done": bool(decision.get("done")), "note": "\n".join(n for n in notes if n)})  # fmt: skip
    return side


def _read(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _uuid_of(log: list[dict[str, Any]]) -> str | None:
    """The episode id its checks' pictures are filed under (`until_checks/<id>/after_NNNN`), if any check ran."""
    for entry in log:
        artifacts = (entry.get("until_check") or {}).get("artifacts")
        if artifacts:
            return pathlib.PurePosixPath(artifacts).parts[1]
    return None


def _decisions(log: list[dict[str, Any]], requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An episode's decisions from the client's planner log, each with its loop's checks and end, and the planner's
    note from the planner side's matching request (matched in order by prompt)."""
    decisions: list[dict[str, Any]] = []
    pending = list(requests)
    for entry in log:
        if "until_check" in entry and decisions:
            check = entry["until_check"]
            decisions[-1]["checks_detail"].append({"chunk": check.get("chunk"), "artifacts": check.get("artifacts"),
                                                   "answer": check.get("answer") or "error"})  # fmt: skip
        elif "until_result" in entry and decisions:
            decisions[-1]["ended"] = entry["until_result"].get("reason")
        elif "now" in entry or entry.get("done"):
            decision = {
                "now": entry.get("now"), "next": entry.get("planned_next") or entry.get("next"),
                "view": entry.get("view"), "until": entry.get("until"), "fail_if": entry.get("fail_if"),
                "done": bool(entry.get("done")), "graph_step": entry.get("graph_step"), "checks_detail": [],
                "ended": None, "note": None,
            }  # fmt: skip
            match = next((r for r in pending if r["done"] == decision["done"] and
                          (decision["done"] or r["prompt"] == entry.get("prompt"))), None)  # fmt: skip
            if match is not None:
                pending = pending[pending.index(match) + 1 :]
                decision["note"] = match["note"] or None
            decisions.append(decision)
    for decision in decisions:
        decision["checks_detail"] = [c for c in decision["checks_detail"] if c["artifacts"]]
    return decisions


def _bake_episode(episode: dict[str, Any]) -> dict[str, Any]:
    """An episode as `bake.episode_digest` reads it."""
    return {
        "id": episode["id"], "outcome": episode["outcome"], "stage": episode["stage"], "progress": episode["progress"],
        "decisions": [
            {"done": True} if decision["done"] else {
                **{key: decision[key] for key in ("now", "next", "view", "until", "fail_if", "ended", "note")},
                "checks": [check["answer"] for check in decision["checks_detail"]],
            }
            for decision in episode["decisions"]
        ],
    }  # fmt: skip


NO_STEP = "(decisions the graph has no step for)"


def accuracy(episodes: list[dict[str, Any]], *, by_step: bool) -> list[dict[str, Any]]:
    """The checker against the reference answers, per graph step (`by_step`, with one more row for the decisions the
    graph has no step for) or per until question: checks, how many have a reference, agreements, early yeses (the
    checker said yes, the reference no: the robot moved on too soon), missed yeses (no where the reference says yes:
    chunks wasted up to the cap), and unclear ones."""
    rows: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        for decision in episode["decisions"]:
            if not decision.get("until"):
                continue
            key = (decision.get("step") or NO_STEP) if by_step else decision["until"]
            row = rows.setdefault(key, {"group": key, "by_step": bool(decision.get("step")),
                                        "example_question": decision["until"], "views": collections.Counter(),
                                        "loops": 0, "loops_yes": 0, "loops_cap": 0, "checks": 0, "graded": 0,
                                        "agree": 0, "early_yes": 0, "missed_yes": 0, "unclear": 0,
                                        "checker_uncertain": 0})  # fmt: skip
            row["loops"] += 1
            row["loops_yes"] += decision.get("ended") == "yes"
            row["loops_cap"] += decision.get("ended") == "chunk cap reached"
            row["views"][decision.get("view") or "?"] += 1
            for check in decision["checks_detail"]:
                row["checks"] += 1
                row["checker_uncertain"] += check["answer"] not in ("yes", "no")
                reference = (check.get("reference") or {}).get("answer")
                if reference is None:
                    continue
                row["graded"] += 1
                if reference == "unclear" or check["answer"] not in ("yes", "no"):
                    row["unclear"] += 1
                elif reference == check["answer"]:
                    row["agree"] += 1
                elif check["answer"] == "yes":
                    row["early_yes"] += 1
                else:
                    row["missed_yes"] += 1
    return [{**row, "views": dict(row["views"])} for row in rows.values()]
