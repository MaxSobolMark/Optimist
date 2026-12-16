"""The planner side of a trial: a Unix-socket server that answers the rig client's requests, one JSON line each.

Requests (one JSON object per connection, reply one JSON line; any failure replies {"error": "..."}):

- an observation, {episode, task, observation (JSON text), images {role: base64 JPEG}}: the planner's decision,
  {now, next, prompt, example_id[, until, fail_if]} or {done: true};
- {kind: "verify", images {camera: base64 JPEG}, question, state, role[, view]}: the checker's {answer:
  yes|no|uncertain, model}. When the planner named a camera for its PolicyUntil (`view`), the checker sees only that
  camera's picture, described by the rig's `camera_descriptions`;
- {kind: "settings", set: {name: value}}: change the planner's settings between requests, {settings, errors};
- {kind: "rig_info", policy_crops: {role: [left, top, width, height]} or null, policy_tiles: {role: [height, width]}
  or null, policy_source_frame_size: [height, width] or null}: where the policy's camera crops are, the tile each
  camera is resized to and the size frames are reduced to first, recorded in run.json so the console can show each
  camera as the policy is given it, {ok: true}.

Requests are served concurrently: the rig asks its until and failure checks at the same time.
"""

import base64
import io
import json
import pathlib
import socketserver
import threading
import traceback

import numpy as np
from PIL import Image

from apps.planner_harness.planner import agent
from apps.planner_harness.planner import guide
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import settings as _settings
from apps.planner_harness.planner import task_graph
from apps.planner_harness.planner import trial_log

# Setting names the older rig clients forward (their `set NAME VALUE` lines) -> the Settings field they change.
LEGACY_SETTING_NAMES = {
    "model": "planner",
    "effort": "planner_effort",
    "verifier": "checker",
    "vmodel": "checker",
    "failcheck": "fail_check",
    "showchecks": "show_checks",
    "nowonly": "now_only",
}
# Settings that belong to the rig client; the broker records them in run.json for the console and changes nothing.
RIG_SETTINGS = ("server", "task", "chunks", "n", "seed")


def check(request: dict, view: str | None = None) -> dict:
    """The checker's answer to {images {camera: base64 JPEG}, question, state (layout sentence)}. With `view` (the
    camera the planner chose) the checker sees that camera's picture alone; otherwise each camera is its own picture, so
    none is scaled down to fit a composite, and a checker that takes fewer pictures gets them side by side."""
    checker = _settings.current().checker
    if view is not None:
        pictures = {camera: base64.b64decode(request["images"][camera]) for camera in task_graph.VIEW_CAMERAS[view]}
        return providers.yes_no(checker, guide.rig().camera_descriptions[view], pictures, request["question"])
    layout = request["state"]
    views = {camera: base64.b64decode(data) for camera, data in request["images"].items()}
    if len(views) > providers.get(checker).max_images:
        frames = [np.asarray(Image.open(io.BytesIO(data)).convert("RGB")) for data in views.values()]
        names = ", then ".join(f"the {camera.replace('_', ' ')} camera" for camera in views)
        composite = agent.jpeg(agent.side_by_side(frames))
        return providers.yes_no(checker, f"{layout} The picture shows them side by side: {names}.", composite,
                                request["question"])  # fmt: skip
    return providers.yes_no(checker, layout, views, request["question"])


class TrialState:
    """What the broker keeps across the requests of one trial."""

    def __init__(self, run_dir: pathlib.Path, graphs: task_graph.GraphStore | None = None) -> None:
        self.run_dir = run_dir
        # The task graphs a trial with the graph setting runs from, the current episode's walk through its task's
        # graph, and whether the graph has handed the decisions to the planner model (until it calls ResumeGraph).
        self.graphs = graphs
        self.graph_runner: task_graph.GraphRunner | None = None
        self.graph_handoff = False
        self.lock = threading.Lock()
        self.requests = 0
        self.episode: str | None = None
        self.planner: agent.Planner | None = None
        self.rebuild = False
        # The previous decision, as text the next decision reads.
        self.last = ""
        # The checker requests since the last decision (the loop that just ran), for ShowChecks.
        self.loop_checks: list[dict] = []
        self.examples: dict = {}

    def write_run_info(self, **changes) -> None:
        path = self.run_dir / "run.json"
        info = json.loads(path.read_text()) if path.exists() else {}
        info.update(changes)
        trial_log.save_json(path, info)


def settings_record(settings: _settings.Settings) -> dict:
    return {**dict(vars(settings).items()), "settings_label": settings.label()}


def apply_settings(state: TrialState, changes: dict) -> dict:
    """Change the planner's settings between two requests. A change to what the planner is (its model or tools) gives
    it a fresh transcript at the next decision; the previous decision still reaches it as text."""
    planner_changes, rig_changes = {}, {}
    for key, value in changes.items():
        if key in RIG_SETTINGS:
            rig_changes[key] = value
        elif key in ("planner", "checker") and value in ("on", "off"):
            return {"settings": _settings.current().label(), "errors": [f"{key} takes a model name"]}
        else:
            planner_changes[LEGACY_SETTING_NAMES.get(key, key)] = value
    try:
        new, rebuild = _settings.update(planner_changes, providers.catalog())
    except (ValueError, TypeError) as error:
        return {"settings": _settings.current().label(), "errors": [str(error)]}
    if rebuild:
        state.rebuild = True
    rig_record = {f"rig_{key}": value for key, value in rig_changes.items()}
    if "task" in rig_changes:
        rig_record["instruction"] = rig_changes["task"]
    state.write_run_info(**settings_record(new), **rig_record)
    return {"settings": new.label(), "errors": []}


class Handler(socketserver.StreamRequestHandler):
    server: "BrokerServer"

    def handle(self) -> None:
        state = self.server.state
        with state.lock:
            state.requests += 1
            log = trial_log.RequestLog(state.run_dir, state.requests)
        token = trial_log.current_request.set(log)
        try:
            raw = self.rfile.readline(32 * 1024 * 1024)
            (log.path / "observation.json").write_bytes(raw)
            request = json.loads(raw)
            answer = self._answer(state, log, request)
        except Exception as error:
            answer = {"error": f"{type(error).__name__}: {error}"}
            log.record("request_error", answer["error"], traceback=traceback.format_exc())
        finally:
            trial_log.current_request.reset(token)
        trial_log.save_json(log.path / "decision.json", answer)
        self.wfile.write(json.dumps(answer).encode() + b"\n")

    @staticmethod
    def _answer(state: TrialState, log: trial_log.RequestLog, request: dict) -> dict:
        kind = request.get("kind")
        if kind == "verify":
            role = request.get("role", "until")
            view = request.get("view")
            with state.lock:
                state.loop_checks.append(
                    {"images": request["images"], "question": request["question"], "role": role, "view": view}
                )
            answer = check(request, view)
            if view is not None:
                answer["view"] = view
            seen = f", {view.replace('_', ' ')} camera" if view else ""
            log.record(
                "until_verdict", f"{answer['model']} answered {answer['answer']} ({role}{seen})", role=role, **answer
            )
            return answer
        if kind == "settings":
            with state.lock:
                answer = apply_settings(state, request.get("set") or {})
            refused = f" (refused: {'; '.join(answer['errors'])})" if answer["errors"] else ""
            log.record("settings", "Settings: " + answer["settings"] + refused, **answer)
            return answer
        if kind == "policy_view":
            # An end-to-end policy's request (Dream-1): its views and prompt, logged as a decision's are, with no
            # planner asked.
            log.record("observation", f"Reviewing {', '.join(request['images'])} for {request['prompt']}",
                       episode=request["episode"])  # fmt: skip
            log.record("policy_prompt", f"Policy prompt: {request['prompt']}", prompt=request["prompt"])
            return {"ok": True}
        if kind == "rig_info":
            with state.lock:
                state.write_run_info(
                    **{key: request.get(key) for key in ("policy_crops", "policy_tiles", "policy_source_frame_size")}
                )
            return {"ok": True}
        if kind is not None:
            raise ValueError(f"Unknown request kind {kind!r}.")
        log.record(
            "observation", f"Reviewing {', '.join(request['images'])} for {request['task']}", episode=request["episode"]
        )
        with state.lock:
            graph_mode = _settings.current().graph
            if state.episode != request["episode"] or state.planner is None or state.rebuild:
                if state.episode != request["episode"]:
                    state.last, state.loop_checks = "", []
                    state.episode = request["episode"]
                    state.graph_runner, state.graph_handoff = None, False
                state.planner, state.rebuild = agent.Planner(), False
            if graph_mode and state.graph_runner is None:
                state.graph_runner = task_graph.GraphRunner(_episode_graph(state, request["task"]))
            checks, state.loop_checks = state.loop_checks, []
            planner, previous = state.planner, state.last
        if graph_mode:
            answer = _graph_decision(state, planner, request, previous, checks)
        else:
            answer = agent.decide(planner, request, previous, state.examples, checks=checks)
        with state.lock:
            state.last = f"Previous decision: {answer.get('prompt', 'Done')}. Use the current views and rig result."
        return answer


def _episode_graph(state: TrialState, task: str) -> task_graph.TaskGraph:
    if state.graphs is None:
        raise RuntimeError("The task graph setting is on, but this trial has no task graphs to read.")
    graph = state.graphs.get(task)
    if graph is None:
        raise ValueError(f"No task graph for {task!r}: bake one on the console's Tasks page, or turn the setting off.")
    return graph


def _graph_decision(state: TrialState, planner: agent.Planner, request: dict, previous: str, checks: list) -> dict:
    """A decision in a task-graph trial: the graph's next step, or the planner model's while a step's edge has handed
    it the decisions (until it calls ResumeGraph)."""
    runner = state.graph_runner
    assert runner is not None
    if not state.graph_handoff:
        move = runner.next(json.loads(request["observation"]))
        if move.kind != task_graph.PLANNER:
            return _graph_move(move)
        state.graph_handoff = True
        trial_log.report("graph_handoff", f"The task graph hands this decision to the planner: {move.reason}.")
        previous = (
            f"The task graph that runs this episode handed you the decision: {move.reason}. Command the robot until "
            "the scene matches what one of its steps expects, then call ResumeGraph with that step's id.\n"
            + task_graph.describe(runner.graph)
            + ("\n" + previous if previous else "")
        )
    answer = agent.decide(planner, request, previous, state.examples, checks=checks)
    if "resume" not in answer:
        return answer
    state.graph_handoff = False
    return {**_graph_move(runner.resume(answer["resume"])), "trace": answer["trace"]}


def _graph_move(move: task_graph.Move) -> dict:
    """A graph move as the rig's decision, reported in the trial's events the way the planner's tools report theirs."""
    if move.kind == task_graph.DONE:
        trial_log.report("done", f"The task graph ended the episode: {move.reason}.", graph=True)
        return {"done": True}
    step = move.step
    assert step is not None
    reply = task_graph.step_reply(step, now_only=_settings.current().now_only)
    arguments = {key: reply[key] for key in ("now", "next", "example_id", "view", "until")}
    arguments["next"] = step.next or ""
    if step.fail_if is not None:
        arguments["fail_if"] = step.fail_if
    trial_log.report("tool_call", f"The task graph runs step {step.id} ({move.reason}).", tool="PolicyUntil",
                     arguments=arguments, graph_step=step.id)  # fmt: skip
    trial_log.report("until_question", f"Requested the same command until ({step.view.replace('_', ' ')} camera): "
                     f"{step.until}", view=step.view, fail_if=step.fail_if)  # fmt: skip
    trial_log.report("policy_prompt", f"Task graph step {step.id}\n  Now   {step.now}\n  Next  "
                     f"{step.next or '(final subtask)'}", example=None, prompt=reply["prompt"])  # fmt: skip
    return {**reply, "trace": [{"tool": "PolicyUntil", "arguments": arguments, "graph_step": step.id,
                                "result": move.reason}]}  # fmt: skip


class BrokerServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, socket_path: str, state: TrialState) -> None:
        self.state = state
        super().__init__(socket_path, Handler)
