"""The rig client's line to the planner side: decisions, PolicyUntil loops, checks and settings.

The launcher serves the planner broker on a Unix socket it hands the client (`HARNESS_SOCKET`; over ssh it forwards
the socket). The client runs one request at a time: it executes a chunk, then observes, so every picture the planner or
a checker sees shows the arms after the previous chunk. A PolicyUntil command repeats its Now/Next text, one chunk per
request, until a checker says its milestone holds, its failure question turns yes, a chunk is rejected or cut short,
or the chunk cap is reached; the summary of the loop goes into the planner's next observation.
"""

import base64
import dataclasses
import io
import json
import os
import pathlib
import socket
import threading
import time
import uuid

import numpy as np
from PIL import Image

from apps.planner_harness import config as _config
from optimist_core import prompt_style

CAMERA_ROLES = _config.CAMERA_ROLES
# Added to what the planner and the checker are told when the client crops their views to the policy's.
CROPPED_NOTE = "Each camera's picture is cropped to the part of it the robot's policy sees."
# JPEG quality of every picture sent to the planner side.
JPEG_QUALITY = 92
ARM_PREFIXES = ("left arm: ", "right arm: ", "both arms: ")
# Checkers the rig client asks itself instead of through the planner socket (`planner.settings.RIG_CHECKERS`).
RIG_CHECKERS = ("liquid",)
LIQUID_MODEL = "d1.3-ultra"
LIQUID_LAYOUT = (
    "The image shows a two-armed robot now, from three cameras side by side: the top camera, then the left wrist "
    "camera, then the right wrist camera. The robot's left arm is on the left of the top camera image."
)
REQUEST_TIMEOUT_S = 420


class EpisodeFinishedError(RuntimeError):
    """The planner ended the episode (its Done tool)."""


class SupersededError(RuntimeError):
    """The operator acted (paused, ended the episode, changed the task) while a planner call was out."""


def socket_path() -> str:
    path = os.environ.get("HARNESS_SOCKET")
    if not path:
        raise RuntimeError("No planner socket: start the client through the launcher (HARNESS_SOCKET is unset).")
    return path


def decide(payload: dict) -> dict:
    """One request to the planner side; raises with its error text when it failed."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(REQUEST_TIMEOUT_S)
        connection.connect(socket_path())
        connection.sendall(json.dumps(payload, allow_nan=False).encode() + b"\n")
        with connection.makefile("rb") as stream:
            reply = json.loads(stream.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


def forward_settings(changes: dict) -> dict:
    """Change the planner side's settings (planner, checker, until, ...); {} reads them. Returns {settings, errors}."""
    return decide({"kind": "settings", "set": changes})


def jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def data_url(frame: np.ndarray, quality: int = 85) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg(frame, quality)).decode()


def policy_text_problems(now: str, next_step: str | None, tokenizer) -> list[str]:
    """The rig's last check of a Now/Next text before it reaches the policy. FLORA text gets `lint_now_next` (with the
    token budget when a tokenizer is given); Argus steps (led by their arm) get the newline and one-style rules."""
    steps = [step for step in (now, next_step) if step is not None]
    argus = [step.startswith(ARM_PREFIXES) for step in steps]
    if any(argus) and not all(argus):
        return ["Now and Next mix a FLORA sentence with an Argus step."]
    problems = [f"step has a newline: {step!r}" for step in steps if "\n" in step]
    if tokenizer is None:
        return problems
    if not any(argus):
        return problems + prompt_style.lint_now_next(now, next_step, tokenizer)
    text = prompt_style.now_next_prompt(now, next_step)
    return problems + prompt_style.lint_token_budget(text, (text,), tokenizer)


@dataclasses.dataclass(frozen=True)
class NowNextPlan:
    """The planner's answer for the frame at `observed_at_s`: the step under way and the one after it (None when Now
    is the task's last), which `prompt` writes as the one text the policy reads."""

    observed_at_s: float
    now: str
    next_step: str | None

    @classmethod
    def from_answer(cls, observed_at_s: float, answer: dict) -> "NowNextPlan":
        now, next_step = answer["now"], answer["next"]
        if not isinstance(now, str) or not (next_step is None or isinstance(next_step, str)):
            raise ValueError(f"The planner's answer has an invalid now or next: {answer!r}")
        return cls(observed_at_s, now.strip(), None if next_step is None else next_step.strip())

    @property
    def prompt(self) -> str:
        return prompt_style.now_next_prompt(self.now, self.next_step)


@dataclasses.dataclass
class UntilLoop:
    reply: dict
    completed: int = 0
    checks: list = dataclasses.field(default_factory=list)


class PlannerLink:
    """The planner as the client sees it: `observe` the current views, then run `current_plan().prompt`."""

    def __init__(self, out_dir: pathlib.Path, *, max_chunks: int, fail_checks: bool = True, tokenizer=None,
                 rig_checker: str | None = None, liquid_key_file: str | None = None) -> None:  # fmt: skip
        if max_chunks < 1:
            raise ValueError("The PolicyUntil chunk cap must be positive.")
        self.out_dir = pathlib.Path(out_dir)
        self.max_chunks = int(max_chunks)
        self.fail_checks = bool(fail_checks)
        self.tokenizer = tokenizer
        self.liquid_key_file = liquid_key_file
        self.rig_checker: str | None = None
        self.set_checker(rig_checker or "")
        # Whether the views the client passes are cropped to the policy's (the planner and the checker are told so).
        self.views_cropped = False
        # What the checker is told about the three pictures of a check: the rig's (the launcher's
        # HARNESS_CHECKER_LAYOUT), else the default.
        self.checker_layout = os.environ.get("HARNESS_CHECKER_LAYOUT") or _config.DEFAULT_CAMERA_DESCRIPTIONS["all"]
        self.lock = threading.Lock()
        # Every operator action bumps the generation, which voids a planner call made before it.
        self.generation = 0
        # How long the last `observe` spent on the checker (its until and failure checks, asked together) and on the
        # planner side's decision, in seconds (0 for a step it skipped).
        self.last_timing = {"checker_s": 0.0, "decide_s": 0.0}
        self.start_episode("")

    def start_episode(self, task: str) -> None:
        with self.lock:
            self.generation += 1
            self.task = task
            self.episode = uuid.uuid4().hex
            self.entries: list[dict] = []
            self.plan: NowNextPlan | None = None
            self.history_frame: tuple[float, np.ndarray] | None = None
            self.active: UntilLoop | None = None
            self.until_result: dict | None = None
            self.last_chunk: dict | None = None
            self.checks_asked = 0

    def set_task(self, task: str) -> None:
        """Switch the task mid-episode: the planner reads the new one at its next decision, and a loop stops."""
        with self.lock:
            self.generation += 1
            self.task = task
            if self.active is not None:
                self._finish("the operator changed the task")

    def set_checker(self, name: str) -> None:
        """Follow the planner side's checker setting: a rig checker (`RIG_CHECKERS`) is asked from here, any other
        through the planner socket."""
        self.rig_checker = name if name in RIG_CHECKERS else None

    def log(self) -> list[dict]:
        with self.lock:
            return list(self.entries)

    def record_frame(self, time_s: float, top_rgb: np.ndarray) -> None:
        """The overhead frame of an earlier moment, which the planner sees as previous_top."""
        self.history_frame = (time_s, top_rgb)

    def record_policy_view(self, frames: dict[str, np.ndarray], prompt: str) -> None:
        """Log what an end-to-end policy was shown for one request, its camera frames and its prompt, as the planner
        side logs a decision's views, so the console shows them; no planner is asked."""
        with self.lock:
            episode = self.episode
        images = {role: base64.b64encode(jpeg(frames[role], JPEG_QUALITY)).decode() for role in CAMERA_ROLES}
        decide({"kind": "policy_view", "episode": episode, "prompt": prompt, "images": images})

    def chunk_executed(self, executed_steps: int, planned_steps: int, problem: str | None = None) -> None:
        with self.lock:
            self.last_chunk = {"executed_steps": executed_steps, "planned_steps": planned_steps, "rejection": problem}

    def _finish(self, reason: str) -> None:
        # Caller holds the lock.
        active = self.active
        self.until_result = {
            "tool": "PolicyUntil", "prompt": active.reply["prompt"], "view": active.reply.get("view"),
            "until": active.reply["until"],
            "fail_if": active.reply.get("fail_if"), "reason": reason, "completed_chunks": active.completed,
            "max_chunks": self.max_chunks, "checks": list(active.checks),
        }  # fmt: skip
        self.entries.append({"until_result": self.until_result})
        self.active = None
        print(f"PolicyUntil stopped after {active.completed}/{self.max_chunks} chunks: {reason}", flush=True)

    def interrupt(self, reason: str) -> None:
        with self.lock:
            self.generation += 1
            if self.active is not None:
                self._finish(reason)

    def _ask_checker(self, question: str, frames_rgb, path: pathlib.Path, role: str, view: str | None) -> dict:
        """Ask the checker `question`. All three views go to the planner side (ShowChecks shows them), and the checker
        sees only `view` when the planner named one."""
        path.mkdir(parents=True, exist_ok=False)
        images = {}
        for camera, frame in zip(CAMERA_ROLES, frames_rgb, strict=True):
            picture = jpeg(frame, JPEG_QUALITY)
            (path / f"input_{camera}.jpg").write_bytes(picture)
            images[camera] = base64.b64encode(picture).decode()
        layout = self.checker_layout + (" " + CROPPED_NOTE if self.views_cropped else "")
        if self.rig_checker == "liquid":
            if view is not None:
                frames_rgb = [frames_rgb[CAMERA_ROLES.index(view)]]
            return self._ask_liquid(question, frames_rgb, path)
        request = {"kind": "verify", "state": layout, "question": question, "role": role, "images": images,
                   "cropped": self.views_cropped}  # fmt: skip
        if view is not None:
            request["view"] = view
        result = decide(request)
        (path / "reply.json").write_text(json.dumps(result))
        if result.get("answer") not in ("yes", "no", "uncertain"):
            raise ValueError(f"Invalid checker verdict: {result}")
        return {"answer": result["answer"], "model": result.get("model")}

    def _ask_liquid(self, question: str, frames_rgb, path: pathlib.Path) -> dict:
        """Liquid's answer (P(yes) over 0.5 is yes) about the cameras side by side at 360 px, with its request and
        transport written under `path`."""
        from optimist.policies import latent_prompt_controller as _controller

        strip = _controller.encode_frame(frames_rgb, tile_height=360)
        payload = _controller.liquid_gate_payload("", strip)
        payload["state"] = (
            LIQUID_LAYOUT if len(frames_rgb) == len(CAMERA_ROLES) else "The picture shows a two-armed robot now."
        )
        client = _controller.LiquidDecisions(api_key_file=os.path.expanduser(self.liquid_key_file or ""),
                                             model=LIQUID_MODEL, rate_limit_attempts=1)  # fmt: skip
        questions = {"milestone": {"type": "noul", "instructions": question}}
        (path / "request.json").write_text(json.dumps({"model": client.model, **payload, "questions": questions}))
        try:
            answer = client(payload, questions)["milestone"]["noul"]
        finally:
            (path / "transport.json").write_text(json.dumps(client.records))
        if type(answer) not in (float, int) or not 0 <= answer <= 1:
            raise ValueError(f"Invalid yes/no probability from Liquid: {answer!r}")
        verdict = "yes" if answer > 0.5 else "no" if answer < 0.5 else "uncertain"
        return {"answer": verdict, "p_yes": answer, "model": LIQUID_MODEL}

    def _check(self, active: UntilLoop, frames_rgb, time_s: float, episode: str) -> dict:
        """The until question and the failure question about the current views, asked at the same time."""
        with self.lock:
            self.checks_asked += 1
            number = self.checks_asked
        relative = pathlib.Path("until_checks") / episode / f"after_{number:04d}"
        check = {"chunk": active.completed, "executed_seconds": time_s, "artifacts": str(relative)}
        fail_if = active.reply.get("fail_if") if self.fail_checks else None
        view = active.reply.get("view")
        print(f"PolicyUntil checking {active.completed}/{self.max_chunks}: {active.reply['until']}"
              + (f" | failure: {fail_if}" if fail_if else ""), flush=True)  # fmt: skip
        started = time.monotonic()
        failure: dict = {}

        def ask_failure() -> None:
            try:
                failure.update(
                    self._ask_checker(fail_if, frames_rgb, self.out_dir / f"{relative}_failure", "failure", view)
                )
            except Exception as error:
                failure.update(error=f"{type(error).__name__}: {error}")

        failure_thread = threading.Thread(target=ask_failure, daemon=True) if fail_if else None
        if failure_thread is not None:
            failure_thread.start()
        try:
            check.update(self._ask_checker(active.reply["until"], frames_rgb, self.out_dir / relative, "until", view))
        except Exception as error:
            check.update(error=f"{type(error).__name__}: {error}")
        if failure_thread is not None:
            failure_thread.join(timeout=180)
            if failure_thread.is_alive():
                failure.setdefault("error", "failure check timed out")
            check["failure"] = {"question": fail_if, **failure}
        check["seconds"] = round(time.monotonic() - started, 3)
        print(f"PolicyUntil check: {json.dumps(check)}", flush=True)
        return check

    def _superseded(self, generation: int, cancel: threading.Event | None) -> bool:
        return generation != self.generation or (cancel is not None and cancel.is_set())

    def observe(self, time_s: float, frames_rgb, *, motion: str | None = None, arms=(), cancel=None) -> NowNextPlan:
        """Plan the next request from the current views (top, left wrist, right wrist). Raises EpisodeFinishedError when
        the planner ends the episode and SupersededError when the operator acted meanwhile."""
        with self.lock:
            self.plan = None
            generation, episode, task = self.generation, self.episode, self.task
            active, last_chunk = self.active, self.last_chunk
            if active is not None:
                if (
                    last_chunk is None
                    or last_chunk["rejection"]
                    or last_chunk["executed_steps"] < last_chunk["planned_steps"]
                ):
                    self._finish("chunk rejected or cut short" if last_chunk else "no chunk ran")
                else:
                    active.completed += 1
            active = self.active
        reply = None
        checker_s = decide_s = 0.0
        if active is not None:
            check = self._check(active, frames_rgb, time_s, episode)
            checker_s = check["seconds"]
            with self.lock:
                if self._superseded(generation, cancel):
                    raise SupersededError("The operator acted during the check.")
                active.checks.append(check)
                self.entries.append({"until_check": check})
                if check.get("failure", {}).get("answer") == "yes":
                    self._finish("failure check")
                elif "error" in check:
                    self._finish("checker error")
                elif check["answer"] != "no":
                    self._finish(check["answer"])
                elif active.completed >= self.max_chunks:
                    self._finish("chunk cap reached")
                else:
                    reply = active.reply
        if reply is None:
            with self.lock:
                last_result = self.until_result
            frames = dict(zip(CAMERA_ROLES, frames_rgb, strict=True))
            history = self.history_frame
            if history and history[0] < time_s:
                frames = {"previous_top": history[1], **frames}
            images = {role: base64.b64encode(jpeg(frame, JPEG_QUALITY)).decode() for role, frame in frames.items()}
            state = {"previous_rig_result": last_chunk, "previous_until_result": last_result,
                         "until_max_chunks": self.max_chunks, "executed_seconds": time_s, "motion": motion,
                         "arms": [dataclasses.asdict(a) if dataclasses.is_dataclass(a) else a for a in arms]}  # fmt: skip
            if self.views_cropped:
                state["views"] = CROPPED_NOTE
            decide_started = time.monotonic()
            reply = decide(
                {
                    "episode": episode,
                    "task": task,
                    "observation": json.dumps(state, default=float),
                    "images": images,
                    "cropped": self.views_cropped,
                }
            )
            decide_s = time.monotonic() - decide_started
        with self.lock:
            self.last_timing = {"checker_s": checker_s, "decide_s": decide_s}
            if self._superseded(generation, cancel):
                raise SupersededError("The operator acted while the planner decided.")
            if self.active is None:
                self.entries.append({"time_s": time_s, **reply})
            else:
                self.entries.append({"time_s": time_s, "tool": "PolicyUntil", "continued": self.active.completed,
                                         "prompt": reply["prompt"]})  # fmt: skip
            if reply.get("done"):
                raise EpisodeFinishedError("The planner ended the episode.")
            plan = NowNextPlan.from_answer(time_s, reply)
            problems = policy_text_problems(plan.now, plan.next_step, self.tokenizer)
            if problems or plan.prompt != reply["prompt"]:
                raise ValueError(f"The policy prompt failed the rig checks: {problems or 'prompt mismatch'}")
            if self.active is None:
                self.until_result = None
                if "until" in reply:
                    self.active = UntilLoop(reply)
            if self.active is not None:
                print(f"PolicyUntil requesting chunk {self.active.completed + 1}/{self.max_chunks}: {plan.prompt}",
                      flush=True)  # fmt: skip
            self.last_chunk = None
            self.plan = plan
            return plan

    def task_plan(self, time_s: float) -> NowNextPlan:
        """The plan of an end-to-end policy, which reads the episode's task as its one step ("Now: <task>."), as a
        policy trained on episode-level instructions saw it; no planner or checker runs."""
        with self.lock:
            plan = NowNextPlan(time_s, self.task.strip(), None)
            problems = policy_text_problems(plan.now, plan.next_step, self.tokenizer)
            if problems:
                raise ValueError(f"The task failed the rig's policy-prompt checks: {problems}")
            self.last_timing = {"checker_s": 0.0, "decide_s": 0.0}
            self.plan = plan
            return plan

    def current_plan(self) -> NowNextPlan | None:
        return self.plan
