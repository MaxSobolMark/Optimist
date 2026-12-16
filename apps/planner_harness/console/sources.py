"""The console's two halves: watching trials (`RunWatch`) and driving one (`Session`).

`RunWatch` reads the launcher's trial directories (`run.json`, `events.jsonl`, `request-NNNN/` with each request's
pictures and model turns) and, through `RigFiles`, the rig client's archived imagined futures; nothing it does writes
anywhere. `Session` runs the launcher as a child process for the page, typing the client's console lines for it.
"""

import base64
import collections
from collections.abc import Callable
import contextlib
import dataclasses
import datetime as dt
import inspect
import io
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import IO, Any

import numpy as np

from apps.planner_harness import aspire_skills as _skills
from apps.planner_harness import config as _config
from apps.planner_harness import launcher as _launcher
from apps.planner_harness.console import grading as _grading
from apps.planner_harness.console import replay as _replay
from apps.planner_harness.console import task_review as _task_review
from apps.planner_harness.console import uploads as _uploads
from apps.planner_harness.planner import guide as _guide
from apps.planner_harness.planner import providers as _providers
from apps.planner_harness.planner import settings as _settings
from apps.planner_harness.planner import trial_log
from apps.planner_harness.preflight import record as _record
from apps.planner_harness.rig_client import recording as _recording

# =============================================================================
# Watching trials


def _video_frames(path: str, indexes: list[int]) -> dict[int, np.ndarray]:
    """Read only the requested RGB frames. Also sent to the rig over SSH, so keep imports self-contained."""
    import cv2

    video = cv2.VideoCapture(path)
    frames = {}
    try:
        if not video.isOpened():
            return frames
        position = 0
        for index in indexes:
            if index - position > 60:
                if not video.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError("Could not seek to the recorded frame.")
                position = index
            while position <= index:
                if video.get(cv2.CAP_PROP_POS_FRAMES) != position:
                    raise ValueError("Could not verify the recorded video position.")
                if not video.grab():
                    return frames
                position += 1
            ok, frame = video.retrieve()
            if ok:
                frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frames
    finally:
        video.release()


class RigFiles:
    """Reads the rig client's files (its rollouts, often private to the robot account) over one multiplexed `ssh`
    connection, or with `host` "local" on this computer."""

    def __init__(self, host: str = "local") -> None:
        self._local = host == "local"
        control = pathlib.Path("/tmp") / f"planner-harness-console-{os.getuid()}-%r@%h:%p"
        ssh_options = ["-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", f"ControlPath={control}"]
        self._prefix = ["bash", "-c"] if self._local else ["ssh", *ssh_options, "-o", "ControlPersist=600", host]

    def run(self, command: str, timeout_s: float = 15.0, stdin: bytes | None = None) -> bytes:
        result = subprocess.run(
            [*self._prefix, command], input=stdin, capture_output=True, timeout=timeout_s, check=False
        )
        if result.returncode != 0:
            raise RuntimeError(f"Robot-side command failed ({result.returncode}): {result.stderr.decode()[-300:]}")
        return result.stdout

    def read(self, path: str) -> bytes:
        return self.run(f"cat {shell_path(path)}", timeout_s=30)

    def read_optional(self, path: str) -> bytes | None:
        quoted = shell_path(path)
        return self.run(f"if [ -f {quoted} ]; then cat {quoted}; fi", timeout_s=30) or None

    def video_frames(self, path: str, indexes: set[int]) -> dict[int, np.ndarray]:
        """One plan's frames. On SSH rigs, python3 needs OpenCV and NumPy to decode next to the recording."""
        wanted = sorted(i for i in indexes if i >= 0)
        if not wanted:
            return {}
        if self._local:
            return _video_frames(os.path.expanduser(path), wanted)
        # Keep the movie on the rig. Send fixed code on stdin, with paths and frame numbers as arguments only.
        script = (
            "from __future__ import annotations\nimport sys, numpy as np\n"
            + inspect.getsource(_video_frames)
            + "\nframes = _video_frames(sys.argv[1], list(map(int, sys.argv[2:])))\n"
            + "np.savez_compressed(sys.stdout.buffer, **{str(i): frame for i, frame in frames.items()})\n"
        )
        data = self.run(
            f"python3 -B - {shell_path(path)} {shlex.join(list(map(str, wanted)))}",
            stdin=script.encode(),
            timeout_s=60,
        )
        with np.load(io.BytesIO(data)) as arrays:
            return {int(key): arrays[key] for key in arrays.files}

    def episode_files(self, rollout: str, kinds: tuple[str, ...]) -> dict[int, dict[str, Any]]:
        """The JSON files `kinds` (`episode`, `outcome`, ...) of each episode of a rollout directory, by episode number."""
        command = _EPISODE_FILES_COMMAND.format(episodes=shell_path(rollout + "/episodes"), kinds=" ".join(kinds))
        found: dict[int, dict[str, Any]] = {}
        for record in self.run(command, timeout_s=60).decode().split("\x1e")[1:]:
            name, _, text = record.partition("\n")
            directory, kind = name.split("/")
            found.setdefault(int(directory.removeprefix("episode_")), {})[kind] = json.loads(text)
        return found

    def write(self, path: str, data: bytes) -> None:
        """Replace one file on the rig computer whole (written next to it, then renamed over it)."""
        staging = shell_path(path + ".tmp")
        self.run(f"cat > {staging} && mv {staging} {shell_path(path)}", stdin=data)


def shell_path(path: str) -> str:
    """A rig-computer path quoted for its shell, keeping a leading `~/` (rig files often write rollouts there)."""
    return '"$HOME"/' + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)


# Prints the episode files of a rollout directory's `episodes/` named by `kinds` (`<kind>.json`), each after a record
# separator and its `episode_NNN/<kind>` name. An empty file (a client stopped mid-write leaves one) counts as missing.
_EPISODE_FILES_COMMAND = (
    "cd {episodes} 2>/dev/null || exit 0; for d in episode_*; do for f in {kinds}; do "
    'if [ -s "$d/$f.json" ]; then printf "\\036%s/%s\\n" "$d" "$f"; cat "$d/$f.json"; fi; done; done'
)


# Events that mark a model call starting (`providers._turn` reports `<role>_start`).
_MODEL_CALL_EVENTS = ("planner_start", "checker_start")
# An older client's checker picture is these views side by side, in this order (its verifier composite).
_CHECK_VIEWS = ("top", "left_wrist", "right_wrist")


def _read_json(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _aspire_status_text(last: dict[str, Any] | None) -> str:
    """The header's line for an ASPIRE trial in progress, from its newest event."""
    if last is None:
        return "ASPIRE running"
    if last.get("event") == "aspire_tool_end":
        return "Agent thinking"
    if last.get("event") == "aspire_tool_start":
        return "Agent running code" if last.get("tool") == "python" else f"Agent called {last.get('tool')}"
    if last.get("event") in ("aspire_provider_exit", "aspire_episode_end"):
        return f"Episode {last.get('episode') or ''} ended: waiting for the operator".replace("  ", " ")
    if last.get("event") == "aspire_episode_start":
        return f"Episode {last.get('episode') or ''} started: agent thinking".replace("  ", " ")
    return last.get("message") or "ASPIRE running"


# The pictures an ASPIRE request saves: those shown to the agent, and those its rig calls kept (`save_rig_call`).
_ASPIRE_FILE = re.compile(
    r"image-\d+\.(jpg|png)|rig_calls/\d{2}-cameras-[a-z_]+\.jpg"
    r"|rig_calls/\d{2}-imagine/(composite|history-\d{2}|future-c\d+-\d{2})\.jpg"
)
# The trajectories the page plots for an `execute`: at most this many points each.
_PLOT_POINTS = 240
# The unified 20D action's columns the page plots: each arm's position and gripper.
_PLOT_COLUMNS = {"left_xyz": slice(0, 3), "right_xyz": slice(3, 6), "left_gripper": 18, "right_gripper": 19}


def _aspire_output(tool: str | None, result: dict[str, Any]) -> dict[str, Any]:
    """A saved ASPIRE tool result as {stdout, error, images: [{file, label}], text}: a `python` call's JSON reply
    unpacked, any other tool's text as it came."""
    blocks = result.get("content") or []
    texts = [block.get("text", "") for block in blocks if block.get("type") == "text"]
    files = [block["path"] for block in blocks if block.get("type") == "image" and block.get("path")]
    out: dict[str, Any] = {"is_error": bool(result.get("isError"))}
    reply = None
    if tool == "python" and texts:
        with contextlib.suppress(json.JSONDecodeError):
            reply = json.loads(texts[0])
    if isinstance(reply, dict):
        labels = reply.get("images") or []
        out.update(stdout=reply.get("stdout", ""), error=reply.get("error"), dropped=reply.get("images_dropped"))
        out["images"] = [{"file": name, "label": labels[i] if i < len(labels) else ""} for i, name in enumerate(files)]
    else:
        out.update(text="\n".join(texts), images=[{"file": name, "label": ""} for name in files])
    return out


def _plot_rows(values: np.ndarray, times: np.ndarray) -> dict[str, Any]:
    stride = max(1, -(-len(values) // _PLOT_POINTS))
    picked = values[::stride]
    out: dict[str, Any] = {"t": np.round(times[::stride], 3).tolist()}
    for name, column in _PLOT_COLUMNS.items():
        out[name] = np.round(picked[:, column].astype(np.float64), 4).tolist()
    return out


def _aspire_rig_call(calls: pathlib.Path, path: pathlib.Path) -> dict[str, Any]:
    """One saved rig call of an ASPIRE request: its summary, the pictures it kept and, for `execute`, the trajectories
    to plot."""
    summary = _read_json(path) or {}
    stem = path.stem
    out: dict[str, Any] = {"number": int(stem[:2]), **summary}
    op = summary.get("op")
    if op == "imagine" and (calls / stem).is_dir():
        names = sorted(p.name for p in (calls / stem).glob("*.jpg"))
        out["composite"] = f"rig_calls/{stem}/composite.jpg" if "composite.jpg" in names else None
        out["history_frames"] = [f"rig_calls/{stem}/{n}" for n in names if n.startswith("history-")]
        futures: dict[int, list[str]] = {}
        for name in names:
            if match := re.fullmatch(r"future-c(\d+)-\d{2}\.jpg", name):
                futures.setdefault(int(match.group(1)), []).append(f"rig_calls/{stem}/{name}")
        out["futures"] = [futures[k] for k in sorted(futures)]
    elif op == "execute" and path.with_suffix(".npz").is_file():
        with np.load(path.with_suffix(".npz")) as saved:
            commanded = saved["actions"]
            out["plot"] = {
                "commanded": _plot_rows(commanded, np.arange(len(commanded)) / 30.0),
                "measured": _plot_rows(saved["measured_actions"], saved["measured_times_s"])
                if len(saved["measured_actions"])
                else None,
            }
    elif op == "cameras":
        out["pictures"] = [f"rig_calls/{p.name}" for p in sorted(calls.glob(f"{stem}-*.jpg"))]
    return out


def _narration_items(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The agent's words and tool calls in one ASPIRE transcript line ({wall_s, episode, entry}), from Claude's
    stream (`--output-format stream-json`) or Codex's (`codex exec --json`)."""
    entry = record.get("entry") or {}
    base = {"time": float(record.get("wall_s") or 0.0), "episode": record.get("episode")}
    item = entry.get("item") if isinstance(entry.get("item"), dict) else {}
    if entry.get("type") == "item.completed" and item.get("type") == "agent_message":
        text = str(item.get("text") or "").strip()
        return [{**base, "kind": "text", "text": text}] if text else []
    if entry.get("type") == "item.started" and item.get("type") == "mcp_tool_call":
        return [{**base, "kind": "tool", "text": str(item.get("tool")), "harness_tool": item.get("server") == "cap"}]
    message = entry.get("message") if entry.get("type") == "assistant" else None
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return []
    items = []
    for block in message["content"]:
        if block.get("type") == "text" and block.get("text", "").strip():
            items.append({**base, "kind": "text", "text": block["text"].strip()})
        elif block.get("type") == "thinking" and block.get("thinking", "").strip():
            items.append({**base, "kind": "thinking", "text": block["thinking"].strip()})
        elif block.get("type") == "tool_use":
            name = block.get("name", "")
            harness_tool = name.startswith("mcp__cap__")
            items.append(
                {**base, "kind": "tool", "text": name.removeprefix("mcp__cap__"), "harness_tool": harness_tool}
            )
    return items


def _merge_rig_call(entry: dict[str, Any], event: dict[str, Any]) -> None:
    """Fold a kernel rig call's start or end event into its request's `calls` ({op, number, message, running, ...}),
    and keep the newest Optimist prompt as the request's policy text."""
    calls = entry.setdefault("calls", [])
    number = event.get("number")
    call = next((c for c in calls if number is not None and c.get("number") == number), None)
    if call is None:
        call = {"time": event["time"]}
        calls.append(call)
    call.update({k: v for k, v in event.items() if k not in ("time", "event", "request", "episode")})
    call["running"] = event["event"] == "aspire_rig_call_start"
    if call.get("op") == "imagine":
        now, following = call.get("now"), call.get("next")
        written = f"Now: {now}" + (f" Next: {following}" if following else "") if now else None
        entry["prompt"] = call.get("prompt") or written or entry.get("prompt")


def _data_urls(value: Any) -> list[str]:
    """Every inline picture in a saved chat request, in order: OpenAI image_url data URLs and Anthropic base64
    sources (as data URLs)."""
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            url = (node.get("image_url") or {}).get("url") if isinstance(node.get("image_url"), dict) else None
            source = node.get("source") if node.get("type") == "image" else None
            if isinstance(url, str) and url.startswith("data:"):
                found.append(url)
            elif isinstance(source, dict) and source.get("type") == "base64":
                found.append(f"data:{source.get('media_type', 'image/jpeg')};base64,{source.get('data', '')}")
            else:
                for child in node.values():
                    walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)
    return found


def _chat_messages(sent: dict) -> list[dict[str, Any]]:
    """A saved chat request's messages as {role, parts}: text parts as they were sent, each picture as its index in
    the request (`turn_file`'s `image`)."""
    messages = []
    if isinstance(sent.get("system"), str):
        messages.append({"role": "system", "parts": [{"type": "text", "text": sent["system"]}]})
    index = 0
    for message in sent["messages"]:
        content = message.get("content")
        parts: list[dict[str, Any]] = []
        for item in [{"type": "text", "text": content}] if isinstance(content, str) else content or []:
            if item.get("type") == "text":
                parts.append({"type": "text", "text": item.get("text", "")})
            elif item.get("type") in ("image_url", "image"):
                parts.append({"type": "image", "image": index})
                index += 1
            else:
                parts.append({"type": "text", "text": json.dumps(item)})
        messages.append({"role": message.get("role", "?"), "parts": parts})
    return messages


def _cli_messages(prompt: str, attachments: list[str]) -> list[dict[str, Any]]:
    """A CLI prompt as {role, parts}: the transcript the provider flattened into it (`Provider.chat`), with each
    [attached frame N] shown as its picture, between the prompt's own lead-in and closing text. A prompt that is not
    a transcript is one user message with its attachments."""
    lines = prompt.split("\n")
    for number, line in enumerate(lines):
        if not line.startswith('[{"role"'):
            continue
        try:
            transcript = json.loads(line)
        except json.JSONDecodeError:
            continue
        messages = [{"role": "instructions", "parts": [{"type": "text", "text": "\n".join(lines[:number]).strip()}]}]
        for message in transcript:
            parts = []
            for item in message.get("content", []):
                frame = re.fullmatch(r"\[attached frame (\d+)\]", str(item))
                if frame and int(frame.group(1)) <= len(attachments):
                    parts.append({"type": "image", "file": attachments[int(frame.group(1)) - 1]})
                else:
                    parts.append({"type": "text", "text": str(item)})
            messages.append({"role": message.get("role", "?"), "parts": parts})
        closing = "\n".join(lines[number + 1 :]).strip()
        if closing:
            messages.append({"role": "instructions", "parts": [{"type": "text", "text": closing}]})
        return messages
    return [{"role": "user", "parts": [{"type": "text", "text": prompt}]
             + [{"type": "image", "file": name} for name in attachments]}]  # fmt: skip


def _checker_view(request_dir: pathlib.Path) -> str | None:
    """The one camera a check showed its checker (the planner's choice, recorded in the check's decision.json)."""
    try:
        return json.loads((request_dir / "decision.json").read_text()).get("view")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def _seen_by(seen: dict, view: str | None = None) -> dict[str, Any] | None:
    """Which pictures a request's observation.json holds: {roles, by (planner or checker), cropped, question, view}; a
    check whose checker saw one camera names it in `view`, and keeps the others for context."""
    checker = seen.get("kind") in ("verify", "verify_inkling")
    if seen.get("images"):
        roles = list(seen["images"])
    elif seen.get("image"):
        roles = list(_CHECK_VIEWS)
    else:
        return None
    return {"roles": roles, "by": "checker" if checker else "planner", "cropped": bool(seen.get("cropped")),
            **({"question": seen.get("question"), "view": view} if checker else {})}  # fmt: skip


# =============================================================================
# Latency between chunks

LATENCY_LABELS = {
    "settle": "Arms settling, fresh camera frames",
    "checker": "Checker",
    "planner": "Planner decision",
    "policy_prepare": "Policy server: input transforms, prompt encoding",
    "policy_video": "Policy server: video generation",
    "policy_action": "Policy server: action generation",
    "policy_server_other": "Policy server: handling outside the model",
    "policy_network": "Network: transfer, tunnel, message decoding on the server",
    "policy_encode": "Client: encoding and packing the policy request",
    "policy_other": "Policy: transfer, input transforms (not split by this trial's client)",
    "build": "Client: building the request (with staging: sending the observation, beyond the checker)",
    "decode": "Client: decoding the chunk (inverse kinematics)",
    "client": "Client: building the request and decoding (not split by this trial's client)",
    "other": "Other: messaging, retries, control loop",
}
# What an estimate (`chunk_gaps` for an older client's trial before its request log is written, when it ends) cannot
# split: the gap less the checker's and the planner's calls.
ESTIMATED_REST = "rest"
ESTIMATED_REST_LABEL = "Policy, settling and client (split once the trial ends)"
# Prints the rig client's latest logs of a rollout directory (`rollout_<stamp>.json` and
# `rollout_<stamp>_requests.json`), each after a record separator and its name.
_TRIAL_LOGS_COMMAND = (
    "cd {rollout} 2>/dev/null || exit 0; for f in rollout_*.json; do "
    'if [ -s "$f" ]; then printf "\\036%s\\n" "$f"; cat "$f"; fi; done'
)
# Prints each episode's chunks.jsonl after a record separator and its `episode_NNN` name.
_CHUNK_LOGS_COMMAND = (
    "cd {episodes} 2>/dev/null || exit 0; for d in episode_*; do "
    'if [ -s "$d/chunks.jsonl" ]; then printf "\\036%s\\n" "$d"; cat "$d/chunks.jsonl"; fi; done'
)


def _union_overlap(intervals: list[tuple[float, float]], start: float, end: float) -> float:
    """Seconds of [start, end] covered by any of `intervals` (overlapping intervals count once)."""
    clipped = sorted((max(a, start), min(b, end)) for a, b in intervals if b > start and a < end)
    covered, reach = 0.0, start
    for begin, end_of_interval in clipped:
        uncovered_from = max(begin, reach)
        if end_of_interval > uncovered_from:
            covered += end_of_interval - uncovered_from
            reach = end_of_interval
    return covered


def model_call_intervals(events: list[dict[str, Any]]) -> dict[str, list[tuple[float, float]]]:
    """When the checker and the planner side were working, from a trial's events (epoch seconds): each check from its
    `checker_start` to its verdict, each decision request from its first event to its last."""
    by_request: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for event in events:
        by_request[int(event.get("request") or 0)].append(event)
    intervals: dict[str, list[tuple[float, float]]] = {"checker": [], "planner": []}
    for request in by_request.values():
        times = [dt.datetime.fromisoformat(event["time"]).timestamp() for event in request]
        kinds = [event.get("event") for event in request]
        if "observation" in kinds:
            intervals["planner"].append((min(times), max(times)))
        elif "checker_start" in kinds:
            intervals["checker"].append((times[kinds.index("checker_start")], max(times)))
    return intervals


def chunk_gaps(
    chunks: dict[int, list[dict[str, Any]]],
    events: list[dict[str, Any]],
    requests: dict[int, dict[str, Any]] | None = None,
    settle_s: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """The waits between consecutive executed chunks of each episode ({episode: chunks.jsonl rows}), each {episode,
    gap_s, parts {part: seconds}, source}. A chunk whose client logged its `latency` gives its parts as logged
    (source "recorded"). For an older client the gap runs from one chunk's end to the next one's start: with the
    trial's request log (`requests`, its records by request id, and `settle_s`, each request's settle wait, both
    written when the trial ends) it splits like a logged one, the checker's share taken from the trial's `events`
    (source "request_log"); without it only the checker's and the planner's calls are split out, the rest going to
    ESTIMATED_REST (source "estimated"). A chunk cut short (a pause, the episode's end) starts no gap."""
    calls = model_call_intervals(events)
    requests, settle_s = requests or {}, settle_s or {}
    gaps = []
    for episode, rows in sorted(chunks.items()):
        previous = None
        for row in rows:
            if row.get("rejection"):
                continue
            if "latency" in row:
                latency = dict(row["latency"])
                gap_s = latency.pop("gap_s")
                gaps.append({"episode": episode, "gap_s": gap_s, "parts": latency, "source": "recorded"})
            elif previous is not None and row["executed_steps"] == row["planned_steps"]:
                start = row["wall_s"] - row["moved_s"]
                gap_s = start - previous["wall_s"]
                checker = _union_overlap(calls["checker"], previous["wall_s"], start)
                request = requests.get(row["rig_request"])
                if gap_s <= 0:
                    pass
                elif request is not None and request.get("policy_s") is not None:
                    planner_s = request["planner_s"] or 0.0
                    parts = _recording.chunk_latency(
                        gap_s, settle_s=settle_s.get(row["rig_request"]), planner_s=planner_s, checker_s=checker,
                        decide_s=max(planner_s - checker, 0.0), policy_s=request["policy_s"],
                        client_elapsed_s=request["client_elapsed_s"], policy_timing=request.get("policy_timing"),
                        build_s=request.get("build_s"), decode_s=request.get("decode_s"),
                    )  # fmt: skip
                    del parts["gap_s"]
                    gaps.append({"episode": episode, "gap_s": gap_s, "parts": parts, "source": "request_log"})
                else:
                    planner = _union_overlap(calls["planner"], previous["wall_s"], start)
                    parts = {"checker": checker, "planner": planner, ESTIMATED_REST: gap_s - checker - planner}
                    gaps.append({"episode": episode, "gap_s": gap_s, "parts": parts, "source": "estimated"})
            full = row["executed_steps"] == row["planned_steps"]
            previous = row if full else None
    return gaps


def latency_summary(gaps: list[dict[str, Any]], planner: str | None) -> dict[str, Any]:
    """The mean seconds per gap of each part over `gaps`, as the console's pie chart shows them."""
    keys = [*_recording.LATENCY_PARTS, ESTIMATED_REST]
    totals = dict.fromkeys(keys, 0.0)
    for gap in gaps:
        for key, seconds in gap["parts"].items():
            totals[key] += max(seconds, 0.0)
    count = len(gaps)
    whole = sum(totals.values())
    labels = {**LATENCY_LABELS, ESTIMATED_REST: ESTIMATED_REST_LABEL}
    if planner:
        labels["planner"] = f"Planner decision ({planner})"
    return {
        "gaps": count,
        "mean_gap_s": sum(gap["gap_s"] for gap in gaps) / count if count else None,
        "estimated": sum(gap["source"] == "estimated" for gap in gaps),
        "parts": [
            {"key": key, "label": labels[key], "seconds": totals[key] / count, "share": totals[key] / whole}
            for key in keys
            if count and whole and totals[key] > 0
        ],
    }


class RunWatch:
    """The trials of the planner harness (`runs_dir`, one directory per launcher trial): each run's
    `run.json`, its event stream (`events.jsonl`: observations, planner and verifier calls, tool calls, FLORA searches,
    policy prompts, until questions and verdicts, settings, retries, done), each request's observation pictures
    and model turns, and from the rig side (through `robot`) the imagined futures of its chunks.

    `snapshot(run)` summarizes a run for the page: what is happening now (the planner or verifier thinking, a search,
    the policy running a command and its until checks), the command in force, the newest planner reasoning, and the
    requests newest first. Nothing here writes to the harness or the rig."""

    mode = "agent"
    # A run whose event stream has not grown for this long is shown as idle.
    idle_after_s = 90.0

    def __init__(
        self, runs_dir: pathlib.Path, robot: RigFiles | None = None, *, clock: Callable[[], float] = time.time
    ) -> None:
        self.runs_dir = pathlib.Path(runs_dir).expanduser()
        self._robot = robot
        self._clock = clock
        self._lock = threading.Lock()
        self._events: dict[str, tuple[int, list[dict[str, Any]]]] = {}
        self._futures: dict[tuple[str, int, int], bytes] = {}
        self._future_index: dict[str, tuple[float, dict[str, Any] | None]] = {}
        self._move_index: dict[str, tuple[float, tuple[list[list[float]], list[dict[str, Any]]]]] = {}
        self._trial_log_cache: dict[str, tuple[dict[int, dict[str, Any]], dict[int, float]]] = {}
        self._narration: dict[str, tuple[int, list[dict[str, Any]]]] = {}

    # ------------------------------------------------------------------ runs

    def runs(self) -> list[dict[str, Any]]:
        out = []
        if not self.runs_dir.is_dir():
            return out
        for path in sorted(self.runs_dir.iterdir(), reverse=True):
            info_path = path / "run.json"
            if not path.is_dir() or not info_path.is_file():
                continue
            try:
                info = json.loads(info_path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            events = path / "events.jsonl"
            out.append(
                {
                    "name": path.name,
                    "mode": info.get("mode"),
                    "harness": info.get("harness"),
                    "instruction": info.get("instruction"),
                    "started": info.get("started"),
                    "model": info.get("planner"),
                    "upload": (_uploads.read_status(path) or {}).get("state"),
                    "last_event_age_s": None
                    if not events.exists()
                    else round(self._clock() - events.stat().st_mtime, 1),
                }
            )
        return out

    def _run_dir(self, name: str | None) -> pathlib.Path:
        if name is None:
            live = [run for run in self.runs() if run["mode"] == "live"] or self.runs()
            if not live:
                raise KeyError("No trials yet: start a session.")
            name = live[0]["name"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not (self.runs_dir / name / "run.json").is_file():
            raise KeyError(f"No trial {name!r}.")
        return self.runs_dir / name

    def _read_events(self, run_dir: pathlib.Path) -> list[dict[str, Any]]:
        path = run_dir / "events.jsonl"
        if not path.exists():
            return []
        size = path.stat().st_size
        with self._lock:
            cached = self._events.get(run_dir.name)
        if cached is not None and cached[0] == size:
            return cached[1]
        events = []
        for line in path.read_text(errors="replace").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line being written
        with self._lock:
            self._events[run_dir.name] = (size, events)
        return events

    # -------------------------------------------------------------- snapshot

    @staticmethod
    def _time(event: dict[str, Any]) -> float:
        return dt.datetime.fromisoformat(event["time"]).timestamp()

    def _planner_turns(self, run_dir: pathlib.Path, request: int) -> list[dict[str, Any]]:
        turns = []
        for turn_dir in sorted((run_dir / f"request-{request:04d}").glob("*-[0-9][0-9]")):
            turn: dict[str, Any] = {"turn": turn_dir.name, "in_flight": not (turn_dir / "status.json").exists()}
            try:
                status = json.loads((turn_dir / "status.json").read_text())
                seconds = status.get("seconds", status.get("elapsed_s"))
                turn.update(
                    seconds=None if seconds is None else round(float(seconds), 2),
                    model=status.get("model"),
                    http_status=status.get("http_status"),
                    error=status.get("error"),
                )
            except (OSError, json.JSONDecodeError):
                pass
            try:  # an OpenAI-compatible endpoint: the chat completion, with its reasoning
                message = json.loads((turn_dir / "response.json").read_text())["choices"][0]["message"]
                turn.update(reply=message.get("content"), reasoning=message.get("reasoning"))
            except (OSError, json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass
            if "reply" not in turn and (turn_dir / "reply.json").exists():
                turn["reply"] = (turn_dir / "reply.json").read_text(errors="replace")
            if not turn.get("reasoning") and (turn_dir / "thinking.txt").exists():  # a CLI's reasoning summary
                turn["reasoning"] = (turn_dir / "thinking.txt").read_text(errors="replace").strip() or None
            turns.append(turn)
        return turns

    def snapshot(self, name: str | None = None) -> dict[str, Any]:
        run_dir = self._run_dir(name)
        info = json.loads((run_dir / "run.json").read_text())
        events = self._read_events(run_dir)
        now = self._clock()
        requests: dict[int, dict[str, Any]] = {}
        command: dict[str, Any] | None = None
        pending_tool: dict[str, Any] | None = None
        aspire = info.get("harness", "").startswith("aspire")
        for event in events:
            if aspire and "request" not in event:
                continue
            number = int(event.get("request") or 0)
            entry = requests.setdefault(
                number, {"request": number, "time": event["time"], "events": [], "kind": "check"}
            )
            kind = event.get("event")
            brief = {k: v for k, v in event.items() if k not in ("rows", "request")}
            if kind == "search_results":
                brief["first"] = (event.get("rows") or [{}])[0]
            entry["events"].append(brief)
            if kind == "aspire_tool_start":
                code_tool = event["tool"] == "python"
                entry.update(
                    kind="decision",
                    episode=event.get("episode", 1),
                    task=info.get("instruction"),
                    tool=event["tool"],
                    prompt=None if code_tool else json.dumps(event.get("arguments") or {}),
                    running=True,
                )
                if code_tool:
                    entry["code"] = (event.get("arguments") or {}).get("code", "")
            elif kind in ("aspire_tool_end", "aspire_tool_error"):
                entry.update(running=False, failed=kind == "aspire_tool_error" or bool(event.get("error")))
                entry["seconds"] = round(self._time(event) - self._time(entry), 2)
            elif kind in ("aspire_rig_call_start", "aspire_rig_call"):
                _merge_rig_call(entry, event)
            if kind == "policy_prompt":
                entry["prompt"] = event.get("prompt")
            elif kind == "until_verdict" and command is not None:
                entry.setdefault("prompt", command.get("prompt"))
            if kind == "observation":
                entry["kind"] = "decision"
                entry["episode"] = event.get("episode")
                # "Reviewing <views> for <task>": the episode's task, for the page's episode dividers.
                message = event.get("message", "")
                entry["task"] = message.split(" for ", 1)[1] if " for " in message else None
            elif kind == "tool_call":
                pending_tool = {
                    "tool": event.get("tool"),
                    "arguments": event.get("arguments"),
                    "request": number,
                    "time": event["time"],
                }
                entry["tool"] = event.get("tool")
            elif kind == "policy_prompt":
                arguments = (pending_tool or {}).get("arguments")
                command = {
                    **(pending_tool or {}),
                    "prompt": event.get("prompt"),
                    "example": event.get("example"),
                    "since": event["time"],
                    "request": number,
                    "checks": [],
                    "until": arguments.get("until") if isinstance(arguments, dict) else None,
                    "fail_if": arguments.get("fail_if") if isinstance(arguments, dict) else None,
                }
            elif kind == "until_question" and command is not None:
                command["until"] = event.get("message", "").removeprefix("Requested the same command until: ")
                command["fail_if"] = event.get("fail_if") or command.get("fail_if")
            elif kind == "until_verdict" and command is not None and event.get("role") == "failure":
                command.setdefault("failure_checks", []).append({"request": number, "answer": event.get("answer")})
                entry["failure_verdict"] = event.get("answer")
            elif kind == "until_verdict" and command is not None:
                command["checks"].append(
                    {
                        "request": number,
                        "time": event["time"],
                        "answer": event.get("answer"),
                        "score": event.get("score"),
                        "model": event.get("model"),
                    }
                )
                entry["verdict"] = event.get("answer")
            elif kind == "done":
                entry["done"] = True
            elif kind == "settings":
                entry["kind"] = "settings"
                entry["settings"] = event.get("message")
            if command is not None and kind in ("policy_prompt", "until_verdict"):
                entry["_command"] = command
        # Each request records the command that was running at it: its until and fail-if questions, and the checks
        # asked up to and including this request.
        for entry in requests.values():
            running = entry.pop("_command", None)
            if running is None:
                continue
            entry["command"] = {
                "request": running["request"],
                "tool": running.get("tool"),
                "until": running.get("until"),
                "fail_if": running.get("fail_if"),
                "checks": [k for k in running["checks"] if k["request"] <= entry["request"]],
                "failure_checks": [k for k in running.get("failure_checks", []) if k["request"] <= entry["request"]],
            }
        last = events[-1] if events else None
        age = None if last is None else now - self._time(last)
        status = self._status(last, requests, age)
        decision_requests = [r for r in requests.values() if r["kind"] == "decision"]
        newest_turn = None
        # The newest decision's turn, however many until checks have run since (only decisions are read).
        for entry in sorted(decision_requests, key=lambda r: -r["request"])[:6]:
            turns = [
                t
                for t in self._planner_turns(run_dir, entry["request"])
                if t.get("reasoning") or t.get("reply") or t.get("error")
            ]
            if turns:
                newest_turn = {"request": entry["request"], **turns[-1]}
                break
        # The newest views anyone looked at: a planner decision's or a checker's own pictures, or an older client's
        # checker composite (the three cameras side by side), split back into its views.
        observation = None
        for entry in sorted(requests.values(), key=lambda r: -r["request"]):
            path = run_dir / f"request-{entry['request']:04d}" / "observation.json"
            if not path.exists():
                continue
            try:
                seen = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue  # being written
            seen_by = _seen_by(seen, _checker_view(path.parent))
            if seen_by is None:
                continue
            observation = {"request": entry["request"], "time": entry["time"], **seen_by}
            break
        chunks = self._rig_chunks(run_dir.name, info.get("rig_rollout"))
        self._match_chunks(requests, chunks)
        moves, episodes = self._rig_episodes(run_dir.name, info.get("rig_rollout"))
        exit_info = _read_json(run_dir / "exit.json") or {}
        trial_end = (_read_json(run_dir / "trial-end.json") or {}) if aspire else {}
        if aspire:
            status = {
                "kind": "idle" if exit_info else "running",
                "text": ("Stopped by operator" if trial_end.get("operator_stopped") else "Trial ended")
                if exit_info
                else "Saving recording"
                if trial_end
                else _aspire_status_text(last),
            }
        return {
            "mode": self.mode,
            "run": {
                **info,
                "finished": trial_end.get("finished") or exit_info.get("finished"),
                "name": run_dir.name,
                "upload": _uploads.read_status(run_dir),
            },
            "runs": self.runs()[:60],
            "status": status,
            "command": command,
            "until_max_chunks": info.get("rig_chunks"),
            "planner_turn": newest_turn,
            "observation": observation,
            "future": self._future(chunks),
            # The arms' motion: [when a chunk finished (epoch s), seconds it moved], for the page's rollout timer.
            "moves": moves,
            # The rig's episodes ({index, start, end, last_chunk}): the timer of a run without planner requests.
            "episodes": episodes,
            # Every request, so the page can step through a whole run.
            "requests": sorted(requests.values(), key=lambda r: -r["request"]),
            "counts": {
                "decisions": len(decision_requests),
                "checks": sum(1 for r in requests.values() if r["kind"] == "check"),
                "requests": len(requests),
            },
            "now": now,
        }

    def _status(
        self, last: dict[str, Any] | None, requests: dict[int, dict[str, Any]], age: float | None
    ) -> dict[str, Any]:
        if last is None:
            return {"kind": "idle", "text": "No events yet."}
        kind = last.get("event")
        entry = requests.get(int(last.get("request") or 0), {})
        since = last["time"]
        if age is not None and age > self.idle_after_s and kind != "done":
            return {
                "kind": "idle",
                "text": f"No events for {age:.0f} s (last: {last.get('message', '')})",
                "since": since,
            }
        if kind in _MODEL_CALL_EVENTS or kind == "observation":
            if entry.get("kind") == "decision":
                return {"kind": "thinking", "text": "Planner deciding the next tool call", "since": since}
            return {"kind": "checking", "text": "Checker answering the until question", "since": since}
        if kind == "search_results" or (kind == "tool_call" and str(last.get("tool", "")).startswith("Search")):
            return {"kind": "searching", "text": last.get("message", ""), "since": since}
        if kind == "done":
            return {"kind": "done", "text": "The agent ended the episode.", "since": since}
        if kind == "tool_retry":
            return {"kind": "error", "text": last.get("message", ""), "since": since}
        if kind == "until_verdict":
            answer = last.get("answer")
            text = (
                "Until met: the planner decides next"
                if answer == "yes"
                else "Until not met: the policy runs another chunk"
            )
            return {"kind": "policy" if answer != "yes" else "thinking", "text": text, "since": since}
        return {"kind": "policy", "text": "The policy runs the command", "since": since}

    # --------------------------------------------------------------- futures

    def _rig_chunks(self, run_name: str, rig_rollout: str | None) -> dict[int, dict[str, Any]]:
        """The rig's chunks with imagined futures, by rig request: frames per candidate, the candidate that ran and
        when the set was written (epoch seconds), from the rig client's `rollout_*_candidates/index.jsonl`. Refreshed
        at most every 0.5 s (a chunk's future lands while it runs); empty without a rig rollout or before the first set."""
        if self._robot is None or not rig_rollout:
            return {}
        with self._lock:
            cached = self._future_index.get(run_name)
        if cached is not None and self._clock() - cached[0] < 0.5:
            return cached[1]
        listing = self._robot.run(
            f"cat {shell_path(rig_rollout)}/rollout_*_candidates/index.jsonl 2>/dev/null || true"
        ).decode()
        chunks: dict[int, dict[str, Any]] = {}
        for line in listing.splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                record = json.loads(line)
                if record["frames"] > 0:
                    chunks[int(record["request"])] = {
                        "frames": dict.fromkeys(range(int(record["candidates"])), int(record["frames"])),
                        "time": float(record["time"]),
                        "chosen": int(record["chosen"]),
                    }
        with self._lock:
            self._future_index[run_name] = (self._clock(), chunks)
        return chunks

    def _rig_episodes(self, run_name: str, rig_rollout: str | None) -> tuple[list[list[float]], list[dict[str, Any]]]:
        """The trial's arm motion and episodes, from the rig client's `episodes/episode_*/` files. Refreshed at most
        every 2 s; both empty without a rig rollout.

        Returns:
            moves: Every executed chunk as [finished at (epoch s), seconds moved], from `chunks.jsonl`; empty for
                trials whose client logged no times.
            episodes: Oldest first, {"index", "start", "end", "last_chunk"} in epoch seconds (each None when unknown).
                `start` and `end` come from `episode.json`; a client that did not write them there falls back to its
                first chunk's start and, once the episode is labelled, its last chunk's end. `end` is None while the
                episode runs."""
        if self._robot is None or not rig_rollout:
            return [], []
        with self._lock:
            cached = self._move_index.get(run_name)
        if cached is not None and self._clock() - cached[0] < 2.0:
            return cached[1]
        listing = self._robot.run(
            f"cd {shell_path(rig_rollout)}/episodes 2>/dev/null || exit 0; for d in episode_*; do "
            'echo "@episode $d"; cat "$d/episode.json" 2>/dev/null; echo; cat "$d/chunks.jsonl" 2>/dev/null; '
            '[ -e "$d/outcome.json" ] && echo "@labelled"; done; true'
        ).decode()
        moves: list[list[float]] = []
        episodes: list[dict[str, Any]] = []
        meta: dict[str, Any] = {}
        chunks: list[dict[str, Any]] = []
        labelled = False

        def close_episode() -> None:
            if not meta and not chunks:
                return
            first, last = (chunks[0], chunks[-1]) if chunks else (None, None)
            start = meta.get("start_wall_s")
            if start is None and first is not None:
                start = float(first["wall_s"]) - float(first["moved_s"])
            end = meta.get("end_wall_s")
            if end is None and labelled and last is not None:
                end = float(last["wall_s"])
            episodes.append({"index": meta.get("index", len(episodes) + 1), "start": start, "end": end,
                             **({"motion_s": meta["motion_s"]} if "motion_s" in meta else {}),
                             "last_chunk": None if last is None else float(last["wall_s"])})  # fmt: skip

        for line in listing.splitlines():
            if line.startswith("@episode "):
                close_episode()
                meta, chunks, labelled = {}, [], False
                continue
            if line == "@labelled":
                labelled = True
                continue
            with contextlib.suppress(json.JSONDecodeError):
                record = json.loads(line)
                if not isinstance(record, dict):
                    continue
                if "wall_s" in record and "moved_s" in record:
                    moves.append([float(record["wall_s"]), float(record["moved_s"])])
                    chunks.append(record)
                elif "start_tick" in record:
                    meta = record
        close_episode()
        with self._lock:
            self._move_index[run_name] = (self._clock(), (moves, episodes))
        return moves, episodes

    def latency(self, run_name: str | None, episode: int | None = None) -> dict[str, Any]:
        """Where the time between a trial's chunks went (`chunk_gaps`), over all its episodes or one."""
        run_dir = self._run_dir(run_name)
        info = json.loads((run_dir / "run.json").read_text())
        chunks: dict[int, list[dict[str, Any]]] = {}
        if self._robot is not None and info.get("rig_rollout"):
            command = _CHUNK_LOGS_COMMAND.format(episodes=shell_path(info["rig_rollout"] + "/episodes"))
            for record in self._robot.run(command, timeout_s=30).decode().split("\x1e")[1:]:
                name, _, text = record.partition("\n")
                rows = []
                for line in text.splitlines():
                    with contextlib.suppress(json.JSONDecodeError):
                        rows.append(json.loads(line))
                chunks[int(name.removeprefix("episode_"))] = rows
        requests, settle_s = self._trial_logs(run_dir.name, info.get("rig_rollout"))
        gaps = chunk_gaps(chunks, self._read_events(run_dir), requests, settle_s)
        chosen = [gap for gap in gaps if episode is None or gap["episode"] == episode]
        planner = "task graph" if info.get("graph") else info.get("planner")
        return {"run": run_dir.name, "episodes": sorted(chunks), "episode": episode,
                "graph": bool(info.get("graph")), **latency_summary(chosen, planner)}  # fmt: skip

    def _trial_logs(self, run_name: str, rig_rollout: str | None) -> tuple[dict[int, dict[str, Any]], dict[int, float]]:
        """Request records and settle waits from the latest snapshot. Only the final snapshot is immutable."""
        if self._robot is None or not rig_rollout:
            return {}, {}
        with self._lock:
            cached = self._trial_log_cache.get(run_name)
        if cached is not None:
            return cached
        finished = (self.runs_dir / run_name / "exit.json").is_file()
        requests: dict[int, dict[str, Any]] = {}
        settle_s: dict[int, float] = {}
        listing = self._robot.run(_TRIAL_LOGS_COMMAND.format(rollout=shell_path(rig_rollout)), timeout_s=60).decode()
        for record in listing.split("\x1e")[1:]:
            name, _, text = record.partition("\n")
            if name.endswith("_requests.json"):
                requests.update({int(entry["request_id"]): entry for entry in json.loads(text)})
            else:
                for event in json.loads(text).get("events", []):
                    if "settle_wait_s" in event:
                        settle_s[int(event["request_id"])] = float(event["settle_wait_s"])
        if finished and requests:
            with self._lock:
                self._trial_log_cache[run_name] = (requests, settle_s)
        return requests, settle_s

    def debug(self, run_name: str, episode: int, plan_id: int | None = None) -> dict[str, Any]:
        """List a completed episode's executed plans or render the selected plan against the recorded ticks."""
        if run_name in {"", ".", ".."} or episode < 1 or (plan_id is not None and plan_id < 0):
            raise ValueError("Select a trial, episode and valid plan.")
        info = json.loads((self._run_dir(run_name) / "run.json").read_text())
        rollout = info.get("rig_rollout")
        robot = self._robot
        if robot is None or not rollout or info.get("harness") in ASPIRE_HARNESSES:
            raise ValueError("This trial has no planner client recording.")
        directory = f"{rollout}/episodes/episode_{episode:03d}"
        meta = json.loads(robot.read(f"{directory}/episode.json"))
        stamp = meta.get("rollout")
        if meta.get("index") != episode or not isinstance(stamp, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", stamp):
            raise ValueError("This episode does not identify a unique recording.")
        if meta.get("end_wall_s") is None and not robot.read_optional(f"{directory}/outcome.json"):
            raise ValueError("Debug is available after the episode ends.")
        prefix = f"{rollout}/rollout_{stamp}"
        ticks = robot.read_optional(f"{prefix}_ticks.npz")
        requests = robot.read_optional(f"{prefix}_requests.json")
        if not ticks or not requests:
            raise FileNotFoundError("No recording snapshot yet. Check again after the episode outcome or trial exit.")
        trial_json = robot.read_optional(f"{prefix}.json")
        trial = json.loads(trial_json) if trial_json else None
        chunks = robot.read_optional(f"{directory}/chunks.jsonl") or b""
        plans = _replay.timeline(ticks, requests, chunks, episode, trial=trial)
        if plan_id is None:
            # The policy session ID is for checking the archive, never for a watch-only browser.
            fields = ("plan_id", "chosen", "num_candidates", "prompt", "start_s", "end_s", "frames")
            return {"plans": [{key: p[key] for key in fields} for p in plans]}
        plan = next((p for p in plans if p["plan_id"] == plan_id), None)
        if plan is None:
            raise ValueError("That plan did not run in this episode.")
        candidate = robot.read_optional(f"{prefix}_candidates/req_{plan_id:04d}_r0.npz")
        frames = robot.video_frames(f"{prefix}.mp4", {frame["video"] for frame in plan["frames"]})
        return {"frames": _replay.pairs(plan, candidate, frames, trial=trial)}

    @staticmethod
    def _future_of(request: int, chunk: dict[str, Any], *, latest: bool = False) -> dict[str, Any]:
        """A chunk's future as the page shows it: the chosen candidate's.
        `latest`: the request had no chunk of its own, so this is the most recent one before it ended."""
        candidate = chunk["chosen"]
        return {
            "latest": latest,
            "rig_request": request,
            "candidate": candidate,
            "frames": chunk["frames"][candidate],
            "candidates": len(chunk["frames"]),
            "file": f"future_{request}_{candidate}.jpg",
        }

    def _future(self, chunks: dict[int, dict[str, Any]]) -> dict[str, Any] | None:
        """The newest chunk whose imagined future is complete (as many frames as the fullest chunk)."""
        if not chunks:
            return None
        full = max(max(chunk["frames"].values()) for chunk in chunks.values())
        complete = [r for r, chunk in chunks.items() if max(chunk["frames"].values()) == full]
        return self._future_of(max(complete), chunks[max(complete)]) if complete else None

    def _match_chunks(self, requests: dict[int, dict[str, Any]], chunks: dict[int, dict[str, Any]]) -> None:
        """Give each request the rig chunk that followed it (`future`): the first chunk whose imagined frames were
        written after the request began and before the next request (failure checks, asked alongside an until check,
        do not count). A request that no chunk followed (a done, a check answered yes) gets the most recent chunk
        written before it ended, marked `latest`, so the page always has the last chosen imagination to replay."""
        timed = sorted((chunk["time"], r) for r, chunk in chunks.items() if chunk["time"] is not None)
        ordered = sorted(
            (r for r in requests.values() if r.get("failure_verdict") is None or r.get("verdict") is not None),
            key=lambda r: r["request"],
        )
        for index, entry in enumerate(ordered):
            begin = self._time({"time": entry["time"]})
            end = self._time({"time": ordered[index + 1]["time"]}) if index + 1 < len(ordered) else float("inf")
            match = next((r for t, r in timed if begin < t <= end), None)
            if match is not None:
                entry["future"] = self._future_of(match, chunks[match])
                continue
            earlier = [r for t, r in timed if t <= end]
            entry["future"] = self._future_of(earlier[-1], chunks[earlier[-1]], latest=True) if earlier else None

    def future_strip(self, run_name: str | None, request: int, candidate: int) -> bytes | None:
        """The imagined frames of rig request `request`, candidate `candidate`, stacked top to bottom as one JPEG."""
        run_dir = self._run_dir(run_name)
        key = (run_dir.name, request, candidate)
        with self._lock:
            if key in self._futures:
                return self._futures[key]
        rig_rollout = json.loads((run_dir / "run.json").read_text()).get("rig_rollout")
        if self._robot is None or not rig_rollout:
            return None
        import cv2

        archive = self._robot.run(
            f"cat {shell_path(rig_rollout)}/rollout_*_candidates/req_{request:04d}_r0.npz", timeout_s=30
        )
        if not archive:
            return None
        with np.load(io.BytesIO(archive)) as candidate_set:
            sizes, data = candidate_set["futures_jpeg_sizes"], candidate_set["futures_jpeg"]
        if not 0 <= candidate < len(sizes) or sizes.shape[1] == 0:
            return None
        offsets = np.concatenate([[0], np.cumsum(sizes.ravel())])
        first = candidate * sizes.shape[1]
        frames = [
            cv2.imdecode(data[offsets[index] : offsets[index + 1]], cv2.IMREAD_COLOR)
            for index in range(first, first + sizes.shape[1])
        ]
        strip = cv2.imencode(".jpg", np.concatenate(frames, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
        with self._lock:
            if len(self._futures) > 24:
                self._futures.pop(next(iter(self._futures)))
            self._futures[key] = strip
        return strip

    # ----------------------------------------------------------------- files

    def observation_image(self, run_name: str | None, request: int, role: str) -> bytes | None:
        """A picture seen at `request`: a planner decision's or a checker's own JPEG, or one view cut from an older
        client's checker composite."""
        path = self._run_dir(run_name) / f"request-{request:04d}" / "observation.json"
        try:
            seen = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if seen.get("images"):
            data = seen["images"].get(role)
            return None if data is None else base64.b64decode(data)
        composite = seen.get("image")
        if not composite or role not in _CHECK_VIEWS:
            return None
        import cv2

        image = cv2.imdecode(np.frombuffer(base64.b64decode(composite.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        width = image.shape[1] // len(_CHECK_VIEWS)
        index = _CHECK_VIEWS.index(role)
        return cv2.imencode(".jpg", image[:, index * width : (index + 1) * width], [cv2.IMWRITE_JPEG_QUALITY, 88])[
            1
        ].tobytes()

    def policy_tile(self, run_name: str | None, request: int, role: str) -> bytes | None:
        """Camera `role` at `request` as the policy is given it, as a PNG: the picture the request saw, reduced to the
        policy's source frame size, cut to the run's crop window and resized to its tile the way the client does
        (`video_observation`). A picture the request saw already cropped is only resized.
        None for runs whose client did not report its tiles, and for requests without that picture."""
        record = _read_json(self._run_dir(run_name) / "run.json") or {}
        tile_shape = (record.get("policy_tiles") or {}).get(role)
        data = self.observation_image(run_name, request, role)
        if tile_shape is None or data is None:
            return None
        import cv2

        from optimist_core import video_observation as _video_observation

        image = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if not (self.views(run_name, request) or {}).get("cropped"):
            if record.get("policy_source_frame_size"):
                image = _video_observation.resize_frame(image, *record["policy_source_frame_size"])
            window = (record.get("policy_crops") or {}).get(role)
            if window is not None:
                image = _video_observation.crop_frame_to_window(image, tuple(window))
        tile_height, tile_width = tile_shape
        # `compose_policy_camera_tiles` resizes with torch, which the console's environment lacks. OpenCV's bilinear
        # resize on the same [0, 1] floats samples the same pixels and lands within one intensity level of it.
        tile = cv2.resize(image.astype(np.float32) / 255.0, (tile_width, tile_height), interpolation=cv2.INTER_LINEAR)
        tile = np.clip(tile * 255.0, 0, 255).astype(np.uint8)
        return cv2.imencode(".png", cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))[1].tobytes()

    def views(self, run_name: str | None, request: int) -> dict[str, Any] | None:
        """Which pictures request `request` looked at: the planner's own, or the checker's views."""
        path = self._run_dir(run_name) / f"request-{request:04d}" / "observation.json"
        try:
            seen = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        seen_by = _seen_by(seen, _checker_view(path.parent))
        return None if seen_by is None else {"request": request, **seen_by}

    def planner_turns(self, run_name: str | None, request: int) -> list[dict[str, Any]]:
        return self._planner_turns(self._run_dir(run_name), request)

    def _turn_dir(self, run_name: str | None, request: int, turn: str) -> pathlib.Path:
        if not re.fullmatch(r"[A-Za-z0-9_.]+(-[A-Za-z0-9_.]+)*-[0-9]{2,}", turn):
            raise KeyError(f"No model turn {turn!r}.")
        turn_dir = self._run_dir(run_name) / f"request-{int(request):04d}" / turn
        if not turn_dir.is_dir():
            raise KeyError(f"No model turn {turn!r} in request {request}.")
        return turn_dir

    def turn_exchange(self, run_name: str | None, request: int, turn: str) -> dict[str, Any]:
        """One model turn exactly as it was sent and answered, from the files the provider saved (see
        `planner/providers.py`): the messages with their pictures (as links to `turn_file`), the provider's request
        settings and schema, and the reply, reasoning, raw response and CLI logs. Reads every provider's layout, old
        runs' included: a chat request (`request.json`), a CLI prompt (`prompt.txt` with attachments) or neither."""
        turn_dir = self._turn_dir(run_name, request, turn)
        files = sorted(path.name for path in turn_dir.iterdir() if path.is_file())
        exchange: dict[str, Any] = {"turn": turn, "files": files, "status": _read_json(turn_dir / "status.json")}
        sent = _read_json(turn_dir / "request.json")
        if isinstance(sent, dict) and isinstance(sent.get("messages"), list):
            exchange["messages"] = _chat_messages(sent)
            exchange["settings"] = {key: value for key, value in sent.items() if key != "messages"}
        elif isinstance(sent, dict):
            exchange["settings"] = sent
        if "prompt.txt" in files:
            prompt = (turn_dir / "prompt.txt").read_text(errors="replace")
            attachments = [name for name in files if name.startswith("attachment-")]
            exchange["prompt"] = prompt
            exchange.setdefault("messages", _cli_messages(prompt, attachments))
        elif "messages" not in exchange:
            attachments = [name for name in files if name.startswith("attachment-")]
            if attachments:
                exchange["messages"] = [
                    {"role": "user", "parts": [{"type": "image", "file": name} for name in attachments]}
                ]
        if "schema.json" in files:
            exchange["schema"] = (turn_dir / "schema.json").read_text(errors="replace")
        for name, key in (("response.json", "response"), ("reply.json", "reply"), ("thinking.txt", "reasoning")):
            if name in files:
                exchange[key] = (turn_dir / name).read_text(errors="replace")
        response = _read_json(turn_dir / "response.json")
        if isinstance(response, dict):  # a chat endpoint: its message, and its reasoning when it returned one
            try:
                message = response["choices"][0]["message"]
                exchange.setdefault("reply", message.get("content"))
                exchange.setdefault("reasoning", message.get("reasoning") or message.get("reasoning_content"))
            except (KeyError, IndexError, TypeError):
                tool = next((part for part in response.get("content") or [] if part.get("type") == "tool_use"), None)
                if tool is not None:
                    exchange.setdefault("reply", json.dumps(tool.get("input")))
        exchange["logs"] = [name for name in files if name.endswith(".log")]
        return exchange

    def turn_file(self, run_name: str | None, request: int, turn: str, name: str | None,
                  image: int | None) -> tuple[bytes, str] | None:  # fmt: skip
        """A file a model turn saved (`name`), or the `image`-th picture inside its chat request, with its type."""
        turn_dir = self._turn_dir(run_name, request, turn)
        if image is not None:
            urls = _data_urls(_read_json(turn_dir / "request.json"))
            if not 0 <= image < len(urls):
                return None
            header, encoded = urls[image].split(",", 1)
            return base64.b64decode(encoded), header.removeprefix("data:").split(";", 1)[0]
        if name is None or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not (turn_dir / name).is_file():
            return None
        kind = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".json": "application/json"}
        return (turn_dir / name).read_bytes(), kind.get(pathlib.Path(name).suffix.lower(), "text/plain; charset=utf-8")

    # ------------------------------------------------------------ ASPIRE

    def aspire_call(self, run_name: str | None, request: int) -> dict[str, Any]:
        """One ASPIRE tool call as the page shows it: its arguments (a `python` call's code), its output (stdout,
        error, the pictures the agent was shown) once it returned, and every rig call the code made, with the files
        each saved (`aspire_file`) and, for `execute`, the commanded and measured trajectories."""
        record = self._run_dir(run_name) / f"request-{int(request):04d}"
        sent = _read_json(record / "input.json") or {}
        call: dict[str, Any] = {"request": request, "tool": sent.get("tool"), "arguments": sent.get("arguments")}
        result = _read_json(record / "result.json")
        call["finished"] = result is not None
        if isinstance(result, dict):
            call.update(_aspire_output(sent.get("tool"), result))
        calls = record / "rig_calls"
        call["rig_calls"] = [
            _aspire_rig_call(calls, path) for path in sorted(calls.glob("[0-9][0-9]-*.json")) if calls.is_dir()
        ]
        return call

    def aspire_file(self, run_name: str | None, request: int, name: str) -> tuple[bytes, str] | None:
        """A picture an ASPIRE tool call saved: one shown to the agent (`image-N`) or one a rig call kept."""
        if not _ASPIRE_FILE.fullmatch(name):
            return None
        path = self._run_dir(run_name) / f"request-{int(request):04d}" / name
        if not path.is_file():
            return None
        return path.read_bytes(), "image/png" if name.endswith(".png") else "image/jpeg"

    def aspire_narration(self, run_name: str | None) -> list[dict[str, Any]]:
        """What an ASPIRE agent said and called, in order, from its transcript: {time, episode, kind (text, thinking
        or tool), text, request (the tool call it led to, or None while the agent is still on it)}."""
        run_dir = self._run_dir(run_name)
        path = run_dir / "transcript.jsonl"
        if not path.is_file():
            return []
        with self._lock:
            offset, items = self._narration.get(run_dir.name, (0, []))
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
        complete = data[: data.rfind(b"\n") + 1]
        new_items = list(items)
        for line in complete.splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            new_items.extend(_narration_items(record))
        with self._lock:
            self._narration[run_dir.name] = (offset + len(complete), new_items)
        starts = collections.deque(
            (self._time(event), event["request"])
            for event in self._read_events(run_dir)
            if event.get("event") == "aspire_tool_start" and "request" in event
        )
        out = [{**item, "request": None} for item in new_items]
        tool_items = [item for item in out if item["kind"] == "tool" and item["harness_tool"]]
        # Each harness tool call in the transcript is the first request recorded after it and before the next one (a
        # call the harness refused records none). The transcript's clock runs slightly ahead of the request's.
        for index, item in enumerate(tool_items):
            following = tool_items[index + 1]["time"] if index + 1 < len(tool_items) else float("inf")
            while starts and starts[0][0] < item["time"] - 1.0:
                starts.popleft()
            if starts and starts[0][0] < following:
                item["request"] = starts.popleft()[1]
        # Words belong to the tool call that follows them in the same episode.
        following = None
        for item in reversed(out):
            if item["kind"] == "tool":
                following = (item["episode"], item["request"])
            elif following is not None and following[0] == item["episode"]:
                item["request"] = following[1]
            else:
                following = None
        return out


# =============================================================================
# The session: start and drive a trial from the page


# What a session's console is waiting for, by the prompt its client printed (prompts end without a newline).
SESSION_PROMPTS = (("outcome", "Episode outcome:"),)
# The console line each page command types: Enter starts an episode (between episodes), p pauses or resumes one, r homes
# the arms and rest puts them down between episodes, q ends an episode or, between episodes, the trial; the outcome
# question takes s (success), f (failure) or Enter.
SESSION_KEYS = {
    "run": "",
    "hold": "p",
    "reset": "r",
    "rest": "rest",
    "quit": "q",
    "end_rollout": "q",
    "yes": "s",
    "no": "f",
    "skip": "",
}
# The catalog providers an ASPIRE session can run: the agent CLIs, and OpenAI-compatible models through its chat agent.
ASPIRE_PROVIDERS = (_providers.ClaudeCli, _providers.CodexCli, _providers.AgyCli, _providers.OpenAICompatible)
# The commands an ASPIRE session takes (`aspire.py` runs no pauses, rests or live settings); `reset` homes the
# arms.
ASPIRE_COMMANDS = ("run", "reset", "quit", "end_rollout", "yes", "no", "skip")
# The commands the page shows as under way until the session's output says they were done: each
# one's label and the lines that mark it done (`quit` is done when the session exits).
ACKNOWLEDGED_COMMANDS = {
    "run": ("Starting the episode", (" running · settings: ",)),
    "reset": ("Homing the arms", ("Home reached", "Press Enter to start episode")),
    "end_rollout": ("Ending the episode", ("Episode outcome:",)),
    "quit": ("Ending the session", ()),
}
# How much of the end of an ASPIRE run's events the page reads for what the rig is busy with.
_RIG_ACTIVITY_TAIL_BYTES = 256 * 1024
# The ASPIRE harness: Optimist in a code kernel, with physical steps.
ASPIRE_HARNESSES = ("aspire_optimist",)
# ASPIRE ablations and their defaults: segment_object on, and Optimist on, returning its whole imagination.
ASPIRE_ABLATIONS = {"segment_object": True, "optimist": True, "optimist_actions": "full", "optimist_video": "frames"}


def skill_harness(harness: str, ablations: Any) -> str:
    """The harness whose skill lineage family a session learns in: the Optimist harness with Optimist turned off is
    its own family (`aspire_code`), since its skills cannot mention Optimist."""
    if harness == "aspire_optimist" and (ablations or {}).get("optimist", True) is False:
        return "aspire_code"
    return harness


# Where a session is, by its client's console lines: between episodes or in one.
PHASE_LINES = (("between", "Press Enter to start episode"), ("running", " running · settings: "))
# The client's between-episode prompt carries this while starting the next episode homes the arms first.
HOME_FIRST_MARK = "(homes the arms first)"
# An ASPIRE episode's end and why (`aspire.py`): the agent finished, the operator ended it, or an agent error.
_EPISODE_ENDED = re.compile(r"Episode \d+ ended: (.+)")
# The client's lines for an episode starting and for a chunk it refused to run (`client.py`), and how many of an
# episode's refusal reasons the page lists.
_EPISODE_RUNNING = re.compile(r"^Episode (?P<index>\d+) running · settings: (?P<settings>.*?)(?: · task: .*)?$")
_REJECTED_CHUNK = re.compile(r"^Chunk \S+ rejected \((?P<reason>.*)\)(?:; asking again| and the episode paused)")
_LISTED_REJECTIONS = 20
# An ASPIRE session's lines while it rewrites its task skill after a labelled episode (`aspire_skills`).
_SKILL_UPDATING = "Updating the task skill"
_SKILL_UPDATED = re.compile(r"^Skill \S+ v\d+: ")
_SKILL_FAILED = "Skill update failed"
# `set NAME VALUE` lines the client takes: its own best of N, and the planner side's settings it forwards.
RIG_SET_NAMES = ("server", "n", "chunks", "seed")
PLANNER_SET_NAMES = ("planner", "effort", "checker", "until", "failcheck", "showchecks", "nowonly", "steps")
STATUS_REFRESH_S = 15.0
_ERROR_PREFIXES = ("Model setup failed", "Refused:", "Arm test refused:", "Robot fault:")
# The setup client's console line for each Setup page command (`preflight/setup_mode.py`).
SETUP_KEYS = {"arm_test": "arm_test", "stop": "p", "home": "home", "go_start": "go_start", "quit": "q"}


def rig_activity(events_path: pathlib.Path) -> dict | None:
    """What an ASPIRE session's rig is busy with, from its run's events (`events_path`): the oldest rig call (or
    homing) under way, else the oldest agent tool call under way, as {"what", "since"} (epoch seconds); None when it
    is idle or there are no events yet."""
    try:
        with events_path.open("rb") as events:
            start = max(0, events.seek(0, os.SEEK_END) - _RIG_ACTIVITY_TAIL_BYTES)
            events.seek(start)
            lines = events.read().decode(errors="replace").splitlines()
    except FileNotFoundError:
        return None
    if start > 0:
        lines = lines[1:]  # the tail starts mid-line
    rig: dict[tuple, dict] = {}
    tools: dict[tuple, dict] = {}
    for line in lines:
        try:
            entry = json.loads(line)
            kind, since = entry["event"], dt.datetime.fromisoformat(entry["time"]).timestamp()
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if kind == "aspire_rig_call_start":
            rig[("rig", entry.get("op"), entry.get("number"))] = {
                "what": entry.get("message") or f"rig.{entry.get('op')}",
                "since": since,
            }
        elif kind == "aspire_rig_call":
            rig.pop(("rig", entry.get("op"), entry.get("number")), None)
        elif kind == "aspire_home_start":
            rig[("home",)] = {"what": "Homing the arms", "since": since}
        elif kind == "aspire_home_end":
            rig.pop(("home",), None)
        elif kind == "aspire_tool_start":
            tools[("tool", entry.get("id"))] = {"what": f"the agent's {entry.get('tool')} tool", "since": since}
        elif kind in ("aspire_tool_end", "aspire_tool_error"):
            tools.pop(("tool", entry.get("id")), None)
        elif kind in ("aspire_episode_start", "aspire_episode_end"):
            rig.clear()
            tools.clear()
    busy = list(rig.values()) or list(tools.values())
    return min(busy, key=lambda activity: activity["since"]) if busy else None


class Session:
    """One trial (the launcher's live mode) run as a child of the console, its terminal a pipe the page writes to.

    The rig client stays up across episodes: `task` switches the planner's task in place. The page answers the
    client's questions (camera check, homing, reset, episode outcome) the way an operator at its terminal would;
    nothing is confirmed automatically."""

    def __init__(self, rig_path: pathlib.Path, models_path: pathlib.Path, runs_dir: pathlib.Path,
                 index_dir: pathlib.Path, *, popen: Callable[..., subprocess.Popen] = subprocess.Popen) -> None:  # fmt: skip
        self.rig_path = pathlib.Path(rig_path).expanduser().resolve()
        self.models_path = pathlib.Path(models_path).expanduser().resolve()
        self.runs_dir = pathlib.Path(runs_dir).expanduser()
        self.index_dir = pathlib.Path(index_dir).expanduser()
        self.rig = _config.load_rig(self.rig_path)
        self.catalog = _providers.load_catalog(self.models_path)
        self._popen = popen
        self._files = RigFiles(self.rig.client.ssh or "local")
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._log: collections.deque[str] = collections.deque(maxlen=400)
        self._partial = ""
        self._awaiting: str | None = None
        self._aspire_dir: pathlib.Path | None = None
        self._run_name: str | None = None
        self._settings: dict[str, Any] | None = None
        self._task: str | None = None
        self._rejections: list[str] = []
        # The running or last episode: its number and the settings it ran with (the rig side's, from the client's
        # line, and the planner side's live values when it started).
        self._episode: dict[str, Any] | None = None
        self.rubrics = _grading.RubricStore(_launcher.DATA_HOME / "rubrics.json")
        self.graphs = _launcher.task_graphs()
        # The baking model reads the policy's step conventions with this rig's text, as the trial's planner does.
        _guide.configure(self.rig.robot, self.rig.description, self.rig.camera_descriptions)
        self.tasks = _task_review.TaskReview(
            self._files, self.runs_dir, self.rig.client.ssh or "local", self.graphs,
            _launcher.DATA_HOME / "checker_references",
            model=self.rig.planner or _providers.defaults().get("planner", ""),
            default_instructions=self.rig.planner_instructions,
        )  # fmt: skip
        # The planner instructions the session's planner holds: those it started with, then the last ones sent.
        self._instructions = ""
        self._exit: int | None = None
        self._started: float | None = None
        self._lines_seen = 0
        self._answered_line = -1
        self._phase: str | None = None
        self._paused = False
        # Between episodes: whether starting the next one homes the arms first, and the move the arms are making now
        # (shown as the session's state), if any.
        self._needs_home = False
        self._moving: str | None = None
        # The skill update after an ASPIRE episode: {"state": updating|updated|failed, "since" or "message"}.
        self._skill: dict | None = None
        # Why the last ASPIRE episode ended, shown with its outcome question until the next episode starts.
        self._episode_end: str | None = None
        # The last `ACKNOWLEDGED_COMMANDS` command sent and not yet done: {"command", "label", "since", "after"} (the
        # session-wide index of the first line that can mark it done).
        self._sent: dict | None = None
        # Each `set` sent and not yet answered by the client: its name and the live value it replaced, restored if the
        # client refuses it.
        self._set_answers: collections.deque[tuple[str, str | None]] = collections.deque()
        self._robot: dict[str, Any] | None = None
        self._robot_checked = 0.0
        self._robot_checking = False
        # "trial" (the launcher's live mode) or "setup" (its setup mode, for the Setup page).
        self._mode = "trial"
        self._setup: dict[str, Any] = {}
        self._setup_frames: dict[str, bytes] = {}
        # Where finished trials go in GCS, when the rig file says (`uploads.start()` begins the background work).
        self.uploads = (
            None
            if self.rig.uploads is None
            else _uploads.Uploader(self.rig.uploads, self.runs_dir, self.rig.client.ssh or "local")
        )
        # Everything the trial prints, time-stamped, in its run directory's transcript; lines wait here until the
        # launcher names that directory.
        self._transcript: IO[str] | None = None
        self._transcript_pending: list[str] = []

    # ------------------------------------------------------- robot processes

    def _check_robot(self) -> None:
        try:
            status = json.loads(self._files.run(self.rig.client.status_command, timeout_s=30))
        except (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            status = {"error": str(error)}
        with self._lock:
            self._robot, self._robot_checked, self._robot_checking = status, time.time(), False

    def _robot_status(self) -> dict[str, Any] | None:
        """The rig's last process status (`client.status_command`, refreshed in the background); lock held."""
        command = self.rig.client.status_command
        if command and not self._robot_checking and time.time() - self._robot_checked > STATUS_REFRESH_S:
            self._robot_checking = True
            threading.Thread(target=self._check_robot, name="rig-status", daemon=True).start()
        return self._robot

    # -------------------------------------------------------------- options

    def calibration_board(self) -> pathlib.Path | None:
        """The rig's printable calibration board, when it has one."""
        return self.rig.calibration_board_path()

    def options(self) -> dict[str, Any]:
        """What the page offers: the catalog's models, the rig's servers and presets, and recent tasks."""
        defaults = _providers.defaults()
        history_path = _launcher.DATA_HOME / "task_history"
        history = [line.strip() for line in history_path.read_text().splitlines()] if history_path.exists() else []
        return {
            "rig": self.rig.name,
            "rig_path": str(self.rig_path),
            "robot": self.rig.robot,
            "aspire_models": [name for name, model in self.catalog.items() if isinstance(model, ASPIRE_PROVIDERS)],
            "models": [provider.describe() for provider in self.catalog.values()],
            "defaults": {
                "planner": self.rig.planner or defaults.get("planner", ""),
                "checker": self.rig.checker or defaults.get("checker", ""),
            },
            "rig_checkers": list(self.rig.client.rig_checkers),
            "steps": list(_settings.STEP_MODES),
            "servers": [dataclasses.asdict(server) for server in self.rig.servers],
            "default_server": self.rig.default_server,
            "until_max_chunks": self.rig.until_max_chunks,
            "presets": list(self.rig.presets),
            "rubrics": self.rubrics.all(),
            "graph_tasks": self.graphs.tasks(),
            "planner_instructions": self.rig.planner_instructions,
            "task_presets": [dataclasses.asdict(preset) for preset in self.rig.task_presets],
            "crop_presets": [dataclasses.asdict(preset) for preset in self.rig.crop_presets],
            "levels_label": self.rig.levels_label,
            "levels": [self._level_option(level) for level in self.rig.levels],
            "history": [task for task in dict.fromkeys(reversed(history)) if task][:20],
            "status": bool(self.rig.client.status_command),
            "calibration_board": bool(self.rig.calibration_board),
            "setup": self.setup_status(),
            "arm_test_questions": [
                {"id": key, "question": question, "cause": cause}
                for key, (question, cause) in _record.ARM_TEST_QUESTIONS.items()
            ],
        }

    def _level_option(self, level: _config.Level) -> dict[str, Any]:
        """A level as the page's start settings, with what keeps it from starting here (a model not in the catalog)."""
        missing = [name for name in (level.planner, level.checker)
                   if name not in self.catalog and name not in self.rig.client.rig_checkers]  # fmt: skip
        described = ("name", "group", "note", "planner_tier", "policy_tier", "recommended")
        settings = {key: value for key, value in dataclasses.asdict(level).items() if key not in described}
        return {
            "name": level.name,
            "group": level.group or self.rig.levels_label,
            "note": level.note,
            "planner_tier": level.planner_tier,
            "policy_tier": level.policy_tier,
            "recommended": level.recommended,
            "settings": {**settings, "chunks": level.chunks or self.rig.until_max_chunks},
            "unavailable": f"not in the model catalog: {', '.join(missing)}" if missing else "",
        }

    # ---------------------------------------------------------------- start

    def launcher_argv(self, settings: dict[str, Any]) -> list[str]:
        """The launcher command for the page's settings; raises ValueError for a setting the trial would refuse."""
        task = " ".join(str(settings.get("task", "")).split())
        if not task:
            raise ValueError("Type a task first.")

        harness = settings.get("harness", "planner")
        if harness in ASPIRE_HARNESSES:
            model = self.catalog.get(settings.get("planner", ""))
            if not isinstance(model, ASPIRE_PROVIDERS):
                raise ValueError(
                    "Select a model ASPIRE can run: a Claude, Codex or Antigravity CLI, or an OpenAI-compatible model."
                )
            effort = str(settings.get("effort", "low"))
            if effort not in model.efforts or effort == "none":
                raise ValueError(f"Unsupported ASPIRE effort for {model.name}: {effort}")
            python = _config.ASPIRE_HOME / "aspire-env/bin/python"
            if not python.is_file():
                raise ValueError(f"The ASPIRE environment is missing at {python}.")
            provider = {
                _providers.ClaudeCli: "claude_cli",
                _providers.CodexCli: "codex_cli",
                _providers.AgyCli: "agy_cli",
                _providers.OpenAICompatible: "openai_compatible",
            }[type(model)]
            if provider == "claude_cli":
                try:
                    _config.claude_binary()
                except FileNotFoundError as error:
                    raise ValueError(str(error)) from error
            server = str(settings.get("server") or self.rig.default_server)
            if server not in {s.name for s in self.rig.servers}:
                raise ValueError(
                    f"Pick one of the rig's policy servers ({', '.join(s.name for s in self.rig.servers)})."
                )
            index_dir = next((d for d in (self.index_dir, _config.ASPIRE_HOME) if (d / "flora.sqlite").is_file()), None)
            if index_dir is None:
                raise ValueError(
                    f"No flora.sqlite in {self.index_dir} or {_config.ASPIRE_HOME}: Optimist needs search_flora."
                )
            optimist = ["--server", server, "--index-dir", str(index_dir)]
            demonstration = str(settings.get("demonstration") or "").strip()
            if demonstration:
                video = pathlib.Path(demonstration).expanduser()
                if video.suffix.lower() != ".mp4" or not video.is_file():
                    raise ValueError(f"No mp4 at {video} on this computer for the demonstration.")
                optimist += ["--demonstration", str(video)]
            return [
                str(python),
                "-m",
                "apps.planner_harness.aspire_optimist",
                "--rig",
                str(self.rig_path),
                *optimist,
                "--provider",
                provider,
                "--model",
                model.model,
                "--effort",
                effort,
                "--task",
                task,
                "--instructions",
                str(settings.get("instructions", "")),
                *self._learning_args(
                    settings.get("learning"), provider, task, skill_harness(harness, settings.get("ablations"))
                ),
                *self._ablation_args(settings.get("ablations"), provider, harness),
            ]
        if harness != "planner":
            raise ValueError(f"Unknown harness {harness!r}.")

        def flag(key: str, *, default: bool) -> bool:
            return bool(settings.get(key, default))

        def on_off(key: str, *, default: bool) -> str:
            return "on" if flag(key, default=default) else "off"

        planner = _settings.Settings(
            planner=str(settings.get("planner", "")),
            planner_effort=str(settings.get("effort") or "low"),
            checker=str(settings.get("checker", "")),
            until=flag("until", default=True),
            fail_check=flag("fail_check", default=True),
            show_checks=flag("show_checks", default=True),
            now_only=flag("now_only", default=False),
            steps=str(settings.get("steps") or "flora"),
            graph=flag("graph", default=False),
            instructions=str(settings.get("instructions") or "").strip(),
        )
        if planner.checker in _settings.RIG_CHECKERS and planner.checker not in self.rig.client.rig_checkers:
            raise ValueError(f"The {self.rig.name} rig has no {planner.checker} checker.")
        planner.validate(self.catalog)
        if planner.graph and self.graphs.get(task) is None:
            raise ValueError("This task has no task graph: bake one on the Tasks page, or untick the task graph.")
        server = str(settings.get("server") or self.rig.default_server)
        if server not in {s.name for s in self.rig.servers}:
            raise ValueError(f"Pick one of the rig's policy servers ({', '.join(s.name for s in self.rig.servers)}).")
        options = _launcher.rig_options(
            self.rig, server, candidates=int(settings.get("candidates") or 0) or None,
            until_max_chunks=int(settings.get("chunks") or 0) or None,
        )  # fmt: skip
        return [
            sys.executable, "-m", "apps.planner_harness.launcher", "live",
            "--rig", str(self.rig_path), "--models", str(self.models_path),
            "--runs-dir", str(self.runs_dir), "--index-dir", str(self.index_dir), "--task", task,
            "--planner", planner.planner, "--effort", planner.planner_effort, "--checker", planner.checker,
            "--until", on_off("until", default=True), "--fail-check", on_off("fail_check", default=True),
            "--show-checks", on_off("show_checks", default=True), "--now-only", on_off("now_only", default=False),
            "--steps", planner.steps, "--graph", on_off("graph", default=False), "--server", options.server.name, "--candidates", str(options.candidates),
            "--chunks", str(options.until_max_chunks), "--instructions", planner.instructions,
            "--seed-history", on_off("seed_history", default=False),
        ]  # fmt: skip

    @staticmethod
    def _ablation_args(ablations: Any, provider: str, harness: str) -> list[str]:
        """The ASPIRE harness flags for a session's ablations: tools turned off and, with Optimist, what it returns
        of its imagined actions and futures (`ASPIRE_ABLATIONS` holds the defaults)."""
        ablations = {**ASPIRE_ABLATIONS, **(ablations or {})}
        if set(ablations) != set(ASPIRE_ABLATIONS):
            raise ValueError(f"Unknown ablations {sorted(set(ablations) - set(ASPIRE_ABLATIONS))}.")
        flags = []
        if not isinstance(ablations["segment_object"], bool):
            raise ValueError("The segment_object ablation is on or off.")
        if not ablations["segment_object"]:
            flags.append("--no-segment-object")
        if not isinstance(ablations["optimist"], bool):
            raise ValueError("The optimist ablation is on or off.")
        optimist = {key: ablations[key] for key in ("optimist", "optimist_actions", "optimist_video")}
        if not ablations["optimist"]:
            if {**optimist, "optimist": True} != {key: ASPIRE_ABLATIONS[key] for key in optimist}:
                raise ValueError("Optimist's returned actions and video are ablations of sessions with Optimist.")
            return [*flags, "--no-optimist"]
        if ablations["optimist_actions"] not in ("full", "waypoints", "none"):
            raise ValueError("Optimist's returned actions are full, waypoints or none.")
        if ablations["optimist_video"] not in ("frames", "summary", "none"):
            raise ValueError("Optimist's returned video is frames, summary or none.")
        if ablations["optimist_video"] == "summary" and provider not in _skills.LEARNING_PROVIDERS:
            raise ValueError("Summaries of Optimist's futures need a Claude or Codex planner.")
        return [*flags, "--optimist-actions", ablations["optimist_actions"],
                "--optimist-video", ablations["optimist_video"]]  # fmt: skip

    @staticmethod
    def _learning_args(learning: Any, provider: str, task: str, harness: str) -> list[str]:
        """`--learning` for an ASPIRE session that learns a task skill (see `aspire_skills`), or nothing."""
        if not learning or learning.get("mode", "off") == "off":
            return []
        if provider not in _skills.LEARNING_PROVIDERS:
            raise ValueError("Learning a task skill needs a Claude or Codex planner.")
        mode = learning.get("mode")
        if mode == "new":
            name = str(learning.get("name") or "").strip() or task[:48]
            return ["--learning", json.dumps({"mode": "new", "name": name})]
        if mode != "continue":
            raise ValueError(f"Unknown learning mode {mode!r}.")
        lineage = str(learning.get("lineage") or "")
        numbers = _skills.versions(_skills.SKILLS_HOME, lineage)
        _skills.check_family(_skills.SKILLS_HOME, lineage, harness)
        version = learning.get("version")
        if version is not None and int(version) not in numbers:
            raise ValueError(f"Skill lineage {lineage!r} has no version {version}.")
        return ["--learning", json.dumps({"mode": "continue", "lineage": lineage,
                                          "version": None if version is None else int(version)})]  # fmt: skip

    def start(self, settings: dict[str, Any]) -> str:
        auto_accept = settings.get("auto_accept", False)
        if not isinstance(auto_accept, bool) or (auto_accept and settings.get("harness") not in ASPIRE_HARNESSES):
            raise ValueError("Auto-accept is a boolean setting for ASPIRE sessions.")
        argv = self.launcher_argv(settings)
        task = argv[argv.index("--task") + 1]
        setup = self.setup_status()
        if not setup["complete"]:
            raise RuntimeError("Finish Setup first: the console needs the rig's cameras, crops and arms confirmed.")
        with self._lock:
            if self._process is not None:
                raise RuntimeError("A session is already running: end it first.")
            self._mode = "aspire" if settings.get("harness") in ASPIRE_HARNESSES else "trial"
            self._aspire_dir = None
            self._log.clear()
            self._partial, self._awaiting, self._run_name, self._exit = "", None, None, None
            if self._mode == "aspire":
                directory = _launcher.new_run_dir(self.runs_dir)
                self._run_name = directory.name
                self._aspire_dir = directory
                if "--learning" in argv:
                    # Create the new lineage or branch now, so the session (and the next one) extends it by name.
                    at = argv.index("--learning") + 1
                    lineage, _ = _skills.resolve(
                        _skills.SKILLS_HOME,
                        json.loads(argv[at]),
                        task,
                        harness=skill_harness(settings["harness"], settings.get("ablations")),
                    )
                    resolved = {"mode": "continue", "lineage": lineage, "version": None}
                    argv[at] = json.dumps(resolved)
                    settings = {**settings, "learning": resolved}
                trial_log.save_json(
                    directory / "run.json",
                    {
                        "harness": settings["harness"],
                        "rig": self.rig.name,
                        "robot": self.rig.robot,
                        "mode": "live",
                        "instruction": task,
                        "started": trial_log.timestamp(),
                        "planner": settings["planner"],
                        "model": argv[argv.index("--model") + 1],
                        "provider": argv[argv.index("--provider") + 1],
                        "planner_effort": argv[argv.index("--effort") + 1],
                        "auto_accept": auto_accept,
                        "settings": settings,
                        "models_file": str(self.models_path),
                        "rig_host": self.rig.client.ssh or "local",
                        "rig_rollout": f"{self.rig.client.rollouts}/aspire/{directory.name}",
                    },
                )
                argv.extend(["--record-dir", str(directory)])
                if auto_accept:
                    argv.append("--auto-accept")
            self._lines_seen, self._answered_line = 0, -1
            self._phase, self._paused, self._needs_home, self._moving = None, False, False, None
            self._skill, self._sent, self._episode_end = None, None, None
            self._set_answers.clear()
            self._settings, self._task, self._started = {**settings, "task": task}, task, time.time()
            self._rejections, self._episode = [], None
            self._instructions = argv[argv.index("--instructions") + 1]
            self._close_transcript()
            self._log.append("$ " + shlex.join(argv))
            self._transcribe(self._log[-1])
            self._process = self._popen(
                argv,
                cwd=_launcher.REPO_ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                start_new_session=True,
            )
            process = self._process
        history = _launcher.DATA_HOME / "task_history"
        history.parent.mkdir(parents=True, exist_ok=True)
        with history.open("a") as stream:
            stream.write(task + "\n")
        threading.Thread(target=self._read, args=(process,), name="session", daemon=True).start()
        return f"Starting a session on: {task}"

    # ---------------------------------------------------------------- setup

    def setup_status(self) -> dict[str, Any]:
        return _record.status(self.rig, _record.load(self.rig_path))

    def start_setup(self) -> str:
        """Run the rig client's setup mode for the Setup page: its checks, then the cameras and arms live."""
        argv = [sys.executable, "-m", "apps.planner_harness.launcher", "setup", "--rig", str(self.rig_path),
                "--models", str(self.models_path), "--runs-dir", str(self.runs_dir), "--index-dir", str(self.index_dir)]  # fmt: skip
        with self._lock:
            if self._process is not None:
                raise RuntimeError("A session is running: end it before Setup.")
            self._mode = "setup"
            self._log.clear()
            self._partial, self._awaiting, self._run_name, self._exit = "", None, None, None
            self._lines_seen, self._answered_line, self._phase, self._paused = 0, -1, None, False
            self._needs_home, self._moving = False, None
            self._settings, self._task, self._started = None, None, time.time()
            self._instructions = ""
            self._setup = {"checks": [], "checks_done": False, "layout": None, "state": None, "start_line": "",
                           "arm": "idle",
                           "arm_line": ""}  # fmt: skip
            self._setup_frames = {}
            self._log.append("$ " + shlex.join(argv))
            self._process = self._popen(argv, cwd=_launcher.REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                        start_new_session=True)  # fmt: skip
            process = self._process
        threading.Thread(target=self._read, args=(process,), name="setup", daemon=True).start()
        return "Starting the setup client"

    def setup_frame(self, role: str) -> bytes | None:
        with self._lock:
            return self._setup_frames.get(role)

    def _setup_line(self, line: str) -> bool:
        """Caller holds the lock: take in one of the setup client's lines; True for stream lines kept out of the log."""
        if line.startswith("Setup frame "):
            _, _, role, data = line.split(" ", 3)
            with contextlib.suppress(ValueError):
                self._setup_frames[role] = base64.b64decode(data)
            return True
        if line.startswith("Setup state "):
            self._setup["state"] = json.loads(line.removeprefix("Setup state "))
            return True
        if line.startswith("Setup check "):
            self._setup["checks"].append(json.loads(line.removeprefix("Setup check ")))
            return True
        if line.startswith(("Start pose: ", "Start pose refused")):
            self._setup["start_line"] = line.removeprefix("Start pose: ")
            return False
        if line.startswith("Arm test refused"):
            self._setup["arm"], self._setup["arm_line"] = "refused", line
            return False
        if line.startswith("Arm test: "):
            text = line.removeprefix("Arm test: ")
            self._setup["arm"] = {"done": "done", "stopped": "stopped"}.get(text, "running")
            self._setup["arm_line"] = text
            return False
        if not line.startswith(("Setup checks done ", "Setup layout ")):
            return False
        try:
            if line.startswith("Setup checks done "):
                failed = json.loads(line.removeprefix("Setup checks done "))["failed"]
                self._setup["checks_done"] = True
                _record.save(self.rig_path, _record.note_checks(self.rig, _record.load(self.rig_path), failed))
            else:
                layout = json.loads(line.removeprefix("Setup layout "))
                self._setup["layout"] = layout
                record = _record.note_frames(self.rig, _record.load(self.rig_path), layout["frames"])
                _record.save(self.rig_path, record)
        except OSError as error:
            self._log.append(f"Could not save the Setup record ({_config.setup_path(self.rig_path)}): {error}")
        return True

    def setup_confirm(self, item: str, answers: dict[str, Any] | None = None) -> str:
        if item == "arm_test":
            questions = _record.ARM_TEST_QUESTIONS
            if sorted(answers or {}) != sorted(questions) or not all(answers[key] is True for key in questions):
                raise ValueError(
                    "Every arm test answer must be yes to confirm it; fix the causes shown and run it again."
                )
        with self._lock:
            _record.save(self.rig_path, _record.confirm(self.rig, _record.load(self.rig_path), item, answers))
        return {"cameras": "Cameras confirmed", "colors": "Colours confirmed", "crops": "Crops confirmed",
                "arm_test": "Arm test confirmed"}[item]  # fmt: skip

    def setup_crops(self, crops: dict[str, list[float]]) -> str:
        with self._lock:
            layout = (self._setup.get("layout") or {}).get("crops")
            aspects = {role: entry["aspect"] for role, entry in layout.items()} if layout else None
            _record.save(self.rig_path, _record.set_crops(self.rig, _record.load(self.rig_path), crops, aspects))
            self.rig = _config.load_rig(self.rig_path)
        return "Crops saved: trials crop the cameras there"

    def setup_start_pose(self, pose: list[float] | None) -> str:
        """Save where every episode starts (None: the adapter's own home) and hand it to a running setup client."""
        with self._lock:
            _record.save(self.rig_path, _record.set_start_pose(self.rig, _record.load(self.rig_path), pose))
            self.rig = _config.load_rig(self.rig_path)
            process = self._process if self._mode == "setup" else None
            if process is not None and process.poll() is None:
                process.stdin.write(f"start_pose {json.dumps(pose)}\n".encode())
                process.stdin.flush()
        return "Start pose saved: every episode starts there" if pose is not None else "Start pose cleared"

    def setup_swap(self, first: str, second: str) -> str:
        """Swap which adapter cameras fill two roles, then restart the setup client so its pictures follow."""
        roles = list(_config.CAMERA_ROLES)
        if first not in roles or second not in roles or first == second:
            raise ValueError("Swap two different cameras.")
        with self._lock:
            if self._process is not None and self._process.poll() is None and self._mode != "setup":
                raise RuntimeError("A trial is running: end it before changing the cameras.")
            record = _record.load(self.rig_path)
            mapping = dict(record.get("camera_roles") or {role: role for role in roles})
            mapping[first], mapping[second] = mapping[second], mapping[first]
            _record.save(self.rig_path, _record.set_roles(self.rig, record, mapping))
            self.rig = _config.load_rig(self.rig_path)
            process = self._process
        if process is not None and process.poll() is None:
            self.send("quit")
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("The setup client did not stop; start Setup again.") from error
        self.start_setup()
        return f"Swapped {first.replace('_', ' ')} and {second.replace('_', ' ')}; the setup client restarted"

    def _read(self, process: subprocess.Popen[bytes]) -> None:
        assert process.stdout is not None
        while chunk := os.read(process.stdout.fileno(), 4096):
            with self._lock:
                text = (self._partial + chunk.decode(errors="replace")).replace("\r", "")
                *lines, self._partial = text.split("\n")
                for line in lines:
                    if self._mode == "setup" and self._setup_line(line):
                        continue
                    self._note(line, self._lines_seen)
                    self._note_set_answer(line)
                    self._note_rejection(line)
                    self._log.append(line)
                    self._transcribe(line)
                    self._lines_seen += 1
                if not self._partial.startswith("Setup "):
                    self._note(self._partial, self._lines_seen)
        with self._lock:
            if self._partial:
                self._log.append(self._partial)
                self._transcribe(self._partial)
                self._partial = ""
            # Publish the end of the session with its last output and exit code. The child
            # can exit before the reader drains its pipe.
            self._exit = process.wait()
            self._process = None
            if self._mode == "aspire" and self._aspire_dir is not None:
                (self._aspire_dir / "stopped").touch()
                trial_log.save_json(
                    self._aspire_dir / "exit.json",
                    {
                        "returncode": self._exit,
                        "finished": trial_log.timestamp(),
                    },
                )
            self._awaiting, self._sent = None, None
            self._transcribe(f"[console] the trial exited with code {self._exit}")
            self._close_transcript()
            finished = self._run_name if self._mode in ("trial", "aspire") else None
        if finished is not None and self.uploads is not None:
            self.uploads.request(finished)

    def _transcribe(self, line: str) -> None:
        """Caller holds the lock: one line of a trial's output into its transcript, stamped with when it arrived."""
        if self._mode not in ("trial", "aspire"):
            return
        stamp = dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        self._transcript_pending.append(f"{stamp} {line}\n")
        if self._transcript is None and self._run_name is not None:
            with contextlib.suppress(OSError):
                self._transcript = (self.runs_dir / self._run_name / _uploads.TRANSCRIPT_FILE).open("a")
        if self._transcript is not None:
            self._transcript.writelines(self._transcript_pending)
            self._transcript.flush()
            self._transcript_pending.clear()

    def _close_transcript(self) -> None:
        """Caller holds the lock."""
        if self._transcript is not None:
            self._transcript.close()
        self._transcript, self._transcript_pending = None, []

    def _note_rejection(self, line: str) -> None:
        """Caller holds the lock: the reasons the client gave this episode for chunks it refused to run (while it asks
        again, the arms hold still)."""
        if started := _EPISODE_RUNNING.match(line):
            self._rejections = []
            live = self._settings or {}
            planner_side = {key: live.get(f"live_{key}", live.get(key)) for key in ("planner", "effort")}
            self._episode = {"index": int(started["index"]), "settings": {**planner_side, "rig": started["settings"]}}
        elif rejected := _REJECTED_CHUNK.match(line):
            self._rejections.append(rejected["reason"])

    def _note_set_answer(self, line: str) -> None:
        """Caller holds the lock: the client answers each `set` in order; a refusal puts back the value it replaced, so
        the session's live values (what every page shows) stay the ones the trial runs."""
        refused = line.startswith("Refused:")
        answered = (
            refused
            or line.startswith("Planner side: ")
            or (line.startswith("Rig: ") and line.endswith("from the next request"))
        )
        if not answered or not self._set_answers or self._settings is None:
            return
        name, previous = self._set_answers.popleft()
        if refused:
            live = {key: value for key, value in self._settings.items() if key != f"live_{name}"}
            self._settings = live if previous is None else {**live, f"live_{name}": previous}

    def _note(self, line: str, index: int) -> None:
        """Caller holds the lock: what console line `index` says about the session. A prompt ends without a newline,
        so the client's next output is glued onto its line; a prompt at or before the last answered line is not asked
        again."""
        if line.startswith("Trial files"):
            self._run_name = pathlib.Path(line.split(maxsplit=2)[-1].strip()).name
        elif line.startswith(_SKILL_UPDATING):
            self._skill = {"state": "updating", "since": time.time()}
        elif line.startswith(_SKILL_FAILED):
            self._skill = {"state": "failed", "message": line}
        elif _SKILL_UPDATED.match(line):
            self._skill = {"state": "updated", "message": line}
        elif PHASE_LINES[1][1] in line:
            self._skill = None
        for phase, text in PHASE_LINES:
            if text in line:
                self._phase, self._paused = phase, False
        if PHASE_LINES[0][1] in line:
            self._needs_home, self._moving = HOME_FIRST_MARK in line, None
        elif line.startswith("Homing..."):
            self._moving = "Homing the arms…"
        elif line.startswith("Home reached") or PHASE_LINES[1][1] in line:
            self._moving = None
        if self._sent is not None and index >= self._sent["after"]:
            if any(mark in line for mark in ACKNOWLEDGED_COMMANDS[self._sent["command"]][1]):
                self._sent = None
        elif line.startswith("Resting..."):
            self._moving = "Putting the arms down…"
        ended = _EPISODE_ENDED.match(line)
        if ended:
            self._episode_end = ended.group(1).strip()
        elif PHASE_LINES[1][1] in line:
            self._episode_end = None
        if line.startswith("Paused:"):
            self._paused = True
        elif line.startswith("Resumed."):
            self._paused = False
        for awaiting, text in SESSION_PROMPTS:
            if text in line and index > self._answered_line:
                self._awaiting = awaiting

    # ------------------------------------------------------------- commands

    def _validate_set(self, text: str) -> str:
        words = text.split()
        names = RIG_SET_NAMES + PLANNER_SET_NAMES
        if len(words) != 2 or words[0] not in names or not re.fullmatch(r"[\w.\-:]+", words[1]):
            raise ValueError(f"Use: set {'|'.join(names)} VALUE")
        name, value = words
        if name == "server" and value not in {s.name for s in self.rig.servers}:
            raise ValueError(f"Servers: {', '.join(s.name for s in self.rig.servers)}.")
        if name == "n" and not (value.isdigit() and 1 <= int(value) <= 16):
            raise ValueError("Best of N takes 1 to 16 candidates.")
        if name == "chunks" and not (value.isdigit() and 1 <= int(value) <= 50):
            raise ValueError("The chunk cap takes 1 to 50.")
        if name in ("until", "failcheck", "showchecks", "nowonly", "seed") and value not in ("on", "off"):
            raise ValueError(f"{name} takes on or off.")
        if name == "steps" and value not in _settings.STEP_MODES:
            raise ValueError(f"steps takes {', '.join(_settings.STEP_MODES)}.")
        if name == "planner" and value not in self.catalog:
            raise ValueError(f"{value} is not in the model catalog.")
        if name == "checker" and value not in self.catalog and value not in self.rig.client.rig_checkers:
            raise ValueError(f"{value} is not in the model catalog.")
        return f"set {name} {value}"

    def send(self, command: str, text: str = "") -> str:
        """Write one console line: run, hold, reset, quit, end_rollout, yes, no, skip, `task` with the new task, `set`
        with NAME VALUE, or `grade` with the ended episode's grade as JSON (`{"stage": index or null, "outcome"}`)."""
        if command == "grade":
            return self._grade_ended_episode(text)
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None or process.stdin is None:
                raise RuntimeError("No session is running.")
            if self._mode == "aspire":
                if command == "approve_step" and self._aspire_dir is not None:
                    pending = self._aspire_pending()
                    if not pending or pending["id"] != text:
                        raise ValueError("This motion preview is no longer current.")
                    with (self._aspire_dir / f"{pending['id']}.approved").open("x") as decision:
                        decision.write(trial_log.timestamp() + "\n")
                    self._transcribe(f"[operator] Approved step {pending['id']}")
                    return "Approved this physical step"
                if command not in ASPIRE_COMMANDS:
                    raise ValueError("ASPIRE sessions take start, end and label episodes, and home the arms.")
            if self._mode == "setup":
                if command not in SETUP_KEYS:
                    raise ValueError(f"Setup takes {', '.join(SETUP_KEYS)}.")
                if command == "arm_test":
                    self._setup["arm"], self._setup["arm_line"] = "running", "starting"
                process.stdin.write((SETUP_KEYS[command] + "\n").encode())
                process.stdin.flush()
                if command == "go_start":
                    self._setup["start_line"] = "moving there"
                return {"arm_test": "Arm test started", "stop": "Stopping: the arms hold", "home": "Homing the arms",
                        "go_start": "Moving to the start pose", "quit": "Closing Setup"}[command]  # fmt: skip
            if command in ("run", "hold", "reset", "rest", "task", "set", "instructions") and self._awaiting:
                raise RuntimeError(f"Answer the {self._awaiting} question first.")
            if command in ("yes", "no", "skip") and not self._awaiting:
                raise RuntimeError("Nothing is waiting for an answer.")
            if command == "set":
                line = self._validate_set(text)
                if self._settings is not None:
                    name, value = line.split()[1:]
                    self._set_answers.append((name, self._settings.get(f"live_{name}")))
                    self._settings = {**self._settings, f"live_{name}": value}
            elif command == "task":
                text = " ".join(text.split())
                if not text:
                    raise ValueError("Type the task.")
                line, self._task = f"task {text}", text
            elif command == "instructions":
                self._instructions = text.strip()
                line = "instructions " + json.dumps(self._instructions)
            else:
                # q ends a running episode, or between episodes the session: the page names the two apart, so an
                # episode that just ended by itself does not turn "end episode" into the end of the session.
                if command == "end_rollout" and self._phase != "running":
                    raise RuntimeError("No episode is running.")
                if command == "quit" and self._phase == "running":
                    raise RuntimeError("An episode is running: end it first.")
                if command == "run" and self._phase == "running":
                    raise RuntimeError("An episode is already running.")
                if command == "hold" and self._paused:
                    line = ""  # A paused client resumes on Enter; its `p` only pauses a running episode.
                elif command in SESSION_KEYS:
                    line = SESSION_KEYS[command]
                else:
                    raise ValueError(f"Unknown command {command!r}.")
                if command in ("yes", "no", "skip"):
                    self._awaiting = None
                    self._answered_line = self._lines_seen
            process.stdin.write((line + "\n").encode())
            process.stdin.flush()
            if command in ACKNOWLEDGED_COMMANDS:
                self._sent = {"command": command, "label": ACKNOWLEDGED_COMMANDS[command][0], "since": time.time(),
                              "after": self._lines_seen}  # fmt: skip
        if command == "set":
            return f"Sent: {line}"
        if command == "instructions":
            return "Planner instructions sent: they apply from the planner's next turn"
        if command == "task":
            return f"Task: {text}" + (" (now)" if self._phase == "running" else " (next episode)")
        return {
            "run": "Run", "hold": "Resume" if self._paused else "Pause", "reset": "Reset asked", "rest": "Putting the arms down", "quit": "Ending the session",
            "end_rollout": "Ending the episode", "yes": "Marked a success", "no": "Marked a failure", "skip": "Left unlabelled",
        }[command]  # fmt: skip

    # -------------------------------------------------------------- grading

    def save_rubric(self, task: str, stages: Any) -> str:
        parsed = _grading.parse_stages(stages)
        self.rubrics.put(task, parsed)
        return f"Rubric saved: {len(parsed)} stages" if parsed else "Rubric removed"

    def _rollout_dir(self, run_name: str) -> str:
        """The rig computer's directory of a trial's recordings (the launcher's `run.json` names it)."""
        if not run_name or pathlib.Path(run_name).name != run_name:
            raise ValueError(f"No trial {run_name!r}.")
        record = _read_json(self.runs_dir / run_name / "run.json")
        if record is None:
            raise ValueError(f"No trial {run_name!r} in {self.runs_dir}.")
        if record.get("rig_host") != (self.rig.client.ssh or "local"):
            raise RuntimeError(f"Trial {run_name} ran on another rig computer ({record.get('rig_host')}).")
        if not record.get("rig_rollout"):
            raise RuntimeError(f"Trial {run_name} recorded no rollout directory, so its episodes have no files.")
        return record["rig_rollout"]

    def grades(self, run_name: str) -> dict[str, Any]:
        """A trial's episodes (task, settings, outcome, grade, and the rubric a regrade uses: the task's current one,
        else the one it was graded against), and the mean progress per task and settings."""
        found = self._files.episode_files(self._rollout_dir(run_name), ("episode", "outcome", "grade"))
        episodes = []
        for index in sorted(found):
            files = found[index]
            grade, started = files.get("grade"), files.get("episode", {})
            task = grade["task"] if grade else started.get("task", "")
            recorded = {"rig": started["settings"]} if "settings" in started else None
            if "planner" in started:
                recorded = {key: started.get(key) for key in ("planner", "effort", "rig")}
            settings = grade["settings"] if grade else recorded
            current = self.rubrics.get(task)
            episodes.append({
                "index": index,
                "task": task,
                "settings": settings,
                "settings_label": _grading.settings_label(settings),
                "outcome": grade["outcome"] if grade else files.get("outcome", {}).get("outcome"),
                "grade": grade,
                "rubric": _grading.stages_json(current) if current else (grade or {}).get("rubric"),
            })  # fmt: skip
        return {"run": run_name, "episodes": episodes, "summary": _grading.summarize(episodes)}

    def _write_episode_file(self, run_name: str, index: int, name: str, record: dict[str, Any]) -> dict[str, bytes]:
        """Replace one JSON file in an episode's directory on the rig computer (`grade.json`, `outcome.json`); returns
        {its path inside the rollout directory: what was written}."""
        relative = f"episodes/episode_{index:03d}/{name}"
        data = json.dumps(record, indent=1).encode()
        self._files.write(f"{self._rollout_dir(run_name)}/{relative}", data)
        return {relative: data}

    def _grade_ended_episode(self, text: str) -> str:
        """Answer the outcome question with a grade: write it to the episode's directory, then label the episode."""
        answer = json.loads(text or "{}")
        stage = answer.get("stage")
        if stage is not None and not isinstance(stage, int):
            raise ValueError("The stage is a stage's index, or null for none reached.")
        with self._lock:
            if self._awaiting != "outcome":
                raise RuntimeError("No episode is waiting for its grade.")
            run_name, episode, task = self._run_name, self._episode, self._task or ""
        if run_name is None or episode is None:
            raise RuntimeError("The client has not reported the episode yet.")
        stages = self.rubrics.get(task) or ()
        record = _grading.grade_record(
            task=task, stages=stages, stage=stage, outcome=str(answer.get("outcome")), settings=episode["settings"]
        )
        self._write_episode_file(run_name, episode["index"], "grade.json", record)
        self.send({"success": "yes", "failure": "no", "unlabelled": "skip"}[record["outcome"]])
        reached = record["stage_name"] or "no stage reached"
        return f"Episode {episode['index']}: {reached} (progress {record['progress']:g}), {record['outcome']}"

    def regrade(self, run_name: str, index: int, stage: int | None, outcome: str) -> str:
        """Grade an earlier episode again (or for the first time): its `grade.json` and the client's `outcome.json`."""
        with self._lock:
            if (
                self._awaiting == "outcome"
                and run_name == self._run_name
                and (self._episode or {}).get("index") == index
            ):
                raise RuntimeError("This episode's outcome question is open: answer it in the session panel.")
        episode = next((e for e in self.grades(run_name)["episodes"] if e["index"] == index), None)
        if episode is None:
            raise ValueError(f"Trial {run_name} has no episode {index}.")
        stages = _grading.parse_stages(episode["rubric"]) if episode["rubric"] is not None else ()
        if not stages:
            if outcome not in _grading.OUTCOMES or stage is not None:
                raise ValueError("Choose an outcome for this trial or define a rubric to grade stages.")
            written = self._write_episode_file(
                run_name, index, "outcome.json", {"outcome": outcome, "labelled_at": time.time()}
            )
            if self.uploads is not None and (self.runs_dir / run_name / "exit.json").is_file():
                self.uploads.request_labels(run_name, written)
            return f"Episode {index}: {outcome}"
        record = _grading.grade_record(
            task=episode["task"], stages=stages, stage=stage, outcome=outcome, settings=episode["settings"]
        )
        written = self._write_episode_file(run_name, index, "grade.json", record)
        written |= self._write_episode_file(
            run_name, index, "outcome.json", {"outcome": outcome, "labelled_at": time.time()}
        )
        if self.uploads is not None and (self.runs_dir / run_name / "exit.json").is_file():
            self.uploads.request_labels(run_name, written)
        return f"Episode {index} regraded: {record['stage_name'] or 'no stage reached'}, {outcome}"

    def _aspire_pending(self) -> dict | None:
        directory = self._aspire_dir
        if directory is None or (directory / "stopped").exists():
            return None
        try:
            proposal = json.loads((directory / "pending.json").read_text())
        except FileNotFoundError:
            return None
        return None if (directory / f"{proposal['id']}.approved").exists() else proposal

    def state(self) -> dict[str, Any]:
        with self._lock:
            running = self._process is not None
            errors = [
                line
                for line in self._log
                if line.startswith(_ERROR_PREFIXES) or line.split(":")[0].endswith(("Error", "Exception"))
            ]
            setup = None
            if self._mode == "setup":
                frames = sorted(self._setup_frames)
                setup = {**self._setup, "frames": frames}
            return {
                "rig": self.rig.name,
                "mode": self._mode,
                "aspire_pending": self._aspire_pending() if running else None,
                "setup": setup,
                "robot": self._robot_status(),
                "phase": self._phase if running else None,
                "paused": self._paused and running,
                "needs_home": self._needs_home and running,
                "moving": self._moving if running else None,
                "sent": None
                if not running or self._sent is None
                else {
                    "label": self._sent["label"],
                    "since": self._sent["since"],
                    "rig": None if self._aspire_dir is None else rig_activity(self._aspire_dir / "events.jsonl"),
                },
                "skill": self._skill if running else None,
                "episode_end": self._episode_end if running else None,
                "running": running,
                "last_error": errors[-1] if errors and not running else None,
                "awaiting": self._awaiting if running else None,
                "run_name": self._run_name,
                "task": self._task,
                "instructions": self._instructions,
                "rejections": self._rejections[-_LISTED_REJECTIONS:],
                "rejection_count": len(self._rejections),
                "settings": self._settings,
                "exit_code": self._exit,
                "started": self._started,
                "log": list(self._log)[-80:] + ([self._partial] if self._partial else []),
                # The session-wide index of the first line in `log`, so the page can tell lines it has seen from new ones.
                "log_start": self._lines_seen - min(len(self._log), 80),
            }

    def stop(self) -> None:
        """End a running session on console shutdown: q, then SIGINT to the launcher's process group."""
        with self._lock:
            process = self._process
        if process is None or process.poll() is not None:
            return
        if self._aspire_dir is not None and self._mode == "aspire":
            (self._aspire_dir / "stopped").touch()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            return
        with contextlib.suppress(OSError):
            process.stdin.write(b"q\n")
            process.stdin.flush()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGINT)
