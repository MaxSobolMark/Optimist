"""ASPIRE with Optimist as a tool for imagining the future and composing bimanual action chunks, on any rig.

The session, its perception tools, supervised moves and the rig's tool service (which owns the arms for the whole
session) are `aspire.py`'s; this module adds the python tool (a sandboxed kernel where `rig` reaches Optimist and the
arms) and search_flora.
"""

import asyncio
import base64
import concurrent.futures
import contextlib
import functools
import io
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import threading

import cv2
from mcp import types as _mcp_types
import numpy as np
from PIL import Image
from PIL import ImageDraw

from apps.planner_harness import aspire as _aspire
from apps.planner_harness import aspire_skills as _skills
from apps.planner_harness import config as _config
from apps.planner_harness.planner import guide as _guide
from apps.planner_harness.planner import search as _search
from apps.planner_harness.planner import settings as _settings

# =============================================================================
# The python tool: a sandboxed kernel with Optimist on call

# How long one python call may run before its kernel is stopped (its variables are lost).
KERNEL_TIMEOUT_S = 900
# The kernel's printed output returned to the agent, in characters (the head and the tail of anything longer).
MAX_KERNEL_OUTPUT = 20000
KERNEL_RIG_OPS = ("state", "cameras", "imagine", "execute")


class Kernel:
    """The episode's Python kernel (`aspire_kernel.py`, which sandboxes itself), started on first use and again after
    it dies or times out. `demonstration` (a `prepare_demonstration` directory) is copied into its scratch folder
    first, since the sandbox reads nothing outside it."""

    def __init__(
        self, scratch: pathlib.Path, *, optimist: bool = True, demonstration: pathlib.Path | None = None
    ) -> None:
        self.scratch = scratch
        self.optimist = optimist
        self.demonstration = demonstration
        self.process: subprocess.Popen | None = None

    def _start(self) -> None:
        self.scratch.mkdir(parents=True, exist_ok=True)
        if self.demonstration is not None and not (self.scratch / DEMONSTRATION_DIR).exists():
            shutil.copytree(self.demonstration, self.scratch / DEMONSTRATION_DIR)
        with (self.scratch / "kernel.stderr").open("a") as errors:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(pathlib.Path(__file__).with_name("aspire_kernel.py")),
                    str(self.scratch),
                    *([] if self.optimist else ["--no-optimist"]),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
                env={},
                start_new_session=True,
            )

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        self.process = None

    def run(self, code: str, handle_call) -> dict:
        """Run `code`, answering its rig calls with `handle_call(op, args) -> result`, and return its `done`."""
        restarted = self.process is None or self.process.poll() is not None
        if restarted:
            self._start()
        process = self.process
        timer = threading.Timer(KERNEL_TIMEOUT_S, self.stop)
        timer.start()
        try:
            process.stdin.write(json.dumps({"code": code}) + "\n")
            process.stdin.flush()
            while line := process.stdout.readline():
                message = json.loads(line)
                if "done" in message:
                    return message["done"]
                try:
                    reply = {"ok": True, "result": handle_call(message["call"], message["args"])}
                except Exception as error:
                    reply = {"ok": False, "error": str(error) or type(error).__name__}
                process.stdin.write(json.dumps({"reply": reply}) + "\n")
                process.stdin.flush()
        except (BrokenPipeError, json.JSONDecodeError):
            pass
        finally:
            timer.cancel()
        self.stop()
        return {
            "stdout": "",
            "error": f"The kernel stopped (it crashed or ran past {KERNEL_TIMEOUT_S} s); its variables are lost. The "
            "next python call starts a fresh one.",
            "images": [],
        }


# =============================================================================
# The operator's demonstration video

# Where a session's demonstration is decoded, in the run directory and in each episode's kernel scratch folder.
DEMONSTRATION_DIR = "demonstration"
DEMONSTRATION_FRAME_WIDTH = 640
DEMONSTRATION_OVERVIEW_FRAMES = 16
DEMONSTRATION_OVERVIEW_COLUMNS = 4


def prepare_demonstration(video: pathlib.Path, destination: pathlib.Path) -> float:
    """Decode the operator's demonstration `video` into the new directory `destination` and return its duration in
    seconds. The directory holds the video itself (`demonstration.mp4`), one frame per second of video in `frames/`
    named by its time (`t_012.0s.jpg`), DEMONSTRATION_FRAME_WIDTH pixels wide, and `overview.jpg`, a contact sheet of
    DEMONSTRATION_OVERVIEW_FRAMES of those frames evenly spaced through the video, each labelled with its time."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode the demonstration video {video}.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        raise ValueError(f"The demonstration video {video} has no frame rate.")
    frames_dir = destination / "frames"
    frames_dir.mkdir(parents=True)
    sampled: list[tuple[float, Image.Image]] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        time_s = index / fps
        if time_s >= len(sampled):
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            height = round(image.height * DEMONSTRATION_FRAME_WIDTH / image.width)
            image = image.resize((DEMONSTRATION_FRAME_WIDTH, height), Image.Resampling.LANCZOS)
            image.save(frames_dir / f"t_{time_s:05.1f}s.jpg", quality=90)
            sampled.append((time_s, image))
        index += 1
    capture.release()
    if not sampled:
        raise ValueError(f"The demonstration video {video} has no frames.")
    count = min(DEMONSTRATION_OVERVIEW_FRAMES, len(sampled))
    shown = sorted({round(position) for position in np.linspace(0, len(sampled) - 1, count)})
    cell_width = DEMONSTRATION_FRAME_WIDTH // 2
    cell_height = round(sampled[0][1].height * cell_width / DEMONSTRATION_FRAME_WIDTH)
    rows = -(-len(shown) // DEMONSTRATION_OVERVIEW_COLUMNS)
    overview = Image.new("RGB", (DEMONSTRATION_OVERVIEW_COLUMNS * cell_width, rows * cell_height), "black")
    drawing = ImageDraw.Draw(overview)
    for position, sample in enumerate(shown):
        time_s, image = sampled[sample]
        row, column = divmod(position, DEMONSTRATION_OVERVIEW_COLUMNS)
        x, y = column * cell_width, row * cell_height
        overview.paste(image.resize((cell_width, cell_height), Image.Resampling.LANCZOS), (x, y))
        drawing.text((x + 4, y + 4), f"{time_s:.1f} s", fill="white", stroke_width=2, stroke_fill="black")
    overview.save(destination / "overview.jpg", quality=90)
    shutil.copyfile(video, destination / "demonstration.mp4")
    return index / fps


def demonstration_guide(duration_s: float) -> str:
    """The agent's note on the operator's demonstration (`prepare_demonstration`) in its kernel's scratch folder."""
    return f"""

# The operator's demonstration

The operator gave a video of the task being done ({duration_s:.0f} s). It is in the folder {DEMONSTRATION_DIR}/ in \
the python tool's working directory: overview.jpg, a contact sheet of {DEMONSTRATION_OVERVIEW_FRAMES} frames evenly \
spaced through the video, each labelled with its time; frames/, one frame per second of video named by its time \
(frames/t_012.0s.jpg); and demonstration.mp4, the video itself (cv2 is installed if you need frames in between). Look \
at the overview before your first move, with show(Image.open("{DEMONSTRATION_DIR}/overview.jpg")), and open single \
frames when you need the detail of a step. The demonstration shows one way to do the task: its scene, camera and \
performer may differ from yours, and the operator's instructions may say more about it."""


def _decoded(value: dict) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(value["npy"])), allow_pickle=False)


def rig_call_started(op: str, arguments: dict) -> dict:
    """What the console shows while a kernel's rig call runs: a status line and, for `imagine`, the prompt."""
    if op == "imagine":
        count = int(arguments.get("n") or 1)
        return {"message": f"Optimist imagining {count} candidate{'s' if count > 1 else ''}",
                "now": arguments.get("now"), "next": arguments.get("next"), "n": count}  # fmt: skip
    if op == "execute":
        count = len(_decoded(arguments["actions"]))
        return {"message": f"Executing {count} actions ({count / 30:.1f} s)", "actions": count}
    if op == "search_flora":
        return {"message": f"Searching FLORA for “{arguments.get('query')}”", "query": arguments.get("query")}
    return {"message": {"state": "Reading the arm state", "cameras": "Taking camera pictures"}.get(op, f"rig.{op}")}


def rig_call_finished(op: str, result: dict) -> dict:
    """What the console shows once a kernel's rig call returns."""
    if op == "imagine":
        values = result.get("values") or []
        best = f", best value {max(values):.2f}" if values else ""
        return {"message": f"Optimist imagined {len(result.get('futures_jpeg') or [1])} candidate(s){best}",
                "prompt": result.get("prompt"), "values": values, "history": result.get("history")}  # fmt: skip
    if op == "execute":
        return {"message": f"Executed {result.get('actions_commanded')} of {result.get('actions_given')} actions: "
                f"{result.get('ended')}", "ended": result.get("ended"), "actions": result.get("actions_given"),
                "commanded": result.get("actions_commanded"), "elapsed_s": result.get("elapsed_seconds")}  # fmt: skip
    if op == "search_flora":
        return {"message": f"FLORA search returned {len(result['rows'])} steps", "results": len(result["rows"])}
    return {"message": f"rig.{op} done"}


def save_rig_call(
    record: pathlib.Path, number: int, op: str, arguments: dict, result: dict, shown: dict | None = None
) -> None:
    """Keep what a kernel's rig call asked and got in the tool request's directory, for review: the whole
    imagination, and what the session returned of it to the agent (`returned`, `summaries`)."""
    calls = record / "rig_calls"
    calls.mkdir(exist_ok=True)
    stem = f"{number:02d}-{op}"
    summary = {"op": op, "arguments": {k: v for k, v in arguments.items() if k != "actions"}}
    if op == "imagine":
        np.savez_compressed(calls / f"{stem}.npz", actions=_decoded(result["actions"]),
                            values=np.asarray(result["values"] or [], np.float32))  # fmt: skip
        folder = calls / stem
        folder.mkdir()
        (folder / "composite.jpg").write_bytes(base64.b64decode(result["composite_jpeg"]))
        for index, frame in enumerate(result["history_jpeg"]):
            (folder / f"history-{index:02d}.jpg").write_bytes(base64.b64decode(frame))
        for candidate, frames in enumerate(result["futures_jpeg"]):
            for index, frame in enumerate(frames):
                (folder / f"future-c{candidate}-{index:02d}.jpg").write_bytes(base64.b64decode(frame))
        keys = ("prompt", "session_id", "values", "future_times_s", "history", "observation_time_s", "seconds")
        summary.update({key: result[key] for key in keys})
        if shown is not None:
            summary.update({key: shown[key] for key in ("returned", "summaries", "waypoint_times_s") if key in shown})
    elif op == "execute":
        np.savez_compressed(calls / f"{stem}.npz", actions=_decoded(arguments["actions"]),
                            measured_actions=_decoded(result["measured_actions"]),
                            measured_times_s=_decoded(result["measured_times_s"]))  # fmt: skip
        summary.update({key: value for key, value in result.items() if not key.startswith("measured_")})
    elif op == "cameras":
        for role, data in result["images"].items():
            (calls / f"{stem}-{role}.jpg").write_bytes(base64.b64decode(data))
    else:
        summary["result"] = result
    (calls / f"{stem}.json").write_text(json.dumps(summary))


# =============================================================================
# Ablations: what Optimist returns to the agent (the perception tools' ablations are `aspire.tools_off`)

OPTIMIST_ACTIONS = ("full", "waypoints", "none")
OPTIMIST_VIDEO = ("frames", "summary", "none")
# Where the five waypoints sit along an imagined 3 s chunk, in seconds after now (actions 18, 36, 54, 72 and 90).
WAYPOINT_TIMES_S = (0.6, 1.2, 1.8, 2.4, 3.0)
SUMMARY_TIMEOUT_S = 300
SUMMARY_PROMPT = """You are helping an agent that controls a two-armed robot. The pictures are one imagined \
3-second future from Optimist, a learned world-action model, for the text "{text}". Each picture is one moment after \
now ({times}), with the camera views side by side: the top camera, then the left and right wrist cameras.

Summarize this imagined future for use in controlling the robot: which arm or arms move and where, where each \
gripper goes relative to the objects, any grasp, contact or release, how the objects move, and the scene at the end. \
Say if anything looks physically implausible. Write plain text, at most 150 words, and describe only what the \
pictures show."""


def summary_command(provider: str, model: str, effort: str, images: list[pathlib.Path], output: pathlib.Path):
    """The provider CLI call that describes one imagined future (Codex reads the prompt on stdin, Claude a
    stream-json message carrying the pictures), without tools."""
    if provider == "claude_cli":
        return [_config.claude_binary(), "-p", "--setting-sources", "", "--no-session-persistence", "--tools", "",
                "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--model", model, "--effort", effort]  # fmt: skip
    if provider == "codex_cli":
        pictures = [flag for image in images for flag in ("-i", str(image))]
        return ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "--disable",
                "shell_tool", "-s", "read-only", *pictures, "-m", model, "-c", f"model_reasoning_effort={effort}",
                "-o", str(output), "-"]  # fmt: skip
    raise ValueError(f"Optimist summaries need a Claude or Codex planner, not {provider!r}.")


def summarize_future(summarizer: tuple[str, str, str], text: str, frames_jpeg: list[str], times_s: list[float]) -> str:
    """A separate call to the session's model describing one imagined future from its frames."""
    provider, model, effort = summarizer
    labels = [f"+{time:.2f} s" for time in times_s]
    prompt = SUMMARY_PROMPT.format(text=text, times=", ".join(labels))
    env = {key: value for key, value in os.environ.items() if key not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
    with tempfile.TemporaryDirectory() as tmp:
        images = []
        for index, frame in enumerate(frames_jpeg):
            images.append(pathlib.Path(tmp) / f"future-{index:02d}.jpg")
            images[-1].write_bytes(base64.b64decode(frame))
        output = pathlib.Path(tmp) / "summary.txt"
        if provider == "claude_cli":
            content = [block for label, frame in zip(labels, frames_jpeg, strict=True) for block in (
                {"type": "text", "text": label},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": frame}})]  # fmt: skip
            message = {
                "type": "user",
                "message": {"role": "user", "content": [*content, {"type": "text", "text": prompt}]},
            }
            stdin = json.dumps(message) + "\n"
        else:
            stdin = prompt
        completed = subprocess.run(summary_command(provider, model, effort, images, output), input=stdin, text=True,
                                   capture_output=True, cwd=tmp, env=env, timeout=SUMMARY_TIMEOUT_S, check=False)  # fmt: skip
        if completed.returncode != 0:
            raise RuntimeError(f"The future summary failed ({completed.returncode}): {completed.stderr.strip()[-500:]}")
        if provider == "claude_cli":
            results = [json.loads(line) for line in completed.stdout.splitlines() if '"type":"result"' in line]
            if not results or results[-1].get("is_error"):
                raise RuntimeError(f"The future summary failed: {completed.stdout.strip()[-500:]}")
            answer = str(results[-1].get("result") or "")
        else:
            answer = output.read_text() if output.is_file() else ""
    if not answer.strip():
        raise RuntimeError("The future summary came back empty.")
    return answer.strip()


def returned_imagination(result: dict, returned: dict, summarizer: tuple[str, str, str] | None) -> dict:
    """What the agent's kernel gets of an imagination: everything, or with its actions replaced by five waypoints or
    left out, and its future frames replaced by a text summary each or left out. Nothing held back is sent."""
    actions = _decoded(result["actions"])
    shown = {key: value for key, value in result.items() if key not in ("actions", "futures_jpeg")}
    shown.update(returned=returned, candidates=len(actions))
    if returned["actions"] == "full":
        shown["actions"] = result["actions"]
    elif returned["actions"] == "waypoints":
        steps = [round(time * 30) - 1 for time in WAYPOINT_TIMES_S]
        buffer = io.BytesIO()
        np.save(buffer, actions[:, steps], allow_pickle=False)
        shown.update(waypoints={"npy": base64.b64encode(buffer.getvalue()).decode("ascii")},
                     waypoint_times_s=list(WAYPOINT_TIMES_S))  # fmt: skip
    if returned["video"] == "frames":
        shown["futures_jpeg"] = result["futures_jpeg"]
    elif returned["video"] == "summary":
        futures = result["futures_jpeg"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(futures))) as pool:
            shown["summaries"] = list(pool.map(
                lambda frames: summarize_future(summarizer, result["prompt"], frames, result["future_times_s"]),
                futures))  # fmt: skip
    if returned["video"] != "frames":
        shown.pop("future_times_s", None)
    return shown


def returned_guide(returned: dict) -> str:
    """The guide's last section when the session holds back part of what Optimist imagines."""
    if returned == {"actions": "full", "video": "frames"}:
        return ""
    lines = ["\n\n## What Optimist returns in this session\n\nThis overrides the descriptions above."]
    if returned["actions"] == "waypoints":
        lines.append(
            "Candidates have no .actions. Each has .waypoints instead: a [5, 20] array of 20D poses along its imagined "
            "chunk, at .waypoint_times_s (0.6, 1.2, 1.8, 2.4 and 3.0 s after now). To follow a candidate, compose a "
            'chunk yourself that starts at rig.state()["hold_action"] and passes through its waypoints at those '
            "times, and run it with rig.execute; the imagined actions themselves cannot be run."
        )
    elif returned["actions"] == "none":
        lines.append(
            "Candidates have no actions or waypoints: Optimist shows what may happen, not how to move. Move the arms "
            "with supervised_action and move_to_pose, or with chunks you compose yourself from rig.state() and run "
            "with rig.execute."
        )
    if returned["video"] == "summary":
        lines.append(
            "Candidates have no .frames, .times_s or .sheet(). Each has .summary instead: a text description of its "
            "imagined future, written by a separate call to your model that saw the frames."
        )
    elif returned["video"] == "none":
        lines.append(
            "Candidates have no .frames, .times_s, .sheet() or summary: you do not see the imagined future. "
            ".composite and .history (the real views Optimist conditioned on) remain."
        )
    return "\n\n".join(lines)


# =============================================================================
# The MCP tools

_PYTHON_TOOL = _mcp_types.Tool(
    name="python",
    description=(
        "Run Python in this episode's persistent sandboxed kernel, where `rig` reaches Optimist and the arms: "
        "rig.imagine(now, next, n) for imagined futures and their actions, rig.execute(actions) to run actions, "
        "rig.state(), rig.cameras(), and show(), sheet() and plot() to see results. Returns printed output and "
        "the pictures passed to show()."
    ),
    inputSchema={
        "type": "object",
        "properties": {"code": {"type": "string", "minLength": 1}},
        "required": ["code"],
        "additionalProperties": False,
    },
)
# The python tool with Optimist turned off: the same kernel, worded as if Optimist did not exist.
_CODE_PYTHON_TOOL = _mcp_types.Tool(
    name="python",
    description=(
        "Run Python in this episode's persistent sandboxed kernel, where `rig` reaches the arms: rig.execute(actions) "
        "to run 20D action chunks, rig.state(), rig.cameras(), and show(), sheet() and plot() to see results. Returns "
        "printed output and the pictures passed to show()."
    ),
    inputSchema=_PYTHON_TOOL.inputSchema,
)
_SEARCH_FLORA_TOOL = _mcp_types.Tool(
    name="search_flora",
    description=(
        "Search every training shard for similar FLORA step sentences. Give object and motion "
        "keywords. Returns up to six exact training captions with their ids and datasets."
    ),
    inputSchema={
        "type": "object",
        "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 160}},
        "required": ["query"],
        "additionalProperties": False,
    },
)


async def serve(
    directory: pathlib.Path,
    receipt: pathlib.Path,
    *,
    auto_accept: bool = False,
    tools_off: frozenset[str] = frozenset(),
    episode: int | None = None,
    index_dir: pathlib.Path | None = None,
    returned: dict | None = None,
    summarizer: tuple[str, str, str] | None = None,
    optimist: bool = True,
    demonstration: pathlib.Path | None = None,
) -> None:
    """`aspire.serve` with the python tool and, when the FLORA index is installed, search_flora. `returned` says what
    the agent gets of each imagination (`returned_imagination`), `summarizer` is the provider, model and effort
    that writes future summaries, and `demonstration` the session's decoded demonstration for the kernel."""
    returned = returned or {"actions": "full", "video": "frames"}
    if returned["video"] == "summary" and summarizer is None:
        raise ValueError("Summarizing Optimist's futures needs the session's provider, model and effort.")
    _search.configure(index_dir)
    kernel = Kernel(directory / "kernel" / f"episode-{episode or 0:03d}", optimist=optimist,
                    demonstration=demonstration)  # fmt: skip
    rig_ops = KERNEL_RIG_OPS if optimist else tuple(op for op in KERNEL_RIG_OPS if op != "imagine")
    motion_lock = asyncio.Lock()

    def kernel_call(record: pathlib.Path | None, counter: list[int], op: str, arguments: dict):
        if op not in rig_ops and (op != "search_flora" or not optimist):
            raise ValueError(f"Unknown rig call {op!r}.")
        if op == "execute" and (directory / "stopped").exists():
            raise RuntimeError(_aspire.motion_off(directory))
        counter[0] += 1
        number = counter[0]
        _aspire.event(directory, "aspire_rig_call_start", op=op, number=number, **rig_call_started(op, arguments))
        try:
            if op == "search_flora":
                result = {"rows": _search.search(arguments["query"], index="flora")}
            else:
                result = _aspire.rig_call(directory, op, **arguments)
        except Exception as error:
            _aspire.event(directory, "aspire_rig_call", op=op, number=number,
                          error=str(error) or type(error).__name__, message=f"rig.{op} failed: {error}")  # fmt: skip
            raise
        if op in ("imagine", "cameras"):
            receipt.touch()
        shown = returned_imagination(result, returned, summarizer) if op == "imagine" else result
        _aspire.event(directory, "aspire_rig_call", op=op, number=number, **rig_call_finished(op, result),
                      **({"summaries": shown["summaries"]} if "summaries" in shown else {}))  # fmt: skip
        if record is not None:
            save_rig_call(record, number, op, arguments, result, shown)
        return result["rows"] if op == "search_flora" else shown

    async def run_python(arguments: dict):
        if motion_lock.locked():
            raise ValueError("A physical action is still running.")
        async with motion_lock:
            number = _aspire.REQUEST.get()
            record = None if number is None else directory / f"request-{number:04d}"
            done = await asyncio.to_thread(kernel.run, arguments["code"], functools.partial(kernel_call, record, [0]))
        output = done["stdout"]
        if len(output) > MAX_KERNEL_OUTPUT:
            half = MAX_KERNEL_OUTPUT // 2
            output = output[:half] + f"\n... [{len(output) - MAX_KERNEL_OUTPUT} characters cut] ...\n" + output[-half:]
        text = {"stdout": output, "error": done["error"], "images": [image["label"] for image in done["images"]]}
        if done.get("images_dropped"):
            text["images_dropped"] = done["images_dropped"]
        blocks = [_mcp_types.TextContent(type="text", text=json.dumps(text))]
        blocks += [_mcp_types.ImageContent(type="image", data=image["jpeg"], mimeType="image/jpeg")
                   for image in done["images"]]  # fmt: skip
        return blocks

    async def search_flora(arguments: dict):
        rows = await asyncio.to_thread(_search.search, arguments["query"], "flora")
        return [_mcp_types.TextContent(type="text", text=json.dumps(rows))]

    handlers = {"python": run_python}
    if optimist and "flora" in _search.installed():
        handlers["search_flora"] = search_flora
    python_tool = _PYTHON_TOOL if optimist else _CODE_PYTHON_TOOL
    tools = [tool for tool in (python_tool, _SEARCH_FLORA_TOOL) if tool.name in handlers]
    try:
        await _aspire.serve(directory, receipt, auto_accept=auto_accept,
                            motion_lock=motion_lock, extra_tools=tools, extra_handlers=handlers,
                            tools_off=tools_off)  # fmt: skip
    finally:
        kernel.stop()


# =============================================================================
# The agent's instructions

_OPTIMIST_GUIDE = """# Optimist: a tool for thinking about the future

Besides the camera, perception and supervised-step tools, you have Optimist, the robot's learned world-action model, \
in the python tool. Optimist is a tool for thinking about the future and producing more complex actions than single \
supervised steps. From the current camera views, the arms' last 1.5 s of motion and a Now/Next text naming the step \
under way, it imagines the next 3 seconds: a short video of the scene from the three cameras, and the 90 bimanual \
actions (30 per second) that would make that future happen. Use it to look ahead before you act: imagine several \
futures, see what each would do to the scene, compare them, reword the text and imagine again, then execute the \
actions you choose, all of them or only the beginning, as imagined or edited by your own code. An imagined future is \
a prediction, not an observation: it can be wrong about contact, grasps and how objects move, so check the real \
cameras after every execution.

## The python tool

python runs your code in this episode's persistent, sandboxed Python kernel: variables persist from one call to the \
next; np (numpy), Rotation (scipy), Image and ImageDraw (PIL) are loaded; the working directory is a scratch folder \
you may write files to; and there is no network or other access to the computer. All of your work with Optimist \
happens in code: imagining, viewing, editing and executing. What you print comes back as text, and pictures come back \
only when you pass them to show(...), at most 12 per call, so send a few that matter (a contact sheet beats twenty \
frames).

- rig.imagine(now, next=None, n=1) asks Optimist for n candidate futures under "Now: <now>. Next: <next>." from the \
scene as it is now; nothing moves. It returns an Imagination whose .candidates[i] has .actions (a [90, 20] array: \
3 s at 30 Hz), .value (with n > 1, the model's score for the candidate, higher is better; it ranks candidates and \
does not measure physical success), .frames (the imagined future as pictures, one row of three views each: top, left \
wrist, right wrist, as cropped for the model) at .times_s after now (the last at 3.0 s), and .sheet() (its frames \
stacked with their times). .best() is the highest-valued candidate. .composite is the current view Optimist \
conditioned on and .history its 16 history frames, oldest first; .history_info says how much real motion stands \
behind them. A call takes about 5 to 30 s; n up to 16 costs little more than n = 1.
- rig.execute(actions) runs absolute 20D actions at 30 Hz from the first, waits for the arms to settle and holds \
them. Pass any number of actions (up to 600, 20 s): imagination.candidates[0].actions[:45] runs the first 1.5 s of a \
candidate, which is what the regular rig client runs of each chunk. It returns a dict: "ended" ("finished", or \
"stopped by the operator"), "actions_commanded", "measured_actions" (the measured poses as 20D actions, one per \
control tick, at "measured_times_s" from the start), "state" and "hold_action" (where the arms ended).
- rig.state() returns "unified", the 16D state (left xyz, right xyz, left and right xyzw quaternions, left and \
right gripper openings), and "hold_action", the 20D action that holds the arms where they are. rig.cameras() returns \
the newest uncropped top, left_wrist and right_wrist frames.
- rig.search_flora(query) is the search_flora tool from code.
- show(*pictures, label=""), sheet(pictures, columns=4, labels=None, width=None) for a contact sheet, and \
plot(*chunks, labels=[...], title="") for each arm's x, y and z and both grippers over time.
- retime(actions, speed) plays a chunk faster or slower (0.5: half speed), with rotations interpolated; \
rot6d_to_matrix, matrix_to_rot6d, quat_to_rot6d (xyzw) and rot6d_to_quat convert rotations; L_POS, R_POS, L_ROT, \
R_ROT, L_GRIP and R_GRIP index an action.

## Actions

An action is 20 numbers, an absolute target for both grippers in the arms' frame (metres; ARMS_FRAME): [0:3] the left gripper's position, [3:6] the \
right's, [6:12] the left gripper's orientation and [12:18] the right's as 6D rotations (the first two columns of the \
rotation matrix, laid out r00, r10, r20, r01, r11, r21), [18] the left gripper's opening and [19] the right's (0 \
closed, 1 open). A chunk is a sequence of actions 1/30 s apart, and its first action is commanded at once, so a chunk \
must start near the arms' current pose: imagined chunks do, and one you compose yourself should begin from \
rig.state()["hold_action"].

You may run imagined actions as they are, run only their beginning, or edit them: shift or scale positions, slow \
them down with retime, splice two candidates, keep a gripper open, or build a chunk from scratch. Imagine again after \
every execution, since Optimist plans from the scene and the arms as they are and the rest of an old chunk no longer \
starts where the arms are.

Execution has the regular rig client's safety and no more. A chunk must be finite with valid rotations. \
ROBOT_LIMITS Nothing else checks that a chunk makes sense, so look at what you send: plot it, compare it with what was imagined, and keep \
composed motions slow. The operator can stop the arms at any time; a stopped execute returns "stopped by the \
operator" and the rig refuses further motion in the episode.

## History

Optimist reads the arms' last 1.5 s of motion as its history: camera frames and arm states recorded together, only \
while the arms move. Time spent thinking, looking or imagining does not count, so an imagination after a long pause \
still sees the motion that led to this moment. Before the first motion of an episode the history is the still scene, \
as at the start of every training episode.

## Now/Next texts

Optimist reads exactly one text, written "Now: <now>. Next: <next>." from rig.imagine's two arguments. now is the \
subtask the robot is doing at this moment and next the one that follows if it succeeds; leave next out at the task's \
last subtask. Each is one short FLORA sentence in the style of the training captions, for example \
now="Pick up the Altoids tin from the table with the right hand." and \
next="Put the Altoids tin into the large clear box with the right hand.". The text names the subtask, not the 3 s \
chunk: the same Now/Next stays right for the several chunks a subtask takes, and moves on only when the cameras show \
the subtask done. Keep goals, success criteria, numbers and commentary out of it. The rig refuses a text outside the \
training format (an arm prefix such as "left arm:", a blank step or one over the length limit). Word the steps as \
close to the FLORA training captions as you can: Optimist imagines best under its training wording. Use search_flora \
to find that wording, for example when you start a new subtask; reuse a fitting example from this episode, or write \
the FLORA steps yourself.

The guidance the regular planner gets for these texts follows.

"""


def optimist_guide(capabilities: dict) -> str:
    """How to use Optimist from the python tool, with the rig's frame and limits (the tool service's capabilities)."""
    frame = capabilities["frame"].rstrip(".")
    return _OPTIMIST_GUIDE.replace("ARMS_FRAME", frame[0].lower() + frame[1:]).replace(
        "ROBOT_LIMITS", capabilities["limits"] or "The robot keeps its own limits."
    )


# The guide of a session with Optimist turned off: the same kernel and actions, worded as if Optimist did not exist.
_CODE_GUIDE = """# The python tool

Besides the camera, perception and supervised-step tools, you have a python tool for motions more complex than single \
supervised steps. python runs your code in this episode's persistent, sandboxed Python kernel: variables persist from \
one call to the next; np (numpy), Rotation (scipy), Image and ImageDraw (PIL) are loaded; the working directory is a \
scratch folder you may write files to; and there is no network or other access to the computer. In it you compose \
action chunks, look at them and run them on the arms. What you print comes back as text, and pictures come back only \
when you pass them to show(...), at most 12 per call, so send a few that matter (a contact sheet beats twenty frames).

- rig.execute(actions) runs absolute 20D actions at 30 Hz from the first, waits for the arms to settle and holds \
them. Pass any number of actions (up to 600, 20 s). It returns a dict: "ended" ("finished", or "stopped by the \
operator"), "actions_commanded", "measured_actions" (the measured poses as 20D actions, one per control tick, at \
"measured_times_s" from the start), "state" and "hold_action" (where the arms ended).
- rig.state() returns "unified", the 16D state (left xyz, right xyz, left and right xyzw quaternions, left and \
right gripper openings), and "hold_action", the 20D action that holds the arms where they are. rig.cameras() returns \
the newest uncropped top, left_wrist and right_wrist frames.
- show(*pictures, label=""), sheet(pictures, columns=4, labels=None, width=None) for a contact sheet, and \
plot(*chunks, labels=[...], title="") for each arm's x, y and z and both grippers over time.
- retime(actions, speed) plays a chunk faster or slower (0.5: half speed), with rotations interpolated; \
rot6d_to_matrix, matrix_to_rot6d, quat_to_rot6d (xyzw) and rot6d_to_quat convert rotations; L_POS, R_POS, L_ROT, \
R_ROT, L_GRIP and R_GRIP index an action.

## Actions

An action is 20 numbers, an absolute target for both grippers in the arms' frame (metres; ARMS_FRAME): [0:3] the left gripper's position, [3:6] the \
right's, [6:12] the left gripper's orientation and [12:18] the right's as 6D rotations (the first two columns of the \
rotation matrix, laid out r00, r10, r20, r01, r11, r21), [18] the left gripper's opening and [19] the right's (0 \
closed, 1 open). A chunk is a sequence of actions 1/30 s apart, and its first action is commanded at once, so a chunk \
must start near the arms' current pose: begin it from rig.state()["hold_action"]. Compose a new chunk after every \
execution, from where the arms are then.

Execution has the regular rig client's safety and no more. A chunk must be finite with valid rotations. \
ROBOT_LIMITS Nothing else checks that a chunk makes sense, so look at what you send: plot it before you run it, and keep motions slow. The \
operator can stop the arms at any time; a stopped execute returns "stopped by the operator" and the rig refuses \
further motion in the episode.
"""


def code_guide(capabilities: dict) -> str:
    """The python tool's guide with Optimist turned off, with the rig's frame and limits (as `optimist_guide`)."""
    frame = capabilities["frame"].rstrip(".")
    return _CODE_GUIDE.replace("ARMS_FRAME", frame[0].lower() + frame[1:]).replace(
        "ROBOT_LIMITS", capabilities["limits"] or "The robot keeps its own limits."
    )


def flora_guide(rig: _config.Rig) -> str:
    """The regular planner's FLORA Now/Next guidance for the rig (`planner/guide.py`, PolicyUntil off), with its
    policy-tool paragraph left out: here Optimist is called from code."""
    _guide.configure(rig.robot, rig.description, rig.camera_descriptions)
    paragraphs = _guide.model_context(_settings.Settings(until=False, steps="flora")).split("\n\n")
    policy = [paragraph for paragraph in paragraphs if paragraph.startswith("Policy requests an action chunk")]
    assert len(policy) == 1, "FLORA.md changed: no paragraph on the Policy tool."
    text = "\n\n".join(paragraph for paragraph in paragraphs if paragraph not in policy)
    tools = (
        "When the existing wording fits what you see, call either policy tool directly. You can also compose a FLORA "
    )
    tools += "instruction directly and pass example_id 0."
    assert tools in text, "FLORA.md changed: no sentence on the policy tools."
    return text.replace(tools, "When the existing wording fits what you see, use it. You can also compose a FLORA "
                        "instruction yourself.")  # fmt: skip


def main() -> None:
    parser = _aspire.session_parser(__doc__)
    parser.add_argument("--server", help="The rig's policy server Optimist runs on.")
    parser.add_argument("--index-dir", type=pathlib.Path, help="Where flora.sqlite lives, for search_flora.")
    parser.add_argument("--no-optimist", action="store_true",
                        help="Ablation: no Optimist; the same code kernel, guide and tools without it.")  # fmt: skip
    parser.add_argument("--optimist-actions", choices=OPTIMIST_ACTIONS, default="full",
                        help="Ablation: what the agent gets of imagined actions (five waypoints, or none).")  # fmt: skip
    parser.add_argument("--optimist-video", choices=OPTIMIST_VIDEO, default="frames",
                        help="Ablation: what the agent gets of imagined futures (a text summary, or none).")  # fmt: skip
    parser.add_argument("--demonstration", type=pathlib.Path,
                        help="An mp4 of the task being done; the agent finds its frames in the python tool's working "
                        "directory.")  # fmt: skip
    args = parser.parse_args()
    _aspire.check_arguments(parser, args)
    if args.optimist_video == "summary" and args.provider not in _skills.LEARNING_PROVIDERS:
        parser.error("Optimist future summaries need a Claude or Codex planner.")
    returned = {"actions": args.optimist_actions, "video": args.optimist_video}
    if args.no_optimist and returned != {"actions": "full", "video": "frames"}:
        parser.error("--optimist-actions and --optimist-video are ablations of sessions with Optimist.")
    _aspire.EPISODE.set(args.episode)
    if args.chat_agent:
        asyncio.run(_aspire.chat_agent(args.record_dir, json.loads(args.chat_agent), KERNEL_TIMEOUT_S))
        return
    if args.serve:
        asyncio.run(serve(args.record_dir, args.serve, auto_accept=args.auto_accept,
                          episode=args.episode, index_dir=args.index_dir, returned=returned,
                          summarizer=(args.provider, args.model, args.effort)
                          if args.optimist_video == "summary" else None,
                          tools_off=_aspire.tools_off(args), optimist=not args.no_optimist,
                          demonstration=args.record_dir / DEMONSTRATION_DIR if args.demonstration else None))  # fmt: skip
        return
    if not args.server:
        parser.error("An Optimist session requires a policy server.")
    rig = _config.load_rig(args.rig)
    rig.server(args.server)
    _search.configure(args.index_dir)
    if not args.no_optimist and "flora" not in _search.installed():
        parser.error(f"No flora.sqlite in --index-dir {args.index_dir}: Optimist sessions need search_flora.")
    demonstration_note = ""
    if args.demonstration:
        if not args.demonstration.is_file():
            parser.error(f"No demonstration video at {args.demonstration}.")
        demonstration_note = demonstration_guide(
            prepare_demonstration(args.demonstration, args.record_dir / DEMONSTRATION_DIR)
        )

    complex_motions = (
        " Keep supervised_action and move_to_pose for simple single moves: an xyz tweak, a reorientation, a gripper "
        "command. For more complex motions (reaching, grasping, placing, multi-step moves), compose chunks in the "
        "python tool and run them with rig.execute."
        if args.no_optimist
        else " Keep supervised_action and move_to_pose for simple single moves: an xyz tweak, a reorientation, a gripper "
        "command. For more complex motions (reaching, grasping, placing, multi-step moves), execute Optimist chunks "
        "with rig.execute."
        if args.optimist_actions == "full"
        else " Keep supervised_action and move_to_pose for simple single moves; for more complex motions, compose "
        "chunks yourself and run them with rig.execute (see the last section of the Optimist guide)."
    )

    def prompt(capabilities: dict) -> str:
        return _aspire.session_prompt(
            args,
            capabilities,
            supervised_note=complex_motions,
            guide=(
                code_guide(capabilities)
                if args.no_optimist
                else optimist_guide(capabilities) + returned_guide(returned) + flora_guide(rig)
            )
            + demonstration_note,
        )

    env = _aspire.agent_env(args)
    # A python call can run for minutes (imaginations, executions), past the CLIs' default MCP tool timeouts.
    env["MCP_TOOL_TIMEOUT"] = str(KERNEL_TIMEOUT_S * 1000)
    server_args = ["--optimist-actions", args.optimist_actions, "--optimist-video", args.optimist_video]
    if args.no_optimist:
        server_args.append("--no-optimist")
    if args.demonstration:
        server_args += ["--demonstration", str(args.demonstration)]
    if args.index_dir:
        server_args += ["--index-dir", str(args.index_dir)]
    if args.optimist_video == "summary":
        # The summaries are written by the session's own model.
        server_args += ["--provider", args.provider, "--model", args.model, "--effort", args.effort]
    harness = _aspire.Harness(
        # Without Optimist its skills form their own lineage family, so they never inherit Optimist recipes.
        name="aspire_code" if args.no_optimist else "aspire_optimist",
        module="apps.planner_harness.aspire_optimist",
        prompt=prompt,
        tools=("python", "search_flora"),
        tool_timeout_s=KERNEL_TIMEOUT_S,
        server=args.server,
        server_args=tuple(server_args),
    )
    _aspire.run_session(args, env, harness)


if __name__ == "__main__":
    try:
        main()
    except _aspire.OperatorStopError:
        print("Stopped by operator.", flush=True)
