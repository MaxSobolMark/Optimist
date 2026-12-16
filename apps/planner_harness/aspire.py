"""What every ASPIRE session shares: a signed-in agent CLI (or a chat model of the catalog) works through an episode-local MCP server of
perception tools and supervised moves, on any rig.

This module holds the rig's tool service (`rig_client/tool_service.py`, started over ssh with the rig file's own
client command, which owns the robot and records the session), the perception tools (observe, and segment_object with
SAM3 on this computer) and supervised moves built on it, the MCP server's request records, the episode loop and the
agent commands. `aspire_optimist.py` runs the sessions, adding Optimist in a sandboxed Python kernel. The robot's
description for the agent comes from the service's ready message, kept as `rig.json` in the record directory.
"""

import argparse
import asyncio
import base64
from collections.abc import Awaitable, Callable, Mapping, Sequence
import contextlib
import contextvars
import dataclasses
import datetime as dt
import io
import json
import os
import pathlib
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from mcp import types as _mcp_types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
import numpy as np
from PIL import Image
from PIL import ImageDraw
from scipy.spatial.transform import Rotation

from apps.planner_harness import aspire_skills as _skills
from apps.planner_harness import config as _config

# The MCP tool request and the episode under way, which every event names.
REQUEST = contextvars.ContextVar("aspire_request", default=None)
EPISODE = contextvars.ContextVar("aspire_episode", default=None)
# The perception tools every rig offers.
PERCEPTION_TOOLS = ("observe", "segment_object")
# The supervised moves every session offers besides the perception tools.
MOTION_TOOLS = ("supervised_action", "move_to_pose")
# The rig's capabilities (the tool service's ready message), in the record directory.
RIG_FILE = "rig.json"


def event(directory: pathlib.Path, kind: str, **fields) -> None:
    if REQUEST.get() is not None:
        fields.setdefault("request", REQUEST.get())
    if EPISODE.get() is not None:
        fields.setdefault("episode", EPISODE.get())
    with (directory / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"time": dt.datetime.now(dt.UTC).isoformat(), "event": kind, **fields}) + "\n")


def rig_capabilities(directory: pathlib.Path) -> dict:
    return json.loads((directory / RIG_FILE).read_text())


# =============================================================================
# The rig's tool service, for the whole session

# The Unix socket in the record directory through which the episode's MCP server reaches the rig's tool service.
RIG_SOCKET = "rig.sock"
# How long a rig call may take: an imagination with 16 candidates, or a 20 s chunk and its settling.
RIG_CALL_TIMEOUT_S = 300
# The ops the episode's MCP server may send through the relay; the session alone homes and delimits episodes.
RELAY_OPS = ("observe", "state", "cameras", "imagine", "execute", "move")
# How long the service may take to finish the recording (its review videos) once the session closes it.
SERVICE_CLOSE_TIMEOUT_S = 600


def rig_call(directory: pathlib.Path, op: str, **fields) -> dict:
    """One call to the rig's tool service through the session's relay."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(RIG_CALL_TIMEOUT_S)
        connection.connect(str(directory / RIG_SOCKET))
        connection.sendall((json.dumps({"op": op, **fields}, allow_nan=False) + "\n").encode())
        with connection.makefile("r") as replies:
            line = replies.readline()
    if not line:
        raise RuntimeError("The rig's tool service closed the connection.")
    reply = json.loads(line)
    if not reply["ok"]:
        raise RuntimeError(reply["error"])
    return reply["result"]


class RigService:
    """The rig's tool service (the rig client's `service` mode) over ssh, with the policy server's port forwarded when
    there is one, and the relay that lets each episode's MCP server reach it through `RIG_SOCKET` in the record
    directory. A `stop` goes out at once, ahead of whatever call is waiting. Its ready message (`capabilities`) is
    kept as `RIG_FILE` in the record directory."""

    def __init__(self, directory: pathlib.Path, rig: _config.Rig, server_name: str | None, rollout: str,
                 settings: dict) -> None:  # fmt: skip
        from apps.planner_harness import launcher as _launcher

        environment = {"HARNESS_ASPIRE_SETTINGS": json.dumps(settings)}
        server = None
        if server_name is not None:
            server = rig.server(server_name)
            environment.update(HARNESS_SERVER=server.name, HARNESS_SERVER_ADDRESS=_launcher.address_on_rig(server))
        if rig.arms is not None:
            environment["HARNESS_ARMS"] = json.dumps(rig.arms.to_json())
        if rig.camera_crops:
            environment["HARNESS_CAMERA_CROPS"] = json.dumps({role: list(w) for role, w in rig.camera_crops.items()})
        if rig.camera_roles:
            environment["HARNESS_CAMERA_ROLES"] = json.dumps(rig.camera_roles)
        command = ["env", *(f"{key}={value}" for key, value in environment.items()), *rig.client.command_argv(),
                   "service", *rig.client.args, "--rig-rollout", rollout]  # fmt: skip
        if rig.client.remote:
            ssh = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=5", "-oExitOnForwardFailure=yes"]
            if server is not None and server.forward:
                ssh += ["-R", f"127.0.0.1:{server.port}:127.0.0.1:{server.port}"]
            command = [*ssh, rig.client.ssh, shlex.join(command)]
        self.directory = directory
        self._errors = (directory / "tool_service.stderr").open("a")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errors,
                                        text=True, start_new_session=True)  # fmt: skip
        self._write_lock = threading.Lock()
        self._pending: dict[int, list] = {}
        self._pending_lock = threading.Lock()
        self._ids = iter(range(1, 1 << 62))
        self._ready = threading.Event()
        self.capabilities: dict = {}
        threading.Thread(target=self._read, name="rig-service", daemon=True).start()
        if not self._ready.wait(120) or self.ended():
            self.close()
            raise RuntimeError(f"The rig's tool service did not start. See {directory}/tool_service.stderr")
        (directory / RIG_FILE).write_text(json.dumps(self.capabilities))
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        path = directory / RIG_SOCKET
        path.unlink(missing_ok=True)
        self._socket.bind(str(path))
        path.chmod(0o600)
        self._socket.listen()
        threading.Thread(target=self._accept, name="rig-relay", daemon=True).start()

    def ended(self) -> bool:
        return self.process.poll() is not None

    def _read(self) -> None:
        for line in self.process.stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                # Not a reply (the service keeps its stdout for replies; this is a stray print): keep reading, or every
                # pending call would wait out its timeout.
                print(f"Rig tool service printed: {line.rstrip()[:300]}", flush=True)
                continue
            if not isinstance(message, dict):
                continue
            if "ready" in message:
                self.capabilities = message["ready"]
                event(self.directory, "aspire_rig_service_ready", **message["ready"])
                self._ready.set()
                continue
            with self._pending_lock:
                waiter = self._pending.pop(message.get("id"), None)
            if waiter is not None:
                waiter[1] = message
                waiter[0].set()
        with self._pending_lock:
            for waiter in self._pending.values():
                waiter[1] = {"ok": False, "error": "The rig's tool service ended."}
                waiter[0].set()
            self._pending.clear()

    def _send(self, message: dict) -> None:
        with self._write_lock:
            self.process.stdin.write(json.dumps(message, allow_nan=False) + "\n")
            self.process.stdin.flush()

    def request(self, message: dict, timeout_s: float = RIG_CALL_TIMEOUT_S) -> dict:
        """Send one request ({"op", ...}) and wait for its reply ({"ok", "result" or "error"})."""
        if self.ended():
            return {"ok": False, "error": "The rig's tool service has ended."}
        request_id = next(self._ids)
        waiter = [threading.Event(), None]
        with self._pending_lock:
            self._pending[request_id] = waiter
        self._send({**message, "id": request_id})
        if not waiter[0].wait(timeout_s):
            with self._pending_lock:
                self._pending.pop(request_id, None)
            return {"ok": False, "error": f"The rig did not answer {message.get('op')} within {timeout_s:g} s."}
        return waiter[1]

    def call(self, op: str, **fields) -> dict:
        reply = self.request({"op": op, **fields})
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def _accept(self) -> None:
        while True:
            try:
                connection, _ = self._socket.accept()
            except OSError:
                return
            threading.Thread(target=self._relay, args=(connection,), daemon=True).start()

    def _relay(self, connection: socket.socket) -> None:
        with connection, connection.makefile("rw") as stream:
            line = stream.readline()
            if not line:
                return
            message = json.loads(line)
            if message.get("op") not in RELAY_OPS:
                reply = {"ok": False, "error": f"The relay does not take {message.get('op')!r}."}
            else:
                reply = self.request(message)
            stream.write(json.dumps(reply) + "\n")
            stream.flush()

    def stop(self) -> None:
        if not self.ended():
            with contextlib.suppress(OSError):
                self._send({"op": "stop"})

    def close(self) -> None:
        """Close the relay and the service's stdin, then wait for it to finish its recording."""
        with contextlib.suppress(OSError, AttributeError):
            self._socket.close()
        (self.directory / RIG_SOCKET).unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            self.process.stdin.close()
        try:
            self.process.wait(timeout=SERVICE_CLOSE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait()
        self._errors.close()
        event(self.directory, "aspire_rig_service_exit", returncode=self.process.returncode)


def watch_stop(directory: pathlib.Path, service: RigService, done: threading.Event) -> None:
    """Send the service a stop the moment the episode's stop marker appears (operator stop, episode end)."""
    was_stopped = False
    while not done.wait(0.05):
        stopped = (directory / "stopped").exists()
        if stopped and not was_stopped:
            service.stop()
        was_stopped = stopped


# =============================================================================
# The perception tools


def decode_image(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def observe(directory: pathlib.Path, cameras: Sequence[str]) -> _mcp_types.CallToolResult:
    """Fresh frames from `cameras` and both grippers' measured poses, kept under `observations/` in the record
    directory."""
    snapshot = rig_call(directory, "observe", cameras=list(cameras))
    observation = directory / "observations" / uuid.uuid4().hex
    observation.mkdir(parents=True)
    for role, data in snapshot["images"].items():
        (observation / f"{role}.jpg").write_bytes(base64.b64decode(data))
    details = {"time_s": snapshot["time_s"], "arms": snapshot["arms"], "image_cameras": list(snapshot["images"])}
    (observation / "state.json").write_text(json.dumps({**details, "state_unified": snapshot["state_unified"]}))
    event(directory, "aspire_observation", path=str(observation.relative_to(directory)),
          observation_time=snapshot["time_s"])  # fmt: skip
    images = [_mcp_types.ImageContent(type="image", mimeType="image/jpeg", data=data)
              for data in snapshot["images"].values()]  # fmt: skip
    return _mcp_types.CallToolResult(content=[_mcp_types.TextContent(type="text", text=json.dumps(details)), *images],
                                     structuredContent=details)  # fmt: skip


# SAM3's pinned weights, kept on disk so they survive reboots without a Hugging Face login.
SAM3_CACHE = _config.ASPIRE_HOME / "sam3-cache"


def sam3_detections(image: Image.Image, query: str) -> list[dict]:
    """SAM3's detections of `query` in `image` (`aspire_sam3.py` in its own environment on this computer), each with
    its mask as base64 PNG (`mask_png`), its pixel box and score."""
    source = io.BytesIO()
    image.save(source, format="PNG")
    python = _config.ASPIRE_HOME / "aspire-sam3-env/bin/python"
    result = subprocess.run(
        [str(python), str(pathlib.Path(__file__).with_name("aspire_sam3.py")), query, str(SAM3_CACHE)],
        input=source.getvalue(),
        capture_output=True,
        timeout=180,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("SAM3 inference failed: " + result.stderr.decode(errors="replace")[-1000:])
    return json.loads(result.stdout)


def detections_result(directory: pathlib.Path, frame: Image.Image, metadata: dict,
                      detections: list[dict]) -> _mcp_types.CallToolResult:  # fmt: skip
    """The detections drawn on the frame (tinted masks, numbered boxes) with their metadata, the masks themselves kept
    under `segmentations/` in the record directory and left out of the reply."""
    mask_dir = directory / "segmentations" / uuid.uuid4().hex
    mask_dir.mkdir(parents=True)
    drawing = ImageDraw.Draw(frame)
    for index, detection in enumerate(detections, start=1):
        mask_png = base64.b64decode(detection.pop("mask_png"))
        (mask_dir / f"mask-{index}.png").write_bytes(mask_png)
        mask = Image.open(io.BytesIO(mask_png)).convert("L")
        tint = Image.blend(frame, Image.new("RGB", frame.size, (0, 220, 150)), 0.4)
        frame.paste(tint, mask=mask)
        box = detection["box_xyxy_px"]
        drawing.rectangle(box, outline="white", width=2)
        drawing.text((box[0] + 2, box[1] + 2), str(index), fill="white", stroke_width=1, stroke_fill="black")
    metadata = {**metadata, "image_size_px": frame.size, "detections": detections}
    (mask_dir / "sam3.json").write_text(json.dumps(metadata))
    image = io.BytesIO()
    frame.save(image, format="JPEG", quality=90)
    return _mcp_types.CallToolResult(
        content=[
            _mcp_types.TextContent(type="text", text=json.dumps(metadata)),
            _mcp_types.ImageContent(
                type="image", mimeType="image/jpeg", data=base64.b64encode(image.getvalue()).decode("ascii")
            ),
        ],
        structuredContent=metadata,
    )


def segment_object(directory: pathlib.Path, camera: str, query: str) -> _mcp_types.CallToolResult:
    """SAM3's masks of `query` on a fresh frame of `camera`."""
    snapshot = rig_call(directory, "observe", cameras=[camera])
    frame = decode_image(snapshot["images"][camera])
    detections = sam3_detections(frame, query)
    return detections_result(directory, frame, {"camera": camera, "timestamp_s": snapshot["time_s"], "query": query},
                             detections)  # fmt: skip


def parse_target_pose(pose: dict) -> tuple[np.ndarray, np.ndarray]:
    """An ASPIRE absolute pose target -> (position in metres, unit quaternion w, x, y, z), both in the arms' frame.

    As in ASPIRE's `cap_move_to_pose`, the pose names `position`, `frame` (here only "world", the arms' frame) and
    exactly one orientation: `quaternion_wxyz`, or `rpy_deg` as fixed-axis XYZ degrees, R = Rz(yaw) @ Ry(pitch) @
    Rx(roll).
    """
    if not isinstance(pose, dict) or set(pose) - {"position", "frame", "rpy_deg", "quaternion_wxyz"}:
        raise ValueError("A target pose has position, frame and one of rpy_deg or quaternion_wxyz.")
    if pose.get("frame") != "world":
        raise ValueError('Give target poses in the arms\' frame: "frame": "world".')
    if ("rpy_deg" in pose) == ("quaternion_wxyz" in pose):
        raise ValueError("Give exactly one orientation: rpy_deg or quaternion_wxyz.")
    position = np.asarray(pose.get("position"), dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Position must be three finite coordinates in metres.")
    if "rpy_deg" in pose:
        rpy = np.asarray(pose["rpy_deg"], dtype=float)
        if rpy.shape != (3,) or not np.isfinite(rpy).all():
            raise ValueError("rpy_deg must be three finite angles in degrees.")
        return position, Rotation.from_euler("xyz", rpy, degrees=True).as_quat(scalar_first=True)
    quat = np.asarray(pose["quaternion_wxyz"], dtype=float)
    if quat.shape != (4,) or not np.isfinite(quat).all() or abs(np.linalg.norm(quat) - 1) > 0.001:
        raise ValueError("Orientation must be a unit quaternion in wxyz order.")
    return position, quat / np.linalg.norm(quat)


def save_frames(directory: pathlib.Path, name: str) -> None:
    """Every camera's fresh frame as `<name>-<camera>.jpg` in the record directory."""
    snapshot = rig_call(directory, "observe", cameras=rig_capabilities(directory)["cameras"])
    for role, data in snapshot["images"].items():
        (directory / f"{name}-{role}.jpg").write_bytes(base64.b64decode(data))


def motion_off(directory: pathlib.Path) -> str:
    """Why the episode's motion is off: the operator's stop, the failure that ended it, or the episode's end."""
    if (directory / "operator-stop").exists():
        return "The operator stopped this episode; motion is off until the next one."
    stopped = directory / "stopped"
    reason = stopped.read_text().strip() if stopped.is_file() else ""
    return f"Motion is off for this episode: {reason}" if reason else "This episode has ended; motion is off."


# =============================================================================
# Supervised moves


async def supervised_action(
    directory: pathlib.Path,
    arm: str,
    delta_m: list[float] | None = None,
    opening: float | None = None,
    target_pose: dict | None = None,
    *,
    auto_accept: bool = False,
) -> dict:
    """Preflight one bounded move (a translation, a move to an absolute pose, or a gripper opening) on the rig, have the
    operator approve it (unless `auto_accept`) and run it. The console shows `pending.json` and approves it with
    `<id>.approved`. A move that settles short of its goal or stalls returns its errors (`reached` false); one that
    fails (a robot fault, the operator's stop) stops the episode."""
    if sum(choice is not None for choice in (delta_m, opening, target_pose)) != 1:
        raise ValueError("Choose exactly one of a translation, a target pose or a gripper opening.")
    move: dict = {"arm": arm}
    if target_pose is not None:
        position, quaternion = parse_target_pose(target_pose)
        move.update(position_m=position.tolist(), quaternion_wxyz=quaternion.tolist())
    elif delta_m is not None:
        move["delta_m"] = list(delta_m)
    else:
        move["opening"] = opening
    if (directory / "stopped").exists():
        raise RuntimeError(motion_off(directory))
    preview = await asyncio.to_thread(rig_call, directory, "move", **move, preflight=True)
    action_id = uuid.uuid4().hex
    start, goal = preview["start_pose"], preview["goal_pose"]
    plan = {
        "id": action_id,
        "request": REQUEST.get(),
        "approval": "automatic" if auto_accept else "manual",
        "arm": arm,
        "delta_m": (np.asarray(goal["position_m"]) - np.asarray(start["position_m"])).tolist(),
        "opening": opening,
        "goal_m": goal["position_m"],
        "goal_quaternion_wxyz": goal["quaternion_wxyz"] if target_pose is not None else None,
        "turn_deg": preview["turn_deg"],
        "seconds": preview["seconds"],
        "start": preview["start"],
    }
    if (directory / "stopped").exists():
        raise RuntimeError(motion_off(directory))
    pending = directory / "pending.json"
    record = directory / f"{action_id}.json"
    record.write_text(json.dumps(plan, allow_nan=False))
    await asyncio.to_thread(save_frames, directory, f"{action_id}-before")
    if not auto_accept:
        os.link(record, pending)
    try:
        decision = directory / f"{action_id}.approved"
        if auto_accept:
            decision.write_text("automatic\n")
        else:
            try:
                async with asyncio.timeout(150):
                    while not decision.exists():
                        if (directory / "stopped").exists():
                            raise RuntimeError(motion_off(directory))
                        await asyncio.sleep(0.15)
            except TimeoutError:
                raise RuntimeError("No approval within 150 s, so the step did not run.") from None
            pending.unlink()
        if (directory / "stopped").exists():
            raise RuntimeError(motion_off(directory))
        result = await asyncio.to_thread(rig_call, directory, "move", **move, start=preview["start"],
                                         action_id=action_id)  # fmt: skip
        for key in ("start", "goal"):
            result.pop(key)
        (directory / f"{action_id}.result.json").write_text(json.dumps(result))
        # A move that settled short of its goal (`reached` false) is an imprecise arm's ordinary result, not a fault:
        # the agent gets its errors and carries on.
        try:
            await asyncio.to_thread(save_frames, directory, f"{action_id}-after")
        except RuntimeError as error:
            result["after_capture_error"] = str(error)
            (directory / f"{action_id}.result.json").write_text(json.dumps(result))
        return result
    except BaseException as error:
        (directory / f"{action_id}.error").write_text(str(error) or type(error).__name__)
        # A step that stops short or is refused leaves the arms held and known, so the agent carries on. One that
        # was interrupted or lost the station leaves them unknown: motion ends for the episode (the station's own
        # operator stops and robot faults end it there).
        if not isinstance(error, Exception) or isinstance(error, OSError):
            (directory / "stopped").write_text(
                f"a supervised step was interrupted or lost the station ({str(error) or type(error).__name__})."
            )
        raise
    finally:
        if not auto_accept:
            pending.unlink(missing_ok=True)


def tools_off(args: argparse.Namespace) -> frozenset[str]:
    """The tools the operator turned off for the session (ablations)."""
    return frozenset({"segment_object"} if args.no_segment_object else ())


def ablation_flags(args: argparse.Namespace) -> list[str]:
    return [f"--no-{name.replace('_', '-')}" for name in sorted(tools_off(args))]


_ACTION_ARGUMENTS = (
    'Pass exactly {"arm":"left","delta_m":[0,0,0.02]} for a translation or '
    '{"arm":"right","opening":0.5} for a gripper command, substituting the desired arm and values.'
)
_POSE_ARGUMENTS = (
    'Pass {"arm":"right","target_pose":{"position":[x,y,z],"frame":"world","rpy_deg":[roll,pitch,yaw]}}, or '
    '"quaternion_wxyz":[w,x,y,z] in place of "rpy_deg". Both orientations are absolute, in the arms\' frame of the '
    "measured poses; rpy_deg is fixed-axis XYZ in degrees, R = Rz(yaw) Ry(pitch) Rx(roll). One move goes at most 80 "
    "mm and turns at most 90 degrees from the measured pose, and the gripper keeps its opening."
)

# Extra MCP tools a session adds (`aspire_optimist.py`'s python and search_flora), each answered by its handler.
ToolHandler = Callable[[dict], Awaitable[list[_mcp_types.TextContent | _mcp_types.ImageContent]]]

_TARGET_POSE_SCHEMA = {
    "type": "object",
    "properties": {
        "position": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}},
        "frame": {"type": "string", "enum": ["world"]},
        "rpy_deg": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}},
        "quaternion_wxyz": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}},
    },
    "required": ["position", "frame"],
    "oneOf": [{"required": ["rpy_deg"]}, {"required": ["quaternion_wxyz"]}],
    "additionalProperties": False,
}
_ARM = {"type": "string", "enum": ["left", "right"]}
_VECTOR3 = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
_MOTION_TOOL_SPECS = (
    _mcp_types.Tool(
        name="supervised_action",
        description="Request one fixed-orientation translation or gripper adjustment. " + _ACTION_ARGUMENTS,
        inputSchema={
            "type": "object",
            "properties": {"arm": _ARM, "delta_m": _VECTOR3, "opening": {"type": "number", "minimum": 0, "maximum": 1}},
            "required": ["arm"],
            "oneOf": [{"required": ["delta_m"]}, {"required": ["opening"]}],
            "additionalProperties": False,
        },
    ),
    _mcp_types.Tool(
        name="move_to_pose",
        description="Request a move of one gripper to an absolute pose, orientation included. " + _POSE_ARGUMENTS,
        inputSchema={
            "type": "object",
            "properties": {"arm": _ARM, "target_pose": _TARGET_POSE_SCHEMA},
            "required": ["arm", "target_pose"],
            "additionalProperties": False,
        },
    ),
)


def perception_tool_specs(capabilities: dict) -> list[_mcp_types.Tool]:
    """The perception tools' MCP specs for the rig's cameras."""
    camera = {"type": "string", "enum": capabilities["cameras"]}
    query = {"type": "string", "minLength": 1, "maxLength": 160}
    specs = {
        "observe": _mcp_types.Tool(
            name="observe",
            description="Fresh images from the named cameras, with both grippers' measured poses and openings.",
            inputSchema={
                "type": "object",
                "properties": {"cameras": {"type": "array", "minItems": 1, "uniqueItems": True, "items": camera}},
                "required": ["cameras"],
                "additionalProperties": False,
            },
        ),
        "segment_object": _mcp_types.Tool(
            name="segment_object",
            description="Find objects by text with SAM3 in a fresh camera image. Returns numbered masks and pixel boxes.",
            inputSchema={
                "type": "object",
                "properties": {"camera": camera, "query": query},
                "required": ["camera", "query"],
                "additionalProperties": False,
            },
        ),
    }
    return [specs[name] for name in PERCEPTION_TOOLS]


async def serve(
    directory: pathlib.Path,
    receipt: pathlib.Path,
    *,
    auto_accept: bool = False,
    motion_lock: asyncio.Lock | None = None,
    extra_tools: Sequence[_mcp_types.Tool] = (),
    extra_handlers: Mapping[str, ToolHandler] | None = None,
    tools_off: frozenset[str] = frozenset(),
) -> None:
    """Serve the episode's MCP tools on stdio until the agent disconnects, keeping each request's input, result and
    images under `directory`. `extra_tools` are listed after observe and answered by `extra_handlers`; a session whose
    handlers move the arms passes the `motion_lock` they hold, so supervised moves wait for them. `tools_off` names
    the perception tools the operator turned off (ablations)."""
    extra_handlers = extra_handlers or {}
    if {tool.name for tool in extra_tools} != set(extra_handlers):
        raise ValueError("Every extra tool needs exactly one handler.")
    capabilities = rig_capabilities(directory)
    perception = [spec for spec in perception_tool_specs(capabilities) if spec.name not in tools_off]
    available = {spec.name for spec in perception}
    server = Server("aspire")
    motion_lock = motion_lock or asyncio.Lock()

    @server.list_tools()
    async def list_tools():
        return [perception[0], *extra_tools, *_MOTION_TOOL_SPECS, *perception[1:]]

    async def dispatch(name: str, arguments: dict):
        if name in extra_handlers:
            return await extra_handlers[name](arguments)
        if name in MOTION_TOOLS:
            if motion_lock.locked():
                raise ValueError("One physical action is already pending.")
            async with motion_lock:
                result = await supervised_action(directory, auto_accept=auto_accept, **arguments)
                receipt.touch()
                return [_mcp_types.TextContent(type="text", text=json.dumps(result))]
        if name in tools_off:
            raise ValueError(f"The operator turned {name} off for this session.")
        if name not in available:
            raise ValueError(f"Unknown tool {name!r} on this rig (it has {sorted(available)}).")
        if name == "segment_object":
            result = await asyncio.to_thread(segment_object, directory, arguments["camera"], arguments["query"])
        else:
            result = await asyncio.to_thread(observe, directory, arguments["cameras"])
        receipt.touch()
        return result

    next_request = 1

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        nonlocal next_request
        tool_id = uuid.uuid4().hex
        while True:
            number = next_request
            next_request += 1
            record = directory / f"request-{number:04d}"
            try:
                record.mkdir()
                break
            except FileExistsError:
                pass
        (record / "input.json").write_text(json.dumps({"tool": name, "arguments": arguments}))
        token = REQUEST.set(number)
        event(directory, "aspire_tool_start", tool=name, id=tool_id, request=number, arguments=arguments, message=name)
        try:
            result = await dispatch(name, arguments)
            payload = (
                {"content": [block.model_dump(mode="json") for block in result]}
                if isinstance(result, list)
                else result.model_dump(mode="json")
            )
            details = payload.get("structuredContent") or {}
            roles = details.get("image_cameras") or ([details["camera"]] if details.get("camera") else [])
            images = [block["data"] for block in payload["content"] if block.get("type") == "image"]
            if roles and len(roles) == len(images):
                (record / "observation.json").write_text(json.dumps({"images": dict(zip(roles, images, strict=True))}))
            for index, block in enumerate(payload["content"]):
                if block.get("type") == "image":
                    suffix = ".png" if block["mimeType"] == "image/png" else ".jpg"
                    path = record / f"image-{index}{suffix}"
                    path.write_bytes(base64.b64decode(block.pop("data")))
                    block["path"] = path.name
            (record / "result.json").write_text(json.dumps(payload))
            event(
                directory, "aspire_tool_end", tool=name, id=tool_id, request=number, error=payload.get("isError", False)
            )
            return result
        except BaseException as error:
            event(
                directory,
                "aspire_tool_error",
                tool=name,
                id=tool_id,
                request=number,
                error=str(error) or type(error).__name__,
            )
            raise
        finally:
            REQUEST.reset(token)

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


class OperatorStopError(Exception):
    pass


def public_event(value):
    if isinstance(value, str) and "<|content_thinking|>" in value:
        for marker in ("<|content_final|>", "<|content_answer|>"):
            if marker in value:
                return value.rsplit(marker, 1)[1]
        return ""
    if isinstance(value, list):
        return [public_event(item) for item in value if not private_block(item)]
    if isinstance(value, dict):
        return {
            key: public_event(item)
            for key, item in value.items()
            if key
            not in {
                "thinking",
                "signature",
                "encrypted_content",
                "reasoning_content",
                "reasoning",
                "thought",
                "thoughts",
            }
            and not private_block(item)
        }
    return value


def private_block(value) -> bool:
    hidden = ("thinking", "redacted_thinking", "reasoning", "thought", "thought_delta")
    return isinstance(value, dict) and (
        value.get("type") in hidden or value.get("event") in hidden or value.get("step_type") in hidden
    )


class OperatorInput:
    """The console's lines on stdin, read unbuffered so `select` sees each one as it arrives (an empty line is Enter)."""

    def __init__(self) -> None:
        self.pending = bytearray()
        self.lines: list[str] = []
        self.closed = False

    def poll(self, wait_s: float) -> str | None:
        if not self.lines and not self.closed and select.select([sys.stdin.fileno()], [], [], wait_s)[0]:
            data = os.read(sys.stdin.fileno(), 4096)
            self.closed = not data
            self.pending.extend(data)
            *done, rest = self.pending.split(b"\n")
            self.pending[:] = rest
            self.lines.extend(line.decode(errors="replace").strip() for line in done)
        return self.lines.pop(0) if self.lines else None

    def wait(self, service: RigService) -> str | None:
        """The operator's next line, or None once the console closed stdin; raises if the rig's service ends first."""
        while True:
            if service.ended():
                raise RuntimeError("The rig's tool service ended.")
            line = self.poll(0.5)
            if line is not None or self.closed:
                return line


def run_provider(command, cwd, env, directory: pathlib.Path, timeout: int, service: RigService,
                 operator: OperatorInput) -> str:  # fmt: skip
    """Run one episode's agent until it finishes or the operator ends the episode (q); returns why it ended."""
    deadline = time.monotonic() + timeout
    with (directory / "provider.stderr").open("a") as errors, (directory / "transcript.jsonl").open("a") as transcript:
        provider = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=errors,
            start_new_session=True,
        )
        pending = bytearray()
        try:
            while True:
                if service.ended():
                    raise RuntimeError("The rig's tool service ended while the agent was active.")
                if time.monotonic() > deadline:
                    raise TimeoutError("Agent session timed out.")
                line = operator.poll(0)
                if line == "q" or operator.closed:
                    event(directory, "aspire_operator_end")
                    print(f"Ending episode {EPISODE.get()}: the agent stops and the rig drops what it was doing",
                          flush=True)  # fmt: skip
                    return "operator ended the episode"
                if line is not None:
                    print(f"Unknown command {line!r} (running): q ends the episode.", flush=True)
                if not select.select([provider.stdout], [], [], 0.25)[0]:
                    continue
                data = os.read(provider.stdout.fileno(), 65536)
                pending.extend(data)
                lines = pending.split(b"\n")
                pending = lines.pop() if data else bytearray()
                for line in lines:
                    if not line:
                        continue
                    entry = json.loads(line)
                    if private_block(entry) or private_block(entry.get("item")):
                        continue
                    entry = public_event(entry)
                    transcript.write(
                        json.dumps({"wall_s": time.time(), "episode": EPISODE.get(), "entry": entry}) + "\n"
                    )
                    transcript.flush()
                    update = entry.get("step_update") or {}
                    if update.get("tool_name") and update.get("state") == "started":
                        print("Tool " + update["tool_name"], flush=True)
                    message = entry.get("message") or {}
                    for block in message.get("content", []) if isinstance(message, dict) else []:
                        if block.get("type") == "text":
                            print(block["text"], flush=True)
                        elif block.get("type") == "tool_use":
                            print("Tool " + block["name"], flush=True)
                    item = entry.get("item") or {}
                    if item.get("type") == "agent_message" and entry.get("type") == "item.completed":
                        print(item.get("text", ""), flush=True)
                    elif item.get("type") == "mcp_tool_call":
                        print(f"Tool {item.get('tool')} {entry['type']}", flush=True)
                    if entry.get("event") == "result":
                        result = entry["result"]
                        print(result.get("response") or result.get("error") or result["status"], flush=True)
                        if result.get("status") != "SUCCESS":
                            raise RuntimeError(f"Antigravity finished with status {result.get('status')}")
                    if entry.get("is_error") or entry.get("type") in {"error", "turn.failed"}:
                        print(
                            f"Provider error: {entry.get('result') or entry.get('error') or entry.get('message')}",
                            flush=True,
                        )
                if not data:
                    break
            status = provider.wait(timeout=max(1, deadline - time.monotonic()))
            event(directory, "aspire_provider_exit", returncode=status)
            if status:
                raise RuntimeError(f"Agent exited with code {status}. See {directory}/provider.stderr")
            return "the agent finished"
        finally:
            (directory / "stopped").touch()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(provider.pid, signal.SIGTERM)
            try:
                provider.wait(timeout=4)
            except subprocess.TimeoutExpired:
                os.killpg(provider.pid, signal.SIGKILL)
                provider.wait()
            provider.stdout.close()


async def chat_agent(directory: pathlib.Path, server_args: list[str], tool_timeout_s: int) -> None:
    """Drive the same MCP tools as the CLI agents with the run's planner, an OpenAI-compatible catalog model, one
    structured tool choice per turn."""
    from mcp import ClientSession
    from mcp import StdioServerParameters
    from mcp.client.stdio import stdio_client

    from apps.planner_harness.planner import providers

    config = json.loads((directory / "run.json").read_text())
    provider = providers.load_catalog(pathlib.Path(config["models_file"]))[config["planner"]]
    params = StdioServerParameters(
        command=sys.executable, args=server_args, env={"PYTHONPATH": os.environ["PYTHONPATH"]}
    )
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        specs = (await session.list_tools()).tools
        names = [spec.name for spec in specs]
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["tool", "arguments", "answer"],
            "properties": {
                "tool": {"type": "string", "enum": [*names, "finish"]},
                "arguments": {"type": "string"},
                "answer": {"type": "string"},
            },
        }
        instructions = (
            "Choose one tool per turn. Put its arguments in a JSON-encoded object string. "
            "Choose finish with a final answer when the task is complete. Tool definitions:\n"
            + json.dumps([spec.model_dump(include={"name", "description", "inputSchema"}) for spec in specs])
        )
        instruction = instructions + "\n" + (directory / "prompt.txt").read_text()
        history = []
        name, arguments = "observe", {"cameras": ["top", "left_wrist", "right_wrist"]}
        turn = 0
        while True:
            result = await session.call_tool(name, arguments, read_timeout_seconds=dt.timedelta(seconds=tool_timeout_s))
            content = [{"type": "text", "text": block.text} for block in result.content if block.type == "text"]
            pictures = [
                Image.open(io.BytesIO(base64.b64decode(block.data))).convert("RGB")
                for block in result.content
                if block.type == "image"
            ]
            if pictures:
                # Keep the three labelled camera views together on a server with a two-image context limit.
                strip = Image.new("RGB", (sum(pic.width for pic in pictures), max(pic.height for pic in pictures) + 20))
                draw = ImageDraw.Draw(strip)
                roles = (result.structuredContent or {}).get("image_cameras") or [arguments.get("camera", "top")]
                x = 0
                for camera, picture in zip(roles, pictures, strict=True):
                    draw.text((x + 4, 2), camera, fill="white")
                    strip.paste(picture, (x, 20))
                    x += picture.width
                jpeg = io.BytesIO()
                strip.save(jpeg, format="JPEG", quality=90)
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode("ascii")
                        },
                    }
                )
            context = instruction + "\nRecent tool calls and results:\n" + "\n".join(history[-12:])
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": context + f"\nCurrent result of {name}:"}, *content],
                }
            ]
            turn += 1
            artifacts = directory / "chat_agent" / f"turn-{turn:04d}"
            artifacts.mkdir(parents=True)
            messages[0]["content"].append(
                {
                    "type": "text",
                    "text": "Respond with only a JSON object. Required schema: "
                    + json.dumps(schema)
                    + '\nExample final answer: {"tool":"finish","arguments":"{}","answer":"Task complete."}',
                }
            )
            with tempfile.TemporaryDirectory() as tmp:
                raw_dir = pathlib.Path(tmp)
                try:
                    await asyncio.to_thread(
                        provider.chat,
                        messages,
                        schema,
                        effort=config["planner_effort"],
                        role="planner",
                        artifacts=raw_dir,
                    )
                except ValueError:
                    # Some server replies contain a delimited thinking channel. Parse only their final answer below.
                    if not (raw_dir / "response.json").exists():
                        raise
                finally:
                    for path in raw_dir.glob("*.json"):
                        (artifacts / path.name).write_text(json.dumps(public_event(json.loads(path.read_text()))))
            response = json.loads((artifacts / "response.json").read_text())
            answer = response["choices"][0]["message"]["content"]
            try:
                reply = providers.json_object(answer)
                if set(reply) != {"tool", "arguments", "answer"} or not all(isinstance(v, str) for v in reply.values()):
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError("The model did not return a structured tool choice or final answer.") from None
            if reply["tool"] == "finish":
                print(
                    json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": reply["answer"]}}),
                    flush=True,
                )
                return
            history.append(
                json.dumps(
                    {
                        "tool": name,
                        "arguments": arguments,
                        "result": [block["text"][:1500] for block in content if block["type"] == "text"],
                    }
                )
            )
            name = reply["tool"]
            if name not in names:
                raise ValueError(f"The model selected unknown tool {name!r}.")
            arguments = json.loads(reply["arguments"])
            if not isinstance(arguments, dict):
                raise ValueError("The model's tool arguments must be a JSON object.")
            print(
                json.dumps(
                    {"type": "item.started", "item": {"type": "mcp_tool_call", "tool": name, "arguments": arguments}}
                ),
                flush=True,
            )


def agent_command(
    args: argparse.Namespace,
    prompt: str,
    tmp: str,
    server_args: list[str],
    *,
    module: str,
    tools: Sequence[str],
    tool_timeout_s: int,
) -> list[str]:
    """The provider CLI command for one agent run, its MCP server started with `server_args`, allowed `tools` and the
    supervised moves. An OpenAI-compatible model runs `module`'s `--chat-agent`."""
    module_root = str(pathlib.Path(__file__).resolve().parents[2])
    tools = [*tools, *MOTION_TOOLS]
    mcp_servers = {"cap": {"command": sys.executable, "args": server_args, "env": {"PYTHONPATH": module_root}}}
    if args.provider == "claude_cli":
        return [
            _config.claude_binary(),
            "-p",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--no-session-persistence",
            *(["--output-format", "stream-json", "--verbose"] if args.record_dir else []),
            "--tools",
            "",
            "--allowedTools",
            ",".join(f"mcp__cap__{tool}" for tool in tools),
            "--mcp-config",
            json.dumps({"mcpServers": mcp_servers}),
            "--model",
            args.model,
            "--effort",
            args.effort,
            "--",
            prompt,
        ]
    if args.provider == "openai_compatible":
        return [sys.executable, "-m", module, "--record-dir", str(args.record_dir), "--chat-agent",
                json.dumps(server_args)]  # fmt: skip
    if args.provider == "agy_cli":
        config_dir = pathlib.Path(tmp) / ".agents"
        config_dir.mkdir()
        (config_dir / "mcp_config.json").write_text(json.dumps({"mcpServers": mcp_servers}))
        settings = {
            "toolPermission": "request-review",
            "permissions": {
                "allow": ["mcp(cap/*)"],
                "deny": ["command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)"],
            },
        }
        return [
            "agy",
            "--model",
            args.model,
            "--effort",
            args.effort,
            "--settings",
            json.dumps(settings),
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            "-p=" + prompt,
        ]
    codex_settings = [
        f"model_reasoning_effort={args.effort}",
        f"mcp_servers.cap.command={json.dumps(sys.executable)}",
        f"mcp_servers.cap.args={json.dumps(server_args)}",
        f"mcp_servers.cap.env.PYTHONPATH={json.dumps(module_root)}",
        "mcp_servers.cap.required=true",
        *(f'mcp_servers.cap.tools.{tool}.approval_mode="approve"' for tool in tools),
        f"mcp_servers.cap.tool_timeout_sec={tool_timeout_s}",
    ]
    return [
        "codex",
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        *(["--json"] if args.record_dir else []),
        "--skip-git-repo-check",
        "--disable",
        "shell_tool",
        "-s",
        "read-only",
        "-m",
        args.model,
        *(argument for setting in codex_settings for argument in ("-c", setting)),
        "--",
        prompt,
    ]


def episode_prompt(directory: pathlib.Path, episode: int, prompt: str, learner: _skills.Learner | None) -> str:
    """The session prompt plus, when learning, the lineage's newest skill (kept with the run as skills/NNN.md)."""
    if learner is None:
        return prompt
    section = learner.prompt_section()
    (directory / "skills").mkdir(exist_ok=True)
    (directory / "skills" / f"episode_{episode:03d}.md").write_text(section.strip() + "\n")
    return prompt + section


def learn(
    directory: pathlib.Path, episode: int, outcome: str, ended: str, learner: _skills.Learner, env: dict[str, str]
) -> None:
    """Distill the finished episode into the lineage's next skill version; a failed reflection leaves it as it was."""
    print("Updating the task skill from this episode...", flush=True)
    event(directory, "aspire_skill_reflect_start", lineage=learner.lineage, message="Updating the task skill")
    try:
        update = learner.learn(directory, episode, outcome, ended, env)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        event(directory, "aspire_skill_error", lineage=learner.lineage, message=f"Skill update failed: {error}")
        print(f"Skill update failed, the skill stays as it was: {error}", flush=True)
        return
    message = f"Skill {update['lineage']} v{update['version']}: {update['change']}"
    event(directory, "aspire_skill_update", message=message, **update)
    print(message, flush=True)


def home_arms(directory: pathlib.Path, service: RigService) -> None:
    print("Homing...", flush=True)
    clear_stop(directory)
    service.call("clear_stop")
    event(directory, "aspire_home_start", message="Homing both arms")
    result = service.call("home")
    event(directory, "aspire_home_end", result=result, message="Home complete")
    print("Home reached", flush=True)


def clear_stop(directory: pathlib.Path) -> None:
    """Let rig control run again after the previous episode's stop, dropping its unanswered motion preview."""
    for name in ("stopped", "operator-stop", "pending.json"):
        (directory / name).unlink(missing_ok=True)


@dataclasses.dataclass(frozen=True)
class Harness:
    """What sets one ASPIRE harness's sessions apart."""

    # The harness's name in skill lineages.
    name: str
    # The module that serves the episode's MCP tools (and runs the chat agent).
    module: str
    # The agent's instructions, from the rig's capabilities (the tool service's ready message).
    prompt: Callable[[dict], str]
    # The tools the agent may call besides the rig's perception tools and the supervised moves.
    tools: tuple[str, ...] = ()
    # How long one tool call may run.
    tool_timeout_s: int = 240
    # The rig's policy server the session imagines with, if any.
    server: str | None = None
    # Extra arguments of the episode's MCP server.
    server_args: tuple[str, ...] = ()


@contextlib.contextmanager
def rig_session(args: argparse.Namespace, rig: _config.Rig, harness: Harness, info: dict):
    """The session's tool service (the arms, the cameras and the recording), sent a stop the moment the episode's stop
    marker appears; an operator stop (SIGTERM) ends the session."""

    def stopped(_number, _frame):
        raise OperatorStopError

    directory = args.record_dir
    previous = signal.signal(signal.SIGTERM, stopped)
    try:
        service = RigService(directory, rig, harness.server, info["rig_rollout"], info)
        watching = threading.Event()
        threading.Thread(target=watch_stop, args=(directory, service, watching), daemon=True).start()
        try:
            print(f"Recording {', '.join(service.capabilities['cameras'])} in {info['rig_rollout']}", flush=True)
            yield service
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            (directory / "trial-end.json").write_text(json.dumps({
                "finished": dt.datetime.now(dt.UTC).isoformat(),
                "operator_stopped": (directory / "operator-stop").exists(),
            }))  # fmt: skip
            (directory / "stopped").touch()
            watching.set()
            print("Finishing the recording...", flush=True)
            service.close()
            if service.process.returncode:
                raise RuntimeError(f"The rig's tool service exited with code {service.process.returncode}. See "
                                   f"{directory}/tool_service.stderr")  # fmt: skip
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_session(args: argparse.Namespace, env: dict[str, str], harness: Harness) -> None:
    """Run recorded episodes the way the rig client does: the console's Enter starts one (homing the arms first), q
    ends it, its outcome is s, f or Enter, r homes the arms and q between episodes ends the session."""
    directory = args.record_dir
    rig = _config.load_rig(args.rig)
    info = json.loads((directory / "run.json").read_text())
    label = f"ASPIRE {args.model} {args.effort}, " + ("auto-accept" if args.auto_accept else "supervised")
    timeout = 1800
    operator = OperatorInput()
    index, needs_home = 0, True
    learner = None
    if args.learning:
        learner = _skills.Learner.start(json.loads(args.learning), task=args.task, harness=harness.name,
                                        provider=args.provider, model=args.model, effort=args.effort)  # fmt: skip
        version = learner.current()[0]
        event(directory, "aspire_skill_lineage", lineage=learner.lineage, version=version,
              message=f"Learning in skill lineage {learner.lineage} from version {version}")  # fmt: skip
        print(f"Learning in skill lineage {learner.lineage}, starting from version {version}", flush=True)
    episode_info = {"instruction": args.task, "planner": info.get("planner"),
                    "planner_effort": info.get("planner_effort"), "harness": harness.name}  # fmt: skip
    with rig_session(args, rig, harness, info) as service:
        prompt = harness.prompt(service.capabilities)
        (directory / "prompt.txt").write_text(prompt)
        tools = (*PERCEPTION_TOOLS, *harness.tools)
        while True:
            home = " (homes the arms first)" if needs_home else ""
            print(
                f"Press Enter to start episode {index + 1}{home} (task: {args.task}). r homes the arms, q ends the "
                "session.",
                flush=True,
            )
            line = operator.wait(service)
            if line is None or line == "q":
                return
            if line == "r":
                home_arms(directory, service)
                needs_home = False
                continue
            if line != "":
                print(f"Unknown command {line!r} (between episodes).", flush=True)
                continue
            if needs_home:
                home_arms(directory, service)
            index += 1
            needs_home = True
            clear_stop(directory)
            service.call("clear_stop")
            service.call("start_episode", index=index, info=episode_info)
            EPISODE.set(index)
            event(directory, "aspire_episode_start", task=args.task)
            print(f"Episode {index} running · settings: {label} · task: {args.task}", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                receipt = pathlib.Path(tmp) / "observed"
                server_args = server_command(args, harness, receipt, episode=index)
                command = agent_command(args, episode_prompt(directory, index, prompt, learner), tmp, server_args,
                                        module=harness.module, tools=tools,
                                        tool_timeout_s=harness.tool_timeout_s)  # fmt: skip
                try:
                    reason = run_provider(command, tmp, env, directory, timeout, service, operator)
                    if reason == "the agent finished" and not receipt.exists():
                        reason = "the agent finished without retrieving a live camera image"
                except (RuntimeError, TimeoutError, OSError, json.JSONDecodeError) as error:
                    if service.ended():
                        raise
                    print(f"Agent error: {error}", flush=True)
                    reason = f"agent error: {error}"
            service.call("end_episode", index=index)
            event(directory, "aspire_episode_end", reason=reason)
            print(f"Episode {index} ended: {reason}", flush=True)
            print("Episode outcome: s (success), f (failure) or Enter (unlabelled): ", end="", flush=True)
            answer = operator.wait(service)
            outcome = {"s": "success", "f": "failure"}.get((answer or "").lower(), "unlabelled")
            service.call("label_episode", index=index, outcome=outcome)
            event(directory, "aspire_episode_outcome", outcome=outcome)
            print(f"Episode {index}: {outcome}", flush=True)
            if learner is not None and answer is not None:
                learn(directory, index, outcome, reason, learner, env)
            EPISODE.set(None)
            if answer is None:
                return


def server_command(
    args: argparse.Namespace, harness: Harness, receipt: pathlib.Path, *, episode: int | None = None
) -> list[str]:
    """The Python arguments that start the episode's MCP server."""
    command = ["-m", harness.module, "--serve", str(receipt), "--rig", str(args.rig), *harness.server_args,
               "--record-dir", str(args.record_dir), "--episode", str(episode), *ablation_flags(args)]  # fmt: skip
    if args.auto_accept:
        command.append("--auto-accept")
    return command


# =============================================================================
# The command line, shared with aspire_optimist.py


def session_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--rig", type=pathlib.Path, help="The rig file: the rig computer and its client's environment.")
    parser.add_argument("--chat-agent")
    parser.add_argument("--record-dir", type=pathlib.Path, help="The run directory (the console's), holding run.json.")
    parser.add_argument("--serve", type=pathlib.Path)
    parser.add_argument("--episode", type=int)
    parser.add_argument("--auto-accept", action="store_true", help="Run each requested move after its preflight.")
    parser.add_argument("--no-segment-object", action="store_true",
                        help="Ablation: no segment_object tool (SAM3 masks and boxes in an image).")  # fmt: skip
    parser.add_argument("--model")
    parser.add_argument("--provider", choices=("claude_cli", "codex_cli", "agy_cli", "openai_compatible"))
    parser.add_argument("--effort")
    parser.add_argument("--task")
    parser.add_argument("--instructions", default="")
    parser.add_argument(
        "--learning",
        help='Learn a task skill across episodes (JSON): {"mode": "new", "name": ...} or {"mode": "continue", '
        '"lineage": ..., "version": ...}; see aspire_skills.',
    )
    return parser


def check_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.learning and args.provider not in _skills.LEARNING_PROVIDERS:
        parser.error("Learning a task skill needs a Claude or Codex planner.")
    if not args.record_dir:
        parser.error("Give the run directory with --record-dir.")
    if not args.chat_agent and not args.rig:
        parser.error("Give the rig file with --rig.")
    if not (args.serve or args.chat_agent) and not all((args.model, args.effort, args.provider, args.task)):
        parser.error("An agent session requires provider, model, effort and task.")
    if args.provider == "claude_cli" and not (args.serve or args.chat_agent):
        try:
            _config.claude_binary()
        except FileNotFoundError as error:
            parser.error(str(error))


def session_prompt(
    args: argparse.Namespace,
    capabilities: dict,
    *,
    supervised_note: str = "",
    guide: str = "",
) -> str:
    """The agent's instructions: the robot, its frame and perception, the supervised-move guidance with a harness's
    `supervised_note`, its `guide`, then the operator's task and instructions."""
    cameras = json.dumps(capabilities["cameras"][:3])
    robot = (
        f"The robot is the {capabilities['robot']}: two arms with parallel grippers. Call observe with cameras "
        f"{cameras}. Use the fresh images and measured state for the operator's task. observe reports each gripper's "
        "pose in the arms' frame: its position in metres and its orientation as a quaternion w, x, y, z, whose axes "
        "are the gripper's own (x along its approach, from the wrist toward the fingertips; y along the line the jaws "
        "close on; z completing a right-handed frame), and its opening, 0 closed to 1 open. "
        + capabilities["frame"]
        + " "
    )
    robot += (
        "This session has no depth camera: judge where objects are from the camera images and the grippers' measured "
        "poses, and approach in small, checked moves. "
    )
    mode = (
        "Use supervised_action and move_to_pose for requested physical steps. The trial approval setting applies to "
        "each step. supervised_action translations keep the gripper's orientation, at most 80 mm in the arms' frame; "
        "jaw opening is 0 closed to 1 open. "
        + _ACTION_ARGUMENTS
        + " move_to_pose moves one gripper to an absolute pose, so it can also reorient the gripper. "
        + _POSE_ARGUMENTS
        + " If MCP returns an input validation error before dispatch, correct the arguments and retry once. "
        "A move whose result says reached: false stopped short or ended early when a gripper stalled (its ended "
        "reason and position_error_m say how far); the arms are imprecise and may have met contact, and the arm holds "
        "where it stopped. That is information, not an error: reobserve and continue. After a refused preflight, "
        "adjust the request. Stop only when motion is off (the operator stopped the episode or the robot faulted). "
        "Reobserve after each action. Do not infer contact or grasp success from a reached pose." + supervised_note
    )
    if args.auto_accept:
        mode += " The operator selected auto-accept. Each requested step executes after preflight."
    if capabilities["limits"]:
        mode += " " + capabilities["limits"]
    return (
        robot
        + mode
        + (f"\n\n{guide}\n\n" if guide else "\n")
        + "Operator task: "
        + args.task
        + "\nOperator instructions: "
        + args.instructions
    )


def agent_env(args: argparse.Namespace) -> dict[str, str]:
    """This environment without API keys or endpoints, so the agent CLIs use their signed-in accounts."""
    env = os.environ.copy()
    for key in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "OPENAI_BASE_URL",
    ):
        env.pop(key, None)
    if args.provider == "openai_compatible":
        # The chat agent runs the harness module itself, so it needs the repo on its path.
        env["PYTHONPATH"] = str(pathlib.Path(__file__).resolve().parents[2])
    return env
