"""The sandboxed Python kernel behind ASPIRE Optimist's `python` tool (`--no-optimist`: the same kernel without it).

The MCP server (`aspire_optimist.py`) starts one kernel per episode and sends it code; variables persist from one call
to the next. Before it reads any code the kernel locks itself down for good: Landlock lets it read only the Python
installation (the system's /usr and /etc and the ASPIRE environment) and write only its scratch directory, connect or
bind no TCP port, and signal no process outside itself; a seccomp filter refuses socket creation and io_uring outright
(for it and every child), so it has no network, no way to reach the robot except through the `rig` calls below, and no
access to keys or other users' files. The MCP server also kills it after a time limit.

The protocol, one JSON object per line on the kernel's original stdin and stdout (user code's own prints and the
standard streams of anything it runs are captured or sent to `kernel.log`, never onto the protocol):

- server -> kernel: {"code": "..."}; the kernel answers {"done": {"stdout", "error", "images"}} when it finishes;
- kernel -> server, while code runs: {"call": op, "args": {...}} for a rig call, answered {"reply": {"ok", "result" or
  "error"}}.
"""

import contextlib
import ctypes
import io
import json
import os
import pathlib
import resource
import struct
import sys
import traceback

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from scipy.spatial.transform import Rotation

# =============================================================================
# The sandbox

_SYSCALL_LANDLOCK_CREATE_RULESET = 444
_SYSCALL_LANDLOCK_ADD_RULE = 445
_SYSCALL_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_RULE_PATH_BENEATH = 1
_FS_EXECUTE, _FS_WRITE_FILE, _FS_READ_FILE, _FS_READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
# Every filesystem right of Landlock ABI 5 (execute through ioctl on devices).
_FS_ALL = (1 << 16) - 1
_FS_READ = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_NET_ALL = (1 << 0) | (1 << 1)
_SCOPE_ALL = (1 << 0) | (1 << 1)
_MINIMUM_LANDLOCK_ABI = 6
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_AUDIT_ARCH_X86_64 = 0xC000003E
_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_ALLOW = 0x7FFF0000
_EPERM = 1
# x86_64 syscalls the kernel refuses: socket, ptrace, process_vm_readv/writev, io_uring_setup/enter/register.
_DENIED_SYSCALLS = (41, 101, 310, 311, 425, 426, 427)
# Memory the kernel's code may map: plenty for numpy on a few video chunks, short of starving the planner computer.
_ADDRESS_SPACE_BYTES = 16 << 30


def _landlock(libc, read_paths: list[str], write_paths: list[str]) -> None:
    abi = libc.syscall(_SYSCALL_LANDLOCK_CREATE_RULESET, None, 0, 1)
    if abi < _MINIMUM_LANDLOCK_ABI:
        raise RuntimeError(f"The kernel sandbox needs Landlock ABI {_MINIMUM_LANDLOCK_ABI} or later, found {abi}.")
    attributes = struct.pack("QQQ", _FS_ALL, _NET_ALL, _SCOPE_ALL)
    ruleset = libc.syscall(_SYSCALL_LANDLOCK_CREATE_RULESET, ctypes.c_char_p(attributes), len(attributes), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    try:
        for paths, access in ((read_paths, _FS_READ), (write_paths, _FS_ALL)):
            for path in paths:
                descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    is_directory = os.path.isdir(path)
                    rights = access if is_directory else access & (_FS_EXECUTE | _FS_WRITE_FILE | _FS_READ_FILE)
                    rule = struct.pack("=Qi", rights, descriptor)
                    if libc.syscall(_SYSCALL_LANDLOCK_ADD_RULE, ruleset, _LANDLOCK_RULE_PATH_BENEATH,
                                    ctypes.c_char_p(rule), 0) != 0:  # fmt: skip
                        raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path}")
                finally:
                    os.close(descriptor)
        if libc.syscall(_SYSCALL_LANDLOCK_RESTRICT_SELF, ruleset, 0) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(ruleset)


def _seccomp(libc) -> None:
    """Refuse the denied syscalls with EPERM and kill on a foreign architecture or the x32 ABI."""

    def instruction(code: int, jump_true: int, jump_false: int, value: int) -> bytes:
        return struct.pack("HBBI", code, jump_true, jump_false, value)

    load_word, jump_equal, jump_greater_equal, ret = 0x20, 0x15, 0x35, 0x06
    program = [
        instruction(load_word, 0, 0, 4),
        instruction(jump_equal, 1, 0, _AUDIT_ARCH_X86_64),
        instruction(ret, 0, 0, _SECCOMP_RET_KILL_PROCESS),
        instruction(load_word, 0, 0, 0),
        instruction(jump_greater_equal, 0, 1, 0x40000000),
        instruction(ret, 0, 0, _SECCOMP_RET_KILL_PROCESS),
    ]
    for number in _DENIED_SYSCALLS:
        program += [instruction(jump_equal, 0, 1, number), instruction(ret, 0, 0, _SECCOMP_RET_ERRNO | _EPERM)]
    program.append(instruction(ret, 0, 0, _SECCOMP_RET_ALLOW))
    code = b"".join(program)
    buffer = ctypes.create_string_buffer(code)
    fprog = struct.pack("HxxxxxxQ", len(program), ctypes.addressof(buffer))
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.c_char_p(fprog), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "seccomp filter refused")


def lock_down(scratch: pathlib.Path) -> None:
    """Confine this process and its children for good (see the module docstring)."""
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise RuntimeError("The kernel sandbox is written for Linux on x86_64.")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    os.nice(10)
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
    resource.setrlimit(resource.RLIMIT_AS, (_ADDRESS_SPACE_BYTES, _ADDRESS_SPACE_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    environment = pathlib.Path(sys.prefix).resolve()
    read = ["/usr", "/etc", str(environment), *{str(pathlib.Path(path).resolve()) for path in sys.path if path}]
    read += [path for path in ("/sys/devices/system/cpu", "/dev/urandom", "/proc/self") if os.path.exists(path)]
    _landlock(libc, sorted({path for path in read if os.path.exists(path)}), [str(scratch), "/dev/null"])
    _seccomp(libc)


# =============================================================================
# The protocol and the rig


class _Channel:
    def __init__(self, reader, writer) -> None:
        self._reader, self._writer = reader, writer

    def send(self, message: dict) -> None:
        self._writer.write(json.dumps(message) + "\n")
        self._writer.flush()

    def receive(self) -> dict | None:
        line = self._reader.readline()
        return json.loads(line) if line else None


# The protocol channel, set once the kernel is locked down; a one-entry dict so `main` sets it without a global.
_CHANNEL: dict[str, _Channel] = {}
_SHOWN: list[tuple[Image.Image, str]] = []
MAX_IMAGES_PER_CALL = 12


def _call(op: str, **arguments) -> dict:
    _CHANNEL["protocol"].send({"call": op, "args": arguments})
    message = _CHANNEL["protocol"].receive()
    if message is None:
        raise SystemExit("The ASPIRE server closed the kernel.")
    reply = message["reply"]
    if not reply.get("ok"):
        raise RuntimeError(reply.get("error", "rig call failed"))
    return reply["result"]


def _array(value: dict) -> np.ndarray:
    import base64

    return np.load(io.BytesIO(base64.b64decode(value["npy"])), allow_pickle=False)


def _encoded(array: np.ndarray) -> dict:
    import base64

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return {"npy": base64.b64encode(buffer.getvalue()).decode("ascii")}


def _image(data: str) -> Image.Image:
    import base64

    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


# The unified 20D action: absolute, in the rig's world frame (metres; x forward, y toward the left arm, z up).
L_POS, R_POS = slice(0, 3), slice(3, 6)
L_ROT, R_ROT = slice(6, 12), slice(12, 18)
L_GRIP, R_GRIP = 18, 19
ACTION_HZ = 30.0


def rot6d_to_matrix(rot6d) -> np.ndarray:
    """6D rotations (the rotation matrix's first two columns, (r00, r10, r20, r01, r11, r21)) -> 3x3 matrices, by
    Gram-Schmidt as the rig decodes them."""
    rot6d = np.asarray(rot6d, dtype=np.float64)
    first = rot6d[..., 0:3] / np.linalg.norm(rot6d[..., 0:3], axis=-1, keepdims=True)
    second = rot6d[..., 3:6] - np.sum(first * rot6d[..., 3:6], axis=-1, keepdims=True) * first
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    return np.stack([first, second, np.cross(first, second)], axis=-1)


def matrix_to_rot6d(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def quat_to_rot6d(quat_xyzw) -> np.ndarray:
    return matrix_to_rot6d(Rotation.from_quat(np.asarray(quat_xyzw)).as_matrix())


def rot6d_to_quat(rot6d) -> np.ndarray:
    return Rotation.from_matrix(rot6d_to_matrix(rot6d)).as_quat()


def retime(actions, speed: float) -> np.ndarray:
    """`actions` played `speed` times as fast (0.5: twice as slow), resampled at 30 Hz with rotations slerped."""
    actions = np.asarray(actions, dtype=np.float64)
    if speed <= 0:
        raise ValueError("speed must be positive.")
    source = np.arange(len(actions)) / ACTION_HZ
    times = np.arange(0.0, source[-1] / speed + 1e-9, 1.0 / ACTION_HZ) * speed
    out = np.empty((len(times), actions.shape[1]))
    for index in range(actions.shape[1]):
        out[:, index] = np.interp(times, source, actions[:, index])
    if len(actions) > 1:
        from scipy.spatial.transform import Slerp

        for rotation in (L_ROT, R_ROT):
            slerp = Slerp(source, Rotation.from_matrix(rot6d_to_matrix(actions[:, rotation])))
            out[:, rotation] = matrix_to_rot6d(slerp(times).as_matrix())
    return out.astype(np.float32)


class Candidate:
    """One imagined future: its 90 actions (3 s at 30 Hz), value (with n > 1) and future frames with their times.

    A session can hold back some of it (`Imagination.returned`): its actions (in their place, five waypoints along
    them, or nothing) and its frames (in their place, a text summary of them, or nothing). Whatever is held back
    never reaches this kernel, and reading it raises an error that says so."""

    def __init__(self, index: int, actions: np.ndarray | None, value: float | None, frames: list[Image.Image] | None,
                 times_s: list[float] | None, *, waypoints: np.ndarray | None = None,
                 waypoint_times_s: list[float] | None = None, summary: str | None = None,
                 returned: dict | None = None) -> None:  # fmt: skip
        self.index, self.value = index, value
        self.returned = returned or {"actions": "full", "video": "frames"}
        self._actions, self._frames, self._times_s = actions, frames, times_s
        self._waypoints, self._waypoint_times_s, self._summary = waypoints, waypoint_times_s, summary

    def _withheld(self, kind: str, mode: str, instead: str):
        raise AttributeError(f"This session returns Optimist's {kind} as {mode!r}: {instead}")

    @property
    def actions(self) -> np.ndarray:
        if self._actions is None:
            mode = self.returned["actions"]
            self._withheld("actions", mode, ".waypoints holds five 20D poses along them." if mode == "waypoints"
                           else "imagined actions are not available.")  # fmt: skip
        return self._actions

    @property
    def waypoints(self) -> np.ndarray:
        """Five 20D actions along the imagined chunk, at .waypoint_times_s after now."""
        if self._waypoints is None:
            self._withheld("actions", self.returned["actions"], "waypoints are not available.")
        return self._waypoints

    @property
    def waypoint_times_s(self) -> list[float]:
        if self._waypoints is None:
            return self.waypoints
        return self._waypoint_times_s

    @property
    def frames(self) -> list[Image.Image]:
        if self._frames is None:
            mode = self.returned["video"]
            self._withheld("future frames", mode, ".summary describes them." if mode == "summary"
                           else "imagined frames are not available.")  # fmt: skip
        return self._frames

    @property
    def times_s(self) -> list[float]:
        if self._frames is None:
            return self.frames
        return self._times_s

    @property
    def summary(self) -> str:
        """A text summary of the imagined future, written by a separate call to the session's model."""
        if self._summary is None:
            self._withheld("future frames", self.returned["video"], "no summary was written.")
        return self._summary

    def sheet(self, columns: int = 1) -> Image.Image:
        return sheet(self.frames, columns=columns, labels=[f"+{time:.2f} s" for time in self.times_s])

    def __repr__(self) -> str:
        value = "" if self.value is None else f", value {self.value:.3f}"
        actions = {"full": "actions (90, 20)", "waypoints": "5 waypoints", "none": "no actions"}[
            self.returned["actions"]
        ]
        video = {"frames": f"{len(self._frames or [])} future frames", "summary": "a summary",
                 "none": "no future frames"}[self.returned["video"]]  # fmt: skip
        return f"Candidate({self.index}{value}, {actions}, {video})"


class Imagination:
    """Optimist's answer to one Now/Next text from the current scene."""

    def __init__(self, result: dict) -> None:
        returned = result.get("returned") or {"actions": "full", "video": "frames"}
        count = int(result["candidates"]) if "candidates" in result else len(_array(result["actions"]))
        actions = _array(result["actions"]) if "actions" in result else [None] * count
        waypoints = _array(result["waypoints"]) if "waypoints" in result else [None] * count
        values = result["values"] or [None] * count
        futures = ([[_image(frame) for frame in frames] for frames in result["futures_jpeg"]]
                   if "futures_jpeg" in result else [None] * count) or [[]] * count  # fmt: skip
        summaries = result.get("summaries") or [None] * count
        times = result.get("future_times_s") if "futures_jpeg" in result else None
        self.prompt = result["prompt"]
        self.returned = returned
        self.candidates = [
            Candidate(index, actions[index], values[index], futures[index], times, waypoints=waypoints[index],
                      waypoint_times_s=result.get("waypoint_times_s"), summary=summaries[index], returned=returned)
            for index in range(count)
        ]  # fmt: skip
        self.composite = _image(result["composite_jpeg"])
        self.history = [_image(frame) for frame in result["history_jpeg"]]
        self.history_info = result["history"]
        self.hold_action = np.asarray(result["hold_action"], np.float32)
        self.state = np.asarray(result["state_unified"], np.float32)

    def best(self) -> Candidate:
        if any(candidate.value is None for candidate in self.candidates):
            return self.candidates[0]
        return max(self.candidates, key=lambda candidate: candidate.value)

    def __repr__(self) -> str:
        return f"Imagination({self.prompt!r}, {self.candidates}, history {self.history_info})"


class Rig:
    """The robot, through the rig's tool service. Every call blocks until the rig answers."""

    def state(self) -> dict:
        """The arms now: `unified` (16D: left xyz, right xyz, left xyzw quaternion, right xyzw quaternion, left and
        right gripper opening) and `hold_action`, the absolute 20D action that holds them where they are."""
        result = _call("state")
        return {"unified": np.asarray(result["state_unified"], np.float32),
                "hold_action": np.asarray(result["hold_action"], np.float32),
                "moving_history_seconds": result["moving_history_seconds"]}  # fmt: skip

    def cameras(self) -> dict[str, Image.Image]:
        """The newest top, left_wrist and right_wrist frames, uncropped."""
        return {role: _image(data) for role, data in _call("cameras")["images"].items()}

    def execute(self, actions) -> dict:
        """Run absolute 20D actions at 30 Hz from the first, wait for the arms to settle and hold. Returns how it
        ended, `measured_actions` (the arms' measured poses as 20D actions, one per control tick, at
        `measured_times_s` from the start) and the final `state` and `hold_action`."""
        actions = np.asarray(actions, dtype=np.float32)
        result = _call("execute", actions=_encoded(actions))
        result["measured_actions"] = _array(result["measured_actions"])
        result["measured_times_s"] = _array(result["measured_times_s"])
        result["state"] = np.asarray(result.pop("state_unified"), np.float32)
        result["hold_action"] = np.asarray(result["hold_action"], np.float32)
        return result


# A session with Optimist turned off gets the plain `Rig`, so nothing it can inspect names Optimist.
class OptimistRig(Rig):
    """The robot and Optimist, through the rig's tool service. Every call blocks until the rig answers."""

    def imagine(self, now: str, next: str | None = None, n: int = 1) -> Imagination:
        """Ask Optimist for n imagined futures under "Now: <now>. Next: <next>.", conditioned on the current views and
        the last 1.5 s of arm motion. Nothing moves."""
        return Imagination(_call("imagine", now=now, next=next, n=n))

    def search_flora(self, query: str) -> list[dict]:
        """Training FLORA step sentences matching the words of `query` (up to six, best first)."""
        return _call("search_flora", query=query)


# =============================================================================
# Pictures


def _as_image(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    array = np.asarray(value)
    if array.dtype != np.uint8:
        array = np.clip(array * (255.0 if array.max(initial=0) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    return Image.fromarray(array[..., :3])


def show(*images, label: str = "") -> None:
    """Return pictures (PIL images, uint8 or float arrays, or lists of them) with this call's result."""
    for value in images:
        if isinstance(value, (list, tuple)):
            show(*value, label=label)
            continue
        _SHOWN.append((_as_image(value), label))


def sheet(images, columns: int = 4, labels=None, width: int | None = None) -> Image.Image:
    """A contact sheet of `images` in `columns`, each optionally labelled, scaled to `width` pixels per cell."""
    pictures = [_as_image(image) for image in images]
    if not pictures:
        raise ValueError("No images for the sheet.")
    width = width or pictures[0].width
    pictures = [picture.resize((width, max(1, round(picture.height * width / picture.width)))) for picture in pictures]
    height = max(picture.height for picture in pictures) + (16 if labels else 0)
    rows = (len(pictures) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, rows * height), "black")
    draw = ImageDraw.Draw(canvas)
    for index, picture in enumerate(pictures):
        x, y = (index % columns) * width, (index // columns) * height
        canvas.paste(picture, (x, y + (16 if labels else 0)))
        if labels:
            draw.text((x + 4, y + 1), str(labels[index]), fill="white", font=ImageFont.load_default(size=12))
    return canvas


_PLOT_COLORS = ((31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75))


def plot(*chunks, labels=None, rate_hz: float = ACTION_HZ, title: str = "") -> Image.Image:
    """Line charts of 20D action chunks against time: each arm's x, y and z (m) and both grippers (0 closed, 1 open),
    one color per chunk, every panel on its own scale."""
    panels = [("left x", 0), ("left y", 1), ("left z", 2), ("right x", 3), ("right y", 4), ("right z", 5),
              ("left gripper", L_GRIP), ("right gripper", R_GRIP)]  # fmt: skip
    chunks = [np.asarray(chunk, dtype=np.float64) for chunk in chunks]
    labels = list(labels or [f"chunk {index}" for index in range(len(chunks))])
    font = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=11)
    panel_w, panel_h, axis_w = 320, 170, 52
    canvas = Image.new("RGB", (4 * panel_w, 2 * panel_h + 34), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black", font=font)
    x = 8 + draw.textlength(title, font=font) + 24
    for index, label in enumerate(labels):
        color = _PLOT_COLORS[index % len(_PLOT_COLORS)]
        draw.line((x, 16, x + 18, 16), fill=color, width=3)
        draw.text((x + 24, 8), label, fill="black", font=font)
        x += 24 + draw.textlength(label, font=font) + 24
    longest = max(max(len(chunk) - 1, 1) for chunk in chunks) / rate_hz
    for panel, (name, dimension) in enumerate(panels):
        origin_x, origin_y = (panel % 4) * panel_w, (panel // 4) * panel_h + 34
        left, top = origin_x + axis_w, origin_y + 20
        right, bottom = origin_x + panel_w - 12, origin_y + panel_h - 22
        values = np.concatenate([chunk[:, dimension] for chunk in chunks])
        low, high = float(values.min()), float(values.max())
        if high - low < 2e-3:
            low, high = (low + high) / 2 - 1e-3, (low + high) / 2 + 1e-3
        draw.rectangle((left, top, right, bottom), outline=(200, 200, 200))
        draw.text((left, origin_y + 3), name, fill="black", font=font)
        draw.text((origin_x + 4, top - 6), f"{high:.3f}", fill=(90, 90, 90), font=small)
        draw.text((origin_x + 4, bottom - 6), f"{low:.3f}", fill=(90, 90, 90), font=small)
        draw.text((left, bottom + 4), "0 s", fill=(90, 90, 90), font=small)
        draw.text((right - 34, bottom + 4), f"{longest:.1f} s", fill=(90, 90, 90), font=small)
        for index, chunk in enumerate(chunks):
            xs = left + (right - left) * np.arange(len(chunk)) / rate_hz / longest
            ys = bottom - (bottom - top) * (chunk[:, dimension] - low) / (high - low)
            draw.line(list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=_PLOT_COLORS[index % len(_PLOT_COLORS)],
                      width=2)  # fmt: skip
    return canvas


# =============================================================================
# The loop


def _namespace(*, optimist: bool) -> dict:
    names = ("show", "sheet", "plot", "retime", "rot6d_to_matrix", "matrix_to_rot6d", "quat_to_rot6d",
             "rot6d_to_quat", "L_POS", "R_POS", "L_ROT", "R_ROT", "L_GRIP", "R_GRIP", "ACTION_HZ", "Rotation",
             "Image", "ImageDraw")  # fmt: skip
    module = sys.modules[__name__]
    rig = OptimistRig() if optimist else Rig()
    return {"__name__": "__aspire__", "np": np, "rig": rig, **{name: getattr(module, name) for name in names}}


def _shown_images() -> list[dict]:
    import base64

    images = []
    for shown, label in _SHOWN[:MAX_IMAGES_PER_CALL]:
        scale = min(1.0, 1568 / max(shown.size))
        picture = shown.resize((round(shown.width * scale), round(shown.height * scale))) if scale < 1 else shown
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=88)
        images.append({"jpeg": base64.b64encode(buffer.getvalue()).decode("ascii"), "label": label})
    return images


def main() -> None:
    scratch = pathlib.Path(sys.argv[1]).resolve()
    if sys.argv[2:] not in ([], ["--no-optimist"]):
        raise SystemExit(f"Usage: aspire_kernel.py SCRATCH [--no-optimist], not {sys.argv[1:]}.")
    optimist = not sys.argv[2:]
    scratch.mkdir(parents=True, exist_ok=True)
    protocol_in = os.fdopen(os.dup(0), "r", buffering=1)
    protocol_out = os.fdopen(os.dup(1), "w", buffering=1)
    log = os.open(scratch / "kernel.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.chdir(scratch)
    os.environ.clear()
    os.environ.update({"HOME": str(scratch), "TMPDIR": str(scratch), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
                       "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MPLCONFIGDIR": str(scratch)})  # fmt: skip
    lock_down(scratch)
    channel = _CHANNEL["protocol"] = _Channel(protocol_in, protocol_out)
    namespace = _namespace(optimist=optimist)
    while (message := channel.receive()) is not None:
        _SHOWN.clear()
        output = io.StringIO()
        error = None
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                exec(compile(message["code"], "<python>", "exec"), namespace)
        except BaseException as caught:
            if isinstance(caught, KeyboardInterrupt):
                raise
            frames = traceback.format_exception(caught)
            error = "".join(line for line in frames if 'File "' not in line or "<python>" in line)
        channel.send({"done": {"stdout": output.getvalue(), "error": error, "images": _shown_images(),
                                "images_dropped": max(0, len(_SHOWN) - MAX_IMAGES_PER_CALL)}})  # fmt: skip


if __name__ == "__main__":
    main()
