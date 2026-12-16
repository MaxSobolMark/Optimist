"""A rig's configuration: everything the harness needs to know about one robot setup, in one JSON file.

The planner side (launcher, broker, console) runs on the operator's computer; the rig client runs wherever the robot
is (the same computer, or one reached with ssh). A rig file says how to start the rig client, which policy servers it
may use, what the planner is told about the robot, and which preset tasks the console offers. See `rigs/example.json`
for every field with a comment.
"""

import dataclasses
import hashlib
import json
import math
import pathlib
import re
import shlex
import shutil
import sys

import numpy as np

# The policy's three camera views, by the role it gives each: the model trained on exactly these, side by side in this
# order, so every rig maps its cameras onto them (a robot adapter may report more, which only the recording keeps).
CAMERA_ROLES = ("top", "left_wrist", "right_wrist")
# What the checker is told about the pictures it sees, by view: one camera, both wrist cameras ("both_wrists"), or all
# three ("all", which the rig client sends with its checks). A rig file's `camera_descriptions` replaces any of them, e.g. for a top camera that faces
# the robot, which puts its left arm on the picture's right.
DEFAULT_CAMERA_DESCRIPTIONS = {
    "top": (
        "The picture is from a camera above a two-armed robot, looking down at its table. The robot's left arm is on "
        "the picture's left."
    ),
    "left_wrist": "The picture is from a camera on a two-armed robot's left wrist, looking past its gripper's fingers.",
    "right_wrist": "The picture is from a camera on a two-armed robot's right wrist, looking past its gripper's fingers.",
    "both_wrists": (
        "The pictures are from cameras on a two-armed robot's left and right wrists, each looking past its own "
        "gripper's fingers."
    ),
    "all": (
        "The pictures show a two-armed robot now, from three cameras: the top camera, the left wrist camera and the "
        "right wrist camera. The robot's left arm is on the left of the top camera's picture."
    ),
}
_NAME = re.compile(r"[A-Za-z0-9_.\-]+")
# The repository root, which a rig file's client command may name as {repo}.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
# Where the ASPIRE tools live on the operator's computer: their Python environments (aspire-env, aspire-sam3-env),
# SAM3's weights (sam3-cache) and, for Optimist sessions when the console's own --index-dir has none, the FLORA step
# index.
ASPIRE_HOME = pathlib.Path.home() / "robot_agent_harnesses"


def claude_binary() -> str:
    """Claude Code's binary: the one on PATH, or where its installer puts it (~/.local/bin, which the PATH of a service
    started outside a login shell often lacks); raises FileNotFoundError when neither has it."""
    installed = pathlib.Path.home() / ".local/bin/claude"
    binary = shutil.which("claude") or (str(installed) if installed.is_file() else None)
    if binary is None:
        raise FileNotFoundError(
            f"Claude Code is not installed for this account: no claude on PATH or at {installed}. Install it and log "
            "in by running claude once, or pick another planner."
        )
    return binary


def _vector3(value, name: str) -> tuple[float, float, float]:
    if len(value) != 3 or not all(isinstance(v, int | float) and math.isfinite(v) for v in value):
        raise ValueError(f"{name} must be three finite numbers, got {value!r}.")
    return tuple(float(v) for v in value)


@dataclasses.dataclass(frozen=True)
class ArmBase:
    """Where one arm's base link sits in the rig frame: `position` in metres and, unless the base shares the rig's
    axes, its orientation as fixed-axis roll, pitch, yaw in radians (URDF `rpy`)."""

    position: tuple[float, float, float]
    rpy: tuple[float, float, float] | None = None

    @classmethod
    def from_json(cls, spec: dict, name: str) -> "ArmBase":
        rpy = spec.get("rpy")
        return cls(
            _vector3(spec["position"], f"{name}.position"), None if rpy is None else _vector3(rpy, f"{name}.rpy")
        )


@dataclasses.dataclass(frozen=True)
class RigArms:
    """The rig's two arms, which the client computes gripper poses and joint targets with (`state_bridge.py`): the
    chain from `base_link` to `tip_link` of the arm's URDF (`urdf`, absolute or relative to the repository root),
    the tool on the tip link (the grasp point between the closed fingertips, in metres, and the gripper's approach
    and jaw axes, in tip-link coordinates) and where each base sits in the rig frame.

    `name` names the arm model ("yam"): a server whose experts output that model's joints (metadata
    `action_outputs` `"<name>_joints"`) may drive these arms directly."""

    urdf: str
    base_link: str
    tip_link: str
    grasp_point_in_tip: tuple[float, float, float]
    approach_in_tip: tuple[float, float, float]
    jaw_in_tip: tuple[float, float, float]
    left_base: ArmBase
    right_base: ArmBase
    name: str = ""

    def __post_init__(self) -> None:
        approach, jaw = (np.asarray(v, dtype=np.float64) for v in (self.approach_in_tip, self.jaw_in_tip))
        if (
            abs(np.linalg.norm(approach) - 1) > 1e-6
            or abs(np.linalg.norm(jaw) - 1) > 1e-6
            or abs(approach @ jaw) > 1e-6
        ):
            raise ValueError("arms.approach_in_tip and arms.jaw_in_tip must be orthogonal unit vectors.")

    def urdf_path(self) -> pathlib.Path:
        path = pathlib.Path(self.urdf).expanduser()
        return path if path.is_absolute() else REPO_ROOT / path

    def gripper_axes_in_tip(self) -> np.ndarray:
        """The gripper's approach, jaw and up axes as the columns of a rotation, in tip-link coordinates."""
        approach, jaw = (np.asarray(v, dtype=np.float64) for v in (self.approach_in_tip, self.jaw_in_tip))
        return np.stack([approach, jaw, np.cross(approach, jaw)], axis=1)

    @classmethod
    def from_json(cls, spec: dict) -> "RigArms":
        return cls(
            urdf=str(spec["urdf"]),
            base_link=str(spec["base_link"]),
            tip_link=str(spec["tip_link"]),
            grasp_point_in_tip=_vector3(spec["grasp_point_in_tip"], "arms.grasp_point_in_tip"),
            approach_in_tip=_vector3(spec["approach_in_tip"], "arms.approach_in_tip"),
            jaw_in_tip=_vector3(spec["jaw_in_tip"], "arms.jaw_in_tip"),
            left_base=ArmBase.from_json(spec["left_base"], "arms.left_base"),
            right_base=ArmBase.from_json(spec["right_base"], "arms.right_base"),
            name=str(spec.get("name", "")),
        )

    def to_json(self) -> dict:
        """The rig file's `arms` for these arms (`from_json` reads it back)."""
        return json.loads(json.dumps(dataclasses.asdict(self)))


# How a request's frames may travel to a policy server (`Server.request_frames`), and the constant rate factor "h264"
# encodes them at.
REQUEST_FRAMES = ("raw", "h264")
REQUEST_H264_CRF = 12


@dataclasses.dataclass(frozen=True)
class Server:
    """A policy server the rig may use. `address` is host:port as the rig client reaches it."""

    name: str
    address: str
    label: str = ""
    # Best of N: candidates per request when the server is chosen. The highest-valued one runs, so more than one needs
    # `values`.
    candidates: int = 1
    # Whether the server scores its candidates with a value expert (IQL Q).
    values: bool = False
    # A server the launcher reaches on its own localhost and forwards to the rig computer over the client's ssh
    # connection (ssh -R), on the same port.
    forward: bool = False
    # How a request's camera frames travel: "raw" (as the models trained on them), or "h264" (each frame stack as one
    # clip, `REQUEST_H264_CRF`; a small fraction of the bytes, for a server whose metadata says it decodes H.264).
    request_frames: str = "raw"
    # An end-to-end policy that reads the task alone (a baseline such as Dream-1): the console offers it as its own
    # method, with no planner, checker or best of N, and never as the policy a planner drives.
    end_to_end: bool = False

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"Server name {self.name!r}: use letters, digits, '.', '_' or '-'.")
        host, _, port = self.address.rpartition(":")
        if not host or not port.isdecimal() or not 1 <= int(port) <= 65535:
            raise ValueError(f"Server {self.name}: address must be HOST:PORT, got {self.address!r}.")
        if not 1 <= self.candidates <= 16:
            raise ValueError(f"Server {self.name}: candidates must be 1 to 16.")
        if self.request_frames not in REQUEST_FRAMES:
            raise ValueError(f"Server {self.name}: request_frames must be one of {', '.join(REQUEST_FRAMES)}.")
        if self.end_to_end and self.candidates != 1:
            raise ValueError(f"Server {self.name}: an end-to-end policy takes one candidate.")
        if self.candidates > 1 and not self.values:
            raise ValueError(
                f'Server {self.name}: best of {self.candidates} picks by value, so the server needs values ("values": true).'
            )

    @property
    def port(self) -> int:
        return int(self.address.rpartition(":")[2])


@dataclasses.dataclass(frozen=True)
class Client:
    """How a trial starts the rig client."""

    # The command, run with the trial's environment (the HARNESS_* variables of `launcher.client_environment`) and
    # arguments: the mode (live, reset, setup, or service for an ASPIRE session), then `args`.
    # {python} is the launcher's Python and {repo} the repository root.
    command: str
    args: tuple[str, ...] = ()
    # ssh destination of the rig computer; empty runs the command on this computer.
    ssh: str = ""
    # Where the client writes its rollouts, on the rig computer: <rollouts>/<harness>/<run id>/.
    rollouts: str = ""
    # A command (on the rig computer) that prints the rig's processes as JSON, {"<name>": {"up": bool} or
    # {"pids": [...], "session": "<tmux session>"}, ...}: the console shows each one up or down.
    status_command: str = ""
    # Checkers the client asks itself instead of sending checks to the planner side (`settings.RIG_CHECKERS`).
    rig_checkers: tuple[str, ...] = ()

    @property
    def remote(self) -> bool:
        return bool(self.ssh)

    def command_argv(self) -> list[str]:
        """The command split into arguments, with {python} (this Python) and {repo} filled in."""
        return shlex.split(self.command.replace("{python}", sys.executable).replace("{repo}", str(REPO_ROOT)))


@dataclasses.dataclass(frozen=True)
class Level:
    """A named bundle of trial settings the console offers as one choice (the rig file's `levels`): who plans and
    checks, and the policy server's best of N. Everything else is fixed here and changeable in the console's
    advanced settings."""

    name: str
    planner: str
    checker: str
    server: str
    effort: str = "low"
    candidates: int = 1
    until: bool = True
    fail_check: bool = False
    show_checks: bool = True
    now_only: bool = False
    steps: str = "flora"
    # PolicyUntil's chunk cap; 0 takes the rig's until_max_chunks.
    chunks: int = 0
    # The page groups levels under their group's heading (empty: the rig's levels_label), in the order the groups first
    # appear; `note` replaces the level's summary under its name (e.g. "task prompt only" for a baseline). On an
    # effort_grid's levels it is the grid's name.
    group: str = ""
    note: str = ""
    # Set on the levels an `effort_grid` makes: the level's row and column in the page's grid, and whether the grid
    # highlights it.
    planner_tier: str = ""
    policy_tier: str = ""
    recommended: bool = False


@dataclasses.dataclass(frozen=True)
class TaskPreset:
    """A task the console offers as one click (the rig file's `task_presets`), with the planner instructions written
    for it: picking it fills both the task and the Planner instructions box."""

    name: str
    task: str
    instructions: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.task.strip():
            raise ValueError(f"Task preset {self.name!r} needs a name and a task.")


@dataclasses.dataclass(frozen=True)
class CropPreset:
    """Crop windows the Setup page offers as one click (the rig file's `crop_presets`): {role: [left, top, width,
    height]} as fractions of the frame, for some or all cameras; the others keep theirs. Picking one only places the
    frames: the operator still saves them."""

    name: str
    crops: dict[str, tuple[float, float, float, float]]
    note: str = ""

    def __post_init__(self) -> None:
        if not self.crops or not set(self.crops) <= set(CAMERA_ROLES):
            raise ValueError(f"Crop preset {self.name!r} must crop some of {CAMERA_ROLES}, got {sorted(self.crops)}.")
        for role, window in self.crops.items():
            left, top, width, height = window
            if min(left, top) < 0 or min(width, height) <= 0 or left + width > 1 or top + height > 1:
                raise ValueError(f"Crop preset {self.name!r}: the {role} window {window} leaves the frame.")


@dataclasses.dataclass(frozen=True)
class Uploads:
    """Where the console copies each finished trial in Google Cloud Storage (the rig file's `uploads`; see
    console/uploads.py): the launcher's run directory file by file under `<planner>/<run>/`, the rig client's rollout
    directory as one tar at `<rollouts>/<run>.tar`."""

    planner: str
    rollouts: str
    # A shell file sourced before every gcloud call, e.g. one exporting CLOUDSDK_CONFIG for a service account; empty
    # runs gcloud as whatever account it already has.
    gcloud_env: str = ""

    def __post_init__(self) -> None:
        for name in ("planner", "rollouts"):
            url = getattr(self, name)
            if not url.startswith("gs://") or url.endswith("/") or len(url) <= len("gs://"):
                raise ValueError(f"uploads.{name} must be a gs:// prefix without a trailing slash, got {url!r}.")


@dataclasses.dataclass(frozen=True)
class PolicyTier:
    server: str
    candidates: int = 1


@dataclasses.dataclass(frozen=True)
class EffortGrid:
    """The rig file's `effort_grid`: planner effort by policy effort, one level per pairing.

    `tiers` names the steps of both axes (e.g. Low, Medium, High); `planner_efforts[i]` and `policy[i]` are tier i's
    planner effort and policy server with its best of N. `recommended` lists [planner tier, policy tier] pairs the page
    highlights.
    """

    planner: str
    checker: str
    tiers: tuple[str, ...]
    planner_efforts: tuple[str, ...]
    policy: tuple[PolicyTier, ...]
    recommended: tuple[tuple[str, str], ...] = ()
    # What the page calls the grid when none of its pairings is selected (e.g. while a baseline is).
    name: str = ""

    def __post_init__(self) -> None:
        if not self.tiers or len(set(self.tiers)) != len(self.tiers):
            raise ValueError(f"effort_grid tiers must be distinct names, got {list(self.tiers)}.")
        if not len(self.planner_efforts) == len(self.policy) == len(self.tiers):
            raise ValueError(
                f"effort_grid needs one planner effort and one policy per tier ({len(self.tiers)}), got "
                f"{len(self.planner_efforts)} and {len(self.policy)}."
            )
        for pair in self.recommended:
            if len(pair) != 2 or not set(pair) <= set(self.tiers):
                raise ValueError(
                    f"effort_grid recommends {list(pair)}: give [planner tier, policy tier] from {list(self.tiers)}."
                )

    @classmethod
    def from_json(cls, spec: dict) -> "EffortGrid":
        return cls(
            planner=spec["planner"],
            checker=spec["checker"],
            tiers=tuple(spec["tiers"]),
            planner_efforts=tuple(spec["planner_efforts"]),
            policy=tuple(PolicyTier(**tier) for tier in spec["policy"]),
            recommended=tuple(tuple(pair) for pair in spec.get("recommended", ())),
            name=spec.get("name", ""),
        )

    def levels(self) -> tuple[Level, ...]:
        return tuple(
            Level(
                name=f"Planner {planner_tier} · Policy {policy_tier}",
                planner=self.planner,
                effort=effort,
                checker=self.checker,
                server=policy.server,
                candidates=policy.candidates,
                planner_tier=planner_tier,
                policy_tier=policy_tier,
                recommended=(planner_tier, policy_tier) in self.recommended,
                note=self.name,
            )
            for planner_tier, effort in zip(self.tiers, self.planner_efforts, strict=True)
            for policy_tier, policy in zip(self.tiers, self.policy, strict=True)
        )


# Advice for any rig, ahead of a rig's own: persistence through the setbacks of a real robot, and about the policy
# itself, which acts on Now and Next together, so a Next about another object or motion pulls it ahead of Now.
DEFAULT_PLANNER_INSTRUCTIONS = (
    "Keep working until the task is done. Setbacks are normal on a real robot: a dropped or knocked-over object, a "
    "missed grasp, a rejected or short motion. After one, observe, recover (pick the object up again, set a fallen "
    "container upright, try another approach or the other arm) and continue. End the episode only when the task is "
    "complete, or when you have tried every recovery you can think of and can say why none can work.\n"
    "The model tends to skip ahead if you have Now and Next relate to different things, it's better if they are two "
    "motions relating to the same thing."
)


@dataclasses.dataclass(frozen=True)
class Rig:
    name: str
    # How the planner names the robot ("YAM", "xArm 7 pair").
    robot: str
    # What the rig client sends the planner (FLORA.md's rig section starts with it).
    description: str
    client: Client
    servers: tuple[Server, ...]
    default_server: str
    presets: tuple[str, ...] = ()
    until_max_chunks: int = 5
    # Planner-side defaults for this rig (catalog names); the catalog's defaults otherwise.
    planner: str = ""
    checker: str = ""
    # The arms' kinematics and mounts (`RigArms`): required for a robot that takes joint targets, and what gives
    # any robot ASPIRE's reach check.
    arms: RigArms | None = None
    # The console's simple start choices, in order (low effort first), and what the page calls them.
    levels: tuple[Level, ...] = ()
    levels_label: str = "Effort"
    # Where each camera's policy crop sits, as fractions of its frame [left, top, width, height] (the console's Setup
    # page places them); none crops at the training window.
    camera_crops: dict[str, tuple[float, float, float, float]] | None = None
    # Which camera the robot adapter reports under each role, {role: adapter's role}, when its labels are wrong.
    camera_roles: dict[str, str] | None = None
    # What the checker is told about each view's pictures (`DEFAULT_CAMERA_DESCRIPTIONS`, with the rig file's own).
    camera_descriptions: dict[str, str] = dataclasses.field(default_factory=lambda: dict(DEFAULT_CAMERA_DESCRIPTIONS))
    # Where every episode starts (the console's Setup page sets it), in the robot's state layout: its joint vector, or
    # its 16D gripper poses; None starts from the adapter's own home.
    start_pose: tuple[float, ...] | None = None
    # The standing advice the console's "Load defaults" button puts in its Planner instructions box: the advice for
    # every rig (`DEFAULT_PLANNER_INSTRUCTIONS`), then the rig file's own `planner_instructions` when it has some.
    planner_instructions: str = DEFAULT_PLANNER_INSTRUCTIONS
    # Tasks with their own planner instructions, offered as one-click choices in the order given.
    task_presets: tuple[TaskPreset, ...] = ()
    # Crop windows the Setup page can place with one click.
    crop_presets: tuple[CropPreset, ...] = ()
    # Where finished trials are uploaded; none keeps them on this computer and the rig computer only.
    uploads: Uploads | None = None
    # A printable calibration board (a PDF; absolute, or relative to the repository root) for a rig whose 3D camera
    # ASPIRE locates objects with; the console links it on the ASPIRE form. Empty: none.
    calibration_board: str = ""

    def __post_init__(self) -> None:
        names = [server.name for server in self.servers]
        preset_names = [preset.name for preset in self.task_presets]
        if len(set(preset_names)) != len(preset_names):
            raise ValueError(f"Rig {self.name}: task preset names repeat.")
        if len(set(names)) != len(names):
            raise ValueError(f"Rig {self.name}: server names repeat.")
        if self.default_server not in names:
            raise ValueError(f"Rig {self.name}: default_server {self.default_server!r} is not one of {names}.")
        if self.server(self.default_server).end_to_end:
            raise ValueError(f"Rig {self.name}: default_server {self.default_server} is an end-to-end policy, which no "
                             "planner drives.")  # fmt: skip
        if not 1 <= self.until_max_chunks <= 50:
            raise ValueError(f"Rig {self.name}: until_max_chunks must be 1 to 50.")
        for level in self.levels:
            if level.server not in names:
                raise ValueError(
                    f"Rig {self.name}: level {level.name} names server {level.server!r}, not one of {names}."
                )
            server = self.server(level.server)
            if server.end_to_end:
                raise ValueError(f"Rig {self.name}: level {level.name} names {server.name}, an end-to-end policy: the "
                                 "console offers it as its own method, not as a planner level.")  # fmt: skip
            if level.candidates > 1 and not server.values:
                raise ValueError(
                    f"Rig {self.name}: level {level.name} takes best of {level.candidates} from {server.name}, which "
                    "returns no values."
                )

        if sorted(self.camera_descriptions) != sorted(DEFAULT_CAMERA_DESCRIPTIONS):
            raise ValueError(
                f"Rig {self.name}: camera_descriptions describes views {sorted(self.camera_descriptions)}; give some of "
                f"{list(DEFAULT_CAMERA_DESCRIPTIONS)}."
            )
        if self.start_pose is not None and not all(math.isfinite(value) for value in self.start_pose):
            raise ValueError(f"Rig {self.name}: start_pose must be finite numbers.")
        if self.camera_roles is not None and sorted(self.camera_roles) != sorted(CAMERA_ROLES):
            raise ValueError(f"Rig {self.name}: camera_roles needs each of {CAMERA_ROLES} once.")
        if self.camera_roles is not None and sorted(self.camera_roles.values()) != sorted(CAMERA_ROLES):
            raise ValueError(f"Rig {self.name}: camera_roles must map the roles onto each other (a permutation).")
        if self.camera_crops is not None:
            if sorted(self.camera_crops) != sorted(CAMERA_ROLES):
                raise ValueError(f"Rig {self.name}: camera_crops needs a window for each of {CAMERA_ROLES}.")
            for role, window in self.camera_crops.items():
                left, top, width, height = window
                if not (width > 0 and height > 0 and left >= 0 and top >= 0 and left + width <= 1 + 1e-6
                        and top + height <= 1 + 1e-6):  # fmt: skip
                    raise ValueError(f"Rig {self.name}: camera_crops.{role} {list(window)} is not inside the frame.")

    def calibration_board_path(self) -> pathlib.Path | None:
        if not self.calibration_board:
            return None
        path = pathlib.Path(self.calibration_board).expanduser()
        return path if path.is_absolute() else REPO_ROOT / path

    def server(self, name_or_address: str) -> Server:
        """A listed server by name, or an unlisted HOST:PORT as a plain single-candidate server."""
        for server in self.servers:
            if name_or_address in (server.name, server.address):
                return server
        return Server(name=name_or_address.replace(":", "_"), address=name_or_address, label=name_or_address)


def setup_path(rig_path: pathlib.Path) -> pathlib.Path:
    """The console's Setup record for a rig file, beside it: `<rig>.setup.json` (crops, camera roles, confirmations)."""
    rig_path = pathlib.Path(rig_path).expanduser()
    return rig_path.with_name(rig_path.stem + ".setup.json")


def rig_fingerprint(rig: Rig) -> str:
    """What a Setup confirmation is about: the robot and the client that drives it. Changing either asks again."""
    about = {"robot": rig.robot, "command": rig.client.command, "args": rig.client.args, "ssh": rig.client.ssh}
    return hashlib.sha256(json.dumps(about, sort_keys=True).encode()).hexdigest()[:16]


def _strip_comments(value):
    """Drop keys that start with "_" (comments) at every level."""
    if isinstance(value, dict):
        return {k: _strip_comments(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [_strip_comments(v) for v in value]
    return value


def load_rig(path: pathlib.Path) -> Rig:
    path = pathlib.Path(path).expanduser()
    spec = _strip_comments(json.loads(path.read_text()))
    client = spec.pop("client")
    client = Client(**{**client, **{k: tuple(client[k]) for k in ("args", "rig_checkers") if k in client}})
    servers = tuple(Server(**server) for server in spec.pop("servers"))
    presets = spec.pop("presets", [])
    if "presets_file" in spec:
        presets_path = (path.parent / spec.pop("presets_file")).expanduser()
        presets = presets + json.loads(presets_path.read_text())
    arms = spec.pop("arms", None)
    # The Setup page's crops and camera roles override the rig file's.
    record_path = setup_path(path)
    if record_path.exists():
        record = json.loads(record_path.read_text())
        for key in ("camera_crops", "camera_roles", "start_pose"):
            if record.get(key):
                spec[key] = record[key]
    if spec.get("start_pose"):
        spec["start_pose"] = tuple(float(value) for value in spec["start_pose"])
    if spec.get("camera_crops"):
        spec["camera_crops"] = {role: tuple(float(v) for v in window) for role, window in spec["camera_crops"].items()}
    levels = tuple(Level(**level) for level in spec.pop("levels", []))
    task_presets = tuple(TaskPreset(**preset) for preset in spec.pop("task_presets", []))
    crop_presets = tuple(
        CropPreset(
            **{**preset, "crops": {role: tuple(float(v) for v in window) for role, window in preset["crops"].items()}}
        )
        for preset in spec.pop("crop_presets", [])
    )
    if "effort_grid" in spec:
        levels += EffortGrid.from_json(spec.pop("effort_grid")).levels()
    uploads = spec.pop("uploads", None)
    spec["camera_descriptions"] = {**DEFAULT_CAMERA_DESCRIPTIONS, **spec.get("camera_descriptions", {})}
    spec["planner_instructions"] = "\n".join(
        part for part in (DEFAULT_PLANNER_INSTRUCTIONS, spec.get("planner_instructions", "").strip()) if part
    )
    return Rig(
        levels=levels,
        task_presets=task_presets,
        crop_presets=crop_presets,
        uploads=None if uploads is None else Uploads(**uploads),
        client=client,
        servers=servers,
        presets=tuple(dict.fromkeys(presets)),
        arms=None if arms is None else RigArms.from_json(arms),
        **spec,
    )
