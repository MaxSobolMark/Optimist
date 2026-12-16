"""The console's Setup record for a rig: `<rig>.setup.json` beside the rig file.

It holds what a person settled on the Setup page: the camera roles and crops (which `config.load_rig` reads over the
rig file's), the last setup checks, and each confirmation. Confirmations are about one robot and one client: they
stand while the rig's fingerprint (`config.rig_fingerprint`) and the cameras' frame sizes stay the same, and a change
to either asks for them again. A rig is set up when its checks have no failure and every item is confirmed.
"""

import datetime
import json
import math
import pathlib
from typing import Any

from apps.planner_harness import config as _config

ITEMS = ("cameras", "colors", "crops", "arm_test")
# What the person is asked after the arm test (`arm_test.py`): question id -> (question, the likely cause of a "no").
ARM_TEST_QUESTIONS = {
    "left_first": (
        "Did the left arm move first, and only the left arm?",
        "The arms are swapped: the adapter reports or commands the right arm as the left. Ask your agent to check the "
        "arm order in the robot adapter (left arm first in the state, on +y).",
    ),
    "left_circle": (
        "Was the left arm's circle flat (level with the table) and clockwise seen from above?",
        "Counterclockwise means a mirrored axis (usually y: +y must point to the robot's left). A tilted or vertical "
        "circle means the axes are swapped or the pose frame is wrong. Ask your agent to check the adapter's frame "
        "(x forward, y left, z up, origin at the left arm's base).",
    ),
    "right_circle": (
        "Was the right arm's circle vertical (in the plane facing forward) and clockwise seen from behind the robot?",
        "Counterclockwise means a mirrored axis (y or z). A flat circle means y and z are swapped. Ask your agent to "
        "check the adapter's frame for the right arm, including the right base position in the rig file's arms.",
    ),
    "grippers": (
        "Did each gripper close, then open?",
        "Opening first means the gripper convention is flipped: 1 must be open and 0 closed. Ask your agent to fix the "
        "gripper scaling in the adapter.",
    ),
    "wrist_cameras": (
        "While each arm moved, was it that arm's wrist camera whose view moved?",
        "The wrist cameras are swapped: swap left wrist and right wrist under Cameras.",
    ),
}


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def load(rig_path: pathlib.Path) -> dict[str, Any]:
    path = _config.setup_path(rig_path)
    return json.loads(path.read_text()) if path.exists() else {}


def save(rig_path: pathlib.Path, record: dict[str, Any]) -> None:
    path = _config.setup_path(rig_path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=1) + "\n")
    temporary.replace(path)


def current(rig: _config.Rig, record: dict[str, Any]) -> dict[str, Any]:
    """`record` with its confirmations dropped if they were made for another robot or client."""
    if record.get("fingerprint") != _config.rig_fingerprint(rig):
        return {**record, "fingerprint": _config.rig_fingerprint(rig), "confirmed": {}, "checks": None}
    return record


def status(rig: _config.Rig, record: dict[str, Any]) -> dict[str, Any]:
    """What the page shows: each item's confirmation, the last checks, and whether the rig is set up."""
    changed = bool(record) and record.get("fingerprint") != _config.rig_fingerprint(rig)
    record = current(rig, record)
    confirmed = record.get("confirmed") or {}
    checks = record.get("checks")
    complete = all(item in confirmed for item in ITEMS) and checks is not None and not checks.get("failed")
    return {
        "complete": complete,
        "changed": changed,
        "confirmed": confirmed,
        "checks": checks,
        "camera_roles": record.get("camera_roles"),
        "camera_crops": record.get("camera_crops"),
        "start_pose": record.get("start_pose"),
        "start_pose_at": record.get("start_pose_at"),
    }


def note_frames(rig: _config.Rig, record: dict[str, Any], frames: dict[str, list[int]]) -> dict[str, Any]:
    """The record once the cameras' frame sizes are known: a new size (another camera) voids every confirmation."""
    record = current(rig, record)
    if record.get("frames") and record["frames"] != frames:
        record = {**record, "confirmed": {}}
    return {**record, "frames": frames}


def note_checks(rig: _config.Rig, record: dict[str, Any], failed: list[str]) -> dict[str, Any]:
    return {**current(rig, record), "checks": {"at": _now(), "failed": list(failed)}}


def confirm(
    rig: _config.Rig, record: dict[str, Any], item: str, answers: dict[str, Any] | None = None
) -> dict[str, Any]:
    if item not in ITEMS:
        raise ValueError(f"Unknown setup item {item!r}.")
    record = current(rig, record)
    entry = {"at": _now(), **({"answers": answers} if answers else {})}
    return {**record, "confirmed": {**(record.get("confirmed") or {}), item: entry}}


def unconfirm(rig: _config.Rig, record: dict[str, Any], *items: str) -> dict[str, Any]:
    record = current(rig, record)
    return {**record, "confirmed": {k: v for k, v in (record.get("confirmed") or {}).items() if k not in items}}


def set_crops(rig: _config.Rig, record: dict[str, Any], crops: dict[str, list[float]],
              aspects: dict[str, float] | None) -> dict[str, Any]:  # fmt: skip
    """Save the crop windows (fractions [left, top, width, height]) and confirm them. `aspects` (the client's layout)
    is the width / height each window must have."""
    if sorted(crops) != sorted(_config.CAMERA_ROLES):
        raise ValueError(f"Give a crop for each of {_config.CAMERA_ROLES}.")
    clean = {}
    for role, window in crops.items():
        left, top, width, height = (float(value) for value in window)
        if not (width > 0 and height > 0 and left >= -1e-6 and top >= -1e-6 and left + width <= 1.0001
                and top + height <= 1.0001):  # fmt: skip
            raise ValueError(f"The {role} crop must lie inside the picture.")
        if aspects and abs(width / height / aspects[role] - 1.0) > 0.03:
            raise ValueError(f"The {role} crop must keep the policy's shape (width / height {aspects[role]:.3f}).")
        clean[role] = [round(max(left, 0.0), 5), round(max(top, 0.0), 5), round(width, 5), round(height, 5)]
    return confirm(rig, {**record, "camera_crops": clean}, "crops")


def set_start_pose(rig: _config.Rig, record: dict[str, Any], pose: list[float] | None) -> dict[str, Any]:
    """Save where every episode starts (finite numbers in the robot's state layout, which the setup client checks
    against the robot), or forget it (None) so episodes start from the adapter's own home."""
    record = current(rig, record)
    if pose is None:
        return {key: value for key, value in record.items() if key not in ("start_pose", "start_pose_at")}
    values = [float(value) for value in pose]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("A start pose is a list of finite numbers.")
    return {**record, "start_pose": values, "start_pose_at": _now()}


def set_roles(rig: _config.Rig, record: dict[str, Any], roles: dict[str, str]) -> dict[str, Any]:
    """Save which adapter camera fills each role. The pictures move, so the cameras and crops are asked again."""
    if sorted(roles) != sorted(_config.CAMERA_ROLES) or sorted(roles.values()) != sorted(_config.CAMERA_ROLES):
        raise ValueError(f"Camera roles must map {_config.CAMERA_ROLES} onto each other.")
    record = unconfirm(rig, record, "cameras", "crops", "arm_test")
    return {**record, "camera_roles": dict(roles)}
