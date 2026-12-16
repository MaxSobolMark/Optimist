"""The arm test: small known motions that show a person whether commands reach the right arm, the right way round.

The left arm draws a flat circle, clockwise seen from above, then closes and opens its gripper; then the right arm draws
a vertical circle in the plane facing forward, clockwise seen from behind the robot, and does the same with its
gripper. One arm moves at a time, and the other holds its pose. The motions are unified 20D actions, like a policy's,
so they reach the robot through the same state bridge, safety checks and per-tick commands a policy's chunks do: a
pass shows that the action path works end to end (including inverse kinematics on a robot taking joint targets).

The person watching answers `record.ARM_TEST_QUESTIONS`, each "no" pointing at a cause: the wrong arm moving is swapped
arms or roles, a counterclockwise circle a mirrored axis, a circle in the wrong plane swapped axes or a wrong rotation
frame, and a gripper that opens first a flipped gripper convention.
"""

from collections.abc import Callable
import dataclasses
import threading

import numpy as np

from optimist_core import unified_state_action_spaces as _spaces

RADIUS_M = 0.03
CIRCLE_S = 4.0
GRIPPER_S = 1.0
# The largest move between two consecutive targets the test may command.
MAX_STEP_M = 0.01
MAX_GRIPPER_STEP = 0.1


@dataclasses.dataclass(frozen=True)
class Phase:
    """One part of the test: what the page says is happening, and its actions at the policy's rate."""

    name: str
    description: str
    actions: np.ndarray  # [steps, 20] unified actions


def hold_action(unified_state: np.ndarray) -> np.ndarray:
    """The unified 20D action that holds the unified 16D `unified_state`."""
    state = np.asarray(unified_state, dtype=np.float64)
    rotations = _spaces.quat_xyzw_to_rot6d_np(np.stack([state[6:10], state[10:14]]))
    return np.concatenate([state[0:3], state[3:6], rotations[0], rotations[1], state[14:16]]).astype(np.float64)


def _ease(steps: int) -> np.ndarray:
    """0 to 1 over `steps` steps, starting and ending at rest."""
    progress = np.arange(1, steps + 1) / steps
    return (1.0 - np.cos(np.pi * progress)) / 2.0


def _circle(start: np.ndarray, arm: int, plane: str, steps: int, radius_m: float) -> np.ndarray:
    """`steps` actions moving arm `arm` (0 left, 1 right) once round a circle through its current position.

    "flat": in the x-y plane, clockwise seen from above (a negative turn about +z), centred behind the gripper.
    "vertical": in the y-z plane, clockwise seen from behind the robot looking forward (a positive turn about +x),
    centred above the gripper, so the circle never goes below where the gripper starts.
    """
    position = start[3 * arm : 3 * arm + 3]
    angle = _ease(steps) * 2.0 * np.pi
    if plane == "flat":
        centre = position - np.array([radius_m, 0.0, 0.0])
        offsets = radius_m * np.stack([np.cos(-angle), np.sin(-angle), np.zeros(steps)], axis=1)
    else:
        centre = position + np.array([0.0, 0.0, radius_m])
        turned = angle - np.pi / 2.0
        offsets = radius_m * np.stack([np.zeros(steps), np.cos(turned), np.sin(turned)], axis=1)
    actions = np.repeat(start[None], steps, axis=0)
    actions[:, 3 * arm : 3 * arm + 3] = centre + offsets
    return actions


def _gripper(start: np.ndarray, arm: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Close the arm's gripper fully, then open it fully: two runs of `steps` actions."""
    index = 18 + arm
    closing = np.repeat(start[None], steps, axis=0)
    closing[:, index] = start[index] + (0.0 - start[index]) * _ease(steps)
    opening = np.repeat(closing[-1][None], steps, axis=0)
    opening[:, index] = _ease(steps)
    return closing, opening


def phases(unified_state: np.ndarray, rate_hz: float, *, radius_m: float = RADIUS_M, circle_s: float = CIRCLE_S,
           gripper_s: float = GRIPPER_S) -> list[Phase]:  # fmt: skip
    """The test's motions from the robot's current unified 16D state; each phase starts where the last ended."""
    circle_steps, gripper_steps = round(circle_s * rate_hz), round(gripper_s * rate_hz)
    current = hold_action(unified_state)
    result = []
    for arm, side, plane, how in ((0, "left", "flat", "a flat circle, clockwise from above"),
                                  (1, "right", "vertical", "a vertical circle, clockwise from behind")):  # fmt: skip
        circle = _circle(current, arm, plane, circle_steps, radius_m)
        result.append(Phase(f"{side}_circle", f"{side} arm: {how}", circle))
        closing, opening = _gripper(circle[-1], arm, gripper_steps)
        result.append(Phase(f"{side}_gripper", f"{side} gripper: close, then open", np.concatenate([closing, opening])))
        current = opening[-1]
    return result


def check_steps(test: list[Phase], unified_state: np.ndarray) -> None:
    """Raise ValueError if any commanded step (from the current pose on) moves an arm or a gripper too far at once."""
    actions = np.concatenate([hold_action(unified_state)[None], *(phase.actions for phase in test)])
    moves = np.diff(actions, axis=0)
    largest = max(np.linalg.norm(moves[:, 0:3], axis=1).max(), np.linalg.norm(moves[:, 3:6], axis=1).max())
    if largest > MAX_STEP_M:
        raise ValueError(
            f"The arm test would move {largest * 100:.1f} cm in one step (limit {MAX_STEP_M * 100:.0f} cm)."
        )
    if np.abs(moves[:, 18:20]).max() > MAX_GRIPPER_STEP:
        raise ValueError("The arm test would move a gripper too far in one step.")


def run(test: list[Phase], to_targets: Callable[[np.ndarray], np.ndarray], execute: Callable[[np.ndarray], int],
        say: Callable[[str], None], stop: threading.Event) -> bool:  # fmt: skip
    """Execute the phases in order, `execute(targets)` returning how many targets ran; returns False when `stop` ended
    it early (the robot then holds)."""
    for phase in test:
        if stop.is_set():
            return False
        say(f"Arm test: {phase.description}")
        targets = to_targets(phase.actions)
        if execute(targets) < len(targets):
            return False
    return True


def tracking(test: list[Phase], measured: list[np.ndarray]) -> dict[str, float]:
    """How closely the measured unified states followed the test: per phase, each moving arm's largest distance from
    its commanded path (metres) and the still arm's largest drift. `measured[i]` is the unified states sampled while
    phase i ran."""
    report = {}
    for phase, samples in zip(test, measured, strict=True):
        if not len(samples):
            continue
        states = np.asarray(samples)
        arm = 0 if phase.name.startswith("left") else 1
        path = phase.actions[:, 3 * arm : 3 * arm + 3]
        positions = states[:, 3 * arm : 3 * arm + 3]
        distances = np.linalg.norm(positions[:, None] - path[None], axis=2).min(axis=1)
        other = 1 - arm
        still = phase.actions[0, 3 * other : 3 * other + 3]
        report[f"{phase.name}_path_m"] = float(distances.max())
        report[f"{phase.name}_other_arm_m"] = float(np.linalg.norm(states[:, 3 * other : 3 * other + 3] - still,
                                                                   axis=1).max())  # fmt: skip
    return report
