"""Find windows that isolate a single unified-state axis, to label what each axis means.

Where `matching.py` looks for cross-dataset windows with *similar* motion, this module
looks, per dataset, for windows where exactly ONE unified axis moves while everything
else stays as still as possible. Each such window is a self-documenting demo: play it
and you see, e.g., "this is what +y of the left EEF looks like in this dataset". Doing
this for every position axis, the three world rotation axes, and the gripper extremes
turns the unified state vector into a human-labelable legend — which is what lets two
datasets' action spaces be compared dimension by dimension (the "+y similar trajectory"
matcher can't, because its most-similar windows degenerate to "neither arm moved").

Targets are pinned to the shared unified frame (world X/Y/Z for both positions and the
dominant rotation axis), so the same target key picks a comparable demo in either
dataset. Rotation isolation is convention-free: "how much does the target arm rotate,
and about which world axis" comes from the inter-frame relative rotation as an axis-angle
vector (not an Euler decomposition), and the human confirms the spin against the camera —
that visual confirmation, not an assumed quaternion order, is the actual convention check.

This module imports no `optimist` at runtime (the accessor and episode are duck-typed and
the unified-state layout is mirrored below), so its geometry can be unit-tested without
the heavy ML stack.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from . import data_access as _da

# Dimension layout of the unified 16D state (mirror of UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC,
# matching `viz3d._STATE_RANGES`). Hardcoded so this module needs no `optimist` import.
_STATE_RANGES: dict[str, tuple[int, int]] = {
    "left_eef_position": (0, 3),
    "right_eef_position": (3, 6),
    "left_eef_orientation": (6, 10),
    "right_eef_orientation": (10, 14),
    "left_gripper": (14, 15),
    "right_gripper": (15, 16),
}

_ARMS: tuple[str, ...] = ("left", "right")
_AXIS_NAMES: tuple[str, ...] = ("x", "y", "z")
_BODY_LABEL = {"left": "Left EEF", "right": "Right EEF"}


def _position_group(arm: str) -> str:
    return f"{arm}_eef_position"


def _orientation_group(arm: str) -> str:
    return f"{arm}_eef_orientation"


# Keep nearly stationary windows from producing an unbounded isolation score.
_STATIC_EPS = 1e-3
# Among an axis's candidate windows, only the most-isolated one within this fraction of the
# axis's *largest* observed motion is selected — so a near-static-but-clean window never beats
# a window where the axis genuinely moves. If the axis is static everywhere, every window
# qualifies and the most-moving one still surfaces.
_MOTION_FLOOR_FRACTION = 0.5
# Warn when the selected position barely moves or the net rotation is small.
_LOW_TRANSLATION_M = 0.01
_LOW_ROTATION_RAD = 0.25
# Most clips an axis returns; the form shows two per axis (four for rotations, two per task),
# drawn spec-diverse so consistency between different tasks of one dataset can be eyeballed.
_MAX_CLIPS_PER_AXIS = 4


def _cols(name: str) -> list[int]:
    start, end = _STATE_RANGES[name]
    return list(range(start, end))


@dataclasses.dataclass(frozen=True)
class Target:
    """One isolatable unified axis, pinned to a world direction so A and B are comparable."""

    key: str
    label: str
    category: Literal["position", "rotation"]
    body: str  # "left" / "right"
    axis: int  # world axis index 0/1/2 (x/y/z)


def axis_targets() -> list[Target]:
    """Ordered position + rotation targets for both arms (world x/y/z)."""
    targets: list[Target] = []
    for arm in _ARMS:
        for axis, name in enumerate(_AXIS_NAMES):
            targets.append(Target(f"{arm}_pos_{name}", f"{_BODY_LABEL[arm]}  +{name}", "position", arm, axis))
    for arm in _ARMS:
        for axis, name in enumerate(_AXIS_NAMES):
            targets.append(
                Target(f"{arm}_rot_{name}", f"{_BODY_LABEL[arm]}  rotate about {name}", "rotation", arm, axis)
            )
    return targets


@dataclasses.dataclass(frozen=True)
class IsolatedWindow:
    """The best window found for one target within one dataset."""

    ep: _da.EpisodeRef
    start: int
    length: int
    score: float  # target motion / everything-else motion (higher = cleaner isolation)
    target_motion: float  # position range in metres or net rotation component in radians
    other_motion: float  # mean range of the other raw state components
    direction: float  # signed net change of the target (raw units for position, radians for rotation)
    detail: str  # short human-readable note (e.g. dominant rotation axis + degrees)
    # For rotation windows: the full summed world-frame rotation vector (its direction is the
    # actual spin axis+sense). None for position/velocity, which have only a scalar `direction`.
    # `_rank_per_axis` uses it to keep every shown rotation clip spinning the *same visible way*.
    axis_vector: tuple[float, float, float] | None = None
    # True when the dataset had no +axis motion for this target, so these clips show the -axis
    # (opposite) sense instead. The form surfaces this so the human isn't shown a -z demo for a
    # "+z" question without warning (which would invert the answer's sign).
    direction_is_negative_fallback: bool = False

    @property
    def frame_slice(self) -> slice:
        return slice(self.start, self.start + self.length)


@dataclasses.dataclass(frozen=True)
class GripperExtreme:
    """The single frame, across all scanned episodes, with the most extreme gripper value."""

    ep: _da.EpisodeRef
    frame: int  # local frame index within the episode
    value: float  # raw gripper value


def _matrices(quats_xyzw: np.ndarray) -> np.ndarray:
    """Rotation matrices for `[N,4]` quaternions; zero-norm (missing) ones become identity."""
    quats = np.asarray(quats_xyzw, dtype=float).copy()
    quats[np.linalg.norm(quats, axis=-1) < 1e-8] = (0.0, 0.0, 0.0, 1.0)
    return Rotation.from_quat(quats).as_matrix()  # scipy expects (x, y, z, w)


def _mean_ptp(window: np.ndarray, cols: Sequence[int]) -> float:
    """Mean peak-to-peak range over `cols` — a width-invariant "how much did this group move"."""
    if not cols:
        return 0.0
    return float(np.mean(np.ptp(window[:, list(cols)], axis=0)))


def _rotation_summary(matrices: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Summarize a window of rotation matrices `[L,3,3]` into `(total_angle, consistency, signed_axis)`.

    `total_angle` is the geodesic path length on SO(3) (sum of per-step relative-rotation
    angles). `signed_axis` is the summed inter-frame rotation vectors — its direction is
    the dominant world rotation axis and its per-component magnitude is how much net
    rotation accumulated about each world axis. `consistency` in [0, 1] is how aligned the
    per-step axes are (1 = a perfectly single-axis spin); it weights the score so a window
    that wobbles about many axes doesn't masquerade as a clean isolated rotation.
    """
    relative = matrices[1:] @ np.transpose(matrices[:-1], (0, 2, 1))  # R_{t+1} R_t^T, world frame
    rotvecs = Rotation.from_matrix(relative).as_rotvec()  # [L-1, 3]
    per_step_angles = np.linalg.norm(rotvecs, axis=1)
    total_angle = float(per_step_angles.sum())
    summed = rotvecs.sum(axis=0)
    consistency = float(np.linalg.norm(summed) / (total_angle + 1e-9))
    return total_angle, consistency, summed


def _rotation_step_cumsums(matrices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute, for a whole episode of rotation matrices `[N,3,3]`, cumulative sums that let
    any window be summarized in O(1): `(angle_cumsum [N], rotvec_cumsum [N,3])`.

    Each inter-frame relative rotation R_{t+1} R_t^T is turned into a rotation vector exactly
    once (one scipy `Rotation` construction per episode instead of one per overlapping window).
    A window's total geodesic angle and summed axis are then differences of these prefix sums
    (see `_rotation_window_summary`), matching `_rotation_summary` step-for-step.
    """
    relative = matrices[1:] @ np.transpose(matrices[:-1], (0, 2, 1))  # R_{t+1} R_t^T, world frame
    rotvecs = Rotation.from_matrix(relative).as_rotvec()  # [N-1, 3]
    per_step_angles = np.linalg.norm(rotvecs, axis=1)  # [N-1]
    angle_cumsum = np.concatenate([[0.0], np.cumsum(per_step_angles)])  # [N]
    rotvec_cumsum = np.concatenate([np.zeros((1, 3)), np.cumsum(rotvecs, axis=0)])  # [N, 3]
    return angle_cumsum, rotvec_cumsum


def _rotation_window_summary(
    angle_cumsum: np.ndarray, rotvec_cumsum: np.ndarray, start: int, length: int
) -> tuple[float, float, np.ndarray]:
    """`(total_angle, consistency, signed_axis)` for window `[start, start+length)` via prefix sums.

    A `length`-frame window spans `length-1` inter-frame steps (`start .. start+length-2`); both
    the geodesic path length and the summed rotation vector are differences of the cumulative
    sums at the window's step boundaries. Semantics match `_rotation_summary` on that window.
    """
    last_step = start + length - 1  # exclusive upper bound for the prefix-sum difference
    total_angle = float(angle_cumsum[last_step] - angle_cumsum[start])
    summed = rotvec_cumsum[last_step] - rotvec_cumsum[start]
    consistency = float(np.linalg.norm(summed) / (total_angle + 1e-9))
    return total_angle, consistency, summed


def _window_grid(num_frames: int, window_seconds: float, stride_seconds: float, fps: float) -> tuple[list[int], int]:
    """`(window_starts, window_len)` for striding a `window_seconds` window across an episode."""
    window_frames = max(2, round(window_seconds * fps))
    stride_frames = max(1, round(stride_seconds * fps))
    if num_frames < window_frames:
        return [0], num_frames
    return list(range(0, num_frames - window_frames + 1, stride_frames)), window_frames


def isolate_axes(
    accessor: _da.DatasetAccessor,
    episodes: Sequence[_da.EpisodeRef],
    *,
    window_seconds: float,
    stride_seconds: float,
    rotation_window_seconds: float,
    motion_floor_fraction: float = _MOTION_FLOOR_FRACTION,
    max_clips: int = _MAX_CLIPS_PER_AXIS,
) -> dict[str, list[IsolatedWindow]]:
    """Find, per arm axis, a spec-diverse ranking of the most-isolated *moving* windows.

    Rank each axis separately. The denominator is a heuristic mean range over the
    other position, quaternion and gripper components. Scores across different
    axes have no common physical unit. Net rotations come from relative rotations
    between consecutive frames.

    Positions are scored over `window_seconds` windows; rotations over the shorter
    `rotation_window_seconds` (a long window tends to catch a rotation being done *and undone*,
    e.g. a shake, which reads as no net spin). Each axis returns up to `max_clips` windows,
    round-robined across source specs (tasks/repos) so the leading clips come from different
    parts of the same dataset — an intra-dataset consistency check (see `_rank_per_axis`).
    """
    bodies = _ARMS
    position_targets = [t for t in axis_targets() if t.category == "position"]
    position_cols = [c for body in bodies for c in _cols(_position_group(body))]
    orientation_cols = {body: _cols(_orientation_group(body)) for body in bodies}
    all_orientation_cols = [c for body in bodies for c in orientation_cols[body]]
    gripper_cols = [_cols(f"{arm}_gripper")[0] for arm in _ARMS]
    static_cols = position_cols + all_orientation_cols + gripper_cols
    # Per-target / per-body column sets depend only on the axis, not the window — precompute them
    # once so the inner window loops don't rebuild these index lists tens of thousands of times.
    position_target_col = {t.key: _cols(_position_group(t.body))[t.axis] for t in position_targets}
    position_other_cols = {t.key: [c for c in static_cols if c != position_target_col[t.key]] for t in position_targets}
    rotation_other_cols = {
        body: position_cols + [c for other in bodies if other != body for c in orientation_cols[other]] + gripper_cols
        for body in bodies
    }
    candidates: dict[str, list[IsolatedWindow]] = {}

    def _update(key: str, window: IsolatedWindow) -> None:
        candidates.setdefault(key, []).append(window)

    for ep in episodes:
        unified = accessor.unified_state(ep)
        num_frames = unified.shape[0]
        # Per-frame relative-rotation prefix sums, computed once per episode, so each rotation
        # window is an O(1) cumulative-sum difference rather than a fresh scipy Rotation per window.
        episode_rotation_cumsums = {
            body: _rotation_step_cumsums(_matrices(unified[:, slice(*_STATE_RANGES[_orientation_group(body)])]))
            for body in bodies
        }

        position_starts, position_len = _window_grid(num_frames, window_seconds, stride_seconds, ep.fps)
        for start in position_starts:
            unified_window = unified[start : start + position_len]
            for target in position_targets:
                col = position_target_col[target.key]
                target_motion = float(np.ptp(unified_window[:, col]))
                other_motion = _mean_ptp(unified_window, position_other_cols[target.key])
                raw_direction = float(unified_window[-1, col] - unified_window[0, col])
                score = target_motion / (other_motion + _STATIC_EPS)
                _update(
                    target.key,
                    IsolatedWindow(
                        ep=ep,
                        start=start,
                        length=position_len,
                        score=score,
                        target_motion=target_motion,
                        other_motion=other_motion,
                        direction=raw_direction,
                        detail=f"net {'+' if raw_direction >= 0 else '-'}{_AXIS_NAMES[target.axis]} = {raw_direction:+.3f}",
                    ),
                )

        rotation_starts, rotation_len = _window_grid(num_frames, rotation_window_seconds, stride_seconds, ep.fps)
        if rotation_len < 2:
            continue  # no inter-frame rotation defined for a single-frame window
        for start in rotation_starts:
            unified_window = unified[start : start + rotation_len]
            for body in bodies:
                angle_cumsum, rotvec_cumsum = episode_rotation_cumsums[body]
                total_angle, consistency, signed_axis = _rotation_window_summary(
                    angle_cumsum, rotvec_cumsum, start, rotation_len
                )
                other_motion = _mean_ptp(unified_window, rotation_other_cols[body])
                unit_axis = signed_axis / (np.linalg.norm(signed_axis) + 1e-9)
                for axis, name in enumerate(_AXIS_NAMES):
                    alignment = abs(float(unit_axis[axis]))
                    score = (consistency * alignment * total_angle) / (other_motion + _STATIC_EPS)
                    _update(
                        f"{body}_rot_{name}",
                        IsolatedWindow(
                            ep=ep,
                            start=start,
                            length=rotation_len,
                            score=score,
                            target_motion=consistency * alignment * total_angle,
                            other_motion=other_motion,
                            direction=float(signed_axis[axis]),
                            axis_vector=(float(signed_axis[0]), float(signed_axis[1]), float(signed_axis[2])),
                            detail=(
                                f"{np.degrees(total_angle):.0f}° spin, axis≈"
                                f"[{unit_axis[0]:+.2f},{unit_axis[1]:+.2f},{unit_axis[2]:+.2f}], "
                                f"consistency={consistency:.2f}"
                            ),
                        ),
                    )

    return _rank_per_axis(candidates, motion_floor_fraction, max_clips)


def _task_key(repo_name: str) -> str:
    """A clip-diversity key that groups by *task*, not by individual dataset leaf.

    AgiBot splits one task across several session-range leaves (`.../task_<id>/<session>`), each
    its own dataset spec; the form's clips should come from *different tasks*, not two leaves of
    the same task, so the key is the path up to and including the `task_<id>` segment. RoboCOIN
    has no such sub-split (`robocoin/<repo>`), so its key is the full repo name — each repo is
    already its own task.
    """
    parts = repo_name.split("/")
    for i, part in enumerate(parts):
        if part.startswith("task_"):
            return "/".join(parts[: i + 1])
    return repo_name


def _same_direction_as_best(windows: list[IsolatedWindow]) -> list[IsolatedWindow]:
    """Keep only the windows whose motion goes the same way as the highest-scoring one.

    For rotations (which carry a full `axis_vector`) "same way" means a non-negative dot product
    with the best clip's rotation vector — the actual visible spin direction, robust to a
    near-zero on-axis component that the scalar `direction` would read as noise. For
    translations/velocity it is the sign of that scalar `direction`. The form's per-axis answer
    is signed, so every shown clip for an axis must agree in direction.
    """
    best = max(windows, key=lambda window: window.score)
    if best.axis_vector is not None:
        best_vector = np.asarray(best.axis_vector)
        return [
            window
            for window in windows
            if window.axis_vector is not None and float(np.dot(np.asarray(window.axis_vector), best_vector)) >= 0
        ]
    best_is_positive = best.direction >= 0
    return [window for window in windows if (window.direction >= 0) == best_is_positive]


def _rank_per_axis(
    candidates: dict[str, list[IsolatedWindow]],
    motion_floor_fraction: float,
    max_clips: int,
) -> dict[str, list[IsolatedWindow]]:
    """Per axis, up to `max_clips` of the most-isolated moving windows, task-diverse and best-first.

    The form asks a signed question per axis ("+z: which canonical direction is this motion?"), so
    every shown clip must move the same way, and that way should be the axis's **positive** sense.
    We therefore prefer the windows whose target moves toward +axis; only when the dataset has *no*
    +axis motion do we fall back to the -axis windows, tagging them `direction_is_negative_fallback`
    so the form can warn that the demo shows the opposite direction (otherwise a "+z" question
    silently shows -z and the human's answer would be sign-inverted). When the axis is static in
    both senses, its (near-static) windows are kept so the axis still appears, flagged below.

    Within the chosen sense, windows below `motion_floor_fraction` of *that sense's* largest motion
    are dropped (a clean but near-static clip never beats a genuinely-moving one), `_same_direction_
    as_best` splits any visibly-opposite spins, and the survivors are grouped by source *task*
    (`_task_key(repo_name)`, not the individual leaf) and round-robined: every task contributes its
    best clip, then its second-best, and so on, ordered by each task's single best score — so the
    leading clips come from *different tasks* of the same dataset (an intra-dataset consistency
    check). If an axis barely moves anywhere, its surviving windows are flagged near-static.
    """
    ranked: dict[str, list[IsolatedWindow]] = {}
    for key, windows in candidates.items():
        positives = [window for window in windows if window.direction > 0]
        negatives = [window for window in windows if window.direction < 0]
        if positives:
            pool, negative_fallback = positives, False
        elif negatives:
            pool, negative_fallback = negatives, True
        else:
            # No directional motion either way (e.g. a zero-padded base-velocity axis): keep the
            # windows so the axis still appears; the near-static flag below makes the lack obvious.
            pool, negative_fallback = windows, False
        max_motion = max(window.target_motion for window in pool)
        floor = motion_floor_fraction * max_motion
        moving = [window for window in pool if window.target_motion >= floor]
        moving = _same_direction_as_best(moving)
        moving = [dataclasses.replace(window, direction_is_negative_fallback=negative_fallback) for window in moving]
        by_task: dict[str, list[IsolatedWindow]] = {}
        for window in moving:
            by_task.setdefault(_task_key(window.ep.repo_name), []).append(window)
        for task_windows in by_task.values():
            task_windows.sort(key=lambda window: window.score, reverse=True)
        tasks_by_best = sorted(by_task.values(), key=lambda task_windows: task_windows[0].score, reverse=True)
        flat: list[IsolatedWindow] = []
        for rank in range(max(len(task_windows) for task_windows in tasks_by_best)):
            flat.extend(task_windows[rank] for task_windows in tasks_by_best if rank < len(task_windows))
        ranked[key] = [
            dataclasses.replace(window, detail=f"near-static in scanned data · {window.detail}")
            if window.target_motion < (_LOW_ROTATION_RAD if window.axis_vector is not None else _LOW_TRANSLATION_M)
            else window
            for window in flat[:max_clips]
        ]
    return ranked


def gripper_extremes(
    accessor: _da.DatasetAccessor, episodes: Sequence[_da.EpisodeRef], arm: str
) -> tuple[GripperExtreme, GripperExtreme]:
    """The frames with the smallest and largest `arm` gripper value across `episodes`.

    The gripper isn't a motion axis, so isolation doesn't apply — instead we surface the
    two extremes (most-closed and most-open candidates) and let the human label which is
    which, resolving the open/close polarity and value range for that dataset.
    """
    col = _cols(f"{arm}_gripper")[0]
    lowest: GripperExtreme | None = None
    highest: GripperExtreme | None = None
    for ep in episodes:
        values = accessor.unified_state(ep)[:, col]
        idx_min, idx_max = int(np.argmin(values)), int(np.argmax(values))
        if lowest is None or float(values[idx_min]) < lowest.value:
            lowest = GripperExtreme(ep=ep, frame=idx_min, value=float(values[idx_min]))
        if highest is None or float(values[idx_max]) > highest.value:
            highest = GripperExtreme(ep=ep, frame=idx_max, value=float(values[idx_max]))
    assert lowest is not None
    assert highest is not None
    return lowest, highest
