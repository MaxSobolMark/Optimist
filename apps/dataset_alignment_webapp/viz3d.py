"""Animated 3D rendering of unified-space state for two trajectories.

Each end-effector is drawn as a **cumulative growing trail** with a moving
coordinate triad (body axes from the unit quaternion) at the current tip and a
gripper-colored tip marker. Time is a Plotly animation (play button + slider), so
scrubbing happens client-side with no server round-trip and the trail reveals how
the arm moved up to the current frame. Two layouts:

  - side-by-side: one 3D scene per dataset (arms colored left/right).
  - overlay: both datasets in one scene (colored per dataset), optionally
    recentered, so a units / frame / sign mismatch shows up directly.

Axis ranges are fixed from the full trajectory so the view doesn't jump as the
trail grows; `aspectmode="data"` keeps it isometric in metres, so a scale mismatch
(mm vs m) is visible rather than auto-fitted away.

Orientations are unified-space gripper poses (see "Gripper poses from robot models" in
`unified_state_action_spaces`): their columns are the gripper's approach, jaw and up axes, the same for
every embodiment.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation

# Dimension layout of the unified 16D state (mirror of UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC).
# Arms only: per arm, position (3) + xyzw quaternion (4) + gripper (1).
_STATE_RANGES: dict[str, tuple[int, int]] = {
    "left_eef_position": (0, 3),
    "right_eef_position": (3, 6),
    "left_eef_orientation": (6, 10),
    "right_eef_orientation": (10, 14),
    "left_gripper": (14, 15),
    "right_gripper": (15, 16),
}

_ARM_COLORS = {"left": "#1f77b4", "right": "#d62728"}
_DATASET_COLORS = ("#1f77b4", "#d62728")
_AXIS_COLORS = ("#e41a1c", "#4daf4a", "#377eb8")  # body-axis triad x=red, y=green, z=blue
_FRAME_DURATION_MS = 80
# Action-arrow (chunk-delta) color — a vivid magenta distinct from the arm trails.
_ARROW_COLOR = "#ff00ff"


def _slice(state: np.ndarray, name: str) -> np.ndarray:
    start, end = _STATE_RANGES[name]
    return state[:, start:end]


def _lighten(hex_color: str, fraction: float) -> str:
    """Blend `hex_color` toward white by `fraction` in [0, 1]."""
    rgb = np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
    blended = np.rint(rgb + (255.0 - rgb) * fraction).astype(int)
    return f"#{blended[0]:02x}{blended[1]:02x}{blended[2]:02x}"


def _rotation_matrices(quats_xyzw: np.ndarray) -> np.ndarray:
    """Rotation matrices for valid `[N,4]` xyzw quaternions."""
    quats = np.asarray(quats_xyzw, dtype=float)
    if not np.all(np.isfinite(quats)):
        raise ValueError("EEF orientations contain non-finite quaternion values.")
    norms = np.linalg.norm(quats, axis=-1)
    if np.any(norms < 1e-8):
        bad = np.flatnonzero(norms < 1e-8).tolist()
        raise ValueError(f"EEF orientations contain zero-norm quaternions at frames {bad}.")
    return Rotation.from_quat(quats).as_matrix()  # scipy expects (x, y, z, w)


def _triad_at(point: np.ndarray, matrix: np.ndarray, length: float) -> list[tuple[list, list, list]]:
    """Three `(xs, ys, zs)` 2-point segments for the raw body axes at `point` (assumption-free)."""
    segments = []
    for axis in range(3):
        tip = point + length * matrix[:, axis]
        segments.append(([point[0], tip[0]], [point[1], tip[1]], [point[2], tip[2]]))
    return segments


def _path_extent(state: np.ndarray) -> float:
    positions = np.concatenate([_slice(state, "left_eef_position"), _slice(state, "right_eef_position")], axis=0)
    span = positions.max(axis=0) - positions.min(axis=0)
    diag = float(np.linalg.norm(span))
    return diag if diag > 1e-6 else 1.0


def _validate_grippers(state: np.ndarray, label: str) -> None:
    values = np.concatenate([_slice(state, "left_gripper"), _slice(state, "right_gripper")], axis=1)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} grippers contain non-finite values.")
    if np.any((values < -1e-6) | (values > 1.0 + 1e-6)):
        low, high = float(values.min()), float(values.max())
        raise ValueError(f"{label} grippers must be in canonical [0, 1], got range [{low}, {high}].")


def _position_mean(state: np.ndarray) -> np.ndarray:
    return np.concatenate([_slice(state, "left_eef_position"), _slice(state, "right_eef_position")], 0).mean(0)


def _translate_positions(state: np.ndarray, offset: np.ndarray) -> np.ndarray:
    state = state.copy()
    for name in ("left_eef_position", "right_eef_position"):
        start, end = _STATE_RANGES[name]
        state[:, start:end] = state[:, start:end] - offset
    return state


def _recenter(state: np.ndarray) -> np.ndarray:
    """Subtract the mean of both arms' positions from all position dimensions."""
    return _translate_positions(state, _position_mean(state))


def _scene_ranges(*states: np.ndarray) -> dict:
    """Fixed, padded, equal-extent xyz ranges covering both arms' positions."""
    blocks = []
    for state in states:
        blocks.append(_slice(state, "left_eef_position"))
        blocks.append(_slice(state, "right_eef_position"))
    points = np.concatenate(blocks, axis=0)
    low = points.min(axis=0)
    high = points.max(axis=0)
    pad = 0.1 * float(np.max(high - low) or 1.0)
    return {
        "xaxis": {"range": [low[0] - pad, high[0] + pad], "title": "x (m)"},
        "yaxis": {"range": [low[1] - pad, high[1] + pad], "title": "y (m)"},
        "zaxis": {"range": [low[2] - pad, high[2] + pad], "title": "z (m)"},
        "aspectmode": "data",
    }


@dataclasses.dataclass
class _Arm:
    positions: np.ndarray  # [T, 3]
    matrices: np.ndarray  # [T, 3, 3]
    gripper: np.ndarray  # [T]
    line_color: str
    triad_len: float
    gripper_range: tuple[float, float]
    label: str
    name: str  # "left" / "right"
    scene: str
    target_positions: np.ndarray | None = None  # [T, 3] decoded absolute action target
    target_matrices: np.ndarray | None = None  # [T, 3, 3]
    target_gripper: np.ndarray | None = None  # [T], canonical [0, 1], 1=open
    target_valid: np.ndarray | None = None  # [T], false where no h-ahead target exists

    def base_traces(self) -> list[go.Scatter3d]:
        return self._traces_at(0)

    def frame_traces(self, t: int) -> list[go.Scatter3d]:
        return self._traces_at(min(t, self.positions.shape[0] - 1))

    def _traces_at(self, t: int) -> list[go.Scatter3d]:
        cut = self.positions[: t + 1]
        legend = f"{self.label}:{self.name}"
        trail = go.Scatter3d(
            x=cut[:, 0],
            y=cut[:, 1],
            z=cut[:, 2],
            mode="lines",
            line={"color": self.line_color, "width": 5},
            name=f"{self.label} {self.name}",
            legendgroup=legend,
            scene=self.scene,
        )
        tip = go.Scatter3d(
            x=[self.positions[t, 0]],
            y=[self.positions[t, 1]],
            z=[self.positions[t, 2]],
            mode="markers",
            marker={
                "size": 5,
                "color": [self.gripper[t]],
                "colorscale": "RdYlGn",
                "cmin": self.gripper_range[0],
                "cmax": self.gripper_range[1],
            },
            name=f"{self.label} {self.name} tip",
            legendgroup=legend,
            scene=self.scene,
            showlegend=False,
        )
        # Triad = assumption-free render of the raw quaternion (body axes x=red/y=green/z=blue).
        # Glyph = the same rotation interpreted as a gripper via the canonical convention. Showing both
        # lets a glyph-convention bug be told apart from a data/alignment issue.
        triad = [
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line={"color": _AXIS_COLORS[axis], "width": 4},
                legendgroup=legend,
                scene=self.scene,
                showlegend=False,
            )
            for axis, (xs, ys, zs) in enumerate(_triad_at(self.positions[t], self.matrices[t], self.triad_len))
        ]
        open_fraction = float(np.clip(self.gripper[t], 0.0, 1.0))
        glyph = _gripper_glyph_traces(
            self.positions[t],
            self.matrices[t],
            self.triad_len * 4.0,
            self.scene,
            legend,
            open_fraction,
        )
        if self.target_positions is None:
            return [trail, tip, *triad, *glyph]

        assert self.target_matrices is not None
        assert self.target_gripper is not None
        assert self.target_valid is not None
        target = self.target_positions[t]
        target_matrix = self.target_matrices[t]
        target_open_fraction = float(np.clip(self.target_gripper[t], 0.0, 1.0))
        opacity = 1.0 if self.target_valid[t] else 0.0
        connector = go.Scatter3d(
            x=[self.positions[t, 0], target[0]],
            y=[self.positions[t, 1], target[1]],
            z=[self.positions[t, 2], target[2]],
            mode="lines",
            line={"color": _ARROW_COLOR, "width": 5},
            name=f"{self.label} {self.name} action",
            legendgroup=legend,
            scene=self.scene,
            showlegend=False,
            opacity=opacity,
        )
        target_tip = go.Scatter3d(
            x=[target[0]],
            y=[target[1]],
            z=[target[2]],
            mode="markers",
            marker={"size": 6, "color": _ARROW_COLOR, "symbol": "diamond"},
            legendgroup=legend,
            scene=self.scene,
            showlegend=False,
            opacity=opacity,
        )
        target_triad = [
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line={"color": _AXIS_COLORS[axis], "width": 7},
                legendgroup=legend,
                scene=self.scene,
                showlegend=False,
                opacity=0.75 * opacity,
            )
            for axis, (xs, ys, zs) in enumerate(_triad_at(target, target_matrix, self.triad_len * 1.35))
        ]
        target_glyph = _gripper_glyph_traces(
            target,
            target_matrix,
            self.triad_len * 4.0,
            self.scene,
            legend,
            target_open_fraction,
            opacity=opacity,
        )
        return [trail, tip, *triad, *glyph, connector, target_tip, *target_triad, *target_glyph]


def _panel_arms(
    state: np.ndarray,
    *,
    color_left: str,
    color_right: str,
    label: str,
    scene: str,
    gripper_range: tuple[float, float],
    action_target: np.ndarray | None = None,
    action_target_valid: np.ndarray | None = None,
) -> list[_Arm]:
    if action_target is not None:
        if action_target.shape != state.shape:
            raise ValueError(f"Action target shape {action_target.shape} must match state shape {state.shape}.")
        if action_target_valid is None:
            action_target_valid = np.ones(state.shape[0], dtype=bool)
        elif action_target_valid.shape != (state.shape[0],):
            raise ValueError(f"Action target validity shape {action_target_valid.shape} must be {(state.shape[0],)}.")
    triad_len = 0.08 * _path_extent(state)
    arms: list[_Arm] = []
    for name, color in (("left", color_left), ("right", color_right)):
        arms.append(
            _Arm(
                positions=_slice(state, f"{name}_eef_position"),
                matrices=_rotation_matrices(_slice(state, f"{name}_eef_orientation")),
                gripper=_slice(state, f"{name}_gripper")[:, 0],
                line_color=color,
                triad_len=triad_len,
                gripper_range=gripper_range,
                label=label,
                name=name,
                scene=scene,
                target_positions=None if action_target is None else _slice(action_target, f"{name}_eef_position"),
                target_matrices=(
                    None
                    if action_target is None
                    else _rotation_matrices(_slice(action_target, f"{name}_eef_orientation"))
                ),
                target_gripper=(None if action_target is None else _slice(action_target, f"{name}_gripper")[:, 0]),
                target_valid=action_target_valid,
            )
        )
    return arms


def _animation_controls(num_frames: int) -> dict:
    """Play/pause buttons + a frame slider that drive the Plotly animation client-side."""
    play_args = [None, {"frame": {"duration": _FRAME_DURATION_MS, "redraw": True}, "fromcurrent": True}]
    pause_args = [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]
    steps = [
        {
            "label": str(t),
            "method": "animate",
            "args": [[str(t)], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
        }
        for t in range(num_frames)
    ]
    return {
        "updatemenus": [
            {
                "type": "buttons",
                "x": 0.0,
                "y": 0.0,
                "xanchor": "right",
                "yanchor": "top",
                "buttons": [
                    {"label": "▶ Play", "method": "animate", "args": play_args},
                    {"label": "⏸ Pause", "method": "animate", "args": pause_args},
                ],
            }
        ],
        "sliders": [{"active": 0, "currentvalue": {"prefix": "frame "}, "steps": steps}],
    }


def build_figure(
    state_a: np.ndarray,
    state_b: np.ndarray,
    *,
    label_a: str,
    label_b: str,
    overlay: bool = False,
    recenter: bool = False,
    action_target_a: np.ndarray | None = None,
    action_target_b: np.ndarray | None = None,
    action_target_valid_a: np.ndarray | None = None,
    action_target_valid_b: np.ndarray | None = None,
) -> go.Figure:
    """Build the animated side-by-side (or overlaid) 3D comparison for two state series.

    `action_target_a` / `action_target_b` are canonical absolute 16D EEF targets decoded from the
    model-facing action tensors. Each target is rendered with its complete position, orientation,
    and gripper command using the same target-space convention as the state glyph.
    """
    _validate_grippers(state_a, label_a)
    _validate_grippers(state_b, label_b)
    if action_target_a is not None:
        _validate_grippers(action_target_a, f"{label_a} action target")
    if action_target_b is not None:
        _validate_grippers(action_target_b, f"{label_b} action target")
    if recenter:
        offsets_a = _position_mean(state_a)
        offsets_b = _position_mean(state_b)
        state_a, state_b = _translate_positions(state_a, offsets_a), _translate_positions(state_b, offsets_b)
        if action_target_a is not None:
            action_target_a = _translate_positions(action_target_a, offsets_a)
        if action_target_b is not None:
            action_target_b = _translate_positions(action_target_b, offsets_b)
    gripper_range = (0.0, 1.0)
    num_frames = max(state_a.shape[0], state_b.shape[0])

    if overlay:
        fig = go.Figure()
        arms = [
            *_panel_arms(
                state_a,
                color_left=_DATASET_COLORS[0],
                color_right=_lighten(_DATASET_COLORS[0], 0.45),
                label=label_a,
                scene="scene",
                gripper_range=gripper_range,
                action_target=action_target_a,
                action_target_valid=action_target_valid_a,
            ),
            *_panel_arms(
                state_b,
                color_left=_DATASET_COLORS[1],
                color_right=_lighten(_DATASET_COLORS[1], 0.45),
                label=label_b,
                scene="scene",
                gripper_range=gripper_range,
                action_target=action_target_b,
                action_target_valid=action_target_valid_b,
            ),
        ]
        scene_layout = _scene_ranges(
            state_a,
            state_b,
            *(() if action_target_a is None else (action_target_a,)),
            *(() if action_target_b is None else (action_target_b,)),
        )
        fig.update_layout(scene=scene_layout)
        title = f"Overlay: {label_a} vs {label_b}" + ("  (recentered)" if recenter else "")
    else:
        fig = make_subplots(
            rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]], subplot_titles=(label_a, label_b)
        )
        arms = [
            *_panel_arms(
                state_a,
                color_left=_ARM_COLORS["left"],
                color_right=_ARM_COLORS["right"],
                label=label_a,
                scene="scene",
                gripper_range=gripper_range,
                action_target=action_target_a,
                action_target_valid=action_target_valid_a,
            ),
            *_panel_arms(
                state_b,
                color_left=_ARM_COLORS["left"],
                color_right=_ARM_COLORS["right"],
                label=label_b,
                scene="scene2",
                gripper_range=gripper_range,
                action_target=action_target_b,
                action_target_valid=action_target_valid_b,
            ),
        ]
        fig.update_layout(
            scene=_scene_ranges(state_a, *(() if action_target_a is None else (action_target_a,))),
            scene2=_scene_ranges(state_b, *(() if action_target_b is None else (action_target_b,))),
        )
        title = None

    return _populate_animation(fig, arms, num_frames, height=640, title=title)


def _populate_animation(
    fig: go.Figure, arms: list[_Arm], num_frames: int, *, height: int, title: str | None = None
) -> go.Figure:
    """Add the base (frame-0) traces, per-frame animation frames, and play/slider controls."""
    for arm in arms:
        for trace in arm.base_traces():
            fig.add_trace(trace)

    # Arms emit a variable trace count (the action arrow adds one), so count what was added
    # rather than assume a fixed per-arm number.
    total_traces = len(fig.data)
    fig.frames = [
        go.Frame(
            name=str(t),
            data=[trace for arm in arms for trace in arm.frame_traces(t)],
            traces=list(range(total_traces)),
        )
        for t in range(num_frames)
    ]

    fig.update_layout(height=height, margin={"l": 0, "r": 0, "t": 40, "b": 40}, **_animation_controls(num_frames))
    if title:
        fig.update_layout(title=title)
    return fig


def build_single_figure(state: np.ndarray, *, label: str, recenter: bool = False) -> go.Figure:
    """Animated 3D for a single trajectory — the isolation form shows one dataset at a time."""
    _validate_grippers(state, label)
    if recenter:
        state = _recenter(state)
    arms = _panel_arms(
        state,
        color_left=_ARM_COLORS["left"],
        color_right=_ARM_COLORS["right"],
        label=label,
        scene="scene",
        gripper_range=(0.0, 1.0),
    )
    fig = go.Figure()
    fig.update_layout(scene=_scene_ranges(state))
    return _populate_animation(fig, arms, state.shape[0], height=560, title=label)


# Half-separation of the two fingers when fully closed / fully open, in glyph-frame units. The
# palm rail is fixed at the open width (the gripper body); only the fingers slide between these.
_FINGER_OFFSET_CLOSED = 0.04
_FINGER_OFFSET_OPEN = 0.18


def _gripper_glyph_segments(
    open_fraction: float,
) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float], str], ...]:
    """Parallel-jaw gripper segments in its own frame, with fingers spread by `open_fraction`.

    Drawn wrist-at-origin: the arm arrives along -x, the jaws open toward +x, fingers slide along y,
    and the orange "up" post (toward +z) breaks symmetry so a roll is visibly different from
    pitch/yaw. `open_fraction` in [0, 1] interpolates the finger half-separation from closed to open,
    so the glyph actuates with the gripper signal. Each entry is (start, end, color).
    """
    offset = _FINGER_OFFSET_CLOSED + (_FINGER_OFFSET_OPEN - _FINGER_OFFSET_CLOSED) * open_fraction
    return (
        ((0.0, -_FINGER_OFFSET_OPEN, 0.0), (0.0, _FINGER_OFFSET_OPEN, 0.0), "#222222"),  # palm rail (fixed width)
        ((0.0, -offset, 0.0), (0.45, -offset, 0.0), "#222222"),  # left finger (toward +x)
        ((0.0, offset, 0.0), (0.45, offset, 0.0), "#222222"),  # right finger
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.28), "#ff7f0e"),  # "up" post (toward +z)
    )


_ARM_SEGMENT = ((-1.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # grey upper arm: shoulder -> wrist (forward)


def _gripper_glyph_traces(
    point: np.ndarray,
    matrix: np.ndarray,
    scale: float,
    scene: str,
    legend: str,
    open_fraction: float,
    opacity: float = 1.0,
) -> list[go.Scatter3d]:
    """A simple parallel-jaw gripper (two jaws + orange up-post) at `point`, oriented by `matrix`.

    Far easier to read than a bare axis triad: the jaws show where the gripper approaches and how it
    opens, and the orange post breaks symmetry so roll is visible. `open_fraction` (the normalized
    gripper signal) spreads the fingers, so the glyph opens/closes with the trajectory. Matches the
    rotation cheat-sheet's glyph. The unified orientation's columns are the gripper's approach, jaw and up
    axes, which the glyph draws along its x, y and z.
    """
    traces = []
    for start, end, color in _gripper_glyph_segments(open_fraction):
        p0 = point + scale * (matrix @ np.array(start))
        p1 = point + scale * (matrix @ np.array(end))
        traces.append(
            go.Scatter3d(
                x=[p0[0], p1[0]],
                y=[p0[1], p1[1]],
                z=[p0[2], p1[2]],
                mode="lines",
                line={"color": color, "width": 6},
                legendgroup=legend,
                scene=scene,
                showlegend=False,
                opacity=opacity,
            )
        )
    return traces


def build_rotation_reference_figure() -> go.Figure:
    """Animated cheat-sheet: a simple arm + gripper twisting about each canonical axis.

    Three side-by-side panels — roll (twist about +x = forward, like pouring), pitch (tilt about
    +y = left), yaw (swivel about +z = up). A grey arm reaches forward to the wrist; the gripper
    (two jaws + an orange "up" post) rotates about the panel's axis. Match the spinning gripper
    in a rotation demo to whichever panel moves the same way to name the axis and sign.
    """
    panels = (
        ("roll — twist (about +x = forward)", 0),
        ("pitch — tilt (about +y = left)", 1),
        ("yaw — swivel (about +z = up)", 2),
    )
    scenes = ("scene", "scene2", "scene3")
    num_frames = 30
    angles = np.linspace(0.0, 2.0 * np.pi, num_frames, endpoint=False)

    def _arm_gripper_traces(scene: str, matrix: np.ndarray) -> list[go.Scatter3d]:
        (ax0, ay0, az0), (ax1, ay1, az1) = _ARM_SEGMENT
        traces = [
            go.Scatter3d(
                x=[ax0, ax1],
                y=[ay0, ay1],
                z=[az0, az1],
                mode="lines",
                line={"color": "#888888", "width": 10},
                scene=scene,
            )
        ]
        for start, end, color in _gripper_glyph_segments(0.7):
            p0, p1 = matrix @ np.array(start), matrix @ np.array(end)
            traces.append(
                go.Scatter3d(
                    x=[p0[0], p1[0]],
                    y=[p0[1], p1[1]],
                    z=[p0[2], p1[2]],
                    mode="lines",
                    line={"color": color, "width": 7},
                    scene=scene,
                )
            )
        return traces

    fig = make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "scene"}, {"type": "scene"}, {"type": "scene"}]],
        subplot_titles=[name for name, _ in panels],
    )
    for scene in scenes:
        for trace in _arm_gripper_traces(scene, np.eye(3)):
            fig.add_trace(trace)

    traces_per_panel = 1 + len(_gripper_glyph_segments(0.7))
    fig.frames = [
        go.Frame(
            name=str(t),
            data=[
                trace
                for (_, axis), scene in zip(panels, scenes, strict=True)
                for trace in _arm_gripper_traces(scene, Rotation.from_rotvec(angle * np.eye(3)[axis]).as_matrix())
            ],
            traces=list(range(traces_per_panel * len(panels))),
        )
        for t, angle in enumerate(angles)
    ]

    axis_range = {"range": [-1.2, 1.2], "showticklabels": False, "title": ""}
    # Camera looks from front-above-right so forward (+x), left (+y) and up (+z) are all visible.
    camera = {"eye": {"x": 1.6, "y": 1.3, "z": 1.0}}
    scene_layout = {
        "xaxis": axis_range,
        "yaxis": axis_range,
        "zaxis": axis_range,
        "aspectmode": "cube",
        "camera": camera,
    }
    fig.update_layout(
        height=320,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        showlegend=False,
        scene=scene_layout,
        scene2=scene_layout,
        scene3=scene_layout,
        **_animation_controls(num_frames),
    )
    return fig
