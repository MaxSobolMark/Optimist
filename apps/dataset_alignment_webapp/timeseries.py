"""Per-dimension time-series panels — the quantitative companion to the 3D view.

Overlay raw state or action components from both datasets, or inspect a single
loader's projected state before applying the unified mapping.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import optimist_core.unified_state_action_spaces as _spaces


def _scalar_dims(spec: _spaces.StateActionSpaceSpec, scalar_first: tuple[str, ...] = ()) -> list[tuple[str, int]]:
    """Label the columns in the loader's order, including the source quaternion convention."""
    dims = []
    for group in spec.dimensions:
        arm = group.name[0].upper()
        if group.name.endswith("_eef_position"):
            labels = [f"{arm} pos {axis}" for axis in "xyz"]
        elif group.interpolation_type == "slerp":
            order = "wxyz" if group.name in scalar_first else "xyzw"
            labels = [f"{arm} quat {axis}" for axis in order]
        elif group.interpolation_type == "rotation_6d":
            labels = [f"{arm} rot col {column} {axis}" for column in (1, 2) for axis in "xyz"]
        elif group.name.endswith("_gripper"):
            labels = [f"{arm} grip"]
        else:
            raise ValueError(f"Unknown arm field {group.name!r}.")
        dims.extend(zip(labels, range(group.start_idx, group.end_idx), strict=True))
    return dims


_UNIFIED_SCALAR_DIMS = _scalar_dims(_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC)
_UNIFIED_ACTION_SCALAR_DIMS = _scalar_dims(_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC)
_GRID_COLS = 4


def _seconds(num_frames: int, fps: float) -> np.ndarray:
    return np.arange(num_frames, dtype=np.float32) / max(fps, 1e-6)


def _grid_figure(dims: Sequence[tuple[str, int]], title: str) -> go.Figure:
    num_rows = (len(dims) + _GRID_COLS - 1) // _GRID_COLS
    fig = make_subplots(rows=num_rows, cols=_GRID_COLS, subplot_titles=[name for name, _ in dims], shared_xaxes=False)
    fig.update_layout(title=title, height=180 * num_rows, margin={"l": 40, "r": 10, "t": 50, "b": 30})
    return fig


def _overlay_figure(
    series_a: np.ndarray,
    series_b: np.ndarray,
    dims: Sequence[tuple[str, int]],
    *,
    fps_a: float,
    fps_b: float,
    label_a: str,
    label_b: str,
    title: str,
) -> go.Figure:
    """Overlay both datasets' raw series on a per-dimension grid."""
    time_a, time_b = _seconds(series_a.shape[0], fps_a), _seconds(series_b.shape[0], fps_b)
    fig = _grid_figure(dims, f"{title} · {label_a} vs {label_b}")

    for panel, (_name, dim) in enumerate(dims):
        row, col = panel // _GRID_COLS + 1, panel % _GRID_COLS + 1
        show_legend = panel == 0
        fig.add_trace(
            go.Scatter(
                x=time_a,
                y=series_a[:, dim],
                mode="lines",
                line={"color": "#1f77b4"},
                name=label_a,
                legendgroup=label_a,
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=time_b,
                y=series_b[:, dim],
                mode="lines",
                line={"color": "#d62728"},
                name=label_b,
                legendgroup=label_b,
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
    fig.update_xaxes(title_text="t (s)", row=(len(dims) - 1) // _GRID_COLS + 1)
    return fig


def build_unified_figure(
    state_a: np.ndarray,
    state_b: np.ndarray,
    *,
    fps_a: float,
    fps_b: float,
    label_a: str,
    label_b: str,
) -> go.Figure:
    """Overlay every unified state dimension for both datasets on a per-dim grid."""
    return _overlay_figure(
        state_a,
        state_b,
        _UNIFIED_SCALAR_DIMS,
        fps_a=fps_a,
        fps_b=fps_b,
        label_a=label_a,
        label_b=label_b,
        title="Unified state (positions in m)",
    )


def build_action_figure(
    action_a: np.ndarray,
    action_b: np.ndarray,
    *,
    fps_a: float,
    fps_b: float,
    label_a: str,
    label_b: str,
    horizon_offset: int = 0,
) -> go.Figure:
    """Overlay base-frame offsets, 6D rotations and absolute gripper openings."""
    return _overlay_figure(
        action_a,
        action_b,
        _UNIFIED_ACTION_SCALAR_DIMS,
        fps_a=fps_a,
        fps_b=fps_b,
        label_a=label_a,
        label_b=label_b,
        title=f"Action (base-frame deltas, positions in m, h={horizon_offset})",
    )


def build_native_figure(
    native_state: np.ndarray, *, mapping: _spaces.ActionSpaceMapping, fps: float, label: str
) -> go.Figure:
    """Plot one loader's native state dimensions before applying its mapping or corrections."""
    dims = _scalar_dims(mapping.source_spec, mapping.scalar_first_quaternion_source_groups)
    time = _seconds(native_state.shape[0], fps)
    fig = _grid_figure(dims, f"Native (pre-mapping) state: {label}")
    for panel, (_name, dim) in enumerate(dims):
        row, col = panel // _GRID_COLS + 1, panel % _GRID_COLS + 1
        fig.add_trace(
            go.Scatter(x=time, y=native_state[:, dim], mode="lines", line={"color": "#2ca02c"}, showlegend=False),
            row=row,
            col=col,
        )
    fig.update_xaxes(title_text="t (s)", row=(len(dims) - 1) // _GRID_COLS + 1)
    return fig


def build_gripper_histogram_figure(
    counts: np.ndarray,
    bin_edges: np.ndarray,
    *,
    label: str,
    low_value: float,
    high_value: float,
    robust_max: float | None = None,
) -> go.Figure:
    """Histogram of a gripper dimension's values over the whole dataset.

    The y-axis is log-scaled so a rare outlier bin (e.g. a glitch far from the bulk) stays visible
    next to the dense bulk; the measured global min/max are marked, since those set the affine the
    form derives — an extreme driven by a sparse glitch is exactly what this is meant to expose.
    `robust_max` (the 99th percentile), when given, is marked as the outlier-resistant alternative.
    """
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    widths = bin_edges[1:] - bin_edges[:-1]
    fig = go.Figure(go.Bar(x=bin_centers, y=counts, width=widths, marker={"color": "#1f77b4"}, showlegend=False))
    markers = [(low_value, "#d62728", "min"), (high_value, "#2ca02c", "max")]
    if robust_max is not None:
        markers.append((robust_max, "#ff7f0e", "99th-pct"))
    for value, color, name in markers:
        fig.add_vline(
            x=value,
            line={"color": color, "dash": "dash"},
            annotation_text=f"{name} {value:+.3f}",
            annotation_position="top",
        )
    fig.update_xaxes(title_text="raw gripper value")
    fig.update_yaxes(title_text="count (log)", type="log")
    fig.update_layout(
        title=f"Gripper value distribution: {label}", margin={"l": 50, "r": 20, "t": 50, "b": 40}, height=300
    )
    return fig
