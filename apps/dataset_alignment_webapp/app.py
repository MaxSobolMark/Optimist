"""Gradio UI for cross-dataset state/action-space alignment comparison.

Run from the repository root with the webapp extra installed::

    JAX_PLATFORMS=cpu python -m apps.dataset_alignment_webapp.app \
        --agibot-root /path/to/agibot_world \
        --dataset-b yam --yam-root /path/to/yam \
        --share-port 7860

Use local copies of both datasets.

The app loads two datasets through the shared dataset mappings (unified
20D-action / 16D-state space) and offers two modes: **similar-motion matching**
(auto-find analogous gestures across datasets and compare every dimension) and
**single-axis isolation** (find clips where one axis moves and label what it is,
per dataset, to build a dimension-by-dimension legend). Both show per-camera
videos + an animated cumulative 3D plot.

The 3D plot loads Plotly from its CDN (its own play/slider scrub the
cumulative trail client-side) and the cameras are native mp4 videos, so neither
needs a server round-trip while inspecting a loaded pair.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import html
import json
import logging
import os
import pathlib
import re
import tempfile
import traceback

import gradio as gr
import imageio.v3 as iio
import numpy as np

from . import axis_isolation as _axis
from . import data_access as _da
from . import mapping_builder as _mb
from . import matching as _matching
from . import timeseries as _timeseries
from . import viz3d as _viz3d

logger = logging.getLogger(__name__)

_CAM_SLOTS = ("cam_0", "cam_1", "cam_2")

# Cap on manual-pairing dropdown entries. A full list over a large single-repo dataset (ABC-130k)
# is a multi-MB browser payload; an evenly-strided subsample keeps the page light (see `_ep_choices`).
_MAX_EPISODE_DROPDOWN_CHOICES = 2000


def _error_md(prefix: str) -> str:
    return f"### {prefix}\n\n```python\n{traceback.format_exc()}\n```"


def _subsample(items: list, cap: int) -> list:
    """Evenly subsample `items` down to at most `cap` entries (keeps order)."""
    if len(items) <= cap:
        return items
    idx = np.linspace(0, len(items) - 1, cap).round().astype(int)
    return [items[i] for i in idx]


def _bounded_slice(num_frames: int, max_frames: int) -> slice:
    """Centered window of at most `max_frames` frames over `[0, num_frames)`."""
    if num_frames <= max_frames:
        return slice(0, num_frames)
    start = (num_frames - max_frames) // 2
    return slice(start, start + max_frames)


def _write_mp4(frames_uint8: np.ndarray, fps: float, out_dir: pathlib.Path, name: str) -> str:
    """Write `[T, H, W, 3]` uint8 to mp4 and return the absolute path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.mp4"
    iio.imwrite(str(out_path), frames_uint8, fps=max(2.0, float(fps) if fps else 8.0), codec="h264")
    return str(out_path)


def _fig_to_iframe(fig, height: int = 700) -> str:
    """Embed a Plotly figure inside an iframe.

    `gr.Plot` renders figures via Plotly's react path and does NOT register
    animation `frames`, so play/slider controls are inert. `fig.to_html` uses
    `Plotly.newPlot(..., frames)` (animation works); an `iframe srcdoc` gives it
    its own browsing context where those scripts run.
    """
    doc = fig.to_html(include_plotlyjs="cdn", full_html=True)
    return f'<iframe srcdoc="{html.escape(doc, quote=True)}" width="100%" height="{height}" frameborder="0"></iframe>'


def _camera_videos(traj: _da.Trajectory | None, side: str, out_dir: pathlib.Path) -> list[str | None]:
    """Write one mp4 per camera for `traj`; return 3 paths (None for absent cameras)."""
    if traj is None or traj.cams is None:
        return [None, None, None]
    paths: list[str | None] = []
    for slot in _CAM_SLOTS:
        stack = traj.cams.get(slot)
        if stack is None:
            paths.append(None)
            continue
        name = re.sub(r"[^0-9A-Za-z_]+", "_", f"{side}_{slot}_{traj.repo_name}_ep{traj.episode_idx}")
        paths.append(_write_mp4(stack, traj.fps, out_dir, name))
    return paths


# The isolation form shows several clips side by side (two per axis, four for rotations — two per
# task). Positions/velocity/gripper use one camera; rotations use an all-cameras composite so a
# wrist view can disambiguate the spin axis.
_FORM_CLIP_SLOTS = 4


def _velocity_observable(windows: dict, key: str) -> bool:
    """Whether a base-velocity axis actually moves in the scanned data (not flagged near-static).

    Shared by the form's walk-filter (drop unobservable axes) and the generate-time validation
    (don't require an answer for them) so the two never disagree about what was skipped.
    """
    clips = windows.get(key)
    return bool(clips) and not clips[0].detail.startswith("near-static")


def _clip_cache_path(
    clips_dir: pathlib.Path, ds_kind: str, ep: _da.EpisodeRef, frame_slice: slice, *, multicam: bool
) -> pathlib.Path:
    """Deterministic mp4 path for one (dataset, episode, window) — the demo-clip cache key.

    The key distinguishes the all-cameras composite from a single-camera clip of the same
    window. It does not encode the dataset root or detect changes to the source video.
    """
    name = re.sub(
        r"[^0-9A-Za-z_]+",
        "_",
        f"{ds_kind}_{ep.repo_name}_ep{ep.episode_idx}_{frame_slice.start}_{frame_slice.stop}",
    )
    return clips_dir / f"{name}{'_multicam' if multicam else ''}.mp4"


def _encode_cameras(traj: _da.Trajectory | None, out_path: pathlib.Path, *, multicam: bool) -> str | None:
    """Encode `traj`'s cameras to `out_path`; None if it has none.

    `multicam` horizontally concatenates every present camera (overhead + both wrists) into one
    side-by-side clip — wrist views disambiguate a rotation the overhead can't. Otherwise only the
    first present camera is written. All cameras decode to the same 224x224, so the concatenation is
    shape-safe. Writes to a temp sibling then atomically renames, so a reader never sees a partial.
    """
    if traj is None or traj.cams is None:
        return None
    present = [traj.cams[slot] for slot in _CAM_SLOTS if traj.cams.get(slot) is not None]
    if not present:
        return None
    stack = np.concatenate(present, axis=2) if multicam else present[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # The temp name must keep the `.mp4` extension: imageio selects its writer plugin by
    # extension, and a non-video suffix routes to the tifffile plugin (which rejects `fps`).
    tmp_path = out_path.with_name(out_path.stem + ".partial.mp4")
    iio.imwrite(str(tmp_path), stack, fps=max(2.0, float(traj.fps) if traj.fps else 8.0), codec="h264")
    os.replace(tmp_path, out_path)
    return str(out_path)


# Per-arm wrist camera. `data_access` maps every dataset's cameras to the same positional triple
# (cam_0 = top/head, cam_1 = left wrist, cam_2 = right wrist), so this holds for both datasets.
_ARM_WRIST_SLOT: dict[str, str] = {"left": "cam_1", "right": "cam_2"}


def _gripper_image_path(
    clips_dir: pathlib.Path, ds_kind: str, ep: _da.EpisodeRef, frame: int, arm: str
) -> pathlib.Path:
    """Deterministic PNG path for one gripper-extreme still — keyed by content like the clip cache."""
    name = re.sub(
        r"[^0-9A-Za-z_]+",
        "_",
        f"{ds_kind}_{ep.repo_name}_ep{ep.episode_idx}_f{frame}_{arm}grip",
    )
    return clips_dir / f"{name}.png"


def _encode_frame_image(image_hw3: np.ndarray, out_path: pathlib.Path) -> str:
    """Write a single `[H, W, 3]` uint8 frame to `out_path` (temp + atomic rename)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.stem + ".partial.png")
    iio.imwrite(str(tmp_path), image_hw3)
    os.replace(tmp_path, out_path)
    return str(out_path)


def _gripper_stills_html(items: list[tuple[str, str | None]]) -> str:
    """Two captioned PNG stills side-by-side, inlined as base64 `<img>` in an HTML block.

    The gripper extremes are shown via HTML rather than `gr.Image`: that component's payload trips
    a client-side deserialization crash in this Gradio version (`RangeError` in devalue `revive`),
    which freezes the whole page. Inlining the bytes sidesteps both the component and a file-serving
    round-trip.
    """
    cells = []
    for label_text, path in items:
        if path:
            data = base64.b64encode(pathlib.Path(path).read_bytes()).decode()
            media = f'<img src="data:image/png;base64,{data}" style="max-height:320px;border:1px solid #ccc"/>'
        else:
            media = '<div style="padding:2rem;color:#a00">(no wrist-camera image)</div>'
        cells.append(
            f'<figure style="margin:0;text-align:center">{media}'
            f'<figcaption style="margin-top:4px">{html.escape(label_text)}</figcaption></figure>'
        )
    return f'<div style="display:flex;gap:16px;justify-content:center;flex-wrap:wrap">{"".join(cells)}</div>'


@dataclasses.dataclass(frozen=True)
class _DatasetScan:
    """The dataset-level isolation scan — everything `on_form_start` needs that depends only on
    the dataset, not on the human's answers.

    It is identical across browser sessions and across relaunches with the same scan params, so it
    is computed once at launch and persisted to disk (the slow part is the parquet sweep inside
    `isolate_axes` / `gripper_*`). `form_iso` is the per-axis demo-window ranking; `grip_extremes`
    the most-open/most-closed candidate frames per arm; `grip_ranges` each arm's global [min, max];
    `grip_histograms` each arm's `(counts, bin_edges)` over the whole dataset (to spot a glitch
    extreme).
    """

    form_iso: dict[str, list[_axis.IsolatedWindow]]
    grip_extremes: dict[str, tuple[_axis.GripperExtreme, _axis.GripperExtreme]]
    grip_ranges: dict[str, tuple[float, float]]
    grip_histograms: dict[str, tuple[np.ndarray, np.ndarray]]
    grip_robust_max: dict[str, float]  # per arm, the 99th-pct gripper value (outlier-resistant max)


def _episode_ref_to_json(ep: _da.EpisodeRef) -> dict:
    return {
        "ds_idx": ep.ds_idx,
        "episode_idx": ep.episode_idx,
        "repo_name": ep.repo_name,
        "fps": ep.fps,
        "ep_start": ep.ep_start,
        "ep_end": ep.ep_end,
    }


def _episode_ref_from_json(payload: dict) -> _da.EpisodeRef:
    return _da.EpisodeRef(**payload)


def _window_to_json(window: _axis.IsolatedWindow) -> dict:
    return {
        "ep": _episode_ref_to_json(window.ep),
        "start": window.start,
        "length": window.length,
        "score": window.score,
        "target_motion": window.target_motion,
        "other_motion": window.other_motion,
        "direction": window.direction,
        "detail": window.detail,
        "axis_vector": list(window.axis_vector) if window.axis_vector is not None else None,
        "direction_is_negative_fallback": window.direction_is_negative_fallback,
    }


def _window_from_json(payload: dict) -> _axis.IsolatedWindow:
    axis_vector = payload["axis_vector"]
    return _axis.IsolatedWindow(
        ep=_episode_ref_from_json(payload["ep"]),
        start=payload["start"],
        length=payload["length"],
        score=payload["score"],
        target_motion=payload["target_motion"],
        other_motion=payload["other_motion"],
        direction=payload["direction"],
        detail=payload["detail"],
        axis_vector=tuple(axis_vector) if axis_vector is not None else None,
        direction_is_negative_fallback=payload["direction_is_negative_fallback"],
    )


def _extreme_to_json(extreme: _axis.GripperExtreme) -> dict:
    return {"ep": _episode_ref_to_json(extreme.ep), "frame": extreme.frame, "value": extreme.value}


def _extreme_from_json(payload: dict) -> _axis.GripperExtreme:
    return _axis.GripperExtreme(
        ep=_episode_ref_from_json(payload["ep"]), frame=payload["frame"], value=payload["value"]
    )


def _scan_to_json(scan: _DatasetScan) -> dict:
    return {
        "form_iso": {key: [_window_to_json(window) for window in windows] for key, windows in scan.form_iso.items()},
        "grip_extremes": {
            arm: [_extreme_to_json(lo), _extreme_to_json(hi)] for arm, (lo, hi) in scan.grip_extremes.items()
        },
        "grip_ranges": {arm: list(rng) for arm, rng in scan.grip_ranges.items()},
        "grip_histograms": {
            arm: [counts.tolist(), edges.tolist()] for arm, (counts, edges) in scan.grip_histograms.items()
        },
        "grip_robust_max": dict(scan.grip_robust_max),
    }


def _scan_from_json(payload: dict) -> _DatasetScan:
    return _DatasetScan(
        form_iso={
            key: [_window_from_json(window) for window in windows] for key, windows in payload["form_iso"].items()
        },
        grip_extremes={
            arm: (_extreme_from_json(lo), _extreme_from_json(hi)) for arm, (lo, hi) in payload["grip_extremes"].items()
        },
        grip_ranges={arm: (rng[0], rng[1]) for arm, rng in payload["grip_ranges"].items()},
        grip_histograms={
            arm: (np.asarray(counts), np.asarray(edges)) for arm, (counts, edges) in payload["grip_histograms"].items()
        },
        grip_robust_max={arm: float(value) for arm, value in payload["grip_robust_max"].items()},
    )


@dataclasses.dataclass
class AppState:
    pairs: list[_matching.MatchPair] = dataclasses.field(default_factory=list)
    ep_a: _da.EpisodeRef | None = None
    ep_b: _da.EpisodeRef | None = None
    slice_a: slice | None = None
    slice_b: slice | None = None
    traj_a: _da.Trajectory | None = None
    traj_b: _da.Trajectory | None = None
    # View toggles (kept here so render handlers read one source of truth).
    overlay: bool = False
    recenter: bool = False
    show_native: bool = False
    series_mode: str = "state"  # "state" (16D) or "action" (20D chunk-delta) for the time-series
    chunk_horizon_offset: int = 8  # chunk position h for the action view: action[t+h] - state[t]
    # Single-axis isolation FORM: one dataset is "active" at a time; per-dataset isolation
    # results, gripper extremes/ranges, and the human's answers accumulate across visits.
    form_ds: str = ""  # active dataset ds_kind ("" = not started)
    form_questions: list = dataclasses.field(default_factory=list)  # list[_mb.AxisQuestion] for the active dataset
    form_cursor: int = 0
    # Per axis key, a spec-diverse ranking of demo windows (best first); the form shows two per
    # axis (four for rotations), each from a different task/repo for an intra-dataset cross-check.
    form_iso: dict[str, dict[str, list[_axis.IsolatedWindow]]] = dataclasses.field(default_factory=dict)
    form_grip_extremes: dict[str, dict[str, tuple[_axis.GripperExtreme, _axis.GripperExtreme]]] = dataclasses.field(
        default_factory=dict
    )
    form_grip_ranges: dict[str, dict[str, tuple[float, float]]] = dataclasses.field(default_factory=dict)
    form_grip_histograms: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = dataclasses.field(default_factory=dict)
    form_grip_robust_max: dict[str, dict[str, float]] = dataclasses.field(default_factory=dict)  # ds -> arm -> 99th pct
    # ds -> arm -> use the robust (99th-pct) max as in_max (clip outliers above it). Missing = default on.
    form_grip_clip: dict[str, dict[str, bool]] = dataclasses.field(default_factory=dict)
    form_axis_answers: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)  # ds -> qkey -> "+y"
    form_units: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)  # ds -> body -> "m"/"cm"/"mm"
    form_grip_open: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)  # ds -> arm -> "min"/"max"
    # Base-velocity axes the scan found unobservable (near-static): dropped from the labeling walk
    # but listed in the answers table so the auto-skip is visible, not silent. ds -> [axis key].
    form_skipped: dict[str, list[str]] = dataclasses.field(default_factory=dict)


def build_app(
    *,
    accessor_a: _da.DatasetAccessor,
    accessor_b: _da.DatasetAccessor,
    label_a: str,
    label_b: str,
    snippet_seconds: float,
    top_k: int,
    max_match_episodes: int,
    isolation_max_episodes: int,
    max_display_frames: int,
    min_motion_default: float,
    isolation_seconds: float,
    rotation_window_seconds: float,
    isolation_stride: float,
    corrections_loaded: bool,
    session_root: pathlib.Path,
    videos_dir: pathlib.Path,
    clips_dir: pathlib.Path,
    prebake_clips: bool = True,
) -> gr.Blocks:
    episodes_a = accessor_a.episodes()
    episodes_b = accessor_b.episodes()
    if not episodes_a or not episodes_b:
        raise RuntimeError(f"Empty episode list (A={len(episodes_a)}, B={len(episodes_b)}). Check roots/filters.")

    def _ep_choices(episodes: list[_da.EpisodeRef]) -> list[tuple[str, int]]:
        # Manual-pairing dropdown. For a large single-repo dataset (ABC-130k: 130917 episodes) a full
        # choice list is a multi-MB payload that bogs down the browser, so subsample evenly to
        # `_MAX_EPISODE_DROPDOWN_CHOICES`. The value stays the TRUE index into `episodes`, so
        # `on_load_manual` still resolves the selected episode; the matcher uses its own `pair_dd`.
        count = len(episodes)
        if count <= _MAX_EPISODE_DROPDOWN_CHOICES:
            indices = list(range(count))
        else:
            first_index_by_repo: dict[str, int] = {}
            for index, episode in enumerate(episodes):
                first_index_by_repo.setdefault(episode.repo_name, index)
            mandatory = list(first_index_by_repo.values())[:_MAX_EPISODE_DROPDOWN_CHOICES]
            evenly_spaced_count = _MAX_EPISODE_DROPDOWN_CHOICES - len(mandatory)
            if evenly_spaced_count:
                stride = count / evenly_spaced_count
                evenly_spaced = [int(rank * stride) for rank in range(evenly_spaced_count)]
                indices = sorted(set(mandatory).union(evenly_spaced))
            else:
                indices = mandatory
        return [
            (
                f"{episodes[i].repo_name} · ep{episodes[i].episode_idx} "
                f"({episodes[i].num_frames}f@{episodes[i].fps:.0f}Hz)",
                i,
            )
            for i in indices
        ]

    # ------------------------------------------------------------------
    # Rendering (all read from AppState)
    # ------------------------------------------------------------------
    def _action_target16(
        accessor: _da.DatasetAccessor,
        ep,
        frame_slice,
        state_values: np.ndarray,
        horizon_offset: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decoded absolute EEF target plus validity mask, aligned with the displayed state."""
        decoded = accessor.decoded_action_target(ep, frame_slice=frame_slice, horizon_offset=horizon_offset)
        target = state_values.copy()
        valid = np.zeros(state_values.shape[0], dtype=bool)
        num_valid = min(state_values.shape[0], decoded.shape[0])
        target[:num_valid] = decoded[:num_valid]
        valid[:num_valid] = True
        return target, valid

    def _render_3d(state: AppState) -> str:
        """3D state trail; action mode adds the fully decoded canonical EEF targets."""
        if state.traj_a is None or state.traj_b is None or state.ep_a is None or state.ep_b is None:
            return ""
        target_a = target_b = None
        target_valid_a = target_valid_b = None
        suffix = ""
        if state.series_mode == "action":
            horizon = state.chunk_horizon_offset
            target_a, target_valid_a = _action_target16(
                accessor_a, state.ep_a, state.slice_a, state.traj_a.state, horizon
            )
            target_b, target_valid_b = _action_target16(
                accessor_b, state.ep_b, state.slice_b, state.traj_b.state, horizon
            )
            suffix = f" (+decoded action targets, h={horizon})"
        fig = _viz3d.build_figure(
            state.traj_a.state,
            state.traj_b.state,
            label_a=label_a + suffix,
            label_b=label_b + suffix,
            overlay=state.overlay,
            recenter=state.recenter,
            action_target_a=target_a,
            action_target_b=target_b,
            action_target_valid_a=target_valid_a,
            action_target_valid_b=target_valid_b,
        )
        return _fig_to_iframe(fig)

    def _render_timeseries(state: AppState):
        # gr.Plot (returned figure) re-renders natively on every toggle; an `<iframe srcdoc>`
        # would not reload when only its srcdoc attribute changes, so the figure went here.
        if state.traj_a is None or state.traj_b is None or state.ep_a is None or state.ep_b is None:
            return None
        if state.series_mode == "action":
            horizon = state.chunk_horizon_offset
            return _timeseries.build_action_figure(
                accessor_a.chunk_delta_action(state.ep_a, frame_slice=state.slice_a, horizon_offset=horizon),
                accessor_b.chunk_delta_action(state.ep_b, frame_slice=state.slice_b, horizon_offset=horizon),
                fps_a=state.traj_a.fps,
                fps_b=state.traj_b.fps,
                label_a=label_a,
                label_b=label_b,
                horizon_offset=horizon,
            )
        return _timeseries.build_unified_figure(
            state.traj_a.state,
            state.traj_b.state,
            fps_a=state.traj_a.fps,
            fps_b=state.traj_b.fps,
            label_a=label_a,
            label_b=label_b,
        )

    def _render_native(state: AppState):
        if not state.show_native or state.ep_a is None or state.ep_b is None:
            return None, None
        raw_a = accessor_a.raw_state(state.ep_a, frame_slice=state.slice_a)
        raw_b = accessor_b.raw_state(state.ep_b, frame_slice=state.slice_b)
        fig_a = _timeseries.build_native_figure(
            raw_a, mapping=accessor_a.state_mapping, fps=state.ep_a.fps, label=label_a
        )
        fig_b = _timeseries.build_native_figure(
            raw_b, mapping=accessor_b.state_mapping, fps=state.ep_b.fps, label=label_b
        )
        return fig_a, fig_b

    def _load_into_state(
        state: AppState, ep_a: _da.EpisodeRef, slice_a: slice, ep_b: _da.EpisodeRef, slice_b: slice
    ) -> None:
        state.ep_a, state.ep_b = ep_a, ep_b
        state.slice_a, state.slice_b = slice_a, slice_b
        state.traj_a = accessor_a.load_trajectory(ep_a, frame_slice=slice_a, with_images=True)
        state.traj_b = accessor_b.load_trajectory(ep_b, frame_slice=slice_b, with_images=True)

    def _all_outputs(state: AppState, status: str):
        native_a, native_b = _render_native(state)
        return (
            state,
            status,
            _render_3d(state),
            *_camera_videos(state.traj_a, "A", videos_dir),
            *_camera_videos(state.traj_b, "B", videos_dir),
            _render_timeseries(state),
            native_a,
            native_b,
        )

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def on_find_matches(state: AppState, min_motion):
        try:
            pairs = _matching.match(
                accessor_a,
                _subsample(episodes_a, max_match_episodes),
                accessor_b,
                _subsample(episodes_b, max_match_episodes),
                snippet_seconds=snippet_seconds,
                top_k=top_k,
                min_motion=float(min_motion),
            )
            state.pairs = pairs
            choices = [
                (
                    f"#{i} · d={p.distance:.2f} | A {p.a.ep.repo_name} ep{p.a.ep.episode_idx}@{p.a.start} "
                    f"| B {p.b.ep.repo_name} ep{p.b.ep.episode_idx}@{p.b.start}",
                    i,
                )
                for i, p in enumerate(pairs)
            ]
            return (
                state,
                gr.Dropdown(
                    choices=choices, value=0 if choices else None, label="Matched pairs (lower d = more similar)"
                ),
                f"Found {len(pairs)} matched pairs.",
            )
        except Exception:
            logger.exception("on_find_matches failed")
            return state, gr.Dropdown(choices=[], value=None), _error_md("on_find_matches failed")

    def on_load_pair(state: AppState, pair_idx):
        try:
            if not state.pairs or pair_idx is None:
                return _all_outputs(state, "Find matches first.")
            pair = state.pairs[int(pair_idx)]
            _load_into_state(state, pair.a.ep, pair.a.frame_slice, pair.b.ep, pair.b.frame_slice)
            return _all_outputs(state, f"Loaded pair #{int(pair_idx)} (distance {pair.distance:.3f}).")
        except Exception:
            logger.exception("on_load_pair failed")
            return _all_outputs(state, _error_md("on_load_pair failed"))

    def on_load_manual(state: AppState, idx_a, idx_b):
        try:
            ep_a, ep_b = episodes_a[int(idx_a)], episodes_b[int(idx_b)]
            slice_a = _bounded_slice(ep_a.num_frames, max_display_frames)
            slice_b = _bounded_slice(ep_b.num_frames, max_display_frames)
            _load_into_state(state, ep_a, slice_a, ep_b, slice_b)
            status = (
                f"Loaded manual: A {ep_a.repo_name} ep{ep_a.episode_idx} | B {ep_b.repo_name} ep{ep_b.episode_idx}."
            )
            return _all_outputs(state, status)
        except Exception:
            logger.exception("on_load_manual failed")
            return _all_outputs(state, _error_md("on_load_manual failed"))

    # Return the mutated view state so display options persist across Gradio callbacks.
    def on_set_overlay(value, state: AppState):
        state.overlay = bool(value)
        return state, _render_3d(state)

    def on_set_recenter(value, state: AppState):
        state.recenter = bool(value)
        return state, _render_3d(state)

    def on_set_series(value, state: AppState):
        state.series_mode = "action" if value == "Action" else "state"
        return state, _render_timeseries(state), _render_3d(state)

    def on_set_horizon(value, state: AppState):
        state.chunk_horizon_offset = int(value)
        # Horizon sets the arrow length too, so re-render the 3D in action mode.
        return state, _render_timeseries(state), _render_3d(state)

    def on_set_native(value, state: AppState):
        state.show_native = bool(value)
        return (state, *_render_native(state))

    # ------------------------------------------------------------------
    # Single-axis isolation FORM (build a corrected mapping, one axis at a time)
    # ------------------------------------------------------------------
    accessor_by_kind = {accessor_a.ds_kind: accessor_a, accessor_b.ds_kind: accessor_b}
    label_by_kind = {accessor_a.ds_kind: label_a, accessor_b.ds_kind: label_b}
    _unified_ranges = _da.dim_ranges(_da.UNIFIED_STATE_SPEC)
    gripper_index = {"left": _unified_ranges["left_gripper"][0], "right": _unified_ranges["right_gripper"][0]}

    def _ensure_clip(
        accessor: _da.DatasetAccessor, ep: _da.EpisodeRef, frame_slice: slice, *, multicam: bool = False
    ) -> str | None:
        """Path to `ep[frame_slice]`'s demo mp4, decoding+encoding only on a cache miss.

        `multicam` writes an all-cameras side-by-side composite (rotations); otherwise just the first
        camera. On a hit (clip already baked, here or in a prior launch) no camera frames are decoded
        — the whole point of the persistent cache, since this tool is relaunched frequently.
        """
        path = _clip_cache_path(clips_dir, accessor.ds_kind, ep, frame_slice, multicam=multicam)
        if path.exists():
            return str(path)
        traj = accessor.load_trajectory(ep, frame_slice=frame_slice, with_images=True)
        return _encode_cameras(traj, path, multicam=multicam)

    def _ensure_gripper_image(accessor: _da.DatasetAccessor, ep: _da.EpisodeRef, frame: int, arm: str) -> str | None:
        """Path to a still PNG of `arm`'s wrist camera at `frame` (a gripper extreme), cached on disk.

        Falls back to the first present camera if this arm's wrist view is absent.
        """
        path = _gripper_image_path(clips_dir, accessor.ds_kind, ep, frame, arm)
        if path.exists():
            return str(path)
        traj = accessor.load_trajectory(ep, frame_slice=slice(frame, frame + 1), with_images=True)
        if traj.cams is None:
            return None
        wrist = traj.cams.get(_ARM_WRIST_SLOT[arm])
        if wrist is None:
            wrist = next((traj.cams[slot] for slot in _CAM_SLOTS if traj.cams.get(slot) is not None), None)
        if wrist is None:
            return None
        return _encode_frame_image(wrist[0], path)

    def _demo_state(accessor: _da.DatasetAccessor, ep: _da.EpisodeRef, frame_slice: slice) -> np.ndarray:
        """Unified state for the 3D trail — a cheap cached bulk read, no camera decode."""
        return accessor.load_trajectory(ep, frame_slice=frame_slice, with_images=False).state

    # The dataset-level scan is computed once at launch and reused by every Start press / browser
    # session; persisted to disk so a relaunch with the same params skips the parquet sweep.
    scan_cache: dict[str, _DatasetScan] = {}

    def _scan_signature(ds: str) -> str:
        """Distinguish scan settings within a cache dedicated to fixed data and corrections."""
        accessor = accessor_by_kind[ds]
        episode_counts: dict[str, int] = {}
        for ep in accessor.episodes():
            episode_counts[ep.repo_name] = episode_counts.get(ep.repo_name, 0) + 1
        payload = {
            "ds": ds,
            "episode_counts": episode_counts,
            "isolation_max_episodes": isolation_max_episodes,
            "isolation_seconds": isolation_seconds,
            "isolation_stride": isolation_stride,
            "rotation_window_seconds": rotation_window_seconds,
            "corrections_loaded": corrections_loaded,
            # Bump when the serialized scan structure changes, so an old on-disk cache recomputes
            # instead of failing on a missing field.
            "scan_version": 6,
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def _compute_scan(ds: str) -> _DatasetScan:
        accessor = accessor_by_kind[ds]
        # Scan more episodes than the matcher: a rare motion (an axis exercised in only a handful of
        # clips) needs broad coverage to surface a window where it actually moves.
        episodes = _subsample(accessor.episodes(), isolation_max_episodes)
        windows = _axis.isolate_axes(
            accessor,
            episodes,
            window_seconds=isolation_seconds,
            stride_seconds=isolation_stride,
            rotation_window_seconds=rotation_window_seconds,
        )
        grip_extremes = {arm: _axis.gripper_extremes(accessor, episodes, arm) for arm in ("left", "right")}
        grip_ranges = {arm: accessor.gripper_global_range(gripper_index[arm]) for arm in ("left", "right")}
        grip_histograms = {}
        grip_robust_max = {}
        for arm in ("left", "right"):
            counts, edges, robust = accessor.gripper_value_distribution(gripper_index[arm])
            grip_histograms[arm] = (counts, edges)
            grip_robust_max[arm] = robust
        return _DatasetScan(
            form_iso=windows,
            grip_extremes=grip_extremes,
            grip_ranges=grip_ranges,
            grip_histograms=grip_histograms,
            grip_robust_max=grip_robust_max,
        )

    def _scan(ds: str) -> _DatasetScan:
        """Return the dataset scan, computing it (and persisting it) only on a full cache miss."""
        if ds in scan_cache:
            return scan_cache[ds]
        path = clips_dir / f"scan_{ds}_{_scan_signature(ds)}.json"
        if path.exists():
            logger.info("Loading cached %s scan from %s", ds, path)
            scan = _scan_from_json(json.loads(path.read_text()))
        else:
            logger.info("Computing isolation scan for %s (no disk cache) ...", ds)
            scan = _compute_scan(ds)
            path.write_text(json.dumps(_scan_to_json(scan)))
            logger.info("Saved %s scan to %s", ds, path)
        scan_cache[ds] = scan
        return scan

    def _prebake_clips(ds: str) -> None:
        """Encode every demo clip the form will show for `ds`, so first navigation is instant.

        Cache-aware (`_ensure_clip` skips clips already on disk), so this is cheap on a relaunch and
        only pays the camera-decode cost the very first time a dataset is scanned on a node.
        """
        scan = _scan(ds)
        accessor = accessor_by_kind[ds]
        baked = 0
        for question in _mb.form_questions():
            if question.kind == "gripper":
                low, high = scan.grip_extremes[question.body]
                for extreme in (low, high):
                    if _ensure_gripper_image(accessor, extreme.ep, extreme.frame, question.body):
                        baked += 1
            else:
                num_clips = _FORM_CLIP_SLOTS if question.kind == "rotation" else 2
                multicam = question.kind == "rotation"
                for window in scan.form_iso.get(question.key, [])[:num_clips]:
                    if _ensure_clip(accessor, window.ep, window.frame_slice, multicam=multicam):
                        baked += 1
        logger.info("Pre-baked %d demo clips for %s.", baked, ds)

    def _window_description_md(label: str, window: _axis.IsolatedWindow) -> str:
        unit = "rad" if window.axis_vector is not None else "m"
        return (
            f"**{label}** · {window.ep.repo_name} ep{window.ep.episode_idx} "
            f"[{window.start}:{window.start + window.length}] · isolation score **{window.score:.2f}** "
            f"(target {window.target_motion:.3f} {unit}, mean range of other components {window.other_motion:.3f})\n\n_{window.detail}_"
        )

    def _answers_table(state: AppState, ds: str) -> list[list[str]]:
        """[axis key, the human's answer] for every question — the running gallery summary."""
        axis_answers = state.form_axis_answers.get(ds, {})
        gripper_answers = state.form_grip_open.get(ds, {})
        rows: list[list[str]] = []
        for question in state.form_questions:
            if question.kind == "gripper":
                answer = gripper_answers.get(question.body, "")
                rows.append([question.key, f"{answer} = OPEN" if answer else ""])
            else:
                rows.append([question.key, axis_answers.get(question.key, "")])
        # Unobservable base axes aren't walked, but are listed so the auto-skip is visible; the
        # mapping fills them with the right-handed completion of the observed velocity axes.
        rows.extend([key, "auto-skipped (unobservable -> right-handed fill)"] for key in state.form_skipped.get(ds, []))
        return rows

    def _clip_updates(clips: list[tuple[str, str | None]]) -> list:
        """`_FORM_CLIP_SLOTS` `gr.Video` updates: a labelled video per `(caption, path)`, rest hidden."""
        updates = []
        for i in range(_FORM_CLIP_SLOTS):
            if i < len(clips):
                caption, path = clips[i]
                updates.append(gr.Video(value=path, label=caption, visible=True))
            else:
                updates.append(gr.Video(value=None, label="", visible=False))
        return updates

    def _blank_form() -> tuple:
        return (
            "",  # progress
            "",  # 3d html (or gripper stills)
            "",  # info
            *_clip_updates([]),  # clip videos (all hidden)
            gr.Radio(choices=[], value=None),
            gr.Dropdown(visible=False),
            gr.Checkbox(visible=False),  # gripper clip-outliers toggle
            [],  # answers table
        )

    def _render_form(state: AppState) -> tuple:
        ds = state.form_ds
        if not ds or not state.form_questions:
            return _blank_form()
        questions = state.form_questions
        cursor = max(0, min(state.form_cursor, len(questions) - 1))
        question = questions[cursor]
        accessor, label = accessor_by_kind[ds], label_by_kind[ds]
        progress = f"### Axis {cursor + 1} / {len(questions)}\n{question.prompt}"
        table = _answers_table(state, ds)

        if question.kind in ("position", "rotation", "velocity_linear", "velocity_angular"):
            # Rotations get four clips (two per task) because a single short spin is easy to
            # misread; positions/velocity get two, each from a different task of this dataset.
            num_clips = _FORM_CLIP_SLOTS if question.kind == "rotation" else 2
            shown = state.form_iso[ds][question.key][:num_clips]
            best = shown[0]
            html_3d = _fig_to_iframe(
                _viz3d.build_single_figure(
                    _demo_state(accessor, best.ep, best.frame_slice), label=f"{label} — {question.key}"
                ),
                height=460,
            )
            info = _window_description_md(label, best)
            if best.direction_is_negative_fallback:
                # No +axis motion exists in this dataset, so the demos show the -axis (opposite)
                # sense. Warn loudly: answering for the motion shown would invert the axis's sign.
                axis_letter = question.key.split("_")[-1].lstrip("r")
                info = (
                    f"> ⚠️ **No +{axis_letter} motion was found in the scanned data — the clips below "
                    f"show -{axis_letter} (the opposite direction).** This question asks about "
                    f"**+{axis_letter}**, whose true direction is the *reverse* of the motion you see. "
                    f"Answer for +{axis_letter} (the opposite of the clip), or **skip** this axis.\n\n" + info
                )
            if question.kind.startswith("velocity"):
                info += "\n\n_Base motion is in the **cameras** (the robot drives/turns — the scene sweeps); the 3D shows the arms._"
            info += (
                "\n\n_Each clip below is from a **different task** of this dataset (same axis) — they should agree._"
            )
            if question.kind == "rotation":
                info += "\n\n_Each clip shows **all cameras side-by-side** (overhead + both wrists) — a wrist view often makes the spin axis clearer than the overhead alone._"
            multicam = question.kind == "rotation"
            clips: list[tuple[str, str | None]] = [
                (
                    f"{window.ep.repo_name} · ep{window.ep.episode_idx} · score {window.score:.1f}",
                    _ensure_clip(accessor, window.ep, window.frame_slice, multicam=multicam),
                )
                for window in shown
            ]
            clip_updates = _clip_updates(clips)
            answer = state.form_axis_answers.get(ds, {}).get(question.key)
            radio_label = {
                "position": "Which direction is this motion?",
                "rotation": "Which rotation is this spin?",
                "velocity_linear": "Which direction is the base driving?",
                "velocity_angular": "Which way is the base turning?",
            }[question.kind]
            radio = gr.Radio(choices=_mb.axis_choices(question.kind), value=answer, label=radio_label)
            units = gr.Dropdown(
                choices=list(_mb.UNIT_OPTIONS),
                value=state.form_units.get(ds, {}).get(question.body, "m"),
                label="Position units (this body)",
                visible=question.kind == "position",
            )
            grip_clip = gr.Checkbox(visible=False)  # gripper-only control
        else:  # gripper: show a still of each extreme from this arm's wrist camera, ask which is open
            arm = question.body
            low, high = state.form_grip_extremes[ds][arm]
            low_value, high_value = state.form_grip_ranges[ds][arm]
            # The stills render in the (otherwise-3D) HTML slot, side-by-side, with the value
            # histogram below them (a max far from the bulk = a glitch driving the affine).
            stills_html = _gripper_stills_html(
                [
                    (f"min value {low_value:+.3f}", _ensure_gripper_image(accessor, low.ep, low.frame, arm)),
                    (f"max value {high_value:+.3f}", _ensure_gripper_image(accessor, high.ep, high.frame, arm)),
                ]
            )
            robust_max = state.form_grip_robust_max[ds][arm]
            clip_on = state.form_grip_clip.get(ds, {}).get(arm, True)
            hist_counts, hist_edges = state.form_grip_histograms[ds][arm]
            hist_fig = _timeseries.build_gripper_histogram_figure(
                hist_counts,
                hist_edges,
                label=f"{label} {arm}",
                low_value=low_value,
                high_value=high_value,
                robust_max=robust_max,
            )
            html_3d = stills_html + _fig_to_iframe(hist_fig, height=320)
            effective_max = robust_max if clip_on else high_value
            info = (
                f"**{label} {arm} gripper** — global min `{low_value:+.3f}`, max `{high_value:+.3f}`, "
                f"99th-pct `{robust_max:+.3f}`. The two **stills** are the hand at its min-value and "
                f"max-value (this arm's wrist camera); pick which is OPEN. With *clip outliers* on, the "
                f"affine uses `{effective_max:+.3f}` as the max and saturates anything above it to fully open."
            )
            clip_updates = _clip_updates([])  # videos hidden; the gripper uses stills
            radio = gr.Radio(
                choices=[("min value is OPEN", "min"), ("max value is OPEN", "max")],
                value=state.form_grip_open.get(ds, {}).get(arm),
                label="Which extreme is OPEN?",
            )
            units = gr.Dropdown(choices=list(_mb.UNIT_OPTIONS), value="m", visible=False)
            grip_clip = gr.Checkbox(
                value=clip_on,
                label=f"Clip outliers: use 99th-pct ({robust_max:+.3f}) as max instead of {high_value:+.3f}",
                visible=True,
            )

        return (progress, html_3d, info, *clip_updates, radio, units, grip_clip, table)

    def _store_current(state: AppState, answer, units) -> None:
        if not state.form_ds or not state.form_questions:
            return
        question = state.form_questions[state.form_cursor]
        ds = state.form_ds
        if answer is not None and answer != "":
            if question.kind == "gripper":
                state.form_grip_open.setdefault(ds, {})[question.body] = str(answer)
            else:
                state.form_axis_answers.setdefault(ds, {})[question.key] = str(answer)
        if question.kind == "position" and units:
            state.form_units.setdefault(ds, {})[question.body] = str(units)

    def _store_grip_clip(state: AppState, value) -> None:
        # Persist the gripper clip-outliers toggle for the current arm (no-op off a gripper question).
        if not state.form_ds or not state.form_questions:
            return
        question = state.form_questions[state.form_cursor]
        if question.kind == "gripper":
            state.form_grip_clip.setdefault(state.form_ds, {})[question.body] = bool(value)

    def _apply_table_answer(state: AppState, question, raw) -> None:
        """Write one edited answers-table cell back into `state`; invalid text is ignored.

        Accepts the same tokens the radios store — a canonical axis (`+x`..`-z`) for position/
        rotation/velocity rows, and `min`/`max` (matched as a substring, so the decorated
        `min = OPEN` display round-trips) for gripper rows. Empty clears the answer.
        """
        ds = state.form_ds
        text = str(raw).strip().lower()
        # A cleared cell arrives as an empty string or a pandas null ("nan"); treat both as "clear".
        if text in ("nan", "none"):
            text = ""
        if question.kind == "gripper":
            extreme = "min" if "min" in text else "max" if "max" in text else ""
            if extreme:
                state.form_grip_open.setdefault(ds, {})[question.body] = extreme
            elif text == "":
                state.form_grip_open.setdefault(ds, {}).pop(question.body, None)
            return
        token = text.replace(" ", "")
        if token in _mb.CANONICAL_AXIS_OPTIONS:
            state.form_axis_answers.setdefault(ds, {})[question.key] = token
        elif token == "":
            state.form_axis_answers.setdefault(ds, {}).pop(question.key, None)

    def on_form_jump(state: AppState, event: gr.SelectData):
        # Click an axis-NAME cell (column 0) to jump straight to that decision point; clicking the
        # answer cell (column 1) edits it in place instead (handled by on_form_table_edit).
        if event.index and len(event.index) == 2 and event.index[1] == 0 and event.index[0] < len(state.form_questions):
            state.form_cursor = event.index[0]
        return (state, *_render_form(state))

    def on_form_table_edit(state: AppState, table):
        # Editing the answer column sets answers without opening any clip — the fast path while
        # re-labeling after a relaunch. Re-render the table from state so invalid edits snap back.
        rows = table.values.tolist() if hasattr(table, "values") else (table or [])
        for cursor, question in enumerate(state.form_questions):
            if cursor < len(rows) and len(rows[cursor]) > 1:
                _apply_table_answer(state, question, rows[cursor][1])
        return state, _answers_table(state, state.form_ds)

    def on_form_start(state: AppState, ds):
        try:
            ds = str(ds)
            # The scan is baked at launch (see the eager pass below) and persisted, so this is a
            # cache hit — pressing Start just copies it into the per-session state.
            scan = _scan(ds)
            state.form_iso[ds] = scan.form_iso
            state.form_grip_extremes[ds] = scan.grip_extremes
            state.form_grip_ranges[ds] = scan.grip_ranges
            state.form_grip_histograms[ds] = scan.grip_histograms
            state.form_grip_robust_max[ds] = scan.grip_robust_max
            state.form_grip_clip.setdefault(ds, {})
            state.form_axis_answers.setdefault(ds, {})
            state.form_units.setdefault(ds, {})
            state.form_grip_open.setdefault(ds, {})
            # A base-velocity axis the scan flagged near-static is unobservable in this dataset
            # (e.g. a non-holonomic base never strafes); drop it from the walk so only labelable
            # axes are presented, and record it so the answers table can show it was auto-skipped.
            all_questions = _mb.form_questions()
            unobservable = {
                question.key
                for question in all_questions
                if question.kind.startswith("velocity") and not _velocity_observable(scan.form_iso, question.key)
            }
            state.form_questions = [q for q in all_questions if q.key not in unobservable]
            state.form_skipped[ds] = [q.key for q in all_questions if q.key in unobservable]
            state.form_ds, state.form_cursor = ds, 0
            return (state, *_render_form(state))
        except Exception:
            logger.exception("on_form_start failed")
            # Surface the error in the progress slot so a failed scan isn't a silent no-op.
            blank = list(_blank_form())
            blank[0] = _error_md("Start / re-scan failed")
            return (state, *blank)

    def on_form_prev(state: AppState, answer, units):
        _store_current(state, answer, units)
        state.form_cursor = max(0, state.form_cursor - 1)
        return (state, *_render_form(state))

    def on_form_next(state: AppState, answer, units):
        _store_current(state, answer, units)
        state.form_cursor = min(len(state.form_questions) - 1, state.form_cursor + 1)
        return (state, *_render_form(state))

    def on_form_generate(state: AppState):
        try:
            ds = state.form_ds
            if not ds:
                return gr.Code(value="", language="python"), "", "Pick a dataset and press *Start* first.", None
            target = _mb.MAPPING_TARGETS[ds]
            questions = _mb.form_questions()
            axis_answers = state.form_axis_answers.get(ds, {})
            gripper_answers = state.form_grip_open.get(ds, {})
            windows = state.form_iso[ds]

            def _is_unanswered(question) -> bool:
                if question.kind == "gripper":
                    return question.body not in gripper_answers
                if question.kind.startswith("velocity"):
                    # A near-static velocity axis can't be labelled (the base never moves that
                    # way in the scanned data) — it's optional and falls back to identity.
                    return _velocity_observable(windows, question.key) and question.key not in axis_answers
                return question.key not in axis_answers

            missing = [q.key for q in questions if _is_unanswered(q)]
            if missing:
                return (
                    gr.Code(value="", language="python"),
                    "",
                    f"Incomplete — {len(missing)} axes still unanswered: {', '.join(missing[:8])}…",
                    None,
                )
            units = {arm: state.form_units.get(ds, {}).get(arm, "m") for arm in ("left", "right")}
            # When "clip outliers" is on for an arm (default), the affine's max becomes the robust
            # 99th-pct value instead of the raw global max, so a glitch frame doesn't stretch the scale.
            grip_clip = state.form_grip_clip.get(ds, {})
            robust_max = state.form_grip_robust_max.get(ds, {})
            effective_gripper_ranges = {}
            for arm, (low, high) in state.form_grip_ranges[ds].items():
                clip_outliers = grip_clip.get(arm, True) and arm in robust_max
                effective_gripper_ranges[arm] = (low, robust_max[arm] if clip_outliers else high)
            derived = _mb.derive_corrections(
                axis_answers=axis_answers,
                units=units,
                gripper_open_extreme=gripper_answers,
                gripper_ranges=effective_gripper_ranges,
            )
            window_provenance = []
            for question in questions:
                if question.kind == "gripper" or not windows.get(question.key):
                    continue
                window = windows[question.key][0]
                window_provenance.append(f"{question.key}={window.ep.repo_name}#{window.ep.episode_idx}@{window.start}")
            provenance = "Demo windows: " + ", ".join(window_provenance)
            code = _mb.emit_mapping_code(
                dataset_label=label_by_kind[ds], target=target, derived=derived, provenance=provenance[:400]
            )
            corrections_path = session_root / "corrections.json"
            existing = json.loads(corrections_path.read_text()) if corrections_path.exists() else {}
            existing[ds] = _mb.corrections_to_json(derived)
            corrections_path.write_text(json.dumps(existing, indent=2))
            paste = (
                f"Paste the block into `packages/optimist-core/src/optimist_core/unified_state_action_spaces.py` (it overrides "
                f"`{target.state_mapping_name}` and `{target.action_mapping_name}`). A machine-loadable copy "
                f"was saved to `{corrections_path.name}` — relaunch with `--corrections-file <path>` to verify in "
                f"the matching tab."
            )
            return (
                gr.Code(value=code, language="python"),
                paste,
                f"Generated mapping for {label_by_kind[ds]}.",
                gr.File(value=str(corrections_path), visible=True),
            )
        except Exception:
            logger.exception("on_form_generate failed")
            return gr.Code(value="", language="python"), "", _error_md("on_form_generate failed"), None

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _camera_column() -> list:
        return [gr.Video(label=s, interactive=False, autoplay=True, loop=True, height=200) for s in _CAM_SLOTS]

    with gr.Blocks(title="Dataset Alignment Comparison") as demo:
        state = gr.State(AppState())
        gr.Markdown(
            f"# State/Action-Space Alignment: {label_a} vs {label_b}\n"
            "Verify each unified dimension (positions, rotations, grippers) means the same thing in "
            "both datasets. **Similar-motion matching** finds analogous gestures across datasets; "
            "**Single-axis isolation** finds clips where only one axis moves, to label what each axis *is*. "
            "The 3D plot animates a cumulative trail (press ▶); cameras are native videos."
        )

        with gr.Tabs(selected="match" if corrections_loaded else "form"):
            with gr.Tab("Similar-motion matching (sanity check)", id="match"):
                with gr.Row():
                    find_btn = gr.Button("Find similar-motion pairs", variant="primary", scale=2)
                    min_motion_input = gr.Number(
                        value=min_motion_default,
                        label="Min mean position range (m)",
                        minimum=0.0,
                        step=0.001,
                        scale=2,
                    )
                    pair_dd = gr.Dropdown(choices=[], label="Matched pairs (lower d = more similar)", scale=4)
                    load_btn = gr.Button("Load selected pair", variant="primary", scale=2)
                status_md = gr.Markdown("")

                with gr.Accordion("Manual pairing (override auto-match)", open=False), gr.Row():
                    ep_a_dd = gr.Dropdown(choices=_ep_choices(episodes_a), value=0, label=f"{label_a} episode", scale=4)
                    ep_b_dd = gr.Dropdown(choices=_ep_choices(episodes_b), value=0, label=f"{label_b} episode", scale=4)
                    manual_btn = gr.Button("Load manual pair", scale=2)

                with gr.Row():
                    overlay_cb = gr.Checkbox(value=False, label="Overlay (both in one 3D scene)")
                    recenter_cb = gr.Checkbox(value=False, label="Recenter (compare shape; off = absolute frame/units)")
                    native_cb = gr.Checkbox(value=False, label="Show native (pre-mapping) state")
                    series_radio = gr.Radio(
                        choices=["State", "Action"],
                        value="State",
                        label="Time-series series (Action = 20D chunk-delta)",
                    )
                    # Action view only: which chunk position to plot — action[t+h] - state[t].
                    # h=0 is the immediate action (≈0 when a dataset's action equals its state);
                    # larger h shows the future displacement the model is conditioned on.
                    horizon_slider = gr.Slider(
                        minimum=0, maximum=_da.ACTION_VIEW_HORIZON - 1, step=1, value=8, label="Action chunk horizon h"
                    )

                gr.Markdown("### Canonical EEF 3D — state trail and glyph; Action adds the decoded target glyph")
                # gr.HTML (not gr.Plot) so the Plotly animation frames render — see `_fig_to_iframe`.
                plot_3d = gr.HTML()

                with gr.Row():
                    with gr.Column():
                        gr.Markdown(f"### {label_a} cameras")
                        cam_a = _camera_column()
                    with gr.Column():
                        gr.Markdown(f"### {label_b} cameras")
                        cam_b = _camera_column()

                gr.Markdown("### Per-dimension time-series (State 16D · or Action 20D chunk-delta)")
                # gr.Plot (native Plotly) re-renders on every toggle; an iframe srcdoc would not
                # reload on attribute change. No animation here, so gr.Plot's limitation is moot.
                ts_plot = gr.Plot()
                with gr.Row():
                    native_a_plot = gr.Plot(label=f"{label_a} native state")
                    native_b_plot = gr.Plot(label=f"{label_b} native state")

            with gr.Tab("Single-axis isolation (build mapping)", id="form"):
                gr.Markdown(
                    "Build a **corrected** unified mapping for one dataset at a time. Press *Start*, then go "
                    "axis by axis: watch the clip where only that axis moves and identify what it physically "
                    "**is** in the canonical frame (REP-103: +x fwd, +y left, +z up; gripper 1=open). When "
                    "every axis is answered, *Generate* emits a pasteable mapping. Rotations are "
                    "convention-free — watch the triad spin against the camera."
                )
                with gr.Row():
                    form_ds_radio = gr.Radio(
                        choices=[(label_a, accessor_a.ds_kind), (label_b, accessor_b.ds_kind)],
                        value=accessor_a.ds_kind,
                        label="Dataset to align",
                        scale=3,
                    )
                    form_start_btn = gr.Button("Start / re-scan this dataset", variant="primary", scale=2)
                form_status_md = gr.Markdown("")

                form_progress_md = gr.Markdown("")
                with gr.Row():
                    with gr.Column(scale=3):
                        form_3d = gr.HTML()
                    with gr.Column(scale=2):
                        form_info_md = gr.Markdown("")
                        form_answer_radio = gr.Radio(choices=[], label="Your identification")
                        form_units_dd = gr.Dropdown(choices=list(_mb.UNIT_OPTIONS), value="m", visible=False)
                        form_grip_clip_cb = gr.Checkbox(
                            value=True, label="Clip gripper outliers (99th-pct max)", visible=False
                        )
                        with gr.Row():
                            form_prev_btn = gr.Button("◀ Prev")
                            form_next_btn = gr.Button("Next ▶", variant="primary")
                # Static reference (same for every rotation question): three triads spinning
                # about the canonical axes, so a rotation/turn demo can be matched by eye.
                with gr.Accordion("Rotation cheat-sheet — roll / pitch / yaw (match the spinning gripper)", open=False):
                    gr.HTML(_fig_to_iframe(_viz3d.build_rotation_reference_figure(), height=340))
                gr.Markdown(
                    "##### Demo clips — from different tasks of this dataset "
                    "(rotations show all cameras side-by-side; other axes show one)"
                )
                with gr.Row():
                    form_clips = [
                        gr.Video(interactive=False, autoplay=True, loop=True, height=220, visible=False)
                        for _ in range(_FORM_CLIP_SLOTS)
                    ]

                gr.Markdown(
                    "_Click an **axis** name to jump to it; type into an **answer** cell to set it without "
                    "watching the clip — `+x/-x/+y/-y/+z/-z`, or `min`/`max` for grippers._"
                )
                form_answers_table = gr.Dataframe(
                    headers=["axis", "answer (+x/-x/+y/-y/+z/-z · min/max)"],
                    label="Answers — click an axis to jump, edit a cell to set",
                    datatype="str",
                    interactive=True,
                )
                with gr.Row():
                    form_generate_btn = gr.Button("Generate mapping code", variant="primary", scale=2)
                form_paste_md = gr.Markdown("")
                form_code = gr.Code(language="python", label="Generated mapping (copy with the button, then paste)")
                form_corr_file = gr.File(label="Loadable corrections JSON", visible=False)

        # ----------------------------------------------------------------
        # Wiring — matching tab
        # ----------------------------------------------------------------
        load_outputs = [state, status_md, plot_3d, *cam_a, *cam_b, ts_plot, native_a_plot, native_b_plot]
        find_btn.click(on_find_matches, inputs=[state, min_motion_input], outputs=[state, pair_dd, status_md])
        load_btn.click(on_load_pair, inputs=[state, pair_dd], outputs=load_outputs)
        manual_btn.click(on_load_manual, inputs=[state, ep_a_dd, ep_b_dd], outputs=load_outputs)
        overlay_cb.change(on_set_overlay, inputs=[overlay_cb, state], outputs=[state, plot_3d])
        recenter_cb.change(on_set_recenter, inputs=[recenter_cb, state], outputs=[state, plot_3d])
        series_radio.change(on_set_series, inputs=[series_radio, state], outputs=[state, ts_plot, plot_3d])
        horizon_slider.change(on_set_horizon, inputs=[horizon_slider, state], outputs=[state, ts_plot, plot_3d])
        native_cb.change(on_set_native, inputs=[native_cb, state], outputs=[state, native_a_plot, native_b_plot])

        # ----------------------------------------------------------------
        # Wiring — isolation form tab
        # ----------------------------------------------------------------
        form_outputs = [
            form_progress_md,
            form_3d,
            form_info_md,
            *form_clips,
            form_answer_radio,
            form_units_dd,
            form_grip_clip_cb,
            form_answers_table,
        ]
        form_start_btn.click(on_form_start, inputs=[state, form_ds_radio], outputs=[state, *form_outputs])
        form_prev_btn.click(
            on_form_prev, inputs=[state, form_answer_radio, form_units_dd], outputs=[state, *form_outputs]
        )
        form_next_btn.click(
            on_form_next, inputs=[state, form_answer_radio, form_units_dd], outputs=[state, *form_outputs]
        )
        # Persist the current answer immediately so Generate works even without a Next click.
        form_answer_radio.change(
            lambda s, answer: _store_current(s, answer, None), inputs=[state, form_answer_radio], outputs=[]
        )
        form_units_dd.change(lambda s, units: _store_current(s, None, units), inputs=[state, form_units_dd], outputs=[])
        form_grip_clip_cb.change(_store_grip_clip, inputs=[state, form_grip_clip_cb], outputs=[])
        # The answers table doubles as a navigator (click an axis name) and an input surface (edit
        # an answer cell) so the whole form can be filled and revisited without opening any clip.
        form_answers_table.select(on_form_jump, inputs=[state], outputs=[state, *form_outputs])
        form_answers_table.input(
            on_form_table_edit, inputs=[state, form_answers_table], outputs=[state, form_answers_table]
        )
        form_generate_btn.click(
            on_form_generate, inputs=[state], outputs=[form_code, form_paste_md, form_status_md, form_corr_file]
        )

    # Bake the per-dataset scan and its demo clips at launch (persisted to disk, so a relaunch with
    # the same params is fast), so pressing Start and navigating axes are both instant. Best-effort:
    # a warmup failure must not stop the app from serving — Start re-runs `_scan` and surfaces any
    # genuine error in the form, and clips that didn't bake here bake lazily on first navigation.
    # `prebake_clips=False` skips the (blocking) launch-time clip decode for datasets whose video is
    # expensive to random-access (e.g. AgiBot World Beta's long composite streams); per the above, the
    # scan still runs and clips bake lazily.
    for ds_kind in (accessor_a.ds_kind, accessor_b.ds_kind):
        try:
            _scan(ds_kind)
            if prebake_clips:
                _prebake_clips(ds_kind)
        except Exception:
            logger.exception("Launch-time warmup for %s failed; it will be retried on demand.", ds_kind)

    return demo


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-dataset state/action-space alignment web app")
    # Only read when side A is AgiBot; validated there, so a comparison between two other
    # datasets (e.g. abc vs yam) does not have to invent a path for a dataset it never opens.
    parser.add_argument("--agibot-root", default=None, help="Local AgiBot World 2026 LeRobot root.")
    # Side A defaults to AgiBot; set `--dataset-a robocoin_b` to put a second RoboCOIN side here
    # (with `--dataset-a-only-repos`) and compare two RoboCOIN repos directly.
    parser.add_argument(
        "--dataset-a",
        choices=("agibot", "robocoin", "robocoin_b", "xarm", "yam", "abc", "worldengine"),
        default="agibot",
        help="Which dataset occupies side A (default AgiBot, the canonical reference).",
    )
    parser.add_argument(
        "--dataset-a-only-repos",
        nargs="*",
        default=None,
        help="Restrict side-A repos (when --dataset-a is non-agibot).",
    )
    # Side B is selected with `--dataset-b` and reads the matching root.
    parser.add_argument(
        "--dataset-b",
        choices=("robocoin", "xarm", "yam", "agibot_beta", "abc", "worldengine"),
        default="robocoin",
        help="Which dataset to compare on side B.",
    )
    parser.add_argument("--robocoin-root", default=None, help="Local RoboCOIN dataset root (--dataset-b robocoin).")
    parser.add_argument("--xarm-root", default=None, help="Local xarm_real dataset root (--dataset-{a,b} xarm).")
    parser.add_argument(
        "--yam-root", default=None, help="Local MolmoAct2-BimanualYAM dataset root (--dataset-{a,b} yam)."
    )
    parser.add_argument(
        "--agibot-beta-root", default=None, help="Local AgiBot World Beta LeRobot root (--dataset-b agibot_beta)."
    )
    parser.add_argument("--abc-root", default=None, help="Local ABC-130k LeRobot root (--dataset-{a,b} abc).")
    parser.add_argument(
        "--worldengine-root",
        default=None,
        help="Local converted WorldEngine LeRobot root (--dataset-{a,b} worldengine).",
    )
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    # For running against a partial local mirror: only a prefix of a large training dataset is
    # worth copying off GCS, but its meta still declares every episode. Applies to both sides.
    parser.add_argument(
        "--max-episodes-per-spec",
        type=int,
        default=None,
        help="Keep only the first N episodes of each spec (use when only a prefix is on disk).",
    )
    parser.add_argument("--agibot-task-ids", nargs="*", default=None, help="Restrict AgiBot to these task_<id> dirs.")
    parser.add_argument("--robocoin-only-repos", nargs="*", default=None, help="Restrict RoboCOIN to these repos.")
    parser.add_argument("--xarm-only-repos", nargs="*", default=None, help="Restrict xarm_real to these leaf names.")
    parser.add_argument(
        "--agibot-max-specs", type=int, default=8, help="Cap on AgiBot session-range leaves (init cost)."
    )
    parser.add_argument(
        "--robocoin-max-specs",
        type=int,
        default=8,
        help="Cap on RoboCOIN repos after round-robin selection across robot families (init cost).",
    )
    parser.add_argument("--xarm-max-specs", type=int, default=8, help="Cap on xarm_real leaves (init cost).")
    parser.add_argument("--yam-max-specs", type=int, default=1, help="Cap on YAM specs (it is a single repo).")
    parser.add_argument("--abc-max-specs", type=int, default=8, help="Cap on ABC-130k specs (init cost).")
    parser.add_argument(
        "--abc-ee-pose-only",
        action="store_true",
        help="Restrict ABC-130k to episodes with recorded end-effector poses (ee_pose).",
    )
    parser.add_argument(
        "--agibot-beta-max-specs", type=int, default=8, help="Cap on AgiBot World Beta task leaves (init cost)."
    )
    parser.add_argument("--snippet-seconds", type=float, default=2.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-match-episodes", type=int, default=40, help="Episodes per dataset scanned for matching.")
    parser.add_argument(
        "--isolation-max-episodes",
        type=int,
        default=60,
        help="Episodes scanned when building the form's per-axis demos (broader than matching so "
        "rare motions are easier to find).",
    )
    parser.add_argument(
        "--min-motion",
        type=float,
        default=_matching.DEFAULT_MIN_MOTION_M,
        help="Skip clips below this mean peak-to-peak range across the six position axes (metres).",
    )
    parser.add_argument("--max-display-frames", type=int, default=150, help="Frame cap for manual whole-episode loads.")
    parser.add_argument(
        "--isolation-seconds", type=float, default=1.5, help="Window length for single-axis isolation demos."
    )
    parser.add_argument(
        "--rotation-window-seconds",
        type=float,
        default=0.8,
        help="Shorter window for rotation demos — long windows tend to catch a spin done and undone.",
    )
    parser.add_argument(
        "--isolation-stride", type=float, default=0.5, help="Stride between isolation candidate windows."
    )
    parser.add_argument(
        "--corrections-file",
        default=None,
        help="JSON of generated per-dataset corrections (from the form). When given, it is applied to "
        "both datasets and the app opens on the matching tab to sanity-check the alignment.",
    )
    parser.add_argument(
        "--skip-clip-prebake",
        action="store_true",
        help="Skip the blocking launch-time demo-clip decode (still runs the scan). Use for datasets "
        "whose video is slow to random-access (e.g. AgiBot-Beta composites); clips bake lazily instead.",
    )
    parser.add_argument("--listen-host", default="127.0.0.1", help="Bind address (default 127.0.0.1).")
    parser.add_argument("--share-port", type=int, default=7860)
    parser.add_argument("--session-root", default=None)
    parser.add_argument(
        "--clip-cache-dir",
        default=None,
        help="Reuse scans and clips in this directory across launches. Choose a new directory when "
        "data or corrections change. Defaults to a fresh private cache per launch.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s %(message)s")
    args = _parse_args()

    session_root = pathlib.Path(args.session_root or tempfile.mkdtemp(prefix="dataset_align_")).resolve()
    videos_dir = session_root / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    if args.clip_cache_dir:
        clips_dir = pathlib.Path(args.clip_cache_dir).expanduser().resolve()
        clips_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        clips_dir = pathlib.Path(tempfile.mkdtemp(prefix="clips_", dir=session_root))
    logger.info("Session artifacts under %s ; demo-clip cache under %s", session_root, clips_dir)

    # When a corrections file is supplied, apply each dataset's state/action corrections so the
    # matching tab reflects the fixed alignment; absent it, the app defaults to the build form.
    corrections_payload = json.loads(pathlib.Path(args.corrections_file).read_text()) if args.corrections_file else {}

    def _corrections_for(ds_kind: str) -> tuple[dict | None, dict | None]:
        if ds_kind not in corrections_payload:
            return None, None
        state_corrections, action_corrections = _mb.corrections_from_json(corrections_payload[ds_kind])
        return state_corrections, action_corrections

    # Side A defaults to AgiBot (the canonical reference), but can be a second dataset side
    # (e.g. `robocoin_b`) to compare two repos of the same dataset directly.
    if args.dataset_a == "agibot":
        if args.agibot_root is None:
            raise ValueError("--dataset-a agibot requires --agibot-root.")
        a_state, a_action = _corrections_for("agibot")
        accessor_a = _da.DatasetAccessor(
            ds_kind="agibot",
            dataset_root=args.agibot_root,
            split=args.split,
            task_id_filter=args.agibot_task_ids,
            max_specs=args.agibot_max_specs,
            max_episodes_per_spec=args.max_episodes_per_spec,
            state_corrections=a_state,
            action_corrections=a_action,
            ee_pose_only=args.abc_ee_pose_only,
        )
        label_a = "AgiBot2026"
    else:
        dataset_a_settings = {
            "robocoin_b": (args.robocoin_root, args.robocoin_max_specs, "RoboCOIN-A"),
            "robocoin": (args.robocoin_root, args.robocoin_max_specs, "RoboCOIN-A"),
            "xarm": (args.xarm_root, args.xarm_max_specs, "xarm_real-A"),
            "yam": (args.yam_root, args.yam_max_specs, "YAM-A"),
            "abc": (args.abc_root, args.abc_max_specs, "ABC-130k-A"),
            "worldengine": (args.worldengine_root, 1, "WorldEngine-A"),
        }
        a_root, a_max_specs, label_a = dataset_a_settings[args.dataset_a]
        if a_root is None:
            raise ValueError(f"--dataset-a {args.dataset_a} requires the corresponding dataset root.")
        a_state, a_action = _corrections_for(args.dataset_a)
        accessor_a = _da.DatasetAccessor(
            ds_kind=args.dataset_a,
            dataset_root=a_root,
            split=args.split,
            only_names=args.dataset_a_only_repos,
            max_specs=a_max_specs,
            max_episodes_per_spec=args.max_episodes_per_spec,
            state_corrections=a_state,
            action_corrections=a_action,
            ee_pose_only=args.abc_ee_pose_only,
        )

    # Settings: (root, only-repos filter, max-specs cap, display label).
    dataset_b_settings = {
        "robocoin": (args.robocoin_root, args.robocoin_only_repos, args.robocoin_max_specs, "RoboCOIN"),
        "xarm": (args.xarm_root, args.xarm_only_repos, args.xarm_max_specs, "xarm_real"),
        "yam": (args.yam_root, None, args.yam_max_specs, "YAM"),
        "agibot_beta": (args.agibot_beta_root, None, args.agibot_beta_max_specs, "AgiBotBeta"),
        "abc": (args.abc_root, None, args.abc_max_specs, "ABC-130k"),
        "worldengine": (args.worldengine_root, None, 1, "WorldEngine"),
    }
    b_root, b_only_names, b_max_specs, label_b = dataset_b_settings[args.dataset_b]
    if b_root is None:
        raise ValueError(f"--dataset-b {args.dataset_b} requires --{args.dataset_b}-root.")
    b_state, b_action = _corrections_for(args.dataset_b)
    accessor_b = _da.DatasetAccessor(
        ds_kind=args.dataset_b,
        dataset_root=b_root,
        split=args.split,
        only_names=b_only_names,
        max_specs=b_max_specs,
        max_episodes_per_spec=args.max_episodes_per_spec,
        state_corrections=b_state,
        action_corrections=b_action,
        ee_pose_only=args.abc_ee_pose_only,
    )

    app = build_app(
        accessor_a=accessor_a,
        accessor_b=accessor_b,
        label_a=label_a,
        label_b=label_b,
        snippet_seconds=args.snippet_seconds,
        top_k=args.top_k,
        max_match_episodes=args.max_match_episodes,
        isolation_max_episodes=args.isolation_max_episodes,
        max_display_frames=args.max_display_frames,
        min_motion_default=args.min_motion,
        isolation_seconds=args.isolation_seconds,
        rotation_window_seconds=args.rotation_window_seconds,
        isolation_stride=args.isolation_stride,
        corrections_loaded=bool(corrections_payload),
        session_root=session_root,
        videos_dir=videos_dir,
        clips_dir=clips_dir,
        prebake_clips=not args.skip_clip_prebake,
    )
    app.queue(default_concurrency_limit=1).launch(
        server_name=args.listen_host,
        server_port=args.share_port,
        show_error=True,
        allowed_paths=[str(session_root), str(clips_dir)],
    )


if __name__ == "__main__":
    main()
