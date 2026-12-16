"""Streamlit app to inspect trajectories in LeRobot v2.1 and v3.0 datasets.

Works on any directory tree containing one or more LeRobot datasets — the app
discovers them by walking for `meta/info.json` and branches on `codebase_version`.

LeRobot v3.0 support (e.g. the molmo_yam composite export): meta is read from parquet
(`tasks.parquet`, `tasks_annotated.parquet`, `episodes/*.parquet`) instead of jsonl, and
because v3 packs many episodes per shared file, each episode is located within its composite
`videos/composite_<H>x<W>/chunk-NNN/file-FFF.mp4` (the top camera's file) and the player seeks
to the episode's `from_timestamp`. Composite datasets show one tiled stream rather than N cameras.

Datasets these conventions were validated against (v2.1):

* AgiBotWorld2026: cameras under `observation.images.*`; state/action as single
  `observation.state` / `action` columns; rich 4-level annotations stored in
  non-standard `info.json` keys (`instruction_segments`, `key_frame`).
* InternData-A1: cameras under `images.rgb.*`; state/action split across many small
  columns (`states.joint.position`, `actions.gripper.openness`, ...); plus a
  `master_actions.*` teleop-trace family; only the `task_index` timeline for language.

Launch:
    streamlit run scripts/inspect_lerobot_app.py -- --root /data/hf_cache/agibot_extracted
    streamlit run scripts/inspect_lerobot_app.py -- --root /data/hf_cache/internA1_extract

Pass `--root` multiple times to expose datasets from several trees in one session
(the sidebar will prefix each dataset with its root's basename to disambiguate):
    streamlit run scripts/inspect_lerobot_app.py -- \\
        --root /data/hf_cache/agibot_extracted \\
        --root /data/hf_cache/internA1_extract

See scripts/run_inspect_app.sbatch for the sbatch wrapper that also prints the SSH
tunnel command needed to view the app from a laptop.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import plotly.express as px
import pyarrow.parquet as pq
import streamlit as st
from streamlit.components.v1 import html as components_html


@contextlib.contextmanager
def _timed(label: str):
    """Log how long a code block took to the sbatch log (visible in lerobot_inspector-*.out)."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        print(f"[timing] {label}: {(time.perf_counter() - t0) * 1000:.1f} ms", flush=True)


# ----- column-naming conventions across LeRobot datasets --------------------------------

# Camera-key prefixes we know how to strip when rendering short labels. Order matters:
# the longest prefix that matches wins, so `observation.images.` must come before
# `images.`.
_CAMERA_PREFIXES: tuple[str, ...] = (
    "observation.images.",
    "images.rgb.",
    "images.depth.",
    "images.",
)

# Preferred camera leaf-names (after `_camera_label`) when picking defaults. We list
# both AgiBot (`top_head`, `hand_left/right`) and InternData-A1 (`head`, `hand`) flavors.
_PREFERRED_CAMERA_SUFFIXES: tuple[str, ...] = (
    "top_head",
    "head",
    "hand_left",
    "hand_right",
    "hand",
)


def _camera_label(key: str) -> str:
    """Return a short camera label by stripping the longest known prefix."""
    for prefix in _CAMERA_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _default_cameras(all_keys: list[str], n: int = 3) -> list[str]:
    """Pick up to `n` default camera streams by matching `_PREFERRED_CAMERA_SUFFIXES`.
    Falls back to the first available key if nothing matches."""
    by_label = {_camera_label(k): k for k in all_keys}
    chosen: list[str] = []
    for suffix in _PREFERRED_CAMERA_SUFFIXES:
        key = by_label.get(suffix)
        if key is not None and key not in chosen:
            chosen.append(key)
            if len(chosen) == n:
                return chosen
    if not chosen and all_keys:
        return all_keys[:1]
    return chosen


def _discover_signal_columns(features: dict) -> dict[str, list[str]]:
    """Group non-video feature names into state/action/master_action families.

    Recognizes two conventions in the wild:
      - AgiBot-style single columns: `observation.state`, `action`.
      - InternData-A1-style families: `states.*`, `actions.*`, `master_actions.*`.

    Returns a dict with always-present keys so callers can iterate without checks."""
    groups: dict[str, list[str]] = {"state": [], "action": [], "master_action": []}
    for name, finfo in features.items():
        if finfo.get("dtype") == "video":
            continue
        if name == "observation.state" or name.startswith("states."):
            groups["state"].append(name)
        elif name == "action" or name.startswith("actions."):
            groups["action"].append(name)
        elif name.startswith("master_actions."):
            groups["master_action"].append(name)
    return groups


# ----- argument parsing (Streamlit forwards script args after `--`) ---------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        action="append",
        required=True,
        help=(
            "Directory containing one or more LeRobot v2.1 datasets. "
            "Pass multiple times to expose several trees in one session."
        ),
    )
    args, _ = parser.parse_known_args(sys.argv[1:])
    for root in args.root:
        if not root.exists():
            sys.exit(f"--root {root} does not exist")
    return args


# ----- dataset discovery and metadata loading -------------------------------------------


@st.cache_data(show_spinner=False)
def discover_datasets(roots: tuple[str, ...]) -> list[tuple[str, str]]:
    """Find every dataset (dir containing `meta/info.json`) under each root.

    Returns a sorted list of `(root, relative_path)` tuples so that callers can
    disambiguate datasets that share a relative path across different roots
    (e.g. inspecting AgiBot and InternData-A1 in the same session)."""
    found: list[tuple[str, str]] = []
    for root in roots:
        # info_path is .../meta/info.json; its parent is meta/, so the dataset root is two levels up.
        for info_path in Path(root).rglob("meta/info.json"):
            rel = str(info_path.parent.parent.relative_to(root))
            found.append((root, rel))
    return sorted(found)


def _is_v3(info: dict) -> bool:
    """True for LeRobot v3.0 datasets, which store meta as parquet (not jsonl) and pack many
    episodes per shared video/data file (vs. v2.1's one-file-per-episode-per-camera)."""
    return str(info.get("codebase_version", "")).startswith("v3")


def _composite_key(dataset_dir: Path) -> str | None:
    """Return the `composite_<H>x<W>` directory name if this v3 dataset stores composites, else None.

    Our molmo_yam export replaces the per-camera streams with a single tiled composite under
    `videos/composite_<H>x<W>/`, so the inspector plays that one stream instead of N camera files."""
    composite_dirs = sorted((dataset_dir / "videos").glob("composite_*"))
    return composite_dirs[0].name if composite_dirs else None


def _load_meta_v3(dataset_dir: Path, info: dict) -> dict:
    """Load v3.0 meta from parquet: tasks (id->string), per-episode records, annotated instructions."""
    tasks_df = pq.read_table(dataset_dir / "meta" / "tasks.parquet").to_pandas()
    # tasks.parquet is indexed by the task string with a `task_index` column (unless a `task` column
    # is present in some variant); normalize both shapes to {task_index: task_string}.
    if "task" in tasks_df.columns:
        tasks = {
            int(task_index): str(task)
            for task_index, task in zip(tasks_df["task_index"], tasks_df["task"], strict=True)
        }
    else:
        tasks = {
            int(task_index): str(task) for task_index, task in zip(tasks_df["task_index"], tasks_df.index, strict=True)
        }

    episode_files = sorted((dataset_dir / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    episodes_df = pd.concat([pq.read_table(p).to_pandas() for p in episode_files]).sort_values("episode_index")
    # The per-episode stats columns balloon the record dicts; keep only the layout/length columns.
    non_stats_columns = [c for c in episodes_df.columns if not c.startswith("stats/")]
    episodes = episodes_df[non_stats_columns].to_dict("records")

    # Per-episode hand-annotated instruction (one string per episode), distinct from the global
    # `tasks` vocabulary and from v2.1's free-form `annotations.json`.
    episode_instructions: dict[int, str] = {}
    annotated_path = dataset_dir / "meta" / "tasks_annotated.parquet"
    if annotated_path.exists():
        annotated_df = pq.read_table(annotated_path).to_pandas()
        if "episode_index" in annotated_df.columns:
            episode_instructions = {
                int(episode_index): str(task)
                for episode_index, task in zip(annotated_df["episode_index"], annotated_df["task"], strict=True)
            }
        else:
            episode_instructions = {
                int(episode_index): str(task)
                for episode_index, task in zip(annotated_df.index, annotated_df["task"], strict=True)
            }

    return {
        "info": info,
        "tasks": tasks,
        "episodes": episodes,
        "annotations": None,
        "episode_instructions": episode_instructions,
    }


@st.cache_data(show_spinner=False)
def load_meta(dataset_root: str) -> dict:
    """Read all meta/* files for a dataset and return them in a single dict."""
    dataset_dir = Path(dataset_root)
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    if _is_v3(info):
        return _load_meta_v3(dataset_dir, info)
    tasks = {}
    with (dataset_dir / "meta" / "tasks.jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            tasks[int(obj["task_index"])] = obj["task"]
    with (dataset_dir / "meta" / "episodes.jsonl").open() as f:
        episodes = [json.loads(line) for line in f]
    annotations_path = dataset_dir / "meta" / "annotations.json"
    annotations = json.loads(annotations_path.read_text()) if annotations_path.exists() else None
    return {"info": info, "tasks": tasks, "episodes": episodes, "annotations": annotations}


@st.cache_data(show_spinner=True)
def load_episode_parquet(parquet_path: str) -> pd.DataFrame:
    with _timed(f"pq.read_table({Path(parquet_path).name}) full"):
        return pq.read_table(parquet_path).to_pandas()


@st.cache_data(show_spinner=False)
def load_task_index_column(parquet_path: str) -> np.ndarray:
    """Read only the `task_index` column. Much cheaper than the full table because we skip
    the wide state/action array columns (which are the bulk of the parquet)."""
    with _timed(f"pq.read_table({Path(parquet_path).name}) task_index-only"):
        table = pq.read_table(parquet_path, columns=["task_index"])
    return table.column("task_index").to_numpy()


@st.cache_data(show_spinner=False)
def load_episode_task_index_v3(parquet_path: str, episode_index: int) -> np.ndarray:
    """v3 data files pack many episodes; read only this episode's `task_index` frames (ordered)."""
    table = pq.read_table(parquet_path, columns=["episode_index", "task_index"])
    frames = table.to_pandas()
    return frames.loc[frames["episode_index"] == episode_index, "task_index"].to_numpy()


@st.cache_data(show_spinner=True)
def load_episode_df_v3(parquet_path: str, episode_index: int) -> pd.DataFrame:
    """v3 data files pack many episodes; read the full table and slice to this episode's rows."""
    with _timed(f"pq.read_table({Path(parquet_path).name}) full v3 + filter"):
        frames = pq.read_table(parquet_path).to_pandas()
    return frames[frames["episode_index"] == episode_index].reset_index(drop=True)


# ----- per-episode path helpers ---------------------------------------------------------


def episode_paths(dataset_root: Path, episode_index: int, info: dict) -> dict:
    """Resolve parquet + per-camera mp4 paths for a single episode."""
    chunk = episode_index // info["chunks_size"]
    data_rel = info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    videos = {}
    for key in video_keys:
        rel = info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=episode_index)
        videos[key] = dataset_root / rel
    return {"parquet": dataset_root / data_rel, "videos": videos}


def episode_paths_v3(dataset_root: Path, info: dict, ep_record: dict, composite_key: str) -> dict:
    """Resolve the composite mp4 + data parquet for one v3 episode, plus its seek window.

    The composite mirrors the *top* camera's file timeline, so the episode lives in the composite
    `(chunk, file)` of the top camera and starts at the top camera's `from_timestamp` within it.
    """
    top_camera_key = "videos/observation.images.top"
    video_rel = info["video_path"].format(
        video_key=composite_key,
        chunk_index=ep_record[f"{top_camera_key}/chunk_index"],
        file_index=ep_record[f"{top_camera_key}/file_index"],
    )
    data_rel = info["data_path"].format(
        chunk_index=ep_record["data/chunk_index"],
        file_index=ep_record["data/file_index"],
    )
    return {
        "parquet": dataset_root / data_rel,
        "composite_path": dataset_root / video_rel,
        "start_s": float(ep_record[f"{top_camera_key}/from_timestamp"]),
        "end_s": float(ep_record[f"{top_camera_key}/to_timestamp"]),
    }


# ----- visualizations -------------------------------------------------------------------


def language_segments(task_index: np.ndarray) -> pd.DataFrame:
    """Collapse runs of identical task_index into one row per segment."""
    if len(task_index) == 0:
        return pd.DataFrame()
    # Vectorized: change-points where task_index differs from the previous frame.
    changes = np.flatnonzero(np.diff(task_index) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes - 1, [len(task_index) - 1]))
    return pd.DataFrame(
        {
            "task_index": task_index[starts].astype(int),
            "start_frame": starts,
            "end_frame": ends,
        }
    )


def render_now_playing_widget(segments: list[dict], fps: float, n_frames: int) -> None:
    """Render a live 'now playing' panel that updates as any of the page's <video>
    elements emit timeupdate. Looks up the active Subtask and Step segment by current
    frame index and writes them into the panel. The HTML lives in the parent document
    (so it's visible above the videos); a sidecar JS block in an iframe drives updates
    via window.parent.document references."""
    payload = json.dumps(
        [
            {
                "track": segment.get("track", ""),
                "skill": segment.get("skill") or "",
                "instruction": segment.get("instruction", ""),
                "start": int(segment.get("start_frame_index", 0)),
                "end": int(segment.get("end_frame_index", 0)),
            }
            for segment in segments
        ]
    )

    st.markdown(
        """
<div id="np-box" style="background:#15171a; border:1px solid #2a2e34; border-radius:8px;
    padding:14px 16px; margin:8px 0; font-family:'Source Sans Pro',sans-serif;">
  <div style="display:flex; gap:24px; flex-wrap:wrap; align-items:flex-start;">
    <div style="flex:2 1 320px; min-width:280px;">
      <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.5px; color:#7b8088;">Step</div>
      <div id="np-step" style="font-size:18px; color:#e8eaee; margin-top:2px; line-height:1.3;">&mdash;</div>
    </div>
    <div style="flex:1 1 140px; min-width:120px;">
      <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.5px; color:#7b8088;">Skill</div>
      <div id="np-skill" style="font-size:14px; color:#bcc1c8; margin-top:2px; font-family:monospace;">&mdash;</div>
    </div>
    <div style="flex:2 1 280px; min-width:240px;">
      <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.5px; color:#7b8088;">Subtask</div>
      <div id="np-subtask" style="font-size:14px; color:#bcc1c8; margin-top:2px;">&mdash;</div>
    </div>
    <div style="min-width:120px; text-align:right;">
      <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.5px; color:#7b8088;">Frame</div>
      <div id="np-frame" style="font-size:14px; color:#bcc1c8; margin-top:2px; font-family:monospace;">&mdash;</div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    sidecar = f"""
<script>
(function() {{
  const segments = {payload};
  const FPS = {fps};
  const TOTAL = {n_frames};
  const doc = window.parent.document;
  function findActive(track, frame) {{
    for (const s of segments) {{
      if (s.track === track && frame >= s.start && frame < s.end) return s;
    }}
    return null;
  }}
  function update(t) {{
    const frame = Math.max(0, Math.min(TOTAL - 1, Math.floor(t * FPS)));
    const step = findActive('default', frame);
    const sub  = findActive('Subtask', frame);
    const stepEl  = doc.getElementById('np-step');
    const skillEl = doc.getElementById('np-skill');
    const subEl   = doc.getElementById('np-subtask');
    const frEl    = doc.getElementById('np-frame');
    if (stepEl)  stepEl.textContent  = step ? step.instruction : '—';
    if (skillEl) skillEl.textContent = step ? (step.skill || '(none)') : '—';
    if (subEl)   subEl.textContent   = sub  ? sub.instruction  : '—';
    if (frEl)    frEl.textContent    = frame + ' / ' + (TOTAL - 1);
  }}
  function attach() {{
    const videos = Array.from(doc.querySelectorAll('video')).filter(v => !v.dataset.npWired);
    if (videos.length === 0) {{ setTimeout(attach, 150); return; }}
    for (const v of videos) {{
      v.dataset.npWired = '1';
      v.addEventListener('timeupdate',     () => update(v.currentTime));
      v.addEventListener('seeked',         () => update(v.currentTime));
      v.addEventListener('loadedmetadata', () => update(v.currentTime));
    }}
    update(0);
  }}
  attach();
}})();
</script>
"""
    components_html(sidecar, height=0)


def render_agibot_annotations(info: dict, episode_index: int, fps: float, n_frames: int) -> bool:
    """Render the four annotation levels that AgiBotWorld2026 hides inside info.json:
    high-level instruction (from `key_frame[ep]`), Subtask (from `instruction_segments`
    with track="Subtask"), Step (track="default"), and Atomic Skill (the `skill` field).
    Returns True if AgiBot-style annotations were found and rendered, else False so the
    caller can fall back to the generic task_index timeline."""
    if "instruction_segments" not in info or "key_frame" not in info:
        return False
    ep_key = str(episode_index)
    segments = info["instruction_segments"].get(ep_key, [])
    key_frames = info["key_frame"].get(ep_key, {})
    if not segments and not key_frames:
        return False

    # ---- 1) High-level instruction(s) from key_frame -----------------------------------
    high_level: list[tuple[str, str, int, int, str]] = []
    for view in ("dual", "single"):
        for kf in key_frames.get(view, []):
            detail = kf.get("frame_detail") or {}
            text = detail.get("comment") or kf.get("comment") or ""
            if not text.strip():
                continue
            high_level.append((view, kf.get("frame_type_name", ""), kf.get("start", 0), kf.get("end", 0), text))
    if high_level:
        st.markdown("**High-level instructions** (from `key_frame`)")
        for view, frame_type, start, end, text in high_level:
            st.markdown(f"- *`{view}` / {frame_type}*  frames `{start}`-`{end}`:  **{text}**")

    # ---- 2) Subtask Gantt from instruction_segments ------------------------------------
    if segments:
        segments_df = pd.DataFrame(segments)
        segments_df["start_s"] = segments_df["start_frame_index"] / fps
        segments_df["duration_s"] = (segments_df["end_frame_index"] - segments_df["start_frame_index"]) / fps
        subtasks = segments_df[segments_df["track"] == "Subtask"]
        if not subtasks.empty:
            st.markdown(f"**Subtask track** — {len(subtasks)} segment(s)")
            fig = px.bar(
                subtasks,
                x="duration_s",
                y=["Subtask"] * len(subtasks),
                base="start_s",
                orientation="h",
                color="instruction",
                hover_data=["skill", "start_frame_index", "end_frame_index"],
                labels={"duration_s": "seconds", "instruction": "instruction"},
            )
            fig.update_layout(height=160, yaxis_title="", xaxis_title="seconds", margin={"t": 20, "b": 20})
            st.plotly_chart(fig, use_container_width=True)

    # ---- 3) Live "now-playing" widget — placed last so it sits directly above the videos.
    if segments:
        render_now_playing_widget(segments, fps, n_frames)
    return True


def render_language_timeline(task_index: np.ndarray, tasks: dict, fps: float) -> None:
    segments = language_segments(task_index)
    if segments.empty:
        st.info("This dataset has no per-frame `task_index` column.")
        return
    segments["label"] = segments["task_index"].map(lambda i: tasks.get(i, f"<task_index {i}>"))
    segments["start_s"] = segments["start_frame"] / fps
    segments["end_s"] = (segments["end_frame"] + 1) / fps
    segments["duration_s"] = segments["end_s"] - segments["start_s"]

    if len(segments) == 1:
        # Single-label episode: a horizontal bar is wasteful. Just show a banner.
        only = segments.iloc[0]
        st.success(
            f"**Single label for entire episode**: “{only['label']}” "
            f"({only['duration_s']:.1f}s, {only['end_frame'] - only['start_frame'] + 1} frames)"
        )
        return

    fig = px.bar(
        segments,
        x="duration_s",
        y=[""] * len(segments),
        base="start_s",
        orientation="h",
        color="label",
        hover_data=["start_frame", "end_frame", "start_s", "end_s", "label"],
        title="Language label by time (seconds)",
    )
    fig.update_layout(height=180, yaxis_title="", xaxis_title="seconds")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        segments[["start_frame", "end_frame", "start_s", "end_s", "duration_s", "label"]],
        hide_index=True,
        use_container_width=True,
    )


def render_synced_videos(
    video_paths: dict,
    selected_keys: list[str],
    max_per_row: int = 3,
) -> None:
    """Render selected cameras with `st.video` (Streamlit's MediaFileManager serves the
    bytes) and inject a sidecar JS snippet that mirrors play/pause/seek/playback-rate
    across the resulting <video> elements in the parent document.

    Streamlit's static-file serving rejects symlinks for security, so we can't bypass
    MediaFileManager — instead we attach event listeners cross-frame via window.parent."""
    keys = [k for k in selected_keys if k in video_paths]
    if not keys:
        st.info("No cameras selected. Pick at least one from the sidebar.")
        return

    for row_start in range(0, len(keys), max_per_row):
        row = keys[row_start : row_start + max_per_row]
        cols = st.columns(len(row))
        for col, key in zip(cols, row, strict=True):
            with col:
                st.caption(_camera_label(key))
                path = video_paths[key]
                if not path.exists():
                    st.warning(f"missing: {path.name}")
                    continue
                if "depth" in key.lower():
                    st.caption(f"depth (`{path.stat().st_size / 1e6:.1f} MB`, not playable in browser)")
                else:
                    st.video(str(path))

    # Sidecar script — runs inside an iframe but reaches into window.parent.document to
    # attach sync handlers to the <video> elements Streamlit just rendered.
    #
    # Echo-loop prevention: each handler only acts on peers that are NOT already in the
    # target state (e.g. only call .play() on a peer that's currently paused). This makes
    # the propagation idempotent — when peer B's 'play' event fires after we triggered
    # it, B's handler checks the other peers, finds them already playing, and does
    # nothing. No flag, no debounce, no race conditions.
    sync_js = """
    <script>
    (function() {
      const SEEK_TOLERANCE_S = 0.15;
      const RATE_TOLERANCE = 0.001;
      function attach() {
        const doc = window.parent.document;
        const videos = Array.from(doc.querySelectorAll('video')).filter(v => !v.dataset.synced);
        if (videos.length === 0) { setTimeout(attach, 150); return; }
        for (const v of videos) {
          v.dataset.synced = '1';
          v.addEventListener('play', () => {
            for (const o of videos) {
              if (o !== v && o.paused) { o.play().catch(() => {}); }
            }
          });
          v.addEventListener('pause', () => {
            for (const o of videos) {
              if (o !== v && !o.paused) { o.pause(); }
            }
          });
          v.addEventListener('seeked', () => {
            for (const o of videos) {
              if (o !== v && Math.abs(o.currentTime - v.currentTime) > SEEK_TOLERANCE_S) {
                o.currentTime = v.currentTime;
              }
            }
          });
          v.addEventListener('ratechange', () => {
            for (const o of videos) {
              if (o !== v && Math.abs(o.playbackRate - v.playbackRate) > RATE_TOLERANCE) {
                o.playbackRate = v.playbackRate;
              }
            }
          });
        }
      }
      attach();
    })();
    </script>
    """
    components_html(sync_js, height=0)


@st.cache_data(show_spinner=True)
def clip_composite_episode(composite_path: str, start_s: float, end_s: float) -> str:
    """Cut [start_s, end_s] out of the packed composite into a standalone mp4 and return its path.

    v3 packs many episodes per composite file, so seeking with `start_time` alone leaves the player
    able to scrub and play into neighboring episodes. Cutting the episode's own window into a fresh
    file gives a player whose entire timeline is exactly this episode. We re-encode (rather than
    stream-copy with `-c copy`) so the clip starts frame-accurately at `start_s` regardless of where
    the nearest keyframe sits. Cached per (file, window) so repeat views and reruns reuse the encode."""
    duration = max(0.0, end_s - start_s)
    key = hashlib.md5(f"{composite_path}:{start_s:.3f}:{end_s:.3f}".encode()).hexdigest()[:16]
    out_path = Path(tempfile.gettempdir()) / "molmo_clips" / f"{key}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return str(out_path)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin",
        "-ss", f"{start_s:.6f}", "-i", composite_path, "-t", f"{duration:.6f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-an",
        "-movflags", "+faststart", str(out_path),
    ]  # fmt: skip
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg clip failed (rc={result.returncode}): {result.stderr.strip()}")
    return str(out_path)


def render_composite_video(composite_path: Path, start_s: float, end_s: float) -> None:
    """Play just this episode's slice of the tiled composite (top over left|right).

    Delegates to `clip_composite_episode`, which cuts the episode's own window into a fresh file so
    the player's scrubber spans exactly this trajectory."""
    if not composite_path.exists():
        st.warning(f"missing composite: {composite_path}")
        return
    st.caption(f"composite (top | left · right) — episode clip, {end_s - start_s:.1f}s")
    with _timed("clip composite episode"):
        clip_path = clip_composite_episode(str(composite_path), start_s, end_s)
    st.video(clip_path)


def render_state_action_plots(
    df: pd.DataFrame,
    groups: dict[str, list[str]],
    max_points: int = 500,
) -> None:
    """Render state/action/master_action line charts, one per column.

    `groups` is the output of `_discover_signal_columns`. Each column may be either a
    scalar (e.g. `actions.gripper.openness`) or a fixed-size list (e.g.
    `states.joint.position` of length 7); both shapes are handled here. Long episodes
    are stride-downsampled so each chart stays under `max_points` rows.
    """
    n_frames = len(df)
    stride = max(1, n_frames // max_points)
    frame_index = np.arange(n_frames)[::stride]

    for group_name, columns in groups.items():
        present = [c for c in columns if c in df.columns]
        if not present:
            continue
        st.markdown(f"#### {group_name}")
        for col_name in present:
            column_values = df[col_name].to_numpy()
            # Object dtype = per-cell array (fixed_size_list); numeric dtype = scalar. np.stack on the
            # object array materializes the (T, D) matrix without the per-row Python overhead of going
            # through pd.DataFrame(series.to_list()).
            if column_values.dtype == object:
                column_matrix = np.stack(column_values)
            else:
                column_matrix = column_values.reshape(column_values.shape[0], 1)
            sampled = column_matrix[::stride]
            col_dim = sampled.shape[1]
            chart_columns = [f"{col_name}[{i}]" for i in range(col_dim)] if col_dim > 1 else [col_name]
            chart_df = pd.DataFrame(sampled, index=frame_index, columns=chart_columns)
            chart_df.index.name = "frame_index"
            label = f"**{col_name}** — `({n_frames}, {column_matrix.shape[1]})` raw"
            if stride > 1:
                label += f"; downsampled stride={stride} → {len(chart_df)} points"
            st.markdown(label)
            st.line_chart(chart_df, height=220)


def render_annotations(annotations: dict | list, episode_index: int) -> None:
    """Render `meta/annotations.json` for an episode. The schema varies across LeRobot
    datasets, so we try a couple of common shapes and fall back to a raw JSON dump."""
    payload = None
    if isinstance(annotations, dict):
        payload = annotations.get(str(episode_index)) or annotations.get(episode_index)
    elif isinstance(annotations, list) and episode_index < len(annotations):
        payload = annotations[episode_index]
    if payload is None:
        st.info("annotations.json present but no entry for this episode")
        return
    st.json(payload, expanded=False)


# ----- main --------------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    st.set_page_config(page_title="LeRobot Trajectory Inspector", layout="wide")
    st.title("LeRobot Trajectory Inspector")
    if len(args.root) == 1:
        st.caption(f"Root: `{args.root[0]}`")
    else:
        st.caption("Roots: " + ", ".join(f"`{r}`" for r in args.root))

    roots = tuple(str(r) for r in args.root)
    dataset_choices = discover_datasets(roots)
    if not dataset_choices:
        roots_str = ", ".join(str(r) for r in args.root)
        st.error(f"No LeRobot datasets (directories with meta/info.json) found under {roots_str}")
        return

    # Sidebar — dataset and episode pickers
    with st.sidebar:
        st.header("Selection")
        # Prefix the root's basename when multiple roots are exposed, so labels stay
        # disambiguated without becoming absolute paths.
        multi_root = len(args.root) > 1

        def format_dataset_choice(choice: tuple[str, str]) -> str:
            root, relative_path = choice
            if multi_root:
                return f"[{Path(root).name}] {relative_path}"
            return relative_path

        chosen = st.selectbox("Dataset", dataset_choices, format_func=format_dataset_choice)
        dataset_root = Path(chosen[0]) / chosen[1]
        meta = load_meta(str(dataset_root))
        info = meta["info"]
        is_v3 = _is_v3(info)
        composite_key = _composite_key(dataset_root) if is_v3 else None

        st.header("Dataset metadata")
        st.markdown(f"**robot_type**: `{info.get('robot_type', '?')}`")
        st.markdown(f"**fps**: `{info['fps']}`")
        st.markdown(f"**episodes**: `{info['total_episodes']}`")
        st.markdown(f"**frames**: `{info['total_frames']:,}`")
        st.markdown(f"**duration**: `{info['total_frames'] / info['fps'] / 60:.1f} min`")
        # v3.0 info.json omits total_videos/total_chunks, so guard before reading them.
        if "total_videos" in info:
            st.markdown(f"**videos**: `{info['total_videos']}`")
        if "total_chunks" in info:
            st.markdown(f"**chunks**: `{info['total_chunks']}` x `{info['chunks_size']}` eps/chunk")
        if composite_key:
            st.markdown(f"**composite**: `{composite_key}`")
        st.markdown(f"**codebase_version**: `{info.get('codebase_version', '?')}`")

        tasks_source = "tasks.parquet" if is_v3 else "tasks.jsonl"
        with st.expander(f"{tasks_source} ({len(meta['tasks'])} labels)", expanded=False):
            for idx, label in sorted(meta["tasks"].items()):
                st.markdown(f"- `{idx}`: {label}")

        st.header("Episode")
        ep_options = [e["episode_index"] for e in meta["episodes"]]

        def episode_label(episode_index: int) -> str:
            length = next(e["length"] for e in meta["episodes"] if e["episode_index"] == episode_index)
            return f"ep {episode_index:06d}  ({length} frames)"

        episode_index = st.selectbox("Episode index", ep_options, format_func=episode_label)

        # Camera picker. Rendering all 7 AgiBot streams at once can hang the
        # browser, so only the explicitly-selected views are shown. v3 composite datasets have a
        # single tiled stream, so there is nothing to pick.
        selected_cameras: list[str] = []
        if not is_v3:
            st.header("Cameras")
            all_camera_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
            default_cameras = _default_cameras(all_camera_keys)
            selected_cameras = st.multiselect(
                "Show which camera views?",
                options=all_camera_keys,
                default=default_cameras,
                format_func=_camera_label,
            )

        st.header("Extras")
        show_state_action = st.checkbox(
            "Show state & action plots",
            value=False,
            help="Off by default — loading the full parquet to extract state/action arrays is the dominant cost on long episodes.",
        )
        show_raw_parquet = st.checkbox("Show raw parquet preview", value=False)

    # Main panel
    print(
        f"[timing] --- rerun: dataset={chosen!r} episode={episode_index} "
        f"cams={len(selected_cameras)} plots={show_state_action} raw={show_raw_parquet}",
        flush=True,
    )
    if is_v3 and composite_key is None:
        st.error(
            "This v3.0 dataset has no `videos/composite_*` directory. The inspector currently supports "
            "v3.0 datasets only in composite form (per-camera v3 streams are not wired up)."
        )
        return

    ep_record = next((e for e in meta["episodes"] if e["episode_index"] == episode_index), {})
    if is_v3:
        assert composite_key is not None
        paths = episode_paths_v3(dataset_root, info, ep_record, composite_key)
    else:
        paths = episode_paths(dataset_root, episode_index, info)
    n_frames = ep_record.get("length", 0)
    duration_s = n_frames / info["fps"]

    st.subheader(f"Episode {episode_index:06d}")
    cols = st.columns(4)
    cols[0].metric("Frames", f"{n_frames:,}")
    cols[1].metric("Duration", f"{duration_s:.1f} s")
    cols[2].metric("FPS", info["fps"])
    cols[3].metric("Cameras", "3 (composite)" if is_v3 else len(paths["videos"]))

    # Per-episode language labels. v3 carries a hand-annotated instruction (tasks_annotated.parquet)
    # plus the episode's `tasks` list; v2.1 carries the `tasks` list from episodes.jsonl.
    episode_instruction = meta.get("episode_instructions", {}).get(episode_index)
    if episode_instruction:
        st.markdown(f"**Annotated instruction**: {episode_instruction}")
    if ep_record.get("tasks") is not None and len(ep_record["tasks"]):
        st.markdown("**Episode-level language labels**:")
        for task in ep_record["tasks"]:
            st.markdown(f"- {task}")

    st.divider()

    # Language annotations: prefer AgiBot World's rich (4-level) annotations stored under
    # non-standard keys in info.json; fall back to the generic per-frame task_index
    # timeline if those keys are absent.
    st.markdown("### Language annotations")
    with _timed("render agibot annotations"):
        rendered = render_agibot_annotations(info, episode_index, info["fps"], n_frames)
    if not rendered:
        with _timed("load task_index column"):
            # v3 data files pack many episodes, so read only this episode's frames.
            if is_v3:
                task_index = load_episode_task_index_v3(str(paths["parquet"]), episode_index)
            else:
                task_index = load_task_index_column(str(paths["parquet"]))
        render_language_timeline(task_index, meta["tasks"], info["fps"])

    # Camera view(s). v3 composite = one tiled stream seeked to the episode window; v2.1 = the
    # selected per-camera streams, playback-synchronized.
    if is_v3:
        st.markdown("### Composite camera view")
        with _timed("render_composite_video"):
            render_composite_video(paths["composite_path"], paths["start_s"], paths["end_s"])
    else:
        st.markdown("### Camera views — *playback synchronized*")
        with _timed("render_synced_videos"):
            render_synced_videos(paths["videos"], selected_cameras)

    signal_groups = _discover_signal_columns(info["features"])

    # State / action plots — gated: this is the expensive parquet read.
    if show_state_action:
        st.markdown("### State & action over time")
        with _timed("load full parquet for state/action"):
            episode_df = (
                load_episode_df_v3(str(paths["parquet"]), episode_index)
                if is_v3
                else load_episode_parquet(str(paths["parquet"]))
            )
        with _timed("render state/action plots"):
            render_state_action_plots(episode_df, signal_groups)
    else:
        st.caption("State & action plots disabled. Toggle **Show state & action plots** in the sidebar to enable.")

    if meta["annotations"] is not None:
        st.markdown("### annotations.json (per-episode)")
        render_annotations(meta["annotations"], episode_index)

    # Raw parquet preview — also gated; reuses the full DataFrame if it's already loaded.
    if show_raw_parquet:
        with st.expander("Raw parquet (first 10 rows)", expanded=True):
            with _timed("load full parquet for raw preview"):
                episode_df = (
                    load_episode_df_v3(str(paths["parquet"]), episode_index)
                    if is_v3
                    else load_episode_parquet(str(paths["parquet"]))
                )
            signal_cols = [col for columns in signal_groups.values() for col in columns]
            preview_cols = [
                c
                for c in episode_df.columns
                if c in ("frame_index", "timestamp", "task_index", "index", "episode_index") or c in signal_cols
            ]
            st.dataframe(episode_df[preview_cols].head(10))

    with st.expander("Feature schema (from info.json)", expanded=False):
        for k, v in info["features"].items():
            st.markdown(f"**{k}** — `{v.get('dtype')}` `{v.get('shape')}`")


if __name__ == "__main__":
    main()
