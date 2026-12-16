"""Find cross-dataset snippet pairs with similar motion.

Compare mean-centered positions (metres) and gripper openings (fractions) in
the shared bimanual layout. Subtracting each window's mean makes the result
invariant to translation. Gripper motion can dominate small position changes.
Rotations are left out so that a disagreement in orientation can be inspected
on the matched pair.

Windows are resampled to a common length so datasets at different fps stay
comparable.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses

import numpy as np

import optimist_core.unified_state_action_spaces as _spaces

from . import data_access as _da

DEFAULT_MIN_MOTION_M = 0.01

# The "trusted" dimensions the match is computed over. Positions come first so the
# leading `_POSITION_FEATURE_COUNT` columns are the EEF positions (used for the
# motion filter that drops near-static clips).
_FEATURE_DIM_NAMES: tuple[str, ...] = (
    "left_eef_position",
    "right_eef_position",
    "left_gripper",
    "right_gripper",
)
_POSITION_FEATURE_NAMES: tuple[str, ...] = ("left_eef_position", "right_eef_position")
_POSITION_FEATURE_COUNT: int = sum(
    end - start for start, end in (_da.dim_ranges(_da.UNIFIED_STATE_SPEC)[n] for n in _POSITION_FEATURE_NAMES)
)


def feature_indices(spec: _spaces.StateActionSpaceSpec = _da.UNIFIED_STATE_SPEC) -> np.ndarray:
    """Flat indices of the position+gripper dimensions within the unified state vector."""
    ranges = _da.dim_ranges(spec)
    indices: list[int] = []
    for name in _FEATURE_DIM_NAMES:
        start, end = ranges[name]
        indices.extend(range(start, end))
    return np.asarray(indices, dtype=np.int64)


@dataclasses.dataclass(frozen=True)
class Snippet:
    """A fixed-length window within one episode."""

    ds_kind: _da.DatasetKind
    ep: _da.EpisodeRef
    start: int  # frame offset within the episode
    length: int  # in frames

    @property
    def repo_name(self) -> str:
        return self.ep.repo_name

    @property
    def frame_slice(self) -> slice:
        return slice(self.start, self.start + self.length)


@dataclasses.dataclass(frozen=True)
class MatchPair:
    a: Snippet
    b: Snippet
    distance: float


def _resample(window: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample `window [L, F]` to `[target_len, F]` along the time axis."""
    source_len = window.shape[0]
    if source_len == target_len:
        return window
    source_grid = np.linspace(0.0, 1.0, source_len)
    target_grid = np.linspace(0.0, 1.0, target_len)
    return np.stack(
        [np.interp(target_grid, source_grid, window[:, j]) for j in range(window.shape[1])],
        axis=1,
    )


def _window_motion(window: np.ndarray) -> float:
    """How much the EEF positions move across the window, in metres.

    Per-axis peak-to-peak range over time, averaged across the position dims (the
    leading `_POSITION_FEATURE_COUNT` columns). Frame-count-invariant, and ~0 for a
    static arm — so a threshold on it drops near-still clips, which otherwise look
    maximally "similar" once mean-centered (both collapse to ~0).
    """
    positions = window[:, :_POSITION_FEATURE_COUNT]
    return float(np.mean(np.ptp(positions, axis=0)))


def _build_snippet_features(
    accessor: _da.DatasetAccessor,
    episodes: Sequence[_da.EpisodeRef],
    *,
    snippet_seconds: float,
    stride_seconds: float,
    common_len: int,
    feature_idx: np.ndarray,
    min_motion: float,
) -> tuple[np.ndarray, list[Snippet]]:
    """Return `(features [N, common_len*F], snippets)` for windows with enough motion."""
    feature_rows: list[np.ndarray] = []
    snippets: list[Snippet] = []
    for ep in episodes:
        features = accessor.unified_state(ep)[:, feature_idx]  # [T, F]
        num_frames = features.shape[0]
        window_frames = max(2, round(snippet_seconds * ep.fps))
        stride_frames = max(1, round(stride_seconds * ep.fps))

        if num_frames < window_frames:
            window_starts = [0]
            window_len = num_frames
        else:
            window_starts = list(range(0, num_frames - window_frames + 1, stride_frames))
            window_len = window_frames

        for start in window_starts:
            window = features[start : start + window_len]
            if _window_motion(window) < min_motion:
                continue  # near-static clip — skip so it can't dominate the match
            centered = window - window.mean(axis=0, keepdims=True)
            resampled = _resample(centered, common_len)
            feature_rows.append(resampled.reshape(common_len * resampled.shape[1]))
            snippets.append(Snippet(ds_kind=accessor.ds_kind, ep=ep, start=start, length=window_len))

    if not feature_rows:
        return np.zeros((0, common_len * len(feature_idx)), dtype=np.float32), []
    return np.stack(feature_rows).astype(np.float32), snippets


def _pairwise_distances(features_a: np.ndarray, features_b: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix `[Na, Nb]` via the `||a||^2 + ||b||^2 - 2a·b` identity."""
    sq_a = np.sum(features_a**2, axis=1)[:, None]
    sq_b = np.sum(features_b**2, axis=1)[None, :]
    cross = features_a @ features_b.T
    return np.sqrt(np.clip(sq_a + sq_b - 2.0 * cross, 0.0, None))


def _task_key(repo_name: str) -> str:
    """Logical task represented by a repository/spec name."""
    parts = repo_name.split("/")
    for index, part in enumerate(parts):
        if part.startswith("task_"):
            return "/".join(parts[: index + 1])
    return repo_name


def _task_diverse_pairs(pairs: Sequence[MatchPair], top_k: int) -> list[MatchPair]:
    """Select close matches while balancing task reuse on both sides.

    Repeated demonstrations of one task can otherwise occupy the entire global nearest-neighbor
    list. At each step, prefer the candidate whose two logical tasks have appeared least often;
    distance breaks ties. This remains useful when one side is a single-repository dataset: its
    common task count is shared by every candidate, so the other side is still diversified.
    """
    remaining = sorted(pairs, key=lambda pair: pair.distance)
    selected: list[MatchPair] = []
    task_counts_a: dict[str, int] = {}
    task_counts_b: dict[str, int] = {}
    while remaining and len(selected) < top_k:
        best_index = min(
            range(len(remaining)),
            key=lambda index: (
                task_counts_a.get(_task_key(remaining[index].a.ep.repo_name), 0)
                + task_counts_b.get(_task_key(remaining[index].b.ep.repo_name), 0),
                max(
                    task_counts_a.get(_task_key(remaining[index].a.ep.repo_name), 0),
                    task_counts_b.get(_task_key(remaining[index].b.ep.repo_name), 0),
                ),
                remaining[index].distance,
            ),
        )
        pair = remaining.pop(best_index)
        selected.append(pair)
        task_a = _task_key(pair.a.ep.repo_name)
        task_b = _task_key(pair.b.ep.repo_name)
        task_counts_a[task_a] = task_counts_a.get(task_a, 0) + 1
        task_counts_b[task_b] = task_counts_b.get(task_b, 0) + 1
    return selected


def match(
    accessor_a: _da.DatasetAccessor,
    episodes_a: Sequence[_da.EpisodeRef],
    accessor_b: _da.DatasetAccessor,
    episodes_b: Sequence[_da.EpisodeRef],
    *,
    snippet_seconds: float,
    stride_seconds: float | None = None,
    top_k: int = 20,
    common_len: int = 32,
    min_motion: float = DEFAULT_MIN_MOTION_M,
) -> list[MatchPair]:
    """Rank similar A-vs-B snippets, diverse by task and deduped by episode pair.

    `min_motion` (mean peak-to-peak EEF range in metres) drops near-static
    windows, which otherwise dominate the ranking (two still clips are trivially
    "identical" once mean-centered). Deduping by `(episode_a, episode_b)` removes
    overlapping windows of one episode pair; the final selection also balances logical
    tasks on both sides so repeated demonstrations of one task cannot fill the list.
    """
    stride_seconds = snippet_seconds if stride_seconds is None else stride_seconds
    feature_idx = feature_indices()

    features_a, snippets_a = _build_snippet_features(
        accessor_a,
        episodes_a,
        snippet_seconds=snippet_seconds,
        stride_seconds=stride_seconds,
        common_len=common_len,
        feature_idx=feature_idx,
        min_motion=min_motion,
    )
    features_b, snippets_b = _build_snippet_features(
        accessor_b,
        episodes_b,
        snippet_seconds=snippet_seconds,
        stride_seconds=stride_seconds,
        common_len=common_len,
        feature_idx=feature_idx,
        min_motion=min_motion,
    )
    if not snippets_a or not snippets_b:
        return []

    distances = _pairwise_distances(features_a, features_b)

    # Keep the best (lowest-distance) window pair per (episode_a, episode_b).
    best_by_episode_pair: dict[tuple[int, int, int, int], MatchPair] = {}
    for ia, snippet_a in enumerate(snippets_a):
        for ib, snippet_b in enumerate(snippets_b):
            key = (snippet_a.ep.ds_idx, snippet_a.ep.episode_idx, snippet_b.ep.ds_idx, snippet_b.ep.episode_idx)
            distance = float(distances[ia, ib])
            existing = best_by_episode_pair.get(key)
            if existing is None or distance < existing.distance:
                best_by_episode_pair[key] = MatchPair(a=snippet_a, b=snippet_b, distance=distance)

    return _task_diverse_pairs(list(best_by_episode_pair.values()), top_k)
