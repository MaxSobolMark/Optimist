"""UMI-style relative proprio features of the unified 16D state and the frozen statistics that scale them.

The joint video model's experts read their proprio as poses relative to other poses (so the result does not depend on
the base frame), laid out by a `StateHistoryLayout`. `expert_umi_proprio_features` computes them,
`expert_umi_proprio_scaling` and `scale_expert_umi_proprio_features` map them to roughly `[-1, 1]` with statistics
frozen over the training data, and `write_expert_umi_proprio_statistics` / `load_expert_umi_proprio_statistics`
write and read those statistics (one file version per layout variant, validated on every load).
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import json
from typing import Any, NamedTuple

from etils import epath
import jax
import jax.numpy as jnp
import numpy as np

from optimist.video_prediction.joint import config as _config
from optimist_core import array_typing as at
from optimist_core import normalize as _normalize
import optimist_core.download as _download

# A feature dimension that is nearly constant in the statistics still gets a bounded scale, so a tiny spread never
# amplifies noise into the clip range.
_EXPERT_UMI_PROPRIO_SCALE_FLOOR = 1e-3
_EXPERT_UMI_PROPRIO_CLIP = 3.0


def rotation_matrices_from_unit_quaternions(
    quaternions_xyzw: at.Float[at.Array, "*b 4"],
) -> at.Float[at.Array, "*b 3 3"]:
    """Rotation matrices of unit xyzw quaternions (the SciPy and ROS component order)."""
    x, y, z, w = (quaternions_xyzw[..., component] for component in range(4))
    return jnp.stack(
        [
            jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
            jnp.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
            jnp.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


def _umi_relative_pose(
    frame_position: at.Float[at.Array, "*b 3"],
    frame_rotation: at.Float[at.Array, "*b 3 3"],
    other_position: at.Float[at.Array, "*b 3"],
    other_rotation: at.Float[at.Array, "*b 3 3"],
) -> at.Float[at.Array, "*b 9"]:
    """The pose of one frame expressed in another: `[R_A^T (p_B - p_A), rot6d(R_A^T R_B)]` for `A=frame, B=other`.

    `rot6d` is the first two columns of the relative rotation, laid out `(m00, m10, m20, m01, m11, m21)`.
    """
    precision = jax.lax.Precision.HIGHEST
    position = jnp.einsum("...ji,...j->...i", frame_rotation, other_position - frame_position, precision=precision)
    rotation = jnp.einsum("...ji,...jk->...ik", frame_rotation, other_rotation, precision=precision)
    return jnp.concatenate([position, rotation[..., :, 0], rotation[..., :, 1]], axis=-1)


def expert_umi_proprio_features(
    state: at.Float[at.ArrayLike, "*b 16"], state_history: at.Float[at.ArrayLike, "*b lags 16"]
) -> tuple[at.Float[at.Array, "*b 20"], at.Float[at.Array, "*b lags 38"]]:
    """UMI-style relative proprio of the unified 16D state and its history, in float32.

    Every feature is a pose relative to another pose, so the result does not depend on the base frame. Returns
    `(current, rows)` for `L` history rows, `rows[..., j, :]` those of the state `state_history[..., j, :]`, whatever
    lag that is: the rows come out in the order the history was given. `StateHistoryLayout.row_features` and `flatten`
    lay them out as a feature vector.

    - `current` holds 20 values: `[0:2]` the two gripper openings; `[2:11]` the right gripper in the left one's frame;
      `[11:20]` the left in the right's.
    - Each row holds 38 values: the past left pose in the current left frame, the past right pose in the current
      right frame, the right then the left past pose in each other's frame at that past instant, and the past
      grippers.

    Quaternions are used as delivered (xyzw, assumed unit). Every contraction runs at the highest precision so
    that near-identical poses stay distinguishable in float32 on accelerators.
    """
    state = jnp.asarray(state, dtype=jnp.float32)
    state_history = jnp.asarray(state_history, dtype=jnp.float32)
    if state.ndim < 1 or state.shape[-1] != _config.UNIFIED_STATE_DIM:
        raise ValueError(f"state must end in the unified {_config.UNIFIED_STATE_DIM}D state, got shape {state.shape}.")
    if (
        state_history.ndim != state.ndim + 1
        or state_history.shape[-1] != _config.UNIFIED_STATE_DIM
        or state_history.shape[:-2] != state.shape[:-1]
    ):
        raise ValueError(
            f"state_history must have shape (*{state.shape[:-1]}, lags, {_config.UNIFIED_STATE_DIM}) for state shape "
            f"{state.shape}, got {state_history.shape}."
        )
    batch_shape = state.shape[:-1]
    num_lags = state_history.shape[-2]

    def arm_frames(
        states: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return (
            states[..., _config.UNIFIED_STATE_LEFT_POSITION_SLICE],
            rotation_matrices_from_unit_quaternions(states[..., _config.UNIFIED_STATE_LEFT_ORIENTATION_SLICE]),
            states[..., _config.UNIFIED_STATE_RIGHT_POSITION_SLICE],
            rotation_matrices_from_unit_quaternions(states[..., _config.UNIFIED_STATE_RIGHT_ORIENTATION_SLICE]),
            states[..., _config.UNIFIED_STATE_GRIPPER_SLICE],
        )

    left_position, left_rotation, right_position, right_rotation, grippers = arm_frames(state)
    current = jnp.concatenate(
        [
            grippers,
            _umi_relative_pose(left_position, left_rotation, right_position, right_rotation),
            _umi_relative_pose(right_position, right_rotation, left_position, left_rotation),
        ],
        axis=-1,
    )

    def over_lags(current_value: jnp.ndarray) -> jnp.ndarray:
        expanded = jnp.expand_dims(current_value, axis=len(batch_shape))
        return jnp.broadcast_to(expanded, (*batch_shape, num_lags, *current_value.shape[len(batch_shape) :]))

    past_left_position, past_left_rotation, past_right_position, past_right_rotation, past_grippers = arm_frames(
        state_history
    )
    history = jnp.concatenate(
        [
            _umi_relative_pose(
                over_lags(left_position), over_lags(left_rotation), past_left_position, past_left_rotation
            ),
            _umi_relative_pose(
                over_lags(right_position), over_lags(right_rotation), past_right_position, past_right_rotation
            ),
            _umi_relative_pose(past_left_position, past_left_rotation, past_right_position, past_right_rotation),
            _umi_relative_pose(past_right_position, past_right_rotation, past_left_position, past_left_rotation),
            past_grippers,
        ],
        axis=-1,
    )
    return current, history


def flat_expert_umi_proprio_features(
    state: at.Float[at.ArrayLike, "*b 16"],
    state_history: at.Float[at.ArrayLike, "*b lags 16"],
    layout: _config.StateHistoryLayout,
) -> at.Float[at.Array, "*b umi_proprio_dim"]:
    """`expert_umi_proprio_features` laid out as the flat vector the frozen statistics describe.

    `state_history` holds its rows in `layout`'s row order. A "chronological_own_motion" layout keeps only the columns
    of each row that `StateHistoryLayout.row_features` selects.
    """
    current, rows = expert_umi_proprio_features(state, state_history)
    return layout.flatten(current, layout.row_features(rows))


def expert_umi_proprio_scaling(
    q01: np.ndarray, q99: np.ndarray, layout: _config.StateHistoryLayout
) -> tuple[np.ndarray, np.ndarray]:
    """The `(center, scale)` float32 vectors that map UMI proprio features to roughly `[-1, 1]`, per column of `layout`.

    The scale is half the 1st-to-99th percentile range, floored. The center is the range midpoint
    (`normalize.quantile_midpoint_scaling`, in float64 and cast to float32 once at the end), except under the
    "legacy_by_lag" variant on each row's two own-history blocks (an arm's past pose in its current frame), which
    center on "no motion" (position zero, identity rotation): there the midpoint of a skewed distribution would turn a
    static history into a nonzero input. The chronological variants, "chronological" and "chronological_own_motion",
    center every column on its midpoint.
    """
    feature_dim = layout.feature_dim
    q01 = np.asarray(q01)
    q99 = np.asarray(q99)
    if q01.shape != (feature_dim,) or q99.shape != (feature_dim,):
        raise ValueError(
            f"q01 and q99 must have shape ({feature_dim},) for {layout.num_rows} lags, got {q01.shape} and {q99.shape}."
        )
    center, scale = _normalize.quantile_midpoint_scaling(q01, q99, _EXPERT_UMI_PROPRIO_SCALE_FLOOR)
    if layout.is_legacy:
        identity_pose = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        for own_motion_slice in layout.own_motion_slices():
            center[own_motion_slice] = identity_pose
    return center.astype(np.float32), scale.astype(np.float32)


def scale_expert_umi_proprio_features(
    features: at.Float[at.ArrayLike, "*b d"], center: np.ndarray, scale: np.ndarray
) -> at.Float[at.Array, "*b d"]:
    """`clip((features - center) / scale, -3, 3)` in float32; zero is the center, where dropped history features sit."""
    features = jnp.asarray(features, dtype=jnp.float32)
    if features.shape[-1] != center.shape[0] or center.shape != scale.shape:
        raise ValueError(
            f"features of shape {features.shape} do not match center {center.shape} and scale {scale.shape}."
        )
    scaled = (features - jnp.asarray(center, dtype=jnp.float32)) / jnp.asarray(scale, dtype=jnp.float32)
    return jnp.clip(scaled, -_EXPERT_UMI_PROPRIO_CLIP, _EXPERT_UMI_PROPRIO_CLIP)


@dataclasses.dataclass(frozen=True)
class ExpertUmiProprioStatistics:
    """Frozen statistics of the UMI proprio features over the training data, the input of the scaling.

    The columns follow `layout`. A chronological file ("chronological" or "chronological_own_motion") also holds
    `valid_counts`, how many rows each column pooled once the history rows before an episode start were left out; a
    "legacy_by_lag" file has none.
    """

    q01: np.ndarray
    q99: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    layout: _config.StateHistoryLayout
    catalog_id: str
    norm_stats_path: str
    valid_counts: np.ndarray | None = None


class ExpertUmiProprioProvenance(NamedTuple):
    """The data selection and state normalization a run's UMI proprio statistics must have been frozen under.

    `catalog_id` is the id of the rolling-fragment catalog whose starts the statistics pool, and `norm_stats_path` the
    ordinary state statistics that normalized the features first: the two values `write_expert_umi_proprio_statistics`
    records in the file.
    """

    catalog_id: str
    norm_stats_path: str


_EXPERT_UMI_PROPRIO_STATISTICS_CACHE: dict[tuple[str, str, tuple[float, ...]], ExpertUmiProprioStatistics] = {}
_EXPERT_UMI_PROPRIO_STATISTICS_BASE_KEYS = frozenset(
    {
        "version",
        "layout",
        "state_dim",
        "lag_seconds",
        "feature_dim",
        "q01",
        "q99",
        "mean",
        "std",
        "samples_per_source",
        "catalog_id",
        "norm_stats_path",
    }
)
_EXPERT_UMI_PROPRIO_CHRONOLOGICAL_KEYS = frozenset({"row_order", "padded_lags", "valid_counts"})
# The own-motion file also states the widths of its two tokens, which only it has to say: every other variant's
# widths follow from its version.
_EXPERT_UMI_PROPRIO_OWN_MOTION_KEYS = frozenset({"current_dim", "lag_dim"})
# Each variant reads its own statistics file version, so a file frozen for one cannot scale the other's columns. These
# versions number the statistics files only; the state-history data contract (`StateHistoryLayout.data_contract`) has
# its own.
_EXPERT_UMI_PROPRIO_STATISTICS_FORMATS: dict[str, tuple[int, str]] = {
    "legacy_by_lag": (1, "umi_option_a_v1"),
    "chronological": (2, "umi_option_a_chronological_v1"),
    "chronological_own_motion": (3, "umi_own_motion_chronological_v1"),
}
_EXPERT_UMI_PROPRIO_MIN_VALID_COUNT = 2


def _validated_valid_counts(valid_counts: Any, layout: _config.StateHistoryLayout, source: str) -> np.ndarray:
    counts = np.asarray(valid_counts)
    if counts.shape != (layout.feature_dim,) or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError(
            f"UMI proprio valid_counts {source} must be {layout.feature_dim} integers, got {counts.shape}."
        )
    if np.any(counts < _EXPERT_UMI_PROPRIO_MIN_VALID_COUNT):
        raise ValueError(
            f"UMI proprio valid_counts {source} must be at least {_EXPERT_UMI_PROPRIO_MIN_VALID_COUNT} in every "
            f"column, got a minimum of {counts.min()}."
        )
    return counts


def write_expert_umi_proprio_statistics(
    path: str,
    *,
    norm_stats: _normalize.NormStats,
    layout: _config.StateHistoryLayout,
    samples_per_source: Mapping[tuple[int, ...], int],
    catalog_id: str,
    norm_stats_path: str,
    valid_counts: np.ndarray | None = None,
) -> None:
    """Write the UMI proprio statistics JSON, once, in the file version of `layout`'s variant.

    `norm_stats` holds the feature statistics (`mean`, `std`, `q01`, `q99`) in `layout`'s column order;
    `samples_per_source` how many samples of each source they pool; `catalog_id` and `norm_stats_path` record the data
    selection and the state normalization the features were computed under. A chronological file ("chronological" or
    "chronological_own_motion") also records `valid_counts`, how many rows each column pooled once the history rows
    before an episode start were left out, and a "legacy_by_lag" file takes none. A "chronological_own_motion" file
    states the widths of its current and lag tokens as well. An existing file raises: a new freeze needs a new path,
    i.e. a config change, so a run's scaling can never change under it.
    """
    feature_dim = layout.feature_dim
    if norm_stats.q01 is None or norm_stats.q99 is None:
        raise ValueError("The UMI proprio statistics need quantiles: norm_stats.q01 and norm_stats.q99 are required.")
    arrays = {name: np.asarray(getattr(norm_stats, name), dtype=np.float32) for name in ("q01", "q99", "mean", "std")}
    for name, values in arrays.items():
        if values.shape != (feature_dim,):
            raise ValueError(f"UMI proprio statistic {name} must have shape ({feature_dim},), got {values.shape}.")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"UMI proprio statistic {name} has non-finite values.")
    if not catalog_id or not norm_stats_path:
        raise ValueError("catalog_id and norm_stats_path must be non-empty.")
    if not samples_per_source or any(count < 0 for count in samples_per_source.values()):
        raise ValueError(
            f"samples_per_source must be non-empty with non-negative counts, got {dict(samples_per_source)}."
        )
    if layout.is_legacy and valid_counts is not None:
        raise ValueError("A legacy_by_lag statistics file records no valid_counts.")
    if not layout.is_legacy and valid_counts is None:
        raise ValueError("A chronological statistics file records valid_counts, which were not given.")
    destination = epath.Path(path)
    if destination.exists():
        raise FileExistsError(f"UMI proprio statistics already exist at {path}; a new freeze needs a new path.")
    version, layout_name = _EXPERT_UMI_PROPRIO_STATISTICS_FORMATS[layout.variant]
    chronological_fields: dict[str, Any] = {}
    if valid_counts is not None:
        chronological_fields = {
            "row_order": layout.row_order,
            "padded_lags": "excluded",
            "valid_counts": _validated_valid_counts(valid_counts, layout, "to write").tolist(),
        }
    own_motion_fields: dict[str, Any] = {}
    if layout.is_own_motion:
        own_motion_fields = {"current_dim": _config.EXPERT_UMI_PROPRIO_CURRENT_DIM, "lag_dim": layout.lag_dim}
    payload = {
        "version": version,
        "layout": layout_name,
        "state_dim": _config.UNIFIED_STATE_DIM,
        "lag_seconds": [float(lag) for lag in layout.lag_seconds],
        "feature_dim": feature_dim,
        **own_motion_fields,
        **chronological_fields,
        **{name: values.tolist() for name, values in arrays.items()},
        "samples_per_source": [
            {"source_id": [int(index) for index in source_id], "num_samples": int(samples_per_source[source_id])}
            for source_id in sorted(samples_per_source)
        ],
        "catalog_id": catalog_id,
        "norm_stats_path": norm_stats_path,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2))


def load_expert_umi_proprio_statistics(
    path: str, *, layout: _config.StateHistoryLayout, expected_provenance: ExpertUmiProprioProvenance | None = None
) -> ExpertUmiProprioStatistics:
    """Load and validate the frozen UMI proprio statistics for a model whose state history has `layout`.

    A "legacy_by_lag" layout reads only version-1 files, a "chronological" one only version-2 files and a
    "chronological_own_motion" one only version-3 files, each of its own layout name. The cache is keyed by the
    layout's variant and row lags as well as the path, so loading one path under two layouts validates it against
    each.

    With `expected_provenance`, the file must also record that catalog id and normalization statistics path, so a
    well-formed file frozen over other data cannot scale a run it does not describe. Cached statistics are checked
    again, as they are against the layout.
    """
    statistics = _load_validated_expert_umi_proprio_statistics(path, layout)
    if expected_provenance is not None:
        for name, expected_value in expected_provenance._asdict().items():
            recorded_value = getattr(statistics, name)
            if recorded_value != expected_value:
                raise ValueError(
                    f"UMI proprio statistics at {path} were frozen with {name}={recorded_value!r}, but this run "
                    f"needs {name}={expected_value!r}: freeze them again, at a new scaling path, over this run's "
                    "catalog and state statistics."
                )
    return statistics


def _load_validated_expert_umi_proprio_statistics(
    path: str, layout: _config.StateHistoryLayout
) -> ExpertUmiProprioStatistics:
    cache_key = (path, layout.variant, layout.row_lags)
    if cache_key in _EXPERT_UMI_PROPRIO_STATISTICS_CACHE:
        return _validated_statistics(_EXPERT_UMI_PROPRIO_STATISTICS_CACHE[cache_key], layout, path)
    with open(_download.maybe_download(path)) as statistics_file:
        payload = json.load(statistics_file)
    version, layout_name = _EXPERT_UMI_PROPRIO_STATISTICS_FORMATS[layout.variant]
    for key, expected_value in (("version", version), ("layout", layout_name)):
        if payload.get(key) != expected_value:
            raise ValueError(
                f"UMI proprio statistics at {path} have {key}={payload.get(key)!r}, but the {layout.variant} "
                f"variant reads {key}={expected_value!r}."
            )
    expected_keys = _EXPERT_UMI_PROPRIO_STATISTICS_BASE_KEYS
    if not layout.is_legacy:
        expected_keys = expected_keys | _EXPERT_UMI_PROPRIO_CHRONOLOGICAL_KEYS
    if layout.is_own_motion:
        expected_keys = expected_keys | _EXPERT_UMI_PROPRIO_OWN_MOTION_KEYS
    if set(payload) != expected_keys:
        raise ValueError(
            f"UMI proprio statistics at {path} have keys {sorted(payload)}, expected {sorted(expected_keys)}."
        )
    feature_dim = layout.feature_dim
    expected = {
        "state_dim": _config.UNIFIED_STATE_DIM,
        "lag_seconds": list(layout.lag_seconds),
        "feature_dim": feature_dim,
    }
    if not layout.is_legacy:
        expected = {**expected, "row_order": layout.row_order, "padded_lags": "excluded"}
    if layout.is_own_motion:
        expected = {**expected, "current_dim": _config.EXPERT_UMI_PROPRIO_CURRENT_DIM, "lag_dim": layout.lag_dim}
    for key, expected_value in expected.items():
        if payload.get(key) != expected_value:
            raise ValueError(
                f"UMI proprio statistics at {path} have {key}={payload.get(key)!r}, expected {expected_value!r}."
            )
    arrays = {name: np.asarray(payload.get(name), dtype=np.float32) for name in ("q01", "q99", "mean", "std")}
    valid_counts = None if layout.is_legacy else np.asarray(payload["valid_counts"])
    statistics = _validated_statistics(
        ExpertUmiProprioStatistics(
            **arrays,
            layout=layout,
            catalog_id=payload["catalog_id"],
            norm_stats_path=payload["norm_stats_path"],
            valid_counts=valid_counts,
        ),
        layout,
        path,
    )
    for values in (*arrays.values(), valid_counts):
        if values is not None:
            values.setflags(write=False)
    _EXPERT_UMI_PROPRIO_STATISTICS_CACHE[cache_key] = statistics
    return statistics


def _validated_statistics(
    statistics: ExpertUmiProprioStatistics, layout: _config.StateHistoryLayout, path: str
) -> ExpertUmiProprioStatistics:
    """`statistics` if they are a consistent, read-only set for `layout`, else the first inconsistency raises.

    A freshly read file and a cached copy go through the same check, so a cache hit cannot return statistics that
    were changed after loading or that belong to another layout, and the arrays handed out cannot be written to.
    """
    if statistics.layout != layout:
        raise ValueError(f"UMI proprio statistics of {statistics.layout} were asked for under {layout}.")
    feature_dim = layout.feature_dim
    for name in ("q01", "q99", "mean", "std"):
        values = getattr(statistics, name)
        if values.shape != (feature_dim,) or not np.all(np.isfinite(values)):
            raise ValueError(f"UMI proprio statistic {name} at {path} must be {feature_dim} finite values.")
    if np.any(statistics.q99 < statistics.q01):
        raise ValueError(f"UMI proprio statistics at {path} have q99 below q01.")
    if layout.is_legacy:
        if statistics.valid_counts is not None:
            raise ValueError(f"A legacy_by_lag layout reads no valid_counts, but those at {path} hold some.")
    else:
        _validated_valid_counts(statistics.valid_counts, layout, f"at {path}")
    return statistics
