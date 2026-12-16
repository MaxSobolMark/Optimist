"""Independent numpy references of the expert UMI proprio features and their scaling, and the statistics files they
scale by, shared by the tests of the joint model and of the LTX backbones."""

import json

import numpy as np

UMI_IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


# Unit xyzw quaternions whose rotation matrices hold only 0 and +-1. A pose built from them and from positions on a
# 1/16 grid has relative poses that float32 holds without rounding, whatever the order of the contractions.
_EXACT_QUATERNIONS = np.array(
    [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5, 0.5],
    ]
)


def exact_umi_states(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Unified 16D float32 states whose UMI features are exact in float32 (see `_EXACT_QUATERNIONS`)."""
    num_quaternions = len(_EXACT_QUATERNIONS)
    return np.concatenate(
        [
            rng.integers(-24, 25, size=(*shape, 3)) / 16.0,
            rng.integers(-24, 25, size=(*shape, 3)) / 16.0,
            _EXACT_QUATERNIONS[rng.integers(0, num_quaternions, size=shape)],
            _EXACT_QUATERNIONS[rng.integers(0, num_quaternions, size=shape)],
            rng.integers(0, 17, size=(*shape, 2)) / 16.0,
        ],
        axis=-1,
    ).astype(np.float32)


def umi_rotation_matrix_reference(quaternion_xyzw: np.ndarray) -> np.ndarray:
    """The matrices `I + 2 w K + 2 K K` of unit xyzw quaternions, K being the cross-product matrix of `(x, y, z)`."""
    x, y, z, w = (quaternion_xyzw[..., component] for component in range(4))
    zeros = np.zeros_like(x)
    cross_product_matrix = np.stack(
        [
            np.stack([zeros, -z, y], axis=-1),
            np.stack([z, zeros, -x], axis=-1),
            np.stack([-y, x, zeros], axis=-1),
        ],
        axis=-2,
    )
    identity = np.broadcast_to(np.eye(3), cross_product_matrix.shape)
    squared = cross_product_matrix @ cross_product_matrix
    return identity + 2.0 * w[..., None, None] * cross_product_matrix + 2.0 * squared


def umi_relative_pose_reference(
    frame_position: np.ndarray, frame_rotation: np.ndarray, other_position: np.ndarray, other_rotation: np.ndarray
) -> np.ndarray:
    """`[R_A^T (p_B - p_A), first column of R_A^T R_B, second column of it]` for A the frame and B the other pose."""
    frame_rotation_transpose = np.swapaxes(frame_rotation, -1, -2)
    position = (frame_rotation_transpose @ (other_position - frame_position)[..., None])[..., 0]
    rotation = frame_rotation_transpose @ other_rotation
    return np.concatenate([position, rotation[..., :, 0], rotation[..., :, 1]], axis=-1)


def umi_features_reference(state: np.ndarray, state_history: np.ndarray) -> np.ndarray:
    """The UMI proprio features of `[rows, 16]` states and `[rows, lags, 16]` histories, in float64.

    The result is `[rows, 20 + 38 * lags]`: both grippers, the right gripper in the left one's frame and the left in
    the right's, then per lag (most recent first) the past left and right poses in the current arm frames, the right
    and left past poses in each other's frame at that instant, and the past grippers.
    """
    state = np.asarray(state, dtype=np.float64)
    state_history = np.asarray(state_history, dtype=np.float64)
    num_rows, num_lags = state_history.shape[:2]

    def arms(states: np.ndarray):
        return (
            states[..., 0:3],
            umi_rotation_matrix_reference(states[..., 6:10]),
            states[..., 3:6],
            umi_rotation_matrix_reference(states[..., 10:14]),
            states[..., 14:16],
        )

    def over_lags(array: np.ndarray) -> np.ndarray:
        return np.repeat(array[:, None], num_lags, axis=1)

    left_position, left_rotation, right_position, right_rotation, grippers = arms(state)
    current = np.concatenate(
        [
            grippers,
            umi_relative_pose_reference(left_position, left_rotation, right_position, right_rotation),
            umi_relative_pose_reference(right_position, right_rotation, left_position, left_rotation),
        ],
        axis=-1,
    )
    past_left_position, past_left_rotation, past_right_position, past_right_rotation, past_grippers = arms(
        state_history
    )
    history = np.concatenate(
        [
            umi_relative_pose_reference(
                over_lags(left_position), over_lags(left_rotation), past_left_position, past_left_rotation
            ),
            umi_relative_pose_reference(
                over_lags(right_position), over_lags(right_rotation), past_right_position, past_right_rotation
            ),
            umi_relative_pose_reference(
                past_left_position, past_left_rotation, past_right_position, past_right_rotation
            ),
            umi_relative_pose_reference(
                past_right_position, past_right_rotation, past_left_position, past_left_rotation
            ),
            past_grippers,
        ],
        axis=-1,
    )
    return np.concatenate([current, history.reshape(num_rows, num_lags * 38)], axis=-1)


def umi_scaling_float64(q01: np.ndarray, q99: np.ndarray, num_lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Center and scale of the frozen statistics before their cast: the range midpoint and the half range floored at
    1e-3, in float64, with each lag's two own-history blocks centered on no motion."""
    q01 = np.asarray(q01, dtype=np.float64)
    q99 = np.asarray(q99, dtype=np.float64)
    scale = np.maximum((q99 - q01) / 2.0, 1e-3)
    center = (q01 + q99) / 2.0
    for lag in range(num_lags):
        start = 20 + 38 * lag
        center[start : start + 9] = UMI_IDENTITY_POSE
        center[start + 9 : start + 18] = UMI_IDENTITY_POSE
    return center, scale


def umi_scaling_reference(q01: np.ndarray, q99: np.ndarray, num_lags: int) -> tuple[np.ndarray, np.ndarray]:
    """`umi_scaling_float64` cast once to float32, which is the precision the features are scaled in."""
    center, scale = umi_scaling_float64(q01, q99, num_lags)
    return center.astype(np.float32), scale.astype(np.float32)


def umi_scaled_reference(features: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """`clip((features - center) / scale, -3, 3)` with every operation in float32."""
    scaled = (np.asarray(features, dtype=np.float32) - center) / scale
    return np.clip(scaled, np.float32(-3.0), np.float32(3.0))


def assert_scaled_within_one_ulp(actual: np.ndarray, expected: np.ndarray) -> None:
    """`actual` is float32 and at most one float32 step from `expected`.

    The division is not compared bit for bit: the CPU backend may evaluate it as a multiplication by the float32
    reciprocal of the scale, which differs from correctly rounded division in the last bit of some elements.
    """
    assert actual.dtype == np.float32
    assert expected.dtype == np.float32
    np.testing.assert_array_max_ulp(actual, expected, maxulp=1)


def write_v1_umi_statistics_json(path, lag_seconds: tuple[float, ...], q01: np.ndarray, q99: np.ndarray) -> str:
    """A version-1 UMI proprio statistics file written key by key, with the given float32 quantiles."""
    feature_dim = 20 + 38 * len(lag_seconds)
    payload = {
        "version": 1,
        "layout": "umi_option_a_v1",
        "state_dim": 16,
        "lag_seconds": [float(lag) for lag in lag_seconds],
        "feature_dim": feature_dim,
        "q01": np.asarray(q01, dtype=np.float32).tolist(),
        "q99": np.asarray(q99, dtype=np.float32).tolist(),
        "mean": [0.0] * feature_dim,
        "std": [1.0] * feature_dim,
        "samples_per_source": [{"source_id": [0], "num_samples": 7}],
        "catalog_id": "catalog",
        "norm_stats_path": "assets/joint/norm_stats.json",
    }
    path.write_text(json.dumps(payload))
    return str(path)


def legacy_umi_statistics_around(features: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Per-column float32 quantiles that bracket `features` by different margins, every fifth column at zero range.

    Column 1 is one float32 step wide at the first row's value: its midpoint is not a float32 number and its half range
    is below the floor, so a scaling that keeps the midpoint in float64 differs from the one that casts it first.
    """
    feature_dim = features.shape[1]
    q01 = (features.min(axis=0) - rng.uniform(0.05, 1.5, size=feature_dim)).astype(np.float32)
    q99 = (features.max(axis=0) + rng.uniform(0.05, 1.5, size=feature_dim)).astype(np.float32)
    zero_range = np.arange(feature_dim) % 5 == 0
    q01[zero_range] = features[0, zero_range].astype(np.float32)
    q99[zero_range] = q01[zero_range]
    q01[1] = features[0, 1]
    q99[1] = np.nextafter(q01[1], np.float32(np.inf))
    return q01, q99
