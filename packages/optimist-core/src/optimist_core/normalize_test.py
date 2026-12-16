import numpy as np
import pytest

import optimist_core.normalize as normalize


def test_normalize_update():
    arr = np.arange(12).reshape(4, 3)  # 4 vectors of length 3

    stats = normalize.RunningStats()
    for i in range(len(arr)):
        stats.update(arr[i : i + 1])  # Update with one vector at a time
    results = stats.get_statistics()

    assert np.allclose(results.mean, np.mean(arr, axis=0))
    assert np.allclose(results.std, np.std(arr, axis=0))


def test_serialize_deserialize():
    stats = normalize.RunningStats()
    stats.update(np.arange(12).reshape(4, 3))  # 4 vectors of length 3

    norm_stats = {"test": stats.get_statistics()}
    norm_stats2 = normalize.deserialize_json(normalize.serialize_json(norm_stats))
    assert np.allclose(norm_stats["test"].mean, norm_stats2["test"].mean)
    assert np.allclose(norm_stats["test"].std, norm_stats2["test"].std)


def test_duplicated_summands_match_exact_float64_reference():
    """Repeated float32 inputs should match a float64 reference."""
    num_frames, repeats_per_frame, vector_length = 10_000, 40, 4
    rng = np.random.default_rng(0)
    frames = (0.9 + 0.054 * rng.standard_normal((num_frames, vector_length))).astype(np.float32)
    repeated_frames = np.repeat(frames, repeats_per_frame, axis=0)

    stats = normalize.RunningStats()
    for chunk in np.array_split(repeated_frames, 4, axis=0):
        stats.update(chunk)
    statistics = stats.get_statistics()

    float64_reference = repeated_frames.astype(np.float64)
    np.testing.assert_allclose(statistics.mean, np.mean(float64_reference, axis=0), rtol=1e-12)
    # Variance subtracts nearly equal moments, so it needs a looser tolerance than the mean.
    np.testing.assert_allclose(statistics.std, np.std(float64_reference, axis=0), rtol=1e-8)


def test_multiple_batch_dimensions():
    # Test with multiple batch dimensions: (2, 3, 4) where 4 is vector dimension
    batch_shape = (2, 3, 4)
    arr = np.random.rand(*batch_shape)

    stats = normalize.RunningStats()
    stats.update(arr)  # Should handle (2, 3, 4) -> reshape to (6, 4)
    results = stats.get_statistics()

    # Flatten batch dimensions and compute expected stats
    flattened = arr.reshape(-1, arr.shape[-1])  # (6, 4)
    expected_mean = np.mean(flattened, axis=0)
    expected_std = np.std(flattened, axis=0)

    assert np.allclose(results.mean, expected_mean)
    assert np.allclose(results.std, expected_std)


def test_running_stats_without_a_mask_match_numpy():
    rng = np.random.default_rng(0)
    batches = [rng.normal(loc=3.0, scale=2.0, size=(500, 4)) for _ in range(5)]
    stats = normalize.RunningStats()
    for batch in batches:
        stats.update(batch)

    result = stats.get_statistics()
    data = np.concatenate(batches)
    np.testing.assert_allclose(result.mean, data.mean(axis=0), rtol=1e-10)
    np.testing.assert_allclose(result.std, data.std(axis=0), rtol=1e-8)
    # Quantiles come from histograms rebinned as each dimension's range grows, so they are approximate.
    np.testing.assert_allclose(result.q01, np.quantile(data, 0.01, axis=0), atol=0.15)
    np.testing.assert_allclose(result.q99, np.quantile(data, 0.99, axis=0), atol=0.15)


def test_running_stats_leave_out_masked_entries_per_dimension():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(1000, 3))
    valid = np.ones_like(data, dtype=bool)
    valid[:600, 1] = False
    corrupted = data.copy()
    corrupted[~valid] = np.nan

    stats = normalize.RunningStats()
    for start in range(0, 1000, 250):
        stats.update(corrupted[start : start + 250], valid[start : start + 250])
    result = stats.get_statistics()

    np.testing.assert_allclose(result.mean[1], data[600:, 1].mean(), rtol=1e-10)
    np.testing.assert_allclose(result.std[1], data[600:, 1].std(), rtol=1e-8)
    np.testing.assert_allclose(result.mean[[0, 2]], data[:, [0, 2]].mean(axis=0), rtol=1e-10)


def test_running_stats_report_how_many_values_each_dimension_counted():
    stats = normalize.RunningStats()
    with pytest.raises(ValueError, match="counted yet"):
        _ = stats.counts
    values = np.arange(12, dtype=np.float64).reshape(4, 3)
    valid = np.array([[True, True, False], [True, False, False], [True, True, False], [True, True, True]])

    stats.update(values, valid)
    counts = stats.counts
    counts[:] = 0

    np.testing.assert_array_equal(stats.counts, [4, 3, 1])
    assert stats.counts.dtype == np.int64


def test_quantile_midpoint_scaling_centers_on_the_midpoint_and_floors_the_half_range_in_float64():
    q01 = np.array([-1.0, 0.0, 2.0, 1.0], dtype=np.float32)
    q99 = np.array([3.0, 2.0**-9, 2.0, 1.0 + 2.0**-23], dtype=np.float32)

    center, scale = normalize.quantile_midpoint_scaling(q01, q99, 1e-3)

    assert center.dtype == scale.dtype == np.float64
    np.testing.assert_array_equal(scale, [2.0, 1e-3, 1e-3, 1e-3])
    np.testing.assert_array_equal(center[:3], [1.0, 2.0**-10, 2.0])
    assert center[3] == 1.0 + 2.0**-24
    assert center[3] != np.float64(np.float32(center[3]))


def test_rebinning_keeps_the_counts_at_the_minimum_when_only_the_maximum_grows():
    rng = np.random.default_rng(0)
    first_batch = rng.uniform(0.0, 1.0, size=(1000, 1))
    first_batch[:400] = first_batch.min()
    stats = normalize.RunningStats()
    stats.update(first_batch)
    stats.update(np.full((10, 1), 2.0))

    assert stats._histograms[0].sum() == 1010
    np.testing.assert_allclose(stats.get_statistics().q01, first_batch.min(), atol=1e-3)


def _quantile_norm_stats(q01: np.ndarray, q99: np.ndarray) -> normalize.NormStats:
    return normalize.NormStats(mean=np.zeros_like(q01), std=np.ones_like(q01), q01=q01, q99=q99)
