import numpy as np
import pytest

import optimist_core.normalize as normalize
from scripts import widen_norm_stats


def _stats() -> normalize.NormStats:
    return normalize.NormStats(
        mean=np.zeros((2, 3)),
        std=np.ones((2, 3)),
        q01=np.array([[-1.0, 0.0, 0.0], [-2.0, 0.9995, 0.0]]),
        q99=np.array([[1.0, 4.0, 1.0], [2.0, 1.0, 1.0]]),
    )


def test_each_dimensions_scale_widens_around_the_normalization_center():
    widened = widen_norm_stats.widen(_stats(), np.array([2.0, 1.5, 1.0]), keep_dims=(), scale_floor=1e-3)

    np.testing.assert_allclose(widened.q01[0], [-2.0, -1.0, 0.0])
    np.testing.assert_allclose(widened.q99[0], [2.0, 5.0, 1.0])
    # A dimension the data barely moves widens from the floored scale, as normalization reads it.
    np.testing.assert_allclose(widened.q01[1, 1], 0.99975 - 1.5e-3, atol=1e-7)
    assert widened.q01.dtype == widened.q99.dtype == np.float32
    np.testing.assert_array_equal(widened.mean, _stats().mean)


def test_dimensions_that_are_not_normalized_are_copied():
    widened = widen_norm_stats.widen(_stats(), np.array([2.0, 1.5, 1.0]), keep_dims=(2,), scale_floor=1e-3)

    np.testing.assert_array_equal(widened.q01[:, 2], np.float32(_stats().q01[:, 2]))
    np.testing.assert_array_equal(widened.q99[:, 2], np.float32(_stats().q99[:, 2]))


def test_factors_that_would_narrow_or_miss_a_dimension_are_refused():
    with pytest.raises(ValueError, match="narrow"):
        widen_norm_stats.widen(_stats(), np.array([0.5, 1.0, 1.0]), keep_dims=(), scale_floor=1e-3)
    with pytest.raises(ValueError, match="2 factors for statistics of 3 dimensions"):
        widen_norm_stats.widen(_stats(), np.array([1.0, 1.0]), keep_dims=(), scale_floor=1e-3)
