import re

import numpy as np
import pytest

from optimist_core import past_samples as _past_samples

_TIMES = np.array([0.0, 1.0, 2.5, 4.0])


def test_each_query_takes_the_nearest_sample():
    queries = np.array([0.1, 0.9, 1.9, 2.0, 3.4, 3.6])

    np.testing.assert_array_equal(_past_samples.nearest_sample_indices(_TIMES, queries), [0, 1, 2, 2, 3, 3])


def test_an_exact_tie_goes_to_the_earlier_sample_without_a_tolerance():
    half_way = np.array([0.5, 1.75, 3.25])
    just_after = np.nextafter(half_way, np.inf)
    just_before = np.nextafter(half_way, -np.inf)

    np.testing.assert_array_equal(_past_samples.nearest_sample_indices(_TIMES, half_way), [0, 1, 2])
    np.testing.assert_array_equal(_past_samples.nearest_sample_indices(_TIMES, just_after), [1, 2, 3])
    np.testing.assert_array_equal(_past_samples.nearest_sample_indices(_TIMES, just_before), [0, 1, 2])


def test_queries_outside_the_recorded_range_clip_to_its_ends():
    queries = np.array([-5.0, 0.0, 4.0, 9.0])

    np.testing.assert_array_equal(_past_samples.nearest_sample_indices(_TIMES, queries), [0, 0, 3, 3])


def test_a_single_sample_answers_every_query():
    queries = np.array([-1.0, 2.0, 7.0])

    np.testing.assert_array_equal(_past_samples.nearest_sample_indices(np.array([2.0]), queries), [0, 0, 0])


def test_the_samples_must_be_a_non_empty_increasing_series():
    with pytest.raises(ValueError, match="non-empty 1D"):
        _past_samples.nearest_sample_indices(np.zeros(0), np.array([0.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        _past_samples.nearest_sample_indices(np.array([0.0, 1.0, 1.0]), np.array([0.5]))
    with pytest.raises(ValueError, match="strictly increasing"):
        _past_samples.nearest_sample_indices(np.array([1.0, 0.0]), np.array([0.5]))


@pytest.mark.parametrize("bad_time", [np.nan, np.inf, -np.inf])
def test_a_non_finite_sample_or_query_time_is_refused(bad_time):
    with pytest.raises(ValueError, match="Sample times must be finite"):
        _past_samples.nearest_sample_indices(np.array([0.0, bad_time, 2.0]), np.array([0.5]))
    with pytest.raises(ValueError, match="Query times must be finite"):
        _past_samples.nearest_sample_indices(_TIMES, np.array([0.5, bad_time]))


def test_a_query_is_before_the_start_only_when_it_is_more_than_a_nanosecond_earlier():
    queries = np.array([1.0 - 2e-9, 1.0 - 1e-9, 1.0 - 1e-10, 1.0, 1.5])

    np.testing.assert_array_equal(_past_samples.before_start(queries, 1.0), [True, False, False, False, False])


def test_lags_land_on_whole_frames_and_a_half_goes_to_the_older_frame():
    assert _past_samples.nearest_frame_lags((0.1, 0.2, 0.5), 30.0, require_on_grid=True) == (3, 6, 15)
    assert _past_samples.nearest_frame_lags((0.1, 0.2, 0.5), 30.0, require_on_grid=False) == (3, 6, 15)
    assert _past_samples.nearest_frame_lags((0.05, 0.1), 25.0, require_on_grid=False) == (1, 3)
    assert _past_samples.nearest_frame_lags((0.07,), 29.97, require_on_grid=False) == (2,)


def test_tenth_of_a_second_lags_stay_on_the_30_fps_grid_despite_float_drift():
    lags = tuple(j / 10 for j in range(1, 16))

    assert _past_samples.nearest_frame_lags(lags, 30.0, require_on_grid=True) == tuple(3 * j for j in range(1, 16))


def test_a_lag_off_the_frame_grid_raises_when_the_grid_is_required():
    with pytest.raises(ValueError, match=r"not whole frames at 25\.0 fps: 0\.1 s is 2\.5 frames"):
        _past_samples.nearest_frame_lags((0.1,), 25.0, require_on_grid=True)


def test_the_refusal_of_an_off_grid_lag_names_the_lags_as_the_caller_does():
    detail = re.escape("(0.1, 0.2) are not whole frames at 25.0 fps: 0.1 s is 2.5 frames.")

    with pytest.raises(ValueError, match=rf"^lag_seconds {detail}$"):
        _past_samples.nearest_frame_lags((0.1, 0.2), 25.0, require_on_grid=True)
    with pytest.raises(ValueError, match=rf"^state_history_lag_seconds {detail}$"):
        _past_samples.nearest_frame_lags((0.1, 0.2), 25.0, require_on_grid=True, name="state_history_lag_seconds")
