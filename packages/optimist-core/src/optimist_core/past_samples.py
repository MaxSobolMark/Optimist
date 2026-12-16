"""One rule for reading the past of a time series at requested times.

The training loader reads a state history at whole native frames, and the YAM client reads its recorded joints and its
action history at the nearest recorded tick. All of them have to agree on which sample a requested time means and on
which requested times reach before the series started. The nearest-sample comparison, the start-of-series padding rule
and the rounding of a lag to a frame live here so that they are defined once.
"""

from collections.abc import Sequence
import math
from typing import Literal

import numpy as np

from optimist_core import array_typing as at

# How a client reads a state history off its recorded ticks: "nearest" is the rule of this module, and
# "legacy_linear_interpolation" interpolates linearly between the two ticks around a requested time, as the models
# trained on the by-lag history expect.
StateHistorySampler = Literal["nearest", "legacy_linear_interpolation"]

# Float error in a requested time (a clock read, a sum of lags) that does not make it earlier than the series start.
START_TIME_TOLERANCE_S = 1e-9


def nearest_sample_indices(
    sample_times: at.Float[np.ndarray, " samples"], query_times: at.Float[np.ndarray, " queries"]
) -> at.Int[np.ndarray, " queries"]:
    """The index of the sample nearest each query time.

    For each query the sample before and the sample after it are compared, and the earlier one wins when it is at
    least as near: an exact tie goes to the earlier sample, with no tolerance. A query before the first sample takes
    the first and one after the newest takes the newest (the ends clip), so a query outside the recorded range is
    answered, not refused. `sample_times` must be non-empty and strictly increasing, and neither it nor
    `query_times` may hold a non-finite time, which would match some sample without meaning any.
    """
    sample_times = np.asarray(sample_times, dtype=np.float64)
    query_times = np.asarray(query_times, dtype=np.float64)
    if sample_times.ndim != 1 or sample_times.shape[0] == 0:
        raise ValueError(f"Sample times need a non-empty 1D time axis, got shape {sample_times.shape}.")
    if not np.all(np.isfinite(sample_times)):
        raise ValueError(
            f"Sample times must be finite, got {sample_times}. Drop the samples whose time could not be read."
        )
    if not np.all(np.isfinite(query_times)):
        raise ValueError(
            f"Query times must be finite, got {query_times}. Check the clock reading and lags the query was built from."
        )
    if np.any(np.diff(sample_times) <= 0.0):
        raise ValueError("Sample times must be strictly increasing.")
    after = np.clip(np.searchsorted(sample_times, query_times), 0, len(sample_times) - 1)
    before = np.clip(after - 1, 0, len(sample_times) - 1)
    return np.where(
        np.abs(sample_times[before] - query_times) <= np.abs(sample_times[after] - query_times), before, after
    )


def before_start(query_times: at.Float[np.ndarray, " queries"], start_time: float) -> at.Bool[np.ndarray, " queries"]:
    """Which query times come before the series started: those more than `START_TIME_TOLERANCE_S` earlier.

    The loader pads a row whose frame precedes the episode's first, so a query landing on the first sample is real.
    """
    return np.asarray(query_times) < start_time - START_TIME_TOLERANCE_S


def nearest_frame_lags(
    lag_seconds: Sequence[float], fps: float, *, require_on_grid: bool, name: str = "lag_seconds"
) -> tuple[int, ...]:
    """The whole-frame lag, at `fps`, of each lag in seconds.

    A lag lands on the nearest frame, a half going to the older one (the larger lag in frames), with 1e-6 of a frame
    absorbing the float drift of `lag * fps`. With `require_on_grid` a lag that is not a whole number of frames, to
    within 1e-6 of one, raises instead of being rounded, because rounding would silently shift the delivered history;
    the message calls the lags `name`, as the caller's own setting is called.
    """
    frames = []
    for lag in lag_seconds:
        lag_in_frames = lag * fps
        if require_on_grid:
            if abs(lag_in_frames - round(lag_in_frames)) > 1e-6:
                raise ValueError(
                    f"{name} {lag_seconds} are not whole frames at {fps} fps: {lag} s is {lag_in_frames} frames."
                )
            frames.append(round(lag_in_frames))
        else:
            frames.append(math.floor(lag_in_frames + 0.5 + 1e-6))
    return tuple(frames)
