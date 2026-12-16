from collections.abc import Sequence
import json
import pathlib

from etils import epath
import numpy as np
import numpydantic
import pydantic


@pydantic.dataclasses.dataclass
class NormStats:
    mean: numpydantic.NDArray
    std: numpydantic.NDArray
    q01: numpydantic.NDArray | None = None  # 1st quantile
    q99: numpydantic.NDArray | None = None  # 99th quantile


class RunningStats:
    """Accumulate summary statistics for batches of vectors using float64 moments.

    Float64 accumulation limits cancellation error when variance is computed as
    `E[x**2] - E[x]**2`, especially for long streams of repeated values. Each dimension keeps its own
    count, so `update(..., valid=...)` can leave entries out (e.g. the dimensions of an arm a dataset
    does not record).
    """

    def __init__(self):
        self._count = None
        self._mean = None
        self._mean_of_squares = None
        self._min = None
        self._max = None
        self._histograms = None
        self._bin_edges = None
        self._num_quantile_bins = 5000  # for computing quantiles on the fly

    def update(self, batch: np.ndarray, valid: np.ndarray | None = None) -> None:
        """
        Update the running statistics with a batch of vectors.

        Args:
            batch: All axes but the last are batch axes; the last indexes the dimensions.
            valid: Boolean, of `batch`'s shape; False entries are left out of their dimension's statistics.
                Every entry counts when None.
        """
        batch = batch.reshape(-1, batch.shape[-1])
        vector_length = batch.shape[-1]
        if valid is None:
            valid = np.ones(batch.shape, dtype=bool)
        else:
            valid = np.asarray(valid, dtype=bool).reshape(batch.shape)
        if self._count is None:
            self._count = np.zeros(vector_length, dtype=np.int64)
            self._mean = np.zeros(vector_length, dtype=np.float64)
            self._mean_of_squares = np.zeros(vector_length, dtype=np.float64)
            self._min = np.full(vector_length, np.inf)
            self._max = np.full(vector_length, -np.inf)
            self._histograms = [np.zeros(self._num_quantile_bins, dtype=np.float64) for _ in range(vector_length)]
            self._bin_edges = [None] * vector_length
        elif vector_length != self._mean.size:
            raise ValueError("The length of new vectors does not match the initialized vector length.")

        for dimension in range(vector_length):
            dimension_values = batch[valid[:, dimension], dimension]
            if dimension_values.size == 0:
                continue
            new_min, new_max = float(np.min(dimension_values)), float(np.max(dimension_values))
            if self._count[dimension] == 0:
                self._min[dimension], self._max[dimension] = new_min, new_max
                self._bin_edges[dimension] = np.linspace(new_min - 1e-10, new_max + 1e-10, self._num_quantile_bins + 1)
            elif new_min < self._min[dimension] or new_max > self._max[dimension]:
                self._min[dimension] = min(self._min[dimension], new_min)
                self._max[dimension] = max(self._max[dimension], new_max)
                self._adjust_histogram(dimension)
            self._count[dimension] += dimension_values.size
            batch_fraction = dimension_values.size / self._count[dimension]
            self._mean[dimension] += (
                np.mean(dimension_values, dtype=np.float64) - self._mean[dimension]
            ) * batch_fraction
            self._mean_of_squares[dimension] += (
                np.mean(np.square(dimension_values, dtype=np.float64)) - self._mean_of_squares[dimension]
            ) * batch_fraction
            batch_histogram, _ = np.histogram(dimension_values, bins=self._bin_edges[dimension])
            self._histograms[dimension] += batch_histogram

    @property
    def counts(self) -> np.ndarray:
        """How many values each dimension has counted, as an int64 array. Raises before the first update."""
        if self._count is None:
            raise ValueError("No vectors have been counted yet.")
        return self._count.copy()

    def get_statistics(self) -> NormStats:
        """
        Compute and return the statistics of the vectors processed so far.

        Raises ValueError unless every dimension has counted at least 2 values.
        """
        if self._count is None or np.any(self._count < 2):
            raise ValueError("Cannot compute statistics for less than 2 vectors in a dimension.")

        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return NormStats(mean=self._mean, std=stddev, q01=q01, q99=q99)

    def _adjust_histogram(self, dimension: int) -> None:
        """Redistribute `dimension`'s histogram counts onto bins spanning its new min and max."""
        old_edges = self._bin_edges[dimension]
        new_edges = np.linspace(self._min[dimension], self._max[dimension], self._num_quantile_bins + 1)
        # The first edges are padded 1e-10 below the minimum, so the lowest bin's left edge lies below the new range
        # when only the maximum grew; clipping keeps that bin's counts instead of dropping them.
        old_bin_starts = np.clip(old_edges[:-1], new_edges[0], new_edges[-1])
        new_hist, _ = np.histogram(old_bin_starts, bins=new_edges, weights=self._histograms[dimension])
        self._histograms[dimension] = new_hist
        self._bin_edges[dimension] = new_edges

    def _compute_quantiles(self, quantiles: Sequence[float]) -> list[np.ndarray]:
        """Approximate per-dimension quantiles from the histograms, one array of per-dimension values per q: the
        edge at the first bin whose cumulative count reaches q times that dimension's count."""
        results = []
        for q in quantiles:
            q_values = []
            for hist, edges, count in zip(self._histograms, self._bin_edges, self._count, strict=True):
                cumsum = np.cumsum(hist)
                idx = np.searchsorted(cumsum, q * count)
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results


def quantile_midpoint_scaling(q01: np.ndarray, q99: np.ndarray, scale_floor: float) -> tuple[np.ndarray, np.ndarray]:
    """The float64 `(center, scale)` that map per-column 1st-to-99th percentile ranges onto `[-1, 1]`.

    The center is the range midpoint and the scale half the range, floored at `scale_floor` so that a column the data
    barely moves is not blown up. The quantiles are cast to float64 first and both expressions evaluated there, so a
    caller that casts the result to float32 once gets the same values whatever dtype the statistics were stored in.
    """
    q01 = np.asarray(q01, dtype=np.float64)
    q99 = np.asarray(q99, dtype=np.float64)
    scale = np.maximum((q99 - q01) / 2.0, scale_floor)
    center = (q01 + q99) / 2.0
    return center, scale


class _NormStatsDict(pydantic.BaseModel):
    norm_stats: dict[str, NormStats]


def serialize_json(norm_stats: dict[str, NormStats]) -> str:
    """Serialize the running statistics to a JSON string."""
    return _NormStatsDict(norm_stats=norm_stats).model_dump_json(indent=2)


def deserialize_json(data: str) -> dict[str, NormStats]:
    """Deserialize the running statistics from a JSON string."""
    return _NormStatsDict(**json.loads(data)).norm_stats


def save(directory: epath.Path | pathlib.Path | str, norm_stats: dict[str, NormStats]) -> None:
    """Save the normalization stats to a directory."""
    path = epath.Path(directory) / "norm_stats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_json(norm_stats))


def load(directory: epath.Path | pathlib.Path | str) -> dict[str, NormStats]:
    """Load the normalization stats from a directory."""
    path = epath.Path(directory) / "norm_stats.json"
    if not path.exists():
        raise FileNotFoundError(f"Norm stats file not found at: {path}")
    return deserialize_json(path.read_text())
