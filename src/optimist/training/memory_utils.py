"""Utilities for tracking host and process memory during training."""

from __future__ import annotations

import contextlib
import dataclasses

import jax
from jax.experimental import multihost_utils
import numpy as np
import psutil

import optimist_core.array_typing as at

_BYTES_PER_GB = 1024**3
_BYTES_PER_MB = 1024**2


@dataclasses.dataclass(frozen=True)
class ProcessMemorySnapshot:
    """Point-in-time process memory snapshot."""

    rss_bytes: int


def get_host_ram_gb() -> tuple[float, float, float, float, float]:
    """Return used, available, total, cached, and buffered host RAM in GB."""
    memory = psutil.virtual_memory()
    used_bytes = memory.total - memory.available
    cached_bytes = getattr(memory, "cached", 0)
    buffers_bytes = getattr(memory, "buffers", 0)
    return (
        used_bytes / _BYTES_PER_GB,
        memory.available / _BYTES_PER_GB,
        memory.total / _BYTES_PER_GB,
        cached_bytes / _BYTES_PER_GB,
        buffers_bytes / _BYTES_PER_GB,
    )


def get_process_memory_snapshot(process: psutil.Process | None = None) -> ProcessMemorySnapshot:
    """Return current process RSS."""
    process = process or psutil.Process()
    return ProcessMemorySnapshot(rss_bytes=process.memory_info().rss)


class ProcessMemoryTracker:
    """Track process RSS deltas across named training-loop sections."""

    def __init__(self, stage_names: tuple[str, ...]):
        self._process = psutil.Process()
        self._stage_names = stage_names
        self.reset()

    def reset(self) -> None:
        self._net_rss_bytes = dict.fromkeys(self._stage_names, 0)
        self._max_abs_rss_bytes = dict.fromkeys(self._stage_names, 0)

    @contextlib.contextmanager
    def context(self, stage: str):
        before = get_process_memory_snapshot(self._process)
        try:
            yield
        finally:
            after = get_process_memory_snapshot(self._process)
            delta_bytes = after.rss_bytes - before.rss_bytes
            self._net_rss_bytes[stage] += delta_bytes
            self._max_abs_rss_bytes[stage] = max(self._max_abs_rss_bytes[stage], abs(delta_bytes))

    def export_vector(self, *, include_uss: bool = False) -> at.Float[np.ndarray, " metrics"]:
        """Export process metrics in the positional format used by the cross-host collector.

        The first entries are RSS bytes, USS bytes or -1, open file descriptors
        or -1, and thread count. For each stage, in construction order, the
        vector then contains net RSS delta bytes followed by maximum absolute
        RSS delta bytes. USS is measured only when `include_uss` is true.
        """
        rss_bytes = float(self._process.memory_info().rss)
        uss_bytes = -1.0
        if include_uss:
            with contextlib.suppress(AttributeError, psutil.Error):
                uss_bytes = float(self._process.memory_full_info().uss)
        try:
            open_fds = float(self._process.num_fds())
        except (AttributeError, psutil.Error):
            open_fds = -1.0
        num_threads = float(self._process.num_threads())

        values = [rss_bytes, uss_bytes, open_fds, num_threads]
        for stage in self._stage_names:
            values.append(float(self._net_rss_bytes[stage]))
            values.append(float(self._max_abs_rss_bytes[stage]))
        return np.asarray(values, dtype=np.float64)

    @property
    def stage_names(self) -> tuple[str, ...]:
        return self._stage_names


def _allgather_metrics(
    local_stats: at.Float[np.ndarray, " metrics"],
) -> at.Float[np.ndarray, "workers metrics"]:
    """Gather numeric telemetry with JAX's device-backed multihost collective."""
    device_stats = np.asarray(local_stats, dtype=np.float32)
    return np.asarray(multihost_utils.process_allgather(device_stats), dtype=np.float64)


def collect_host_ram_metrics() -> tuple[dict[str, float], str]:
    """Collect per-worker RAM metrics and a concise pod-level summary."""
    local_used_gb, local_free_gb, local_total_gb, local_cached_gb, local_buffers_gb = get_host_ram_gb()
    local_stats = np.asarray(
        [local_used_gb, local_free_gb, local_total_gb, local_cached_gb, local_buffers_gb],
        dtype=np.float64,
    )

    gathered_stats_np = _allgather_metrics(local_stats)
    used_gb = gathered_stats_np[:, 0]
    free_gb = gathered_stats_np[:, 1]
    total_gb = gathered_stats_np[:, 2]
    cached_gb = gathered_stats_np[:, 3]
    buffers_gb = gathered_stats_np[:, 4]

    metrics: dict[str, float] = {}
    for worker_idx, (worker_used_gb, worker_free_gb, worker_total_gb, worker_cached_gb, worker_buffers_gb) in enumerate(
        gathered_stats_np
    ):
        prefix = f"host_ram/worker_{worker_idx:02d}"
        metrics[f"{prefix}_used_gb"] = round(float(worker_used_gb), 2)
        metrics[f"{prefix}_free_gb"] = round(float(worker_free_gb), 2)
        metrics[f"{prefix}_total_gb"] = round(float(worker_total_gb), 2)
        metrics[f"{prefix}_cached_gb"] = round(float(worker_cached_gb), 2)
        metrics[f"{prefix}_buffers_gb"] = round(float(worker_buffers_gb), 2)

    # Compute aggregate stats once and reuse for both summary and metrics.
    used_mean, used_max = float(np.mean(used_gb)), float(np.max(used_gb))
    free_mean, free_min = float(np.mean(free_gb)), float(np.min(free_gb))
    cached_mean, cached_max = float(np.mean(cached_gb)), float(np.max(cached_gb))
    buffers_mean, buffers_max = float(np.mean(buffers_gb)), float(np.max(buffers_gb))
    total_mean = float(np.mean(total_gb))
    worst_worker = int(np.argmin(free_gb))

    summary = (
        f"worst_free=w{worst_worker:02d} ({free_gb[worst_worker]:.1f} GB free), "
        f"used mean={used_mean:.1f} GB, max={used_max:.1f} GB, "
        f"cached mean={cached_mean:.1f} GB, buffers mean={buffers_mean:.1f} GB, "
        f"total per worker={total_mean:.1f} GB"
    )
    metrics["host_ram/used_gb_mean"] = round(used_mean, 2)
    metrics["host_ram/used_gb_max"] = round(used_max, 2)
    metrics["host_ram/free_gb_mean"] = round(free_mean, 2)
    metrics["host_ram/free_gb_min"] = round(free_min, 2)
    metrics["host_ram/cached_gb_mean"] = round(cached_mean, 2)
    metrics["host_ram/cached_gb_max"] = round(cached_max, 2)
    metrics["host_ram/buffers_gb_mean"] = round(buffers_mean, 2)
    metrics["host_ram/buffers_gb_max"] = round(buffers_max, 2)

    return metrics, summary


def get_device_hbm_bytes() -> tuple[float, float, float]:
    """Return the worst local chip's (peak_in_use, limit, in_use) HBM bytes.

    Reports the tightest chip on this host (max peak / current use, so headroom is
    not overstated). Returns (-1, -1, -1) on platforms without HBM stats (e.g. CPU).
    """
    peak_bytes = 0.0
    limit_bytes = 0.0
    in_use_bytes = 0.0
    any_chip_reported_stats = False
    for device in jax.local_devices():
        stats = device.memory_stats()
        if not stats:
            continue
        any_chip_reported_stats = True
        peak_bytes = max(peak_bytes, float(stats.get("peak_bytes_in_use", 0)))
        limit_bytes = max(limit_bytes, float(stats.get("bytes_limit", 0)))
        in_use_bytes = max(in_use_bytes, float(stats.get("bytes_in_use", 0)))
    if not any_chip_reported_stats:
        return -1.0, -1.0, -1.0
    return peak_bytes, limit_bytes, in_use_bytes


def collect_device_hbm_metrics() -> tuple[dict[str, float], str]:
    """Collect per-worker device HBM usage (worst local chip) and a pod-level summary.

    Free headroom is computed against peak in-use (limit minus peak), not current use.
    """
    local_peak_bytes, local_limit_bytes, local_in_use_bytes = get_device_hbm_bytes()
    local_stats = np.asarray([local_peak_bytes, local_limit_bytes, local_in_use_bytes], dtype=np.float64)
    gathered_stats_np = _allgather_metrics(local_stats)

    if np.all(gathered_stats_np < 0):
        return {}, "device HBM stats unavailable"

    peak_gb = gathered_stats_np[:, 0] / _BYTES_PER_GB
    limit_gb = gathered_stats_np[:, 1] / _BYTES_PER_GB
    free_gb = limit_gb - peak_gb

    metrics: dict[str, float] = {}
    for worker_idx, (worker_peak_gb, worker_limit_gb, worker_free_gb) in enumerate(
        zip(peak_gb, limit_gb, free_gb, strict=True)
    ):
        prefix = f"device_hbm/worker_{worker_idx:02d}"
        metrics[f"{prefix}_peak_gb"] = round(float(worker_peak_gb), 2)
        metrics[f"{prefix}_limit_gb"] = round(float(worker_limit_gb), 2)
        metrics[f"{prefix}_free_gb"] = round(float(worker_free_gb), 2)

    peak_mean, peak_max = float(np.mean(peak_gb)), float(np.max(peak_gb))
    free_mean, free_min = float(np.mean(free_gb)), float(np.min(free_gb))
    limit_mean = float(np.mean(limit_gb))
    worst_worker = int(np.argmin(free_gb))

    summary = (
        f"worst_free=w{worst_worker:02d} ({free_gb[worst_worker]:.2f} GB free), "
        f"peak mean={peak_mean:.2f} GB, max={peak_max:.2f} GB, "
        f"limit per chip={limit_mean:.2f} GB"
    )
    metrics["device_hbm/peak_gb_mean"] = round(peak_mean, 2)
    metrics["device_hbm/peak_gb_max"] = round(peak_max, 2)
    metrics["device_hbm/free_gb_mean"] = round(free_mean, 2)
    metrics["device_hbm/free_gb_min"] = round(free_min, 2)
    metrics["device_hbm/limit_gb_mean"] = round(limit_mean, 2)

    return metrics, summary


def collect_process_memory_metrics(memory_tracker: ProcessMemoryTracker) -> tuple[dict[str, float], str]:
    """Collect per-process RSS/USS metrics and stage-level RSS deltas across workers."""
    local_stats = memory_tracker.export_vector(include_uss=True)
    gathered_stats_np = _allgather_metrics(local_stats)

    rss_gb = gathered_stats_np[:, 0] / _BYTES_PER_GB
    uss_gb = gathered_stats_np[:, 1] / _BYTES_PER_GB
    open_fds = gathered_stats_np[:, 2]
    num_threads = gathered_stats_np[:, 3]

    rss_mean, rss_max = float(np.mean(rss_gb)), float(np.max(rss_gb))
    metrics: dict[str, float] = {
        "process_ram/rss_gb_mean": round(rss_mean, 2),
        "process_ram/rss_gb_max": round(rss_max, 2),
        "process_ram/threads_mean": round(float(np.mean(num_threads)), 2),
        "process_ram/threads_max": round(float(np.max(num_threads)), 2),
    }
    valid_uss = uss_gb[uss_gb >= 0]
    if valid_uss.size > 0:
        metrics["process_ram/uss_gb_mean"] = round(float(np.mean(valid_uss)), 2)
        metrics["process_ram/uss_gb_max"] = round(float(np.max(valid_uss)), 2)
    valid_open_fds = open_fds[open_fds >= 0]
    if valid_open_fds.size > 0:
        metrics["process_ram/open_fds_mean"] = round(float(np.mean(valid_open_fds)), 2)
        metrics["process_ram/open_fds_max"] = round(float(np.max(valid_open_fds)), 2)

    offset = 4
    for stage_idx, stage in enumerate(memory_tracker.stage_names):
        stage_net_mb = gathered_stats_np[:, offset + stage_idx * 2] / _BYTES_PER_MB
        stage_max_abs_mb = gathered_stats_np[:, offset + stage_idx * 2 + 1] / _BYTES_PER_MB
        metrics[f"process_ram/{stage}_rss_net_mb_mean"] = round(float(np.mean(stage_net_mb)), 2)
        metrics[f"process_ram/{stage}_rss_net_mb_max"] = round(float(np.max(stage_net_mb)), 2)
        metrics[f"process_ram/{stage}_rss_max_abs_mb_max"] = round(float(np.max(stage_max_abs_mb)), 2)

    stage_summaries = [
        f"{stage} net max={metrics.get(f'process_ram/{stage}_rss_net_mb_max', 0.0):.1f} MB"
        for stage in memory_tracker.stage_names
    ]
    summary = f"rss mean/max={rss_mean:.1f}/{rss_max:.1f} GB"
    if stage_summaries:
        summary = f"{summary}, {', '.join(stage_summaries)}"
    memory_tracker.reset()
    return metrics, summary
