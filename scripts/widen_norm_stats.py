"""Widen one key's quantile normalization by per-dimension factors, around the centers normalization already uses.

Quantile normalization maps each dimension's 1st-to-99th percentile range onto [-1, 1] by its center and scale
(`normalize.quantile_midpoint_scaling`: the range midpoint and half the range, floored at the normalization's scale
floor). This script multiplies each dimension's scale by its factor and writes the q01/q99 that normalize with the
widened scale, so a dataset whose targets spread wider than the statistics' own data is clipped less. Dimensions that
are not normalized (`--keep-dims`, e.g. gripper openings) are copied as they are.

Supply a JSON record with a `factors` list via `--widening`. For example, measure the 99.9th percentile
of absolute normalized chunk-delta targets per dimension, divide by the clip bound and floor at one.

    python scripts/widen_norm_stats.py --base-dir <base action norm stats>/joint --widening <run>/widening.json \
        --key actions_chunk_delta --keep-dims 18 19 --output-dir <run>/joint
"""

import argparse
import dataclasses
import json

from etils import epath
import numpy as np

import optimist_core.normalize as normalize

# The scale floor quantile normalization applies (`transforms.Normalize.quantile_scale_floor`).
DEFAULT_SCALE_FLOOR = 1e-3


def widen(
    stats: normalize.NormStats, factors: np.ndarray, *, keep_dims: tuple[int, ...], scale_floor: float
) -> normalize.NormStats:
    """`stats` with q01/q99 widened by `factors` (one per dimension, the last axis) around the normalization center."""
    if stats.q01 is None or stats.q99 is None:
        raise ValueError("Widening needs quantile statistics (q01 and q99).")
    q01 = np.asarray(stats.q01)
    q99 = np.asarray(stats.q99)
    if factors.shape != q01.shape[-1:]:
        raise ValueError(f"{factors.shape[0]} factors for statistics of {q01.shape[-1]} dimensions.")
    if np.any(factors < 1):
        raise ValueError("Factors below 1 would narrow the statistics.")
    center, scale = normalize.quantile_midpoint_scaling(q01, q99, scale_floor)
    widened_q01 = (center - factors * scale).astype(np.float32)
    widened_q99 = (center + factors * scale).astype(np.float32)
    kept = np.zeros(q01.shape[-1], dtype=bool)
    kept[list(keep_dims)] = True
    widened_q01 = np.where(kept, q01.astype(np.float32), widened_q01)
    widened_q99 = np.where(kept, q99.astype(np.float32), widened_q99)
    return dataclasses.replace(stats, q01=widened_q01, q99=widened_q99)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", required=True, help="Directory of the norm_stats.json to widen.")
    parser.add_argument("--widening", required=True, help="JSON record with the per-dimension `factors`.")
    parser.add_argument("--key", required=True, help="The statistics key to widen, e.g. actions_chunk_delta.")
    parser.add_argument("--keep-dims", type=int, nargs="*", default=(), help="Dimensions that are not normalized.")
    parser.add_argument("--scale-floor", type=float, default=DEFAULT_SCALE_FLOOR)
    parser.add_argument("--output-dir", required=True, help="Directory to write the widened norm_stats.json to.")
    args = parser.parse_args()
    stats = normalize.load(args.base_dir)
    factors = np.asarray(json.loads(epath.Path(args.widening).read_text())["factors"], dtype=np.float64)
    stats[args.key] = widen(stats[args.key], factors, keep_dims=tuple(args.keep_dims), scale_floor=args.scale_floor)
    normalize.save(args.output_dir, stats)
    print(f"Widened {args.key} by {factors.tolist()} -> {epath.Path(args.output_dir) / 'norm_stats.json'}")


if __name__ == "__main__":
    main()
