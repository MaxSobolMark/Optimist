"""Offline numerical regression check for the LTX training recipes. Run from the checkout on Linux.

    python -m scripts.release.matrix --output reference.json --workers 4
    python -m scripts.release.matrix --output candidate.json --workers 4 --baseline reference.json

Use identical hardware, worker counts and dependency versions for bitwise comparisons. Every case
runs in a fresh CPU process with a tiny backbone, synthetic latents, text, statistics and initial
weights. This checks model behavior, Orbax and serving weights. Use restart.py for trainer-loop RNG.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="One training recipe name. By default run all of them.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent processes, ideally at least two CPUs each.")
    parser.add_argument("--output", required=True, type=Path, help="New JSON report to write.")
    parser.add_argument("--baseline", type=Path, help="Require exact agreement with this report.")
    args = parser.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    from optimist.training.config.configs import ltx as _ltx

    names = sorted(
        c.name
        for c in _ltx.CONFIGS
        if c.latent_queue is not None and not c.name.endswith(("_producer", "_compute_norm_stats"))
    )
    if not names:
        parser.error("No training recipes found. Install the MaxDiffusion extra.")
    if args.config:
        if args.config not in names:
            parser.error(f"Unknown training recipe {args.config!r}. Available recipes: {names}")
        names = [args.config]
    if args.output.exists():
        parser.error(f"Output file already exists: {args.output}")
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if args.baseline and (not set(names) <= baseline.keys() or (not args.config and names != sorted(baseline))):
        parser.error("Training recipe names differ from the supplied baseline.")
    cpus = sorted(os.sched_getaffinity(0))
    workers = min(args.workers, len(names))
    if not 1 <= args.workers <= len(cpus):
        parser.error(f"Select at most {len(cpus)} workers and at least one.")

    # Limit each XLA process to its own CPUs before importing JAX.
    slots = iter(range(workers))
    lane = threading.local()

    def assign() -> None:
        lane.cpus = ",".join(map(str, cpus[next(slots) :: workers]))

    def check(name: str) -> dict:
        print("Running", name, flush=True)
        with tempfile.TemporaryDirectory(prefix="optimist-recipe-") as tmp:
            env = dict(
                os.environ,
                PYTHONHASHSEED="0",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                HF_HOME=tmp,
                OPTIMIST_DATA_HOME=tmp,
                JAX_COMPILATION_CACHE_DIR=f"{tmp}/cache",
            )
            subprocess.run(
                ["taskset", "-c", lane.cpus, sys.executable, "-m", "scripts.release.matrix_case", name, tmp],
                check=True,
                env=env,
            )
            return json.loads((Path(tmp) / "result.json").read_text())

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, initializer=assign) as pool:
        results = dict(zip(names, pool.map(check, names), strict=True))
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, sort_keys=True)
    if baseline is not None:
        failures = {
            name: sorted(k for k in r.keys() | baseline[name].keys() if r.get(k) != baseline[name].get(k))
            for name, r in results.items()
            if r != baseline[name]
        }
        if failures:
            raise SystemExit(f"Fingerprint mismatch: {failures}")
        print("All fingerprints match the supplied baseline.")
    print(f"Verified {len(names)} training recipes. Report saved to {args.output}")


if __name__ == "__main__":
    main()
