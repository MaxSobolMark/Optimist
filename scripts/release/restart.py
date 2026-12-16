"""Compare an uninterrupted EMA training run with a checkpoint restart in a fresh process.

Run from the checkout with Linux CPU JAX and the MaxDiffusion dependencies installed:

    python -m scripts.release.restart --output reference.json
    python -m scripts.release.restart --output candidate.json --baseline reference.json
    python -m scripts.release.restart --plot-rng --output plot-check.json

Compare revisions on the same hardware and software stack. Each report contains both trajectories.
The resumed run must exactly match its own uninterrupted control. An optional baseline pins
the uninterrupted path across revisions. Fixed latents bypass the observation VAE and exercise the
real trainer, video validation and Orbax save and restore. The default check feeds batches directly.
The plot check publishes three local bundles, uses a synthetic rendering callback and stops before
and after scheduled validation. It also extends a one-update run from checkpoint zero.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

type Trajectory = list[dict[str, Any]]


def _run(directory: Path, stage: str, split: int, *, plots: bool) -> Trajectory:
    directory.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        JAX_COMPILATION_CACHE_DIR=str(directory / "jax"),
        WANDB_MODE="disabled",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(directory / "hf"),
        OPTIMIST_DATA_HOME=str(directory / "optimist"),
        PYTHONHASHSEED="0",
    )
    print(f"Running {stage} (split after {split} updates)", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.release.restart_worker",
            str(directory),
            stage,
            str(split),
            "plots" if plots else "plain",
        ],
        env=env,
        check=True,
    )
    return json.loads((directory / f"{stage}.json").read_text())


def _check_trajectory(updates: Trajectory, *, plots: bool) -> None:
    if [u["batch_id"] for u in updates] != list(range(5)) or len({u["batch"] for u in updates}) != 5:
        raise ValueError("Expected five distinct, ordered input batches.")
    if [i for i, u in enumerate(updates) if "validation" in u] != [2, 4]:
        raise ValueError("Expected validation on the third and fifth updates.")
    if [i for i, u in enumerate(updates) if "plot_key" in u] != ([2, 4] if plots else []):
        raise ValueError("Unexpected plot schedule.")
    if plots and updates[2]["post_plot_key"] != updates[3]["key"]:
        raise ValueError("The scheduled plot draw did not advance the next training key.")
    for i, update in enumerate(updates):
        if update["before"]["step"] != i or update["after"]["step"] != i + 1:
            raise ValueError(f"Unexpected optimizer step counter at batch {i}")
        if i and updates[i - 1]["after"] != update["before"]:
            raise ValueError(f"Parameters, optimizer or EMA state changed between batches {i - 1} and {i}.")


def _differences(reference: Trajectory, candidate: Trajectory) -> list[str]:
    return [
        f"batch {i} {key}"
        for i, (a, b) in enumerate(zip(reference, candidate, strict=True))
        for key in sorted(a.keys() | b.keys())
        if key not in a or key not in b or a[key] != b[key]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="New JSON report to write.")
    parser.add_argument("--baseline", type=Path, help="Require the uninterrupted trajectory to match this report.")
    parser.add_argument("--plot-rng", action="store_true", help="Check scheduled and final-only plot draws.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output file already exists: {args.output}")
    baseline = json.loads(args.baseline.read_text())["full"] if args.baseline else None
    with tempfile.TemporaryDirectory(prefix="optimist-restart-") as temp:
        full = _run(Path(temp) / "full", "full", 3, plots=args.plot_rng)
        _check_trajectory(full, plots=args.plot_rng)
        report = {"full": full}
        changes = []
        for split in (3, 2, 1) if args.plot_rng else (3,):
            directory = Path(temp) / f"split-{split}"
            prefix = _run(directory, "prefix", split, plots=args.plot_rng)
            if split == 2:
                # An extra plot at the end of a short run must not change the next training key.
                draw = prefix[-1].pop("plot_key")
                after_draw = prefix[-1].pop("post_plot_key")
                if draw != full[split]["key"] or draw == after_draw:
                    raise ValueError("Final-only plot failed to consume the expected extra draw.")
                report[f"final_only_plot_key_after_{split}"] = draw
            if prefix != full[:split]:
                raise ValueError(f"Training changed before the restart after {split} updates.")
            resumed = prefix + _run(directory, "resume", split, plots=args.plot_rng)
            _check_trajectory(resumed, plots=args.plot_rng)
            if [u["batch"] for u in full] != [u["batch"] for u in resumed]:
                raise ValueError("The uninterrupted and restarted runs saw different minibatches.")
            report["restarted" if split == 3 else f"restarted_after_{split}"] = resumed
            changes.extend(f"split {split} {field}" for field in _differences(full, resumed))
            print(f"Parameters, optimizer, EMA and step restored exactly after {split} updates.", flush=True)
    report["continuity_differences"] = changes
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(f"Report saved to {args.output}")
    if baseline is not None:
        differences = _differences(baseline, full)
        if differences:
            raise SystemExit("Uninterrupted training differs from baseline on " + ", ".join(differences))
        print("Uninterrupted training matches the baseline.")
    if changes:
        raise SystemExit("RESTART DIVERGED on " + ", ".join(changes))
    print("Restart reproduced the uninterrupted trajectory exactly.")


if __name__ == "__main__":
    main()
