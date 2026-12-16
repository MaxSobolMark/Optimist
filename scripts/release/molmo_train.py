"""Prepare a Molmo sampling plan or run one distributed phase of the short expert example."""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def _run(module: str, *args: str) -> None:
    command = [sys.executable, "-m", f"scripts.{module}", *args]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def run(expert: str, phase: str) -> None:
    root = Path(os.environ.get("OPTIMIST_MOLMO_ROOT", ""))
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Set OPTIMIST_MOLMO_ROOT to the shared directory prepared by scripts.release.molmo_inputs.")
    run_root = os.environ.get("OPTIMIST_MOLMO_RUN", "").rstrip("/")
    match = re.fullmatch(r"gs://([^/\s]+)/([^/\s]+(?:/[^/\s]+)*)", run_root)
    if not match or any(part in {".", ".."} for part in match[2].split("/")):
        raise ValueError("Set OPTIMIST_MOLMO_RUN to a dedicated gs://bucket/prefix for this example.")
    # The catalog pins object generations, even when the original download is on a shared drive.
    dataset = os.environ.setdefault("OPTIMIST_MOLMO_DATA", f"{run_root}/molmo_yam")
    if not dataset.startswith("gs://"):
        raise ValueError("Stage molmo_yam in Cloud Storage before planning. See docs/release/molmo.md.")
    model = os.environ.setdefault("OPTIMIST_MOLMO_MODEL", f"{run_root}/assets").rstrip("/")
    target = f"{run_root}/{expert}"
    os.environ.update(
        OPTIMIST_TPU_GCS_BUCKET=match[1],
        OPTIMIST_SHARD_ELIGIBILITY_PREFIX=f"{target}/eligibility",
        OPTIMIST_MOLMO_QUEUE=f"{run_root}/queue",
    )
    recipe = f"optimist_{expert}"
    action = expert == "action"
    producer = f"{recipe}_producer" if action else recipe
    samples_per_chip = 4 if action else 2
    workspace = root / expert
    plan = workspace / "plan"
    stats = workspace / "stats"
    if phase == "plan":
        os.environ["JAX_PLATFORMS"] = "cpu"
        workspace.mkdir(exist_ok=True)
        if plan.exists() or stats.exists():
            raise FileExistsError(f"Use a fresh workspace for new plans. Found existing outputs in {workspace}.")
        stats_recipe = "optimist_base_action_compute_norm_stats" if action else recipe
        _run("compute_norm_stats", "--config-name", stats_recipe, "--output-dir", str(stats))
        _run("compute_shard_eligibility", "--config-name", producer)
        plan.mkdir()
        _run(
            "build_rolling_fragment_catalog",
            "--config-name",
            producer,
            "--output-dir",
            str(plan),
            "--num-hosts",
            "64",
            "--host-step-samples",
            str(samples_per_chip * 4),
            "--rediscover-datasets",
        )
        if action:
            (catalog,) = plan.glob("catalog-*.json")
            _run(
                "compute_expert_proprio_stats",
                "--config-name",
                "optimist_base_action",
                "--catalog-path",
                str(catalog),
                "--num-workers",
                "0",
            )
        return

    if not (stats / "joint/norm_stats.json").is_file() or not plan.is_dir():
        raise FileNotFoundError(f"Run the {expert} plan phase before {phase}.")
    if phase == "produce":
        _run(
            "produce_latent_bundles",
            producer,
            "--tpu-run",
            "--producer-id",
            f"molmo_{expert}",
            "--checkpoint-dir",
            f"{target}/sampler",
            "--plan-hosts",
            "64",
            "--samples-per-chip",
            str(samples_per_chip),
            "--one-to-one",
            "--max-bundles",
            "3",
            "--checkpoint-every-bundles",
            "1",
            "--queue-root",
            f"{run_root}/queue/{expert}",
        )
        return

    _run(
        "release.train",
        "--fresh-experts",
        "--video-step",
        f"{model}/policy/99999",
        recipe,
        "--tpu-run",
        "--no-wandb-enabled",
        "--checkpoint-base-dir",
        f"{target}/checkpoints",
        "--checkpoint-dir-override",
        f"{target}/checkpoint",
        "--keep-period",
        "1",
        "--log-interval",
        "1",
        "--num-train-steps",
        "3" if phase == "resume" else "2",
        *(["--resume"] if phase == "resume" else []),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expert", choices=["action", "value"])
    parser.add_argument(
        "phase", choices=["plan", "produce", "train", "resume"], help="Run plan once, other phases on all 64 hosts."
    )
    args = parser.parse_args()
    run(args.expert, args.phase)


if __name__ == "__main__":
    main()
