# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Measure per-episode frame timing of the ABC-130k LeRobot dataset into an episode-timing sidecar.

Reads every episode parquet's ``timestamp`` column (real top-camera log times, in seconds) and writes
one ``EpisodeTiming`` JSON line per episode, in ``episode_index`` order. ``AbcLeRobotDataConfig`` requires the
result at ``episode_timing_path``: resolving its datasets raises while a spec read at the dataset's fps keeps a
mistimed episode, and ``exclude_mistimed_episodes`` and ``exclude_bursty_timing`` drop the mistimed and bursty
episodes. The output must live outside the dataset root, because every file under ``<root>/meta`` enters the
shard-eligibility source fingerprint and a new file there would invalidate every catalog built from the dataset.

Usage:
    uv run scripts/compute_abc_episode_timing.py --root /work/shared/datasets/abc_130k \
        --output-path /work/project/abc_130k_episode_timing/episode_timing.jsonl
"""

import concurrent.futures
import dataclasses
import json
import logging
import os

from etils import epath
import pyarrow.parquet as pq
import tyro

import optimist_data.abc_lerobot_dataset as abc_lerobot_dataset
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


def _measure(dataset_root: epath.Path, info: dict, fps: float, episode_index: int) -> abc_lerobot_dataset.EpisodeTiming:
    relative_path = info["data_path"].format(
        episode_chunk=episode_index // int(info["chunks_size"]), episode_index=episode_index
    )
    with (dataset_root / relative_path).open("rb") as parquet_file:
        timestamps = pq.read_table(parquet_file, columns=["timestamp"]).column("timestamp").to_numpy()
    return abc_lerobot_dataset.measure_episode_timing(episode_index, timestamps, fps)


def main(root: str, output_path: str, num_threads: int = 32) -> None:
    """Write the episode-timing sidecar for the ABC-130k dataset at ``root`` to ``output_path``."""
    dataset_root = epath.Path(os.path.expanduser(root))
    output = epath.Path(os.path.expanduser(output_path))
    if str(output).startswith(str(dataset_root).rstrip("/") + "/"):
        raise ValueError(f"Write the timing sidecar outside the dataset root {dataset_root}, got {output}.")
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    field_indices = lerobot_rl_dataset.read_sorted_episode_indices(str(dataset_root))

    timings = []
    with concurrent.futures.ThreadPoolExecutor(num_threads) as pool:
        for timing in pool.map(lambda episode_index: _measure(dataset_root, info, fps, episode_index), field_indices):
            timings.append(timing)
            if len(timings) % 10_000 == 0:
                logging.info("Measured %d / %d episodes.", len(timings), len(field_indices))

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(dataclasses.asdict(timing)) + "\n" for timing in timings))
    num_bursty = sum(timing.is_bursty for timing in timings)
    num_mistimed = sum(not timing.duration_matches_rate(fps) for timing in timings)
    logging.info("Wrote %d episodes to %s; %d are bursty, %d mistimed.", len(timings), output, num_bursty, num_mistimed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tyro.cli(main)
