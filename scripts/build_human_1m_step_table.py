# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Build the Human-1M step table from the release's own timed steps.

Each shard of the copied slice (`<root>/<batch>/<shard>/`) stores its episodes' timed steps in
`meta/chunk_*/subtasks.parquet`: a start and end in seconds from the episode's first frame, at the nominal 30 fps, and
one imperative sentence that names the hand. This script turns them into frame ranges and writes
`<output-dir>/human_1m.npz`, the table `JointLeRobotDataConfig.argus_step_tables_dir` gives the video model its
per-step text from. Episodes with fewer than `MIN_TIMED_STEPS` steps are left out, as the loader leaves them out.

    uv run scripts/build_human_1m_step_table.py --output-dir gs://YOUR-EU-DATA/step_tables/argus_v1_flora_v1
"""

import argparse
import concurrent.futures
import dataclasses
import json
import logging
import os

from etils import epath
import numpy as np
import pandas as pd

import optimist_data.argus_step_tables as argus_step_tables
import optimist_data.human_1m_lerobot_dataset as human_1m

DATASET = "human_1m"
DEFAULT_ROOT = "gs://YOUR-EU-DATA/lerobot/human_1m_d0d4"


@dataclasses.dataclass(frozen=True)
class Episode:
    repo_id: str
    episode_index: int
    num_frames: int
    fps: float
    caption: str
    steps: tuple[tuple[int, int, str], ...]


def steps_in_frames(
    steps: list[tuple[float, float, str]], fps: float, num_frames: int
) -> tuple[tuple[int, int, str], ...]:
    """`(start_frame, end_frame, text)` of an episode's timed steps: in time order, non-overlapping, inside the
    episode, end exclusive. A step left without a frame or without text is dropped."""
    frames: list[tuple[int, int, str]] = []
    for start_seconds, end_seconds, text in sorted(steps, key=lambda step: (step[0], step[1])):
        start_frame = max(round(start_seconds * fps), frames[-1][1] if frames else 0)
        end_frame = min(round(end_seconds * fps), num_frames)
        if text.strip() and end_frame > start_frame:
            frames.append((start_frame, end_frame, text.strip()))
    return tuple(frames)


def episode_task_indices(shard: epath.Path) -> dict[int, int]:
    """Each episode's task index, read from the pose tables' rows (the episode metadata does not carry it)."""
    files = sorted((shard / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{shard} has no data files")
    rows = pd.concat(
        human_1m.read_parquet(path, ["episode_index", "task_index"]).drop_duplicates() for path in files
    ).drop_duplicates()
    if rows["episode_index"].duplicated().any():
        raise ValueError(f"{shard}: some episodes have more than one task")
    return {int(episode): int(task) for episode, task in zip(rows["episode_index"], rows["task_index"], strict=True)}


def shard_episodes(root: str, repo_id: str) -> list[Episode]:
    """The shard's episodes that carry at least `MIN_TIMED_STEPS` timed steps."""
    shard = epath.Path(os.path.expanduser(root))
    fps = float(json.loads((shard / "meta" / "info.json").read_text())["fps"])
    tasks = human_1m.task_texts(root)
    timed_steps = human_1m.timed_steps_by_episode(root)
    task_indices = episode_task_indices(shard)
    metadata_files = sorted((shard / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not metadata_files:
        raise FileNotFoundError(f"{root} has no episode metadata")
    lengths = pd.concat(human_1m.read_parquet(path, ["episode_index", "length"]) for path in metadata_files)
    episodes = []
    for episode_index, num_frames in zip(lengths["episode_index"].tolist(), lengths["length"].tolist(), strict=True):
        steps = timed_steps.get(episode_index, [])
        if len(steps) < human_1m.MIN_TIMED_STEPS:
            continue
        frames = steps_in_frames(steps, fps, num_frames)
        if not frames:
            raise ValueError(f"{repo_id} episode {episode_index} has no step left after converting to frames")
        caption = tasks[task_indices[episode_index]].strip()
        episodes.append(Episode(repo_id, episode_index, num_frames, fps, caption, frames))
    return episodes


def build_table(episodes: list[Episode]) -> argus_step_tables.StepTable:
    episodes = sorted(episodes, key=lambda episode: (episode.repo_id, episode.episode_index))
    repo_ids = tuple(sorted({episode.repo_id for episode in episodes}))
    captions = tuple(sorted({episode.caption for episode in episodes}))
    repo_position = {repo_id: position for position, repo_id in enumerate(repo_ids)}
    caption_position = {caption: position for position, caption in enumerate(captions)}
    flat_steps = [step for episode in episodes for step in episode.steps]
    return argus_step_tables.StepTable(
        dataset=DATASET,
        repo_ids=repo_ids,
        episode_repo_index=np.array([repo_position[episode.repo_id] for episode in episodes], dtype=np.int32),
        episode_index=np.array([episode.episode_index for episode in episodes], dtype=np.int64),
        episode_num_frames=np.array([episode.num_frames for episode in episodes], dtype=np.int32),
        episode_fps=np.array([episode.fps for episode in episodes], dtype=np.float32),
        episode_caption_index=np.array([caption_position[episode.caption] for episode in episodes], dtype=np.int32),
        captions=captions,
        step_episode_row=np.array([row for row, episode in enumerate(episodes) for _ in episode.steps], dtype=np.int32),
        step_start_frame=np.array([start for start, _, _ in flat_steps], dtype=np.int32),
        step_end_frame=np.array([end for _, end, _ in flat_steps], dtype=np.int32),
        step_texts=tuple(text for _, _, text in flat_steps),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="The copied slice: <root>/<batch>/<shard>/.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    specs = human_1m.discover_human_1m_specs(args.root)
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        per_shard = list(pool.map(lambda spec: shard_episodes(spec.root, spec.repo_id), specs))
    episodes = [episode for shard in per_shard for episode in shard]
    table = build_table(episodes)
    output_path = f"{args.output_dir.rstrip('/')}/{DATASET}.npz"
    table.save(output_path)
    hours = sum(episode.num_frames / episode.fps for episode in episodes) / 3600
    logging.info(
        "Wrote %s: %d shards, %d episodes (%.0f h), %d steps",
        output_path,
        len(specs),
        len(episodes),
        hours,
        table.num_steps,
    )


if __name__ == "__main__":
    main()
