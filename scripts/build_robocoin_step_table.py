# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Build the RoboCOIN step table from the per-frame subtask annotations shipped with the dataset.

RoboCOIN labels every frame with up to five concurrent subtask indices (`subtask_annotation`, one slot per
arm or object), resolved to text by `annotations/subtask_annotations.jsonl`. A step is a maximal run of frames
carrying one subtask; labels that overlap in time (typically one per arm) are merged into one step over their
union whose text lists each label, so the steps of an episode are non-overlapping and in time order as the
play-by-play tables require. Idle, abnormal and end markers (`SKIP_SUBTASK_INSTRUCTIONS`) and the null index are
not steps. Episodes are keyed as the RoboCOIN loader keys them: the repository folder name and the LeRobot
`episode_index`. The table lists every repository under the root; the recipe's own discovery (30 fps, allowed
robot types, held-out repos) decides which of them train.

Run it inside GCP (the data parquets are read column-wise from the bucket):
    python scripts/build_robocoin_step_table.py --root gs://YOUR-EU-DATA/lerobot/per_camera_reencoded/RoboCOIN \\
        --output-dirs <output dir>
"""

import argparse
import collections
from collections.abc import Sequence
import concurrent.futures
import dataclasses
import json
import logging
import posixpath
import time

import etils.epath as epath
import numpy as np
import pyarrow.parquet as pq

from optimist_data import argus_step_tables
from optimist_data.data_configs.lerobot_base import SKIP_SUBTASK_INSTRUCTIONS

NULL_LABEL = "null"
CAPTION_SEPARATOR = " | "


@dataclasses.dataclass(frozen=True)
class EpisodeSteps:
    episode_index: int
    num_frames: int
    caption: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    texts: tuple[str, ...]
    num_merged: int
    num_skipped_labels: int


def label_runs(annotation: np.ndarray, index: int) -> list[tuple[int, int]]:
    """`[start, end)` maximal runs of frames in which any slot of `annotation` `[frames, slots]` holds `index`."""
    active = np.any(annotation == index, axis=1)
    if not active.any():
        return []
    padded = np.concatenate([[False], active, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2], strict=True)]


def merge_overlapping(
    runs: Sequence[tuple[int, int, str]],
) -> tuple[list[tuple[int, int, str]], int]:
    """Union runs that overlap in time into one step naming each label; returns the steps and the merge count."""
    ordered = sorted(runs)
    merged: list[tuple[int, int, list[str]]] = []
    num_merged = 0
    for start, end, text in ordered:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), merged[-1][2] + [text])
            num_merged += 1
        else:
            merged.append((start, end, [text]))
    steps = []
    for start, end, texts in merged:
        distinct = list(dict.fromkeys(texts))
        steps.append((start, end, "; ".join(distinct)))
    return steps, num_merged


def episode_steps(
    annotation: np.ndarray, texts_by_index: dict[int, str], skipped: frozenset[str], episode_index: int, caption: str
) -> EpisodeSteps:
    runs = []
    num_skipped = 0
    for index in np.unique(annotation).tolist():
        text = texts_by_index.get(int(index))
        if text is None or text == NULL_LABEL:
            continue
        if text in skipped:
            num_skipped += 1
            continue
        runs.extend((start, end, text) for start, end in label_runs(annotation, int(index)))
    steps, num_merged = merge_overlapping(runs)
    return EpisodeSteps(
        episode_index=episode_index,
        num_frames=int(annotation.shape[0]),
        caption=_caption([caption]),
        starts=tuple(step[0] for step in steps),
        ends=tuple(step[1] for step in steps),
        texts=tuple(step[2] for step in steps),
        num_merged=num_merged,
        num_skipped_labels=num_skipped,
    )


def _read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in epath.Path(path).read_text().splitlines() if line.strip()]


def _caption(tasks: Sequence[str]) -> str:
    task = str(tasks[0]).strip() if tasks else ""
    return task.split(CAPTION_SEPARATOR)[0].strip()


def build_repo(root: str, repo: str, filesystem, workers: int) -> tuple[dict, list[EpisodeSteps], float]:
    """Steps of every episode of one repository, its metadata summary and its fps."""
    info = json.loads(epath.Path(posixpath.join(root, repo, "meta", "info.json")).read_text())
    episodes = _read_jsonl(posixpath.join(root, repo, "meta", "episodes.jsonl"))
    labels = _read_jsonl(posixpath.join(root, repo, "annotations", "subtask_annotations.jsonl"))
    texts_by_index = {int(label["subtask_index"]): str(label["subtask"]).strip() for label in labels}
    skipped = frozenset(SKIP_SUBTASK_INSTRUCTIONS)
    data_path = info["data_path"]
    bucket_relative = root.removeprefix("gs://")

    def one(episode: dict) -> EpisodeSteps:
        episode_index = int(episode["episode_index"])
        chunk = episode_index // int(info.get("chunks_size", 1000))
        parquet_path = posixpath.join(
            bucket_relative, repo, data_path.format(episode_chunk=chunk, episode_index=episode_index)
        )
        column = pq.read_table(parquet_path, filesystem=filesystem, columns=["subtask_annotation"]).column(0)
        annotation = np.asarray(column.to_pylist(), dtype=np.int64)
        if annotation.ndim == 1:
            annotation = annotation.reshape(annotation.shape[0], 1)
        if annotation.shape[0] != int(episode["length"]):
            raise ValueError(
                f"{repo} episode {episode_index}: parquet has {annotation.shape[0]} frames, meta says {episode['length']}."
            )
        tasks = episode.get("tasks", [])
        return episode_steps(annotation, texts_by_index, skipped, episode_index, str(tasks[0]) if tasks else "")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, episodes))
    summary = {
        "episodes": len(episodes),
        "fps": info["fps"],
        "steps": sum(len(result.starts) for result in results),
        "merged_overlaps": sum(result.num_merged for result in results),
        "skipped_label_kinds": sum(result.num_skipped_labels for result in results),
        "labels": len(labels),
    }
    return summary, results, float(info["fps"])


def assemble_table(per_repo: dict[str, tuple[list[EpisodeSteps], float]]) -> argus_step_tables.StepTable:
    repo_ids = tuple(sorted(per_repo))
    captions: dict[str, int] = {}
    episode_repo_index, episode_index, episode_num_frames, episode_fps, episode_caption_index = [], [], [], [], []
    step_episode_row, step_start, step_end, step_texts = [], [], [], []
    for repo_position, repo in enumerate(repo_ids):
        results, fps = per_repo[repo]
        for result in sorted(results, key=lambda item: item.episode_index):
            row = len(episode_index)
            episode_repo_index.append(repo_position)
            episode_index.append(result.episode_index)
            episode_num_frames.append(result.num_frames)
            episode_fps.append(fps)
            episode_caption_index.append(captions.setdefault(result.caption, len(captions)))
            for start, end, text in zip(result.starts, result.ends, result.texts, strict=True):
                step_episode_row.append(row)
                step_start.append(start)
                step_end.append(end)
                step_texts.append(text)
    return argus_step_tables.StepTable(
        dataset="robocoin",
        repo_ids=repo_ids,
        episode_repo_index=np.asarray(episode_repo_index, dtype=np.int32),
        episode_index=np.asarray(episode_index, dtype=np.int64),
        episode_num_frames=np.asarray(episode_num_frames, dtype=np.int32),
        episode_fps=np.asarray(episode_fps, dtype=np.float32),
        episode_caption_index=np.asarray(episode_caption_index, dtype=np.int32),
        captions=tuple(captions),
        step_episode_row=np.asarray(step_episode_row, dtype=np.int32),
        step_start_frame=np.asarray(step_start, dtype=np.int32),
        step_end_frame=np.asarray(step_end, dtype=np.int32),
        step_texts=tuple(step_texts),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-dirs", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--repo-workers", type=int, default=4)
    parser.add_argument("--limit-repos", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import pyarrow.fs as pafs

    filesystem = pafs.GcsFileSystem() if args.root.startswith("gs://") else pafs.LocalFileSystem()
    repos = sorted(
        posixpath.basename(path.rstrip("/"))
        for path in (str(child) for child in epath.Path(args.root).iterdir())
        if epath.Path(path).joinpath("meta", "info.json").exists()
    )
    if args.limit_repos:
        repos = repos[: args.limit_repos]
    if not repos:
        raise ValueError(f"No RoboCOIN repositories containing meta/info.json under {args.root}.")
    logging.info("%d repositories under %s", len(repos), args.root)
    summaries: dict[str, dict] = {}
    per_repo: dict[str, tuple[list[EpisodeSteps], float]] = {}
    started = time.time()

    def build(repo: str):
        return repo, build_repo(args.root, repo, filesystem, args.workers)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.repo_workers) as pool:
        for count, (repo, (summary, results, fps)) in enumerate(pool.map(build, repos), start=1):
            summaries[repo] = summary
            per_repo[repo] = (results, fps)
            logging.info("%d/%d %s: %s (%.0f s)", count, len(repos), repo, summary, time.time() - started)
    table = assemble_table(per_repo)
    fps_counts = collections.Counter(summary["fps"] for summary in summaries.values())
    for output_dir in args.output_dirs:
        epath.Path(output_dir).mkdir(parents=True, exist_ok=True)
        table.save(posixpath.join(output_dir, "robocoin.npz"))
        argus_step_tables.write_manifest(
            posixpath.join(output_dir, "robocoin_manifest.json"),
            [table],
            {"repos": summaries, "fps_counts": dict(fps_counts), "root": args.root},
        )
    logging.info("summary: %s; fps %s", table.summary(), dict(fps_counts))


if __name__ == "__main__":
    main()
