"""Join the Argus play-by-play labels onto our four labelled datasets and write one step table per dataset.

The local Argus label corpus stores, per labelled episode,
dense motor-step annotations (`source == "argus:sol61:dense"`, level 1) as `[start, end)` frame ranges on the
Argus clock. This script keys them to the episodes our training loaders read and writes
`optimist_data.argus_step_tables.StepTable`s:

* AgiBot World Beta: Argus labelled the composite repack tree (`agibot_beta_task_<id>[_pNN]`, by episode
  index), but the training recipes read the per-camera row tree, which splits large tasks into
  `task_<id>_sNN` shards with a different episode order. Episodes are matched across the trees inside each
  task by their (length, task string, annotated action segments) signature.
* AgiBot World 2026: identity on (repo, episode index); Argus repo `agibot26_<paradigm>_<env>_<task>_<session>`
  is loader repo `agibot_<paradigm>_<env>_<task>_<session>`.
* MolmoAct2-BimanualYAM: identity on episode index (Argus repo `molmo_yam_v3`).
* ABC-130k: Argus `stem` is our episode `uuid`. Three clock cases, decided by our length minus theirs:
  within `ABC_SAME_CLOCK_TOLERANCE_FRAMES` the clocks agree; ours shorter means our episode is a prefix of
  theirs (labels past our end are clipped or dropped); ours longer means a 60 Hz recording that our dataset
  declares at 30 fps, so frames rescale by our length over theirs.

Every episode of the loader's tree is a row of its table; episodes without labels have no steps. Captions are
our dataset's task string cut at the first " | ".

Under `--argus-stage-dir`, supply <pool>/*/*/<repo>/meta/loong/annotations/*/*.parquet for each selected
pool (agibot_beta, agibot26, molmo, abc130k). The raw Sol JSON answers are separate inputs for the arm pass.
The default local metadata layout under `--ours-dir` is:

* agibot_beta_row/<task> and agibot_beta_repack/<repo>, each a v3 metadata tree
* il/<paradigm>/<environment>/<task>/<session>/meta/{info.json,episodes.jsonl}
* molmo/episodes.parquet (episode_index, length, tasks) and the molmo/ v3 metadata tree
* abc/{episodes.jsonl,episode_index.json,meta/info.json}

A v3 metadata tree contains meta/info.json and meta/episodes/chunk-*/file-*.parquet. To use a separate
training tree, specify its local or gs:// root with --agibot-beta-row-root, --agibot-beta-repack-root,
--agibot-world-root, --molmo-yam-root or --abc-root. The World episodes.jsonl, Molmo episodes.parquet
and ABC episodes.jsonl and episode_index.json still come from --ours-dir. The builder rereads metadata
on every run. It writes agibot_beta_episodes.json and abc_episodes.json under --meta-cache-dir for
the corresponding arm pass (data_pipeline/argus_step_tables/arm_pass/build_step_arms.py --episodes-json).

Usage:
    python scripts/build_argus_step_tables.py \
        --argus-stage-dir <local annotation pools> \
        --ours-dir <metadata of the datasets the loaders read> \
        --meta-cache-dir <scratch dir> \
        --output-dirs <output dir>
"""

from collections.abc import Callable, Sequence
import concurrent.futures
import dataclasses
import glob
import json
import os
import pathlib
import re
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import tyro

from optimist_data import argus_step_tables

PLAY_BY_PLAY_SOURCE = "argus:sol61:dense"
PLAY_BY_PLAY_LEVEL = 1
CAPTION_SEPARATOR = " | "

ABC_SAME_CLOCK_TOLERANCE_FRAMES = 30
ABC_CLOCK_SAME = "same_clock"
ABC_CLOCK_PREFIX = "ours_shorter_prefix"
ABC_CLOCK_RESCALED = "ours_longer_rescaled"

AGIBOT_WORLD_PARADIGMS = ("ImitationLearning", "RichInteraction")

# Pool directory and labelled-episode count reported by the Argus campaign.
ARGUS_POOLS = {
    "agibot_beta": ("agibot_beta", 139_884),
    "agibot_world": ("agibot26", 9_340),
    "molmo_yam": ("molmo", 28_658),
    "abc": ("abc130k", 130_621),
}
# Relative deviation from the campaign's labelled-episode count that still passes.
LABELLED_COUNT_TOLERANCE = 0.01


# =============================================================================
# Join logic (pure functions)
# =============================================================================


def caption_from_task(task: str) -> str:
    """Our task string cut at the first " | " (AgiBot Beta appends an initial-position description)."""
    caption = task.split(CAPTION_SEPARATOR, 1)[0].strip()
    if not caption:
        raise ValueError(f"Task string {task!r} has an empty caption.")
    return caption


def classify_abc_clock(our_num_frames: int, their_num_frames: int) -> str:
    """Which of the three ABC clock cases an episode is in (see the module docstring)."""
    difference = our_num_frames - their_num_frames
    if abs(difference) <= ABC_SAME_CLOCK_TOLERANCE_FRAMES:
        return ABC_CLOCK_SAME
    if difference < 0:
        return ABC_CLOCK_PREFIX
    return ABC_CLOCK_RESCALED


def remap_abc_frames(
    frames: np.ndarray, clock_case: np.ndarray, our_num_frames: np.ndarray, their_num_frames: np.ndarray
) -> np.ndarray:
    """Argus frames of ABC steps on our clock (not yet clipped to our episode); arguments are per step."""
    frames = np.asarray(frames, dtype=np.int64)
    clock_case = np.asarray(clock_case)
    known = np.isin(clock_case, (ABC_CLOCK_SAME, ABC_CLOCK_PREFIX, ABC_CLOCK_RESCALED))
    if not np.all(known):
        raise ValueError(f"Unknown ABC clock cases {sorted(set(clock_case[~known].tolist()))}.")
    rescaled = clock_case == ABC_CLOCK_RESCALED
    scale = np.asarray(our_num_frames, dtype=np.float64) / np.asarray(their_num_frames, dtype=np.float64)
    return np.where(rescaled, np.rint(frames * scale), frames).astype(np.int64)


@dataclasses.dataclass
class NormalizationCounts:
    """What `normalize_steps` changed."""

    input_steps: int = 0
    reordered_episodes: int = 0
    clipped_at_episode_end: int = 0
    dropped_past_episode_end: int = 0
    trimmed_overlaps: int = 0
    dropped_overlaps: int = 0
    dropped_empty: int = 0
    dropped_empty_text: int = 0

    def add(self, other: "NormalizationCounts") -> None:
        for field in dataclasses.fields(self):
            setattr(self, field.name, getattr(self, field.name) + getattr(other, field.name))


def normalize_steps(
    episode_row: np.ndarray,
    start_frame: np.ndarray,
    end_frame: np.ndarray,
    texts: np.ndarray,
    episode_num_frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, NormalizationCounts]:
    """Make steps valid for a `StepTable`: grouped by episode, time-ordered, inside the episode, non-overlapping.

    `start_frame`/`end_frame` are `[start, end)` on our clock. Steps are sorted by (episode, start, end);
    ends past the episode are clipped (steps starting at or past it dropped); a step starting before an earlier
    step of its episode ends starts at that end instead (dropped if nothing is left); empty-text steps are dropped.
    Returns the kept steps' episode rows, starts, ends, texts and the counts of every change.
    """
    counts = NormalizationCounts(input_steps=len(episode_row))
    episode_row = np.asarray(episode_row, dtype=np.int64)
    start_frame = np.asarray(start_frame, dtype=np.int64)
    end_frame = np.asarray(end_frame, dtype=np.int64)
    texts = np.asarray([str(text).strip() for text in texts], dtype=object)

    by_episode = np.argsort(episode_row, kind="stable")
    order = by_episode[np.lexsort((end_frame[by_episode], start_frame[by_episode], episode_row[by_episode]))]
    out_of_time_order = order != by_episode
    if np.any(out_of_time_order):
        counts.reordered_episodes = int(np.unique(episode_row[order][out_of_time_order]).size)
    episode_row, start_frame, end_frame, texts = episode_row[order], start_frame[order], end_frame[order], texts[order]

    has_text = np.asarray([bool(text) for text in texts], dtype=bool)
    counts.dropped_empty_text = int((~has_text).sum())

    num_frames = np.asarray(episode_num_frames, dtype=np.int64)[episode_row]
    start_frame = np.maximum(start_frame, 0)
    past_end = start_frame >= num_frames
    counts.dropped_past_episode_end = int((past_end & has_text).sum())
    clipped = (end_frame > num_frames) & ~past_end & has_text
    counts.clipped_at_episode_end = int(clipped.sum())
    end_frame = np.minimum(end_frame, num_frames)
    empty = (end_frame <= start_frame) & ~past_end & has_text
    counts.dropped_empty = int(empty.sum())
    keep = has_text & ~past_end & ~empty
    episode_row, start_frame, end_frame, texts = episode_row[keep], start_frame[keep], end_frame[keep], texts[keep]

    if len(episode_row):
        running_end = pd.Series(end_frame).groupby(episode_row).cummax().to_numpy()
        previous_end = np.full(len(episode_row), np.iinfo(np.int64).min)
        same_episode = episode_row[1:] == episode_row[:-1]
        previous_end[1:] = np.where(same_episode, running_end[:-1], np.iinfo(np.int64).min)
        overlapping = start_frame < previous_end
        new_start = np.where(overlapping, previous_end, start_frame)
        swallowed = overlapping & (new_start >= end_frame)
        counts.dropped_overlaps = int(swallowed.sum())
        counts.trimmed_overlaps = int((overlapping & ~swallowed).sum())
        keep = ~swallowed
        episode_row, start_frame, end_frame, texts = (
            episode_row[keep],
            new_start[keep],
            end_frame[keep],
            texts[keep],
        )
    return episode_row, start_frame, end_frame, texts, counts


def consecutive_duplicate_text_count(episode_row: np.ndarray, texts: np.ndarray) -> int:
    """Number of steps whose text repeats the previous step's text in the same episode."""
    if len(texts) < 2:
        return 0
    same_episode = episode_row[1:] == episode_row[:-1]
    same_text = np.asarray(texts[1:] == texts[:-1], dtype=bool)
    return int((same_episode & same_text).sum())


def build_step_table(
    dataset: str,
    episodes: pd.DataFrame,
    steps: pd.DataFrame,
) -> tuple[argus_step_tables.StepTable, dict[str, Any]]:
    """Assemble one dataset's table.

    `episodes`: one row per loader episode with `repo_id`, `episode_index`, `num_frames`, `fps`, `task`.
    `steps`: `repo_id`, `episode_index`, `start_frame`, `end_frame` (exclusive, our clock), `text`; every step
    must name an episode of `episodes`.
    """
    episodes = episodes.sort_values(["repo_id", "episode_index"], kind="stable").reset_index(drop=True)
    if episodes.duplicated(["repo_id", "episode_index"]).any():
        raise ValueError(f"{dataset}: duplicate (repo_id, episode_index) episodes.")
    repo_ids = tuple(sorted(episodes.repo_id.unique()))
    repo_position = {repo_id: position for position, repo_id in enumerate(repo_ids)}
    captions_per_episode = episodes.task.map(caption_from_task)
    captions = tuple(sorted(captions_per_episode.unique()))
    caption_position = {caption: position for position, caption in enumerate(captions)}

    episode_key = pd.MultiIndex.from_frame(episodes[["repo_id", "episode_index"]])
    step_key = pd.MultiIndex.from_frame(steps[["repo_id", "episode_index"]].astype({"episode_index": np.int64}))
    step_episode_row = episode_key.get_indexer(step_key)
    if np.any(step_episode_row < 0):
        missing = (
            steps[step_episode_row < 0][["repo_id", "episode_index"]].drop_duplicates().head(5).to_numpy().tolist()
        )
        raise ValueError(f"{dataset}: steps name episodes the loader tree lacks, e.g. {missing}.")

    num_frames = episodes.num_frames.to_numpy(np.int64)
    rows, starts, ends, texts, counts = normalize_steps(
        step_episode_row,
        steps.start_frame.to_numpy(),
        steps.end_frame.to_numpy(),
        steps.text.to_numpy(dtype=object),
        num_frames,
    )
    table = argus_step_tables.StepTable(
        dataset=dataset,
        repo_ids=repo_ids,
        episode_repo_index=episodes.repo_id.map(repo_position).to_numpy(np.int32),
        episode_index=episodes.episode_index.to_numpy(np.int64),
        episode_num_frames=num_frames.astype(np.int32),
        episode_fps=episodes.fps.to_numpy(np.float32),
        episode_caption_index=captions_per_episode.map(caption_position).to_numpy(np.int32),
        captions=captions,
        step_episode_row=rows.astype(np.int32),
        step_start_frame=starts.astype(np.int32),
        step_end_frame=ends.astype(np.int32),
        step_texts=tuple(texts.tolist()),
    )
    stats = {
        "normalization": dataclasses.asdict(counts),
        "consecutive_duplicate_texts": consecutive_duplicate_text_count(rows, texts),
        "distinct_step_texts": len(set(texts.tolist())),
        "distinct_captions": len(captions),
    }
    return table, stats


# =============================================================================
# Argus tables
# =============================================================================


def read_argus_pool(stage_dir: str, pool: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every labelled row and play-by-play step of one Argus pool.

    Returns `(rows, steps)`: rows hold `repo`, `episode_index`, `stem`, `their_num_frames` (end of the level-0
    task-string annotation, else the latest annotation end); steps hold `row` (into rows), `start`, `end`,
    `text`.
    """
    paths = sorted(
        glob.glob(os.path.join(stage_dir, pool, "*", "*", "*", "meta", "loong", "annotations", "*", "*.parquet"))
    )
    if not paths:
        raise FileNotFoundError(f"No Argus tables for pool {pool!r} under {stage_dir}.")
    row_frames, step_frames = [], []
    row_offset = 0
    for path in paths:
        repo = pathlib.Path(path).parents[4].name
        table = pq.read_table(path, columns=["episode_index", "stem", "annotations"])
        annotations = table.column("annotations").combine_chunks()
        parents = pc.list_parent_indices(annotations).to_numpy()
        flat = pc.list_flatten(annotations)
        source = flat.field("source")
        level = flat.field("level").to_numpy(zero_copy_only=False)
        given = flat.field("given").to_numpy(zero_copy_only=False)
        start = flat.field("start").to_numpy(zero_copy_only=False)
        end = flat.field("end").to_numpy(zero_copy_only=False)
        num_rows = table.num_rows

        latest_end = np.full(num_rows, -1, dtype=np.int64)
        np.maximum.at(latest_end, parents, end)
        task_string_end = np.full(num_rows, -1, dtype=np.int64)
        is_task_string = pc.equal(source, "task_string").to_numpy(zero_copy_only=False) & (level == 0)
        np.maximum.at(task_string_end, parents[is_task_string], end[is_task_string])
        their_num_frames = np.where(task_string_end >= 0, task_string_end, latest_end)

        is_step = pc.equal(source, PLAY_BY_PLAY_SOURCE).to_numpy(zero_copy_only=False)
        is_step &= (level == PLAY_BY_PLAY_LEVEL) & ~given
        row_frames.append(
            pd.DataFrame(
                {
                    "repo": repo,
                    "episode_index": table.column("episode_index").to_numpy(),
                    "stem": table.column("stem").to_pylist(),
                    "their_num_frames": their_num_frames,
                }
            )
        )
        step_frames.append(
            pd.DataFrame(
                {
                    "row": parents[is_step] + row_offset,
                    "start": start[is_step],
                    "end": end[is_step],
                    "text": flat.field("text").filter(pa.array(is_step)).to_pylist(),
                }
            )
        )
        row_offset += num_rows
    rows = pd.concat(row_frames, ignore_index=True)
    steps = pd.concat(step_frames, ignore_index=True)
    labelled = np.zeros(len(rows), dtype=bool)
    labelled[steps.row.to_numpy()] = True
    rows["has_steps"] = labelled
    return rows, steps


# =============================================================================
# Our episode metadata (small META files only)
# =============================================================================


def _gcs_filesystem() -> Any:
    import gcsfs

    return gcsfs.GCSFileSystem()


def _metadata_paths(pattern: str) -> list[str]:
    if pattern.startswith("gs://"):
        return sorted("gs://" + path for path in _gcs_filesystem().glob(pattern.removeprefix("gs://")))
    return sorted(glob.glob(pattern))


def read_v3_episode_columns(dataset_root: str, columns: Sequence[str]) -> pd.DataFrame:
    """Read selected v3 metadata columns, coalescing remote range reads."""
    import pyarrow.fs as pafs

    paths = _metadata_paths(f"{dataset_root}/meta/episodes/chunk-*/file-*.parquet")
    if not paths:
        raise FileNotFoundError(f"No v3 episode metadata under {dataset_root}.")
    filesystem = pafs.GcsFileSystem() if dataset_root.startswith("gs://") else pafs.LocalFileSystem()
    frames = [
        pq.read_table(
            path.removeprefix("gs://"), filesystem=filesystem, columns=list(columns), pre_buffer=True
        ).to_pandas()
        for path in paths
    ]
    return pd.concat(frames, ignore_index=True)


def _metadata_fps(root: str, episodes: pd.DataFrame) -> float:
    path = f"{root}/meta/info.json"
    if path.startswith("gs://"):
        with _gcs_filesystem().open(path.removeprefix("gs://"), "r") as handle:
            info = json.load(handle)
    else:
        info = json.loads(pathlib.Path(path).read_text())
    if len(episodes) != int(info["total_episodes"]):
        raise ValueError(f"{root}: {len(episodes)} episodes, info.json says {info['total_episodes']}.")
    if episodes.episode_index.isna().any() or episodes.episode_index.duplicated().any():
        raise ValueError(f"{root}: missing or duplicate episode index.")
    fps = float(info["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{root}: invalid fps {fps}.")
    return fps


def _parallel_map(function: Callable[[Any], pd.DataFrame], items: Sequence[Any]) -> pd.DataFrame:
    frames = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        for count, frame in enumerate(executor.map(function, items), start=1):
            frames.append(frame)
            if count % 50 == 0 or count == len(items):
                print(f"  read {count}/{len(items)} dataset directories", flush=True)
    return pd.concat(frames, ignore_index=True)


def _first_task(tasks: Any) -> str:
    if isinstance(tasks, str):
        return tasks
    tasks = list(tasks)
    if len(tasks) != 1:
        raise ValueError(f"Expected exactly one task per episode, got {tasks!r}.")
    return str(tasks[0])


def _action_config_signature(action_config: Any) -> str:
    segments = [] if action_config is None else list(action_config)
    return json.dumps(
        [
            [int(segment["start_frame"]), int(segment["end_frame"]), str(segment.get("action_text", ""))]
            for segment in segments
        ]
    )


def agibot_beta_episodes(root: str, *, repack: bool) -> pd.DataFrame:
    """Read a Beta tree for the one-to-one signature join, retaining the original repo names on the labelled side."""

    def one(info: str) -> pd.DataFrame:
        task_root = info.removesuffix("/meta/info.json")
        name = task_root.rsplit("/", 1)[1]
        frame = read_v3_episode_columns(task_root, ["episode_index", "length", "tasks", "action_config"])
        fps = _metadata_fps(task_root, frame)
        return pd.DataFrame(
            {
                **({"repo": name} if repack else {"repo_id": f"agibot_beta_{name}", "fps": fps}),
                "base_task": re.sub(r"_[ps]\d+$", "", name.removeprefix("agibot_beta_")),
                "episode_index": frame.episode_index.astype(np.int64),
                "num_frames": frame.length.astype(np.int64),
                "task": frame.tasks.map(_first_task),
                "signature": frame.action_config.map(_action_config_signature),
            }
        )

    paths = _metadata_paths(f"{root}/*/meta/info.json")
    if not paths:
        raise FileNotFoundError(f"No Beta task metadata under {root}.")
    return _parallel_map(one, paths)


def agibot_world_episodes(ours_dir: str, root: str) -> pd.DataFrame:
    """Read local episodes.jsonl files and validate them against the selected training metadata."""
    leaves = [
        path.removesuffix("/meta/info.json")
        for paradigm in AGIBOT_WORLD_PARADIGMS
        for path in _metadata_paths(f"{root}/{paradigm}/*/*/*/meta/info.json")
    ]
    if not leaves:
        raise FileNotFoundError(f"No AgiBot World leaf metadata under {root}.")

    def one(leaf_root: str) -> pd.DataFrame:
        relative = leaf_root.removeprefix(root + "/")
        frame = pd.read_json(os.path.join(ours_dir, "il", relative, "meta", "episodes.jsonl"), lines=True)
        return pd.DataFrame(
            {
                "repo_id": "agibot_" + relative.replace("/", "_"),
                "episode_index": frame.episode_index.astype(np.int64),
                "num_frames": frame.length.astype(np.int64),
                "fps": _metadata_fps(leaf_root, frame),
                "task": frame.tasks.map(_first_task),
            }
        )

    return _parallel_map(one, leaves)


def molmo_yam_episodes(ours_dir: str, root: str) -> pd.DataFrame:
    """Check the local MolmoAct2 task dump against the episode lengths in the training tree."""
    cached = pd.read_parquet(os.path.join(ours_dir, "molmo", "episodes.parquet"))
    training = read_v3_episode_columns(root, ["episode_index", "length"])
    merged = cached.merge(
        training, on="episode_index", how="outer", suffixes=("_cached", "_training"), validate="one_to_one"
    )
    if merged.isna().any().any() or not (merged.length_cached == merged.length_training).all():
        raise ValueError("Cached MolmoAct2 episode metadata disagrees with the re-encoded training tree.")
    return pd.DataFrame(
        {
            "repo_id": "molmo_yam",
            "episode_index": cached.episode_index.astype(np.int64),
            "num_frames": cached.length.astype(np.int64),
            "fps": _metadata_fps(root, training),
            "task": cached.tasks.map(_first_task),
        }
    )


def abc_episodes(ours_dir: str, root: str) -> pd.DataFrame:
    """Join ABC's local episodes to their distinct UUIDs, checking the training episode count."""
    episodes = pd.read_json(os.path.join(ours_dir, "abc", "episodes.jsonl"), lines=True)
    uuids = pd.DataFrame(json.loads(pathlib.Path(ours_dir, "abc", "episode_index.json").read_text()))
    merged = episodes[["episode_index", "length", "tasks"]].merge(
        uuids[["episode_index", "uuid"]], on="episode_index", how="left", validate="one_to_one"
    )
    if (
        merged.uuid.isna().any()
        or merged.uuid.duplicated().any()
        or not merged.uuid.map(lambda value: isinstance(value, str) and bool(value.strip())).all()
    ):
        raise ValueError("ABC episodes need one distinct uuid each.")
    return pd.DataFrame(
        {
            "repo_id": "abc_130k",
            "episode_index": merged.episode_index.astype(np.int64),
            "num_frames": merged.length.astype(np.int64),
            "fps": _metadata_fps(root, episodes),
            "task": merged.tasks.map(_first_task),
            "uuid": merged.uuid,
        }
    )


# =============================================================================
# Per-dataset joins
# =============================================================================


def _argus_steps_for(rows: pd.DataFrame, steps: pd.DataFrame, row_keys: pd.DataFrame) -> pd.DataFrame:
    """Steps of the Argus rows selected by `row_keys` (columns `row`, `repo_id`, `episode_index`)."""
    joined = steps.merge(row_keys, on="row", how="inner")
    return joined.rename(columns={"start": "start_frame", "end": "end_frame"})[
        ["repo_id", "episode_index", "start_frame", "end_frame", "text", "row"]
    ]


def join_identity(
    dataset: str, episodes: pd.DataFrame, rows: pd.DataFrame, steps: pd.DataFrame, repo_map: Callable[[str], str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Steps keyed by (loader repo, episode index) for datasets that share Argus's episode identity."""
    labelled = rows[rows.has_steps].assign(repo_id=lambda frame: frame.repo.map(repo_map))
    keys = pd.MultiIndex.from_frame(episodes[["repo_id", "episode_index"]])
    found = keys.get_indexer(pd.MultiIndex.from_frame(labelled[["repo_id", "episode_index"]]))
    lengths = episodes.num_frames.to_numpy()
    matched = labelled[found >= 0].assign(our_num_frames=lengths[found[found >= 0]])
    length_difference = matched.our_num_frames - matched.their_num_frames
    stats = {
        "argus_rows": len(rows),
        "argus_labelled_rows": len(labelled),
        "argus_labelled_rows_without_our_episode": int((found < 0).sum()),
        "length_equal": int((length_difference == 0).sum()),
        "length_differs": int((length_difference != 0).sum()),
        "length_difference_abs_max": int(length_difference.abs().max()) if len(matched) else 0,
    }
    if stats["argus_labelled_rows_without_our_episode"]:
        print(f"[{dataset}] labelled Argus rows without our episode:", labelled[found < 0].head(5).to_numpy().tolist())
    keys_frame = pd.DataFrame(
        {"row": matched.index, "repo_id": matched.repo_id, "episode_index": matched.episode_index}
    )
    return _argus_steps_for(rows, steps, keys_frame), stats


def match_agibot_beta_episodes(repack: pd.DataFrame, row_tree: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map repack-tree episodes to row-tree episodes within each base task by (length, task, segments).

    Returns `repo`, `episode_index` (repack) with `repo_id`, `row_episode_index` (row tree) for every
    signature that occurs exactly once on both sides, and the counts of unmatched or ambiguous episodes.
    """
    key = ["base_task", "num_frames", "task", "signature"]
    repack_counts = repack.groupby(key).size().rename("repack_count")
    row_counts = row_tree.groupby(key).size().rename("row_count")
    merged = repack.merge(row_tree.rename(columns={"episode_index": "row_episode_index"}), on=key, how="left")
    merged = merged.join(repack_counts, on=key).join(row_counts, on=key)
    unique = (merged.repack_count == 1) & (merged.row_count == 1)
    mapping = merged[unique][["repo", "episode_index", "repo_id", "row_episode_index"]].reset_index(drop=True)
    repack_side = repack.join(repack_counts, on=key).join(row_counts, on=key)
    stats = {
        "repack_episodes": len(repack),
        "row_tree_episodes": len(row_tree),
        "matched_one_to_one": len(mapping),
        "repack_without_row_match": int(repack_side.row_count.isna().sum()),
        "ambiguous_signature_repack_episodes": int(
            ((repack_side.repack_count > 1) | (repack_side.row_count > 1)).sum()
        ),
    }
    return mapping, stats


def join_agibot_beta(
    episodes: pd.DataFrame, repack: pd.DataFrame, rows: pd.DataFrame, steps: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, str]]:
    mapping, stats = match_agibot_beta_episodes(repack, episodes)
    labelled = rows[rows.has_steps]
    linked = labelled.reset_index().merge(mapping, on=["repo", "episode_index"], how="left")
    unmatched = linked.repo_id.isna()
    stats["argus_rows"] = len(rows)
    stats["argus_labelled_rows"] = len(labelled)
    stats["argus_labelled_rows_without_row_tree_episode"] = int(unmatched.sum())
    linked = linked[~unmatched]
    lengths = episodes.set_index(["repo_id", "episode_index"]).num_frames
    our_lengths = lengths.reindex(pd.MultiIndex.from_arrays([linked.repo_id, linked.row_episode_index])).to_numpy()
    stats["length_differs"] = int((our_lengths != linked.their_num_frames.to_numpy()).sum())
    keys_frame = pd.DataFrame(
        {"row": linked["index"], "repo_id": linked.repo_id, "episode_index": linked.row_episode_index.astype(np.int64)}
    )
    stems = {
        f"{entry.repo_id}/{int(entry.row_episode_index)}": f"{entry.repo}_{entry.episode_index:06d}"
        for entry in mapping.itertuples(index=False)
    }
    return _argus_steps_for(rows, steps, keys_frame), stats, stems


def join_abc(
    episodes: pd.DataFrame, rows: pd.DataFrame, steps: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """ABC steps on our clock; also returns the linked Argus rows with their clock case."""
    labelled = rows[rows.has_steps]
    if labelled.stem.duplicated().any():
        raise ValueError(f"ABC: {int(labelled.stem.duplicated().sum())} labelled Argus stems repeat.")
    linked = labelled.reset_index().merge(
        episodes[["uuid", "episode_index", "num_frames"]].rename(
            columns={"episode_index": "our_episode_index", "num_frames": "our_num_frames"}
        ),
        left_on="stem",
        right_on="uuid",
        how="inner",
    )
    linked["clock_case"] = [
        classify_abc_clock(int(ours), int(theirs))
        for ours, theirs in zip(linked.our_num_frames, linked.their_num_frames, strict=True)
    ]
    keys_frame = pd.DataFrame(
        {
            "row": linked["index"],
            "repo_id": "abc_130k",
            "episode_index": linked.our_episode_index.astype(np.int64),
        }
    )
    joined = _argus_steps_for(rows, steps, keys_frame)
    per_row = linked.set_index("index")
    clock_case = per_row.clock_case.reindex(joined.row).to_numpy()
    ours = per_row.our_num_frames.reindex(joined.row).to_numpy(np.float64)
    theirs = per_row.their_num_frames.reindex(joined.row).to_numpy(np.float64)
    joined["start_frame"] = remap_abc_frames(joined.start_frame.to_numpy(), clock_case, ours, theirs)
    joined["end_frame"] = remap_abc_frames(joined.end_frame.to_numpy(), clock_case, ours, theirs)
    joined["clock_case"] = clock_case

    ratio = linked.our_num_frames / linked.their_num_frames
    rescaled_ratio = ratio[linked.clock_case == ABC_CLOCK_RESCALED]
    stats = {
        "argus_rows": len(rows),
        "argus_labelled_rows": len(labelled),
        "argus_labelled_rows_without_our_episode": int(len(labelled) - len(linked)),
        "clock_case_episodes": linked.clock_case.value_counts().to_dict(),
        "rescaled_length_ratio_bands": {
            "below_1.5": int((rescaled_ratio < 1.5).sum()),
            "1.5_to_1.9": int(((rescaled_ratio >= 1.5) & (rescaled_ratio < 1.9)).sum()),
            "1.9_to_2.05": int(((rescaled_ratio >= 1.9) & (rescaled_ratio <= 2.05)).sum()),
            "above_2.05": int((rescaled_ratio > 2.05).sum()),
        },
        "prefix_clock_steps_past_our_end": int(
            ((joined.clock_case == ABC_CLOCK_PREFIX) & (joined.end_frame > ours)).sum()
        ),
        "same_clock_steps_past_our_end": int(((joined.clock_case == ABC_CLOCK_SAME) & (joined.end_frame > ours)).sum()),
    }
    return joined, stats, linked


# =============================================================================
# Checks and reporting
# =============================================================================


def check_labelled_count(table: argus_step_tables.StepTable) -> dict[str, Any]:
    expected = ARGUS_POOLS[table.dataset][1]
    labelled = int(np.unique(table.step_episode_row).size)
    deviation = (labelled - expected) / expected
    print(f"[{table.dataset}] labelled episodes {labelled:,} vs campaign {expected:,} ({deviation:+.3%})")
    if abs(deviation) > LABELLED_COUNT_TOLERANCE:
        raise ValueError(f"{table.dataset}: labelled count {labelled} deviates {deviation:+.2%} from {expected}.")
    return {"labelled": labelled, "expected": expected, "relative_deviation": deviation}


def check_steps(table: argus_step_tables.StepTable) -> dict[str, Any]:
    """Coverage and gap statistics (validity itself is enforced by `StepTable`)."""
    bounds = table.episode_step_slices()
    labelled = bounds[:, 1] > bounds[:, 0]
    same_episode = table.step_episode_row[1:] == table.step_episode_row[:-1]
    gaps = (table.step_start_frame[1:] - table.step_end_frame[:-1])[same_episode]
    fps = table.episode_fps[table.step_episode_row]
    step_seconds = (table.step_end_frame - table.step_start_frame) / fps
    labelled_episode_seconds = float(np.sum(table.episode_num_frames[labelled] / table.episode_fps[labelled]))
    return {
        "episodes": table.num_episodes,
        "labelled_episodes": int(labelled.sum()),
        "steps": table.num_steps,
        "labelled_hours": float(step_seconds.sum() / 3600.0),
        "mean_step_seconds": float(step_seconds.mean()) if table.num_steps else 0.0,
        "median_step_seconds": float(np.median(step_seconds)) if table.num_steps else 0.0,
        "covered_fraction_of_labelled_episode_time": float(step_seconds.sum() / labelled_episode_seconds)
        if labelled_episode_seconds
        else 0.0,
        "gaps_between_steps": int((gaps > 0).sum()),
        "gap_frames_total": int(gaps[gaps > 0].sum()),
    }


def spot_check_abc_rescaled(
    linked: pd.DataFrame, table: argus_step_tables.StepTable, rows: pd.DataFrame, steps: pd.DataFrame, seed: int = 0
) -> None:
    rescaled = linked[linked.clock_case == ABC_CLOCK_RESCALED]
    picks = rescaled.sample(n=min(5, len(rescaled)), random_state=seed)
    bounds = table.episode_step_slices()
    row_of_episode = {int(index): row for row, index in enumerate(table.episode_index)}
    print("\nABC 60 Hz spot check (frames; ours = argus x our_len / their_len):")
    for _, pick in picks.iterrows():
        argus_steps = steps[steps.row == pick["index"]].sort_values("start")
        episode_row = row_of_episode[int(pick.our_episode_index)]
        first, last = bounds[episode_row]
        print(
            f"  uuid {pick.stem} episode {int(pick.our_episode_index)}: argus len {int(pick.their_num_frames)}, "
            f"ours {int(pick.our_num_frames)} (x{pick.our_num_frames / pick.their_num_frames:.3f})"
        )
        print(
            f"    argus first [{argus_steps.start.iloc[0]}, {argus_steps.end.iloc[0]}) last "
            f"[{argus_steps.start.iloc[-1]}, {argus_steps.end.iloc[-1]}) -> ours first "
            f"[{table.step_start_frame[first]}, {table.step_end_frame[first]}) last "
            f"[{table.step_start_frame[last - 1]}, {table.step_end_frame[last - 1]}): {table.step_texts[last - 1]!r}"
        )


def print_summary(step_checks: dict[str, dict[str, Any]]) -> None:
    header = (
        f"{'dataset':<14}{'episodes':>10}{'labelled':>10}{'steps':>12}{'hours':>10}{'mean step s':>13}{'covered':>9}"
    )
    print("\n" + header)
    for dataset, check in step_checks.items():
        print(
            f"{dataset:<14}{check['episodes']:>10,}{check['labelled_episodes']:>10,}{check['steps']:>12,}"
            f"{check['labelled_hours']:>10,.0f}{check['mean_step_seconds']:>13.2f}"
            f"{check['covered_fraction_of_labelled_episode_time']:>9.3f}"
        )


# =============================================================================
# Main
# =============================================================================


@dataclasses.dataclass(frozen=True)
class Args:
    argus_stage_dir: str
    ours_dir: str
    meta_cache_dir: str
    output_dirs: tuple[str, ...]
    datasets: tuple[str, ...] = tuple(ARGUS_POOLS)
    agibot_beta_row_root: str | None = None
    agibot_beta_repack_root: str | None = None
    agibot_world_root: str | None = None
    molmo_yam_root: str | None = None
    abc_root: str | None = None

    @property
    def loader_roots(self) -> dict[str, str]:
        return {
            "agibot_beta": (self.agibot_beta_row_root or os.path.join(self.ours_dir, "agibot_beta_row")).rstrip("/"),
            "agibot_world": (self.agibot_world_root or os.path.join(self.ours_dir, "il")).rstrip("/"),
            "molmo_yam": (self.molmo_yam_root or os.path.join(self.ours_dir, "molmo")).rstrip("/"),
            "abc": (self.abc_root or os.path.join(self.ours_dir, "abc")).rstrip("/"),
        }

    @property
    def repack_root(self) -> str:
        return (self.agibot_beta_repack_root or os.path.join(self.ours_dir, "agibot_beta_repack")).rstrip("/")


def build_dataset(
    dataset: str, args: Args
) -> tuple[argus_step_tables.StepTable, dict[str, Any], dict[str, str] | None]:
    pool = ARGUS_POOLS[dataset][0]
    rows, steps = read_argus_pool(args.argus_stage_dir, pool)
    print(
        f"[{dataset}] Argus pool {pool}: {len(rows):,} rows, {int(rows.has_steps.sum()):,} with steps, "
        f"{len(steps):,} steps"
    )
    root = args.loader_roots[dataset]
    stems = None
    if dataset == "agibot_beta":
        episodes = agibot_beta_episodes(root, repack=False)
        repack = agibot_beta_episodes(args.repack_root, repack=True)
        joined, join_stats, stems = join_agibot_beta(episodes, repack, rows, steps)
    elif dataset == "agibot_world":
        episodes = agibot_world_episodes(args.ours_dir, root)
        joined, join_stats = join_identity(
            dataset, episodes, rows, steps, lambda repo: "agibot_" + repo.removeprefix("agibot26_")
        )
    elif dataset == "molmo_yam":
        episodes = molmo_yam_episodes(args.ours_dir, root)
        joined, join_stats = join_identity(dataset, episodes, rows, steps, lambda repo: "molmo_yam")
    elif dataset == "abc":
        episodes = abc_episodes(args.ours_dir, root)
        joined, join_stats, linked = join_abc(episodes, rows, steps)
        stems = {f"{entry.repo_id}/{entry.episode_index}": entry.uuid for entry in episodes.itertuples(index=False)}
    else:
        raise ValueError(f"Unknown dataset {dataset!r}.")
    table, table_stats = build_step_table(dataset, episodes, joined)
    stats = {"join": join_stats, **table_stats}
    stats["argus_end_exclusive_evidence"] = _end_exclusive_evidence(steps)
    if dataset == "abc":
        spot_check_abc_rescaled(linked, table, rows, steps)
    return table, stats, stems


def _end_exclusive_evidence(steps: pd.DataFrame) -> dict[str, int]:
    """How consecutive Argus steps of a row meet: `end == next start` means `[start, end)` ranges."""
    ordered = steps.sort_values(["row", "start", "end"], kind="stable")
    same_row = ordered.row.to_numpy()[1:] == ordered.row.to_numpy()[:-1]
    difference = (ordered.start.to_numpy()[1:] - ordered.end.to_numpy()[:-1])[same_row]
    return {
        "next_start_equals_end": int((difference == 0).sum()),
        "next_start_is_end_plus_1": int((difference == 1).sum()),
        "gap_over_1": int((difference > 1).sum()),
        "overlap": int((difference < 0).sum()),
    }


def main(args: Args) -> None:
    if not args.datasets or not args.output_dirs:
        raise ValueError("Specify at least one Argus dataset and output directory.")
    if unknown := set(args.datasets) - ARGUS_POOLS.keys():
        raise ValueError(f"Unsupported Argus datasets {sorted(unknown)}. Choose from {tuple(ARGUS_POOLS)}.")
    tables, stats, labelled_checks, step_checks = [], {}, {}, {}
    for dataset in args.datasets:
        table, dataset_stats, stems = build_dataset(dataset, args)
        labelled_checks[dataset] = check_labelled_count(table)
        step_checks[dataset] = check_steps(table)
        if stems is not None:
            cache = pathlib.Path(args.meta_cache_dir)
            cache.mkdir(parents=True, exist_ok=True)
            (cache / f"{dataset}_episodes.json").write_text(json.dumps(stems))
        stats[dataset] = dataset_stats
        print(f"[{dataset}] {json.dumps(dataset_stats, default=int)}")
        tables.append(table)
        for output_dir in args.output_dirs:
            if not output_dir.startswith("gs://"):
                os.makedirs(output_dir, exist_ok=True)
            table.save(os.path.join(output_dir, f"{dataset}.npz"))
    print_summary(step_checks)
    extra = {
        "argus_source": PLAY_BY_PLAY_SOURCE,
        "argus_level": PLAY_BY_PLAY_LEVEL,
        "abc_same_clock_tolerance_frames": ABC_SAME_CLOCK_TOLERANCE_FRAMES,
        "loader_roots": {dataset: args.loader_roots[dataset] for dataset in args.datasets},
        "agibot_beta_repack_root": args.repack_root if "agibot_beta" in args.datasets else None,
        "join_stats": stats,
        "labelled_count_checks": labelled_checks,
        "step_checks": step_checks,
    }
    for output_dir in args.output_dirs:
        argus_step_tables.write_manifest(os.path.join(output_dir, "manifest.json"), tables, extra=extra)


if __name__ == "__main__":
    main(tyro.cli(Args))
