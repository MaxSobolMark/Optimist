# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Build step tables (see `optimist_data.argus_step_tables`) from NVIDIA Flora's per-episode subtask labels.

Flora labels one episode per JSON file (`segments` with `start_s`, `end_s` and `caption`, in seconds from the first
frame of the labelled video, plus the video's `duration_s`). The labelled videos are the training copies' own (or,
for FineART and RealSource, the release videos the converters copy frame for frame), and the labels were made from
the training copies' episode lists, so each label names its training episode directly:

    fineart__ep<N>                    episode N of `<fineart root>` (repo `FineART`)
    realsource__<folder>__ep<N>       episode N of the converted dataset of that task folder (repo `RealSource_<name>`,
                                      `<name>` the folder's last component; `/` in the folder is written `@`)
    worldengine__ep<N>                episode N of `<worldengine root>` (repo `worldengine`)
    agibot2026__<leaf>__ep<N>         episode N of the AgiBot World leaf (repo `agibot_<leaf parts joined by _>`);
                                      the leaf path is the label's `source.source_leaf`

Each episode's frame count and fps come from the training copy's metadata, and a label whose duration differs from
that frame count by more than `MAX_LENGTH_MISMATCH_FRAMES` stops the build: its steps would land on the wrong frames.
Steps are rounded to frames, clamped to the episode and made non-overlapping (a step that starts before the previous
one ends starts at that end); steps left empty are dropped. Each episode's caption is its training task string.

With `--labels-dir`, writes `fineart.npz`, `realsource.npz`, `worldengine.npz` and `agibot_world_2026.npz` to the
output directory. The AgiBot table's dataset is `agibot_world`, since those episodes are read by the AgiBot World
loader; its steps belong in that loader's `agibot_world.npz` alongside the episodes it already labels.

With `--merged-labels-dir`, reads the 2026-11-12 relabel's merged labels instead: one gzipped JSONL per dataset
(`<dataset>.jsonl.gz`), a line per episode with its `episode` id, `time_base`, `duration_s`, `episode_fields` and
`chunks`, each chunk's `segments` (`[start_s, end_s, caption]`) counting inside its core `[core_start_s, core_end_s)`.
The chunks are stitched into one step sequence per episode (`stitched_segments`), and one table per dataset is written,
named as the training mix names its step tables (`joint.step_table_name`). Each label's training repository is found
among the datasets `--config-name`'s mix resolves (`MERGED_LABEL_EPISODES` says how a label names its repository and
episode), so the tables use the training loaders' own repository ids, and each episode's frame count comes from that
repository's metadata. Labels on a camera's own clock (`time_base` starting "real_seconds", ABC's mistimed episodes)
land on the rows recorded nearest their times (`episode_row_seconds`) rather than at the nominal fps.

Usage:
    uv run scripts/build_flora_step_tables.py --labels-dir <dir of per-episode label JSONs> --output-dir <dir>
    uv run scripts/build_flora_step_tables.py --merged-labels-dir <dir> --config-name <config> --output-dir <dir>
"""

import argparse
from collections.abc import Callable, Sequence
import concurrent.futures
import dataclasses
import gzip
import io
import itertools
import json
import logging
import re
from typing import Any

import etils.epath as epath
import numpy as np
import pyarrow.parquet as pq

import optimist_core.array_typing as at
import optimist_data.argus_step_tables as argus_step_tables
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# Flora's labelled video can run one frame past the training episode (the FineART converter cuts a trailing frame).
MAX_LENGTH_MISMATCH_FRAMES = 1
DEFAULT_BUCKET = "gs://YOUR-EU-DATA/lerobot"


@dataclasses.dataclass(frozen=True)
class TrainingEpisode:
    repo_id: str
    episode_index: int
    num_frames: int
    fps: float
    caption: str


def task_caption(task: str) -> str:
    """An episode's caption: its task string up to the first " | " (as `argus_step_tables.StepTable` documents)."""
    return task.split(" | ", maxsplit=1)[0]


def read_jsonl(path: epath.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def fineart_episodes(fineart_root: str, labels: list[dict]) -> dict[str, TrainingEpisode]:
    del labels
    root = epath.Path(fineart_root)
    fps = float(json.loads((root / "meta" / "info.json").read_text())["fps"])
    episodes = {}
    for row in read_jsonl(root / "meta" / "episodes.jsonl"):
        if row["source"]["rows_per_frame"] != 1:
            raise ValueError(
                f"FineART episode {row['episode_index']} keeps every {row['source']['rows_per_frame']}th row."
            )
        episodes[f"fineart__ep{row['episode_index']:06d}"] = TrainingEpisode(
            "FineART", row["episode_index"], row["length"], fps, task_caption(row["tasks"][0])
        )
    return episodes


def realsource_episodes(realsource_root: str, labels: list[dict]) -> dict[str, TrainingEpisode]:
    del labels
    episodes = {}
    for dataset_dir in sorted(epath.Path(realsource_root).iterdir(), key=lambda path: path.name):
        if not dataset_dir.name.startswith("RealSource_"):
            continue
        fps = float(json.loads((dataset_dir / "meta" / "info.json").read_text())["fps"])
        for row in read_jsonl(dataset_dir / "meta" / "episodes.jsonl"):
            folder = row["source"]["task_folder"].replace("/", "@")
            episodes[f"realsource__{folder}__ep{row['episode_index']:06d}"] = TrainingEpisode(
                dataset_dir.name, row["episode_index"], row["length"], fps, task_caption(row["tasks"][0])
            )
    return episodes


def worldengine_episodes(worldengine_root: str, labels: list[dict]) -> dict[str, TrainingEpisode]:
    del labels
    root = epath.Path(worldengine_root)
    fps = float(json.loads((root / "meta" / "info.json").read_text())["fps"])
    episodes = {}
    for path in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(io.BytesIO(path.read_bytes()), columns=["episode_index", "length", "tasks"])
        for row in table.to_pylist():
            episodes[f"worldengine__ep{row['episode_index']:06d}"] = TrainingEpisode(
                "worldengine", row["episode_index"], row["length"], fps, task_caption(row["tasks"][0])
            )
    return episodes


def agibot_episodes(agibot_root: str, labels: list[dict]) -> dict[str, TrainingEpisode]:
    """The episodes of every AgiBot World leaf a label names (`source.source_leaf`)."""
    episodes = {}
    for leaf in sorted({label["source"]["source_leaf"] for label in labels}):
        leaf_parts = leaf.split("/")
        if len(leaf_parts) != 4:
            raise ValueError(f"AgiBot World leaf {leaf!r} is not <paradigm>/<env>/<task>/<session>.")
        leaf_dir = epath.Path(agibot_root) / leaf
        fps = float(json.loads((leaf_dir / "meta" / "info.json").read_text())["fps"])
        for row in read_jsonl(leaf_dir / "meta" / "episodes.jsonl"):
            episodes[f"agibot2026__{leaf.replace('/', '__')}__ep{row['episode_index']:06d}"] = TrainingEpisode(
                "agibot_" + "_".join(leaf_parts),
                row["episode_index"],
                row["length"],
                fps,
                task_caption(row["tasks"][0]),
            )
    return episodes


def steps_in_frames(segments: list[dict], fps: float, num_frames: int) -> list[tuple[int, int, str]]:
    """`(start_frame, end_frame, text)` of an episode's segments, in time order and non-overlapping."""
    steps = []
    for segment in sorted(segments, key=lambda segment: (segment["start_s"], segment["end_s"])):
        text = segment["caption"].strip()
        start_frame = max(round(segment["start_s"] * fps), steps[-1][1] if steps else 0)
        end_frame = min(round(segment["end_s"] * fps), num_frames)
        if text and end_frame > start_frame:
            steps.append((start_frame, end_frame, text))
    return steps


def build_table(
    dataset: str, labels: list[dict], training_episodes: dict[str, TrainingEpisode]
) -> argus_step_tables.StepTable:
    """The step table of `labels`, every one of which must name an episode of `training_episodes` of its length."""
    unmatched = [label["episode"] for label in labels if label["episode"] not in training_episodes]
    if unmatched:
        raise ValueError(f"{len(unmatched)} labels name no training episode, e.g. {unmatched[:3]}.")
    rows = []
    mismatched = []
    for label in labels:
        episode = training_episodes[label["episode"]]
        label_frames = label["duration_s"] * episode.fps
        if abs(label_frames - episode.num_frames) > MAX_LENGTH_MISMATCH_FRAMES:
            mismatched.append((label["episode"], round(label_frames, 1), episode.num_frames))
            continue
        steps = steps_in_frames(label["segments"], episode.fps, episode.num_frames)
        if not steps:
            raise ValueError(f"{label['episode']} has no step left after converting to frames.")
        rows.append((episode, steps))
    if mismatched:
        raise ValueError(
            f"{len(mismatched)} labels differ in length from their training episode, e.g. (label, label frames, "
            f"training frames) {mismatched[:3]}."
        )
    return table_of_rows(dataset, rows)


def table_of_rows(
    dataset: str, rows: list[tuple[TrainingEpisode, list[tuple[int, int, str]]]]
) -> argus_step_tables.StepTable:
    """The step table of `dataset` holding each training episode of `rows` with its `(start, end, text)` steps."""
    rows = sorted(rows, key=lambda row: (row[0].repo_id, row[0].episode_index))
    repo_ids = tuple(sorted({episode.repo_id for episode, _ in rows}))
    captions = tuple(sorted({episode.caption for episode, _ in rows}))
    repo_position = {repo_id: position for position, repo_id in enumerate(repo_ids)}
    caption_position = {caption: position for position, caption in enumerate(captions)}
    step_episode_row = [row for row, (_, steps) in enumerate(rows) for _ in steps]
    flat_steps = [step for _, steps in rows for step in steps]
    return argus_step_tables.StepTable(
        dataset=dataset,
        repo_ids=repo_ids,
        episode_repo_index=np.array([repo_position[episode.repo_id] for episode, _ in rows], dtype=np.int32),
        episode_index=np.array([episode.episode_index for episode, _ in rows], dtype=np.int64),
        episode_num_frames=np.array([episode.num_frames for episode, _ in rows], dtype=np.int32),
        episode_fps=np.array([episode.fps for episode, _ in rows], dtype=np.float32),
        episode_caption_index=np.array([caption_position[episode.caption] for episode, _ in rows], dtype=np.int32),
        captions=captions,
        step_episode_row=np.array(step_episode_row, dtype=np.int32),
        step_start_frame=np.array([start for start, _, _ in flat_steps], dtype=np.int32),
        step_end_frame=np.array([end for _, end, _ in flat_steps], dtype=np.int32),
        step_texts=tuple(text for _, _, text in flat_steps),
    )


# =============================================================================
# Merged labels of the 2026-11-12 relabel
# =============================================================================


@dataclasses.dataclass(frozen=True)
class MergedLabelEpisode:
    """Where a merged label's episode lives: its LeRobot `episode_index` in the one training repository of the dataset
    whose root ends with `root_suffix` and whose repository id is `repo_id` (None matches any), and the episode frame
    the label's second 0 shows."""

    episode_index: int
    root_suffix: str | None = None
    first_frame: int = 0
    repo_id: str | None = None


# The time base of labels on a camera's own log clock, e.g. "real_seconds (top-camera log clock)".
CAMERA_CLOCK_TIME_BASE = "real_seconds"


def _episode_index_from_label_id(label: dict) -> int:
    """The episode index a label's id ends with (`..__ep<N>`)."""
    return int(label["episode"].rsplit("__ep", maxsplit=1)[1])


def _training_repo_episode(label: dict) -> MergedLabelEpisode:
    fields = label["episode_fields"]
    return MergedLabelEpisode(fields["training_episode_index"], root_suffix=fields["training_repo"])


# How each dataset's merged labels name their training episodes, keyed by the label files' dataset names.
MERGED_LABEL_EPISODES: dict[str, Callable[[dict], MergedLabelEpisode]] = {
    "abc": lambda label: MergedLabelEpisode(label["episode_fields"]["episode_index"]),
    "agibot_beta": _training_repo_episode,
    "agibot_world": lambda label: MergedLabelEpisode(
        _episode_index_from_label_id(label), root_suffix=label["episode_fields"]["source_leaf"]
    ),
    "molmo_yam": lambda label: MergedLabelEpisode(label["episode_fields"]["training_episode_index"]),
    "robomind2": _training_repo_episode,
    "robocoin": _training_repo_episode,
    "worldengine": lambda label: MergedLabelEpisode(_episode_index_from_label_id(label)),
    "fineart": lambda label: MergedLabelEpisode(_episode_index_from_label_id(label)),
    # A task folder's components are joined by "/" or, in ids, "@"; its converted dataset is named for the last one.
    "realsource": lambda label: MergedLabelEpisode(
        _episode_index_from_label_id(label),
        root_suffix="RealSource_" + re.split(r"[/@]", label["episode_fields"]["source_task_folder"])[-1],
    ),
    "hifi_umi": lambda label: MergedLabelEpisode(
        label["episode_fields"]["episode_index"], root_suffix=label["episode_fields"]["part"]
    ),
    # `training_episode_index` counts episodes across a batch's shards; each shard numbers its own from 0.
    "human_1m": lambda label: MergedLabelEpisode(
        label["episode_fields"]["source_episode_index"], repo_id=label["episode_fields"]["repo_id"]
    ),
    # OpenNeoData's two robots number their episodes from 0 each; `part` is the robot folder ("ur" or "flexiv").
    "openneodata_single": lambda label: MergedLabelEpisode(
        label["episode_fields"]["episode_index"], root_suffix=label["episode_fields"]["part"]
    ),
    # The copy keeps the release's episode indices, which the labelling manifest's `episode_index` names.
    "openneodata_umi": lambda label: MergedLabelEpisode(label["episode_fields"]["episode_index"]),
    # Flora labelled DROID's 15 fps videos, whose frames are its rows one for one (the converted copy's `fps`), so
    # video seconds land on rows at that rate even though the loader reads each control-rate bin at its own rate.
    "droid": lambda label: MergedLabelEpisode(label["episode_fields"]["episode_index"]),
    "hy_embodied": lambda label: MergedLabelEpisode(
        label["episode_fields"]["training_episode_index"],
        root_suffix=label["episode_fields"]["table"],
        first_frame=label["episode_fields"]["first_frame"],
    ),
}


# Flora sometimes emits a list of timestamps or a run of one character instead of a caption; a caption whose characters
# are less than this fraction ASCII letters is one of those.
MIN_CAPTION_LETTER_FRACTION = 0.5
# Longer captions are dropped, so that two of them fit the video model's 128-token prompt as "Now: <step>. Next: <next
# step>." (about 4.3 characters per Gemma token in these captions).
MAX_CAPTION_CHARACTERS = 250


def usable_caption(text: str) -> bool:
    """Whether a merged label's caption is an instruction short enough to prompt with."""
    letters = sum("a" <= character.lower() <= "z" for character in text)
    return 0 < len(text) <= MAX_CAPTION_CHARACTERS and letters >= MIN_CAPTION_LETTER_FRACTION * len(text)


def repository_episodes(spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> dict[int, TrainingEpisode]:
    """Every episode of a training repository (LeRobot v2.1 or v3 metadata), by episode index."""
    assert spec.root is not None
    meta = epath.Path(spec.root) / "meta"
    fps = float(json.loads((meta / "info.json").read_text())["fps"])
    if (meta / "episodes.jsonl").exists():
        rows = read_jsonl(meta / "episodes.jsonl")
    else:
        rows = []
        for path in sorted((meta / "episodes").glob("chunk-*/file-*.parquet")):
            table = pq.read_table(io.BytesIO(path.read_bytes()))
            rows.extend(
                table.select([c for c in ("episode_index", "length", "tasks") if c in table.column_names]).to_pylist()
            )
    # Some copies (Human-1M's) keep no task strings in their episode metadata; their tables carry empty captions.
    return {
        int(row["episode_index"]): TrainingEpisode(
            spec.repo_id,
            int(row["episode_index"]),
            int(row["length"]),
            fps,
            task_caption(row["tasks"][0]) if row.get("tasks") else "",
        )
        for row in rows
    }


def stitched_segments(label: dict) -> list[tuple[float, float, str]]:
    """An episode's steps `(start_s, end_s, caption)` from Flora's unstitched chunk labels, with no time left without
    a caption where Flora gave a usable one.

    Each time belongs to the chunk whose core (`core_start_s`, `core_end_s`) contains it, and within that chunk takes
    the usable caption (`usable_caption`) of the most recently started segment covering it (the later one in
    Flora's order on equal starts). So a segment that contains another keeps the time around it, and an unusable
    caption leaves its time to the segment it overlaps, if any. Consecutive times with the same caption form one step.
    """
    steps: list[tuple[float, float, str]] = []
    for chunk in sorted(label["chunks"], key=lambda chunk: chunk["core_start_s"]):
        core_start, core_end = float(chunk["core_start_s"]), float(chunk["core_end_s"])
        segments = [
            (max(float(start_s), core_start), min(float(end_s), core_end), order, text.strip())
            for order, (start_s, end_s, text) in enumerate(chunk.get("segments") or [])
            if usable_caption(text.strip())
        ]
        segments = [(start_s, end_s, order, text) for start_s, end_s, order, text in segments if end_s > start_s]
        boundaries = sorted({time for start_s, end_s, _, _ in segments for time in (start_s, end_s)})
        for interval_start, interval_end in itertools.pairwise(boundaries):
            covering = [
                (start_s, order, text) for start_s, end_s, order, text in segments if start_s <= interval_start < end_s
            ]
            if not covering:
                continue
            _, _, text = max(covering)
            if steps and steps[-1][1] == interval_start and steps[-1][2] == text:
                steps[-1] = (steps[-1][0], interval_end, text)
            else:
                steps.append((interval_start, interval_end, text))
    return steps


def merged_label_steps(
    label: dict, episode: TrainingEpisode, first_frame: int, row_seconds: at.Float[np.ndarray, " rows"] | None
) -> list[tuple[int, int, str]] | None:
    """`(start_frame, end_frame, text)` of a label's stitched steps (`stitched_segments`) in its training episode's
    rows, or None if the label's length differs from the episode's by more than `MAX_LENGTH_MISMATCH_FRAMES`.

    Seconds on the video's clock land on row `first_frame + round(t * fps)`. With `row_seconds` (each row's recorded
    time from the episode's first row, for labels on a camera's own clock), a time lands on the row recorded nearest
    to it, `first_frame` is not used, and the label's length is checked against the recorded duration instead; a
    `row_seconds` without one time per row of the episode is an error.
    """
    if row_seconds is None:
        label_frames = first_frame + label["duration_s"] * episode.fps
        if abs(label_frames - episode.num_frames) > MAX_LENGTH_MISMATCH_FRAMES:
            return None
        segments = [
            {
                "start_s": start_s + first_frame / episode.fps,
                "end_s": end_s + first_frame / episode.fps,
                "caption": text,
            }
            for start_s, end_s, text in stitched_segments(label)
        ]
        return steps_in_frames(segments, episode.fps, episode.num_frames)
    if len(row_seconds) != episode.num_frames:
        raise ValueError(f"{label['episode']}: {len(row_seconds)} row times for {episode.num_frames} rows.")
    frame_period = float(np.median(np.diff(row_seconds)))
    if abs(label["duration_s"] - (row_seconds[-1] + frame_period)) > MAX_LENGTH_MISMATCH_FRAMES * frame_period + 1e-6:
        return None
    steps = []
    for start_s, end_s, text in stitched_segments(label):
        start_frame = max(int(np.argmin(np.abs(row_seconds - start_s))), steps[-1][1] if steps else 0)
        end_frame = (
            episode.num_frames
            if end_s >= row_seconds[-1] + frame_period / 2
            else int(np.argmin(np.abs(row_seconds - end_s)))
        )
        if end_frame > start_frame:
            steps.append((start_frame, end_frame, text))
    return steps


def episode_row_seconds(
    spec: lerobot_rl_dataset.LeRobotDatasetSpec, episode_index: int
) -> at.Float[np.ndarray, " rows"]:
    """Each row's recorded `timestamp` from the episode's first row, from its v2.1 data file."""
    assert spec.root is not None
    info = json.loads((epath.Path(spec.root) / "meta" / "info.json").read_text())
    chunk = episode_index // int(info.get("chunks_size", 1000))
    data_path = info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)
    stamps = pq.read_table(io.BytesIO((epath.Path(spec.root) / data_path).read_bytes()), columns=["timestamp"])
    seconds = stamps["timestamp"].to_numpy().astype(np.float64)
    return seconds - seconds[0]


def build_merged_label_table(
    table_name: str, labels: list[dict], specs: Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]
) -> argus_step_tables.StepTable:
    """The step table of a dataset's merged labels, on the training repositories `specs`."""
    roots = {spec.root.rstrip("/"): spec for spec in specs if spec.root is not None}
    episodes_by_root: dict[str, dict[int, TrainingEpisode]] = {}

    def spec_of(location: MergedLabelEpisode) -> lerobot_rl_dataset.LeRobotDatasetSpec:
        matches = [
            spec
            for root, spec in roots.items()
            if (location.root_suffix is None or root.endswith("/" + location.root_suffix.strip("/")))
            and (location.repo_id is None or spec.repo_id == location.repo_id)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{table_name}: {len(matches)} training repositories match root suffix {location.root_suffix!r} and "
                f"repository id {location.repo_id!r}."
            )
        return matches[0]

    locate_episode = MERGED_LABEL_EPISODES[table_name]
    located = []
    for label in labels:
        if label["time_base"] != "video_seconds" and not label["time_base"].startswith(CAMERA_CLOCK_TIME_BASE):
            raise ValueError(f"{label['episode']} has unknown time base {label['time_base']!r}.")
        location = locate_episode(label)
        spec = spec_of(location)
        assert spec.root is not None
        if spec.root not in episodes_by_root:
            episodes_by_root[spec.root] = repository_episodes(spec)
        located.append((label, location, spec))
    camera_clock = [
        (spec, location.episode_index)
        for label, location, spec in located
        if label["time_base"].startswith(CAMERA_CLOCK_TIME_BASE)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as executor:
        camera_clock_row_seconds = executor.map(lambda episode: episode_row_seconds(*episode), camera_clock)
        row_seconds_by_episode = {
            (spec.root, episode_index): row_seconds
            for (spec, episode_index), row_seconds in zip(camera_clock, camera_clock_row_seconds, strict=True)
        }
    rows = []
    unmatched, mismatched = [], []
    for label, location, spec in located:
        episode = episodes_by_root[spec.root].get(location.episode_index)
        if episode is None:
            unmatched.append(label["episode"])
            continue
        steps = merged_label_steps(
            label, episode, location.first_frame, row_seconds_by_episode.get((spec.root, location.episode_index))
        )
        if steps is None:
            mismatched.append((label["episode"], label["duration_s"], episode.num_frames))
        elif steps:
            rows.append((episode, steps))
    if unmatched or mismatched:
        raise ValueError(
            f"{table_name}: {len(unmatched)} labels name no training episode (e.g. {unmatched[:3]}) and "
            f"{len(mismatched)} differ in length from theirs (label, seconds, training frames: {mismatched[:3]})."
        )
    logging.info(
        "%s: %d labels, %d episodes with steps, %d placed by their rows' recorded times",
        table_name,
        len(labels),
        len(rows),
        len(camera_clock),
    )
    return table_of_rows(table_name, rows)


def mix_specs_by_table(
    config_name: str, table_names: Sequence[str]
) -> dict[str, tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]]:
    """The training repositories of `config_name`'s mix whose datasets' step tables are named `table_names`, by
    table name."""
    from optimist.training.config import registry
    from optimist_data.data_configs import joint

    data = registry.get_config(config_name).data
    if not isinstance(data, joint.JointLeRobotDataConfig):
        raise ValueError(f"{config_name} does not train on a joint LeRobot mix.")
    specs_by_table: dict[str, tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]] = {}
    for sub in data.sub_datasets:
        factory: Any = sub.factory
        # For every dataset with a step table, its factory's `dataset_kind` is the name `joint.step_table_name` gives
        # the table.
        if factory.dataset_kind not in table_names:
            continue
        specs_by_table[factory.dataset_kind] = specs_by_table.get(factory.dataset_kind, ()) + tuple(
            factory.resolve_datasets()
        )
    return specs_by_table


def build_merged_label_tables(labels_dir: str, config_name: str, datasets: Sequence[str], output_dir: str) -> None:
    """Write the step table of each of `datasets`' merged labels under `labels_dir` to `output_dir`."""
    specs_by_table = mix_specs_by_table(config_name, datasets)
    if unknown := sorted(set(datasets) - set(MERGED_LABEL_EPISODES)):
        raise ValueError(f"No label naming is known for {unknown}.")
    if missing := sorted(set(datasets) - set(specs_by_table)):
        raise ValueError(f"{config_name} trains on none of {missing}.")
    output = epath.Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        label_lines = gzip.decompress((epath.Path(labels_dir) / f"{dataset}.jsonl.gz").read_bytes()).decode()
        labels = [json.loads(line) for line in label_lines.splitlines() if line]
        table = build_merged_label_table(dataset, labels, specs_by_table[dataset])
        table.save(str(output / f"{dataset}.npz"))
        logging.info(
            "%s: %d episodes, %d steps, %d repos", dataset, table.num_episodes, table.num_steps, len(table.repo_ids)
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--labels-dir",
        help="Directory of Flora's per-episode label JSONs for FineART, RealSource, WorldEngine and AgiBot World.",
    )
    parser.add_argument(
        "--merged-labels-dir", help="Directory of the relabel's merged labels, one <dataset>.jsonl.gz per dataset."
    )
    parser.add_argument("--config-name", help="Training config whose mix resolves the merged labels' repositories.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=sorted(MERGED_LABEL_EPISODES),
        help="Datasets of --merged-labels-dir to build tables for.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fineart-root", default=f"{DEFAULT_BUCKET}/fineart/FineART")
    parser.add_argument("--realsource-root", default=f"{DEFAULT_BUCKET}/realsource")
    parser.add_argument("--worldengine-root", default=f"{DEFAULT_BUCKET}/per_camera_reencoded/WorldEngine")
    parser.add_argument("--agibot-root", default=DEFAULT_BUCKET)
    args = parser.parse_args()
    if args.merged_labels_dir is not None:
        if args.labels_dir is not None or args.config_name is None:
            parser.error("--merged-labels-dir takes --config-name and not --labels-dir.")
        build_merged_label_tables(args.merged_labels_dir, args.config_name, args.datasets, args.output_dir)
        return
    if args.labels_dir is None:
        parser.error("Give --labels-dir or --merged-labels-dir.")

    tables: dict[str, tuple[str, str, str, Callable[[str, list[dict]], dict[str, TrainingEpisode]]]] = {
        "fineart": ("fineart", "fineart", args.fineart_root, fineart_episodes),
        "realsource": ("realsource", "realsource", args.realsource_root, realsource_episodes),
        "worldengine": ("worldengine", "worldengine", args.worldengine_root, worldengine_episodes),
        "agibot2026": ("agibot_world_2026", "agibot_world", args.agibot_root, agibot_episodes),
    }
    output_dir = epath.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labelled_tables = []
    labels_dir = epath.Path(args.labels_dir)
    for label_prefix, (file_name, dataset, root, training_episodes_of) in tables.items():
        labels = [json.loads(path.read_text()) for path in sorted(labels_dir.glob(f"{label_prefix}__*.json"))]
        labelled_tables.append((file_name, dataset, labels, training_episodes_of(root, labels)))
    for file_name, dataset, labels, training_episodes in labelled_tables:
        table = build_table(dataset, labels, training_episodes)
        table.save(str(output_dir / f"{file_name}.npz"))
        logging.info(
            "%s: %d episodes, %d steps, %d repos", file_name, table.num_episodes, table.num_steps, len(table.repo_ids)
        )


if __name__ == "__main__":
    main()
