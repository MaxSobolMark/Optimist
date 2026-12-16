"""Convert WorldEngine's bimanual-YAM tasks (LeRobot v3.0 at 60 fps) into one 30 fps LeRobot v3.0 dataset.

WorldEngine ships one LeRobot v3.0 dataset per task, `<task>/` at the root of the Hugging Face dataset repo
`WorldEngineAI/WEB-Dataset` (gated: the account whose token is used must have accepted its terms). `--source` reads
that repo at a pinned revision by default, or any other fsspec location holding the same layout (a local copy). It is
recorded at 60 fps with three 320x180 AV1 cameras and a flat 14D joint state/action
`[left arm 6, left gripper, right arm 6, right gripper]` (the MolmoYAM layout). All 90 tasks are converted. 21 of
them say `robot_type` "arx" in their metadata, but they are recorded on the same YAM arms as the other 69; each
episode's source robot type is kept in `meta/episode_sources.parquet`. Training reads 30 fps only, so the tasks are
converted into one merged dataset that the MolmoYAM loader reads:

  - every second frame is kept (source frames 0, 2, 4, ...), in the parquet and in the videos alike;
  - the trailing `RESTORE` frames, where the commander drives the arms back to their start pose after the
    demonstration, are dropped; `RECORD` and `teleop` frames are the demonstration;
  - the cameras are renamed to MolmoYAM's `top` / `left` / `right` and re-encoded with x264 (CRF 22, GOP 30) at their
    native size, one file per episode;
  - `observation.commander_state`, `subtask` and `mcap_path` leave the frame table;
    `meta/episode_sources.parquet` keeps each episode's source task, episode index, robot type and MCAP path, and
    `meta/episode_subtasks.parquet` keeps the per-frame subtask labels as runs of kept frames that tile each episode
    (an empty label marks frames without one).

The source episode tables' `data/chunk_index` / `data/file_index` are wrong in the 21 "arx" tasks (shifted by dozens
of files, some naming files that do not exist), so the plan locates every episode's data file from the
`episode_index` statistics in the data files' own parquet footers, and the conversion checks that the file holds
exactly the episode's rows at its global indices.

Three phases, each writing under `--output-root` (a local directory):

    plan       read every task's metadata from the source and fix the global episode and task numbering
    convert    convert the episodes of one shard (`--shard-index i --num-shards N`); idempotent per episode
    finalize   write `meta/` and the contiguous global `index` once every episode is converted

The script needs only huggingface_hub, av, numpy, pandas and pyarrow, so it runs outside the project environment:

    HF_TOKEN=<token> uv run --no-project --with huggingface_hub --with av==13.1.0 --with pandas --with pyarrow \\
        python scripts/convert_worldengine_to_lerobot.py plan --output-root /data/.../WorldEngine
"""

import argparse
import collections
import concurrent.futures
import copy
import dataclasses
import json
import logging
import os
import pathlib
import shutil
import tempfile
import time

import av
import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# The release on Hugging Face, at the revision the training copy's 90 tasks and 50,266 episodes were checked against.
DEFAULT_SOURCE = "hf://datasets/WorldEngineAI/WEB-Dataset@a11094a6402bf6243b1c1583f522f2782383f28a"
SOURCE_FPS = 60
TARGET_FPS = 30
FRAME_STRIDE = SOURCE_FPS // TARGET_FPS
CHUNKS_SIZE = 1000
# Source camera key -> MolmoYAM camera key; the loader's camera triple is positional (top, left wrist, right wrist).
CAMERA_RENAMES = {"cam_high": "top", "cam_left_wrist": "left", "cam_right_wrist": "right"}
DEMONSTRATION_COMMANDER_STATES = frozenset({"RECORD", "teleop"})
RESET_COMMANDER_STATE = "RESTORE"
DROPPED_FRAME_COLUMNS = ("observation.commander_state", "subtask", "mcap_path")
X264_OPTIONS = {"crf": "22", "preset": "medium"}
GOP_SIZE = 30

FOOTER_READ_BYTES = 1 << 16
FOOTER_READ_THREADS = 64

PLAN_FILE = "plan.parquet"
STAGING_DIR = "staging"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


@dataclasses.dataclass(frozen=True)
class Source:
    """The release, read through fsspec: every key is a path relative to `root` (`<task>/meta/info.json`)."""

    filesystem: fsspec.AbstractFileSystem
    root: str

    @classmethod
    def open(cls, url: str) -> "Source":
        filesystem, root = fsspec.core.url_to_fs(url)
        return cls(filesystem, root.rstrip("/"))

    def _path(self, key: str) -> str:
        return f"{self.root}/{key}"

    def list_tasks(self) -> list[str]:
        """The task directories: every directory at the root."""
        entries = self.filesystem.ls(self.root, detail=True)
        return sorted(entry["name"].rstrip("/").rsplit("/", 1)[-1] for entry in entries if entry["type"] == "directory")

    def list_files(self, prefix: str, suffix: str) -> list[str]:
        """Keys of the files under the directory `prefix` whose names end in `suffix`, sorted."""
        paths = self.filesystem.find(self._path(prefix))
        return sorted(path.removeprefix(f"{self.root}/") for path in paths if path.endswith(suffix))

    def download(self, key: str, destination: pathlib.Path) -> pathlib.Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.filesystem.get_file(self._path(key), str(destination))
        return destination

    def read_tail(self, key: str, num_bytes: int) -> bytes:
        size = self.filesystem.size(self._path(key))
        with self.filesystem.open(self._path(key), "rb") as file:
            file.seek(max(0, size - num_bytes))
            return file.read()


def _read_source_task_meta(
    source: Source, task: str, scratch: pathlib.Path
) -> tuple[dict, dict[int, str], pd.DataFrame]:
    """A source task's info.json, its tasks (task_index -> prompt) and its episodes table (routing columns only)."""
    prefix = f"{task}/meta"
    info = json.loads(source.download(f"{prefix}/info.json", scratch / prefix / "info.json").read_text())
    tasks_table = pd.read_parquet(source.download(f"{prefix}/tasks.parquet", scratch / prefix / "tasks.parquet"))
    prompts = {int(task_index): str(prompt) for prompt, task_index in tasks_table["task_index"].items()}
    episode_keys = source.list_files(f"{prefix}/episodes", ".parquet")
    routing_columns = [
        "episode_index",
        "length",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
    ]
    for camera in CAMERA_RENAMES:
        routing_columns += [
            f"videos/observation.images.{camera}/{field}"
            for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
        ]
    episodes = pd.concat(
        [pd.read_parquet(source.download(key, scratch / key), columns=routing_columns) for key in episode_keys],
        ignore_index=True,
    )
    return info, prompts, episodes


def _footer_episode_range(source: Source, key: str) -> tuple[int, int, int]:
    """(min episode_index, max episode_index, rows) of a source data file, read from its parquet footer."""
    tail = source.read_tail(key, FOOTER_READ_BYTES)
    footer_length = int.from_bytes(tail[-8:-4], "little")
    if tail[-4:] != b"PAR1" or footer_length + 8 > len(tail):
        raise ValueError(f"{key}: footer of {footer_length} bytes does not fit in the last {len(tail)} bytes")
    metadata = pq.read_metadata(pa.BufferReader(tail))
    column = metadata.schema.to_arrow_schema().get_field_index("episode_index")
    minima, maxima = [], []
    for row_group in range(metadata.num_row_groups):
        statistics = metadata.row_group(row_group).column(column).statistics
        if statistics is None or not statistics.has_min_max:
            raise ValueError(f"{key}: row group {row_group} has no episode_index statistics")
        minima.append(statistics.min)
        maxima.append(statistics.max)
    return int(min(minima)), int(max(maxima)), metadata.num_rows


def _locate_data_files(source: Source, task: str, episodes: pd.DataFrame) -> pd.DataFrame:
    """`episodes` with `data/chunk_index` / `data/file_index` naming the data file that holds each episode.

    A data file holds a contiguous range of episode indices; the ranges come from the files' footers, not from the
    episode table, whose pointers are wrong in some tasks.
    """
    keys = source.list_files(f"{task}/data", ".parquet")
    with concurrent.futures.ThreadPoolExecutor(FOOTER_READ_THREADS) as pool:
        ranges = list(pool.map(lambda key: _footer_episode_range(source, key), keys))
    order = np.argsort([first for first, _, _ in ranges], kind="stable")
    starts = np.array([ranges[i][0] for i in order])
    ends = np.array([ranges[i][1] for i in order])
    if np.any(starts[1:] <= ends[:-1]):
        raise ValueError(f"{task}: data files hold overlapping episode ranges")
    positions = np.searchsorted(starts, episodes["episode_index"].to_numpy(), side="right") - 1
    if np.any(positions < 0) or np.any(episodes["episode_index"].to_numpy() > ends[np.maximum(positions, 0)]):
        raise ValueError(f"{task}: some episodes are in no data file")
    num_rows_by_file = collections.Counter()
    located = episodes.copy()
    chunk_indices, file_indices = [], []
    for position, length in zip(positions, episodes["length"], strict=True):
        key = keys[order[position]]
        num_rows_by_file[key] += int(length)
        chunk_part, file_part = key.rsplit("/", 2)[-2:]
        chunk_indices.append(int(chunk_part.removeprefix("chunk-")))
        file_indices.append(int(file_part.removeprefix("file-").removesuffix(".parquet")))
    for key, (_, _, num_rows) in zip(keys, ranges, strict=True):
        if num_rows_by_file[key] != num_rows:
            raise ValueError(f"{key}: {num_rows} rows, its episodes' lengths sum to {num_rows_by_file[key]}")
    located["data/chunk_index"] = chunk_indices
    located["data/file_index"] = file_indices
    num_moved = int(
        np.sum(
            (located["data/chunk_index"] != episodes["data/chunk_index"])
            | (located["data/file_index"] != episodes["data/file_index"])
        )
    )
    if num_moved:
        logging.info("%s: %d of %d episode tables pointed at the wrong data file", task, num_moved, len(episodes))
    return located


def plan(args: argparse.Namespace) -> None:
    """Fix the global numbering: episodes ordered by (task directory, source episode index)."""
    source = Source.open(args.source)
    output_root = pathlib.Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    reference_features = None
    tasks = args.tasks.split(",") if args.tasks else source.list_tasks()
    with tempfile.TemporaryDirectory() as scratch_dir:
        for task in tasks:
            info, prompts, episodes = _read_source_task_meta(source, task, pathlib.Path(scratch_dir))
            if info["codebase_version"] != "v3.0" or info["fps"] != SOURCE_FPS:
                raise ValueError(
                    f"{task}: expected LeRobot v3.0 at {SOURCE_FPS} fps, got {info['codebase_version']} "
                    f"at {info['fps']} fps"
                )
            for camera in CAMERA_RENAMES:
                feature = info["features"][f"observation.images.{camera}"]
                if tuple(feature["shape"]) != (180, 320, 3):
                    raise ValueError(f"{task}: camera {camera} has shape {feature['shape']}, expected (180, 320, 3)")
            if "subtask" not in info["features"]:
                raise ValueError(f"{task}: no subtask column")
            # Tasks disagree only in the metadata of columns the conversion drops.
            kept_features = {key: value for key, value in info["features"].items() if key not in DROPPED_FRAME_COLUMNS}
            if reference_features is None:
                reference_features = kept_features
                (output_root / "source_info.json").write_text(json.dumps(info, indent=4))
            elif kept_features != reference_features:
                raise ValueError(f"{task}: features differ from the first task's")
            episodes = _locate_data_files(source, task, episodes.sort_values("episode_index")).head(
                args.episodes_per_task
            )
            episodes.insert(0, "source_task", task)
            episodes.insert(1, "source_robot_type", info["robot_type"])
            episodes["source_prompts"] = json.dumps(prompts)
            rows.append(episodes)
            logging.info("planned %s: %d episodes", task, len(episodes))
    table = pd.concat(rows, ignore_index=True).rename(
        columns={"episode_index": "source_episode_index", "length": "source_length"}
    )
    table.insert(0, "episode_index", np.arange(len(table), dtype=np.int64))
    table.to_parquet(output_root / PLAN_FILE, index=False)
    logging.info("plan: %d tasks, %d episodes", table["source_task"].nunique(), len(table))


@dataclasses.dataclass
class _SourceFileCache:
    """Downloaded source files, kept while the next episode still reads them (a packed file holds several consecutive
    episodes)."""

    source: Source
    directory: pathlib.Path
    paths: dict[str, pathlib.Path] = dataclasses.field(default_factory=dict)

    def get(self, key: str) -> pathlib.Path:
        if key not in self.paths:
            self.paths[key] = self.source.download(key, self.directory / key)
        return self.paths[key]

    def keep_only(self, keys: set[str]) -> None:
        for key in [key for key in self.paths if key not in keys]:
            self.paths.pop(key).unlink()


def _kept_source_frames(frames: pa.Table, source_task: str, source_episode_index: int) -> tuple[np.ndarray, int]:
    """Row positions kept from one source episode (the demonstration at 30 fps), and the demonstration's length in
    source frames."""
    commander_states = frames.column("observation.commander_state").to_pylist()
    is_reset = np.array([state == RESET_COMMANDER_STATE for state in commander_states])
    unknown = set(commander_states) - DEMONSTRATION_COMMANDER_STATES - {RESET_COMMANDER_STATE}
    if unknown:
        raise ValueError(f"{source_task} episode {source_episode_index}: unknown commander states {sorted(unknown)}")
    num_demonstration_frames = int(np.argmax(is_reset)) if is_reset.any() else len(commander_states)
    if not is_reset[num_demonstration_frames:].all():
        raise ValueError(
            f"{source_task} episode {source_episode_index}: {RESET_COMMANDER_STATE} frames are not a contiguous tail"
        )
    frame_index = frames.column("frame_index").to_numpy()
    if not np.array_equal(frame_index, np.arange(len(frame_index))):
        raise ValueError(f"{source_task} episode {source_episode_index}: frame_index is not 0..{len(frame_index) - 1}")
    return np.arange(0, num_demonstration_frames, FRAME_STRIDE), num_demonstration_frames


def _reencode_camera(
    source_path: pathlib.Path,
    from_timestamp: float,
    num_source_frames: int,
    kept_source_frames: np.ndarray,
    output_path: pathlib.Path,
) -> None:
    """Re-encode the kept frames of one episode's camera, at `TARGET_FPS` with pts 0, 1, 2, ..."""
    wanted = set(kept_source_frames.tolist())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_written = 0
    with (
        av.open(str(source_path)) as source,
        av.open(str(output_path), "w", container_options={"movflags": "faststart"}) as output_container,
    ):
        source_stream = source.streams.video[0]
        # One thread per codec: a node runs one conversion process per core.
        source_stream.codec_context.thread_count = 1
        stream = output_container.add_stream("libx264", rate=TARGET_FPS, options=X264_OPTIONS)
        stream.width, stream.height = source_stream.codec_context.width, source_stream.codec_context.height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = GOP_SIZE
        stream.codec_context.thread_count = 1
        if from_timestamp > 0:
            source.seek(int(from_timestamp / source_stream.time_base), stream=source_stream, backward=True)
        for frame in source.decode(source_stream):
            source_frame = round((float(frame.pts * source_stream.time_base) - from_timestamp) * SOURCE_FPS)
            if source_frame >= num_source_frames:
                break
            if source_frame not in wanted:
                continue
            if source_frame != kept_source_frames[num_written]:
                raise ValueError(
                    f"{source_path}: decoded frame {source_frame}, expected {kept_source_frames[num_written]}"
                )
            output_frame = av.VideoFrame.from_ndarray(frame.to_ndarray(format="yuv420p"), format="yuv420p")
            output_frame.pts = num_written
            output_container.mux(stream.encode(output_frame))
            num_written += 1
        output_container.mux(stream.encode(None))
    if num_written != len(kept_source_frames):
        raise ValueError(f"{source_path}: wrote {num_written} frames, expected {len(kept_source_frames)}")


def _subtask_runs(subtasks: list[str | None], kept_source_frames: np.ndarray) -> list[list]:
    """[from_frame, to_frame, label] runs of equal subtask labels over the kept frames, tiling the converted episode."""
    if any(subtask is None for subtask in subtasks):
        raise ValueError("a frame has a null subtask; an empty string marks frames without a label")
    runs: list[list] = []
    for frame, source_frame in enumerate(kept_source_frames):
        label = subtasks[source_frame]
        if runs and runs[-1][2] == label:
            runs[-1][1] = frame + 1
        else:
            runs.append([frame, frame + 1, label])
    return runs


def _source_data_key(row: pd.Series) -> str:
    return f"{row['source_task']}/" + DATA_PATH.format(
        chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"])
    )


def _source_video_key(row: pd.Series, camera: str) -> str:
    video_key = f"observation.images.{camera}"
    return f"{row['source_task']}/" + VIDEO_PATH.format(
        video_key=video_key,
        chunk_index=int(row[f"videos/{video_key}/chunk_index"]),
        file_index=int(row[f"videos/{video_key}/file_index"]),
    )


def _source_keys(row: pd.Series) -> set[str]:
    return {_source_data_key(row), *(_source_video_key(row, camera) for camera in CAMERA_RENAMES)}


def _convert_episode(row: pd.Series, cache: _SourceFileCache, output_root: pathlib.Path) -> dict:
    task, source_episode_index = row["source_task"], int(row["source_episode_index"])
    episode_index = int(row["episode_index"])
    chunk_index, file_index = divmod(episode_index, CHUNKS_SIZE)
    source_table = pq.read_table(cache.get(_source_data_key(row)))
    frames = source_table.filter(pc.equal(source_table.column("episode_index"), source_episode_index))
    if len(frames) != int(row["source_length"]):
        raise ValueError(
            f"{task} episode {source_episode_index}: {len(frames)} rows, metadata says {row['source_length']}"
        )
    expected_global_index = np.arange(int(row["dataset_from_index"]), int(row["dataset_to_index"]))
    if not np.array_equal(frames.column("index").to_numpy(), expected_global_index):
        raise ValueError(f"{task} episode {source_episode_index}: rows are not at the episode's global indices")
    kept_source_frames, num_demonstration_frames = _kept_source_frames(frames, task, source_episode_index)
    if len(kept_source_frames) == 0:
        raise ValueError(f"{task} episode {source_episode_index}: no demonstration frames")

    source_prompts = json.loads(row["source_prompts"])
    task_indices = frames.column("task_index").to_numpy()[kept_source_frames]
    prompts = sorted({source_prompts[str(task_index)] for task_index in task_indices})
    if len(prompts) != 1:
        raise ValueError(f"{task} episode {source_episode_index}: expected one prompt, got {prompts}")
    mcap_paths = set(frames.column("mcap_path").to_pylist())
    if len(mcap_paths) != 1:
        raise ValueError(f"{task} episode {source_episode_index}: expected one MCAP path, got {len(mcap_paths)}")

    for camera, video_key in CAMERA_RENAMES.items():
        _reencode_camera(
            cache.get(_source_video_key(row, camera)),
            float(row[f"videos/observation.images.{camera}/from_timestamp"]),
            len(frames),
            kept_source_frames,
            output_root
            / VIDEO_PATH.format(
                video_key=f"observation.images.{video_key}", chunk_index=chunk_index, file_index=file_index
            ),
        )

    kept_frames = frames.take(pa.array(kept_source_frames)).drop_columns([*DROPPED_FRAME_COLUMNS, "index"])
    num_frames = len(kept_frames)
    renumbered = {
        "timestamp": np.arange(num_frames, dtype=np.float32) / TARGET_FPS,
        "frame_index": np.arange(num_frames, dtype=np.int64),
        "episode_index": np.full(num_frames, episode_index, dtype=np.int64),
    }
    for column_name, values in renumbered.items():
        kept_frames = kept_frames.set_column(
            kept_frames.schema.get_field_index(column_name), column_name, pa.array(values)
        )
    # The global task index is assigned at finalize; until then the frames carry the source-local one.
    staging_path = output_root / STAGING_DIR / DATA_PATH.format(chunk_index=chunk_index, file_index=file_index)
    staging_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(kept_frames, staging_path)
    record = {
        "episode_index": episode_index,
        "length": num_frames,
        "prompt": prompts[0],
        "source_task": task,
        "source_episode_index": source_episode_index,
        "source_length": int(row["source_length"]),
        "num_reset_frames": len(frames) - num_demonstration_frames,
        "mcap_path": mcap_paths.pop(),
        "source_robot_type": row["source_robot_type"],
        "subtask_runs": _subtask_runs(frames.column("subtask").to_pylist(), kept_source_frames),
    }
    staging_path.with_suffix(".json").write_text(json.dumps(record))
    return record


def convert(args: argparse.Namespace) -> None:
    output_root = pathlib.Path(args.output_root)
    plan_table = pd.read_parquet(output_root / PLAN_FILE)
    # Contiguous blocks keep a packed source file's episodes on one shard, where the file cache reuses the download.
    shard_rows = np.array_split(np.arange(len(plan_table)), args.num_shards)[args.shard_index]
    source = Source.open(args.source)
    failures_path = output_root / "failures" / f"shard_{args.shard_index:04d}.jsonl"
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.unlink(missing_ok=True)
    scratch = pathlib.Path(args.scratch_dir) / f"worldengine_shard_{args.shard_index}"
    shutil.rmtree(scratch, ignore_errors=True)
    cache = _SourceFileCache(source, scratch)
    start_time, num_done, num_skipped = time.time(), 0, 0
    for position, row_index in enumerate(shard_rows):
        row = plan_table.iloc[row_index]
        chunk_index, file_index = divmod(int(row["episode_index"]), CHUNKS_SIZE)
        record_path = (
            output_root / STAGING_DIR / DATA_PATH.format(chunk_index=chunk_index, file_index=file_index)
        ).with_suffix(".json")
        if record_path.exists():
            num_skipped += 1
            continue
        try:
            _convert_episode(row, cache, output_root)
            num_done += 1
        except Exception as error:  # Recorded per episode; finalize refuses to run while any failure is unresolved.
            logging.exception("episode %d failed", int(row["episode_index"]))
            with failures_path.open("a") as failures:
                failures.write(
                    json.dumps(
                        {
                            "episode_index": int(row["episode_index"]),
                            "source_task": row["source_task"],
                            "source_episode_index": int(row["source_episode_index"]),
                            "error": repr(error),
                        }
                    )
                    + "\n"
                )
        is_last = position + 1 == len(shard_rows)
        cache.keep_only(set() if is_last else _source_keys(plan_table.iloc[shard_rows[position + 1]]))
        if (num_done + num_skipped) % 25 == 0:
            elapsed = time.time() - start_time
            logging.info(
                "shard %d: %d/%d episodes (%d skipped), %.1f s/episode",
                args.shard_index,
                num_done + num_skipped,
                len(shard_rows),
                num_skipped,
                elapsed / max(num_done, 1),
            )
    shutil.rmtree(scratch, ignore_errors=True)
    logging.info("shard %d done: %d converted, %d already done", args.shard_index, num_done, num_skipped)


def _write_final_frames(
    output_root: pathlib.Path, episode_index: int, task_index: int, dataset_from_index: int, dataset_to_index: int
) -> None:
    """Write one episode's frames with its global task index and contiguous global `index`, atomically."""
    relative = DATA_PATH.format(chunk_index=episode_index // CHUNKS_SIZE, file_index=episode_index % CHUNKS_SIZE)
    frames = pq.read_table(output_root / STAGING_DIR / relative)
    if len(frames) != dataset_to_index - dataset_from_index:
        raise ValueError(
            f"episode {episode_index}: {len(frames)} staged rows, expected {dataset_to_index - dataset_from_index}"
        )
    frames = frames.set_column(
        frames.schema.get_field_index("task_index"),
        "task_index",
        pa.array(np.full(len(frames), task_index, dtype=np.int64)),
    )
    frames = frames.append_column("index", pa.array(np.arange(dataset_from_index, dataset_to_index, dtype=np.int64)))
    destination = output_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    pq.write_table(frames, temporary)
    os.replace(temporary, destination)


def finalize(args: argparse.Namespace) -> None:
    output_root = pathlib.Path(args.output_root)
    plan_table = pd.read_parquet(output_root / PLAN_FILE)
    failures = [
        line
        for path in sorted((output_root / "failures").glob("*.jsonl"))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if failures:
        raise RuntimeError(f"{len(failures)} episodes failed to convert, e.g. {failures[0]}")
    records = []
    for episode_index in plan_table["episode_index"]:
        chunk_index, file_index = divmod(int(episode_index), CHUNKS_SIZE)
        record_path = (
            output_root / STAGING_DIR / DATA_PATH.format(chunk_index=chunk_index, file_index=file_index)
        ).with_suffix(".json")
        if not record_path.exists():
            raise FileNotFoundError(f"episode {episode_index} is not converted ({record_path} missing)")
        records.append(json.loads(record_path.read_text()))
    episodes = pd.DataFrame(records)
    prompts = sorted(episodes["prompt"].unique())
    task_index_by_prompt = {prompt: task_index for task_index, prompt in enumerate(prompts)}
    episodes["task_index"] = episodes["prompt"].map(task_index_by_prompt)
    episodes["dataset_to_index"] = episodes["length"].cumsum()
    episodes["dataset_from_index"] = episodes["dataset_to_index"] - episodes["length"]

    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(
                _write_final_frames,
                output_root,
                int(record.episode_index),
                int(record.task_index),
                int(record.dataset_from_index),
                int(record.dataset_to_index),
            )
            for record in episodes.itertuples()
        ]
        for num_written, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            future.result()
            if num_written % 5000 == 0:
                logging.info("finalize: wrote %d of %d episodes' frames", num_written, len(futures))

    chunk_indices, file_indices = np.divmod(episodes["episode_index"].to_numpy(), CHUNKS_SIZE)
    meta = pd.DataFrame(
        {
            "episode_index": episodes["episode_index"],
            "tasks": [[prompt] for prompt in episodes["prompt"]],
            "length": episodes["length"],
            "data/chunk_index": chunk_indices,
            "data/file_index": file_indices,
            "dataset_from_index": episodes["dataset_from_index"],
            "dataset_to_index": episodes["dataset_to_index"],
        }
    )
    for video_key in CAMERA_RENAMES.values():
        meta[f"videos/observation.images.{video_key}/chunk_index"] = chunk_indices
        meta[f"videos/observation.images.{video_key}/file_index"] = file_indices
        meta[f"videos/observation.images.{video_key}/from_timestamp"] = 0.0
        meta[f"videos/observation.images.{video_key}/to_timestamp"] = episodes["length"] / TARGET_FPS
    meta["meta/episodes/chunk_index"] = 0
    meta["meta/episodes/file_index"] = 0
    (output_root / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    meta.to_parquet(output_root / "meta/episodes/chunk-000/file-000.parquet", index=False)
    pd.DataFrame({"task_index": range(len(prompts))}, index=pd.Index(prompts, name="task")).to_parquet(
        output_root / "meta/tasks.parquet"
    )
    episodes[
        [
            "episode_index",
            "source_task",
            "source_robot_type",
            "source_episode_index",
            "source_length",
            "num_reset_frames",
            "mcap_path",
        ]
    ].to_parquet(output_root / "meta/episode_sources.parquet", index=False)
    pd.DataFrame(
        [
            {"episode_index": record.episode_index, "from_frame": start, "to_frame": end, "subtask": label}
            for record in episodes.itertuples()
            for start, end, label in record.subtask_runs
        ]
    ).to_parquet(output_root / "meta/episode_subtasks.parquet", index=False)

    source_info = json.loads((output_root / "source_info.json").read_text())
    features = {
        key: value
        for key, value in source_info["features"].items()
        if key not in DROPPED_FRAME_COLUMNS and not key.startswith("observation.images.")
    }
    for camera, video_key in CAMERA_RENAMES.items():
        feature = copy.deepcopy(source_info["features"][f"observation.images.{camera}"])
        feature["info"].update({"video.codec": "h264", "video.fps": TARGET_FPS, "video.pix_fmt": "yuv420p"})
        features[f"observation.images.{video_key}"] = feature
    info = {
        "codebase_version": "v3.0",
        "robot_type": "yam",
        "total_episodes": len(episodes),
        "total_frames": int(episodes["length"].sum()),
        "total_tasks": len(prompts),
        "chunks_size": CHUNKS_SIZE,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": TARGET_FPS,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": features,
    }
    (output_root / "meta/info.json").write_text(json.dumps(info, indent=4))
    (output_root / "videos/per_camera_video_encoding.json").write_text(
        json.dumps(
            {
                "codec": "libx264",
                **X264_OPTIONS,
                "gop_size": GOP_SIZE,
                "fps": TARGET_FPS,
                "source": args.source,
                "frame_stride": FRAME_STRIDE,
            },
            indent=4,
        )
    )
    logging.info("finalized %d episodes, %d frames, %d tasks", len(episodes), info["total_frames"], len(prompts))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("plan", "convert", "finalize"))
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--source", default=DEFAULT_SOURCE, help="fsspec URL of the release: its Hugging Face repo or a local copy"
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--scratch-dir", default=os.environ.get("TMPDIR", "/tmp"))
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="finalize: processes writing frames")
    parser.add_argument("--tasks", default=None, help="plan: comma-separated task directories (a pilot); default all")
    parser.add_argument("--episodes-per-task", type=int, default=None, help="plan: keep each task's first N (a pilot)")
    args = parser.parse_args()
    {"plan": plan, "convert": convert, "finalize": finalize}[args.phase](args)


if __name__ == "__main__":
    main()
