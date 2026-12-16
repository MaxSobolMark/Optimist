# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Read-only HTTP interface to a dataset exploration index."""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from collections import defaultdict
import dataclasses
import gzip
import hashlib
import http.server
import io
import json
import logging
import pathlib
import pickle
import random
import sqlite3
import statistics
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any, NamedTuple
import urllib.parse
import zlib

import numpy as np
import pyarrow.fs

from apps.dataset_exploration_webapp import robot_actions
from apps.dataset_exploration_webapp.index import DATASET_NAMES
from apps.dataset_exploration_webapp.index import INTEGRATED_DATASETS
from apps.dataset_exploration_webapp.index import PromptVariants
from apps.dataset_exploration_webapp.index import RewriteStatus
from apps.dataset_exploration_webapp.index import config_provenance
from apps.dataset_exploration_webapp.index import dataset_kinds
from apps.dataset_exploration_webapp.index import load_config
from apps.dataset_exploration_webapp.index import load_prompt_variants
from apps.dataset_exploration_webapp.index import read_provenance
from apps.dataset_exploration_webapp.prompt_search import PromptSearch

if TYPE_CHECKING:
    import optimist_core.array_typing as at

# Names the cached clip encoding: clips written by another encoding are ignored rather than served. A keyframe every
# 30 frames bounds a seek's decoding while costing far fewer bytes than denser keyframes, which matters because the
# viewer is usually reached over a slow SSH tunnel where the clip transfer, not the encode, dominates the wait.
VIDEO_ENCODING = "g30crf26"


def video_filter(payload: dict) -> str:
    selection = "+".join(f"between(n,{start},{end - 1})" for start, end in payload["source_intervals"])
    return f"select='{selection}',setpts=N/({payload['fps']}*TB)"


def source_frame(payload: dict, displayed_frame: int) -> int:
    """Map a displayed frame to its frame index in the unfiltered episode.

    Displayed frames number only the training-eligible frames, with filtered gaps removed;
    `payload["source_intervals"]` lists their half-open [start, end) runs in unfiltered-episode frames.
    """
    remaining = displayed_frame
    for start, end in payload["source_intervals"]:
        if remaining < end - start:
            return start + remaining
        remaining -= end - start
    raise ValueError(f"Frame {displayed_frame} is past the episode's {payload['frames']} retained frames")


class SourceFiles:
    """Local copies of the index's source videos.

    Local paths pass through unchanged; each gs:// object is downloaded once into
    `directory/<bucket>/<object>` on first use.
    """

    def __init__(self, directory: pathlib.Path):
        self.directory = directory
        self.locks: dict[str, threading.Lock] = {}
        self.registry_lock = threading.Lock()

    def local_path(self, path: str) -> str:
        """A local file for `path`, blocking on the download of a gs:// object that is not cached yet."""
        if not path.startswith("gs://"):
            return path
        local = self.directory / path.removeprefix("gs://")
        with self.registry_lock:
            lock = self.locks.setdefault(path, threading.Lock())
        with lock:
            if not local.exists():
                local.parent.mkdir(parents=True, exist_ok=True)
                partial = local.with_name(local.name + ".partial")
                pyarrow.fs.copy_files(path, str(partial))
                partial.replace(local)
        return str(local)

    def available(self, path: str) -> bool:
        """Whether `path` can be served: local paths must exist; gs:// objects are assumed to exist."""
        return path.startswith("gs://") or pathlib.Path(path).is_file()


class TrainingSampleAssetProvider:
    """Routes the training loader's `.mp4` reads through `SourceFiles`, so gs:// videos decode from local copies.

    Parquet and other metadata reads keep their gs:// paths, which the loader reads directly. No
    observation clip is materialized, so the loader decodes every image view from video.
    """

    def __init__(self, source_files: SourceFiles):
        self.source_files = source_files

    def resolve_path(self, source_path: str) -> str:
        return self.source_files.local_path(source_path) if source_path.endswith(".mp4") else source_path


# A dataset kind (see `dataset_kinds`), the name of one of its LeRobot sources and the LeRobot episode index the
# loader is restricted to, or None for a loader over the whole source.
type LoaderKey = tuple[str, str, int | None]


class SourceLoader(NamedTuple):
    dataset: Any
    # LeRobot `episode_index` values in loader position order.
    episode_indices: list[int]


class LoaderBuild(NamedTuple):
    thread: threading.Thread
    started_at_monotonic_seconds: float


class ResolvedMix(NamedTuple):
    """The index config's action horizon and each dataset kind's resolved sub-dataset config."""

    action_horizon: int
    data_configs: dict[str, Any]


class MixResolution:
    """Resolves the index's training config in the background, once, shared by every feature that needs it.

    The index's config as currently registered must still be the one it was built from (`config_provenance`), or every
    sample would be assembled under other settings than the index shows. Resolving discovers every dataset source on
    GCS, which takes minutes, and depends only on that provenance, so the result is saved in `cache` under a hash of
    it and a restart reads it back in seconds. Delete the file to rediscover sources that changed in the bucket.
    """

    def __init__(self, provenance: dict, cache: pathlib.Path):
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.mix: ResolvedMix | None = None
        provenance_hash = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
        self.cache_path = cache / f"resolved-mix-{provenance_hash}.pkl"
        threading.Thread(target=self.resolve, args=(provenance,), daemon=True).start()

    def resolve(self, provenance: dict) -> None:
        try:
            config = load_config(provenance["config"])
            current = config_provenance(provenance["config"], config)
            changed = sorted(
                kind for kind, spec in provenance["sub_datasets"].items() if current["sub_datasets"].get(kind) != spec
            )
            mix_changed = current["mix"] != provenance["mix"]
            if changed or mix_changed:
                raise ValueError(
                    f"{provenance['config']} has changed since the index was built (datasets {changed}, joint "
                    f"settings {'changed' if mix_changed else 'unchanged'}); rebuild them"
                )
            if self.cache_path.exists():
                self.mix = pickle.loads(self.cache_path.read_bytes())
            else:
                resolved = config.data.create(config.assets_dirs, config.model, load_norm_stats=False)
                self.mix = ResolvedMix(
                    config.model.action_horizon,
                    dict(zip(dataset_kinds(config.data), resolved.lerobot_sub_data_configs, strict=True)),
                )
                partial = self.cache_path.with_suffix(".partial")
                partial.write_bytes(pickle.dumps(self.mix))
                partial.replace(self.cache_path)
            logging.info("Resolved %s", provenance["config"])
        except BaseException as error:
            logging.exception("Could not resolve the training configuration")
            self.error = error
        finally:
            self.ready.set()

    def wait(self, timeout: float | None = None) -> ResolvedMix:
        """The resolved mix; raises ValueError while it is resolving (after `timeout`) or when resolving failed."""
        if not self.ready.wait(timeout=timeout):
            raise ValueError("The training configuration is still resolving; try again in a few minutes")
        if self.error is not None:
            raise ValueError(f"The training configuration failed to resolve: {self.error}")
        assert self.mix is not None
        return self.mix


class TrainingSamples:
    """Assembles real training samples with the index's own training config: image views with their crops, the
    prompt, and the state and action chunk drawn on the robot.

    The configuration comes from `MixResolution`. A sample's loader is built in the background on its first request,
    restricted to the requested episode: a loader's build walks every episode it holds, so a whole-source loader of a
    large dataset takes hours where one episode takes seconds. RoboCOIN's loaders keep their whole (small) source,
    because its precompute cache is keyed by a source's episode list. At most `MAX_LOADERS` loaders are kept, least
    recently used evicted first. Samples are assembled one at a time because the loader draws crops and RoboCOIN
    subtask slots from NumPy's global RNG, which a request seeds so that a sample can be redrawn exactly.
    """

    MAX_LOADERS = 16
    # How long a request blocks on its loader's build before reporting that the build is still running.
    FIRST_REQUEST_WAIT_SECONDS = 90

    def __init__(self, resolution: MixResolution, source_files: SourceFiles, prompt_variants: PromptVariants | None):
        self.resolution = resolution
        self.prompt_variants = prompt_variants
        self.provider = TrainingSampleAssetProvider(source_files)
        self.loaded: OrderedDict[LoaderKey, SourceLoader] = OrderedDict()
        self.builds: dict[LoaderKey, LoaderBuild] = {}
        self.build_errors: dict[LoaderKey, BaseException] = {}
        self.registry_lock = threading.Lock()
        self.assembly_lock = threading.Lock()

    def loader_key(self, kind: str, source: str, episode: int) -> LoaderKey:
        robocoin = self.resolution.wait().data_configs[kind].lerobot_dataset_class == "robocoin"
        return (kind, source, None if robocoin else episode)

    def start_build(self, key: LoaderKey) -> threading.Thread:
        """Start building `key`'s loader in the background, or return the build already running.

        Clears a recorded build failure, so a failed build is retried.
        """
        with self.registry_lock:
            if key in self.builds:
                return self.builds[key].thread
            self.build_errors.pop(key, None)
            thread = threading.Thread(target=self.build, args=(key,), daemon=True)
            self.builds[key] = LoaderBuild(thread, time.monotonic())
        thread.start()
        return thread

    def build(self, key: LoaderKey) -> None:
        """Build and cache `key`'s loader, evicting the least recently used loaders."""
        from optimist_data import lerobot_loader as _lerobot_loader
        from optimist_data.lerobot_rl_dataset import read_sorted_episode_indices

        kind, source, episode = key
        try:
            logging.info("Building the training loader for %s/%s episode %s", kind, source, episode)
            mix = self.resolution.wait()
            data_config = mix.data_configs[kind]
            spec = next(spec for spec in data_config.lerobot_datasets if spec.name == source)
            episode_indices = read_sorted_episode_indices(spec.root)
            spec = dataclasses.replace(spec, weight=1.0)
            if episode is not None:
                spec = dataclasses.replace(spec, keep_episode_indices=(episode_indices.index(episode),))
            single = dataclasses.replace(data_config, lerobot_datasets=(spec,))
            dataset = _lerobot_loader.create_lerobot_rl_dataset(single, mix.action_horizon)
            with self.registry_lock:
                self.loaded[key] = SourceLoader(dataset, episode_indices)
                while len(self.loaded) > self.MAX_LOADERS:
                    self.loaded.popitem(last=False)
            logging.info("Training loader ready for %s/%s episode %s", kind, source, episode)
        except BaseException as error:
            logging.exception("Could not build the training loader for %s/%s", kind, source)
            with self.registry_lock:
                self.build_errors[key] = error
        finally:
            with self.registry_lock:
                del self.builds[key]

    def source_loader(self, kind: str, source: str, episode: int) -> SourceLoader:
        """A loader holding `episode` of the source, building it first if needed.

        Raises ValueError when the build failed or is still running after `FIRST_REQUEST_WAIT_SECONDS`.
        """
        key = self.loader_key(kind, source, episode)
        with self.registry_lock:
            if key in self.loaded:
                self.loaded.move_to_end(key)
                return self.loaded[key]
            if key in self.build_errors:
                error = self.build_errors.pop(key)
                raise ValueError(f"Building the training loader for {source} failed: {error}")
        self.start_build(key).join(timeout=self.FIRST_REQUEST_WAIT_SECONDS)
        with self.registry_lock:
            if key in self.loaded:
                return self.loaded[key]
            if key in self.build_errors:
                raise ValueError(f"Building the training loader for {source} failed: {self.build_errors.pop(key)}")
            minutes = (time.monotonic() - self.builds[key].started_at_monotonic_seconds) / 60
        raise ValueError(f"The training loader for {source} is still building ({minutes:.0f} min so far). Try again.")

    def sample(self, kind: str, source: str, payload: dict, displayed_frame: int, seed: int) -> dict[str, Any]:
        """Assemble the training sample at `displayed_frame` of the episode in `payload`, from `source` of `kind`.

        Seeds NumPy's and Python's global RNGs with `seed`, so the crop, RoboCOIN subtask and prompt-variant
        draws repeat for a repeated seed. `training_prompt` is the drawn rewrite, the source prompt when
        prompt variants are not loaded or do not cover `kind`, and None when the variants file lacks the
        prompt. Each view's frames are JPEG data URLs. `robot_page` is the HTML page of the sample's state and action
        chunk on the source's robot and `robot_ik` its largest IK residuals per arm (`robot_actions.sample_scene_page`),
        or `robot_error` says why they could not be drawn. Raises ValueError while the configuration or the source's
        loader is not ready.
        """
        import optimist_data.lerobot_asset_provider as _lerobot_asset_provider

        mix = self.resolution.wait(timeout=1)
        native_frame = source_frame(payload, displayed_frame)
        loader = self.source_loader(kind, source, payload["episode"])
        with self.assembly_lock:
            position = loader.episode_indices.index(payload["episode"])
            episode_start = int(loader.dataset.episode_boundaries[0][position][0])
            np.random.seed(seed)
            with _lerobot_asset_provider.activate(self.provider):
                sample = loader.dataset.assemble_frame_at(0, episode_start + native_frame)
            prompt = str(sample["prompt"])
            training_prompt: str | None = prompt
            rewrites = None
            if self.prompt_variants is not None:
                rewrites = self.prompt_variants.describe(prompt, [kind])
                if rewrites["status"] is RewriteStatus.MISSING:
                    training_prompt = None
                elif rewrites["status"] is RewriteStatus.REWRITTEN:
                    # The training sampler draws with Python's `random`, seeded here so a redraw is exact.
                    random.seed(seed)
                    training_prompt = self.prompt_variants.sampler({"prompt": prompt, "dataset_id": kind})["prompt"]
            rig_inputs = self.rig_inputs(kind, loader, position, payload["episode"], native_frame)
        views, camera_frames, camera_times = [], [], []
        for view in mix.data_configs[kind].image_views:
            frames: at.Float[np.ndarray, "3 time height width"] = np.asarray(sample[view.output_key])
            if view.normalize_to == "minus_one_one":
                frames = (frames + 1.0) / 2.0
            pixels: at.UInt8[np.ndarray, "time height width 3"] = (
                np.clip(np.round(frames * 255.0), 0, 255).astype(np.uint8).transpose(1, 2, 3, 0)
            )
            for offset, image in zip(view.offsets, pixels, strict=True):
                if offset >= 0:
                    camera_frames.append(image)
                    camera_times.append(offset)
            views.append(
                {
                    "key": view.output_key,
                    "offsets": list(view.offsets),
                    "is_pad": np.asarray(sample[f"{view.output_key}_is_pad"]).tolist(),
                    "frames": [jpeg_data_url(image) for image in pixels],
                }
            )
        result = {
            "frame": displayed_frame,
            "native_frame": native_frame,
            "seed": seed,
            "prompt": prompt,
            "training_prompt": training_prompt,
            "rewrites": rewrites,
            "views": views,
        }
        try:
            rig = robot_actions.robot_rig(kind, source, **rig_inputs)
            actions = np.asarray(sample["actions"])
            action_fps = float(sample["fps"])
            order = np.argsort(camera_times, kind="stable")
            result["robot_page"], result["robot_ik"] = robot_actions.sample_scene_page(
                rig,
                np.asarray(sample["observation"]["state"]),
                actions,
                action_fps,
                [camera_frames[index] for index in order],
                np.asarray(camera_times)[order],
                f"Robot: {rig.robot}. Solid: the state at this frame. Translucent: the {len(actions)}-step action "
                f"chunk this sample trains on, at {action_fps:g} Hz.",
            )
        except Exception as error:
            logging.exception("Could not draw the robot of %s/%s", kind, source)
            result["robot_error"] = f"{type(error).__name__}: {error}"
        return result

    @staticmethod
    def rig_inputs(kind: str, loader: SourceLoader, position: int, episode: int, native_frame: int) -> dict[str, Any]:
        """The per-episode inputs `robot_actions.robot_rig` needs, read after the sample is assembled.

        ABC's arm mount and gripper are the episode's calibration, which the loader caches on assembling one of its
        frames; AgiBot Beta's arms ride on its torso, whose measured pitch and lift are read at the frame.
        """
        if kind in robot_actions.YAM_DATASET_KINDS:
            calibration = loader.dataset.eef_calibration(0, episode)
            return {} if calibration is None else {"yam_calibration": calibration}
        if kind == "agibot_beta":
            column = "observation.states.waist.position"
            return {
                "waist_pitch_lift": loader.dataset.inspect_episode_columns(0, position, [column])[column][native_frame]
            }
        return {}


def displayed_spans(payload: dict, start: int, end: int) -> list[tuple[int, int]]:
    """The displayed-frame [start, end) runs of the unfiltered-episode frames [start, end) that training retains.

    The inverse of `source_frame`: frames outside `payload["source_intervals"]` are dropped and the rest renumbered
    contiguously, so one source run can split into several displayed runs.
    """
    spans = []
    displayed = 0
    for kept_start, kept_end in payload["source_intervals"]:
        low, high = max(start, kept_start), min(end, kept_end)
        if low < high:
            spans.append((displayed + low - kept_start, displayed + high - kept_start))
        displayed += kept_end - kept_start
    return spans


class ArgusSteps:
    """The Argus play-by-play steps of indexed episodes, as the Argus video model trains on them.

    Training (`BaseLeRobotRlDataset.attach_argus_step_table`) prompts every frame of a labelled episode with the step
    covering it, stripped, and with "" between steps; datasets that `argus_step_table_name` maps to no table keep their
    own prompts. The tables are the nine-dataset video config's, mapped onto this index's datasets. They load in
    the background at startup.
    """

    def __init__(self, resolution: MixResolution):
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.table_names: dict[str, str | None] = {}
        # Per dataset kind: the table, its row of each (repo id, LeRobot episode index), and each row's
        # [first, one-past-last) step indices.
        self.tables: dict[str, tuple[Any, dict[tuple[str, int], int], np.ndarray]] = {}
        threading.Thread(target=self.load, args=(resolution,), daemon=True).start()

    def load(self, resolution: MixResolution) -> None:
        try:
            from optimist.training import utils as _training_utils
            from optimist_data.argus_step_tables import StepTable
            from optimist_data.data_configs.joint import argus_step_table_name

            # The explorer displays the original merged labels, before arm prefixes and prompt mixing.
            directory = "gs://YOUR-EU-DATA/step_tables/argus_v1_flora_v1"
            _training_utils.validate_config_gcs_regions({"argus_step_tables_dir": directory})
            for kind, data_config in resolution.wait().data_configs.items():
                name = argus_step_table_name(data_config)
                self.table_names[kind] = name
                if name is None:
                    continue
                table = StepTable.load(f"{directory}/{name}.npz")
                rows = {
                    (table.repo_ids[repo], episode): row
                    for row, (repo, episode) in enumerate(
                        zip(table.episode_repo_index.tolist(), table.episode_index.tolist(), strict=True)
                    )
                }
                self.tables[kind] = (table, rows, table.episode_step_slices())
                logging.info("Argus %s steps loaded for %s", name, kind)
        except BaseException as error:
            logging.exception("Could not load the Argus step tables")
            self.error = error
        finally:
            self.ready.set()

    def episode_steps(self, kind: str, payload: dict) -> dict[str, Any]:
        """The steps training reads for the episode in `payload`, in displayed frames.

        `status` is "loading", "failed", "no_table" (training gives this dataset no Argus steps), "unlabelled",
        "length_mismatch" (the table's episode has another length, which training rejects) or "labelled", with
        `steps` as `{"start", "end", "text"}`.
        """
        if not self.ready.is_set():
            return {"status": "loading"}
        if self.error is not None:
            return {"status": "failed", "error": str(self.error)}
        name = self.table_names[kind]
        if name is None:
            return {"status": "no_table"}
        table, rows, step_slices = self.tables[kind]
        row = rows.get((payload["repo_id"], payload["episode"]))
        if row is None or step_slices[row, 0] == step_slices[row, 1]:
            return {"status": "unlabelled", "table": name}
        if int(table.episode_num_frames[row]) != payload["source_frames"]:
            return {"status": "length_mismatch", "table": name, "table_frames": int(table.episode_num_frames[row])}
        steps = [
            {"start": start, "end": end, "text": table.step_texts[step].strip()}
            for step in range(int(step_slices[row, 0]), int(step_slices[row, 1]))
            for start, end in displayed_spans(
                payload, int(table.step_start_frame[step]), int(table.step_end_frame[step])
            )
        ]
        return {"status": "labelled", "table": name, "steps": steps}


# =============================================================================
# The subtask labels datasets ship with
# =============================================================================

# Datasets whose own subtask labels training does not read; the Atlas shows them in a lane of their own.
SUBTASK_LABEL_DATASETS = ("abc_130k", "fineart", "realsource", "worldengine")
# Datasets whose own subtask labels are their training prompts, already shown in the prompt lanes.
SUBTASK_PROMPT_DATASETS = ("robocoin", "agibot_world", "agibot_world_2026", "agibot_beta")
# The WorldEngine copy that training reads left out the release's per-frame subtask labels. A later conversion of the
# same release keeps them; its episodes are matched to the training copy's by source task and source episode.
WORLDENGINE_SUBTASKS_ROOT = "gs://YOUR-EU-DATA/lerobot/per_camera_reencoded/WorldEngine_v2"

# One episode's labels as [start, end) frames of the unfiltered episode and their texts.
type SubtaskRuns = list[tuple[int, int, str]]


class SubtaskSource(NamedTuple):
    """The subtask labels of one LeRobot tree, by LeRobot episode index.

    `labelled_lengths` holds each episode's length in the copy the labels were made on, when that is not the copy
    training reads; an episode whose two copies differ is reported instead of shown.
    """

    runs: dict[int, SubtaskRuns]
    labelled_lengths: dict[int, int] | None = None


def dataset_root(payload: dict) -> str:
    """The LeRobot tree an indexed episode comes from, read from its first video's path."""
    root, separator, _ = payload["videos"][0]["path"].partition("/videos/")
    if not separator:
        raise ValueError(f"Video path {payload['videos'][0]['path']!r} is not under a LeRobot videos/ directory")
    return root


def _jsonl_records(path: Any) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def abc_subtask_runs(root: str) -> dict[int, SubtaskRuns]:
    """ABC's human subtask annotations (`action_config` in `meta/episodes.jsonl`)."""
    from etils import epath

    return {
        int(record["episode_index"]): [
            (int(segment["start_frame"]), int(segment["end_frame"]), str(segment["action_text"]).strip())
            for segment in record.get("action_config") or ()
        ]
        for record in _jsonl_records(epath.Path(root) / "meta" / "episodes.jsonl")
    }


def fineart_subtask_runs(root: str) -> dict[int, SubtaskRuns]:
    """FineART's subtasks (`subtasks` in `meta/episodes.jsonl`, each a start time in seconds and a text); each one runs
    until the next starts, the last one to the episode's end."""
    from etils import epath

    meta = epath.Path(root) / "meta"
    fps = json.loads((meta / "info.json").read_text())["fps"]
    runs = {}
    for record in _jsonl_records(meta / "episodes.jsonl"):
        starts = [round(subtask["start_s"] * fps) for subtask in record["subtasks"]]
        ends = [*starts[1:], int(record["length"])]
        runs[int(record["episode_index"])] = [
            (start, end, subtask["text"].strip())
            for start, end, subtask in zip(starts, ends, record["subtasks"], strict=True)
        ]
    return runs


def realsource_subtask_runs(root: str) -> dict[int, SubtaskRuns]:
    """RealSource's annotated steps (`task_steps` in `meta/episodes.jsonl`), which leave gaps between steps."""
    from etils import epath

    return {
        int(record["episode_index"]): [
            (int(step["start_frame"]), int(step["end_frame"]), step["step_name"].strip())
            for step in record["task_steps"]
        ]
        for record in _jsonl_records(epath.Path(root) / "meta" / "episodes.jsonl")
    }


def worldengine_subtask_source(root: str, labelled_root: str = WORLDENGINE_SUBTASKS_ROOT) -> SubtaskSource:
    """WorldEngine's per-frame subtask labels from `labelled_root`, keyed by the episode indices of the copy at
    `root`. Frames without a label are left out."""
    from etils import epath
    import pandas as pd

    from apps.dataset_exploration_webapp.index import read_episode_catalog

    def parquet(tree: str, name: str) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO((epath.Path(tree) / "meta" / name).read_bytes()))

    source_key = ["source_task", "source_episode_index"]
    matched = parquet(root, "episode_sources.parquet")[["episode_index", *source_key]].merge(
        parquet(labelled_root, "episode_sources.parquet")[["episode_index", *source_key]],
        on=source_key,
        suffixes=("", "_labelled"),
        validate="one_to_one",
    )
    episode_of_labelled = dict(zip(matched["episode_index_labelled"], matched["episode_index"], strict=True))
    runs: dict[int, SubtaskRuns] = {}
    labels = parquet(labelled_root, "episode_subtasks.parquet")
    for labelled_episode, start, end, text in labels[["episode_index", "from_frame", "to_frame", "subtask"]].itertuples(
        index=False
    ):
        episode = episode_of_labelled.get(int(labelled_episode))
        if episode is not None and text.strip():
            runs.setdefault(int(episode), []).append((int(start), int(end), text.strip()))
    labelled_lengths = {
        int(episode_of_labelled[labelled_episode]): entry.length
        for labelled_episode, entry in read_episode_catalog(labelled_root).items()
        if labelled_episode in episode_of_labelled
    }
    return SubtaskSource(runs, labelled_lengths)


def read_subtask_source(dataset: str, root: str) -> SubtaskSource:
    if dataset == "abc_130k":
        return SubtaskSource(abc_subtask_runs(root))
    if dataset == "fineart":
        return SubtaskSource(fineart_subtask_runs(root))
    if dataset == "realsource":
        return SubtaskSource(realsource_subtask_runs(root))
    if dataset == "worldengine":
        return worldengine_subtask_source(root)
    raise ValueError(f"No reader for {dataset!r}'s subtask labels")


class DatasetSubtasks:
    """The subtask labels that datasets ship with, for the indexed episodes of `SUBTASK_LABEL_DATASETS`.

    Every LeRobot tree the index's episodes of those datasets come from is read in the background at startup.
    """

    def __init__(self, database: pathlib.Path):
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.sources: dict[str, SubtaskSource] = {}
        threading.Thread(target=self.load, args=(database,), daemon=True).start()

    def load(self, database: pathlib.Path) -> None:
        import concurrent.futures

        try:
            placeholders = ",".join("?" * len(SUBTASK_LABEL_DATASETS))
            with sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=60) as connection:
                first_episodes = connection.execute(
                    f"SELECT dataset, payload FROM episodes WHERE id IN (SELECT MIN(id) FROM episodes "
                    f"WHERE dataset IN ({placeholders}) GROUP BY dataset, source)",
                    SUBTASK_LABEL_DATASETS,
                ).fetchall()
            roots = sorted(
                {(dataset, dataset_root(json.loads(zlib.decompress(payload)))) for dataset, payload in first_episodes}
            )
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                sources = pool.map(lambda dataset_and_root: read_subtask_source(*dataset_and_root), roots)
                self.sources = {root: source for (_, root), source in zip(roots, sources, strict=True)}
            logging.info("Dataset subtask labels loaded from %d trees", len(roots))
        except BaseException as error:
            logging.exception("Could not load the datasets' subtask labels")
            self.error = error
        finally:
            self.ready.set()

    def episode_subtasks(self, dataset: str, payload: dict) -> dict[str, Any]:
        """The dataset's own subtask labels for the episode in `payload`, in displayed frames.

        `status` is "in_prompts" (the labels are the training prompts), "none" (the dataset has none), "loading",
        "failed", "unlabelled", "length_mismatch" (the labels were made on a copy of another length, or run past the
        episode's end) or "labelled", with `steps` as `{"start", "end", "text"}`.
        """
        if dataset in SUBTASK_PROMPT_DATASETS:
            return {"status": "in_prompts"}
        if dataset not in SUBTASK_LABEL_DATASETS:
            return {"status": "none"}
        if not self.ready.is_set():
            return {"status": "loading"}
        if self.error is not None:
            return {"status": "failed", "error": str(self.error)}
        source = self.sources[dataset_root(payload)]
        runs = source.runs.get(payload["episode"])
        if not runs:
            return {"status": "unlabelled"}
        labelled_frames = (
            max(end for _, end, _ in runs)
            if source.labelled_lengths is None
            else source.labelled_lengths[payload["episode"]]
        )
        if labelled_frames > payload["source_frames"] or (
            source.labelled_lengths is not None and labelled_frames != payload["source_frames"]
        ):
            return {"status": "length_mismatch", "labelled_frames": labelled_frames}
        steps = [
            {"start": start, "end": end, "text": text}
            for run_start, run_end, text in runs
            if text
            for start, end in displayed_spans(payload, run_start, run_end)
        ]
        return {"status": "labelled", "steps": steps}


def jpeg_data_url(image: at.UInt8[np.ndarray, "height width 3"]) -> str:
    """Encode an RGB image as a base64 JPEG data URL for an inline <img>."""
    import PIL.Image

    buffer = io.BytesIO()
    PIL.Image.fromarray(image).save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


GROUPINGS = ("prompt", "task", "subtask")
_NO_DURATIONS = {"median": None, "mean": None, "min": None, "max": None}


def summary(
    connection: sqlite3.Connection, dataset: str, labelled: frozenset[int] = frozenset(), group: str = "prompt"
) -> list[dict]:
    """Census rows keyed by training prompt, by the coarse LeRobot task the episode was recorded for, or by ABC's
    annotated subtasks.

    Grouping by task attributes every retained segment of an episode to each of that episode's tasks,
    so a segment whose prompt differs from the task name still counts toward the task. Task and subtask rows also
    carry `dataset_episodes`, the training episodes the index's catalog lists for them, so a task none of whose
    episodes the index holds (`index.py --episodes-per-task` samples them) still gets a row. Subtask rows come from
    the catalog alone.
    """
    if group not in GROUPINGS:
        raise ValueError(f"Unknown grouping {group!r}; expected one of {GROUPINGS}")
    catalog = {
        text: (total, indexed)
        for text, total, indexed in connection.execute(
            "SELECT text,SUM(episodes),SUM(indexed) FROM catalog WHERE dataset=? AND kind=? GROUP BY text",
            (dataset, group),
        )
    }
    if group == "subtask":
        rows = [
            {
                "label": text,
                "segments": 0,
                "episodes": indexed,
                "dataset_episodes": total,
                "labelled_episodes": 0,
                "eligible": 0,
                "allowed": True,
                "frames": _NO_DURATIONS,
                "seconds": _NO_DURATIONS,
            }
            for text, (total, indexed) in catalog.items()
        ]
        return sorted(rows, key=lambda item: (-item["dataset_episodes"], item["label"]))
    if group == "prompt":
        query = "SELECT prompt,episode_id,end-start,seconds,eligible,allowed FROM segments WHERE dataset=?"
    else:
        query = (
            "SELECT t.task,s.episode_id,s.end-s.start,s.seconds,s.eligible,s.allowed FROM segments s "
            "JOIN episode_tasks t ON t.episode_id=s.episode_id WHERE s.dataset=?"
        )
    groups = defaultdict(list)
    for row in connection.execute(query, (dataset,)):
        groups[row[0]].append(row[1:])
    result = []
    for label, rows in groups.items():
        episodes = {row[0] for row in rows}
        item = {
            "label": label,
            "segments": len(rows),
            "episodes": len(episodes),
            "labelled_episodes": len(episodes & labelled),
            "eligible": sum(row[3] for row in rows),
            "allowed": bool(rows[0][4]),
        }
        for name, index in (("frames", 1), ("seconds", 2)):
            values = [row[index] for row in rows]
            item[name] = {
                "median": statistics.median(values),
                "mean": statistics.mean(values),
                "min": min(values),
                "max": max(values),
            }
        if group == "task" and catalog:
            item["dataset_episodes"] = catalog[label][0] if label in catalog else item["episodes"]
        result.append(item)
    if group == "task":
        result.extend(
            {
                "label": text,
                "segments": 0,
                "episodes": 0,
                "dataset_episodes": total,
                "labelled_episodes": 0,
                "eligible": 0,
                "allowed": True,
                "frames": _NO_DURATIONS,
                "seconds": _NO_DURATIONS,
            }
            for text, (total, _) in catalog.items()
            if text not in groups
        )
    return sorted(result, key=lambda item: (-item["eligible"], -item.get("dataset_episodes", 0), item["label"]))


def dataset_shares(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    """Each dataset's training samples (clip starts) and their hours, estimated where the index samples episodes.

    A sampled source's count is its indexed samples scaled by its frames in the metadata over its indexed episodes'
    frames; an unsampled source's is exact. `estimated` says whether any source of the dataset was scaled.
    """
    rows = connection.execute(
        "SELECT e.dataset, e.source, SUM(e.frames), SUM(e.frames/e.fps), t.frames, t.indexed_frames "
        "FROM episodes e LEFT JOIN source_totals t ON t.dataset=e.dataset AND t.source=e.source "
        "GROUP BY e.dataset, e.source"
    )
    shares: dict[str, dict[str, Any]] = {}
    for dataset, _, samples, seconds, frames, indexed_frames in rows:
        scale = 1.0 if frames is None or indexed_frames in (None, 0) else frames / indexed_frames
        share = shares.setdefault(dataset, {"dataset": dataset, "samples": 0.0, "hours": 0.0, "estimated": False})
        share["samples"] += samples * scale
        share["hours"] += seconds * scale / 3600
        share["estimated"] |= scale != 1.0
    return sorted(shares.values(), key=lambda share: -share["samples"])


def prompt_census(connection: sqlite3.Connection) -> dict[str, list[dict]]:
    """Per-dataset sample, segment and episode counts of every training prompt, across all datasets."""
    census = defaultdict(list)
    for prompt, dataset, eligible, segments, episodes in connection.execute(
        "SELECT prompt,dataset,SUM(eligible),COUNT(*),COUNT(DISTINCT episode_id) FROM segments "
        "GROUP BY prompt,dataset ORDER BY prompt,dataset"
    ):
        census[prompt].append({"dataset": dataset, "eligible": eligible, "segments": segments, "episodes": episodes})
    return dict(census)


def require_ffmpeg_fps_mode() -> None:
    """Fail at startup when the `ffmpeg` on PATH predates `-fps_mode` (ffmpeg 5.1), which every clip encode uses."""
    options = subprocess.run(
        ["ffmpeg", "-hide_banner", "-h", "full"], capture_output=True, text=True, check=True
    ).stdout
    if "-fps_mode" not in options:
        version = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout
        raise RuntimeError(
            f"The ffmpeg on PATH ({version.splitlines()[0]}) has no -fps_mode; put ffmpeg 5.1 or newer first on PATH "
            "(for example the static binary of `imageio_ffmpeg.get_ffmpeg_exe()`)."
        )


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        database: pathlib.Path,
        cache: pathlib.Path,
        predictions: pathlib.Path | None = None,
        prompt_search: PromptSearch | None = None,
        *,
        training_samples: bool = False,
        prompt_variants: PromptVariants | None = None,
        argus: bool = False,
    ):
        with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as connection:
            visibility = connection.execute("SELECT value FROM metadata WHERE key='visibility'").fetchone()
            if visibility != ("training-eligible-only",):
                raise ValueError("Serve a training-eligible-only index built with filter_index")
            provenance = read_provenance(connection)
            if (training_samples or argus) and provenance is None:
                raise ValueError(
                    "Training samples and Argus steps need the index's provenance, which this database lacks"
                )
            self.prompt_search = prompt_search
            if prompt_search is not None:
                self.prompt_census = prompt_census(connection)
                if set(self.prompt_census) != set(prompt_search.prompts):
                    raise ValueError("The prompt embeddings were built from a different index; rebuild them")
        require_ffmpeg_fps_mode()
        super().__init__(address, Handler)
        self.database = database.resolve()
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.source_files = SourceFiles(cache / "sources")
        self.prompt_variants = prompt_variants
        self.training_samples: TrainingSamples | None = None
        self.argus: ArgusSteps | None = None
        if training_samples or argus:
            resolution = MixResolution(provenance, cache)
            if training_samples:
                self.training_samples = TrainingSamples(resolution, self.source_files, prompt_variants)
            if argus:
                self.argus = ArgusSteps(resolution)
        self.dataset_subtasks = DatasetSubtasks(self.database)
        self.predictions = predictions.resolve() if predictions else None
        self.summaries: dict[tuple[str, str], list[dict]] = {}
        self.summary_locks: dict[tuple[str, str], threading.Lock] = {}
        self.video_locks: dict[pathlib.Path, threading.Lock] = {}
        self.registry_lock = threading.Lock()
        threading.Thread(target=self.warm_summaries, daemon=True).start()

    def warm_summaries(self) -> None:
        """Precompute every dataset's summary so the first click on a large dataset does not stall."""
        with sqlite3.connect(f"file:{self.database}?mode=ro", uri=True, timeout=60) as connection:
            datasets = [row[0] for row in connection.execute("SELECT DISTINCT dataset FROM episodes ORDER BY dataset")]
            for dataset in datasets:
                for group in GROUPINGS:
                    self.cached_summary(connection, dataset, group)
                logging.info("Summary ready for %s", dataset)

    def labelled_episode_ids(self, connection: sqlite3.Connection, dataset: str) -> frozenset[int]:
        if self.predictions is None:
            return frozenset()
        connection.execute("ATTACH DATABASE ? AS proposals", (f"file:{self.predictions}?mode=ro",))
        try:
            return frozenset(
                row[0]
                for row in connection.execute(
                    "SELECT e.id FROM episodes e JOIN proposals.labelled l "
                    "ON l.dataset=e.dataset AND l.source=e.source AND l.episode=e.episode WHERE e.dataset=?",
                    (dataset,),
                )
            )
        finally:
            connection.execute("DETACH DATABASE proposals")

    def cached_summary(self, connection: sqlite3.Connection, dataset: str, group: str) -> list[dict]:
        # One lock per dataset and grouping: warming a large summary must not stall requests for the others.
        key = (dataset, group)
        with self.registry_lock:
            lock = self.summary_locks.setdefault(key, threading.Lock())
        with lock:
            if key not in self.summaries:
                self.summaries[key] = summary(
                    connection, dataset, self.labelled_episode_ids(connection, dataset), group
                )
            return self.summaries[key]

    def transcode_lock(self, path: pathlib.Path) -> threading.Lock:
        # One lock per clip: a cache hit or a range request must never queue behind another episode's encode.
        with self.registry_lock:
            return self.video_locks.setdefault(path, threading.Lock())


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        try:
            self.handle_get()
        except (ValueError, KeyError) as error:
            self.send_json({"error": str(error)}, status=400)
        except (BrokenPipeError, ConnectionResetError):
            logging.debug("Client disconnected")
        except Exception:
            logging.exception("Request failed")
            self.send_json({"error": "Request failed; see server log."}, status=500)

    def send_json(self, data: object, *, status: int = 200) -> None:
        self.send_bytes(json.dumps(data, allow_nan=False).encode(), "application/json", status=status)

    def send_bytes(self, data: bytes, content_type: str, *, status: int = 200) -> None:
        # Episode payloads and the census are mostly numbers and repeated prompts, so they compress
        # several-fold; over the tunnel that is worth far more than the milliseconds it costs.
        compressed = len(data) > 1024 and "gzip" in self.headers.get("Accept-Encoding", "")
        if compressed:
            data = gzip.compress(data, compresslevel=5)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def handle_get(self) -> None:
        url = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(url.query, keep_blank_values=True)
        if url.path == "/":
            self.send_bytes(pathlib.Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
            return
        with sqlite3.connect(f"file:{self.server.database}?mode=ro", uri=True, timeout=60) as connection:
            connection.row_factory = sqlite3.Row
            if url.path == "/api/status":
                sources = [dict(row) for row in connection.execute("SELECT * FROM sources ORDER BY dataset,name")]
                counts = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT dataset,COUNT(*) episodes,SUM(frames) frames,SUM(eligible) eligible,"
                        "SUM(frames/fps)/3600.0 hours FROM episodes GROUP BY dataset"
                    )
                ]
                self.send_json(
                    {
                        "sources": sources,
                        "counts": counts,
                        "provenance": read_provenance(connection),
                        "names": DATASET_NAMES,
                        "shares": dataset_shares(connection),
                        "totals": [
                            dict(row)
                            for row in connection.execute(
                                "SELECT dataset,SUM(episodes) episodes,SUM(indexed_episodes) indexed_episodes "
                                "FROM source_totals GROUP BY dataset"
                            )
                        ],
                        "added": INTEGRATED_DATASETS,
                    }
                )
            elif url.path == "/api/summary":
                dataset, group = query["dataset"][0], query.get("group", ["prompt"])[0]
                rows = self.server.cached_summary(connection, dataset, group)
                if group == "prompt" and self.server.prompt_variants is not None:
                    rows = [
                        {**row, "rewrites": self.server.prompt_variants.describe(row["label"], [dataset])}
                        for row in rows
                    ]
                self.send_json(rows)
            elif url.path == "/api/episodes":
                conditions = ["e.dataset=?"]
                params: list = [query["dataset"][0]]
                if "prompt" in query:
                    conditions.append("e.id IN (SELECT episode_id FROM segments WHERE dataset=? AND prompt=?)")
                    params.extend([query["dataset"][0], query["prompt"][0]])
                if "task" in query:
                    conditions.append("e.id IN (SELECT episode_id FROM episode_tasks WHERE dataset=? AND task=?)")
                    params.extend([query["dataset"][0], query["task"][0]])
                search = query.get("search", [""])[0]
                if search.isdigit():
                    conditions.append("e.episode=?")
                    params.append(int(search))
                elif search:
                    conditions.append("(e.source LIKE ? OR CAST(e.episode AS TEXT) LIKE ?)")
                    params.extend([f"%{search}%"] * 2)
                if query.get("labelled", [""])[0] == "1":
                    if self.server.predictions is None:
                        raise ValueError("This server was started without a predictions database")
                    self.attach_predictions(connection)
                    conditions.append(
                        "EXISTS (SELECT 1 FROM proposals.labelled l "
                        "WHERE l.dataset=e.dataset AND l.source=e.source AND l.episode=e.episode)"
                    )
                offset = max(0, int(query.get("offset", [0])[0]))
                where = " AND ".join(conditions)
                total = connection.execute(f"SELECT COUNT(*) FROM episodes e WHERE {where}", params).fetchone()[0]
                rows = connection.execute(
                    f"SELECT id,source,episode,frames,fps,eligible FROM episodes e WHERE {where} "
                    "ORDER BY e.source,e.episode LIMIT 100 OFFSET ?",
                    [*params, offset],
                )
                self.send_json({"total": total, "episodes": [dict(row) for row in rows]})
            elif url.path == "/api/search":
                if self.server.prompt_search is None:
                    raise ValueError("This server was started without prompt embeddings")
                count = min(200, max(1, int(query.get("count", [50])[0])))
                matches = self.server.prompt_search.nearest(query["q"][0], count)
                for match in matches:
                    match["datasets"] = self.server.prompt_census[match["prompt"]]
                    if self.server.prompt_variants is not None:
                        match["rewrites"] = self.server.prompt_variants.describe(
                            match["prompt"], [dataset["dataset"] for dataset in match["datasets"]]
                        )
                self.send_json(matches)
            elif url.path == "/api/prompt_episodes":
                # Filtering on the dataset as well as the prompt lets the (dataset, prompt) index serve this.
                where = "s.dataset=? AND s.prompt=?"
                params = [query["dataset"][0], query["prompt"][0]]
                total = connection.execute(
                    f"SELECT COUNT(DISTINCT s.episode_id) FROM segments s WHERE {where}", params
                ).fetchone()[0]
                rows = connection.execute(
                    "SELECT e.id,e.source,e.episode,e.fps,MIN(s.start) start,SUM(s.end-s.start) prompt_frames "
                    f"FROM segments s JOIN episodes e ON e.id=s.episode_id WHERE {where} "
                    "GROUP BY e.id ORDER BY e.source,e.episode LIMIT 12 OFFSET ?",
                    [*params, max(0, int(query.get("offset", [0])[0]))],
                )
                self.send_json({"total": total, "episodes": [dict(row) for row in rows]})
            elif url.path in ("/api/episode", "/api/sample", "/video"):
                episode_id = int(query["id"][0])
                row = connection.execute(
                    "SELECT payload, dataset, source FROM episodes WHERE id=?", (episode_id,)
                ).fetchone()
                if row is None:
                    self.send_json({"error": "Unknown episode"}, status=404)
                    return
                compressed_payload, dataset, source = row
                payload = json.loads(zlib.decompress(compressed_payload))
                if url.path == "/api/episode":
                    payload["dataset_subtasks"] = self.server.dataset_subtasks.episode_subtasks(dataset, payload)
                    for video in payload["videos"]:
                        video["available"] = self.server.source_files.available(video["path"])
                        del video["path"]
                    payload["predicted"] = self.predicted_lanes(dataset, source, payload)
                    payload["training_samples"] = self.server.training_samples is not None
                    if self.server.argus is not None:
                        payload["argus"] = self.server.argus.episode_steps(dataset, payload)
                    if self.server.prompt_variants is not None:
                        payload["rewrites"] = {
                            lane["prompt"]: self.server.prompt_variants.describe(lane["prompt"], [dataset])
                            for lane in payload["lanes"]
                        }
                    self.send_json(payload)
                elif url.path == "/api/sample":
                    if self.server.training_samples is None:
                        raise ValueError("This server was started without --training-samples")
                    self.send_json(
                        self.server.training_samples.sample(
                            dataset,
                            source,
                            payload,
                            displayed_frame=int(query["frame"][0]),
                            seed=int(query.get("seed", [0])[0]),
                        )
                    )
                else:
                    camera = int(query.get("camera", [0])[0])
                    if camera < 0 or camera >= len(payload["videos"]):
                        raise ValueError("Invalid camera")
                    self.video(episode_id, camera, payload)
            else:
                self.send_json({"error": "Not found"}, status=404)

    def attach_predictions(self, connection: sqlite3.Connection) -> None:
        connection.execute("ATTACH DATABASE ? AS proposals", (f"file:{self.server.predictions}?mode=ro",))

    def predicted_lanes(self, dataset: str, source: str, payload: dict) -> list[dict]:
        """Model-proposed subtasks for this episode, in the same frame coordinates as the lanes.

        Predictions are stored in seconds of the source video and are mapped onto displayed frames at the episode's
        frame rate, which places them correctly only while no earlier frame of the episode was filtered out.
        """
        payload["predicted_task"] = {}
        if self.server.predictions is None:
            return []
        with sqlite3.connect(f"file:{self.server.predictions}?mode=ro", uri=True, timeout=5) as connection:
            self.attach_predictions(connection)
            rows = connection.execute(
                "SELECT model, prompt, start_s, end_s, completed FROM predictions "
                "WHERE dataset=? AND source=? AND episode=? ORDER BY start_s",
                (dataset, source, payload["episode"]),
            ).fetchall()
            tasks = connection.execute(
                "SELECT model, task FROM proposals.labelled WHERE dataset=? AND source=? AND episode=? ORDER BY model",
                (dataset, source, payload["episode"]),
            ).fetchall()
        payload["predicted_task"] = dict(tasks)
        fps = payload["fps"]
        lanes: dict[tuple[str, str], dict] = {}
        for model, prompt, start_s, end_s, completed in rows:
            lane = lanes.setdefault(
                (model, prompt),
                {"model": model, "prompt": prompt, "completed": bool(completed), "segments": []},
            )
            start = max(0, min(payload["frames"], round(start_s * fps)))
            end = max(start + 1, min(payload["frames"], round(end_s * fps)))
            lane["segments"].append({"start": start, "end": end})
        # Group lanes by model so the viewer can show each model's proposal as one block.
        return sorted(lanes.values(), key=lambda lane: (lane["model"], lane["segments"][0]["start"]))

    def transcode(self, path: pathlib.Path, video: dict, payload: dict) -> None:
        temporary = path.with_suffix(".partial.mp4")
        filter_path = path.with_suffix(".filter")
        filter_path.write_text(video_filter(payload))
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-ss",
                str(video["offset"]),
                "-t",
                str(payload["source_frames"] / payload["fps"]),
                "-i",
                self.server.source_files.local_path(video["path"]),
                "-filter_script:v",
                str(filter_path),
                "-r",
                str(payload["fps"]),
                "-fps_mode",
                "cfr",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "26",
                "-g",
                "30",
                # No B-frames, so a displayed frame never waits on a later one when stepping.
                "-bf",
                "0",
                "-x264-params",
                "keyint=30:min-keyint=30:scenecut=0",
                "-threads",
                "8",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            check=True,
            timeout=600,
        )
        temporary.replace(path)
        filter_path.unlink()

    def video(self, episode_id: int, camera: int, payload: dict) -> None:
        video = payload["videos"][camera]
        if not self.server.source_files.available(video["path"]):
            self.send_json({"error": "Source video is unavailable on this host"}, status=404)
            return
        path = self.server.cache / f"{episode_id}-{camera}-{VIDEO_ENCODING}.mp4"
        if not path.exists():
            with self.server.transcode_lock(path):
                if not path.exists():
                    self.transcode(path, video, payload)
        stats = path.stat()
        size = stats.st_size
        # A cached clip never changes, so a revisited episode should cost a validation round trip at
        # most rather than another multi-megabyte download over the tunnel.
        tag = f'"{VIDEO_ENCODING}-{size}-{int(stats.st_mtime)}"'
        if self.headers.get("If-None-Match") == tag:
            self.send_response(304)
            self.send_header("ETag", tag)
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            return
        start, end = 0, size - 1
        byte_range = self.headers.get("Range")
        if byte_range:
            if not byte_range.startswith("bytes=") or "," in byte_range:
                raise ValueError("Only a single byte range is supported")
            first, last = byte_range[6:].split("-", 1)
            if first:
                start = int(first)
                end = min(int(last), end) if last else end
            else:
                start = max(0, size - int(last))
            if start < 0 or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        self.send_response(206 if byte_range else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", tag)
        self.send_header("Cache-Control", "private, max-age=3600")
        self.send_header("Content-Length", str(end - start + 1))
        if byte_range:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                self.wfile.write(chunk)
                remaining -= len(chunk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=pathlib.Path, required=True)
    parser.add_argument("--cache", type=pathlib.Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7881)
    parser.add_argument("--predictions", type=pathlib.Path, help="Database of model-proposed labels.")
    parser.add_argument(
        "--prompt-embeddings",
        type=pathlib.Path,
        help="Embeddings written by prompt_search; enables instruction search.",
    )
    parser.add_argument(
        "--training-samples",
        action="store_true",
        help="Assemble training samples (image views, crops, prompt) with the index's training config and loaders, "
        "and draw their state and action chunk on the robot.",
    )
    parser.add_argument(
        "--prompt-variants",
        action="store_true",
        help="Show the house-style rewrite and paraphrases the index's training config trains each prompt as.",
    )
    parser.add_argument(
        "--argus",
        action="store_true",
        help="Show the Argus play-by-play steps the Argus video model trains each episode on.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    prompt_search = PromptSearch.load(args.prompt_embeddings) if args.prompt_embeddings else None
    prompt_variants = None
    if args.prompt_variants:
        with sqlite3.connect(f"file:{args.database.resolve()}?mode=ro", uri=True) as connection:
            provenance = read_provenance(connection)
        if provenance is None:
            raise ValueError("Prompt variants need the index's provenance, which this database lacks")
        prompt_variants = load_prompt_variants(provenance["config"])
        if prompt_variants is None:
            raise ValueError("The index's training config trains on its source prompts; it has no prompt variants")
    Server(
        (args.host, args.port),
        args.database,
        args.cache,
        args.predictions,
        prompt_search,
        training_samples=args.training_samples,
        prompt_variants=prompt_variants,
        argus=args.argus,
    ).serve_forever()
