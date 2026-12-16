# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Build a resumable, episode-level index of a joint training mix with its own training loaders, or merge shard indexes.

The indexed mix is a registered joint training config's data passed through `atlas_data`: the integrated datasets it
lacks are appended (`with_integrated_datasets`) and ABC's episode filter is replaced (`with_pending_recipe_changes`).
Each dataset is known by its kind, its sub-dataset's `assets.asset_id`.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import gc
import io
import json
import logging
import pathlib
import random
import sqlite3
from typing import TYPE_CHECKING, Any, NamedTuple
import zlib

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    import optimist_core.array_typing as at
    from optimist_core.text_embedding_lookup import PromptVariantMode

DEFAULT_CONFIG = "optimist_explorer"
# Display names of the dataset kinds: a kind is its sub-dataset's `assets.asset_id`.
DATASET_NAMES = {
    "robocoin": "RoboCOIN",
    "agibot_world": "AgiBot World",
    "molmo_yam": "MolmoYAM",
    "abc_130k": "ABC",
    "agibot_beta": "AgiBot Beta",
    "worldengine": "WorldEngine",
    "robomind2": "RoboMIND 2.0",
    "fineart": "FineART",
    "realsource": "RealSource World",
    "agibot_world_2026": "AgiBot World 2026",
}
_BUCKET = "gs://YOUR-EU-DATA"
# Datasets the index holds whether or not the indexed config trains on them; `with_integrated_datasets` appends
# whichever the config lacks.
INTEGRATED_DATASETS = ("fineart", "realsource", "agibot_world_2026")


def connect(path: pathlib.Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sources (
            dataset TEXT, name TEXT, status TEXT, error TEXT,
            PRIMARY KEY (dataset, name)
        );
        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY, dataset TEXT, source TEXT, episode INTEGER,
            frames INTEGER, fps REAL, eligible INTEGER, payload BLOB,
            UNIQUE(dataset, source, episode)
        );
        CREATE TABLE IF NOT EXISTS segments (
            episode_id INTEGER, dataset TEXT, prompt TEXT, start INTEGER, end INTEGER,
            seconds REAL, eligible INTEGER, allowed INTEGER
        );
        CREATE TABLE IF NOT EXISTS episode_tasks (episode_id INTEGER, dataset TEXT, task TEXT);
        -- Per source and task (kind 'task') or ABC subtask annotation (kind 'subtask'): how many training episodes
        -- the metadata lists with it, and how many of them the index holds.
        CREATE TABLE IF NOT EXISTS catalog (
            dataset TEXT, source TEXT, kind TEXT, text TEXT, episodes INTEGER, indexed INTEGER
        );
        CREATE TABLE IF NOT EXISTS source_totals (
            dataset TEXT, source TEXT, episodes INTEGER, frames INTEGER, indexed_episodes INTEGER,
            indexed_frames INTEGER, PRIMARY KEY (dataset, source)
        );
        CREATE INDEX IF NOT EXISTS segments_prompt ON segments(dataset, prompt);
        CREATE INDEX IF NOT EXISTS episode_tasks_task ON episode_tasks(dataset, task);
        CREATE INDEX IF NOT EXISTS episode_tasks_episode ON episode_tasks(episode_id);
        CREATE INDEX IF NOT EXISTS segments_episode ON segments(episode_id);
        CREATE INDEX IF NOT EXISTS episodes_dataset ON episodes(dataset);
        CREATE INDEX IF NOT EXISTS episodes_counts ON episodes(dataset, frames, eligible);
    """)
    return connection


def intervals(mask: at.Bool[np.ndarray, " frames"]) -> list[tuple[int, int]]:
    """Return the maximal half-open [start, end) runs of True in one episode's frame mask."""
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True))


def annotation_lanes(
    labels: np.ndarray,
    values: at.Float[np.ndarray, "frames slots"] | None,
    eligible: at.Bool[np.ndarray, " frames"],
    blocked: frozenset[str],
) -> list[dict[str, Any]]:
    """Group a frame-by-slot prompt grid into one lane per distinct prompt.

    `labels` is a [frames, slots] array of training prompts, with None marking an inactive slot.
    RoboCOIN has one slot per concurrently annotated subtask; the other datasets have a single slot.
    `values` holds each slot's Monte Carlo return target, or is None when the loader computes none
    (sub-datasets without `rl_mode`). Each lane records the prompt, whether it is outside `blocked`,
    its maximal active [start, end) frame intervals with their eligible-frame counts (zero when
    blocked), and its per-frame target: None where the prompt is inactive, and None as a whole
    without `values`. A prompt repeated across slots of one frame forms one lane.
    """
    if labels.ndim != 2 or len(eligible) != len(labels):
        raise ValueError("Expected [frames, slots] labels and [frames] eligibility.")
    if values is not None and values.shape != labels.shape:
        raise ValueError("Expected MC targets with the [frames, slots] shape of the labels.")
    lanes = []
    for prompt in dict.fromkeys(labels.ravel().tolist()):
        if prompt is None:
            continue
        active = labels == prompt
        present = active.any(axis=1)
        lane_values = None
        if values is not None:
            positions = np.argmax(active, axis=1)
            curve = values[np.arange(len(values)), positions]
            # Duplicate slots must agree; otherwise a lane keyed by prompt text alone would hide distinct targets.
            if np.any(active & (values != curve[:, None])):
                raise ValueError(f"Duplicate active prompt has inconsistent MC targets: {prompt!r}")
            lane_values = [float(curve[i]) if present[i] else None for i in range(len(curve))]
        allowed = prompt not in blocked
        segments = [
            {"start": start, "end": end, "eligible": int(eligible[start:end].sum()) if allowed else 0}
            for start, end in intervals(present)
        ]
        lanes.append({"prompt": prompt, "allowed": allowed, "segments": segments, "values": lane_values})
    return lanes


def episode_payload(dataset: Any, position: int, episode_id: int) -> dict[str, Any]:
    """Build one episode's index payload: frame eligibility, one lane per training prompt, tasks and videos.

    The lanes carry the loader's precomputed MC targets when it has any. Unlike a training sample, this
    assembles no actions and does not draw one random RoboCOIN subtask slot.
    """
    start, end = map(int, dataset.episode_boundaries[0][position])
    frame_count = end - start
    eligible = np.zeros(frame_count, dtype=bool)
    starts = dataset.global_index[:, 1]
    # Matching the index dtype avoids promoting the entire dataset-sized array per episode.
    low, high = np.searchsorted(starts, np.asarray([start, end], dtype=starts.dtype))
    eligible[starts[low:high] - start] = True
    labels, values, blocked, videos = dataset.inspect_episode_annotations(0, position, episode_id)
    lanes = annotation_lanes(labels, values, eligible, blocked)
    fps = dataset.dataset_fps[0]
    return {
        "episode": episode_id,
        "frames": frame_count,
        "fps": fps,
        "eligible": int(eligible.sum()),
        "eligible_intervals": intervals(eligible),
        "lanes": lanes,
        "tasks": list(dataset.inspect_episode_tasks(0, position)),
        "videos": videos,
    }


def store_episode(connection: sqlite3.Connection, kind: str, source: str, payload: dict[str, Any]) -> None:
    cursor = connection.execute(
        "INSERT INTO episodes(dataset,source,episode,frames,fps,eligible,payload) VALUES (?,?,?,?,?,?,?)",
        (
            kind,
            source,
            payload["episode"],
            payload["frames"],
            payload["fps"],
            payload["eligible"],
            zlib.compress(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()),
        ),
    )
    connection.executemany(
        "INSERT INTO segments VALUES (?,?,?,?,?,?,?,?)",
        [
            (
                cursor.lastrowid,
                kind,
                lane["prompt"],
                segment["start"],
                segment["end"],
                (segment["end"] - segment["start"]) / payload["fps"],
                segment["eligible"],
                int(lane["allowed"]),
            )
            for lane in payload["lanes"]
            for segment in lane["segments"]
        ],
    )
    connection.executemany(
        "INSERT INTO episode_tasks(episode_id,dataset,task) VALUES (?,?,?)",
        [(cursor.lastrowid, kind, task) for task in payload["tasks"]],
    )


class CatalogEntry(NamedTuple):
    """One episode as its LeRobot metadata describes it."""

    tasks: tuple[str, ...]
    length: int
    # ABC's human subtask annotations (`action_config`), the per-frame prompts of an ABC sub-dataset with
    # `subtask_prompts`; empty for other datasets and for v3 metadata.
    subtasks: tuple[str, ...]


def read_episode_catalog(root: str) -> dict[int, CatalogEntry]:
    """Every episode of the LeRobot tree at `root`, keyed by episode index, from its metadata alone.

    v2.1 trees list episodes in `meta/episodes.jsonl`, v3 trees in `meta/episodes/chunk-*/file-*.parquet`.
    """
    from etils import epath
    import pandas as pd

    meta = epath.Path(root) / "meta"
    jsonl = meta / "episodes.jsonl"
    if jsonl.exists():
        records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    else:
        files = sorted((meta / "episodes").glob("chunk-*/file-*.parquet"))
        if not files:
            raise FileNotFoundError(f"No v2.1 or v3 episode metadata under {meta}")
        records = [
            record
            for file in files
            for record in pd.read_parquet(
                io.BytesIO(file.read_bytes()), columns=["episode_index", "tasks", "length"]
            ).to_dict("records")
        ]
    return {
        int(record["episode_index"]): CatalogEntry(
            tuple(str(task) for task in record["tasks"]),
            int(record["length"]),
            tuple(str(segment["action_text"]).strip() for segment in record.get("action_config") or ()),
        )
        for record in records
    }


def sample_per_task(positions: list[int], tasks: list[tuple[str, ...]], per_task: int, seed: str) -> list[int]:
    """Up to `per_task` of `positions` for each task, drawn with `seed`, in position order.

    `tasks[i]` are the tasks of `positions[i]`; an episode counts toward its first task.
    """
    by_task: dict[str, list[int]] = {}
    for position, episode_tasks in zip(positions, tasks, strict=True):
        by_task.setdefault(episode_tasks[0] if episode_tasks else "", []).append(position)
    rng = random.Random(seed)
    return sorted(
        position
        for members in by_task.values()
        for position in (members if len(members) <= per_task else rng.sample(members, per_task))
    )


def store_catalog(
    connection: sqlite3.Connection,
    kind: str,
    source: str,
    entries: list[CatalogEntry],
    indexed: list[bool],
) -> None:
    """Record a source's training episodes by task and subtask, how many of them the index holds, and the source's
    episode and frame totals (`source_totals`)."""
    counts: dict[tuple[str, str], list[int]] = {}
    for entry, is_indexed in zip(entries, indexed, strict=True):
        for grouping, texts in (("task", entry.tasks), ("subtask", entry.subtasks)):
            for text in dict.fromkeys(texts):
                total = counts.setdefault((grouping, text), [0, 0])
                total[0] += 1
                total[1] += int(is_indexed)
    connection.executemany(
        "INSERT INTO catalog VALUES (?,?,?,?,?,?)",
        [(kind, source, grouping, text, total, shown) for (grouping, text), (total, shown) in counts.items()],
    )
    connection.execute(
        "INSERT OR REPLACE INTO source_totals VALUES (?,?,?,?,?,?)",
        (
            kind,
            source,
            len(entries),
            sum(entry.length for entry in entries),
            sum(indexed),
            sum(entry.length for entry, is_indexed in zip(entries, indexed, strict=True) if is_indexed),
        ),
    )


def config_provenance(config_name: str, config: Any) -> dict[str, Any]:
    """What an index records of the config it was built from: the name, the joint settings and each dataset's
    sub-dataset spec, so shards that differ only in datasets they do not hold can still be merged."""
    data = config.data
    kinds = dataset_kinds(data)
    return {
        "config": config_name,
        "datasets": list(kinds),
        "action_horizon": config.model.action_horizon,
        "mix": {
            field.name: repr(getattr(data, field.name))
            for field in dataclasses.fields(data)
            if field.name != "sub_datasets"
        },
        "sub_datasets": {kind: repr(sub) for kind, sub in zip(kinds, data.sub_datasets, strict=True)},
    }


def read_provenance(connection: sqlite3.Connection) -> dict[str, Any] | None:
    """The provenance `build` recorded for an index (`config_provenance`), or None for an index without one."""
    row = connection.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()
    return None if row is None else json.loads(row[0])


def dataset_kinds(data: Any) -> tuple[str, ...]:
    """The kind of each sub-dataset of the joint data config `data`, in order: its `assets.asset_id`."""
    kinds = tuple(sub.factory.assets.asset_id for sub in data.sub_datasets)
    if len(set(kinds)) != len(kinds):
        raise ValueError(f"Two sub-datasets share an asset id: {kinds}")
    unknown = sorted(set(kinds) - set(DATASET_NAMES))
    if unknown:
        raise ValueError(f"No display name for the dataset kinds {unknown}; add them to DATASET_NAMES.")
    return kinds


def with_integrated_datasets(data: Any) -> Any:
    """The joint data config `data` with the `INTEGRATED_DATASETS` it lacks appended, each read as the mix reads its
    neighbors.

    FineART and RealSource World take every setting of `data`'s RoboMIND 2.0 sub-dataset (both factories subclass
    `RoboMind2LeRobotDataConfig`) except their own discovery root and cameras. AgiBot World 2026 takes the AgiBot World
    sub-dataset's settings with the `AGIBOT_NEW_PARADIGMS` paradigms. All three read their source prompts:
    `text_embeddings_dir` and `prompt_variants_path` are cleared. `data` must hold the robomind2 and agibot_world
    sub-datasets.
    """
    from optimist_data.agibot_world_lerobot_dataset import AGIBOT_NEW_PARADIGMS
    from optimist_data.data_config import AssetsConfig
    from optimist_data.data_configs.fineart import FineArtLeRobotDataConfig
    from optimist_data.data_configs.realsource import RealSourceLeRobotDataConfig

    subs = {sub.factory.assets.asset_id: sub for sub in data.sub_datasets}
    robomind, agibot_world = subs["robomind2"], subs["agibot_world"]

    def like_robomind(factory_class: type, asset_id: str, discover_root: str, cameras: tuple[str, ...]) -> Any:
        settings = {
            field.name: getattr(robomind.factory, field.name)
            for field in dataclasses.fields(robomind.factory)
            if field.init
        }
        factory = factory_class(
            **{
                **settings,
                "assets": AssetsConfig(asset_id=asset_id),
                "repo_id": factory_class.repo_id,
                "setups": factory_class.setups,
                "datasets": (),
                "discover_root": discover_root,
                "text_embeddings_dir": None,
                "image_views": tuple(
                    dataclasses.replace(view, camera_layout=cameras) for view in robomind.factory.image_views
                ),
            }
        )
        return dataclasses.replace(robomind, factory=factory, prompt_variants_path=None)

    additions = {
        "fineart": lambda: like_robomind(
            FineArtLeRobotDataConfig,
            "fineart",
            f"{_BUCKET}/lerobot/fineart",
            ("cam_high", "cam_left_wrist", "cam_right_wrist"),
        ),
        "realsource": lambda: like_robomind(
            RealSourceLeRobotDataConfig,
            "realsource",
            f"{_BUCKET}/lerobot/realsource",
            ("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb"),
        ),
        "agibot_world_2026": lambda: dataclasses.replace(
            agibot_world,
            factory=dataclasses.replace(
                agibot_world.factory,
                assets=AssetsConfig(asset_id="agibot_world_2026"),
                paradigms=AGIBOT_NEW_PARADIGMS,
                text_embeddings_dir=None,
            ),
            prompt_variants_path=None,
        ),
    }
    assert tuple(additions) == INTEGRATED_DATASETS
    added = tuple(make() for kind, make in additions.items() if kind not in subs)
    return dataclasses.replace(data, sub_datasets=(*data.sub_datasets, *added))


def with_pending_recipe_changes(data: Any) -> Any:
    """The joint data config `data` with ABC's episode filter replaced: every episode whose real duration matches its
    frame count at 30 fps (`exclude_mistimed_episodes`, per the timing sidecar at `episode_timing_path`), including
    the episodes that log no gripper pose (`ee_pose_only=False`).
    """
    return dataclasses.replace(
        data,
        sub_datasets=tuple(
            dataclasses.replace(
                sub,
                factory=dataclasses.replace(
                    sub.factory,
                    ee_pose_only=False,
                    exclude_mistimed_episodes=True,
                    episode_timing_path=f"{_BUCKET}/abc_130k_episode_timing/episode_timing.jsonl",
                ),
            )
            if sub.factory.assets.asset_id == "abc_130k"
            else sub
            for sub in data.sub_datasets
        ),
    )


def atlas_data(data: Any) -> Any:
    """The Atlas's mix: `data` with the integrated datasets added and the pending recipe changes applied."""
    return with_pending_recipe_changes(with_integrated_datasets(data))


def localize_config(config: Any) -> Any:
    """Reset the inputs the index tools never use.

    The sub-datasets keep the roots and composites the config names, so the index reads exactly what training reads.
    Text embeddings, prompt variants, latent stores, the assets dir, checkpoints, weight loaders, the backbone and VAE
    asset paths and the classifier-free-guidance inputs are reset, which keeps config validation from requiring them.
    """
    sub_specs = [
        dataclasses.replace(
            sub,
            factory=dataclasses.replace(sub.factory, text_embeddings_dir=None),
            # The index records source prompts; variants are sampled by a data transform it
            # never runs, and the joint config rejects them once text embeddings are reset.
            prompt_variants_path=None,
        )
        for sub in config.data.sub_datasets
    ]
    # No model or transform pipeline is instantiated.
    factory = dataclasses.replace(
        config.data,
        sub_datasets=tuple(sub_specs),
        assets=dataclasses.replace(config.data.assets, assets_dir=None),
    )
    unused_fields = {"checkpoint_base_dir", "weight_loader"}
    resets = {
        field.name: field.default if field.default is not dataclasses.MISSING else field.default_factory()
        for field in dataclasses.fields(config)
        if field.name in unused_fields
    }
    # Backbone and VAE asset paths and classifier-free guidance (prompt dropout and the unconditional text
    # embedding it requires) do not affect the loaded data.
    unused_backbone_fields = {"backbone_kwargs_path", "vae_params_path", "uncond_text_embeddings_path"}
    unused_model_fields = {"cfg_dropout_prob"}
    backbone = config.model.backbone
    backbone_resets = {
        field.name: field.default for field in dataclasses.fields(backbone) if field.name in unused_backbone_fields
    }
    model_resets = {
        field.name: field.default for field in dataclasses.fields(config.model) if field.name in unused_model_fields
    }
    model_resets["backbone"] = dataclasses.replace(backbone, **backbone_resets)
    return dataclasses.replace(config, data=factory, model=dataclasses.replace(config.model, **model_resets), **resets)


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the training-config argument shared by the indexing tools."""
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Registered joint training config whose loaders to index, as `atlas_data` reads it: the integrated "
        "datasets it lacks appended and ABC's episode filter replaced. Every dataset is read from the roots the config "
        "names, so run from a host in their region.",
    )


def _explorer_config(name: str, *, localize: bool) -> Any:
    from optimist.training import config as _config
    from optimist.training import utils as _training_utils
    from optimist.training.config.configs import ltx as _ltx

    def prepare(config: _config.TrainConfig) -> _config.TrainConfig:
        # The explorer changes the source list and ABC filter, invalidating any training manifest.
        data = dataclasses.replace(atlas_data(config.data), resolved_datasets_path=None)
        updated = dataclasses.replace(config, data=data)
        return localize_config(updated) if localize else updated

    if name == DEFAULT_CONFIG:
        config = prepare(_ltx.exploration_config(name))
        _training_utils.validate_config_gcs_regions(config)
        return config
    return _config.get_config(name, transform_before_validation=prepare)


def load_config(name: str) -> Any:
    """Resolve the indexed mix with training-only assets cleared."""
    return _explorer_config(name, localize=True)


class RewriteStatus(enum.StrEnum):
    """How training treats a source prompt under a config's prompt variants."""

    # Replaced by one of its `[canonical, paraphrase, ...]` variants.
    REWRITTEN = "rewritten"
    # Trained as written: none of the prompt's datasets is rewritten.
    AS_IS = "as_is"
    # Absent from the variants file, so training on it raises.
    MISSING = "missing"


class PromptVariants:
    """Each source prompt's training rewrites, looked up with the training sampler itself.

    The sampler is keyed by dataset kind (`dataset_kinds`), whereas training keys it by LeRobot source name;
    the two agree because a sub-dataset sets `prompt_variants_path` for all of its sources.
    """

    def __init__(self, variants_path: str, datasets: frozenset[str], mode: PromptVariantMode):
        from optimist_core.text_embedding_lookup import PromptVariantSampler

        self.sampler = PromptVariantSampler(variants_path, datasets, mode)
        # Reads the file at construction, so a missing or malformed file fails at startup rather than on a request.
        self.sampler.variants("")

    def describe(self, prompt: str, datasets: Iterable[str]) -> dict[str, Any]:
        """How training rewrites `prompt` drawn from `datasets` (dataset kinds).

        Returns `{"status": REWRITTEN, "mode", "variants": [canonical, paraphrase, ...]}` when at least
        one of `datasets` is rewritten (samples from the others still train on the source prompt),
        `{"status": AS_IS}` when none is, and `{"status": MISSING}` when the variants file lacks the prompt.
        """
        if not self.sampler.dataset_ids.intersection(datasets):
            return {"status": RewriteStatus.AS_IS}
        variants = self.sampler.variants(prompt)
        if variants is None:
            return {"status": RewriteStatus.MISSING}
        return {"status": RewriteStatus.REWRITTEN, "mode": self.sampler.mode, "variants": variants}


def load_prompt_variants(config_name: str) -> PromptVariants | None:
    """The prompt rewrites of the registered config `config_name`, or None when it trains on source prompts.

    Reads the config's data through `atlas_data` but not `localize_config`, which clears `prompt_variants_path`.
    """
    data = _explorer_config(config_name, localize=False).data
    paths = {sub.prompt_variants_path for sub in data.sub_datasets} - {None}
    if not paths:
        return None
    if len(paths) != 1:
        raise ValueError(f"Expected one prompt variants file across the sub-datasets, got {sorted(paths)}")
    datasets = frozenset(
        kind
        for kind, sub in zip(dataset_kinds(data), data.sub_datasets, strict=True)
        if sub.prompt_variants_path is not None
    )
    return PromptVariants(paths.pop(), datasets, data.prompt_variant_mode)


def build(args: argparse.Namespace) -> None:
    from optimist_data import lerobot_loader as _lerobot_loader
    from optimist_data.lerobot_rl_dataset import read_sorted_episode_indices

    config = load_config(args.config)
    factory = config.data
    kinds = dataset_kinds(factory)
    unknown = sorted(set(args.datasets or kinds) - set(kinds))
    if unknown:
        raise ValueError(f"{args.config} has no datasets {unknown}; it has {kinds}")
    resolved = factory.create(config.assets_dirs, config.model, load_norm_stats=False)
    connection = connect(args.database)
    provenance = json.dumps(config_provenance(args.config, config), sort_keys=True)
    previous = connection.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()
    if previous is not None and previous[0] != provenance:
        raise ValueError("Index configuration differs; use a new database path.")
    connection.execute("INSERT OR REPLACE INTO metadata VALUES ('provenance', ?)", (provenance,))
    episode_shard = json.dumps(list(args.episode_shard))
    previous_shard = connection.execute("SELECT value FROM metadata WHERE key='episode_shard'").fetchone()
    if previous_shard is not None and previous_shard[0] != episode_shard:
        raise ValueError("Index episode shard differs; use a new database path.")
    connection.execute("INSERT OR REPLACE INTO metadata VALUES ('episode_shard', ?)", (episode_shard,))
    # Source loaders run serially, so large mixes are indexed as shards in parallel processes, each
    # into its own database; `--datasets` and `--shard` select this process's sources.
    shard_index, num_shards = args.shard
    episode_shard_index, num_episode_shards = args.episode_shard
    shard_sources = [
        (kind, data_config, data_config.lerobot_datasets[shard_index::num_shards])
        for kind, data_config in zip(kinds, resolved.lerobot_sub_data_configs, strict=True)
        if args.datasets is None or kind in args.datasets
    ]
    for kind, _, specs in shard_sources:
        connection.executemany(
            "INSERT OR IGNORE INTO sources VALUES (?,?,'pending',NULL)", [(kind, spec.name) for spec in specs]
        )
    connection.commit()
    for kind, data_config, specs in shard_sources:
        for spec in specs:
            status = connection.execute(
                "SELECT status FROM sources WHERE dataset=? AND name=?", (kind, spec.name)
            ).fetchone()[0]
            if status == "complete":
                continue
            logging.info("INDEX %s %s", kind, spec.name)
            connection.execute(
                "UPDATE sources SET status='running',error=NULL WHERE dataset=? AND name=?", (kind, spec.name)
            )
            connection.commit()
            try:
                episode_indices = read_sorted_episode_indices(spec.root)
                training_positions = (
                    list(range(len(episode_indices)))
                    if spec.keep_episode_indices is None
                    else list(spec.keep_episode_indices)
                )
                if data_config.max_num_demos is not None:
                    training_positions = [
                        position for position in training_positions if position < data_config.max_num_demos
                    ]
                catalog = read_episode_catalog(spec.root)
                entries = [catalog[int(episode_indices[position])] for position in training_positions]
                if args.episodes_per_task is None:
                    indexed_positions = training_positions
                else:
                    indexed_positions = sample_per_task(
                        training_positions,
                        [entry.tasks for entry in entries],
                        args.episodes_per_task,
                        seed=f"{kind}/{spec.name}",
                    )
                # The loader holds only the indexed episodes, which is what makes a sampled index fast to build.
                # RoboCOIN's precompute cache is keyed by a source's whole episode list, so a sampled RoboCOIN source
                # fails on a missing cache: build RoboCOIN without --episodes-per-task.
                single = dataclasses.replace(
                    data_config,
                    lerobot_datasets=(
                        dataclasses.replace(spec, weight=1.0, keep_episode_indices=tuple(indexed_positions)),
                    ),
                )
                dataset = _lerobot_loader.create_lerobot_rl_dataset(
                    single,
                    config.model.action_horizon,
                    include_images=False,
                )
                shard_positions = indexed_positions[episode_shard_index::num_episode_shards]
                existing = {
                    row[0]
                    for row in connection.execute(
                        "SELECT episode FROM episodes WHERE dataset=? AND source=?", (kind, spec.name)
                    )
                }
                if episode_shard_index == 0:
                    indexed_set = set(indexed_positions)
                    connection.execute("DELETE FROM catalog WHERE dataset=? AND source=?", (kind, spec.name))
                    store_catalog(
                        connection,
                        kind,
                        spec.name,
                        entries,
                        [position in indexed_set for position in training_positions],
                    )
                for rank, position in enumerate(shard_positions):
                    if int(episode_indices[position]) not in existing:
                        payload = episode_payload(dataset, position, int(episode_indices[position]))
                        store_episode(connection, kind, spec.name, {**payload, "repo_id": spec.repo_id})
                    if rank % 100 == 0:
                        connection.commit()
                        logging.info("EPISODES %s %s %d/%d", kind, spec.name, rank + 1, len(shard_positions))
                connection.execute("UPDATE sources SET status='complete' WHERE dataset=? AND name=?", (kind, spec.name))
                connection.commit()
                del dataset
                gc.collect()
            except Exception as error:
                connection.rollback()
                connection.execute(
                    "UPDATE sources SET status='failed',error=? WHERE dataset=? AND name=?",
                    (str(error), kind, spec.name),
                )
                connection.commit()
                raise
    logging.info("INDEX COMPLETE: %s", connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])


def merge_shards(database: pathlib.Path, shards: list[pathlib.Path]) -> None:
    """Combine shard indexes built by parallel `build` processes into one source index at `database`.

    Every shard must hold only complete sources and come from the same config, joint settings, action horizon and
    dataset list; a dataset's own spec must agree among the shards that hold it, and the merged provenance takes each
    dataset's spec from them, so one dataset can be rebuilt without the others. A source may appear in several shards
    only when they split its episodes (`--episode-shard`): then it must appear in every episode shard of one count,
    once.
    Episode ids are renumbered and the merged provenance's `sub_datasets` lists only the datasets the shards hold;
    `verify_index` and `filter_index` read the result as if one process had built it.
    """
    if database.exists():
        raise ValueError("Use a new database path for the merged index")
    first_provenance: dict[str, Any] | None = None
    specs_by_dataset: dict[str, set[str]] = {}
    with connect(database) as target:
        episode_shards_by_source: dict[tuple[str, str], list[tuple[int, int]]] = {}
        for shard in shards:
            with sqlite3.connect(f"file:{shard}?mode=ro", uri=True) as source:
                provenance = json.loads(
                    source.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0]
                )
                if first_provenance is None:
                    first_provenance = provenance
                elif {**provenance, "sub_datasets": None} != {**first_provenance, "sub_datasets": None}:
                    raise ValueError(f"{shard} was built from a different configuration")
                sources = source.execute("SELECT dataset,name,status FROM sources").fetchall()
                for dataset, _, _ in sources:
                    specs_by_dataset.setdefault(dataset, set()).add(provenance["sub_datasets"][dataset])
                if any(status != "complete" for _, _, status in sources):
                    raise ValueError(f"{shard} has incomplete sources")
                keys = {(dataset, name) for dataset, name, _ in sources}
                row = source.execute("SELECT value FROM metadata WHERE key='episode_shard'").fetchone()
                episode_shard = (0, 1) if row is None else tuple(json.loads(row[0]))
                for key in keys:
                    episode_shards_by_source.setdefault(key, []).append(episode_shard)
                target.executemany("INSERT OR IGNORE INTO sources VALUES (?,?,'complete',NULL)", sorted(keys))
                for dataset, name, blob in source.execute("SELECT dataset,source,payload FROM episodes ORDER BY id"):
                    store_episode(target, dataset, name, json.loads(zlib.decompress(blob)))
                target.commit()
                logging.info("MERGED %s (%d sources)", shard, len(keys))
        for key, episode_shards in episode_shards_by_source.items():
            count = episode_shards[0][1]
            if sorted(episode_shards) != [(index, count) for index in range(count)]:
                raise ValueError(f"{key} is not split into one copy of each episode shard: {sorted(episode_shards)}")
        conflicting = sorted(dataset for dataset, specs in specs_by_dataset.items() if len(specs) != 1)
        if conflicting:
            raise ValueError(f"Shards hold {conflicting} under different sub-dataset specs; rebuild those datasets")
        # The specs of the datasets the shards hold; a dataset no shard holds has no episodes to describe.
        assert first_provenance is not None
        merged = {
            **first_provenance,
            "sub_datasets": {dataset: specs.pop() for dataset, specs in specs_by_dataset.items()},
        }
        target.execute("INSERT INTO metadata VALUES ('provenance', ?)", (json.dumps(merged, sort_keys=True),))
        for shard in shards:
            target.execute("ATTACH DATABASE ? AS shard", (str(shard),))
            # A shard without a catalog table indexed every episode, so it has no catalog rows to add.
            if target.execute("SELECT 1 FROM shard.sqlite_master WHERE name='catalog'").fetchone():
                target.execute("INSERT INTO catalog SELECT * FROM shard.catalog")
                target.execute("INSERT OR REPLACE INTO source_totals SELECT * FROM shard.source_totals")
            target.commit()
            target.execute("DETACH DATABASE shard")
        target.commit()
        if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Merged index failed its integrity check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--database", type=pathlib.Path, required=True)
    parser.add_argument(
        "--merge",
        nargs="+",
        type=pathlib.Path,
        metavar="SHARD",
        help="Instead of building, combine these complete shard indexes into a new index at --database.",
    )
    parser.add_argument(
        "--datasets", nargs="+", help="Dataset kinds (asset ids) whose sources this process indexes; all by default."
    )
    parser.add_argument(
        "--shard",
        nargs=2,
        type=int,
        default=(0, 1),
        metavar=("INDEX", "COUNT"),
        help="Index only the sources whose zero-based position in their dataset's source list is congruent to INDEX "
        "modulo COUNT.",
    )
    parser.add_argument(
        "--episodes-per-task",
        type=int,
        help="Index at most this many training episodes per task of each source, drawn with a fixed seed; every "
        "task and its episode count stay in the census. All episodes by default.",
    )
    parser.add_argument(
        "--episode-shard",
        nargs=2,
        type=int,
        default=(0, 1),
        metavar=("INDEX", "COUNT"),
        help="Index only the episodes of each source whose rank among its indexed episodes is congruent to INDEX "
        "modulo COUNT, so one large source can be indexed by several processes.",
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    args = parser.parse_args()
    if not 0 <= args.shard[0] < args.shard[1]:
        parser.error("--shard INDEX must lie in [0, COUNT).")
    if not 0 <= args.episode_shard[0] < args.episode_shard[1]:
        parser.error("--episode-shard INDEX must lie in [0, COUNT).")
    if args.merge:
        merge_shards(args.database, args.merge)
    else:
        build(args)
