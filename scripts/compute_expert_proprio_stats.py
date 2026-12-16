"""Freeze the statistics that scale a joint video model's UMI proprio features, from the training data's own samples.

The features are the relative-pose proprio of the unified state and its history
(`umi_proprio.expert_umi_proprio_features`). The samples are the starts of a rolling-fragment catalog in the episodes
the config's `_compute_norm_stats` twin would stream, with the state and its history normalized and clipped by the
config's own state statistics, which the ordinary computation (`scripts/compute_norm_stats.py` on the twin) wrote
first. The statistics are written once to the config's `expert_history.state.scaling_path`:

    uv run scripts/compute_expert_proprio_stats.py --config-name <config> --catalog-path <catalog>
"""

import collections
from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import logging
from typing import Any

from etils import epath
import jax
import numpy as np
import torch
import tqdm
import tyro

from optimist.training import data_loader as _data_loader
import optimist.training.config as _config
import optimist.training.config_validation as _config_validation
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
import optimist.video_prediction.joint.config as _joint_config
import optimist_core.normalize as normalize
import optimist_core.transforms as transforms
from optimist_data import lerobot_loader as _lerobot_loader
import optimist_data.dataset_shard_inventory as _dataset_shard_inventory
import optimist_data.molmo_yam_lerobot_dataset as _molmo_yam_lerobot_dataset
import optimist_data.rolling_fragments.plan as _rolling_fragment_plan

logger = logging.getLogger(__name__)

# Rows pooled into the running statistics at a time.
_STATS_FLUSH_ROWS = 10_000

_EXPERT_PROPRIO_STATS_BATCH_SIZE = 64
# Each loader worker holds a copy of the dataset next to the main process, which takes about 54 GB on the 13-sub-dataset
# mix, and a worker about 6.5 GB: 32 workers ran a 188 GB host out of memory. The statistics do not depend on the
# count, since batches are cut and pooled in sample order whichever worker reads them.
_DEFAULT_EXPERT_PROPRIO_STATS_NUM_WORKERS = 12
_EXPERT_PROPRIO_RESERVOIR_ROWS = 50_000
_EXPERT_PROPRIO_RESERVOIR_SEED = 0


@dataclasses.dataclass(frozen=True)
class ExpertProprioStatsSelection:
    """The catalog starts whose UMI proprio features the statistics pool, by source.

    `episode_positions` holds each source's selected positional episodes in the order they were drawn, and
    `start_frames` every start of those episodes, sorted. Sources that contribute nothing map to empty tuples.
    """

    episode_positions: dict[tuple[int, ...], tuple[int, ...]]
    start_frames: dict[tuple[int, ...], tuple[int, ...]]


def select_expert_proprio_stats(
    catalog: _rolling_fragment_plan.FragmentCatalog,
    config_source_ids: Sequence[tuple[int, ...]],
    *,
    prefix_by_sub: Mapping[int, int | None],
    episodes_per_sub: int,
) -> ExpertProprioStatsSelection:
    """Pick the episodes of `catalog` whose starts feed the UMI proprio statistics.

    Only the base copy of each fragment counts, so upsampled starts are not weighted twice. A source's candidate
    episodes are its positional episodes before the sub-dataset's `prefix_by_sub` entry (None keeps every episode)
    that hold at least one start; the prefix is never extended to replace an episode without starts. Each sub-dataset
    takes episodes round-robin over its sources, in source-ID order and each source's episodes in position order, until
    it has `episodes_per_sub` or runs out, as `JointLeRobotDataset.iter_episodes_for_norm_stats` does. Every start of a
    selected episode is returned.
    """
    config_ids = tuple(config_source_ids)
    if len(set(config_ids)) != len(config_ids):
        raise ValueError(f"Config source IDs must be unique, got {config_ids}.")
    if set(catalog.source_ids) != set(config_ids):
        raise ValueError(
            "Catalog/config source mismatch: "
            f"missing={sorted(set(config_ids) - set(catalog.source_ids))}, "
            f"unknown={sorted(set(catalog.source_ids) - set(config_ids))}."
        )
    if episodes_per_sub <= 0:
        raise ValueError(f"episodes_per_sub must be positive, got {episodes_per_sub}.")
    sub_indexes = sorted({source_id[0] for source_id in config_ids})
    if missing_prefixes := sorted(set(sub_indexes) - set(prefix_by_sub)):
        raise ValueError(f"prefix_by_sub has no entry for sub-datasets {missing_prefixes}.")

    def in_prefix(source_id: tuple[int, ...], episode_position: int) -> bool:
        prefix = prefix_by_sub[source_id[0]]
        return prefix is None or episode_position < prefix

    candidate_positions: dict[tuple[int, ...], set[int]] = {source_id: set() for source_id in config_ids}
    for fragment in catalog.fragments:
        if fragment.copy_index == 0 and in_prefix(fragment.source_id, fragment.episode_position):
            candidate_positions[fragment.source_id].add(fragment.episode_position)

    selected_positions: dict[tuple[int, ...], list[int]] = {source_id: [] for source_id in config_ids}
    for sub_index in sub_indexes:
        remaining = {
            source_id: collections.deque(sorted(candidate_positions[source_id]))
            for source_id in sorted(config_ids)
            if source_id[0] == sub_index
        }
        num_selected = 0
        live_sources = [source_id for source_id, positions in remaining.items() if positions]
        while live_sources and num_selected < episodes_per_sub:
            still_live = []
            for source_id in live_sources:
                selected_positions[source_id].append(remaining[source_id].popleft())
                num_selected += 1
                if remaining[source_id]:
                    still_live.append(source_id)
                if num_selected >= episodes_per_sub:
                    break
            live_sources = still_live
        if num_selected == 0:
            raise ValueError(f"Sub-dataset {sub_index} has no episode with starts within its prefix.")

    for source_id, positions in selected_positions.items():
        if any(not in_prefix(source_id, position) for position in positions):
            raise ValueError(f"Source {source_id} selected an episode beyond its prefix: {positions}.")
        logger.info("Source %s: selected episode positions %s.", source_id, positions)

    chosen = {source_id: frozenset(positions) for source_id, positions in selected_positions.items()}
    starts: dict[tuple[int, ...], list[int]] = {source_id: [] for source_id in config_ids}
    for fragment in catalog.fragments:
        if fragment.copy_index == 0 and fragment.episode_position in chosen[fragment.source_id]:
            starts[fragment.source_id].extend(fragment.start_frames)
    return ExpertProprioStatsSelection(
        episode_positions={source_id: tuple(positions) for source_id, positions in selected_positions.items()},
        start_frames={source_id: tuple(sorted(frames)) for source_id, frames in starts.items()},
    )


class _ExpertProprioStatsDataset(torch.utils.data.Dataset):
    """A LeRobot RL dataset's states, state histories and their pad masks, which is all the UMI proprio features and
    their valid entries read."""

    def __init__(self, dataset, *, include_dataset_id: bool) -> None:
        self._dataset = dataset
        self._include_dataset_id = include_dataset_id

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, np.ndarray | str]:
        frame = self._dataset[index]
        observation = frame["observation"]
        sample: dict[str, np.ndarray | str] = {
            "state": np.asarray(observation["state"]),
            "state_history": np.asarray(observation["state_history"]),
            "state_history_is_pad": np.asarray(observation["state_history_is_pad"]),
        }
        if self._include_dataset_id:
            sample["dataset_id"] = frame["dataset_id"]
        return sample


def _stack_samples(samples: Sequence[Mapping[str, object]]) -> dict[str, np.ndarray]:
    return {key: np.stack([np.asarray(sample[key]) for sample in samples], axis=0) for key in samples[0]}


def require_state_positions_inside_clip(
    samples: Mapping[str, np.ndarray], normalize_and_clip: Sequence[transforms.DataTransformFn]
) -> None:
    """Raise if the state clip would alter a gripper position of a batch's `state` or `state_history`.

    The UMI proprio reads the clipped state, and with every state dim left unnormalized the positions are in meters, so
    a dataset whose origin is not its robot's base (a head-worn recording, a pose logged from the first frame) can
    carry hands farther from it than the clip bound. Clipping those per coordinate gives wrong relative and past poses
    without an error, so the statistics refuse such data and name the datasets whose samples reach the bound.
    `samples` carries each sample's `dataset_id`.
    """
    clip = next((transform for transform in normalize_and_clip if isinstance(transform, transforms.Clip)), None)
    if clip is None or "state" not in clip.clip_bounds:
        return
    lower, upper = clip.clip_bounds["state"]
    unclipped = dict(samples)
    for transform in normalize_and_clip:
        if isinstance(transform, transforms.Clip):
            break
        unclipped = transform(unclipped)
    position_slices = (
        _joint_config.UNIFIED_STATE_LEFT_POSITION_SLICE,
        _joint_config.UNIFIED_STATE_RIGHT_POSITION_SLICE,
    )
    for key in ("state", "state_history"):
        positions = np.concatenate([np.asarray(unclipped[key])[..., position] for position in position_slices], axis=-1)
        sample_axes = tuple(range(1, positions.ndim))
        reaches_bound = (positions.min(axis=sample_axes) <= lower) | (positions.max(axis=sample_axes) >= upper)
        if reaches_bound.any():
            dataset_ids = sorted({str(dataset_id) for dataset_id in np.asarray(samples["dataset_id"])[reaches_bound]})
            raise ValueError(
                f"The {key} positions of datasets {dataset_ids} reach the clip bound [{lower}, {upper}] (most extreme "
                f"{positions.min():.3f} and {positions.max():.3f} in this batch), so the clip would alter them. Raise "
                "the bound or leave those datasets out before freezing statistics."
            )


def expert_proprio_feature_rows(
    samples: Mapping[str, np.ndarray],
    normalize_and_clip: Sequence[transforms.DataTransformFn],
    layout: _joint_config.StateHistoryLayout,
) -> np.ndarray:
    """The UMI proprio features of a batch of `state` / `state_history` samples, normalized as training normalizes them.

    `normalize_and_clip` is the state normalization and clipping the latent producers apply
    (`normalize_and_clip_transforms`), so the features equal the ones the experts receive before their scaling. The
    samples' `state_history` rows are in `layout`'s row order, and the features come out as the flat vectors of its
    column order.
    """
    normalized = dict(samples)
    for transform in normalize_and_clip:
        normalized = transform(normalized)
    # The features are a few thousand flops per sample, so they stay off any accelerator the host has.
    with jax.default_device(jax.devices("cpu")[0]):
        features = _umi_proprio.flat_expert_umi_proprio_features(
            normalized["state"], normalized["state_history"], layout
        )
    return np.asarray(features)


def expert_proprio_feature_valid(
    samples: Mapping[str, np.ndarray], layout: _joint_config.StateHistoryLayout
) -> np.ndarray:
    """Which entries of `expert_proprio_feature_rows` of the same samples are real, as a bool array of their shape.

    The current-step features always are. A history row is real unless `state_history_is_pad` flags its lag as
    reaching before the episode start, where the loader repeats the episode's first frame: its `layout.lag_dim` entries
    are left out of the statistics, so that a static padded history does not weigh on a lag the data never reaches.
    """
    is_pad = np.asarray(samples["state_history_is_pad"], dtype=bool)
    if is_pad.ndim != 2 or is_pad.shape[1] != layout.num_rows:
        raise ValueError(
            f"state_history_is_pad must have shape (samples, {layout.num_rows}) for {layout.num_rows} lags, "
            f"got {is_pad.shape}."
        )
    current = np.ones((is_pad.shape[0], _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM), dtype=bool)
    rows = np.broadcast_to((~is_pad)[:, :, None], (*is_pad.shape, layout.lag_dim))
    with jax.default_device(jax.devices("cpu")[0]):
        valid = layout.flatten(current, rows)
    return np.asarray(valid)


class _RowReservoir:
    """A uniform random sample of at most `capacity` of the rows streamed through `update` (Algorithm R).

    Each row carries a mask of its valid entries, which stays with it when the row is replaced.
    """

    def __init__(self, capacity: int, *, seed: int) -> None:
        self._capacity = capacity
        self._rng = np.random.default_rng(seed)
        self._rows: np.ndarray | None = None
        self._valid: np.ndarray | None = None
        self._num_seen = 0

    @property
    def rows(self) -> np.ndarray:
        if self._rows is None:
            raise ValueError("The reservoir has seen no rows.")
        return self._rows[: min(self._num_seen, self._capacity)]

    @property
    def valid(self) -> np.ndarray:
        if self._valid is None:
            raise ValueError("The reservoir has seen no rows.")
        return self._valid[: min(self._num_seen, self._capacity)]

    def update(self, rows: np.ndarray, valid: np.ndarray | None = None) -> None:
        valid = np.ones(rows.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
        if valid.shape != rows.shape:
            raise ValueError(f"valid must have the shape of the rows {rows.shape}, got {valid.shape}.")
        if self._rows is None or self._valid is None:
            self._rows = np.empty((self._capacity, rows.shape[1]), dtype=rows.dtype)
            self._valid = np.empty((self._capacity, rows.shape[1]), dtype=bool)
        num_filled = min(self._num_seen, self._capacity)
        num_to_fill = min(self._capacity - num_filled, rows.shape[0])
        self._rows[num_filled : num_filled + num_to_fill] = rows[:num_to_fill]
        self._valid[num_filled : num_filled + num_to_fill] = valid[:num_to_fill]
        later_rows = rows[num_to_fill:]
        later_valid = valid[num_to_fill:]
        if later_rows.shape[0]:
            # The row at stream position p replaces a uniformly drawn slot of [0, p] if the slot is in the reservoir.
            stream_positions = self._num_seen + num_to_fill + np.arange(later_rows.shape[0])
            slots = self._rng.integers(0, stream_positions + 1)
            replaces = slots < self._capacity
            # A slot drawn twice in one batch keeps the later row; fancy assignment does not promise that order.
            reversed_slots = slots[replaces][::-1]
            unique_slots, last_draw = np.unique(reversed_slots, return_index=True)
            self._rows[unique_slots] = later_rows[replaces][::-1][last_draw]
            self._valid[unique_slots] = later_valid[replaces][::-1][last_draw]
        self._num_seen += rows.shape[0]


def _samples_per_sub(start_frames: Mapping[tuple[int, ...], tuple[int, ...]]) -> dict[int, int]:
    samples_per_sub: dict[int, int] = {}
    for source_id, starts in start_frames.items():
        samples_per_sub[source_id[0]] = samples_per_sub.get(source_id[0], 0) + len(starts)
    return dict(sorted(samples_per_sub.items()))


def count_real_history_rows(
    samples: Mapping[str, np.ndarray],
    real_rows_by_dataset: dict[str, np.ndarray],
    layout: _joint_config.StateHistoryLayout,
) -> None:
    """Add to `real_rows_by_dataset[dataset_id]` how many of `samples` have a real, not padded, row at each history row.

    `samples` carries each sample's `dataset_id` and `state_history_is_pad`; the counts are indexed by history row, in
    `layout`'s row order.
    """
    is_pad = np.asarray(samples["state_history_is_pad"], dtype=bool)
    dataset_ids = np.asarray(samples["dataset_id"])
    for dataset_id in np.unique(dataset_ids):
        counts = real_rows_by_dataset.setdefault(str(dataset_id), np.zeros(layout.num_rows, dtype=np.int64))
        counts += (~is_pad[dataset_ids == dataset_id]).sum(axis=0)


def require_enough_real_history(
    valid_counts: np.ndarray,
    real_rows_by_dataset: Mapping[str, np.ndarray],
    layout: _joint_config.StateHistoryLayout,
) -> None:
    """Raise if a history lag has fewer than two valid values in some column, which leaves its statistics undefined.

    The statistics leave out the history rows before an episode start, so a lag longer than the selected episodes can
    reach is represented by too few samples (or none). The error names each such lag and how many real rows of it
    every dataset contributed, so the lags or the episodes can be changed.
    """
    row_width = layout.lag_dim
    short_rows = [
        row_index
        for row_index in range(layout.num_rows)
        if np.min(valid_counts[layout.row_start(row_index) : layout.row_start(row_index) + row_width]) < 2
    ]
    if not short_rows:
        return

    def real_rows(row_index: int) -> str:
        datasets = sorted(real_rows_by_dataset.items())
        return ", ".join(f"{dataset_id}: {int(counts[row_index])}" for dataset_id, counts in datasets)

    details = "; ".join(f"lag {layout.row_lags[row_index]} s: {real_rows(row_index)}" for row_index in short_rows)
    raise ValueError(
        "Fewer than 2 samples reach back far enough inside an episode to give these history lags real rows, so the "
        f"statistics of their columns are undefined (real rows by dataset: {details}). Use shorter lags or longer "
        "episodes."
    )


def expert_proprio_statistics_report(
    statistics: normalize.NormStats,
    reservoir_rows: np.ndarray,
    reservoir_valid: np.ndarray,
    *,
    layout: _joint_config.StateHistoryLayout,
    start_frames: Mapping[tuple[int, ...], tuple[int, ...]],
) -> str:
    """How the frozen statistics will scale the features, to read before they are written.

    Per feature group of `layout`: the smallest scale, how many dimensions the scale floor binds on, and the fraction
    of the sampled rows' valid scaled values the clip changes (`reservoir_valid` marks the entries that are not
    padding; a group without any in the sample reads "n/a"). Then the samples each sub-dataset contributes.
    """
    assert statistics.q01 is not None
    assert statistics.q99 is not None
    center, scale = _umi_proprio.expert_umi_proprio_scaling(statistics.q01, statistics.q99, layout)
    scaled = np.asarray(_umi_proprio.scale_expert_umi_proprio_features(reservoir_rows, center, scale))
    unclipped = (reservoir_rows.astype(np.float32) - center) / scale
    clipped = ~np.isclose(scaled, unclipped, rtol=0.0, atol=1e-4)
    half_range = (np.asarray(statistics.q99) - np.asarray(statistics.q01)) / 2.0
    # The scale is the half range unless the floor lifted it; the tolerance absorbs its float32 rounding.
    floor_binds = scale > half_range * (1.0 + 1e-6)
    lines = [
        f"UMI proprio feature groups ({len(reservoir_rows):,} sampled rows):",
        f"{'group':<36}{'min scale':>12}{'floor hits':>12}{'clipped':>10}",
    ]
    for group_name, group_slice in layout.feature_groups():
        group_valid = reservoir_valid[:, group_slice]
        num_valid = int(group_valid.sum())
        num_clipped = int((clipped[:, group_slice] & group_valid).sum())
        clipped_fraction = "n/a" if num_valid == 0 else f"{num_clipped / num_valid:.2%}"
        lines.append(
            f"{group_name:<36}{scale[group_slice].min():>12.4g}{int(floor_binds[group_slice].sum()):>12d}"
            f"{clipped_fraction:>10}"
        )
    samples_per_sub = _samples_per_sub(start_frames)
    total_samples = sum(samples_per_sub.values())
    lines.append(f"Samples by sub-dataset ({total_samples:,} in all):")
    lines.extend(
        f"  sub-dataset {sub_index}: {num_samples:,} ({num_samples / total_samples:.1%})"
        for sub_index, num_samples in samples_per_sub.items()
    )
    return "\n".join(lines)


def _leaf_datasets(dataset: Any) -> Iterator[Any]:
    """The datasets under `dataset` that hold no sub-datasets, recursing through joint datasets."""
    sub_datasets = getattr(dataset, "sub_datasets", None)
    if sub_datasets is None:
        yield dataset
        return
    for sub_dataset in sub_datasets:
        yield from _leaf_datasets(sub_dataset)


def prefill_terminal_frame_caches(dataset: Any) -> int:
    """Fill the terminal-frame cache of every leaf dataset that keeps one, and return how many caches were filled.

    Spawned DataLoader workers unpickle compacted worker handles, whose `meta.episodes` keeps only the episodes the
    host owns, so a terminal-frame cache computed for the first time inside a worker pairs the episode at each boundary
    position with the wrong episode and rejects the per-episode terminal table. The cache travels with the pickled
    dataset, and this process still holds the complete handles. The training producers warm it in the parent, through
    the Monte Carlo return precompute and through start-frame filtering. This pass disables the former
    (`compute_mc_returns=False`) and bypasses the latter (preselected start frames), so nothing fills it unless it is
    filled here.
    """
    return sum(
        leaf.prefill_terminal_frames()
        for leaf in _leaf_datasets(dataset)
        if isinstance(leaf, _molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    )


def compute_expert_proprio_statistics(config: _config.TrainConfig, catalog_path: str, num_workers: int) -> None:
    """Freeze the statistics that scale `config`'s UMI proprio features and write them once.

    The samples are the starts of `catalog_path`'s catalog in the episodes the config's norm-stats twin would stream,
    so the statistics describe the training data as the experts see it: the state and its history normalized and
    clipped by the config's own state statistics. The features of all sub-datasets pool into one set of statistics.
    `num_workers` data-loader workers read the samples (0 reads them in this process); the statistics do not depend on
    it.
    """
    if num_workers < 0:
        raise ValueError(f"num_workers must be nonnegative, got {num_workers}.")
    model = config.model
    state_history = model.expert_history.state if isinstance(model, _joint_config.JointVideoModelConfig) else None
    if state_history is None:
        raise ValueError(f"Config {config.name!r} does not use UMI proprio, so it has no proprio statistics to freeze.")
    if state_history.layout.is_legacy:
        raise ValueError(
            f"Config {config.name!r} reads a legacy_by_lag state history, whose version-1 statistics were frozen for "
            "it once and are not recomputed: this pass writes the statistics of the chronological variants, which "
            "leave out the history rows before an episode start."
        )
    statistics_path = epath.Path(state_history.scaling_path)
    if statistics_path.exists():
        raise FileExistsError(
            f"UMI proprio statistics already exist at {statistics_path}; a new freeze needs a new scaling path."
        )

    twin = _config.get_config(f"{config.name}_compute_norm_stats")
    twin_sub_datasets = getattr(twin.data, "sub_datasets", None)
    if not twin_sub_datasets:
        raise ValueError(f"Config {twin.name!r} is not a joint config, which the UMI proprio statistics require.")
    episodes_per_sub = twin.data.sub_max_episodes_for_norm_stats
    if episodes_per_sub is None:
        raise ValueError(f"Config {twin.name!r} streams all episodes; set sub_max_episodes_for_norm_stats.")
    prefix_by_sub = {index: sub.factory.max_num_demos for index, sub in enumerate(twin_sub_datasets)}

    catalog = _rolling_fragment_plan.load_catalog(epath.Path(catalog_path))
    selection = select_expert_proprio_stats(
        catalog,
        [source.source_id for source in _dataset_shard_inventory.resolve_sources(_data_loader.dataset_mix(config))],
        prefix_by_sub=prefix_by_sub,
        episodes_per_sub=episodes_per_sub,
    )

    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.norm_stats is None or "state" not in data_config.norm_stats:
        raise ValueError(
            f"Config {config.name!r} has no state normalization statistics under {config.data.assets.assets_dir}; "
            "run the ordinary norm-stats computation first, since the history is normalized with them."
        )
    norm_stats_path = _config_validation.normalization_statistics_path(config, data_config.asset_id)

    # RoboCOIN keeps its full episode list so that its dataset caches stay the training run's. Every other sub-dataset
    # is cut after its last selected episode, which spares building the rest and leaves the selected frames' indices.
    assert data_config.lerobot_sub_data_configs is not None
    bounded_sub_data_configs = []
    for sub_index, original_sub_data_config in enumerate(data_config.lerobot_sub_data_configs):
        if original_sub_data_config.lerobot_dataset_class == "robocoin":
            bounded_sub_data_configs.append(original_sub_data_config)
            continue
        last_position = max(
            position
            for source_id, positions in selection.episode_positions.items()
            if source_id[0] == sub_index
            for position in positions
        )
        prefix = prefix_by_sub[sub_index]
        num_demos = last_position + 1 if prefix is None else min(prefix, last_position + 1)
        bounded_sub_data_configs.append(dataclasses.replace(original_sub_data_config, max_num_demos=num_demos))
    data_config = dataclasses.replace(data_config, lerobot_sub_data_configs=tuple(bounded_sub_data_configs))

    dataset = _lerobot_loader.create_lerobot_rl_dataset(
        data_config,
        config.model.action_horizon,
        include_images=False,
        compute_mc_returns=False,
        verify_composite_paths=False,
        preselected_start_frames_by_source=selection.start_frames,
    )
    num_selected_starts = sum(len(starts) for starts in selection.start_frames.values())
    if len(dataset) != num_selected_starts:
        raise ValueError(f"The dataset has {len(dataset)} samples for {num_selected_starts} selected starts.")
    # The workers must inherit filled caches, so this precedes the loader that pickles the dataset to them.
    num_filled = prefill_terminal_frame_caches(dataset)
    logger.info("Filled %d terminal-frame caches before spawning workers.", num_filled)

    normalize_and_clip = _lerobot_loader.normalize_and_clip_transforms(data_config, norm_stats=data_config.norm_stats)
    # Workers spawn like the training loaders' do: forking a process that already runs GCS clients and thread pools
    # can deadlock.
    data_loader = torch.utils.data.DataLoader(
        _ExpertProprioStatsDataset(dataset, include_dataset_id=True),
        batch_size=_EXPERT_PROPRIO_STATS_BATCH_SIZE,
        num_workers=num_workers,
        multiprocessing_context=_lerobot_loader.WORKER_SPAWN_CONTEXT if num_workers > 0 else None,
        shuffle=False,
        collate_fn=_stack_samples,
    )
    layout = state_history.layout
    running_stats = normalize.RunningStats()
    reservoir = _RowReservoir(_EXPERT_PROPRIO_RESERVOIR_ROWS, seed=_EXPERT_PROPRIO_RESERVOIR_SEED)
    pending_rows: list[np.ndarray] = []
    pending_valid: list[np.ndarray] = []
    num_pending_rows = 0
    num_rows = 0
    real_rows_by_dataset: dict[str, np.ndarray] = {}
    for batch in tqdm.tqdm(data_loader, desc="Computing UMI proprio statistics"):
        require_state_positions_inside_clip(batch, normalize_and_clip)
        rows = expert_proprio_feature_rows(batch, normalize_and_clip, layout)
        valid = expert_proprio_feature_valid(batch, layout)
        reservoir.update(rows, valid)
        pending_rows.append(rows)
        pending_valid.append(valid)
        count_real_history_rows(batch, real_rows_by_dataset, layout)
        num_pending_rows += rows.shape[0]
        num_rows += rows.shape[0]
        if num_pending_rows >= _STATS_FLUSH_ROWS:
            running_stats.update(np.concatenate(pending_rows, axis=0), np.concatenate(pending_valid, axis=0))
            pending_rows, pending_valid, num_pending_rows = [], [], 0
    if pending_rows:
        running_stats.update(np.concatenate(pending_rows, axis=0), np.concatenate(pending_valid, axis=0))
    if num_rows != num_selected_starts:
        raise ValueError(f"Computed features for {num_rows} samples, not the {num_selected_starts} selected starts.")

    valid_counts = running_stats.counts
    require_enough_real_history(valid_counts, real_rows_by_dataset, layout)
    statistics = running_stats.get_statistics()
    print(
        expert_proprio_statistics_report(
            statistics,
            reservoir.rows,
            reservoir.valid,
            layout=layout,
            start_frames=selection.start_frames,
        )
    )
    _umi_proprio.write_expert_umi_proprio_statistics(
        str(statistics_path),
        norm_stats=statistics,
        layout=layout,
        samples_per_source={source_id: len(starts) for source_id, starts in selection.start_frames.items()},
        catalog_id=catalog.catalog_id,
        norm_stats_path=norm_stats_path,
        valid_counts=valid_counts,
    )
    print(f"Wrote UMI proprio statistics to {statistics_path}")


def main(config_name: str, catalog_path: str, *, num_workers: int | None = None) -> None:
    """Freeze the UMI proprio statistics of a config.

    Args:
        config_name: Name of the config whose experts read UMI proprio.
        catalog_path: The rolling-fragment catalog, covering every dataset the config mixes, whose starts the statistics
            pool.
        num_workers: Data-loader workers that read the samples, each holding a copy of the dataset in memory (12 when
            omitted; 0 reads in this process). The statistics do not depend on it.
    """
    compute_expert_proprio_statistics(
        _config.get_config(config_name),
        catalog_path,
        _DEFAULT_EXPERT_PROPRIO_STATS_NUM_WORKERS if num_workers is None else num_workers,
    )


if __name__ == "__main__":
    tyro.cli(main)
