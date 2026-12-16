"""Precompute episode eligibility for rolling-fragment sampling.

The runtime loader filters transition starts before sampling. Sharding the unfiltered episode set
can therefore assign a process only episodes that contribute no training samples. This script
constructs each dataset directly from its configured source and writes its exact retained transition starts
by positional episode index to sidecars consumed when rolling-fragment catalogs are built:

    uv run scripts/compute_shard_eligibility.py --config-name <config_name>
"""

import dataclasses

import numpy as np
import tyro

import optimist.training.config as _config
import optimist_core.array_typing as at
from optimist_data import dataset_shard_inventory as _dataset_shard_inventory
from optimist_data import dataset_shard_plan as _dataset_shard_plan
from optimist_data import lerobot_loader as _lerobot_loader
from optimist_data import lerobot_rl_dataset as _lerobot_rl_dataset
from optimist_data import shard_eligibility as _shard_eligibility


def _resolve_action_horizon(config: _config.TrainConfig) -> int:
    """Return the loader's action horizon."""
    action_horizon = getattr(config.model, "action_horizon", None)
    if action_horizon is None:
        raise ValueError(f"Config {config.name!r} has no action_horizon on its model.")
    return int(action_horizon)


def _per_episode_starts_from_global_index(
    dataset: _lerobot_rl_dataset.BaseLeRobotRlDataset, dataset_spec_index: int
) -> dict[int, at.Int[np.ndarray, " starts"]]:
    """Return exact sampleable transition starts by positional episode index.

    ``dataset.global_index`` rows contain a constituent-dataset index and a frame index local to
    that dataset. A positional episode index is a row index into
    ``dataset.episode_boundaries[dataset_spec_index]``; it is distinct from a dataset-native episode
    ID. The mapping includes every positional episode index; episodes with no retained frames map to
    an empty array view so the sidecar can distinguish a complete computation from a partial one.
    """
    global_index = dataset.global_index
    sampleable_frame_indices = global_index[global_index[:, 0] == dataset_spec_index][:, 1]
    episode_boundaries = dataset.episode_boundaries[dataset_spec_index]
    if np.any(np.diff(sampleable_frame_indices) < 0):
        raise ValueError(f"Dataset {dataset_spec_index} global frame indices must be sorted.")

    episode_offsets = np.searchsorted(sampleable_frame_indices, episode_boundaries, side="left")
    covered_frame_count = int(np.sum(episode_offsets[:, 1] - episode_offsets[:, 0]))
    if covered_frame_count != len(sampleable_frame_indices):
        raise ValueError(
            f"Dataset {dataset_spec_index} global index contains frame indices outside its episode boundaries."
        )
    return {
        episode_position: sampleable_frame_indices[
            episode_offsets[episode_position, 0] : episode_offsets[episode_position, 1]
        ]
        for episode_position in range(len(episode_offsets))
    }


def _print_repo_summary(
    repo_id: str, sampleable_frame_indices: dict[int, at.Int[np.ndarray, " starts"]], num_episodes: int
) -> None:
    num_eligible_episodes = sum(len(frame_indices) > 0 for frame_indices in sampleable_frame_indices.values())
    print(
        f"  {repo_id}: {num_eligible_episodes}/{num_episodes} episode(s) eligible, "
        f"{sum(map(len, sampleable_frame_indices.values()))} transition start(s)."
    )


def main(
    config_name: str,
    *,
    prefix: str | None = _shard_eligibility.DEFAULT_PREFIX,
    repo_shard_index: int = 0,
    num_repo_shards: int = 1,
    skip_existing: bool = False,
    only_sub_config_indexes: tuple[int, ...] | None = None,
    episode_shard_index: int = 0,
    num_episode_shards: int = 1,
    merge_episode_shards: bool = False,
) -> None:
    """Write shard-eligibility sidecars for `config_name`.

    Constructs each dataset from local or ``gs://`` roots directly.

    ``--num-repo-shards N`` and one process for each ``--repo-shard-index`` in ``[0, N)`` divide
    configured dataset occurrences across processes. Each process writes its selected repositories'
    sidecars beneath the same configuration root. ``--skip-existing`` skips a selected dataset
    config only when every repository already has a valid sidecar for the current eligibility
    signature. ``--only-sub-config-indexes`` restricts a joint config to the named sub-config
    indexes. Repo sharding slices each sub-config's repositories separately, so a single-repo
    sub-config always lands whole in shard 0; selecting it alone gives it its own process.

    ``--num-episode-shards N`` splits every selected repository's episodes across processes, one
    per ``--episode-shard-index`` in ``[0, N)``, for filters that read every episode (such as the
    static-clip filter on a repository with a hundred thousand episodes). Each process constructs
    the loader on its own episodes and writes a partial sidecar; a final run with
    ``--merge-episode-shards`` combines the partials into the ordinary sidecar without
    constructing any dataset. Both passes may be combined with repo sharding.
    """
    if not 0 <= repo_shard_index < num_repo_shards:
        raise ValueError(f"repo_shard_index {repo_shard_index} out of range for num_repo_shards {num_repo_shards}")
    if not 0 <= episode_shard_index < num_episode_shards:
        raise ValueError(
            f"episode_shard_index {episode_shard_index} out of range for num_episode_shards {num_episode_shards}"
        )
    if merge_episode_shards and num_episode_shards < 2:
        raise ValueError("--merge-episode-shards requires --num-episode-shards of at least 2.")
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model, load_norm_stats=False)
    action_horizon = _resolve_action_horizon(config)
    if data_config.lerobot_dataset_class != "joint" or not data_config.lerobot_sub_data_configs:
        if only_sub_config_indexes is not None:
            raise ValueError("--only-sub-config-indexes requires a joint config with sub-datasets.")
        eligibility_configs = ((data_config, ()),)
    else:
        sub_configs = data_config.lerobot_sub_data_configs
        if only_sub_config_indexes is not None:
            unknown = set(only_sub_config_indexes) - set(range(len(sub_configs)))
            if unknown:
                raise ValueError(
                    f"only_sub_config_indexes {sorted(unknown)} not among sub-config indexes 0..{len(sub_configs) - 1}"
                )
        eligibility_configs = tuple(
            (sub_config, (sub_config_index,))
            for sub_config_index, sub_config in enumerate(sub_configs)
            if only_sub_config_indexes is None or sub_config_index in only_sub_config_indexes
        )

    for eligibility_config, source_prefix in eligibility_configs:
        sidecar_root = _shard_eligibility.sidecar_root(eligibility_config, action_horizon=action_horizon, prefix=prefix)
        load_config = eligibility_config
        selected_sources: tuple[
            tuple[_dataset_shard_plan.DatasetSourceId, _lerobot_rl_dataset.LeRobotDatasetSpec], ...
        ] = tuple(
            ((*source_prefix, spec_index), spec) for spec_index, spec in enumerate(load_config.lerobot_datasets or ())
        )
        if num_repo_shards > 1:
            selected_sources = selected_sources[repo_shard_index::num_repo_shards]
            if not selected_sources:
                continue
            sharded_specs = tuple(spec for _, spec in selected_sources)
            total_weight = sum(spec.weight for spec in sharded_specs)
            if total_weight <= 0:
                raise ValueError("Selected repository weights must sum to a positive value.")
            sharded_specs = tuple(
                dataclasses.replace(spec, weight=spec.weight / total_weight) for spec in sharded_specs
            )
            load_config = dataclasses.replace(load_config, lerobot_datasets=sharded_specs)
        resolved_sources = {
            source_id: _dataset_shard_inventory.ResolvedDatasetSource(
                source_id=source_id,
                data_config=eligibility_config,
                spec=spec,
                image_views=(),
            )
            for source_id, spec in selected_sources
        }
        source_fingerprints = {
            source_id: _dataset_shard_inventory.eligibility_source_fingerprint(None, source)
            for source_id, source in resolved_sources.items()
        }
        if skip_existing and load_config.lerobot_datasets:
            try:
                for source_id, spec in selected_sources:
                    _shard_eligibility.read_sampleable_frame_indices(
                        eligibility_config,
                        source_id,
                        spec.repo_id,
                        _dataset_shard_inventory.positional_episode_frame_ranges(resolved_sources[source_id]),
                        action_horizon=action_horizon,
                        source_fingerprint=source_fingerprints[source_id],
                        prefix=prefix,
                    )
            except (FileNotFoundError, ValueError):
                pass
            else:
                print(
                    f"\n=== {load_config.lerobot_dataset_class} "
                    f"({len(load_config.lerobot_datasets)} repo(s)) already complete; skipping. ==="
                )
                continue
        print(
            f"\n=== {load_config.lerobot_dataset_class} "
            f"({len(load_config.lerobot_datasets or ())} repo(s)) → {sidecar_root} ==="
        )
        if merge_episode_shards:
            for source_id, spec in selected_sources:
                episode_frame_ranges = _dataset_shard_inventory.positional_episode_frame_ranges(
                    resolved_sources[source_id]
                )
                sampleable_frame_indices = _shard_eligibility.merge_partial_sidecars(
                    sidecar_root,
                    source_id,
                    spec.repo_id,
                    episode_frame_ranges,
                    source_fingerprint=source_fingerprints[source_id],
                    num_episode_shards=num_episode_shards,
                    owned_positions=spec.keep_episode_indices,
                )
                _shard_eligibility.write_sidecar(
                    sidecar_root,
                    source_id,
                    spec.repo_id,
                    sampleable_frame_indices,
                    episode_frame_ranges,
                    source_fingerprint=source_fingerprints[source_id],
                )
                _print_repo_summary(spec.repo_id, sampleable_frame_indices, len(episode_frame_ranges))
            continue

        # Under episode sharding the loader is built on this shard's positional episodes only; the
        # sidecar identity, fingerprint and boundary table keep describing the whole repository.
        episode_positions_by_source: dict[_dataset_shard_plan.DatasetSourceId, tuple[int, ...] | None] = {}
        if num_episode_shards > 1:
            for source_id, spec in selected_sources:
                owned_positions = (
                    spec.keep_episode_indices
                    if spec.keep_episode_indices is not None
                    else range(
                        len(_dataset_shard_inventory.positional_episode_frame_ranges(resolved_sources[source_id]))
                    )
                )
                episode_positions_by_source[source_id] = _shard_eligibility.episode_shard_positions(
                    owned_positions, episode_shard_index=episode_shard_index, num_episode_shards=num_episode_shards
                )
            load_config = dataclasses.replace(
                load_config,
                lerobot_datasets=tuple(
                    dataclasses.replace(spec, keep_episode_indices=episode_positions_by_source[source_id])
                    for (source_id, _), spec in zip(selected_sources, load_config.lerobot_datasets or (), strict=True)
                ),
            )
        else:
            episode_positions_by_source = dict.fromkeys(source_id for source_id, _ in selected_sources)

        dataset = _lerobot_loader.create_lerobot_rl_dataset(
            load_config,
            action_horizon,
            include_images=False,
            compute_mc_returns=False,
        )
        dataset_specs = dataset.dataset_specs
        if len(dataset_specs) != len(selected_sources):
            raise ValueError(
                f"Constructed dataset has {len(dataset_specs)} specs, expected {len(selected_sources)} configured sources."
            )
        for dataset_spec_index, (spec, (source_id, configured_spec), load_spec) in enumerate(
            zip(dataset_specs, selected_sources, load_config.lerobot_datasets or (), strict=True)
        ):
            constructed_identity = (spec.repo_id, spec.root, spec.keep_episode_indices)
            configured_identity = (configured_spec.repo_id, configured_spec.root, load_spec.keep_episode_indices)
            if constructed_identity != configured_identity:
                raise ValueError(
                    f"Constructed dataset spec {dataset_spec_index} has occurrence identity "
                    f"{constructed_identity!r}, expected {configured_identity!r} for source {source_id}."
                )
            sampleable_frame_indices = _per_episode_starts_from_global_index(dataset, dataset_spec_index)
            episode_frame_ranges = tuple(
                (int(start), int(stop)) for start, stop in dataset.episode_boundaries[dataset_spec_index]
            )
            shard_positions = episode_positions_by_source[source_id]
            if shard_positions is None:
                _shard_eligibility.write_sidecar(
                    sidecar_root,
                    source_id,
                    spec.repo_id,
                    sampleable_frame_indices,
                    episode_frame_ranges,
                    source_fingerprint=source_fingerprints[source_id],
                )
                _print_repo_summary(spec.repo_id, sampleable_frame_indices, len(episode_frame_ranges))
            else:
                shard_frame_indices = {position: sampleable_frame_indices[position] for position in shard_positions}
                _shard_eligibility.write_partial_sidecar(
                    sidecar_root,
                    source_id,
                    spec.repo_id,
                    shard_frame_indices,
                    episode_frame_ranges,
                    source_fingerprint=source_fingerprints[source_id],
                    episode_shard_index=episode_shard_index,
                    num_episode_shards=num_episode_shards,
                )
                print(
                    f"  {spec.repo_id} episode shard {episode_shard_index}/{num_episode_shards}: "
                    f"{sum(len(frame_indices) > 0 for frame_indices in shard_frame_indices.values())}/"
                    f"{len(shard_positions)} episode(s) eligible, "
                    f"{sum(map(len, shard_frame_indices.values()))} transition start(s)."
                )
        # Loader construction can retain large per-frame arrays; release them before the next config.
        del dataset

    print("\nDone.")


if __name__ == "__main__":
    tyro.cli(main)
