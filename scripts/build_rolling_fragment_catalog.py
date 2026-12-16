"""Build, write, and summarize an immutable rolling-fragment catalog and epoch plan.

With `--extend-catalog <catalog.json> --added-sub-indexes <i> ...` the catalog is not rebuilt: the named catalog's
fragments are kept as they are and the config's top-level sub-datasets `<i>` are added to it, after the base sources
have been re-verified against the live data. The longest fragment and widest start gap of the base catalog are printed
before the extension, for comparison with the added sources' `--max-transitions-per-fragment` and `--max-gap-frames`,
and the summary reports how the extension changes each source.

The plan's host count need not divide the config's batch size when `--host-step-samples` is given, so the batch size
is not checked against it. Latent producers set their own batch size (`scripts/produce_latent_bundles.py` derives it
from `--samples-per-chip`), a latent-queue trainer reads bundles and never opens the plan
(`create_data_loader_for_training` returns its queue loader first), and the queue routes bundles to trainer hosts by
load, not by plan host. A plan may therefore have a different host count than the trainer, say a 20-host plan
for a trainer batch of 512. `--host-step-samples` only sizes the summary's synchronized epoch steps. Without it, a
trainer plan splits the config's batch across its hosts, so the host count must divide the batch size.
"""

import contextlib
import dataclasses
import logging
import time

from etils import epath
import numpy as np
import tyro

from optimist.training import data_loader as _data_loader
import optimist.training.config as _config
from optimist_data.data_configs import joint as _joint_data_config
from optimist_data.rolling_fragments import inventory as _rolling_fragment_inventory
from optimist_data.rolling_fragments import plan as _rolling_fragment_plan


@contextlib.contextmanager
def _timed_phase(name: str):
    start = time.perf_counter()
    yield
    logging.info("Catalog build phase %r took %.1f s.", name, time.perf_counter() - start)


def _transitions_by_source(
    catalog: _rolling_fragment_plan.FragmentCatalog,
) -> dict[tuple[int, ...], int]:
    transitions_by_source = dict.fromkeys(catalog.source_ids, 0)
    for fragment in catalog.fragments:
        transitions_by_source[fragment.source_id] += fragment.num_transitions
    return transitions_by_source


def _fragment_extent(catalog: _rolling_fragment_plan.FragmentCatalog) -> tuple[int, int]:
    """The most transitions in one fragment and the widest gap between consecutive starts inside one."""
    longest_fragment = 0
    widest_gap = 0
    for fragment in catalog.fragments:
        longest_fragment = max(longest_fragment, fragment.num_transitions)
        if fragment.num_transitions > 1:
            widest_gap = max(widest_gap, int(np.diff(np.asarray(fragment.start_frames, dtype=np.int64)).max()))
    return longest_fragment, widest_gap


def main(
    config_name: str,
    output_dir: str,
    *,
    host_step_samples: int | None = None,
    samples_per_host_step: int | None = None,
    num_hosts: int = 64,
    epoch: int = 0,
    max_transitions_per_fragment: int = 512,
    max_gap_frames: int = 50,
    extend_catalog: str | None = None,
    added_sub_indexes: tuple[int, ...] = (),
    rediscover_datasets: bool = False,
) -> None:
    """Build or extend a catalog for `config_name`, then write it with its epoch plan and host runtime bundles.

    Args:
        config_name: The registered config whose data mix the catalog covers.
        output_dir: Where the catalog, the epoch plan and the host runtime bundles are written.
        host_step_samples: Samples one host consumes per step; sizes the summary's synchronized epoch steps only.
            A latent-queue producer plan runs one plan host per producer host, so its host count follows the
            producer fleet; pass the producers' samples per host step for it. Omitted, the config's batch size is
            split across `num_hosts`, which must divide it.
        samples_per_host_step: Another name for `host_step_samples`; give one of the two.
        num_hosts: Hosts the epoch plan assigns fragments to.
        epoch: The epoch the plan is for.
        max_transitions_per_fragment: Transitions per fragment of the sources built here.
        max_gap_frames: Widest gap between consecutive starts that one fragment spans.
        extend_catalog: A catalog to extend rather than rebuild; requires `added_sub_indexes`.
        added_sub_indexes: The config's top-level sub-datasets that `extend_catalog` lacks.
        rediscover_datasets: Resolve the current joint mix from its sources and write a fresh dataset manifest.
            Use this when rebuilding after a change to the dataset list or factory settings.
    """
    config = _config.get_config(config_name)
    if rediscover_datasets:
        if not isinstance(config.data, _joint_data_config.JointLeRobotDataConfig):
            raise ValueError("--rediscover-datasets requires a joint dataset config.")
        config = dataclasses.replace(config, data=dataclasses.replace(config.data, resolved_datasets_path=None))
    if num_hosts <= 0:
        raise ValueError("num_hosts must be positive.")
    if host_step_samples is not None and samples_per_host_step is not None:
        raise ValueError("--host-step-samples and --samples-per-host-step are the same setting; give only one.")
    if samples_per_host_step is not None:
        host_step_samples = samples_per_host_step
    if host_step_samples is None:
        if config.batch_size % num_hosts:
            raise ValueError(f"Batch size {config.batch_size} is not divisible by the requested {num_hosts} hosts.")
        host_step_samples = config.batch_size // num_hosts
    elif host_step_samples <= 0:
        raise ValueError("host_step_samples must be positive.")
    if (extend_catalog is None) != (len(added_sub_indexes) == 0):
        raise ValueError("--extend-catalog and --added-sub-indexes must be given together.")
    if extend_catalog is None:
        base_catalog = None
        with _timed_phase("scan sources and build fragments"):
            catalog = _rolling_fragment_inventory.build_catalog(
                _data_loader.dataset_mix(config),
                max_transitions_per_fragment=max_transitions_per_fragment,
                max_gap_frames=max_gap_frames,
            )
    else:
        base_catalog = _rolling_fragment_plan.load_catalog(epath.Path(extend_catalog))
        longest_fragment, widest_gap = _fragment_extent(base_catalog)
        print(
            f"Base catalog {base_catalog.catalog_id}: fragments of at most {longest_fragment} transitions with start "
            f"gaps up to {widest_gap} frames; the added sources use at most {max_transitions_per_fragment} "
            f"transitions and gaps up to {max_gap_frames}."
        )
        with _timed_phase("scan added sources and extend fragments"):
            catalog = _rolling_fragment_inventory.extend_catalog(
                _data_loader.dataset_mix(config),
                base_catalog,
                added_top_level_indexes=added_sub_indexes,
                max_transitions_per_fragment=max_transitions_per_fragment,
                max_gap_frames=max_gap_frames,
            )
    with _timed_phase("plan epoch"):
        epoch_plan = _rolling_fragment_plan.build_epoch_plan(
            catalog,
            num_hosts=num_hosts,
            seed=config.rolling_fragment_seed,
            epoch=epoch,
            catalog_is_validated=True,
        )
    logging.info("Catalog %s, epoch plan %s.", catalog.catalog_id, epoch_plan.plan_id)
    output = epath.Path(output_dir)
    if (
        isinstance(config.data, _joint_data_config.JointLeRobotDataConfig)
        and config.data.resolved_datasets_path is None
    ):
        # Producers then read their sub-datasets' specs from this file instead of discovering them at every start
        # (`JointLeRobotDataConfig.resolved_datasets_path`).
        with _timed_phase("write resolved datasets"):
            _joint_data_config.write_resolved_datasets(
                config.data, str(output / f"resolved-datasets-{catalog.catalog_id}.json")
            )
    # Training and producers read only the host runtime bundles, so those are written first; the catalog file, the
    # slowest write, is the record the bundles were cut from.
    bundle_directory = output / f"host-runtime-{epoch_plan.plan_id}"
    with _timed_phase("build host runtime bundles"):
        bundles = _rolling_fragment_plan.build_host_runtime_bundles(
            catalog,
            epoch_plan,
            catalog_and_plan_are_validated=True,
        )
    with _timed_phase("write host runtime bundles"):
        _rolling_fragment_plan.write_host_runtime_bundles(
            bundles,
            bundle_directory,
            _bundles_are_validated=True,
        )
    del bundles
    with _timed_phase("write epoch plan"):
        _rolling_fragment_plan.write_epoch_plan(epoch_plan, output / f"epoch-{epoch}-{epoch_plan.plan_id}.json")
    with _timed_phase("write catalog"):
        _rolling_fragment_plan.write_catalog(
            catalog,
            output / f"catalog-{catalog.catalog_id}.json",
            catalog_is_validated=True,
        )

    transitions_by_source = _transitions_by_source(catalog)
    host_counts = [host.num_transitions for host in epoch_plan.hosts]
    epoch_steps = _rolling_fragment_plan.steps_per_epoch(epoch_plan, local_batch_size=host_step_samples)
    print(f"Catalog: {catalog.catalog_id}")
    if isinstance(config.data, _joint_data_config.JointLeRobotDataConfig):
        print(
            "Resolved datasets: "
            f"{config.data.resolved_datasets_path or output / f'resolved-datasets-{catalog.catalog_id}.json'}"
        )
    print(f"Transitions: {catalog.total_transitions:,}")
    print(f"Fragments: {len(catalog.fragments):,}")
    print(f"Transitions by source: {transitions_by_source}")
    print(f"Host transition range: {min(host_counts):,} .. {max(host_counts):,}")
    print(f"Synchronized epoch steps: {epoch_steps:,} ({host_step_samples:,} samples/host/step)")
    print(f"Epoch plan: {epoch_plan.plan_id}")
    print(f"Host runtime bundles: {bundle_directory}")

    if base_catalog is not None:
        base_transitions_by_source = _transitions_by_source(base_catalog)
        print(f"Base catalog: {base_catalog.catalog_id} ({base_catalog.total_transitions:,} transitions)")
        for source_id, transitions in transitions_by_source.items():
            base_transitions = base_transitions_by_source.get(source_id)
            if base_transitions is None:
                print(f"  source {source_id}: added, {transitions:,} transitions")
            else:
                print(f"  source {source_id}: base {base_transitions:,}, extended {transitions:,}")
        added_transitions = catalog.total_transitions - base_catalog.total_transitions
        print(f"Added sources' share: {added_transitions / catalog.total_transitions:.2%} of the extended transitions")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    tyro.cli(main)
