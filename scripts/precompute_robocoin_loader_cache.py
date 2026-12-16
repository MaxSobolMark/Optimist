"""Build RoboCOIN loader precompute caches across TPU workers."""

import dataclasses
import logging
import os
import pathlib
from typing import Literal
import urllib.request

import tyro

import optimist.training.config as _config
from optimist_data import lerobot_loader
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
from optimist_data.lerobot_dataset_gcs_utils import read_dataset_info
from optimist_data.lerobot_rl_dataset import normalize_spec_weights
from optimist_data.lerobot_rl_dataset import read_num_episodes
from optimist_data.robocoin_lerobot_dataset import _precompute_cache_path
from optimist_data.robocoin_lerobot_dataset import _try_load_precompute_cache

_WORKER_ID_URL = "http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number"


def _metadata_worker_id() -> int:
    request = urllib.request.Request(_WORKER_ID_URL, headers={"Metadata-Flavor": "Google"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return int(response.read().decode().strip())


def main(
    config_name: str,
    cache_dir: str,
    *,
    num_tpu_workers: int,
    worker_id: int | None = None,
    reserve_worker_zero: bool = False,
    verify_only: bool = False,
    discover_split: Literal["train", "val", "all"] | None = None,
) -> None:
    """Build the full-dataset RoboCOIN caches assigned to this TPU worker.

    A cache is keyed on the episodes its spec owns, so the discovery split it was built under is
    part of its identity. `discover_split` overrides the config's own split: pass "all" when
    building caches for a `compute_norm_stats.py` run, which forces that split so the statistics
    cover held-out data too. Leave it unset for training caches, which use the config's split.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if num_tpu_workers <= 0:
        raise ValueError(f"num_tpu_workers must be positive, got {num_tpu_workers}.")

    worker_id = _metadata_worker_id() if worker_id is None else worker_id
    if worker_id < 0 or worker_id >= num_tpu_workers:
        raise ValueError(f"worker_id={worker_id} is outside [0, {num_tpu_workers}).")
    if reserve_worker_zero:
        if num_tpu_workers == 1:
            raise ValueError("reserve_worker_zero requires at least two TPU workers.")
        if worker_id == 0:
            print("Worker 0 is reserved; no cache work assigned.", flush=True)
            return
        partition_index = worker_id - 1
        num_partitions = num_tpu_workers - 1
    else:
        partition_index = worker_id
        num_partitions = num_tpu_workers

    config = _config.get_config(config_name)
    if discover_split is not None:
        config = dataclasses.replace(config, data=_config.with_discover_split(config.data, discover_split))
    robocoin_sub_specs = [
        sub_spec for sub_spec in config.data.sub_datasets if isinstance(sub_spec.factory, RoboCoinLeRobotDataConfig)
    ]
    if len(robocoin_sub_specs) != 1:
        raise ValueError(f"Expected exactly one RoboCOIN sub-dataset, found {len(robocoin_sub_specs)}.")

    data_config = robocoin_sub_specs[0].factory.create(
        config.assets_dirs,
        config.model,
        load_norm_stats=False,
    )
    assert data_config.lerobot_datasets is not None
    all_specs = tuple(data_config.lerobot_datasets)
    assigned_specs = normalize_spec_weights(all_specs[partition_index::num_partitions])
    print(
        f"Worker {worker_id} building {len(assigned_specs)} of {len(all_specs)} "
        f"RoboCOIN caches (partition {partition_index}/{num_partitions}).",
        flush=True,
    )
    if not assigned_specs:
        return

    cache_path = pathlib.Path(cache_dir).expanduser()
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ["OPTIMIST_PRECOMPUTE_CACHE_DIR"] = str(cache_path)

    def verify_assigned_caches() -> None:
        for spec in assigned_specs:
            num_episodes = read_num_episodes(spec.root) if spec.root is not None else None
            if num_episodes is None:
                raise FileNotFoundError(f"Cannot determine episode count for {spec.repo_id!r}.")
            owned_episodes = (
                tuple(range(num_episodes)) if spec.keep_episode_indices is None else spec.keep_episode_indices
            )
            cache_file = _precompute_cache_path(spec, owned_episodes)
            expected_num_frames = int(read_dataset_info(spec.repo_id, spec.root)["total_frames"])
            if _try_load_precompute_cache(spec, owned_episodes, expected_num_frames) is None:
                raise RuntimeError(f"RoboCOIN precompute cache is missing or invalid: {cache_file}")

    if verify_only:
        verify_assigned_caches()
        print(f"Worker {worker_id} verified {len(assigned_specs)} RoboCOIN caches.", flush=True)
        return

    cache_data_config = dataclasses.replace(
        data_config,
        lerobot_datasets=assigned_specs,
        image_views=(),
    )
    lerobot_loader.create_lerobot_rl_dataset(
        cache_data_config,
        action_horizon=config.model.action_horizon,
        include_images=False,
        compute_mc_returns=False,
        verify_composite_paths=False,
        build_missing_robocoin_precompute_cache=True,
    )
    verify_assigned_caches()
    print(
        f"Worker {worker_id} completed RoboCOIN caches for: " + ", ".join(spec.name for spec in assigned_specs),
        flush=True,
    )


if __name__ == "__main__":
    tyro.cli(main)
