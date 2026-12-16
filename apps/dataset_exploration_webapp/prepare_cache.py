"""Explicitly prepare missing RoboCOIN annotation caches before indexing."""

import argparse
import dataclasses
import gc
import logging
import os
import pathlib

from apps.dataset_exploration_webapp.index import add_config_arguments
from apps.dataset_exploration_webapp.index import dataset_kinds
from apps.dataset_exploration_webapp.index import load_config


def main() -> None:
    from optimist_data import lerobot_loader as _lerobot_loader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=pathlib.Path, required=True)
    add_config_arguments(parser)
    parser.add_argument(
        "--shard",
        nargs=2,
        type=int,
        default=(0, 1),
        metavar=("INDEX", "COUNT"),
        help="Prepare only the sources whose position in RoboCOIN's source list is congruent to INDEX modulo COUNT.",
    )
    args = parser.parse_args()
    if not 0 <= args.shard[0] < args.shard[1]:
        parser.error("--shard INDEX must lie in [0, COUNT).")
    args.cache.mkdir(parents=True, exist_ok=True)
    os.environ["OPTIMIST_PRECOMPUTE_CACHE_DIR"] = str(args.cache)
    config = load_config(args.config)
    sub_data_configs = config.data.create(
        config.assets_dirs, config.model, load_norm_stats=False
    ).lerobot_sub_data_configs
    data_config = dict(zip(dataset_kinds(config.data), sub_data_configs, strict=True))["robocoin"]
    specs = data_config.lerobot_datasets[args.shard[0] :: args.shard[1]]
    for spec in specs:
        logging.info("CACHE %s", spec.name)
        single = dataclasses.replace(data_config, lerobot_datasets=(dataclasses.replace(spec, weight=1.0),))
        dataset = _lerobot_loader.create_lerobot_rl_dataset(
            single,
            config.model.action_horizon,
            include_images=False,
            compute_mc_returns=False,
            build_missing_robocoin_precompute_cache=True,
        )
        del dataset
        gc.collect()
    logging.info("CACHE COMPLETE: %d sources", len(specs))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    main()
