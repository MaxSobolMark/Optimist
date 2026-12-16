"""Config registry: aggregates every TrainConfig and provides lookup + CLI selection."""

from collections.abc import Callable, Sequence
import difflib

import tyro

from optimist.training.config.configs import maxdiffusion_mot_config_available
import optimist.training.config.configs.ltx as _ltx_configs
from optimist.training.config.train_config import TrainConfig
import optimist.training.utils as training_utils

# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = list(_ltx_configs.CONFIGS)

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli(
    args: Sequence[str] | None = None,
    *,
    transform_before_validation: Callable[[TrainConfig], TrainConfig] | None = None,
) -> TrainConfig:
    """Select and construct a registered TrainConfig from the command line via tyro (with field overrides)."""
    config = tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()}, args=args)
    if transform_before_validation is not None:
        config = transform_before_validation(config)
    training_utils.validate_config_gcs_regions(config)
    return config


def get_config(
    config_name: str, *, transform_before_validation: Callable[[TrainConfig], TrainConfig] | None = None
) -> TrainConfig:
    """Get a config by name, optionally applying runtime path overrides before validation."""
    config = _CONFIGS_DICT.get(config_name)
    if config is None:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        maxdiffusion_hint = (
            ""
            if maxdiffusion_mot_config_available()
            else " The MoT and LTX configs register only when MaxDiffusion is importable; on Linux, install it "
            "with `uv sync --extra maxdiffusion`."
        )
        raise ValueError(f"Config '{config_name}' not found.{closest_str}{maxdiffusion_hint}")

    if transform_before_validation is not None:
        config = transform_before_validation(config)
    training_utils.validate_config_gcs_regions(config)
    return config
