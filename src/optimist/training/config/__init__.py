"""Training configuration package.

Configs are registered by name; use `get_config(name)` for programmatic lookup or
`cli()` for tyro-based command-line selection with field overrides.
"""

import tyro

from optimist.training.config.data_config_utils import with_discover_split
from optimist.training.config.delta import override
from optimist.training.config.registry import _CONFIGS
from optimist.training.config.registry import _CONFIGS_DICT
from optimist.training.config.registry import cli
from optimist.training.config.registry import get_config
from optimist.training.config.train_config import TrainConfig
import optimist.training.utils as training_utils
from optimist_data.data_config import AssetsConfig
from optimist_data.data_config import DataConfig
from optimist_data.data_config import DataConfigFactory
from optimist_data.data_config import FakeDataConfig
from optimist_data.data_config import Filter
from optimist_data.data_config import GroupFactory
from optimist_data.data_config import ValidationMode
from optimist_data.data_configs.agibot import AgiBotBetaLeRobotDataConfig
from optimist_data.data_configs.agibot import AgiBotWorldLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotSubSpec
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
from optimist_data.rolling_fragments.mix import RollingFragmentDatasetBalance
from optimist_data.rolling_fragments.mix import RollingFragmentUpsampling
from optimist_data.rolling_fragments.mix import validate_rolling_fragment_frame_contract

__all__ = [
    "_CONFIGS",
    "_CONFIGS_DICT",
    "AgiBotBetaLeRobotDataConfig",
    "AgiBotWorldLeRobotDataConfig",
    "AssetsConfig",
    "DataConfig",
    "DataConfigFactory",
    "FakeDataConfig",
    "Filter",
    "GroupFactory",
    "JointLeRobotDataConfig",
    "JointLeRobotSubSpec",
    "RoboCoinLeRobotDataConfig",
    "RollingFragmentDatasetBalance",
    "RollingFragmentUpsampling",
    "TrainConfig",
    "ValidationMode",
    "cli",
    "get_config",
    "override",
    "training_utils",
    "tyro",
    "validate_rolling_fragment_frame_contract",
    "with_discover_split",
]
