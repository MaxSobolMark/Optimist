"""Human-1M data config factory (LeRobot loader).

Routes the copied slice of NVIDIA's Human-1M (people at a studio workbench filmed from the head and both wrists;
`human_1m_lerobot_dataset`) through `Human1mLeRobotDataset`. Everything but discovery, the loader and the hazards it
reports is RoboMIND 2.0's config, with cameras `CAMERA_LAYOUT`.

There is no robot, so the loader's state and actions are NaN: the config reports that it keeps windows without
actions, and training refuses models that read actions, values or state on it. It is for video training only. The
episode descriptions and the timed steps are the release's own annotations.
"""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import override

from optimist_core import model_data_spec as _model_data_spec
from optimist_data.data_config import DataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# The composite's camera slots for Human-1M image views: the head camera's left image, then the left and right wrists.
CAMERA_LAYOUT: tuple[str, str, str] = ("main", "wrist_left", "wrist_right")


@dataclasses.dataclass(frozen=True)
class Human1mLeRobotDataConfig(RoboMind2LeRobotDataConfig):
    """LeRobot-format config for Human-1M; discovery reads the shards under `discover_root`.

    `setups` and `instructions_corrected` are RoboMIND 2.0's and have no meaning here.
    """

    dataset_kind = "human_1m"
    repo_id: str = "human_1m"
    setups: tuple[str, ...] = ()

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or discover the shards under discover_root."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("Human1mLeRobotDataConfig needs datasets or discover_root")
        from optimist_data.human_1m_lerobot_dataset import discover_human_1m_specs

        return discover_human_1m_specs(self.discover_root, split=self.discover_split)

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """RoboMIND 2.0's DataConfig, with the head-camera pose columns the loader reads."""
        from optimist_data.human_1m_lerobot_dataset import HEAD_POSE_COLUMNS

        data_config = super().create(assets_dirs, model_config, load_norm_stats=load_norm_stats)
        return dataclasses.replace(
            data_config,
            lerobot_extra_parquet_columns=(*data_config.lerobot_extra_parquet_columns, *HEAD_POSE_COLUMNS),
        )

    def has_estimated_arm_placement(self) -> bool:
        """There are no arms to place."""
        return False

    def has_uncorrected_instructions(self) -> bool:
        """The episode descriptions and timed steps are the release's own, reviewed annotations."""
        return False

    def keeps_windows_without_actions(self) -> bool:
        """Every window is kept without actions: people's hands are not read as grippers."""
        return True
