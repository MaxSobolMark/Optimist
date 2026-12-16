"""Hy-Embodied data config factory (LeRobot loader).

Routes the converted Hy-Embodied-0.5-VLA-Data (two hand-held fingertip grippers tracked by motion capture and a fixed
top camera; `hy_embodied_lerobot_dataset`) through `HyEmbodiedLeRobotDataset` into the unified bimanual 16D-state /
20D-action space. Everything but discovery, the loader and the hazards it reports is RoboMIND 2.0's config: the loader
emits the 16D gripper-pose layout of `ROBOCOIN_EEF_QUAT_*_SPEC`, so the RoboCOIN mappings apply, with cameras
`CAMERA_LAYOUT`.

Both grippers are placed in one recorded frame. Prompts are the per-frame task labels, English translations of the
release's Chinese labels written into the converted tables' `meta/tasks.jsonl` (the originals are kept in
`meta/tasks_source.jsonl`).
"""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import override

from optimist_core import model_data_spec as _model_data_spec
from optimist_data.data_config import DataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# The composite's camera slots for Hy-Embodied image views: the top camera, then the left and right grippers' cameras.
CAMERA_LAYOUT: tuple[str, str, str] = ("cam_high", "cam_left_wrist", "cam_right_wrist")


@dataclasses.dataclass(frozen=True)
class HyEmbodiedLeRobotDataConfig(RoboMind2LeRobotDataConfig):
    """LeRobot-format config for Hy-Embodied; discovery reads the converted tables under `discover_root`.

    `setups` and `instructions_corrected` are RoboMIND 2.0's and have no meaning here.
    """

    dataset_kind = "hy_embodied"
    repo_id: str = "hy_embodied"
    setups: tuple[str, ...] = ()

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or discover the converted tables under discover_root."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("HyEmbodiedLeRobotDataConfig needs datasets or discover_root")
        from optimist_data.hy_embodied_lerobot_dataset import discover_hy_embodied_specs

        return discover_hy_embodied_specs(self.discover_root, split=self.discover_split)

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """RoboMIND 2.0's DataConfig, with the columns the loader's window filter reads."""
        from optimist_data.hy_embodied_lerobot_dataset import UNREADABLE_FRAME_COLUMN
        from optimist_data.hy_embodied_lerobot_dataset import WINDOW_COLUMNS

        data_config = super().create(assets_dirs, model_config, load_norm_stats=load_norm_stats)
        return dataclasses.replace(
            data_config,
            lerobot_extra_parquet_columns=(
                *data_config.lerobot_extra_parquet_columns,
                *WINDOW_COLUMNS,
                UNREADABLE_FRAME_COLUMN,
            ),
        )

    def has_estimated_arm_placement(self) -> bool:
        """Both grippers' poses are recorded in one motion-capture frame."""
        return False

    def has_uncorrected_instructions(self) -> bool:
        """The prompts are English translations of the release's per-frame labels, written for this dataset."""
        return False
