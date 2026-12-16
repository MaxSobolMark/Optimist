"""DROID data config factory (LeRobot loader) for our converted copy of Cosmos3-DROID's success split.

Routes `droid_single` (`droid_lerobot_dataset`) through `DroidLeRobotDataset`. Everything but discovery, the mappings,
the loader and the hazards it reports is RoboMIND 2.0's config. Not the legacy `LeRobotDROIDDataConfig` (`droid.py`),
which serves pi0 policies on DROID's own LeRobot release.

The one arm fills the unified right slot (`SINGLE_ARM_EEF_QUAT_*` mappings); the left arm is absent, so training needs a
model that zeroes absent arms (`mask_absent_arms`). Image views name `CAMERA_LAYOUT`: the per-episode head camera (the
exterior camera that shows the gripper more), no left wrist camera, and the wrist camera in the right wrist slot.
"""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import override

from optimist_core import model_data_spec as _model_data_spec
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.data_config import DataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# The composite's camera slots: the chosen exterior camera, no left wrist camera, then the wrist camera.
CAMERA_LAYOUT: tuple[str, str, str] = ("head", image_view_config.ABSENT_CAMERA, "wrist")


@dataclasses.dataclass(frozen=True)
class DroidSingleArmLeRobotDataConfig(RoboMind2LeRobotDataConfig):
    """LeRobot-format config for the converted DROID copy at `discover_root`. `setups` and `instructions_corrected`
    are RoboMIND 2.0's and have no meaning here."""

    dataset_kind = "droid"
    repo_id: str = "droid"
    setups: tuple[str, ...] = ()
    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = (
        state_action_spaces.SINGLE_ARM_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D
    )
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = (
        state_action_spaces.SINGLE_ARM_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D
    )

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or the copy at discover_root as one spec per control-rate bin."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("DroidSingleArmLeRobotDataConfig needs datasets or discover_root")
        from optimist_data.droid_lerobot_dataset import discover_droid_specs

        return discover_droid_specs(self.discover_root, split=self.discover_split)

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """RoboMIND 2.0's DataConfig, after checking that every image view names `CAMERA_LAYOUT`, with the per-part
        pose columns the loader reads in place of `observation.state` and `action`."""
        from optimist_data.droid_lerobot_dataset import ACTION_COLUMNS
        from optimist_data.droid_lerobot_dataset import STATE_COLUMNS

        for view in self.image_views:
            if view.camera_layout != CAMERA_LAYOUT:
                raise ValueError(f"DROID image views must name {CAMERA_LAYOUT}, got {view.camera_layout}.")
        data_config = super().create(assets_dirs, model_config, load_norm_stats=load_norm_stats)
        return dataclasses.replace(
            data_config,
            lerobot_extra_parquet_columns=(*data_config.lerobot_extra_parquet_columns, *STATE_COLUMNS, *ACTION_COLUMNS),
        )

    def commanded_action_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> float:
        # Measured gripper command to finger motion: 135 ms median over 222 switches (94-201 ms across labs).
        del spec
        return 0.080

    def absent_arms(self) -> tuple[str, ...]:
        """The one arm fills the right slot."""
        return ("left",)

    def has_estimated_arm_placement(self) -> bool:
        """One arm: no placement between arms is read."""
        return False

    def has_uncorrected_instructions(self) -> bool:
        """The instructions are DROID's own annotations."""
        return False
