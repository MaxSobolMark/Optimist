"""OpenNeoData single-arm (UR5e and Flexiv Rizon 4s) data config factory (LeRobot loader).

Routes the copied `ur/` and `flexiv/` parts of NeoteAI's OpenNeoData (`openneodata_single_lerobot_dataset`) through
`OpenNeoDataSingleArmLeRobotDataset`. Everything but discovery, the mappings, the loader and the hazards it reports is
RoboMIND 2.0's config.

Each robot has one arm, which fills the unified right slot (`SINGLE_ARM_EEF_QUAT_*` mappings); the left arm is absent,
so training needs a model that zeroes absent arms (`mask_absent_arms`). Image views name `CAMERA_LAYOUT`: the fixed
third-person camera in the head slot, no left wrist camera, and the arm's wrist camera in the right wrist slot.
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

# The composite's camera slots: the third-person camera, no left wrist camera, then the arm's wrist camera.
CAMERA_LAYOUT: tuple[str, str, str] = ("third_view", image_view_config.ABSENT_CAMERA, "left_wrist_view")


@dataclasses.dataclass(frozen=True)
class OpenNeoDataSingleArmLeRobotDataConfig(RoboMind2LeRobotDataConfig):
    """LeRobot-format config for OpenNeoData's single-arm parts; discovery reads `discover_root/<robot>` for each of
    `robots`. `setups` and `instructions_corrected` are RoboMIND 2.0's and have no meaning here."""

    dataset_kind = "openneodata_single"
    repo_id: str = "openneodata_single"
    setups: tuple[str, ...] = ()
    robots: tuple[str, ...] = ("ur", "flexiv")
    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = (
        state_action_spaces.SINGLE_ARM_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D
    )
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = (
        state_action_spaces.SINGLE_ARM_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D
    )

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or one spec per robot folder under discover_root."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("OpenNeoDataSingleArmLeRobotDataConfig needs datasets or discover_root")
        from optimist_data.openneodata_single_lerobot_dataset import discover_openneodata_single_specs

        return discover_openneodata_single_specs(self.discover_root, robots=self.robots, split=self.discover_split)

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """RoboMIND 2.0's DataConfig, after checking that every image view names `CAMERA_LAYOUT`, with the tool-pose
        columns the loader reads in place of `observation.state` and `action`."""
        from optimist_data.openneodata_single_lerobot_dataset import ACTION_COLUMN
        from optimist_data.openneodata_single_lerobot_dataset import STATE_COLUMN

        for view in self.image_views:
            if view.camera_layout != CAMERA_LAYOUT:
                raise ValueError(
                    f"OpenNeoData single-arm image views must name {CAMERA_LAYOUT}, got {view.camera_layout}."
                )
        data_config = super().create(assets_dirs, model_config, load_norm_stats=load_norm_stats)
        return dataclasses.replace(
            data_config,
            lerobot_extra_parquet_columns=(*data_config.lerobot_extra_parquet_columns, STATE_COLUMN, ACTION_COLUMN),
        )

    def commanded_action_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> float:
        # Measured gripper command to finger motion, median: UR5e 165 ms (31 switches), Flexiv 497 ms (44).
        return {"openneodata_ur": 0.109, "openneodata_flexiv": 0.441}[spec.name]

    def absent_arms(self) -> tuple[str, ...]:
        """The one arm fills the right slot."""
        return ("left",)

    def has_estimated_arm_placement(self) -> bool:
        """One arm: no placement between arms is read."""
        return False

    def has_uncorrected_instructions(self) -> bool:
        """The task texts are the release's own."""
        return False
