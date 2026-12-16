"""HiFi-UMI-2K data config factory (LeRobot loader).

Routes Simple AI's HiFi-UMI-2K release (two hand-worn grippers; `hifi_umi_lerobot_dataset`) through
`HifiUmiLeRobotDataset` into the unified bimanual 16D-state / 20D-action space. Everything but discovery, the loader and
the hazards it reports is RoboMIND 2.0's config: the loader emits the 16D gripper-pose layout of
`ROBOCOIN_EEF_QUAT_*_SPEC`, so the RoboCOIN mappings apply.

The head rig's camera moves with the operator and its pose is not released, so it never serves as the head view: image
views name `CAMERA_LAYOUT`, whose head slot is `image_view_config.ABSENT_CAMERA`, and training requires a model that
masks absent cameras. Both hands are placed in one recorded frame, and the instructions are the release's
human-verified task texts.
"""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import Literal, override

from optimist_core import model_data_spec as _model_data_spec
import optimist_core.image_view_config as image_view_config
from optimist_data.data_config import DataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# The composite's camera slots for HiFi-UMI-2K image views: no head camera, then each hand's downward fisheye.
CAMERA_LAYOUT: tuple[str, str, str] = (image_view_config.ABSENT_CAMERA, "left_hand_down", "right_hand_down")


@dataclasses.dataclass(frozen=True)
class HifiUmiLeRobotDataConfig(RoboMind2LeRobotDataConfig):
    """LeRobot-format config for HiFi-UMI-2K; discovery reads every part under `discover_root`.

    `setups` and `instructions_corrected` are RoboMIND 2.0's and have no meaning here.
    """

    dataset_kind = "hifi_umi"
    repo_id: str = "hifi_umi"
    setups: tuple[str, ...] = ()
    # The convention of the gripper axes the loader emits (see `hifi_umi_lerobot_dataset.GripperAxes`). Which one
    # agrees with the other datasets is not settled, so the vendor's frame stays the default.
    gripper_axes: Literal["vendor", "toward_wrist_camera"] = dataclasses.field(
        default="vendor", metadata={"dataset_cache_key": "omit_if_default"}
    )

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or one spec per part under discover_root."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("HifiUmiLeRobotDataConfig needs datasets or discover_root")
        from optimist_data.hifi_umi_lerobot_dataset import discover_hifi_umi_specs

        return discover_hifi_umi_specs(self.discover_root, split=self.discover_split)

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """RoboMIND 2.0's DataConfig, with the validity columns the loader's window filter reads."""
        from optimist_data.hifi_umi_lerobot_dataset import VALIDITY_COLUMNS

        for view in self.image_views:
            if view.camera_layout != CAMERA_LAYOUT:
                raise ValueError(f"HiFi-UMI-2K image views must name {CAMERA_LAYOUT}, got {view.camera_layout}.")
        data_config = super().create(assets_dirs, model_config, load_norm_stats=load_norm_stats)
        return dataclasses.replace(
            data_config,
            lerobot_extra_parquet_columns=(*data_config.lerobot_extra_parquet_columns, *VALIDITY_COLUMNS),
            hifi_umi_gripper_axes=self.gripper_axes,
        )

    def has_estimated_arm_placement(self) -> bool:
        """Both hands' poses are recorded in one frame."""
        return False

    def has_uncorrected_instructions(self) -> bool:
        """The task texts are the release's own, verified by people."""
        return False
