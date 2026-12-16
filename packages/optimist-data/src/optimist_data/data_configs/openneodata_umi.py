"""OpenNeoData two-hand UMI data config factory (LeRobot loader).

Routes the copied two-hand UMI part of NeoteAI's OpenNeoData (handheld grippers with one wrist camera each;
`openneodata_umi_lerobot_dataset`) through `OpenNeoDataUmiLeRobotDataset`. Everything but discovery, the loader and the
hazards it reports is RoboMIND 2.0's config.

There is no head camera, so image views name `CAMERA_LAYOUT`, whose head slot is `image_view_config.ABSENT_CAMERA`,
and training requires a model that masks absent cameras. Each hand's pose is relative to its own starting pose, so the
loader's poses are NaN and only the gripper openings are given: the config reports that it keeps windows without
actions, and training refuses models that read actions, values or state on it. It is for video training only. The task
texts are the release's own.
"""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import override

from optimist_core import model_data_spec as _model_data_spec
import optimist_core.image_view_config as image_view_config
from optimist_data.data_config import DataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# The composite's camera slots for OpenNeoData UMI image views: no head camera, then each hand's wrist camera.
CAMERA_LAYOUT: tuple[str, str, str] = (image_view_config.ABSENT_CAMERA, "left_wrist_view", "right_wrist_view")


@dataclasses.dataclass(frozen=True)
class OpenNeoDataUmiLeRobotDataConfig(RoboMind2LeRobotDataConfig):
    """LeRobot-format config for OpenNeoData's two-hand UMI part; discovery reads the copy at `discover_root`.

    `setups` and `instructions_corrected` are RoboMIND 2.0's and have no meaning here.
    """

    dataset_kind = "openneodata_umi"
    repo_id: str = "openneodata_umi"
    setups: tuple[str, ...] = ()

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or the copy at discover_root."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("OpenNeoDataUmiLeRobotDataConfig needs datasets or discover_root")
        from optimist_data.openneodata_umi_lerobot_dataset import discover_openneodata_umi_specs

        return discover_openneodata_umi_specs(self.discover_root, split=self.discover_split)

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """RoboMIND 2.0's DataConfig, after checking that every image view names `CAMERA_LAYOUT`."""
        for view in self.image_views:
            if view.camera_layout != CAMERA_LAYOUT:
                raise ValueError(f"OpenNeoData UMI image views must name {CAMERA_LAYOUT}, got {view.camera_layout}.")
        return super().create(assets_dirs, model_config, load_norm_stats=load_norm_stats)

    def has_estimated_arm_placement(self) -> bool:
        """No arm poses are read, so nothing is placed."""
        return False

    def has_uncorrected_instructions(self) -> bool:
        """The task texts are the release's own."""
        return False

    def keeps_windows_without_actions(self) -> bool:
        """Every window is kept without arm poses: each hand's pose has no known frame."""
        return True
