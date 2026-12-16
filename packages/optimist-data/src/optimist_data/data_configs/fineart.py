"""FineART data config factory (LeRobot loader).

Routes the converted FineART dataset (Trossen Stationary AI; `scripts/convert_fineart_to_lerobot.py`) through
`FineArtLeRobotDataset` into the unified bimanual 16D-state / 20D-action space. Everything but discovery, the loader
and the hazards it reports is RoboMIND 2.0's config: both loaders project arm joints through robot models into the
16D gripper-pose layout of `ROBOCOIN_EEF_QUAT_*_SPEC`, so the RoboCOIN mappings apply, with cameras `cam_high`,
`cam_left_wrist` and `cam_right_wrist`.

The release records no teleoperation commands: its action is the next measured state, so groups trained on the
commanded action (`commanded_action_groups`) learn the measured next state, without a command's lead. By default the
arms are placed by Menagerie's two-arm Stationary AI scene, which the data does not confirm, so the placement counts
as an estimate and training refuses models that compare the two arms' positions. `arm_placement="audited"` places the
right arm 0.915 m from the left one, where Trossen's own Stationary AI description puts it, and lifts that refusal.
Some tasks hold episodes of other tasks under their title, so the instructions count as uncorrected and training
refuses video models on FineART unless a step table prompts it.
"""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import override

from optimist_core import model_data_spec as _model_data_spec
from optimist_data.data_config import DataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


@dataclasses.dataclass(frozen=True)
class FineArtLeRobotDataConfig(RoboMind2LeRobotDataConfig):
    """LeRobot-format config for FineART; discovery reads the `FineART` dataset under `discover_root`.

    `setups`, `instructions_corrected` and `franka_arm_placement` are RoboMIND 2.0's and have no meaning here.
    """

    dataset_kind = "fineart"
    repo_id: str = "fineart"
    setups: tuple[str, ...] = ()
    # Left out of the dataset cache key at its default, so configs that do not select it keep their cached datasets.
    arm_placement: lerobot_rl_dataset.ArmPlacement = dataclasses.field(
        default="estimated", metadata={"dataset_cache_key": "omit_if_default"}
    )

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or discover the converted dataset under discover_root."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("FineArtLeRobotDataConfig needs datasets or discover_root")
        from optimist_data.fineart_lerobot_dataset import discover_fineart_specs

        return discover_fineart_specs(self.discover_root, split=self.discover_split)

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """RoboMIND 2.0's DataConfig, with the loader's arm placement."""
        data_config = super().create(assets_dirs, model_config, load_norm_stats=load_norm_stats)
        return dataclasses.replace(data_config, fineart_arm_placement=self.arm_placement)

    def has_estimated_arm_placement(self) -> bool:
        """Unless audited, the arm bases come from Menagerie's two-arm scene, which the data does not confirm."""
        return self.arm_placement != "audited"

    def has_uncorrected_instructions(self) -> bool:
        """Some tasks hold episodes of other tasks under their title (80 "Pick & Place Paint Supplies" episodes handle
        seasonings and noodles; 10 "prefit tool cases" episodes are laundry), which the converter's task-wide rewrites
        (`convert_fineart_to_lerobot.INSTRUCTION_REWRITES`) cannot correct."""
        return True
