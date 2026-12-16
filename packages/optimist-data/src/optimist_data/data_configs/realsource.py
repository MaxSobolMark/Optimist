"""RealSource World data config factory (LeRobot loader).

Routes the converted RealSource World datasets (Realman RS-02; `scripts/convert_realsource_to_lerobot.py`) through
`RealSourceLeRobotDataset` into the unified bimanual 16D-state / 20D-action space. Everything but discovery, the loader
and the hazards it reports is RoboMIND 2.0's config: both loaders project arm joints through robot models into the
16D gripper-pose layout of `ROBOCOIN_EEF_QUAT_*_SPEC`, so the RoboCOIN mappings apply, with cameras `cam_high_rgb`,
`cam_left_wrist_rgb` and `cam_right_wrist_rgb`.

The arms are placed by the RS-02 description's mounts. The episodes' camera calibrations put the right arm a median
~15 mm and ~2.6 degrees from there (one cohort of 113 Arrange-the-cups episodes 216 mm and 91 degrees) and disagree
among themselves by 18-28 mm, so until the spacing is measured the placement counts as an estimate and training refuses
models that compare the two arms' positions. The instructions are the task folders' titles, with the garbled and
non-command ones rewritten by the converter.
"""

from collections.abc import Sequence
import dataclasses
from typing import override

from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


@dataclasses.dataclass(frozen=True)
class RealSourceLeRobotDataConfig(RoboMind2LeRobotDataConfig):
    """LeRobot-format config for RealSource World; discovery reads every `RealSource_*` dataset under `discover_root`.

    `setups` and `instructions_corrected` are RoboMIND 2.0's and have no meaning here. Discovery can leave out the
    episodes of chosen recording units by their camera serials (`episode_unit_table_path`, `excluded_camera_serials`).
    """

    dataset_kind = "realsource"
    repo_id: str = "realsource"
    setups: tuple[str, ...] = ()
    # "audited" accepts the RS-02 description's mounts, which the loader applies either way, as the placement of the
    # arms: the interarm audit found no unit's images contradicting them, and the cameras' own calibrations differ from
    # them by ~15 mm and ~2.6 degrees. Left out of the dataset cache key at its default.
    arm_placement: lerobot_rl_dataset.ArmPlacement = dataclasses.field(
        default="estimated", metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Parquet table (local or `gs://`) with one row per episode and the columns `dataset`, `episode_index` and `unit`,
    # where `unit` joins the serials of the recording unit's cameras. Discovery leaves out the episodes whose unit holds
    # any of `excluded_camera_serials`, and raises if the table misses a discovered dataset or episode or if no unit
    # holds a serial. Read only when specs are resolved, never on construction. `None` leaves out nothing. Not
    # combinable with explicit `datasets`. Left out of the dataset cache key at its default.
    episode_unit_table_path: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    excluded_camera_serials: tuple[str, ...] = dataclasses.field(
        default=(), metadata={"dataset_cache_key": "omit_if_default"}
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.excluded_camera_serials and self.episode_unit_table_path is None:
            raise ValueError("excluded_camera_serials needs episode_unit_table_path.")
        if self.episode_unit_table_path is not None:
            if not self.excluded_camera_serials:
                raise ValueError("episode_unit_table_path needs at least one of excluded_camera_serials.")
            if self.datasets:
                raise ValueError("episode_unit_table_path applies to discovered datasets, not explicit `datasets`.")

    @override
    def commanded_action_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> float:
        # Measured gripper command to finger motion: 763 ms median over 40 switches.
        del spec
        return 0.708

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or discover the converted datasets under discover_root."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("RealSourceLeRobotDataConfig needs datasets or discover_root")
        from optimist_data.realsource_lerobot_dataset import discover_realsource_specs
        from optimist_data.realsource_lerobot_dataset import read_camera_unit_scans

        unit_scans = (
            None
            if self.episode_unit_table_path is None
            else read_camera_unit_scans(self.episode_unit_table_path, self.excluded_camera_serials)
        )
        return discover_realsource_specs(self.discover_root, split=self.discover_split, unit_scans=unit_scans)

    def has_estimated_arm_placement(self) -> bool:
        """Unless audited, the arm mounts come from the RS-02 description, which the per-episode calibrations do not
        confirm."""
        return self.arm_placement != "audited"

    def has_uncorrected_instructions(self) -> bool:
        """The converter rewrites the garbled and non-command task titles
        (`convert_realsource_to_lerobot.INSTRUCTION_REWRITES`)."""
        return False
