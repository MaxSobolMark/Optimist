"""WorldEngine bimanual-YAM LeRobot data config factory.

WorldEngine (TRI) is the bimanual YAM embodiment of MolmoAct2-BimanualYAM: a flat 14D joint state/action and a top
camera with two wrist cameras. `scripts/convert_worldengine_to_lerobot.py` merges its per-task datasets into one
30 fps LeRobot v3.0 dataset with per-camera videos named like MolmoYAM's, so this factory routes it through the
molmo_yam loader and the YAM unified-space mappings apply. Every episode carries its task's single prompt.

The arms' spacing is published only as a measurement in the dataset's setup figure
(https://web-realworld-dataset-benchmark.github.io/#setup). By default the YAM bimanual model's 0.62 m spacing
stands in for it and the placement counts as an estimate, so training refuses models that read it.
`arm_placement="audited"` places the right arm at the figure's spacing (`AUDITED_RIGHT_BASE_SPACING_M`) and leaves out
the episodes the inter-arm geometry audit cannot place: those recorded on another robot, whose spacing is unknown, and
the sessions whose joint zero offsets make forward kinematics unreliable.
"""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import override

from optimist_core import model_data_spec as _model_data_spec
import optimist_core.image_view_config as image_view_config
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.data_config import DataConfig
from optimist_data.data_config import resolve_image_view_offsets
from optimist_data.data_configs import shared
from optimist_data.data_configs.lerobot_base import DiscoverableLeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.worldengine_lerobot_dataset as _worldengine_dataset

WORLDENGINE_REPO_ID = "worldengine"

# The distance (m) between the right and left YAM base links that the rig's arms are placed at, with the arms parallel.
# The dataset's setup figure (https://web-realworld-dataset-benchmark.github.io/#setup) labels 77 cm between the two
# arms, which sit symmetrically in a 117 cm frame, 20 cm from each post.
AUDITED_RIGHT_BASE_SPACING_M = 0.77

# The spacing (m) that stands in when the setup figure's is not selected: the YAM bimanual model's, which is the
# loader's default rig of every YAM dataset that sets no rig of its own (`yam_kinematics.DEFAULT_EEF_CALIBRATION`).
# MolmoYAM's own rig is closer, so WorldEngine, which loads through the same class, names this one explicitly.
ESTIMATED_RIGHT_BASE_SPACING_M = 0.62


@dataclasses.dataclass(frozen=True)
class WorldEngineLeRobotDataConfig(DiscoverableLeRobotDataConfig):
    """LeRobot v3.0 pipeline for the converted WorldEngine dataset (per-camera videos, BC or RL).

    Routes through ``MolmoYamLeRobotDataset`` (``lerobot_dataset_class="molmo_yam"``). Forward kinematics uses the
    YAM bimanual model's rig: WorldEngine's grippers are the linear YAM grippers with the default on-axis grasp point,
    but its arm-base spacing is only given by the dataset's setup figure, so `ESTIMATED_RIGHT_BASE_SPACING_M` stands in
    for it by default (`TrainConfig` rejects models that read where the arms are relative to each other, such as the
    relative gripper pose). With `arm_placement="audited"` the rig's arms sit `AUDITED_RIGHT_BASE_SPACING_M` apart
    instead and `arm_geometry_table_path`'s table leaves out the episodes whose geometry it cannot place, which lifts
    that refusal.
    """

    dataset_kind = "worldengine"
    repo_id: str = WORLDENGINE_REPO_ID

    # Where the rig's arm spacing comes from. The three fields below are left out of the dataset cache key at their
    # defaults, so configs that do not select them keep their cached datasets.
    arm_placement: lerobot_rl_dataset.ArmPlacement = dataclasses.field(
        default="estimated", metadata={"dataset_cache_key": "omit_if_default"}
    )
    # With "audited": the audit's per-episode table (`worldengine_r2_table_r2c.parquet`), read when the datasets are
    # resolved, and the numbering of the dataset it is matched with. Required then, since without it the sessions with
    # unreliable forward kinematics would be kept.
    arm_geometry_table_path: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    arm_geometry_table_version: _worldengine_dataset.ArmGeometryTableVersion = dataclasses.field(
        default="v1", metadata={"dataset_cache_key": "omit_if_default"}
    )

    image_size: int = 224
    max_num_demos: int | None = None

    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    # Drop the `prediction_video` view for consumers that read only `observation_video`: value-only
    # validation, and action experts that never attend the future-frame stream.
    drop_prediction_video_views: bool = False

    # Project the raw 14D joint state/action to the 16D bimanual EEF layout via YAM forward kinematics
    # before any unified mapping. Required for the EEF unified-space (cotraining) path.
    apply_forward_kinematics: bool = False

    # Keep the action chunks in raw joints while forward kinematics projects the state (see
    # `MolmoYamLeRobotDataset`); requires `apply_forward_kinematics`.
    joint_space_actions: bool = dataclasses.field(
        default=False, metadata={"dataset_cache_key": "omit_if_default", "factory_identity": "omit_if_default"}
    )

    rl_mode: bool = False
    discount: float = 0.99
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    # The converter drops each episode's reset tail, so episodes end at the end of the demonstration.
    terminal_offset_seconds: float = 0.0

    text_embeddings_dir: str | None = None
    text_embedding_manifest: str = "prompts.json"

    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None

    def __post_init__(self) -> None:
        """Validate that an audited placement can be applied to the episodes it is valid for."""
        super().__post_init__()
        if self.arm_placement == "audited":
            if not self.apply_forward_kinematics:
                raise ValueError("arm_placement='audited' places the arms of the forward-kinematics projection.")
            if self.arm_geometry_table_path is None:
                raise ValueError(
                    "arm_placement='audited' needs arm_geometry_table_path: without the audit's table the episodes "
                    "of unknown geometry could not be left out."
                )
        elif self.arm_geometry_table_path is not None:
            raise ValueError("arm_geometry_table_path only applies with arm_placement='audited'.")

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or the converted WorldEngine dataset at discover_root by split.

        An audited placement leaves out the episodes of unknown geometry, which reads the audit's table.
        """
        if self.datasets:
            specs = tuple(self.datasets)
        else:
            assert self.discover_root is not None
            from optimist_data.molmo_yam_lerobot_dataset import discover_molmo_yam_specs

            specs = discover_molmo_yam_specs(
                self.discover_root, split=self.discover_split, composite_videos=False, name=self.repo_id
            )
        if self.arm_placement != "audited":
            return specs
        assert self.arm_geometry_table_path is not None
        return tuple(
            _worldengine_dataset.without_unknown_geometry_episodes(
                spec, self.arm_geometry_table_path, self.arm_geometry_table_version
            )
            for spec in specs
        )

    def has_estimated_arm_placement(self) -> bool:
        """Unless audited, the YAM bimanual model's arm spacing stands in for WorldEngine's setup-figure spacing."""
        return self.arm_placement != "audited"

    def _right_base_spacing_m(self) -> float | None:
        """The right arm's distance from the left one that the forward kinematics places it at, or None without them."""
        if self.arm_placement == "audited":
            return AUDITED_RIGHT_BASE_SPACING_M
        return ESTIMATED_RIGHT_BASE_SPACING_M if self.apply_forward_kinematics else None

    def _effective_image_views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Image views actually decoded and forwarded through the repack."""
        if not self.drop_prediction_video_views:
            return self.image_views
        return tuple(view_config for view_config in self.image_views if view_config.output_key != "prediction_video")

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the WorldEngine LeRobot DataConfig (via the molmo_yam loader) for the BC or RL path."""
        effective_image_views = resolve_image_view_offsets(self._effective_image_views(), model_config)
        if self.rl_mode:
            repack_mapping: dict = shared.rl_transition_repack_mapping(include_fps=True)
        else:
            repack_mapping = {"state": "observation/state", "actions": "actions", "prompt": "prompt", "fps": "fps"}
        if self.image_views:
            repack_mapping.update(shared.image_view_repack_entries(effective_image_views))
        else:
            repack_mapping.update(shared.positional_camera_repack_entries(include_next=self.rl_mode))
        repack_transform = _transforms.Group(inputs=[_transforms.RepackTransform(repack_mapping)])

        data_transform_inputs: list[_transforms.DataTransformFn] = []
        if self.text_embeddings_dir is not None:
            data_transform_inputs.extend(
                shared.prompt_text_embedding_inputs(self.text_embeddings_dir, self.text_embedding_manifest)
            )
        data_transforms = _transforms.Group(inputs=data_transform_inputs)

        model_transform_inputs: list[_transforms.DataTransformFn] = []
        if not self.image_views:
            model_transform_inputs.append(_transforms.ResizeImages(self.image_size, self.image_size))
        model_transforms = _transforms.Group(inputs=model_transform_inputs)

        asset_id = self.resolve_asset_id()
        norm_stats = self.load_norm_stats_or_none(assets_dirs, asset_id, load_norm_stats=load_norm_stats)

        return DataConfig(
            repo_id=self.repo_id,
            asset_id=asset_id,
            norm_stats=norm_stats,
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            use_quantile_norm=False,
            rl_mode=self.rl_mode,
            discount=self.discount,
            reward_scale=self.reward_scale,
            reward_bias=self.reward_bias,
            lerobot_dataset_class="molmo_yam",
            lerobot_datasets=self.resolve_datasets(),
            image_views=effective_image_views,
            policy_input_image_views=self.resolve_policy_input_image_views(effective_image_views),
            max_num_demos=self.max_num_demos,
            unified_action_space_mapping=self.unified_action_space_mapping,
            unified_state_mapping=self.unified_state_mapping,
            molmo_yam_apply_forward_kinematics=self.apply_forward_kinematics,
            molmo_yam_joint_space_actions=self.joint_space_actions,
            molmo_yam_right_base_spacing_m=self._right_base_spacing_m(),
            molmo_yam_terminal_offset_seconds=self.terminal_offset_seconds,
            target_image_size=(self.image_size, self.image_size),
            skip_subtask_instructions=self.skip_subtask_instructions,
            keep_subtask_instructions=self.keep_subtask_instructions,
            static_clip_filter=self.static_clip_filter,
        )
