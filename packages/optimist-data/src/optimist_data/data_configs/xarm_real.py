"""xarm_real data config factory (LeRobot loader).

Routes the bimanual xarm_real dataset through `XarmRealLeRobotDataset` into the unified
bimanual 16D-state / 20D-action space, with the composite `observation_video` /
`prediction_video` views the joint video model consumes. Mirrors the RoboCOIN LeRobot
path; xarm_real has no reward column, so MC-returns come from a synthesized +1 terminal reward
per episode (every demonstration treated as a successful reach).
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


@dataclasses.dataclass(frozen=True)
class XarmRealLeRobotDataConfig(DiscoverableLeRobotDataConfig):
    """LeRobot-format config for the bimanual xarm_real dataset.

    Discovery walks `<discover_root>` for `meta/info.json` (the root may itself be one dataset
    or a parent of several). Cameras `base` / `left_wrist` / `right_wrist` map to positional
    slots cam_0/1/2, composited into `observation_video` / `prediction_video` when `image_views`
    are set (the video-prediction path).
    """

    dataset_kind = "xarm_real"
    repo_id: str = "xarm_real"

    image_size: int = 224

    discount: float = 0.99
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None
    # xarm_real is recorded at 60 fps; set to deliver action windows at a model's training rate.
    action_fps: float | None = None

    # Chunk-wise delta actions: convert absolute actions to deltas relative to the current state.
    # Required to match a zero-shot world model trained on robot-relative (delta) action conditioning.
    use_chunk_wise_delta: bool = False
    action_space_spec: state_action_spaces.StateActionSpaceSpec | None = None
    state_space_spec: state_action_spaces.StateActionSpaceSpec = state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC

    # Action/state dims to leave out of z-score normalization (e.g. grippers kept in canonical [0,1]).
    skip_norm_mask: dict[str, tuple[int, ...]] | None = None

    # Clip z-scored values to bound outliers, matching the agibot/robocoin training preprocessing.
    # Important for OOD validation: xarm normalized with the joint (agibot+robocoin) stats can land
    # far outside the ±5 range the model trained on; without this the model sees extreme inputs.
    clip_normalized_bounds: dict[str, tuple[float, float]] = dataclasses.field(
        default_factory=lambda: {
            "state": (-5.0, 5.0),
            "actions": (-5.0, 5.0),
            "next_state": (-5.0, 5.0),
            "next_actions": (-5.0, 5.0),
        }
    )

    # Text-embedding lookup. Directory of per-prompt `.npy` + manifest.
    text_embeddings_dir: str | None = None
    text_embedding_manifest: str = "prompts.json"

    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()
    # Drop the `prediction_video` view (decode + repack) — value-only validation reads only
    # `observation_video` and never the (large) future-frame target.
    drop_prediction_video_views: bool = False

    max_num_demos: int | None = None

    def __post_init__(self) -> None:
        """Validate that action_space_spec is set whenever chunk-wise delta actions are enabled."""
        super().__post_init__()
        if self.use_chunk_wise_delta and self.action_space_spec is None:
            raise ValueError("use_chunk_wise_delta=True requires action_space_spec to be set.")

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or discover xarm_real datasets under discover_root by split."""
        if self.datasets:
            return self.datasets
        assert self.discover_root is not None
        from optimist_data.xarm_real_lerobot_dataset import discover_xarm_real_specs

        return discover_xarm_real_specs(self.discover_root, split=self.discover_split)

    def _effective_image_views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Return the image views, dropping the prediction_video view when drop_prediction_video_views is set."""
        if not self.drop_prediction_video_views:
            return self.image_views
        return tuple(view for view in self.image_views if view.output_key != "prediction_video")

    def _base_repack_mapping(self) -> dict:
        """Build the base repack mapping with composite image-view keys when set, else positional camera keys."""
        mapping: dict = shared.rl_transition_repack_mapping(include_fps=True)
        if self.image_views:
            mapping.update(shared.image_view_repack_entries(self._effective_image_views()))
        else:
            # Cameras are positional: cam_0 = base, cam_1 = left wrist, cam_2 = right wrist.
            mapping.update(shared.positional_camera_repack_entries())
        return mapping

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the unified-bimanual xarm_real LeRobot DataConfig, optionally with chunk-wise delta actions."""
        repack_transform = _transforms.Group(inputs=[_transforms.RepackTransform(self._base_repack_mapping())])

        data_transform_inputs: list[_transforms.DataTransformFn] = []
        # Convert absolute actions to chunk-wise deltas BEFORE normalization, matching how the
        # zero-shot world model was trained.
        if self.use_chunk_wise_delta:
            assert self.action_space_spec is not None  # Validated in __post_init__
            data_transform_inputs.append(
                _transforms.ChunkWiseDeltaActions(
                    action_space=self.action_space_spec,
                    state_space=self.state_space_spec,
                )
            )
        if self.text_embeddings_dir is not None:
            data_transform_inputs.extend(
                shared.prompt_text_embedding_inputs(self.text_embeddings_dir, self.text_embedding_manifest)
            )
        data_transforms = _transforms.Group(inputs=data_transform_inputs)

        # With `image_views`, the composite videos are already at the model's pixel size and there
        # is no `image` key to resize, so ResizeImages would KeyError. Skip it on that path.
        model_transform_inputs: list[_transforms.DataTransformFn] = []
        if not self.image_views:
            model_transform_inputs.append(_transforms.ResizeImages(self.image_size, self.image_size))
        model_transforms = _transforms.Group(inputs=model_transform_inputs)

        asset_id = self.resolve_asset_id()
        norm_stats = self.load_norm_stats_or_none(
            assets_dirs, asset_id, load_norm_stats=load_norm_stats, use_chunk_wise_delta=self.use_chunk_wise_delta
        )
        effective_image_views = resolve_image_view_offsets(self._effective_image_views(), model_config)

        return DataConfig(
            repo_id=self.repo_id,
            asset_id=asset_id,
            norm_stats=norm_stats,
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            use_quantile_norm=False,
            rl_mode=True,
            discount=self.discount,
            reward_scale=self.reward_scale,
            reward_bias=self.reward_bias,
            lerobot_dataset_class="xarm",
            lerobot_datasets=self.resolve_datasets(),
            clip_normalized_bounds=self.clip_normalized_bounds,
            image_views=effective_image_views,
            policy_input_image_views=self.resolve_policy_input_image_views(effective_image_views),
            max_num_demos=self.max_num_demos,
            unified_action_space_mapping=self.unified_action_space_mapping,
            unified_state_mapping=self.unified_state_mapping,
            action_fps=self.action_fps,
            use_chunk_wise_delta=self.use_chunk_wise_delta,
            action_space_spec=self.action_space_spec,
            state_space_spec=self.state_space_spec,
            skip_norm_mask=self.skip_norm_mask,
            target_image_size=(self.image_size, self.image_size),
        )
