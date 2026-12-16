"""RoboMIND 2.0 data config factory (LeRobot loader).

Routes the converted RoboMIND 2.0 datasets (AgileX, AgileX mobile, Franka; `scripts/convert_robomind2_to_lerobot.py`)
through `RoboMind2LeRobotDataset` into the unified bimanual 16D-state / 20D-action space. The loader emits the
16D gripper-pose layout of `ROBOCOIN_EEF_QUAT_*_SPEC`, so the RoboCOIN mappings apply. The datasets have no reward
column, so MC-returns come from a synthesized +1 terminal reward per episode.

Franka's arm placement is an estimate (see `robomind2_lerobot_dataset.FRANKA_ARM_BASES`) unless
`franka_arm_placement` is "audited", which accepts that placement as it is: the inter-arm geometry audit's 1.03 m
(+-0.04 m) cannot be told from the loader's 1.0 m, so no arm moves. Some instructions are known to be wrong
(`instructions_corrected`). The config reports both to `TrainConfig`, which rejects models that read cross-arm geometry
on an estimated Franka placement and video training until the instructions are corrected.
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
class RoboMind2LeRobotDataConfig(DiscoverableLeRobotDataConfig):
    """LeRobot-format config for RoboMIND 2.0.

    Discovery walks `<discover_root>/<setup>/` for the converted datasets of `setups`. Cameras are `cam_high_rgb`,
    `cam_left_wrist_rgb` and `cam_right_wrist_rgb`, composited into `observation_video` / `prediction_video` when
    `image_views` are set.
    """

    dataset_kind = "robomind2"
    repo_id: str = "robomind2"
    setups: tuple[str, ...] = ("agilex", "agilex_mobile", "franka")
    # Whether Franka's arm bases, which the loader places 1.0 m apart from the overhead camera, count as an estimate or
    # as accepted ("audited"). The loader places them the same either way; the audit's 1.03 m (+-0.04 m) cannot be
    # told from it. AgileX's placements come from its robot description and do not depend on it. Left out of the
    # dataset cache key at its default, so configs that do not select it keep their cached datasets.
    franka_arm_placement: lerobot_rl_dataset.ArmPlacement = dataclasses.field(
        default="estimated", metadata={"dataset_cache_key": "omit_if_default"}
    )

    image_size: int = 224

    discount: float = 0.99
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = (
        state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D
    )
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = (
        state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D
    )
    # AgileX is stored at 30 fps and Franka at each dataset's own rate (15-31 fps); actions are delivered at this rate.
    action_fps: float | None = 30.0

    # rl_mode emits the RL transition schema with MC returns from a synthesized +1 terminal reward; off, the loader
    # emits one behavior-cloning sample (no `next_*`) and needs only one action horizon of valid frames.
    rl_mode: bool = True

    # Set once every known-wrong instruction is corrected (prompt variants); until then video training is rejected.
    instructions_corrected: bool = False

    # Chunk-wise delta actions: each chunk's absolute actions become deltas from the chunk's current state.
    use_chunk_wise_delta: bool = False
    action_space_spec: state_action_spaces.StateActionSpaceSpec | None = None
    state_space_spec: state_action_spaces.StateActionSpaceSpec = state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC

    # Action/state dims to leave out of z-score normalization (e.g. grippers kept in canonical [0,1]).
    skip_norm_mask: dict[str, tuple[int, ...]] | None = None

    # Clip z-scored values to bound outliers, matching the agibot/robocoin training preprocessing.
    clip_normalized_bounds: dict[str, tuple[float, float]] = dataclasses.field(
        default_factory=lambda: {
            "state": (-5.0, 5.0),
            "actions": (-5.0, 5.0),
            "next_state": (-5.0, 5.0),
            "next_actions": (-5.0, 5.0),
        }
    )

    # Precomputed prompt text embeddings: a directory of per-prompt `.npy` files and their manifest.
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
        if self.franka_arm_placement == "audited" and "franka" not in self.setups:
            raise ValueError(f"franka_arm_placement='audited' needs the 'franka' setup, got setups {self.setups}.")

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or discover the converted datasets of `setups` under discover_root."""
        if self.datasets:
            return self.datasets
        if self.discover_root is None:
            raise ValueError("RoboMind2LeRobotDataConfig needs datasets or discover_root")
        from optimist_data.robomind2_lerobot_dataset import discover_robomind2_specs

        return discover_robomind2_specs(self.discover_root, setups=self.setups, split=self.discover_split)

    def has_estimated_arm_placement(self) -> bool:
        """Whether `setups` include Franka with its arm bases placed from an estimate read off the overhead camera that
        no config has accepted."""
        return "franka" in self.setups and self.franka_arm_placement != "audited"

    def has_uncorrected_instructions(self) -> bool:
        """Whether instructions are uncorrected: about 2.7k episodes in 22 tasks have wrong or garbled ones until prompt
        variants correct them or a step table replaces them."""
        return not self.instructions_corrected

    def _effective_image_views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Return the image views, dropping the prediction_video view when drop_prediction_video_views is set."""
        if not self.drop_prediction_video_views:
            return self.image_views
        return tuple(view for view in self.image_views if view.output_key != "prediction_video")

    def _base_repack_mapping(self) -> dict:
        """Build the base repack mapping with composite image-view keys when set, else positional camera keys."""
        mapping: dict = (
            shared.rl_transition_repack_mapping(include_fps=True)
            if self.rl_mode
            else shared.bc_transition_repack_mapping(include_fps=True)
        )
        if self.image_views:
            mapping.update(shared.image_view_repack_entries(self._effective_image_views()))
        else:
            mapping.update(shared.positional_camera_repack_entries(include_next=self.rl_mode))
        return mapping

    @override
    def commanded_action_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> float:
        # The datasets built on this config have no delay unless their own config overrides this.
        if self.dataset_kind != "robomind2":
            return super().commanded_action_delay_seconds(spec)
        # Measured gripper command to finger motion, median: AgileX 110 ms (47 switches), AgileX mobile 141 ms (28),
        # Franka 283 ms (387 switches at 30 fps, which holds 92% of its hours).
        _, setup, _ = spec.name.split("/")  # Discovery names specs robomind2/<setup>/<dataset>.
        return {"agilex": 0.054, "agilex_mobile": 0.086, "franka": 0.228}[setup]

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the unified-bimanual RoboMIND 2.0 LeRobot DataConfig, optionally with chunk-wise delta actions."""
        repack_transform = _transforms.Group(inputs=[_transforms.RepackTransform(self._base_repack_mapping())])

        data_transform_inputs: list[_transforms.DataTransformFn] = []
        # Taken before normalization: chunk-wise-delta configs load norm stats computed on the deltas.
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
            rl_mode=self.rl_mode,
            discount=self.discount,
            reward_scale=self.reward_scale,
            reward_bias=self.reward_bias,
            lerobot_dataset_class=self.dataset_kind,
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
            static_clip_filter=self.static_clip_filter,
            skip_subtask_instructions=self.skip_subtask_instructions,
            keep_subtask_instructions=self.keep_subtask_instructions,
        )
