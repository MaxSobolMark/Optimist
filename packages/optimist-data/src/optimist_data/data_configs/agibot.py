"""AgiBot World and AgiBot Beta LeRobot data config factories."""

from collections.abc import Sequence
import dataclasses
import os
import pathlib
from typing import Self, override

from optimist_core import model_data_spec as _model_data_spec
import optimist_core.image_view_config as image_view_config
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.agibot_beta_lerobot_dataset as _agibot_beta_lerobot_dataset
import optimist_data.agibot_world_lerobot_dataset as _agibot_world_lerobot_dataset
from optimist_data.data_config import DataConfig
from optimist_data.data_config import resolve_image_view_offsets
from optimist_data.data_configs import shared
from optimist_data.data_configs.lerobot_base import DiscoverableLeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


@dataclasses.dataclass(frozen=True)
class AgiBotWorldLeRobotDataConfig(DiscoverableLeRobotDataConfig):
    """LeRobot-format pipeline for AgiBot World 2026.

    Routes through `lerobot_rl_dataset.BaseLeRobotRlDataset` via
    `lerobot_dataset_class="agibot_world"`. `AgiBotWorldLeRobotDataset` projects
    each leaf into a canonical 16D arms-only state and 22D action; `include_waist`
    appends the 5D torso to produce a 21D state and 27D action. Configured image
    views can read composite videos produced by `scripts/encode_composite_videos.py`.
    """

    dataset_kind = "agibot_world"
    repo_id: str = "agibot_world"

    paradigms: tuple[str, ...] = ("ImitationLearning", "RichInteraction")
    # ReinforcementLearning trajectory types kept when `paradigms` includes it (see
    # `agibot_world_lerobot_dataset.RL_TRAJECTORY_TYPES`); by default only those the release documents as human
    # teleoperation (`RL_DEMONSTRATION_TRAJECTORY_TYPES`).
    rl_trajectory_types: tuple[str, ...] = _agibot_world_lerobot_dataset.RL_DEMONSTRATION_TRAJECTORY_TYPES
    task_id_filter: tuple[str, ...] | None = None

    # Task IDs to hold out entirely from training (mirrors RoboCOIN's `val_only_repos`).
    # `None` defers to `AGIBOT_VAL_ONLY_TASK_IDS` in the dataset module.
    val_only_task_ids: frozenset[str] | None = None

    # These validation modes apply only to datasets discovered from `discover_root`;
    # explicitly supplied `datasets` are returned unchanged.
    # When True with `discover_split="val"`, restricts the validation pool to
    # held-out tasks (those in `val_only_task_ids` / `AGIBOT_VAL_ONLY_TASK_IDS`).
    # Use when measuring cross-task generalization rather than within-task
    # episode-holdout generalization. Mirrors RoboCOIN's `validate_only_unseen_repos`.
    validate_only_unseen_tasks: bool = False

    # When True with `discover_split="val"`, restricts the validation pool to the
    # trained tasks' held-out episodes by dropping the held-out (`val_only`)
    # tasks. The complement of `validate_only_unseen_tasks`; mirrors RoboCOIN's
    # `validate_only_seen_repos`. Mutually exclusive with `validate_only_unseen_tasks`.
    validate_only_seen_tasks: bool = False

    # Parent directory containing per-paradigm composite trees produced by
    # `scripts/encode_composite_videos.py`; resolution per spec is
    # `<composite_video_root>/<paradigm><composite_paradigm_suffix>/<env>/<task>/<session>/videos`.
    # The 448x544 composites sit in sibling `<paradigm>_composite/` trees (the default suffix); the
    # 192x768 row composites sit in the per-camera tree itself, which an empty suffix resolves when
    # `composite_video_root` is the discovery root.
    composite_video_root: str | None = None
    composite_paradigm_suffix: str = "_composite"

    image_size: int = 224
    max_num_demos: int | None = None

    # rl_mode synthesizes MC returns from the instruction-segment successes and emits the RL
    # transition schema; it also enforces that no sampled transition is truncated. False selects
    # the BC schema, for runs (e.g. video prediction alone) that consume no value target.
    rl_mode: bool = True
    discount: float = 0.99
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    text_embeddings_dir: str | None = None
    text_embedding_manifest: str = "prompts.json"

    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    # Drop the `prediction_video` view for value-only validation, which consumes
    # `observation_video` without the future-frame diffusion target.
    drop_prediction_video_views: bool = False

    action_space_spec: state_action_spaces.StateActionSpaceSpec = state_action_spaces.AGIBOT_ACTION_SPEC
    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None

    # Gather the 5-DoF torso (G2 body_joint1..5) onto the end of the canonical projection (21D state,
    # 27D action). Off drops the torso, giving the 16D state and 22D action.
    include_waist: bool = False

    # Drop start frames whose configured horizon contains mobile-base, torso, or head motion that
    # moves the head camera. Use with a base-free unified action space; `None` keeps every frame.
    camera_motion_filter: _agibot_world_lerobot_dataset.CameraMotionFilter | None = None

    # Exclude starts after an episode's final terminal synthesized from a default-track success,
    # and all starts in episodes with none. Their MC returns are undefined beyond that label.
    drop_frames_without_future_terminal_label: bool = False

    def _effective_image_views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Image views actually decoded and forwarded through the repack."""
        if not self.drop_prediction_video_views:
            return self.image_views
        return tuple(view_config for view_config in self.image_views if view_config.output_key != "prediction_video")

    def __post_init__(self) -> None:
        """Validate the mutually exclusive seen/unseen validation modes."""
        super().__post_init__()
        if self.validate_only_unseen_tasks and self.validate_only_seen_tasks:
            raise ValueError("validate_only_unseen_tasks and validate_only_seen_tasks are mutually exclusive.")
        if self.validate_only_unseen_tasks and self.discover_split != "val":
            raise ValueError(
                "validate_only_unseen_tasks=True requires discover_split='val'; got "
                f"{self.discover_split!r}. Other splits would yield either an empty set (train) "
                "or re-include training episodes of the held-out tasks (all)."
            )
        if self.validate_only_seen_tasks and self.discover_split != "val":
            raise ValueError(
                f"validate_only_seen_tasks=True requires discover_split='val'; got {self.discover_split!r}."
            )

    @override
    def with_full_discovery_scope(self) -> Self:
        if not (self.validate_only_unseen_tasks or self.validate_only_seen_tasks):
            return self
        return dataclasses.replace(self, validate_only_unseen_tasks=False, validate_only_seen_tasks=False)

    @override
    def with_composite_video_root(self, root: str) -> Self:
        return dataclasses.replace(self, composite_video_root=root)

    @override
    def resolve_explicit_dataset(self, repo_id: str, root: str | None) -> lerobot_rl_dataset.LeRobotDatasetSpec:
        if self.composite_video_root is not None:
            raise ValueError(
                "AgiBot World composite paths require paradigm, environment, task, and session names; "
                "use discover_root instead of an explicit repository."
            )
        return super().resolve_explicit_dataset(repo_id, root)

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit datasets or discover the configured seen/unseen task split."""
        if self.datasets:
            return self.datasets
        assert self.discover_root is not None

        # When measuring cross-task generalization, narrow `task_id_filter` to
        # only the held-out tasks so discover walks just those leaves.
        task_id_filter: tuple[str, ...] | None = self.task_id_filter
        if self.validate_only_unseen_tasks:
            held_out_task_ids = (
                self.val_only_task_ids
                if self.val_only_task_ids is not None
                else _agibot_world_lerobot_dataset.AGIBOT_VAL_ONLY_TASK_IDS
            )
            task_id_filter = tuple(sorted(held_out_task_ids))

        return _agibot_world_lerobot_dataset.discover_agibot_specs(
            self.discover_root,
            paradigms=self.paradigms,
            split=self.discover_split,
            task_id_filter=task_id_filter,
            val_only_task_ids=self.val_only_task_ids,
            exclude_val_only_tasks=self.validate_only_seen_tasks,
            composite_root=self.composite_video_root,
            composite_paradigm_suffix=self.composite_paradigm_suffix,
            rl_trajectory_types=self.rl_trajectory_types,
        )

    @override
    def commanded_action_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> float:
        # Measured gripper command to finger motion: 176 ms median over 43 switches.
        del spec
        return 0.120

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the AgiBot World RL data pipeline."""
        effective_image_views = resolve_image_view_offsets(self._effective_image_views(), model_config)
        repack_mapping: dict[str, str | dict[str, str]] = dict(
            shared.rl_transition_repack_mapping(include_fps=True)
            if self.rl_mode
            else shared.bc_transition_repack_mapping(include_fps=True)
        )
        if self.image_views:
            repack_mapping.update(shared.image_view_repack_entries(effective_image_views))
        else:
            # Cameras are positional: cam_0 = top_head, cam_1 = hand_left, cam_2 = hand_right.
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
            lerobot_dataset_class="agibot_world",
            lerobot_datasets=self.resolve_datasets(),
            image_views=effective_image_views,
            policy_input_image_views=self.resolve_policy_input_image_views(effective_image_views),
            max_num_demos=self.max_num_demos,
            action_space_spec=self.action_space_spec,
            unified_action_space_mapping=self.unified_action_space_mapping,
            unified_state_mapping=self.unified_state_mapping,
            target_image_size=(self.image_size, self.image_size),
            agibot_val_only_task_ids=self.val_only_task_ids,
            agibot_include_waist=self.include_waist,
            agibot_camera_motion_filter=self.camera_motion_filter,
            agibot_drop_frames_without_future_terminal_label=self.drop_frames_without_future_terminal_label,
            skip_subtask_instructions=self.skip_subtask_instructions,
            keep_subtask_instructions=self.keep_subtask_instructions,
            static_clip_filter=self.static_clip_filter,
        )


@dataclasses.dataclass(frozen=True)
class AgiBotBetaLeRobotDataConfig(DiscoverableLeRobotDataConfig):
    """LeRobot-format pipeline for AgiBot World Beta (3-camera, LeRobot v3.0).

    `AgiBotBetaLeRobotDataset` assembles Beta's structured per-part columns into the
    16D state and 22D action layouts used by AgiBot World 2026. When projecting into
    a unified space, Beta requires its own mappings because its coordinate and gripper
    conventions differ. Prompts come from each episode's frame-level `action_config`
    segments. In RL mode, rewards and dones are synthesized from the same segments, with a
    reward of 1 (before `reward_scale`/`reward_bias`) at the last frame of each segment with
    non-empty `action_text`, because Beta has no reward annotations.

    Discovery walks `<discover_root>/<task_id>/` and creates one spec per v3 dataset directory.
    """

    dataset_kind = "agibot_beta"
    repo_id: str = "agibot_beta"

    image_size: int = 224
    max_num_demos: int | None = None

    text_embeddings_dir: str | None = None
    text_embedding_manifest: str = "prompts.json"

    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    # Drop the `prediction_video` view for consumers that read only `observation_video`: value-only
    # validation, and action experts that never attend the future-frame stream.
    drop_prediction_video_views: bool = False

    action_space_spec: state_action_spaces.StateActionSpaceSpec = state_action_spaces.AGIBOT_ACTION_SPEC
    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None

    # Per-task subdirectory holding precomposed videos. When set, the loader reads
    # `<task>/<subdir>/chunk-<NNN>/composite_<H>x<W>/...` instead of stacking per-camera videos.
    composite_videos_subdir: str | None = None

    # Root to resolve `composite_videos_subdir` against, using the same `<task_id>` layout.
    # A derived root that re-packs only `data/` points this at the original tree so the composite
    # video objects are shared rather than duplicated. `None` resolves them under `discover_root`.
    composite_video_root: str | None = None

    # Drop start frames whose configured horizon contains mobile-base, torso, or head egomotion;
    # `None` disables filtering.
    camera_motion_filter: _agibot_beta_lerobot_dataset.AgiBotBetaCameraMotionFilter | None = None

    # Parquet table (local or `gs://`) of episodes that discovery leaves out, by task dir, native `episode_index`, data
    # file and length (`read_excluded_beta_episodes`). Discovery raises unless every listed episode is found with the
    # data file and length the table recorded. Read only when specs are resolved, never on construction. `None` leaves
    # out nothing. Not combinable with explicit `datasets`. Left out of the dataset cache key at its default.
    episode_exclusion_table_path: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Exclude starts after an episode's final subtask success, and all starts in episodes with none. RL mode
    # needs it: MC returns beyond the final success are undefined.
    drop_frames_without_future_terminal_label: bool = True

    # RL mode computes MC returns from the rewards synthesized at each subtask segment's last frame
    # (Beta has no reward annotations).
    rl_mode: bool = False
    discount: float = 0.99
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.episode_exclusion_table_path is not None and self.datasets:
            raise ValueError("episode_exclusion_table_path applies to discovered datasets, not explicit `datasets`.")

    @override
    def with_composite_video_root(self, root: str) -> Self:
        return dataclasses.replace(self, composite_video_root=root)

    @override
    def resolve_explicit_dataset(self, repo_id: str, root: str | None) -> lerobot_rl_dataset.LeRobotDatasetSpec:
        spec = super().resolve_explicit_dataset(repo_id, root)
        if self.composite_videos_subdir is None:
            return spec
        if root is None:
            raise ValueError("AgiBot Beta composite paths require an explicit dataset root.")
        task_id = os.path.basename(root.rstrip("/"))
        composite_task_root = (
            root if self.composite_video_root is None else os.path.join(self.composite_video_root, task_id)
        )
        return dataclasses.replace(
            spec,
            composite_videos_dir=os.path.join(composite_task_root, self.composite_videos_subdir),
        )

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit datasets or discover one spec per AgiBot Beta dataset directory."""
        if self.datasets:
            return self.datasets
        assert self.discover_root is not None

        excluded_episodes = (
            None
            if self.episode_exclusion_table_path is None
            else _agibot_beta_lerobot_dataset.read_excluded_beta_episodes(self.episode_exclusion_table_path)
        )
        return _agibot_beta_lerobot_dataset.discover_agibot_beta_specs(
            self.discover_root,
            split=self.discover_split,
            composite_videos_subdir=self.composite_videos_subdir,
            composite_video_root=self.composite_video_root,
            excluded_episodes=excluded_episodes,
        )

    def _effective_image_views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Image views actually decoded and forwarded through the repack."""
        if not self.drop_prediction_video_views:
            return self.image_views
        return tuple(view_config for view_config in self.image_views if view_config.output_key != "prediction_video")

    @override
    def commanded_action_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> float:
        # Beta's command switches about a second before the fingers move. Read 1.4 s earlier, the fingers started moving
        # about 415 ms before the command (45 switches), so the lag is 0.985 s, and 0.93 s (28 rows at 30 fps) puts the
        # command about 55 ms before their motion.
        del spec
        return 0.93

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the AgiBot Beta data pipeline, including RL fields when `rl_mode` is enabled."""
        effective_image_views = resolve_image_view_offsets(self._effective_image_views(), model_config)
        if self.rl_mode:
            repack_mapping: dict[str, str | dict[str, str]] = shared.rl_transition_repack_mapping(include_fps=True)
        else:
            repack_mapping = {
                "state": "observation/state",
                "actions": "actions",
                "prompt": "prompt",
                "fps": "fps",
            }
        if self.image_views:
            repack_mapping.update(shared.image_view_repack_entries(effective_image_views))
        else:
            # Cameras are positional: cam_0 = head, cam_1 = hand_left, cam_2 = hand_right.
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
            lerobot_dataset_class="agibot_beta",
            lerobot_extra_parquet_columns=(
                *_agibot_beta_lerobot_dataset.STATE_COLUMNS,
                *_agibot_beta_lerobot_dataset.ACTION_COLUMNS,
            ),
            lerobot_datasets=self.resolve_datasets(),
            image_views=effective_image_views,
            policy_input_image_views=self.resolve_policy_input_image_views(effective_image_views),
            max_num_demos=self.max_num_demos,
            action_space_spec=self.action_space_spec,
            unified_action_space_mapping=self.unified_action_space_mapping,
            unified_state_mapping=self.unified_state_mapping,
            target_image_size=(self.image_size, self.image_size),
            agibot_beta_camera_motion_filter=self.camera_motion_filter,
            agibot_beta_drop_frames_without_future_terminal_label=self.drop_frames_without_future_terminal_label,
            skip_subtask_instructions=self.skip_subtask_instructions,
            keep_subtask_instructions=self.keep_subtask_instructions,
            static_clip_filter=self.static_clip_filter,
        )
