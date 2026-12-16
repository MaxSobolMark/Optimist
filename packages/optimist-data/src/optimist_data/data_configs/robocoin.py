"""RoboCOIN data config factory (LeRobot loader)."""

from collections.abc import Sequence
import dataclasses
import os
import pathlib
from typing import Self, override

from optimist_core import model_data_spec as _model_data_spec
import optimist_core.image_view_config as image_view_config
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.data_config import DataConfig
from optimist_data.data_config import resolve_image_view_offsets
from optimist_data.data_configs import shared
from optimist_data.data_configs.lerobot_base import DiscoverableLeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
from optimist_data.robocoin_lerobot_dataset import RightBasePlacement

# The dataset ids (`robocoin/<repo>`) of the `Agilex_Cobot_Magic_*` repos, which RoboCOIN spells only as
# `Agilex_Cobot_Magic_` or `agilex_cobot_magic_`.
AGILEX_COBOT_MAGIC_DATASET_PREFIXES: tuple[str, ...] = ("robocoin/Agilex_Cobot_Magic_", "robocoin/agilex_cobot_magic_")


@dataclasses.dataclass(frozen=True)
class RoboCoinLeRobotDataConfig(DiscoverableLeRobotDataConfig):
    """RoboCOIN LeRobot data config.

    Routes data loading through `lerobot_rl_dataset.BaseLeRobotRlDataset` via
    `lerobot_dataset_class="robocoin"`.
    Discovery walks `<discover_root>/<name>/meta/info.json`.
    """

    dataset_kind = "robocoin"
    repo_id: str = "robocoin"

    # Restrict validation to the fully held-out repos (`VAL_ONLY_REPOS`), skipping
    # the per-repo 5% val carve-outs of training repos. Use when the goal is to
    # measure generalization to genuinely unseen tasks rather than to unseen
    # episodes of seen tasks. Requires `discover_split="val"`.
    validate_only_unseen_repos: bool = False

    # Restrict validation to the held-out (5% val) episodes of the *seen* repos,
    # dropping the fully held-out repos entirely. The mirror image of
    # `validate_only_unseen_repos`: use to measure generalization to unseen
    # episodes of trained tasks. Requires `discover_split="val"` and is mutually
    # exclusive with `validate_only_unseen_repos`.
    validate_only_seen_repos: bool = False

    # Override the held-out repo set. `None` defers to `VAL_ONLY_REPOS`. Affects
    # both `discover_robocoin_specs` (which repos route to the val split) and
    # `_is_val_only_repo` on the loader (which tags samples with `is_val_only`).
    val_only_repos: frozenset[str] | None = None

    # Repos dropped from discovery entirely (never train, val, or norm-stats) —
    # distinct from `val_only_repos` (which routes to the val split).
    exclude_repos: frozenset[str] | None = None

    # Parquet table (local or `gs://`) scanning every episode's joint readings, one row per episode with the columns
    # `repo`, `episode_index`, `has_corrupt_joint_frames` and `joint_filter_flag`. Discovery leaves out the episodes
    # carrying any of `joint_exclusion_flags` (keys of `robocoin_lerobot_dataset.JOINT_EXCLUSION_FLAGS`), and raises if
    # the table misses a discovered repo or episode. Read only when specs are resolved, never on construction. The
    # default flag drops the episodes whose state or action holds non-finite or out-of-range arm joints, which the
    # forward kinematics of the loader would turn into poses; `None` drops nothing. Not combinable with explicit
    # `datasets`.
    joint_exclusion_table_path: str | None = None
    joint_exclusion_flags: tuple[str, ...] = ("corrupt",)

    # Also discover the repos RoboCOIN names `Agilex_Cobot_Magic_*`, the same AgileX robots under another naming (see
    # `robocoin_lerobot_dataset.robot_type_from_repo_id`). Off by default, so configs whose sampling catalogs were
    # built without them keep their datasets. Their subtask labels have no prompt variants, so a sub with
    # `prompt_variants_path` that turns this on must list `AGILEX_COBOT_MAGIC_DATASET_PREFIXES` in
    # `prompt_variant_free_dataset_prefixes`.
    include_agilex_cobot_magic_repos: bool = False

    # Moves the right arm base of the episodes of one SDK cohort of one robot type, per episode from the audit's table
    # (`RightBasePlacement`); every other episode keeps the AgileX model's mount. The table must cover every episode of
    # every repo of that robot type in the run. Needs `use_eef`. `None` moves none.
    right_base_placement: RightBasePlacement | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )

    use_eef: bool = False
    filter_30fps_only: bool = True
    image_size: int = 224

    # rl_mode computes MC returns over the subtask MDP and emits the RL transition schema; it
    # also enforces that no sampled transition is truncated. False selects the BC schema, for runs
    # (e.g. video prediction alone) that consume no value target.
    rl_mode: bool = True
    discount: float = 0.99
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    use_chunk_wise_delta: bool = False
    action_space_spec: state_action_spaces.StateActionSpaceSpec | None = None
    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None

    # Text embedding options.
    text_embeddings_dir: str | None = None
    text_embedding_manifest: str = "prompts.json"
    uncond_embedding_file: str = "uncond.npy"
    opposite_subtasks_path: str | None = None

    clip_normalized_bounds: dict[str, tuple[float, float]] = dataclasses.field(
        default_factory=lambda: {
            "state": (-5.0, 5.0),
            "actions": (-5.0, 5.0),
            "next_state": (-5.0, 5.0),
            "next_actions": (-5.0, 5.0),
        }
    )

    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()
    max_num_demos: int | None = None

    # Drop the `prediction_video` view from the model-facing repack — used by
    # value-only validation, which reads only `observation_video` and never the
    # future-frame target. The loader still receives the full view contract.
    drop_prediction_video_views: bool = False

    # Root of precomposed mp4s. When set, every discovered spec gets
    # `composite_video_root=<this>` and the loader reads one composite mp4 per
    # sample instead of three per-camera mp4s + runtime composition. The
    # encoded resolution at `<root>/<repo_id>/videos/chunk-000/composite_<H>x<W>/`
    # must match each `ImageViewConfig`'s `(composite_height, composite_width)`.
    # Produced offline by `scripts/encode_composite_videos.py`.
    composite_video_root: str | None = None

    def __post_init__(self) -> None:
        """Validate the val-only-split requirements and the chunk-wise-delta and pi0-compat/image-view mutual exclusions."""
        super().__post_init__()
        if self.validate_only_unseen_repos and self.discover_split != "val":
            raise ValueError(
                "validate_only_unseen_repos=True requires discover_split='val'; got "
                f"{self.discover_split!r}. Other splits would yield either an empty set (train) "
                "or re-include training episodes of the held-out repos (all)."
            )
        if self.validate_only_seen_repos and self.validate_only_unseen_repos:
            raise ValueError("validate_only_seen_repos and validate_only_unseen_repos are mutually exclusive.")
        if self.validate_only_seen_repos and self.discover_split != "val":
            raise ValueError(
                f"validate_only_seen_repos=True requires discover_split='val'; got {self.discover_split!r}."
            )
        if self.use_chunk_wise_delta and self.action_space_spec is None:
            raise ValueError("use_chunk_wise_delta=True requires action_space_spec to be set.")
        if self.joint_exclusion_table_path is not None:
            if self.datasets:
                raise ValueError("joint_exclusion_table_path applies to discovered datasets, not explicit `datasets`.")
            if not self.joint_exclusion_flags:
                raise ValueError("joint_exclusion_table_path needs at least one of joint_exclusion_flags.")

    @override
    def with_full_discovery_scope(self) -> Self:
        if not (self.validate_only_unseen_repos or self.validate_only_seen_repos):
            return self
        return dataclasses.replace(self, validate_only_unseen_repos=False, validate_only_seen_repos=False)

    @override
    def with_composite_video_root(self, root: str) -> Self:
        return dataclasses.replace(self, composite_video_root=root)

    @override
    def resolve_explicit_dataset(self, repo_id: str, root: str | None) -> lerobot_rl_dataset.LeRobotDatasetSpec:
        spec = super().resolve_explicit_dataset(repo_id, root)
        if self.composite_video_root is None:
            return spec
        return dataclasses.replace(
            spec,
            composite_videos_dir=os.path.join(self.composite_video_root, repo_id, "videos"),
        )

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit `datasets`, else discover RoboCOIN specs, routing/excluding repos per the seen/unseen validation holdout."""
        if self.datasets:
            return self.datasets
        assert self.discover_root is not None
        from optimist_data.robocoin_lerobot_dataset import VAL_ONLY_REPOS
        from optimist_data.robocoin_lerobot_dataset import discover_robocoin_specs
        from optimist_data.robocoin_lerobot_dataset import read_joint_scans

        only_names: tuple[str, ...] | None = None
        # `exclude_repos` applies in every path; validate_only_seen_repos additionally
        # excludes the held-out set.
        exclude_set: set[str] = set(self.exclude_repos) if self.exclude_repos else set()
        if self.validate_only_unseen_repos:
            held_out = self.val_only_repos if self.val_only_repos is not None else VAL_ONLY_REPOS
            only_names = tuple(sorted(held_out))
        elif self.validate_only_seen_repos:
            held_out = self.val_only_repos if self.val_only_repos is not None else VAL_ONLY_REPOS
            exclude_set |= set(held_out)
        joint_exclusions = (
            None
            if self.joint_exclusion_table_path is None
            else read_joint_scans(self.joint_exclusion_table_path, self.joint_exclusion_flags)
        )
        return discover_robocoin_specs(
            self.discover_root,
            split=self.discover_split,
            composite_video_root=self.composite_video_root,
            only_names=only_names,
            exclude_names=tuple(sorted(exclude_set)) if exclude_set else None,
            val_only_repos=self.val_only_repos,
            include_agilex_cobot_magic=self.include_agilex_cobot_magic_repos,
            joint_exclusions=joint_exclusions,
        )

    def _effective_image_views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Image views retained by the model-facing repack."""
        if self.drop_prediction_video_views:
            return tuple(v for v in self.image_views if v.output_key != "prediction_video")
        return self.image_views

    def _base_repack_mapping(self) -> dict:
        """Base mapping — produces the same key layout as the RLDS config for this dataset.

        When `image_views` are configured (video-prediction path), per-camera `image`/
        `next_image` entries are dropped and replaced by the composite video keys
        emitted by `BaseLeRobotRlDataset` (`observation_video`, `prediction_video`,
        and their `_is_pad` siblings). The JointVideoModel reads
        only these composite videos; it doesn't need per-camera observations.
        """
        mapping: dict[str, str | dict[str, str]] = (
            shared.rl_transition_repack_mapping(include_fps=True)
            if self.rl_mode
            else shared.bc_transition_repack_mapping(include_fps=True)
        )
        if self.image_views:
            mapping.update(shared.image_view_repack_entries(self._effective_image_views()))
        else:
            # Cameras are positional: `cam_0` = high, `cam_1` = left wrist, `cam_2` = right wrist.
            mapping.update(shared.positional_camera_repack_entries(include_next=self.rl_mode))
        return mapping

    @override
    def commanded_action_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> float:
        # Split_aloha records no gripper command: its command column is the measured gripper, which moves with the
        # fingers rather than 55 ms before them, so it is read 60 ms later than its frame. The other robots were not
        # measured.
        return -0.060 if spec.repo_id.startswith("Split_aloha") else 0.0

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the RoboCOIN LeRobot RL DataConfig; see DataConfigFactory.create."""
        repack_transform = _transforms.Group(inputs=[_transforms.RepackTransform(self._base_repack_mapping())])

        data_transform_inputs: list[_transforms.DataTransformFn] = []
        if self.use_chunk_wise_delta:
            assert self.action_space_spec is not None  # validated in __post_init__
            data_transform_inputs.append(_transforms.ChunkWiseDeltaActions(action_space=self.action_space_spec))
        if self.text_embeddings_dir is not None:
            data_transform_inputs.extend(
                shared.prompt_text_embedding_inputs(
                    self.text_embeddings_dir,
                    self.text_embedding_manifest,
                    opposite_subtasks_path=self.opposite_subtasks_path,
                )
            )
        # Inverse of ChunkWiseDeltaActions for the inference path: after Unnormalize
        # produces raw delta-actions, add raw state back to recover absolute actions.
        # Empty when use_chunk_wise_delta=False, which leaves output_transforms a no-op.
        data_transform_outputs: list[_transforms.DataTransformFn] = []
        if self.use_chunk_wise_delta:
            assert self.action_space_spec is not None
            data_transform_outputs.append(_transforms.InverseChunkWiseDeltaActions(action_space=self.action_space_spec))
        data_transforms = _transforms.Group(inputs=data_transform_inputs, outputs=data_transform_outputs)
        # When `image_views` are configured, the composite `observation_video` /
        # `prediction_video` keys are already at the correct pixel size (set by
        # the image view config) and there's no `image` key in the batch, so
        # ResizeImages (which indexes `data["image"]`) would KeyError. Skip it.
        model_transform_inputs: list[_transforms.DataTransformFn] = []
        if not self.image_views:
            model_transform_inputs.append(_transforms.ResizeImages(self.image_size, self.image_size))
        model_transforms = _transforms.Group(inputs=model_transform_inputs)

        asset_id = self.resolve_asset_id()
        norm_stats = self.load_norm_stats_or_none(
            assets_dirs, asset_id, load_norm_stats=load_norm_stats, use_chunk_wise_delta=self.use_chunk_wise_delta
        )

        image_views = resolve_image_view_offsets(self.image_views, model_config)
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
            lerobot_dataset_class="robocoin",
            lerobot_datasets=self.resolve_datasets(),
            lerobot_extra_parquet_columns=(
                ("gripper_open_scale_action", "gripper_open_scale_state") if self.use_eef else ()
            ),
            robocoin_use_eef=self.use_eef,
            robocoin_filter_30fps_only=self.filter_30fps_only,
            robocoin_val_only_repos=self.val_only_repos,
            robocoin_right_base_placement=self.right_base_placement,
            clip_normalized_bounds=self.clip_normalized_bounds,
            image_views=image_views,
            policy_input_image_views=self.resolve_policy_input_image_views(image_views),
            max_num_demos=self.max_num_demos,
            use_chunk_wise_delta=self.use_chunk_wise_delta,
            action_space_spec=self.action_space_spec,
            unified_action_space_mapping=self.unified_action_space_mapping,
            unified_state_mapping=self.unified_state_mapping,
            target_image_size=(self.image_size, self.image_size),
            skip_subtask_instructions=self.skip_subtask_instructions,
            keep_subtask_instructions=self.keep_subtask_instructions,
            static_clip_filter=self.static_clip_filter,
        )
