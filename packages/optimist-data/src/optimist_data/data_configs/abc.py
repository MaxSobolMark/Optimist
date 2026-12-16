"""ABC-130k LeRobot data config factory (composite video prediction / cotraining).

ABC-130k is the same bimanual YAM embodiment as MolmoAct2-BimanualYAM (flat 14D joint state/action,
544x448 FastWAM composites), so this factory reuses the molmo_yam loader and the YAM unified-space
mappings. It adds ABC's discovery (ABC is a v2.1 per-episode tree), a distinct ``repo_id`` (asset_id /
norm stats), and optional per-frame subtask prompts. See ``optimist_data.abc_lerobot_dataset``.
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

# The statuses of ABC's rig table (`abc_rig_table_r2c.parquet`) whose rows carry a rig value: poses logged by the
# station, and camera classifications of validated, unlogged-transfer and low-confidence stations. The table's
# UNKNOWN rows have none.
ABC_RIG_TABLE_VALUE_STATUSES: tuple[str, ...] = (
    "VERIFIED_LOGGED_POSE",
    "VERIFIED_CAMERA",
    "VERIFIED_CAMERA_TRANSFER",
    "INFERRED_CAMERA_LOWCONF",
)


@dataclasses.dataclass(frozen=True)
class AbcLeRobotDataConfig(DiscoverableLeRobotDataConfig):
    """LeRobot v2.1 pipeline for ABC-130k (composite video prediction, BC or RL).

    Routes through ``MolmoYamLeRobotDataset`` (``lerobot_dataset_class="molmo_yam"``) since the
    embodiment, 14D state/action layout, FK projection, and composite format are identical; with
    ``subtask_prompts`` the loader is its subclass ``AbcLeRobotDataset``.
    """

    dataset_kind = "abc"
    repo_id: str = "abc_130k"

    image_size: int = 224
    max_num_demos: int | None = None

    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    # Drop the `prediction_video` view for consumers that read only `observation_video`: value-only
    # validation, and action experts that never attend the future-frame stream.
    drop_prediction_video_views: bool = False

    # The original ABC tree ships only composites (<root>/videos/chunk-NNN/composite_<H>x<W>/); only a per-camera
    # re-encoded copy can read image views with this off.
    composite_videos: bool = True

    # Restrict discovery to the episodes that log the grasp-site pose (about half), which with forward kinematics
    # also calibrates each episode's arm-base spacing; the others take the published model's. Needed wherever the
    # two arms' relative placement matters, such as the experts' relative gripper pose, which `TrainConfig` enforces.
    # It is not a timing filter: the unlogged half holds every 60 Hz episode but also tens of thousands of steady
    # 30 Hz ones.
    ee_pose_only: bool = False

    # Restrict discovery to the episodes with subtask annotations (`action_config` in `meta/episodes.jsonl`). It is
    # meant for the RL subtask targets (`rl_mode` with `subtask_prompts`), where an unannotated episode keeps its task
    # prompt with no subtask end to count down to. The kept episodes' start frames are then the frames inside a subtask
    # or a resolved mistake: an episode labeled only with adjusts, resets and unresolved mistakes is kept, but all its
    # frames are skipped as start frames. Intersected with `ee_pose_only`. Left out of the dataset cache key while
    # False, so configs that do not use it keep the cached datasets they had before this option existed.
    subtask_annotated_episodes_only: bool = dataclasses.field(
        default=False, metadata={"dataset_cache_key": "omit_if_default"}
    )

    # `exclude_bursty_timing` drops episodes whose frames were logged in bursts, and `exclude_mistimed_episodes`
    # those whose real duration does not match their frame count at 30 fps (60 Hz recordings, long gaps, rate
    # changes), both per the timing sidecar at `episode_timing_path` (written by
    # `scripts/compute_abc_episode_timing.py`). The sidecar is required: the loader reads an episode on the 30 fps
    # frame grid unless its spec sets `row_rate_hz`, so resolving the datasets raises while such a spec keeps a
    # mistimed episode. Keep the sidecar outside `discover_root`: every file under `<discover_root>/meta` enters the
    # shard-eligibility source fingerprint.
    exclude_bursty_timing: bool = False
    exclude_mistimed_episodes: bool = False
    # Keep the mistimed episodes recorded steadily at twice the fps (the 60 Hz stations) in a spec read at that
    # rate (see `abc_lerobot_dataset.discover_abc_specs`). Needs `exclude_mistimed_episodes` and
    # `composite_videos=False`.
    read_double_rate_episodes: bool = dataclasses.field(
        default=False, metadata={"dataset_cache_key": "omit_if_default"}
    )
    episode_timing_path: str | None = None
    # Read every episode on the 30 fps frame grid without a timing sidecar, as the configs that predate it do, so a
    # mistimed episode trains on slowed-down or gap-collapsed video. Only for reproducing such a config: it needs
    # `episode_timing_path` to be None, and every other config needs the sidecar. It selects no episodes, so it stays
    # out of the dataset cache key.
    reads_without_episode_timing: bool = dataclasses.field(default=False, metadata={"dataset_cache_key": False})

    # Use the dataset's human subtask annotations as per-frame prompts (see
    # `abc_lerobot_dataset.AbcLeRobotDataset`). In RL mode they also define value and action targets, which
    # work only as a sub-dataset of a `JointLeRobotDataConfig` with `mask_value_loss_on_truncation=True`;
    # `TrainConfig` rejects action-training models on the BC-mode (video) prompts unless
    # `TrainConfig.train_actions_on_abc_video_prompts` is set.
    subtask_prompts: bool = False

    # Optional positional episode ranks for a partially materialized ABC tree. Frame-level task
    # filters cannot prevent the loader from opening absent episode files during discovery.
    episode_allowlist_path: str | None = None

    # Episodes to leave out, as `{"episodes": {"<episode_index>": "<reason>"}}` keyed by the raw episode_index, each
    # one of the dataset's episodes. Discovery drops them, and explicit `datasets` that still keep one raise. It needs
    # `episode_timing_path` and stays out of the dataset cache key and of the factory identity that resolved-datasets
    # files are checked against (`joint._factory_identity`) while unset, so configs without exclusions keep their
    # cached datasets and resolved-datasets files.
    episode_exclusions_path: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default", "factory_identity": "omit_if_default"}
    )

    # Per-episode YAM gripper types (see `molmo_yam_lerobot_dataset.read_yam_gripper_types`): ABC stations
    # carry linear or crank grippers, whose grasp points differ. Required with `apply_forward_kinematics`;
    # episodes of unknown type keep the linear grippers' on-axis grasp point. Keep it outside `discover_root`.
    gripper_types_path: str | None = None

    # Per-episode rig table (parquet indexed by the raw `episode_index`, see `ABC_RIG_TABLE_VALUE_STATUSES`) that places
    # each episode's two arms and sets its grasp point, in place of the logged-pose calibration of `ee_pose_only`: it
    # covers the episodes that log no pose too. Only the episodes whose table status is in `rig_table_statuses` and
    # that have a rig value are kept. The table's grasp point takes precedence over `gripper_types_path`'s. Both fields
    # stay out of the dataset cache key while unset, so configs without a table keep their cached datasets.
    rig_table_path: str | None = dataclasses.field(default=None, metadata={"dataset_cache_key": "omit_if_default"})
    rig_table_statuses: tuple[str, ...] = dataclasses.field(
        default=(), metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Project the raw 14D joint state/action to the 16D bimanual EEF layout via YAM forward kinematics
    # before any unified mapping. Required for the EEF unified-space (cotraining) path; off for the
    # flat-14D video-prediction / VAE-latent precompute path.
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

    # ABC episodes end at the demonstrated task completion; unlike Molmo-YAM, they do not include
    # a validated fixed-duration settle-time tail to discard before assigning the terminal reward.
    terminal_offset_seconds: float = 0.0

    text_embeddings_dir: str | None = None
    text_embedding_manifest: str = "prompts.json"

    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.subtask_prompts and self.rl_mode and self.terminal_offset_seconds != 0.0:
            raise ValueError(
                "ABC subtask targets place terminals at annotated subtask ends, which a terminal offset would cut "
                f"off; got terminal_offset_seconds={self.terminal_offset_seconds}."
            )
        if self.rig_table_path is None:
            if self.rig_table_statuses:
                raise ValueError("rig_table_statuses requires rig_table_path.")
        else:
            if self.ee_pose_only:
                raise ValueError(
                    "rig_table_path takes each episode's rig from the table, so it cannot combine with ee_pose_only, "
                    "which infers the mount from the logged pose and keeps only the episodes that log one."
                )
            if not self.apply_forward_kinematics:
                raise ValueError("rig_table_path calibrates forward kinematics and requires apply_forward_kinematics.")
            if not self.rig_table_statuses:
                raise ValueError("rig_table_path requires rig_table_statuses, the table statuses to keep.")
            if len(set(self.rig_table_statuses)) != len(self.rig_table_statuses):
                raise ValueError(f"rig_table_statuses lists a status twice: {self.rig_table_statuses}.")
        if (
            self.apply_forward_kinematics
            and not self.subtask_prompts
            and not self.ee_pose_only
            and self.rig_table_path is None
        ):
            raise ValueError(
                "AbcLeRobotDataConfig with apply_forward_kinematics=True, subtask_prompts=False, ee_pose_only=False "
                "and no rig_table_path would load through the plain MolmoYamLeRobotDataset, whose default rig "
                "calibration is MolmoAct2's 0.50 m arm spacing rather than ABC's 0.62 m. Choose the rig calibration "
                "explicitly: subtask_prompts=True loads through AbcLeRobotDataset, ee_pose_only=True infers each "
                "episode's mount, and rig_table_path takes each episode's rig from a table."
            )

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return the explicit `datasets`, or discover the ABC-130k specs under `discover_root` by split.

        Requires `episode_timing_path` unless `reads_without_episode_timing`. Explicit specs are checked rather than
        filtered: each raises if it keeps an episode whose timing does not suit its row rate, or an excluded one (see
        `abc_lerobot_dataset.check_explicit_spec`).
        """
        from optimist_data import abc_lerobot_dataset

        if self.episode_timing_path is None and not self.reads_without_episode_timing:
            raise ValueError(
                "ABC-130k needs episode_timing_path, the timing sidecar written by "
                "scripts/compute_abc_episode_timing.py: the loader reads episodes on the 30 fps frame grid, and the "
                "sidecar tells it which episodes' real clocks differ (60 Hz recordings, long gaps, rate changes). "
                "A config that reproduces a run made without the sidecar sets reads_without_episode_timing."
            )
        if self.episode_timing_path is not None and self.reads_without_episode_timing:
            raise ValueError("reads_without_episode_timing contradicts episode_timing_path.")
        if self.episode_exclusions_path is not None and self.episode_timing_path is None:
            raise ValueError("episode_exclusions_path needs episode_timing_path.")
        if self.datasets:
            if self.episode_timing_path is not None:
                for spec in self.datasets:
                    abc_lerobot_dataset.check_explicit_spec(
                        spec, self.episode_timing_path, self.episode_exclusions_path
                    )
            return self.datasets
        assert self.discover_root is not None
        return abc_lerobot_dataset.discover_abc_specs(
            self.discover_root,
            split=self.discover_split,
            composite_videos=self.composite_videos,
            ee_pose_only=self.ee_pose_only,
            subtask_annotated_episodes_only=self.subtask_annotated_episodes_only,
            exclude_bursty_timing=self.exclude_bursty_timing,
            exclude_mistimed_episodes=self.exclude_mistimed_episodes,
            read_double_rate_episodes=self.read_double_rate_episodes,
            episode_timing_path=self.episode_timing_path,
            episode_allowlist_path=self.episode_allowlist_path,
            episode_exclusions_path=self.episode_exclusions_path,
            gripper_types_path=self.gripper_types_path,
            rig_table_path=self.rig_table_path,
            rig_table_statuses=self.rig_table_statuses,
        )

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
        """Build the ABC-130k LeRobot DataConfig (via the molmo_yam loader) for the BC or RL composite path."""
        effective_image_views = resolve_image_view_offsets(self._effective_image_views(), model_config)
        calibrate_mount_from_ee_pose = self.ee_pose_only and self.apply_forward_kinematics
        if self.apply_forward_kinematics and not self.gripper_types_path and self.rig_table_path is None:
            raise ValueError(
                "ABC forward kinematics needs gripper_types_path or rig_table_path: its stations carry linear and "
                "crank grippers whose grasp points differ."
            )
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
            # Reuse the molmo_yam loader (identical YAM embodiment / 14D layout / composite format).
            lerobot_dataset_class="molmo_yam",
            lerobot_datasets=self.resolve_datasets(),
            lerobot_extra_parquet_columns=("observation.ee_pose",) if calibrate_mount_from_ee_pose else (),
            image_views=effective_image_views,
            policy_input_image_views=self.resolve_policy_input_image_views(effective_image_views),
            max_num_demos=self.max_num_demos,
            unified_action_space_mapping=self.unified_action_space_mapping,
            unified_state_mapping=self.unified_state_mapping,
            molmo_yam_apply_forward_kinematics=self.apply_forward_kinematics,
            molmo_yam_joint_space_actions=self.joint_space_actions,
            molmo_yam_calibrate_mount_from_ee_pose=calibrate_mount_from_ee_pose,
            molmo_yam_gripper_types_path=self.gripper_types_path,
            molmo_yam_episode_calibration_table_path=self.rig_table_path,
            molmo_yam_episode_calibration_table_statuses=self.rig_table_statuses,
            # ABC's rich labels live in action_config, not tasks_annotated.parquet.
            molmo_yam_use_annotated_prompts=False,
            abc_subtask_prompts=self.subtask_prompts,
            molmo_yam_terminal_offset_seconds=self.terminal_offset_seconds,
            target_image_size=(self.image_size, self.image_size),
            skip_subtask_instructions=self.skip_subtask_instructions,
            keep_subtask_instructions=self.keep_subtask_instructions,
            static_clip_filter=self.static_clip_filter,
        )
