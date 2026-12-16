"""Shared data-pipeline configuration infrastructure.

Defines the DataConfig consumed by the data loader, the AssetsConfig that locates
norm stats, the ModelTransformFactory producing model-specific transforms, and the
DataConfigFactory base class that all per-dataset config factories extend.
"""

import abc
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import logging
import pathlib
from typing import Literal, Protocol, get_args, override

import etils.epath as epath
import flax.nnx as nnx
import numpy as np
import tyro

from optimist_core import model_data_spec as _model_data_spec
import optimist_core.download as _download
import optimist_core.image_view_config as image_view_config
import optimist_core.normalize as _normalize
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.agibot_beta_lerobot_dataset as _agibot_beta_lerobot_dataset
import optimist_data.agibot_world_lerobot_dataset as agibot_world_lerobot_dataset
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
import optimist_data.robocoin_lerobot_dataset as _robocoin_lerobot_dataset

# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter = nnx.filterlib.Filter

type ValidationMode = Literal["value_and_video", "value_only", "video_only", "disabled"]

# How a joint config normalizes every action-like key: "zscore" is the default; "quantile" centers each dimension on the
# middle of its q01-to-q99 range and divides by half that range, floored at `ACTION_QUANTILE_SCALE_FLOOR`.
NormalizationScheme = Literal["zscore", "quantile"]
ACTION_QUANTILE_SCALE_FLOOR = 1e-3
# The clip bound, on normalized values, that every action-like key takes under the quantile scheme.
ACTION_QUANTILE_CLIP_BOUND = 3.0


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for one robot from a base checkpoint during
    fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://bucket/checkpoints/base/assets",
        asset_id="robot",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id, or "fake" for synthetic profiling data; None for configurations without a repository
    # dataset.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _normalize.NormStats] | None = None
    # Per-dataset normalization stats mapping: dataset_id -> {field -> NormStats}
    # When provided, routes each sample to its dataset's stats based on dataset_id field.
    per_dataset_norm_stats: dict[str, dict[str, _normalize.NormStats]] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False
    # Scale floor of the quantile normalization (see `transforms.Normalize.quantile_scale_floor`); None keeps the
    # original quantile formula. Set with `use_quantile_norm` by the factories that offer `normalization_scheme`.
    quantile_scale_floor: float | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Per-key dim indices to skip (un)normalization for.
    skip_norm_mask: dict[str, tuple[int, ...]] | None = None

    # FineART (`lerobot_dataset_class="fineart"`): where the loader gets the placement of the two arm bases, which the
    # dataset does not record.
    fineart_arm_placement: lerobot_rl_dataset.ArmPlacement = "estimated"

    # HiFi-UMI-2K (`lerobot_dataset_class="hifi_umi"`): the convention of the gripper axes the loader emits. "vendor" is
    # the release's hand frame as is; "toward_wrist_camera" turns it half a revolution about the approach axis so up
    # points toward the wrist camera, as for the other datasets. See `hifi_umi_lerobot_dataset.GripperAxes`. A plain
    # string here keeps this module from importing the loader.
    hifi_umi_gripper_axes: str = dataclasses.field(default="vendor", metadata={"dataset_cache_key": "omit_if_default"})

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # Optional action sequence used only to condition video prediction. This is
    # independent of the policy/value action horizon in the model config.
    video_conditioning_action_horizon: int | None = None

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # RoboCOIN-specific: use grasp-point gripper poses from the AgileX model instead of joint angles for
    # state/action.
    robocoin_use_eef: bool = False
    # RoboCOIN-specific: filter out non-30fps episodes.
    robocoin_filter_30fps_only: bool = True
    # RoboCOIN-specific: override the held-out repo set; `None` uses `VAL_ONLY_REPOS`.
    robocoin_val_only_repos: frozenset[str] | None = None
    # RoboCOIN-specific: per-episode placement of the right arm base (`RightBasePlacement`); `None` keeps the model's.
    robocoin_right_base_placement: _robocoin_lerobot_dataset.RightBasePlacement | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    # AgiBot-specific: override the held-out task-id set; `None` uses `AGIBOT_VAL_ONLY_TASK_IDS`.
    agibot_val_only_task_ids: frozenset[str] | None = None
    # AgiBot-specific: also project the 5-DoF torso (G2 body_joint1..5) into the canonical vector.
    agibot_include_waist: bool = False
    # AgiBot World-specific: drop start frames whose history or prediction window contains mobile-base
    # or head-camera egomotion. `None` disables this filter. See CameraMotionFilter.
    agibot_camera_motion_filter: agibot_world_lerobot_dataset.CameraMotionFilter | None = None
    # AgiBot World-specific: exclude starts after an episode's final success/terminal annotation,
    # and all starts in episodes with none. MC returns beyond the final labeled segment are undefined.
    agibot_drop_frames_without_future_terminal_label: bool = False
    # AgiBot-Beta-specific: drop start frames whose history or prediction window contains mobile-base
    # or torso egomotion. `None` disables this filter. See AgiBotBetaCameraMotionFilter.
    agibot_beta_camera_motion_filter: _agibot_beta_lerobot_dataset.AgiBotBetaCameraMotionFilter | None = None
    # AgiBot-Beta-specific: exclude starts after an episode's final subtask success, and all starts in
    # episodes with none. Required in RL mode, where MC returns beyond the final success are undefined.
    agibot_beta_drop_frames_without_future_terminal_label: bool = dataclasses.field(
        default=True, metadata={"dataset_cache_key": "omit_if_default"}
    )
    # MolmoAct2-BimanualYAM-specific: project the raw 14D joint state/action to the 16D bimanual EEF
    # layout via YAM forward kinematics before any unified mapping. Required to feed joint-space YAM
    # into the EEF unified space; left off for the flat-14D paths (e.g. VAE-latent precompute).
    molmo_yam_apply_forward_kinematics: bool = False
    # Shared YAM loader: keep raw joint actions beside the projected end-effector state; each sample then carries
    # its current joints as `chunk_delta_reference`. Requires `molmo_yam_apply_forward_kinematics`.
    molmo_yam_joint_space_actions: bool = dataclasses.field(
        default=False, metadata={"dataset_cache_key": "omit_if_default"}
    )
    # ABC clean-subset only: use one logged observation.ee_pose as an oracle for the episode's
    # physical bimanual mount, then project every state/action from joints through FK.
    molmo_yam_calibrate_mount_from_ee_pose: bool = False
    # ABC only: JSON mapping each raw episode_index to its YAM gripper type ("linear", "crank" or "unknown"),
    # which sets the grasp point the poses track; "unknown" episodes keep the on-axis grasp site ABC logs.
    # None tracks the linear grippers' point for every episode.
    molmo_yam_gripper_types_path: str | None = None
    # ABC only: parquet giving each raw episode_index's rig (right base in the left base, grasp point in link_6) in
    # place of the fixed, ee_pose-inferred or gripper-type calibration; the episodes whose table status is in
    # `molmo_yam_episode_calibration_table_statuses` are the ones it admits. See `AbcLeRobotDataConfig.rig_table_path`.
    molmo_yam_episode_calibration_table_path: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    molmo_yam_episode_calibration_table_statuses: tuple[str, ...] = dataclasses.field(
        default=(), metadata={"dataset_cache_key": "omit_if_default"}
    )
    # MolmoAct2-BimanualYAM-specific: surface each episode's rich annotation
    # (meta/tasks_annotated.parquet) as the per-frame prompt instead of the 34 coarse base tasks.
    # False uses the base task_index-to-task mapping.
    molmo_yam_use_annotated_prompts: bool = False
    # MolmoAct2-BimanualYAM-specific: exact (source, replacement) pairs applied after prompt
    # resolution. Replacements must exist in any configured precomputed text-embedding store.
    molmo_yam_prompt_overrides: tuple[tuple[str, str], ...] = ()
    # Shared YAM loader: distance (m) between the two arms' base links of the rig the joints are projected through,
    # in place of the default rig's. None keeps the default rig.
    molmo_yam_right_base_spacing_m: float | None = None
    # Shared YAM loader: when per-episode terminals are disabled (ABC), place the synthesized
    # sparse terminal reward this many seconds before the recorded end. Must be
    # nonnegative; episodes whose frame count does not exceed the rounded offset contribute no
    # samples. 0.0 places the reward at the final recorded frame and discards no trailing frames.
    molmo_yam_terminal_offset_seconds: float = 4.0
    # Internal shared-loader distinction: the Molmo-YAM factory always enables per-episode terminals;
    # ABC uses the uniform offset. A terminal_frame of -1 excludes the episode from sampling.
    molmo_yam_use_episode_terminal_frames: bool = False
    # ABC-130k-specific (`lerobot_dataset_class="molmo_yam"`): use the dataset's human subtask annotations
    # as per-frame prompts (`abc_lerobot_dataset.AbcLeRobotDataset`), and in RL mode as value and action
    # targets, which requires `mask_value_loss_on_truncation` on every spec.
    abc_subtask_prompts: bool = False

    # RL training mode options (for value function training)
    rl_mode: bool = False  # If True, use value function training pipeline
    discount: float = 0.99  # Discount factor (used if MC returns not in dataset)

    # Reward transformation: r' = reward_scale * r + reward_bias (applied before MC return computation)
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    # Keys to skip during normalization/unnormalization
    skip_normalize_keys: tuple[str, ...] = ()

    # If True, use chunk-wise delta action representation (actions relative to current state).
    # When enabled, norm stats will be loaded from "actions_chunk_delta" key instead of "actions".
    use_chunk_wise_delta: bool = False
    # Chunk-wise deltas subtract each sample's `chunk_delta_reference` (laid out like the actions) instead of its state.
    # Norm stats then stream that reference as the state (`norm_stats_state_mapping`) and take the state statistics
    # from elsewhere (see `compute_norm_stats`).
    chunk_delta_reference: bool = False

    # If set, cap the number of episodes loaded by truncating the discovered episode list.
    max_num_demos: int | None = None

    # Clip bounds for normalized values: {key: (min, max)}. Applied after normalization.
    # Use this to bound outliers in normalized state/action spaces.
    clip_normalized_bounds: dict[str, tuple[float, float]] | None = None

    # Rewrites norm stats saved beside a checkpoint into the schema this config's serving transforms
    # normalize with. Applied by `build_serving_transforms`, so every serving entry point gets it.
    norm_stats_adapter: Callable[[dict[str, _normalize.NormStats]], dict[str, _normalize.NormStats]] | None = None

    # Raw-image (pre-VAE) views for joint models that encode on-the-fly (e.g. `JointVideoModel`).
    # Each view builds a FastWAM-style composite video at a list of per-step offsets.
    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    # Random per-camera crop applied before `image_views` are tiled (LeRobot loader only). Requires
    # per-camera sources: precomposed composite videos are rejected. Each
    # camera's decode size follows from its tile and crop scales, so `target_image_size` must be None.
    camera_crop: image_view_config.CameraCropConfig | None = None

    # Image views passed directly to the policy.
    policy_input_image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    # Native state/action layouts and their mappings into the unified spaces.
    action_space_spec: state_action_spaces.StateActionSpaceSpec | None = None
    state_space_spec: state_action_spaces.StateActionSpaceSpec | None = None
    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None

    # LeRobot-format RL dataset dispatch (`data_loader.create_lerobot_rl_dataset`). Supported values:
    # "robocoin", "agibot_world", "agibot_beta", "molmo_yam", "xarm",
    # "robomind2", "realsource", "fineart", "hifi_umi", "human_1m", "hy_embodied", "openneodata_umi",
    # "openneodata_single", "droid", and "joint".
    lerobot_dataset_class: str | None = None
    # Datasets to load when `lerobot_dataset_class` is set. Each entry is a
    # LeRobotDatasetSpec (name, repo_id, weight, root?, keep_episode_indices?).
    # Unused when `lerobot_dataset_class == "joint"` — see `lerobot_sub_data_configs`.
    lerobot_datasets: Sequence["lerobot_rl_dataset.LeRobotDatasetSpec"] | None = None
    # Physical source-Parquet columns required by sample assembly in addition to the loader profile's
    # standard state, action, reward, termination, and indexing columns.
    lerobot_extra_parquet_columns: tuple[str, ...] = ()

    # When `lerobot_dataset_class == "joint"`: per-sub DataConfigs (already built
    # by each sub-factory's `create()` method) and the per-sub mixing weights.
    # The dispatch in `data_loader.create_lerobot_rl_dataset` recursively calls
    # itself on each sub-config to build the sub-datasets, then wraps them in a
    # `JointLeRobotDataset` with `lerobot_sub_weights` as `WeightedRandomSampler`
    # mass per sub.
    lerobot_sub_data_configs: tuple["DataConfig", ...] | None = None
    lerobot_sub_weights: tuple[float, ...] | None = None
    # Optional per-sub cap on episodes streamed during norm-stats compute. Only
    # affects `JointLeRobotDataset.iter_episodes_for_norm_stats` — training and
    # sampling are unaffected. Useful for fast initial-pass stats on large
    # mixes; None means "use all episodes from each sub".
    lerobot_sub_max_episodes_for_norm_stats: int | None = None

    # Target (height, width) for resize at video-decode time, before any
    # downstream transforms run. None keeps native resolution.
    target_image_size: tuple[int, int] | None = None

    # Start-frame subsampling stride for the LeRobot RL loader: transitions begin
    # only at `episode_start + start_stride * m`. 1 keeps every frame.
    start_stride: int = 1

    # Drop any LeRobot episode whose frame count exceeds round(this value * dataset FPS). Must be
    # positive when set; None disables this filter.
    max_episode_length_seconds: float | None = None

    # Exact subtask-instruction strings the LeRobot RL loader drops from training (the blocklist).
    # A RoboCOIN frame is dropped only when every one of its active subtask slots carries one;
    # an AgiBot frame is dropped when its per-frame prompt does. Empty disables the blocklist.
    skip_subtask_instructions: tuple[str, ...] = ()

    # Exact subtask-instruction strings training is restricted to (the allowlist), matched against
    # the same per-dataset instruction source. Empty keeps every instruction; non-empty drops every
    # frame whose instruction is absent, so a dataset carrying none of these contributes nothing.
    # The blocklist still applies on top.
    keep_subtask_instructions: tuple[str, ...] = ()

    # Per latent, the frame offsets (seconds, relative to the sample's start frame) whose prompts it reads. Set by
    # `JointLeRobotDataConfig` from the model's `latent_prompt_frame_offsets`. When set, the LeRobot RL loader also
    # emits `latent_prompts`, each latent's prompt (see `BaseLeRobotRlDataset._latent_prompts`). None emits only the
    # start frame's prompt.
    latent_prompt_frame_offsets: tuple[tuple[float, ...], ...] | None = None

    # Past-state lags, in seconds before the start frame (positive, strictly increasing), that the LeRobot RL loader
    # fetches into `observation/state_history`, in `state_history_row_order`. Lags before the episode start repeat its
    # first frame and are flagged in `observation/state_history_is_pad`. Set by `JointLeRobotDataConfig` from the
    # model's UMI proprio history; empty fetches no history.
    state_history_lag_seconds: tuple[float, ...] = dataclasses.field(
        default=(), metadata={"dataset_cache_key": "omit_if_default"}
    )
    # How those lags map onto a dataset's native frames. "exact" requires every lag to be a whole number of frames at
    # the dataset's rate and raises otherwise. "nearest_frame" snaps each lag to the nearest frame (at most half a
    # frame off), for datasets whose rate does not carry the lags (25 fps, 30000/1001 fps, off-rate Franka leaves).
    # Set by `JointLeRobotDataConfig`.
    state_history_lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = dataclasses.field(
        default="exact", metadata={"dataset_cache_key": "omit_if_default"}
    )
    # The order of the rows of `observation/state_history` and `observation/state_history_is_pad`: "most_recent_first"
    # lists the lags by ascending seconds before the start frame, "oldest_first" by descending. Set by
    # `JointLeRobotDataConfig` from the model's state-history variant.
    state_history_row_order: lerobot_rl_dataset.StateHistoryRowOrder = dataclasses.field(
        default="most_recent_first", metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Argus play-by-play step table (see `optimist_data.argus_step_tables`) whose steps prompt the episodes it
    # labels in place of this dataset's prompts. Set per sub-dataset by `JointLeRobotDataConfig.argus_step_tables_dir`.
    argus_step_table_path: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    # Lead each step of that table with the arm it describes (`StepTable.with_arm_prefixes`); the table must carry
    # `step_arms`. Set per sub-dataset by `JointLeRobotDataConfig.argus_step_arm_prefix_tables`.
    argus_step_arm_prefixes: bool = dataclasses.field(default=False, metadata={"dataset_cache_key": "omit_if_default"})
    # Prompt each sample of an episode that table labels with the episode's task caption instead of this dataset's
    # prompt. Set per sub-dataset by `JointLeRobotDataConfig.argus_step_caption_prompt_tables`.
    argus_step_caption_prompts: bool = dataclasses.field(
        default=False, metadata={"dataset_cache_key": "omit_if_default"}
    )
    # Flora subtask step table whose steps prompt the episodes it labels, drawn instead of the Argus table's with
    # probability `flora_step_probability` in episodes both label. Set per sub-dataset by
    # `JointLeRobotDataConfig.flora_step_tables_dir`.
    flora_step_table_path: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    flora_step_probability: float = dataclasses.field(default=1.0, metadata={"dataset_cache_key": "omit_if_default"})
    # Value targets toward the end of the Flora step each frame works toward (see
    # `BaseLeRobotRlDataset.use_flora_step_returns`). Set per sub-dataset by
    # `JointLeRobotDataConfig.flora_step_returns`.
    flora_step_returns: bool = dataclasses.field(default=False, metadata={"dataset_cache_key": "omit_if_default"})
    # Relabelled goals (`argus_step_tables.StepGoals`) of `flora_step_table_path`'s steps, with which samples carry
    # transitions toward the goal their prompt names (see `BaseLeRobotRlDataset.use_flora_goal_transitions`). Set
    # per sub-dataset by `JointLeRobotDataConfig.flora_step_goals_dir`.
    flora_step_goals_path: str | None = None
    # Give every latent, and the sample's prompt, one text naming the current and next steps (see
    # `BaseLeRobotRlDataset.use_now_next_prompts`). Set by `JointLeRobotDataConfig.now_next_prompts`.
    now_next_prompts: bool = dataclasses.field(default=False, metadata={"dataset_cache_key": "omit_if_default"})
    # Leave the "Next: <step>." part out of those prompts. Set by `JointLeRobotDataConfig.now_prompts_without_next`.
    now_prompts_without_next: bool = False
    # Which step those prompts name for a frame before the first step, between steps or in a dropped step (see
    # `lerobot_rl_dataset.NowNextStepRule`). Set by `JointLeRobotDataConfig.now_next_step_rule`.
    now_next_step_rule: lerobot_rl_dataset.NowNextStepRule = dataclasses.field(
        default=lerobot_rl_dataset.DEFAULT_NOW_NEXT_STEP_RULE, metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Drop start frames whose entire action chunk is motionless, measured in the unified action
    # space. None disables the filter. Offline producers that must stay supersets of the training
    # index (norm stats) clear this before building their loader.
    static_clip_filter: lerobot_rl_dataset.StaticClipFilter | None = None

    # Build the LeRobot RL loader's action chunks from the states the robot reached (the measured
    # state at the following frames, re-encoded into the unified action space) instead of the
    # commanded `action` column. Requires both unified mappings and its own norm stats.
    achieved_actions: bool = False
    # Unified action groups (e.g. "left_gripper") whose action chunks and video-conditioning actions keep
    # the commanded `action` column; requires `achieved_actions`. The state input stays the measured state.
    commanded_action_groups: tuple[str, ...] = ()
    # Unified action groups (e.g. "left_gripper") the dataset gives no usable target for: the LeRobot RL loader
    # clears their dimensions in each sample's `action_mask`, which the joint model's action loss skips. Set per
    # sub-dataset from `JointLeRobotSubSpec.unscored_action_groups`.
    unscored_action_groups: tuple[str, ...] = ()
    # Arms of the unified bimanual space (e.g. ("left",)) the dataset records nothing for, as for a single-arm robot in
    # the right slot. The LeRobot RL loader fills their groups with a placeholder pose (`fill_absent_arms_np`), and
    # they stay out of each sample's `action_mask`; `ZeroAbsentArms` zeroes their normalized inputs. Set per
    # sub-dataset by `JointLeRobotDataConfig` from the factory's `absent_arms()`.
    absent_arms: tuple[str, ...] = ()
    # Whether the loader emits each sample's `arm_present` (one flag per arm of `ARMS`). Set on every sub of a mix in
    # which any sub has absent arms, so all samples carry the same keys.
    emits_arm_present: bool = False
    # Number of poses reached before the current one that the LeRobot RL loader emits as `action_history` (oldest
    # first, built exactly like the action chunk on its step grid), plus `action_history_is_pad` for rows before the
    # episode start. Requires `achieved_actions`; 0 disables it.
    action_history_steps: int = dataclasses.field(default=0, metadata={"dataset_cache_key": "omit_if_default"})
    # Rate at which action chunks and the video-conditioning window are delivered. A LeRobot
    # dataset recorded at another fps has its state/action windows resampled onto this grid, so a
    # model trained on one rate reads a differently sampled dataset at the step timing it learned.
    # None delivers every dataset at its own fps.
    action_fps: float | None = None

    def __post_init__(self) -> None:
        for view in (*self.image_views, *self.policy_input_image_views):
            if not view.offsets:
                raise ValueError(
                    f"Image view {view.output_key!r} reached a DataConfig with empty offsets. Factories fill composite "
                    "views from the model config via `resolve_image_view_offsets`."
                )


def remap_chunk_delta_norm_stats(
    raw_stats: dict[str, _normalize.NormStats],
    *,
    source_description: str,
) -> dict[str, _normalize.NormStats]:
    """Rekey norm stats for chunk-wise-delta action training.

    Selects the "actions_chunk_delta" stats for both "actions" and "next_actions". When present,
    the independently computed "video_conditioning_actions_chunk_delta" stats are selected for
    "video_conditioning_actions". Also aliases "next_state" to "state" when not explicitly provided.

    Args:
        raw_stats: Norm stats as loaded from disk, expected to contain an "actions_chunk_delta" key.
        source_description: Human-readable origin of `raw_stats` (e.g. the assets dir), used only in the
            error message when the chunk-delta key is missing.

    Returns:
        Norm stats with "actions"/"next_actions" pointing at the chunk-delta stats and "next_state"
        aliased to "state" when absent.

    Raises:
        ValueError: If `raw_stats` has no "actions_chunk_delta" key.
    """
    action_key = "actions_chunk_delta"
    if action_key not in raw_stats:
        raise ValueError(
            f"use_chunk_wise_delta=True but '{action_key}' not found in norm stats from {source_description}. "
            f"Available keys: {list(raw_stats.keys())}. "
            f"Please recompute norm stats with chunk-wise-delta enabled."
        )

    norm_stats = {
        key: value
        for key, value in raw_stats.items()
        if key
        not in (
            "actions",
            "actions_chunk_delta",
            "next_actions",
            "video_conditioning_actions",
            "video_conditioning_actions_chunk_delta",
        )
    }
    norm_stats["actions"] = raw_stats[action_key]
    norm_stats["next_actions"] = raw_stats[action_key]
    video_action_stats = raw_stats.get("video_conditioning_actions_chunk_delta")
    if video_action_stats is not None:
        norm_stats["video_conditioning_actions"] = video_action_stats
    if "state" in norm_stats and "next_state" not in norm_stats:
        norm_stats["next_state"] = norm_stats["state"]
    return norm_stats


def field_omitted_at_default(instance: object, field: dataclasses.Field, metadata_key: str) -> bool:
    """Whether `field` is marked `metadata={metadata_key: "omit_if_default"}` and still equals its plain default.

    A key built from a dataclass's fields leaves such a field out while it is unset, so a field added later keeps the
    key of every config that does not set it. An unmarked field is never omitted; a marked one needs a plain `default`
    (a `default_factory` has no value to compare against).
    """
    if field.metadata.get(metadata_key) != "omit_if_default":
        return False
    if field.default is dataclasses.MISSING:
        raise TypeError(
            f'{type(instance).__qualname__}.{field.name} uses {metadata_key}="omit_if_default" but has no plain '
            "default to compare against."
        )
    return getattr(instance, field.name) == field.default


def normalization_scheme_of(data: "DataConfigFactory") -> NormalizationScheme:
    """The scheme `data` normalizes its actions with; a factory that offers no `normalization_scheme` z-scores."""
    return getattr(data, "normalization_scheme", "zscore")


_ACTION_LIKE_KEYS = (
    "actions",
    "next_actions",
    "video_conditioning_actions",
    "action_history",
)
_STATE_LIKE_KEYS = ("state", "next_state", "state_history")


def validate_normalization_scheme(scheme: str) -> None:
    """Refuse a normalization scheme that is neither of `NormalizationScheme`: a typo must not select z-score."""
    if scheme not in get_args(NormalizationScheme):
        raise ValueError(
            f"normalization_scheme must be 'zscore' or 'quantile', got {scheme!r}. Set it to one of the two."
        )


def validate_quantile_scheme(
    *,
    clip_normalized_bounds: Mapping[str, tuple[float, float]] | None,
    norm_stats: dict[str, _normalize.NormStats] | None,
    skip_norm_mask: Mapping[str, Sequence[int]] | None,
    action_history_steps: int,
    per_dataset_norm_stats: dict[str, dict[str, _normalize.NormStats]] | None = None,
) -> None:
    """Check what the quantile normalization scheme needs of a config.

    Every action-like key the config normalizes must be clipped at `ACTION_QUANTILE_CLIP_BOUND`, with the `next_` and
    history keys inheriting `actions`' bound as `transforms.Clip` does: the scaled values are
    centered on the range's middle, where the z-score's looser bound would let outliers through. So the bounds must
    name `actions`, and cover every other action-like key the statistics (or the action history) bring in; a bound
    that is missing is refused like one that is not 3. The state is never quantile-scaled, because the UMI features
    read the raw poses: the statistics of every state-like key, as the normalization expands them (skip mask applied,
    `next_state` and `state_history` derived or given), must be the identity (q01=-1, q99=1) in every dimension, so
    the whole state has to be in `skip_norm_mask`. That holds for the statistics of every dataset of
    `per_dataset_norm_stats` as well as for `norm_stats`.
    """
    expected_bounds = (-ACTION_QUANTILE_CLIP_BOUND, ACTION_QUANTILE_CLIP_BOUND)
    expanded_bounds = _transforms.Clip(dict(clip_normalized_bounds or {})).clip_bounds
    expanded_stats_by_source: dict[str, dict[str, _normalize.NormStats]] = {}
    if norm_stats is not None or per_dataset_norm_stats is not None:
        normalize = _transforms.Normalize(
            norm_stats,
            per_dataset_norm_stats=per_dataset_norm_stats,
            use_quantiles=True,
            quantile_scale_floor=ACTION_QUANTILE_SCALE_FLOOR,
            skip_dims=skip_norm_mask,
            action_history_steps=action_history_steps,
        )
        if normalize.norm_stats is not None:
            expanded_stats_by_source[""] = _transforms.flatten_dict(normalize.norm_stats)
        for dataset_id, dataset_stats in (normalize.per_dataset_norm_stats or {}).items():
            expanded_stats_by_source[f" of dataset {dataset_id!r}"] = _transforms.flatten_dict(dataset_stats)
    normalized_action_keys = {"actions"}
    if action_history_steps:
        normalized_action_keys.add("action_history")
    for expanded_stats in expanded_stats_by_source.values():
        normalized_action_keys.update(key for key in _ACTION_LIKE_KEYS if key in expanded_stats)
    if unclipped_keys := sorted(normalized_action_keys - set(expanded_bounds)):
        raise ValueError(
            f"normalization_scheme='quantile' clips every action-like key at {expected_bounds}, but "
            f"clip_normalized_bounds has no bound for {unclipped_keys}."
        )
    for key in _ACTION_LIKE_KEYS:
        if key in expanded_bounds and tuple(expanded_bounds[key]) != expected_bounds:
            raise ValueError(
                f"normalization_scheme='quantile' clips every action-like key at {expected_bounds}, but "
                f"clip_normalized_bounds clips {key!r} at {tuple(expanded_bounds[key])}."
            )
    for source, expanded_stats in expanded_stats_by_source.items():
        for key in _STATE_LIKE_KEYS:
            stats = expanded_stats.get(key)
            if stats is not None and not (np.all(stats.q01 == -1.0) and np.all(stats.q99 == 1.0)):
                raise ValueError(
                    f"normalization_scheme='quantile' leaves the state unscaled, but the statistics of {key!r}"
                    f"{source} are not the identity in every dimension: add the whole state to skip_norm_mask."
                )


class GroupFactory(Protocol):
    def __call__(self, model_config: _model_data_spec.ModelDataSpec) -> _transforms.Group:
        """Create a group."""


def _rounded_offsets(offsets: Iterable[float]) -> tuple[float, ...]:
    """Round to microseconds so float-sum drift never reads as a model/data disagreement; filled views get these values."""
    return tuple(round(offset, 6) for offset in offsets)


def _resolve_view(
    view: image_view_config.ImageViewConfig, model_offsets: tuple[float, ...] | None, model_name: str
) -> image_view_config.ImageViewConfig:
    if model_offsets is None:
        if view.offsets:
            return view
        raise ValueError(
            f"ImageViewConfig(output_key={view.output_key!r}) has empty offsets and the model config ({model_name}) "
            "does not define offsets for that view."
        )
    if not view.offsets:
        return dataclasses.replace(view, offsets=model_offsets)
    if _rounded_offsets(view.offsets) != model_offsets:
        raise ValueError(
            f"ImageViewConfig(output_key={view.output_key!r}) offsets {view.offsets} disagree with the model "
            f"config's {model_offsets}. Fix one side, or leave the view offsets empty to derive them."
        )
    return view


def resolve_image_view_offsets(
    image_views: Sequence[image_view_config.ImageViewConfig], model_config: object
) -> tuple[image_view_config.ImageViewConfig, ...]:
    """Fill empty view offsets from the model's `image_view_offsets` and cross-check explicit ones against it.

    Views with empty offsets take the model's offsets for their key; explicit offsets must agree
    with them to the microsecond, so a model/data timing mismatch fails at config time instead of
    training on misaligned frames. Views for keys the model does not define, or under models
    without `image_view_offsets` (pi0-style configs), pass through unchanged; an empty-offset
    view that cannot be derived raises.
    """
    model_offsets_by_key = {
        key: _rounded_offsets(offsets) for key, offsets in getattr(model_config, "image_view_offsets", {}).items()
    }
    model_name = type(model_config).__name__
    return tuple(_resolve_view(view, model_offsets_by_key.get(view.output_key), model_name) for view in image_views)


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    def has_estimated_arm_placement(self) -> bool:
        """Whether the dataset places its two arm bases relative to each other from an estimate.

        An estimate comes from somewhere other than the recorded data, such as a camera image or a robot description.
        `TrainConfig` then rejects models that read where the arms are relative to each other; chunk deltas and action
        history are taken per arm and do not depend on the placement.
        """
        return False

    def has_uncorrected_instructions(self) -> bool:
        """Whether some of the dataset's language instructions are known to be wrong and not corrected yet.

        `TrainConfig` then rejects video training on it; models that train no video may still train on it.
        """
        return False

    def absent_arms(self) -> tuple[str, ...]:
        """Arms of the unified bimanual space the dataset records nothing for, e.g. ("left",) for a single-arm robot
        mapped into the right slot.

        Takes effect only as a sub of `JointLeRobotDataConfig`, whose loader fills those arms with a placeholder pose
        and leaves them out of `action_mask`. `TrainConfig` then requires a model that reads actions or state to be a
        joint video model with `mask_absent_arms`, and rejects value training and the experts' UMI state history
        (`expert_history.state`), which `mask_absent_arms` cannot mask.
        """
        return ()

    def commanded_action_delay_seconds(self, spec: "lerobot_rl_dataset.LeRobotDatasetSpec") -> float:
        """How much earlier than its frame to read `spec`'s commanded gripper (negative: later), so that its gripper
        command leads the fingers' motion in the video by the same time as in the YAM datasets.

        Measured per dataset as the lag from a gripper command switch to the fingers starting to move in the wrist
        camera; YAM's median is 55 ms, and each dataset's delay is its own median minus that. Takes effect only as a
        sub of `JointLeRobotDataConfig` with `achieved_actions` and `commanded_action_groups`, where the action columns
        feed only the commanded grippers.
        """
        del spec
        return 0.0

    def keeps_windows_without_actions(self) -> bool:
        """Whether the dataset keeps windows in which the arms have no usable pose, so the pose dimensions of their
        state and actions are NaN (gripper openings may still be recorded).

        `TrainConfig` then rejects models that read actions, values or state on it; video models that read none of
        them may train on it.
        """
        return False

    def reads_commands_as_state(self) -> bool:
        """Whether the dataset reads episodes whose recorded "measured" state is really the command.

        The command runs ahead of the arm, so actions taken from it do not show what the arm did. `TrainConfig` then
        rejects training actions or values on it; models that train neither, including video models that read the
        state, may read it.
        """
        return False

    @abc.abstractmethod
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the concrete DataConfig consumed by the data loader.

        This is the shared contract for every per-dataset factory: subclasses wire up the
        dataset-specific repack/transform pipeline and fill in the returned DataConfig.

        Args:
            assets_dirs: Root directory for norm-stats / asset lookup (overridden by
                `assets.assets_dir` when it is set).
            model_config: Model config the transforms adapt to.
            load_norm_stats: If False, skip loading norm stats (e.g. before they are computed).

        Returns:
            A fully-specified DataConfig for the data loader to build the dataset from.
        """

    def resolve_asset_id(self) -> str | None:
        """`assets.asset_id`, falling back to `repo_id`."""
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        return self.assets.asset_id or repo_id

    def load_norm_stats_or_none(
        self,
        assets_dirs: pathlib.Path,
        asset_id: str | None,
        *,
        load_norm_stats: bool,
        use_chunk_wise_delta: bool = False,
    ) -> dict[str, _normalize.NormStats] | None:
        """Load norm stats from `assets.assets_dir` (falling back to `assets_dirs`), gated by `load_norm_stats`.

        Args:
            assets_dirs: Fallback assets root used when `assets.assets_dir` is unset.
            asset_id: Sub-directory identifying the robot platform's stats; None returns None.
            load_norm_stats: If False, skip loading and return None.
            use_chunk_wise_delta: If True, remap the loaded stats for chunk-wise-delta actions
                (see `remap_chunk_delta_norm_stats`).

        Returns:
            The norm stats dict, or None when disabled or absent.
        """
        if not load_norm_stats:
            return None
        return self._load_norm_stats(
            epath.Path(self.assets.assets_dir or assets_dirs),
            asset_id,
            use_chunk_wise_delta=use_chunk_wise_delta,
        )

    def _load_norm_stats(
        self,
        assets_dir: epath.Path,
        asset_id: str | None,
        *,
        use_chunk_wise_delta: bool = False,
    ) -> dict[str, _normalize.NormStats] | None:
        """Load norm stats for `asset_id` under `assets_dir` (None if absent); remap to chunk-delta keys when requested."""
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            raw_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
            return None

        if not use_chunk_wise_delta:
            return raw_stats
        return remap_chunk_delta_norm_stats(raw_stats, source_description=data_assets_dir)


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"
    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()
    rl_mode: bool = False

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Select a synthetic loader and forward its image-view and RL-mode contracts."""
        image_views = resolve_image_view_offsets(self.image_views, model_config)
        return DataConfig(repo_id=self.repo_id, image_views=image_views, rl_mode=self.rl_mode)
