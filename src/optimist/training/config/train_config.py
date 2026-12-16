"""Top-level training configuration dataclass."""

from collections.abc import Callable
import dataclasses
import hashlib
import math
import pathlib
from typing import Any, Literal

import etils.epath as epath
import flax.nnx as nnx
import tyro

import optimist.shared.nnx_utils as _nnx_utils
import optimist.training.optimizer as _optimizer
import optimist.training.weight_loaders as weight_loaders
from optimist.value_functions.value_function import IQLReadoutValueFunctionConfig
import optimist.video_prediction.joint.config as _joint_config
import optimist_core.image_view_config as image_view_config
from optimist_data.data_config import DataConfigFactory
from optimist_data.data_config import FakeDataConfig
from optimist_data.data_config import Filter
from optimist_data.data_config import ValidationMode
from optimist_data.data_config import resolve_image_view_offsets
from optimist_data.data_configs import joint as _joint_data_config
from optimist_data.data_configs.abc import AbcLeRobotDataConfig
from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig
from optimist_data.data_configs.worldengine import WorldEngineLeRobotDataConfig
import optimist_data.latent_queue as _latent_queue
import optimist_data.lerobot_rl_dataset as _lerobot_rl_dataset
from optimist_data.rolling_fragments import mix as _rolling_fragment_mix


def _dataset_factories(data: DataConfigFactory) -> list[DataConfigFactory]:
    """The factories of `data`'s joint sub-datasets, or `data` itself when it is not a joint mix."""
    return [sub_spec.factory for sub_spec in getattr(data, "sub_datasets", ())] or [data]


def _has_step_table_prompts(data: DataConfigFactory, factory: DataConfigFactory) -> bool:
    """Whether the joint mix `data` prompts `factory`'s episodes with a step table."""
    return isinstance(data, _joint_data_config.JointLeRobotDataConfig) and (
        getattr(factory, "dataset_kind", None) in data.step_table_names()
    )


def _uses_abc_video_subtask_prompts(data: DataConfigFactory) -> bool:
    """Whether `data`, or any of its joint sub-dataset factories, uses ABC subtask prompts in BC mode."""
    return any(
        isinstance(factory, AbcLeRobotDataConfig) and factory.subtask_prompts and not factory.rl_mode
        for factory in _dataset_factories(data)
    )


def _trains_video(model: _joint_config.JointVideoModelConfig) -> bool:
    """Whether `model` trains video generation."""
    return model.video_loss_weight > 0


def _trains_joint_values(model: _joint_config.JointVideoModelConfig) -> bool:
    """Whether `model` trains its value function."""
    return model.value_function_config is not None and model.value_loss_weight > 0


def _trains_actions_or_values(model: _joint_config.JointVideoModelConfig) -> bool:
    """Whether a run trains actions or values, and so reads the data's actions and state."""
    return model.predict_actions or _trains_joint_values(model)


def _reads_state_or_actions(model: _joint_config.JointVideoModelConfig) -> bool:
    """Whether `model` needs the data's state or actions in every sample beyond training actions or values: its
    proprio, gripper tokens (unless it hides them from the samples without gripper openings), or action-conditioned
    video."""
    return (
        model.proprio_dim is not None
        or (model.video_gripper_conditioning and not model.mask_absent_grippers)
        or model.action_gripper_conditioning
        or model.video_conditions_on_actions
    )


def _reads_cross_arm_geometry(model: _joint_config.JointVideoModelConfig) -> bool:
    """Whether `model` reads where the two arms are relative to each other.

    It does through the experts' relative gripper pose and UMI proprio (each gripper's pose in the other's frame, now
    and at every lag) and through the backbone's full-state proprio (`proprio_dim`); its gripper-only proprio does not.
    """
    return (
        model.expert_relative_gripper_pose_conditioning
        or model.expert_history.state is not None
        or model.proprio_dim is not None
    )


def validate_video_view_contract(data: DataConfigFactory, model: _joint_config.JointVideoModelConfig) -> None:
    """Check a joint video model's video views against the data factory's image views.

    Views resolve against the model's `image_view_offsets` (`resolve_image_view_offsets` fills
    empty offsets and rejects disagreeing ones), then the modes that read the prediction view
    require it to exist: `video_conditions_on_actions` computes its eligibility mask from it, and
    `dataset_t0` VAE-encodes it into the value expert's video slot, so its frame count must equal
    `pred_num_frames`.
    """
    if not isinstance(model, _joint_config.JointVideoModelConfig):
        return
    image_views = resolve_image_view_offsets(tuple(getattr(data, "image_views", ())), model)
    prediction_view = next((view for view in image_views if view.output_key == "prediction_video"), None)
    if model.video_conditions_on_actions and prediction_view is None:
        raise ValueError(
            "video_conditions_on_actions=True requires a 'prediction_video' image view in the data config."
        )
    if model.expert_video_conditioning == "dataset_t0":
        if prediction_view is None:
            raise ValueError(
                "expert_video_conditioning='dataset_t0' requires a 'prediction_video' image view in the data config."
            )
        if len(prediction_view.offsets) != model.pred_num_frames:
            raise ValueError(
                "expert_video_conditioning='dataset_t0' requires len(prediction_video view offsets) == "
                f"model.pred_num_frames; got {len(prediction_view.offsets)} offsets vs pred_num_frames="
                f"{model.pred_num_frames}."
            )


_CROSS_ARM_POSE_READERS: tuple[tuple[str, Callable[[_joint_config.JointVideoModelConfig], bool]], ...] = (
    (
        "expert_relative_gripper_pose_conditioning=True",
        lambda model: model.expert_relative_gripper_pose_conditioning,
    ),
    ("expert_history.state", lambda model: model.expert_history.state is not None),
)


def validate_expert_arm_pose_contract(data: DataConfigFactory, model: _joint_config.JointVideoModelConfig) -> None:
    """Check that the experts' arm-pose features read an unnormalized state.

    The projected-gravity and relative-gripper-pose features are computed in the model from the
    state's absolute EEF positions and orientation quaternions, so normalization must skip those dims.
    The UMI proprio additionally reads the grippers (and its state history, normalized like the state), so
    it needs every state dim skipped.
    WorldEngine is rejected under the relative gripper pose and under the UMI proprio, which holds the same
    cross-arm poses (each gripper's pose in the other's frame, now and at every lag), unless its arm placement is
    audited: otherwise the spacing between its two arm bases is not known, so the right gripper's pose in the left
    gripper's frame would be wrong. So is ABC-130k projected through forward kinematics under either, unless it takes
    `ee_pose_only` or places every episode from its row of a rig table: only its pose-logged episodes otherwise
    calibrate their 0.61 m or 0.80 m arm spacing, and the rest take the published 0.62 m model's.
    """
    if not isinstance(model, _joint_config.JointVideoModelConfig):
        return
    factories = _dataset_factories(data)
    for reader, is_read in _CROSS_ARM_POSE_READERS:
        if not is_read(model):
            continue
        if any(
            isinstance(factory, WorldEngineLeRobotDataConfig) and factory.has_estimated_arm_placement()
            for factory in factories
        ):
            raise ValueError(
                f"{reader} cannot train on WorldEngine with its estimated arm placement: its right arm base "
                "position is not calibrated, so the right gripper's pose relative to the left one would be wrong."
            )
        if any(
            isinstance(factory, AbcLeRobotDataConfig)
            and factory.apply_forward_kinematics
            and not factory.ee_pose_only
            and factory.rig_table_path is None
            for factory in factories
        ):
            raise ValueError(
                f"{reader} needs ee_pose_only=True on ABC-130k (or a rig_table_path that places every episode): "
                "only its pose-logged episodes calibrate the spacing between the arm bases, so the right gripper's "
                "pose relative to the left one would be wrong on the others."
            )
    if model.expert_history.state is not None:
        required_dims = set(range(_joint_config.UNIFIED_STATE_DIM))
        reading = "The experts' UMI proprio reads the whole state, so skip_norm_mask['state'] must include every dim"
    elif model.expert_projected_gravity_conditioning or model.expert_relative_gripper_pose_conditioning:
        pose_slices = (
            _joint_config.UNIFIED_STATE_LEFT_POSITION_SLICE,
            _joint_config.UNIFIED_STATE_RIGHT_POSITION_SLICE,
            _joint_config.UNIFIED_STATE_LEFT_ORIENTATION_SLICE,
            _joint_config.UNIFIED_STATE_RIGHT_ORIENTATION_SLICE,
        )
        required_dims = {dim for pose_slice in pose_slices for dim in range(pose_slice.start, pose_slice.stop)}
        reading = (
            "The experts' arm-pose features read absolute EEF poses from the state, so skip_norm_mask['state'] "
            "must include every pose dim"
        )
    else:
        return
    skip_norm_mask = getattr(data, "skip_norm_mask", None) or {}
    missing_dims = sorted(required_dims - set(skip_norm_mask.get("state", ())))
    if missing_dims:
        raise ValueError(f"{reading}; missing {missing_dims}.")


def validate_history_contract(data: DataConfigFactory, model: _joint_config.JointVideoModelConfig) -> None:
    """Check that the history the data loads or accepts is exactly what the model's `expert_history` reads.

    The loader fetches and normalizes `data.action_history_steps` past poses for the flow expert's action history and
    for nothing else. Without this check a history longer or shorter than the expert reads fails only at the first
    training step, and a history nobody reads is loaded and then ignored.

    Training data (`JointLeRobotDataConfig`) must also build that history from achieved actions, in the frame the
    action space's chunk deltas use. Serving data (`YamMotInferenceDataConfig`) is checked without its trainer: its
    steps and frame must be the served model's, and its commanded action groups must be groups of its action space.
    Other data factories cannot carry a history.
    """
    history = (
        model.expert_history
        if isinstance(model, _joint_config.JointVideoModelConfig)
        else _joint_config.ExpertHistoryConfig()
    )
    action = history.action
    action_history_steps = getattr(data, "action_history_steps", 0)
    read_steps = 0 if action is None else action.steps
    if action_history_steps != read_steps:
        if action is None:
            raise ValueError(
                f"data.action_history_steps={action_history_steps} loads an action history that no flow expert reads, "
                "because model.expert_history has no action part. Set expert_history.action or action_history_steps=0."
            )
        if action_history_steps == 0:
            raise ValueError(
                f"The flow expert reads {read_steps} action-history steps (expert_history.action), but "
                "data.action_history_steps is 0, so the batches carry no action history. Set action_history_steps to "
                f"{read_steps} or leave expert_history.action unset."
            )
        raise ValueError(
            f"data.action_history_steps={action_history_steps} must equal expert_history.action.steps={read_steps}."
        )
    if isinstance(data, _joint_data_config.JointLeRobotDataConfig):
        if action is not None and not data.achieved_actions:
            raise ValueError(
                "expert_history.action builds its steps like the action chunk, from the poses the robot reached, so "
                "the data needs achieved_actions=True."
            )
        _validate_history_frame(action, data.action_space_spec.chunk_delta_frame)
    elif isinstance(data, YamMotInferenceDataConfig):
        _validate_history_frame(action, data.action_space_spec.chunk_delta_frame)
        if action is not None:
            action_groups = {group.name for group in data.action_space_spec.dimensions}
            if unknown_groups := sorted(set(data.commanded_action_groups) - action_groups):
                raise ValueError(
                    f"The served action history's commanded_action_groups {unknown_groups} are not groups of its "
                    f"action space ({sorted(action_groups)})."
                )
    elif action is not None or history.state is not None:
        raise ValueError(
            f"{type(data).__name__} cannot carry the expert history of the model. "
            "Use JointLeRobotDataConfig for training or YamMotInferenceDataConfig for serving."
        )


def _validate_history_frame(action: _joint_config.ActionHistorySpec | None, chunk_delta_frame: str) -> None:
    """Check that the action history's frame is the one the data's action space expresses chunk deltas in."""
    if action is not None and action.frame != chunk_delta_frame:
        raise ValueError(
            f"expert_history.action.frame={action.frame!r} must equal the action space's "
            f"chunk_delta_frame={chunk_delta_frame!r}: the history rows are chunk deltas in that frame."
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # The joint video, action and value model.
    model: _joint_config.JointVideoModelConfig
    # Project name.
    project_name: str = "optimist"
    # Experiment name (defaults to config name).
    exp_name: str | None = None

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Storage precision of the Adam optimizer state (mu/nu moments). Default fp32; "bfloat16"
    # halves optimizer-state memory (the largest single consumer at 2x the params) at the cost
    # of lower-precision moment estimates. Trainable master weights remain fp32.
    optimizer_state_dtype: Literal["float32", "bfloat16"] = "float32"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    # Whether training logs gradient norms; optimizer clipping remains independently configured.
    compute_grad_norm_metrics: bool = True
    ema_decay: float | None = None

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size across all devices.
    batch_size: int = 32
    # Micro-batches per optimizer update. `batch_size` stays the effective batch: each train step splits it
    # into this many equal micro-batches, accumulates their gradients inside the compiled step, and applies
    # one optimizer update, so step counts, schedules, the loader and checkpoints are unchanged. Trades step
    # time for activation memory (peak HBM scales with `batch_size / gradient_accumulation_steps`).
    gradient_accumulation_steps: int = 1
    # Number of workers to use for the data loader.
    num_workers: int = 2
    prefetch_factor: int = 2
    # Per-host samples each LeRobot DataLoader worker assembles into one batch; it must divide the per-host
    # batch, which concatenates consecutive worker batches. Each worker holds up to `prefetch_factor` finished
    # batches in shared memory, so this caps that memory at `num_workers * prefetch_factor` worker batches
    # regardless of `batch_size`. None assembles whole per-host batches.
    dataloader_worker_batch_size: int | None = None
    # Optional directory for the single read-only mmap that shares large derived per-frame arrays
    # across DataLoader workers. None uses /dev/shm when available.
    data_loader_shared_array_directory: str | None = None
    data_loader_shared_array_minimum_free_bytes: int = 0
    # Optional host-local cache for the fully constructed LeRobot dataset descriptor and its
    # immutable shared-array mmap files. Rolling plans provide a content-addressed cache key.
    data_loader_dataset_cache_directory: str | None = None
    # Optional shared mirror of `data_loader_dataset_cache_directory` entries (e.g. a same-region gs://
    # directory). A host missing an entry downloads it from here before building, and a host that builds an
    # entry uploads it. Descriptors store absolute paths, so hosts must use the same cache directory path.
    data_loader_dataset_cache_mirror: str | None = None

    # When True, joint LeRobot datasets draw a deterministic without-replacement
    # permutation (each frame once per epoch, reshuffled per epoch from `seed`) instead
    # of the weighted-with-replacement balanced sampler. Ignores per-sub mixing weights,
    # so each sub's share follows its natural size. No-op for non-joint loaders, which
    # already sample without replacement.
    joint_sampler_without_replacement: bool = False

    # Read pre-encoded batches from this queue instead of running the data pipeline, pixel augmentation
    # and VAE encode on the trainer's hosts. `scripts/produce_latent_bundles.py` fills it by running
    # this config's data path (its rolling-fragment plan, if set) and encode.
    latent_queue: _latent_queue.LatentQueueConfig | None = None
    # A fixed set of held-out batches, encoded by the producers like `latent_queue`'s from held-out episodes and never
    # consumed, whose loss the trainer logs every `heldout_loss_interval` steps (`heldout/val/...`) beside the loss of
    # the first training batch it read (`heldout/train/...`), so overfitting shows as the two curves parting. The
    # trainer reads the first `heldout_loss_num_batches` batches of its host's bundles on every start.
    heldout_loss_queue: _latent_queue.LatentQueueConfig | None = None
    heldout_loss_interval: int = 0
    heldout_loss_num_batches: int = 1
    # Allow action training on BC-mode ABC subtask prompts, imitating the mistake, adjust and reset frames that keep
    # their episode's task prompt.
    train_actions_on_abc_video_prompts: bool = False

    # Exact without-replacement transition sampling from a rolling local fragment cache.
    # Catalogs and host plans are built ahead of launch with
    # `scripts/build_rolling_fragment_catalog.py`.
    rolling_fragment_seed: int = 0
    # Extra catalog copies of the starts inside chosen windows (see `RollingFragmentUpsampling`). A tuple upsamples
    # several window sets, each with its own number of copies; a start inside more than one gets the largest
    # `num_extra_copies`. Applied after `rolling_fragment_dataset_balance`, to the starts it keeps. None adds none.
    rolling_fragment_upsampling: (
        _rolling_fragment_mix.RollingFragmentUpsampling
        | tuple[_rolling_fragment_mix.RollingFragmentUpsampling, ...]
        | None
    ) = None
    # Per-sub-dataset thinning of the catalog's eligible starts (see `RollingFragmentDatasetBalance`), before any
    # upsampling copies are added. None keeps all.
    rolling_fragment_dataset_balance: _rolling_fragment_mix.RollingFragmentDatasetBalance | None = None
    rolling_fragment_catalog_path: str | None = None
    # The catalog the experts' frozen UMI proprio statistics (`model.expert_history.state.scaling_path`) were computed
    # over, when it is not this run's own `rolling_fragment_catalog_path`: a run that keeps the statistics of the run
    # it warm-starts its experts from, so that they read their state history at the scaling they trained under.
    # `validate_expert_proprio_statistics` then requires the statistics to record this catalog. None binds them to
    # `rolling_fragment_catalog_path`.
    expert_proprio_stats_catalog_path: str | None = None
    # The normalization statistics (`norm_stats.json`) the experts' frozen UMI proprio statistics were computed beside,
    # when they are not this run's own: a run that changes only its action statistics keeps the proprio statistics,
    # which read the unnormalized state. `validate_expert_proprio_statistics` then requires the proprio statistics to
    # record this path and its state statistics to equal this run's. None binds them to the run's own statistics.
    expert_proprio_stats_norm_stats_path: str | None = None
    rolling_fragment_epoch_plan_path: str | None = None
    # Optional directory of prejoined per-process bundles emitted beside the catalog and plan.
    # When set, workers load only their assigned fragments instead of reconstructing the full catalog.
    rolling_fragment_host_runtime_directory: str | None = None
    rolling_fragment_cache_root: str | None = None
    # Refill starts at low and stops at target remaining transitions.
    rolling_fragment_low_transitions: int = 100_000
    rolling_fragment_target_transitions: int = 120_000
    # Training pauses below this level while unmaterialized fragments remain.
    rolling_fragment_emergency_transitions: int = 80_000
    # Maximum time to wait for the initial rolling working set before constructing the data loader.
    rolling_fragment_startup_timeout_seconds: float = 2 * 60 * 60
    # Zero sets the static ceiling to filesystem capacity minus mandatory free space; runtime
    # additionally tightens it from live free space so unrelated disk use is always accounted for.
    rolling_fragment_cache_high_bytes: int = 0
    # Bounded cache for raw-online source videos. These payloads are staged on demand for active
    # leases instead of being pinned by every fragment until its final transition is sampled.
    # None lets unpinned raw videos use all space above the mandatory free-space floor. Zero
    # disables retention after the active lease is released.
    rolling_fragment_video_cache_bytes: int | None = 16 * 1024**3
    # Optional larger backing cache for raw-online videos on the host boot filesystem. The RAM cache
    # remains the hot tier; a miss there promotes from this cache before falling back to GCS.
    rolling_fragment_video_backing_cache_root: str | None = None
    # None enables a floor-only backing cache with no separate byte ceiling.
    rolling_fragment_video_backing_cache_bytes: int | None = 0
    rolling_fragment_video_backing_cache_minimum_free_bytes: int = 0
    # Free-space floor that staging may never consume.
    rolling_fragment_mandatory_free_bytes: int = 80 * 1024**3
    # When false, num_train_steps may cover only a prefix of the epoch plan. The plan consumes the
    # synchronized whole-batch prefix and may omit each host's incomplete tail.
    rolling_fragment_require_full_epoch: bool = True
    # When an epoch's plan completes, start the next epoch's deterministic plan and keep the model and optimizer state.
    # Requires rolling fragments and `rolling_fragment_require_full_epoch=False`.
    rolling_fragment_repeat_epochs: bool = False
    # At exactly this legacy checkpoint step, resume model and optimizer state while starting the
    # rolling-fragment sampler from a fresh shuffle. Later checkpoints resume their new sampler
    # sidecars strictly, including automatic recovery after preemption.
    rolling_fragment_reset_on_resume_step: int | None = None
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000
    # Debugging option: if True, reuse the first training batch for every step instead of
    # advancing the data loader. This is useful for isolating data-pipeline memory growth
    # from train-step memory growth.
    debug_reuse_single_batch: bool = False

    # How often (in steps) to log training metrics.
    log_interval: int = 1000
    # How often (in steps) to log the more verbose, slower-changing metrics
    # (batch input statistics and timing summaries). These are logged on a
    # coarser cadence than `log_interval` to keep wandb traffic down.
    verbose_log_interval: int = 2000
    # How often (in steps) to save checkpoints.
    save_interval: int = 10000
    # How often (in steps) to generate validation plots.
    plot_interval: int = 50000
    # Number of validation trajectories to use for plotting.
    num_val_trajectories: int = 3
    # When >0, in `--validate_only`, also pull this many trajectories from the
    # training split (re-creating the data factory with `discover_split="train"`)
    # and run them through the same plot pipeline tagged with a `train_seen`
    # prefix. Lets you sanity-check whether the model fits training data.
    num_val_train_trajectories: int = 0
    val_batch_size: int = 32
    # Subsample factor for validation value-vs-MC plots. Predictions and MC
    # targets are taken every `val_prediction_stride`-th frame of the trajectory
    # (after `max_trajectory_frames` truncation).
    val_prediction_stride: int = 5
    # Raw T_traj above which a trajectory switches to `val_long_trajectory_stride`
    # instead of `val_prediction_stride`. Caps peak host RAM for the rare very
    # long trajectories without making short ones unnecessarily sparse.
    val_long_trajectory_threshold: int = 700
    val_long_trajectory_stride: int = 10
    # Diagnostic: when >0, `--validate_only` additionally loads this many
    # training-style batches through the model's `compute_loss(train=False)`
    # without taking any optimizer steps, and logs per-batch loss to wandb.
    # Sanity-checks that the restored checkpoint reproduces the low MSE seen
    # during training (i.e. that the ckpt → model handoff is intact).
    num_train_loss_eval_batches: int = 0
    # Batch size used for the `num_train_loss_eval_batches` diagnostic.
    train_loss_eval_batch_size: int = 8
    # Step cadence for sampling actions from the current training batch and
    # logging their error against the target action chunk. Zero disables it.
    val_action_gen_interval: int = 0
    # When True, run the action-generation diagnostic on a disjoint held-out `discover_split="val"`
    # set (logged under `val/`) instead of the current training batch. Requires
    # `val_action_gen_interval > 0` and training data with `discover_split="train"`.
    val_action_gen_holdout: bool = False
    # Step cadence for sampling video latents from the current training batch
    # and logging their error against the encoded target. Zero disables it.
    val_video_gen_interval: int = 0
    # Checkpoints matching step % keep_period == 0 will be preserved.
    keep_period: int | None = 100000

    # JAX profiler trace capture. When `profile_log_dir` is set, the train loop
    # will call `jax.profiler.start_trace` at step `profile_skip_steps` and
    # `stop_trace` after `profile_num_steps` more steps. Each captured step is
    # wrapped in `StepTraceAnnotation`. Use a GCS path for multi-host so all
    # processes can write.
    profile_log_dir: str | None = None
    profile_skip_steps: int = 50
    profile_num_steps: int = 3

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False
    # Replay an interrupted trainer's existing latent queue from its first batch before any checkpoint.
    # Supply the original seed and initial weights again.
    recover_initial: bool = False
    # On resume, restore only the train-state entries the current model has, ignoring others the checkpoint holds
    # (e.g. modules removed since it was saved, with their optimizer and EMA state). Every entry the model has must
    # still be in the checkpoint. Honored by `scripts/train_value_function.py` only.
    resume_partial_restore: bool = False
    # If true, run validation only on existing checkpoints without training.
    validate_only: bool = False
    # Checkpoint steps a `validate_only` run evaluates. Empty validates every saved step; otherwise only
    # these steps, each of which must be saved.
    validate_only_steps: tuple[int, ...] = ()
    # If set, overrides the computed checkpoint_dir. Useful for validate_only mode when
    # the checkpoint is stored in a non-standard location.
    checkpoint_dir_override: str | None = None
    # Which validation branches to run. "value_and_video" runs both value-plot and
    # video-grid validation; "value_only" / "video_only" run a single branch;
    # "disabled" suppresses periodic validation entirely. Must be compatible with
    # the model type (validated by validate_config in train_value_function.py).
    validation_mode: ValidationMode = "value_and_video"
    # Allow validation of older checkpoints whose parameter tree omits current
    # non-deserialized placeholder leaves.
    validation_partial_restore: bool = False
    # Condition video validation on an action chunk sampled from the model's own action expert
    # rather than the dataset's recorded actions. Needed whenever the recorded actions do not
    # describe the behavior under test — e.g. hand-posed initial conditions, whose episodes carry
    # no motion at all and would otherwise instruct the model to hold still. Requires a model with
    # predict_actions=True.
    video_validation_actions_from_action_expert: bool = False
    # Optional registered config whose transformed validation action chunks replace the target
    # dataset's actions during video generation. This is mutually exclusive with sampling from the
    # action expert and is intended for controlled cross-dataset generation diagnostics.
    video_validation_action_reference_config_name: str | None = None
    # Number of trajectories to draw from the reference config. Video validation selects
    # `video_validation_starts_per_trajectory` starts per trajectory; the resulting chunks are
    # deterministically shuffled by `seed`.
    video_validation_action_reference_num_trajectories: int = 8
    # Clip substituted action-expert or reference chunks to the target data config's normalized
    # action bounds before the video backbone consumes them.
    video_validation_clip_actions: bool = False
    # Control the text padding mask passed to the backbone cross-attention during video validation.
    video_validation_text_mask_mode: Literal["dataset", "ones"] = "dataset"
    # How much of the conditioning action window video generation may see, in seconds, for a model
    # trained on a mixture of conditioning durations. None uses the longest duration it trained on;
    # 0.0 generates from the instruction and observation alone. Only the durations the model
    # trained on are on-distribution.
    video_validation_action_conditioning_seconds: float | None = None
    # Durations, in seconds, at which video validation generates in turn from each restored checkpoint, so
    # one pass over the checkpoints compares them. Each duration logs under its own wandb key, and all
    # share one sampler noise. Empty generates once at `video_validation_action_conditioning_seconds`, which
    # a non-empty sweep replaces. The model must have trained on a mixture of durations, and every value
    # must lie within the longest of them.
    video_validation_action_conditioning_seconds_sweep: tuple[float, ...] = ()
    # Starts sampled per validation trajectory. One start selects the first eligible retained frame;
    # larger counts select evenly spaced interior frames. Several starts only make sense when the
    # observation moves with them: a dataset whose episodes are a single held still (hand-collected
    # initial conditions) shows the same frame at every start, while later starts pair that frame
    # with action chunks from later in the trajectory.
    video_validation_starts_per_trajectory: int = 3
    # Videos generated per start from identical conditioning, differing only in the noise the
    # sampler starts from. More than one shows how much of the prediction the conditioning pins
    # down, and costs a full generation each.
    video_validation_samples_per_start: int = 1
    # Show the recorded future frames alongside the generated videos. Disable for validation inputs
    # that are initial conditions without recorded futures: their repeated still is loader
    # scaffolding, not a ground truth, and should not be presented as one.
    video_validation_show_ground_truth: bool = True

    # If true, will enable wandb logging.
    wandb_enabled: bool = True
    # If true, when resuming from checkpoint, create a new wandb run instead of resuming the
    # existing one recorded in wandb_id.txt. The new run's id overwrites wandb_id.txt.
    new_wandb_run: bool = False

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    # Train-state paths matching this regex remain replicated instead of being
    # FSDP-sharded. Useful for small frozen modules whose sharded compute costs
    # more than the additional replicated storage.
    fsdp_replicate_path_regex: str | None = None

    # When an array's largest FSDP-divisible axes are equal in size (e.g. square kernels), shard the first of them
    # instead of the last (see `sharding.fsdp_sharding`). On TPU, XLA reduces the gradient of a weight sharded into
    # 128-wide slices of its minor axis with a full all-reduce and a slice instead of a reduce-scatter.
    fsdp_prefer_leading_axis: bool = False

    # Number of devices in the tensor-parallel mesh axis. When > 1, the expert and LTX FFN and
    # attention weights are sharded Megatron-style across this axis (see `sharding.fsdp_sharding`),
    # which shards the full-width FFN activation and lowers per-chip HBM. Total devices must be divisible by
    # `fsdp_devices * tensor_parallelism`.
    tensor_parallelism: int = 1

    # Set to True when running on TPU pod slices (multi-host). Initializes JAX distributed runtime.
    tpu_run: bool = False
    # Set to True when launching one process per node under SLURM (multi-node GPU). Initializes the
    # JAX distributed runtime, which reads the coordinator address and process ranks from the SLURM
    # environment, so the launcher needs no extra plumbing beyond `srun --ntasks-per-node=1`. Processes spread
    # over several SLURM jobs set `JAX_COORDINATOR_ADDRESS`, `JAX_NUM_PROCESSES`, `JAX_PROCESS_ID` and
    # `JAX_LOCAL_DEVICE_IDS` instead (see `sharding.initialize_mesh`).
    slurm_run: bool = False

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def video_latent_encoding_fingerprint(self) -> str:
        """Fingerprint of everything that decides the latents a latent-queue producer encodes for this config.

        Producers stamp it on every bundle and the trainer rejects bundles whose fingerprint differs. It is
        the model's `video_latent_encoding_fingerprint`, extended with the data config's `camera_crop` when
        one is set, since the crop changes the pixels that are encoded. A tile-aspect crop's geometry is named
        too: bundles from before crop windows took their tile's aspect ratio held squeezed cameras, which a
        `frame_aspect` crop (the geometry those bundles were produced under) still describes, so its fingerprint
        is unchanged.

        A `now_next_step_rule` other than the default extends it as well: bundles carry the text features the
        producer encoded from its prompts, and the rule decides which step those prompts name for a frame outside
        every step, so a producer on the other rule would feed the trainer other prompts. The default rule leaves the
        fingerprint as it was.

        Now/next video and action queues identify the mask width so an old five-slot producer cannot
        feed a single-slot trainer. Flora step returns have always required a single slot.
        """
        extra_fields: tuple[Any, ...] = ()
        camera_crop = getattr(self.data, "camera_crop", None)
        if camera_crop is not None:
            extra_fields = (camera_crop,)
            if camera_crop.geometry == "tile_aspect":
                extra_fields = (*extra_fields, "tile_aspect_crop_windows")
        now_next_step_rule = getattr(self.data, "now_next_step_rule", _lerobot_rl_dataset.DEFAULT_NOW_NEXT_STEP_RULE)
        if now_next_step_rule != _lerobot_rl_dataset.DEFAULT_NOW_NEXT_STEP_RULE:
            extra_fields = (*extra_fields, ("now_next_step_rule", now_next_step_rule))
        if (
            isinstance(self.data, _joint_data_config.JointLeRobotDataConfig)
            and self.data.now_next_prompts
            and not self.data.flora_step_returns
            and self.model.num_latent_text_slots is not None
        ):
            extra_fields = (*extra_fields, ("num_latent_text_slots", self.model.num_latent_text_slots))
        if not extra_fields:
            return self.model.video_latent_encoding_fingerprint
        fingerprint_fields = (self.model.video_latent_encoding_fingerprint, *extra_fields)
        return hashlib.sha256(repr(fingerprint_fields).encode()).hexdigest()[:16]

    @property
    def action_model_config(self) -> _joint_config.JointVideoModelConfig | None:
        """Return the model when it generates actions."""
        return self.model if self.model.predict_actions else None

    @property
    def serving_model_config(self) -> _joint_config.JointVideoModelConfig | None:
        """Return the model when it can be served: it generates actions, or it carries a value head and serves as a
        candidate scorer (its futures and values are what best-of-N sampling consumes)."""
        if self.model.predict_actions or self.model.value_function_config is not None:
            return self.model
        return None

    @property
    def checkpoint_dir(self) -> epath.Path:
        """Get the checkpoint directory for this config."""
        if self.checkpoint_dir_override is not None:
            result = epath.Path(self.checkpoint_dir_override)
            if not self.checkpoint_dir_override.startswith("gs://"):
                result = epath.Path(pathlib.Path(result).resolve())
            return result
        exp_name = self.exp_name or self.name
        base = epath.Path(self.checkpoint_base_dir)
        result = base / self.name / exp_name / str(self.seed)
        # Only resolve local paths - GCS paths don't need resolution and pathlib can't handle them
        if not self.checkpoint_base_dir.startswith("gs://"):
            result = epath.Path(pathlib.Path(result).resolve())
        return result

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters.

        Excludes both the per-config `freeze_filter` weights and the Polyak target params that
        `_nnx_utils.EMA_TARGET_PARAM_FILTER` matches. That exclusion is central and unconditional:
        those targets are Polyak-updated, never optimized, so no config can leave them in the trainable
        set (which would allocate optimizer state and leak weight decay). Target heads and networks the
        filter does not match rely on `freeze_filter` instead.
        """
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter), nnx.Not(_nnx_utils.EMA_TARGET_PARAM_FILTER))

    def __post_init__(self) -> None:
        """Validate training-state and model/data compatibility constraints."""
        # BC-mode ABC subtask prompts move annotated subtask frames to subtask prompts, leaving the task prompt
        # of annotated episodes on mistake, adjust and reset frames, so actions trained on it would imitate
        # them. Only RL mode marks those action steps padded in `action_is_pad`.
        if (
            _uses_abc_video_subtask_prompts(self.data)
            and self.action_model_config is not None
            and not self.train_actions_on_abc_video_prompts
        ):
            raise ValueError(
                f"Config {self.name!r} trains actions on BC-mode ABC subtask prompts, which are for video training. "
                "Use RL mode for the ABC sub-dataset or set its subtask_prompts=False."
            )
        dataset_factories = _dataset_factories(self.data)
        # Before the absent-arm check below, whose remedy (`mask_absent_arms`) a UMI model cannot take.
        if self.model.expert_history.state is not None and any(factory.absent_arms() for factory in dataset_factories):
            raise ValueError(
                f"Config {self.name!r} reads the experts' UMI state history on a sub-dataset without one arm: the "
                "UMI features take the absent arm's placeholder poses and its past states as they are, since neither "
                "the data pipeline nor the model masks them there, so the run would train on meaningless input. Leave "
                "one-armed datasets out of this mix or turn expert_history.state off."
            )
        if any(factory.has_estimated_arm_placement() for factory in dataset_factories) and (
            _reads_cross_arm_geometry(self.model)
        ):
            raise ValueError(
                f"Config {self.name!r} trains on a sub-dataset whose arm placement is an estimate, with a model that "
                "reads where the two arms are relative to each other. Measure the placement or turn that input off."
            )
        trains_actions_or_values = _trains_actions_or_values(self.model)
        reads_actions_values_or_state = trains_actions_or_values or _reads_state_or_actions(self.model)
        if reads_actions_values_or_state and any(
            factory.keeps_windows_without_actions() for factory in dataset_factories
        ):
            raise ValueError(
                f"Config {self.name!r} trains on a sub-dataset that keeps windows without arm poses, with a model that "
                "reads actions, values or state. Require the poses, or train only video on it."
            )
        if trains_actions_or_values and any(factory.reads_commands_as_state() for factory in dataset_factories):
            raise ValueError(
                f"Config {self.name!r} trains actions or values on a sub-dataset that reads episodes whose recorded "
                "state is the command. Leave those episodes out, or train only video on them."
            )
        if reads_actions_values_or_state and any(factory.absent_arms() for factory in dataset_factories):
            if not self.model.mask_absent_arms:
                raise ValueError(
                    f"Config {self.name!r} trains on a sub-dataset without one arm, with a model that reads actions, "
                    "values or state but does not zero absent arms; set the model's mask_absent_arms."
                )
            if _trains_joint_values(self.model):
                raise ValueError(
                    f"Config {self.name!r} trains values on a sub-dataset without one arm; value scoring "
                    "(compute_value) does not mask absent arms yet."
                )
        absent_camera_views = [
            view
            for factory in dataset_factories
            for view in getattr(factory, "image_views", ())
            if not all(image_view_config.camera_presence(view.camera_layout))
        ]
        if absent_camera_views:
            if not self.model.mask_absent_cameras:
                raise ValueError(
                    f"Config {self.name!r} reads a sub-dataset without some camera "
                    f"({absent_camera_views[0].camera_layout}) into a model that does not mask absent cameras; set "
                    "the model's mask_absent_cameras."
                )
            mismatched_layouts = {
                view.tile_layout for view in absent_camera_views if view.tile_layout != self.model.camera_tile_layout
            }
            if mismatched_layouts:
                raise ValueError(
                    f"Config {self.name!r} masks absent cameras in the {self.model.camera_tile_layout!r} tile layout, "
                    f"but its views tile them as {sorted(mismatched_layouts)}."
                )
        # Step-table prompts are read from each episode's own video, so they replace the wrong instructions.
        if _trains_video(self.model) and any(
            factory.has_uncorrected_instructions() and not _has_step_table_prompts(self.data, factory)
            for factory in dataset_factories
        ):
            raise ValueError(
                f"Config {self.name!r} trains video on a sub-dataset whose language instructions are not corrected "
                "yet. Correct them (prompt variants), prompt it with a step table, or train only action experts on it."
            )
        # Flora goal transitions and the IQL readout value function are the two halves of one objective. The loader
        # ends each transition with the prediction video and rewards it with Flora step returns, which discount per
        # row at `FLORA_RETURN_DISCOUNT_FPS`; the value function must discount its bootstrap over the same span.
        if isinstance(self.data, _joint_data_config.JointLeRobotDataConfig):
            value_function_config = self.model.value_function_config
            trains_iql_readouts = isinstance(value_function_config, IQLReadoutValueFunctionConfig)
            if trains_iql_readouts != (self.data.flora_step_goals_dir is not None):
                raise ValueError(
                    f"Config {self.name!r}: IQLReadoutValueFunctionConfig and the data's flora_step_goals_dir go "
                    "together. The value function bootstraps along the goal transitions that the goals directory "
                    "turns on, and no other value function reads them."
                )
            if trains_iql_readouts:
                if not self.model.prediction_video_offsets:
                    raise ValueError(
                        f"Config {self.name!r}: Flora goal transitions end with the prediction video; set the "
                        "model's prediction_video_offsets."
                    )
                transition_seconds = max(self.model.prediction_video_offsets)
                transition_discount_steps = transition_seconds * _lerobot_rl_dataset.FLORA_RETURN_DISCOUNT_FPS
                bootstrap_discount_steps = value_function_config.network_config.action_horizon
                same_discount = value_function_config.discount == self.data.discount
                same_discount_steps = math.isclose(bootstrap_discount_steps, transition_discount_steps)
                if not (same_discount and same_discount_steps):
                    raise ValueError(
                        f"Config {self.name!r}: the IQL bootstrap discount, {value_function_config.discount} ** "
                        f"{bootstrap_discount_steps}, must be the Flora step returns' discount over a transition, "
                        f"{self.data.discount} ** {transition_discount_steps:g} ({transition_seconds:g} s at "
                        f"{_lerobot_rl_dataset.FLORA_RETURN_DISCOUNT_FPS:g} steps per second)."
                    )
        # Step-table prompts (Argus or Flora) describe each latent's own frames, future ones included, so a value read
        # through them could learn an outcome from its text; values under them need a design for what deployment can
        # supply. The exception is a value trained on Flora step returns that reads one prompt, the "Now: <step>. Next:
        # <step>." of the clip's start frame: the current subtask and the one after it, which a deployed planner
        # supplies, say nothing about when the current one ends.
        if (
            isinstance(self.data, _joint_data_config.JointLeRobotDataConfig)
            and (self.data.argus_step_tables_dir is not None or self.data.flora_step_tables_dir is not None)
            and _trains_joint_values(self.model)
        ):
            reads_only_start_frame_steps = (
                self.data.flora_step_returns
                and self.data.now_next_prompts
                and self.data.argus_step_tables_dir is None
                and self.model.num_latent_text_slots == 1
            )
            if not reads_only_start_frame_steps:
                raise NotImplementedError(
                    f"Config {self.name!r} trains a value function with Argus language conditioning or Flora step "
                    "prompts, which is implemented only for Flora step returns read through one now/next prompt "
                    "(flora_step_returns, now_next_prompts, no argus_step_tables_dir, num_latent_text_slots=1)."
                )
        if self.recover_initial:
            if self.resume or self.overwrite or self.validate_only or self.resume_partial_restore:
                raise ValueError(
                    "--recover-initial cannot be combined with --resume, --overwrite, --validate-only "
                    "or --resume-partial-restore."
                )
            if self.latent_queue is None or self.save_interval <= 0:
                raise ValueError("--recover-initial requires a latent queue and checkpointing enabled.")
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")
        if self.validate_only_steps and not self.validate_only:
            raise ValueError(
                f"validate_only_steps={self.validate_only_steps} selects checkpoints for a validate-only run; "
                "set validate_only=True or leave validate_only_steps empty."
            )
        if self.gradient_accumulation_steps < 1:
            raise ValueError(f"gradient_accumulation_steps must be at least 1, got {self.gradient_accumulation_steps}.")
        if self.batch_size % self.gradient_accumulation_steps != 0:
            raise ValueError(
                f"batch_size {self.batch_size} must be divisible by "
                f"gradient_accumulation_steps {self.gradient_accumulation_steps}."
            )
        if self.tpu_run and self.slurm_run:
            raise ValueError("tpu_run and slurm_run are mutually exclusive launch environments.")
        if (
            type(self.data_loader_shared_array_minimum_free_bytes) is not int
            or self.data_loader_shared_array_minimum_free_bytes < 0
        ):
            raise ValueError("data_loader_shared_array_minimum_free_bytes must be a non-negative integer.")
        if self.data_loader_shared_array_directory is not None and not self.data_loader_shared_array_directory:
            raise ValueError("data_loader_shared_array_directory must be non-empty when set.")
        if self.data_loader_shared_array_directory is None and self.data_loader_shared_array_minimum_free_bytes != 0:
            raise ValueError("data_loader_shared_array_minimum_free_bytes requires data_loader_shared_array_directory.")
        if self.data_loader_dataset_cache_directory is not None and not self.data_loader_dataset_cache_directory:
            raise ValueError("data_loader_dataset_cache_directory must be non-empty when set.")
        if self.data_loader_dataset_cache_mirror is not None:
            if not self.data_loader_dataset_cache_mirror:
                raise ValueError("data_loader_dataset_cache_mirror must be non-empty when set.")
            if self.data_loader_dataset_cache_directory is None:
                raise ValueError("data_loader_dataset_cache_mirror requires data_loader_dataset_cache_directory.")
        if getattr(self.data, "camera_crop", None) is not None and self.model.video_augmentation == "dreamzero":
            raise ValueError(
                f"Config {self.name!r} crops each camera before tiling, so the model must not also crop the "
                "composite; use video_augmentation='dreamzero_color' for its color jitter alone."
            )
        rolling_paths = (
            self.rolling_fragment_catalog_path,
            self.rolling_fragment_epoch_plan_path,
            self.rolling_fragment_cache_root,
        )
        rolling_fragments_enabled = all(path is not None for path in rolling_paths)
        if self.rolling_fragment_repeat_epochs and (
            not rolling_fragments_enabled or self.rolling_fragment_require_full_epoch
        ):
            raise ValueError(
                "rolling_fragment_repeat_epochs requires rolling fragments and "
                "rolling_fragment_require_full_epoch=False."
            )
        if any(path is not None for path in rolling_paths) and not rolling_fragments_enabled:
            raise ValueError(
                "rolling_fragment_catalog_path, rolling_fragment_epoch_plan_path, and "
                "rolling_fragment_cache_root must be set together."
            )
        if self.rolling_fragment_host_runtime_directory is not None:
            if not rolling_fragments_enabled:
                raise ValueError("rolling_fragment_host_runtime_directory requires rolling fragments.")
            if not self.rolling_fragment_host_runtime_directory:
                raise ValueError("rolling_fragment_host_runtime_directory must be non-empty when set.")
        backing_cache_configured = (
            self.rolling_fragment_video_backing_cache_root is not None
            or self.rolling_fragment_video_backing_cache_bytes != 0
            or self.rolling_fragment_video_backing_cache_minimum_free_bytes != 0
        )
        if backing_cache_configured and not rolling_fragments_enabled:
            raise ValueError("Raw-video backing cache configuration requires rolling fragments.")
        if rolling_fragments_enabled:
            if any(not path for path in rolling_paths):
                raise ValueError("Rolling-fragment catalog, epoch-plan, and cache-root paths must be non-empty.")
            if not (
                0
                <= self.rolling_fragment_emergency_transitions
                <= self.rolling_fragment_low_transitions
                <= self.rolling_fragment_target_transitions
            ):
                raise ValueError("Rolling-fragment transition thresholds must satisfy 0 <= emergency <= low <= target.")
            if (
                self.rolling_fragment_cache_high_bytes < 0
                or (self.rolling_fragment_video_cache_bytes is not None and self.rolling_fragment_video_cache_bytes < 0)
                or (
                    self.rolling_fragment_video_backing_cache_bytes is not None
                    and self.rolling_fragment_video_backing_cache_bytes < 0
                )
                or self.rolling_fragment_video_backing_cache_minimum_free_bytes < 0
                or self.rolling_fragment_mandatory_free_bytes < 0
            ):
                raise ValueError("Rolling-fragment byte limits must be nonnegative.")
            backing_cache_enabled = self.rolling_fragment_video_backing_cache_root is not None
            backing_cache_has_capacity = (
                self.rolling_fragment_video_backing_cache_bytes is None
                or self.rolling_fragment_video_backing_cache_bytes > 0
            )
            if backing_cache_enabled != backing_cache_has_capacity:
                raise ValueError(
                    "rolling_fragment_video_backing_cache_root and either a positive or None "
                    "rolling_fragment_video_backing_cache_bytes must be set together."
                )
            if not backing_cache_enabled and self.rolling_fragment_video_backing_cache_minimum_free_bytes != 0:
                raise ValueError(
                    "rolling_fragment_video_backing_cache_minimum_free_bytes requires an enabled backing cache."
                )
            if backing_cache_enabled and not self.rolling_fragment_video_backing_cache_root:
                raise ValueError("rolling_fragment_video_backing_cache_root must be non-empty.")
            if self.rolling_fragment_startup_timeout_seconds <= 0:
                raise ValueError("rolling_fragment_startup_timeout_seconds must be positive.")
            _rolling_fragment_mix.validate_rolling_fragment_frame_contract(self.data)
        if self.rolling_fragment_reset_on_resume_step is not None:
            if (
                type(self.rolling_fragment_reset_on_resume_step) is not int
                or self.rolling_fragment_reset_on_resume_step < 0
            ):
                raise ValueError("rolling_fragment_reset_on_resume_step must be a nonnegative integer.")
            if not self.resume:
                raise ValueError("rolling_fragment_reset_on_resume_step requires resume=True.")
            if not rolling_fragments_enabled:
                raise ValueError("rolling_fragment_reset_on_resume_step requires rolling fragments.")
            if self.rolling_fragment_require_full_epoch:
                raise ValueError(
                    "rolling_fragment_reset_on_resume_step requires rolling_fragment_require_full_epoch=False "
                    "because the resumed training suffix consumes only a prefix of the fresh shuffle."
                )
        if self.val_action_gen_interval < 0 or self.val_video_gen_interval < 0:
            raise ValueError("Validation generation intervals must be nonnegative.")
        if (self.heldout_loss_queue is None) != (self.heldout_loss_interval == 0):
            raise ValueError("heldout_loss_queue and a positive heldout_loss_interval must be set together.")
        if self.heldout_loss_queue is not None:
            if self.heldout_loss_interval < 0 or self.heldout_loss_num_batches <= 0:
                raise ValueError("heldout_loss_interval and heldout_loss_num_batches must be positive.")
            if self.latent_queue is None:
                raise ValueError("heldout_loss_queue holds latent bundles, so the run must train from a latent_queue.")
            if self.heldout_loss_queue.root.rstrip("/") == self.latent_queue.root.rstrip("/"):
                raise ValueError(
                    "heldout_loss_queue must not be the training latent_queue, whose bundles are consumed."
                )
            if self.heldout_loss_queue.num_consumer_hosts != self.latent_queue.num_consumer_hosts:
                raise ValueError("heldout_loss_queue must address as many trainer hosts as latent_queue.")
        if self.val_action_gen_holdout:
            if self.val_action_gen_interval <= 0:
                raise ValueError(
                    "val_action_gen_holdout=True requires val_action_gen_interval > 0 (the diagnostic "
                    f"cadence); got val_action_gen_interval={self.val_action_gen_interval}."
                )
            if isinstance(self.data, _joint_data_config.JointLeRobotDataConfig):
                leaf_factories = tuple(sub_dataset.factory for sub_dataset in self.data.sub_datasets)
            else:
                leaf_factories = (self.data,)
            non_train_leaves = [
                f"{type(leaf).__name__}(discover_split={getattr(leaf, 'discover_split', None)!r})"
                for leaf in leaf_factories
                if getattr(leaf, "discover_split", None) != "train"
            ]
            if non_train_leaves:
                raise ValueError(
                    "val_action_gen_holdout=True requires every training data factory to use discover_split='train' "
                    f"so the disjoint 'val' split stays held out; offending factories: {non_train_leaves}."
                )
        if self.val_action_gen_interval > 0 and not self.model.predict_actions:
            raise ValueError(
                "val_action_gen_interval > 0 requires the training model to predict actions. "
                "Set val_action_gen_interval=0 to disable the diagnostic."
            )

        self._validate_video_validation_action_conditioning_sweep()
        validate_video_view_contract(self.data, self.model)
        validate_expert_arm_pose_contract(self.data, self.model)
        validate_history_contract(self.data, self.model)
        for field_name in ("expert_proprio_stats_catalog_path", "expert_proprio_stats_norm_stats_path"):
            if getattr(self, field_name) is None:
                continue
            state_history = self.model.expert_history.state
            if state_history is None or not state_history.layout.is_own_motion:
                raise ValueError(
                    f"Config {self.name!r} sets {field_name}, but its experts read no own-motion state history, whose "
                    "statistics alone are bound to a catalog and normalization statistics."
                )

    def _validate_video_validation_action_conditioning_sweep(self) -> None:
        sweep = self.video_validation_action_conditioning_seconds_sweep
        if not sweep:
            return
        if self.video_validation_action_conditioning_seconds is not None:
            raise ValueError(
                f"Config {self.name!r} sets video_validation_action_conditioning_seconds="
                f"{self.video_validation_action_conditioning_seconds} and a sweep {sweep}; the sweep replaces "
                "the single duration, so set only one."
            )
        if self.validation_mode not in ("value_and_video", "video_only"):
            raise ValueError(
                f"Config {self.name!r} sets a video validation action-conditioning sweep but "
                f"validation_mode={self.validation_mode!r} runs no video validation."
            )
        if not all(math.isfinite(seconds) for seconds in sweep):
            raise ValueError(
                f"Config {self.name!r}: sweep durations must be finite, got {sweep}. Give each as a number of seconds."
            )
        if any(seconds < 0 for seconds in sweep):
            raise ValueError(f"Config {self.name!r}: sweep durations must be non-negative, got {sweep}.")
        # The wandb keys name each duration by its `:g` label, so durations sharing a label would overwrite
        # each other's videos.
        if len({f"{seconds:g}" for seconds in sweep}) != len(sweep):
            raise ValueError(f"Config {self.name!r}: sweep durations must be unique, got {sweep}.")
        trained_durations = self.model.video_action_conditioning_durations_seconds
        if not trained_durations:
            raise ValueError(
                f"Config {self.name!r} sweeps video validation over action-conditioning durations {sweep}, but its "
                "model did not train on a mixture of durations and rejects any duration."
            )
        if max(sweep) > max(trained_durations):
            raise ValueError(
                f"Config {self.name!r}: sweep durations {sweep} exceed the longest duration "
                f"{max(trained_durations)} the model trained on."
            )
