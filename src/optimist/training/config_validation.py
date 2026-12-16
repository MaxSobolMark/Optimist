"""Config-time validation for `train_value_function`-style runs.

`validate_config` checks the trainer's diagnostics, devices and weight loader before it opens data or checkpoints.

`validate_expert_proprio_statistics` additionally reads the frozen statistics a run's experts scale their state
history by, so a run is refused before it starts when they were frozen over other data.
"""

import re

from etils import epath
from flax import nnx
import jax
import numpy as np

import optimist.training.config as _config
import optimist.training.weight_loaders as _weight_loaders
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.pdd as _pdd
import optimist_core.normalize as _normalize

# The name `scripts/build_rolling_fragment_catalog.py` gives a catalog file, after the catalog's content hash.
_CATALOG_FILE_NAME = re.compile(r"catalog-(?P<catalog_id>.+)\.json")


def _validate_generation_inputs(config: _config.TrainConfig) -> None:
    """The generation samplers consume observation pixels even when future latents are available."""
    if config.latent_queue is not None:
        raise ValueError(
            "val_action_gen_interval and val_video_gen_interval must be zero with latent_queue. "
            "Queue batches omit observation_video and the holdout action loader reads raw data. "
            "Use heldout_loss_queue for loss evaluation on precomputed batches."
        )


def validate_config(config: _config.TrainConfig) -> None:
    """Reject incompatible diagnostics, device layouts and weight loaders before training or validation."""
    pdd = config.model.pdd
    if config.val_action_gen_interval > 0 or config.val_video_gen_interval > 0:
        if _pdd.distills(pdd):
            raise ValueError("val_action_gen_interval and val_video_gen_interval must be zero for a PDD student.")
        _validate_generation_inputs(config)
    if config.heldout_loss_queue is not None and _pdd.distills(pdd):
        raise ValueError("heldout_loss_queue evaluates the flow-matching loss, which a PDD student does not train.")
    if config.num_train_loss_eval_batches > 0 and config.latent_queue is not None:
        raise ValueError(
            "num_train_loss_eval_batches must be zero with latent_queue. The validation loader reads raw video "
            "and cannot provide the precomputed latents required for training loss."
        )
    if config.num_val_train_trajectories > 0:
        if not config.validate_only or not hasattr(config.data, "discover_split"):
            raise ValueError(
                "num_val_train_trajectories requires --validate-only and a single data factory with discover_split. "
                "Train-seen plots are unavailable for joint datasets."
            )
        if config.validation_mode == "disabled" or config.num_val_trajectories <= 0:
            raise ValueError("num_val_train_trajectories requires enabled plots and positive num_val_trajectories.")
    if config.video_validation_action_reference_config_name is not None:
        if not config.validate_only:
            raise ValueError("video_validation_action_reference_config_name requires --validate-only.")
        if config.validation_mode not in ("video_only", "value_and_video") or config.num_val_trajectories <= 0:
            raise ValueError("Reference actions require video plots and positive num_val_trajectories.")
        if config.video_validation_action_reference_num_trajectories <= 0:
            raise ValueError("Reference actions require positive video_validation_action_reference_num_trajectories.")
    if (
        config.validate_only
        and config.latent_queue is not None
        and (config.validation_mode == "disabled" or config.num_val_trajectories <= 0)
    ):
        raise ValueError(
            "--validate-only with latent_queue requires enabled plots and positive num_val_trajectories. "
            "The heldout_loss_queue runs only during training."
        )
    if config.validate_only and config.validation_mode != "disabled" and config.num_val_trajectories > 0:
        if not config.model.include_vae or not config.model.backbone.vae_params_path:
            raise ValueError("Raw validation plots require model.include_vae and model.backbone.vae_params_path.")
        if config.validation_mode in ("video_only", "value_and_video"):
            if config.model.backbone_feature_depth is not None:
                raise ValueError("Video validation needs the video output head. A feature-only backbone omits it.")
            if not config.model.backbone.vae_include_decoder:
                raise ValueError("Video validation requires model.backbone.vae_include_decoder.")
        if isinstance(config.data, _config.JointLeRobotDataConfig) and (
            config.data.online_text_encoder is not None
            or not any(getattr(sub.factory, "text_embeddings_dir", None) for sub in config.data.sub_datasets)
        ):
            raise ValueError(
                "Joint validation plots need precomputed text embeddings. Set online_text_encoder=None and "
                "configure text_embeddings_dir for the validation prompts. See docs/release/verification.md."
            )
    if config.batch_size % jax.device_count() != 0:
        raise ValueError(f"Batch size {config.batch_size} must be divisible by device count {jax.device_count()}.")
    micro_batch_size = config.batch_size // config.gradient_accumulation_steps
    if micro_batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Micro-batch size {micro_batch_size} (batch_size={config.batch_size} / "
            f"gradient_accumulation_steps={config.gradient_accumulation_steps}) must be divisible by "
            f"device count {jax.device_count()}."
        )
    if config.gradient_accumulation_steps > 1 and _pdd.distills(pdd):
        raise ValueError(
            "gradient_accumulation_steps > 1 is not supported for a PDD student (config.model.pdd): its train step "
            "does not accumulate micro-batch gradients."
        )
    if config.num_train_loss_eval_batches > 0 and _pdd.distills(pdd):
        raise ValueError(
            "num_train_loss_eval_batches > 0 evaluates the ordinary training loss (`compute_loss`), which a PDD "
            "student (config.model.pdd) does not train through: it trains through `compute_pdd_loss`."
        )
    if pdd is not None and not pdd.distill:
        _require_distilled_pdd_heads_restored_and_kept(config)


# Parameters of the trunk the PDD heads were distilled on, one from each of its subtrees (a block, the input
# embedder, the timestep embedder, the text connector, the proprio encoder and the output modulation table). The
# experts-only freeze filters freeze everything under `backbone` but its experts.
_PDD_TRUNK_PARAMETER_PATHS = (
    ("backbone", "blocks", 0, "attn1", "to_q", "kernel"),
    ("backbone", "proj_in", "kernel"),
    ("backbone", "time_embed", "linear_1", "kernel"),
    ("backbone", "text_connector", "feature_extractor", "kernel"),
    ("backbone", "proprio_encoder", "kernel"),
    ("backbone", "scale_shift_table"),
)


def _require_distilled_pdd_heads_restored_and_kept(config: _config.TrainConfig) -> None:
    """Raise unless a model that only carries distilled PDD heads (`pdd.distill=False`) gets them, and the trunk they
    were distilled on, from a checkpoint, and trains nothing but its experts.

    The weight loader must restore every PDD head. Zero-initialized heads let sampling run with invalid
    outputs. The ordinary loss never reads these heads, so a trainable head would receive no gradient but
    still drift under weight decay. Training the trunk would also invalidate the distilled heads.
    """
    heads_restoring_loaders = (
        _weight_loaders.ExpertWeightLoader,
        _weight_loaders.JointCheckpointWarmStartWeightLoader,
        _weight_loaders.VideoModelAndExpertsWarmStartWeightLoader,
    )
    if not isinstance(config.weight_loader, heads_restoring_loaders):
        raise ValueError(
            "config.model.pdd carries distilled heads (pdd.distill=False) and requires a loader that restores them. "
            f"{type(config.weight_loader).__name__} would leave them at their zero initialization."
        )
    is_frozen = nnx.filterlib.to_predicate(config.freeze_filter)
    for head_parameter in ("kernel", "bias"):
        if not is_frozen(("pdd_heads", head_parameter), nnx.Param(np.zeros((1,)))):
            raise ValueError(
                "config.model.pdd carries distilled heads (pdd.distill=False), so freeze_filter must freeze "
                f"pdd_heads/{head_parameter}."
            )
    for trunk_parameter_path in _PDD_TRUNK_PARAMETER_PATHS:
        if not is_frozen(trunk_parameter_path, nnx.Param(np.zeros((1,)))):
            raise ValueError(
                "config.model.pdd carries distilled heads (pdd.distill=False), so freeze_filter must freeze the "
                f"trunk they were distilled on, such as {'/'.join(map(str, trunk_parameter_path))}: only the experts "
                "may train."
            )


def normalization_statistics_path(config: _config.TrainConfig, asset_id: str) -> str:
    """Where the ordinary normalization statistics (`norm_stats.json`) of `config`'s data, of asset `asset_id`, are
    written and read."""
    assets_dir = epath.Path(config.data.assets.assets_dir or config.assets_dirs)
    return str(assets_dir / asset_id / "norm_stats.json")


def expert_proprio_provenance(config: _config.TrainConfig) -> _umi_proprio.ExpertUmiProprioProvenance:
    """The catalog and the state statistics that `config`'s frozen UMI proprio statistics must have been computed over.

    The catalog is the one `expert_proprio_stats_catalog_path` names, by the id in its file name, or when that is
    unset `rolling_fragment_catalog_path`'s, and the state statistics those `expert_proprio_stats_norm_stats_path`
    names, or when that is unset those the config's data assets directory holds.
    """
    catalog_path = (
        config.rolling_fragment_catalog_path
        if config.expert_proprio_stats_catalog_path is None
        else config.expert_proprio_stats_catalog_path
    )
    if catalog_path is None:
        raise ValueError(
            f"Config {config.name!r} reads UMI proprio statistics frozen over a rolling-fragment catalog, but sets no "
            "rolling_fragment_catalog_path to name it."
        )
    catalog_file_name = _CATALOG_FILE_NAME.fullmatch(epath.Path(catalog_path).name)
    if catalog_file_name is None:
        raise ValueError(
            f"Config {config.name!r}: the catalog path {catalog_path!r} is not named "
            "catalog-<catalog id>.json, so it names no catalog id to check the UMI proprio statistics against."
        )
    return _umi_proprio.ExpertUmiProprioProvenance(
        catalog_id=catalog_file_name.group("catalog_id"),
        norm_stats_path=(
            normalization_statistics_path(config, config.data.resolve_asset_id())
            if config.expert_proprio_stats_norm_stats_path is None
            else config.expert_proprio_stats_norm_stats_path
        ),
    )


def validate_expert_proprio_statistics(config: _config.TrainConfig) -> None:
    """Raise unless the UMI proprio statistics of a config that reads an own-motion state history belong to its data.

    The statistics are frozen over a rolling-fragment catalog and the state statistics that normalized the features;
    a well-formed file computed over another catalog or normalization would scale this run's state history
    wrongly and silently, so the file must record `expert_proprio_provenance(config)`. A config whose experts read
    another state-history variant, or none, passes unchecked: their files were frozen under configs that name no
    catalog.
    """
    model = config.model
    if not isinstance(model, _joint_config.JointVideoModelConfig):
        return
    state_history = model.expert_history.state
    if state_history is None or not state_history.layout.is_own_motion:
        return
    _umi_proprio.load_expert_umi_proprio_statistics(
        state_history.scaling_path,
        layout=state_history.layout,
        expected_provenance=expert_proprio_provenance(config),
    )
    if config.expert_proprio_stats_norm_stats_path is not None:
        frozen_beside = _normalize.load(epath.Path(config.expert_proprio_stats_norm_stats_path).parent)["state"]
        own_path = normalization_statistics_path(config, config.data.resolve_asset_id())
        own = _normalize.load(epath.Path(own_path).parent)["state"]
        for field in ("mean", "std", "q01", "q99"):
            if not np.array_equal(np.asarray(getattr(own, field)), np.asarray(getattr(frozen_beside, field))):
                raise ValueError(
                    f"Config {config.name!r} keeps UMI proprio statistics frozen beside "
                    f"{config.expert_proprio_stats_norm_stats_path}, whose state statistics ({field}) differ from its "
                    f"own at {own_path}."
                )
