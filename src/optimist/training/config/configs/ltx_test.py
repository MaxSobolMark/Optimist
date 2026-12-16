"""Release recipe invariants for LTX training, dataset mixes, producers, statistics and serving.

Check that related configs agree on model and data contracts, queue sizing, checkpoint selection and asset locations.
"""

import dataclasses
import re
import types

from etils import epath
from flax import nnx
import numpy as np
import pytest

from optimist.policies import yam_policy as _yam_policy
from optimist.training.config.configs import maxdiffusion_mot_config_available
import optimist.training.config.configs.ltx as _ltx
from optimist.training.config.configs.serving import NOW_NEXT_FLORA_V2_PROMPT_STYLE
import optimist.training.config.delta as _delta
import optimist.training.config.registry as _registry
from optimist.training.config.train_config import validate_expert_arm_pose_contract
from optimist.training.config.train_config import validate_history_contract
import optimist.training.config_validation as _config_validation
import optimist.training.utils as _training_utils
import optimist.training.weight_loaders as _weight_loaders
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.pdd as _pdd
from optimist_core import text_embedding_lookup as _text_embedding_lookup
from optimist_core import yam_inputs as _yam_inputs
import optimist_core.normalize as _normalize
import optimist_data.agibot_beta_lerobot_dataset as _agibot_beta
from optimist_data.data_config import ACTION_QUANTILE_CLIP_BOUND
from optimist_data.data_config import remap_chunk_delta_norm_stats
from optimist_data.data_config import validate_quantile_scheme
from optimist_data.data_configs.abc import AbcLeRobotDataConfig
from optimist_data.data_configs.agibot import AgiBotBetaLeRobotDataConfig
from optimist_data.data_configs.hifi_umi import HifiUmiLeRobotDataConfig
from optimist_data.data_configs.hy_embodied import HyEmbodiedLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotDataConfig
from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig
from optimist_data.data_configs.robocoin import AGILEX_COBOT_MAGIC_DATASET_PREFIXES
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
import optimist_data.lerobot_rl_dataset as _lerobot_rl_dataset
import optimist_data.shard_eligibility as _shard_eligibility

pytestmark = pytest.mark.skipif(
    not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package"
)

_BUCKET_LOCATIONS = {
    "YOUR-US-MODELS": "us-central2",
    "YOUR-US-ARCHIVE": "us-central1",
    "YOUR-EU-MODELS": "europe-west4",
    "YOUR-EU-DATA": "europe-west4",
    "YOUR-EU-LABELS": "europe-west4",
    "YOUR-US-TEXT": "us-central2",
}


def _diff_paths(base, twin) -> set[str]:
    return {path for path, _, _ in _delta.iter_config_field_diffs(base, twin)}


def _outside(paths: set[str], allowed_prefixes: tuple[str, ...], allowed_paths: set[str] = frozenset()) -> set[str]:
    return {path for path in paths if path not in allowed_paths and not path.startswith(allowed_prefixes)}


def _state_history_spec(model) -> _joint_config.StateHistorySpec:
    """The state history that `model`'s experts read; the model must read one."""
    state_history = model.expert_history.state
    assert state_history is not None
    return state_history


def _use_gcp_region(monkeypatch, region: str) -> None:
    monkeypatch.setattr(_training_utils, "is_running_on_gcp", lambda: True)
    monkeypatch.setattr(_training_utils, "get_current_gcp_region", lambda: region)
    monkeypatch.setattr(_training_utils, "get_bucket_location", lambda bucket: (_BUCKET_LOCATIONS[bucket], "region"))


def _ltx_config(name: str):
    matches = [config for config in _ltx.CONFIGS if config.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one registered LTX config named {name!r}, found {len(matches)}.")
    return matches[0]


def _registered_as_built(name: str) -> bool:
    """Whether the registry holds the config `configs/ltx.py` made under `name`."""
    return _registry._CONFIGS_DICT[name] is _ltx_config(name)


def _bucket_of(uri: str) -> str:
    return uri.removeprefix("gs://").partition("/")[0]


def _dataclass_default(config_type: type, field_name: str):
    """The value `config_type` gives `field_name` unless a config sets it."""
    (field,) = (field for field in dataclasses.fields(config_type) if field.name == field_name)
    return field.default if field.default is not dataclasses.MISSING else field.default_factory()


def _plan_directory_and_id(config) -> tuple[epath.Path, str]:
    """The directory of `config`'s rolling-fragment plan and the id its epoch plan and host runtime directory share."""
    epoch_plan = epath.Path(config.rolling_fragment_epoch_plan_path)
    host_runtime = epath.Path(config.rolling_fragment_host_runtime_directory)
    plan_id = epoch_plan.name.removeprefix("epoch-0-").removesuffix(".json")
    assert epoch_plan.name == f"epoch-0-{plan_id}.json"
    assert host_runtime.name == f"host-runtime-{plan_id}"
    assert epoch_plan.parent == host_runtime.parent
    return epoch_plan.parent, plan_id


def _written_paths(config) -> set[str]:
    """The queue, cache and mirror locations that only `config`'s own run may write."""
    paths = (
        None if config.latent_queue is None else config.latent_queue.root,
        config.data_loader_dataset_cache_mirror,
        config.data_loader_shared_array_directory,
        config.data_loader_dataset_cache_directory,
        config.rolling_fragment_cache_root,
    )
    return {path for path in paths if path is not None}


def _norm_stats_stream_by_factory_type(config) -> dict[type, tuple[int | None, object]]:
    """The episode prefix and camera-motion filter that `config`'s norm-stats stream applies to each dataset."""
    return {
        type(sub.factory): (sub.factory.max_num_demos, getattr(sub.factory, "camera_motion_filter", None))
        for sub in config.data.sub_datasets
    }


# =============================================================================
# Registration and regions
# =============================================================================

# The trainers whose `_v5e_sized_producer` twin changes only how its loader is sized.
_PRODUCER_TWIN_TRAINER_NAMES = (
    _ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME,
    _ltx.LTX25_OWN_MOTION_PDD_NAME,
)


def test_the_registered_experts_family_is_reproduced_by_rebuilding_it():
    rebuilt = _ltx._make_ltx_configs()

    assert [config.name for config in rebuilt] == [config.name for config in _ltx.CONFIGS]
    for rebuilt_config, registered_config in zip(rebuilt, _ltx.CONFIGS, strict=True):
        assert not list(_delta.iter_config_field_diffs(registered_config, rebuilt_config)), registered_config.name


@pytest.mark.parametrize("trainer_name", _PRODUCER_TWIN_TRAINER_NAMES)
def test_a_producer_differs_from_its_trainer_only_in_name_and_loader_sizing(trainer_name):
    trainer = _ltx_config(trainer_name)
    producer = _ltx_config(f"{trainer_name}_producer")

    diff_paths = _diff_paths(trainer, producer)

    assert ".name" in diff_paths
    assert diff_paths <= {
        ".name",
        ".num_workers",
        ".dataloader_worker_batch_size",
        ".rolling_fragment_low_transitions",
        ".rolling_fragment_target_transitions",
        ".rolling_fragment_emergency_transitions",
        ".rolling_fragment_mandatory_free_bytes",
    }
    assert producer.latent_queue == trainer.latent_queue
    assert producer.video_latent_encoding_fingerprint == trainer.video_latent_encoding_fingerprint
    assert not list(_delta.iter_config_field_diffs(trainer.model, producer.model))


# =============================================================================
# Serving the experts to the YAM robot
# =============================================================================

# What a serve twin may change of the experts run it serves: the run and its plumbing, the serving data config (another
# type, so it differs as a whole), the full-depth generator, guidance, mesh and per-latent prompts the robot needs, and
# the UMI statistics the merged checkpoint carries.
_UMI_SERVE_DIFF_PREFIXES_VS_TRAINER = (
    ".name",
    ".weight_loader",
    ".latent_queue",
    ".rolling_fragment_",
    ".data_loader_",
    ".checkpoint_base_dir",
    ".fsdp_devices",
    ".validation_mode",
    ".num_val_trajectories",
    ".gradient_accumulation_steps",
    ".val_action_gen_",
    ".policy_metadata",
    ".model.external_video_latents",
    ".model.include_vae",
    ".model.backbone_feature_depth",
    ".model.backbone.vae_include_decoder",
    ".model.backbone.attention",
    ".model.backbone.backbone_kwargs_path",
    ".model.backbone.vae_params_path",
    ".model.backbone.uncond_text_embeddings_path",
    ".model.classifier_free_guidance_",
    ".model.ici_",
    ".model.num_latent_text_slots",
    ".model.latent_text_",
    ".model.expert_history.state.scaling_path",
)


def _gcs_paths(node) -> list[str]:
    """Every gs:// string anywhere in a config."""
    if isinstance(node, str):
        return [node] if node.startswith("gs://") else []
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return [path for field in dataclasses.fields(node) for path in _gcs_paths(getattr(node, field.name))]
    if isinstance(node, dict):
        return [path for value in node.values() for path in _gcs_paths(value)]
    if isinstance(node, tuple | list):
        return [path for value in node for path in _gcs_paths(value)]
    return []


def _serve_trainer(serve_name: str):
    """The registered joint training config that the serve twin `serve_name` serves: the one with the longest name
    that `serve_name` extends past an underscore."""
    trainers = [
        config
        for config in _registry._CONFIGS_DICT.values()
        if serve_name.startswith(f"{config.name}_") and isinstance(config.data, JointLeRobotDataConfig)
    ]
    if not trainers:
        pytest.fail(f"The serve twin {serve_name!r} extends the name of no registered joint training config.")
    return max(trainers, key=lambda config: len(config.name))


def test_every_serve_twin_publishes_the_crop_geometry_its_experts_trained_with():
    serve_configs = [
        config for config in _registry._CONFIGS_DICT.values() if isinstance(config.data, YamMotInferenceDataConfig)
    ]
    assert serve_configs, "no serve twins are registered"

    for serve in serve_configs:
        trained_crop = _serve_trainer(serve.name).data.camera_crop
        assert trained_crop is not None, serve.name
        assert serve.policy_metadata["camera_crop_geometry"] == trained_crop.geometry, serve.name


def test_every_yam_serve_twin_reads_the_expert_history_and_serves_the_history_data_of_its_trainer():
    serve_configs = [
        config for config in _registry._CONFIGS_DICT.values() if isinstance(config.data, YamMotInferenceDataConfig)
    ]
    assert serve_configs, "no YAM serve twins are registered"

    for serve in serve_configs:
        trainer = _serve_trainer(serve.name)
        serve_history, trainer_history = serve.model.expert_history, trainer.model.expert_history
        assert serve.data.action_history_steps == trainer.data.action_history_steps, serve.name
        assert serve.data.normalization_scheme == trainer.data.normalization_scheme, serve.name
        assert serve_history.action == trainer_history.action, serve.name
        assert serve_history.expert == trainer_history.expert, serve.name
        assert (serve_history.state is None) == (trainer_history.state is None), serve.name
        if trainer_history.state is not None:
            assert serve_history.state.lag_seconds == trainer_history.state.lag_seconds, serve.name
            assert serve_history.state.encoder_hidden_dim == trainer_history.state.encoder_hidden_dim, serve.name
            assert serve_history.state.hide_grippers == trainer_history.state.hide_grippers, serve.name
            assert serve_history.state.variant == trainer_history.state.variant, serve.name
        if trainer_history.action is not None:
            assert serve.data.commanded_action_groups == trainer.data.commanded_action_groups, serve.name
            assert serve.data.action_space_spec.chunk_delta_frame == serve_history.action.frame, serve.name


def test_every_yam_serve_twin_publishes_that_its_requests_carry_gripper_poses_and_no_calibration():
    serve_configs = [
        config for config in _registry._CONFIGS_DICT.values() if isinstance(config.data, YamMotInferenceDataConfig)
    ]
    assert serve_configs, "no YAM serve twins are registered"

    for serve in serve_configs:
        assert not serve.data.joint_actions, serve.name
        assert serve.policy_metadata[_yam_policy.STATE_INPUTS_METADATA_KEY] == ["bimanual_eef"], serve.name
        assert _yam_policy.ACTION_OUTPUTS_METADATA_KEY not in serve.policy_metadata, serve.name
        assert "eef_calibration" not in serve.policy_metadata, serve.name
        _yam_policy.check_server_reads_gripper_poses(serve.policy_metadata)


def test_every_yam_serve_twin_publishes_the_history_contract_its_request_envelope_enforces(tmp_path):
    serve_configs = [
        config for config in _registry._CONFIGS_DICT.values() if isinstance(config.data, YamMotInferenceDataConfig)
    ]
    assert serve_configs, "no YAM serve twins are registered"

    for serve in serve_configs:
        history = serve.model.expert_history
        contract = _yam_inputs.expert_history_serving_contract(
            serve.model, commanded_action_groups=serve.data.commanded_action_groups
        )
        assert serve.policy_metadata["expert_history_contract"] == contract, serve.name
        kinds = [segment["kind"] for segment in contract["segments"]]
        expected_kinds = [kind for kind, spec in (("action", history.action), ("state", history.state)) if spec]
        assert kinds == expected_kinds, serve.name
        by_lag_state = history.state is not None and history.state.layout.is_legacy
        assert ("expert_state_history_contract" in serve.policy_metadata) == by_lag_state, serve.name
        if by_lag_state:
            assert serve.policy_metadata["expert_state_history_contract"] == history.state.layout.data_contract()
        if history.action is not None:
            assert serve.policy_metadata["action_history_steps"] == history.action.steps, serve.name
        if serve.data.online_text_encoder is None:
            first_input = serve.data.create(tmp_path, serve.model, load_norm_stats=False).data_transforms.inputs[0]
            assert isinstance(first_input, _yam_inputs.ValidateHistoryRequest), serve.name
            assert first_input.contract == contract, serve.name


def _factories(config):
    return [sub.factory for sub in config.data.sub_datasets]


_BACKBONE_FIELDS_THAT_SHAPE_THE_VIDEO_CHECKPOINT = (
    "backbone",
    "num_cameras",
    "pixel_height",
    "pixel_width",
    "obs_num_frames",
    "pred_num_frames",
    "obs_latent_descriptors",
    "pred_latent_descriptors",
    "prediction_video_offsets",
    "video_gripper_conditioning",
    "video_gripper_conditioning_mode",
    "mask_absent_cameras",
    "camera_tile_layout",
    "video_augmentation",
)


@pytest.fixture(scope="module")
def video_subs_and_weights():
    return _ltx._video_datasets()


def test_excluding_a_dataset_drops_its_sub_and_its_weight(video_subs_and_weights):
    remaining = _ltx._without_excluded_datasets(video_subs_and_weights, ("fineart",))

    kept_ids = [sub.factory.assets.asset_id for sub, _ in remaining]
    assert "fineart" not in kept_ids
    assert kept_ids == [
        sub.factory.assets.asset_id for sub, _ in video_subs_and_weights if sub.factory.assets.asset_id != "fineart"
    ]
    assert [weight for _, weight in remaining] == [
        weight for sub, weight in video_subs_and_weights if sub.factory.assets.asset_id != "fineart"
    ]


def test_excluding_one_robomind2_setup_leaves_the_others(video_subs_and_weights):
    remaining = _ltx._without_excluded_datasets(video_subs_and_weights, ("robomind2:franka",))

    (robomind2,) = [sub.factory for sub, _ in remaining if sub.factory.assets.asset_id == "robomind2"]
    assert "franka" not in robomind2.setups
    assert robomind2.setups
    assert len(remaining) == len(video_subs_and_weights)


@pytest.mark.parametrize("entry", ["not_a_dataset", "robomind2:not_a_setup", "fineart:franka"])
def test_an_exclusion_that_matches_nothing_raises(video_subs_and_weights, entry):
    with pytest.raises(ValueError, match="matches no sub-dataset"):
        _ltx._without_excluded_datasets(video_subs_and_weights, (entry,))


def test_a_dataset_left_out_by_name_is_dropped_before_its_settings_are_applied(video_subs_and_weights):
    remaining = _ltx._without_excluded_datasets(video_subs_and_weights, ("robomind2:franka",))

    integrated = [_ltx._for_umi_proprio_action_expert(sub) for sub, _ in remaining]

    (robomind2,) = [sub.factory for sub in integrated if sub.factory.assets.asset_id == "robomind2"]
    assert "franka" not in robomind2.setups
    assert not robomind2.has_estimated_arm_placement()


# =============================================================================
# The UMI proprio L1 action expert on the now/next video model, reading an own-motion state history
# =============================================================================

_OWN_MOTION_NAME = _ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME
_OWN_MOTION_TWIN_NAME = f"{_OWN_MOTION_NAME}_compute_norm_stats"
_OWN_MOTION_PRODUCER_NAME = f"{_OWN_MOTION_NAME}_producer"
_OWN_MOTION_NAMES = (_OWN_MOTION_NAME, _OWN_MOTION_TWIN_NAME, _OWN_MOTION_PRODUCER_NAME)
_PLAN_ID_PATTERN = re.compile(r"[0-9a-f]{64}")


@pytest.fixture(scope="module")
def mistakes_video():
    return _ltx_config(_ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME)


@pytest.fixture(scope="module")
def own_motion_expert():
    return _ltx_config(_OWN_MOTION_NAME)


def test_the_own_motion_expert_its_norm_stats_twin_and_its_producer_are_registered_once():
    names = [config.name for config in _ltx.CONFIGS]

    for name in _OWN_MOTION_NAMES:
        assert names.count(name) == 1
        assert _registered_as_built(name)


def test_the_own_motion_expert_restores_the_mistake_upsampled_now_next_video_models_frozen_final_weights(
    own_motion_expert, mistakes_video
):
    loader = own_motion_expert.weight_loader

    assert isinstance(loader, _weight_loaders.JointCheckpointWarmStartWeightLoader)
    assert loader.restore_destination_only != _dataclass_default(type(loader), "restore_destination_only")
    frozen_directory = f"{_ltx._EU_MODELS}/checkpoints/frozen/{mistakes_video.name}/"
    assert loader.params_path.startswith(frozen_directory)
    assert loader.params_path.endswith(f"/{_ltx._NOW_NEXT_MISTAKES_VIDEO_MODEL_STEP}/params")
    assert mistakes_video.num_train_steps - 1 == _ltx._NOW_NEXT_MISTAKES_VIDEO_MODEL_STEP


@pytest.mark.parametrize("field", _BACKBONE_FIELDS_THAT_SHAPE_THE_VIDEO_CHECKPOINT)
def test_the_own_motion_expert_shares_the_backbone_fields_that_shape_the_mistake_upsampled_video_models_checkpoint(
    own_motion_expert, mistakes_video, field
):
    assert getattr(own_motion_expert.model, field) == getattr(mistakes_video.model, field)


@pytest.mark.parametrize("field", _ltx._LATENT_TEXT_FIELDS)
def test_the_own_motion_expert_packs_its_prompts_as_the_mistake_upsampled_video_model_does(
    own_motion_expert, mistakes_video, field
):
    assert getattr(own_motion_expert.model, field) == getattr(mistakes_video.model, field)


# What the expert reads of the objects that the mistake-upsampled video model reads from the shared europe
# bucket: the objects, and the frozen copies of them that the expert reads instead.
_FROZEN_VIDEO_INPUTS = (
    ("flora_step_tables_dir", _ltx._FLORA_STEP_TABLES, _ltx._FROZEN_FLORA_STEP_TABLES),
    ("argus_step_tables_dir", _ltx._ARGUS_CLOCKFIX_STEP_TABLES, _ltx._FROZEN_ARGUS_STEP_TABLES),
    ("episode_timing_path", _ltx._ABC_EPISODE_TIMING, _ltx._FROZEN_ABC_EPISODE_TIMING),
    ("episode_exclusions_path", _ltx._ABC_EPISODE_EXCLUSIONS, _ltx._FROZEN_ABC_EPISODE_EXCLUSIONS),
)
_FROZEN_STEP_TABLE_DIRECTORY_FIELDS = ("flora_step_tables_dir", "argus_step_tables_dir")


@pytest.mark.parametrize(
    "field", [field for field in _ltx._NOW_NEXT_VIDEO_DATA_FIELDS if field not in _FROZEN_STEP_TABLE_DIRECTORY_FIELDS]
)
def test_the_own_motion_expert_prompts_and_crops_its_samples_as_the_mistake_upsampled_video_model_does(
    own_motion_expert, mistakes_video, field
):
    assert getattr(own_motion_expert.data, field) == getattr(mistakes_video.data, field)


@pytest.mark.parametrize(("field", "source", "frozen"), _FROZEN_VIDEO_INPUTS[:2])
def test_the_own_motion_expert_reads_frozen_copies_of_the_step_tables_of_the_mistake_upsampled_video_model(
    own_motion_expert, mistakes_video, field, source, frozen
):
    assert getattr(mistakes_video.data, field) == source
    assert getattr(own_motion_expert.data, field) == frozen
    assert own_motion_expert.data.flora_step_tables == mistakes_video.data.flora_step_tables
    assert own_motion_expert.data.argus_step_tables == mistakes_video.data.argus_step_tables


@pytest.mark.parametrize(("field", "source", "frozen"), _FROZEN_VIDEO_INPUTS)
def test_every_frozen_input_of_the_own_motion_expert_mirrors_the_path_of_the_object_of_max_it_copies(
    field, source, frozen
):
    del field
    assert frozen != source
    assert frozen.startswith(f"{_ltx._FROZEN_INPUTS}/")
    assert _ltx._FROZEN_INPUTS.startswith(f"{_ltx._EU_MODELS}/")
    assert frozen.removeprefix(f"{_ltx._FROZEN_INPUTS}/") == source.removeprefix(f"{_ltx._EUROPE}/")


def test_the_own_motion_expert_reads_none_of_the_objects_of_max_that_it_has_frozen_copies_of(own_motion_expert):
    paths = _gcs_paths(own_motion_expert)

    for _, source, frozen in _FROZEN_VIDEO_INPUTS:
        assert not [path for path in paths if path.startswith(source)], source
        assert [path for path in paths if path.startswith(frozen)], frozen


def test_the_own_motion_expert_prompts_every_sample_with_its_current_and_next_step(own_motion_expert):
    data = own_motion_expert.data

    assert data.now_next_prompts
    assert data.flora_step_tables != _dataclass_default(type(data), "flora_step_tables")
    assert data.online_text_encoder != _dataclass_default(type(data), "online_text_encoder")


def test_the_own_motion_expert_prompts_under_another_step_rule_than_the_now_next_and_flora_configs(
    own_motion_expert, mistakes_video
):
    for max_config in (mistakes_video, _ltx_config(_ltx.LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME)):
        assert max_config.data.now_next_prompts or max_config.data.flora_step_returns
        assert max_config.data.now_next_step_rule != own_motion_expert.data.now_next_step_rule


def test_every_sub_dataset_of_the_own_motion_expert_views_its_cameras_as_the_mistake_upsampled_video_model_does(
    own_motion_expert, mistakes_video
):
    video_views = {sub.factory.assets.asset_id: sub.factory.image_views for sub in mistakes_video.data.sub_datasets}

    assert own_motion_expert.data.image_views == mistakes_video.data.image_views
    for sub in own_motion_expert.data.sub_datasets:
        assert sub.factory.image_views == video_views[sub.factory.assets.asset_id], sub.factory.assets.asset_id


def _asset_ids(subs) -> list[str]:
    return [sub.factory.assets.asset_id for sub in subs]


def test_action_mix_preserves_the_order_of_shared_video_sources(own_motion_expert, mistakes_video):
    ids = _asset_ids(own_motion_expert.data.sub_datasets)
    excluded = {"human_1m", "openneodata_single", "openneodata_umi", "droid", "robomind2"}
    assert ids == [asset for asset in _asset_ids(mistakes_video.data.sub_datasets) if asset not in excluded]


def test_the_own_motion_expert_reads_the_robocoin_agilex_cobot_magic_repos_as_the_mistake_upsampled_video_model_does(
    own_motion_expert, mistakes_video
):
    def robocoin_sub(config):
        (sub,) = [sub for sub in config.data.sub_datasets if isinstance(sub.factory, RoboCoinLeRobotDataConfig)]
        return sub

    expert_sub, video_sub = map(robocoin_sub, (own_motion_expert, mistakes_video))
    assert expert_sub.factory.include_agilex_cobot_magic_repos == video_sub.factory.include_agilex_cobot_magic_repos
    assert expert_sub.prompt_variant_free_dataset_prefixes == AGILEX_COBOT_MAGIC_DATASET_PREFIXES
    assert expert_sub.prompt_variant_free_dataset_prefixes == video_sub.prompt_variant_free_dataset_prefixes
    assert expert_sub.factory.joint_exclusion_table_path is not None
    assert expert_sub.factory.exclude_repos is not None
    assert "Cobot_Magic_pour_water_a" in expert_sub.factory.exclude_repos
    assert expert_sub.factory.exclude_repos == video_sub.factory.exclude_repos


def test_the_own_motion_expert_reads_hy_embodied_as_the_mistake_upsampled_video_model_does_last_in_its_mix(
    own_motion_expert, mistakes_video
):
    (video_hy,) = [
        sub for sub in mistakes_video.data.sub_datasets if isinstance(sub.factory, HyEmbodiedLeRobotDataConfig)
    ]
    expert_subs = own_motion_expert.data.sub_datasets

    assert expert_subs[-1] == _ltx._for_umi_proprio_action_expert(video_hy)
    assert [sub for sub in expert_subs if isinstance(sub.factory, HyEmbodiedLeRobotDataConfig)] == [expert_subs[-1]]
    assert expert_subs[-1].factory.discover_root == video_hy.factory.discover_root
    assert expert_subs[-1].factory.dataset_kind in own_motion_expert.data.flora_step_tables


def test_action_balance_preserves_video_weights_for_the_retained_datasets(own_motion_expert, mistakes_video):
    def weights_by_asset_id(config):
        balance = config.rolling_fragment_dataset_balance
        assert balance is not None
        assert balance.sub_dataset_weights is not None
        return dict(zip(_asset_ids(config.data.sub_datasets), balance.sub_dataset_weights, strict=True))

    expert_weights = weights_by_asset_id(own_motion_expert)

    video_weights = weights_by_asset_id(mistakes_video)
    assert expert_weights == {asset: video_weights[asset] for asset in expert_weights}
    assert expert_weights["hy_embodied"] == expert_weights["hifi_umi"]
    assert expert_weights["hy_embodied"] == _ltx._HY_EMBODIED_BALANCE_WEIGHT
    balance = own_motion_expert.rolling_fragment_dataset_balance
    video_balance = mistakes_video.rolling_fragment_dataset_balance
    assert (balance.exponent, balance.seed) == (video_balance.exponent, video_balance.seed)


@pytest.mark.parametrize(
    "setting",
    ["has_estimated_arm_placement", "absent_arms", "keeps_windows_without_actions", "reads_commands_as_state"],
)
def test_hy_embodied_and_hifi_umi_read_the_experts_history_and_arm_geometry_alike(own_motion_expert, setting):
    (hy,) = [f for f in _factories(own_motion_expert) if isinstance(f, HyEmbodiedLeRobotDataConfig)]
    (hifi,) = [f for f in _factories(own_motion_expert) if isinstance(f, HifiUmiLeRobotDataConfig)]

    assert getattr(hy, setting)() == getattr(hifi, setting)()
    assert not getattr(hy, setting)()


def test_hy_embodied_and_hifi_umi_take_the_same_start_filters_and_commanded_delay(own_motion_expert):
    (hy,) = [f for f in _factories(own_motion_expert) if isinstance(f, HyEmbodiedLeRobotDataConfig)]
    (hifi,) = [f for f in _factories(own_motion_expert) if isinstance(f, HifiUmiLeRobotDataConfig)]
    spec = _lerobot_rl_dataset.LeRobotDatasetSpec(name="spec", repo_id="spec", weight=1.0)

    for classes in (
        _shard_eligibility._IMAGE_WINDOW_START_FILTER_DATASET_CLASSES,
        _shard_eligibility._STATE_HISTORY_START_FILTER_DATASET_CLASSES,
    ):
        assert {hy.dataset_kind, hifi.dataset_kind} <= classes
    builtin_delay_seconds = _lerobot_rl_dataset.BaseLeRobotRlDataset._builtin_commanded_action_delay_s
    assert hy.commanded_action_delay_seconds(spec) == hifi.commanded_action_delay_seconds(spec) == builtin_delay_seconds
    assert own_motion_expert.data.commanded_action_groups != _dataclass_default(
        type(own_motion_expert.data), "commanded_action_groups"
    )


def test_the_own_motion_expert_does_not_upsample_the_clips_that_touch_a_mistake(own_motion_expert, mistakes_video):
    no_upsampling = _dataclass_default(type(own_motion_expert), "rolling_fragment_upsampling")

    assert mistakes_video.rolling_fragment_upsampling != no_upsampling
    assert own_motion_expert.rolling_fragment_upsampling == no_upsampling


def test_the_own_motion_expert_reads_abcs_timing_and_camera_sync_exclusions_of_the_mistake_upsampled_video_model(
    own_motion_expert, mistakes_video
):
    (abc,) = [factory for factory in _factories(own_motion_expert) if isinstance(factory, AbcLeRobotDataConfig)]
    (video_abc,) = [factory for factory in _factories(mistakes_video) if isinstance(factory, AbcLeRobotDataConfig)]

    assert video_abc.episode_timing_path == _ltx._ABC_EPISODE_TIMING
    assert abc.episode_timing_path == _ltx._FROZEN_ABC_EPISODE_TIMING
    assert video_abc.episode_exclusions_path == _ltx._ABC_EPISODE_EXCLUSIONS
    assert abc.episode_exclusions_path == _ltx._FROZEN_ABC_EPISODE_EXCLUSIONS
    assert abc.exclude_mistimed_episodes == video_abc.exclude_mistimed_episodes
    assert abc.reads_without_episode_timing == video_abc.reads_without_episode_timing
    assert abc.read_double_rate_episodes != video_abc.read_double_rate_episodes


def test_the_own_motion_expert_reads_the_abc_tree_and_split_that_the_video_models_exclusions_name_episodes_of(
    own_motion_expert, mistakes_video
):
    # The exclusion file names raw episode indices of that tree, and discovery raises for any other one.
    (abc,) = [factory for factory in _factories(own_motion_expert) if isinstance(factory, AbcLeRobotDataConfig)]
    (video_abc,) = [factory for factory in _factories(mistakes_video) if isinstance(factory, AbcLeRobotDataConfig)]

    assert abc.discover_root is not None
    assert abc.discover_root == video_abc.discover_root
    assert abc.discover_split == video_abc.discover_split
    assert abc.episode_allowlist_path == video_abc.episode_allowlist_path


def test_action_expert_uses_builtin_gripper_delays_with_one_beta_loader(own_motion_expert):
    assert own_motion_expert.data.commanded_action_delays == "built_in"
    assert own_motion_expert.data.commanded_action_groups == ("left_gripper", "right_gripper")
    assert own_motion_expert.data.achieved_actions
    assert len([f for f in _factories(own_motion_expert) if isinstance(f, AgiBotBetaLeRobotDataConfig)]) == 1
    beta_loader = _agibot_beta.AgiBotBetaLeRobotDataset
    assert beta_loader._builtin_commanded_action_delay_s == _agibot_beta.COMMANDED_GRIPPER_DELAY_SECONDS
    assert _lerobot_rl_dataset.BaseLeRobotRlDataset._builtin_commanded_action_delay_s == 0.0


def test_own_motion_expert_clips_actions_and_leaves_state_unscaled(own_motion_expert):
    data = own_motion_expert.data
    action_bound = (-ACTION_QUANTILE_CLIP_BOUND, ACTION_QUANTILE_CLIP_BOUND)

    assert data.normalization_scheme == "quantile"
    assert data.clip_normalized_bounds["actions"] == data.clip_normalized_bounds["next_actions"] == action_bound
    assert data.clip_normalized_bounds["state"] == data.clip_normalized_bounds["next_state"]
    assert data.skip_norm_mask["state"] == data.skip_norm_mask["next_state"] == tuple(range(16))


def test_the_own_motion_experts_bounds_and_skip_mask_satisfy_the_quantile_scheme_on_statistics_that_scale_the_state():
    data = _ltx_config(_OWN_MOTION_NAME).data
    # A state whose raw statistics are not the identity: the whole-state skip mask must make it one.
    state_statistics = _normalize.NormStats(
        mean=np.full(16, 3.0), std=np.full(16, 2.0), q01=np.full(16, -4.0), q99=np.full(16, 9.0)
    )
    action_statistics = _normalize.NormStats(
        mean=np.zeros(20), std=np.ones(20), q01=np.full(20, -2.0), q99=np.full(20, 2.0)
    )
    # The statistics as the data config loads them: rekeyed for chunk-wise-delta actions, which aliases `next_state`
    # to the raw state statistics before any skip mask applies.
    loaded_statistics = remap_chunk_delta_norm_stats(
        {"state": state_statistics, "actions_chunk_delta": action_statistics}, source_description="synthetic statistics"
    )
    arguments = {
        "norm_stats": loaded_statistics,
        "skip_norm_mask": data.skip_norm_mask,
        "action_history_steps": data.action_history_steps,
    }

    validate_quantile_scheme(clip_normalized_bounds=data.clip_normalized_bounds, **arguments)
    with pytest.raises(ValueError, match="clips every action-like key"):
        validate_quantile_scheme(
            clip_normalized_bounds={**data.clip_normalized_bounds, "actions": (-5.0, 5.0)}, **arguments
        )
    with pytest.raises(ValueError, match="state"):
        validate_quantile_scheme(
            clip_normalized_bounds=data.clip_normalized_bounds, **{**arguments, "skip_norm_mask": {"actions": (18, 19)}}
        )


@pytest.fixture(scope="module")
def by_lag_expert(own_motion_expert):
    return _delta.override(own_motion_expert, name="by_lag", **{"model.expert_history.state.variant": "legacy_by_lag"})


def test_own_motion_history_matches_the_loader_contract(own_motion_expert):
    state_history = _state_history_spec(own_motion_expert.model)
    layout = state_history.layout

    assert layout.is_own_motion
    assert layout.feature_dim == (
        _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM
        + _joint_config.EXPERT_UMI_PROPRIO_OWN_MOTION_PER_LAG_DIM * len(state_history.lag_seconds)
    )
    assert own_motion_expert.model.expert_state_history_contract == layout.data_contract()
    validate_expert_arm_pose_contract(own_motion_expert.data, own_motion_expert.model)
    validate_history_contract(own_motion_expert.data, own_motion_expert.model)


def test_the_own_motion_experts_lag_embedding_takes_twenty_inputs_where_the_by_lag_experts_takes_thirty_eight(
    own_motion_expert, by_lag_expert
):
    (flow_expert,) = own_motion_expert.model.resolved_mot_config.experts
    (by_lag_flow_expert,) = by_lag_expert.model.resolved_mot_config.experts
    prefix = flow_expert.proprio_prefix
    by_lag_prefix = by_lag_flow_expert.proprio_prefix

    assert (prefix.current_dim, prefix.lag_dim) == (
        _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM,
        _joint_config.EXPERT_UMI_PROPRIO_OWN_MOTION_PER_LAG_DIM,
    )
    assert (by_lag_prefix.current_dim, by_lag_prefix.lag_dim) == (
        _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM,
        _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM,
    )
    assert prefix.order == _state_history_spec(own_motion_expert.model).layout.prefix_order
    assert dataclasses.replace(prefix, lag_dim=by_lag_prefix.lag_dim, order=by_lag_prefix.order) == by_lag_prefix
    assert dataclasses.replace(flow_expert, proprio_prefix=by_lag_prefix) == by_lag_flow_expert


def test_the_own_motion_scaling_statistics_sit_next_to_the_normalization_statistics_its_twin_writes(own_motion_expert):
    twin = _ltx_config(_OWN_MOTION_TWIN_NAME)
    assets_dir = epath.Path(own_motion_expert.data.assets.assets_dir)
    scaling_path = epath.Path(_state_history_spec(own_motion_expert.model).scaling_path)

    assert scaling_path == assets_dir / _ltx._UMI_PROPRIO_STATS_FILENAME
    assert assets_dir.name == own_motion_expert.name
    assert twin.data.assets == own_motion_expert.data.assets
    assert own_motion_expert.data.resolve_asset_id() == twin.data.repo_id


_RUN_CATALOG_ID = "a" * 64
_OTHER_CATALOG_ID = "b" * 64


def _own_motion_run_reading_statistics_under(config, directory):
    """`config` with the catalog `_RUN_CATALOG_ID` and its scaling statistics and data assets under `directory`."""
    return _delta.override(
        config,
        name=f"{config.name}_under_test",
        rolling_fragment_catalog_path=f"{directory}/catalog-{_RUN_CATALOG_ID}.json",
        **{
            "model.expert_history.state.scaling_path": f"{directory}/scaling/{_ltx._UMI_PROPRIO_STATS_FILENAME}",
            "data.assets.assets_dir": f"{directory}/norm_stats",
        },
    )


def _freeze_scaling_statistics(config, *, catalog_id: str, norm_stats_path: str) -> None:
    """Write the scaling statistics `config` reads, over `catalog_id` and the state statistics at `norm_stats_path`."""
    state_history = _state_history_spec(config.model)
    feature_dim = state_history.layout.feature_dim
    _umi_proprio.write_expert_umi_proprio_statistics(
        state_history.scaling_path,
        norm_stats=_normalize.NormStats(
            mean=np.zeros(feature_dim, dtype=np.float32),
            std=np.ones(feature_dim, dtype=np.float32),
            q01=np.full(feature_dim, -2.0, dtype=np.float32),
            q99=np.full(feature_dim, 2.0, dtype=np.float32),
        ),
        layout=state_history.layout,
        samples_per_source={(0,): 7},
        catalog_id=catalog_id,
        norm_stats_path=norm_stats_path,
        valid_counts=np.full(feature_dim, 7, dtype=np.int64),
    )


def test_the_own_motion_expert_trains_on_scaling_statistics_frozen_over_its_catalog_and_normalization_statistics(
    own_motion_expert, tmp_path
):
    config = _own_motion_run_reading_statistics_under(own_motion_expert, tmp_path)
    provenance = _config_validation.expert_proprio_provenance(config)
    _freeze_scaling_statistics(config, **provenance._asdict())

    _config_validation.validate_expert_proprio_statistics(config)

    asset_directory = tmp_path / "norm_stats" / config.data.resolve_asset_id()
    assert provenance == (_RUN_CATALOG_ID, str(asset_directory / "norm_stats.json"))


@pytest.mark.parametrize(
    ("recorded", "match"),
    [
        ({"catalog_id": _OTHER_CATALOG_ID}, "catalog_id="),
        ({"norm_stats_path": "/elsewhere/joint/norm_stats.json"}, "norm_stats_path="),
    ],
    ids=["another_catalog", "another_normalization_statistics"],
)
def test_the_own_motion_expert_refuses_scaling_statistics_frozen_over_other_data(
    own_motion_expert, tmp_path, recorded, match
):
    config = _own_motion_run_reading_statistics_under(own_motion_expert, tmp_path)
    provenance = _config_validation.expert_proprio_provenance(config)
    _freeze_scaling_statistics(config, **{**provenance._asdict(), **recorded})

    with pytest.raises(ValueError, match=match):
        _config_validation.validate_expert_proprio_statistics(config)


def test_the_registered_own_motion_expert_refuses_scaling_statistics_frozen_over_another_catalog_than_it_names(
    own_motion_expert, tmp_path
):
    """Statistics frozen over another catalog than the one the registered config names are refused."""
    config = _delta.override(
        own_motion_expert,
        name=f"{own_motion_expert.name}_under_test",
        **{
            "model.expert_history.state.scaling_path": f"{tmp_path}/{_ltx._UMI_PROPRIO_STATS_FILENAME}",
            "data.assets.assets_dir": f"{tmp_path}/norm_stats",
        },
    )
    _freeze_scaling_statistics(
        config,
        catalog_id=_OTHER_CATALOG_ID,
        norm_stats_path=_config_validation.normalization_statistics_path(config, config.data.resolve_asset_id()),
    )

    with pytest.raises(ValueError, match="catalog_id="):
        _config_validation.validate_expert_proprio_statistics(config)


@pytest.mark.parametrize(
    ("catalog_path", "match"),
    [
        (None, "sets no rolling_fragment_catalog_path"),
        ("/plans/a-catalog.json", r"not named catalog-<catalog id>\.json"),
    ],
    ids=["no_catalog", "unnamed_catalog"],
)
def test_scaling_statistics_need_a_catalog_whose_id_the_config_names(catalog_path, match):
    config = types.SimpleNamespace(
        name="run", rolling_fragment_catalog_path=catalog_path, expert_proprio_stats_catalog_path=None
    )

    with pytest.raises(ValueError, match=match):
        _config_validation.expert_proprio_provenance(config)


def test_the_scaling_statistics_of_other_state_histories_are_neither_bound_to_a_catalog_nor_read(
    by_lag_expert, mistakes_video, tmp_path
):
    missing_statistics = f"{tmp_path}/missing.json"
    by_lag = _delta.override(
        by_lag_expert,
        name=f"{by_lag_expert.name}_under_test",
        **{"model.expert_history.state.scaling_path": missing_statistics},
    )

    _config_validation.validate_expert_proprio_statistics(by_lag)
    _config_validation.validate_expert_proprio_statistics(mistakes_video)

    assert not epath.Path(missing_statistics).exists()
    assert not _state_history_spec(by_lag.model).layout.is_own_motion
    assert mistakes_video.model.expert_history == _joint_config.ExpertHistoryConfig()


def test_norm_stats_disable_history_and_production_preserves_the_expert(own_motion_expert):
    twin = _ltx_config(_OWN_MOTION_TWIN_NAME)
    producer = _ltx_config(_OWN_MOTION_PRODUCER_NAME)

    assert twin.model.expert_history == _joint_config.ExpertHistoryConfig()
    assert len(twin.data.sub_datasets) == len(own_motion_expert.data.sub_datasets)
    twin_stream = _norm_stats_stream_by_factory_type(twin)
    assert twin_stream.pop(HyEmbodiedLeRobotDataConfig) == twin_stream[HifiUmiLeRobotDataConfig]
    assert twin.data.normalization_scheme == own_motion_expert.data.normalization_scheme
    assert producer.model == own_motion_expert.model
    producer_diff_paths = _diff_paths(own_motion_expert, producer)
    assert ".name" in producer_diff_paths
    assert producer_diff_paths <= {
        ".name",
        ".num_workers",
        ".prefetch_factor",
        ".dataloader_worker_batch_size",
        ".rolling_fragment_low_transitions",
        ".rolling_fragment_target_transitions",
        ".rolling_fragment_emergency_transitions",
        ".rolling_fragment_mandatory_free_bytes",
    }
    assert producer.latent_queue == own_motion_expert.latent_queue


def test_norm_stats_filters_and_episode_limits_follow_the_dataset_when_the_mix_is_reordered(own_motion_expert):
    reordered = dataclasses.replace(
        own_motion_expert,
        data=dataclasses.replace(own_motion_expert.data, sub_datasets=own_motion_expert.data.sub_datasets[::-1]),
    )
    twin = _ltx._umi_proprio_compute_norm_stats_twin(reordered)
    assert _norm_stats_stream_by_factory_type(twin) == _norm_stats_stream_by_factory_type(
        _ltx_config(_OWN_MOTION_TWIN_NAME)
    )


def test_expert_schedule_decays_over_the_full_training_run(own_motion_expert):
    assert own_motion_expert.num_train_steps == own_motion_expert.lr_schedule.decay_steps


def test_the_own_motion_expert_and_its_twins_write_only_in_their_own_bucket_and_under_their_own_name(
    own_motion_expert,
):
    configs = [_ltx_config(name) for name in _OWN_MOTION_NAMES]
    other_written_paths = {
        path for other in _ltx.CONFIGS if other.name not in _OWN_MOTION_NAMES for path in _written_paths(other)
    }

    written = (
        own_motion_expert.latent_queue.root,
        own_motion_expert.checkpoint_base_dir,
        own_motion_expert.data_loader_dataset_cache_mirror,
        own_motion_expert.data.assets.assets_dir,
        _state_history_spec(own_motion_expert.model).scaling_path,
        own_motion_expert.rolling_fragment_catalog_path,
    )
    assert {_bucket_of(uri) for uri in written} == {_bucket_of(_ltx._EU_MODELS)}
    for config in configs:
        assert _written_paths(config)
        assert all(path.endswith(f"/{_OWN_MOTION_NAME}") for path in _written_paths(config))
        assert not _written_paths(config) & other_written_paths
    assert own_motion_expert.latent_queue.allow_soft_delete_bucket == _dataclass_default(
        type(own_motion_expert.latent_queue), "allow_soft_delete_bucket"
    )


@pytest.mark.parametrize("name", [_OWN_MOTION_NAME, _OWN_MOTION_PRODUCER_NAME])
def test_the_own_motion_expert_and_its_producer_name_a_pinned_rolling_fragment_plan(name):
    """Without a plan a producer samples from the plain shuffled loader and fills its queue without any error."""
    config = _ltx_config(name)
    plan_fields = (
        "rolling_fragment_catalog_path",
        "rolling_fragment_epoch_plan_path",
        "rolling_fragment_host_runtime_directory",
        "rolling_fragment_cache_root",
    )

    assert all(getattr(config, field) != _dataclass_default(type(config), field) for field in plan_fields)
    plan_directory, plan_id = _plan_directory_and_id(config)
    catalog_path = epath.Path(config.rolling_fragment_catalog_path)
    catalog_id = catalog_path.name.removeprefix("catalog-").removesuffix(".json")
    assert catalog_path.parent == plan_directory
    assert catalog_path.name == f"catalog-{catalog_id}.json"
    assert _PLAN_ID_PATTERN.fullmatch(catalog_id), catalog_id
    assert _PLAN_ID_PATTERN.fullmatch(plan_id), plan_id
    assert _OWN_MOTION_NAME in str(plan_directory)
    assert config.rolling_fragment_cache_root.endswith(f"/{_OWN_MOTION_NAME}")


@pytest.mark.parametrize("name", _OWN_MOTION_NAMES)
def test_every_gcs_path_of_an_own_motion_config_is_in_europe_west4(monkeypatch, name):
    _use_gcp_region(monkeypatch, "europe-west4")
    _training_utils.validate_config_gcs_regions(_ltx_config(name))

    _use_gcp_region(monkeypatch, "us-central2")
    with pytest.raises(ValueError, match="region mismatch"):
        _training_utils.validate_config_gcs_regions(_ltx_config(name))


# =============================================================================
# Hiding absent grippers needs experts with a vector proprio of their own
# =============================================================================

_UMI_TOKENS_EXPERT_FIELDS = {
    "action_gripper_conditioning": True,
    "expert_history": _joint_config.ExpertHistoryConfig(
        state=_joint_config.StateHistorySpec(
            lag_seconds=(0.1, 0.2),
            scaling_path="umi_proprio_statistics.json",
            encoder_hidden_dim=8,
            variant="legacy_by_lag",
        )
    ),
}


def _small_ltx_model(**fields) -> _joint_config.JointVideoModelConfig:
    """The LTX video models' layout and cross-attention gripper conditioning, on which each test sets the experts'
    proprio and the gripper mask."""
    return _joint_config.JointVideoModelConfig(
        backbone=_ltx._ltx_backbone(_ltx._EUROPE), value_loss_weight=0.0, **_ltx._LTX_MODEL_FIELDS, **fields
    )


def _small_ltx_model_with_a_flow_expert(**fields) -> _joint_config.JointVideoModelConfig:
    from maxdiffusion.models.joint.mot_config import MoTExpertSpec
    from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
    from maxdiffusion.models.joint.mot_config import MoTSpec
    from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
    from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

    flow_expert = MoTExpertSpec(
        name="flow",
        hidden_dim=32,
        ffn_dim=64,
        token_inputs=(MoTNoisedActionTokenInputSpec(),),
        readouts=(),
        velocity_heads=(MoTVelocityHeadSpec(),),
        modulation="adaln",
        timestep_conditioning=MoTTimestepConditioningSpec(),
    )
    return _small_ltx_model(mot_config=MoTSpec(experts=(flow_expert,)), predict_actions=True, **fields)


@pytest.mark.parametrize(
    "expert_fields",
    [
        pytest.param({}, id="experts_read_the_backbones_proprio"),
        pytest.param(_UMI_TOKENS_EXPERT_FIELDS, id="flow_expert_reads_umi_proprio_as_tokens"),
    ],
)
def test_experts_without_a_vector_proprio_of_their_own_refuse_the_absent_gripper_mask(expert_fields):
    with pytest.raises(ValueError, match="MoT experts need their own vector proprio"):
        _small_ltx_model_with_a_flow_expert(mask_absent_grippers=True, **expert_fields)


def test_experts_with_a_vector_proprio_of_their_own_accept_the_absent_gripper_mask():
    model = _small_ltx_model_with_a_flow_expert(mask_absent_grippers=True, action_gripper_conditioning=True)

    assert model.mask_absent_grippers
    assert model.expert_proprio_dim is not None


@pytest.mark.parametrize(
    "expert_fields",
    [
        pytest.param({}, id="experts_read_the_backbones_proprio"),
        pytest.param(_UMI_TOKENS_EXPERT_FIELDS, id="flow_expert_reads_umi_proprio_as_tokens"),
    ],
)
def test_experts_without_a_vector_proprio_accept_configuration_with_masking_off(expert_fields):
    model = _small_ltx_model_with_a_flow_expert(mask_absent_grippers=False, **expert_fields)

    assert not model.mask_absent_grippers
    assert model.expert_proprio_dim is None


def test_a_model_without_experts_accepts_configuration_with_masking_on():
    model = _small_ltx_model(mask_absent_grippers=True)

    assert model.mot_config is None
    assert model.mask_absent_grippers


def test_flora_prompt_configs_use_measured_delays_except_own_motion_experts():
    """Both action experts share the video model's prompts but use the loaders' built-in delays."""
    joint_configs = [config for config in _ltx.CONFIGS if isinstance(config.data, JointLeRobotDataConfig)]

    for config in joint_configs:
        data = config.data
        reads_flora_steps = data.flora_step_tables_dir is not None
        if config.name in (*_OWN_MOTION_NAMES, *_OWN_MOTION_PDD_NAMES):
            assert reads_flora_steps, config.name
            assert data.commanded_action_delays == "built_in", config.name
        else:
            assert (data.commanded_action_delays == "measured") == reads_flora_steps, config.name
    assert (not joint_configs) or any(config.data.commanded_action_delays == "built_in" for config in joint_configs)


# =============================================================================
# The own-motion L1 action expert on the PDD-distilled now/next video model
# =============================================================================

_OWN_MOTION_PDD_NAME = _ltx.LTX25_OWN_MOTION_PDD_NAME
_OWN_MOTION_PDD_PRODUCER_NAME = f"{_OWN_MOTION_PDD_NAME}_producer"
_OWN_MOTION_PDD_NAMES = (_OWN_MOTION_PDD_NAME, _OWN_MOTION_PDD_PRODUCER_NAME)
# What the PDD expert changes of the own-motion expert: the video weights it restores, the PDD heads its model
# carries, and the experiment, queue, caches and checkpoints its run writes under its own name.
_OWN_MOTION_PDD_DIFFS_VS_OWN_MOTION = frozenset(
    {
        ".name",
        ".exp_name",
        ".weight_loader.params_path",
        ".model.pdd",
        ".latent_queue.root",
        ".data_loader_dataset_cache_mirror",
        ".data_loader_shared_array_directory",
        ".data_loader_dataset_cache_directory",
        ".rolling_fragment_cache_root",
    }
)


@pytest.fixture(scope="module")
def pdd_student():
    student = _ltx_config(_ltx.LTX25_DISTILL_NAME)
    assert _pdd.distills(student.model.pdd)
    return student


@pytest.fixture(scope="module")
def own_motion_pdd_expert():
    return _ltx_config(_OWN_MOTION_PDD_NAME)


def test_the_own_motion_pdd_expert_and_its_producer_are_registered_once():
    names = [config.name for config in _ltx.CONFIGS]

    for name in _OWN_MOTION_PDD_NAMES:
        assert names.count(name) == 1
        assert _registered_as_built(name)


def test_the_own_motion_pdd_expert_restores_the_trunk_and_heads_of_the_frozen_copy_of_the_pdd_students_last_save(
    own_motion_pdd_expert, pdd_student
):
    loader = own_motion_pdd_expert.weight_loader

    assert isinstance(loader, _weight_loaders.JointCheckpointWarmStartWeightLoader)
    assert loader.restore_destination_only != _dataclass_default(type(loader), "restore_destination_only")
    frozen_directory = f"{_ltx._EU_MODELS}/checkpoints/frozen/{pdd_student.name}/{pdd_student.seed}/"
    assert loader.params_path == f"{frozen_directory}{pdd_student.num_train_steps - 1}/params"


def test_the_own_motion_pdd_expert_differs_from_the_own_motion_expert_only_in_its_video_weights_heads_and_writes(
    own_motion_expert, own_motion_pdd_expert
):
    assert _diff_paths(own_motion_expert, own_motion_pdd_expert) == _OWN_MOTION_PDD_DIFFS_VS_OWN_MOTION


def test_the_own_motion_pdd_expert_carries_the_students_heads_without_a_teacher(
    own_motion_expert, own_motion_pdd_expert, pdd_student
):
    pdd = own_motion_pdd_expert.model.pdd

    assert pdd == dataclasses.replace(
        pdd_student.model.pdd, distill=False, teacher_params_path=None, negative_text_embeddings_path=None
    )
    assert own_motion_pdd_expert.model.mot_config == own_motion_expert.model.mot_config
    assert own_motion_pdd_expert.model.backbone.validation_solver == own_motion_expert.model.backbone.validation_solver


def test_the_own_motion_pdd_expert_freezes_the_trunk_and_the_pdd_heads_and_trains_only_the_experts(
    own_motion_expert, own_motion_pdd_expert
):
    parameter = nnx.Param(np.zeros((1,)))
    freeze = own_motion_pdd_expert.freeze_filter

    assert freeze is own_motion_expert.freeze_filter is _ltx.MOT_EXPERTS_ONLY_FREEZE_FILTER
    for frozen_path in (
        ("pdd_heads", "kernel"),
        ("pdd_heads", "bias"),
        ("backbone", "blocks", 0, "attn1", "to_q", "kernel"),
        ("backbone", "proj_out", "kernel"),
        ("vae", "encoder", "kernel"),
    ):
        assert freeze(frozen_path, parameter), frozen_path
    for trainable_path in (
        ("backbone", "mot_experts", 0, "layers", 0, "ffn", "kernel"),
        ("backbone", "mot_experts", 0, "proprio_prefix_lag_embed", "fc1", "kernel"),
    ):
        assert not freeze(trainable_path, parameter), trainable_path


def test_the_own_motion_pdd_expert_passes_the_trainers_config_validation(own_motion_pdd_expert):
    _config_validation.validate_config(own_motion_pdd_expert)


def test_the_own_motion_pdd_expert_and_its_producer_encode_latents_with_the_own_motion_experts_fingerprint(
    own_motion_expert, own_motion_pdd_expert
):
    producer = _ltx_config(_OWN_MOTION_PDD_PRODUCER_NAME)

    fingerprints = {
        config.video_latent_encoding_fingerprint for config in (own_motion_expert, own_motion_pdd_expert, producer)
    }

    assert len(fingerprints) == 1


def test_the_own_motion_pdd_expert_reads_the_data_artifacts_of_the_own_motion_expert_by_path(
    own_motion_expert, own_motion_pdd_expert
):
    for field in (
        "rolling_fragment_catalog_path",
        "rolling_fragment_epoch_plan_path",
        "rolling_fragment_host_runtime_directory",
    ):
        assert getattr(own_motion_pdd_expert, field) == getattr(own_motion_expert, field), field
    assert own_motion_pdd_expert.data == own_motion_expert.data
    assert own_motion_pdd_expert.model.expert_history == own_motion_expert.model.expert_history
    assert epath.Path(own_motion_pdd_expert.data.assets.assets_dir).name == _OWN_MOTION_NAME
    assert _config_validation.expert_proprio_provenance(
        own_motion_pdd_expert
    ) == _config_validation.expert_proprio_provenance(own_motion_expert)


def test_the_own_motion_pdd_expert_and_its_producer_write_only_in_their_own_bucket_and_under_their_own_name(
    own_motion_expert, own_motion_pdd_expert
):
    configs = [_ltx_config(name) for name in _OWN_MOTION_PDD_NAMES]
    other_written_paths = {
        path for other in _ltx.CONFIGS if other.name not in _OWN_MOTION_PDD_NAMES for path in _written_paths(other)
    }

    for config in configs:
        assert _written_paths(config)
        assert all(path.endswith(f"/{_OWN_MOTION_PDD_NAME}") for path in _written_paths(config))
        assert not _written_paths(config) & other_written_paths
    assert own_motion_pdd_expert.checkpoint_dir != own_motion_expert.checkpoint_dir
    assert own_motion_pdd_expert.checkpoint_dir.parent.parent.name == _OWN_MOTION_PDD_NAME
    assert own_motion_pdd_expert.exp_name != own_motion_expert.exp_name
    written = (own_motion_pdd_expert.latent_queue.root, own_motion_pdd_expert.checkpoint_base_dir)
    assert {_bucket_of(uri) for uri in written} == {_bucket_of(_ltx._EU_MODELS)}


def test_the_own_motion_pdd_producer_is_the_own_motion_producer_for_the_pdd_experts_queue(own_motion_pdd_expert):
    producer = _ltx_config(_OWN_MOTION_PDD_PRODUCER_NAME)
    own_motion_producer = _ltx_config(_OWN_MOTION_PRODUCER_NAME)

    assert producer.model == own_motion_pdd_expert.model
    assert producer.latent_queue == own_motion_pdd_expert.latent_queue
    assert _diff_paths(own_motion_producer, producer) == _OWN_MOTION_PDD_DIFFS_VS_OWN_MOTION


@pytest.mark.parametrize("name", _OWN_MOTION_PDD_NAMES)
def test_every_gcs_path_of_an_own_motion_pdd_config_is_in_europe_west4(monkeypatch, name):
    _use_gcp_region(monkeypatch, "europe-west4")
    _training_utils.validate_config_gcs_regions(_ltx_config(name))

    _use_gcp_region(monkeypatch, "us-central2")
    with pytest.raises(ValueError, match="region mismatch"):
        _training_utils.validate_config_gcs_regions(_ltx_config(name))


# =============================================================================
# Serving the own-motion expert on the now/next video model, prompted with one Now/Next string
# =============================================================================


@pytest.mark.parametrize(
    ("serve_name", "trainer_name"),
    [
        (_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME, _OWN_MOTION_NAME),
        (_ltx.LTX25_OWN_MOTION_PDD_SERVE_NAME, _OWN_MOTION_PDD_NAME),
    ],
)
def test_action_policy_loads_the_last_step_of_its_trainer(serve_name, trainer_name):
    policy = _ltx_config(serve_name)
    step = _ltx_config(trainer_name).num_train_steps - 1
    assert policy.data.assets.assets_dir == f"{_ltx._yam_serve_checkpoint_dir(serve_name, step)}/assets"
    assert _registered_as_built(serve_name)


def test_an_own_motion_serve_twin_changes_only_serving_fields_of_the_own_motion_expert(own_motion_expert):
    serve_name = _ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME
    allowed = (*_UMI_SERVE_DIFF_PREFIXES_VS_TRAINER, ".model.mask_absent_cameras")

    assert not _outside(_diff_paths(own_motion_expert, _ltx_config(serve_name)), allowed, {".data"})


def test_an_own_motion_serve_twin_publishes_the_now_next_style(mistakes_video):
    twin = _ltx_config(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)

    assert twin.policy_metadata["prompt_style"] == dict(NOW_NEXT_FLORA_V2_PROMPT_STYLE)
    assert "eef_calibration" not in twin.policy_metadata
    assert twin.policy_metadata["skip_latent_prompts"] == list(mistakes_video.data.skip_subtask_instructions)
    assert twin.model.latent_prompt_frame_offsets == mistakes_video.model.latent_prompt_frame_offsets
    assert twin.model.text_seq_len == mistakes_video.model.text_seq_len


# =============================================================================
# Serving the own-motion expert on the PDD video model
# =============================================================================

# What the PDD twin changes beyond the serving fields every UMI twin does: the camera mask the three-camera YAM rig
# never needs, and the sampler it generates video with.
_PDD_SERVE_DIFF_PREFIXES_VS_TRAINER = (
    *_UMI_SERVE_DIFF_PREFIXES_VS_TRAINER,
    ".model.mask_absent_cameras",
    ".model.backbone.validation_",
)


@pytest.fixture(scope="module")
def pdd_policy():
    return _ltx_config(_ltx.LTX25_OWN_MOTION_PDD_SERVE_NAME)


def test_the_own_motion_pdd_serve_twin_changes_only_serving_fields_of_the_own_motion_pdd_expert(
    own_motion_pdd_expert, pdd_policy
):
    diff_paths = _diff_paths(own_motion_pdd_expert, pdd_policy)

    assert not _outside(diff_paths, _PDD_SERVE_DIFF_PREFIXES_VS_TRAINER, {".data"})


def test_the_own_motion_pdd_serve_twin_samples_video_as_the_pdd_student_does_and_publishes_it(pdd_student, pdd_policy):
    twin = pdd_policy
    student_backbone = pdd_student.model.backbone

    assert twin.model.backbone.validation_solver == student_backbone.validation_solver
    assert twin.model.backbone.validation_num_steps == student_backbone.validation_num_steps
    assert twin.policy_metadata["video_sampler"] == {
        "solver": twin.model.backbone.validation_solver,
        "passes": twin.model.backbone.validation_num_steps,
    }
    assert twin.model.pdd == dataclasses.replace(
        pdd_student.model.pdd, distill=False, teacher_params_path=None, negative_text_embeddings_path=None
    )
    twin.model.pdd.block_nodes(twin.model.backbone.validation_num_steps)


def test_the_own_motion_pdd_serve_twin_generates_unguided_on_one_data_row(pdd_policy):
    model = pdd_policy.model

    for field_name in (
        "classifier_free_guidance_scale",
        "classifier_free_guidance_rescale",
        "zero_action_guidance_scale",
        "ici_data_parallelism",
    ):
        assert getattr(model, field_name) == _dataclass_default(_joint_config.JointVideoModelConfig, field_name), (
            field_name
        )
    assert model.ici_tensor_parallelism == _ltx._YAM_SERVE_MODEL_FIELDS["ici_tensor_parallelism"]


def test_the_own_motion_pdd_serve_twin_prompts_with_one_now_next_string(pdd_student, pdd_policy):
    twin = pdd_policy

    assert twin.policy_metadata["prompt_style"] == dict(NOW_NEXT_FLORA_V2_PROMPT_STYLE)
    assert "eef_calibration" not in twin.policy_metadata
    assert twin.policy_metadata["skip_latent_prompts"] == list(pdd_student.data.skip_subtask_instructions)
    assert twin.model.latent_prompt_frame_offsets == pdd_student.model.latent_prompt_frame_offsets
    assert twin.model.text_seq_len == pdd_student.model.text_seq_len
    assert twin.model.mask_absent_cameras == _dataclass_default(
        _joint_config.JointVideoModelConfig, "mask_absent_cameras"
    )


def test_the_own_motion_pdd_serve_twin_reads_its_assets_and_statistics_from_its_merged_checkpoint(pdd_policy):
    twin = pdd_policy
    checkpoint_dir = _ltx._yam_serve_checkpoint_dir(twin.name, _ltx._ACTION_SERVE_STEP)
    scaling_path = epath.Path(_state_history_spec(twin.model).scaling_path)

    assert str(scaling_path.parent) == twin.data.assets.assets_dir == f"{checkpoint_dir}/assets"
    assert not str(scaling_path).startswith("gs://")
    assert twin.model.backbone_feature_depth == _ltx._YAM_SERVE_MODEL_FIELDS["backbone_feature_depth"]
    assert twin.model.include_vae == _ltx._YAM_SERVE_MODEL_FIELDS["include_vae"]
    assert twin.model.backbone.vae_include_decoder == _ltx._YAM_SERVE_BACKBONE_FIELDS["vae_include_decoder"]


def test_every_gcs_path_of_the_own_motion_pdd_serve_twin_is_in_the_serve_hosts_bucket(monkeypatch, pdd_policy):
    twin = pdd_policy
    paths = _gcs_paths(twin)

    assert paths
    assert all(path.startswith(f"{_ltx._US_MODELS}/") for path in paths), paths
    _use_gcp_region(monkeypatch, "us-central2")
    _training_utils.validate_config_gcs_regions(twin)
    _use_gcp_region(monkeypatch, "europe-west4")
    with pytest.raises(ValueError, match="region mismatch"):
        _training_utils.validate_config_gcs_regions(twin)


def test_the_own_motion_pdd_serve_twin_is_refused_heads_distilled_on_another_grid_than_the_students(
    own_motion_pdd_expert, pdd_student
):
    student_model = pdd_student.model
    student_on_another_grid = dataclasses.replace(student_model.pdd, grid_shift=student_model.pdd.grid_shift + 1.0)
    other_grid = dataclasses.replace(pdd_student, model=dataclasses.replace(student_model, pdd=student_on_another_grid))

    with pytest.raises(AssertionError, match="distilled on the grid"):
        _ltx._own_motion_pdd_yam_serve(own_motion_pdd_expert, other_grid, name="twin", step=1)


def test_the_own_motion_pdd_serve_twin_is_refused_a_pass_count_the_heads_were_not_trained_for(
    own_motion_pdd_expert, pdd_student
):
    student_model = pdd_student.model
    untrained_passes = dataclasses.replace(
        pdd_student,
        model=dataclasses.replace(
            student_model, backbone=dataclasses.replace(student_model.backbone, validation_num_steps=3)
        ),
    )

    with pytest.raises(ValueError, match="not divisible"):
        _ltx._own_motion_pdd_yam_serve(own_motion_pdd_expert, untrained_passes, name="twin", step=1)


# =============================================================================
# The now/next serve twins read one string in every latent, so they take no schedule with other text
# =============================================================================

_NOW_NEXT_SERVE_TWIN_NAMES = (
    _ltx.LTX25_OWN_MOTION_NOW_NEXT_GPU_SERVE_NAME,
    _ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME,
    _ltx.LTX25_OWN_MOTION_PDD_SERVE_NAME,
    _ltx.LTX25_OWN_MOTION_PDD_GPU_SERVE_NAME,
)
_NOW_NEXT_TEXT = "Now: pick up the cup. Next: pour the water."


def _scheduled_latent_prompts(twin, tmp_path) -> _text_embedding_lookup.ScheduledLatentPrompts:
    data = twin.data.create(tmp_path, twin.model, load_norm_stats=False)
    (scheduled,) = [
        transform
        for transform in data.data_transforms.inputs
        if isinstance(transform, _text_embedding_lookup.ScheduledLatentPrompts)
    ]
    return scheduled


@pytest.mark.parametrize("name", _NOW_NEXT_SERVE_TWIN_NAMES)
def test_a_now_next_serve_twin_has_every_latent_read_the_request_prompt_and_says_a_schedule_may_only_repeat_it(
    name, tmp_path
):
    twin = _ltx_config(name)
    scheduled = _scheduled_latent_prompts(twin, tmp_path)
    num_latents = len(twin.model.latent_prompt_frame_offsets)
    repeating_schedule = [{"start_s": 0.0, "end_s": 5.0, "prompt": _NOW_NEXT_TEXT}]

    protocol = twin.policy_metadata["prompt_schedule_protocol"]
    assert scheduled.one_prompt_for_every_latent == ("window_prompts" in protocol)
    assert protocol["window_prompts"] == "request_prompt_only"
    assert scheduled({"prompt": _NOW_NEXT_TEXT})["latent_prompts"] == (_NOW_NEXT_TEXT,) * num_latents
    served = scheduled({"prompt": _NOW_NEXT_TEXT, "prompt_schedule": repeating_schedule})
    assert served["latent_prompts"] == (_NOW_NEXT_TEXT,) * num_latents


@pytest.mark.parametrize("name", _NOW_NEXT_SERVE_TWIN_NAMES)
def test_a_now_next_serve_twin_refuses_a_schedule_that_gives_a_latent_other_text(name, tmp_path):
    scheduled = _scheduled_latent_prompts(_ltx_config(name), tmp_path)
    other_text = [{"start_s": 1.0, "end_s": 5.0, "prompt": "pour the water"}]

    with pytest.raises(ValueError, match="only repeat the request's prompt"):
        scheduled({"prompt": _NOW_NEXT_TEXT, "prompt_schedule": other_text})


def test_scaling_statistics_kept_from_a_warm_start_are_bound_to_the_catalog_they_were_frozen_over(
    own_motion_expert, tmp_path
):
    config = _delta.override(
        own_motion_expert,
        name=f"{own_motion_expert.name}_under_test",
        expert_proprio_stats_catalog_path=f"{tmp_path}/plans/catalog-{_OTHER_CATALOG_ID}.json",
        **{
            "model.expert_history.state.scaling_path": f"{tmp_path}/scaling/{_ltx._UMI_PROPRIO_STATS_FILENAME}",
            "data.assets.assets_dir": f"{tmp_path}/norm_stats",
        },
    )
    norm_stats_path = _config_validation.normalization_statistics_path(config, config.data.resolve_asset_id())
    _freeze_scaling_statistics(config, catalog_id=_OTHER_CATALOG_ID, norm_stats_path=norm_stats_path)

    _config_validation.validate_expert_proprio_statistics(config)

    bound_to_the_runs_own_catalog = _delta.override(config, name=config.name, expert_proprio_stats_catalog_path=None)
    with pytest.raises(ValueError, match="catalog_id="):
        _config_validation.validate_expert_proprio_statistics(bound_to_the_runs_own_catalog)


def test_only_experts_that_read_an_own_motion_history_bind_their_statistics_to_another_catalog(by_lag_expert):
    with pytest.raises(ValueError, match="no own-motion state history"):
        _delta.override(
            by_lag_expert,
            name=f"{by_lag_expert.name}_under_test",
            expert_proprio_stats_catalog_path=f"/plans/catalog-{_OTHER_CATALOG_ID}.json",
        )


def _vector_proprio_model():
    return _small_ltx_model_with_a_flow_expert(
        action_gripper_conditioning=False,
        expert_state_proprio_dim=14,
        expert_state_proprio_hidden_dims=(6, 13),
        state_gripper_dims=(6, 13),
    )


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"action_gripper_conditioning": True}, "whole vector proprio"),
        ({"state_gripper_dims": None}, "state_gripper_dims"),
        ({"expert_state_proprio_hidden_dims": (99,)}, "must index"),
    ],
)
def test_expert_state_proprio_rejects_inconsistent_settings(changes, match):
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(_vector_proprio_model(), **changes)


def test_state_gripper_dims_need_expert_state_proprio():
    model = _vector_proprio_model()
    with pytest.raises(ValueError, match="apply only with expert_state_proprio_dim"):
        dataclasses.replace(
            model, expert_state_proprio_dim=None, expert_state_proprio_hidden_dims=(), action_gripper_conditioning=True
        )
