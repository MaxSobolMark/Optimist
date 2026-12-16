import dataclasses
import json
import os
import types

os.environ["JAX_PLATFORMS"] = "cpu"

from flax import nnx
import numpy as np
import pandas as pd
import pytest

from optimist.training import config as _config
from optimist.training.config.configs import maxdiffusion_mot_config_available
import optimist.training.config.configs.ltx as _ltx
from optimist.training.config.configs.serving import latent_prompt_style_metadata
import optimist.training.config.registry as _registry
from optimist.value_functions.heads import RegressionHeadConfig
from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
from optimist.value_functions.value_function import MCValueFunctionConfig
from optimist.video_prediction import latent_descriptors
from optimist.video_prediction.backbones import ltx_testing as _ltx_testing
import optimist.video_prediction.backbones.ltx as _ltx_backbone
import optimist.video_prediction.joint.config as _joint_config
from optimist_core import image_view_config
from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import text_embedding_lookup as _text_embedding_lookup
import optimist_core.transforms as _transforms
from optimist_data import abc_lerobot_dataset
from optimist_data import argus_step_tables as _argus_step_tables
from optimist_data import lerobot_loader as _lerobot_loader
import optimist_data.data_config as _config_core
from optimist_data.data_configs import abc as abc_config
from optimist_data.data_configs import agibot as agibot_config
from optimist_data.data_configs import molmo_yam as molmo_yam_config
from optimist_data.data_configs import robocoin as robocoin_config
from optimist_data.data_configs import shared
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


def test_get_config_validates_regions_of_the_transformed_config(monkeypatch):
    config_name = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME).name
    validated_configs: list[tuple[str, str]] = []

    def _record_validation(config):
        validated_configs.append((config.name, config.checkpoint_base_dir))

    monkeypatch.setattr(_config.training_utils, "validate_config_gcs_regions", _record_validation)

    config = _config.get_config(config_name)
    assert config.name == config_name
    assert [name for name, _ in validated_configs] == [config_name]
    validated_configs.clear()

    config = _config.get_config(
        config_name,
        transform_before_validation=lambda raw_config: dataclasses.replace(
            raw_config, checkpoint_base_dir="/tmp/local-checkpoints"
        ),
    )

    assert config.checkpoint_base_dir == "/tmp/local-checkpoints"
    assert validated_configs == [(config_name, "/tmp/local-checkpoints")]


def test_cli_triggers_gcs_validation(monkeypatch):
    registered_config = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME)
    called_names: list[str] = []

    def _record_validation(config):
        called_names.append(config.name)

    monkeypatch.setattr(_config.training_utils, "validate_config_gcs_regions", _record_validation)

    config = _config.cli([registered_config.name, "--num-train-steps", "7"])
    assert config.name == registered_config.name
    assert config.num_train_steps == 7
    assert called_names == [registered_config.name]


def test_unknown_config_explains_maxdiffusion_requirement_when_unavailable(monkeypatch):
    config_name = _ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME
    monkeypatch.delitem(_config._CONFIGS_DICT, config_name, raising=False)
    monkeypatch.setattr(_registry, "maxdiffusion_mot_config_available", lambda: False)

    with pytest.raises(ValueError, match=r"MaxDiffusion is importable.*uv sync --extra maxdiffusion"):
        _config.get_config(config_name)


def test_val_action_gen_interval_requires_action_predicting_model():
    with pytest.raises(ValueError, match="requires the training model to predict actions"):
        _config.TrainConfig(
            name="test",
            model=_joint_config.JointVideoModelConfig(value_loss_weight=0.0),
            val_action_gen_interval=1,
        )


def test_validation_generation_intervals_must_be_nonnegative():
    with pytest.raises(ValueError, match="must be nonnegative"):
        _config.TrainConfig(
            name="test", model=_joint_config.JointVideoModelConfig(value_loss_weight=0.0), val_video_gen_interval=-1
        )


def test_shared_rl_repack_preserves_action_padding():
    assert shared.rl_transition_repack_mapping(include_fps=False)["action_is_pad"] == "action_is_pad"


def _video_image_view(output_key: str) -> image_view_config.ImageViewConfig:
    return image_view_config.ImageViewConfig(
        output_key=output_key,
        camera_layout=("cam_0", "cam_1", "cam_2"),
        composite_height=320,
        composite_width=384,
        offsets=(0.0,),
    )


def _history_observation_sub_dataset() -> _config.JointLeRobotSubSpec:
    return _config.JointLeRobotSubSpec(
        factory=robocoin_config.RoboCoinLeRobotDataConfig(
            discover_root="/tmp/robocoin",
            image_views=(
                dataclasses.replace(_video_image_view("observation_video"), offsets=(-0.25, -0.125, 0.0)),
                dataclasses.replace(_video_image_view("prediction_video"), offsets=(0.125, 0.25)),
            ),
        )
    )


def test_rolling_fragments_accept_a_history_observation_window():
    """Fragments stage the source composite whole, so the ordinary decode path reads the view's own offsets
    from it."""
    data_config = _config.JointLeRobotDataConfig(sub_datasets=(_history_observation_sub_dataset(),))

    _config.validate_rolling_fragment_frame_contract(data_config)


def test_raw_video_repack_maps_prediction_pad_to_image_is_pad():
    data_config = robocoin_config.RoboCoinLeRobotDataConfig(
        discover_root="/tmp/robocoin",
        image_views=(_video_image_view("prediction_video"),),
    )
    structure = data_config._base_repack_mapping()

    assert structure["image_is_pad"] == "prediction_video_is_pad"
    assert "prediction_video_is_pad" not in structure


def _stub_lerobot_spec(repo_id: str) -> lerobot_rl_dataset.LeRobotDatasetSpec:
    return lerobot_rl_dataset.LeRobotDatasetSpec(name=repo_id, repo_id=repo_id, weight=1.0, root="/tmp/stub")


def _write_steady_abc_timing(root) -> str:
    """Write a one-episode ABC-130k metadata tree under `root`, its 100 frames logged at a steady 30 Hz, and return
    the path of its episode-timing sidecar."""
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 1, "fps": 30}))
    (root / "meta" / "episodes.jsonl").write_text(json.dumps({"episode_index": 7, "length": 100}) + "\n")
    timing = abc_lerobot_dataset.measure_episode_timing(7, np.arange(100) / 30, fps=30.0)
    sidecar = root / "episode_timing.jsonl"
    sidecar.write_text(json.dumps(dataclasses.asdict(timing)) + "\n")
    return str(sidecar)


@pytest.mark.parametrize(
    ("factory_type", "repo_id"),
    [
        (molmo_yam_config.MolmoYamLeRobotDataConfig, "molmo_yam"),
        (abc_config.AbcLeRobotDataConfig, "abc_130k"),
        (agibot_config.AgiBotBetaLeRobotDataConfig, "agibot_beta"),
    ],
)
def test_lerobot_factory_propagates_instruction_filters(tmp_path, factory_type, repo_id):
    dataset_fields: dict = {"datasets": (_stub_lerobot_spec(repo_id),)}
    if factory_type is abc_config.AbcLeRobotDataConfig:
        dataset_fields = {
            "datasets": (dataclasses.replace(_stub_lerobot_spec(repo_id), root=str(tmp_path)),),
            "episode_timing_path": _write_steady_abc_timing(tmp_path),
        }
    factory = factory_type(
        **dataset_fields,
        skip_subtask_instructions=("skip me",),
        keep_subtask_instructions=("keep me",),
    )

    data_config = factory.create(tmp_path, model_config=object(), load_norm_stats=False)

    assert data_config.skip_subtask_instructions == ("skip me",)
    assert data_config.keep_subtask_instructions == ("keep me",)


def test_abc_terminal_offset_defaults_to_episode_end(tmp_path):
    factory = abc_config.AbcLeRobotDataConfig(
        datasets=(dataclasses.replace(_stub_lerobot_spec("abc_130k"), root=str(tmp_path)),),
        episode_timing_path=_write_steady_abc_timing(tmp_path),
        rl_mode=True,
    )

    data_config = factory.create(tmp_path, model_config=object(), load_norm_stats=False)

    assert factory.terminal_offset_seconds == 0.0
    assert data_config.molmo_yam_terminal_offset_seconds == 0.0


def test_abc_rig_table_reaches_the_data_config_without_the_logged_pose_calibration(tmp_path):
    factory = abc_config.AbcLeRobotDataConfig(
        datasets=(_stub_lerobot_spec("abc_130k"),),
        apply_forward_kinematics=True,
        reads_without_episode_timing=True,
        rig_table_path="gs://bucket/abc_rig_table.parquet",
        rig_table_statuses=abc_config.ABC_RIG_TABLE_VALUE_STATUSES,
    )

    data_config = factory.create(tmp_path, model_config=object(), load_norm_stats=False)

    assert data_config.molmo_yam_episode_calibration_table_path == "gs://bucket/abc_rig_table.parquet"
    assert data_config.molmo_yam_episode_calibration_table_statuses == abc_config.ABC_RIG_TABLE_VALUE_STATUSES
    assert data_config.molmo_yam_apply_forward_kinematics
    assert not data_config.molmo_yam_calibrate_mount_from_ee_pose
    assert not data_config.lerobot_extra_parquet_columns


@pytest.mark.parametrize(
    ("factory_type", "factory_kwargs", "terminal_frame"),
    [
        (molmo_yam_config.MolmoYamLeRobotDataConfig, {"rl_mode": False}, 60),
        (molmo_yam_config.MolmoYamLeRobotDataConfig, {"rl_mode": True}, 60),
        (abc_config.AbcLeRobotDataConfig, {"rl_mode": True}, 99),
    ],
)
def test_yam_factory_terminal_behavior(tmp_path, monkeypatch, factory_type, factory_kwargs, terminal_frame):
    if factory_type is molmo_yam_config.MolmoYamLeRobotDataConfig:
        metadata_dir = tmp_path / "meta"
        metadata_dir.mkdir()
        pd.DataFrame({"terminal_frame": [60], "num_frames": [100]}, index=[7]).to_parquet(
            metadata_dir / "episode_terminal_frames.parquet"
        )
    spec = dataclasses.replace(_stub_lerobot_spec("stub"), root=str(tmp_path))
    if factory_type is abc_config.AbcLeRobotDataConfig:
        factory_kwargs = {**factory_kwargs, "episode_timing_path": _write_steady_abc_timing(tmp_path)}
    factory = factory_type(datasets=(spec,), **factory_kwargs)
    data_config = factory.create(tmp_path, model_config=object(), load_norm_stats=False)
    handle = types.SimpleNamespace(hf_dataset=[None] * 100, meta=types.SimpleNamespace(episodes={7: {}}))

    def initialize_boundaries(dataset, **kwargs):
        dataset._episode_boundaries = [np.array([[0, 100]], dtype=np.int64)]
        dataset._dataset_fps = [30.0]
        dataset._handles = [handle]
        dataset._skip_subtask_instructions = frozenset()
        dataset._keep_subtask_instructions = frozenset()

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", initialize_boundaries)
    dataset = _lerobot_loader.create_lerobot_rl_dataset(data_config, action_horizon=30, include_images=False)

    rewards, dones = dataset._reward_and_done_per_frame(handle, ds_idx=0)
    np.testing.assert_array_equal(np.flatnonzero(rewards), [terminal_frame])
    np.testing.assert_array_equal(np.flatnonzero(dones), [terminal_frame])
    keep = dataset._filter_global_index(handle, spec, ds_idx=0)
    if terminal_frame == 99:
        assert keep is None
    else:
        np.testing.assert_array_equal(np.flatnonzero(keep), np.arange(terminal_frame + 1))


def test_molmo_factory_requires_episode_terminal_metadata(tmp_path, monkeypatch):
    spec = dataclasses.replace(_stub_lerobot_spec("molmo_yam"), root=str(tmp_path))
    factory = molmo_yam_config.MolmoYamLeRobotDataConfig(datasets=(spec,))
    data_config = factory.create(tmp_path, model_config=object(), load_norm_stats=False)

    def unexpected_base_initialization(*args, **kwargs):
        pytest.fail("Missing terminal metadata must fail before base dataset initialization.")

    monkeypatch.setattr(lerobot_rl_dataset.BaseLeRobotRlDataset, "__init__", unexpected_base_initialization)
    with pytest.raises(FileNotFoundError, match=r"episode_terminal_frames\.parquet"):
        _lerobot_loader.create_lerobot_rl_dataset(data_config, action_horizon=30, include_images=False)


# =============================================================================
# val_action_gen_holdout and registry-wide contracts over every registered config.
# =============================================================================


def test_val_action_gen_holdout_requires_interval_and_train_split():
    # holdout=True with interval=0: the diagnostic cadence must be enabled.
    with pytest.raises(ValueError, match="val_action_gen_interval > 0"):
        _config.TrainConfig(
            name="t_holdout_no_interval",
            model=_joint_config.JointVideoModelConfig(value_loss_weight=0.0),
            val_action_gen_holdout=True,
            val_action_gen_interval=0,
            wandb_enabled=False,
        )
    # holdout=True on data without discover_split="train": the val split would not be held out.
    # The holdout check runs before the predict_actions check, so a model that predicts no actions still reaches it.
    with pytest.raises(ValueError, match="discover_split='train'"):
        _config.TrainConfig(
            name="t_holdout_wrong_split",
            model=_joint_config.JointVideoModelConfig(value_loss_weight=0.0),
            val_action_gen_holdout=True,
            val_action_gen_interval=5000,
            wandb_enabled=False,
        )


@dataclasses.dataclass(frozen=True)
class _ActionPredictingJointModelConfig(_joint_config.JointVideoModelConfig):
    def __post_init__(self) -> None:
        """Skips the joint model's own validation, which needs MoT experts to predict actions: these tests exercise
        TrainConfig's checks alone."""


def test_val_action_gen_holdout_on_a_joint_config_requires_every_leaf_on_the_train_split():
    def with_leaf_splits(*splits):
        sub_datasets = tuple(
            _config.JointLeRobotSubSpec(
                factory=_config.RoboCoinLeRobotDataConfig(discover_root="/unused", discover_split=split)
            )
            for split in splits
        )
        return _config.TrainConfig(
            name="t_holdout_joint",
            model=_ActionPredictingJointModelConfig(predict_actions=True, video_loss_weight=0.0),
            data=_config.JointLeRobotDataConfig(sub_datasets=sub_datasets),
            val_action_gen_holdout=True,
            val_action_gen_interval=5000,
            wandb_enabled=False,
        )

    assert with_leaf_splits("train", "train").val_action_gen_holdout
    for splits in (("val",), ("all",), ("train", "val")):
        with pytest.raises(ValueError, match="discover_split='train'") as error:
            with_leaf_splits(*splits)
        assert "RoboCoinLeRobotDataConfig" in str(error.value)


@pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package")
def test_frozen_backbone_mot_configs_use_stop_gradient_sources():
    # Registry-wide contract: any registered config whose freeze_filter freezes the shared video
    # backbone must keep every MoT attention source explicit `gradient="stop_gradient"` — the
    # experts read frozen features and must not shape them.
    checked = 0
    for name, cfg in _config._CONFIGS_DICT.items():
        mot_config = getattr(cfg.model, "mot_config", None)
        if mot_config is None:
            continue
        if not cfg.freeze_filter(("backbone", "blocks", "0", "x"), nnx.Param(np.zeros((1,)))):
            continue
        checked += 1
        for expert in mot_config.experts:
            assert all(source.gradient == "stop_gradient" for source in expert.attention_sources), (
                name,
                expert.name,
            )
    assert checked > 0, "the sweep matched zero configs; the freeze_filter gate is wrong"


@pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package")
def test_a_serve_twin_has_an_online_text_encoder_exactly_when_it_publishes_the_prompt_schedule_protocol():
    """`MotPolicy` refuses to start when its input transforms and its metadata disagree on whether the server builds
    each latent's prompt from a request's prompt schedule, which an online text encoder makes the data config do. A
    disagreement would otherwise surface only when the serve host builds the policy. Reads the declarations, never
    `.create()`."""
    checked = 0
    for name, cfg in _config._CONFIGS_DICT.items():
        if not isinstance(cfg.data, molmo_yam_config.YamMotInferenceDataConfig):
            continue
        has_online_text_encoder = cfg.data.online_text_encoder is not None
        publishes_protocol = "prompt_schedule_protocol" in (cfg.policy_metadata or {})
        assert has_online_text_encoder == publishes_protocol, (name, has_online_text_encoder, publishes_protocol)
        checked += 1
    assert checked > 0, "the sweep saw no YAM serve twin"


def _history_video_model_config():
    obs_descriptors = (
        latent_descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.75, -0.5, -0.25, 0.0)), emitted_slots=(0, 1)),
    )
    return _joint_config.JointVideoModelConfig(
        backbone=_ltx_backbone.LtxBackboneSpec(vae_temporal_downsample_factor=4),
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=64, action_horizon=4, action_conditioned=True),
            head_config=RegressionHeadConfig(),
        ),
        action_horizon=4,
        obs_latent_descriptors=obs_descriptors,
        obs_num_frames=5,
        pred_num_frames=8,
        prediction_video_offsets=tuple(round(0.25 * (index + 1), 4) for index in range(8)),
    )


def test_data_factory_fills_view_offsets_from_the_model(tmp_path):
    model_config = _history_video_model_config()
    factory = robocoin_config.RoboCoinLeRobotDataConfig(
        datasets=(_stub_lerobot_spec("robocoin"),),
        image_views=(
            dataclasses.replace(_video_image_view("observation_video"), offsets=()),
            dataclasses.replace(_video_image_view("prediction_video"), offsets=()),
        ),
    )
    data_config = factory.create(tmp_path, model_config, load_norm_stats=False)
    offsets_by_key = {view.output_key: view.offsets for view in data_config.image_views}
    assert offsets_by_key["observation_video"] == model_config.obs_history_offsets
    assert offsets_by_key["prediction_video"] == model_config.prediction_video_offsets


class TestResolveImageViewOffsets:
    """Views take their offsets from the model's `image_view_offsets`, or must agree with them."""

    @staticmethod
    def _view(output_key: str, offsets: tuple[float, ...] = ()) -> image_view_config.ImageViewConfig:
        return image_view_config.ImageViewConfig(
            output_key=output_key,
            camera_layout=("a", "b", "c"),
            composite_height=64,
            composite_width=64,
            offsets=offsets,
        )

    @staticmethod
    def _model(**image_view_offsets):
        return types.SimpleNamespace(image_view_offsets=image_view_offsets)

    def test_empty_offsets_are_filled_from_the_model(self):
        model = self._model(observation_video=(-0.5, 0.0), prediction_video=(0.25, 0.5))
        views = (self._view("observation_video"), self._view("prediction_video"))
        resolved = _config_core.resolve_image_view_offsets(views, model)
        assert [view.offsets for view in resolved] == [(-0.5, 0.0), (0.25, 0.5)]

    def test_explicit_offsets_must_agree_with_the_model(self):
        model = self._model(observation_video=(-0.5, 0.0))
        matching = self._view("observation_video", offsets=(-0.5, 0.0))
        assert _config_core.resolve_image_view_offsets((matching,), model) == (matching,)
        with pytest.raises(ValueError, match="disagree with the model config's"):
            _config_core.resolve_image_view_offsets((self._view("observation_video", offsets=(0.0,)),), model)

    def test_float_drift_does_not_count_as_a_disagreement(self):
        drifted = self._view("prediction_video", offsets=(0.25 + 1e-9, 0.5))
        assert _config_core.resolve_image_view_offsets((drifted,), self._model(prediction_video=(0.25, 0.5))) == (
            drifted,
        )

    def test_views_the_model_does_not_define_pass_through(self):
        untimed = self._view("context_video", offsets=(0.75,))
        assert _config_core.resolve_image_view_offsets((untimed,), self._model(observation_video=(0.0,))) == (untimed,)
        explicit = self._view("observation_video", offsets=(0.0,))
        assert _config_core.resolve_image_view_offsets((explicit,), object()) == (explicit,)

    def test_empty_offsets_need_the_model_to_define_the_view(self):
        with pytest.raises(ValueError, match="does not define offsets for that view"):
            _config_core.resolve_image_view_offsets((self._view("observation_video"),), object())
        with pytest.raises(ValueError, match="does not define offsets for that view"):
            _config_core.resolve_image_view_offsets(
                (self._view("prediction_video"),), self._model(observation_video=(0.0,))
            )


def test_data_config_rejects_views_with_empty_offsets():
    unresolved = image_view_config.ImageViewConfig(
        output_key="observation_video", camera_layout=("a", "b", "c"), composite_height=64, composite_width=64
    )
    with pytest.raises(ValueError, match="reached a DataConfig with empty offsets"):
        _config_core.DataConfig(image_views=(unresolved,))


# =============================================================================
# Registered MoT configs
# =============================================================================


def _registered_or_skip(name: str) -> _config.TrainConfig:
    if name not in _config._CONFIGS_DICT:
        if maxdiffusion_mot_config_available():
            pytest.fail(f"{name} is not a registered config")
        pytest.skip("maxdiffusion extra not installed; MoT configs unregistered")
    return _config._CONFIGS_DICT[name]


# =============================================================================
# Serving the own-motion expert on the mistake-upsampled now/next video model to the YAM robot
# =============================================================================


def test_the_video_model_its_expert_and_the_twin_crop_with_one_geometry():
    """The experts read the video model's observation latents and the client cuts the crops the twin names."""
    video = _registered_or_skip(_ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME)
    expert = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME)
    twin = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)

    assert video.data.camera_crop.geometry == expert.data.camera_crop.geometry
    assert twin.policy_metadata["camera_crop_geometry"] == video.data.camera_crop.geometry


def test_the_serve_twin_runs_the_experts_and_objective_of_the_trainer_it_serves():
    expert = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME)
    twin = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)

    assert twin.model.mot_config == expert.model.mot_config
    assert twin.model.action_objective == expert.model.action_objective
    assert twin.model.expert_video_conditioning == expert.model.expert_video_conditioning
    assert (twin.model.value_function_config is None) == (expert.model.value_function_config is None)
    assert twin.model.action_horizon == expert.model.action_horizon


def test_action_serving_keeps_the_video_timing_and_expert_clip_with_a_wider_prompt_layout():
    video = _registered_or_skip(_ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME)
    expert = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME)
    twin = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)

    serving = twin.model.inputs_spec()["latent_text_masks"]
    training = video.model.inputs_spec()["latent_text_masks"]
    assert serving.shape == (1, 5, video.model.text_seq_len)
    assert training.shape == (1, 1, video.model.text_seq_len)
    assert twin.model.latent_prompt_frame_offsets == video.model.latent_prompt_frame_offsets
    assert twin.data.clip_normalized_bounds == expert.data.clip_normalized_bounds


def test_the_serve_twin_encodes_prompts_with_the_video_models_encoder_read_from_the_serve_host():
    video = _registered_or_skip(_ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME)
    twin = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)
    encoder = twin.data.online_text_encoder

    assert not encoder.encoder_path.startswith("gs://")
    assert not encoder.projection_path.startswith("gs://")
    assert (
        dataclasses.replace(
            encoder,
            encoder_path=video.data.online_text_encoder.encoder_path,
            projection_path=video.data.online_text_encoder.projection_path,
        )
        == video.data.online_text_encoder
    )
    assert encoder.max_tokens == twin.model.text_seq_len
    assert twin.data.skip_latent_prompts == video.data.skip_subtask_instructions
    assert twin.data.history_reads_current_step_slot


def test_the_serve_twin_publishes_the_prompt_rule_a_client_plans_against():
    twin = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)
    metadata = twin.policy_metadata
    offsets = twin.model.latent_prompt_frame_offsets

    assert metadata["latent_prompt_frame_offsets"] == [list(latent_offsets) for latent_offsets in offsets]
    assert metadata["latent_prompt_fps"] == twin.data.latent_prompt_fps
    assert metadata["skip_latent_prompts"] == list(twin.data.skip_latent_prompts)
    assert metadata["prompt_schedule_protocol"]["min_last_window_end_s"] == (
        _text_embedding_lookup.schedule_end_covering_all_frames_s(offsets, twin.data.latent_prompt_fps)
    )
    assert "eef_calibration" not in metadata
    assert metadata["num_latent_text_slots"] == twin.model.num_latent_text_slots
    assert metadata["text_seq_len"] == twin.model.text_seq_len


def test_the_serve_twins_data_chain_builds_the_prompts_from_the_models_own_offsets(tmp_path):
    twin = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)

    data = twin.data.create(tmp_path, twin.model, load_norm_stats=False)

    chain = data.data_transforms.inputs
    scheduled = next(t for t in chain if isinstance(t, _text_embedding_lookup.ScheduledLatentPrompts))
    validator = next(t for t in chain if isinstance(t, _transforms.ValidateLatentTextInputs))
    assert scheduled.latent_prompt_frame_offsets == twin.model.latent_prompt_frame_offsets
    assert scheduled.fps == twin.data.latent_prompt_fps
    assert scheduled.skip_prompts == twin.data.skip_latent_prompts
    assert validator.text_key == "text_token_ids"
    assert validator.history_reads_one_slot
    prompt_transforms = [
        _text_embedding_lookup.ScheduledLatentPrompts,
        _ltx_prompt_tokens.TokenizeLatentPrompts,
        _transforms.ValidateLatentTextInputs,
        _ltx_prompt_tokens.EchoLatentPromptSlots,
    ]
    assert [type(t) for t in chain if isinstance(t, tuple(prompt_transforms))] == prompt_transforms


def test_the_prompt_metadata_states_each_latents_offsets_and_how_far_a_schedule_must_reach():
    model = _ltx_testing.joint_model_config("unused.json", num_latent_text_slots=5, latent_text_history_prompts=False)

    metadata = latent_prompt_style_metadata(
        model,
        latent_prompt_fps=30.0,
        skip_latent_prompts=("End", ""),
    )

    assert metadata["latent_prompt_frame_offsets"][:3] == [[0.0]] * 3
    assert len(metadata["latent_prompt_frame_offsets"]) == len(model.latent_covered_offsets)
    assert metadata["latent_prompt_fps"] == 30.0
    assert metadata["skip_latent_prompts"] == ["End", ""]
    # The last frame any latent reads is frame 90 at 30 fps (3 s), and a window ends after the frames it covers.
    assert metadata["prompt_schedule_protocol"]["min_last_window_end_s"] == pytest.approx(91 / 30.0)
    assert metadata["prompt_schedule_protocol"]["key"] == _text_embedding_lookup.PROMPT_SCHEDULE_KEY
    assert metadata["prompt_style"]["experts_read"] == "episode_prompt"
    assert "eef_calibration" not in metadata


_SENTENCE_ARM_PREFIXED_STYLE = {
    "episode_prompt": "sentence",
    "latent_prompts": "argus_arm_prefixed_steps",
    "experts_read": "episode_prompt",
}


def test_the_prompt_metadata_publishes_the_sentence_arm_prefixed_style_unless_another_style_is_named():
    model = _ltx_testing.joint_model_config("unused.json", num_latent_text_slots=5, latent_text_history_prompts=False)
    fields = {
        "latent_prompt_fps": 30.0,
        "skip_latent_prompts": ("End", ""),
    }
    another_style = {"episode_prompt": "other", "latent_prompts": "other_steps", "experts_read": "other_prompt"}

    default = latent_prompt_style_metadata(model, **fields)
    named = latent_prompt_style_metadata(model, **fields, prompt_style=another_style)

    assert default["prompt_style"] == _SENTENCE_ARM_PREFIXED_STYLE
    assert named["prompt_style"] == another_style
    assert {key: value for key, value in named.items() if key != "prompt_style"} == {
        key: value for key, value in default.items() if key != "prompt_style"
    }
    default["prompt_style"]["experts_read"] = "mutated"
    assert latent_prompt_style_metadata(model, **fields)["prompt_style"] == _SENTENCE_ARM_PREFIXED_STYLE


def test_the_prompt_metadata_says_when_a_schedule_may_only_repeat_the_request_prompt():
    model = _ltx_testing.joint_model_config("unused.json", num_latent_text_slots=5, latent_text_history_prompts=False)
    fields = {
        "latent_prompt_fps": 30.0,
        "skip_latent_prompts": ("End", ""),
    }

    default = latent_prompt_style_metadata(model, **fields)
    one_prompt = latent_prompt_style_metadata(model, **fields, one_prompt_for_every_latent=True)

    assert "window_prompts" not in default["prompt_schedule_protocol"]
    assert one_prompt["prompt_schedule_protocol"]["window_prompts"] == "request_prompt_only"
    without_the_claim = dict(one_prompt["prompt_schedule_protocol"])
    del without_the_claim["window_prompts"]
    assert without_the_claim == default["prompt_schedule_protocol"]


@pytest.mark.manual
def test_the_yam_step_tables_run_at_the_frame_rate_the_serve_twin_rounds_prompts_at():
    """The training loader rounds each latent's frames at its dataset's own rate, which the twin states as
    `latent_prompt_fps`. Reads the MolmoYAM and WorldEngine step tables of the video model the twin serves from their
    bucket, so run it on a host that may read `gs://YOUR-EU-DATA` (a europe-west4 TPU host)."""
    video = _registered_or_skip(_ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME)
    twin = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)

    for table_name in ("molmo_yam", "worldengine"):
        table = _argus_step_tables.StepTable.load(f"{video.data.argus_step_tables_dir}/{table_name}.npz")
        assert set(np.unique(table.episode_fps).tolist()) == {twin.data.latent_prompt_fps}, table_name


def test_the_serve_twins_frame_rate_is_the_one_the_step_tables_were_recorded_at():
    """The training loader rounds each latent's frames at its dataset's own rate, and the twin states that rate as
    `latent_prompt_fps`. The planner's vocabulary asset records the `episode_fps` of the step tables it was built from
    (the tables that prompt MolmoYAM, AgiBot World and AgiBot Beta episodes)."""
    from optimist_core import prompt_style as _prompt_style

    twin = _registered_or_skip(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)
    sources = _prompt_style.load_step_vocabulary().sources

    assert sources["molmo_yam"]["episode_fps"] == [twin.data.latent_prompt_fps]
    for name, source in sources.items():
        assert set(source["episode_fps"]) == {twin.data.latent_prompt_fps}, name


@pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package")
def test_every_registered_config_with_tokens_outside_the_video_trains_them_under_the_current_token_positions():
    carrying_such_tokens = [
        (name, config.model)
        for name, config in _config._CONFIGS_DICT.items()
        if isinstance(config.model, _joint_config.JointVideoModelConfig)
        and config.model.places_tokens_outside_the_video
    ]

    assert carrying_such_tokens
    for name, model in carrying_such_tokens:
        assert model.token_position_convention == _joint_config.TOKEN_POSITION_CONVENTION, name
        model.require_current_token_positions()
