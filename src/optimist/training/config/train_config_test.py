import dataclasses
import hashlib
import pathlib
from typing import override

import numpy as np
import pytest

from optimist.training import dataset_testing as _dataset_testing
from optimist.training.config.train_config import TrainConfig
from optimist.training.config.train_config import validate_expert_arm_pose_contract
from optimist.value_functions.heads import RegressionHeadConfig
from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
from optimist.value_functions.value_function import MCValueFunctionConfig
from optimist.video_prediction.joint.config import ExpertHistoryConfig
from optimist.video_prediction.joint.config import JointVideoModelConfig
from optimist.video_prediction.joint.config import StateHistorySpec
from optimist_core import image_view_config
import optimist_core.normalize as _normalize
import optimist_data.data_config as _config_core
from optimist_data.data_configs.abc import ABC_RIG_TABLE_VALUE_STATUSES
from optimist_data.data_configs.abc import AbcLeRobotDataConfig
from optimist_data.data_configs.agibot import AgiBotBetaLeRobotDataConfig
from optimist_data.data_configs.agibot import AgiBotWorldLeRobotDataConfig
from optimist_data.data_configs.fineart import FineArtLeRobotDataConfig
from optimist_data.data_configs.hifi_umi import CAMERA_LAYOUT as HIFI_UMI_CAMERA_LAYOUT
from optimist_data.data_configs.hifi_umi import HifiUmiLeRobotDataConfig
from optimist_data.data_configs.human_1m import Human1mLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotSubSpec
from optimist_data.data_configs.realsource import RealSourceLeRobotDataConfig
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
from optimist_data.data_configs.worldengine import WorldEngineLeRobotDataConfig
from optimist_data.latent_queue import LatentQueueConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


@dataclasses.dataclass(frozen=True)
class _JointActionModelConfig(JointVideoModelConfig):
    predict_actions: bool

    def __post_init__(self) -> None:
        """Skips the joint model's own validation: these tests exercise how TrainConfig routes action training."""

    def create(self, rng):
        del rng
        raise NotImplementedError

    def inputs_spec(self, *, batch_size: int = 1):
        del batch_size
        raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class _JointScorerModelConfig(_JointActionModelConfig):
    value_function_config: object | None = None


def _make_value_function_config() -> MCValueFunctionConfig:
    return MCValueFunctionConfig(
        network_config=PrecomputedFeaturesNetworkConfig(feature_dim=8, action_horizon=4, action_conditioned=True),
        head_config=RegressionHeadConfig(),
    )


def test_chunk_delta_norm_stats_keep_dedicated_video_horizon():
    action_stats = _normalize.NormStats(mean=np.zeros((2, 3)), std=np.ones((2, 3)))
    video_action_stats = _normalize.NormStats(mean=np.zeros((6, 3)), std=np.ones((6, 3)))

    remapped = _config_core.remap_chunk_delta_norm_stats(
        {
            "actions_chunk_delta": action_stats,
            "video_conditioning_actions_chunk_delta": video_action_stats,
        },
        source_description="test",
    )

    assert remapped["actions"] is action_stats
    assert remapped["next_actions"] is action_stats
    assert remapped["video_conditioning_actions"] is video_action_stats


def test_model_defines_its_own_data_contract():
    model = _JointActionModelConfig(predict_actions=True)
    config = TrainConfig(name="test", model=model)

    assert config.model is model
    assert config.action_model_config is model


def test_video_only_config_has_no_action_model():
    config = TrainConfig(name="test", model=JointVideoModelConfig(value_loss_weight=0.0))

    assert config.action_model_config is None


def test_action_generating_joint_model_is_the_action_model():
    model = _JointActionModelConfig(predict_actions=True)
    config = TrainConfig(name="test", model=model)

    assert config.action_model_config is model


def test_joint_model_without_action_generation_has_no_action_model():
    config = TrainConfig(name="test", model=_JointActionModelConfig(predict_actions=False))

    assert config.action_model_config is None


def test_value_only_joint_model_is_served_as_a_scorer_but_is_no_action_model():
    model = _JointScorerModelConfig(predict_actions=False, value_function_config=_make_value_function_config())
    config = TrainConfig(name="test", model=model)

    assert config.action_model_config is None
    assert config.serving_model_config is model


def test_joint_model_with_neither_actions_nor_value_head_cannot_be_served():
    config = TrainConfig(name="test", model=_JointScorerModelConfig(predict_actions=False))

    assert config.serving_model_config is None


def test_serving_model_is_the_action_model_when_there_is_one():
    model = _JointScorerModelConfig(predict_actions=True, value_function_config=_make_value_function_config())

    assert TrainConfig(name="test", model=model).serving_model_config is model


def test_rolling_fragment_paths_must_be_configured_together():
    with pytest.raises(ValueError, match="must be set together"):
        TrainConfig(
            name="test",
            model=JointVideoModelConfig(value_loss_weight=0.0),
            rolling_fragment_catalog_path="catalog.json",
        )


def _queue(root: str) -> LatentQueueConfig:
    return LatentQueueConfig(root=root, num_consumer_hosts=2)


@pytest.mark.parametrize(
    "override",
    [
        {"resume": True},
        {"overwrite": True},
        {"validate_only": True},
        {"resume_partial_restore": True},
        {"latent_queue": None},
        {"save_interval": 0},
    ],
)
def test_initial_recovery_requires_a_checkpointed_queue_and_no_other_restart_mode(override):
    config = TrainConfig(
        name="test", model=JointVideoModelConfig(value_loss_weight=0.0), latent_queue=_queue("/tmp/train")
    )
    with pytest.raises(ValueError, match="--recover-initial"):
        dataclasses.replace(config, recover_initial=True, **override)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"heldout_loss_queue": _queue("/tmp/heldout")}, "set together"),
        ({"heldout_loss_interval": 10}, "set together"),
        ({"heldout_loss_queue": _queue("/tmp/heldout"), "heldout_loss_interval": 10}, "must train from a latent_queue"),
        (
            {
                "latent_queue": _queue("/tmp/train/"),
                "heldout_loss_queue": _queue("/tmp/train"),
                "heldout_loss_interval": 10,
            },
            "must not be the training latent_queue",
        ),
        (
            {
                "latent_queue": _queue("/tmp/train"),
                "heldout_loss_queue": LatentQueueConfig(root="/tmp/heldout", num_consumer_hosts=4),
                "heldout_loss_interval": 10,
            },
            "as many trainer hosts",
        ),
    ],
)
def test_heldout_loss_queue_is_validated(fields, message):
    with pytest.raises(ValueError, match=message):
        TrainConfig(name="test", model=JointVideoModelConfig(value_loss_weight=0.0), **fields)


def _rolling_data_factory(
    *,
    image_views: tuple[image_view_config.ImageViewConfig, ...],
) -> JointLeRobotDataConfig:
    source = RoboCoinLeRobotDataConfig(
        discover_root="/tmp/stub",
        image_views=image_views,
    )
    return JointLeRobotDataConfig(
        sub_datasets=(JointLeRobotSubSpec(factory=source),),
        image_views=image_views,
    )


def _rolling_train_config(
    data: JointLeRobotDataConfig,
    model: JointVideoModelConfig | None = None,
) -> TrainConfig:
    return TrainConfig(
        name="test",
        model=JointVideoModelConfig(value_loss_weight=0.0) if model is None else model,
        data=data,
        rolling_fragment_catalog_path="catalog.json",
        rolling_fragment_epoch_plan_path="epoch.json",
        rolling_fragment_cache_root="/tmp/cache",
    )


def _image_view(output_key: str, offsets: tuple[float, ...]) -> image_view_config.ImageViewConfig:
    return image_view_config.ImageViewConfig(
        output_key=output_key,
        camera_layout=("cam0", "cam1", "cam2"),
        composite_height=16,
        composite_width=16,
        offsets=offsets,
        normalize_to="minus_one_one",
    )


def _joint_model_config() -> JointVideoModelConfig:
    return JointVideoModelConfig(
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=5120, action_horizon=12),
            head_config=RegressionHeadConfig(),
        ),
        pred_num_frames=16,
    )


def test_rolling_fragments_accept_observation_and_prediction_views():
    data = _rolling_data_factory(
        image_views=(
            _image_view("observation_video", (0.0,)),
            _image_view("prediction_video", (0.25, 0.5)),
        )
    )

    _rolling_train_config(data, _joint_model_config())


def test_rolling_fragment_sampler_reset_requires_explicit_partial_epoch_resume():
    data = _rolling_data_factory(
        image_views=(
            _image_view("observation_video", (0.0,)),
            _image_view("prediction_video", (0.25, 0.5)),
        )
    )
    config = _rolling_train_config(data)

    with pytest.raises(ValueError, match="requires resume=True"):
        dataclasses.replace(config, rolling_fragment_reset_on_resume_step=27_500)
    with pytest.raises(ValueError, match="requires rolling_fragment_require_full_epoch=False"):
        dataclasses.replace(config, resume=True, rolling_fragment_reset_on_resume_step=27_500)

    dataclasses.replace(
        config,
        resume=True,
        rolling_fragment_reset_on_resume_step=27_500,
        rolling_fragment_require_full_epoch=False,
    )


def test_raw_video_backing_cache_requires_complete_rolling_configuration():
    data = _rolling_data_factory(
        image_views=(
            _image_view("observation_video", (0.0,)),
            _image_view("prediction_video", (0.25, 0.5)),
        )
    )
    config = _rolling_train_config(data)

    dataclasses.replace(
        config,
        rolling_fragment_video_backing_cache_root="/tmp/video-cache",
        rolling_fragment_video_backing_cache_bytes=1024,
    )
    dataclasses.replace(
        config,
        rolling_fragment_video_cache_bytes=None,
        rolling_fragment_video_backing_cache_root="/tmp/video-cache",
        rolling_fragment_video_backing_cache_bytes=None,
    )
    with pytest.raises(ValueError, match="must be set together"):
        dataclasses.replace(config, rolling_fragment_video_backing_cache_root="/tmp/video-cache")
    with pytest.raises(ValueError, match="minimum_free_bytes requires"):
        dataclasses.replace(config, rolling_fragment_video_backing_cache_minimum_free_bytes=1)
    with pytest.raises(ValueError, match="requires rolling fragments"):
        dataclasses.replace(
            config,
            rolling_fragment_catalog_path=None,
            rolling_fragment_epoch_plan_path=None,
            rolling_fragment_cache_root=None,
            rolling_fragment_video_backing_cache_root="/tmp/video-cache",
            rolling_fragment_video_backing_cache_bytes=1024,
        )


def test_data_loader_shared_array_directory_validates_free_space_configuration():
    data = _rolling_data_factory(
        image_views=(
            _image_view("observation_video", (0.0,)),
            _image_view("prediction_video", (0.25, 0.5)),
        )
    )
    config = _rolling_train_config(data)

    dataclasses.replace(
        config,
        data_loader_shared_array_directory="/tmp/shared-arrays",
        data_loader_shared_array_minimum_free_bytes=1024,
    )
    with pytest.raises(ValueError, match="requires data_loader_shared_array_directory"):
        dataclasses.replace(config, data_loader_shared_array_minimum_free_bytes=1)
    with pytest.raises(ValueError, match="must be non-empty"):
        dataclasses.replace(config, data_loader_shared_array_directory="")


def test_data_loader_dataset_cache_mirror_requires_local_cache_directory():
    data = _rolling_data_factory(
        image_views=(
            _image_view("observation_video", (0.0,)),
            _image_view("prediction_video", (0.25, 0.5)),
        )
    )
    config = _rolling_train_config(data)

    dataclasses.replace(
        config,
        data_loader_dataset_cache_directory="/tmp/dataset-cache",
        data_loader_dataset_cache_mirror="gs://bucket/dataset-cache",
    )
    with pytest.raises(ValueError, match="requires data_loader_dataset_cache_directory"):
        dataclasses.replace(config, data_loader_dataset_cache_mirror="gs://bucket/dataset-cache")
    with pytest.raises(ValueError, match="must be non-empty"):
        dataclasses.replace(
            config, data_loader_dataset_cache_directory="/tmp/dataset-cache", data_loader_dataset_cache_mirror=""
        )


def test_rolling_fragment_sampler_reset_requires_rolling_fragments():
    with pytest.raises(ValueError, match="requires rolling fragments"):
        TrainConfig(
            name="test",
            model=JointVideoModelConfig(value_loss_weight=0.0),
            resume=True,
            rolling_fragment_reset_on_resume_step=27_500,
            rolling_fragment_require_full_epoch=False,
        )


@pytest.mark.parametrize(
    "image_views",
    [
        (_image_view("observation_video", (0.0,)),),
        (
            _image_view("observation_video", (0.0,)),
            _image_view("context_video", (0.0,)),
            _image_view("prediction_video", (0.25,)),
        ),
    ],
)
def test_rolling_fragments_reject_unsupported_raw_view_sets(image_views):
    with pytest.raises(ValueError, match="require exactly the observation_video and prediction_video"):
        _rolling_train_config(_rolling_data_factory(image_views=image_views))


@pytest.mark.parametrize(
    "factory_class",
    [RoboCoinLeRobotDataConfig, AgiBotWorldLeRobotDataConfig],
)
def test_rolling_fragments_reject_source_with_no_decodable_view(factory_class):
    data = JointLeRobotDataConfig(
        sub_datasets=(JointLeRobotSubSpec(factory=factory_class(discover_root="/tmp/stub")),),
    )

    with pytest.raises(ValueError, match="require exactly the observation_video and prediction_video"):
        _rolling_train_config(data)


@pytest.mark.parametrize("require_full_epoch", [True, False])
def test_repeating_epochs_rejects_missing_rolling_plan(require_full_epoch):
    with pytest.raises(ValueError, match="repeat_epochs requires rolling fragments"):
        TrainConfig(
            name="test",
            model=JointVideoModelConfig(value_loss_weight=0.0),
            rolling_fragment_repeat_epochs=True,
            rolling_fragment_require_full_epoch=require_full_epoch,
        )


def _action_conditioned_video_model() -> JointVideoModelConfig:
    return dataclasses.replace(
        _joint_model_config(),
        prediction_video_offsets=tuple(round(0.125 * (index + 1), 4) for index in range(16)),
        video_conditions_on_actions=True,
    )


def test_train_config_accepts_a_prediction_view_derived_from_the_model():
    data = _config_core.FakeDataConfig(
        image_views=(_image_view("observation_video", (0.0,)), _image_view("prediction_video", ()))
    )
    TrainConfig(name="test", model=_action_conditioned_video_model(), data=data)


def test_train_config_rejects_a_prediction_view_that_disagrees_with_the_model():
    data = _config_core.FakeDataConfig(
        image_views=(_image_view("observation_video", (0.0,)), _image_view("prediction_video", (0.25, 0.5)))
    )
    with pytest.raises(ValueError, match=r"prediction_video.*disagree with the model config's"):
        TrainConfig(name="test", model=_action_conditioned_video_model(), data=data)


def test_train_config_requires_a_prediction_view_for_action_conditioned_video():
    data = _config_core.FakeDataConfig(image_views=(_image_view("observation_video", (0.0,)),))
    with pytest.raises(ValueError, match="requires a 'prediction_video' image view"):
        TrainConfig(name="test", model=_action_conditioned_video_model(), data=data)


def test_gradient_accumulation_steps_must_be_positive():
    with pytest.raises(ValueError, match="gradient_accumulation_steps must be at least 1"):
        TrainConfig(
            name="test_zero_accumulation",
            model=JointVideoModelConfig(value_loss_weight=0.0),
            batch_size=8,
            gradient_accumulation_steps=0,
        )


def test_batch_size_must_be_a_multiple_of_gradient_accumulation_steps():
    with pytest.raises(ValueError, match="batch_size 6 must be divisible by gradient_accumulation_steps 4"):
        TrainConfig(
            name="test_indivisible_accumulation",
            model=JointVideoModelConfig(value_loss_weight=0.0),
            batch_size=6,
            gradient_accumulation_steps=4,
        )


def test_validate_only_steps_require_a_validate_only_run():
    with pytest.raises(ValueError, match=r"validate_only_steps=\(4999,\).*validate_only=True"):
        TrainConfig(
            name="test_steps_without_validate_only",
            model=JointVideoModelConfig(value_loss_weight=0.0),
            validate_only_steps=(4999,),
        )


def test_validate_only_steps_are_accepted_by_a_validate_only_run():
    config = TrainConfig(
        name="test_validate_only_steps",
        model=JointVideoModelConfig(value_loss_weight=0.0),
        validate_only=True,
        validate_only_steps=(4999,),
    )

    assert config.validate_only_steps == (4999,)


def _action_conditioning_sweep_train_config(**overrides) -> TrainConfig:
    model = dataclasses.replace(
        _action_conditioned_video_model(),
        video_conditioning_action_horizon=90,
        video_action_conditioning_durations_seconds=(0.0, 1.0, 3.0),
        video_action_conditioning_probabilities=(0.5, 0.25, 0.25),
    )
    data = _config_core.FakeDataConfig(
        image_views=(_image_view("observation_video", (0.0,)), _image_view("prediction_video", ()))
    )
    return TrainConfig(name="test_sweep", model=model, data=data, **overrides)


def test_video_validation_sweep_is_empty_by_default():
    assert _action_conditioning_sweep_train_config().video_validation_action_conditioning_seconds_sweep == ()


@pytest.mark.parametrize("sweep", [(0.0, 1.0, 3.0), (3.0, 0.0), (1.0,)])
def test_video_validation_sweep_accepts_durations_within_those_the_model_trained_on(sweep):
    config = _action_conditioning_sweep_train_config(video_validation_action_conditioning_seconds_sweep=sweep)

    assert config.video_validation_action_conditioning_seconds_sweep == sweep


def test_video_validation_sweep_accepts_a_duration_between_the_trained_ones():
    _action_conditioning_sweep_train_config(video_validation_action_conditioning_seconds_sweep=(0.5, 2.0))


def test_video_validation_sweep_excludes_a_single_duration():
    with pytest.raises(ValueError, match=r"video_validation_action_conditioning_seconds=1\.0 and a sweep"):
        _action_conditioning_sweep_train_config(
            video_validation_action_conditioning_seconds=1.0,
            video_validation_action_conditioning_seconds_sweep=(0.0, 3.0),
        )


def test_video_validation_sweep_rejects_a_negative_duration():
    with pytest.raises(ValueError, match="must be non-negative"):
        _action_conditioning_sweep_train_config(video_validation_action_conditioning_seconds_sweep=(-1.0, 1.0))


@pytest.mark.parametrize("sweep", [(float("nan"), 1.0), (1.0, float("inf"))])
def test_video_validation_sweep_rejects_a_duration_that_is_not_finite(sweep):
    with pytest.raises(ValueError, match="must be finite"):
        _action_conditioning_sweep_train_config(video_validation_action_conditioning_seconds_sweep=sweep)


@pytest.mark.parametrize("sweep", [(1.0, 1.0), (0.0, 3.0, 0.0), (1.0, 1.0000001)])
def test_video_validation_sweep_rejects_durations_that_share_a_wandb_key(sweep):
    with pytest.raises(ValueError, match="must be unique"):
        _action_conditioning_sweep_train_config(video_validation_action_conditioning_seconds_sweep=sweep)


def test_video_validation_sweep_rejects_a_duration_beyond_the_longest_trained():
    with pytest.raises(ValueError, match=r"exceed the longest duration 3\.0"):
        _action_conditioning_sweep_train_config(video_validation_action_conditioning_seconds_sweep=(1.0, 3.5))


def test_video_validation_sweep_requires_a_model_trained_on_a_mixture_of_durations():
    with pytest.raises(ValueError, match="did not train on a mixture of durations"):
        TrainConfig(
            name="test_sweep",
            model=JointVideoModelConfig(value_loss_weight=0.0),
            video_validation_action_conditioning_seconds_sweep=(0.0, 1.0),
        )


@pytest.mark.parametrize("validation_mode", ["value_only", "disabled"])
def test_video_validation_sweep_requires_a_mode_that_validates_video(validation_mode):
    with pytest.raises(ValueError, match="runs no video validation"):
        _action_conditioning_sweep_train_config(
            validation_mode=validation_mode, video_validation_action_conditioning_seconds_sweep=(0.0, 1.0)
        )


def _joint_with_abc(*, subtask_prompts: bool, rl_mode: bool = False) -> JointLeRobotDataConfig:
    return JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(
            JointLeRobotSubSpec(
                factory=AbcLeRobotDataConfig(
                    discover_root="/data/abc", subtask_prompts=subtask_prompts, rl_mode=rl_mode
                )
            ),
        ),
    )


@pytest.mark.parametrize(
    ("predict_actions", "subtask_prompts", "rl_mode"),
    [(False, True, False), (True, True, True), (True, False, False)],
    ids=["video_only_on_bc_subtask_prompts", "actions_on_rl_subtask_targets", "actions_on_episode_prompts"],
)
def test_abc_prompt_modes_compatible_with_the_model(predict_actions, subtask_prompts, rl_mode):
    config = TrainConfig(
        name="test",
        model=_JointActionModelConfig(predict_actions=predict_actions),
        data=_joint_with_abc(subtask_prompts=subtask_prompts, rl_mode=rl_mode),
    )

    assert (config.action_model_config is not None) == predict_actions


def test_bc_mode_abc_subtask_prompts_reject_action_training():
    with pytest.raises(ValueError, match="trains actions on BC-mode ABC subtask prompts"):
        TrainConfig(
            name="test",
            model=_JointActionModelConfig(predict_actions=True),
            data=_joint_with_abc(subtask_prompts=True),
        )


@pytest.mark.parametrize("value_loss_weight", [0.0, 1.0], ids=["value_off", "value_on"])
def test_value_training_under_argus_prompts_is_not_implemented(value_loss_weight):
    model = _JointActionModelConfig(
        predict_actions=True,
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=16, action_horizon=4),
            head_config=RegressionHeadConfig(),
        ),
        value_loss_weight=value_loss_weight,
    )
    data = dataclasses.replace(_joint_with_abc(subtask_prompts=False), argus_step_tables_dir="/data/argus/step_tables")

    if value_loss_weight > 0:
        with pytest.raises(NotImplementedError, match="value function with Argus language conditioning"):
            TrainConfig(name="test", model=model, data=data)
    else:
        assert TrainConfig(name="test", model=model, data=data).action_model_config is model


def test_relabelled_goals_need_the_iql_readout_value_function():
    model = _JointActionModelConfig(
        predict_actions=True,
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=16, action_horizon=4),
            head_config=RegressionHeadConfig(),
        ),
        value_loss_weight=1.0,
    )
    data = dataclasses.replace(
        _joint_with_abc(subtask_prompts=False),
        flora_step_tables_dir="/data/flora/step_tables",
        flora_step_tables=frozenset({"abc"}),
        flora_step_probability=1.0,
        flora_step_returns=True,
        mask_value_loss_on_truncation=True,
        now_next_prompts=True,
        flora_step_goals_dir="/data/flora/step_goals",
    )

    with pytest.raises(ValueError, match="flora_step_goals_dir go together"):
        TrainConfig(name="test", model=model, data=data)


def test_action_training_on_bc_mode_abc_subtask_prompts_is_an_explicit_choice():
    config = TrainConfig(
        name="test",
        model=_JointActionModelConfig(predict_actions=True),
        data=_joint_with_abc(subtask_prompts=True),
        train_actions_on_abc_video_prompts=True,
    )

    assert config.action_model_config is not None


def _camera_crop_train_config(
    video_augmentation: str,
    camera_crop: image_view_config.CameraCropConfig | None,
) -> TrainConfig:
    return TrainConfig(
        name="test",
        model=dataclasses.replace(_joint_model_config(), video_augmentation=video_augmentation),
        data=JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(JointLeRobotSubSpec(factory=RoboCoinLeRobotDataConfig(discover_root="/tmp/stub")),),
            camera_crop=camera_crop,
        ),
    )


def test_camera_crop_rejects_cropping_the_composite_again():
    with pytest.raises(ValueError, match="dreamzero_color"):
        _camera_crop_train_config("dreamzero", image_view_config.CameraCropConfig())


def test_latent_encoding_fingerprint_covers_the_camera_crop_only_when_configured():
    uncropped = _camera_crop_train_config("dreamzero_color", None)
    fingerprints = {
        _camera_crop_train_config("dreamzero_color", camera_crop).video_latent_encoding_fingerprint
        for camera_crop in (
            None,
            image_view_config.CameraCropConfig(),
            image_view_config.CameraCropConfig(seed=1),
            image_view_config.CameraCropConfig(scale_ranges=((0.5, 1.0), (0.85, 1.0), (0.85, 1.0))),
        )
    }

    assert uncropped.video_latent_encoding_fingerprint == uncropped.model.video_latent_encoding_fingerprint
    assert len(fingerprints) == 4


def test_latent_encoding_fingerprint_separates_the_crop_geometries_and_keeps_the_frame_aspect_one():
    tile_aspect = image_view_config.CameraCropConfig(seed=3)
    frame_aspect = dataclasses.replace(tile_aspect, geometry="frame_aspect")
    frame_aspect_config = _camera_crop_train_config("dreamzero_color", frame_aspect)

    assert (
        frame_aspect_config.video_latent_encoding_fingerprint
        != _camera_crop_train_config("dreamzero_color", tile_aspect).video_latent_encoding_fingerprint
    )
    # The fingerprint of a crop that predates the geometry selector is `repr((model fingerprint, crop))`.
    unselected_fields = (frame_aspect_config.model.video_latent_encoding_fingerprint, frame_aspect)
    assert (
        frame_aspect_config.video_latent_encoding_fingerprint
        == hashlib.sha256(repr(unselected_fields).encode()).hexdigest()[:16]
    )


def _now_next_train_config(
    now_next_step_rule: lerobot_rl_dataset.NowNextStepRule,
    camera_crop: image_view_config.CameraCropConfig | None = None,
) -> TrainConfig:
    return TrainConfig(
        name="test",
        model=dataclasses.replace(_joint_model_config(), video_augmentation="dreamzero_color"),
        data=JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(JointLeRobotSubSpec(factory=RoboCoinLeRobotDataConfig(discover_root="/tmp/stub")),),
            now_next_prompts=True,
            now_next_step_rule=now_next_step_rule,
            camera_crop=camera_crop,
        ),
    )


def test_latent_encoding_fingerprint_covers_the_now_next_step_rule_only_when_it_is_not_the_default():
    default_rule = _now_next_train_config("toward_next_step")
    covering_only = _now_next_train_config("covering_step_only")

    assert default_rule.video_latent_encoding_fingerprint == default_rule.model.video_latent_encoding_fingerprint
    assert covering_only.video_latent_encoding_fingerprint != default_rule.video_latent_encoding_fingerprint
    named_fields = (covering_only.model.video_latent_encoding_fingerprint, ("now_next_step_rule", "covering_step_only"))
    assert (
        covering_only.video_latent_encoding_fingerprint == hashlib.sha256(repr(named_fields).encode()).hexdigest()[:16]
    )


def test_the_now_next_step_rule_extends_a_cropped_fingerprint_after_the_crop_fields_and_leaves_the_default_alone():
    camera_crop = image_view_config.CameraCropConfig(seed=3)
    default_rule = _now_next_train_config("toward_next_step", camera_crop)
    covering_only = _now_next_train_config("covering_step_only", camera_crop)
    crop_fields = (default_rule.model.video_latent_encoding_fingerprint, camera_crop, "tile_aspect_crop_windows")

    assert default_rule.video_latent_encoding_fingerprint == hashlib.sha256(repr(crop_fields).encode()).hexdigest()[:16]
    covering_fields = (*crop_fields, ("now_next_step_rule", "covering_step_only"))
    assert (
        covering_only.video_latent_encoding_fingerprint
        == hashlib.sha256(repr(covering_fields).encode()).hexdigest()[:16]
    )


def _robomind2(setups: tuple[str, ...], *, joint: bool, instructions_corrected: bool = False):
    factory = RoboMind2LeRobotDataConfig(
        discover_root="/data/robomind2", setups=setups, instructions_corrected=instructions_corrected
    )
    if not joint:
        return factory
    return JointLeRobotDataConfig(repo_id="joint", sub_datasets=(JointLeRobotSubSpec(factory=factory),))


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "standalone"])
@pytest.mark.parametrize(
    "model",
    [
        _JointActionModelConfig(predict_actions=True, expert_relative_gripper_pose_conditioning=True),
        _JointActionModelConfig(predict_actions=True, proprio_dim=16),
    ],
    ids=["relative_gripper_pose", "full_state_proprio"],
)
def test_estimated_arm_placement_rejects_models_reading_cross_arm_geometry(model, joint):
    with pytest.raises(ValueError, match="arm placement is an estimate"):
        TrainConfig(name="test", model=model, data=_robomind2(("agilex", "franka"), joint=joint))


def test_realsource_arm_placement_counts_as_an_estimate():
    with pytest.raises(ValueError, match="arm placement is an estimate"):
        TrainConfig(
            name="test",
            model=_JointActionModelConfig(predict_actions=True, expert_relative_gripper_pose_conditioning=True),
            data=RealSourceLeRobotDataConfig(discover_root="/data/realsource"),
        )


def test_realsource_unit_exclusion_needs_its_table_a_serial_and_discovery():
    with pytest.raises(ValueError, match="needs episode_unit_table_path"):
        RealSourceLeRobotDataConfig(discover_root="/data/realsource", excluded_camera_serials=("419222302011",))
    with pytest.raises(ValueError, match="needs at least one of excluded_camera_serials"):
        RealSourceLeRobotDataConfig(discover_root="/data/realsource", episode_unit_table_path="/data/rig.parquet")
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="realsource/RealSource_Cups", repo_id="RealSource_Cups", weight=1.0, root="/data/realsource/Cups"
    )
    with pytest.raises(ValueError, match="applies to discovered datasets"):
        RealSourceLeRobotDataConfig(
            datasets=(spec,),
            episode_unit_table_path="/data/rig.parquet",
            excluded_camera_serials=("419222302011",),
        )


def test_beta_episode_exclusion_applies_to_discovered_datasets_and_is_read_only_when_specs_resolve():
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="agibot_beta/task_1", repo_id="agibot_beta_task_1", weight=1.0, root="/data/beta/task_1"
    )
    with pytest.raises(ValueError, match="applies to discovered datasets"):
        AgiBotBetaLeRobotDataConfig(datasets=(spec,), episode_exclusion_table_path="/data/excluded.parquet")

    factory = AgiBotBetaLeRobotDataConfig(discover_root="/data/beta", episode_exclusion_table_path="/data/none.parquet")

    with pytest.raises(FileNotFoundError):
        factory.resolve_datasets()


def test_beta_discovery_leaves_out_the_episodes_of_its_exclusion_table(tmp_path):
    _dataset_testing.write_beta_task(tmp_path, "task_1", [0, 1, 5, 6], data_file_indices=[0, 0, 1, 1])
    _dataset_testing.write_beta_task(tmp_path, "task_2", [0, 1])
    table_path = tmp_path / "excluded.parquet"
    _dataset_testing.write_exclusion_table(table_path, [("task_1", 1, 0, 101), ("task_1", 6, 1, 106)])
    factory = AgiBotBetaLeRobotDataConfig(discover_root=str(tmp_path), episode_exclusion_table_path=str(table_path))

    specs = factory.resolve_datasets()

    assert {spec.repo_id: spec.keep_episode_indices for spec in specs} == {
        "agibot_beta_task_1": (0, 2),
        "agibot_beta_task_2": None,
    }


def test_fineart_arm_placement_counts_as_an_estimate():
    with pytest.raises(ValueError, match="arm placement is an estimate"):
        TrainConfig(
            name="test",
            model=_JointActionModelConfig(predict_actions=True, expert_relative_gripper_pose_conditioning=True),
            data=FineArtLeRobotDataConfig(discover_root="/data/fineart"),
        )


_UNNORMALIZED_UNIFIED_STATE = {"state": tuple(range(16))}
_MODELS_READING_CROSS_ARM_GEOMETRY = [
    _JointActionModelConfig(
        predict_actions=True, expert_relative_gripper_pose_conditioning=True, video_loss_weight=0.0
    ),
    _JointActionModelConfig(predict_actions=True, proprio_dim=16, video_loss_weight=0.0),
]
_MODELS_READING_CROSS_ARM_GEOMETRY_IDS = ["relative_gripper_pose", "full_state_proprio"]


def _with_unnormalized_state(factory, *, joint: bool):
    """`factory`, alone or as the only sub-dataset of a joint mix, with the state left unnormalized so that the arm-pose
    features' own contract holds."""
    if not joint:
        return dataclasses.replace(factory, skip_norm_mask=_UNNORMALIZED_UNIFIED_STATE)
    return JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(JointLeRobotSubSpec(factory=factory),),
        skip_norm_mask=_UNNORMALIZED_UNIFIED_STATE,
    )


def _fineart(arm_placement: str, *, joint: bool):
    factory = FineArtLeRobotDataConfig(discover_root="/data/fineart", arm_placement=arm_placement)
    return _with_unnormalized_state(factory, joint=joint)


def _robomind2_with_franka(franka_arm_placement: str, *, joint: bool):
    factory = RoboMind2LeRobotDataConfig(
        discover_root="/data/robomind2", setups=("agilex", "franka"), franka_arm_placement=franka_arm_placement
    )
    return _with_unnormalized_state(factory, joint=joint)


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "standalone"])
@pytest.mark.parametrize("model", _MODELS_READING_CROSS_ARM_GEOMETRY, ids=_MODELS_READING_CROSS_ARM_GEOMETRY_IDS)
def test_fineart_menagerie_arm_placement_rejects_models_reading_cross_arm_geometry(model, joint):
    with pytest.raises(ValueError, match="arm placement is an estimate"):
        TrainConfig(name="test", model=model, data=_fineart("estimated", joint=joint))


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "standalone"])
@pytest.mark.parametrize("model", _MODELS_READING_CROSS_ARM_GEOMETRY, ids=_MODELS_READING_CROSS_ARM_GEOMETRY_IDS)
def test_fineart_audited_arm_placement_allows_models_reading_cross_arm_geometry(model, joint):
    config = TrainConfig(name="test", model=model, data=_fineart("audited", joint=joint))

    assert config.model is model


def test_fineart_hands_its_arm_placement_to_the_loader():
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="fineart", repo_id="FineART", weight=1.0, root="/data/fineart")

    def loader_placement(arm_placement: str) -> str:
        factory = FineArtLeRobotDataConfig(datasets=(spec,), arm_placement=arm_placement)
        data_config = factory.create(pathlib.Path("/unused"), _joint_model_config(), load_norm_stats=False)
        return data_config.fineart_arm_placement

    assert loader_placement("estimated") == "estimated"
    assert loader_placement("audited") == "audited"


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "standalone"])
@pytest.mark.parametrize("model", _MODELS_READING_CROSS_ARM_GEOMETRY, ids=_MODELS_READING_CROSS_ARM_GEOMETRY_IDS)
def test_franka_estimated_arm_placement_rejects_models_reading_cross_arm_geometry(model, joint):
    with pytest.raises(ValueError, match="arm placement is an estimate"):
        TrainConfig(name="test", model=model, data=_robomind2_with_franka("estimated", joint=joint))


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "standalone"])
@pytest.mark.parametrize("model", _MODELS_READING_CROSS_ARM_GEOMETRY, ids=_MODELS_READING_CROSS_ARM_GEOMETRY_IDS)
def test_franka_audited_arm_placement_allows_models_reading_cross_arm_geometry(model, joint):
    config = TrainConfig(name="test", model=model, data=_robomind2_with_franka("audited", joint=joint))

    assert config.model is model


def test_franka_arm_placement_only_counts_where_franka_is_read():
    agilex_only = RoboMind2LeRobotDataConfig(discover_root="/data/robomind2", setups=("agilex",))
    with_franka = RoboMind2LeRobotDataConfig(discover_root="/data/robomind2", setups=("agilex", "franka"))
    audited_franka = dataclasses.replace(with_franka, franka_arm_placement="audited")

    assert not agilex_only.has_estimated_arm_placement()
    assert with_franka.has_estimated_arm_placement()
    assert not audited_franka.has_estimated_arm_placement()
    with pytest.raises(ValueError, match="needs the 'franka' setup"):
        RoboMind2LeRobotDataConfig(
            discover_root="/data/robomind2", setups=("agilex", "agilex_mobile"), franka_arm_placement="audited"
        )
    with pytest.raises(ValueError, match="needs the 'franka' setup"):
        FineArtLeRobotDataConfig(discover_root="/data/fineart", franka_arm_placement="audited")


def _worldengine(arm_placement: str):
    audited = arm_placement == "audited"
    factory = WorldEngineLeRobotDataConfig(
        discover_root="/data/worldengine",
        apply_forward_kinematics=True,
        arm_placement=arm_placement,
        arm_geometry_table_path="/data/worldengine_table.parquet" if audited else None,
    )
    return _with_unnormalized_state(factory, joint=True)


@pytest.mark.parametrize("model", _MODELS_READING_CROSS_ARM_GEOMETRY, ids=_MODELS_READING_CROSS_ARM_GEOMETRY_IDS)
def test_worldengine_default_arm_placement_rejects_models_reading_cross_arm_geometry(model):
    with pytest.raises(ValueError, match="arm placement is an estimate"):
        TrainConfig(name="test", model=model, data=_worldengine("estimated"))


@pytest.mark.parametrize("model", _MODELS_READING_CROSS_ARM_GEOMETRY, ids=_MODELS_READING_CROSS_ARM_GEOMETRY_IDS)
def test_worldengine_audited_arm_placement_allows_models_reading_cross_arm_geometry(model):
    config = TrainConfig(name="test", model=model, data=_worldengine("audited"))

    assert config.model is model


def test_standalone_worldengine_is_rejected_unless_its_arm_placement_is_audited():
    model = _JointActionModelConfig(predict_actions=True, proprio_dim=16, video_loss_weight=0.0)
    estimated = WorldEngineLeRobotDataConfig(discover_root="/data/worldengine", apply_forward_kinematics=True)
    audited = dataclasses.replace(
        estimated, arm_placement="audited", arm_geometry_table_path="/data/worldengine_table.parquet"
    )

    with pytest.raises(ValueError, match="arm placement is an estimate"):
        TrainConfig(name="test", model=model, data=estimated)
    assert TrainConfig(name="test", model=model, data=audited).model is model


def test_worldengine_default_arm_placement_allows_per_arm_inputs():
    model = _JointActionModelConfig(predict_actions=True, action_gripper_conditioning=True, video_loss_weight=0.0)

    config = TrainConfig(name="test", model=model, data=_worldengine("estimated"))

    assert config.action_model_config is model


def test_relative_gripper_pose_contract_rejects_worldengine_unless_its_placement_is_audited():
    model = _JointActionModelConfig(predict_actions=True, expert_relative_gripper_pose_conditioning=True)

    with pytest.raises(ValueError, match="cannot train on WorldEngine"):
        validate_expert_arm_pose_contract(_worldengine("estimated"), model)
    validate_expert_arm_pose_contract(_worldengine("audited"), model)


def test_estimated_arm_placement_allows_per_arm_inputs():
    model = _JointActionModelConfig(predict_actions=True, action_gripper_conditioning=True, video_loss_weight=0.0)

    config = TrainConfig(name="test", model=model, data=_robomind2(("agilex", "franka"), joint=True))

    assert config.action_model_config is model


@pytest.mark.parametrize("model", _MODELS_READING_CROSS_ARM_GEOMETRY, ids=_MODELS_READING_CROSS_ARM_GEOMETRY_IDS)
def test_measured_arm_placement_allows_models_reading_cross_arm_geometry(model):
    agilex = RoboMind2LeRobotDataConfig(discover_root="/data/robomind2", setups=("agilex",))

    config = TrainConfig(name="test", model=model, data=_with_unnormalized_state(agilex, joint=True))

    assert config.model is model


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "standalone"])
def test_uncorrected_instructions_reject_video_training(joint):
    with pytest.raises(ValueError, match="language instructions are not corrected"):
        TrainConfig(
            name="test",
            model=_JointActionModelConfig(predict_actions=True, video_loss_weight=1.0),
            data=_robomind2(("agilex",), joint=joint),
        )


def test_step_table_prompts_allow_video_training_on_uncorrected_instructions():
    model = _JointActionModelConfig(predict_actions=True, video_loss_weight=1.0)
    data = dataclasses.replace(_robomind2(("agilex",), joint=True), argus_step_tables_dir="gs://bucket/step_tables")

    config = TrainConfig(name="test", model=model, data=data)

    assert config.data is data


def test_uncorrected_instructions_allow_action_expert_training():
    model = _JointActionModelConfig(predict_actions=True, video_loss_weight=0.0)

    config = TrainConfig(name="test", model=model, data=_robomind2(("agilex",), joint=True))

    assert config.action_model_config is model


def test_corrected_instructions_allow_video_training():
    model = _JointActionModelConfig(predict_actions=True, video_loss_weight=1.0)

    config = TrainConfig(
        name="test", model=model, data=_robomind2(("agilex",), joint=True, instructions_corrected=True)
    )

    assert config.action_model_config is model


def _hifi_umi_with_views(tile_layout: str = "row") -> HifiUmiLeRobotDataConfig:
    view = image_view_config.ImageViewConfig(
        output_key="prediction_video",
        camera_layout=HIFI_UMI_CAMERA_LAYOUT,
        composite_height=192,
        composite_width=768,
        offsets=(0.0, 1.0),
        tile_layout=tile_layout,
    )
    return HifiUmiLeRobotDataConfig(discover_root="/data/hifi_umi", image_views=(view,))


def test_an_absent_camera_needs_a_model_that_masks_it():
    with pytest.raises(ValueError, match="does not mask absent cameras"):
        TrainConfig(name="test", model=_JointActionModelConfig(predict_actions=True), data=_hifi_umi_with_views())


def test_absent_camera_masking_must_use_the_views_tile_layout():
    model = _JointActionModelConfig(predict_actions=True, mask_absent_cameras=True, camera_tile_layout="fastwam")
    with pytest.raises(ValueError, match="tile layout"):
        TrainConfig(name="test", model=model, data=_hifi_umi_with_views("row"))


def test_absent_camera_masking_accepts_the_views_tile_layout():
    model = _JointActionModelConfig(predict_actions=True, mask_absent_cameras=True, camera_tile_layout="row")

    config = TrainConfig(name="test", model=model, data=_hifi_umi_with_views("row"))

    assert config.model is model


def test_windows_without_gripper_poses_reject_action_training():
    data = Human1mLeRobotDataConfig(discover_root="/data/human_1m")
    with pytest.raises(ValueError, match="keeps windows without arm poses"):
        TrainConfig(name="test", model=_JointActionModelConfig(predict_actions=True), data=data)


def test_windows_without_gripper_poses_need_a_video_model_that_hides_absent_grippers():
    data = Human1mLeRobotDataConfig(discover_root="/data/human_1m")
    gripper_conditioned = {
        "predict_actions": False,
        "video_gripper_conditioning": True,
        "video_gripper_conditioning_mode": "cross_attention",
    }
    with pytest.raises(ValueError, match="keeps windows without arm poses"):
        TrainConfig(name="test", model=_JointActionModelConfig(**gripper_conditioned), data=data)
    hiding_model = _JointActionModelConfig(**gripper_conditioned, mask_absent_grippers=True)

    config = TrainConfig(name="test", model=hiding_model, data=data)

    assert config.model is hiding_model


_UMI_STATE_HISTORY = ExpertHistoryConfig(
    state=StateHistorySpec(
        lag_seconds=(0.1,), scaling_path="umi_statistics.json", encoder_hidden_dim=8, variant="legacy_by_lag"
    )
)
_UMI_PROPRIO_FIELDS = {"expert_history": _UMI_STATE_HISTORY, "action_gripper_conditioning": True}


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "standalone"])
def test_umi_proprio_rejects_estimated_arm_placement(joint):
    model = _JointActionModelConfig(predict_actions=True, **_UMI_PROPRIO_FIELDS)

    with pytest.raises(ValueError, match="arm placement is an estimate"):
        TrainConfig(name="test", model=model, data=_robomind2(("agilex", "franka"), joint=joint))


def test_umi_proprio_accepts_measured_arm_placement():
    model = _JointActionModelConfig(predict_actions=True, video_loss_weight=0.0, **_UMI_PROPRIO_FIELDS)
    data = dataclasses.replace(_robomind2(("agilex",), joint=True), skip_norm_mask={"state": tuple(range(16))})

    config = TrainConfig(name="test", model=model, data=data)

    assert config.model is model


def _abc_mix(**abc_fields) -> JointLeRobotDataConfig:
    abc = AbcLeRobotDataConfig(discover_root="/abc", apply_forward_kinematics=True, subtask_prompts=True, **abc_fields)
    return JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(JointLeRobotSubSpec(factory=abc),),
        skip_norm_mask={"state": tuple(range(16))},
    )


@pytest.mark.parametrize(
    "cross_arm_pose_fields",
    [
        pytest.param({"expert_relative_gripper_pose_conditioning": True}, id="relative_gripper_pose"),
        pytest.param({"expert_history": _UMI_STATE_HISTORY}, id="umi_state_history"),
    ],
)
def test_cross_arm_poses_need_abc_episodes_placed_by_their_logged_poses_or_the_rig_table(cross_arm_pose_fields):
    model = _JointActionModelConfig(predict_actions=True, action_gripper_conditioning=True, **cross_arm_pose_fields)

    with pytest.raises(ValueError, match="needs ee_pose_only=True on ABC-130k"):
        validate_expert_arm_pose_contract(_abc_mix(), model)
    validate_expert_arm_pose_contract(_abc_mix(ee_pose_only=True), model)
    validate_expert_arm_pose_contract(
        _abc_mix(rig_table_path="/tables/abc_rig_table_r2c.parquet", rig_table_statuses=ABC_RIG_TABLE_VALUE_STATUSES),
        model,
    )


@dataclasses.dataclass(frozen=True)
class _SingleArmRoboCoin(RoboCoinLeRobotDataConfig):
    """A RoboCOIN factory that declares its left arm absent, standing in for a single-arm dataset."""

    @override
    def absent_arms(self) -> tuple[str, ...]:
        return ("left",)


def _joint_with_single_arm() -> JointLeRobotDataConfig:
    return JointLeRobotDataConfig(
        repo_id="joint",
        achieved_actions=True,
        sub_datasets=(JointLeRobotSubSpec(factory=_SingleArmRoboCoin(discover_root="/tmp/stub")),),
    )


def test_an_absent_arm_needs_a_model_that_zeroes_it():
    with pytest.raises(ValueError, match="does not zero absent arms"):
        TrainConfig(name="test", model=_JointActionModelConfig(predict_actions=True), data=_joint_with_single_arm())


def test_an_absent_arm_is_accepted_by_a_model_that_zeroes_it():
    model = _JointActionModelConfig(predict_actions=True, mask_absent_arms=True)

    config = TrainConfig(name="test", model=model, data=_joint_with_single_arm())

    assert config.action_model_config is model


def _joint_with_two_arm_and_single_arm_datasets() -> JointLeRobotDataConfig:
    return JointLeRobotDataConfig(
        repo_id="joint",
        achieved_actions=True,
        sub_datasets=(
            JointLeRobotSubSpec(factory=RoboCoinLeRobotDataConfig(discover_root="/tmp/stub")),
            JointLeRobotSubSpec(factory=_SingleArmRoboCoin(discover_root="/tmp/stub")),
        ),
        skip_norm_mask={"state": tuple(range(16))},
    )


@pytest.mark.parametrize("mask_absent_arms", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("two_arm_dataset_beside_it", [False, True], ids=["alone", "in_a_mix"])
def test_the_umi_state_history_rejects_a_sub_dataset_without_one_arm(mask_absent_arms, two_arm_dataset_beside_it):
    model = _JointActionModelConfig(predict_actions=True, mask_absent_arms=mask_absent_arms, **_UMI_PROPRIO_FIELDS)
    data = _joint_with_two_arm_and_single_arm_datasets() if two_arm_dataset_beside_it else _joint_with_single_arm()

    with pytest.raises(ValueError, match="Config 'test' reads the experts' UMI state history on a sub-dataset without"):
        TrainConfig(name="test", model=model, data=data)


def test_the_umi_state_history_is_accepted_on_datasets_that_record_both_arms():
    model = _JointActionModelConfig(predict_actions=True, **_UMI_PROPRIO_FIELDS)
    data = JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(JointLeRobotSubSpec(factory=RoboCoinLeRobotDataConfig(discover_root="/tmp/stub")),),
        skip_norm_mask={"state": tuple(range(16))},
    )

    config = TrainConfig(name="test", model=model, data=data)

    assert config.model is model


def test_a_single_arm_dataset_stays_accepted_by_a_model_that_masks_absent_arms_and_reads_no_umi_history():
    model = _JointActionModelConfig(predict_actions=True, mask_absent_arms=True, action_gripper_conditioning=True)

    config = TrainConfig(name="test", model=model, data=_joint_with_two_arm_and_single_arm_datasets())

    assert config.action_model_config is model


def test_an_absent_arm_rejects_value_training():
    model = _JointActionModelConfig(
        predict_actions=True,
        mask_absent_arms=True,
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=16, action_horizon=4),
            head_config=RegressionHeadConfig(),
        ),
        value_loss_weight=1.0,
    )
    with pytest.raises(ValueError, match="trains values on a sub-dataset without one arm"):
        TrainConfig(name="test", model=model, data=_joint_with_single_arm())
