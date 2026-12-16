from collections.abc import Sequence
import dataclasses
import pathlib
from typing import override

import pytest

from optimist.training import config as _config
from optimist.training.config.data_config_utils import narrow_lerobot_dataset_factory
from optimist.training.config.data_config_utils import plot_validation_data_factory
from optimist.training.config.data_config_utils import select_lerobot_dataset_factory
from optimist.training.config.data_config_utils import with_discover_split
from optimist.value_functions.heads import RegressionHeadConfig
from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
from optimist.value_functions.value_function import MCValueFunctionConfig
import optimist.video_prediction.joint.config as _joint_config
from optimist.video_prediction.joint.config import JointVideoModelConfig
import optimist_core.image_view_config as image_view_config
from optimist_data.data_config import DataConfig
from optimist_data.data_config import DataConfigFactory
from optimist_data.data_configs.agibot import AgiBotBetaLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotSubSpec
from optimist_data.data_configs.lerobot_base import DiscoverableLeRobotDataConfig
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


@dataclasses.dataclass(frozen=True)
class _DiscoverFactory(DataConfigFactory):
    discover_split: str = "train"

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _joint_config.JointVideoModelConfig,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        del assets_dirs, model_config, load_norm_stats
        return DataConfig()


@dataclasses.dataclass(frozen=True)
class _FirstLeRobotFactory(DiscoverableLeRobotDataConfig):
    dataset_kind = "first"
    repo_id: str = "first"
    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    @override
    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        return self.datasets

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _joint_config.JointVideoModelConfig,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        del assets_dirs, model_config, load_norm_stats
        return DataConfig(
            repo_id=self.repo_id,
            lerobot_dataset_class="first",
            lerobot_datasets=self.datasets,
            image_views=self.image_views,
            policy_input_image_views=self.resolve_policy_input_image_views(self.image_views),
        )


@dataclasses.dataclass(frozen=True)
class _SecondLeRobotFactory(_FirstLeRobotFactory):
    dataset_kind = "second"
    repo_id: str = "second"


@dataclasses.dataclass(frozen=True)
class _DifferentAssetIdLeRobotFactory(_FirstLeRobotFactory):
    dataset_kind = "source_kind"
    repo_id: str = "asset_id"


_FIRST_DATASET = lerobot_rl_dataset.LeRobotDatasetSpec(name="first", repo_id="first", weight=1.0)
_SECOND_DATASET = lerobot_rl_dataset.LeRobotDatasetSpec(name="second", repo_id="second", weight=1.0)


def _image_view(output_key: str) -> image_view_config.ImageViewConfig:
    return image_view_config.ImageViewConfig(
        output_key=output_key,
        camera_layout=("top", "left", "right"),
        composite_height=8,
        composite_width=8,
        offsets=(0.0,),
    )


def test_with_discover_split_updates_a_leaf_and_every_joint_leaf():
    assert with_discover_split(_DiscoverFactory(), "all").discover_split == "all"

    factory = JointLeRobotDataConfig(
        sub_datasets=(
            JointLeRobotSubSpec(_DiscoverFactory(discover_split="train")),
            JointLeRobotSubSpec(_DiscoverFactory(discover_split="val")),
        )
    )

    result = with_discover_split(factory, "all")

    assert isinstance(result, JointLeRobotDataConfig)
    assert [sub.factory.discover_split for sub in result.sub_datasets] == ["all", "all"]


def test_select_and_replace_lerobot_factory_narrows_joint_and_preserves_sub_metadata():
    first = _FirstLeRobotFactory(datasets=(_FIRST_DATASET,))
    second = _SecondLeRobotFactory(datasets=(_SECOND_DATASET,))
    joint = JointLeRobotDataConfig(
        sub_datasets=(
            JointLeRobotSubSpec(first, weight=2.0, start_stride=3),
            JointLeRobotSubSpec(second, weight=4.0, start_stride=5),
        )
    )

    assert select_lerobot_dataset_factory(joint, "second") is second

    replacement = dataclasses.replace(second, discover_split="val")
    result = narrow_lerobot_dataset_factory(joint, replacement)

    assert isinstance(result, JointLeRobotDataConfig)
    assert len(result.sub_datasets) == 1
    assert result.sub_datasets[0].factory is replacement
    assert result.sub_datasets[0].weight == 4.0
    assert result.sub_datasets[0].start_stride == 5


def test_select_lerobot_factory_rejects_ambiguous_dataset_kind():
    joint = JointLeRobotDataConfig(
        sub_datasets=(
            JointLeRobotSubSpec(_FirstLeRobotFactory(datasets=(_FIRST_DATASET,))),
            JointLeRobotSubSpec(_FirstLeRobotFactory(datasets=(_FIRST_DATASET,))),
        )
    )

    with pytest.raises(ValueError, match="dataset kinds must be unique"):
        select_lerobot_dataset_factory(joint, "first")


def test_policy_input_image_views_are_selected_by_explicit_contract():
    policy_view = _image_view("policy_condition")
    prediction_view = _image_view("prediction_target")
    factory = _FirstLeRobotFactory(
        datasets=(_FIRST_DATASET,),
        image_views=(prediction_view, policy_view),
        policy_input_image_view_keys=("policy_condition",),
    )

    assert factory.resolve_policy_input_image_views(factory.image_views) == (policy_view,)


def test_explicit_dataset_name_uses_stable_source_kind():
    factory = _DifferentAssetIdLeRobotFactory(datasets=(_FIRST_DATASET,))

    spec = factory.resolve_explicit_dataset("repository", "/data/repository")

    assert spec.name == "source_kind/repository"
    assert spec.repo_id == "repository"
    assert spec.root == "/data/repository"


def test_explicit_composite_paths_preserve_gcs_scheme():
    robocoin_factory = RoboCoinLeRobotDataConfig(
        discover_root="gs://registered/data",
        composite_video_root="gs://bucket/composites",
    )
    robocoin_spec = robocoin_factory.resolve_explicit_dataset("repo-a", "gs://bucket/data/repo-a")
    assert robocoin_spec.composite_videos_dir == "gs://bucket/composites/repo-a/videos"

    agibot_factory = AgiBotBetaLeRobotDataConfig(
        discover_root="gs://registered/data",
        composite_video_root="gs://bucket/composites",
        composite_videos_subdir="composite_videos",
    )
    agibot_spec = agibot_factory.resolve_explicit_dataset("task-repo", "gs://bucket/data/task-1")
    assert agibot_spec.composite_videos_dir == "gs://bucket/composites/task-1/composite_videos"


def test_narrowed_joint_video_policy_retains_its_source_observation_view():
    first_observation_view = _image_view("observation_video")
    second_observation_view = dataclasses.replace(
        first_observation_view,
        camera_layout=("second_top", "second_left", "second_right"),
    )
    prediction_view = _image_view("prediction_video")
    first = _FirstLeRobotFactory(
        datasets=(_FIRST_DATASET,),
        image_views=(first_observation_view, prediction_view),
    )
    second = _SecondLeRobotFactory(
        datasets=(_SECOND_DATASET,),
        image_views=(second_observation_view, prediction_view),
    )
    joint = JointLeRobotDataConfig(
        sub_datasets=(JointLeRobotSubSpec(first), JointLeRobotSubSpec(second)),
        image_views=(first_observation_view, prediction_view),
        policy_input_image_view_keys=("observation_video",),
    )

    narrowed = narrow_lerobot_dataset_factory(joint, second)
    assert isinstance(narrowed, JointLeRobotDataConfig)
    data_config = narrowed.create(
        pathlib.Path("."), model_config=JointVideoModelConfig(value_loss_weight=0.0), load_norm_stats=False
    )

    assert data_config.lerobot_sub_data_configs is not None
    assert data_config.lerobot_sub_data_configs[0].policy_input_image_views == (second_observation_view,)


@dataclasses.dataclass(frozen=True)
class _ValueExpertModelConfig(JointVideoModelConfig):
    def __post_init__(self) -> None:
        """Skips the joint model's own validation, which needs MaxDiffusion's MoT value expert: plot validation reads
        only the model's view offsets and its `expert_video_conditioning`."""


def _value_expert_model(*, expert_video_conditioning: str = "none") -> _ValueExpertModelConfig:
    """A model training only a value expert, which reads the dataset's future frames under `dataset_t0`."""
    pred_num_frames = 16
    return _ValueExpertModelConfig(
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(
                feature_dim=1024, action_horizon=40, action_conditioned=True
            ),
            head_config=RegressionHeadConfig(),
        ),
        pixel_height=256,
        pixel_width=256,
        pred_num_frames=pred_num_frames,
        prediction_video_offsets=tuple(round(0.125 * (index + 1), 4) for index in range(pred_num_frames)),
        expert_video_conditioning=expert_video_conditioning,
        video_loss_weight=0.0,
        value_loss_weight=1.0,
    )


@pytest.mark.parametrize(
    ("conditioning", "validation_mode", "needs_prediction"),
    [
        ("none", "value_only", False),
        ("none", "value_and_video", True),
        ("dataset_t0", "value_only", True),
        ("dataset_t0", "value_and_video", True),
    ],
)
def test_plot_validation_keeps_the_configured_split_and_only_required_views(
    conditioning, validation_mode, needs_prediction
):
    model = _value_expert_model(expert_video_conditioning=conditioning)
    views = tuple(
        dataclasses.replace(_image_view(key), offsets=model.image_view_offsets[key])
        for key in ("observation_video", "prediction_video")
    )
    source = RoboCoinLeRobotDataConfig(datasets=(_FIRST_DATASET,), image_views=views)
    joint = JointLeRobotDataConfig(
        sub_datasets=(JointLeRobotSubSpec(source),),
        image_views=views,
        policy_input_image_view_keys=("observation_video",),
    )
    config = _config.TrainConfig(name="value_expert", model=model, data=joint, validation_mode=validation_mode)

    factory = plot_validation_data_factory(config)
    validation = factory.create(config.assets_dirs, config.model, load_norm_stats=False)
    training = config.data.create(config.assets_dirs, config.model, load_norm_stats=False)

    assert factory.sub_datasets == joint.sub_datasets
    assert "prediction_video" in training.repack_transforms.inputs[0].structure
    assert validation.lerobot_sub_data_configs is not None
    for data in (validation, validation.lerobot_sub_data_configs[0]):
        mapping = data.repack_transforms.inputs[0].structure
        assert "observation_video" in mapping
        assert ("prediction_video" in mapping) is needs_prediction


def test_value_only_plot_validation_refuses_a_factory_that_cannot_drop_the_prediction_video():
    config = _config.TrainConfig(
        name="value_expert", model=_value_expert_model(), data=_DiscoverFactory(), validation_mode="value_only"
    )
    with pytest.raises(ValueError, match=r"_DiscoverFactory has no drop_prediction_video_views field"):
        plot_validation_data_factory(config)
