import copy
import dataclasses
import functools
import hashlib
import json
import pathlib
from typing import Any, override

import ml_dtypes
import numpy as np
import pytest

import optimist.video_prediction.backbones.ltx as _ltx_backbone
from optimist.video_prediction.joint import model_testing
import optimist.video_prediction.joint.config as _joint_config
from optimist_core import text_embedding_lookup
import optimist_core.image_view_config as image_view_config
import optimist_core.normalize as _normalize
import optimist_core.transforms as transforms
import optimist_core.unified_state_action_spaces as unified_spaces
from optimist_data import data_config as core
from optimist_data import lerobot_loader
from optimist_data.data_configs import fineart
from optimist_data.data_configs import joint
from optimist_data.data_configs import robomind2
from optimist_data.data_configs import shared
from optimist_data.data_configs.abc import AbcLeRobotDataConfig
from optimist_data.data_configs.molmo_yam import MolmoYamLeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset


@dataclasses.dataclass(frozen=True)
class _DummyLeRobotFactory(core.DataConfigFactory):
    repo_id: str = "dummy"
    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()
    text_embeddings_dir: str | None = None
    dataset_names: tuple[str, ...] = ()
    joint_space_actions: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config, *, load_norm_stats: bool = True) -> core.DataConfig:
        del assets_dirs, model_config, load_norm_stats
        return core.DataConfig(
            repo_id=self.repo_id,
            molmo_yam_joint_space_actions=self.joint_space_actions,
            lerobot_dataset_class="robocoin",
            lerobot_datasets=tuple(
                lerobot_rl_dataset.LeRobotDatasetSpec(name=name, repo_id=name, weight=1.0)
                for name in self.dataset_names
            ),
            image_views=self.image_views,
        )


def test_joint_config_propagates_the_instruction_filters_to_the_molmo_loader(tmp_path):
    factory = MolmoYamLeRobotDataConfig(
        datasets=(lerobot_rl_dataset.LeRobotDatasetSpec(name="yam", repo_id="yam", root=str(tmp_path), weight=1.0),)
    )
    config = joint.JointLeRobotDataConfig(
        sub_datasets=(joint.JointLeRobotSubSpec(factory=factory),),
        keep_subtask_instructions=("move",),
        skip_subtask_instructions=("reset",),
    )

    data = config.create(tmp_path, model_testing.joint_model_config(), load_norm_stats=False)
    (sub,) = data.lerobot_sub_data_configs
    assert sub.keep_subtask_instructions == ("move",)
    assert sub.skip_subtask_instructions == ("reset",)


def test_joint_lerobot_config_applies_per_dataset_strides():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        start_stride=10,
        sub_datasets=(
            joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin"), start_stride=5),
            joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="agibot")),
        ),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    assert data_config.lerobot_sub_data_configs is not None
    assert tuple(sub_config.start_stride for sub_config in data_config.lerobot_sub_data_configs) == (5, 10)


def test_joint_lerobot_config_propagates_camera_crop_in_place_of_the_square_decode_size():
    camera_crop = image_view_config.CameraCropConfig(scale_ranges=((0.5, 1.0), (0.9, 1.0), (0.9, 1.0)))
    sub_datasets = (
        joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin")),
        joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="agibot")),
    )

    cropped = joint.JointLeRobotDataConfig(repo_id="joint", camera_crop=camera_crop, sub_datasets=sub_datasets).create(
        pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False
    )
    uncropped = joint.JointLeRobotDataConfig(repo_id="joint", sub_datasets=sub_datasets).create(
        pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False
    )

    assert cropped.camera_crop == camera_crop
    assert cropped.lerobot_sub_data_configs is not None
    assert all(sub_config.camera_crop == camera_crop for sub_config in cropped.lerobot_sub_data_configs)
    assert all(sub_config.target_image_size is None for sub_config in cropped.lerobot_sub_data_configs)
    assert uncropped.lerobot_sub_data_configs is not None
    assert all(sub_config.camera_crop is None for sub_config in uncropped.lerobot_sub_data_configs)


@pytest.mark.parametrize("start_stride", [0, -1])
def test_joint_lerobot_config_rejects_nonpositive_per_dataset_stride(start_stride: int):
    with pytest.raises(ValueError, match="Per-sub start_stride must be positive"):
        joint.JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(
                joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin"), start_stride=start_stride),
            ),
        )


def test_joint_lerobot_raw_online_repack_keeps_the_raw_video_views():
    image_views = (
        image_view_config.ImageViewConfig(
            output_key="observation_video",
            camera_layout=("cam_0", "cam_1", "cam_2"),
            composite_height=16,
            composite_width=16,
            offsets=(0.0,),
        ),
        image_view_config.ImageViewConfig(
            output_key="prediction_video",
            camera_layout=("cam_0", "cam_1", "cam_2"),
            composite_height=16,
            composite_width=16,
            offsets=(0.125,),
        ),
    )
    factory = joint.JointLeRobotDataConfig(
        image_views=image_views,
        sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="a", image_views=image_views)),),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    repack = data_config.repack_transforms.inputs[0]
    assert repack.structure["observation_video"] == "observation_video"
    assert repack.structure["prediction_video"] == "prediction_video"
    assert "video_latents" not in repack.structure


def test_joint_lerobot_raw_online_casts_video_to_vae_activation_dtype():
    from optimist.value_functions.heads import RegressionHeadConfig
    from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
    from optimist.value_functions.value_function import MCValueFunctionConfig

    factory = joint.JointLeRobotDataConfig(
        sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="a")),),
    )
    model_config = _joint_config.JointVideoModelConfig(
        value_function_config=MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=5120, action_horizon=12),
            head_config=RegressionHeadConfig(),
        ),
        backbone=_ltx_backbone.LtxBackboneSpec(vae_activation_dtype="bfloat16"),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_config, load_norm_stats=False)
    sample = {"prediction_video": np.ones((3, 4, 4, 5), dtype=np.float32)}
    result = data_config.model_transforms.inputs[-1](sample)

    assert result["prediction_video"].dtype == np.dtype(ml_dtypes.bfloat16)


def _prompt_and_value_mask_transforms(data_config: core.DataConfig) -> list[transforms.DataTransformFn]:
    return [
        transform
        for transform in data_config.data_transforms.inputs
        if isinstance(
            transform,
            (
                text_embedding_lookup.PromptVariantSampler,
                text_embedding_lookup.PromptTextEmbeddingLookup,
                transforms.ValueLossMaskByDatasetPrefix,
            ),
        )
    ]


def test_joint_lerobot_config_samples_prompt_variants_only_for_varied_subs():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(
                    repo_id="robocoin", text_embeddings_dir="/stores/v2", dataset_names=("robocoin_a", "robocoin_b")
                ),
                prompt_variants_path="/stores/v2/prompt_variants.json",
            ),
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(
                    repo_id="abc", text_embeddings_dir="/stores/v2", dataset_names=("abc_130k",)
                ),
                prompt_variants_path="/stores/v2/prompt_variants.json",
            ),
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(
                    repo_id="xarm", text_embeddings_dir="/stores/xarm", dataset_names=("xarm_packing",)
                ),
            ),
        ),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    sampler, lookup = _prompt_and_value_mask_transforms(data_config)
    assert isinstance(sampler, text_embedding_lookup.PromptVariantSampler)
    assert sampler.dataset_ids == frozenset({"robocoin_a", "robocoin_b", "abc_130k"})
    assert sampler.mode == "sample"
    assert sampler.drop_dataset_id
    assert lookup.embeddings_dir == ("/stores/v2", "/stores/xarm")
    repack = data_config.repack_transforms.inputs[0]
    assert repack.structure["dataset_id"] == "dataset_id"


def _agibot_sub_with_variant_free_prefixes(prefixes: tuple[str, ...]) -> joint.JointLeRobotSubSpec:
    return joint.JointLeRobotSubSpec(
        factory=_DummyLeRobotFactory(
            repo_id="agibot",
            text_embeddings_dir="/stores/v2",
            dataset_names=("agibot/Manipulation/task_1", "agibot/PhysicalReasoning/task_2"),
        ),
        prompt_variants_path="/stores/v2/prompt_variants.json",
        prompt_variant_free_dataset_prefixes=prefixes,
    )


def test_joint_lerobot_config_leaves_prompts_of_variant_free_datasets_alone():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(_agibot_sub_with_variant_free_prefixes(("agibot/PhysicalReasoning/",)),),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    sampler, _ = _prompt_and_value_mask_transforms(data_config)
    assert isinstance(sampler, text_embedding_lookup.PromptVariantSampler)
    assert sampler.dataset_ids == frozenset({"agibot/Manipulation/task_1"})


def test_joint_lerobot_config_rejects_a_variant_free_prefix_matching_no_dataset():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(_agibot_sub_with_variant_free_prefixes(("agibot/Typo/",)),),
    )

    with pytest.raises(ValueError, match="names none of its datasets"):
        factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)


def test_joint_lerobot_config_rejects_variant_free_prefixes_without_variants():
    with pytest.raises(ValueError, match="without prompt_variants_path"):
        joint.JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(
                joint.JointLeRobotSubSpec(
                    factory=_DummyLeRobotFactory(repo_id="agibot", dataset_names=("agibot/PhysicalReasoning/task_2",)),
                    prompt_variant_free_dataset_prefixes=("agibot/PhysicalReasoning/",),
                ),
            ),
        )


def test_joint_lerobot_config_runs_prompt_variants_before_the_value_loss_mask():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        value_loss_excluded_dataset_prefixes=("abc",),
        sub_datasets=(
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(
                    repo_id="abc", text_embeddings_dir="/stores/v2", dataset_names=("abc_130k",)
                ),
                prompt_variants_path="/stores/v2/prompt_variants.json",
            ),
        ),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    sampler, value_mask, _ = _prompt_and_value_mask_transforms(data_config)
    assert isinstance(sampler, text_embedding_lookup.PromptVariantSampler)
    assert isinstance(value_mask, transforms.ValueLossMaskByDatasetPrefix)
    assert not sampler.drop_dataset_id


def test_joint_lerobot_config_rejects_two_prompt_variants_files():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=tuple(
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(repo_id=name, text_embeddings_dir="/stores/v2", dataset_names=(name,)),
                prompt_variants_path=f"/stores/{name}.json",
            )
            for name in ("a", "b")
        ),
    )

    with pytest.raises(ValueError, match="mixes prompt variants files"):
        factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)


# =============================================================================
# State history for the experts' UMI proprio
# =============================================================================

_UMI_LAG_SECONDS = (0.1, 0.2, 0.3)


@dataclasses.dataclass(frozen=True)
class _UmiModelConfig(_joint_config.JointVideoModelConfig):
    """A joint model config that skips the model's own validation, which UMI proprio ties to an LTX backbone.

    The data configs under test read only the UMI settings and the state-history contract they define.
    """

    def __post_init__(self) -> None:
        """Skips the joint model's own validation."""


def _flow_expert_model_config(
    *, umi: bool, state_history_variant: _joint_config.StateHistoryVariant = "legacy_by_lag"
) -> _joint_config.JointVideoModelConfig:
    """A flow-expert joint model whose experts read the unified state, with or without UMI proprio."""
    pytest.importorskip("maxdiffusion")
    from maxdiffusion.models.joint.mot_config import MoTExpertSpec
    from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
    from maxdiffusion.models.joint.mot_config import MoTSpec
    from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
    from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

    flow = MoTExpertSpec(
        name="flow",
        hidden_dim=32,
        ffn_dim=64,
        token_inputs=(MoTNoisedActionTokenInputSpec(),),
        readouts=(),
        velocity_heads=(MoTVelocityHeadSpec(),),
        modulation="adaln",
        timestep_conditioning=MoTTimestepConditioningSpec(),
    )
    umi_fields: dict[str, Any] = {}
    config_class = _joint_config.JointVideoModelConfig
    if umi:
        config_class = _UmiModelConfig
        umi_fields = {
            "expert_history": _joint_config.ExpertHistoryConfig(
                state=_joint_config.StateHistorySpec(
                    lag_seconds=_UMI_LAG_SECONDS,
                    scaling_path="umi_statistics.json",
                    encoder_hidden_dim=8,
                    variant=state_history_variant,
                )
            )
        }
    return config_class(
        value_function_config=None,
        mot_config=MoTSpec(experts=(flow,)),
        predict_actions=True,
        action_gripper_conditioning=True,
        **umi_fields,
    )


def _state_history_factory(**overrides: Any) -> joint.JointLeRobotDataConfig:
    arguments: dict[str, Any] = {
        "repo_id": "joint",
        "sub_datasets": (
            joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="a")),
            joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="b")),
        ),
        "skip_norm_mask": {"state": tuple(range(16))},
        "clip_normalized_bounds": {"state": (-5.0, 5.0)},
    }
    return joint.JointLeRobotDataConfig(**{**arguments, **overrides})


def _sample_for_repack(structure: dict[str, Any], values_by_path: dict[str, np.ndarray]) -> dict[str, Any]:
    """A raw loader sample holding every source path a repack structure reads."""
    sample: dict[str, Any] = {}

    def put(path: str) -> None:
        *parents, leaf = path.split("/")
        node = sample
        for parent in parents:
            node = node.setdefault(parent, {})
        if path in values_by_path:
            node[leaf] = values_by_path[path]
        elif path.startswith("observation/cam_"):
            node[leaf] = np.zeros((8, 8, 3), dtype=np.uint8)
        else:
            node[leaf] = np.zeros((2,), dtype=np.float32)

    def visit(entry: dict[str, Any]) -> None:
        for source in entry.values():
            if isinstance(source, dict):
                visit(source)
            else:
                put(source)

    visit(structure)
    return sample


def test_umi_proprio_adds_the_state_history_to_the_shared_repack_and_the_sub_loaders():
    factory = _state_history_factory()

    umi = factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=True), load_norm_stats=False)
    legacy = factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False)

    assert umi.lerobot_sub_data_configs is not None
    assert legacy.lerobot_sub_data_configs is not None
    assert [sub.state_history_lag_seconds for sub in umi.lerobot_sub_data_configs] == [_UMI_LAG_SECONDS] * 2
    assert [sub.state_history_lag_seconds for sub in legacy.lerobot_sub_data_configs] == [()] * 2
    umi_structure = dict(umi.repack_transforms.inputs[0].structure)
    legacy_structure = dict(legacy.repack_transforms.inputs[0].structure)
    assert umi_structure.pop("state_history") == "observation/state_history"
    assert umi_structure.pop("state_history_is_pad") == "observation/state_history_is_pad"
    assert umi_structure == legacy_structure
    sub_rl_mode = legacy.lerobot_sub_data_configs[0].rl_mode
    expected_legacy = (
        shared.rl_transition_repack_mapping(include_fps=True)
        if sub_rl_mode
        else shared.bc_transition_repack_mapping(include_fps=True)
    )
    expected_legacy.update(shared.positional_camera_repack_entries(include_next=sub_rl_mode))
    assert legacy_structure == expected_legacy


def test_the_joint_state_history_lag_rounding_reaches_every_sub_dataset():
    model_config = _flow_expert_model_config(umi=True)

    default = _state_history_factory().create(pathlib.Path("/tmp"), model_config, load_norm_stats=False)
    snapped = _state_history_factory(state_history_lag_rounding="nearest_frame").create(
        pathlib.Path("/tmp"), model_config, load_norm_stats=False
    )

    assert default.lerobot_sub_data_configs is not None
    assert snapped.lerobot_sub_data_configs is not None
    assert [sub.state_history_lag_rounding for sub in default.lerobot_sub_data_configs] == ["exact"] * 2
    assert [sub.state_history_lag_rounding for sub in snapped.lerobot_sub_data_configs] == ["nearest_frame"] * 2
    assert [sub.state_history_lag_seconds for sub in snapped.lerobot_sub_data_configs] == [_UMI_LAG_SECONDS] * 2


def test_a_chronological_state_history_asks_every_sub_loader_for_its_rows_oldest_first():
    factory = _state_history_factory()
    by_lag = factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=True), load_norm_stats=False)
    chronological = factory.create(
        pathlib.Path("/tmp"),
        _flow_expert_model_config(umi=True, state_history_variant="chronological"),
        load_norm_stats=False,
    )
    no_history = factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False)

    assert chronological.lerobot_sub_data_configs is not None
    assert by_lag.lerobot_sub_data_configs is not None
    assert no_history.lerobot_sub_data_configs is not None
    assert [sub.state_history_row_order for sub in chronological.lerobot_sub_data_configs] == ["oldest_first"] * 2
    assert [sub.state_history_row_order for sub in by_lag.lerobot_sub_data_configs] == ["most_recent_first"] * 2
    assert [sub.state_history_row_order for sub in no_history.lerobot_sub_data_configs] == ["most_recent_first"] * 2
    # The loader reads the lags ascending whatever order it hands the rows back in.
    assert [sub.state_history_lag_seconds for sub in chronological.lerobot_sub_data_configs] == [_UMI_LAG_SECONDS] * 2


_QUANTILE_CLIP_BOUNDS = {"state": (-5.0, 5.0), "actions": (-3.0, 3.0)}
_ACTION_LIKE_CLIP_KEYS = (
    "actions",
    "next_actions",
    "video_conditioning_actions",
    "action_history",
)


def test_the_quantile_scheme_sets_the_floored_quantile_normalization_of_the_data_config():
    model_config = _flow_expert_model_config(umi=False)
    zscore = _state_history_factory().create(pathlib.Path("/tmp"), model_config, load_norm_stats=False)
    factory = _state_history_factory(normalization_scheme="quantile", clip_normalized_bounds=_QUANTILE_CLIP_BOUNDS)
    quantile = factory.create(pathlib.Path("/tmp"), model_config, load_norm_stats=False)

    assert (zscore.use_quantile_norm, zscore.quantile_scale_floor) == (False, None)
    assert (quantile.use_quantile_norm, quantile.quantile_scale_floor) == (True, core.ACTION_QUANTILE_SCALE_FLOOR)


def test_an_unknown_normalization_scheme_is_refused():
    with pytest.raises(ValueError, match="normalization_scheme must be"):
        _state_history_factory(normalization_scheme="minmax")


def _cache_key_for_adapter(adapter) -> str:
    factory = _DummyLeRobotFactory(base_config=core.DataConfig(norm_stats_adapter=adapter))
    return lerobot_loader.build_lerobot_dataset_cache_key(
        "reader", factory, None, catalog_id="catalog", plan_id="plan", process_index=0, action_horizon=30
    )


def _capture_stats(captured):
    def adapt(stats):
        return {**stats, **captured}

    return adapt


@pytest.mark.parametrize(
    "adapter",
    [lambda stats: stats, functools.partial(dict, mean=3), _capture_stats({"mean": 3}), {"mean": 3}.get],
    ids=["lambda", "partial", "closure", "bound_method"],
)
def test_reader_cache_rejects_ambiguous_callable_state(adapter):
    with pytest.raises(TypeError, match="Ambiguous callable"):
        _cache_key_for_adapter(adapter)


def test_reader_cache_binds_qualified_functions_and_classes():
    assert _cache_key_for_adapter(dict) == _cache_key_for_adapter(dict)
    assert len({_cache_key_for_adapter(fn) for fn in (dict, copy.copy, copy.deepcopy)}) == 3


def test_the_normalization_scheme_enters_the_dataset_cache_key_only_when_it_is_not_z_score():
    canonical = lerobot_loader._canonical_dataset_cache_key_value

    default_key = repr(canonical(_state_history_factory()))
    quantile_key = repr(canonical(_state_history_factory(normalization_scheme="quantile")))

    assert "normalization_scheme" not in default_key
    assert "normalization_scheme" in quantile_key
    assert canonical(_state_history_factory(normalization_scheme="zscore")) == canonical(_state_history_factory())


@pytest.mark.parametrize("key", _ACTION_LIKE_CLIP_KEYS)
def test_the_quantile_scheme_clips_every_action_like_key_at_three(key):
    bounds = {"state": (-5.0, 5.0), "actions": (-3.0, 3.0), key: (-5.0, 5.0)}
    factory = _state_history_factory(normalization_scheme="quantile", clip_normalized_bounds=bounds)

    with pytest.raises(ValueError, match=f"clips '{key}' at"):
        factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False)


def test_the_quantile_scheme_refuses_the_default_action_clip_of_five():
    bounds = {"state": (-5.0, 5.0), "actions": (-5.0, 5.0)}
    factory = _state_history_factory(normalization_scheme="quantile", clip_normalized_bounds=bounds)

    with pytest.raises(ValueError, match="clips 'actions' at"):
        factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False)


def _quantile_stats(num_dims: int, q01: float, q99: float) -> _normalize.NormStats:
    return _normalize.NormStats(
        mean=np.zeros(num_dims), std=np.ones(num_dims), q01=np.full(num_dims, q01), q99=np.full(num_dims, q99)
    )


def _check_quantile_scheme(norm_stats, skip_norm_mask) -> None:
    core.validate_quantile_scheme(
        clip_normalized_bounds=_QUANTILE_CLIP_BOUNDS,
        norm_stats=norm_stats,
        skip_norm_mask=skip_norm_mask,
        action_history_steps=0,
    )


def test_the_quantile_scheme_needs_the_whole_state_left_unnormalized():
    stats = {"state": _quantile_stats(16, -2.0, 2.0), "actions": _quantile_stats(20, -2.0, 2.0)}

    _check_quantile_scheme(stats, {"state": tuple(range(16))})
    with pytest.raises(ValueError, match="statistics of 'state' are not the identity"):
        _check_quantile_scheme(stats, {"state": tuple(range(14))})
    with pytest.raises(ValueError, match="statistics of 'state' are not the identity"):
        _check_quantile_scheme(stats, None)


def test_the_quantile_scheme_checks_explicit_state_history_statistics_the_skip_mask_does_not_reach():
    identity = _quantile_stats(16, -1.0, 1.0)
    stats = {
        "state": identity,
        "actions": _quantile_stats(20, -2.0, 2.0),
        "state_history": _quantile_stats(16, -2.0, 2.0),
    }

    with pytest.raises(ValueError, match="statistics of 'state_history' are not the identity"):
        _check_quantile_scheme(stats, {"state": tuple(range(16))})
    _check_quantile_scheme(stats, {"state": tuple(range(16)), "state_history": tuple(range(16))})


def test_explicit_next_state_statistics_follow_the_skip_mask_of_the_state():
    stats = {
        "state": _quantile_stats(16, -1.0, 1.0),
        "actions": _quantile_stats(20, -2.0, 2.0),
        "next_state": _quantile_stats(16, -2.0, 2.0),
    }

    _check_quantile_scheme(stats, {"state": tuple(range(16))})
    with pytest.raises(ValueError, match="statistics of 'next_state' are not the identity"):
        _check_quantile_scheme(stats, {"state": tuple(range(14))})


def test_the_quantile_scheme_needs_quantile_statistics():
    stats = {
        "state": _normalize.NormStats(mean=np.zeros(16), std=np.ones(16)),
        "actions": _quantile_stats(20, -2.0, 2.0),
    }

    with pytest.raises(ValueError, match="quantile stats must be provided"):
        _check_quantile_scheme(stats, {"state": tuple(range(16))})


@pytest.mark.parametrize("bounds", [None, {}, {"state": (-5.0, 5.0)}], ids=["none", "empty", "state_only"])
def test_the_quantile_scheme_needs_a_clip_bound_on_the_actions(bounds):
    factory = _state_history_factory(normalization_scheme="quantile", clip_normalized_bounds=bounds)

    with pytest.raises(ValueError, match=r"no bound for \['actions'\]"):
        factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False)


def test_the_quantile_scheme_needs_a_bound_for_every_action_like_key_the_statistics_bring_in():
    stats = {"state": _quantile_stats(16, -2.0, 2.0), "actions": _quantile_stats(20, -2.0, 2.0)}
    unclipped = r"no bound for \['actions', 'next_actions'\]"

    with pytest.raises(ValueError, match=unclipped):
        core.validate_quantile_scheme(
            clip_normalized_bounds={"state": (-5.0, 5.0)},
            norm_stats=stats,
            skip_norm_mask={"state": tuple(range(16))},
            action_history_steps=0,
        )


def test_the_quantile_scheme_checks_the_state_statistics_of_every_dataset():
    identity_after_skip = {"state": _quantile_stats(16, -2.0, 2.0), "actions": _quantile_stats(20, -2.0, 2.0)}
    scaled_history = {**identity_after_skip, "state_history": _quantile_stats(16, -2.0, 2.0)}

    def check(per_dataset_norm_stats):
        core.validate_quantile_scheme(
            clip_normalized_bounds=_QUANTILE_CLIP_BOUNDS,
            norm_stats=None,
            skip_norm_mask={"state": tuple(range(16))},
            action_history_steps=0,
            per_dataset_norm_stats=per_dataset_norm_stats,
        )

    check({"a": identity_after_skip, "b": identity_after_skip})
    with pytest.raises(ValueError, match=r"statistics of 'state_history' of dataset 'b' are not the identity"):
        check({"a": identity_after_skip, "b": scaled_history})


def test_the_joint_state_history_lag_rounding_enters_the_dataset_cache_key_only_when_set():
    canonical = lerobot_loader._canonical_dataset_cache_key_value

    default_key = repr(canonical(_state_history_factory()))
    snapped_key = repr(canonical(_state_history_factory(state_history_lag_rounding="nearest_frame")))

    assert "state_history_lag_rounding" not in default_key
    assert "state_history_lag_rounding" in snapped_key
    assert canonical(_state_history_factory(state_history_lag_rounding="exact")) == canonical(_state_history_factory())


def test_a_legacy_sample_passes_the_shared_repack_without_a_state_history():
    legacy = _state_history_factory().create(
        pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False
    )
    repack = legacy.repack_transforms.inputs[0]
    state = np.arange(16, dtype=np.float32)

    repacked = repack(_sample_for_repack(repack.structure, {"observation/state": state}))

    assert set(repacked) == set(repack.structure)
    np.testing.assert_array_equal(repacked["state"], state)


def test_a_umi_sample_carries_its_state_history_through_every_input_transform():
    factory = _state_history_factory()
    data_config = factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=True), load_norm_stats=False)
    data_config = dataclasses.replace(
        data_config, norm_stats={"state": _normalize.NormStats(mean=np.zeros(16), std=np.ones(16))}
    )
    repack = data_config.repack_transforms.inputs[0]
    rng = np.random.default_rng(0)
    state = rng.uniform(-1.0, 1.0, size=16).astype(np.float32)
    history = rng.uniform(-8.0, 8.0, size=(len(_UMI_LAG_SECONDS), 16)).astype(np.float32)
    sample = _sample_for_repack(
        repack.structure,
        {
            "observation/state": state,
            "observation/state_history": history,
            "observation/state_history_is_pad": np.zeros(len(_UMI_LAG_SECONDS), dtype=np.bool_),
        },
    )

    transformed = functools.reduce(
        lambda data, transform: transform(data),
        lerobot_loader._input_transforms(data_config, skip_norm_stats=False),
        sample,
    )

    assert transformed["state_history"].shape == history.shape
    np.testing.assert_allclose(transformed["state_history"], np.clip(history / (1.0 + 1e-6), -5.0, 5.0), rtol=1e-6)
    assert np.abs(transformed["state_history"]).max() == 5.0
    np.testing.assert_allclose(transformed["state"], state / (1.0 + 1e-6), rtol=1e-6)


def _joint_space_factory(*, subs_emit_reference: bool) -> joint.JointLeRobotDataConfig:
    return _state_history_factory(
        sub_datasets=tuple(
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(repo_id=name, joint_space_actions=subs_emit_reference)
            )
            for name in ("a", "b")
        ),
        use_chunk_wise_delta=True,
        chunk_delta_reference=True,
        action_space_spec=unified_spaces.YAM_JOINT_ACTION_SPEC,
    )


def test_chunk_deltas_against_a_separate_reference_need_every_sub_to_emit_one():
    with pytest.raises(ValueError, match="needs every sub to emit one"):
        _joint_space_factory(subs_emit_reference=False).create(
            pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False
        )


def test_a_joint_space_sample_takes_its_chunk_deltas_from_its_reference_and_keeps_its_state():
    data_config = _joint_space_factory(subs_emit_reference=True).create(
        pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False
    )
    repack = data_config.repack_transforms.inputs[0]
    rng = np.random.default_rng(0)
    end_effector_state = rng.uniform(-1.0, 1.0, size=16).astype(np.float32)
    measured_joints = rng.uniform(-1.0, 1.0, size=14).astype(np.float32)
    commanded_joints = rng.uniform(-1.0, 1.0, size=(4, 14)).astype(np.float32)
    sample = _sample_for_repack(
        repack.structure,
        {
            "observation/state": end_effector_state,
            "observation/chunk_delta_reference": measured_joints,
            repack.structure["actions"]: commanded_joints,
        },
    )
    (to_delta,) = [
        transform
        for transform in data_config.data_transforms.inputs
        if isinstance(transform, transforms.ChunkWiseDeltaActions)
    ]

    transformed = to_delta(repack(sample))

    joints = [*range(6), *range(7, 13)]
    np.testing.assert_allclose(transformed["actions"][:, joints], (commanded_joints - measured_joints)[:, joints])
    np.testing.assert_array_equal(transformed["actions"][:, [6, 13]], commanded_joints[:, [6, 13]])
    np.testing.assert_array_equal(transformed["state"], end_effector_state)
    assert "chunk_delta_reference" not in transformed
    assert data_config.chunk_delta_reference


def test_a_sample_without_a_state_history_has_no_pad_mask_in_the_shared_repack():
    legacy = _state_history_factory().create(
        pathlib.Path("/tmp"), _flow_expert_model_config(umi=False), load_norm_stats=False
    )

    assert "state_history_is_pad" not in legacy.repack_transforms.inputs[0].structure


def test_a_state_history_is_not_repacked_without_its_pad_key():
    with pytest.raises(ValueError, match="needs state_history_pad_key"):
        _state_history_factory()._base_repack_mapping(sub_rl_mode=True, include_state_history=True)


def test_a_sample_carries_its_state_history_pad_mask_through_every_input_transform():
    data_config = _state_history_factory().create(
        pathlib.Path("/tmp"), _flow_expert_model_config(umi=True), load_norm_stats=False
    )
    data_config = dataclasses.replace(
        data_config, norm_stats={"state": _normalize.NormStats(mean=np.zeros(16), std=np.ones(16))}
    )
    repack = data_config.repack_transforms.inputs[0]
    rng = np.random.default_rng(0)
    is_pad = np.asarray([False, True, True])
    sample = _sample_for_repack(
        repack.structure,
        {
            "observation/state": rng.uniform(-1.0, 1.0, size=16).astype(np.float32),
            "observation/state_history": rng.uniform(-8.0, 8.0, size=(len(_UMI_LAG_SECONDS), 16)).astype(np.float32),
            "observation/state_history_is_pad": is_pad,
        },
    )

    transformed = functools.reduce(
        lambda data, transform: transform(data),
        lerobot_loader._input_transforms(data_config, skip_norm_stats=False),
        sample,
    )

    assert transformed["state_history_is_pad"].dtype == np.bool_
    np.testing.assert_array_equal(transformed["state_history_is_pad"], is_pad)
    assert np.abs(transformed["state_history"]).max() == 5.0


def test_the_subs_of_a_prompt_variant_mix_get_the_lags_and_a_sub_with_its_own_store_keeps_its_stride():
    factory = _state_history_factory(
        start_stride=1,
        sub_datasets=(
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(
                    repo_id="robocoin", text_embeddings_dir="/stores/v2", dataset_names=("robocoin_a", "robocoin_b")
                ),
                prompt_variants_path="/stores/v2/prompt_variants.json",
            ),
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(
                    repo_id="abc", text_embeddings_dir="/stores/v2", dataset_names=("abc_130k",)
                ),
                prompt_variants_path="/stores/v2/prompt_variants.json",
            ),
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(
                    repo_id="other", text_embeddings_dir="/stores/other", dataset_names=("other_task",)
                ),
                start_stride=2,
            ),
        ),
    )

    data_config = factory.create(pathlib.Path("/tmp"), _flow_expert_model_config(umi=True), load_norm_stats=False)

    assert data_config.lerobot_sub_data_configs is not None
    assert [sub.start_stride for sub in data_config.lerobot_sub_data_configs] == [1, 1, 2]
    assert all(sub.state_history_lag_seconds == _UMI_LAG_SECONDS for sub in data_config.lerobot_sub_data_configs)
    sampler, lookup = _prompt_and_value_mask_transforms(data_config)
    assert isinstance(sampler, text_embedding_lookup.PromptVariantSampler)
    assert sampler.dataset_ids == frozenset({"robocoin_a", "robocoin_b", "abc_130k"})
    assert lookup.embeddings_dir == ("/stores/v2", "/stores/other")
    assert data_config.repack_transforms.inputs[0].structure["state_history"] == "observation/state_history"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"argus_step_arm_prefix_tables": frozenset({"abc"})}, "needs argus_step_tables_dir"),
        (
            {"argus_step_tables_dir": "gs://bucket/tables", "argus_step_arm_prefix_tables": frozenset({"abcd"})},
            "unknown step tables",
        ),
        ({"argus_step_caption_prompt_tables": frozenset({"agibot_beta"})}, "needs argus_step_tables_dir"),
        ({"argus_step_tables": frozenset({"hy_embodied"})}, "unknown step tables"),
        ({"flora_step_tables": frozenset({"fineart"}), "flora_step_probability": 0.8}, "must be set together"),
        ({"flora_step_tables_dir": "gs://bucket/flora", "flora_step_tables": frozenset({"fineart"})}, "set together"),
        (
            {
                "flora_step_tables_dir": "gs://bucket/flora",
                "flora_step_tables": frozenset({"not_a_step_table"}),
                "flora_step_probability": 0.8,
            },
            "unknown step tables",
        ),
        (
            {
                "flora_step_tables_dir": "gs://bucket/flora",
                "flora_step_tables": frozenset({"fineart"}),
                "flora_step_probability": 1.5,
            },
            r"must be in \[0, 1\]",
        ),
        (
            {
                "argus_step_tables_dir": "gs://bucket/tables",
                "argus_step_caption_prompt_tables": frozenset({"abc"}),
                "now_next_prompts": True,
            },
            "caption_prompt_tables must be empty",
        ),
        (
            {
                "flora_step_tables_dir": "gs://bucket/flora",
                "flora_step_tables": frozenset({"robocoin"}),
                "flora_step_probability": 1.0,
                "flora_step_returns": True,
                "mask_value_loss_on_truncation": True,
                "flora_step_goals_dir": "gs://bucket/goals",
            },
            "needs flora_step_returns and now_next_prompts",
        ),
        ({"now_prompts_without_next": True}, "needs now_next_prompts"),
    ],
    ids=[
        "arm_prefixes_without_dir",
        "unknown_table",
        "captions_without_dir",
        "argus_table_without_argus_labels",
        "flora_tables_without_dir",
        "flora_dir_without_probability",
        "unknown_flora_table",
        "flora_probability_out_of_range",
        "now_next_with_captions",
        "goals_without_now_next_prompts",
        "without_next_without_now_next_prompts",
    ],
)
def test_step_table_name_sets_need_a_tables_dir_and_known_table_names(fields, message):
    with pytest.raises(ValueError, match=message):
        joint.JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin")),),
            **fields,
        )


def test_flora_and_argus_tables_reach_the_subs_they_name():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin")),),
        argus_step_tables_dir="gs://bucket/argus",
        argus_step_tables=frozenset({"fineart"}),
        flora_step_tables_dir="gs://bucket/flora/",
        flora_step_tables=frozenset({"fineart", "robocoin"}),
        flora_step_probability=0.8,
        now_next_prompts=True,
    )

    assert factory.step_table_names() == {"fineart", "robocoin"}
    tables_by_sub = {}
    for dataset_kind in ("abc", "fineart", "robocoin"):
        sub = factory.with_step_prompting(core.DataConfig(repo_id=dataset_kind, lerobot_dataset_class=dataset_kind))
        assert sub.now_next_prompts
        tables_by_sub[dataset_kind] = (sub.argus_step_table_path, sub.flora_step_table_path, sub.flora_step_probability)
    assert tables_by_sub == {
        "abc": (None, None, 1.0),
        "fineart": ("gs://bucket/argus/fineart.npz", "gs://bucket/flora/fineart.npz", 0.8),
        "robocoin": (None, "gs://bucket/flora/robocoin.npz", 0.8),
    }


def test_the_now_next_step_rule_defaults_to_the_next_step_and_reaches_every_sub():
    def factory(**fields) -> joint.JointLeRobotDataConfig:
        return joint.JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin")),),
            flora_step_tables_dir="gs://bucket/flora",
            flora_step_tables=frozenset({"robocoin"}),
            flora_step_probability=1.0,
            **fields,
        )

    sub_data_config = core.DataConfig(repo_id="robocoin", lerobot_dataset_class="robocoin")

    assert factory(now_next_prompts=True).with_step_prompting(sub_data_config).now_next_step_rule == "toward_next_step"
    covering_only = factory(now_next_prompts=True, now_next_step_rule="covering_step_only")
    assert covering_only.with_step_prompting(sub_data_config).now_next_step_rule == "covering_step_only"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"now_next_step_rule": "covering_step_only"}, "needs now_next_prompts"),
        ({"now_next_prompts": True, "now_next_step_rule": "sometimes"}, "now_next_step_rule must be one of"),
        (
            {"now_next_prompts": True, "now_next_step_rule": "covering_step_only", "flora_step_returns": True},
            "cannot combine with now_next_step_rule",
        ),
    ],
    ids=["without_now_next_prompts", "unknown_rule", "with_flora_step_returns"],
)
def test_the_now_next_step_rule_is_validated(fields, message):
    with pytest.raises(ValueError, match=message):
        joint.JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin")),),
            flora_step_tables_dir="gs://bucket/flora",
            flora_step_tables=frozenset({"robocoin"}),
            flora_step_probability=1.0,
            mask_value_loss_on_truncation=True,
            **fields,
        )


def test_flora_step_returns_need_a_flora_step_table_for_every_sub():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin")),),
        flora_step_tables_dir="gs://bucket/flora",
        flora_step_tables=frozenset({"fineart"}),
        flora_step_probability=1.0,
        flora_step_returns=True,
        mask_value_loss_on_truncation=True,
        now_next_prompts=True,
        now_prompts_without_next=True,
        flora_step_goals_dir="gs://bucket/goals/",
    )

    fineart = factory.with_step_prompting(core.DataConfig(repo_id="fineart", lerobot_dataset_class="fineart"))
    assert fineart.flora_step_returns
    assert fineart.now_prompts_without_next
    assert fineart.flora_step_goals_path == "gs://bucket/goals/fineart.npz"
    with pytest.raises(ValueError, match="do not include 'robocoin'"):
        factory.with_step_prompting(core.DataConfig(repo_id="robocoin", lerobot_dataset_class="robocoin"))


def test_unscored_action_groups_reach_their_sub_and_forward_the_action_mask():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(
            joint.JointLeRobotSubSpec(
                factory=_DummyLeRobotFactory(repo_id="fineart"),
                unscored_action_groups=("left_gripper", "right_gripper"),
            ),
            joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin")),
        ),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    assert data_config.lerobot_sub_data_configs is not None
    assert tuple(sub.unscored_action_groups for sub in data_config.lerobot_sub_data_configs) == (
        ("left_gripper", "right_gripper"),
        (),
    )
    assert data_config.repack_transforms.inputs[0].structure["action_mask"] == "action_mask"


def test_joint_lerobot_config_omits_the_action_mask_when_every_group_is_scored():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="a")),),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    assert "action_mask" not in data_config.repack_transforms.inputs[0].structure


def test_unscored_action_groups_must_name_action_groups_of_the_joint_video_loss():
    with pytest.raises(ValueError, match="not groups of the action space"):
        joint.JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(
                joint.JointLeRobotSubSpec(
                    factory=_DummyLeRobotFactory(repo_id="fineart"), unscored_action_groups=("left_grippr",)
                ),
            ),
        )


@dataclasses.dataclass(frozen=True)
class _SingleArmFactory(_DummyLeRobotFactory):
    absent: tuple[str, ...] = ("left",)

    @override
    def absent_arms(self) -> tuple[str, ...]:
        return self.absent


def test_absent_arms_reach_their_sub_and_every_sample_carries_arm_present():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        achieved_actions=True,
        commanded_action_groups=("left_gripper", "right_gripper"),
        sub_datasets=(
            joint.JointLeRobotSubSpec(factory=_SingleArmFactory(repo_id="droid")),
            joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="robocoin")),
        ),
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    assert data_config.lerobot_sub_data_configs is not None
    assert [(sub.absent_arms, sub.emits_arm_present) for sub in data_config.lerobot_sub_data_configs] == [
        (("left",), True),
        ((), True),
    ]
    # The absent arm has nothing to command, so its gripper is not a commanded group of its sub.
    assert [sub.commanded_action_groups for sub in data_config.lerobot_sub_data_configs] == [
        ("right_gripper",),
        ("left_gripper", "right_gripper"),
    ]
    structure = data_config.repack_transforms.inputs[0].structure
    assert structure["arm_present"] == "arm_present"
    assert structure["action_mask"] == "action_mask"
    assert isinstance(data_config.model_transforms.inputs[0], transforms.ZeroAbsentArms)


@dataclasses.dataclass(frozen=True)
class _DelayedGripperFactory(_DummyLeRobotFactory):
    @override
    def commanded_action_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> float:
        return {"droid": 0.08}.get(spec.name, 0.0)


@pytest.mark.parametrize(
    ("fields", "delays"),
    [
        (
            {
                "commanded_action_delays": "measured",
                "achieved_actions": True,
                "commanded_action_groups": ("left_gripper", "right_gripper"),
            },
            [0.08, 0.0],
        ),
        ({"commanded_action_delays": "measured", "achieved_actions": True}, [0.0, 0.0]),
        ({"achieved_actions": True, "commanded_action_groups": ("left_gripper", "right_gripper")}, [None, None]),
    ],
    ids=["measured_commanded_grippers", "measured_no_commanded_groups", "built_in"],
)
def test_commanded_gripper_delays_reach_the_specs_only_when_the_grippers_are_commanded(fields, delays):
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(
            joint.JointLeRobotSubSpec(factory=_DelayedGripperFactory(repo_id="droid", dataset_names=("droid", "x"))),
        ),
        **fields,
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    assert data_config.lerobot_sub_data_configs is not None
    (sub,) = data_config.lerobot_sub_data_configs
    assert sub.lerobot_datasets is not None
    assert [spec.commanded_action_delay_s for spec in sub.lerobot_datasets] == delays


@dataclasses.dataclass(frozen=True)
class _DelayedSingleArmFactory(_DelayedGripperFactory):
    absent: tuple[str, ...] = ("left",)

    @override
    def absent_arms(self) -> tuple[str, ...]:
        return self.absent


def _measured_delay_mix(dataset_names: tuple[str, ...], commanded_action_groups: tuple[str, ...]):
    """A mix of one sub-dataset missing its left arm, whose `droid` dataset measures a gripper delay."""
    return joint.JointLeRobotDataConfig(
        repo_id="joint",
        achieved_actions=True,
        commanded_action_groups=commanded_action_groups,
        commanded_action_delays="measured",
        sub_datasets=(
            joint.JointLeRobotSubSpec(factory=_DelayedSingleArmFactory(repo_id="droid", dataset_names=dataset_names)),
        ),
    )


@pytest.mark.parametrize(
    ("dataset_names", "commanded_action_groups", "delays", "sub_groups"),
    [
        (("droid", "x"), ("left_gripper", "right_gripper"), [0.08, 0.0], ("right_gripper",)),
        (("x",), ("left_gripper",), [0.0], ()),
        (("droid", "x"), ("left_gripper",), [0.0, 0.0], ()),
    ],
    ids=["a_gripper_is_left", "no_gripper_left_and_no_delay_measured", "no_gripper_left_so_no_delay"],
)
def test_a_sub_whose_absent_arms_leave_it_no_commanded_gripper_gets_no_measured_delay(
    dataset_names, commanded_action_groups, delays, sub_groups
):
    mix = _measured_delay_mix(dataset_names, commanded_action_groups)

    data_config = mix.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    assert data_config.lerobot_sub_data_configs is not None
    (sub,) = data_config.lerobot_sub_data_configs
    assert sub.lerobot_datasets is not None
    assert sub.commanded_action_groups == sub_groups
    assert [spec.commanded_action_delay_s for spec in sub.lerobot_datasets] == delays


def test_an_unknown_commanded_action_delay_source_is_refused():
    sub_spec = joint.JointLeRobotSubSpec(factory=_DelayedGripperFactory(repo_id="droid", dataset_names=("droid",)))

    with pytest.raises(ValueError, match="commanded_action_delays must be one of"):
        joint.JointLeRobotDataConfig(repo_id="joint", sub_datasets=(sub_spec,), commanded_action_delays="measure")


def _subclasses(cls: type) -> list[type]:
    return [sub for direct in cls.__subclasses__() for sub in (direct, *_subclasses(direct))]


def test_configs_built_on_robomind2_do_not_inherit_its_gripper_delays():
    robomind2_delays = robomind2.RoboMind2LeRobotDataConfig.commanded_action_delay_seconds
    inheriting = [
        cls
        for cls in _subclasses(robomind2.RoboMind2LeRobotDataConfig)
        if cls.commanded_action_delay_seconds is robomind2_delays
    ]
    assert fineart.FineArtLeRobotDataConfig in inheriting
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="fineart/station_1", repo_id="station_1", weight=1.0)
    for cls in inheriting:
        # Built without `__init__`; the delay reads only the class's dataset kind.
        assert object.__new__(cls).commanded_action_delay_seconds(spec) == 0.0, cls.__name__


def test_mixes_without_absent_arms_carry_no_arm_present():
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint", sub_datasets=(joint.JointLeRobotSubSpec(factory=_DummyLeRobotFactory(repo_id="a")),)
    )

    data_config = factory.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    assert "arm_present" not in data_config.repack_transforms.inputs[0].structure
    assert not any(isinstance(t, transforms.ZeroAbsentArms) for t in data_config.model_transforms.inputs)


@pytest.mark.parametrize(
    ("absent", "fields", "message"),
    [
        (("left", "right"), {"achieved_actions": True}, "both arms absent"),
        (("middle",), {"achieved_actions": True}, "unknown absent arms"),
        (("left",), {}, "need achieved_actions"),
    ],
    ids=["both_arms", "unknown_arm", "without_achieved_actions"],
)
def test_absent_arms_are_validated(absent, fields, message):
    with pytest.raises(ValueError, match=message):
        joint.JointLeRobotDataConfig(
            repo_id="joint",
            sub_datasets=(joint.JointLeRobotSubSpec(factory=_SingleArmFactory(repo_id="droid", absent=absent)),),
            **fields,
        )


@dataclasses.dataclass(frozen=True)
class _DiscoveringFactory(_DummyLeRobotFactory):
    """A factory whose specs come from discovery unless explicit `datasets` are given."""

    datasets: tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...] = ()
    discovered: tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...] = ()

    def resolve_datasets(self) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
        return self.datasets or self.discovered


def test_resolved_datasets_replace_discovery_for_the_factories_they_were_written_for(tmp_path):
    discovered = (
        lerobot_rl_dataset.LeRobotDatasetSpec(
            name="a", repo_id="a", weight=1.0, root="gs://b/a", keep_episode_indices=(0, 2), row_rate_hz=60.0
        ),
    )
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(joint.JointLeRobotSubSpec(factory=_DiscoveringFactory(repo_id="a", discovered=discovered)),),
    )
    path = str(tmp_path / "resolved.json")

    joint.write_resolved_datasets(factory, path)

    assert joint.read_resolved_datasets(factory, path) == (discovered,)
    changed = dataclasses.replace(
        factory,
        sub_datasets=(joint.JointLeRobotSubSpec(factory=_DiscoveringFactory(repo_id="b", discovered=discovered)),),
    )
    with pytest.raises(ValueError, match="was resolved for another"):
        joint.read_resolved_datasets(changed, path)


def test_resolved_datasets_bind_explicit_molmo_episode_selection(tmp_path):
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="molmo_yam", repo_id="molmo_yam", root=str(tmp_path), weight=1.0, keep_episode_indices=(1, 3)
    )
    factory = MolmoYamLeRobotDataConfig(datasets=(spec,))
    mix = joint.JointLeRobotDataConfig(sub_datasets=(joint.JointLeRobotSubSpec(factory=factory),))
    path = str(tmp_path / "resolved.json")
    joint.write_resolved_datasets(mix, path)

    resolved = dataclasses.replace(mix, resolved_datasets_path=path)
    data = resolved.create(tmp_path, model_testing.joint_model_config(), load_norm_stats=False)
    (sub,) = data.lerobot_sub_data_configs
    assert sub.lerobot_datasets == (spec,)

    other = dataclasses.replace(factory, datasets=(dataclasses.replace(spec, keep_episode_indices=(1, 4)),))
    changed = dataclasses.replace(resolved, sub_datasets=(joint.JointLeRobotSubSpec(factory=other),))
    with pytest.raises(ValueError, match="was resolved for another"):
        changed.create(tmp_path, model_testing.joint_model_config(), load_norm_stats=False)


def _abc_factory_in_a_joint_mix(**fields: Any) -> joint.JointLeRobotDataConfig:
    factory = AbcLeRobotDataConfig(discover_root="gs://b/abc", **{"reads_without_episode_timing": True, **fields})
    return joint.JointLeRobotDataConfig(repo_id="joint", sub_datasets=(joint.JointLeRobotSubSpec(factory=factory),))


_ABC_WITH_CAMERA_SYNC_EXCLUSIONS = {
    "reads_without_episode_timing": False,
    "episode_timing_path": "gs://b/timing.jsonl",
    "episode_exclusions_path": "gs://b/camera_sync.json",
}


def test_the_identity_of_a_factory_is_the_hash_of_its_repr_unless_a_default_field_is_omitted():
    plain = _DiscoveringFactory(repo_id="a")
    (abc_sub,) = _abc_factory_in_a_joint_mix().sub_datasets
    (abc_with_exclusions_sub,) = _abc_factory_in_a_joint_mix(**_ABC_WITH_CAMERA_SYNC_EXCLUSIONS).sub_datasets

    assert joint._factory_identity(plain) == hashlib.sha256(repr(plain).encode()).hexdigest()
    with_exclusions_without_the_off_field = repr(abc_with_exclusions_sub.factory).replace(
        ", joint_space_actions=False", ""
    )
    assert (
        joint._factory_identity(abc_with_exclusions_sub.factory)
        == hashlib.sha256(with_exclusions_without_the_off_field.encode()).hexdigest()
    )
    assert "episode_exclusions_path=None" in repr(abc_sub.factory)
    without_the_field = (
        repr(abc_sub.factory).replace(", episode_exclusions_path=None", "").replace(", joint_space_actions=False", "")
    )
    assert "episode_exclusions_path" not in without_the_field
    assert "joint_space_actions" not in without_the_field
    assert joint._factory_identity(abc_sub.factory) == hashlib.sha256(without_the_field.encode()).hexdigest()
    assert joint._factory_identity(abc_sub.factory) != joint._factory_identity(abc_with_exclusions_sub.factory)


def test_a_resolved_datasets_file_written_before_the_exclusions_field_reads_for_a_factory_that_leaves_it_unset(
    tmp_path,
):
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="abc_130k", repo_id="abc_130k", weight=1.0, root="gs://b/abc", keep_episode_indices=(0, 2)
    )
    mix = _abc_factory_in_a_joint_mix()
    (sub,) = mix.sub_datasets
    identity_before_the_field_existed = hashlib.sha256(
        repr(sub.factory)
        .replace(", episode_exclusions_path=None", "")
        .replace(", joint_space_actions=False", "")
        .encode()
    ).hexdigest()
    snapshot = {
        "format_version": joint._RESOLVED_DATASETS_FORMAT_VERSION,
        "subs": [
            {
                "factory": "AbcLeRobotDataConfig",
                "factory_identity": identity_before_the_field_existed,
                "datasets": [dataclasses.asdict(spec)],
            }
        ],
    }
    path = tmp_path / "resolved.json"
    path.write_text(json.dumps(snapshot))

    assert joint.read_resolved_datasets(mix, str(path)) == ((spec,),)
    excluding = _abc_factory_in_a_joint_mix(**_ABC_WITH_CAMERA_SYNC_EXCLUSIONS)
    with pytest.raises(ValueError, match="was resolved for another AbcLeRobotDataConfig"):
        joint.read_resolved_datasets(excluding, str(path))


@dataclasses.dataclass(frozen=True)
class _UnsupportedIdentityMarkerFactory(_DummyLeRobotFactory):
    newer_field: int = dataclasses.field(default=0, metadata={"factory_identity": "omit_when_zero"})


@dataclasses.dataclass(frozen=True)
class _IdentityMarkerWithoutDefaultFactory(_DummyLeRobotFactory):
    newer_field: tuple[str, ...] = dataclasses.field(
        default_factory=tuple, metadata={"factory_identity": "omit_if_default"}
    )


def test_a_factory_identity_marker_must_be_supported_and_compare_against_a_plain_default():
    with pytest.raises(ValueError, match="Unsupported factory_identity marker 'omit_when_zero'"):
        joint._factory_identity(_UnsupportedIdentityMarkerFactory())
    with pytest.raises(TypeError, match="has no plain default"):
        joint._factory_identity(_IdentityMarkerWithoutDefaultFactory())


@dataclasses.dataclass(frozen=True)
class _RootDiscoveringFactory(_DummyLeRobotFactory):
    """A factory that takes either explicit `datasets` or a `discover_root` to discover them under, as
    `DiscoverableLeRobotDataConfig` does."""

    datasets: tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...] = ()
    discover_root: str | None = None

    def __post_init__(self) -> None:
        if bool(self.datasets) == (self.discover_root is not None):
            raise ValueError("Set exactly one of datasets and discover_root.")

    def resolve_datasets(self) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
        if self.datasets:
            return self.datasets
        return (
            lerobot_rl_dataset.LeRobotDatasetSpec(name="a", repo_id="a", weight=1.0, root=f"{self.discover_root}/a"),
        )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config, *, load_norm_stats: bool = True) -> core.DataConfig:
        del assets_dirs, model_config, load_norm_stats
        assert self.discover_root is None, "create discovered its specs instead of reading the resolved ones"
        return core.DataConfig(
            repo_id=self.repo_id, lerobot_dataset_class="robocoin", lerobot_datasets=self.resolve_datasets()
        )


def test_create_reads_resolved_specs_in_place_of_a_discovery_root(tmp_path):
    factory = joint.JointLeRobotDataConfig(
        repo_id="joint",
        sub_datasets=(joint.JointLeRobotSubSpec(factory=_RootDiscoveringFactory(repo_id="a", discover_root="gs://b")),),
    )
    path = str(tmp_path / "resolved.json")
    joint.write_resolved_datasets(factory, path)
    resolved = dataclasses.replace(factory, resolved_datasets_path=path)

    data_config = resolved.create(pathlib.Path("/tmp"), model_testing.joint_model_config(), load_norm_stats=False)

    assert data_config.lerobot_sub_data_configs is not None
    (sub,) = data_config.lerobot_sub_data_configs
    assert sub.lerobot_datasets == joint.read_resolved_datasets(factory, path)[0]
