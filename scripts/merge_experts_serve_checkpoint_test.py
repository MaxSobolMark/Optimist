"""Tests for scripts/merge_experts_serve_checkpoint.py."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import dataclasses
import hashlib
import json
from pathlib import Path
import re
import types

from etils import epath
from flax import nnx
import jax
import ml_dtypes
import numpy as np
import orbax.checkpoint as ocp
import pytest

from optimist.training import checkpoint_markers as _checkpoint_markers
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.pdd as _pdd
import optimist_core.normalize as _normalize
from optimist_data import data_config as _config_core

from . import merge_experts_serve_checkpoint as merge
from .release import model_package as _package

_FLOW_FIRST = merge.ExpertIndices(flow="0", value="1")
_VALUE_FIRST = merge.ExpertIndices(flow="1", value="0")


def _leaf(*shape: int, fill: float = 0.0, dtype: type = np.float32) -> dict[str, np.ndarray]:
    return {"value": np.full(shape, fill, dtype)}


def _video_critic_params() -> dict:
    """A full-depth video model: three blocks, shared embedders, and the output layers only it holds."""
    return {
        "backbone": {
            "blocks": {
                "0": {"w": _leaf(2, 3, fill=0.1)},
                "1": {"w": _leaf(2, 3, fill=0.2)},
                "2": {"w": _leaf(2, 3, fill=0.3)},
            },
            "time_embed": _leaf(4, fill=0.4),
            "proj_out": _leaf(3, fill=0.5),
        },
    }


def _experts_critic_params(*, indices: merge.ExpertIndices = _FLOW_FIRST, backbone_fill_offset: float = 0.0) -> dict:
    """The experts run: the video model's first two blocks and embedder rounded to bfloat16, and its experts."""
    video = _video_critic_params()["backbone"]
    rounded = {
        "blocks": {
            index: {"w": _leaf(2, 3, fill=video["blocks"][index]["w"]["value"][0, 0] + backbone_fill_offset)}
            for index in ("0", "1")
        },
        "time_embed": _leaf(4, fill=0.4 + backbone_fill_offset),
    }
    rounded = _to_bfloat16(rounded)
    return {
        "backbone": {
            **rounded,
            "mot_experts": {
                indices.flow: {
                    "layers": _leaf(5, fill=9.0),
                    "velocity_heads": {"0": _leaf(4, 2, fill=9.5)},
                    "proprio_encoder": _proprio_encoder(fill=1.5),
                },
                indices.value: {
                    "layers": _leaf(5, fill=7.0),
                    "readout_tokens": _leaf(1, 4, fill=8.0),
                    "proprio_encoder": _proprio_encoder(fill=2.5),
                },
            },
        },
        "value_function": {"head": {"linear": {"kernel": _leaf(4, 1, fill=6.0), "bias": _leaf(1, fill=6.5)}}},
    }


def _proprio_encoder(*, fill: float) -> dict:
    """The UMI proprio encoder every expert of a UMI run holds, inside its own subtree."""
    return {"fc1": {"kernel": _leaf(3, 2, fill=fill)}, "fc2": {"kernel": _leaf(2, 4, fill=fill)}}


def _to_bfloat16(tree: dict) -> dict:
    return {
        key: ({"value": node["value"].astype(ml_dtypes.bfloat16)} if set(node) == {"value"} else _to_bfloat16(node))
        for key, node in tree.items()
    }


def _served_shapes(indices: merge.ExpertIndices) -> merge.LeafShapes:
    return {
        ("backbone", "blocks", "0", "w", "value"): (2, 3),
        ("backbone", "blocks", "1", "w", "value"): (2, 3),
        ("backbone", "blocks", "2", "w", "value"): (2, 3),
        ("backbone", "time_embed", "value"): (4,),
        ("backbone", "proj_out", "value"): (3,),
        ("backbone", "mot_experts", indices.flow, "layers", "value"): (5,),
        ("backbone", "mot_experts", indices.flow, "velocity_heads", "0", "value"): (4, 2),
        ("backbone", "mot_experts", indices.flow, "proprio_encoder", "fc1", "kernel", "value"): (3, 2),
        ("backbone", "mot_experts", indices.flow, "proprio_encoder", "fc2", "kernel", "value"): (2, 4),
        ("backbone", "mot_experts", indices.value, "layers", "value"): (5,),
        ("backbone", "mot_experts", indices.value, "readout_tokens", "value"): (1, 4),
        ("backbone", "mot_experts", indices.value, "proprio_encoder", "fc1", "kernel", "value"): (3, 2),
        ("backbone", "mot_experts", indices.value, "proprio_encoder", "fc2", "kernel", "value"): (2, 4),
        ("value_function", "head", "linear", "kernel", "value"): (4, 1),
        ("value_function", "head", "linear", "bias", "value"): (1,),
    }


def _save_step(root: epath.Path, step: int, critic_params: dict) -> epath.Path:
    manager = ocp.CheckpointManager(
        root, item_handlers={"params": ocp.PyTreeCheckpointHandler()}, options=ocp.CheckpointManagerOptions(create=True)
    )
    manager.save(step, args=ocp.args.Composite(params=ocp.args.PyTreeSave(merge._wrap_critic_params(critic_params))))
    manager.wait_until_finished()
    manager.close()
    return root / str(step)


def _norm_stats() -> dict:
    statistic = _normalize.NormStats(
        mean=np.zeros((6, 3)), std=np.ones((6, 3)), q01=np.full((6, 3), -2.0), q99=np.full((6, 3), 2.0)
    )
    return {"state": statistic, "actions": statistic}


_ROBOT_MODEL_POSE_CONVENTION = {"gripper_pose_convention": "robot_models"}


def _merge_inputs(
    tmp_path,
    *,
    video=None,
    experts=None,
    experts_norm_stats=None,
    pose_convention=_ROBOT_MODEL_POSE_CONVENTION,
    token_position_convention=_joint_config.TOKEN_POSITION_CONVENTION,
) -> merge.Args:
    """Fake sources: the video model has only `params`, as the frozen argus copy has, the experts run has assets."""
    video_step = _save_step(epath.Path(tmp_path / "video"), 17500, video or _video_critic_params())
    experts_step = _save_step(epath.Path(tmp_path / "experts"), 37500, experts or _experts_critic_params())
    _normalize.save(experts_step / "assets" / "joint", experts_norm_stats or _norm_stats())
    if pose_convention is not None:
        _checkpoint_markers.save_pose_convention(experts_step / "assets", pose_convention)
    if token_position_convention is not None:
        _checkpoint_markers.save_token_position_convention(experts_step / "assets", token_position_convention)
    return merge.Args(
        video_params=str(video_step / "params"),
        experts_checkpoint=str(experts_step),
        serve_config="twin",
        output_dir=str(tmp_path / "merged" / "37500"),
    )


def _spec(*modulations: str):
    return types.SimpleNamespace(
        experts=tuple(types.SimpleNamespace(name=f"expert{i}", modulation=m) for i, m in enumerate(modulations))
    )


# =============================================================================
# Expert layout
# =============================================================================


def test_expert_indices_follow_the_configs_expert_order():
    assert merge.expert_indices(_spec("adaln", "clean")) == _FLOW_FIRST
    assert merge.expert_indices(_spec("clean", "adaln")) == _VALUE_FIRST


@pytest.mark.parametrize(
    ("modulations", "match"),
    [
        (("clean",), "must have a flow"),
        ((), "must have a flow"),
        (("adaln", "adaln"), "at most one flow"),
        (("clean", "clean"), "at most one value"),
    ],
)
def test_a_serve_config_needs_a_flow_expert_and_at_most_one_of_each_kind(modulations, match):
    with pytest.raises(ValueError, match=match):
        merge.expert_indices(_spec(*modulations))


def test_an_unknown_modulation_is_rejected():
    with pytest.raises(ValueError, match="unknown modulation"):
        merge.expert_indices(_spec("adaln", "film"))


def test_the_experts_must_sit_where_the_serve_configs_spec_puts_them():
    merge.check_expert_layout(_FLOW_FIRST, _experts_critic_params(indices=_FLOW_FIRST))
    merge.check_expert_layout(_VALUE_FIRST, _experts_critic_params(indices=_VALUE_FIRST))

    with pytest.raises(ValueError, match="should be the flow expert"):
        merge.check_expert_layout(_VALUE_FIRST, _experts_critic_params(indices=_FLOW_FIRST))
    one_expert = _experts_critic_params()
    del one_expert["backbone"]["mot_experts"]["1"]
    with pytest.raises(ValueError, match="holds experts"):
        merge.check_expert_layout(_FLOW_FIRST, one_expert)
    with pytest.raises(KeyError, match="mot_experts"):
        merge.check_expert_layout(_FLOW_FIRST, {"backbone": {}})


def test_the_value_head_must_be_a_column_over_the_value_experts_readout_width():
    merge.check_value_head_shapes(_experts_critic_params(), _FLOW_FIRST)

    wrong_width = _experts_critic_params()
    wrong_width["value_function"]["head"]["linear"]["kernel"] = _leaf(3, 1)
    with pytest.raises(ValueError, match="kernel"):
        merge.check_value_head_shapes(wrong_width, _FLOW_FIRST)


# =============================================================================
# Planned tree
# =============================================================================


def test_merge_takes_the_whole_video_backbone_the_experts_and_the_head_and_no_vae():
    video = {**_video_critic_params(), "vae": {"encoder": _leaf(4)}}
    experts = _experts_critic_params()

    merged = merge.merge_params(video, experts)

    assert set(merged) == {"backbone", "value_function"}
    assert set(merged["backbone"]) == {"blocks", "time_embed", "proj_out", "mot_experts"}
    assert set(merged["backbone"]["blocks"]) == {"0", "1", "2"}
    assert merged["backbone"]["mot_experts"] is experts["backbone"]["mot_experts"]
    assert merged["value_function"] is experts["value_function"]
    assert set(video["backbone"]) == {"blocks", "time_embed", "proj_out"}


def test_merge_rejects_a_video_backbone_that_already_has_experts():
    video = _video_critic_params()
    video["backbone"]["mot_experts"] = {}

    with pytest.raises(ValueError, match="refusing to overwrite"):
        merge.merge_params(video, _experts_critic_params())


def test_shared_leaves_must_exist_in_the_video_backbone_with_their_shapes():
    shared = merge.check_shared_backbone_shapes(_video_critic_params(), _experts_critic_params())
    assert set(shared) == {
        ("backbone", "blocks", "0", "w", "value"),
        ("backbone", "blocks", "1", "w", "value"),
        ("backbone", "time_embed", "value"),
    }

    wrong_shape = _video_critic_params()
    wrong_shape["backbone"]["time_embed"] = _leaf(5)
    with pytest.raises(ValueError, match=r"time_embed.*differs"):
        merge.check_shared_backbone_shapes(wrong_shape, _experts_critic_params())
    missing = _video_critic_params()
    del missing["backbone"]["time_embed"]
    with pytest.raises(KeyError, match="time_embed"):
        merge.check_shared_backbone_shapes(missing, _experts_critic_params())


def test_the_written_tree_must_cover_exactly_the_served_leaves():
    planned = merge._flatten_shapes(merge.merge_params(_video_critic_params(), _experts_critic_params()))
    merge.check_written_tree_serves(planned, _served_shapes(_FLOW_FIRST))

    with pytest.raises(ValueError, match=r"1 leaves missing \(backbone/scale_shift_table/value\)"):
        merge.check_written_tree_serves(
            planned, {**_served_shapes(_FLOW_FIRST), ("backbone", "scale_shift_table", "value"): (1,)}
        )
    without_proj_out = {path: shape for path, shape in _served_shapes(_FLOW_FIRST).items() if "proj_out" not in path}
    with pytest.raises(ValueError, match=r"1 unexpected extra leaves \(backbone/proj_out/value\)"):
        merge.check_written_tree_serves(planned, without_proj_out)
    with pytest.raises(ValueError, match="different shape"):
        merge.check_written_tree_serves(
            planned, {**_served_shapes(_FLOW_FIRST), ("backbone", "proj_out", "value"): (4,)}
        )
    with pytest.raises(ValueError, match="does not match the model"):
        merge.check_written_tree_serves(planned, _served_shapes(_VALUE_FIRST))


def test_the_written_tree_must_match_its_sources():
    planned = merge._flatten_shapes(merge.merge_params(_video_critic_params(), _experts_critic_params()))
    merge.check_written_tree_matches_sources(dict(planned), planned)

    shorter = {path: shape for path, shape in planned.items() if path != ("backbone", "proj_out", "value")}
    with pytest.raises(ValueError, match="1 planned leaves missing"):
        merge.check_written_tree_matches_sources(shorter, planned)


class _TinyServedModel(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.backbone = nnx.Linear(2, 3, rngs=rngs)
        self.vae = nnx.Linear(2, 2, rngs=rngs)


def test_served_parameter_shapes_use_the_saved_trees_paths_and_leave_out_the_vae():
    train_config = types.SimpleNamespace(
        model=types.SimpleNamespace(create=lambda rng: _TinyServedModel(nnx.Rngs(rng)))
    )

    assert merge.served_parameter_shapes(train_config) == {
        ("backbone", "kernel", "value"): (2, 3),
        ("backbone", "bias", "value"): (3,),
    }


# =============================================================================
# Shared-leaf comparison
# =============================================================================


def test_shared_leaves_equal_the_video_leaves_rounded_to_the_experts_dtype():
    path = ("backbone", "blocks", "0", "w", "value")
    video_leaf = np.asarray([0.1, 3.14159, -2.5e-3, 1.0000001], np.float32)
    experts_leaf = video_leaf.astype(ml_dtypes.bfloat16)
    assert not np.array_equal(experts_leaf.astype(np.float32), video_leaf)

    assert merge.find_changed_shared_leaves({path: video_leaf}, {path: experts_leaf}) == []
    changed = experts_leaf.copy()
    changed[1] = ml_dtypes.bfloat16(3.2)
    assert merge.find_changed_shared_leaves({path: video_leaf}, {path: changed}) == [path]
    assert merge.find_changed_shared_leaves({path: video_leaf}, {path: video_leaf.copy()}) == []
    assert merge.find_changed_shared_leaves({path: video_leaf + 1e-6}, {path: video_leaf.copy()}) == [path]


def test_a_sign_flip_of_zero_counts_as_a_change_and_equal_nan_payloads_do_not():
    path = ("backbone", "w", "value")

    assert merge.find_changed_shared_leaves({path: np.zeros(3, np.float32)}, {path: -np.zeros(3, np.float32)}) == [path]
    assert (
        merge.find_changed_shared_leaves({path: np.full(2, np.nan, np.float32)}, {path: np.full(2, np.nan, np.float32)})
        == []
    )


def test_leaf_batches_are_bounded_in_elements_but_never_split_a_leaf():
    shapes = {("a",): (10,), ("b",): (10,), ("c",): (100,), ("d",): (5,), ("e",): (5,)}

    assert merge.batch_leaf_paths(shapes, 20) == [[("a",), ("b",)], [("c",)], [("d",), ("e",)]]
    assert merge.batch_leaf_paths(shapes, 1) == [[("a",)], [("b",)], [("c",)], [("d",)], [("e",)]]
    assert merge.batch_leaf_paths({}, 20) == []


# =============================================================================
# End to end on small trees
# =============================================================================


def test_merging_writes_the_video_backbone_the_experts_the_head_and_the_experts_assets(tmp_path, monkeypatch):
    # A tiny element budget forces the shared leaves through several comparison batches.
    monkeypatch.setattr(merge, "_MAX_ELEMENTS_PER_BATCH", 8)
    args = _merge_inputs(tmp_path)
    output_dir = epath.Path(args.output_dir)

    merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)

    restored = ocp.PyTreeCheckpointer().restore(output_dir / "params")
    critic_params = restored["params"]["critic"]["params"]
    assert set(critic_params) == {"backbone", "value_function"}
    backbone = critic_params["backbone"]
    for index, fill in (("0", 0.1), ("1", 0.2), ("2", 0.3)):
        assert backbone["blocks"][index]["w"]["value"].dtype == np.float32
        np.testing.assert_array_equal(backbone["blocks"][index]["w"]["value"], np.full((2, 3), fill, np.float32))
    np.testing.assert_array_equal(backbone["proj_out"]["value"], np.full(3, 0.5, np.float32))
    np.testing.assert_array_equal(backbone["mot_experts"]["0"]["layers"]["value"], np.full(5, 9.0))
    np.testing.assert_array_equal(backbone["mot_experts"]["1"]["readout_tokens"]["value"], np.full((1, 4), 8.0))
    for index, fill in (("0", 1.5), ("1", 2.5)):
        encoder = backbone["mot_experts"][index]["proprio_encoder"]
        np.testing.assert_array_equal(encoder["fc1"]["kernel"]["value"], np.full((3, 2), fill))
        np.testing.assert_array_equal(encoder["fc2"]["kernel"]["value"], np.full((2, 4), fill))
    np.testing.assert_array_equal(
        critic_params["value_function"]["head"]["linear"]["kernel"]["value"], np.full((4, 1), 6.0)
    )
    assert _normalize.load(output_dir / "assets" / "joint")["actions"].mean.shape == (6, 3)
    assert _checkpoint_markers.load_pose_convention(output_dir / "assets") == _ROBOT_MODEL_POSE_CONVENTION
    assert not (epath.Path(args.video_params).parent / "assets").exists()
    committed = ocp.CheckpointManager(
        output_dir.parent,
        item_handlers={"params": ocp.PyTreeCheckpointHandler()},
        options=ocp.CheckpointManagerOptions(create=False),
    )
    try:
        assert list(committed.all_steps()) == [37500]
    finally:
        committed.close()


def test_experts_stored_in_the_other_order_merge_at_their_own_indices(tmp_path):
    args = _merge_inputs(tmp_path, experts=_experts_critic_params(indices=_VALUE_FIRST))

    merge.merge_checkpoints(args, _VALUE_FIRST, _served_shapes(_VALUE_FIRST), umi_proprio=None)

    experts = ocp.PyTreeCheckpointer().restore(epath.Path(args.output_dir) / "params")["params"]["critic"]["params"][
        "backbone"
    ]["mot_experts"]
    assert "velocity_heads" in experts["1"]
    assert "readout_tokens" in experts["0"]


def test_every_changed_shared_leaf_is_listed_and_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(merge, "_MAX_ELEMENTS_PER_BATCH", 8)
    args = _merge_inputs(tmp_path, experts=_experts_critic_params(backbone_fill_offset=0.05))
    output_dir = epath.Path(args.output_dir)

    with pytest.raises(ValueError, match=r"differs from the video model's in 3 of 3 shared leaves") as error:
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    for leaf in ("blocks/0/w/value", "blocks/1/w/value", "time_embed/value"):
        assert leaf in str(error.value)
    assert not output_dir.parent.exists()


def test_a_merge_that_would_miss_a_served_leaf_fails_before_anything_is_written(tmp_path):
    args = _merge_inputs(tmp_path)
    served = {**_served_shapes(_FLOW_FIRST), ("backbone", "scale_shift_table", "value"): (1,)}

    with pytest.raises(ValueError, match="scale_shift_table"):
        merge.merge_checkpoints(args, _FLOW_FIRST, served, umi_proprio=None)
    assert not epath.Path(args.output_dir).parent.exists()


def test_experts_in_the_wrong_order_are_rejected_before_anything_is_written(tmp_path):
    args = _merge_inputs(tmp_path)

    with pytest.raises(ValueError, match="should be the flow expert"):
        merge.merge_checkpoints(args, _VALUE_FIRST, _served_shapes(_VALUE_FIRST), umi_proprio=None)
    assert not epath.Path(args.output_dir).parent.exists()


def test_the_output_must_be_a_new_integer_step_and_the_experts_must_ship_assets(tmp_path):
    args = _merge_inputs(tmp_path)
    existing = tmp_path / "merged" / "37500"
    existing.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    existing.rmdir()

    with pytest.raises(ValueError, match="integer step"):
        merge.merge_checkpoints(
            merge.Args(**{**vars(args), "output_dir": str(tmp_path / "merged" / "latest")}),
            _FLOW_FIRST,
            _served_shapes(_FLOW_FIRST),
            umi_proprio=None,
        )

    without_assets = _merge_inputs(tmp_path / "without_assets")
    (epath.Path(without_assets.experts_checkpoint) / "assets").rmtree()
    with pytest.raises(FileNotFoundError, match="joint"):
        merge.merge_checkpoints(without_assets, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)


# =============================================================================
# Pose convention marker
# =============================================================================


def test_the_experts_pose_convention_marker_is_carried_into_the_output(tmp_path):
    args = _merge_inputs(tmp_path, pose_convention={"gripper_pose_convention": "robot_models"})

    merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)

    marker = json.loads((epath.Path(args.output_dir) / "assets" / "pose_convention.json").read_text())
    assert marker == {"gripper_pose_convention": "robot_models"}


def test_experts_without_the_robot_model_marker_are_rejected_before_anything_is_written(tmp_path):
    missing = _merge_inputs(tmp_path / "missing", pose_convention=None)
    with pytest.raises(FileNotFoundError, match=r"pose_convention\.json"):
        merge.merge_checkpoints(missing, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    assert not epath.Path(missing.output_dir).parent.exists()

    legacy = _merge_inputs(tmp_path / "legacy", pose_convention={"gripper_pose_convention": "fitted"})
    with pytest.raises(ValueError, match="not the robot models"):
        merge.merge_checkpoints(legacy, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    assert not epath.Path(legacy.output_dir).parent.exists()


# =============================================================================
# Token position convention marker
# =============================================================================


def test_the_experts_token_position_marker_is_carried_into_the_output(tmp_path):
    args = _merge_inputs(tmp_path)

    merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)

    recorded = _checkpoint_markers.load_token_position_convention(epath.Path(args.output_dir) / "assets")
    assert recorded == _joint_config.TOKEN_POSITION_CONVENTION


def test_an_attested_token_position_convention_is_carried_into_the_output_with_its_basis(tmp_path):
    args = _merge_inputs(tmp_path, token_position_convention=None)
    with pytest.raises(ValueError, match="attest_token_position_convention"):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    _checkpoint_markers.attest_token_position_convention(
        epath.Path(args.experts_checkpoint),
        _joint_config.TOKEN_POSITION_CONVENTION,
        attestation="trained at commit 50475582",
    )

    merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)

    output_assets = epath.Path(args.output_dir) / "assets"
    assert _checkpoint_markers.load_token_position_convention(output_assets) == _joint_config.TOKEN_POSITION_CONVENTION
    attestation = json.loads(
        (output_assets / _checkpoint_markers.TOKEN_POSITION_CONVENTION_ATTESTATION_FILENAME).read_text()
    )
    assert attestation["attestation"] == "trained at commit 50475582"


@pytest.mark.parametrize("recorded", [None, _joint_config.LEGACY_TOKEN_POSITION_CONVENTION])
def test_experts_of_another_token_position_convention_are_rejected_before_anything_is_written(tmp_path, recorded):
    args = _merge_inputs(tmp_path, token_position_convention=recorded)

    with pytest.raises(ValueError, match="token position convention"):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    assert not epath.Path(args.output_dir).parent.exists()


def _attested(
    args: merge.Args, attestation: str | None = "compared unified_state_action_spaces at both trees"
) -> merge.Args:
    return dataclasses.replace(args, attest_pose_convention="robot_models", attestation=attestation)


def test_an_attested_experts_checkpoint_without_a_marker_merges_with_the_marker_and_its_provenance(tmp_path):
    args = _attested(_merge_inputs(tmp_path, pose_convention=None))

    merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)

    assets = epath.Path(args.output_dir) / "assets"
    assert _checkpoint_markers.load_pose_convention(assets) == _ROBOT_MODEL_POSE_CONVENTION
    record = json.loads((assets / merge.POSE_CONVENTION_ATTESTATION_FILENAME).read_text())
    assert record == {
        "attested_convention": "robot_models",
        "attestation": "compared unified_state_action_spaces at both trees",
        "experts_checkpoint": args.experts_checkpoint,
        "video_params": args.video_params,
    }


def test_the_attested_output_passes_the_serving_gate_that_refuses_a_checkpoint_without_a_marker(tmp_path):
    from optimist.policies import policy_config

    args = _attested(_merge_inputs(tmp_path, pose_convention=None))
    merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    config = types.SimpleNamespace(data=types.SimpleNamespace(), name="twin")
    data_config = types.SimpleNamespace(unified_state_mapping=object(), unified_action_space_mapping=None)

    policy_config.require_robot_model_gripper_poses(config, data_config, epath.Path(args.output_dir))


def test_an_experts_marker_the_trainer_wrote_is_never_replaced_by_an_attestation(tmp_path):
    args = _attested(_merge_inputs(tmp_path, pose_convention={"gripper_pose_convention": "fitted"}))

    with pytest.raises(ValueError, match="does not replace a marker the trainer wrote"):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    assert not epath.Path(args.output_dir).parent.exists()


@pytest.mark.parametrize("attestation", [None, "", "   "])
def test_the_convention_to_attest_needs_the_text_saying_why_it_holds(tmp_path, attestation):
    args = _attested(_merge_inputs(tmp_path, pose_convention=None), attestation)

    with pytest.raises(ValueError, match="needs --attestation"):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    assert not epath.Path(args.output_dir).parent.exists()


def test_an_attestation_text_without_the_convention_it_vouches_for_is_refused(tmp_path):
    args = dataclasses.replace(_merge_inputs(tmp_path), attestation="trust me")

    with pytest.raises(ValueError, match="pass both or neither"):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    assert not epath.Path(args.output_dir).parent.exists()


def test_without_the_flags_a_marker_is_still_required(tmp_path):
    args = _merge_inputs(tmp_path, pose_convention=None)

    with pytest.raises(FileNotFoundError, match=r"pose_convention\.json"):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)


# =============================================================================
# UMI proprio statistics
# =============================================================================

_UMI_LAGS = (0.1, 0.2)
_UMI_LAYOUT = _joint_config.StateHistoryLayout("legacy_by_lag", _UMI_LAGS)
_STATISTICS_FILENAME = "expert_proprio_stats.json"


def _raw_norm_stats(*, state_mean: float = 0.0) -> dict:
    """What `compute_norm_stats.py` writes: absolute actions beside the chunk-delta ones."""

    def stats(mean: float) -> _normalize.NormStats:
        return _normalize.NormStats(
            mean=np.full(4, mean), std=np.ones(4), q01=np.full(4, mean - 2.0), q99=np.full(4, mean + 2.0)
        )

    return {"state": stats(state_mean), "actions": stats(1.0), "actions_chunk_delta": stats(3.0)}


def _checkpoint_norm_stats(raw: dict) -> dict:
    """What a training run saves into its checkpoint: the raw statistics after the chunk-delta remap."""
    return _config_core.remap_chunk_delta_norm_stats(raw, source_description="test")


def _write_umi_statistics(path, *, norm_stats_path: str, lag_seconds=_UMI_LAGS) -> None:
    feature_dim = _joint_config.EXPERT_UMI_PROPRIO_CURRENT_DIM + _joint_config.EXPERT_UMI_PROPRIO_PER_LAG_DIM * len(
        lag_seconds
    )
    _umi_proprio.write_expert_umi_proprio_statistics(
        str(path),
        norm_stats=_normalize.NormStats(
            mean=np.zeros(feature_dim),
            std=np.ones(feature_dim),
            q01=np.full(feature_dim, -1.0),
            q99=np.ones(feature_dim),
        ),
        layout=_joint_config.StateHistoryLayout("legacy_by_lag", tuple(lag_seconds)),
        samples_per_source={(0,): 10},
        catalog_id="catalog",
        norm_stats_path=norm_stats_path,
    )


def _umi_inputs(
    tmp_path,
    *,
    experts_norm_stats=None,
    source_norm_stats=None,
    recorded_norm_stats_path=None,
    video=None,
    experts=None,
) -> tuple[merge.Args, merge.UmiProprioStats]:
    """Sources for a UMI serve config: the statistics file sits beside the `joint/` norm stats it was computed with."""
    source_norm_stats = source_norm_stats or _raw_norm_stats()
    args = _merge_inputs(
        tmp_path,
        video=video,
        experts=experts,
        experts_norm_stats=experts_norm_stats or _checkpoint_norm_stats(source_norm_stats),
    )
    statistics_dir = tmp_path / "norm_stats"
    _normalize.save(statistics_dir / "joint", source_norm_stats)
    statistics_path = statistics_dir / _STATISTICS_FILENAME
    _write_umi_statistics(
        statistics_path, norm_stats_path=recorded_norm_stats_path or str(statistics_dir / "joint" / "norm_stats.json")
    )
    args = dataclasses.replace(
        args,
        expert_proprio_stats=str(statistics_path),
        expert_proprio_stats_sha256=hashlib.sha256(statistics_path.read_bytes()).hexdigest(),
    )
    destination = epath.Path(args.output_dir) / "assets" / _STATISTICS_FILENAME
    return args, merge.UmiProprioStats(destination=str(destination), layout=_UMI_LAYOUT)


def _assert_rejected_before_anything_is_written(args, umi_proprio, error_type, match) -> None:
    with pytest.raises(error_type, match=match):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=umi_proprio)
    assert not epath.Path(args.output_dir).parent.exists()


def test_umi_statistics_are_copied_byte_for_byte_beside_the_norm_stats(tmp_path):
    args, umi_proprio = _umi_inputs(tmp_path)

    merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=umi_proprio)

    copied = epath.Path(umi_proprio.destination)
    assert copied.read_bytes() == epath.Path(args.expert_proprio_stats).read_bytes()
    assert copied.parent == epath.Path(args.output_dir) / "assets"
    assert (epath.Path(args.output_dir) / "assets" / "joint" / "norm_stats.json").exists()
    assert (
        _checkpoint_markers.load_pose_convention(epath.Path(args.output_dir) / "assets") == _ROBOT_MODEL_POSE_CONVENTION
    )


def test_umi_statistics_match_experts_whose_norm_stats_need_no_chunk_delta_remap(tmp_path):
    plain = {"state": _raw_norm_stats()["state"], "actions": _raw_norm_stats()["actions"]}
    args, umi_proprio = _umi_inputs(tmp_path, experts_norm_stats=plain, source_norm_stats=plain)

    merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=umi_proprio)

    assert epath.Path(umi_proprio.destination).exists()


def test_umi_statistics_are_refused_for_a_serve_config_whose_experts_read_none(tmp_path):
    args, _ = _umi_inputs(tmp_path)

    _assert_rejected_before_anything_is_written(args, None, ValueError, "apply only to a serve config")
    only_digest = dataclasses.replace(args, expert_proprio_stats=None)
    _assert_rejected_before_anything_is_written(only_digest, None, ValueError, "apply only to a serve config")
    only_flag = dataclasses.replace(
        args, expert_proprio_stats=None, expert_proprio_stats_sha256=None, expert_proprio_stats_from_other_run=True
    )
    _assert_rejected_before_anything_is_written(only_flag, None, ValueError, "apply only to a serve config")


def test_a_umi_serve_config_needs_both_the_statistics_and_their_digest(tmp_path):
    args, umi_proprio = _umi_inputs(tmp_path)

    for missing in ("expert_proprio_stats", "expert_proprio_stats_sha256"):
        incomplete = dataclasses.replace(args, **{missing: None})
        _assert_rejected_before_anything_is_written(incomplete, umi_proprio, ValueError, "are both required")


def test_the_statistics_must_have_the_expected_full_digest(tmp_path):
    args, umi_proprio = _umi_inputs(tmp_path)

    other_digest = hashlib.sha256(b"an earlier calibration").hexdigest()
    _assert_rejected_before_anything_is_written(
        dataclasses.replace(args, expert_proprio_stats_sha256=other_digest), umi_proprio, ValueError, "not the expected"
    )
    _assert_rejected_before_anything_is_written(
        dataclasses.replace(args, expert_proprio_stats_sha256=args.expert_proprio_stats_sha256[:8]),
        umi_proprio,
        ValueError,
        "64-digit",
    )
    upper = dataclasses.replace(args, expert_proprio_stats_sha256=args.expert_proprio_stats_sha256.upper())
    merge.merge_checkpoints(upper, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=umi_proprio)


def test_the_statistics_must_hold_the_lags_the_experts_read(tmp_path):
    args, umi_proprio = _umi_inputs(tmp_path)

    _assert_rejected_before_anything_is_written(
        args,
        dataclasses.replace(umi_proprio, layout=_joint_config.StateHistoryLayout("legacy_by_lag", (0.1, 0.3))),
        ValueError,
        "lag_seconds",
    )


def test_the_statistics_are_validated_from_the_verified_bytes_not_a_cached_read_of_their_path(tmp_path, monkeypatch):
    args, umi_proprio = _umi_inputs(tmp_path, recorded_norm_stats_path=str(tmp_path / "elsewhere" / "norm_stats.json"))
    cached_copy = dataclasses.replace(
        _umi_proprio.load_expert_umi_proprio_statistics(args.expert_proprio_stats, layout=_UMI_LAYOUT),
        norm_stats_path=str(tmp_path / "norm_stats" / "joint" / "norm_stats.json"),
    )
    monkeypatch.setitem(
        _umi_proprio._EXPERT_UMI_PROPRIO_STATISTICS_CACHE,
        (args.expert_proprio_stats, "legacy_by_lag", _UMI_LAYOUT.row_lags),
        cached_copy,
    )

    _assert_rejected_before_anything_is_written(args, umi_proprio, ValueError, "was the file moved")


def test_statistics_the_loader_rejects_are_reported_under_their_own_path(tmp_path):
    args, umi_proprio = _umi_inputs(tmp_path)
    payload = json.loads(epath.Path(args.expert_proprio_stats).read_text())
    payload["version"] += 1
    epath.Path(args.expert_proprio_stats).write_text(json.dumps(payload))
    edited = dataclasses.replace(
        args, expert_proprio_stats_sha256=hashlib.sha256(epath.Path(args.expert_proprio_stats).read_bytes()).hexdigest()
    )

    _assert_rejected_before_anything_is_written(
        edited, umi_proprio, ValueError, f"{re.escape(args.expert_proprio_stats)} are invalid.*version"
    )


def test_the_scaling_path_must_be_in_the_outputs_assets(tmp_path):
    args, umi_proprio = _umi_inputs(tmp_path)

    elsewhere = dataclasses.replace(umi_proprio, destination=str(tmp_path / "elsewhere" / _STATISTICS_FILENAME))
    _assert_rejected_before_anything_is_written(args, elsewhere, ValueError, "not directly under the output's assets")
    nested = dataclasses.replace(
        umi_proprio, destination=str(epath.Path(args.output_dir) / "assets" / "joint" / _STATISTICS_FILENAME)
    )
    _assert_rejected_before_anything_is_written(args, nested, ValueError, "not directly under the output's assets")


def test_a_relative_output_dir_and_scaling_path_are_taken_from_the_working_directory(tmp_path, monkeypatch):
    args, umi_proprio = _umi_inputs(tmp_path)
    monkeypatch.chdir(tmp_path)
    relative_output = os.path.relpath(args.output_dir, tmp_path)
    relative = dataclasses.replace(args, output_dir=relative_output)
    relative_proprio = dataclasses.replace(umi_proprio, destination=f"{relative_output}/assets/{_STATISTICS_FILENAME}")

    merge.merge_checkpoints(relative, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=relative_proprio)

    assert (epath.Path(args.output_dir) / "params").exists()
    assert epath.Path(umi_proprio.destination).read_bytes() == epath.Path(args.expert_proprio_stats).read_bytes()


def test_statistics_moved_away_from_their_norm_stats_are_rejected(tmp_path):
    args, umi_proprio = _umi_inputs(tmp_path, recorded_norm_stats_path=str(tmp_path / "elsewhere" / "norm_stats.json"))

    _assert_rejected_before_anything_is_written(args, umi_proprio, ValueError, "was the file moved")


def test_statistics_computed_under_other_state_norm_stats_than_the_experts_are_rejected(tmp_path):
    experts_norm_stats = _checkpoint_norm_stats(_raw_norm_stats(state_mean=0.0))
    args, umi_proprio = _umi_inputs(
        tmp_path, experts_norm_stats=experts_norm_stats, source_norm_stats=_raw_norm_stats(state_mean=0.5)
    )

    _assert_rejected_before_anything_is_written(args, umi_proprio, ValueError, r"state/mean.*state/q01")


def _other_run_action_norm_stats(raw: dict) -> dict:
    """`raw`'s checkpoint statistics with another run's actions: the state kept, the actions of other data."""
    kept = _checkpoint_norm_stats(raw)
    return {**kept, "actions": dataclasses.replace(kept["actions"], mean=kept["actions"].mean + 1.0)}


def test_statistics_from_another_run_match_experts_that_kept_only_its_state_statistics(tmp_path):
    source_norm_stats = _raw_norm_stats()
    args, umi_proprio = _umi_inputs(
        tmp_path,
        experts_norm_stats=_other_run_action_norm_stats(source_norm_stats),
        source_norm_stats=source_norm_stats,
    )

    _assert_rejected_before_anything_is_written(args, umi_proprio, ValueError, "actions/mean")
    borrowed = dataclasses.replace(args, expert_proprio_stats_from_other_run=True)
    merge.merge_checkpoints(borrowed, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=umi_proprio)

    assert epath.Path(umi_proprio.destination).read_bytes() == epath.Path(args.expert_proprio_stats).read_bytes()


def test_statistics_from_another_run_are_still_refused_under_other_state_statistics(tmp_path):
    args, umi_proprio = _umi_inputs(
        tmp_path,
        experts_norm_stats=_other_run_action_norm_stats(_raw_norm_stats(state_mean=0.0)),
        source_norm_stats=_raw_norm_stats(state_mean=0.5),
    )

    borrowed = dataclasses.replace(args, expert_proprio_stats_from_other_run=True)
    _assert_rejected_before_anything_is_written(borrowed, umi_proprio, ValueError, r"state/mean")


def test_experts_norm_stats_with_an_explicit_state_history_entry_are_rejected(tmp_path):
    experts_norm_stats = {**_checkpoint_norm_stats(_raw_norm_stats()), "state_history": _raw_norm_stats()["state"]}
    args, umi_proprio = _umi_inputs(tmp_path, experts_norm_stats=experts_norm_stats)

    _assert_rejected_before_anything_is_written(args, umi_proprio, ValueError, "state_history")


def test_differing_norm_stats_are_listed_by_key_and_field():
    first = _raw_norm_stats()
    second = {**first, "state": dataclasses.replace(first["state"], std=np.full(4, 2.0)), "extra": first["state"]}

    assert merge.find_differing_norm_stats(first, first) == []
    assert merge.find_differing_norm_stats(first, second) == ["extra (in only one)", "state/std"]


def test_main_reads_the_expert_indices_from_the_serve_configs_spec(tmp_path, monkeypatch):
    serve_config = types.SimpleNamespace(
        model=types.SimpleNamespace(
            mot_config=_spec("clean", "adaln"),
            value_function_config=object(),
            expert_history=_joint_config.ExpertHistoryConfig(),
            pdd=None,
        )
    )
    monkeypatch.setattr(merge._config, "get_config", lambda name: serve_config)
    monkeypatch.setattr(merge, "served_parameter_shapes", lambda config: _served_shapes(_VALUE_FIRST))
    args = _merge_inputs(tmp_path, experts=_experts_critic_params(indices=_VALUE_FIRST))

    merge.main(args)

    experts = ocp.PyTreeCheckpointer().restore(epath.Path(args.output_dir) / "params")["params"]["critic"]["params"][
        "backbone"
    ]["mot_experts"]
    assert "readout_tokens" in experts["0"]


def test_main_requires_a_value_head_in_the_serve_config(tmp_path, monkeypatch):
    serve_config = types.SimpleNamespace(
        model=types.SimpleNamespace(
            mot_config=_spec("adaln", "clean"),
            value_function_config=None,
            expert_history=_joint_config.ExpertHistoryConfig(),
            pdd=None,
        )
    )
    monkeypatch.setattr(merge._config, "get_config", lambda name: serve_config)
    args = _merge_inputs(tmp_path)

    with pytest.raises(ValueError, match="no value head"):
        merge.main(args)


# =============================================================================
# Experts with a flow expert alone
# =============================================================================

_FLOW_ONLY = merge.ExpertIndices(flow="0", value=None)


def _prefix_embed(*, fill: float) -> dict:
    return {"fc1": {"kernel": _leaf(3, 2, fill=fill)}, "fc2": {"kernel": _leaf(2, 4, fill=fill)}}


def _flow_only_experts_critic_params() -> dict:
    """A flow expert reading its proprio as prefix tokens: no vector encoder, no value expert and no value head."""
    params = _experts_critic_params()
    params["backbone"]["mot_experts"] = {
        "0": {
            "layers": _leaf(5, fill=9.0),
            "velocity_heads": {"0": _leaf(4, 2, fill=9.5)},
            "proprio_prefix_current_embed": _prefix_embed(fill=3.5),
            "proprio_prefix_lag_embed": _prefix_embed(fill=4.5),
        }
    }
    del params["value_function"]
    return params


def _flow_only_served_shapes() -> merge.LeafShapes:
    shared = {
        path: shape
        for path, shape in _served_shapes(_FLOW_FIRST).items()
        if path[:2] != ("backbone", "mot_experts") and path[0] != "value_function"
    }
    flow = {
        ("backbone", "mot_experts", "0", "layers", "value"): (5,),
        ("backbone", "mot_experts", "0", "velocity_heads", "0", "value"): (4, 2),
    }
    for embed in ("proprio_prefix_current_embed", "proprio_prefix_lag_embed"):
        flow[("backbone", "mot_experts", "0", embed, "fc1", "kernel", "value")] = (3, 2)
        flow[("backbone", "mot_experts", "0", embed, "fc2", "kernel", "value")] = (2, 4)
    return {**shared, **flow}


def test_a_flow_only_spec_has_no_value_expert():
    assert merge.expert_indices(_spec("adaln")) == _FLOW_ONLY


def test_a_flow_only_checkpoint_holds_one_flow_expert_and_no_head():
    experts = _flow_only_experts_critic_params()
    merge.check_expert_layout(_FLOW_ONLY, experts)
    merge.check_value_head_shapes(experts, _FLOW_ONLY)

    with pytest.raises(ValueError, match="holds experts"):
        merge.check_expert_layout(_FLOW_ONLY, _experts_critic_params())
    value_expert_in_the_flow_slot = _flow_only_experts_critic_params()
    value_expert_in_the_flow_slot["backbone"]["mot_experts"]["0"] = {"layers": _leaf(5), "readout_tokens": _leaf(1, 4)}
    with pytest.raises(ValueError, match="should be the flow expert"):
        merge.check_expert_layout(_FLOW_ONLY, value_expert_in_the_flow_slot)
    with pytest.raises(ValueError, match="no value expert"):
        merge.check_value_head_shapes(_experts_critic_params(), _FLOW_ONLY)


def test_merging_a_flow_only_checkpoint_carries_the_prefix_embeddings_and_writes_no_head(tmp_path):
    args = _merge_inputs(tmp_path, experts=_flow_only_experts_critic_params())
    output_dir = epath.Path(args.output_dir)

    merge.merge_checkpoints(args, _FLOW_ONLY, _flow_only_served_shapes(), umi_proprio=None)

    critic_params = ocp.PyTreeCheckpointer().restore(output_dir / "params")["params"]["critic"]["params"]
    assert set(critic_params) == {"backbone"}
    flow_expert = critic_params["backbone"]["mot_experts"]
    assert set(flow_expert) == {"0"}
    assert set(flow_expert["0"]) == {
        "layers",
        "velocity_heads",
        "proprio_prefix_current_embed",
        "proprio_prefix_lag_embed",
    }
    for embed, fill in (("proprio_prefix_current_embed", 3.5), ("proprio_prefix_lag_embed", 4.5)):
        np.testing.assert_array_equal(flow_expert["0"][embed]["fc1"]["kernel"]["value"], np.full((3, 2), fill))
        np.testing.assert_array_equal(flow_expert["0"][embed]["fc2"]["kernel"]["value"], np.full((2, 4), fill))
    np.testing.assert_array_equal(critic_params["backbone"]["proj_out"]["value"], np.full(3, 0.5, np.float32))
    assert _normalize.load(output_dir / "assets" / "joint")["actions"].mean.shape == (6, 3)


def test_a_flow_only_merge_still_requires_the_serve_config_to_cover_the_prefix_embeddings(tmp_path):
    args = _merge_inputs(tmp_path, experts=_flow_only_experts_critic_params())
    vector_encoder = ("backbone", "mot_experts", "0", "proprio_encoder", "fc1", "kernel", "value")
    served = {**_flow_only_served_shapes(), vector_encoder: (3, 2)}

    with pytest.raises(ValueError, match="proprio_encoder"):
        merge.merge_checkpoints(args, _FLOW_ONLY, served, umi_proprio=None)
    assert not epath.Path(args.output_dir).parent.exists()


def _flow_only_serve_config(*, value_function_config) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        model=types.SimpleNamespace(
            mot_config=_spec("adaln"),
            value_function_config=value_function_config,
            expert_history=_joint_config.ExpertHistoryConfig(),
            pdd=None,
        )
    )


def test_main_merges_a_flow_only_serve_config(tmp_path, monkeypatch):
    monkeypatch.setattr(merge._config, "get_config", lambda name: _flow_only_serve_config(value_function_config=None))
    monkeypatch.setattr(merge, "served_parameter_shapes", lambda config: _flow_only_served_shapes())
    args = _merge_inputs(tmp_path, experts=_flow_only_experts_critic_params())

    merge.main(args)

    critic_params = ocp.PyTreeCheckpointer().restore(epath.Path(args.output_dir) / "params")["params"]["critic"][
        "params"
    ]
    assert set(critic_params) == {"backbone"}


def test_main_refuses_a_value_head_without_a_value_expert(tmp_path, monkeypatch):
    monkeypatch.setattr(
        merge._config, "get_config", lambda name: _flow_only_serve_config(value_function_config=object())
    )
    args = _merge_inputs(tmp_path, experts=_flow_only_experts_critic_params())

    with pytest.raises(ValueError, match="value head but no value expert"):
        merge.main(args)


# =============================================================================
# A serve config that samples video with distilled PDD heads
# =============================================================================


def _pdd_heads(*, fill: float) -> dict:
    return {"kernel": _leaf(4, 3, 2, fill=fill), "bias": _leaf(4, 2, fill=fill)}


def _video_critic_params_with_pdd_heads() -> dict:
    """A PDD student: the video model's backbone and the heads that sit beside it."""
    return {**_video_critic_params(), "pdd_heads": _pdd_heads(fill=0.6)}


def _use_package(args, tmp_path, monkeypatch, model):
    package = tmp_path / model
    (package / "policy").mkdir(parents=True)
    Path(args.video_params).parent.rename(package / "policy/99999")

    def verify(root):
        assert root == package.resolve()
        return _package.Manifest(model=model, files={})

    monkeypatch.setattr(_package, "verify_package", verify)
    return dataclasses.replace(args, video_params=None, package=package)


@pytest.mark.parametrize("model", ["Optimist-Base", "Optimist"])
def test_package_merge_replaces_only_the_action_expert_and_uses_training_statistics(tmp_path, monkeypatch, model):
    video = _video_critic_params()
    incumbent = _flow_only_experts_critic_params()["backbone"]["mot_experts"]
    incumbent["0"]["layers"] = _leaf(5, fill=-9.0)
    video["backbone"]["mot_experts"] = incumbent
    experts = _flow_only_experts_critic_params()
    served = _flow_only_served_shapes()
    if model == "Optimist":
        video["pdd_heads"] = _pdd_heads(fill=0.6)
        experts["pdd_heads"] = _to_bfloat16(video["pdd_heads"])
        served.update(merge._flatten_shapes({"pdd_heads": video["pdd_heads"]}))
    args, umi = _umi_inputs(tmp_path, video=video, experts=experts)
    args = _use_package(args, tmp_path, monkeypatch, model)

    def get_config(name, *, transform_before_validation):
        paths = transform_before_validation({"stats": f"assets/{name}/stats.json", "metadata": "assets/metadata.json"})
        assert paths["metadata"] == "/ltx/metadata.json"
        config = _flow_only_serve_config(value_function_config=None)
        config.model.expert_history = types.SimpleNamespace(
            state=types.SimpleNamespace(scaling_path=paths["stats"], layout=umi.layout)
        )
        if model == "Optimist":
            config.model.pdd = types.SimpleNamespace(distill=False)
        return config

    monkeypatch.setattr(merge._config, "get_config", get_config)
    monkeypatch.setattr(merge, "served_parameter_shapes", lambda config: served)
    merge.main(
        dataclasses.replace(args, path_replacements=(f"assets/twin/stats.json={umi.destination}", "assets=/ltx"))
    )

    assert Path(umi.destination).read_bytes() == Path(args.expert_proprio_stats).read_bytes()
    saved = ocp.PyTreeCheckpointer().restore(epath.Path(args.output_dir) / "params")["params"]["critic"]["params"]
    video["backbone"]["mot_experts"] = experts["backbone"]["mot_experts"]
    assert jax.tree.structure(saved) == jax.tree.structure(video)
    for actual, expected in zip(jax.tree.leaves(saved), jax.tree.leaves(video), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_package_merge_requires_exactly_one_source_and_matching_package_variant(tmp_path, monkeypatch):
    args = _merge_inputs(tmp_path, experts=_flow_only_experts_critic_params())
    for invalid in (dataclasses.replace(args, package=tmp_path), dataclasses.replace(args, video_params=None)):
        with pytest.raises(ValueError, match="exactly one"):
            merge.merge_checkpoints(invalid, _FLOW_ONLY, _flow_only_served_shapes(), umi_proprio=None)
    args = _use_package(args, tmp_path, monkeypatch, "Optimist")
    with pytest.raises(ValueError, match="requires Optimist-Base"):
        merge.merge_checkpoints(args, _FLOW_ONLY, _flow_only_served_shapes(), umi_proprio=None)
    assert not Path(args.output_dir).parent.exists()


@pytest.mark.parametrize(
    ("fault", "reason"), [("value", "should be the flow expert"), ("backbone", "frozen backbone differs")]
)
def test_package_merge_refuses_wrong_incumbent_or_mismatched_trunk(tmp_path, monkeypatch, fault, reason):
    video = _video_critic_params()
    if fault == "value":
        video["backbone"]["mot_experts"] = {"0": {"layers": _leaf(5), "readout_tokens": _leaf(1, 4)}}
    else:
        video["backbone"]["mot_experts"] = _flow_only_experts_critic_params()["backbone"]["mot_experts"]
        video["backbone"]["time_embed"] = _leaf(4, fill=-1.0)
    args = _merge_inputs(tmp_path, video=video, experts=_flow_only_experts_critic_params())
    args = _use_package(args, tmp_path, monkeypatch, "Optimist-Base")
    with pytest.raises(ValueError, match=reason):
        merge.merge_checkpoints(args, _FLOW_ONLY, _flow_only_served_shapes(), umi_proprio=None)
    assert not Path(args.output_dir).parent.exists()


def _experts_critic_params_with_pdd_heads(*, heads_fill_offset: float = 0.0) -> dict:
    """The experts run on the student's trunk, which carries the student's heads frozen, rounded to bfloat16."""
    return {
        **_experts_critic_params(),
        "pdd_heads": _to_bfloat16(_pdd_heads(fill=0.6 + heads_fill_offset)),
    }


def _served_shapes_with_pdd_heads(indices: merge.ExpertIndices) -> merge.LeafShapes:
    return {
        **_served_shapes(indices),
        ("pdd_heads", "kernel", "value"): (4, 3, 2),
        ("pdd_heads", "bias", "value"): (4, 2),
    }


def _merge_with_pdd_heads(args: merge.Args, *, with_pdd_heads: bool = True) -> None:
    merge.merge_checkpoints(
        args, _FLOW_FIRST, _served_shapes_with_pdd_heads(_FLOW_FIRST), umi_proprio=None, with_pdd_heads=with_pdd_heads
    )


def test_merge_carries_the_video_models_pdd_heads_beside_its_backbone():
    video = _video_critic_params_with_pdd_heads()

    merged = merge.merge_params(video, _experts_critic_params_with_pdd_heads(), with_pdd_heads=True)

    assert set(merged) == {"backbone", "pdd_heads", "value_function"}
    assert merged["pdd_heads"] is video["pdd_heads"]
    assert "pdd_heads" not in merge.merge_params(video, _experts_critic_params())


def test_the_pdd_heads_are_shared_leaves_the_video_checkpoint_must_hold_with_their_shapes():
    shared = merge.check_shared_backbone_shapes(
        _video_critic_params_with_pdd_heads(), _experts_critic_params_with_pdd_heads()
    )
    assert {("pdd_heads", "kernel", "value"), ("pdd_heads", "bias", "value")} <= set(shared)

    missing = _video_critic_params_with_pdd_heads()
    del missing["pdd_heads"]["bias"]
    with pytest.raises(KeyError, match="pdd_heads/bias"):
        merge.check_shared_backbone_shapes(missing, _experts_critic_params_with_pdd_heads())
    wrong_shape = _video_critic_params_with_pdd_heads()
    wrong_shape["pdd_heads"]["kernel"] = _leaf(4, 3, 3)
    with pytest.raises(ValueError, match=r"pdd_heads/kernel.*differs"):
        merge.check_shared_backbone_shapes(wrong_shape, _experts_critic_params_with_pdd_heads())


def test_pdd_merge_reassembles_batches_of_video_and_expert_leaves(tmp_path, monkeypatch):
    monkeypatch.setattr(merge, "_MAX_ELEMENTS_PER_BATCH", 8)
    args = _merge_inputs(
        tmp_path,
        video=_video_critic_params_with_pdd_heads(),
        experts=_experts_critic_params_with_pdd_heads(),
    )

    _merge_with_pdd_heads(args)

    critic_params = ocp.PyTreeCheckpointer().restore(epath.Path(args.output_dir) / "params")["params"]["critic"][
        "params"
    ]
    expected = merge.merge_params(
        _video_critic_params_with_pdd_heads(), _experts_critic_params_with_pdd_heads(), with_pdd_heads=True
    )
    assert jax.tree.structure(critic_params) == jax.tree.structure(expected)
    for saved, original in zip(jax.tree.leaves(critic_params), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(saved, original, strict=True)


def test_failed_second_write_leaves_no_completed_merge(tmp_path, monkeypatch):
    args = _merge_inputs(tmp_path)
    monkeypatch.setattr(merge, "_MAX_ELEMENTS_PER_BATCH", 8)
    serialize = ocp.type_handlers.NumpyHandler.serialize
    batches = 0

    def fail_write():
        raise OSError("injected merge write failure")

    async def fail_second_batch(handler, values, infos, args):
        nonlocal batches
        batches += 1
        assert len(values) == 1 or sum(value.size for value in values) <= 8
        if batches == 2:
            return [types.SimpleNamespace(result=fail_write)]
        return await serialize(handler, values, infos, args)

    monkeypatch.setattr(ocp.type_handlers.NumpyHandler, "serialize", fail_second_batch)
    with pytest.raises(OSError, match="injected merge write failure"):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None)
    assert batches == 2
    assert not epath.Path(args.output_dir).exists()


def test_experts_heads_that_are_not_the_students_rounded_are_listed_and_nothing_is_written(tmp_path):
    args = _merge_inputs(
        tmp_path,
        video=_video_critic_params_with_pdd_heads(),
        experts=_experts_critic_params_with_pdd_heads(heads_fill_offset=0.05),
    )

    with pytest.raises(ValueError, match=r"differs from the video model's in 2 of 5 shared leaves") as error:
        _merge_with_pdd_heads(args)
    assert "pdd_heads/kernel/value" in str(error.value)
    assert "pdd_heads/bias/value" in str(error.value)
    assert not epath.Path(args.output_dir).parent.exists()


@pytest.mark.parametrize(
    ("video", "experts", "source"),
    [
        (_video_critic_params(), _experts_critic_params_with_pdd_heads(), "video"),
        (_video_critic_params_with_pdd_heads(), _experts_critic_params(), "experts"),
    ],
    ids=["video-without-heads", "experts-without-heads"],
)
def test_a_pdd_serve_config_is_refused_a_source_without_heads_before_anything_is_written(
    tmp_path, video, experts, source
):
    args = _merge_inputs(tmp_path, video=video, experts=experts)

    with pytest.raises(ValueError, match=f"{source} checkpoint holds no 'pdd_heads'"):
        _merge_with_pdd_heads(args)
    assert not epath.Path(args.output_dir).parent.exists()


@pytest.mark.parametrize(
    ("video", "experts", "source"),
    [
        (_video_critic_params_with_pdd_heads(), _experts_critic_params(), "video"),
        (_video_critic_params(), _experts_critic_params_with_pdd_heads(), "experts"),
    ],
    ids=["video-heads", "experts-heads"],
)
def test_heads_are_refused_for_a_serve_config_without_pdd_instead_of_dropped(tmp_path, video, experts, source):
    args = _merge_inputs(tmp_path, video=video, experts=experts)

    with pytest.raises(ValueError, match=f"{source} checkpoint holds 'pdd_heads'.*no pdd"):
        merge.merge_checkpoints(args, _FLOW_FIRST, _served_shapes(_FLOW_FIRST), umi_proprio=None, with_pdd_heads=False)
    assert not epath.Path(args.output_dir).parent.exists()


def _pdd_serve_config(pdd: _pdd.PddConfig) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        model=types.SimpleNamespace(
            mot_config=_spec("adaln", "clean"),
            value_function_config=object(),
            expert_history=_joint_config.ExpertHistoryConfig(),
            pdd=pdd,
        )
    )


def test_main_carries_the_heads_of_a_serve_config_that_has_pdd(tmp_path, monkeypatch):
    serve_config = _pdd_serve_config(_pdd.PddConfig(grid_shift=2.0, distill=False))
    monkeypatch.setattr(merge._config, "get_config", lambda name: serve_config)
    monkeypatch.setattr(merge, "served_parameter_shapes", lambda config: _served_shapes_with_pdd_heads(_FLOW_FIRST))
    args = _merge_inputs(
        tmp_path,
        video=_video_critic_params_with_pdd_heads(),
        experts=_experts_critic_params_with_pdd_heads(),
    )

    merge.main(args)

    critic_params = ocp.PyTreeCheckpointer().restore(epath.Path(args.output_dir) / "params")["params"]["critic"][
        "params"
    ]
    assert "pdd_heads" in critic_params


def test_main_refuses_a_serve_config_that_distills(tmp_path, monkeypatch):
    distilling = _pdd.PddConfig(teacher_params_path="teacher", negative_text_embeddings_path="negative", grid_shift=2.0)
    monkeypatch.setattr(merge._config, "get_config", lambda name: _pdd_serve_config(distilling))
    args = _merge_inputs(tmp_path)

    with pytest.raises(ValueError, match=r"sets pdd\.distill"):
        merge.main(args)


@pytest.mark.manual
def test_the_full_size_own_motion_serve_twin_builds_the_video_backbone_and_one_flow_expert_and_no_value_head():
    """The merge's plan for the own-motion twin, from its abstract full-size build.

    Needs the LTX-2.5 assets of the twin's `backbone_kwargs_path` readable and the accelerators of its serve mesh
    (or `XLA_FLAGS=--xla_force_host_platform_device_count=4` on a CPU host), as the merge itself does. The number of
    candidates a client asks for is a serve-time argument and changes no parameter.
    """
    from optimist.training.config.configs import ltx as _ltx

    config = merge._config.get_config(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)

    indices = merge.expert_indices(config.model.mot_config)
    shapes = merge.served_parameter_shapes(config)

    assert indices.value is None
    assert config.model.value_function_config is None
    assert not any(path[0] == "value_function" for path in shapes)
    assert any(merge._MOT_EXPERTS_KEY in path for path in shapes)
    assert sum(path[0] == merge._BACKBONE_KEY and merge._MOT_EXPERTS_KEY not in path for path in shapes) > 0
