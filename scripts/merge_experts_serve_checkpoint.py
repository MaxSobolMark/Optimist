"""Merge the full-depth LTX-2.5 video model and the frozen-backbone experts run into one serve checkpoint.

The serve config `optimist_action_serve_tpu` generates the 3 s future video the experts read, so it needs the video
model's whole backbone (every block and the video output head) next to the experts. The experts run trained on a
feature-only backbone of the video model's leading blocks (`backbone_feature_depth`), frozen, and stores only those
blocks, the shared embedders and its own `backbone/mot_experts` and `value_function` head. The merged checkpoint is
therefore the video model's `backbone` plus the experts run's `backbone/mot_experts` and `value_function`. An experts
run with a flow expert alone has no value expert and no `value_function`, and the serve config must say the same. Pair
the experts run with the video model it was trained on.

The experts run stored its frozen backbone rounded to its own (bfloat16) dtype, while the video model stores
float32, so every leaf the two share must equal the video model's rounded to the experts' dtype. Every such leaf is
compared, streamed a bounded number of elements at a time so that neither full tree is ever resident for the check;
the output keeps the video model's float32 weights. The VAE is in neither source: the served model places it from
its `vae_params_path` asset.

A serve config that samples video with distilled PDD heads (`model.pdd`; `joint/pdd.py`) takes them from the video
model, a PDD student whose checkpoint holds them as a top-level `pdd_heads` beside `backbone`. The experts run carries
the same heads (frozen, beside its frozen trunk), so they are among the shared leaves the experts' copy must equal. A
checkpoint that lacks the heads for such a config is refused, as is one that holds heads for a config without `pdd`: a
zero head would sample video without an error, and a dropped one would be served silently without.

The output is a step directory readable by `restore_model`: `<output-dir>/params`, written through an
Orbax `CheckpointManager` (whose finalization is the commit the restore looks for), and `<output-dir>/assets/joint`
copied from the experts run, whose normalization statistics its experts were trained on. `<output-dir>` must be
named with an integer step and must not exist.

The experts run's gripper-pose convention marker (`assets/pose_convention.json`) is required and is recorded in the
output, since serving refuses a checkpoint without one (`require_robot_model_gripper_poses`). Only the experts' marker
is read: the video model reads no unified poses, and its `params` directory carries no assets.

The experts run must also record the token position convention this code places the experts' tokens under
(`assets/token_position_convention.json`): the experts load into the same shapes under any convention and would read
other positions. The marker is carried into the output, which serving checks (`require_current_token_positions`).

An experts run whose trainer never wrote a marker but whose training code builds its unified poses from the robot models
can be attested instead: `--attest-pose-convention robot_models --attestation <text>` (both together, and only for an
experts checkpoint without a marker) writes the marker, and `assets/pose_convention_attestation.json` beside it holding
the text, the convention and the two source paths, so the output says who vouched for it and why. Without the flags the
merge still refuses a checkpoint without a marker.

    uv run python -m scripts.merge_experts_serve_checkpoint \
        --video-params <params dir of the video model's step> \
        --experts-checkpoint <step dir of the experts run> \
        --serve-config <serve config name> --output-dir <new step dir>

When the experts trained on a released policy's frozen video weights, replace `--video-params` with
`--package <local package root>`. The merge verifies the package, drops its old action expert and compares the
frozen leaves against the new training step. Use Optimist-Base for the base action expert
and Optimist for the distilled action expert. Keep the new run's
original UMI statistics and digest. The package omits their training provenance.

`--path-replacements OLD=NEW ...` applies the server's ordered prefix substitutions to the serve config. Set the
checkpoint prefix before the shared assets prefix if the new step lives outside the default serving layout.

`--serve-config` fixes which parameter leaves the saved step must cover and checks the experts' positions in its
`MoTSpec`. Building it creates the serve model abstractly, which reads the config's `backbone_kwargs_path` and
builds its device mesh, so run where that path is reachable and the accelerators are visible and free; on a CPU
host, set `XLA_FLAGS=--xla_force_host_platform_device_count=<devices the serve config's mesh needs>` (4 for the
`ici_data_parallelism=2` twins).

Experts that read a UMI state history (`expert_history.state`) scale it by frozen statistics, which the
serve config reads from `expert_history.state.scaling_path` and which therefore must sit in the merged checkpoint's
`assets` (serving reads no bucket). Pass `--expert-proprio-stats <statistics JSON>` and
`--expert-proprio-stats-sha256 <full hex digest>`; both are refused for any other serve config. Before any tensor is
read the merge requires that

* the digest of the file equals the one given (a statistics file of the same name from before a recalibration passes
  every other check),
* the file holds the lags the serve config's experts read,
* the file sits beside the `joint/` directory of the norm stats it was computed with, and those norm stats' state
  statistics equal the experts run's own (`assets/joint/norm_stats.json`), which ties the statistics to the state
  normalization the experts trained under,
* the experts' norm stats hold no explicit `state_history` entry, which would escape the skip dims the state's
  identity normalization relies on (`validate_expert_arm_pose_contract`), and
* the config's scaling path is `<output-dir>/assets/<file>`.

The file's bytes are then written there and read back against the digest.
"""

import asyncio
from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Literal

from etils import epath
from flax import nnx
import jax
import numpy as np
import orbax.checkpoint as ocp
import tyro

from optimist.training import checkpoint_markers as _checkpoint_markers
from optimist.training import config as _config
from optimist.training.config.configs import serving as _serving
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.pdd as _pdd
from optimist_core import unified_state_action_spaces as _unified_state_action_spaces
import optimist_core.normalize as _normalize
import optimist_core.transforms as _transforms
from optimist_data import data_config as _config_core

LeafShapes = dict[tuple[str, ...], tuple[int, ...]]

_CRITIC_PARAMS_PATH = ("params", "critic", "params")
_BACKBONE_KEY = "backbone"
_MOT_EXPERTS_KEY = "mot_experts"
_PDD_HEADS_KEY = "pdd_heads"
_VALUE_FUNCTION_KEY = "value_function"
# Orbax stores every nnx variable as `{"value": array}`, so a parameter's leaf path ends in this key.
_VARIABLE_LEAF_KEY = "value"
# Parameters only an adaln flow expert has, and only a clean value expert has.
_FLOW_EXPERT_MARKER = "velocity_heads"
_VALUE_EXPERT_MARKER = "readout_tokens"
_VALUE_HEAD_PATH = (_VALUE_FUNCTION_KEY, "head", "linear")
# Bound simultaneous NumPy reads and copies during comparison, assembly and saving. A larger leaf is read alone.
_MAX_ELEMENTS_PER_BATCH = 1 << 29
_MAX_LISTED_LEAVES = 10
_SHA256_HEX_PATTERN = re.compile(r"[0-9a-f]{64}")
POSE_CONVENTION_ATTESTATION_FILENAME = "pose_convention_attestation.json"
_NORM_STATS_FILENAME = "norm_stats.json"
_CHUNK_DELTA_ACTIONS_KEY = "actions_chunk_delta"
_STATE_HISTORY_KEY = "state_history"


@dataclasses.dataclass(frozen=True)
class Args:
    # Step directory of the experts run trained on that video model.
    experts_checkpoint: str
    # Registered serve config the output is for.
    serve_config: str
    # Step directory to write.
    output_dir: str
    # The params directory of the full-depth video model's step. Mutually exclusive with --package.
    video_params: str | None = None
    # Verified local Optimist-Base or Optimist package whose video weights the action expert trained on.
    package: Path | None = None
    # Ordered OLD=NEW config path substitutions, identical to --policy.path-replacements on the server.
    path_replacements: tuple[str, ...] = ()
    # The UMI proprio statistics JSON (a gs:// or local path) and the full hex sha256 it must have, for a serve config
    # whose experts read a UMI state history; both are required for one and refused for any other.
    expert_proprio_stats: str | None = None
    expert_proprio_stats_sha256: str | None = None
    # The statistics were frozen beside another run's norm stats, which the experts run kept only the state statistics
    # of (its `expert_proprio_stats_norm_stats_path`, whose state statistics training required to equal its own): only
    # the state statistics are then compared, as training compared them.
    expert_proprio_stats_from_other_run: bool = False
    # For an experts checkpoint saved without a pose-convention marker whose training code builds the unified poses from
    # the robot models: the convention to record, and the text saying why it holds (what was compared and where). Both
    # are required together and refused for a checkpoint that has a marker.
    attest_pose_convention: Literal["robot_models"] | None = None
    attestation: str | None = None


@dataclasses.dataclass(frozen=True)
class UmiProprioStats:
    """What a UMI serve config asks of its statistics: the path it reads them from and the layout they are for."""

    destination: str
    layout: _joint_config.StateHistoryLayout


@dataclasses.dataclass(frozen=True)
class ExpertIndices:
    """`backbone/mot_experts` keys of the flow and value experts in the checkpoint; `value` is None for experts that
    have a flow expert alone."""

    flow: str
    value: str | None


def expert_indices(mot_spec: Any) -> ExpertIndices:
    """Name the checkpoint keys of the flow (adaln) and value (clean) experts of a maxdiffusion `MoTSpec`.

    A flow expert is required and a value expert optional, at most one of each.
    """
    flow = value = None
    for position, expert in enumerate(mot_spec.experts):
        if expert.modulation == "adaln":
            if flow is not None:
                raise ValueError("The serve config's MoTSpec must have at most one flow (adaln) expert.")
            flow = str(position)
        elif expert.modulation == "clean":
            if value is not None:
                raise ValueError("The serve config's MoTSpec must have at most one value (clean) expert.")
            value = str(position)
        else:
            raise ValueError(f"Expert {expert.name!r} has unknown modulation {expert.modulation!r}.")
    if flow is None:
        raise ValueError(f"The serve config's MoTSpec must have a flow (adaln) expert, got {flow=}, {value=}.")
    return ExpertIndices(flow=flow, value=value)


def _subtree(tree: Mapping[str, Any], path: tuple[str, ...]) -> Mapping[str, Any]:
    node = tree
    for key in path:
        if key not in node:
            raise KeyError(f"Missing {'/'.join(path)!r}: no {key!r} entry.")
        node = node[key]
    return node


def _flatten_shapes(tree: Mapping[str, Any]) -> LeafShapes:
    """Map each leaf's key path to its shape; leaves are anything with a `.shape`."""
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {tuple(entry.key for entry in path): tuple(leaf.shape) for path, leaf in flat}


def _format_leaves(paths: list[tuple[str, ...]]) -> str:
    listed = ", ".join("/".join(path) for path in sorted(paths)[:_MAX_LISTED_LEAVES])
    return f"{listed}, ..." if len(paths) > _MAX_LISTED_LEAVES else listed


def _wrap_critic_params(critic_params: Mapping[str, Any]) -> dict[str, Any]:
    wrapped: Any = dict(critic_params)
    for key in reversed(_CRITIC_PARAMS_PATH):
        wrapped = {key: wrapped}
    return wrapped


def check_expert_layout(indices: ExpertIndices, experts_critic: Mapping[str, Any]) -> None:
    """Require the experts run's experts to sit at the serve config's indices, each of the kind expected there.

    The marker parameter identifies an expert's role by content, so a run whose experts are in another order than
    the serve config's `MoTSpec` is rejected instead of being merged with the flow and value weights swapped.
    """
    if _MOT_EXPERTS_KEY not in experts_critic[_BACKBONE_KEY]:
        raise KeyError(f"The experts checkpoint has no {_BACKBONE_KEY}/{_MOT_EXPERTS_KEY} entry.")
    experts = experts_critic[_BACKBONE_KEY][_MOT_EXPERTS_KEY]
    roles = [("flow", indices.flow, _FLOW_EXPERT_MARKER, _VALUE_EXPERT_MARKER)]
    if indices.value is not None:
        roles.append(("value", indices.value, _VALUE_EXPERT_MARKER, _FLOW_EXPERT_MARKER))
    expected_indices = {index for _, index, _, _ in roles}
    if set(experts) != expected_indices:
        raise ValueError(
            f"The experts checkpoint holds experts {sorted(experts)}, but the serve config's MoTSpec has "
            f"{sorted(expected_indices)}."
        )
    for role, index, marker, other_marker in roles:
        if marker not in experts[index] or other_marker in experts[index]:
            raise ValueError(
                f"Expert {index!r} of the experts checkpoint should be the {role} expert (it should hold "
                f"{marker!r} and not {other_marker!r}); is the checkpoint's expert order the serve config's?"
            )


def check_value_head_shapes(experts_critic: Mapping[str, Any], indices: ExpertIndices) -> None:
    """Require the head to be a `(width, 1)` kernel and `(1,)` bias, `width` that of the value expert's readout.

    Experts without a value expert have no head: a checkpoint that holds one is refused, rather than merged without it.
    """
    if indices.value is None:
        if _VALUE_FUNCTION_KEY in experts_critic:
            raise ValueError(
                f"The experts checkpoint holds a {_VALUE_FUNCTION_KEY!r} head, but the serve config's MoTSpec has no "
                "value expert."
            )
        return
    expert = experts_critic[_BACKBONE_KEY][_MOT_EXPERTS_KEY][indices.value]
    readout_shape = _flatten_shapes(expert)[(_VALUE_EXPERT_MARKER, _VARIABLE_LEAF_KEY)]
    head_shapes = _flatten_shapes(_subtree(experts_critic, _VALUE_HEAD_PATH))
    expected_shapes = {
        ("kernel", _VARIABLE_LEAF_KEY): (readout_shape[-1], 1),
        ("bias", _VARIABLE_LEAF_KEY): (1,),
    }
    for path, expected_shape in expected_shapes.items():
        if head_shapes.get(path) != expected_shape:
            raise ValueError(
                f"Value head leaf {'/'.join((*_VALUE_HEAD_PATH, *path))!r} has shape {head_shapes.get(path)}, "
                f"expected {expected_shape} for a readout of width {readout_shape[-1]}."
            )


def shared_backbone_shapes(experts_critic: Mapping[str, Any]) -> LeafShapes:
    """Shapes of the experts run's non-expert backbone leaves and of its PDD heads (when it holds them), keyed by their
    path from `params/critic/params`."""
    shared_backbone = {key: node for key, node in experts_critic[_BACKBONE_KEY].items() if key != _MOT_EXPERTS_KEY}
    shared_shapes = {(_BACKBONE_KEY, *path): shape for path, shape in _flatten_shapes(shared_backbone).items()}
    if _PDD_HEADS_KEY in experts_critic:
        head_shapes = _flatten_shapes(experts_critic[_PDD_HEADS_KEY])
        shared_shapes.update({(_PDD_HEADS_KEY, *path): shape for path, shape in head_shapes.items()})
    return shared_shapes


def check_pdd_heads(
    video_critic: Mapping[str, Any], experts_critic: Mapping[str, Any], *, with_pdd_heads: bool
) -> None:
    """Require both sources to hold PDD heads when the serve config has `pdd`, and neither to hold any when it has not.

    A config that samples with the heads needs the video model's (the student's) and the experts run's copy, which the
    shared-leaf comparison ties together; a checkpoint of heads that the config would not build is refused, not dropped.
    """
    for source, critic in (("video", video_critic), ("experts", experts_critic)):
        holds_heads = _PDD_HEADS_KEY in critic
        if with_pdd_heads and not holds_heads:
            raise ValueError(
                f"The serve config has pdd, but the {source} checkpoint holds no {_PDD_HEADS_KEY!r}: its merge would "
                "sample video with heads it never restored."
            )
        if holds_heads and not with_pdd_heads:
            raise ValueError(
                f"The {source} checkpoint holds {_PDD_HEADS_KEY!r}, but the serve config has no pdd: the merge would "
                "drop the distilled heads."
            )


def check_shared_backbone_shapes(video_critic: Mapping[str, Any], experts_critic: Mapping[str, Any]) -> LeafShapes:
    """Require every non-expert backbone leaf and PDD head leaf of the experts run to exist in the video checkpoint with
    its shape.

    Returns those leaves' shapes, the ones whose values are compared next.
    """
    video_tree = {key: video_critic[key] for key in (_BACKBONE_KEY, _PDD_HEADS_KEY) if key in video_critic}
    video_shapes = _flatten_shapes(video_tree)
    shared_shapes = shared_backbone_shapes(experts_critic)
    if not shared_shapes:
        raise ValueError("The experts checkpoint has no shared backbone leaves to compare.")
    for path, shape in shared_shapes.items():
        if path not in video_shapes:
            raise KeyError(f"The video checkpoint has no {'/'.join(path)!r}, which the experts checkpoint holds.")
        if video_shapes[path] != shape:
            raise ValueError(
                f"Frozen backbone leaf {'/'.join(path)!r} differs: video {video_shapes[path]} vs experts {shape}."
            )
    return shared_shapes


def merge_params(
    video_critic: Mapping[str, Any],
    experts_critic: Mapping[str, Any],
    *,
    with_value_head: bool = True,
    with_pdd_heads: bool = False,
) -> dict[str, Any]:
    """Build the critic params of the served model: the video backbone, the experts and the value head.

    The video model supplies the whole `backbone` (never its own `vae`, which is placed from an asset, nor any
    value head) and, with `with_pdd_heads`, its top-level `pdd_heads`; the experts run its `backbone/mot_experts` and,
    with `with_value_head`, `value_function`: experts without a value expert have no head. Every expert parameter comes
    along, including the flow expert's proprio prefix embeddings. Leaves are not touched, so the trees may hold
    metadata instead of arrays.
    """
    if _BACKBONE_KEY not in video_critic:
        raise KeyError(f"The video checkpoint has no {_BACKBONE_KEY!r} entry.")
    if _MOT_EXPERTS_KEY in video_critic[_BACKBONE_KEY]:
        raise ValueError(f"The video backbone already holds {_MOT_EXPERTS_KEY!r}; refusing to overwrite it.")
    merged = {
        _BACKBONE_KEY: {
            **video_critic[_BACKBONE_KEY],
            _MOT_EXPERTS_KEY: experts_critic[_BACKBONE_KEY][_MOT_EXPERTS_KEY],
        },
    }
    if with_pdd_heads:
        merged[_PDD_HEADS_KEY] = _subtree(video_critic, (_PDD_HEADS_KEY,))
    if with_value_head:
        merged[_VALUE_FUNCTION_KEY] = _subtree(experts_critic, (_VALUE_FUNCTION_KEY,))
    return merged


def check_written_tree_matches_sources(output_shapes: LeafShapes, planned_shapes: LeafShapes) -> None:
    """Require the saved tree to hold exactly the leaves, with the shapes, that were planned from the sources."""
    missing = [path for path in planned_shapes if path not in output_shapes]
    unplanned = [path for path in output_shapes if path not in planned_shapes]
    differing = [
        path for path, shape in output_shapes.items() if path in planned_shapes and planned_shapes[path] != shape
    ]
    if missing or unplanned or differing:
        raise ValueError(
            "The saved tree does not match its sources: "
            f"{len(missing)} planned leaves missing ({_format_leaves(missing)}), "
            f"{len(unplanned)} unplanned leaves ({_format_leaves(unplanned)}), "
            f"{len(differing)} leaves with a different shape ({_format_leaves(differing)})."
        )


def check_written_tree_serves(output_shapes: LeafShapes, served_shapes: LeafShapes) -> None:
    """Require exactly the leaves the served model builds (less the VAE, which no source holds), with their shapes."""
    missing = [path for path in served_shapes if path not in output_shapes]
    differing = [
        path for path, shape in served_shapes.items() if path in output_shapes and output_shapes[path] != shape
    ]
    unexpected_extras = [path for path in output_shapes if path not in served_shapes]
    if missing or differing or unexpected_extras:
        raise ValueError(
            "The merged tree does not match the model the serve config builds: "
            f"{len(missing)} leaves missing ({_format_leaves(missing)}), "
            f"{len(differing)} leaves with a different shape ({_format_leaves(differing)}), "
            f"{len(unexpected_extras)} unexpected extra leaves ({_format_leaves(unexpected_extras)})."
        )


def served_parameter_shapes(train_config: _config.TrainConfig) -> LeafShapes:
    """Shape of every parameter leaf the serving restore asks the checkpoint for, less the VAE.

    `restore_model` restores the whole `nnx.state` of the model its config builds, except the VAE,
    which is placed from the config's frozen `vae_params_path` asset. Keys are in the saved tree's convention
    (relative to `params/critic/params`, ending in the variable's `value` key).
    """
    abstract_model = nnx.eval_shape(lambda: train_config.model.create(jax.random.key(0)))
    served_shapes: LeafShapes = {}
    for path, variable in nnx.to_flat_state(nnx.state(abstract_model)):
        value = variable.get_value()
        keys = tuple(str(key) for key in path)
        # A variable holding None is neither saved nor restored, so it is not a leaf of the checkpoint.
        if value is not None and keys[0] != "vae":
            served_shapes[(*keys, _VARIABLE_LEAF_KEY)] = tuple(value.shape)
    return served_shapes


def batch_leaf_paths(shapes: LeafShapes, max_elements: int) -> list[list[tuple[str, ...]]]:
    """Group leaf paths, in path order, into batches of at most `max_elements`; a larger leaf forms its own batch."""
    batches: list[list[tuple[str, ...]]] = []
    batch: list[tuple[str, ...]] = []
    batch_elements = 0
    for path in sorted(shapes):
        num_elements = math.prod(shapes[path])
        if batch and batch_elements + num_elements > max_elements:
            batches.append(batch)
            batch, batch_elements = [], 0
        batch.append(path)
        batch_elements += num_elements
    if batch:
        batches.append(batch)
    return batches


def _bit_identical(first: np.ndarray, second: np.ndarray) -> bool:
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    return np.array_equal(np.ascontiguousarray(first).view(np.uint8), np.ascontiguousarray(second).view(np.uint8))


def find_changed_shared_leaves(
    video_leaves: Mapping[tuple[str, ...], np.ndarray], experts_leaves: Mapping[tuple[str, ...], np.ndarray]
) -> list[tuple[str, ...]]:
    """The paths whose experts leaf is not bit-equal to the video leaf rounded to the experts leaf's dtype.

    The experts run freezes the backbone and stores it in bfloat16 while the video model stores float32, so a run
    trained on this video model holds exactly its leaves rounded to bfloat16.
    """
    return [
        path
        for path, experts_leaf in experts_leaves.items()
        if not _bit_identical(np.asarray(video_leaves[path]).astype(experts_leaf.dtype), experts_leaf)
    ]


def _restore_critic_subtree(
    checkpointer: ocp.PyTreeCheckpointer, params_dir: epath.Path, critic_target: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Restore the critic subtree named by `critic_target` (metadata leaves) as numpy arrays."""
    target = _wrap_critic_params(critic_target)
    restore_args = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), target)
    restored = checkpointer.restore(
        params_dir,
        args=ocp.args.PyTreeRestore(item=target, restore_args=restore_args, partial_restore=True),
    )
    return _subtree(restored, _CRITIC_PARAMS_PATH)


def _restore_leaves(
    checkpointer: ocp.PyTreeCheckpointer,
    params_dir: epath.Path,
    critic_metadata: Mapping[str, Any],
    leaf_paths: list[tuple[str, ...]],
) -> dict[tuple[str, ...], np.ndarray]:
    """Restore only the leaves at `leaf_paths` (relative to `params/critic/params`) as numpy arrays."""
    target: dict[str, Any] = {}
    for path in leaf_paths:
        node = target
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = _subtree(critic_metadata, path)
    restored = _restore_critic_subtree(checkpointer, params_dir, target)
    return {path: np.asarray(_subtree(restored, path)) for path in leaf_paths}


def _restore_for_merge(
    checkpointer: ocp.PyTreeCheckpointer, params_dir: epath.Path, target: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Keep the final arrays, but release each batch's temporary read buffers before starting the next."""
    leaves: dict[tuple[str, ...], np.ndarray] = {}
    for paths in batch_leaf_paths(_flatten_shapes(target), _MAX_ELEMENTS_PER_BATCH):
        leaves.update(_restore_leaves(checkpointer, params_dir, target, paths))
    return jax.tree_util.tree_map_with_path(lambda path, _: leaves[tuple(entry.key for entry in path)], target)


def verify_shared_leaves(
    checkpointer: ocp.PyTreeCheckpointer,
    video_params_dir: epath.Path,
    video_critic: Mapping[str, Any],
    experts_params_dir: epath.Path,
    experts_critic: Mapping[str, Any],
    shared_shapes: LeafShapes,
) -> None:
    """Require every shared leaf of the experts run to equal the video model's, rounded to the experts' dtype.

    Leaves are read back a batch at a time and every mismatch across all of them is reported together.
    """
    changed: list[tuple[str, ...]] = []
    for batch in batch_leaf_paths(shared_shapes, _MAX_ELEMENTS_PER_BATCH):
        video_leaves = _restore_leaves(checkpointer, video_params_dir, video_critic, batch)
        experts_leaves = _restore_leaves(checkpointer, experts_params_dir, experts_critic, batch)
        changed.extend(find_changed_shared_leaves(video_leaves, experts_leaves))
    if changed:
        raise ValueError(
            f"The experts checkpoint's frozen backbone differs from the video model's in {len(changed)} of "
            f"{len(shared_shapes)} shared leaves ({_format_leaves(changed)}); was it trained on another video model?"
        )
    logging.info(
        "All %d shared backbone leaves equal the video model's, rounded to the experts' dtype.", len(shared_shapes)
    )


def _copy_assets(source_dir: epath.Path, destination_dir: epath.Path) -> None:
    destination_dir.mkdir(parents=True)
    for source_file in source_dir.iterdir():
        if not source_file.is_file():
            raise ValueError(f"Expected only files under {source_dir}, found {source_file}.")
        source_file.copy(destination_dir / source_file.name)


def require_robot_model_pose_convention(experts_dir: epath.Path) -> dict[str, str]:
    """The experts run's gripper-pose convention marker, which must say its poses follow the robot models.

    Serving refuses a checkpoint without that marker, so a merge written without it could not be served.
    """
    pose_convention = _checkpoint_markers.load_pose_convention(experts_dir / "assets")
    if pose_convention is None:
        raise FileNotFoundError(
            f"The experts checkpoint {experts_dir} has no assets/{_checkpoint_markers.POSE_CONVENTION_FILENAME}: "
            "it was not saved under the robot-model gripper pose convention, so its merge could not be served."
        )
    if not _unified_state_action_spaces.has_robot_model_gripper_poses(pose_convention):
        raise ValueError(
            f"The experts checkpoint {experts_dir} records the gripper pose convention {pose_convention!r}, not the "
            "robot models', so its merge could not be served."
        )
    return pose_convention


def require_current_token_positions(experts_dir: epath.Path) -> str:
    """The token position convention the experts run's assets record, which must be the one this code implements.

    The experts' weights are the merged checkpoint's only tokens outside the video, and they read other positions under
    any other convention without a shape changing, so a merge of them could not be served.
    """
    recorded = _checkpoint_markers.load_token_position_convention(experts_dir / "assets")
    _joint_config.require_current_token_positions_recorded(recorded, source=f"The experts checkpoint {experts_dir}")
    assert recorded is not None
    return recorded


def resolve_pose_convention(args: Args, experts_dir: epath.Path) -> tuple[dict[str, str], dict[str, str] | None]:
    """The marker to write into the output, and the provenance record that attests it (None when the experts' own).

    Without `--attest-pose-convention` the experts' marker is read and required (`require_robot_model_pose_convention`).
    With it, the experts checkpoint must carry none: an attestation never overrides a marker the trainer wrote. The
    attested marker is the one this code builds unified spaces under, which `robot_models` names.
    """
    if args.attest_pose_convention is None:
        if args.attestation is not None:
            raise ValueError("--attestation is the text of an --attest-pose-convention; pass both or neither.")
        return require_robot_model_pose_convention(experts_dir), None
    if not args.attestation or not args.attestation.strip():
        raise ValueError("--attest-pose-convention needs --attestation, the text saying why the convention holds.")
    existing = _checkpoint_markers.load_pose_convention(experts_dir / "assets")
    if existing is not None:
        raise ValueError(
            f"The experts checkpoint {experts_dir} already records the gripper pose convention {existing!r}; an "
            "attestation does not replace a marker the trainer wrote."
        )
    marker = _unified_state_action_spaces.gripper_pose_convention_marker()
    if not _unified_state_action_spaces.has_robot_model_gripper_poses(marker):
        raise ValueError(f"This code's pose convention marker {marker!r} is not the robot models'.")
    record = {
        "attested_convention": args.attest_pose_convention,
        "attestation": args.attestation,
        "experts_checkpoint": args.experts_checkpoint,
        **({"package": str(args.package)} if args.package is not None else {"video_params": args.video_params}),
    }
    return marker, record


def find_differing_norm_stats(
    first: Mapping[str, _normalize.NormStats], second: Mapping[str, _normalize.NormStats]
) -> list[str]:
    """Keys or `key/field` entries on which two norm-stats dicts differ, compared array by array."""
    differing = [f"{key} (in only one)" for key in sorted(set(first) ^ set(second))]
    for key in sorted(set(first) & set(second)):
        for field in ("mean", "std", "q01", "q99"):
            first_values, second_values = getattr(first[key], field), getattr(second[key], field)
            if (first_values is None) != (second_values is None) or (
                first_values is not None and not np.array_equal(first_values, second_values)
            ):
                differing.append(f"{key}/{field}")
    return differing


def check_no_explicit_state_history_stats(experts_norm_stats: Mapping[str, _normalize.NormStats]) -> None:
    """Require the experts' norm stats to hold no `state_history` entry.

    The history's statistics are the state's, derived inside `Normalize` after the skip dims have been applied to the
    state's. An explicit entry would escape those skip dims, and the all-dims state skip that makes the state's
    normalization the identity (which `validate_expert_arm_pose_contract` requires) would no longer reach the history.
    """
    explicit = [key for key in _transforms.flatten_dict(experts_norm_stats) if key.split("/")[-1] == _STATE_HISTORY_KEY]
    if explicit:
        raise ValueError(
            f"The experts' norm stats hold explicit {_STATE_HISTORY_KEY!r} statistics ({explicit}), which would "
            "escape the state's skip dims in serving."
        )


def check_proprio_statistics_provenance(
    statistics: _umi_proprio.ExpertUmiProprioStatistics,
    statistics_path: epath.Path,
    experts_norm_stats: Mapping[str, _normalize.NormStats],
    *,
    state_only: bool = False,
) -> None:
    """Require the statistics to have been computed under the state statistics the experts run trained on.

    `compute_expert_proprio_stats.py` writes the statistics to `<stats dir>/expert_proprio_stats.json` and records the
    norm stats it read as `<stats dir>/<asset id>/norm_stats.json`. Those are the raw statistics; training saves them
    into the checkpoint after the chunk-delta remap, so the same remap is applied (when the raw ones hold the
    chunk-delta actions, as serving's schema dispatch does) before comparing. With `state_only` (statistics borrowed
    from another run whose actions differ, or a run that keeps the state statistics but rescales its actions with
    `TrainConfig.expert_proprio_stats_norm_stats_path`) only the `state` entries are compared: the statistics scale
    features of the state alone.
    """
    norm_stats_file = epath.Path(statistics.norm_stats_path)
    if norm_stats_file.name != _NORM_STATS_FILENAME or norm_stats_file.parent.parent != statistics_path.parent:
        raise ValueError(
            f"The UMI proprio statistics {statistics_path} record norm stats at {norm_stats_file}, which is not "
            f"<its directory>/<asset id>/{_NORM_STATS_FILENAME}; was the file moved away from the norm stats it was "
            "computed with?"
        )
    source_norm_stats = _normalize.load(norm_stats_file.parent)
    if _CHUNK_DELTA_ACTIONS_KEY in source_norm_stats:
        source_norm_stats = _config_core.remap_chunk_delta_norm_stats(
            source_norm_stats, source_description=str(norm_stats_file)
        )
    if state_only:
        source_norm_stats = {"state": source_norm_stats["state"]}
        experts_norm_stats = {"state": experts_norm_stats["state"]}
    differing = find_differing_norm_stats(source_norm_stats, experts_norm_stats)
    if differing:
        raise ValueError(
            f"The state statistics at {norm_stats_file} that the UMI proprio statistics were computed with differ "
            f"from the experts checkpoint's own ({', '.join(differing)}); the statistics are not those of the "
            "normalization the experts trained under."
        )


def load_umi_proprio_statistics_from_bytes(
    statistics_bytes: bytes, statistics_path: epath.Path, *, layout: _joint_config.StateHistoryLayout
) -> _umi_proprio.ExpertUmiProprioStatistics:
    """Validate the statistics file's own bytes with the loader that serving and training use.

    The loader reads a path through the download cache and memoizes by path, so loading `statistics_path` could
    validate an older copy cached under the same URL while `statistics_bytes`, the ones whose digest was checked and
    that are written into the output, differ. A fresh local file holding exactly those bytes cannot hit either cache.
    """
    with tempfile.TemporaryDirectory() as scratch_dir:
        scratch_path = epath.Path(scratch_dir) / statistics_path.name
        scratch_path.write_bytes(statistics_bytes)
        try:
            return _umi_proprio.load_expert_umi_proprio_statistics(str(scratch_path), layout=layout)
        except ValueError as error:
            raise ValueError(f"The UMI proprio statistics {statistics_path} are invalid: {error}") from error


def read_verified_umi_proprio_statistics(
    args: Args, umi_proprio: UmiProprioStats | None, experts_dir: epath.Path, output_dir: epath.Path
) -> bytes | None:
    """The bytes of the UMI proprio statistics file to write into the output, or None for experts without UMI proprio.

    Every check reads only small files, so a wrong file or a mismatched config fails before any tensor is read.
    """
    if umi_proprio is None:
        if (
            args.expert_proprio_stats is not None
            or args.expert_proprio_stats_sha256 is not None
            or args.expert_proprio_stats_from_other_run
        ):
            raise ValueError(
                "--expert-proprio-stats, --expert-proprio-stats-sha256 and --expert-proprio-stats-from-other-run apply "
                "only to a serve config whose experts read UMI proprio (expert_history.state)."
            )
        return None
    if args.expert_proprio_stats is None or args.expert_proprio_stats_sha256 is None:
        raise ValueError(
            "The serve config's experts read UMI proprio, so --expert-proprio-stats and --expert-proprio-stats-sha256 "
            "are both required."
        )
    expected_digest = args.expert_proprio_stats_sha256.lower()
    if _SHA256_HEX_PATTERN.fullmatch(expected_digest) is None:
        raise ValueError(
            f"--expert-proprio-stats-sha256 must be the full 64-digit hex digest, got {expected_digest!r}."
        )
    scaling_path = epath.Path(umi_proprio.destination)
    if _absolute(scaling_path).parent != output_dir / "assets":
        raise ValueError(
            f"The serve config reads the UMI proprio statistics from {scaling_path}, which is not directly under the "
            f"output's assets ({output_dir / 'assets'}), so the merged checkpoint would be served without them."
        )

    experts_norm_stats = _normalize.load(experts_dir / "assets" / "joint")
    check_no_explicit_state_history_stats(experts_norm_stats)
    statistics_path = epath.Path(args.expert_proprio_stats)
    statistics_bytes = statistics_path.read_bytes()
    digest = hashlib.sha256(statistics_bytes).hexdigest()
    if digest != expected_digest:
        raise ValueError(
            f"The UMI proprio statistics {statistics_path} have sha256 {digest}, not the expected {expected_digest}."
        )
    statistics = load_umi_proprio_statistics_from_bytes(statistics_bytes, statistics_path, layout=umi_proprio.layout)
    check_proprio_statistics_provenance(
        statistics, statistics_path, experts_norm_stats, state_only=args.expert_proprio_stats_from_other_run
    )
    return statistics_bytes


def write_umi_proprio_statistics(statistics_bytes: bytes, destination: epath.Path) -> None:
    """Write the statistics where the serve config reads them and require the bytes read back to be the same."""
    destination.write_bytes(statistics_bytes)
    written = destination.read_bytes()
    if written != statistics_bytes:
        raise RuntimeError(
            f"The UMI proprio statistics read back from {destination} (sha256 {hashlib.sha256(written).hexdigest()}) "
            f"differ from the ones written (sha256 {hashlib.sha256(statistics_bytes).hexdigest()})."
        )
    logging.info(
        "Wrote the UMI proprio statistics (sha256 %s) to %s", hashlib.sha256(statistics_bytes).hexdigest(), destination
    )


def _absolute(path: epath.Path) -> epath.Path:
    """`path`, against the working directory when it is a relative local path: Orbax writes only to absolute paths,
    and a serve config may name its checkpoint relative to the repository root it is served from."""
    return path if path.is_absolute() else epath.Path(os.path.abspath(path))


class _BatchedNumpyHandler(ocp.type_handlers.NumpyHandler):
    """Limit Orbax's full-array copies to one batch for the synchronous merge save."""

    async def serialize(
        self,
        values: Sequence[np.ndarray],
        infos: Sequence[ocp.type_handlers.ParamInfo],
        args: Sequence[ocp.SaveArgs] | None = None,
    ) -> list[ocp.Future]:
        if len(values) != len(infos) or (args is not None and len(values) != len(args)):
            raise ValueError("Each merged array requires matching checkpoint metadata and save arguments.")
        start = 0
        while start < len(values):
            stop = start + 1
            elements = values[start].size
            while stop < len(values) and elements + values[stop].size <= _MAX_ELEMENTS_PER_BATCH:
                elements += values[stop].size
                stop += 1
            futures = await super().serialize(
                values[start:stop], infos[start:stop], None if args is None else args[start:stop]
            )
            for future in futures:
                await asyncio.to_thread(future.result)
            start = stop
        return []


def merge_checkpoints(
    args: Args,
    indices: ExpertIndices,
    served_shapes: LeafShapes,
    *,
    umi_proprio: UmiProprioStats | None,
    with_pdd_heads: bool = False,
) -> None:
    """Write the merged step, checking the sources before any tensor is written and the saved tree afterwards.

    `served_shapes` is the parameter set the serve config builds (`served_parameter_shapes`); the merged tree must
    cover it both as planned from the source metadata and as saved. `umi_proprio` is what the serve config asks of
    the UMI proprio statistics, or None when its experts read none. `with_pdd_heads` is whether the serve config has
    `pdd`: the video model's heads are then carried, and both sources must hold them.
    """
    if (args.video_params is None) == (args.package is None):
        raise ValueError("Provide exactly one of --video-params and --package.")
    experts_dir = epath.Path(args.experts_checkpoint)
    experts_params_dir = experts_dir / "params"
    output_dir = _absolute(epath.Path(args.output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Output directory {output_dir} already exists.")
    if not output_dir.name.isdigit():
        raise ValueError(f"Output directory must be named with an integer step, got {output_dir.name!r}.")
    experts_assets_dir = experts_dir / "assets" / "joint"
    if not experts_assets_dir.exists():
        raise FileNotFoundError(f"The experts checkpoint has no {experts_assets_dir}.")
    pose_convention, pose_convention_attestation = resolve_pose_convention(args, experts_dir)
    token_position_convention = require_current_token_positions(experts_dir)
    umi_proprio_statistics_bytes = read_verified_umi_proprio_statistics(args, umi_proprio, experts_dir, output_dir)

    if args.package is not None:
        from scripts.release import model_package as _package

        if indices != ExpertIndices(flow="0", value=None):
            raise ValueError("--package requires a serving policy with exactly one action expert.")
        package = args.package.expanduser().resolve()
        expected = "Optimist" if with_pdd_heads else "Optimist-Base"
        actual = _package.verify_package(package).model
        if actual != expected:
            raise ValueError(f"The serving policy requires {expected}, got {actual}.")
        video_params_dir = epath.Path(package / "policy/99999/params")
    else:
        assert args.video_params is not None
        video_params_dir = epath.Path(args.video_params)
    checkpointer = ocp.PyTreeCheckpointer()
    video_critic = _subtree(checkpointer.metadata(video_params_dir).item_metadata.tree, _CRITIC_PARAMS_PATH)
    if args.package is not None:
        # Exclude the incumbent expert from both shape planning and the partial Orbax read.
        check_expert_layout(indices, video_critic)
        check_value_head_shapes(video_critic, indices)
        backbone = dict(video_critic[_BACKBONE_KEY])
        del backbone[_MOT_EXPERTS_KEY]
        video_critic = {**video_critic, _BACKBONE_KEY: backbone}
    experts_critic = _subtree(checkpointer.metadata(experts_params_dir).item_metadata.tree, _CRITIC_PARAMS_PATH)
    check_expert_layout(indices, experts_critic)
    check_value_head_shapes(experts_critic, indices)
    check_pdd_heads(video_critic, experts_critic, with_pdd_heads=with_pdd_heads)
    shared_shapes = check_shared_backbone_shapes(video_critic, experts_critic)
    logging.info("The experts' %d shared leaves match the video checkpoint's shapes.", len(shared_shapes))
    has_value_head = indices.value is not None
    planned_shapes = _flatten_shapes(
        merge_params(video_critic, experts_critic, with_value_head=has_value_head, with_pdd_heads=with_pdd_heads)
    )
    check_written_tree_serves(planned_shapes, served_shapes)
    logging.info("The planned merged tree covers exactly the %d leaves the serve config builds.", len(served_shapes))

    verify_shared_leaves(
        checkpointer, video_params_dir, video_critic, experts_params_dir, experts_critic, shared_shapes
    )

    video_target = {_BACKBONE_KEY: video_critic[_BACKBONE_KEY]}
    if with_pdd_heads:
        video_target[_PDD_HEADS_KEY] = video_critic[_PDD_HEADS_KEY]
    video_params = _restore_for_merge(checkpointer, video_params_dir, video_target)
    experts_target = {_BACKBONE_KEY: {_MOT_EXPERTS_KEY: experts_critic[_BACKBONE_KEY][_MOT_EXPERTS_KEY]}}
    if has_value_head:
        experts_target[_VALUE_FUNCTION_KEY] = experts_critic[_VALUE_FUNCTION_KEY]
    experts_params = _restore_for_merge(checkpointer, experts_params_dir, experts_target)
    merged_params = _wrap_critic_params(
        merge_params(video_params, experts_params, with_value_head=has_value_head, with_pdd_heads=with_pdd_heads)
    )

    registry = ocp.type_handlers.create_type_handler_registry((np.ndarray, _BatchedNumpyHandler()))
    logging.info("Saving %d merged arrays in bounded batches.", len(planned_shapes))
    checkpoint_manager = ocp.CheckpointManager(
        output_dir.parent,
        item_handlers={"params": ocp.PyTreeCheckpointHandler(type_handler_registry=registry)},
        # A synchronous save: the merged tree is tens of GB, and an async save's commit gives up after its timeout
        # (20 minutes by default) on a slow boot disk.
        options=ocp.CheckpointManagerOptions(create=True, enable_async_checkpointing=False),
    )
    try:
        saved = checkpoint_manager.save(
            int(output_dir.name), args=ocp.args.Composite(params=ocp.args.PyTreeSave(merged_params))
        )
        if saved is not True:
            raise RuntimeError(f"Checkpoint manager declined to save step {output_dir.name}.")
        checkpoint_manager.wait_until_finished()
    finally:
        checkpoint_manager.close()
    _copy_assets(experts_assets_dir, output_dir / "assets" / "joint")
    _checkpoint_markers.save_pose_convention(output_dir / "assets", pose_convention)
    _checkpoint_markers.save_token_position_convention(output_dir / "assets", token_position_convention)
    attestation_path = experts_dir / "assets" / _checkpoint_markers.TOKEN_POSITION_CONVENTION_ATTESTATION_FILENAME
    if attestation_path.exists():
        (output_dir / "assets" / attestation_path.name).write_text(attestation_path.read_text())
    if pose_convention_attestation is not None:
        (output_dir / "assets" / POSE_CONVENTION_ATTESTATION_FILENAME).write_text(
            json.dumps(pose_convention_attestation, sort_keys=True)
        )
    if umi_proprio_statistics_bytes is not None:
        assert umi_proprio is not None
        write_umi_proprio_statistics(umi_proprio_statistics_bytes, epath.Path(umi_proprio.destination))

    saved_metadata = checkpointer.metadata(output_dir / "params").item_metadata.tree
    saved_shapes = _flatten_shapes(_subtree(saved_metadata, _CRITIC_PARAMS_PATH))
    check_written_tree_matches_sources(saved_shapes, planned_shapes)
    check_written_tree_serves(saved_shapes, served_shapes)
    logging.info("Wrote merged checkpoint with %d leaves to %s", len(saved_shapes), output_dir)


def main(args: Args) -> None:
    if args.path_replacements:
        replacements = _serving.parse_path_replacements(args.path_replacements, option="--path-replacements")
        serve_config = _config.get_config(
            args.serve_config,
            transform_before_validation=lambda config: _serving.replace_path_prefixes(config, replacements),
        )
    else:
        serve_config = _config.get_config(args.serve_config)
    indices = expert_indices(serve_config.model.mot_config)
    model = serve_config.model
    if indices.value is not None and model.value_function_config is None:
        raise ValueError(f"Serve config {args.serve_config!r} has a value expert but no value head.")
    if indices.value is None and model.value_function_config is not None:
        raise ValueError(f"Serve config {args.serve_config!r} has a value head but no value expert.")
    if _pdd.distills(model.pdd):
        raise ValueError(
            f"Serve config {args.serve_config!r} sets pdd.distill; a serve config only carries distilled heads."
        )
    umi_proprio = None
    if model.expert_history.state is not None:
        umi_proprio = UmiProprioStats(
            destination=model.expert_history.state.scaling_path,
            layout=model.expert_history.state.layout,
        )
    merge_checkpoints(
        args,
        indices,
        served_parameter_shapes(serve_config),
        umi_proprio=umi_proprio,
        with_pdd_heads=model.pdd is not None,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Args))
