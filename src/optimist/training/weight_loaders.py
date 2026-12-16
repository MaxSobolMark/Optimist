from collections.abc import Sequence
import dataclasses
import logging
import pathlib
import re
from typing import Any, Protocol, runtime_checkable

from etils import epath
import flax.traverse_util
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

import optimist.models.model as _model
import optimist.training.checkpoint_markers as _checkpoint_markers
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.pdd as _pdd
from optimist_core import unified_state_action_spaces as _spaces
import optimist_core.array_typing as at
import optimist_core.download as download

logger = logging.getLogger(__name__)

# Module RNG state (e.g. the LTX VAE's dropout keys), which no weight checkpoint holds and which therefore always
# keeps the destination's fresh initialization.
_RNG_STATE_PATTERN = r".*rngs.*"

# Subtrees a joint-model weight source may lack or hold with a different shape; they keep the destination's fresh
# initialization.
_JOINT_MODEL_FRESH_PARAMS_PATTERN = (
    r".*(value_function|action_token_embed|readout_token|readout_norm|proprio_encoder|proprio_token_embed|mot_).*"
    f"|{_RNG_STATE_PATTERN}"
)
# A pattern that matches no parameter path, for a merge in which every destination parameter must come from the source.
_MATCH_NO_PARAMS_PATTERN = "(?!)"


def _restore_source(path: str) -> pathlib.Path | str:
    """Return GCS paths unchanged and materialize other paths through the download cache.

    Orbax/tensorstore reads `gs://` natively, so every host streams the checkpoint from GCS in
    parallel; funneling it through the shared download cache first serializes 64 hosts behind one
    filesystem. Only non-GCS paths go through the local cache.
    """
    return path if path.startswith("gs://") else download.maybe_download(path)


def _narrow_to_reference(source: at.Params, reference: at.Params, path: tuple[Any, ...] = ()) -> at.Params:
    """Pick the entries of `source` named by `reference`, failing on anything `reference` lacks.

    Keys are matched allowing for the integer/string drift checkpoint storage introduces: a params
    tree indexes repeated blocks by `int`, while the same tree read back from orbax names them with
    the string form. The result is keyed the way `reference` is, so it drops straight into an
    `nnx.State` of that shape.
    """
    source_by_normalized_key = {str(key): key for key in source}
    narrowed: dict[Any, Any] = {}
    for key, reference_value in reference.items():
        source_key = key if key in source else source_by_normalized_key.get(str(key))
        if source_key is None:
            raise ValueError(f"Loaded params have no entry for {'/'.join(str(part) for part in (*path, key))}.")
        source_value = source[source_key]
        narrowed[key] = (
            _narrow_to_reference(source_value, reference_value, (*path, key))
            if isinstance(reference_value, dict)
            else source_value
        )
    return narrowed


def load_frozen_vae_params(vae_params_path: str, reference: at.Params) -> at.Params:
    """Load a pretrained LTX video VAE asset, narrowed to the subtrees `reference` declares.

    Every joint video config freezes the VAE, so a training checkpoint's copy of it is this asset
    verbatim. Validation reads the asset rather than the checkpoint because a run that encodes its
    video targets online checkpoints an encoder-only VAE (`vae_include_decoder=False`), which the
    decode step of video validation has no way to invert. A model built without the decoder leaves
    the asset's decoder half unused, hence narrowing to `reference` instead of matching it exactly.
    """
    loaded = _model.restore_params(_restore_source(vae_params_path), restore_type=np.ndarray)
    return _narrow_to_reference(loaded, reference)


def restore_joint_critic_params(path: str, *, restore_reference: at.Params | None = None) -> dict[str, Any]:
    """Restore `critic/params` from a joint training checkpoint.

    `restore_reference`, when given, is shaped like the destination's `critic/params` and limits
    the read to its leaves (see `_model.restore_params`).
    """
    checkpoint_reference = None if restore_reference is None else {"critic": {"params": restore_reference}}
    restored = _model.restore_params(
        _restore_source(path),
        restore_type=np.ndarray,
        restore_reference=checkpoint_reference,
    )
    if not isinstance(restored, dict) or "critic" not in restored or "params" not in restored["critic"]:
        raise ValueError(
            f"Expected joint training checkpoint with critic/params/ structure at {path}; "
            f"got top-level keys: {list(restored) if isinstance(restored, dict) else type(restored)}"
        )
    return restored["critic"]["params"]


def _require_tokens_trained_under_current_token_positions(params_path: str) -> None:
    """Refuse to copy tokens placed by the token position convention from the checkpoint whose `params` item is at
    `params_path` unless its assets record the convention this code implements.

    Those tokens (the MoT experts, the main backbone's candidate-action and readout modules and its value function)
    load into the same shapes under any convention, so a checkpoint trained under another one
    or that records none would otherwise start from weights that read the wrong positions. Video, observation and text
    positions did not change, so a video-only backbone needs no record.
    """
    assets_dir = epath.Path(params_path).parent / "assets"
    _joint_config.require_current_token_positions_recorded(
        _checkpoint_markers.load_token_position_convention(assets_dir), source=f"The checkpoint at {params_path}"
    )


# Main-backbone modules (keys under `backbone`) whose tokens the token position convention places: the MoT experts,
# their Polyak targets (which run on the same tokens) and the candidate-action modules of the single backbone, which
# the value function reads out.
_TOKEN_POSITION_BACKBONE_KEYS = frozenset(
    {
        "mot_experts",
        "mot_target_experts",
        "action_token_embed",
        "main_backbone_action_token_embed",
        "readout_token",
        "readout_norm",
    }
)


def _token_position_leaves(params: at.Params, *, with_value_function: bool) -> dict[tuple, Any]:
    """The non-empty leaves of the model (or checkpoint) params `params` that hold weights of tokens placed by the token
    position convention, keyed by their normalized path."""
    leaves = {}
    for key, value in flax.traverse_util.flatten_dict(params).items():
        path = _normalize_key(key)
        in_token_modules = path[0] == "backbone" and len(path) > 1 and path[1] in _TOKEN_POSITION_BACKBONE_KEYS
        in_value_function = with_value_function and path[0] == "value_function"
        if value is not None and (in_token_modules or in_value_function):
            leaves[path] = value
    return leaves


def _require_copied_tokens_trained_under_current_token_positions(
    params_path: str, source_params: at.Params, destination_params: at.Params, *, copies_value_function: bool
) -> None:
    """`_require_tokens_trained_under_current_token_positions` for a loader that copies `source_params`' backbone (and
    its value function, when `copies_value_function`) into `destination_params`.

    A leaf is copied when the source and the destination hold it with one shape; one that only the source holds is
    dropped, and one whose shape differs starts fresh, so neither reads any position. A video-only source, which holds
    none of these modules, is copied from any checkpoint.
    """
    source_leaves = _token_position_leaves(source_params, with_value_function=copies_value_function)
    destination_leaves = _token_position_leaves(destination_params, with_value_function=copies_value_function)
    copies_any_leaf = any(
        path in destination_leaves and value.shape == destination_leaves[path].shape
        for path, value in source_leaves.items()
    )
    if copies_any_leaf:
        _require_tokens_trained_under_current_token_positions(params_path)


def _require_polyak_targets_restored_with_their_online_experts(
    source_backbone: at.Params, destination_backbone: at.Params, *, source_path: str
) -> None:
    """Refuse a restore that gives a Polyak target expert (`backbone/mot_target_experts`) no source while an online
    expert (`backbone/mot_experts`) is restored from `source_path`.

    A target is built as a copy of its online expert and then follows it slowly, so a target left at the fresh
    initialization beside a restored online expert would start as a random copy of a trained one. A source that holds
    neither (a video-only run) leaves both fresh and equal, which is fine, as is one that holds both. A leaf counts as
    restored when the source holds it with the destination's shape, as `_merge_params` copies it. The destination's
    targets are not matched to their own online expert, so any restored online expert asks for every target.
    """
    if "mot_target_experts" not in destination_backbone:
        return
    source_shapes = {
        _normalize_key(key): tuple(value.shape)
        for key, value in flax.traverse_util.flatten_dict(source_backbone).items()
        if value is not None
    }

    def leaves_by_restored(module: str) -> tuple[list[str], list[str]]:
        restored, fresh = [], []
        for key, value in flax.traverse_util.flatten_dict(destination_backbone[module]).items():
            if value is None:
                continue
            path = _normalize_key((module, *key))
            (restored if source_shapes.get(path) == tuple(value.shape) else fresh).append("/".join(map(str, path)))
        return restored, fresh

    restored_online, _ = leaves_by_restored("mot_experts")
    _, fresh_targets = leaves_by_restored("mot_target_experts")
    if restored_online and fresh_targets:
        raise ValueError(
            f"{source_path} restores the online experts (backbone/mot_experts) but holds no matching Polyak target "
            f"experts (backbone/mot_target_experts, e.g. {fresh_targets[:3]}): the targets would start as a copy of "
            "freshly initialized experts instead of the restored ones. Restore from a checkpoint that holds both, or "
            "from one that holds neither."
        )


@runtime_checkable
class WeightLoader(Protocol):
    def load(self, params: at.Params) -> at.Params:
        """Loads the model weights.

        Args:
            params: Parameters of the model. This is a nested structure of array-like objects that
                represent the model's parameters.

        Returns:
            Loaded parameters. The structure must be identical to `params`. If returning a subset of
            the parameters the loader must merge the loaded parameters with `params`.
        """


@dataclasses.dataclass(frozen=True)
class NoOpWeightLoader(WeightLoader):
    def load(self, params: at.Params) -> at.Params:
        return params


@dataclasses.dataclass(frozen=True)
class PretrainedVideoBackboneWeightLoader(WeightLoader):
    """Loads pretrained video backbone + VAE weights (LTX-2.5) into a joint video model.

    Loads the DiT backbone under the `backbone` key and the VAE under the
    `vae` key (both are nnx submodules on `JointVideoModel`).
    Action-related and readout params (`action_token_embed`, `readout_token`,
    `readout_norm`, `proprio_encoder`) are zero-initialised in the backbone —
    we preserve that zero state by letting them fall through to the reference
    params via the missing-layers regex. The value_function head is
    reference-initialised. Under a MoT backbone, all expert params (everything
    under `mot_experts`) likewise stay at their fresh init via the `mot_` entry —
    this covers a value expert's tokens/readout AND a flow expert's timestep
    condition-embedder, velocity heads, AdaLN modulation table, and (non-zero)
    noised-token embedder; the pretrained backbone loads warm regardless.
    """

    params_path: str
    vae_params_path: str | None = None

    def load(self, params: at.Params) -> at.Params:
        backbone = _model.restore_params(_restore_source(self.params_path), restore_type=np.ndarray)
        loaded_params: dict[str, Any] = {"backbone": backbone}

        if self.vae_params_path is not None:
            vae = _model.restore_params(_restore_source(self.vae_params_path), restore_type=np.ndarray)
            loaded_params["vae"] = vae

        return _merge_params(loaded_params, params, missing_regex=_JOINT_MODEL_FRESH_PARAMS_PATTERN)


def require_video_source(path: str, *, distilled: bool) -> None:
    """Check the source before a partial restore hides extra branches, especially IQL's unused PDD heads."""
    with ocp.PyTreeCheckpointer() as checkpointer:
        tree = checkpointer.metadata(_restore_source(path)).item_metadata["params"]["critic"]["params"]
    if "backbone" not in tree or "value_function" in tree or ("pdd_heads" in tree) != distilled:
        expected = "distilled video with PDD heads" if distilled else "undistilled video"
        raise ValueError(f"Expected {expected} at {path}, found components {sorted(tree)}.")

    if distilled:
        heads = tree["pdd_heads"]
        if "kernel" not in heads or "bias" not in heads:
            raise ValueError(f"Incomplete PDD heads at {path}.")
        kernel = heads["kernel"]["value"].shape
        bias = heads["bias"]["value"].shape
        if len(kernel) != 3 or len(bias) != 2 or kernel[0] == 0 or (kernel[0], kernel[2]) != bias:
            raise ValueError(f"Incompatible PDD head shapes at {path}: {kernel} and {bias}.")

    projection = tree["backbone"].get("proj_out", {})
    if not {"kernel", "bias"} <= projection.keys():
        raise ValueError(f"Expected a complete video model including proj_out at {path}. Check the source recipe.")


def _restore_required(path: str, reference: at.Params) -> at.Params:
    restored = restore_joint_critic_params(path, restore_reference=reference)
    _assert_restores_every_parameter(restored, reference, loader_name="Training initialization", source_paths=(path,))
    return _merge_params(restored, reference, missing_regex=_RNG_STATE_PATTERN)


@dataclasses.dataclass(frozen=True)
class VideoBackboneWeightLoader(WeightLoader):
    """Initialize the complete learned video model, including the gripper encoder, from Optimist-Base."""

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        if set(params) != {"backbone"} or "mot_experts" in params["backbone"]:
            raise ValueError("Video fine-tuning requires a video-only destination.")
        require_video_source(self.params_path, distilled=False)
        return _restore_required(self.params_path, params)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExpertWeightLoader(WeightLoader):
    """Initialize an expert recipe from a video model and optionally a separate set of trained experts.

    A merged policy includes an action expert. Explicitly exclude it from video restores because its first
    expert shares parameter paths with Q. Only the expert source may initialize those paths.
    """

    video_params_path: str
    distilled: bool
    experts_params_path: str | None = None

    def load(self, params: at.Params) -> at.Params:
        backbone = dict(params["backbone"])
        value = "value_function" in params
        if "mot_experts" not in backbone or ("mot_target_experts" in backbone) != value:
            raise ValueError("Expected action experts or IQL experts with matching targets.")
        if value and not self.distilled:
            raise ValueError("The IQL expert requires a distilled video model.")
        if ("pdd_heads" in params) != (self.distilled and not value):
            raise ValueError("The action expert and video model must agree on PDD heads.")
        if extra := set(params) - {"backbone", "pdd_heads", "value_function"}:
            raise ValueError(f"Unexpected expert training components {sorted(extra)}.")

        experts = {"mot_experts": backbone.pop("mot_experts")}
        expert_reference = {"backbone": experts}
        if value:
            experts["mot_target_experts"] = backbone.pop("mot_target_experts")
            expert_reference["value_function"] = params["value_function"]
        video_reference = {"backbone": backbone}
        if "pdd_heads" in params:
            video_reference["pdd_heads"] = params["pdd_heads"]

        require_video_source(self.video_params_path, distilled=self.distilled)
        if self.experts_params_path is None:
            # init_state omits the shape-only leaves so the model initializes the online and target pair together.
            expert_params = expert_reference
        else:
            path = self.experts_params_path
            _require_tokens_trained_under_current_token_positions(path)
            pose = _checkpoint_markers.load_pose_convention(epath.Path(path).parent / "assets")
            if not _spaces.has_robot_model_gripper_poses(pose or {}):
                raise ValueError(f"Missing or incompatible expert pose convention at {path}.")
            if not value and path != self.video_params_path:
                require_video_source(path, distilled=self.distilled)
            expert_params = _restore_required(path, expert_reference)
        result = _restore_required(self.video_params_path, video_reference)
        result["backbone"].update(expert_params["backbone"])
        if value:
            result["value_function"] = expert_params["value_function"]
        return result


@dataclasses.dataclass(frozen=True)
class JointCheckpointWarmStartWeightLoader(WeightLoader):
    """Warm-start a joint video + value model from a prior joint training checkpoint.

    Source tree (under `params_path` = `.../<step>/params`):
        critic/params/{backbone, vae (absent without include_vae), value_function (optional)}

    The backbone, VAE and value function are copied through verbatim, so the destination must use
    the same value-function config as the source. A source without a value function
    (a pure video-prediction run) leaves the destination's value head at its fresh initialization.

    Warm-starting a MoT destination from a single-backbone (non-MoT) checkpoint yields a warm video
    backbone but a freshly initialized value function: the source's main-backbone value params
    (`action_token_embed`/`readout_token`/`readout_norm`) have no destination, and the destination's
    `mot_experts` fresh-init via the `mot_` regex entry.

    `restore_destination_only=True` restricts the Orbax restore request to the
    leaves present in the destination's `backbone` and `vae` subtrees. A
    partial-depth (`backbone_feature_depth`) destination then reads only its
    retained blocks and the VAE it constructs; omitted blocks, the video head and
    the source's `value_function` are never read, so a destination value head
    always starts fresh in this mode.

    When the copy includes tokens the token position convention places (MoT experts, the main backbone's
    candidate-action and readout modules, the value function), the source's assets must
    record this code's token position convention (`checkpoint_markers.save_token_position_convention`): those weights
    load under any convention but read positions only the recorded one gives them. A source without them, such as a
    video-only run trained before the record existed, needs no record.

    A destination with Polyak target experts (`mot_target_experts`) takes them from the source too: a source that holds
    online experts but no targets is refused, since the targets would start as a copy of freshly initialized experts. A
    source with neither (a video-only run) leaves both fresh and equal.

    A destination with PDD heads (`pdd_heads`, top level beside `backbone`) takes them from the source as well, whose
    checkpoint must hold heads of the destination's shape: the heads start at zeros, which a sampler would run without
    any error, and nothing else gives them their values.
    """

    params_path: str
    restore_destination_only: bool = False

    def load(self, params: at.Params) -> at.Params:
        restore_reference = None
        if self.restore_destination_only:
            restore_reference = {key: params[key] for key in ("backbone", "vae", "pdd_heads") if key in params}
        critic_params = restore_joint_critic_params(self.params_path, restore_reference=restore_reference)
        backbone = critic_params["backbone"]
        _require_copied_tokens_trained_under_current_token_positions(
            self.params_path, critic_params, params, copies_value_function=True
        )
        _require_polyak_targets_restored_with_their_online_experts(
            backbone, params["backbone"], source_path=self.params_path
        )
        loaded_params: dict[str, Any] = {"backbone": backbone}
        # A model built with `include_vae=False` (e.g. one trained from `latent_queue` bundles) has no `vae` params,
        # and neither do its checkpoints.
        if "vae" in params:
            loaded_params["vae"] = critic_params["vae"]
        if "pdd_heads" in params:
            if "pdd_heads" not in critic_params:
                raise ValueError(f"The destination has PDD heads, but the checkpoint at {self.params_path} holds none.")
            _assert_restores_every_parameter(
                {"pdd_heads": critic_params["pdd_heads"]},
                {"pdd_heads": params["pdd_heads"]},
                loader_name=type(self).__name__,
                source_paths=(self.params_path,),
            )
            loaded_params["pdd_heads"] = critic_params["pdd_heads"]
        # Without a source value head, omitting `value_function` lets its missing-regex entry fresh-init it.
        if "value_function" in critic_params:
            loaded_params["value_function"] = critic_params["value_function"]
        else:
            logger.info(
                "JointCheckpointWarmStartWeightLoader: source %s has no 'value_function'; "
                "cold-initialising the value head from fresh params.",
                self.params_path,
            )
        return _merge_params(loaded_params, params, missing_regex=_JOINT_MODEL_FRESH_PARAMS_PATTERN)


@dataclasses.dataclass(frozen=True)
class PddStudentWeightLoader(WeightLoader):
    """Initialize a PDD student (`JointVideoModelConfig.pdd`) from its teacher's joint checkpoint.

    `params_path` is the teacher checkpoint's `.../<step>/params` item, whose `critic/params/backbone` holds the
    weights the teacher runs with (the trainer's EMA when the run kept one). The student's backbone is that backbone and
    every PDD head is a copy of its output projection, so the untrained student is the teacher's conditional Euler
    sampler on the PDD grid. Only the destination's backbone leaves are read, and every destination leaf must come from
    the teacher's checkpoint with its shape: one the checkpoint lacks or holds with another shape is refused rather than
    left at its fresh initialization.

    A teacher that also holds tokens the student has, which the backbone copy would carry over (experts, candidate-
    action modules), must record this code's token position convention (see
    `JointCheckpointWarmStartWeightLoader`).
    """

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        if "pdd_heads" not in params:
            raise ValueError("PddStudentWeightLoader needs a destination with PDD heads (config.pdd).")
        unexpected = set(params) - {"backbone", "pdd_heads"}
        if unexpected:
            raise ValueError(
                f"PddStudentWeightLoader only loads backbone and pdd_heads, but the model also has {unexpected}."
            )
        backbone = restore_joint_critic_params(self.params_path, restore_reference={"backbone": params["backbone"]})[
            "backbone"
        ]
        _require_copied_tokens_trained_under_current_token_positions(
            self.params_path, {"backbone": backbone}, params, copies_value_function=False
        )
        num_intervals = params["pdd_heads"]["kernel"].shape[0]
        heads = _pdd.tiled_heads_from_projection(
            backbone["proj_out"]["kernel"], backbone["proj_out"]["bias"], num_intervals
        )
        loaded_params = {"backbone": backbone, "pdd_heads": heads}
        _assert_restores_every_parameter(
            loaded_params, params, loader_name=type(self).__name__, source_paths=(self.params_path,)
        )
        return _merge_params(loaded_params, params, missing_regex=_MATCH_NO_PARAMS_PATTERN)


def divide_velocity_head_outputs(
    flat_params: dict[tuple[str, ...], Any], divisors: tuple[float, ...]
) -> dict[tuple[str, ...], Any]:
    """`flat_params` with every MoT flow expert velocity head's output dimension `i` divided by `divisors[i]`: the
    kernel's output columns and the bias, of the experts and their Polyak targets.

    The expert regresses normalized actions with that head, so the division gives the same unnormalized actions under
    statistics whose quantile scale of dimension `i` is `divisors[i]` times wider around the same center. Other
    parameters are returned as they are. Refuses a checkpoint without a velocity head, and divisors that do not
    match the head's output width or are not positive.
    """
    divisor_array = np.asarray(divisors, dtype=np.float32)
    if divisor_array.ndim != 1 or not np.all(divisor_array > 0):
        raise ValueError(f"expert_action_output_divisors must be positive, one per action dimension, got {divisors}.")
    divided = dict(flat_params)
    heads = 0
    for key, value in flat_params.items():
        parts = [str(part) for part in key]
        if "velocity_heads" not in parts or parts[-1] not in ("kernel", "bias"):
            continue
        if not any(part in ("mot_experts", "mot_target_experts") for part in parts):
            continue
        if value.shape[-1] != divisor_array.shape[0]:
            raise ValueError(
                f"{'/'.join(parts)} has {value.shape[-1]} outputs, but expert_action_output_divisors has "
                f"{divisor_array.shape[0]} entries."
            )
        # A restored leaf may be a jax.Array sharded over hosts, which only jnp can divide in place.
        xp = np if isinstance(value, np.ndarray) else jnp
        divided[key] = (value.astype(xp.float32) / xp.asarray(divisor_array)).astype(value.dtype)
        heads += 1
    if heads == 0:
        raise ValueError("expert_action_output_divisors is set, but the loaded experts hold no velocity head.")
    return divided


@dataclasses.dataclass(frozen=True)
class VideoModelAndExpertsWarmStartWeightLoader(WeightLoader):
    """Warm-start a joint video model with MoT experts from two joint training checkpoints.

    The backbone except its experts comes from the video model's checkpoint (`video_params_path`), and so do the PDD
    heads (`pdd_heads`) of a destination that has them, which the video model's checkpoint must then hold (a PDD
    student's). The destination must hold no other parameters outside `backbone` (no VAE, EMA target backbone or value
    function). The experts (`backbone/mot_experts`) come from a run that trained them (`experts_params_path`), on that
    video model or on another one with the same architecture: an experts run whose own frozen trunk differs is how
    experts move onto a fine-tuned video model. The experts' run may have built a truncated backbone or no video head,
    and may hold experts the destination drops (e.g. a value expert): only the destination's experts are read, matched
    by position. The destination's Polyak target experts (`backbone/mot_target_experts`) come from the experts' run as
    well, which must hold them. Every destination leaf must be in its source with the same shape; nothing is freshly
    initialized.

    The experts must have been trained under this code's token position convention: `experts_params_path`'s assets
    must record it (`checkpoint_markers.save_token_position_convention`), as a checkpoint saved before the record
    does not. The video model's checkpoint needs a record only when its copy includes other tokens the convention
    places (see `JointCheckpointWarmStartWeightLoader`).

    `expert_action_output_divisors`, one per action dimension, divides the flow expert's velocity head (each output
    column of its kernel and its bias, in every copy the destination holds) as it is loaded. A run whose action
    statistics widen each dimension's quantile scale by that factor around the same centers then computes the same
    actions as the experts' run did with its own statistics (see `divide_velocity_head_outputs`).
    """

    video_params_path: str
    experts_params_path: str
    expert_action_output_divisors: tuple[float, ...] | None = None
    # Regular expressions over destination parameter paths ("backbone/mot_experts/..."): the expert parameters they
    # fully match keep their fresh initialization instead of being read. For experts moved to an action or proprio
    # space of another width (the action embedder's input kernel, the velocity heads, a new proprio encoder); every
    # other expert parameter is still read.
    fresh_expert_param_patterns: tuple[str, ...] = ()

    def load(self, params: at.Params) -> at.Params:
        backbone_reference = dict(params["backbone"])
        if "mot_experts" not in backbone_reference:
            raise ValueError("VideoModelAndExpertsWarmStartWeightLoader needs a destination with MoT experts.")
        if self.fresh_expert_param_patterns and self.expert_action_output_divisors is not None:
            raise ValueError("expert_action_output_divisors rescales a read velocity head; fresh heads are not read.")
        _require_tokens_trained_under_current_token_positions(self.experts_params_path)
        experts_reference = {"mot_experts": backbone_reference.pop("mot_experts")}
        if "mot_target_experts" in backbone_reference:
            experts_reference["mot_target_experts"] = backbone_reference.pop("mot_target_experts")
        fresh_patterns = [re.compile(pattern) for pattern in self.fresh_expert_param_patterns]

        def is_fresh(path: str) -> bool:
            return any(pattern.fullmatch(path) for pattern in fresh_patterns)

        if fresh_patterns:
            flat_experts_reference = flax.traverse_util.flatten_dict(experts_reference)
            fresh_paths = [
                key for key in flat_experts_reference if is_fresh("/".join(str(part) for part in ("backbone", *key)))
            ]
            if not fresh_paths:
                raise ValueError(
                    f"fresh_expert_param_patterns {self.fresh_expert_param_patterns} match no expert parameter."
                )
            experts_reference = flax.traverse_util.unflatten_dict(
                {key: value for key, value in flat_experts_reference.items() if key not in fresh_paths}
            )
        video_reference = {"backbone": backbone_reference}
        if "pdd_heads" in params:
            video_reference["pdd_heads"] = params["pdd_heads"]
        video_params = restore_joint_critic_params(self.video_params_path, restore_reference=video_reference)
        video_backbone = video_params["backbone"]
        _require_copied_tokens_trained_under_current_token_positions(
            self.video_params_path, {"backbone": video_backbone}, params, copies_value_function=False
        )
        experts_backbone = restore_joint_critic_params(
            self.experts_params_path, restore_reference={"backbone": experts_reference}
        )["backbone"]
        if "mot_target_experts" in experts_reference and "mot_target_experts" not in experts_backbone:
            raise ValueError(
                f"The experts checkpoint {self.experts_params_path} holds no Polyak target experts "
                "(backbone/mot_target_experts) for the destination's: they would start as a copy of freshly "
                "initialized experts instead of the restored ones."
            )
        flat_loaded_params = {
            _normalize_key(("backbone", *key)): value
            for key, value in flax.traverse_util.flatten_dict(video_backbone).items()
        }
        for module in experts_reference:
            flat_loaded_params.update(
                (_normalize_key(("backbone", module, *key)), value)
                for key, value in flax.traverse_util.flatten_dict(experts_backbone[module]).items()
            )
        if self.expert_action_output_divisors is not None:
            flat_loaded_params = divide_velocity_head_outputs(flat_loaded_params, self.expert_action_output_divisors)
        if "pdd_heads" in params:
            if "pdd_heads" not in video_params:
                raise ValueError(
                    f"The destination has PDD heads, but the video model's checkpoint {self.video_params_path} holds "
                    "none."
                )
            flat_loaded_params.update(
                (_normalize_key(("pdd_heads", *key)), value)
                for key, value in flax.traverse_util.flatten_dict(video_params["pdd_heads"]).items()
            )
        rng_state_pattern = re.compile(_RNG_STATE_PATTERN)
        for key, reference_value in flax.traverse_util.flatten_dict(params).items():
            path = "/".join(str(part) for part in key)
            # None leaves (norms without an affine) and module RNG state are held by no checkpoint.
            if reference_value is None or rng_state_pattern.fullmatch(path):
                continue
            if is_fresh(path):
                continue
            loaded_value = flat_loaded_params.get(_normalize_key(key))
            if loaded_value is None:
                raise ValueError(f"No warm-start source holds {path}.")
            if loaded_value.shape != reference_value.shape:
                raise ValueError(
                    f"{path} has shape {loaded_value.shape} in its warm-start source, but {reference_value.shape} in "
                    "the destination."
                )
        loaded_params = flax.traverse_util.unflatten_dict(flat_loaded_params)
        kept_initialized = (rng_state_pattern.pattern, *self.fresh_expert_param_patterns)
        missing_regex = "|".join(f"(?:{pattern})" for pattern in kept_initialized)
        return _merge_params(loaded_params, params, missing_regex=missing_regex)


def _normalize_key(key: tuple[Any, ...]) -> tuple[Any, ...]:
    """Normalize a flattened dict key by converting string numeric keys to integers.

    Orbax restores checkpoint dicts with string keys ('0', '1') while nnx.Sequential
    uses integer keys (0, 1). This normalizes both to integers for matching.
    """
    result = []
    for part in key:
        if isinstance(part, str) and part.isdigit():
            result.append(int(part))
        else:
            result.append(part)
    return tuple(result)


def _assert_restores_every_parameter(
    loaded_params: at.Params, params: at.Params, *, loader_name: str, source_paths: Sequence[str]
) -> None:
    """Raise unless every parameter of `params` has a same-shaped counterpart in `loaded_params`.

    Keys match as `_merge_params` matches them. A `None` leaf of `params` (a norm without affine parameters) has
    nothing to restore and is skipped, as is module RNG state, which no checkpoint holds. A `None` leaf of
    `loaded_params` holds no array, so it counts as missing for a parameter that is one: `_merge_params` would keep
    that parameter's fresh initialization.
    """
    rng_state_pattern = re.compile(_RNG_STATE_PATTERN)
    loaded_shapes = {
        _normalize_key(key): None if value is None else tuple(value.shape)
        for key, value in flax.traverse_util.flatten_dict(loaded_params).items()
    }
    missing_paths = []
    mismatched_paths = []
    for key, reference_value in flax.traverse_util.flatten_dict(params).items():
        if reference_value is None:
            continue
        path = "/".join(str(part) for part in key)
        if rng_state_pattern.fullmatch(path):
            continue
        normalized_key = _normalize_key(key)
        if loaded_shapes.get(normalized_key) is None:
            missing_paths.append(path)
        elif loaded_shapes[normalized_key] != tuple(reference_value.shape):
            mismatched_paths.append(
                f"{path} (checkpoint {loaded_shapes[normalized_key]}, model {tuple(reference_value.shape)})"
            )
    if not (missing_paths or mismatched_paths):
        return
    shown_limit = 10
    problems = []
    if missing_paths:
        problems.append(f"{len(missing_paths)} missing from the checkpoints, e.g. {missing_paths[:shown_limit]}")
    if mismatched_paths:
        problems.append(f"{len(mismatched_paths)} with a different shape, e.g. {mismatched_paths[:shown_limit]}")
    raise ValueError(
        f"{loader_name} would leave model parameters unrestored; sources {list(source_paths)} have "
        + "; ".join(problems)
        + ". Restore from a checkpoint that holds these parameters with the model's shapes, or change the model so "
        "that it does not build them."
    )


def _merge_params(loaded_params: at.Params, params: at.Params, *, missing_regex: str) -> at.Params:
    """Merges the loaded parameters with the reference parameters.

    Args:
        loaded_params: The parameters to merge.
        params: The reference parameters.
        missing_regex: A regex pattern for keys that should be merged from the reference parameters
            when missing or when shapes don't match.

    Returns:
        A new dictionary with the merged parameters.
    """
    flat_ref = flax.traverse_util.flatten_dict(params)
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params)

    # Normalize numeric key types while preserving reference keys in the result.
    norm_to_ref_key = {_normalize_key(k): k for k in flat_ref}
    norm_to_loaded_val = {_normalize_key(k): v for k, v in flat_loaded.items()}

    pattern = re.compile(missing_regex)

    result = {}
    for norm_key, orig_ref_key in norm_to_ref_key.items():
        ref_val = flat_ref[orig_ref_key]
        key_str = "/".join(str(part) for part in _normalize_key(orig_ref_key))

        if norm_key in norm_to_loaded_val:
            loaded_val = norm_to_loaded_val[norm_key]
            # None-valued leaves come from e.g. FP32LayerNorm with elementwise_affine=False;
            # both sides must be None for the merge to be a no-op.
            if loaded_val is None or ref_val is None:
                result[orig_ref_key] = ref_val
                continue
            if loaded_val.shape != ref_val.shape and pattern.fullmatch(key_str):
                result[orig_ref_key] = ref_val
            else:
                result[orig_ref_key] = (
                    loaded_val.astype(ref_val.dtype) if loaded_val.dtype != ref_val.dtype else loaded_val
                )
        elif pattern.fullmatch(key_str):
            result[orig_ref_key] = ref_val

    return flax.traverse_util.unflatten_dict(result)
