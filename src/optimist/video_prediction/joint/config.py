"""Configuration of the joint video prediction + value + action-flow models."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
from typing import TYPE_CHECKING, Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np

import optimist.shared.nnx_utils as nnx_utils
from optimist.value_functions import base_value_functions as _value_fn
from optimist.value_functions.value_function import IQLReadoutValueFunctionConfig
from optimist.value_functions.value_function import MCValueFunctionConfig
from optimist.video_prediction import latent_descriptors as _descriptors
from optimist.video_prediction.backbones.ltx import LtxBackboneSpec
from optimist.video_prediction.joint import mesh as _mesh
from optimist.video_prediction.joint import pdd as _pdd
from optimist_core import array_typing as at
from optimist_core import past_samples as _past_samples

if TYPE_CHECKING:
    from optimist.video_prediction.joint.model import JointVideoModel

# Layout of the unified 16D state: left and right EEF positions, left and right xyzw orientation
# quaternions, then the two gripper openings.
UNIFIED_STATE_DIM = 16
UNIFIED_STATE_LEFT_POSITION_SLICE = slice(0, 3)
UNIFIED_STATE_RIGHT_POSITION_SLICE = slice(3, 6)
UNIFIED_STATE_LEFT_ORIENTATION_SLICE = slice(6, 10)
UNIFIED_STATE_RIGHT_ORIENTATION_SLICE = slice(10, 14)
UNIFIED_STATE_GRIPPER_SLICE = slice(14, 16)
# Layout of the unified 20D action: the arm dims followed by the two commanded gripper openings.
UNIFIED_ACTION_DIM = 20
UNIFIED_ACTION_GRIPPER_SLICE = slice(18, 20)
# A gripper value above this threshold is on the "open" side (the unified convention is [0, 1] with 1 = open); a
# commanded gripper on the other side of it from the achieved one marks a gripper event.
GRIPPER_SIDE_THRESHOLD = 0.5
# Widths of the expert proprio parts: per-arm gravity directions, and one relative pose (a position, then the first two
# columns of a rotation matrix), which is also the right gripper's pose in the left gripper's frame.
EXPERT_PROJECTED_GRAVITY_DIM = 6
EXPERT_RELATIVE_POSE_DIM = 9
# Width of the experts' UMI proprio at the current step (grippers, then each gripper's pose in the other's frame)
# and per history lag (each arm's past pose in its current frame, the past inter-gripper poses, the past grippers).
EXPERT_UMI_PROPRIO_CURRENT_DIM = 20
EXPERT_UMI_PROPRIO_PER_LAG_DIM = 38
# Width of one history lag under the "chronological_own_motion" variant, which keeps each arm's past pose in its
# current frame and the past grippers and leaves out the past inter-gripper poses.
EXPERT_UMI_PROPRIO_OWN_MOTION_PER_LAG_DIM = 20
# The gripper openings in those features: the first columns of the current step and the last of every history row.
EXPERT_UMI_PROPRIO_GRIPPER_DIM = 2
# Batch key of the mask that flags the state-history lags reaching before an episode start.
STATE_HISTORY_IS_PAD_KEY = "state_history_is_pad"

# How the action expert reads a state history. "chronological" lists the history rows oldest first and follows them
# with the current-step token, centers every feature on the middle of its 1st-to-99th percentile range and reads
# statistics that leave out the rows before an episode start. "chronological_own_motion" is "chronological" with
# narrower rows: each row holds only the arm's own past motion and the past grippers, 20 columns instead of 38. The
# current-step token is the same in both. "legacy_by_lag" is the layout of the first UMI state-history experts: the
# current-step token first, then the rows most recent first, own-motion blocks centered on "no motion" and statistics
# over every row.
StateHistoryVariant = Literal["chronological", "legacy_by_lag", "chronological_own_motion"]


@dataclasses.dataclass(frozen=True)
class StateHistoryLayout:
    """Where the rows and the current-step features of a UMI state history sit, for one `StateHistoryVariant`.

    `lag_seconds` are the lags in ascending order, as `StateHistorySpec` states them. The history rows follow
    `row_lags`, most recent first for "legacy_by_lag" and oldest first for the chronological variants: the loader's
    `observation/state_history`, its pad mask, the latent bundles, the wire rows of a serving request and the
    `proprio_prefix_lags` tokens all share that order. The flat feature vector is `[current, row_0, ..., row_n-1]` for
    "legacy_by_lag" and `[row_0, ..., row_n-1, current]` for the chronological variants, which is also the column
    order of the frozen statistics.

    A row has `lag_dim` columns: the 38 of `expert_umi_proprio_features` for "legacy_by_lag" and "chronological", and
    for "chronological_own_motion" the 20 that `row_features` selects from them, `[left in current left, right in
    current right, past grippers]`.
    """

    variant: StateHistoryVariant
    lag_seconds: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.variant not in get_args(StateHistoryVariant):
            raise ValueError(
                f"The state-history variant must be one of {get_args(StateHistoryVariant)}, got {self.variant!r}."
            )

    @property
    def is_legacy(self) -> bool:
        return self.variant == "legacy_by_lag"

    @property
    def is_own_motion(self) -> bool:
        return self.variant == "chronological_own_motion"

    @property
    def lag_dim(self) -> int:
        """The number of columns of one history row in the flat feature vector and in `proprio_prefix_lags`."""
        return EXPERT_UMI_PROPRIO_OWN_MOTION_PER_LAG_DIM if self.is_own_motion else EXPERT_UMI_PROPRIO_PER_LAG_DIM

    @property
    def row_lags(self) -> tuple[float, ...]:
        """The lag, in seconds before the current step, of each history row, in row order."""
        return self.lag_seconds if self.is_legacy else tuple(reversed(self.lag_seconds))

    @property
    def row_order(self) -> Literal["most_recent_first", "oldest_first"]:
        return "most_recent_first" if self.is_legacy else "oldest_first"

    @property
    def prefix_order(self) -> Literal["by_lag", "chronological"]:
        """The token order of the flow expert's `MoTProprioPrefixSpec`."""
        return "by_lag" if self.is_legacy else "chronological"

    @property
    def sampler(self) -> _past_samples.StateHistorySampler:
        """How a client reads the rows off its recorded ticks; the by-lag models keep their interpolation."""
        return "legacy_linear_interpolation" if self.is_legacy else "nearest"

    @property
    def num_rows(self) -> int:
        return len(self.lag_seconds)

    @property
    def feature_dim(self) -> int:
        return EXPERT_UMI_PROPRIO_CURRENT_DIM + self.lag_dim * self.num_rows

    @property
    def current_start(self) -> int:
        """First column of the current-step features in the flat feature vector."""
        return 0 if self.is_legacy else self.lag_dim * self.num_rows

    def row_start(self, row_index: int) -> int:
        """First column of history row `row_index` (in row order) in the flat feature vector."""
        offset = EXPERT_UMI_PROPRIO_CURRENT_DIM if self.is_legacy else 0
        return offset + self.lag_dim * row_index

    def own_motion_slices(self) -> tuple[slice, ...]:
        """The columns of each row's two own-history blocks: an arm's past pose in its current frame."""
        slices = []
        for row_index in range(self.num_rows):
            start = self.row_start(row_index)
            slices.append(slice(start, start + EXPERT_RELATIVE_POSE_DIM))
            slices.append(slice(start + EXPERT_RELATIVE_POSE_DIM, start + 2 * EXPERT_RELATIVE_POSE_DIM))
        return tuple(slices)

    def row_features(self, rows: at.Float[at.ArrayLike, "*b rows 38"]) -> at.Float[at.ArrayLike, "*b rows lag_dim"]:
        """The columns of the 38-wide rows of `expert_umi_proprio_features` that this variant reads.

        "legacy_by_lag" and "chronological" read every column, so their rows are returned as given.
        "chronological_own_motion" keeps each arm's past pose in its current frame (columns 0 to 18) and the past
        grippers (columns 36 to 38) and drops the past inter-gripper poses between them.
        """
        if not self.is_own_motion:
            return rows
        rows = jnp.asarray(rows)
        if rows.shape[-1] != EXPERT_UMI_PROPRIO_PER_LAG_DIM:
            raise ValueError(
                f"History rows must end in {EXPERT_UMI_PROPRIO_PER_LAG_DIM} columns before the {self.variant} "
                f"variant selects its own, got shape {rows.shape}."
            )
        pose = EXPERT_RELATIVE_POSE_DIM
        own_motion = rows[..., : 2 * pose]
        grippers = rows[..., 4 * pose :]
        return jnp.concatenate([own_motion, grippers], axis=-1)

    def flatten(
        self, current: at.Float[at.ArrayLike, "*b 20"], rows: at.Float[at.ArrayLike, "*b rows lag_dim"]
    ) -> at.Float[at.Array, "*b features"]:
        """The flat feature vector of the current-step features and the history rows, in this layout's column order.

        `rows` already hold this variant's `lag_dim` columns (`row_features` selects them).
        """
        current = jnp.asarray(current)
        rows = jnp.asarray(rows)
        expected_rows_shape = (self.num_rows, self.lag_dim)
        if current.shape[-1] != EXPERT_UMI_PROPRIO_CURRENT_DIM or tuple(rows.shape[-2:]) != expected_rows_shape:
            raise ValueError(
                f"UMI features of {self.num_rows} lags take current features ending in "
                f"{EXPERT_UMI_PROPRIO_CURRENT_DIM} and rows ending in {expected_rows_shape}, got shapes "
                f"{current.shape} and {rows.shape}."
            )
        flat_rows = jnp.reshape(rows, (*current.shape[:-1], self.num_rows * self.lag_dim))
        parts = (current, flat_rows) if self.is_legacy else (flat_rows, current)
        return jnp.concatenate(parts, axis=-1)

    def unflatten(
        self, features: at.Float[at.ArrayLike, "*b features"]
    ) -> tuple[at.Float[at.Array, "*b 20"], at.Float[at.Array, "*b rows lag_dim"]]:
        """Split a flat feature vector, scaled or not, into the current-step features and one row per history lag.

        The inverse of `flatten`. The scaling acts on each column alone, so scaled features split the same way.
        """
        features = jnp.asarray(features)
        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"UMI proprio features for {self.num_rows} lags must end in {self.feature_dim} values, got shape "
                f"{features.shape}."
            )
        current_dim = EXPERT_UMI_PROPRIO_CURRENT_DIM
        rows_width = self.num_rows * self.lag_dim
        if self.is_legacy:
            current, flat_rows = features[..., :current_dim], features[..., current_dim:]
        else:
            flat_rows, current = features[..., :rows_width], features[..., rows_width:]
        rows = jnp.reshape(flat_rows, (*features.shape[:-1], self.num_rows, self.lag_dim))
        return current, rows

    def without_grippers(
        self, current: at.Float[at.ArrayLike, "*b 20"], rows: at.Float[at.ArrayLike, "*b rows lag_dim"]
    ) -> tuple[at.Float[at.Array, "*b 20"], at.Float[at.Array, "*b rows lag_dim"]]:
        """`current` and `rows` (as `unflatten` returns them, scaled or not) with every gripper opening set to zero:
        the current step's grippers and each row's past grippers."""
        gripper_dim = EXPERT_UMI_PROPRIO_GRIPPER_DIM
        current, rows = jnp.asarray(current), jnp.asarray(rows)
        if current.shape[-1] != EXPERT_UMI_PROPRIO_CURRENT_DIM or rows.shape[-1] != self.lag_dim:
            raise ValueError(
                f"Expected current-step features ending in {EXPERT_UMI_PROPRIO_CURRENT_DIM} and rows ending in "
                f"{self.lag_dim}, got shapes {current.shape} and {rows.shape}."
            )
        return current.at[..., :gripper_dim].set(0.0), rows.at[..., -gripper_dim:].set(0.0)

    def feature_groups(self) -> tuple[tuple[str, slice], ...]:
        """The named, contiguous column groups of the flat feature vector, in column order.

        A row's groups are named for its lag's rank among the ascending `lag_seconds` (`lag1_...` is the most recent
        lag), so a name means the same lag in every variant. A "chronological_own_motion" row has no inter-gripper
        groups.
        """
        start = self.current_start
        pose = EXPERT_RELATIVE_POSE_DIM
        current_groups = [
            ("gripper", slice(start, start + 2)),
            ("right_in_left", slice(start + 2, start + 2 + pose)),
            ("left_in_right", slice(start + 2 + pose, start + EXPERT_UMI_PROPRIO_CURRENT_DIM)),
        ]
        pose_block_names = ("left_in_current_left", "right_in_current_right")
        if not self.is_own_motion:
            pose_block_names += ("right_in_left", "left_in_right")
        row_groups: list[tuple[str, slice]] = []
        for row_index in range(self.num_rows):
            lag_rank = row_index + 1 if self.is_legacy else self.num_rows - row_index
            row_start = self.row_start(row_index)
            for offset, name in enumerate(pose_block_names):
                block_start = row_start + pose * offset
                row_groups.append((f"lag{lag_rank}_{name}", slice(block_start, block_start + pose)))
            gripper_start = row_start + len(pose_block_names) * pose
            row_groups.append((f"lag{lag_rank}_gripper", slice(gripper_start, gripper_start + 2)))
        return tuple(current_groups + row_groups) if self.is_legacy else tuple(row_groups + current_groups)

    def data_contract(self) -> dict[str, object]:
        """The state-history layout the experts read, as stamped on latent bundles and bound into dataset cache keys.

        Lags before the episode start keep the repeated first frame as their row but are flagged under `is_pad_key`, so
        a consumer can ignore them instead of reading a static history. Version 2 is the by-lag layout and version 3
        the chronological one, whose `lag_seconds` stay ascending while its rows run oldest first. Both chronological
        variants carry version 3: the contract describes the raw states, lags, row order and pad mask a bundle holds,
        which are the same, and `chronological_own_motion` only selects fewer columns of the features built from them
        inside the model. It is a different numbering from the versions of the statistics files.
        """
        return {
            "version": 2 if self.is_legacy else 3,
            "lag_seconds": list(self.lag_seconds),
            "row_order": self.row_order,
            "state_dim": UNIFIED_STATE_DIM,
            "episode_start": "padding_mask",
            "is_pad_key": STATE_HISTORY_IS_PAD_KEY,
            "normalization": "state_stats_and_clip",
        }


# Where the backbone places the tokens that are not part of the video (the MoT experts' tokens, the main backbone's
# candidate-action tokens). A checkpoint's weights are trained for one
# convention, and tokens at other positions load into the same shapes without any error, so a config records the
# convention its weights were trained under and the model refuses to build under any other than the one the pinned
# maxdiffusion implements. Observation, video and text positions are not part of the convention.
# "pose_times_in_state_cell": every such token sits in the one cell just past the video grid, at the time of the pose it
# holds (maxdiffusion `models/joint/engine.py`); change this value together with that rule.
TOKEN_POSITION_CONVENTION = "pose_times_in_state_cell"
# The rule before it: each expert had its own row of cells, with candidate actions in column 0 and chunk steps at
# `i / action_steps_per_second` instead of `(i + 1) / action_steps_per_second`. No code builds a model under it; it
# only labels the configs whose checkpoints were trained that way.
LEGACY_TOKEN_POSITION_CONVENTION = "per_expert_cells"
TokenPositionConvention = Literal["pose_times_in_state_cell", "per_expert_cells"]


def require_current_token_positions_recorded(recorded: str | None, *, source: str) -> None:
    """Raise unless `recorded`, the convention a checkpoint's assets record, is the one this code implements.

    None means the checkpoint records no convention, which says nothing about the one it was trained under: a checkpoint
    saved before the record existed was trained under `LEGACY_TOKEN_POSITION_CONVENTION`, but one saved by training code
    that does not write the record (a branch that predates it) may have been trained under the current convention.
    `checkpoint_markers.attest_token_position_convention` records the convention of a checkpoint whose training code
    is known.
    """
    if recorded == TOKEN_POSITION_CONVENTION:
        return
    if recorded is None:
        finding = (
            "records no token position convention. It was saved either before the record existed (trained under the "
            f"{LEGACY_TOKEN_POSITION_CONVENTION!r} convention) or by training code that does not write it (which may "
            f"have trained under {TOKEN_POSITION_CONVENTION!r}), and nothing in it says which"
        )
        remedy = (
            f"If the training code that saved it placed those tokens under {TOKEN_POSITION_CONVENTION!r}, attest that "
            "with `optimist.training.checkpoint_markers.attest_token_position_convention`. Otherwise retrain them, or "
            "run the code the checkpoint was trained with."
        )
    else:
        finding = f"records the {recorded!r} token position convention"
        remedy = "Retrain them, or run the code the checkpoint was trained with."
    raise ValueError(
        f"{source} {finding}, but this code places the tokens that are not part of the video (experts, candidate "
        f"actions) under {TOKEN_POSITION_CONVENTION!r}. Weights trained under another "
        f"convention would load into the same shapes and silently read other positions. {remedy} A video model "
        "without such tokens is unaffected: the video, observation and text positions did not change."
    )


# The MoT architecture config is owned by maxdiffusion (an optional extra). Import the spec
# type for the `mot_config` annotation: tyro's `get_type_hints` resolves that annotation
# against this module global, so it must exist at runtime. Falling back to `Any` keeps
# `import optimist.training.config` working without the maxd extra (tyro narrows `Any` to
# `type(default)` when a joint video config is actually selected, which needs maxd present anyway).
# The proprio prefix spec comes from the same import for `resolved_mot_config`, which only runs with maxdiffusion
# present.
try:
    from maxdiffusion.models.joint.mot_config import MoTProprioPrefixSpec as _MoTProprioPrefixSpec
    from maxdiffusion.models.joint.mot_config import MoTSpec as _MoTSpec
except ModuleNotFoundError:
    _MoTProprioPrefixSpec = Any
    _MoTSpec = Any

# Names of the three MoT value experts an `IQLReadoutValueFunctionConfig` model needs: Q, V and Q's Polyak target
# (see `JointVideoModelConfig._validate_iql_value_experts`).
IQL_Q_EXPERT_NAME = "q"
IQL_V_EXPERT_NAME = "v"
IQL_TARGET_Q_EXPERT_NAME = "q_target"
IQL_VALUE_EXPERT_NAMES = (IQL_Q_EXPERT_NAME, IQL_V_EXPERT_NAME, IQL_TARGET_Q_EXPERT_NAME)


@dataclasses.dataclass(frozen=True)
class ActionHistorySpec:
    """The executed actions the action expert reads, one clean token per step ahead of its noised chunk.

    The `steps` poses reached before the current one are built like the chunk on its step grid, so the rows are chunk
    deltas in the frame of the data's action space (`StateActionSpaceSpec.chunk_delta_frame`). `frame` restates that
    frame at the model: `validate_history_contract` refuses data whose action space names another one, so it documents
    the frame the model reads and cannot select a different one. The flow expert's `clean_prefix_steps` is derived
    from `steps` by `resolved_mot_config`.
    """

    steps: int
    frame: Literal["base", "wrist"]


@dataclasses.dataclass(frozen=True)
class StateHistorySpec:
    """The state history the action expert reads: the current step's clean proprio token and one per lag.

    `lag_seconds` are the past times before the current step (ascending) whose UMI features the expert reads, scaled
    by the frozen statistics at `scaling_path` (see `umi_proprio.write_expert_umi_proprio_statistics`).
    `encoder_hidden_dim` is the hidden width of the MLPs that embed the tokens. `variant` picks the row order, the
    centering of the features and the statistics file version (see `StateHistoryVariant` and `StateHistoryLayout`); it
    has no default, so a config states which history it reads. The flow expert's `proprio_prefix` is derived from these
    by `resolved_mot_config`.
    """

    lag_seconds: tuple[float, ...]
    scaling_path: str
    encoder_hidden_dim: int
    variant: StateHistoryVariant
    # The expert reads no gripper opening: the current step's grippers and every row's past grippers are zeroed after
    # scaling (`StateHistoryLayout.without_grippers`), in training and serving alike. The token widths are unchanged,
    # so experts trained with grippers warm-start as they are.
    hide_grippers: bool = False

    @property
    def layout(self) -> StateHistoryLayout:
        return StateHistoryLayout(variant=self.variant, lag_seconds=tuple(self.lag_seconds))


@dataclasses.dataclass(frozen=True)
class ExpertHistoryConfig:
    """What the action (flow) expert reads of the past: executed actions, a state history, both, or neither.

    `expert` names the reading expert; None means the model's single flow expert. History tokens are read by a flow
    expert only. MaxDiffusion's `MoTSpec` admits at most one flow expert, so a non-None `expert` can name only that
    expert (naming a value expert or an unknown one is refused).
    """

    action: ActionHistorySpec | None = None
    state: StateHistorySpec | None = None
    expert: str | None = None


@dataclasses.dataclass(frozen=True)
class JointVideoModelConfig:
    """Config for joint video prediction + Q-value estimation + action flow on a pretrained video DiT.

    `backbone` picks the pretrained video model (its DiT, VAE, text conditioning and pretraining schedule); the
    other fields apply to every backbone unless marked otherwise (per-latent prompts and hiding absent grippers are
    LTX-only). Videos arrive as raw composite frames in the batch (`observation_video`, `prediction_video`) and are
    VAE-encoded inside `compute_loss`, unless `external_video_latents` supplies them already encoded. Each value head
    reads a readout token, the backbone's or a MoT value expert's; a state value V(s) exists only as the V expert of
    `IQLReadoutValueFunctionConfig`.
    """

    value_function_config: _value_fn.BaseValueFunctionConfig | None = None

    backbone: LtxBackboneSpec = dataclasses.field(default_factory=LtxBackboneSpec)

    # Text / proprio configuration.
    action_dim: int = 7
    action_horizon: int = 12
    proprio_dim: int | None = None  # When set, backbone's `proprio_encoder` is used.
    # Feed the two gripper dimensions of the unified 16D `Observation.state` (indices 14 and 15) to
    # every MoT expert through its own zero-initialized encoder: `expert_proprio` on the flow expert
    # and `value_expert_proprio` on the value expert. Independent of `proprio_dim`, which conditions
    # the main backbone on the full state. Requires a MoT flow expert (validated in `__post_init__`).
    action_gripper_conditioning: bool = False
    # Arm-pose features appended to that expert proprio, computed from the absolute EEF poses of the
    # state, so the data config must leave the state's pose dims unnormalized:
    # - the direction of gravity in each wrist's frame;
    expert_projected_gravity_conditioning: bool = False
    # - the right gripper's position and rotation-6D orientation in the left gripper's frame.
    expert_relative_gripper_pose_conditioning: bool = False
    # When set, every MoT expert's vector proprio is the batch `state` itself, of this width, as the data config
    # normalized it, instead of the unified 16D state's gripper and arm-pose features: for experts whose state space
    # uses a different layout. The state dims listed in `expert_state_proprio_hidden_dims`
    # are zeroed, so the experts can be kept from reading a gripper opening. Excludes the gripper conditionings above
    # and a state history.
    expert_state_proprio_dim: int | None = None
    expert_state_proprio_hidden_dims: tuple[int, ...] = ()
    # The left and right gripper dims of the batch state that `video_gripper_conditioning` reads, for a state laid out
    # otherwise than the unified 16D one (whose grippers are `UNIFIED_STATE_GRIPPER_SLICE`); set with
    # `expert_state_proprio_dim`, whose width the state then has.
    state_gripper_dims: tuple[int, int] | None = None
    # What the flow expert reads of the past (see `ExpertHistoryConfig`). Its `action` part feeds the executed actions
    # to the expert as clean tokens ahead of the noised chunk (maxdiffusion's `clean_prefix_steps`). Its `state` part
    # replaces the expert's gripper and arm-pose proprio with UMI-relative features of the state and of a state
    # history at `state.lag_seconds` before the current step (in the row order of `StateHistoryLayout`). The features
    # are relative poses, so the data config must leave the whole state unnormalized; that part is mutually exclusive
    # with the two arm-pose extensions above, which it supersedes. The flow expert reads the current-step features as
    # one clean token and every history lag as a token of its own (maxdiffusion's `MoTProprioPrefixSpec`). Both specs
    # are derived into the flow expert's `MoTExpertSpec` by `resolved_mot_config`, so `mot_config` itself leaves
    # `clean_prefix_steps` and `proprio_prefix` unset. A lag reaching before the episode start is flagged as padding
    # (`expert_state_history_contract`) and hidden from attention.
    expert_history: ExpertHistoryConfig = dataclasses.field(default_factory=ExpertHistoryConfig)
    # Condition the main video backbone on those same two gripper dimensions and nothing else, as
    # one zero-initialized token placed per `video_gripper_conditioning_mode`. Mutually exclusive with
    # `proprio_dim`: both set the backbone's single proprio input.
    video_gripper_conditioning: bool = False
    # Where that gripper token goes. "observation_token" appends it to the observation stream, where
    # the video tokens, the candidate-action tokens and every MoT expert attend to it through the
    # observation K/V. "cross_attention" appends it to the main backbone's text cross-attention
    # context, the way `proprio_dim` conditions on the full state; MoT experts build their own
    # context from the raw text, so they do not attend to it.
    video_gripper_conditioning_mode: Literal["observation_token", "cross_attention"] = "observation_token"
    # Hide the "cross_attention" gripper token from the samples whose state has no gripper openings (NaN, which only
    # loaders whose `_may_lack_gripper_openings` holds emit): they read their text alone. Off, a non-finite state
    # reaches the model as it is. Only the main backbone's token is hidden, so MaxDiffusion requires MoT experts to have
    # a vector proprio of their own (`expert_proprio_dim`); it refuses a flow expert reading UMI proprio tokens too.
    mask_absent_grippers: bool = False

    # Composite video dimensions (raw pixel). Must match whatever
    # `ImageViewConfig.composite_height` / `composite_width` the dataset emits.
    pixel_height: int = 256
    pixel_width: int = 448
    pred_num_frames: int = 17
    obs_num_frames: int = 1

    dtype: str = "bfloat16"
    # "dreamzero" applies one random crop and color jitter consistently across each clip;
    # "dreamzero_color" applies only the color jitter, for composites whose cameras were cropped
    # individually before tiling.
    video_augmentation: Literal["none", "dreamzero", "dreamzero_color"] = "none"
    # Training batches carry precomputed `observation_latents`, `video_latents` and (with
    # `mask_padded_frames`) `video_latents_is_pad` instead of pixel clips. Their producer has already
    # applied `video_augmentation` and the joint obs+pred encode, so the train step runs neither;
    # latents must come from a training config with the same `TrainConfig.video_latent_encoding_fingerprint`.
    external_video_latents: bool = False
    # The external latents include `next_observation_latents`: the observation latents at the end of the prediction
    # video, encoded from its last frames (see `latents.encode_successor_observation_latents`). A value function that
    # bootstraps from the state at the end of a transition reads them.
    external_successor_observation_latents: bool = False
    # Build the frozen VAE. A trainer fed external latents that never generates video can leave it out; video
    # generation and every online encode need it.
    include_vae: bool = True

    # 0.0 disables CFG; > 0.0 enables. Applies to `generate_latents` (video generation) only.
    classifier_free_guidance_scale: float = 0.0
    # LTX-2's guidance rescale for `generate_latents`, in [0, 1]: the guided clean-sample estimate is rescaled
    # to the per-sample standard deviation of the conditional one and blended with the unrescaled estimate by
    # this weight, which counters the oversaturation strong guidance causes. 0.0 disables it.
    classifier_free_guidance_rescale: float = 0.0
    # Guidance away from an extra branch that sees a full window of zero-valued actions (see
    # `generate_latents`); 0.0 disables. Only valid for zero-duration action conditioning on a
    # model trained with `video_action_conditioning_durations_seconds`: a nonzero value makes every
    # `generate_latents` call that does not pass `action_conditioning_duration_seconds=0.0` raise.
    zero_action_guidance_scale: float = 0.0

    # CFG scale for action sampling (`sample_actions`/`generate_actions`), independent of
    # `classifier_free_guidance_scale` above, so guiding video generation never guides action
    # sampling. 0.0 leaves action sampling unguided.
    action_classifier_free_guidance_scale: float = 0.0

    # Probability of replacing a training prompt with the unconditional embedding.
    cfg_dropout_prob: float = 0.0

    # Give each observation and prediction latent the prompt active over its own frames, with up to this many
    # distinct prompts per clip, instead of the start frame's prompt for the whole clip. The data then packs the
    # prompts into `text_embeddings` (the start frame's first) and adds `latent_text_masks` and
    # `latent_text_slots`; the video branch's cross-attention reads each latent's own prompt. None keeps one prompt
    # per clip. LTX backbones only.
    num_latent_text_slots: int | None = None
    # Prompt packing: within each group of `latent_text_group_size` consecutive samples (one device's batch, so
    # packing stays on the device), the backbone packs the prompts each stream's latents read into at most
    # `latent_text_observation_capacity` / `latent_text_video_capacity` prompts, so its text work follows the prompts
    # in use rather than `num_latent_text_slots`. A latent whose prompt does not fit reads the previous latent's. A
    # None capacity holds every slot (no packing).
    latent_text_group_size: int = 1
    latent_text_observation_capacity: int | None = None
    latent_text_video_capacity: int | None = None
    # Distinct prompts per group that the frozen text connector reads, shared by both streams.
    latent_text_connector_capacity: int | None = None
    # Distinct prompts one sample's latents read within a stream; a latent beyond it reads the previous latent's.
    # None allows as many as the sample has slots.
    latent_text_prompts_per_sample: int | None = None
    # Whether the history latents read their own prompts too; False gives them the current frame's.
    latent_text_history_prompts: bool = True

    # Loss weighting.
    video_loss_weight: float = 1.0
    value_loss_weight: float = 1.0
    mask_padded_frames: bool = True
    # Hide the composite tiles of the cameras a sample does not have (`Transition.camera_present`, from a data
    # config's `ABSENT_CAMERA` slots): their latent tokens leave the video loss and every attention's keys, the main
    # backbone's and the experts'. `camera_tile_layout` must be the data's `ImageViewConfig.tile_layout`, and each
    # tile must span whole latent tokens. The prediction view's presence flags also mask the observation latents, so
    # both views need the same camera layout. Off, the model ignores `camera_present`.
    mask_absent_cameras: bool = False
    camera_tile_layout: Literal["row", "fastwam"] = "row"
    # Zero what the model derives from an arm a sample's dataset records nothing for (`Transition.arm_present`, from a
    # data config's `absent_arms`): the flow expert's noised action input in that arm's dimensions, and the experts'
    # proprio features computed from it (its wrist-frame gravity and the cross-arm gripper pose). The data pipeline
    # zeroes the arm's state and action inputs and the action loss skips its dimensions. Needs the unified 20D action
    # space, and excludes `expert_history.state`, whose features read the whole state and its history
    # unmasked. Off, the model ignores `arm_present`.
    mask_absent_arms: bool = False

    # Which frames each observation latent is encoded from (see `latent_descriptors`). The default
    # encodes the current frame alone; longer lists add history latents as extra obs tokens. The
    # offsets they reference define the `observation_video` view (`obs_history_offsets`).
    obs_latent_descriptors: tuple[_descriptors.VaeEncodeDescriptor, ...] = _descriptors.DEFAULT_OBS_LATENT_DESCRIPTORS

    # Which frames each prediction latent is encoded from; None encodes the anchor frame and the
    # prediction frames in one causal VAE call. The emitted latents are the flow-matching targets and must cover only future offsets,
    # which snap onto `prediction_video_offsets`.
    pred_latent_descriptors: tuple[_descriptors.VaeEncodeDescriptor, ...] | None = None

    num_cameras: int = 1

    # When True, a video token attends to action tokens iff its latent's earliest covered offset
    # (seconds, from `prediction_video_offsets` or the prediction descriptors) is within the action
    # window: `num_video_conditioning_action_steps / fps`, the time spanned by executing the
    # conditioning actions, or each sample's conditioning duration under a duration mixture.
    # Supported on both the single-backbone path (via its candidate-action stream) and MoT (via
    # the readout-free base action sub-stream).
    video_conditions_on_actions: bool = False

    # A separate, longer action sequence may condition video without changing
    # the value/action-flow prediction horizon above. The single backbone carries it
    # as one readout-free candidate, so its steps share one positional sequence and
    # attend to each other; that stream then serves only video conditioning, which
    # rules out the value loss. MoT experts size themselves from the
    # backbone's chunk, so under MoT the sequence must be exactly `action_horizon`
    # long. Under a duration mixture the full sequence spans the longest duration, and
    # each sample keeps the leading `round(duration / longest * video_conditioning_action_horizon)`
    # steps, drawing its duration with the paired probability.
    video_conditioning_action_horizon: int | None = None
    video_action_conditioning_durations_seconds: tuple[float, ...] = ()
    video_action_conditioning_probabilities: tuple[float, ...] = ()

    # Per-frame timestamps (seconds) of the prediction video, exactly matching
    # the `ImageViewConfig.offsets` of the dataset's "prediction_video" view.
    # Required when `video_conditions_on_actions=True` or `pred_latent_descriptors` is set.
    prediction_video_offsets: tuple[float, ...] = ()

    # Conditioning-mode ladder: what occupies the experts' video-token slot in the expert-only forward. With a video
    # loss, "dataset_t0" and "noise_tmax" need `joint_expert_pass == "separate"` or `action_flow_batch_size` (the
    # experts' conditioning video is not the video loss's).
    #   "none":       no video tokens (video_latents=None) — byte-identical to a
    #                 value-only forward with no video source.
    #   "dataset_t0": dataset future frames at timestep 0 in training — VAE-encoded on the fly,
    #                 or read directly from the latents a latent-queue bundle supplies (optionally forward-noised per
    #                 `expert_video_conditioning_noise_probability`); externally supplied
    #                 generated future latents at timestep 0 at inference.
    #   "noise_tmax": fresh Gaussian noise at the scheduler's max timestep, in both
    #                 training and inference (no dataset frames).
    #   "joint_denoising": the video loss's own forward, so the flow expert reads the future noised at the video
    #                 loss's timestep while its actions carry their own noise level
    #                 (`action_timestep_coupling`); inference denoises video and actions together
    #                 (`sample_video_and_actions`). Trains no value function.
    # Any mode other than "none" REQUIRES a MoTSourceSpec(stream="video") on some expert.
    expert_video_conditioning: Literal["none", "dataset_t0", "noise_tmax", "joint_denoising"] = "none"
    # Under "joint_denoising", how the flow expert's training noise level relates to the video's: drawn from the
    # action scheduler independently of it, or equal to it (as a fraction of each scheduler's range).
    action_timestep_coupling: Literal["independent", "tied"] = "independent"
    # Per-example probability that a "dataset_t0" future is forward-noised before the expert reads
    # it, at a timestep drawn from the video training schedule (`train_shift` /
    # `num_train_timesteps`) so the expert sees the corruption levels the video branch trains on.
    # Zero keeps every dataset future clean at t=0. Validation (`train=False`) and inference always
    # read clean futures at t=0.
    expert_video_conditioning_noise_probability: float = 0.0
    # How the MoT experts' forward relates to the video-denoising forward when the video loss trains too:
    #   "folded":   the experts ride the video forward, so they read the noised video the backbone is
    #               denoising. Requires an `expert_video_conditioning` of "none" while the video loss is on.
    #   "separate": the video forward carries no expert (no candidate actions, no flow inputs), and the experts
    #               run through the expert-only forward on the same backbone parameters, conditioned as
    #               `expert_video_conditioning` says and reading only the leading blocks their depth needs. With
    #               stop-gradient sources the expert losses then never update the backbone, which trains on the
    #               video loss alone. This is how a frozen-backbone expert recipe is trained jointly with the
    #               video model it was trained against.
    # "separate" excludes `action_flow_batch_size` and `expert_video_conditioning="joint_denoising"`, which are the
    # other two ways the experts' video-token slot combines with the video loss.
    joint_expert_pass: Literal["folded", "separate"] = "folded"
    # Per-example probability, in training only, that the action-flow expert cannot attend to the main
    # backbone's video (future) tokens and predicts from the current observation alone. Validation and
    # inference keep the future visible.
    flow_expert_future_dropout_probability: float = 0.0

    # Build only the first `backbone_feature_depth` main-backbone blocks and no video output head,
    # so an expert that reads a truncated backbone prefix (`MoTExpertSpec.num_layers`) trains without
    # the unused blocks ever entering the parameter tree or HBM. Such a model cannot generate video
    # (`generate_latents` raises); requires MoT and no video loss.
    backbone_feature_depth: int | None = None

    # Parallel Decoding Distillation (see `joint/pdd.py`): the model carries one output head per grid interval. With
    # `pdd.distill` it is a student distilled into a few-step, guidance-free sampler and trains only through
    # `compute_pdd_loss`; without it the heads are already distilled and stay as they are, and the model trains
    # through its ordinary loss.
    pdd: _pdd.PddConfig | None = None

    # Offset of the RL next observation, in seconds (= action_horizon / action_fps). When set, the data pipeline
    # also loads `next_observation_video`, the observation history shifted by this offset.
    next_state_offset_seconds: float | None = None

    # Mixture-of-Transformers experts. When set, the backbone carries MoT experts: the single-backbone
    # shared-stream value tokens are dropped and named expert streams host the action/readout tokens
    # instead; velocity-only forwards (generation) skip the experts by passing
    # actions=None UNLESS `video_conditions_on_actions` is set, in which case the real action chunk is
    # piped uniformly so the base action sub-stream conditions the video branch.
    # The architecture config is owned by maxdiffusion (`models.joint.mot_config.MoTSpec`); optimist
    # passes it through and consumes the canonical `JointOutput` fields. Roles are fixed
    # by expert `modulation`: the single `adaln` expert (`MoTSpec` allows at most one) is the
    # flow/action expert, and a `clean` expert is a value expert whose readout feeds a value
    # head. There is one value expert, found by its modulation, except under
    # `IQLReadoutValueFunctionConfig`, whose three are found by name (`IQL_*_EXPERT_NAME`).
    mot_config: _MoTSpec | None = None

    # The token position convention the weights of this config's experts and other non-video tokens were trained
    # under (see `TOKEN_POSITION_CONVENTION`). A model that carries such tokens builds only under the current one, so
    # a config whose weights were trained under the legacy convention records it and refuses to build, train or serve.
    token_position_convention: TokenPositionConvention = TOKEN_POSITION_CONVENTION

    # Capability flag: this model predicts action chunks via a flow (diffusion-style) head.
    # MoT-agnostic by design (a future non-MoT action-flow model can set it). Gates the
    # action-flow schedulers, the BC flow-loss branch, and `generate_actions`/`sample_actions`.
    # Under MoT it is a biconditional with "mot_config has an adaln expert" (validated in
    # __post_init__).
    predict_actions: bool = False

    # Flow-matching BC loss + scheduler knobs. Action training uses pi0.5's Beta(1.5, 1)
    # timestep distribution (the video's own under tied `action_timestep_coupling`) and unweighted
    # flow MSE, so `flow_train_shift` does not affect training: it is the action inference shift
    # unless `flow_validation_shift` overrides it. `flow_num_train_timesteps` sets the timestep
    # scale of both schedules.
    flow_loss_weight: float = 1.0
    flow_train_shift: float = 5.0
    flow_validation_shift: float | None = None
    flow_num_train_timesteps: int = 1000
    flow_validation_num_steps: int = 20
    # How the flow expert learns action chunks. "flow": flow matching on noised chunks, sampled by Euler integration.
    # "l1_regression": the expert reads an all-zero chunk at the maximum timestep, where flow matching's input is pure
    # noise, and its prediction x_t - sigma * velocity (the negated velocity) is the chunk itself, trained with an L1
    # loss and sampled in one forward. A flow checkpoint already predicts the mean chunk there, so it warm-starts the
    # regression.
    action_objective: Literal["flow", "l1_regression"] = "flow"
    # Train the action-flow expert on this many evenly spaced samples of each batch while the video loss trains on
    # the whole batch. The subset reads its own `expert_video_conditioning` video, run block by block inside the video
    # loss's forward, which lets "dataset_t0" and "noise_tmax" combine with a video loss. None folds the flow expert
    # into the video forward.
    action_flow_batch_size: int | None = None

    # When True, mask repeat-last padded action steps (per episode end) in the BC
    # loss via a per-step valid-weighted mean; requires `Transition.action_is_pad`
    # (fail-fast in the flow branch if the flag is set but the mask is absent).
    # Off by default: the BC loss then averages uniformly over all action steps.
    mask_padded_actions: bool = False

    # Extra flow-matching MSE over the two unified gripper action dims (raw values in [0, 1], never
    # normalized), added on top of the uniform all-dims flow loss with this weight. Requires the unified
    # 20D bimanual action space and the "flow" action objective on the whole batch (not `action_flow_batch_size`).
    gripper_flow_loss_weight: float = 0.0
    # Multiplier on the whole flow loss (base + gripper term) of samples whose first
    # `gripper_event_window_steps` non-padded action steps command a gripper on the other side of 0.5 from
    # the current achieved gripper. 1.0 disables it, in which case the window must be None; any other
    # value requires the window and a unified gripper-conditioned (16D) state.
    gripper_event_flow_loss_multiplier: float = 1.0
    gripper_event_window_steps: int | None = None

    # Mesh configuration.
    # Single-device runs resolve to (1, 1, 1, 1); a v5e-128 pod resolves to
    # (1, 1, 128, 1) under these defaults.
    mesh_axes: tuple[str, ...] = ("data", "fsdp", "context", "tensor")
    ici_data_parallelism: int = 1
    ici_fsdp_parallelism: int = 1
    ici_context_parallelism: int = -1
    ici_tensor_parallelism: int = 1

    def __post_init__(self) -> None:
        if self.token_position_convention not in get_args(TokenPositionConvention):
            raise ValueError(
                f"token_position_convention must be one of {get_args(TokenPositionConvention)}, got "
                f"{self.token_position_convention!r}."
            )
        self._validate_pdd()
        if self.action_objective != "flow" and not self.predict_actions:
            raise ValueError(f"action_objective={self.action_objective!r} trains the flow expert: set predict_actions.")
        if self.num_latent_text_slots is not None and self.num_latent_text_slots < 1:
            raise ValueError(f"num_latent_text_slots must be positive, got {self.num_latent_text_slots}.")
        if self.num_latent_text_slots is None and (
            self.latent_text_group_size != 1
            or self.latent_text_observation_capacity is not None
            or self.latent_text_video_capacity is not None
            or self.latent_text_connector_capacity is not None
            or self.latent_text_prompts_per_sample is not None
            or not self.latent_text_history_prompts
        ):
            raise ValueError("The latent_text_* settings apply only with num_latent_text_slots set.")
        if self.action_gripper_conditioning and (self.mot_config is None or not self.predict_actions):
            raise ValueError("action_gripper_conditioning requires a MoT action-flow expert.")
        if (
            self.expert_projected_gravity_conditioning or self.expert_relative_gripper_pose_conditioning
        ) and not self.action_gripper_conditioning:
            raise ValueError(
                "expert_projected_gravity_conditioning and expert_relative_gripper_pose_conditioning extend the "
                "experts' gripper conditioning, so they require action_gripper_conditioning."
            )
        self._validate_expert_history()
        if self.expert_state_proprio_dim is not None:
            if self.mot_config is None or not self.predict_actions:
                raise ValueError("expert_state_proprio_dim requires a MoT action-flow expert.")
            if (
                self.action_gripper_conditioning
                or self.proprio_dim is not None
                or self.expert_history.state is not None
            ):
                raise ValueError(
                    "expert_state_proprio_dim makes the batch state the experts' whole vector proprio; it excludes "
                    "action_gripper_conditioning, proprio_dim and expert_history.state."
                )
            if self.video_gripper_conditioning != (self.state_gripper_dims is not None):
                raise ValueError(
                    "With expert_state_proprio_dim the state is not the unified 16D one, so video_gripper_conditioning "
                    "needs state_gripper_dims to find its grippers, and state_gripper_dims needs "
                    "video_gripper_conditioning."
                )
            indexed_dims = (*self.expert_state_proprio_hidden_dims, *(self.state_gripper_dims or ()))
            if self.expert_state_proprio_dim <= 0 or any(
                not 0 <= dim < self.expert_state_proprio_dim for dim in indexed_dims
            ):
                raise ValueError(
                    f"expert_state_proprio_hidden_dims {self.expert_state_proprio_hidden_dims} and state_gripper_dims "
                    f"{self.state_gripper_dims} must index the {self.expert_state_proprio_dim}-wide state."
                )
        elif self.expert_state_proprio_hidden_dims or self.state_gripper_dims is not None:
            raise ValueError(
                "expert_state_proprio_hidden_dims and state_gripper_dims apply only with expert_state_proprio_dim."
            )
        if self.video_gripper_conditioning and self.proprio_dim is not None:
            raise ValueError("video_gripper_conditioning and proprio_dim both set the backbone's proprio input.")
        if self.video_gripper_conditioning_mode == "cross_attention" and not self.video_gripper_conditioning:
            raise ValueError("video_gripper_conditioning_mode='cross_attention' requires video_gripper_conditioning.")
        if self.mask_absent_grippers and not (
            self.video_gripper_conditioning and self.video_gripper_conditioning_mode == "cross_attention"
        ):
            raise ValueError(
                "mask_absent_grippers hides the gripper token of video_gripper_conditioning in its 'cross_attention' "
                "mode; set both."
            )
        if self.mask_absent_grippers and self.mot_config is not None and self.expert_proprio_dim is None:
            raise ValueError(
                "With mask_absent_grippers, MoT experts need their own vector proprio (expert_proprio_dim), as "
                "MaxDiffusion requires: the mask hides only the main backbone's gripper token, and an expert with "
                "neither its own vector nor proprio tokens reads the backbone's proprio unmasked. MaxDiffusion also "
                "refuses a flow expert reading UMI proprio tokens (expert_history.state), which has no "
                "vector. Give the experts action_gripper_conditioning with a vector expert proprio, or turn "
                "mask_absent_grippers off where the data guarantees a finite state."
            )
        if not 0.0 <= self.cfg_dropout_prob <= 1.0:
            raise ValueError(f"cfg_dropout_prob must be in [0, 1], got {self.cfg_dropout_prob}.")
        if self.cfg_dropout_prob > 0 and self.backbone.uncond_text_embeddings_path is None:
            raise ValueError("cfg_dropout_prob > 0 requires backbone.uncond_text_embeddings_path.")
        if self.external_successor_observation_latents and not self.external_video_latents:
            raise ValueError("external_successor_observation_latents needs external_video_latents.")
        if not self.include_vae and not self.external_video_latents:
            raise ValueError(
                "include_vae=False requires external_video_latents: training encodes video online otherwise."
            )
        if not 0.0 <= self.classifier_free_guidance_rescale <= 1.0:
            raise ValueError(
                f"classifier_free_guidance_rescale must be in [0, 1], got {self.classifier_free_guidance_rescale}."
            )
        if self.action_classifier_free_guidance_scale < 0.0:
            raise ValueError(
                f"action_classifier_free_guidance_scale must be >= 0, got {self.action_classifier_free_guidance_scale}."
            )
        # Unlike cfg_dropout_prob, action CFG's negative embedding can come from EITHER
        # `uncond_text_embeddings_path` OR a per-call negative (`Observation.negative_text_embeddings`
        # in `sample_actions`, `batch['negative_text_embeddings']` in `generate_actions`), so a
        # missing `uncond_text_embeddings_path` is not a config-time error here — `sample_actions`/
        # `generate_actions` fail fast at call time if neither source is present.
        if bool(self.video_action_conditioning_durations_seconds) != bool(self.video_action_conditioning_probabilities):
            raise ValueError("Video action-conditioning durations and probabilities must be configured together.")
        if self.video_action_conditioning_durations_seconds:
            if not self.video_conditions_on_actions:
                raise ValueError("Mixed video action conditioning requires video_conditions_on_actions=True.")
            if self.video_conditioning_action_horizon is None:
                raise ValueError("Mixed video action conditioning requires video_conditioning_action_horizon.")
            if len(self.video_action_conditioning_durations_seconds) != len(
                self.video_action_conditioning_probabilities
            ):
                raise ValueError("Video action-conditioning durations and probabilities must have equal length.")
            if any(duration < 0 for duration in self.video_action_conditioning_durations_seconds):
                raise ValueError("Video action-conditioning durations must be non-negative.")
            if max(self.video_action_conditioning_durations_seconds) <= 0:
                raise ValueError("At least one video action-conditioning duration must be positive.")
            if any(probability < 0 for probability in self.video_action_conditioning_probabilities):
                raise ValueError("Video action-conditioning probabilities must be non-negative.")
            if not np.isclose(sum(self.video_action_conditioning_probabilities), 1.0):
                raise ValueError("Video action-conditioning probabilities must sum to 1.")
        if self.mot_config is not None:
            # Roles are fixed by `modulation`: `clean` experts are value experts and the single
            # `adaln` expert (MoTSpec enforces <=1) is the flow expert.
            value_experts = [expert for expert in self.mot_config.experts if expert.modulation == "clean"]
            flow_experts = [expert for expert in self.mot_config.experts if expert.modulation == "adaln"]
            # The checks below read the one value expert; the three of an IQL readout value function are
            # checked by `_validate_iql_value_experts`.
            if len(value_experts) > 1 and not isinstance(self.value_function_config, IQLReadoutValueFunctionConfig):
                raise ValueError(
                    f"mot_config has {len(value_experts)} clean (value) experts; only IQLReadoutValueFunctionConfig "
                    "reads more than one (Q, V and Q's Polyak target)."
                )
            # `predict_actions` is the MoT-agnostic capability flag; under MoT it MUST agree
            # with the presence of a flow (adaln) expert, else `run_action_flow` / `generate_actions`
            # would fault on the unpopulated `action_velocity` (see `_action_velocity`).
            if self.predict_actions != bool(flow_experts):
                raise ValueError(
                    f"predict_actions={self.predict_actions} must match the presence of a flow (adaln) expert in "
                    f"mot_config (found {len(flow_experts)})."
                )
            if flow_experts and any(source.stream == "action" for source in flow_experts[0].attention_sources):
                raise ValueError(
                    "a flow expert cannot attend main-backbone candidate-action tokens because "
                    "action generation supplies only noised actions"
                )
            if not value_experts and not flow_experts:
                raise ValueError(
                    "mot_config requires a consumed expert: a clean (value) and/or an adaln (flow) expert."
                )
            # The value expert's own `MoTExpertSpec` is the source of truth for how it
            # conditions on actions; this validates internal consistency of that spec.
            if value_experts:
                from maxdiffusion.models.joint.mot_config import MoTSharedActionTokenInputSpec

                value_expert_spec = value_experts[0]
                token_inputs = value_expert_spec.token_inputs
                has_action_source = any(source.stream == "action" for source in value_expert_spec.attention_sources)
                has_shared_token_input = bool(token_inputs) and isinstance(
                    token_inputs[0], MoTSharedActionTokenInputSpec
                )
                if has_action_source:
                    if not self.video_conditions_on_actions:
                        raise ValueError(
                            "a value expert that attends main-backbone candidate-action K/V requires "
                            "video_conditions_on_actions=True"
                        )
                    if token_inputs:
                        raise ValueError(
                            "a value expert cannot both carry action token inputs and attend main-backbone "
                            "candidate-action K/V"
                        )
                else:
                    if self.video_conditions_on_actions and not has_shared_token_input:
                        raise ValueError(
                            "a value expert that carries action tokens with video_conditions_on_actions=True "
                            "requires a shared action token input (MoTSharedActionTokenInputSpec)"
                        )
                    if not self.video_conditions_on_actions and has_shared_token_input:
                        raise ValueError("a shared (base) value token input requires video_conditions_on_actions=True.")
            if value_experts:
                value_expert = value_experts[0]
                value_network_config = getattr(self.value_function_config, "network_config", None)
                if value_network_config is None:
                    value_network_config = getattr(self.value_function_config, "q_network_config", None)
                value_head_feature_dim = getattr(value_network_config, "feature_dim", None)
                if value_head_feature_dim is not None and value_head_feature_dim != value_expert.hidden_dim:
                    raise ValueError(
                        f"value head feature_dim={value_head_feature_dim} must equal the value expert's "
                        f"hidden_dim={value_expert.hidden_dim}: under MoT the readout is at expert width, not the "
                        "backbone inner_dim."
                    )
        elif self.predict_actions:
            # No mot_config but predict_actions=True is reserved for a future non-MoT
            # action-flow model; not wired yet, so reject rather than leave the flag dead.
            raise ValueError("predict_actions=True requires mot_config (non-MoT action flow is not implemented).")
        if self.action_flow_batch_size is not None:
            if self.action_flow_batch_size <= 0:
                raise ValueError(f"action_flow_batch_size must be positive, got {self.action_flow_batch_size}.")
            if not (self.predict_actions and self.flow_loss_weight > 0 and self.video_loss_weight > 0):
                raise ValueError(
                    "action_flow_batch_size trains video and action flow together: it needs predict_actions, "
                    "flow_loss_weight > 0 and video_loss_weight > 0."
                )
            if self.value_function_config is not None:
                raise ValueError("action_flow_batch_size trains no value function.")
        # Conditioning-mode ladder: the video-source biconditional is load-bearing. A non-"none"
        # mode requires a MoTSourceSpec(stream="video") on some expert; mode "none" forbids one
        # (mode "none" passes video_latents=None, so a video source would trip the maxd
        # `assert k_video is not None` at trace time).
        mode = self.expert_video_conditioning
        has_video_source = self.mot_config is not None and any(
            source.stream == "video" for expert in self.mot_config.experts for source in expert.attention_sources
        )
        if mode != "none":
            if self.mot_config is None:
                raise ValueError("expert_video_conditioning != 'none' requires a mot_config.")
            if not has_video_source:
                raise ValueError(
                    f"expert_video_conditioning={mode!r} requires a MoTSourceSpec(stream='video') on some expert."
                )
            if mode == "joint_denoising":
                self._validate_joint_denoising()
            elif (
                self.video_loss_weight != 0.0
                and self.joint_expert_pass == "folded"
                and self.action_flow_batch_size is None
            ):
                raise ValueError(
                    "expert_video_conditioning modes with video_loss_weight > 0 need action_flow_batch_size unless "
                    "joint_expert_pass='separate': a folded expert reads the noised video the backbone denoises, not "
                    "the ladder's conditioning."
                )
        elif has_video_source:
            raise ValueError(
                "a MoTSourceSpec(stream='video') requires expert_video_conditioning != 'none' (mode 'none' passes "
                "video_latents=None, so the video-source assert would fire at trace time)."
            )
        if not 0.0 <= self.expert_video_conditioning_noise_probability <= 1.0:
            raise ValueError(
                "expert_video_conditioning_noise_probability must be in [0, 1], got "
                f"{self.expert_video_conditioning_noise_probability}."
            )
        if self.expert_video_conditioning_noise_probability > 0.0 and mode != "dataset_t0":
            raise ValueError(
                "expert_video_conditioning_noise_probability > 0 requires expert_video_conditioning='dataset_t0'."
            )
        if self.action_timestep_coupling != "independent" and mode != "joint_denoising":
            raise ValueError("action_timestep_coupling applies only to expert_video_conditioning='joint_denoising'.")
        self._validate_joint_expert_pass()
        self._validate_gripper_flow_loss()
        if not 0.0 <= self.flow_expert_future_dropout_probability <= 1.0:
            raise ValueError(
                "flow_expert_future_dropout_probability must be in [0, 1], got "
                f"{self.flow_expert_future_dropout_probability}."
            )
        if self.flow_expert_future_dropout_probability > 0.0 and not (
            self.mot_config is not None
            and any(
                expert.modulation == "adaln" and any(source.stream == "video" for source in expert.attention_sources)
                for expert in self.mot_config.experts
            )
        ):
            raise ValueError(
                "flow_expert_future_dropout_probability > 0 requires a flow expert with a "
                "MoTSourceSpec(stream='video') to drop."
            )
        if self.backbone_feature_depth is not None:
            if self.backbone_feature_depth <= 0:
                raise ValueError(f"backbone_feature_depth must be positive, got {self.backbone_feature_depth}.")
            if self.mot_config is None:
                raise ValueError("backbone_feature_depth requires a MoT expert.")
            if self.video_loss_weight != 0.0:
                raise ValueError("backbone_feature_depth requires action/value-only training with no video loss.")
            for expert in self.mot_config.experts:
                if expert.num_layers is not None and expert.num_layers > self.backbone_feature_depth:
                    raise ValueError(
                        f"expert {expert.name!r} has num_layers={expert.num_layers}, exceeding "
                        f"backbone_feature_depth={self.backbone_feature_depth}."
                    )
        # A value head is structurally EXPECTED for a MoT model with a clean (value) expert, and for a
        # non-MoT model that trains its single-backbone value stream; require value_function_config in
        # that case (fail-fast at config time). A video-only / flow-only config has neither.
        has_clean_value_expert = self.mot_config is not None and any(
            expert.modulation == "clean" for expert in self.mot_config.experts
        )
        trains_backbone_value_stream = self.mot_config is None and self.value_loss_weight > 0
        if (trains_backbone_value_stream or has_clean_value_expert) and self.value_function_config is None:
            raise ValueError(
                "value_function_config is required when a value path exists (a non-MoT model with "
                "value_loss_weight > 0, or MoT with a clean value expert)."
            )
        if isinstance(self.value_function_config, IQLReadoutValueFunctionConfig):
            self._validate_iql_value_experts()
        # video_conditions_on_actions (single-backbone via its candidate-action stream, or MoT via
        # the base action sub-stream) needs the per-frame offsets that define the action-eligibility window.
        if self.video_conditions_on_actions and not self.prediction_video_offsets:
            raise ValueError(
                "video_conditions_on_actions=True requires non-empty prediction_video_offsets "
                "(per-frame timestamps of the prediction video)."
            )
        self._validate_latent_descriptors()
        if self.external_successor_observation_latents:
            self._validate_successor_observation_frames()
        if self.mask_absent_arms and self.expert_history.state is not None:
            raise ValueError(
                "mask_absent_arms cannot be combined with expert_history.state: the UMI features read the "
                "whole state and its history whatever arm_present says, so an absent arm's placeholder poses and past "
                "states would reach the experts unmasked. Turn off one of the two."
            )
        if self.mask_absent_arms and self.action_dim != UNIFIED_ACTION_DIM:
            raise ValueError(
                f"mask_absent_arms needs the unified {UNIFIED_ACTION_DIM}D action space, "
                f"got action_dim={self.action_dim}."
            )
        if self.mask_absent_cameras and self.video_augmentation == "dreamzero":
            raise ValueError(
                "mask_absent_cameras needs each camera's tile in a fixed place, which the 'dreamzero' whole-composite "
                "crop moves; crop per camera (`CameraCropConfig`) and use 'dreamzero_color'."
            )
        self.backbone.validate(self)

    def _validate_pdd(self) -> None:
        """Reject every combination `pdd` does not define.

        A student under distillation (`pdd.distill`) is a video-only LTX model that trains through `compute_pdd_loss`.
        A model that only carries distilled heads trains through its ordinary loss, so MoT experts and action
        prediction are allowed on its frozen trunk. Its backbone may be feature-only, though only a full backbone can
        sample with the heads. Video action conditioning and a value function would change the trunk the heads were
        distilled on.
        """
        if self.pdd is None:
            if self.backbone.validation_solver == "pdd":
                raise ValueError(
                    "backbone.validation_solver='pdd' samples the video with PDD heads, but the model has no `pdd` "
                    "settings and so no heads. Set `pdd`, or choose another validation_solver."
                )
            return
        if self.pdd.distill:
            if (
                self.video_conditions_on_actions
                or self.mot_config is not None
                or self.value_function_config is not None
                or self.predict_actions
            ):
                raise ValueError(
                    "PDD distills a video-only model: it needs no video action conditioning, MoT experts, value "
                    "function or action prediction."
                )
            if self.backbone_feature_depth is not None:
                raise ValueError(
                    "PDD distills the video output head, and a feature-only backbone (backbone_feature_depth) builds "
                    "none: a student under distillation needs the full backbone."
                )
            return
        if self.video_conditions_on_actions or self.value_function_config is not None:
            raise ValueError(
                "A model carrying distilled PDD heads (pdd.distill=False) needs no video action conditioning or value "
                "function; MoT experts and action prediction are allowed."
            )

    def _validate_expert_history(self) -> None:
        """Reject every combination `expert_history` does not define.

        `mot_config` leaves `clean_prefix_steps` and `proprio_prefix` to `resolved_mot_config`, which derives them
        from `expert_history`, so the lags, the steps and the embedding width have one source and cannot disagree with
        the history the data loads. A value (clean) expert may sit beside either history; it never reads one.
        """
        history = self.expert_history
        if self.mot_config is not None:
            for expert in self.mot_config.experts:
                if expert.proprio_prefix is not None:
                    raise ValueError(
                        f"mot_config must leave proprio_prefix unset (expert {expert.name!r} sets one): with "
                        "expert_history.state it is derived from the state history's lags and embedding width, and "
                        "nothing else supplies the inputs of a proprio prefix."
                    )
                if expert.clean_prefix_steps != 0:
                    raise ValueError(
                        f"mot_config must leave clean_prefix_steps at 0 (expert {expert.name!r} sets "
                        f"{expert.clean_prefix_steps}): with expert_history.action it is derived from the action "
                        "history's steps."
                    )
        if history.action is None and history.state is None:
            if history.expert is not None:
                raise ValueError(
                    f"expert_history.expert={history.expert!r} names the expert that reads a history, but "
                    "expert_history has neither an action nor a state part."
                )
            return
        if history.state is not None:
            self._validate_state_history(history.state)
        if history.action is not None and history.action.steps <= 0:
            raise ValueError(f"expert_history.action.steps must be positive, got {history.action.steps}.")
        self._history_reader()

    def _validate_state_history(self, state: StateHistorySpec) -> None:
        if not self.action_gripper_conditioning:
            raise ValueError("expert_history.state requires action_gripper_conditioning.")
        if self.expert_projected_gravity_conditioning or self.expert_relative_gripper_pose_conditioning:
            raise ValueError(
                "expert_history.state replaces the experts' arm-pose proprio, so it excludes "
                "expert_projected_gravity_conditioning and expert_relative_gripper_pose_conditioning."
            )
        lags = state.lag_seconds
        if not isinstance(lags, tuple):
            raise ValueError(f"expert_history.state.lag_seconds must be a tuple of seconds, got {lags!r}.")
        if not lags:
            raise ValueError("expert_history.state requires non-empty lag_seconds.")
        # NaN fails every ordering comparison, so the finiteness check comes first.
        if not all(math.isfinite(lag) and lag > 0 for lag in lags) or any(
            later <= earlier for earlier, later in itertools.pairwise(lags)
        ):
            raise ValueError(
                f"expert_history.state.lag_seconds must be finite, positive and strictly increasing, got {lags}."
            )
        if not state.scaling_path:
            raise ValueError("expert_history.state requires a non-empty scaling_path.")
        width = state.encoder_hidden_dim
        if not isinstance(width, int) or width <= 0:
            raise ValueError(f"expert_history.state.encoder_hidden_dim must be a positive int, got {width!r}.")
        if state.variant not in get_args(StateHistoryVariant):
            raise ValueError(
                f"expert_history.state.variant must be one of {get_args(StateHistoryVariant)}, got {state.variant!r}."
            )

    def _history_reader(self) -> Any:
        """The flow expert (a `MoTExpertSpec` of `mot_config`) that reads `expert_history`.

        That is the expert `expert_history.expert` names, else the model's single flow expert. Raises when there is
        none, or when the named expert is not a flow expert (history tokens are read by the flow expert only).
        """
        history = self.expert_history
        if self.mot_config is None:
            raise ValueError("expert_history is read by a MoT flow (adaln) expert, but mot_config is unset.")
        experts = self.mot_config.experts
        if history.expert is None:
            flow_experts = [expert for expert in experts if expert.modulation == "adaln"]
            if not flow_experts:
                raise ValueError(
                    "expert_history is read by the model's single flow (adaln) expert, but mot_config has none."
                )
            if len(flow_experts) > 1:
                raise ValueError(
                    f"mot_config has {len(flow_experts)} flow (adaln) experts: name the one that reads "
                    "expert_history with expert_history.expert."
                )
            reader = flow_experts[0]
        else:
            named = [expert for expert in experts if expert.name == history.expert]
            if not named:
                raise ValueError(
                    f"expert_history.expert={history.expert!r} is not an expert of mot_config "
                    f"({[expert.name for expert in experts]})."
                )
            reader = named[0]
            if reader.modulation != "adaln":
                raise ValueError(
                    f"expert_history.expert={history.expert!r} is a {reader.modulation!r} expert: history tokens are "
                    "read by the action (flow) expert only."
                )
        return reader

    def _validate_gripper_flow_loss(self) -> None:
        if self.gripper_flow_loss_weight < 0:
            raise ValueError(f"gripper_flow_loss_weight must be non-negative, got {self.gripper_flow_loss_weight}.")
        if self.gripper_event_flow_loss_multiplier <= 0:
            raise ValueError(
                f"gripper_event_flow_loss_multiplier must be positive, got {self.gripper_event_flow_loss_multiplier}."
            )
        reweights_events = self.gripper_event_flow_loss_multiplier != 1.0
        if reweights_events != (self.gripper_event_window_steps is not None):
            raise ValueError(
                "gripper_event_window_steps must be set exactly when gripper_event_flow_loss_multiplier != 1, got "
                f"gripper_event_window_steps={self.gripper_event_window_steps} with "
                f"gripper_event_flow_loss_multiplier={self.gripper_event_flow_loss_multiplier}."
            )
        if self.gripper_event_window_steps is not None and not (
            1 <= self.gripper_event_window_steps <= self.action_horizon
        ):
            raise ValueError(
                f"gripper_event_window_steps must be in [1, action_horizon={self.action_horizon}], got "
                f"{self.gripper_event_window_steps}."
            )
        if self.gripper_flow_loss_weight == 0 and not reweights_events:
            return
        if not self.predict_actions or self.flow_loss_weight <= 0:
            raise ValueError("The gripper flow-loss knobs require predict_actions=True and flow_loss_weight > 0.")
        if self.action_objective != "flow":
            raise ValueError(
                "The gripper flow-loss knobs score the flow velocity, which action_objective="
                f"{self.action_objective!r} does not train as a velocity."
            )
        if self.action_flow_batch_size is not None:
            raise ValueError(
                "The gripper flow-loss knobs are not defined for action_flow_batch_size: the flow loss there scores "
                "a subset of the batch, which the gripper terms do not index."
            )
        if self.action_dim != UNIFIED_ACTION_DIM:
            raise ValueError(
                f"The gripper flow-loss knobs require the unified {UNIFIED_ACTION_DIM}D action space, got "
                f"action_dim={self.action_dim}."
            )
        if not (self.action_gripper_conditioning or self.video_gripper_conditioning):
            raise ValueError(
                "The gripper flow-loss knobs need the unified 16D state with its gripper dims, which "
                "action_gripper_conditioning or video_gripper_conditioning makes the loader emit."
            )

    def _validate_joint_expert_pass(self) -> None:
        """Reject every combination `joint_expert_pass="separate"` does not define.

        The separate pass needs the whole backbone for the video forward, so a feature-only backbone
        (`backbone_feature_depth`) cannot serve it; the experts' own `num_layers` bounds how many blocks
        their forward runs instead. Everything that would make the video forward read an expert or an
        action stream is rejected rather than approximated.
        """
        if self.joint_expert_pass == "folded":
            return
        if self.mot_config is None:
            raise ValueError("joint_expert_pass='separate' requires a mot_config.")
        if self.action_flow_batch_size is not None:
            raise ValueError(
                "joint_expert_pass='separate' and action_flow_batch_size both give the experts a forward of their own "
                "next to the video loss's: set one."
            )
        if self.video_loss_weight <= 0:
            raise ValueError("joint_expert_pass='separate' requires video_loss_weight > 0.")
        has_clean_value_expert = any(expert.modulation == "clean" for expert in self.mot_config.experts)
        trains_value = has_clean_value_expert and self.value_loss_weight > 0
        trains_flow = self.predict_actions and self.flow_loss_weight > 0
        if not (trains_value or trains_flow):
            raise ValueError(
                "joint_expert_pass='separate' requires an expert objective: a value expert with "
                "value_loss_weight > 0 or a flow expert with flow_loss_weight > 0."
            )
        if self.value_function_config is not None and not has_clean_value_expert:
            raise ValueError(
                "joint_expert_pass='separate' does not support a value readout on the main backbone: the video "
                "forward carries no candidate actions to read it from."
            )
        if self.value_function_config is not None and not isinstance(self.value_function_config, MCValueFunctionConfig):
            raise ValueError("joint_expert_pass='separate' supports only a Monte-Carlo value objective.")
        if self.video_conditions_on_actions:
            raise ValueError(
                "joint_expert_pass='separate' does not support video_conditions_on_actions: the video forward "
                "would need candidate actions, which also start the value expert."
            )
        if self.cfg_dropout_prob > 0:
            raise ValueError(
                "joint_expert_pass='separate' does not support cfg_dropout_prob > 0: a dropped prompt would "
                "reach the video forward and the expert forward independently."
            )
        if self.backbone_feature_depth is not None:
            raise ValueError(
                "joint_expert_pass='separate' requires the full-depth backbone: leave backbone_feature_depth "
                "unset and bound the experts' reach with MoTExpertSpec.num_layers."
            )

    def _validate_joint_denoising(self) -> None:
        """Validate "joint_denoising": the video loss's forward trains only the video and the flow expert, which reads
        its noisy future."""
        if self.action_objective != "flow":
            raise ValueError(
                "expert_video_conditioning='joint_denoising' denoises actions together with the video: it needs "
                f"action_objective='flow', got {self.action_objective!r}."
            )
        if not (self.predict_actions and self.flow_loss_weight > 0 and self.video_loss_weight > 0):
            raise ValueError(
                "expert_video_conditioning='joint_denoising' trains video and actions in one forward: it needs "
                "predict_actions, flow_loss_weight > 0 and video_loss_weight > 0."
            )
        assert self.mot_config is not None
        if any(expert.modulation != "adaln" for expert in self.mot_config.experts):
            raise NotImplementedError(
                "expert_video_conditioning='joint_denoising' supports only the flow expert; value experts reading "
                "the noisy future are not implemented."
            )
        if self.value_function_config is not None:
            raise NotImplementedError("expert_video_conditioning='joint_denoising' does not implement value functions.")
        unsupported = {
            "joint_expert_pass='separate'": self.joint_expert_pass == "separate",
            "action_flow_batch_size": self.action_flow_batch_size is not None,
            "expert_video_conditioning_noise_probability": self.expert_video_conditioning_noise_probability > 0,
            "flow_expert_future_dropout_probability": self.flow_expert_future_dropout_probability > 0,
            "video_conditions_on_actions": self.video_conditions_on_actions,
            "action_classifier_free_guidance_scale": self.action_classifier_free_guidance_scale > 0,
        }
        if set_fields := [name for name, is_set in unsupported.items() if is_set]:
            raise ValueError(f"expert_video_conditioning='joint_denoising' does not support {', '.join(set_fields)}.")

    def _validate_latent_descriptors(self) -> None:
        """Cross-check the descriptors against the fields that describe the loaded videos."""
        if self.pred_latent_descriptors is not None and len(self.prediction_video_offsets) != self.pred_num_frames:
            raise ValueError(
                f"pred_latent_descriptors resolve future offsets against prediction_video_offsets, which must "
                f"be set with one entry per prediction_video frame; got {len(self.prediction_video_offsets)} "
                f"offsets for pred_num_frames={self.pred_num_frames}."
            )
        layout = self.latent_layout  # Resolving validates the descriptors against each other.
        if self.obs_num_frames != len(layout.history_offsets):
            raise ValueError(
                f"obs_num_frames must equal the number of distinct history offsets the latent descriptors "
                f"reference ({len(layout.history_offsets)}: {layout.history_offsets}); got {self.obs_num_frames}. "
                f"The observation_video view must load exactly these second-offsets in ascending order."
            )

    def _validate_successor_observation_frames(self) -> None:
        """Check that the prediction video ends with the history frames of the observation at its end, which
        `latents.encode_successor_observation_latents` encodes as that observation's latents.

        The history offsets, shifted to end at the last prediction offset, must be the last prediction offsets, and
        the single observation descriptor must read the history frames in order and emit every latent: the successor
        encode reads those frames directly rather than through the descriptor's window.
        """
        layout = self.latent_layout
        history_offsets = layout.history_offsets
        num_history_frames = len(history_offsets)
        if len(self.prediction_video_offsets) < num_history_frames:
            raise ValueError(
                f"The prediction video's {len(self.prediction_video_offsets)} offsets cannot end with the "
                f"{num_history_frames} history frames of an observation."
            )
        successor_offsets = self.prediction_video_offsets[-num_history_frames:]
        expected_offsets = [
            offset + self.prediction_video_offsets[-1] - history_offsets[-1] for offset in history_offsets
        ]
        if not np.allclose(successor_offsets, expected_offsets, atol=1e-6):
            raise ValueError(
                f"The prediction video's last frames (offsets {successor_offsets}) are not the history frames of an "
                f"observation at its end ({expected_offsets})."
            )
        if len(layout.obs_descriptors) != 1:
            raise ValueError(
                f"Successor observation latents need a single observation descriptor, got {len(layout.obs_descriptors)}."
            )
        (obs_descriptor,) = layout.obs_descriptors
        descriptor_offsets = [offset for chunk in obs_descriptor.chunks for offset in chunk]
        if (
            len(descriptor_offsets) != num_history_frames
            or not np.allclose(descriptor_offsets, history_offsets, atol=1e-6)
            or tuple(obs_descriptor.emitted_slots) != tuple(range(len(obs_descriptor.chunks)))
        ):
            raise ValueError(
                "Successor observation latents are encoded from the history frames in order, every latent kept; the "
                f"observation descriptor reads offsets {descriptor_offsets} of the history {list(history_offsets)} and "
                f"emits slots {obs_descriptor.emitted_slots} of {len(obs_descriptor.chunks)}."
            )

    def _validate_iql_value_experts(self) -> None:
        """Check that the model fits an IQL readout value function (`IQLReadoutValueFunctionConfig`).

        Its MoT experts must be exactly three value experts, none reading actions (so no flow expert):
        `IQL_Q_EXPERT_NAME`, over the observation and the dataset's future video; `IQL_V_EXPERT_NAME`, over the
        observation alone, so that it scores a state before its future is known; and `IQL_TARGET_Q_EXPERT_NAME`, the
        Q expert's Polyak target. The three share one `hidden_dim`, the video loss is off and the experts see the
        dataset's future (`expert_video_conditioning="dataset_t0"`, `video_loss_weight=0`). The loss bootstraps from the
        successor observation's latents: external latents must include them (`external_successor_observation_latents`),
        since a batch that carries latents has no successor video to encode.
        """
        experts = {} if self.mot_config is None else {expert.name: expert for expert in self.mot_config.experts}
        expected_names = set(IQL_VALUE_EXPERT_NAMES)
        if set(experts) != expected_names:
            raise ValueError(
                f"IQLReadoutValueFunctionConfig needs exactly the MoT experts {sorted(expected_names)}, got "
                f"{sorted(experts)}."
            )
        if any(expert.reads_actions for expert in experts.values()):
            raise ValueError("The IQL value experts read no actions: give them no token inputs and no action source.")
        streams = {name: {source.stream for source in expert.attention_sources} for name, expert in experts.items()}
        if streams[IQL_Q_EXPERT_NAME] != {"obs", "video"} or streams[IQL_V_EXPERT_NAME] != {"obs"}:
            raise ValueError(
                f"The IQL {IQL_Q_EXPERT_NAME!r} expert attends the observation and the video, and the "
                f"{IQL_V_EXPERT_NAME!r} expert the observation alone; got {streams}."
            )
        if experts[IQL_TARGET_Q_EXPERT_NAME].polyak_target_of != IQL_Q_EXPERT_NAME:
            raise ValueError(
                f"The {IQL_TARGET_Q_EXPERT_NAME!r} expert must be the Polyak target of {IQL_Q_EXPERT_NAME!r}."
            )
        if experts[IQL_V_EXPERT_NAME].polyak_target_of is not None:
            raise ValueError(f"The {IQL_V_EXPERT_NAME!r} expert trains; it cannot be a Polyak target.")
        if any(expert.hidden_dim != experts[IQL_Q_EXPERT_NAME].hidden_dim for expert in experts.values()):
            raise ValueError("The IQL value experts share their heads' feature width: give them one hidden_dim.")
        if self.expert_video_conditioning != "dataset_t0" or self.video_loss_weight != 0.0:
            raise ValueError(
                "IQLReadoutValueFunctionConfig scores the dataset's future video without training on it: it needs "
                "expert_video_conditioning='dataset_t0' and video_loss_weight=0."
            )
        if self.external_video_latents and not self.external_successor_observation_latents:
            raise ValueError(
                "IQLReadoutValueFunctionConfig bootstraps from the state at the end of the prediction video: with "
                "external_video_latents it needs external_successor_observation_latents."
            )

    @property
    def latent_channels(self) -> int:
        return self.backbone.latent_channels

    @property
    def text_seq_len(self) -> int:
        return self.backbone.text_seq_len

    @property
    def text_dim(self) -> int:
        return self.backbone.text_dim

    @property
    def vae_temporal_downsample_factor(self) -> int:
        return self.backbone.vae_temporal_downsample_factor

    @property
    def vae_spatial_downsample_factor(self) -> int:
        return self.backbone.vae_spatial_downsample_factor

    @property
    def latent_layout(self) -> _descriptors.LatentDescriptorLayout:
        """The descriptors resolved to tensor positions. Recomputed from static config on each access."""
        return _descriptors.LatentDescriptorLayout.resolve(
            obs_descriptors=self.obs_latent_descriptors,
            pred_descriptors=self.pred_latent_descriptors,
            prediction_video_offsets=self.prediction_video_offsets,
            vae_temporal_downsample_factor=self.vae_temporal_downsample_factor,
        )

    @property
    def obs_history_offsets(self) -> tuple[float, ...]:
        """Second-offsets the `observation_video` view must load, ascending with 0.0 last."""
        return self.latent_layout.history_offsets

    @property
    def num_obs_latents(self) -> int:
        return self.latent_layout.num_obs_latents

    @property
    def image_view_offsets(self) -> dict[str, tuple[float, ...]]:
        """Second-offsets each composite video view must load, keyed by view output key.

        The observation view loads the descriptor history, the prediction view the grid (when
        set), and the next-state observation the same history shifted by one RL transition,
        since `_encode_obs_latents` applies the same descriptors at s'.
        """
        offsets = {"observation_video": self.obs_history_offsets}
        if self.prediction_video_offsets:
            offsets["prediction_video"] = self.prediction_video_offsets
        if self.next_state_offset_seconds is not None:
            offsets["next_observation_video"] = tuple(
                offset + self.next_state_offset_seconds for offset in self.obs_history_offsets
            )
        return offsets

    @property
    def num_video_latent_frames(self) -> int:
        """Latent frames in the prediction-video token stream."""
        num_pred_latents = self.latent_layout.num_pred_latents
        if num_pred_latents is not None:
            return num_pred_latents
        ds = self.vae_temporal_downsample_factor
        return (self.pred_num_frames + ds - 1) // ds

    def video_action_conditioning_visible_steps(self, duration_seconds: float) -> int:
        """Action steps of the video-conditioning window a generation at `duration_seconds` attends.

        Steps are scaled against the longest trained duration, so a duration shorter than the window
        hides the rows after this count; a caller supplying fewer real steps than this would have the
        model attend filler rows. Raises for a duration outside `[0, longest trained duration]`.
        """
        if self.video_conditioning_action_horizon is None or not self.video_action_conditioning_durations_seconds:
            raise ValueError("Only a model with a mixed-duration video action window has visible action steps.")
        max_duration = max(self.video_action_conditioning_durations_seconds)
        if not 0.0 <= duration_seconds <= max_duration:
            raise ValueError(f"duration_seconds must lie in [0.0, {max_duration}], got {duration_seconds}.")
        return round(duration_seconds / max_duration * self.video_conditioning_action_horizon)

    @property
    def video_latent_encoding_fingerprint(self) -> str:
        """Identifies the model-config fields that decide the latents and pad masks a latent-queue producer emits.

        Data-side inputs such as a camera crop are not covered: producers and the trainer stamp and
        compare `TrainConfig.video_latent_encoding_fingerprint`, which extends this one with them. The
        VAE weights are identified by the last two components of `vae_params_path` only, since
        producers and trainers can hold the same release checkpoint under different roots. The backbone
        family appends its own fields.
        """
        vae_params_identity = self.backbone.vae_params_path.rstrip("/").rsplit("/", 2)[-2:]
        fields = (
            self.obs_latent_descriptors,
            self.pred_latent_descriptors,
            self.obs_num_frames,
            self.pred_num_frames,
            self.prediction_video_offsets,
            self.pixel_height,
            self.pixel_width,
            self.latent_channels,
            self.dtype,
            self.backbone.vae_activation_dtype,
            self.video_augmentation,
            self.video_latent_decode_mode,
            self.mask_padded_frames,
            vae_params_identity,
            *self.backbone.fingerprint_fields(),
            # Appended only when set, which leaves the fingerprints of latent queues without successor latents
            # unchanged.
            *(("successor_observation_latents",) if self.external_successor_observation_latents else ()),
        )
        return hashlib.sha256(repr(fields).encode()).hexdigest()[:16]

    @property
    def video_latent_covered_positions(self) -> tuple[tuple[int, ...], ...]:
        """Per video latent, the `prediction_video` positions it covers."""
        covered_positions = self.latent_layout.pred_latent_covered_positions
        if covered_positions is not None:
            return covered_positions
        return _descriptors.uniform_chunk_positions(self.pred_num_frames, self.vae_temporal_downsample_factor)

    @property
    def video_latent_covered_offsets(self) -> tuple[tuple[float, ...], ...]:
        """Per video latent, the `prediction_video_offsets` entries (seconds) it covers."""
        covered_offsets = self.latent_layout.pred_latent_covered_offsets
        if covered_offsets is not None:
            return covered_offsets
        grid = self.prediction_video_offsets
        return tuple(
            tuple(grid[position] for position in chunk)
            for chunk in _descriptors.uniform_chunk_positions(len(grid), self.vae_temporal_downsample_factor)
        )

    @property
    def latent_covered_offsets(self) -> tuple[tuple[float, ...], ...]:
        """Per observation latent then per prediction latent, the frame offsets (seconds) it covers."""
        observation_offsets = tuple(
            descriptor.chunks[slot] for descriptor in self.obs_latent_descriptors for slot in descriptor.emitted_slots
        )
        if len(observation_offsets) != self.num_obs_latents:
            raise ValueError(
                f"Observation descriptors emit {len(observation_offsets)} latents, expected {self.num_obs_latents}."
            )
        return observation_offsets + self.video_latent_covered_offsets

    @property
    def latent_prompt_frame_offsets(self) -> tuple[tuple[float, ...], ...]:
        """Per latent, in `latent_covered_offsets` order, the frame offsets (seconds) whose prompts it reads.

        The last observation latent reads the current frame's prompt, which is the sample's prompt in slot 0: the
        backbone hands that latent's prompt to the experts and the value readout, and every other forward gives them
        slot 0. Without `latent_text_history_prompts` the earlier history latents read it too, so history subtasks take
        none of the slots the prediction latents' prompts need.
        """
        history_offsets = (
            self.latent_covered_offsets[: self.num_obs_latents - 1]
            if self.latent_text_history_prompts
            else ((0.0,),) * (self.num_obs_latents - 1)
        )
        return (*history_offsets, (0.0,), *self.video_latent_covered_offsets)

    @property
    def num_video_conditioning_action_steps(self) -> int:
        """Steps in the action sequence the backbone carries for video conditioning.

        `video_conditioning_action_horizon` when set, else the policy `action_horizon`.
        """
        if self.video_conditioning_action_horizon is None:
            return self.action_horizon
        return self.video_conditioning_action_horizon

    @property
    def state_dim(self) -> int | None:
        """Width of the batch `state` the model reads, or None when it reads no state."""
        if self.expert_state_proprio_dim is not None:
            return self.expert_state_proprio_dim
        if self.video_gripper_conditioning or self.action_gripper_conditioning:
            return UNIFIED_STATE_DIM
        return self.proprio_dim

    @property
    def resolved_mot_config(self) -> _MoTSpec | None:
        """The `mot_config` the backbone is built from.

        The reading expert's `clean_prefix_steps` and `proprio_prefix` are derived here from `expert_history`, so the
        steps, the lags and the embedding width have one source and cannot disagree with the history the data loads.
        Without a history it is `mot_config` itself.
        """
        history = self.expert_history
        if self.mot_config is None or (history.action is None and history.state is None):
            return self.mot_config
        reader = self._history_reader()
        derived: dict[str, Any] = {}
        if history.action is not None:
            derived["clean_prefix_steps"] = history.action.steps
        if history.state is not None:
            derived["proprio_prefix"] = _MoTProprioPrefixSpec(
                current_dim=EXPERT_UMI_PROPRIO_CURRENT_DIM,
                lag_dim=history.state.layout.lag_dim,
                lag_seconds=tuple(history.state.lag_seconds),
                encoder_hidden_dim=history.state.encoder_hidden_dim,
                order=history.state.layout.prefix_order,
            )
        experts = tuple(
            dataclasses.replace(expert, **derived) if expert.name == reader.name else expert
            for expert in self.mot_config.experts
        )
        return dataclasses.replace(self.mot_config, experts=experts)

    @property
    def expert_proprio_dim(self) -> int | None:
        """Width of every MoT expert's own vector proprio input.

        None when the experts read the backbone's proprio. With `expert_history.state` the flow expert reads its
        proprio only through its prefix tokens and takes no vector, so the width is None unless a value expert is
        there to read the gripper vector. With `expert_state_proprio_dim` it is the batch state's width.
        """
        if self.expert_state_proprio_dim is not None:
            return self.expert_state_proprio_dim
        if not self.action_gripper_conditioning:
            return None
        if self.expert_history.state is not None and not any(
            expert.modulation == "clean" for expert in self.mot_config.experts
        ):
            return None
        return (
            UNIFIED_STATE_GRIPPER_SLICE.stop
            - UNIFIED_STATE_GRIPPER_SLICE.start
            + EXPERT_PROJECTED_GRAVITY_DIM * self.expert_projected_gravity_conditioning
            + EXPERT_RELATIVE_POSE_DIM * self.expert_relative_gripper_pose_conditioning
        )

    @property
    def expert_state_history_contract(self) -> dict[str, object] | None:
        """The state-history layout the experts read, stamped on latent bundles; None without a state history.

        Its lags before an episode start are flagged as padding, so each lag token knows whether it is real.
        """
        state = self.expert_history.state
        if state is None:
            return None
        return state.layout.data_contract()

    @property
    def expert_state_history_pad_key(self) -> str | None:
        """Batch key of the mask flagging history lags before the episode start, or None without a state history.

        The dataset loader, `Observation` and the batch extraction all carry the mask under `STATE_HISTORY_IS_PAD_KEY`,
        so a contract naming another key would lose the mask between them without any error.
        """
        contract = self.expert_state_history_contract
        if contract is None:
            return None
        if contract["is_pad_key"] != STATE_HISTORY_IS_PAD_KEY:
            raise ValueError(
                f"The state-history contract names {contract['is_pad_key']!r} as its pad mask, but the data pipeline "
                f"carries the mask under {STATE_HISTORY_IS_PAD_KEY!r}."
            )
        return STATE_HISTORY_IS_PAD_KEY

    @property
    def backbone_proprio_dim(self) -> int | None:
        """Width of the main backbone's proprio input, or None when it takes none."""
        if self.video_gripper_conditioning:
            return UNIFIED_STATE_GRIPPER_SLICE.stop - UNIFIED_STATE_GRIPPER_SLICE.start
        return self.proprio_dim

    @property
    def backbone_proprio_conditioning(self) -> Literal["cross_attention", "observation_token"]:
        return self.video_gripper_conditioning_mode if self.video_gripper_conditioning else "cross_attention"

    @property
    def places_tokens_outside_the_video(self) -> bool:
        """Whether the backbone carries tokens whose positions `token_position_convention` decides: the MoT experts'
        tokens and the main backbone's candidate-action tokens (`JointVideoModel` builds them unless nothing reads
        them). An observation-token proprio keeps the place it always had.
        """
        if self.mot_config is not None:
            return True
        return (
            self.video_conditioning_action_horizon is not None
            or self.value_function_config is not None
            or self.video_conditions_on_actions
        )

    def require_current_token_positions(self) -> None:
        """Raise when the model carries tokens placed by `token_position_convention` and the config records weights
        trained under another convention than this code's."""
        if self.places_tokens_outside_the_video:
            require_current_token_positions_recorded(self.token_position_convention, source="This model config")

    @property
    def video_latent_decode_mode(self) -> Literal["anchor_joint", "obs_latents_joint"] | None:
        """How predicted latents decode back to pixels, or None when the VAE has no faithful inverse.

        "anchor_joint" is one decode seeded by the anchor frame's latent; "obs_latents_joint" is
        one decode seeded by every observation latent, for prediction descriptors that continue
        the observation encode.
        """
        if self.pred_latent_descriptors is None:
            return "anchor_joint"
        if _descriptors.pred_descriptors_continue_obs_encode(
            self.obs_latent_descriptors,
            self.pred_latent_descriptors,
            self.prediction_video_offsets,
            self.vae_temporal_downsample_factor,
        ):
            return "obs_latents_joint"
        return None

    @_mesh.with_maxdiffusion_axis_rules
    def create(self, rng: at.KeyArrayLike) -> JointVideoModel:
        from optimist.video_prediction.joint.model import JointVideoModel

        return JointVideoModel(self, rng)

    def load(self, params: at.Params, *, remove_extra_params: bool = True) -> JointVideoModel:
        """Create a model with the given parameters; `remove_extra_params` drops params not in the model."""
        return nnx_utils.load_model_from_params(self.create, params, remove_extra_params=remove_extra_params)

    @property
    def raw_video_input_dtype(self) -> Literal["float32", "bfloat16"] | None:
        """The dtype the data pipeline casts raw video to for the model's online VAE encode."""
        return self.backbone.vae_activation_dtype

    def inputs_spec(self, *, batch_size: int = 1) -> dict[str, jax.ShapeDtypeStruct]:
        """Input specification for the model-specific training batch."""
        raw_video_dtype = jnp.dtype(self.backbone.vae_activation_dtype)
        spec = {
            "observation_video": jax.ShapeDtypeStruct(
                [batch_size, 3, self.obs_num_frames, self.pixel_height, self.pixel_width],
                raw_video_dtype,
            ),
            "prediction_video": jax.ShapeDtypeStruct(
                [batch_size, 3, self.pred_num_frames, self.pixel_height, self.pixel_width],
                raw_video_dtype,
            ),
            "text_embeddings": jax.ShapeDtypeStruct([batch_size, self.text_seq_len, self.text_dim], jnp.float32),
            "text_embeddings_mask": jax.ShapeDtypeStruct([batch_size, self.text_seq_len], jnp.bool_),
            "actions": jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32),
        }
        if self.video_conditioning_action_horizon is not None:
            spec["video_conditioning_actions"] = jax.ShapeDtypeStruct(
                [batch_size, self.video_conditioning_action_horizon, self.action_dim], jnp.float32
            )
        if self.num_latent_text_slots is not None:
            spec["latent_text_masks"] = jax.ShapeDtypeStruct(
                [batch_size, self.num_latent_text_slots, self.text_seq_len], jnp.bool_
            )
            spec["latent_text_slots"] = jax.ShapeDtypeStruct([batch_size, len(self.latent_covered_offsets)], jnp.int32)
        return spec

    @property
    def latent_grid(self) -> tuple[int, int]:
        """Height and width of the VAE latents of a `pixel_height` x `pixel_width` clip."""
        return (
            self.pixel_height // self.vae_spatial_downsample_factor,
            self.pixel_width // self.vae_spatial_downsample_factor,
        )

    def external_video_latents_spec(self, *, batch_size: int = 1) -> dict[str, jax.ShapeDtypeStruct]:
        """The latent arrays a latent-queue bundle carries in place of `inputs_spec`'s pixel clips."""
        latent_grid = self.latent_grid
        latent_dtype = jnp.dtype(self.dtype)
        spec = {
            "observation_latents": jax.ShapeDtypeStruct(
                [batch_size, self.latent_channels, self.num_obs_latents, *latent_grid], latent_dtype
            ),
            "video_latents": jax.ShapeDtypeStruct(
                [batch_size, self.latent_channels, self.num_video_latent_frames, *latent_grid], latent_dtype
            ),
        }
        if self.mask_padded_frames:
            spec["video_latents_is_pad"] = jax.ShapeDtypeStruct([batch_size, self.num_video_latent_frames], jnp.bool_)
        if self.external_successor_observation_latents:
            spec["next_observation_latents"] = spec["observation_latents"]
        return spec
