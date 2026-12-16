"""Unified state/action schemas, dataset mappings, and FPS-aware interpolation.

Dataset-specific vectors are mapped into common model-facing spaces with optional
coordinate-frame, rotation-representation, and gripper-range corrections.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.agibot_g2_kinematics as _agibot_g2_kinematics

if TYPE_CHECKING:
    import optimist_core.array_typing as at

# =============================================================================
# Data structures
# =============================================================================


@dataclasses.dataclass(frozen=True)
class DimensionSpec:
    """Semantic and representational contract for a contiguous vector range.

    `interpolation_type` selects interpolation and, for rotations, the stored encoding:
    `slerp` is a four-component quaternion and `rotation_6d` is the first two rotation-matrix
    columns. `chunk_delta` controls whether a later chunk-delta transform makes the group relative.
    """

    name: str  # e.g., "eef_position", "gripper"
    start_idx: int
    end_idx: int  # exclusive
    interpolation_type: Literal["linear", "slerp", "step", "rotation_6d"]
    chunk_delta: bool  # Whether to apply chunk-wise delta to this dimension

    def __post_init__(self):
        if self.start_idx < 0:
            raise ValueError(f"start_idx must be >= 0, got {self.start_idx}")
        if self.end_idx <= self.start_idx:
            raise ValueError(f"end_idx ({self.end_idx}) must be > start_idx ({self.start_idx})")
        if self.interpolation_type == "slerp" and (self.end_idx - self.start_idx) != 4:
            raise ValueError(
                f"SLERP interpolation requires exactly 4 dimensions (quaternion), got {self.end_idx - self.start_idx}"
            )
        if self.interpolation_type == "rotation_6d" and (self.end_idx - self.start_idx) != 6:
            raise ValueError(
                f"rotation_6d dims must contain the first two rotation-matrix columns, "
                f"got {self.end_idx - self.start_idx} dimensions"
            )

    @property
    def dim(self) -> int:
        return self.end_idx - self.start_idx


# The two arms of the unified bimanual spaces, in the order of `arm_present` flags.
ARMS = ("left", "right")


@dataclasses.dataclass(frozen=True)
class StateActionSpaceSpec:
    """Defines semantic structure of action/state vector.

    Maps each range of dimensions to a name and interpolation type.
    All dimensions from 0 to total_dim must be covered exactly once.
    """

    total_dim: int
    dimensions: tuple[DimensionSpec, ...]
    representation: Literal["absolute", "delta"] = "absolute"
    # Frame in which the chunk-wise delta transform expresses chunk-delta groups. "base" subtracts
    # positions and composes rotations as R_action @ R_state^-1, both in the robot base frame. "wrist"
    # expresses each future pose in the end-effector frame of the chunk's reference state: each
    # `<prefix>_position` group (e.g. `left_eef_position`) is rotated by the inverse of the state's
    # `<prefix>_orientation`, and rotations compose as R_state^-1 @ R_action. The frame only shapes a
    # transform applied after the dataset is built, so it stays out of the LeRobot dataset cache key.
    chunk_delta_frame: Literal["base", "wrist"] = dataclasses.field(
        default="base", metadata={"dataset_cache_key": False}
    )

    def __post_init__(self):
        # Validate that dimensions cover [0, total_dim) exactly once
        covered = [False] * self.total_dim
        for dim_spec in self.dimensions:
            if dim_spec.end_idx > self.total_dim:
                raise ValueError(
                    f"DimensionSpec '{dim_spec.name}' end_idx ({dim_spec.end_idx}) exceeds total_dim ({self.total_dim})"
                )
            for i in range(dim_spec.start_idx, dim_spec.end_idx):
                if covered[i]:
                    raise ValueError(f"Dimension {i} is covered by multiple DimensionSpecs")
                covered[i] = True

        uncovered = [i for i, c in enumerate(covered) if not c]
        if uncovered:
            raise ValueError(f"Dimensions {uncovered} are not covered by any DimensionSpec")

    def get_chunk_delta_dims(self) -> list[tuple[int, int]]:
        """Return list of (start, end) ranges where chunk_delta=True."""
        return [(d.start_idx, d.end_idx) for d in self.dimensions if d.chunk_delta]

    def arm_groups(self, arm: str) -> tuple[DimensionSpec, ...]:
        """The groups of one arm of a bimanual space: those named `<arm>_...`.

        Raises ValueError for an unknown arm or one with no groups in this space.
        """
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; arms are {ARMS}.")
        groups = tuple(group for group in self.dimensions if group.name.startswith(f"{arm}_"))
        if not groups:
            raise ValueError(f"The space has no {arm}-arm groups: {[group.name for group in self.dimensions]}.")
        return groups

    def arm_dimension_mask(self, arm: str) -> at.Bool[np.ndarray, " total_dim"]:
        """Whether each dimension belongs to `arm`'s groups."""
        mask = np.zeros(self.total_dim, dtype=bool)
        for group in self.arm_groups(arm):
            mask[group.start_idx : group.end_idx] = True
        return mask


def fill_absent_arms_np(
    values: at.Float[np.ndarray, "*b dim"], spec: StateActionSpaceSpec, absent_arms: tuple[str, ...]
) -> at.Float[np.ndarray, "*b dim"]:
    """A copy of `values` with `absent_arms`' groups set to the absent-arm placeholder.

    The placeholder is a finite, motionless pose: positions and grippers zero, orientations the identity (an xyzw
    quaternion for "slerp" groups, the first two identity columns for "rotation_6d" groups), so chunk deltas and
    rotation transforms stay finite on it. It carries no information; the data pipeline zeroes the absent arm's
    normalized inputs and the action loss skips its dimensions.
    """
    filled = np.array(values, copy=True)
    if filled.shape[-1] != spec.total_dim:
        raise ValueError(f"values have {filled.shape[-1]} dims, but the space has {spec.total_dim}.")
    for arm in absent_arms:
        for group in spec.arm_groups(arm):
            block = np.zeros(group.dim, dtype=filled.dtype)
            if group.interpolation_type == "slerp":
                block[3] = 1.0
            elif group.interpolation_type == "rotation_6d":
                block[0] = block[4] = 1.0
            filled[..., group.start_idx : group.end_idx] = block
    return filled


# Canonical convention that `GroupCorrection` produces before any target-schema rotation
# encoding. Positions/velocities are metres in a right-handed REP-103 frame (+x forward, +y left,
# +z up); correction-stage orientations are unit xyzw quaternions; grippers are in [0, 1], 1=open.
CANONICAL_CONVENTION = "REP-103 (m, +x fwd / +y left / +z up); correction quaternion xyzw; gripper [0,1], 1=open"


def _frame_similarity_quat_np(
    quats_xyzw: at.Float[np.ndarray, "*b 4"],
    frame_matrix: at.Float[np.ndarray, "3 3"],
    body_matrix: at.Float[np.ndarray, "3 3"] | None = None,
) -> at.Float[np.ndarray, "*b 4"]:
    """Re-express each rotation: `R_canonical = S · R_raw · Sᵀ · B`, on quaternions.

    `frame_matrix` is the 3x3 orthogonal `S` (dataset -> canonical) applied as a *world-frame*
    similarity (axis swaps, sign flips, handedness). `body_matrix` is an optional 3x3 rotation `B`
    applied as a *body-frame* post-multiply, which a similarity cannot express — needed when a
    dataset's gripper-body axis convention differs from the canonical per-arm convention (e.g. a
    bimanual rig that records both arms in one body convention vs. the canonical mirror-per-arm one).
    Zero-norm (padded) quaternions stay zero, and quaternions holding a non-finite value (frames without a
    pose) stay NaN.
    """
    batch_shape = quats_xyzw.shape[:-1]
    num_quats = int(np.prod(batch_shape))
    quats_flat = np.asarray(quats_xyzw, dtype=np.float64).reshape(num_quats, 4)
    without_pose = ~np.isfinite(quats_flat).all(axis=-1)
    with np.errstate(invalid="ignore"):
        valid = ~without_pose & (np.linalg.norm(quats_flat, axis=-1) > 1e-8)
    quats_or_identity = np.where(valid[:, None], quats_flat, np.array([0.0, 0.0, 0.0, 1.0]))
    matrices = Rotation.from_quat(quats_or_identity).as_matrix()  # scipy quats are (x, y, z, w)
    corrected = frame_matrix @ matrices @ frame_matrix.T
    if body_matrix is not None:
        corrected = corrected @ body_matrix
    corrected_quats = Rotation.from_matrix(corrected).as_quat()
    corrected_quats = np.where(valid[:, None], corrected_quats, 0.0)
    corrected_quats[without_pose] = np.nan
    return corrected_quats.reshape(*batch_shape, 4).astype(quats_xyzw.dtype)


# A 3x3 row-major matrix as nested tuples (GroupCorrection frame/body matrices).
Matrix3x3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def _matrix3x3(matrix: at.Float[np.ndarray, "3 3"]) -> Matrix3x3:
    rows = np.asarray(matrix, dtype=np.float64)
    assert rows.shape == (3, 3)
    return (
        (float(rows[0, 0]), float(rows[0, 1]), float(rows[0, 2])),
        (float(rows[1, 0]), float(rows[1, 1]), float(rows[1, 2])),
        (float(rows[2, 0]), float(rows[2, 1]), float(rows[2, 2])),
    )


# Component permutations between a scalar-first (w, x, y, z) quaternion and the xyzw layout.
_SCALAR_FIRST_TO_XYZW: tuple[int, int, int, int] = (1, 2, 3, 0)
_XYZW_TO_SCALAR_FIRST: tuple[int, int, int, int] = (3, 0, 1, 2)


@dataclasses.dataclass(frozen=True)
class GroupCorrection:
    """A per-source-group correction applied before a group is placed into the unified vector.

    `ActionSpaceMapping`'s gather is value-preserving, so it cannot fix *intra-group*
    misalignments between datasets — a flipped/swapped position axis, mm-vs-m scale, a rotated
    or mirrored orientation frame, or a gripper polarity/range difference. A `GroupCorrection`
    carries the small per-group transform needed to bring that group into `CANONICAL_CONVENTION`.
    The active variant is selected by `kind`:

      - "vector3"       — positions / velocities: `corrected[j] = scale * axis_sign[j] *
                          raw[axis_perm[j]]` (axis swap + sign + units). Applied block-wise to
                          each consecutive xyz triple, so a 6D base velocity (linear+angular)
                          gets the one base frame-fix.
      - "quaternion"    — orientations: `R_canonical = S · R_raw · Sᵀ · B` with `S = frame_matrix`
                          (world-frame similarity) and optional `B = body_matrix` (body-frame
                          post-multiply, for a per-arm gripper-body convention a similarity can't fix).
      - "scalar_affine" — grippers: `c = clip((raw - in_min)/(in_max - in_min), 0, 1)`, then
                          `1 - c` if `flip` (maps any [min,max] polarity to [0,1], 1=open).
    """

    kind: Literal["vector3", "quaternion", "scalar_affine"]
    # vector3
    axis_perm: tuple[int, int, int] | None = None
    axis_sign: tuple[float, float, float] | None = None
    scale: float = 1.0
    # quaternion (3x3 orthogonal frame change dataset -> canonical, row-major)
    frame_matrix: Matrix3x3 | None = None
    # quaternion, optional body-frame post-multiply `B` (3x3 rotation, row-major). Corrects a
    # per-arm gripper-body convention difference that the world-frame similarity cannot express.
    body_matrix: Matrix3x3 | None = None
    # scalar_affine
    in_min: float = 0.0
    in_max: float = 1.0
    flip: bool = False

    def __post_init__(self):
        if self.body_matrix is not None and self.kind != "quaternion":
            raise ValueError("body_matrix is only valid for the 'quaternion' kind")
        if self.kind == "vector3":
            if self.axis_perm is None or self.axis_sign is None:
                raise ValueError("vector3 GroupCorrection requires axis_perm and axis_sign")
            if sorted(self.axis_perm) != [0, 1, 2]:
                raise ValueError(f"axis_perm must be a permutation of (0, 1, 2), got {self.axis_perm}")
        elif self.kind == "quaternion":
            if self.frame_matrix is None:
                raise ValueError("quaternion GroupCorrection requires frame_matrix")
            if len(self.frame_matrix) != 3 or any(len(row) != 3 for row in self.frame_matrix):
                raise ValueError("frame_matrix must be 3x3")
            if self.body_matrix is not None and (
                len(self.body_matrix) != 3 or any(len(row) != 3 for row in self.body_matrix)
            ):
                raise ValueError("body_matrix must be 3x3")
        elif self.kind == "scalar_affine":
            if self.in_max == self.in_min:
                raise ValueError("scalar_affine GroupCorrection requires in_max != in_min")

    def matches_source_width(self, source_width: int) -> bool:
        """Whether this correction can be applied to a source group of `source_width`."""
        if self.kind == "vector3":
            return source_width > 0 and source_width % 3 == 0
        if self.kind == "quaternion":
            return source_width == 4
        return source_width == 1  # scalar_affine

    def apply_np(self, group: at.Float[np.ndarray, "*b source_width"]) -> at.Float[np.ndarray, "*b source_width"]:
        """Apply the correction to a source-group slice `[..., source_width]`."""
        if self.kind == "vector3":
            sign = np.asarray(self.axis_sign, dtype=group.dtype)
            perm = list(self.axis_perm)
            blocks = []
            for triple_start in range(0, group.shape[-1], 3):
                triple = group[..., triple_start : triple_start + 3]
                blocks.append(self.scale * sign * triple[..., perm])
            return np.concatenate(blocks, axis=-1).astype(group.dtype)
        if self.kind == "quaternion":
            body = None if self.body_matrix is None else np.asarray(self.body_matrix, dtype=np.float64)
            return _frame_similarity_quat_np(group, np.asarray(self.frame_matrix, dtype=np.float64), body)
        if self.kind == "scalar_affine":
            normalized = np.clip((group - self.in_min) / (self.in_max - self.in_min), 0.0, 1.0)
            return (1.0 - normalized if self.flip else normalized).astype(group.dtype)
        raise AssertionError(f"unhandled GroupCorrection kind: {self.kind}")

    def apply_inverse_np(
        self, group: at.Float[np.ndarray, "*b source_width"]
    ) -> at.Float[np.ndarray, "*b source_width"]:
        """Inverse of `apply_np` (canonical -> source).

        `scalar_affine` ignores the forward clip — values that saturated to 0/1 are not
        recoverable — so the inverse is exact only for inputs that were within `[in_min, in_max]`.
        """
        if self.kind == "vector3":
            sign = np.asarray(self.axis_sign, dtype=group.dtype)
            perm = list(self.axis_perm)
            out = np.empty_like(group)
            for triple_start in range(0, group.shape[-1], 3):
                # Forward: out[i] = scale * sign[i] * group[perm[i]]; invert per output axis.
                unscaled = group[..., triple_start : triple_start + 3] / (self.scale * sign)
                recovered = np.empty_like(unscaled)
                recovered[..., perm] = unscaled
                out[..., triple_start : triple_start + 3] = recovered
            return out
        if self.kind == "quaternion":
            # Forward is R_c = S R_r Sᵀ B, so R_r = Sᵀ R_c Bᵀ S — a frame similarity by Sᵀ with
            # body post-multiply Sᵀ Bᵀ S.
            frame = np.asarray(self.frame_matrix, dtype=np.float64)
            inverse_body = None
            if self.body_matrix is not None:
                body = np.asarray(self.body_matrix, dtype=np.float64)
                inverse_body = frame.T @ body.T @ frame
            return _frame_similarity_quat_np(group, frame.T, inverse_body)
        if self.kind == "scalar_affine":
            normalized = (1.0 - group) if self.flip else group
            return (normalized * (self.in_max - self.in_min) + self.in_min).astype(group.dtype)
        raise AssertionError(f"unhandled GroupCorrection kind: {self.kind}")


@dataclasses.dataclass(frozen=True)
class ActionSpaceMapping:
    """Maps dataset-specific state or action vectors into a unified space.

    `target_representation` records provenance but does not itself convert absolute and delta values.
    """

    source_spec: StateActionSpaceSpec
    target_spec: StateActionSpaceSpec
    # Maps source dimension name -> (target_start_idx, target_end_idx)
    dimension_mapping: dict[str, tuple[int, int]]
    # Target representation metadata for training output
    target_representation: Literal["absolute", "delta", "chunk_wise_delta"] = "absolute"
    # Optional per-source-group corrections into CANONICAL_CONVENTION (sign/axis/scale, frame,
    # gripper polarity/range). Empty = pure gather.
    corrections: dict[str, GroupCorrection] = dataclasses.field(default_factory=dict)
    # Source quaternion groups stored scalar-first (w, x, y, z). The mapping reorders them to the
    # xyzw layout that corrections, the rotation-6D conversion and the unified groups all assume
    # before anything else touches them, and reorders back on the inverse path. Component order
    # is a property of the source layout, not a derived correction, so it lives on the mapping
    # and survives a `corrections` replacement.
    scalar_first_quaternion_source_groups: tuple[str, ...] = ()

    def __post_init__(self):
        # Validate that all source dimension names exist in source_spec
        source_dimensions_by_name = {d.name: d for d in self.source_spec.dimensions}
        for name in self.dimension_mapping:
            if name not in source_dimensions_by_name:
                raise ValueError(f"Source dimension '{name}' not found in source_spec")
        for name in self.scalar_first_quaternion_source_groups:
            if name not in self.dimension_mapping:
                raise ValueError(f"Scalar-first quaternion group '{name}' has no entry in dimension_mapping")
            dimension = source_dimensions_by_name[name]
            if dimension.interpolation_type != "slerp" or dimension.dim != 4:
                raise ValueError(
                    f"Scalar-first quaternion group '{name}' must be a 4D slerp group, got "
                    f"{dimension.dim}D {dimension.interpolation_type}"
                )

        target_dimensions_by_span = {(d.start_idx, d.end_idx): d for d in self.target_spec.dimensions}

        # Validate target indices are within bounds and match one declared target span.
        for name, (start, end) in self.dimension_mapping.items():
            if start < 0 or end > self.target_spec.total_dim:
                raise ValueError(
                    f"Target indices [{start}, {end}) for '{name}' are out of bounds "
                    f"(target_spec.total_dim = {self.target_spec.total_dim})"
                )
            if (start, end) not in target_dimensions_by_span:
                raise ValueError(f"Target indices [{start}, {end}) for '{name}' do not match one target group")
            source_dimension = source_dimensions_by_name[name]
            target_dimension = target_dimensions_by_span[(start, end)]
            conversion = (source_dimension.interpolation_type, target_dimension.interpolation_type)
            if source_dimension.dim != target_dimension.dim and conversion not in {
                ("slerp", "rotation_6d"),
                ("rotation_6d", "slerp"),
            }:
                raise ValueError(
                    f"Cannot map '{name}' from {source_dimension.dim}D {source_dimension.interpolation_type} "
                    f"to {target_dimension.dim}D {target_dimension.interpolation_type}"
                )

        # Validate corrections reference mapped groups and match their width.
        source_dim_widths = {d.name: d.dim for d in self.source_spec.dimensions}
        for name, correction in self.corrections.items():
            if name not in self.dimension_mapping:
                raise ValueError(f"Correction for '{name}' has no entry in dimension_mapping")
            if not correction.matches_source_width(source_dim_widths[name]):
                raise ValueError(
                    f"Correction for '{name}' ({correction.kind}) does not fit source group width "
                    f"{source_dim_widths[name]}"
                )

    def get_action_mask(self) -> at.Bool[np.ndarray, " target_dim"]:
        """Mark dimensions that receive mapped data rather than zero-padding."""
        mask = np.zeros(self.target_spec.total_dim, dtype=bool)
        for target_start, target_end in self.dimension_mapping.values():
            mask[target_start:target_end] = True
        return mask

    def apply_mapping_np(self, actions: at.Float[np.ndarray, "*b source_dim"]) -> at.Float[np.ndarray, "*b target_dim"]:
        """Map NumPy state or action vectors, zero-filling unmapped target groups."""
        source_dimensions = {d.name: d for d in self.source_spec.dimensions}
        target_dimensions = {(d.start_idx, d.end_idx): d for d in self.target_spec.dimensions}
        batch_shape = actions.shape[:-1]

        output_parts = []
        current_idx = 0

        target_regions = sorted(
            [(t_start, t_end, name) for name, (t_start, t_end) in self.dimension_mapping.items()],
            key=lambda region: region[0],
        )

        for target_start, target_end, source_name in target_regions:
            if current_idx < target_start:
                output_parts.append(np.zeros((*batch_shape, target_start - current_idx), dtype=actions.dtype))

            source_dimension = source_dimensions[source_name]
            target_dimension = target_dimensions[(target_start, target_end)]
            group = actions[..., source_dimension.start_idx : source_dimension.end_idx]
            if source_name in self.scalar_first_quaternion_source_groups:
                group = group[..., list(_SCALAR_FIRST_TO_XYZW)]
            correction = self.corrections.get(source_name)
            if correction is not None:
                group = correction.apply_np(group)
            if source_dimension.interpolation_type == "slerp" and target_dimension.interpolation_type == "rotation_6d":
                group = quat_xyzw_to_rot6d_np(group)
            elif (
                source_dimension.interpolation_type == "rotation_6d" and target_dimension.interpolation_type == "slerp"
            ):
                group = rot6d_to_quat_xyzw_np(group)
            output_parts.append(group)
            current_idx = target_end

        if current_idx < self.target_spec.total_dim:
            output_parts.append(np.zeros((*batch_shape, self.target_spec.total_dim - current_idx), dtype=actions.dtype))

        return np.concatenate(output_parts, axis=-1)

    def apply_inverse_mapping_np(
        self, actions: at.Float[np.ndarray, "*b target_dim"]
    ) -> at.Float[np.ndarray, "*b source_dim"]:
        """Inverse of `apply_mapping_np`: target (canonical) format -> source format.

        Un-gathers each mapped group from its target slice, applies the inverse correction, and
        writes it back to its source slice. Source dims not covered by `dimension_mapping` stay
        zero (they carried no mapped data). Inexact only where a `scalar_affine` correction
        saturated on the forward pass (see `GroupCorrection.apply_inverse_np`).
        """
        source_dimensions = {d.name: d for d in self.source_spec.dimensions}
        target_dimensions = {(d.start_idx, d.end_idx): d for d in self.target_spec.dimensions}
        batch_shape = actions.shape[:-1]
        source = np.zeros((*batch_shape, self.source_spec.total_dim), dtype=actions.dtype)
        for source_name, (target_start, target_end) in self.dimension_mapping.items():
            source_dimension = source_dimensions[source_name]
            target_dimension = target_dimensions[(target_start, target_end)]
            group = actions[..., target_start:target_end]
            if source_dimension.interpolation_type == "slerp" and target_dimension.interpolation_type == "rotation_6d":
                group = rot6d_to_quat_xyzw_np(group)
            elif (
                source_dimension.interpolation_type == "rotation_6d" and target_dimension.interpolation_type == "slerp"
            ):
                group = quat_xyzw_to_rot6d_np(group)
            correction = self.corrections.get(source_name)
            if correction is not None:
                group = correction.apply_inverse_np(group)
            if source_name in self.scalar_first_quaternion_source_groups:
                group = group[..., list(_XYZW_TO_SCALAR_FIRST)]
            source[..., source_dimension.start_idx : source_dimension.end_idx] = group
        return source


_COMMANDED_SOURCE_GROUP_PREFIX = "commanded_"


def achieved_action_mapping(
    state_mapping: ActionSpaceMapping,
    action_mapping: ActionSpaceMapping,
    *,
    commanded_action_groups: tuple[str, ...] = (),
) -> ActionSpaceMapping:
    """Mapping that projects measured state rows (optionally followed by commanded action rows) into the
    unified action space.

    Achieved-action training builds each action chunk from the poses the robot actually reached,
    i.e. from future rows of the state column, instead of the commanded `action` column. Those rows
    are laid out in the dataset's state layout, so without `commanded_action_groups` the result keeps
    `state_mapping`'s source spec and corrections, but every mapped source group is re-pointed at the
    group of the same name in `action_mapping`'s target spec. Quaternion orientations land in 6D
    rotation groups through the conversion `apply_mapping_np` already performs for `slerp` ->
    `rotation_6d` pairs.

    `commanded_action_groups` names unified action groups that keep the commanded action instead. The
    source row is then the state row followed by the commanded action row, whose source groups are
    renamed with a `commanded_` prefix. The commanded groups are gathered from the action half through
    `action_mapping`'s groups and corrections, and every other group from the state half as above.

    Raises ValueError when a mapped state group has no same-named action group, when a commanded
    group is not a unified action group or is not populated by `action_mapping`, when a state source
    group collides with a `commanded_`-prefixed action source group, or when the resulting action mask
    differs from `action_mapping`'s: achieved chunks must populate exactly the groups the commanded
    actions do.
    """
    state_target_groups_by_span = {(d.start_idx, d.end_idx): d for d in state_mapping.target_spec.dimensions}
    action_target_groups_by_span = {(d.start_idx, d.end_idx): d for d in action_mapping.target_spec.dimensions}
    action_target_groups_by_name = {d.name: d for d in action_mapping.target_spec.dimensions}
    unknown_commanded_groups = sorted(set(commanded_action_groups) - action_target_groups_by_name.keys())
    if unknown_commanded_groups:
        raise ValueError(
            f"Commanded groups {unknown_commanded_groups} are not groups of the unified action space "
            f"({sorted(action_target_groups_by_name)})."
        )
    dimension_mapping: dict[str, tuple[int, int]] = {}
    for source_name, state_span in state_mapping.dimension_mapping.items():
        group_name = state_target_groups_by_span[state_span].name
        if group_name in commanded_action_groups:
            continue
        if group_name not in action_target_groups_by_name:
            raise ValueError(
                f"State group '{group_name}' (from source '{source_name}') has no group of the same name in the "
                "unified action space, so achieved actions cannot be built from it."
            )
        action_group = action_target_groups_by_name[group_name]
        dimension_mapping[source_name] = (action_group.start_idx, action_group.end_idx)
    corrections = {
        name: correction for name, correction in state_mapping.corrections.items() if name in dimension_mapping
    }
    scalar_first_quaternion_source_groups = [
        name for name in state_mapping.scalar_first_quaternion_source_groups if name in dimension_mapping
    ]

    state_source_spec = state_mapping.source_spec
    source_spec = state_source_spec
    if commanded_action_groups:
        action_source_spec = action_mapping.source_spec
        commanded_name_by_action_source_name = {
            d.name: f"{_COMMANDED_SOURCE_GROUP_PREFIX}{d.name}" for d in action_source_spec.dimensions
        }
        appended_action_source_dimensions = tuple(
            dataclasses.replace(
                dimension,
                name=commanded_name_by_action_source_name[dimension.name],
                start_idx=state_source_spec.total_dim + dimension.start_idx,
                end_idx=state_source_spec.total_dim + dimension.end_idx,
            )
            for dimension in action_source_spec.dimensions
        )
        colliding_names = sorted(
            set(commanded_name_by_action_source_name.values()) & {d.name for d in state_source_spec.dimensions}
        )
        if colliding_names:
            raise ValueError(f"State source groups {colliding_names} collide with the renamed commanded groups.")
        source_spec = StateActionSpaceSpec(
            total_dim=state_source_spec.total_dim + action_source_spec.total_dim,
            dimensions=(*state_source_spec.dimensions, *appended_action_source_dimensions),
            representation=state_source_spec.representation,
        )
        populated_commanded_groups: set[str] = set()
        for source_name, action_span in action_mapping.dimension_mapping.items():
            group_name = action_target_groups_by_span[action_span].name
            if group_name not in commanded_action_groups:
                continue
            populated_commanded_groups.add(group_name)
            commanded_source_name = commanded_name_by_action_source_name[source_name]
            dimension_mapping[commanded_source_name] = action_span
            if source_name in action_mapping.corrections:
                corrections[commanded_source_name] = action_mapping.corrections[source_name]
            if source_name in action_mapping.scalar_first_quaternion_source_groups:
                scalar_first_quaternion_source_groups.append(commanded_source_name)
        unpopulated_commanded_groups = sorted(set(commanded_action_groups) - populated_commanded_groups)
        if unpopulated_commanded_groups:
            raise ValueError(
                f"Commanded groups {unpopulated_commanded_groups} receive no data from the commanded action mapping."
            )

    achieved_mapping = ActionSpaceMapping(
        source_spec=source_spec,
        target_spec=action_mapping.target_spec,
        dimension_mapping=dimension_mapping,
        target_representation=action_mapping.target_representation,
        corrections=corrections,
        scalar_first_quaternion_source_groups=tuple(scalar_first_quaternion_source_groups),
    )
    if not np.array_equal(achieved_mapping.get_action_mask(), action_mapping.get_action_mask()):
        raise ValueError(
            "Achieved actions would populate a different set of unified action groups than the commanded "
            f"action mapping: achieved mask {achieved_mapping.get_action_mask().astype(int).tolist()} vs commanded "
            f"mask {action_mapping.get_action_mask().astype(int).tolist()}."
        )
    return achieved_mapping


# =============================================================================
# Gripper-pose convention marker
# =============================================================================


# Checkpoints record that their source gripper poses follow the robot models (see "Gripper poses from robot
# models"), so a checkpoint saved under any other pose convention is rejected rather than silently misread.
_SERIALIZED_GRIPPER_POSE_CONVENTION_KEY = "gripper_pose_convention"
_SERIALIZED_GRIPPER_POSE_CONVENTION = "robot_models"


def gripper_pose_convention_marker() -> dict[str, str]:
    """The marker that records the gripper-pose convention this code builds unified spaces under."""
    return {_SERIALIZED_GRIPPER_POSE_CONVENTION_KEY: _SERIALIZED_GRIPPER_POSE_CONVENTION}


def has_robot_model_gripper_poses(marker: dict[str, Any]) -> bool:
    """Whether a `gripper_pose_convention_marker` follows the robot models."""
    return marker.get(_SERIALIZED_GRIPPER_POSE_CONVENTION_KEY) == _SERIALIZED_GRIPPER_POSE_CONVENTION


# =============================================================================
# Dataset-specific Action Space Specs
# =============================================================================


# AgiBot World 2026 22D action layout, matching the EE + grippers + base-velocity
# projection done inside `AgiBotWorldLeRobotDataset._project_action`:
#   [0:3]   left  arm end-effector position  (xyz)
#   [3:6]   right arm end-effector position  (xyz)
#   [6:10]  left  arm end-effector orientation (unit quaternion — verified at 1.0±0 on sampled parquet)
#   [10:14] right arm end-effector orientation (unit quaternion)
#   [14]    left  gripper opening (continuous in [0, 1])
#   [15]    right gripper opening
#   [16:22] base velocity (linear + angular, instantaneous command)
# chunk_delta is True on positions + grippers (where position-delta is meaningful); False on
# quaternions (delta-of-quaternion needs slerp logic, not plain subtraction) and on base
# velocity (already a delta-like signal — chunk-delta would compute jerk, not velocity).
AGIBOT_ACTION_SPEC = StateActionSpaceSpec(
    total_dim=22,
    dimensions=(
        DimensionSpec("left_eef_position", 0, 3, "linear", chunk_delta=True),
        DimensionSpec("right_eef_position", 3, 6, "linear", chunk_delta=True),
        DimensionSpec("left_eef_orientation", 6, 10, "slerp", chunk_delta=False),
        DimensionSpec("right_eef_orientation", 10, 14, "slerp", chunk_delta=False),
        DimensionSpec("left_gripper", 14, 15, "step", chunk_delta=True),
        DimensionSpec("right_gripper", 15, 16, "step", chunk_delta=True),
        DimensionSpec("base_velocity", 16, 22, "linear", chunk_delta=False),
    ),
    representation="absolute",
)


# =============================================================================
# Unified bimanual EEF space (20D action / 16D state)
# =============================================================================
#
# The mapped action contains two EEF positions, two Zhou 6D rotations, and two absolute grippers.
# When configured, the later chunk-delta transform makes positions and rotations relative to the
# observation state while leaving grippers absolute. The state keeps absolute xyzw quaternions so
# observations retain a conventional, unambiguous pose encoding. Base and waist channels are absent.

UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC = StateActionSpaceSpec(
    total_dim=20,
    dimensions=(
        DimensionSpec("left_eef_position", 0, 3, "linear", chunk_delta=True),
        DimensionSpec("right_eef_position", 3, 6, "linear", chunk_delta=True),
        DimensionSpec("left_eef_orientation", 6, 12, "rotation_6d", chunk_delta=True),
        DimensionSpec("right_eef_orientation", 12, 18, "rotation_6d", chunk_delta=True),
        DimensionSpec("left_gripper", 18, 19, "step", chunk_delta=False),
        DimensionSpec("right_gripper", 19, 20, "step", chunk_delta=False),
    ),
    representation="absolute",
)

# The unified state is arms-only and absolute. Its quaternion groups are paired by name with
# the action schema's 6D rotation groups when chunk deltas are encoded or decoded.
UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC = StateActionSpaceSpec(
    total_dim=16,
    dimensions=(
        DimensionSpec("left_eef_position", 0, 3, "linear", chunk_delta=True),
        DimensionSpec("right_eef_position", 3, 6, "linear", chunk_delta=True),
        DimensionSpec("left_eef_orientation", 6, 10, "slerp", chunk_delta=False),
        DimensionSpec("right_eef_orientation", 10, 14, "slerp", chunk_delta=False),
        DimensionSpec("left_gripper", 14, 15, "step", chunk_delta=True),
        DimensionSpec("right_gripper", 15, 16, "step", chunk_delta=True),
    ),
)

# The 20D action with each arm's chunk deltas taken in its end-effector frame at the chunk's reference state.
UNIFIED_BIMANUAL_EEF_20D_WRIST_FRAME_ACTION_SPEC = dataclasses.replace(
    UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC, chunk_delta_frame="wrist"
)

# AgiBot's projected state vector (matches `CANONICAL_STATE_FIELDS` in
# `agibot_world_lerobot_dataset.py`). Same layout as the unified 16D state by
# construction — the AgiBot state mapping is an identity-by-name mapping before corrections.
AGIBOT_STATE_SPEC = dataclasses.replace(UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC)


# RoboCOIN AgileX 16D layout that RoboCOINLeRobotDataset emits under `use_eef`: per arm the grasp-point
# position and gripper-axes xyzw quaternion from the AgileX model (`agilex_aloha_kinematics`) and the
# dataset's `gripper_open_scale_*` gripper in [0, 1]. Identical action and state layouts.
ROBOCOIN_EEF_QUAT_ACTION_SPEC = StateActionSpaceSpec(
    total_dim=16,
    dimensions=(
        DimensionSpec("left_eef_position", 0, 3, "linear", chunk_delta=True),
        DimensionSpec("left_eef_orientation", 3, 7, "slerp", chunk_delta=False),
        DimensionSpec("left_gripper", 7, 8, "step", chunk_delta=True),
        DimensionSpec("right_eef_position", 8, 11, "linear", chunk_delta=True),
        DimensionSpec("right_eef_orientation", 11, 15, "slerp", chunk_delta=False),
        DimensionSpec("right_gripper", 15, 16, "step", chunk_delta=True),
    ),
    representation="absolute",
)

ROBOCOIN_EEF_QUAT_STATE_SPEC = dataclasses.replace(ROBOCOIN_EEF_QUAT_ACTION_SPEC)


# YAM (robot_type bi_yam_follower) records 14D joint space; `yam_kinematics.joints_to_bimanual_eef`
# runs forward kinematics to this 16D layout, identical to ROBOCOIN_EEF_QUAT_*: per arm the grasp-point
# position, the gripper-axes orientation as an xyzw quaternion, and the gripper in [0, 1].
YAM_EEF_ACTION_SPEC = dataclasses.replace(ROBOCOIN_EEF_QUAT_ACTION_SPEC)
YAM_EEF_STATE_SPEC = dataclasses.replace(YAM_EEF_ACTION_SPEC)

# YAM's joint space as MolmoAct2-BimanualYAM, ABC-130k and WorldEngine record it: per arm the six joint angles in
# radians (waist, shoulder, elbow, forearm roll, wrist angle, wrist rotate), then the gripper in [0, 1]. The `action`
# column is the teleoperator's command and `observation.state` the measured follower. Joint chunks are deltas against
# the current joints (plain subtraction); the gripper stays absolute. The state has exactly the action layout.
YAM_JOINT_ACTION_SPEC = StateActionSpaceSpec(
    total_dim=14,
    dimensions=(
        DimensionSpec("left_arm_joints", 0, 6, "linear", chunk_delta=True),
        DimensionSpec("left_gripper", 6, 7, "step", chunk_delta=False),
        DimensionSpec("right_arm_joints", 7, 13, "linear", chunk_delta=True),
        DimensionSpec("right_gripper", 13, 14, "step", chunk_delta=False),
    ),
    representation="absolute",
)
YAM_JOINT_STATE_SPEC = dataclasses.replace(YAM_JOINT_ACTION_SPEC)

# xarm_real (bimanual) source variant. The dataset stores each arm as
# `[pos(3), rot6d(6), gripper(1)]`; the loader rebuilds a quaternion from the 6D rotation
# (`rot6d_to_quat_xyzw_np`), so the projected native layout matches the RoboCOIN-quat one:
# `[left_pos(3), left_quat(4), left_grip(1), right_pos(3), right_quat(4), right_grip(1)]`.
XARM_REAL_ACTION_SPEC = dataclasses.replace(ROBOCOIN_EEF_QUAT_ACTION_SPEC)
XARM_REAL_STATE_SPEC = dataclasses.replace(XARM_REAL_ACTION_SPEC)


_IDENTITY_FRAME_MATRIX: Matrix3x3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_IDENTITY_VECTOR3_CORRECTION = GroupCorrection(
    kind="vector3", axis_perm=(0, 1, 2), axis_sign=(1.0, 1.0, 1.0), scale=1.0
)
# Round-tripping through the rotation matrix renormalizes each quaternion and makes its sign a function of
# the rotation alone, so the identity correction still canonicalizes q and -q to one state value.
_IDENTITY_QUATERNION_CORRECTION = GroupCorrection(kind="quaternion", frame_matrix=_IDENTITY_FRAME_MATRIX)
_UNIT_INTERVAL_GRIPPER_CORRECTION = GroupCorrection(kind="scalar_affine", in_min=0.0, in_max=1.0, flip=False)
_BIMANUAL_EEF_ACTION_DIMENSION_MAPPING = {
    "left_eef_position": (0, 3),
    "right_eef_position": (3, 6),
    "left_eef_orientation": (6, 12),
    "right_eef_orientation": (12, 18),
    "left_gripper": (18, 19),
    "right_gripper": (19, 20),
}
_BIMANUAL_EEF_STATE_DIMENSION_MAPPING = {
    "left_eef_position": (0, 3),
    "right_eef_position": (3, 6),
    "left_eef_orientation": (6, 10),
    "right_eef_orientation": (10, 14),
    "left_gripper": (14, 15),
    "right_gripper": (15, 16),
}

# =============================================================================
# Gripper poses from robot models
# =============================================================================
# Every source pose is the gripper's grasp point and orientation as given by the robot's published
# model, in a REP-103 frame (m, +x forward / +y left / +z up) shared by both arms. The orientation's
# rotation-matrix columns are the gripper's approach, jaw and up axes: approach points from the flange
# toward the fingers, the jaw lies along the fingers' opening axis, and up = approach x jaw points toward
# the wrist camera. Both arms use the same definition, so the unified body frame is the gripper-axes
# frame itself.
#
# The Beta (`agibot_g1_kinematics`), RoboCOIN AgileX (Split_aloha and Cobot_Magic;
# `agilex_aloha_kinematics`) and YAM (`yam_kinematics`) loaders emit these poses directly. The AgiBot
# World loader emits `gripper_{l,r}_center_link` in `arm_base_link`, so its orientation correction applies
# the frame change S (`_AGIBOT_G2_FRAME_CORRECTION`) as a similarity and the gripper axes A
# (`agibot_g2_kinematics.GRIPPER_AXES_IN_CENTER_LINK`) as the body correction S·A: S·R·Sᵀ·S·A = S·R·A.
#
# The RoboMIND 2.0 Franka, RealSource World and FineART loaders compute these poses from the recorded joint angles
# with the MuJoCo arm models of `robot_models.ARM_SPECS`, whose grasp points and gripper axes are the
# `ROBOMIND_FRANKA_*`, `REALSOURCE_*` and `TROSSEN_WXAI_*` constants below; RoboMIND 2.0's AgileX loader uses
# `agilex_aloha_kinematics`.
#
# The OpenNeoData single-arm and DROID loaders move recorded flange or tool poses to these poses with the
# `OPENNEODATA_*` and `DROID_*` constants below.
#
# xarm_real records each arm's pose as forward kinematics of UFACTORY's nominal xArm7 model (xarm_ros2
# `xarm7_default_kinematics.yaml`) to `link_eef`, followed by the rig's 0.215 m TCP along link_eef +z, the
# grasp point of its extended xArm Gripper fingers. Both arms share one REP-103 frame whose axes are the arm
# bases' axes. The gripper axes in link_eef are approach +z, jaw -y and up +x: the fingers open along y and
# the wrist camera sits on the +x side.


def _empirical_gripper_range(low: float, high: float, *, open_end: Literal["low", "high"]) -> GroupCorrection:
    """Map a gripper column's empirical [low, high] range onto [0, 1] with 1 = open."""
    return GroupCorrection(kind="scalar_affine", in_min=low, in_max=high, flip=open_end == "low")


# Grippers are each column's value as a fraction of its empirical range in that dataset: its 1st to
# 99th percentile over a sample of the training episodes, with the open end verified in wrist-camera
# frames at both extremes; 1 = open. Ranges whose percentiles lie within 1% of [0, 1] stay [0, 1]
# (MolmoYAM and ABC). RoboCOIN's fully open value differs by robot type, so its loader applies the
# per-robot-type range (`robocoin_lerobot_dataset.GRIPPER_OPEN_SCALE_RANGES`).
# AgiBot World: both columns span [-0.91, 0] with 0 = open. Beta: the state is a servo position in mm
# (34.62 open to 122.19 closed) and the action a [0, 1] command with 0 = open. xarm_real: both columns are
# xArm Gripper pulse positions, 80 closed to 843 open.
_AGIBOT_G2_GRIPPER_CORRECTION = _empirical_gripper_range(-0.91, 0.0, open_end="high")
_AGIBOT_BETA_ACTION_GRIPPER_CORRECTION = _empirical_gripper_range(0.0, 1.0, open_end="low")
_AGIBOT_BETA_STATE_GRIPPER_CORRECTION = _empirical_gripper_range(34.62, 122.19, open_end="low")
_XARM_REAL_GRIPPER_CORRECTION = _empirical_gripper_range(80.0, 843.0, open_end="high")


def _bimanual_eef_mapping_pair(
    *,
    action_source_spec: StateActionSpaceSpec,
    state_source_spec: StateActionSpaceSpec,
    position: GroupCorrection,
    orientation: GroupCorrection,
    action_gripper: GroupCorrection,
    state_gripper: GroupCorrection,
) -> tuple[ActionSpaceMapping, ActionSpaceMapping]:
    """Return the (action, state) mappings of one dataset onto the unified bimanual EEF spaces."""
    pose_corrections = {
        "left_eef_position": position,
        "left_eef_orientation": orientation,
        "right_eef_position": position,
        "right_eef_orientation": orientation,
    }
    action_mapping = ActionSpaceMapping(
        source_spec=action_source_spec,
        target_spec=UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC,
        dimension_mapping=dict(_BIMANUAL_EEF_ACTION_DIMENSION_MAPPING),
        corrections={**pose_corrections, "left_gripper": action_gripper, "right_gripper": action_gripper},
    )
    state_mapping = ActionSpaceMapping(
        source_spec=state_source_spec,
        target_spec=UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC,
        dimension_mapping=dict(_BIMANUAL_EEF_STATE_DIMENSION_MAPPING),
        corrections={**pose_corrections, "left_gripper": state_gripper, "right_gripper": state_gripper},
    )
    return action_mapping, state_mapping


# AgiBot World 2026 G2 poses are expressed in `arm_base_link`. This fixed rotation takes that frame into REP-103.
_AGIBOT_G2_FRAME_CORRECTION: Matrix3x3 = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
_AGIBOT_G2_POSITION_CORRECTION = GroupCorrection(
    kind="vector3", axis_perm=(0, 2, 1), axis_sign=(1.0, 1.0, -1.0), scale=1.0
)
_AGIBOT_G2_ORIENTATION_CORRECTION = GroupCorrection(
    kind="quaternion",
    frame_matrix=_AGIBOT_G2_FRAME_CORRECTION,
    body_matrix=_matrix3x3(np.asarray(_AGIBOT_G2_FRAME_CORRECTION) @ _agibot_g2_kinematics.GRIPPER_AXES_IN_CENTER_LINK),
)
AGIBOT_ACTION_TO_BIMANUAL_EEF_20D, AGIBOT_STATE_TO_BIMANUAL_EEF_16D = _bimanual_eef_mapping_pair(
    action_source_spec=AGIBOT_ACTION_SPEC,
    state_source_spec=AGIBOT_STATE_SPEC,
    position=_AGIBOT_G2_POSITION_CORRECTION,
    orientation=_AGIBOT_G2_ORIENTATION_CORRECTION,
    action_gripper=_AGIBOT_G2_GRIPPER_CORRECTION,
    state_gripper=_AGIBOT_G2_GRIPPER_CORRECTION,
)

AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D, AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D = _bimanual_eef_mapping_pair(
    action_source_spec=AGIBOT_ACTION_SPEC,
    state_source_spec=AGIBOT_STATE_SPEC,
    position=_IDENTITY_VECTOR3_CORRECTION,
    orientation=_IDENTITY_QUATERNION_CORRECTION,
    action_gripper=_AGIBOT_BETA_ACTION_GRIPPER_CORRECTION,
    state_gripper=_AGIBOT_BETA_STATE_GRIPPER_CORRECTION,
)

ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D, ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D = _bimanual_eef_mapping_pair(
    action_source_spec=ROBOCOIN_EEF_QUAT_ACTION_SPEC,
    state_source_spec=ROBOCOIN_EEF_QUAT_STATE_SPEC,
    position=_IDENTITY_VECTOR3_CORRECTION,
    orientation=_IDENTITY_QUATERNION_CORRECTION,
    action_gripper=_UNIT_INTERVAL_GRIPPER_CORRECTION,
    state_gripper=_UNIT_INTERVAL_GRIPPER_CORRECTION,
)

# Single-arm datasets put their arm in the unified right slot and record nothing for the left arm (their data configs'
# `absent_arms()` is ("left",)). Their loaders emit this 8D layout, identical for state and actions: the grasp-point
# position, the gripper-axes orientation as an xyzw quaternion and the gripper in [0, 1].
SINGLE_ARM_EEF_QUAT_SPEC = StateActionSpaceSpec(
    total_dim=8,
    dimensions=(
        DimensionSpec("right_eef_position", 0, 3, "linear", chunk_delta=True),
        DimensionSpec("right_eef_orientation", 3, 7, "slerp", chunk_delta=False),
        DimensionSpec("right_gripper", 7, 8, "step", chunk_delta=True),
    ),
    representation="absolute",
)
SINGLE_ARM_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D = ActionSpaceMapping(
    source_spec=SINGLE_ARM_EEF_QUAT_SPEC,
    target_spec=UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC,
    dimension_mapping={
        name: _BIMANUAL_EEF_ACTION_DIMENSION_MAPPING[name]
        for name in ("right_eef_position", "right_eef_orientation", "right_gripper")
    },
    corrections={
        "right_eef_position": _IDENTITY_VECTOR3_CORRECTION,
        "right_eef_orientation": _IDENTITY_QUATERNION_CORRECTION,
        "right_gripper": _UNIT_INTERVAL_GRIPPER_CORRECTION,
    },
)
SINGLE_ARM_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D = ActionSpaceMapping(
    source_spec=SINGLE_ARM_EEF_QUAT_SPEC,
    target_spec=UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC,
    dimension_mapping={
        name: _BIMANUAL_EEF_STATE_DIMENSION_MAPPING[name]
        for name in ("right_eef_position", "right_eef_orientation", "right_gripper")
    },
    corrections={
        "right_eef_position": _IDENTITY_VECTOR3_CORRECTION,
        "right_eef_orientation": _IDENTITY_QUATERNION_CORRECTION,
        "right_gripper": _UNIT_INTERVAL_GRIPPER_CORRECTION,
    },
)

YAM_ACTION_TO_BIMANUAL_EEF_20D, YAM_STATE_TO_BIMANUAL_EEF_16D = _bimanual_eef_mapping_pair(
    action_source_spec=YAM_EEF_ACTION_SPEC,
    state_source_spec=YAM_EEF_STATE_SPEC,
    position=_IDENTITY_VECTOR3_CORRECTION,
    orientation=_IDENTITY_QUATERNION_CORRECTION,
    action_gripper=_UNIT_INTERVAL_GRIPPER_CORRECTION,
    state_gripper=_UNIT_INTERVAL_GRIPPER_CORRECTION,
)

XARM_GRIPPER_AXES_IN_LINK_EEF: Matrix3x3 = ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
XARM_REAL_GRASP_POINT_IN_LINK_EEF: tuple[float, float, float] = (0.0, 0.0, 0.215)
XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D, XARM_REAL_STATE_TO_BIMANUAL_EEF_16D = _bimanual_eef_mapping_pair(
    action_source_spec=XARM_REAL_ACTION_SPEC,
    state_source_spec=XARM_REAL_STATE_SPEC,
    position=_IDENTITY_VECTOR3_CORRECTION,
    orientation=GroupCorrection(
        kind="quaternion", frame_matrix=_IDENTITY_FRAME_MATRIX, body_matrix=XARM_GRIPPER_AXES_IN_LINK_EEF
    ),
    action_gripper=_XARM_REAL_GRIPPER_CORRECTION,
    state_gripper=_XARM_REAL_GRIPPER_CORRECTION,
)

# RoboMIND 2.0's Franka arms carry the Franka Hand with its fingers opening along link7's y axis, 45 degrees from
# MuJoCo Menagerie's mount, and the wrist camera on link7's +x side (both measured from wrist-camera motion). The grasp
# point is the fingertip pads' centroid in Menagerie's hand, 0.1029 m past the hand's flange, itself 0.107 m along
# link7 +z. Gripper axes in link7: approach +z, jaw -y, up +x.
ROBOMIND_FRANKA_GRIPPER_AXES_IN_LINK7: Matrix3x3 = ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
ROBOMIND_FRANKA_GRASP_POINT_IN_LINK7: tuple[float, float, float] = (0.0, 0.0, 0.107 + 0.1029)
# RealSource World's RS-02 carries a two-finger linkage gripper on each RM75 arm's link 7. The grasp point is the
# centroid of the closed finger pads' contact surfaces, 0.2091 m along link 7 +z in the RS-02 description (computed
# by posing its pad meshes through its joints; the pads' inertial centroids sit at the same height), and the fingers
# open along link 7's y axis. Each wrist camera sits on the outer side of its arm, at link 7 +x on the left arm and -x
# on the right (the description's camera links), so the arms' gripper axes in link 7 differ: approach +z for both,
# jaw -y and up +x on the left, jaw +y and up -x on the right.
REALSOURCE_GRASP_POINT_IN_LINK7: tuple[float, float, float] = (0.0, 0.0, 0.2091)
REALSOURCE_LEFT_GRIPPER_AXES_IN_LINK7: Matrix3x3 = ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
REALSOURCE_RIGHT_GRIPPER_AXES_IN_LINK7: Matrix3x3 = ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
# FineART's Trossen WidowX AI arms carry a parallel gripper whose fingers slide along link 6's y axis, with the wrist
# camera on link 6's +z side (Menagerie's `trossen_wxai`). The grasp point is Trossen's own tool frame: the fixed joint
# `ee_gripper` of `urdf/macros/_wxai.urdf.xacro` (TrossenRobotics/trossen_arm_description) puts it 0.156062 m along
# link 6 +x. Gripper axes in link 6: approach +x, jaw +y, up +z.
TROSSEN_WXAI_GRASP_POINT_IN_LINK6: tuple[float, float, float] = (0.156062, 0.0, 0.0)
TROSSEN_WXAI_GRIPPER_AXES_IN_LINK6: Matrix3x3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

# OpenNeoData's single-arm UR5e and Flexiv Rizon 4s rigs record a tool pose: on the UR5e the flange, on the Flexiv a
# tool point the operators set 0.150 m beyond the flange (0.231 m along link7's z in MuJoCo Menagerie's Rizon 4),
# between the fingers near their middle. Both carry NeoteAI's tactile parallel gripper. The gripper axes in each tool
# frame were measured from wrist-camera motion against tool-frame translation (the jaws open along the image's
# horizontal axis and the camera looks along the approach axis): UR5e approach +z, jaw -x, up -y; Flexiv approach +z,
# jaw +y, up -x. Distances along +z were read off side-on frames of the third-person cameras, each calibrated on the
# gripper's mount light (~10 px/cm): the near-closed fingertips at 0.18 m (UR5e, 95% CI 0.169-0.195 across two reading
# methods) and 0.075 m (Flexiv, 0.066-0.088) from the recorded tool point, pulling back ~1.5 cm (UR5e) and ~3.3 cm
# (Flexiv) when fully open. The grasp point is the centre of the tactile sensor block on each finger, 4 cm short of
# the fingertips on both arms' identical grippers (the gel pads themselves are not resolvable): 0.18 - 0.04 m on the
# UR5e and 0.075 - 0.04 m on the Flexiv. Its error is about +-1 cm.
OPENNEODATA_UR5E_GRASP_POINT_IN_TOOL: tuple[float, float, float] = (0.0, 0.0, 0.140)
OPENNEODATA_UR5E_GRIPPER_AXES_IN_TOOL: Matrix3x3 = ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
OPENNEODATA_FLEXIV_GRASP_POINT_IN_TOOL: tuple[float, float, float] = (0.0, 0.0, 0.035)
OPENNEODATA_FLEXIV_GRIPPER_AXES_IN_TOOL: Matrix3x3 = ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))

# DROID's Franka Panda and FR3 rigs record the flange pose (Polymetis' end-effector frame, MuJoCo Menagerie's link7
# moved 0.107 m along its z, not turned) with a Robotiq 2F-85 on it. The gripper axes in the flange were measured from
# wrist-camera motion against flange translation: approach +z, jaw +y, up -x. The fingertips sit 0.167 m along +z (95%
# CI 0.165-0.170), read off side-on frames of exterior cameras whose poses were refined against the arm model's
# silhouette (66 episodes, 11 labs; an automatic silhouette measure and the second camera agree within 0.6 cm). The pads
# are not resolvable in the 640x360 video, so the grasp point is the fingertips less Menagerie's 2F-85 tip-to-pad-centre
# distance (0.0187 m).
DROID_GRASP_POINT_IN_FLANGE: tuple[float, float, float] = (0.0, 0.0, 0.148)
DROID_GRIPPER_AXES_IN_FLANGE: Matrix3x3 = ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))


def identity_mapping(spec: StateActionSpaceSpec) -> ActionSpaceMapping:
    """`spec` read as it is: each group onto the group of the same name and span.

    Achieved-action chunks need a mapping even in a robot's own space, to re-point the measured state rows (and, for
    commanded groups, the commanded rows) at the action groups of the same name.
    """
    return ActionSpaceMapping(
        source_spec=spec,
        target_spec=spec,
        dimension_mapping={dim.name: (dim.start_idx, dim.end_idx) for dim in spec.dimensions},
    )


YAM_JOINT_ACTION_IDENTITY = identity_mapping(YAM_JOINT_ACTION_SPEC)
YAM_JOINT_STATE_IDENTITY = identity_mapping(YAM_JOINT_STATE_SPEC)


# =============================================================================
# Interpolation functions
# =============================================================================
#
# Trajectory interpolation supports rotation-6D groups by decoding to quaternions, applying SLERP, and
# re-encoding.


def rot6d_to_quat_xyzw_np(rot6d: at.Float[np.ndarray, "*b 6"]) -> at.Float[np.ndarray, "*b 4"]:
    """Convert a 6D rotation representation to (x, y, z, w) quaternions.

    The 6D representation (Zhou et al., 2019) is the first two columns of the 3x3 rotation
    matrix, laid out as `(r00, r10, r20, r01, r11, r21)`. The full matrix is recovered by
    Gram-Schmidt: normalize the first column, orthogonalize the second against it, and take the
    third column as their cross product. Both input columns must be nonzero and non-collinear.
    Output convention matches SciPy and ROS. A row holding a non-finite value (a frame without a
    pose) comes out all NaN.

    Raises:
        ValueError: If the first column, or the second column after Gram-Schmidt orthogonalization
            against the first, of a row with a pose has norm below `1e-6` (checked before dividing by that
            norm) — i.e. a zero or near-zero column, or two collinear columns. Training-side callers never
            hit this: their 6D input is always encoded from a well-conditioned source quaternion via
            `quat_xyzw_to_rot6d_np`. Predicted rotations can be degenerate, so check their basis
            before converting them to quaternions.
    """
    eps = 1e-6
    batch_shape = rot6d.shape[:-1]
    num_rotations = int(np.prod(batch_shape))
    flat = rot6d.reshape(num_rotations, 6)
    has_rotation = np.isfinite(flat).all(axis=1)
    quat = np.full((num_rotations, 4), np.nan)
    if has_rotation.any():
        flattened_indices = np.flatnonzero(has_rotation)
        col0 = flat[has_rotation, 0:3]
        col1 = flat[has_rotation, 3:6]
        col0_norm = np.linalg.norm(col0, axis=1)
        degenerate_col0 = np.flatnonzero(col0_norm < eps)
        if degenerate_col0.size > 0:
            raise ValueError(
                f"rot6d_to_quat_xyzw_np: first column norm {col0_norm[degenerate_col0[0]]:.3e} < {eps:.1e} "
                f"at flattened index {int(flattened_indices[degenerate_col0[0]])} (of {num_rotations}); cannot "
                "normalize a near-zero column into a rotation basis vector."
            )
        basis0 = col0 / col0_norm[:, None]
        col1_orthogonal = col1 - np.sum(basis0 * col1, axis=1, keepdims=True) * basis0
        col1_orthogonal_norm = np.linalg.norm(col1_orthogonal, axis=1)
        degenerate_col1 = np.flatnonzero(col1_orthogonal_norm < eps)
        if degenerate_col1.size > 0:
            raise ValueError(
                "rot6d_to_quat_xyzw_np: second column norm after Gram-Schmidt orthogonalization "
                f"{col1_orthogonal_norm[degenerate_col1[0]]:.3e} < {eps:.1e} at flattened index "
                f"{int(flattened_indices[degenerate_col1[0]])} (of {num_rotations}); the two input columns are "
                "collinear (or the second is zero), so no unique rotation basis exists."
            )
        basis1 = col1_orthogonal / col1_orthogonal_norm[:, None]
        basis2 = np.cross(basis0, basis1)
        matrix = np.stack([basis0, basis1, basis2], axis=2)  # the bases as matrix columns
        quat[has_rotation] = Rotation.from_matrix(matrix).as_quat()
    return quat.reshape(*batch_shape, 4).astype(rot6d.dtype)


def quat_xyzw_to_rot6d_np(quat: at.Float[np.ndarray, "*b 4"]) -> at.Float[np.ndarray, "*b 6"]:
    """Encode xyzw quaternions as `(r00, r10, r20, r01, r11, r21)`.

    A row holding a non-finite value (a frame without a pose) comes out all NaN.
    """
    batch_shape = quat.shape[:-1]
    num_rotations = int(np.prod(batch_shape))
    flat = quat.reshape(num_rotations, 4)
    has_rotation = np.isfinite(flat).all(axis=1)
    rot6d = np.full((num_rotations, 6), np.nan)
    if has_rotation.any():
        matrices = Rotation.from_quat(flat[has_rotation]).as_matrix()
        rot6d[has_rotation] = np.concatenate((matrices[:, :, 0], matrices[:, :, 1]), axis=-1)
    return rot6d.reshape(*batch_shape, 6).astype(quat.dtype)


def interpolate_linear_np(
    values: np.ndarray,
    source_times: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    """`values` (one row per source time) linearly interpolated at `target_times`, holding the end rows
    outside the source range. `source_times` must be sorted ascending."""
    source_len = source_times.shape[0]
    right_indices = np.searchsorted(source_times, target_times, side="right")
    right_indices = np.minimum(right_indices, source_len - 1)
    left_indices = np.maximum(right_indices - 1, 0)

    left_values = values[left_indices]
    right_values = values[right_indices]
    left_times = source_times[left_indices]
    right_times = source_times[right_indices]

    time_diff = np.maximum(right_times - left_times, 1e-8)
    t = np.clip((target_times - left_times) / time_diff, 0.0, 1.0)[:, None]
    return left_values + t * (right_values - left_values)


def interpolate_step_np(
    values: np.ndarray,
    source_times: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    """`values` sampled at `target_times` with a zero-order hold: each target takes the row of the latest
    source time at or before it (the first row before the source range). `source_times` must be sorted."""
    source_len = source_times.shape[0]
    indices = np.searchsorted(source_times, target_times, side="right") - 1
    indices = np.clip(indices, 0, source_len - 1)
    return values[indices]


def interpolate_slerp_np(
    quaternions: np.ndarray,
    source_times: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    """Unit quaternions (xyzw rows, one per source time) spherically interpolated at `target_times`.

    Takes the shorter arc between neighbours and falls back to normalized linear interpolation when they are
    nearly parallel. Holds the end rows outside the source range; `source_times` must be sorted ascending."""
    source_len = source_times.shape[0]
    right_indices = np.searchsorted(source_times, target_times, side="right")
    right_indices = np.minimum(right_indices, source_len - 1)
    left_indices = np.maximum(right_indices - 1, 0)

    q1 = quaternions[left_indices]
    q2 = quaternions[right_indices]
    left_times = source_times[left_indices]
    right_times = source_times[right_indices]

    time_diff = np.maximum(right_times - left_times, 1e-8)
    t = np.clip((target_times - left_times) / time_diff, 0.0, 1.0)

    dot = np.sum(q1 * q2, axis=-1, keepdims=True)
    q2 = np.where(dot < 0, -q2, q2)
    dot = np.abs(dot)

    threshold = 0.9995
    linear_mask = dot > threshold

    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.maximum(np.sin(theta), 1e-8)

    t_col = t[:, None]
    s1 = np.sin((1 - t_col) * theta) / sin_theta
    s2 = np.sin(t_col * theta) / sin_theta
    result_slerp = s1 * q1 + s2 * q2

    result_linear = (1 - t_col) * q1 + t_col * q2
    result_linear = result_linear / np.linalg.norm(result_linear, axis=-1, keepdims=True)

    result = np.where(linear_mask, result_linear, result_slerp)
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


def interpolate_trajectory_np(
    trajectory: at.Float[np.ndarray, "source_steps trajectory_dim"],
    source_times: at.Float[np.ndarray, " source_steps"],
    target_times: at.Float[np.ndarray, " target_steps"],
    spec: StateActionSpaceSpec,
) -> at.Float[np.ndarray, "target_steps trajectory_dim"]:
    """`trajectory` resampled from `source_times` to `target_times`, each dimension group interpolated as its
    `spec` entry's `interpolation_type` says."""
    result_parts = []
    for dim_spec in sorted(spec.dimensions, key=lambda d: d.start_idx):
        dim_values = trajectory[:, dim_spec.start_idx : dim_spec.end_idx]
        if dim_spec.interpolation_type == "linear":
            interp_values = interpolate_linear_np(dim_values, source_times, target_times)
        elif dim_spec.interpolation_type == "step":
            interp_values = interpolate_step_np(dim_values, source_times, target_times)
        elif dim_spec.interpolation_type == "slerp":
            interp_values = interpolate_slerp_np(dim_values, source_times, target_times)
        elif dim_spec.interpolation_type == "rotation_6d":
            quaternion_values = rot6d_to_quat_xyzw_np(dim_values)
            interp_values = quat_xyzw_to_rot6d_np(interpolate_slerp_np(quaternion_values, source_times, target_times))
        else:
            raise ValueError(f"Unknown interpolation type: {dim_spec.interpolation_type}")
        result_parts.append(interp_values)
    return np.concatenate(result_parts, axis=-1)
