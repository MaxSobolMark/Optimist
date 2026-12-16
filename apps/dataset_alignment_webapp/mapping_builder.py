"""Turn single-axis isolation answers into a corrected unified mapping + pasteable code.

The isolation form walks one axis at a time and asks the human to identify what each axis
*physically* is: which canonical REP-103 direction a position motion / rotation spin really
is, and which gripper extreme is open. This module converts those identifications into
`GroupCorrection`s that bring each dataset into `CANONICAL_CONVENTION`, and emits the two
`ActionSpaceMapping` overrides (state + action) as a copy-pasteable code block.

Derivation is geometric and dataset-agnostic:
  - position / base: the 3 axis identifications define a signed permutation (axis swap +
    sign); a units choice sets the scale -> a "vector3" correction.
  - orientation / base spin: the 3 spin identifications define the 3x3 frame change `S`
    (column i = sign_i * e_{canonical_i}, so `canonical = S · dataset`) -> a "quaternion"
    correction applied as `R -> S R Sᵀ`.
  - gripper: the global [min, max] (measured over the whole dataset) plus which extreme is
    open -> a "scalar_affine" correction onto [0, 1], 1 = open.
  - the base action group is a 6D velocity; the "vector3" block-wise rule means the base
    position frame-fix applies to it directly (linear velocity transforms like a position).

Imports only the lightweight (numpy/scipy-only) `unified_state_action_spaces`, so it stays
Mac-importable and unit-testable without the heavy ML stack.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np

import optimist_core.unified_state_action_spaces as _sas

CanonicalAxis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
Units = Literal["m", "cm", "mm"]
GripperOpenExtreme = Literal["min", "max"]

CANONICAL_AXIS_OPTIONS: tuple[CanonicalAxis, ...] = ("+x", "-x", "+y", "-y", "+z", "-z")
UNIT_OPTIONS: tuple[Units, ...] = ("m", "cm", "mm")

# Human-friendly labels for the canonical signed axes (REP-103: +x fwd, +y left, +z up).
# Values stay the `CanonicalAxis` tokens so derivation is unchanged — only the display differs.
_POSITION_DIRECTION_LABELS: dict[str, str] = {
    "+x": "forward  (+x)",
    "-x": "backward  (-x)",
    "+y": "left  (+y)",
    "-y": "right  (-y)",
    "+z": "up  (+z)",
    "-z": "down  (-z)",
}
# Body-frame rotation names with a physical analogy (for an EEF holding something): roll =
# twist/pour about the forward axis, pitch = tilt up/down about the left axis, yaw = swivel
# left/right about the up axis. The sign is the right-hand-rule sense about that axis.
_ROTATION_AXIS_LABELS: dict[str, str] = {
    "+x": "roll + — twist/pour (about +x = forward)",
    "-x": "roll - — twist/pour (about -x)",
    "+y": "pitch + — tilt up/down (about +y = left)",
    "-y": "pitch - — tilt up/down (about -y)",
    "+z": "yaw + — swivel L/R (about +z = up)",
    "-z": "yaw - — swivel L/R (about -z)",
}


def axis_choices(kind: str) -> list[tuple[str, str]]:
    """`(label, value)` radio choices for a question; value is the `CanonicalAxis` token.

    Linear axes (position, base linear velocity) read as directions (forward/back/left/right/
    up/down); rotational axes (orientation spin, base angular velocity) read as roll/pitch/yaw
    — both far easier to pick than a bare `+x` / `-y`.
    """
    labels = _ROTATION_AXIS_LABELS if kind == "rotation" else _POSITION_DIRECTION_LABELS
    return [(labels[token], token) for token in CANONICAL_AXIS_OPTIONS]


_UNIT_SCALE: dict[str, float] = {"m": 1.0, "cm": 0.01, "mm": 0.001}
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
_BODY_LABEL = {"left": "Left EEF", "right": "Right EEF", "base": "Base"}


@dataclasses.dataclass(frozen=True)
class MappingTarget:
    """Which `ActionSpaceMapping` names a dataset's generated corrections override."""

    state_mapping_name: str
    action_mapping_name: str


# Keyed by `DatasetAccessor.ds_kind`. The names are the module-level mappings in
# `unified_state_action_spaces` the generated code overrides.
MAPPING_TARGETS: dict[str, MappingTarget] = {
    "agibot": MappingTarget("AGIBOT_STATE_TO_BIMANUAL_EEF_16D", "AGIBOT_ACTION_TO_BIMANUAL_EEF_20D"),
    "agibot_beta": MappingTarget("AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D", "AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D"),
    "robocoin": MappingTarget(
        "ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D", "ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D"
    ),
    # Second RoboCOIN side (for direct repo-vs-repo comparison); same mapping as `robocoin`.
    "robocoin_b": MappingTarget(
        "ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D", "ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D"
    ),
    "xarm": MappingTarget("XARM_REAL_STATE_TO_BIMANUAL_EEF_16D", "XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D"),
    "yam": MappingTarget("YAM_STATE_TO_BIMANUAL_EEF_16D", "YAM_ACTION_TO_BIMANUAL_EEF_20D"),
    # ABC-130k uses the same YAM embodiment and mappings as `yam`.
    "abc": MappingTarget("YAM_STATE_TO_BIMANUAL_EEF_16D", "YAM_ACTION_TO_BIMANUAL_EEF_20D"),
}


def _parse_axis(token: str) -> tuple[int, float]:
    """'+y' -> (1, +1.0); '-z' -> (2, -1.0)."""
    return _AXIS_INDEX[token[1]], (-1.0 if token[0] == "-" else 1.0)


@dataclasses.dataclass(frozen=True)
class AxisQuestion:
    """One step of the form. `key` matches an `axis_isolation` target (or gripper arm)."""

    key: str
    prompt: str
    kind: Literal["position", "rotation", "gripper"]
    body: str  # "left" / "right" / "base"
    group: str  # source-group name the answer contributes to


def form_questions() -> list[AxisQuestion]:
    """Ordered form: arm positions, then arm rotations, then grippers."""
    questions: list[AxisQuestion] = []
    questions.extend(
        AxisQuestion(
            f"{arm}_pos_{name}",
            f"{_BODY_LABEL[arm]} +{name}: which canonical direction is this motion?",
            "position",
            arm,
            f"{arm}_eef_position",
        )
        for arm in ("left", "right")
        for name in ("x", "y", "z")
    )
    questions.extend(
        AxisQuestion(
            f"{arm}_rot_{name}",
            f"{_BODY_LABEL[arm]} spin about {name}: which canonical axis is it really about?",
            "rotation",
            arm,
            f"{arm}_eef_orientation",
        )
        for arm in ("left", "right")
        for name in ("x", "y", "z")
    )
    questions.extend(
        AxisQuestion(
            f"{arm}_gripper", f"{_BODY_LABEL[arm]} gripper: which extreme is OPEN?", "gripper", arm, f"{arm}_gripper"
        )
        for arm in ("left", "right")
    )
    return questions


@dataclasses.dataclass(frozen=True)
class DerivedCorrections:
    """The per-group corrections derived from a completed form for one dataset."""

    arm: dict[str, _sas.GroupCorrection]  # left/right eef position/orientation + gripper groups


def _signed_permutation(
    answers_xyz: list[tuple[int, float]],
) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    """3 (canonical_axis, sign) identifications -> (axis_perm, axis_sign), validating a bijection."""
    perm: list[int | None] = [None, None, None]
    sign: list[float | None] = [None, None, None]
    for source_axis, (canonical_axis, axis_sign) in enumerate(answers_xyz):
        if perm[canonical_axis] is not None:
            raise ValueError("Two source axes map to the same canonical axis; identifications must be a bijection.")
        perm[canonical_axis] = source_axis
        sign[canonical_axis] = axis_sign
    if any(p is None for p in perm):
        raise ValueError("Axis identifications do not cover all of x/y/z.")
    return tuple(perm), tuple(sign)  # type: ignore[return-value]


def _frame_matrix(answers_xyz: list[tuple[int, float]]) -> tuple[tuple[float, ...], ...]:
    """3 spin identifications -> the 3x3 frame change `S` (canonical = S · dataset)."""
    matrix = np.zeros((3, 3))
    seen: set[int] = set()
    for source_axis, (canonical_axis, axis_sign) in enumerate(answers_xyz):
        if canonical_axis in seen:
            raise ValueError("Two spins map to the same canonical axis; identifications must be a bijection.")
        seen.add(canonical_axis)
        matrix[canonical_axis, source_axis] = axis_sign
    return tuple(tuple(float(x) for x in row) for row in matrix)


def derive_corrections(
    *,
    axis_answers: dict[str, str],
    units: dict[str, str],
    gripper_open_extreme: dict[str, str],
    gripper_ranges: dict[str, tuple[float, float]],
) -> DerivedCorrections:
    """Build the per-group corrections from a completed set of form answers.

    `axis_answers` maps each arm position/rotation key (e.g. "left_pos_x") to a `CanonicalAxis`;
    `units` maps each arm to its position units; `gripper_open_extreme`/`gripper_ranges` map each
    arm to which extreme is open + its [min, max].
    """
    arm: dict[str, _sas.GroupCorrection] = {}
    for side in ("left", "right"):
        position_answers = [_parse_axis(axis_answers[f"{side}_pos_{name}"]) for name in ("x", "y", "z")]
        axis_perm, axis_sign = _signed_permutation(position_answers)
        arm[f"{side}_eef_position"] = _sas.GroupCorrection(
            kind="vector3", axis_perm=axis_perm, axis_sign=axis_sign, scale=_UNIT_SCALE[units[side]]
        )
        rotation_answers = [_parse_axis(axis_answers[f"{side}_rot_{name}"]) for name in ("x", "y", "z")]
        arm[f"{side}_eef_orientation"] = _sas.GroupCorrection(
            kind="quaternion", frame_matrix=_frame_matrix(rotation_answers)
        )
        low, high = gripper_ranges[side]
        # If the OPEN extreme is the minimum value, flip so min -> 1 (open) after normalization.
        arm[f"{side}_gripper"] = _sas.GroupCorrection(
            kind="scalar_affine", in_min=low, in_max=high, flip=gripper_open_extreme[side] == "min"
        )

    return DerivedCorrections(arm=arm)


def state_corrections(derived: DerivedCorrections) -> dict[str, _sas.GroupCorrection]:
    """Correction dict for the 16D state mapping."""
    return dict(derived.arm)


def action_corrections(derived: DerivedCorrections) -> dict[str, _sas.GroupCorrection]:
    """Correction dict for the 20D action mapping.

    The same per-arm groups as the state: both spaces carry position, orientation and gripper for
    each arm, and a group's correction is keyed by name, so the orientation correction applies to
    the state's quaternion and the action's 6D rotation alike.
    """
    return dict(derived.arm)


# ---------------------------------------------------------------------------
# Code generation
# ---------------------------------------------------------------------------
def _format_number(value: float) -> str:
    return f"{value:.1f}" if value == round(value) else repr(value)


def _format_correction(correction: _sas.GroupCorrection) -> str:
    if correction.kind == "vector3":
        return (
            f'GroupCorrection(kind="vector3", axis_perm={correction.axis_perm}, '
            f"axis_sign={correction.axis_sign}, scale={correction.scale!r})"
        )
    if correction.kind == "quaternion":
        rows = ", ".join("(" + ", ".join(_format_number(x) for x in row) + ")" for row in correction.frame_matrix)
        return f'GroupCorrection(kind="quaternion", frame_matrix=({rows}))'
    return (
        f'GroupCorrection(kind="scalar_affine", in_min={correction.in_min!r}, '
        f"in_max={correction.in_max!r}, flip={correction.flip!r})"
    )


def _format_corrections(corrections: dict[str, _sas.GroupCorrection]) -> str:
    lines = [f'        "{name}": {_format_correction(c)},' for name, c in corrections.items()]
    return "{\n" + "\n".join(lines) + "\n    }"


# ---------------------------------------------------------------------------
# JSON (de)serialization — lets the form write a machine-loadable corrections file
# that `--corrections-file` re-applies so the matching tab can sanity-check the fix.
# ---------------------------------------------------------------------------
def _correction_to_dict(correction: _sas.GroupCorrection) -> dict:
    if correction.kind == "vector3":
        return {
            "kind": "vector3",
            "axis_perm": list(correction.axis_perm),
            "axis_sign": list(correction.axis_sign),
            "scale": correction.scale,
        }
    if correction.kind == "quaternion":
        return {"kind": "quaternion", "frame_matrix": [list(row) for row in correction.frame_matrix]}
    return {"kind": "scalar_affine", "in_min": correction.in_min, "in_max": correction.in_max, "flip": correction.flip}


def _correction_from_dict(payload: dict) -> _sas.GroupCorrection:
    kind = payload["kind"]
    if kind == "vector3":
        return _sas.GroupCorrection(
            kind="vector3",
            axis_perm=tuple(payload["axis_perm"]),
            axis_sign=tuple(payload["axis_sign"]),
            scale=payload["scale"],
        )
    if kind == "quaternion":
        return _sas.GroupCorrection(
            kind="quaternion", frame_matrix=tuple(tuple(row) for row in payload["frame_matrix"])
        )
    return _sas.GroupCorrection(
        kind="scalar_affine", in_min=payload["in_min"], in_max=payload["in_max"], flip=payload["flip"]
    )


def corrections_to_json(derived: DerivedCorrections) -> dict:
    """Serialize one dataset's state + action corrections to a JSON-able dict."""
    return {
        "state": {group: _correction_to_dict(c) for group, c in state_corrections(derived).items()},
        "action": {group: _correction_to_dict(c) for group, c in action_corrections(derived).items()},
    }


def corrections_from_json(payload: dict) -> tuple[dict[str, _sas.GroupCorrection], dict[str, _sas.GroupCorrection]]:
    """Rebuild `(state_corrections, action_corrections)` group dicts from a serialized payload."""
    state = {group: _correction_from_dict(d) for group, d in payload.get("state", {}).items()}
    action = {group: _correction_from_dict(d) for group, d in payload.get("action", {}).items()}
    return state, action


def emit_mapping_code(
    *,
    dataset_label: str,
    target: MappingTarget,
    derived: DerivedCorrections,
    provenance: str,
) -> str:
    """Emit the pasteable code overriding `target`'s two mappings with the derived corrections."""
    state = _format_corrections(state_corrections(derived))
    action = _format_corrections(action_corrections(derived))
    return (
        f"# Auto-generated by the dataset-alignment form (apps/dataset_alignment_webapp) for {dataset_label}.\n"
        f"# Canonical convention: {_sas.CANONICAL_CONVENTION}\n"
        f"# {provenance}\n"
        f"# Paste at the BOTTOM of packages/optimist-core/src/optimist_core/unified_state_action_spaces.py (after the existing\n"
        f"# definitions); these override the two mappings with the derived corrections.\n"
        f"import dataclasses\n\n"
        f"{target.state_mapping_name} = dataclasses.replace(\n"
        f"    {target.state_mapping_name},\n"
        f"    corrections={state},\n"
        f")\n"
        f"{target.action_mapping_name} = dataclasses.replace(\n"
        f"    {target.action_mapping_name},\n"
        f"    corrections={action},\n"
        f")\n"
    )
