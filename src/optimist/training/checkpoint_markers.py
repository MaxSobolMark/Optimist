"""Convention markers a checkpoint records in its `assets` directory.

A marker names the convention the saved weights were trained under (the gripper-pose convention of the unified spaces,
the token position convention of the joint video model's non-video tokens), so a loader can refuse weights it would
otherwise read under a different one. The checkpoint manager wrapper (`checkpoints`) writes these markers when it saves,
and it and the loaders (`weight_loaders`) read them, so they live apart from either.
"""

from __future__ import annotations

import json
from typing import get_args

from etils import epath

import optimist.video_prediction.joint.config as _joint_config
import optimist_core.unified_state_action_spaces as _unified_state_action_spaces

POSE_CONVENTION_FILENAME = "pose_convention.json"


def save_pose_convention(assets_dir: epath.Path | str, convention: dict[str, str] | None = None) -> None:
    """Record the gripper-pose convention of the unified spaces a checkpoint was trained under.

    Defaults to the convention this code builds; passing `convention` re-records another checkpoint's marker
    verbatim (for checkpoints assembled from existing ones).
    """
    if convention is None:
        convention = _unified_state_action_spaces.gripper_pose_convention_marker()
    assets_path = epath.Path(assets_dir)
    assets_path.mkdir(parents=True, exist_ok=True)
    (assets_path / POSE_CONVENTION_FILENAME).write_text(json.dumps(convention, sort_keys=True))


def load_pose_convention(assets_dir: epath.Path | str) -> dict[str, str] | None:
    """The gripper-pose convention marker a checkpoint's assets record, or None for a checkpoint that predates it."""
    marker_path = epath.Path(assets_dir) / POSE_CONVENTION_FILENAME
    if not marker_path.exists():
        return None
    return json.loads(marker_path.read_text())


TOKEN_POSITION_CONVENTION_FILENAME = "token_position_convention.json"


def save_token_position_convention(assets_dir: epath.Path | str, convention: str | None = None) -> None:
    """Record the token position convention a checkpoint's non-video tokens (experts, candidate actions) were trained
    under.

    Defaults to the convention this code implements; passing `convention` re-records another checkpoint's marker
    verbatim (for checkpoints assembled from existing ones).
    """
    if convention is None:
        convention = _joint_config.TOKEN_POSITION_CONVENTION
    assets_path = epath.Path(assets_dir)
    assets_path.mkdir(parents=True, exist_ok=True)
    (assets_path / TOKEN_POSITION_CONVENTION_FILENAME).write_text(
        json.dumps({"token_position_convention": convention}, sort_keys=True)
    )


def load_token_position_convention(assets_dir: epath.Path | str) -> str | None:
    """The token position convention a checkpoint's assets record, or None for a checkpoint that records none.

    A checkpoint records none when it was saved before the record existed or by training code that does not write it.
    """
    marker_path = epath.Path(assets_dir) / TOKEN_POSITION_CONVENTION_FILENAME
    if not marker_path.exists():
        return None
    return json.loads(marker_path.read_text())["token_position_convention"]


TOKEN_POSITION_CONVENTION_ATTESTATION_FILENAME = "token_position_convention_attestation.json"


def attest_token_position_convention(
    checkpoint_step_dir: epath.Path | str, convention: str, *, attestation: str
) -> None:
    """Record the token position convention of a checkpoint that records none, on the word of whoever knows how it was
    trained.

    Training code that does not write the record leaves checkpoints that every guard refuses, whichever convention
    they were trained under. When the code that saved the checkpoint is known to place the non-video tokens under
    `convention`, this writes `assets/token_position_convention.json` under `checkpoint_step_dir` (the `<step>`
    directory that holds `params` and `assets`) and, beside it, `assets/token_position_convention_attestation.json`
    with `attestation`, the stated basis (the training code's commit and why it places tokens under `convention`). It
    never replaces a record, including a legacy one: a checkpoint that records a convention was trained under it.

        uv run python -c "import optimist.training.checkpoint_markers as m; m.attest_token_position_convention(
            '<checkpoint_dir>/<step>', 'pose_times_in_state_cell', attestation='<commit and basis>')"
    """
    step_dir = epath.Path(checkpoint_step_dir)
    if convention not in get_args(_joint_config.TokenPositionConvention):
        raise ValueError(
            f"convention must be one of {get_args(_joint_config.TokenPositionConvention)}, got {convention!r}."
        )
    if not attestation.strip():
        raise ValueError("An attestation needs the text saying why the checkpoint was trained under the convention.")
    if not (step_dir / "params").exists():
        raise FileNotFoundError(f"{step_dir} holds no params: it is not a checkpoint step directory.")
    recorded = load_token_position_convention(step_dir / "assets")
    if recorded is not None:
        raise ValueError(
            f"The checkpoint at {step_dir} already records the {recorded!r} token position convention; an attestation "
            "does not replace a record."
        )
    save_token_position_convention(step_dir / "assets", convention)
    (step_dir / "assets" / TOKEN_POSITION_CONVENTION_ATTESTATION_FILENAME).write_text(
        json.dumps({"attested_convention": convention, "attestation": attestation}, sort_keys=True)
    )
