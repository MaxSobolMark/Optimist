"""Read and write per-dataset-occurrence eligibility sidecars used by rolling fragments.

Each sidecar maps positional episode indices to the exact transition starts retained by the
unsharded training loader. A positional episode index is a row index into the repository's
episode-boundary table, not the dataset-native ``episode_index`` field, which may contain gaps.
Each start is a repository-local frame index in the same coordinate system as the loader's
``global_index`` second column, not an offset within its episode. Rolling-fragment planning
consumes the exact indices.

Sidecars are grouped by a hash of every ``DataConfig`` field that can affect the retained
transition-start index, together with the loader's action horizon. A configuration change selects a new sidecar
directory instead of silently reusing indices computed under different sampling semantics.

Each occurrence also records a fingerprint of the metadata, annotation, data, and latent inputs
that determine eligibility, plus a hash of its episode boundaries. Changing those inputs therefore
requires recomputing eligibility even when the configured paths and episode lengths remain unchanged.
"""

from collections.abc import Sequence
import dataclasses
import functools
import hashlib
import io
import itertools
import json
import os
import pathlib
import shutil
import tempfile
from typing import Any, Protocol
import uuid

from etils import epath
from google.api_core import exceptions as google_exceptions
from google.cloud import storage
from jaxtyping import UInt64
import numpy as np

from optimist_core import yam_kinematics as _yam_kinematics
import optimist_core.agibot_g1_kinematics as _agibot_g1_kinematics
import optimist_core.agilex_aloha_kinematics as _agilex_aloha_kinematics
import optimist_core.array_typing as at
import optimist_core.unified_state_action_spaces as _unified_spaces
from optimist_data import dataset_shard_plan as _dataset_shard_plan
import optimist_data.agibot_beta_lerobot_dataset as _agibot_beta
import optimist_data.fineart_lerobot_dataset as _fineart
import optimist_data.hifi_umi_lerobot_dataset as _hifi_umi
import optimist_data.human_1m_lerobot_dataset as _human_1m
import optimist_data.hy_embodied_lerobot_dataset as _hy_embodied
import optimist_data.lerobot_rl_dataset as _lerobot_rl_dataset
import optimist_data.molmo_yam_lerobot_dataset as _molmo_yam_lerobot_dataset

# TPU launchers select the bucket in the accelerator's region before Python imports this module.
# No fallback: a bucket picked for the wrong deployment/account would still resolve silently and
# either read another region's sidecars or write cross-region ones, so an unset launcher must fail
# fast at the point of use (see `sidecar_root`) rather than default to a placement that is a fact
# about one specific deployment, not about this code.
DEFAULT_PREFIX = os.environ.get("OPTIMIST_SHARD_ELIGIBILITY_PREFIX")
# Bump whenever `_eligibility_config_signature` (with `_dataset_signature`) gains or changes a field, except optional
# keys that are omitted at their unset value and keys recorded only for some dataset classes, which change only those
# classes' hashes.
_SIGNATURE_VERSION = 13
_SIDECAR_VERSION = 6
# Beta's legacy grasp point in link7 (m), before the 120s' closed-pad centroid
# (`agibot_g1_kinematics.GRASP_POINT_IN_LINK7`) replaced it; sidecars written with it carry no grasp-point key, so only
# a different point adds one.
_AGIBOT_BETA_LEGACY_GRASP_POINT_IN_LINK7 = (0.0, 0.0, 0.1)
# Where FineART's audited right base, the Trossen WidowX AI's grasp point and the AgileX arm's grasp point sat before
# each followed its robot's own published description. Sidecars and dataset caches written then carry no key for them,
# so only a different value adds one.
_FINEART_LEGACY_RIGHT_BASE_IN_LEFT_BASE_M = (0.935, 0.008, 0.0)
_TROSSEN_WXAI_LEGACY_GRASP_POINT_IN_LINK6 = (0.148, 0.0, 0.0)
_AGILEX_LEGACY_GRASP_POINT_IN_LINK6 = (0.0, 0.0, 0.1317)
# Where MolmoYAM's default rig put its right base (m, in the left base's frame) and the audited WorldEngine arm
# spacing (m) before they followed the dataset authors' published figures.
_MOLMO_YAM_LEGACY_DEFAULT_RIGHT_BASE_M = (0.0, -0.505, 0.0)
_WORLDENGINE_LEGACY_AUDITED_RIGHT_BASE_SPACING_M = 0.80
# RoboMIND 2.0's setups whose arms are the AgileX model's.
_ROBOMIND2_AGILEX_SETUPS = frozenset({"agilex", "agilex_mobile"})
# Loaders whose start filters reject starts by the frames their image views read.
_IMAGE_WINDOW_START_FILTER_DATASET_CLASSES = frozenset(
    {"robomind2", "realsource", "fineart", "hifi_umi", "human_1m", "hy_embodied"}
)
# Loaders whose start filters extend over the state history, so the lags select the start frames.
_STATE_HISTORY_START_FILTER_DATASET_CLASSES = frozenset({"robomind2", "realsource", "hifi_umi", "hy_embodied"})


class _EligibilityDatasetSpec(Protocol):
    repo_id: str
    root: str | None
    keep_episode_indices: tuple[int, ...] | None
    row_rate_hz: float | None
    commanded_action_delay_s: float | None


class _EligibilityImageView(Protocol):
    offsets: tuple[float, ...]


class _EligibilityConfig(Protocol):
    """Subset of ``DataConfig`` that determines which LeRobot transition starts are sampleable."""

    lerobot_dataset_class: str | None
    lerobot_datasets: Sequence[_EligibilityDatasetSpec] | None
    max_num_demos: int | None
    start_stride: int
    rl_mode: bool
    skip_subtask_instructions: tuple[str, ...]
    keep_subtask_instructions: tuple[str, ...]
    max_episode_length_seconds: float | None
    static_clip_filter: object | None
    achieved_actions: bool
    commanded_action_groups: tuple[str, ...]
    robocoin_filter_30fps_only: bool
    robocoin_right_base_placement: object | None
    agibot_camera_motion_filter: object | None
    agibot_drop_frames_without_future_terminal_label: bool
    agibot_beta_camera_motion_filter: object | None
    agibot_beta_drop_frames_without_future_terminal_label: bool
    molmo_yam_terminal_offset_seconds: float
    molmo_yam_use_episode_terminal_frames: bool
    molmo_yam_use_annotated_prompts: bool
    molmo_yam_prompt_overrides: tuple[tuple[str, str], ...]
    molmo_yam_apply_forward_kinematics: bool
    molmo_yam_calibrate_mount_from_ee_pose: bool
    molmo_yam_episode_calibration_table_path: str | None
    molmo_yam_episode_calibration_table_statuses: tuple[str, ...]
    molmo_yam_right_base_spacing_m: float | None
    molmo_yam_joint_space_actions: bool
    abc_subtask_prompts: bool
    fineart_arm_placement: _lerobot_rl_dataset.ArmPlacement
    state_history_lag_seconds: tuple[float, ...]
    state_history_lag_rounding: _lerobot_rl_dataset.StateHistoryLagRounding
    image_views: Sequence[_EligibilityImageView]


def _json_compatible_signature_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: _json_compatible_signature_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {
            str(key): _json_compatible_signature_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, tuple | list):
        return [_json_compatible_signature_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(f"Cannot encode {type(value).__name__} in a shard-eligibility signature.")


def _agibot_beta_camera_motion_filter_signature(motion_filter: object | None) -> Any:
    """Beta's start filter as the signature names it: the opt-in glitch checks only while they are on, so sidecars of
    filters that leave them off keep their hashes."""
    if motion_filter is None:
        return None
    assert isinstance(motion_filter, _agibot_beta.AgiBotBetaCameraMotionFilter), type(motion_filter)
    return _json_compatible_signature_value(motion_filter.identity_fields())


def _robomind2_setups_of(repo_ids: Sequence[str]) -> tuple[str, ...]:
    """The setup of each RoboMIND 2.0 dataset, from its name (`RoboMIND2_<Robot>_<task>`). A name that is not Franka's
    counts as AgileX, so an unrecognized one never lets an AgileX sidecar through unchecked."""
    return tuple("franka" if repo_id.startswith("RoboMIND2_Franka_") else "agilex" for repo_id in repo_ids)


def applied_arm_geometry(
    dataset_class: str | None,
    *,
    fineart_arm_placement: str,
    robomind2_setups: Sequence[str],
    molmo_yam_projects_joints: bool = False,
    worldengine_audited_spacing_m: float | None = None,
) -> dict[str, list[float]]:
    """The arm geometry a loader applies from code constants that no config field names, for each constant that
    differs from its legacy value.

    FineART's loader puts its grasp point at the Trossen WidowX AI's `TROSSEN_WXAI_GRASP_POINT_IN_LINK6` and, under the
    audited placement, its right base at `AUDITED_RIGHT_BASE_IN_LEFT_BASE_M`. RoboCOIN and the AgileX setups of RoboMIND
    2.0 put their grasp points at the AgileX arm's `GRASP_POINT_IN_LINK6`. The eligibility signature and the dataset
    cache key both take these entries, so a sidecar or a cached dataset built under other constants is not reused. A
    value equal to its legacy one adds nothing, which keeps every key written before the constants moved.

    MolmoYAM's default rig (`molmo_yam_projects_joints`: the plain `molmo_yam` factory that projects its joints) and
    WorldEngine's audited spacing (`worldengine_audited_spacing_m`, given only under the audited placement) enter the
    dataset cache key only: the eligibility signature follows both by value, so it passes neither.
    """
    geometry: dict[str, list[float]] = {}
    if dataset_class == "fineart":
        right_base_in_left_base = tuple(float(value) for value in _fineart.AUDITED_RIGHT_BASE_IN_LEFT_BASE_M)
        if fineart_arm_placement == "audited" and right_base_in_left_base != _FINEART_LEGACY_RIGHT_BASE_IN_LEFT_BASE_M:
            geometry["fineart_audited_right_base_in_left_base_m"] = list(right_base_in_left_base)
        trossen_grasp_point = tuple(float(value) for value in _unified_spaces.TROSSEN_WXAI_GRASP_POINT_IN_LINK6)
        if trossen_grasp_point != _TROSSEN_WXAI_LEGACY_GRASP_POINT_IN_LINK6:
            geometry["trossen_wxai_grasp_point_in_link6"] = list(trossen_grasp_point)
    reads_agilex_arm = dataset_class == "robocoin" or (
        dataset_class == "robomind2" and any(setup in _ROBOMIND2_AGILEX_SETUPS for setup in robomind2_setups)
    )
    if reads_agilex_arm:
        agilex_grasp_point = tuple(float(value) for value in _agilex_aloha_kinematics.GRASP_POINT_IN_LINK6)
        if agilex_grasp_point != _AGILEX_LEGACY_GRASP_POINT_IN_LINK6:
            geometry["agilex_grasp_point_in_link6"] = list(agilex_grasp_point)
    if dataset_class == "molmo_yam" and molmo_yam_projects_joints:
        default_right_base = tuple(
            float(number) for number in _yam_kinematics.MOLMO_YAM_EEF_CALIBRATION.right_base_position
        )
        if default_right_base != _MOLMO_YAM_LEGACY_DEFAULT_RIGHT_BASE_M:
            geometry["molmo_yam_default_right_base_m"] = list(default_right_base)
    if dataset_class == "worldengine" and worldengine_audited_spacing_m is not None:
        audited_spacing = float(worldengine_audited_spacing_m)
        if audited_spacing != _WORLDENGINE_LEGACY_AUDITED_RIGHT_BASE_SPACING_M:
            geometry["worldengine_audited_right_base_spacing_m"] = [audited_spacing]
    return geometry


def _fixed_yam_rig_calibration(data_config: _EligibilityConfig) -> _yam_kinematics.YamEefCalibration | None:
    """The rig alignment a YAM loader projects every episode's joints with, or None when it applies none.

    ABC's loader (`abc_subtask_prompts`) uses ABC's published model. The plain MolmoYAM loader uses MolmoAct2's rig.
    Calibrating each episode's mount from its logged ee_pose, or taking each episode's rig from a rig table, replaces
    the loader's alignment, so no fixed one applies.
    """
    if not data_config.molmo_yam_apply_forward_kinematics:
        return None
    calibrates_per_episode = (
        data_config.molmo_yam_calibrate_mount_from_ee_pose
        or data_config.molmo_yam_episode_calibration_table_path is not None
    )
    if data_config.lerobot_dataset_class == "molmo_yam" and not calibrates_per_episode:
        default_rig = (
            _yam_kinematics.DEFAULT_EEF_CALIBRATION
            if data_config.abc_subtask_prompts
            else _yam_kinematics.MOLMO_YAM_EEF_CALIBRATION
        )
        return _molmo_yam_lerobot_dataset.rig_calibration(default_rig, data_config.molmo_yam_right_base_spacing_m)
    return None


@functools.cache
def _file_sha256(path: str) -> str:
    """SHA-256 of a file's bytes, read once per process: the few-MB rig tables it identifies are never rewritten."""
    return hashlib.sha256(epath.Path(os.path.expanduser(path)).read_bytes()).hexdigest()


def _mixes_built_in_and_own_commanded_delays(datasets: Sequence[_EligibilityDatasetSpec]) -> bool:
    delays = [spec.commanded_action_delay_s for spec in datasets]
    return any(delay is None for delay in delays) and any(delay is not None for delay in delays)


def _dataset_signature(
    spec: _EligibilityDatasetSpec, *, built_in_commanded_action_delay_s: float | None = None
) -> dict[str, Any]:
    """The spec's signature entry. `built_in_commanded_action_delay_s` is the delay a loader applies to a spec that
    sets none, for a spec in a list where the config-level signature cannot name it (see
    `_mixes_built_in_and_own_commanded_delays`)."""
    signature: dict[str, Any] = {
        "repo_id": spec.repo_id,
        "root": spec.root,
        "keep_episode_indices": spec.keep_episode_indices,
    }
    # Unset options are left out, which keeps the signatures computed before they existed. The row rate sets the times
    # of the window rows, and the commanded gripper delay moves the gripper motion the static-clip filter measures.
    if spec.row_rate_hz is not None:
        signature["row_rate_hz"] = spec.row_rate_hz
    if spec.commanded_action_delay_s:
        signature["commanded_action_delay_s"] = spec.commanded_action_delay_s
    elif built_in_commanded_action_delay_s is not None:
        signature["built_in_commanded_action_delay_s"] = built_in_commanded_action_delay_s
    return signature


def _eligibility_config_signature(data_config: _EligibilityConfig, *, action_horizon: int) -> dict[str, Any]:
    if isinstance(action_horizon, bool) or not isinstance(action_horizon, int) or action_horizon <= 0:
        raise ValueError(f"action_horizon must be a positive int, got {action_horizon!r}.")
    datasets = data_config.lerobot_datasets or ()
    signature = {
        "version": _SIGNATURE_VERSION,
        "action_horizon": action_horizon,
        "lerobot_dataset_class": data_config.lerobot_dataset_class,
        "datasets": [
            _dataset_signature(
                spec,
                built_in_commanded_action_delay_s=(
                    _agibot_beta.COMMANDED_GRIPPER_DELAY_SECONDS
                    if data_config.lerobot_dataset_class == "agibot_beta"
                    and spec.commanded_action_delay_s is None
                    and _mixes_built_in_and_own_commanded_delays(datasets)
                    else None
                ),
            )
            for spec in datasets
        ],
        "max_num_demos": data_config.max_num_demos,
        "start_stride": data_config.start_stride,
        # RL mode enables transition validation and dataset-specific eligibility filters.
        "rl_mode": data_config.rl_mode,
        "skip_subtask_instructions": sorted(data_config.skip_subtask_instructions or ()),
        "keep_subtask_instructions": sorted(data_config.keep_subtask_instructions or ()),
        "max_episode_length_seconds": data_config.max_episode_length_seconds,
        "static_clip_filter": _json_compatible_signature_value(data_config.static_clip_filter),
        # The static-clip filter measures motion on the loader's chunk source, which is the
        # commanded action or, with achieved actions, the next-frame state (followed by the
        # commanded action when `commanded_action_groups` is set).
        "achieved_actions": data_config.achieved_actions,
        # Loaders no longer read precomputed VAE latents; the key stays so existing signatures remain valid.
        "vae_chunk_latent_store_dir": None,
        "robocoin_filter_30fps_only": data_config.robocoin_filter_30fps_only,
        "agibot_camera_motion_filter": _json_compatible_signature_value(data_config.agibot_camera_motion_filter),
        "agibot_drop_frames_without_future_terminal_label": (
            data_config.agibot_drop_frames_without_future_terminal_label
        ),
        "agibot_beta_camera_motion_filter": _agibot_beta_camera_motion_filter_signature(
            data_config.agibot_beta_camera_motion_filter
        ),
        "agibot_beta_drop_frames_without_future_terminal_label": (
            data_config.agibot_beta_drop_frames_without_future_terminal_label
        ),
        "molmo_yam_terminal_offset_seconds": data_config.molmo_yam_terminal_offset_seconds,
        "molmo_yam_use_episode_terminal_frames": data_config.molmo_yam_use_episode_terminal_frames,
        "molmo_yam_use_annotated_prompts": data_config.molmo_yam_use_annotated_prompts,
        "molmo_yam_prompt_overrides": data_config.molmo_yam_prompt_overrides,
    }
    # Omitting an unset option preserves signatures computed without that optional key.
    # Subtask prompts change the per-frame prompts the instruction filters read and, in RL mode,
    # the subtask targets that select start frames.
    if data_config.abc_subtask_prompts:
        signature["abc_subtask_prompts"] = True
    # RoboCOIN's right-base placement moves the right grasp point of the episodes of one cohort, which the static-clip
    # filter measures. The table's content and the placement's parameters bind it; no placement is omitted.
    if data_config.robocoin_right_base_placement is not None:
        placement = data_config.robocoin_right_base_placement
        signature["robocoin_right_base_placement"] = {
            "sha256": _file_sha256(placement.table_path),
            "robot_type": placement.robot_type,
            "sdk_cohort": placement.sdk_cohort,
            "right_base_spacing_m": placement.right_base_spacing_m,
        }
    # The static-clip filter measures motion on the loader's projected gripper poses, which depend on where it places
    # FineART's arm bases. The default placement is omitted as the unset value.
    if data_config.lerobot_dataset_class == "fineart" and data_config.fineart_arm_placement != "estimated":
        signature["fineart_arm_placement"] = data_config.fineart_arm_placement
    # The YAM rig's arm spacing positions the right arm in the projected poses; the default spacing is omitted as the
    # unset value.
    if data_config.molmo_yam_right_base_spacing_m is not None:
        signature["molmo_yam_right_base_spacing_m"] = data_config.molmo_yam_right_base_spacing_m
    # Joint-space actions make the static-clip filter measure raw joints rather than the projected end-effector chunk.
    if data_config.molmo_yam_joint_space_actions:
        signature["molmo_yam_joint_space_actions"] = True
    # Commanded groups change the achieved chunk the static-clip filter measures.
    if data_config.commanded_action_groups:
        signature["commanded_action_groups"] = sorted(data_config.commanded_action_groups)
    # The static-clip filter measures motion on the loader's projected end-effector chunk, which depends on the rig
    # alignment. The default alignment is omitted as the unset value, so signatures of loaders that use it keep
    # their hashes.
    rig_calibration = _fixed_yam_rig_calibration(data_config)
    if rig_calibration is not None:
        rig_calibration_signature = _json_compatible_signature_value(rig_calibration)
        if rig_calibration_signature != _json_compatible_signature_value(_yam_kinematics.DEFAULT_EEF_CALIBRATION):
            signature["yam_eef_calibration"] = rig_calibration_signature
    # A rig table sets every episode's rig, so no fixed calibration binds it: its content and the statuses it admits
    # do, since the loader's end-effector chunks, and the episodes kept, follow both.
    if data_config.molmo_yam_episode_calibration_table_path is not None:
        signature["molmo_yam_episode_calibration_table"] = {
            "sha256": _file_sha256(data_config.molmo_yam_episode_calibration_table_path),
            "statuses": sorted(data_config.molmo_yam_episode_calibration_table_statuses),
        }
    # Beta's commanded gripper is read later than its frame, which moves the gripper motion the static-clip filter
    # measures. A spec that sets its own delay names it in its `datasets` entry instead, and when only some specs do,
    # each of the others names the built-in delay there.
    if data_config.lerobot_dataset_class == "agibot_beta" and all(
        spec.commanded_action_delay_s is None for spec in datasets
    ):
        signature["agibot_beta_commanded_gripper_delay_seconds"] = _agibot_beta.COMMANDED_GRIPPER_DELAY_SECONDS
    # The static-clip filter measures the motion of Beta's grasp point, which the loader places along link7.
    if data_config.lerobot_dataset_class == "agibot_beta":
        grasp_point_in_link7 = tuple(
            float(coordinate)
            for coordinate in _agibot_g1_kinematics.GRASP_POINT_IN_LINK7[_agibot_beta.BETA_GRIPPER_MODEL]
        )
        if grasp_point_in_link7 != _AGIBOT_BETA_LEGACY_GRASP_POINT_IN_LINK7:
            signature["agibot_beta_grasp_point_in_link7"] = list(grasp_point_in_link7)
    # The static-clip filter measures motion on the gripper poses the loaders project through these arm models, whose
    # geometry is a code constant rather than a config field.
    signature.update(
        applied_arm_geometry(
            data_config.lerobot_dataset_class,
            fineart_arm_placement=data_config.fineart_arm_placement,
            robomind2_setups=_robomind2_setups_of([spec.repo_id for spec in datasets]),
        )
    )
    # Hy-Embodied's start filter: placeholder poses, pose jumps, stalled episodes, and the rows the video delay moves
    # the windows by.
    if data_config.lerobot_dataset_class == "hy_embodied":
        signature["hy_embodied_start_filter"] = [
            _hy_embodied.MAX_QUATERNION_NORM_ERROR,
            _hy_embodied.MAX_POSE_STEP_M,
            _hy_embodied.MAX_ROTATION_STEP_RAD,
            _hy_embodied.MAX_REPEATED_FRAME_FRACTION,
            _hy_embodied.VIDEO_DELAY_FRAMES,
        ]
    # Human-1M's start filter is these loader thresholds; changing one must not reuse the old sidecars.
    if data_config.lerobot_dataset_class == "human_1m":
        signature["human_1m_start_filter"] = [
            _human_1m.MAX_HEAD_POSITION_RANGE_M,
            _human_1m.MAX_HEAD_ROTATION_RANGE_RAD,
            _human_1m.MIN_TIMED_STEPS,
        ]
    # HiFi-UMI-2K's start filter drops windows at head-tracking and relative-pose jumps and episodes filed on the
    # wrong hands, so sidecars written before these thresholds existed keep starts the loader now drops.
    if data_config.lerobot_dataset_class == "hifi_umi":
        signature["hifi_umi_start_filter"] = [
            _hifi_umi.RELATIVE_JUMP_M,
            _hifi_umi.MIN_LEFT_ON_LEFT_SHARE,
            _hifi_umi.HEAD_TRACKING_JUMP_M,
        ]
    # These loaders keep a start only when every frame its image views read passes their filters, so the span of the
    # views' offsets selects the start frames.
    if data_config.lerobot_dataset_class in _IMAGE_WINDOW_START_FILTER_DATASET_CLASSES:
        image_view_offsets = [offset for view in data_config.image_views for offset in view.offsets]
        signature["image_view_offset_span_seconds"] = [
            min(image_view_offsets, default=0.0),
            max(image_view_offsets, default=0.0),
        ]
    # These loaders' start filters also cover the frames of the state history, so its lags select the start frames. A
    # non-exact rounding moves those frames, so it is named too. Both are omitted at their unset values (and the
    # rounding without lags), so signatures computed without a history keep their hashes.
    if (
        data_config.lerobot_dataset_class in _STATE_HISTORY_START_FILTER_DATASET_CLASSES
        and data_config.state_history_lag_seconds
    ):
        signature["state_history_lag_seconds"] = [float(lag) for lag in data_config.state_history_lag_seconds]
        if data_config.state_history_lag_rounding != "exact":
            signature["state_history_lag_rounding"] = data_config.state_history_lag_rounding
    return signature


def config_hash(data_config: _EligibilityConfig, *, action_horizon: int) -> str:
    """Return the eligibility signature's 16-hex-digit SHA-256 prefix.

    ``action_horizon`` must match the loader that computed the retained transition starts.
    """
    serialized_signature = json.dumps(
        _eligibility_config_signature(data_config, action_horizon=action_horizon), sort_keys=True
    )
    return hashlib.sha256(serialized_signature.encode()).hexdigest()[:16]


def sidecar_root(
    data_config: _EligibilityConfig, *, action_horizon: int, prefix: str | None = DEFAULT_PREFIX
) -> epath.Path:
    """Return the directory containing sidecars for one eligibility signature."""
    if prefix is None:
        raise ValueError(
            "No shard-eligibility prefix: set OPTIMIST_SHARD_ELIGIBILITY_PREFIX (the TPU launcher does "
            "this from the deployment's own bucket) or pass prefix= explicitly."
        )
    return epath.Path(prefix) / config_hash(data_config, action_horizon=action_horizon)


def _validate_source_id(source_id: _dataset_shard_plan.DatasetSourceId) -> None:
    if type(source_id) is not tuple or not source_id or any(type(index) is not int or index < 0 for index in source_id):
        raise ValueError(f"Dataset source ID must be a non-empty tuple of non-negative integers: {source_id!r}")


def _is_lower_sha256(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _episode_boundaries_sha256(episode_frame_ranges: Sequence[tuple[int, int]]) -> str:
    canonical_ranges: list[tuple[int, int]] = []
    expected_start = 0
    for episode_position, frame_range in enumerate(episode_frame_ranges):
        if not isinstance(frame_range, tuple) or len(frame_range) != 2:
            raise ValueError(f"Episode frame range {episode_position} must be a (start, stop) tuple: {frame_range!r}")
        start, stop = frame_range
        if type(start) is not int or type(stop) is not int or start != expected_start or stop <= start:
            raise ValueError(
                "Episode frame ranges must be contiguous, nonempty integer intervals starting at zero; "
                f"range {episode_position} is {frame_range!r}, expected start {expected_start}."
            )
        canonical_ranges.append(frame_range)
        expected_start = stop
    serialized_ranges = json.dumps(canonical_ranges, separators=(",", ":"))
    return hashlib.sha256(serialized_ranges.encode()).hexdigest()


def _sidecar_path(
    root: epath.Path,
    source_id: _dataset_shard_plan.DatasetSourceId,
    repo_id: str,
) -> epath.Path:
    _validate_source_id(source_id)
    repo_hash = hashlib.sha256(repo_id.encode()).hexdigest()[:16]
    source_key = "-".join(str(index) for index in source_id)
    return root / f"{repo_id.replace('/', '__')}-{repo_hash}-source-{source_key}.json"


def _atomic_write(path: epath.Path, contents: str | bytes) -> None:
    """Publish one complete sidecar object without exposing its temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.partial"
    try:
        encoded_contents = contents.encode() if isinstance(contents, str) else contents
        with temporary_path.open("wb") as file:
            file.write(encoded_contents)
            if not str(path).startswith("gs://"):
                file.flush()
                os.fsync(file.fileno())
        temporary_path.replace(path)
        if not str(path).startswith("gs://"):
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _publish_file(local_path: pathlib.Path, destination: epath.Path) -> None:
    """Publish one content-addressed file, accepting an identical concurrent winner."""

    def destination_matches() -> bool:
        if not destination.exists() or destination.stat().length != local_path.stat().st_size:
            return False
        hasher = hashlib.sha256()
        with destination.open("rb") as existing:
            while chunk := existing.read(8 * 1024**2):
                hasher.update(chunk)
        return hasher.hexdigest() == destination.stem.removeprefix("starts-")

    destination_uri = str(destination)
    if local_path.stat().st_size == 0 and destination_uri.startswith("gs://"):
        bucket_name, separator, object_name = destination_uri.removeprefix("gs://").partition("/")
        if not separator or not bucket_name or not object_name:
            raise ValueError(f"Invalid GCS object URI: {destination_uri!r}.")
        blob = storage.Client().bucket(bucket_name).blob(object_name)
        try:
            blob.upload_from_string(b"", if_generation_match=0)
        except google_exceptions.PreconditionFailed as error:
            blob.reload()
            if blob.size != 0:
                raise FileExistsError(
                    f"Content-addressed eligibility blob has unexpected contents: {destination}."
                ) from error
        return

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        if destination_matches():
            return
        raise FileExistsError(f"Content-addressed eligibility blob has unexpected contents: {destination}.")

    temporary_path = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.partial"
    try:
        with local_path.open("rb") as source, temporary_path.open("wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024**2)
            if not str(destination).startswith("gs://"):
                target.flush()
                os.fsync(target.fileno())
        try:
            temporary_path.replace(destination)
        except FileNotFoundError:
            if not destination_matches():
                raise
        if not str(destination).startswith("gs://"):
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def write_sidecar(
    root: epath.Path,
    source_id: _dataset_shard_plan.DatasetSourceId,
    repo_id: str,
    starts: dict[
        int,
        Sequence[int] | at.Int[np.ndarray, " starts"] | UInt64[np.ndarray, " starts"],
    ],
    episode_frame_ranges: Sequence[tuple[int, int]],
    *,
    source_fingerprint: str,
) -> None:
    """Write exact repository-local starts keyed by every positional episode index.

    ``source_id`` identifies this occurrence in the resolved config, so repeated uses of the same
    repository remain distinct. Frame-index sequences must be nonnegative, sorted, unique, and
    contained in their episode interval. Episode keys must cover the complete positional range.
    ``source_fingerprint`` binds the sidecar to the source inputs from which the starts were computed.
    """
    path = _sidecar_path(root, source_id, repo_id)
    if not _is_lower_sha256(source_fingerprint):
        raise ValueError(f"Eligibility source fingerprint must be a lowercase SHA-256: {source_fingerprint!r}")
    episode_boundaries_sha256 = _episode_boundaries_sha256(episode_frame_ranges)
    canonical_starts: dict[
        int,
        at.Int[np.ndarray, " starts"] | UInt64[np.ndarray, " starts"],
    ] = {}
    for episode_position, raw_frame_indices in starts.items():
        if type(episode_position) is not int or episode_position < 0:
            raise ValueError(f"Eligibility episode positions must be non-negative integers: {episode_position!r}")
        raw_array = np.asarray(raw_frame_indices)
        if raw_array.ndim != 1:
            raise ValueError(
                f"Eligibility frame indices for episode {episode_position} must be one-dimensional, "
                f"got shape {raw_array.shape}."
            )
        if raw_array.size and raw_array.dtype.kind not in ("i", "u"):
            raise ValueError(
                f"Eligibility frame indices must be integers for episode {episode_position}, "
                f"got dtype {raw_array.dtype}."
            )
        if raw_array.dtype.kind == "i" and np.any(raw_array < 0):
            raise ValueError(f"Eligibility frame indices must be non-negative integers for episode {episode_position}.")
        frame_indices = raw_array if raw_array.size else np.empty(0, dtype=np.int64)
        if len(frame_indices) > 1 and np.any(frame_indices[1:] <= frame_indices[:-1]):
            raise ValueError(
                f"Eligibility frame indices for episode {episode_position} must be sorted and unique: "
                f"{frame_indices[:10].tolist()}"
            )
        canonical_starts[episode_position] = frame_indices

    expected_episode_positions = set(range(len(canonical_starts)))
    actual_episode_positions = set(canonical_starts)
    if actual_episode_positions != expected_episode_positions:
        missing = sorted(expected_episode_positions - actual_episode_positions)[:10]
        unexpected = sorted(actual_episode_positions - expected_episode_positions)[:10]
        raise ValueError(
            "Eligibility starts must contain every positional episode index exactly once; "
            f"missing={missing}, unexpected={unexpected}."
        )
    if len(canonical_starts) != len(episode_frame_ranges):
        raise ValueError(
            f"Eligibility starts contain {len(canonical_starts)} episodes, but the boundary table contains "
            f"{len(episode_frame_ranges)}."
        )
    for episode_position, frame_indices in canonical_starts.items():
        episode_start, episode_stop = episode_frame_ranges[episode_position]
        out_of_bounds = frame_indices[(frame_indices < episode_start) | (frame_indices >= episode_stop)]
        if len(out_of_bounds):
            raise ValueError(
                f"Eligibility frame indices for episode {episode_position} fall outside "
                f"[{episode_start}, {episode_stop}): {out_of_bounds[:10].tolist()}"
            )

    episode_offsets = [0]
    for episode_position in range(len(canonical_starts)):
        episode_offsets.append(episode_offsets[-1] + len(canonical_starts[episode_position]))
    blob_hasher = hashlib.sha256()
    blob_temp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="optimist-eligibility-", suffix=".u64le", delete=False) as blob_file:
            blob_temp_path = pathlib.Path(blob_file.name)
            for episode_position in range(len(canonical_starts)):
                little_endian_indices = np.ascontiguousarray(canonical_starts[episode_position], dtype="<u8")
                byte_view = memoryview(little_endian_indices).cast("B")
                blob_file.write(byte_view)
                blob_hasher.update(byte_view)
        blob_sha256 = blob_hasher.hexdigest()
        blob_filename = f"starts-{blob_sha256}.u64le"
        _publish_file(blob_temp_path, root / blob_filename)
    finally:
        if blob_temp_path is not None:
            blob_temp_path.unlink(missing_ok=True)

    payload = {
        "version": _SIDECAR_VERSION,
        "source_id": list(source_id),
        "repo_id": repo_id,
        "config_hash": root.name,
        "source_fingerprint": source_fingerprint,
        "total_episodes": len(canonical_starts),
        "episode_boundaries_sha256": episode_boundaries_sha256,
        "episode_offsets": episode_offsets,
        "blob_filename": blob_filename,
        "blob_byte_count": episode_offsets[-1] * np.dtype("<u8").itemsize,
        "blob_sha256": blob_sha256,
    }
    _atomic_write(
        path,
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
    )


def _partial_sidecar_path(
    root: epath.Path,
    source_id: _dataset_shard_plan.DatasetSourceId,
    repo_id: str,
    *,
    episode_shard_index: int,
    num_episode_shards: int,
) -> epath.Path:
    if not 0 <= episode_shard_index < num_episode_shards:
        raise ValueError(
            f"episode_shard_index {episode_shard_index} out of range for num_episode_shards {num_episode_shards}"
        )
    final_path = _sidecar_path(root, source_id, repo_id)
    return root / f"{final_path.stem}.episode-shard-{episode_shard_index:04d}-of-{num_episode_shards:04d}.npz"


def episode_shard_positions(
    owned_positions: Sequence[int], *, episode_shard_index: int, num_episode_shards: int
) -> tuple[int, ...]:
    """Return the positional episodes one episode shard computes: every ``num_episode_shards``-th owned episode."""
    if not 0 <= episode_shard_index < num_episode_shards:
        raise ValueError(
            f"episode_shard_index {episode_shard_index} out of range for num_episode_shards {num_episode_shards}"
        )
    return tuple(sorted(owned_positions))[episode_shard_index::num_episode_shards]


def write_partial_sidecar(
    root: epath.Path,
    source_id: _dataset_shard_plan.DatasetSourceId,
    repo_id: str,
    starts: dict[int, Sequence[int] | at.Int[np.ndarray, " starts"] | UInt64[np.ndarray, " starts"]],
    episode_frame_ranges: Sequence[tuple[int, int]],
    *,
    source_fingerprint: str,
    episode_shard_index: int,
    num_episode_shards: int,
) -> None:
    """Write the starts of the positional episodes one episode shard computed.

    ``starts`` is keyed by the shard's own positional episodes only; the other shards' episodes are
    absent rather than empty, so :func:`merge_partial_sidecars` can tell an unowned episode from an
    owned one with no retained frames. ``episode_frame_ranges`` covers the whole repository and must
    agree across shards.
    """
    if not _is_lower_sha256(source_fingerprint):
        raise ValueError(f"Eligibility source fingerprint must be a lowercase SHA-256: {source_fingerprint!r}")
    episode_boundaries_sha256 = _episode_boundaries_sha256(episode_frame_ranges)
    positions = np.asarray(sorted(starts), dtype=np.int64)
    if positions.size and (positions[0] < 0 or positions[-1] >= len(episode_frame_ranges)):
        raise ValueError(
            f"Partial eligibility positions must lie in [0, {len(episode_frame_ranges)}): {positions[:10].tolist()}"
        )
    offsets = np.zeros(positions.size + 1, dtype=np.int64)
    frame_indices_by_episode: list[at.Int[np.ndarray, " starts"]] = []
    for slot, episode_position in enumerate(positions.tolist()):
        frame_indices = np.asarray(starts[episode_position], dtype=np.int64)
        assert frame_indices.ndim == 1
        episode_start, episode_stop = episode_frame_ranges[episode_position]
        if frame_indices.size and (frame_indices[0] < episode_start or frame_indices[-1] >= episode_stop):
            raise ValueError(
                f"Eligibility frame indices for episode {episode_position} fall outside "
                f"[{episode_start}, {episode_stop})."
            )
        if frame_indices.size > 1 and np.any(frame_indices[1:] <= frame_indices[:-1]):
            raise ValueError(f"Eligibility frame indices for episode {episode_position} must be sorted and unique.")
        offsets[slot + 1] = offsets[slot] + frame_indices.size
        frame_indices_by_episode.append(frame_indices)
    buffer = io.BytesIO()
    np.savez(
        buffer,
        version=np.asarray(_SIDECAR_VERSION),
        source_fingerprint=np.asarray(source_fingerprint),
        episode_boundaries_sha256=np.asarray(episode_boundaries_sha256),
        total_episodes=np.asarray(len(episode_frame_ranges)),
        num_episode_shards=np.asarray(num_episode_shards),
        episode_shard_index=np.asarray(episode_shard_index),
        positions=positions,
        offsets=offsets,
        frame_indices=(
            np.concatenate(frame_indices_by_episode) if frame_indices_by_episode else np.empty(0, dtype=np.int64)
        ),
    )
    path = _partial_sidecar_path(
        root, source_id, repo_id, episode_shard_index=episode_shard_index, num_episode_shards=num_episode_shards
    )
    _atomic_write(path, buffer.getvalue())


def merge_partial_sidecars(
    root: epath.Path,
    source_id: _dataset_shard_plan.DatasetSourceId,
    repo_id: str,
    episode_frame_ranges: Sequence[tuple[int, int]],
    *,
    source_fingerprint: str,
    num_episode_shards: int,
    owned_positions: Sequence[int] | None,
) -> dict[int, at.Int[np.ndarray, " starts"]]:
    """Combine every episode shard's partial sidecar into starts keyed by every positional episode.

    Every shard must be present, computed from the same source fingerprint and episode boundaries,
    and the shards' episode sets must partition ``owned_positions`` (the spec's
    ``keep_episode_indices``, or every positional episode when ``None``) exactly. Episodes outside
    that set have no retained starts, as in an unsharded run; an owned episode no shard reported is
    an error, not an empty result.
    """
    expected_boundaries_sha256 = _episode_boundaries_sha256(episode_frame_ranges)
    starts: dict[int, at.Int[np.ndarray, " starts"]] = {}
    for episode_shard_index in range(num_episode_shards):
        path = _partial_sidecar_path(
            root, source_id, repo_id, episode_shard_index=episode_shard_index, num_episode_shards=num_episode_shards
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing partial eligibility sidecar {path}")
        with path.open("rb") as file, np.load(io.BytesIO(file.read())) as partial:
            if int(partial["version"]) != _SIDECAR_VERSION:
                raise ValueError(
                    f"Partial sidecar {path} has version {int(partial['version'])}, expected {_SIDECAR_VERSION}."
                )
            if str(partial["source_fingerprint"]) != source_fingerprint:
                raise ValueError(f"Partial sidecar {path} was computed from another source fingerprint.")
            if str(partial["episode_boundaries_sha256"]) != expected_boundaries_sha256:
                raise ValueError(f"Partial sidecar {path} was computed from other episode boundaries.")
            if int(partial["total_episodes"]) != len(episode_frame_ranges):
                raise ValueError(
                    f"Partial sidecar {path} covers {int(partial['total_episodes'])} episodes, "
                    f"expected {len(episode_frame_ranges)}."
                )
            if (
                int(partial["num_episode_shards"]) != num_episode_shards
                or int(partial["episode_shard_index"]) != episode_shard_index
            ):
                raise ValueError(f"Partial sidecar {path} belongs to another episode-shard layout.")
            positions = partial["positions"]
            offsets = partial["offsets"]
            frame_indices = partial["frame_indices"]
        for slot, episode_position in enumerate(positions.tolist()):
            if episode_position in starts:
                raise ValueError(f"Episode {episode_position} of {repo_id!r} appears in more than one episode shard.")
            starts[episode_position] = frame_indices[offsets[slot] : offsets[slot + 1]]
    all_positions = range(len(episode_frame_ranges))
    owned = set(all_positions) if owned_positions is None else set(owned_positions)
    missing = sorted(owned - set(starts))
    if missing:
        raise ValueError(f"No episode shard reported episodes {missing[:10]} of {repo_id!r}.")
    unowned = sorted(set(starts) - owned)
    if unowned:
        raise ValueError(f"Episode shards reported episodes {unowned[:10]} of {repo_id!r} outside the spec's episodes.")
    for episode_position in all_positions:
        starts.setdefault(episode_position, np.empty(0, dtype=np.int64))
    return starts


def read_sampleable_frame_indices(
    data_config: _EligibilityConfig,
    source_id: _dataset_shard_plan.DatasetSourceId,
    repo_id: str,
    episode_frame_ranges: Sequence[tuple[int, int]],
    *,
    action_horizon: int,
    source_fingerprint: str,
    prefix: str | None = DEFAULT_PREFIX,
) -> dict[int, UInt64[np.ndarray, " starts"]]:
    """Read exact starts for one resolved dataset occurrence.

    ``source_id`` is the occurrence's index path defined by
    :data:`optimist_data.dataset_shard_plan.DatasetSourceId`. ``episode_frame_ranges`` contains
    contiguous repository-local ``[start, stop)`` intervals in positional episode order. The
    source fingerprint is computed by
    :func:`optimist_data.dataset_shard_inventory.eligibility_source_fingerprint`. The
    blob stores unsigned 64-bit indices in little-endian order. The returned mapping contains every
    positional episode as a read-only view into one decoded uint64 array, including empty views for
    episodes with no retained starts. Missing, malformed, stale, or identity-mismatched sidecars
    raise.
    """
    root = sidecar_root(data_config, action_horizon=action_horizon, prefix=prefix)
    path = _sidecar_path(root, source_id, repo_id)
    if not path.exists():
        raise FileNotFoundError(
            f"Shard-eligibility sidecar missing for repo '{repo_id}' at {path}. Run "
            f"`scripts/compute_shard_eligibility.py --config-name <config_name>` first (it is keyed by the "
            f"eligibility config, so a config change needs a re-run)."
        )
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Shard-eligibility sidecar for repo {repo_id!r} must contain a JSON object: {path}")
    payload_version = payload.get("version")
    if type(payload_version) is not int or payload_version != _SIDECAR_VERSION:
        raise ValueError(
            f"Shard-eligibility sidecar for repo {repo_id!r} has version {payload_version!r}; "
            f"expected {_SIDECAR_VERSION}. Recompute it with scripts/compute_shard_eligibility.py."
        )
    payload_source_id = payload.get("source_id")
    if (
        not isinstance(payload_source_id, list)
        or any(type(index) is not int or index < 0 for index in payload_source_id)
        or payload_source_id != list(source_id)
    ):
        raise ValueError(
            f"Shard-eligibility sidecar at {path} is for source {payload_source_id!r}, not {list(source_id)!r}."
        )
    if payload.get("repo_id") != repo_id:
        raise ValueError(
            f"Shard-eligibility sidecar at {path} is for repo {payload.get('repo_id')!r}, not {repo_id!r}."
        )
    if payload.get("config_hash") != root.name:
        raise ValueError(
            f"Shard-eligibility sidecar for repo {repo_id!r} has config hash "
            f"{payload.get('config_hash')!r}, not {root.name!r}."
        )
    payload_source_fingerprint = payload.get("source_fingerprint")
    if not _is_lower_sha256(source_fingerprint):
        raise ValueError(f"Expected source fingerprint must be a lowercase SHA-256: {source_fingerprint!r}")
    if payload_source_fingerprint != source_fingerprint:
        raise ValueError(
            f"Shard-eligibility sidecar for source {source_id} ({repo_id!r}) has source fingerprint "
            f"{payload_source_fingerprint!r}, not {source_fingerprint!r}. Recompute it with "
            "scripts/compute_shard_eligibility.py."
        )
    expected_boundaries_sha256 = _episode_boundaries_sha256(episode_frame_ranges)
    if payload.get("episode_boundaries_sha256") != expected_boundaries_sha256:
        raise ValueError(
            f"Shard-eligibility sidecar for source {source_id} ({repo_id!r}) does not match the current "
            "episode boundaries. Recompute it with scripts/compute_shard_eligibility.py."
        )
    total_episodes = payload.get("total_episodes")
    if type(total_episodes) is not int or total_episodes < 0:
        raise ValueError(f"Shard-eligibility sidecar for repo {repo_id!r} has invalid total_episodes.")
    if total_episodes != len(episode_frame_ranges):
        raise ValueError(
            f"Shard-eligibility sidecar for source {source_id} ({repo_id!r}) has {total_episodes} episodes, "
            f"but the current boundary table has {len(episode_frame_ranges)}."
        )

    episode_offsets = payload.get("episode_offsets")
    if (
        not isinstance(episode_offsets, list)
        or len(episode_offsets) != total_episodes + 1
        or any(type(offset) is not int or offset < 0 for offset in episode_offsets)
        or not episode_offsets
        or episode_offsets[0] != 0
        or any(right < left for left, right in itertools.pairwise(episode_offsets))
    ):
        raise ValueError(f"Shard-eligibility sidecar for repo {repo_id!r} has invalid episode offsets.")
    blob_sha256 = payload.get("blob_sha256")
    expected_blob_filename = f"starts-{blob_sha256}.u64le"
    blob_filename = payload.get("blob_filename")
    if not _is_lower_sha256(blob_sha256) or blob_filename != expected_blob_filename:
        raise ValueError(f"Shard-eligibility sidecar for repo {repo_id!r} has invalid blob identity.")
    blob_byte_count = payload.get("blob_byte_count")
    expected_byte_count = episode_offsets[-1] * np.dtype("<u8").itemsize
    if type(blob_byte_count) is not int or blob_byte_count != expected_byte_count:
        raise ValueError(f"Shard-eligibility sidecar for repo {repo_id!r} has invalid blob byte count.")
    blob_path = root / blob_filename
    if not blob_path.exists():
        raise FileNotFoundError(f"Shard-eligibility starts blob is missing for repo {repo_id!r}: {blob_path}")
    blob_contents = blob_path.read_bytes()
    if len(blob_contents) != blob_byte_count:
        raise ValueError(
            f"Shard-eligibility starts blob for repo {repo_id!r} has {len(blob_contents)} bytes, "
            f"expected {blob_byte_count}."
        )
    if hashlib.sha256(blob_contents).hexdigest() != blob_sha256:
        raise ValueError(f"Shard-eligibility starts blob for repo {repo_id!r} failed its SHA-256 check.")
    all_frame_indices = np.frombuffer(blob_contents, dtype="<u8")
    sampleable_frame_indices = {
        episode_position: all_frame_indices[episode_offsets[episode_position] : episode_offsets[episode_position + 1]]
        for episode_position in range(total_episodes)
    }
    for episode_position, frame_indices in sampleable_frame_indices.items():
        episode_start, episode_stop = episode_frame_ranges[episode_position]
        if np.any((frame_indices < episode_start) | (frame_indices >= episode_stop)):
            raise ValueError(
                f"Shard-eligibility sidecar for source {source_id} ({repo_id!r}) contains frame indices outside "
                f"episode {episode_position}'s current range [{episode_start}, {episode_stop})."
            )
        if len(frame_indices) > 1 and np.any(frame_indices[1:] <= frame_indices[:-1]):
            raise ValueError(
                f"Shard-eligibility sidecar for repo {repo_id!r} frame indices for episode "
                f"{episode_position} are not sorted and unique."
            )
    return sampleable_frame_indices


def eligible_episodes(
    data_config: _EligibilityConfig,
    source_id: _dataset_shard_plan.DatasetSourceId,
    repo_id: str,
    episode_frame_ranges: Sequence[tuple[int, int]],
    *,
    action_horizon: int,
    source_fingerprint: str,
    prefix: str | None = DEFAULT_PREFIX,
) -> frozenset[int]:
    """Return positional episode indices with at least one sampleable transition start.

    Missing sidecars raise ``FileNotFoundError``. Falling back to the full episode set would allow
    shard planning to assign episodes that contain no sampleable transitions.
    """
    return frozenset(
        episode_position
        for episode_position, frame_indices in read_sampleable_frame_indices(
            data_config,
            source_id,
            repo_id,
            episode_frame_ranges,
            action_horizon=action_horizon,
            source_fingerprint=source_fingerprint,
            prefix=prefix,
        ).items()
        if len(frame_indices) > 0
    )
