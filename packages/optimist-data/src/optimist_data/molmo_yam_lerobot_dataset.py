"""LeRobot v3.0 loader for the MolmoAct2 Bimanual-YAM dataset (composite video prediction).

MolmoAct2-BimanualYAM is a single LeRobot v3.0 dataset (many episodes packed per data/video
file) with a flat 14D joint-space schema: ``observation.state`` and ``action`` are both
``[left_joint_0..5, left_gripper, right_joint_0..5, right_gripper]``. The dataset ships no
reward/success annotations, so each episode gets one fabricated terminal frame: every later frame is
excluded from the sample-start index in both BC and RL modes, and in ``rl_mode`` the frame carries
the sparse reward and termination used for MC returns and bounds the successor checks. With
``use_episode_terminal_frames`` the terminal frame comes per episode from
``<root>/meta/episode_terminal_frames.parquet`` (the moment the arms release the last object and
start retracting, detected from the joint state); otherwise it sits ``terminal_offset_seconds``
before the recorded episode end.

The three cameras (top / left / right) are pre-composited offline into a single 448x544 mp4
(top full-width on top, left/right wrists tiled below) under
``<root>/videos/composite_<H>x<W>/chunk-NNN/file-FFF.mp4``. The base loader's v3 composite read
path locates each episode's slice in the packed composite via the top camera's
``(chunk_index, file_index, from_timestamp)`` in ``meta/episodes/...``, so the original
per-camera videos are not needed by this loader.

Because state and action are flat, the base ``BaseLeRobotRlDataset`` column extraction handles
their layout; this subclass pins the camera triple, optionally applies YAM forward kinematics,
resolves prompt annotations and corrections, and defines the shifted terminal semantics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import io
import json
import logging
import os
from typing import Any, ClassVar, Literal

from etils import epath
import numpy as np
import pandas as pd

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_core.yam_kinematics as yam_kinematics
import optimist_data.lerobot_dataset_gcs_utils as lerobot_dataset_gcs_utils
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

MOLMO_YAM_CAMERA_KEYS: tuple[str, str, str] = ("top", "left", "right")


def rig_calibration(
    default_calibration: yam_kinematics.YamEefCalibration, right_base_spacing_m: float | None
) -> yam_kinematics.YamEefCalibration:
    """The rig alignment that projects an episode with no per-episode calibration.

    A loader's rig is its class's `default_calibration`; a rig whose arms are `right_base_spacing_m` apart moves the
    right base only, and keeps the default's grasp point.
    """
    if right_base_spacing_m is None:
        return default_calibration
    return dataclasses.replace(default_calibration, right_base_position=np.array([0.0, -right_base_spacing_m, 0.0]))


def read_yam_gripper_types(gripper_types_path: str) -> dict[int, str]:
    """Read a JSON object mapping raw episode_index to YAM gripper type ("linear", "crank" or "unknown")."""
    types_file = epath.Path(os.path.expanduser(gripper_types_path))
    if not types_file.is_file():
        raise FileNotFoundError(f"YAM gripper-type labels not found at {types_file}.")
    return {
        int(episode_index): str(gripper_type)
        for episode_index, gripper_type in json.loads(types_file.read_text()).items()
    }


# =============================================================================
# Rig tables
# =============================================================================

# A rig table is a parquet indexed by the raw ``episode_index`` field that gives each episode's rig directly: a
# ``status`` grading how well the rig is known, the right arm's base_link in the left arm's
# (``right_base_in_left_{x,y,z}`` and the ``qw, qx, qy, qz`` rotation), the grasp point in link_6 (``tcp_{x,y,z}``)
# and the ``gripper_type`` it was derived from.
_RIG_TABLE_POSITION_COLUMNS = ("right_base_in_left_x", "right_base_in_left_y", "right_base_in_left_z")
_RIG_TABLE_QUATERNION_COLUMNS = (
    "right_base_in_left_qw",
    "right_base_in_left_qx",
    "right_base_in_left_qy",
    "right_base_in_left_qz",
)
_RIG_TABLE_GRASP_POINT_COLUMNS = ("tcp_x", "tcp_y", "tcp_z")
# `YamEefCalibration` gives both bases one orientation, so a row that rotates the right base cannot be applied.
_MAX_RIG_TABLE_BASE_ROTATION_RADIANS = 1e-6
# How far a row's quaternion norm may be from 1 before the row does not describe a rotation.
_MAX_RIG_TABLE_QUATERNION_NORM_ERROR = 1e-6


@dataclasses.dataclass(frozen=True, eq=False)
class EpisodeCalibrationTable:
    """The rigs of a rig table's admitted episodes, keyed by raw ``episode_index``.

    Stored as parallel arrays rather than one ``YamEefCalibration`` per episode: ABC has 130,917 episodes and every
    loader worker holds a copy. ``not_admitted_reasons`` maps each of the table's other episodes to why it is not
    admitted.
    """

    path: str
    episode_indices: at.Int[np.ndarray, " episodes"]
    right_base_positions: at.Float[np.ndarray, "episodes 3"]
    grasp_points: at.Float[np.ndarray, "episodes 3"]
    # String array parallel to `episode_indices`.
    gripper_types: np.ndarray
    not_admitted_reasons: Mapping[int, str]

    def calibration(self, episode_index: int) -> yam_kinematics.YamEefCalibration:
        """The rig of episode `episode_index`, which must be admitted."""
        position = int(np.searchsorted(self.episode_indices, episode_index))
        if position == len(self.episode_indices) or self.episode_indices[position] != episode_index:
            reason = self.not_admitted_reasons.get(episode_index, "it has no row")
            raise ValueError(f"Episode {episode_index} has no admitted rig in {self.path}: {reason}.")
        return yam_kinematics.YamEefCalibration(
            right_base_position=self.right_base_positions[position].copy(),
            grasp_point_in_flange=self.grasp_points[position].copy(),
        )

    def require_matching_gripper_types(self, gripper_types: Mapping[int, str]) -> None:
        """Raise unless the table's gripper type of every admitted episode with a label equals the label.

        The table's grasp point is what the loader uses; this guards against labels that describe other grippers than
        the ones the table's grasp points were derived from. ABC's table copies its gripper types from the labels file
        (`gripper_type_source` is `labels_json` on every row), so the two agree on every admitted episode.
        """
        table_types = zip(self.episode_indices.tolist(), self.gripper_types.tolist(), strict=True)
        mismatched = [
            episode_index
            for episode_index, table_type in table_types
            if episode_index in gripper_types and gripper_types[episode_index] != table_type
        ]
        if mismatched:
            raise ValueError(
                f"{len(mismatched)} of the {len(self.episode_indices)} episodes admitted by {self.path} have a gripper "
                f"type that differs from the gripper-type labels (first: episode {mismatched[0]})."
            )


def read_episode_calibration_table(rig_table_path: str, statuses: Sequence[str]) -> EpisodeCalibrationTable:
    """Read a rig table, admitting the episodes whose ``status`` is in `statuses` and that carry a whole rig.

    An episode with an admitted status is still left out when its row has no right-base value or no grasp point (NaN),
    for instance the ABC episodes whose gripper type is unknown. Each such episode keeps the reason in
    ``not_admitted_reasons``. Raises when the table has no episode index or repeats one, when a status in `statuses`
    matches no row (a misspelled or renamed status would otherwise silently drop every such episode), and when an
    admitted row rotates the right base, which `YamEefCalibration` has no field for.
    """
    if not statuses:
        raise ValueError("A rig table needs at least one status to admit.")
    table_file = epath.Path(os.path.expanduser(rig_table_path))
    if not table_file.is_file():
        raise FileNotFoundError(f"YAM rig table not found at {table_file}.")
    table = pd.read_parquet(io.BytesIO(table_file.read_bytes()))
    if table.index.name != "episode_index" or not pd.api.types.is_integer_dtype(table.index.dtype):
        raise ValueError(
            f"YAM rig table {table_file} must be indexed by the integer episode_index, got an index named "
            f"{table.index.name!r} of dtype {table.index.dtype}."
        )
    if not table.index.is_unique:
        repeated = table.index[table.index.duplicated()]
        raise ValueError(
            f"YAM rig table {table_file} has {len(repeated)} rows repeating an earlier episode_index "
            f"(first: {int(repeated[0])})."
        )
    value_columns = [*_RIG_TABLE_POSITION_COLUMNS, *_RIG_TABLE_QUATERNION_COLUMNS, *_RIG_TABLE_GRASP_POINT_COLUMNS]
    missing_columns = [column for column in ("status", "gripper_type", *value_columns) if column not in table.columns]
    if missing_columns:
        raise ValueError(f"YAM rig table {table_file} lacks the columns {missing_columns}.")

    status = table["status"].astype(str).to_numpy()
    gripper_type = table["gripper_type"].astype(str).to_numpy()
    unmatched_statuses = sorted(set(statuses) - set(status.tolist()))
    if unmatched_statuses:
        raise ValueError(
            f"YAM rig table {table_file} has no row with status {unmatched_statuses}; "
            f"its statuses are {sorted(set(status.tolist()))}."
        )
    episode_indices = table.index.to_numpy(dtype=np.int64)
    values = table[value_columns].to_numpy(dtype=np.float64)
    positions = values[:, :3]
    quaternions = values[:, 3:7]
    grasp_points = values[:, 7:10]

    is_listed = np.isin(status, list(statuses))
    has_rig = np.isfinite(positions).all(axis=1) & np.isfinite(quaternions).all(axis=1)
    has_grasp_point = np.isfinite(grasp_points).all(axis=1)
    is_admitted = is_listed & has_rig & has_grasp_point

    admitted_quaternions = quaternions[is_admitted]
    quaternion_norms = np.linalg.norm(admitted_quaternions, axis=1)
    rotation_radians = 2.0 * np.arctan2(
        np.linalg.norm(admitted_quaternions[:, 1:], axis=1), np.abs(admitted_quaternions[:, 0])
    )
    rotates_base = (np.abs(quaternion_norms - 1.0) > _MAX_RIG_TABLE_QUATERNION_NORM_ERROR) | (
        rotation_radians > _MAX_RIG_TABLE_BASE_ROTATION_RADIANS
    )
    if rotates_base.any():
        first_rotated = int(episode_indices[is_admitted][np.flatnonzero(rotates_base)[0]])
        raise ValueError(
            f"{int(rotates_base.sum())} episodes admitted by {table_file} rotate the right base relative to the left, "
            f"which a YamEefCalibration cannot represent (first: episode {first_rotated})."
        )

    not_admitted_reasons: dict[int, str] = {}
    for row in np.flatnonzero(~is_admitted).tolist():
        if not is_listed[row]:
            reason = f"status {status[row]} is not admitted"
        elif not has_rig[row]:
            reason = f"status {status[row]} has no rig value"
        else:
            reason = f"gripper type {gripper_type[row]} has no grasp point"
        not_admitted_reasons[int(episode_indices[row])] = reason

    admitted_order = np.argsort(episode_indices[is_admitted])
    return EpisodeCalibrationTable(
        path=str(table_file),
        episode_indices=episode_indices[is_admitted][admitted_order],
        right_base_positions=positions[is_admitted][admitted_order],
        grasp_points=grasp_points[is_admitted][admitted_order],
        gripper_types=gripper_type[is_admitted][admitted_order],
        not_admitted_reasons=not_admitted_reasons,
    )


def _require_kept_episodes_in_rig_table(
    spec: lerobot_rl_dataset.LeRobotDatasetSpec, table: EpisodeCalibrationTable
) -> None:
    """Raise unless the table admits every episode the spec keeps (all of its episodes without a keep list)."""
    if spec.root is None:
        raise ValueError(f"Dataset {spec.name} has no root, so its episodes cannot be looked up in {table.path}.")
    field_indices = np.asarray(lerobot_rl_dataset.read_sorted_episode_indices(spec.root), dtype=np.int64)
    kept_field_indices = (
        field_indices if spec.keep_episode_indices is None else field_indices[list(spec.keep_episode_indices)]
    )
    not_admitted = kept_field_indices[~np.isin(kept_field_indices, table.episode_indices)]
    if not_admitted.size:
        first = int(not_admitted[0])
        raise ValueError(
            f"{not_admitted.size} of the {kept_field_indices.size} episodes kept from {spec.name} have no admitted rig "
            f"in {table.path} (first: episode {first}, {table.not_admitted_reasons.get(first, 'it has no row')}). "
            "Discovery must leave them out."
        )


# Per-episode terminal frames, indexed by ``episode_index`` with an episode-local ``terminal_frame``
# column (the frame carrying the fabricated terminal reward, or -1 for an episode without any
# manipulation, which is excluded entirely) and a ``num_frames`` column that must match the episode
# length.
EPISODE_TERMINAL_FRAMES_FILE = "episode_terminal_frames.parquet"

_TASK_INDEX_READ_THREADS = 16


def discover_molmo_yam_specs(
    root: str,
    *,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
    composite_videos: bool = True,
    name: str = "molmo_yam",
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """One ``LeRobotDatasetSpec`` for a single bimanual-YAM v3 dataset at ``root`` in the MolmoYAM layout.

    ``split`` carves the shared deterministic 5% holdout (``"train"`` / ``"val"``) or keeps every
    episode (``"all"``, for norm stats / latent precompute). ``composite_videos=True`` points the
    spec at the in-tree composites (``<root>/videos/composite_<H>x<W>/...``); the original MolmoYAM
    release ships no per-camera mp4s, so image-view paths on it need the composites. ``name`` is the spec's
    name and repo id, which keeps a dataset converted to the MolmoYAM layout on its own norm stats.
    """
    expanded = os.path.expanduser(root)
    if not (epath.Path(expanded) / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"{name} LeRobot dataset not found at {root} (no meta/info.json)")

    if split == "all":
        keep_indices: tuple[int, ...] | None = None
    else:
        num_episodes = lerobot_rl_dataset.read_num_episodes(expanded)
        if num_episodes is None:
            raise ValueError(f"meta/info.json at {expanded} has no total_episodes; cannot carve split {split!r}.")
        keep_indices = tuple(lerobot_rl_dataset.split_episode_indices(num_episodes, split))

    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name=name,
        repo_id=name,
        weight=weight,
        root=expanded,
        keep_episode_indices=keep_indices,
        composite_videos_dir=os.path.join(expanded, "videos") if composite_videos else None,
    )
    return lerobot_rl_dataset.normalize_spec_weights([spec])


class MolmoYamLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """MolmoAct2-BimanualYAM (LeRobot v3.0) loader — flat 14D joint state/action, BC or RL.

    Flat ``observation.state`` / ``action`` are read by the base defaults; this subclass pins the
    camera triple, optionally projects joints to EEF via forward kinematics, and synthesizes a
    sparse terminal reward for ``rl_mode``. The configured terminal offset excludes later sample
    starts in both modes and shifts the RL terminal reward and successor boundary. In BC mode,
    ``observation.state`` is surfaced as a current-frame parquet column; in RL mode, the base
    windows it per ``_state_window_offsets`` for the RL transition, and with ``state_history_lag_seconds`` in
    either mode. Prompts come from LeRobot's task lookup or the optional per-episode annotation table, then
    pass through configured corrections.

    With ``joint_space_actions``, forward kinematics projects only the state and its history: the action chunks stay
    raw joints, and each sample carries its current raw joints as the chunk-delta reference (see
    `lerobot_rl_dataset.ExtractedTransition`). Norm-stats episodes then hold that reference as their state.
    """

    # The rig alignment used when no per-episode calibration applies. Subclasses that load another rig
    # override it, since the arms' spacing is a property of the rig and not of the dataset format.
    _default_eef_calibration: ClassVar[yam_kinematics.YamEefCalibration] = yam_kinematics.MOLMO_YAM_EEF_CALIBRATION

    # Set per instance when the right base is moved to this distance from the left one; None keeps the default rig.
    _right_base_spacing_m: float | None = None

    @functools.cached_property
    def _rig_calibration(self) -> yam_kinematics.YamEefCalibration:
        """The rig alignment of an episode that no table, ee_pose inference or gripper type calibrates."""
        return rig_calibration(self._default_eef_calibration, self._right_base_spacing_m)

    # Set per instance when the action chunks stay raw joints beside the projected state (`joint_space_actions`).
    _joint_space_actions: bool = False

    # Set per instance when a rig table gives the episodes' rigs; None leaves the fixed or inferred calibrations.
    _episode_calibration_table: EpisodeCalibrationTable | None = None

    def __init__(
        self,
        datasets: Sequence[lerobot_rl_dataset.LeRobotDatasetSpec],
        *,
        action_chunk_size: int,
        video_conditioning_action_horizon: int | None = None,
        rl_mode: bool = False,
        discount: float = 0.998,
        reward_scale: float = 1.0,
        reward_bias: float = 0.0,
        include_images: bool = True,
        image_views: Sequence[image_view_config.ImageViewConfig] = (),
        max_num_demos: int | None = None,
        unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        apply_forward_kinematics: bool = False,
        calibrate_mount_from_ee_pose: bool = False,
        gripper_types_path: str | None = None,
        use_annotated_prompts: bool = False,
        prompt_overrides: tuple[tuple[str, str], ...] = (),
        target_image_size: tuple[int, int] | None = None,
        camera_crop: image_view_config.CameraCropConfig | None = None,
        camera_keys: Sequence[str] = MOLMO_YAM_CAMERA_KEYS,
        start_stride: int = 1,
        skip_subtask_instructions: tuple[str, ...] = (),
        keep_subtask_instructions: tuple[str, ...] = (),
        max_episode_length_seconds: float | None = None,
        static_clip_filter: lerobot_rl_dataset.StaticClipFilter | None = None,
        achieved_actions: bool = False,
        commanded_action_groups: tuple[str, ...] = (),
        action_history_steps: int = 0,
        action_fps: float | None = None,
        compute_mc_returns: bool = True,
        terminal_offset_seconds: float = 4.0,
        use_episode_terminal_frames: bool = False,
        verify_composite_paths: bool = True,
        preselected_start_frames_by_dataset: dict[int, tuple[int, ...]] | None = None,
        shared_array_directory: str | None = None,
        shared_array_minimum_free_bytes: int = 0,
        latent_prompt_frame_offsets: Sequence[Sequence[float]] | None = None,
        state_history_lag_seconds: Sequence[float] = (),
        state_history_lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = "exact",
        state_history_row_order: lerobot_rl_dataset.StateHistoryRowOrder = "most_recent_first",
        episode_calibration_table_path: str | None = None,
        episode_calibration_table_statuses: Sequence[str] = (),
        right_base_spacing_m: float | None = None,
        joint_space_actions: bool = False,
    ):
        if joint_space_actions:
            if not apply_forward_kinematics:
                raise ValueError(
                    "joint_space_actions keeps raw joint actions beside an end-effector state, so it requires "
                    "apply_forward_kinematics=True; without it, state and actions are both joints already."
                )
            if rl_mode or achieved_actions or action_history_steps:
                raise ValueError(
                    "joint_space_actions gives each sample one chunk-delta reference, the current frame, so it "
                    "supports neither rl_mode's successor chunk nor achieved actions or an action history."
                )
            if action_fps is not None:
                raise ValueError("joint_space_actions does not resample onto an action_fps grid.")
        if terminal_offset_seconds < 0:
            raise ValueError(f"terminal_offset_seconds must be non-negative, got {terminal_offset_seconds}")
        if calibrate_mount_from_ee_pose and not apply_forward_kinematics:
            raise ValueError("calibrate_mount_from_ee_pose requires apply_forward_kinematics=True.")
        if gripper_types_path is not None and not apply_forward_kinematics:
            raise ValueError("gripper_types_path requires apply_forward_kinematics=True.")
        if episode_calibration_table_path is None:
            if episode_calibration_table_statuses:
                raise ValueError("episode_calibration_table_statuses requires episode_calibration_table_path.")
        else:
            if not apply_forward_kinematics:
                raise ValueError("episode_calibration_table_path requires apply_forward_kinematics=True.")
            if calibrate_mount_from_ee_pose:
                raise ValueError(
                    "episode_calibration_table_path and calibrate_mount_from_ee_pose both set each episode's mount; "
                    "choose one."
                )
            if right_base_spacing_m is not None:
                raise ValueError(
                    "episode_calibration_table_path and right_base_spacing_m both set the rig's right base; choose one."
                )
            if len(datasets) != 1:
                raise ValueError(
                    f"A rig table is keyed by one dataset's episode_index, but {len(datasets)} datasets were given."
                )
        if right_base_spacing_m is not None:
            if not apply_forward_kinematics:
                raise ValueError("right_base_spacing_m requires apply_forward_kinematics=True.")
            if right_base_spacing_m <= 0:
                raise ValueError(f"right_base_spacing_m must be positive, got {right_base_spacing_m}.")
            if calibrate_mount_from_ee_pose:
                raise ValueError("right_base_spacing_m and calibrate_mount_from_ee_pose both set the rig's mount.")
        self._right_base_spacing_m = right_base_spacing_m
        self._joint_space_actions = joint_space_actions
        # When True, the raw 14D joint state/action are projected to the 16D bimanual EEF layout
        # (per arm: grasp-point position + quaternion + gripper) via YAM forward kinematics before any
        # unified-space mapping. Required to map joint-space YAM into the EEF unified bimanual space.
        self._apply_forward_kinematics = apply_forward_kinematics
        self._forward_kinematics = yam_kinematics.YamForwardKinematics() if apply_forward_kinematics else None
        self._calibrate_mount_from_ee_pose = calibrate_mount_from_ee_pose
        self._gripper_type_by_episode = (
            None if gripper_types_path is None else read_yam_gripper_types(gripper_types_path)
        )
        if episode_calibration_table_path is not None:
            rig_table = read_episode_calibration_table(
                episode_calibration_table_path, episode_calibration_table_statuses
            )
            if self._gripper_type_by_episode is not None:
                rig_table.require_matching_gripper_types(self._gripper_type_by_episode)
            _require_kept_episodes_in_rig_table(datasets[0], rig_table)
            self._episode_calibration_table = rig_table
        self._calibrates_per_episode = (
            calibrate_mount_from_ee_pose
            or gripper_types_path is not None
            or self._episode_calibration_table is not None
        )
        self._eef_calibration_by_episode: dict[tuple[int, int], yam_kinematics.YamEefCalibration] = {}
        # Base construction calls the reward and filter hooks, which require the following prompt
        # and terminal state before `super().__init__` builds the per-dataset indices.
        # Per-episode rich language replaces the coarse task-index prompt when enabled.
        self._annotated_prompts: list[dict[int, str] | None]
        if use_annotated_prompts:
            self._annotated_prompts = []
            for spec in datasets:
                annotations_path = epath.Path(spec.root) / "meta" / "tasks_annotated.parquet"
                table = pd.read_parquet(io.BytesIO(annotations_path.read_bytes()))
                self._annotated_prompts.append({int(episode): str(task) for episode, task in table["task"].items()})
        else:
            self._annotated_prompts = [None] * len(datasets)
        # Corrections map underspecified or erroneous prompts to canonical embedded instructions.
        self._prompt_overrides = dict(prompt_overrides)
        self._terminal_offset_seconds = terminal_offset_seconds
        # Per-episode terminal frames keyed by episode index; ``None`` selects the uniform offset.
        self._episode_terminal_frames: list[dict[int, tuple[int, int]] | None]
        if use_episode_terminal_frames:
            self._episode_terminal_frames = []
            for spec in datasets:
                terminal_path = epath.Path(spec.root) / "meta" / EPISODE_TERMINAL_FRAMES_FILE
                table = pd.read_parquet(io.BytesIO(terminal_path.read_bytes()))
                self._episode_terminal_frames.append(
                    {
                        int(episode): (int(row["terminal_frame"]), int(row["num_frames"]))
                        for episode, row in table.iterrows()
                    }
                )
        else:
            self._episode_terminal_frames = [None] * len(datasets)
        self._terminal_frame_by_ds: list[at.Int[np.ndarray, " episodes"] | None] = [None] * len(datasets)
        self._episode_field_indices_by_ds: list[tuple[int, ...] | None] = [None] * len(datasets)
        self._blocked_task_indices_by_ds: list[frozenset[int] | None] = [None] * len(datasets)
        self._trajectory_task_indices_cache: tuple[int, int, at.Int[np.ndarray, " episode_frames"]] | None = None
        logging.info(
            "MolmoYamLeRobotDataset: num_datasets=%d, camera_keys=%s, apply_forward_kinematics=%s, "
            "calibrate_mount_from_ee_pose=%s",
            len(datasets),
            list(camera_keys),
            apply_forward_kinematics,
            calibrate_mount_from_ee_pose,
        )
        super().__init__(
            datasets=datasets,
            action_chunk_size=action_chunk_size,
            video_conditioning_action_horizon=video_conditioning_action_horizon,
            rl_mode=rl_mode,
            discount=discount,
            reward_scale=reward_scale,
            reward_bias=reward_bias,
            image_obs_keys=tuple(camera_keys),
            include_images=include_images,
            image_views=image_views,
            max_num_demos=max_num_demos,
            unified_action_space_mapping=unified_action_space_mapping,
            unified_state_mapping=unified_state_mapping,
            target_image_size=target_image_size,
            camera_crop=camera_crop,
            start_stride=start_stride,
            skip_subtask_instructions=skip_subtask_instructions,
            keep_subtask_instructions=keep_subtask_instructions,
            max_episode_length_seconds=max_episode_length_seconds,
            static_clip_filter=static_clip_filter,
            achieved_actions=achieved_actions,
            commanded_action_groups=commanded_action_groups,
            action_history_steps=action_history_steps,
            action_fps=action_fps,
            compute_mc_returns=compute_mc_returns,
            verify_composite_paths=verify_composite_paths,
            preselected_start_frames_by_dataset=preselected_start_frames_by_dataset,
            shared_array_directory=shared_array_directory,
            shared_array_minimum_free_bytes=shared_array_minimum_free_bytes,
            latent_prompt_frame_offsets=latent_prompt_frame_offsets,
            state_history_lag_seconds=state_history_lag_seconds,
            state_history_lag_rounding=state_history_lag_rounding,
            state_history_row_order=state_history_row_order,
        )

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        # Surface `observation.state` as a current-frame parquet column when the base does not window
        # it through delta_timestamps (see `_state_window_offsets`); the row column is redundant but
        # harmless when a window is also requested.
        del features
        columns = [] if self._rl_mode else ["observation.state"]
        if self._calibrate_mount_from_ee_pose:
            columns.append("observation.ee_pose")
        return tuple(columns)

    def _norm_stats_extra_columns(self) -> tuple[str, ...]:
        columns = ["observation.ee_pose"] if self._calibrate_mount_from_ee_pose else []
        if self._gripper_type_by_episode is not None or self._episode_calibration_table is not None:
            columns.append("episode_index")
        return tuple(columns)

    def _resolve_prompt(self, lerobot_frame: dict[str, Any], ds_idx: int) -> str:
        """Resolve the frame's base or annotated prompt, then apply its canonical correction."""
        annotated_prompts = self._annotated_prompts[ds_idx]
        prompt = (
            lerobot_frame["task"]
            if annotated_prompts is None
            else annotated_prompts[int(lerobot_frame["episode_index"])]
        )
        return self._apply_prompt_override(prompt)

    def _apply_prompt_override(self, prompt: str) -> str:
        return self._prompt_overrides.get(prompt, prompt)

    def _terminal_offset_frames(self, ds_idx: int) -> int:
        """Return the terminal offset rounded to this dataset's frame grid."""
        return round(self._terminal_offset_seconds * self._dataset_fps[ds_idx])

    def _terminal_frames(self, ds_idx: int) -> at.Int[np.ndarray, " episodes"]:
        """Return the dataset-local frame carrying the fabricated terminal reward for each episode.

        Positions follow ``self._episode_boundaries[ds_idx]``. Without a per-episode table the
        terminal sits ``terminal_offset_seconds`` before the recorded end; offset zero reproduces
        the base terminal-at-last-frame reward, and an episode whose length does not exceed the
        offset gets a terminal before its start, so it carries no reward and no sample starts. A
        per-episode entry of -1 places the terminal before the start for the same effect.
        """
        cached = self._terminal_frame_by_ds[ds_idx]
        if cached is not None:
            return cached
        boundaries = self._episode_boundaries[ds_idx]
        terminal_frames = boundaries[:, 1].astype(np.int64) - 1 - self._terminal_offset_frames(ds_idx)
        terminal_by_episode_index = self._episode_terminal_frames[ds_idx]
        if terminal_by_episode_index is not None:
            # `max_num_demos` truncates the boundaries to a prefix of the episodes in field order.
            episode_field_indices = sorted(self._handles[ds_idx].meta.episodes)
            for episode_position, (episode_start, episode_end) in enumerate(boundaries):
                episode_index = episode_field_indices[episode_position]
                if episode_index not in terminal_by_episode_index:
                    raise ValueError(f"{EPISODE_TERMINAL_FRAMES_FILE} has no entry for episode {episode_index}.")
                terminal_frame, num_frames = terminal_by_episode_index[episode_index]
                episode_length = int(episode_end) - int(episode_start)
                if num_frames != episode_length:
                    raise ValueError(
                        f"{EPISODE_TERMINAL_FRAMES_FILE} lists {num_frames} frames for episode {episode_index}, "
                        f"but the dataset has {episode_length}."
                    )
                if not -1 <= terminal_frame < episode_length:
                    raise ValueError(
                        f"Terminal frame {terminal_frame} of episode {episode_index} is outside its "
                        f"{episode_length} frames."
                    )
                terminal_frames[episode_position] = int(episode_start) + terminal_frame
        self._terminal_frame_by_ds[ds_idx] = terminal_frames
        return terminal_frames

    def prefill_terminal_frames(self) -> int:
        """Compute and cache the terminal frames of every dataset, returning how many were computed.

        The cache travels with the pickled dataset, so a caller that hands it to DataLoader workers fills it first,
        while this process still holds the complete episode metadata (a worker's compacted handles would pair the
        wrong episodes with the boundaries).
        """
        for ds_idx in range(len(self._episode_boundaries)):
            self._terminal_frames(ds_idx)
        return len(self._episode_boundaries)

    def _reward_and_done_per_frame(
        self, handle: Any, ds_idx: int
    ) -> tuple[at.Float[np.ndarray, " frames"], at.Bool[np.ndarray, " frames"]]:
        num_frames = len(handle.hf_dataset)
        rewards = np.zeros(num_frames, dtype=np.float32)
        dones = np.zeros(num_frames, dtype=bool)
        terminal_frames = self._terminal_frames(ds_idx)
        for (episode_start, _), terminal_frame in zip(self._episode_boundaries[ds_idx], terminal_frames, strict=True):
            if terminal_frame >= int(episode_start):
                rewards[terminal_frame] = 1.0
                dones[terminal_frame] = True
        return rewards, dones

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"] | None:
        # Exclude starts after each episode's terminal frame and starts whose resolved prompt the
        # subtask-instruction filters drop (see `_drops_instruction`).
        uniform_terminal_at_last_frame = (
            self._episode_terminal_frames[ds_idx] is None and self._terminal_offset_frames(ds_idx) == 0
        )
        if uniform_terminal_at_last_frame and not self._instruction_filter_active:
            return None
        num_frames = len(handle.hf_dataset)
        keep_mask = np.ones(num_frames, dtype=bool)
        terminal_frames = self._terminal_frames(ds_idx)
        for (episode_start, episode_end), terminal_frame in zip(
            self._episode_boundaries[ds_idx], terminal_frames, strict=True
        ):
            keep_mask[max(int(episode_start), int(terminal_frame) + 1) : int(episode_end)] = False

        if not self._instruction_filter_active:
            return keep_mask

        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        annotated_prompts = self._annotated_prompts[ds_idx]
        if annotated_prompts is not None:
            episode_field_indices = tuple(sorted(handle.meta.episodes))
            self._episode_field_indices_by_ds[ds_idx] = episode_field_indices
            for episode_position, (episode_start, episode_end) in enumerate(self._episode_boundaries[ds_idx]):
                if keep_episode_indices is not None and episode_position not in keep_episode_indices:
                    continue
                episode_index = episode_field_indices[episode_position]
                prompt = self._apply_prompt_override(annotated_prompts[episode_index])
                if self._drops_instruction(prompt):
                    keep_mask[int(episode_start) : int(episode_end)] = False
            return keep_mask

        blocked_task_indices = frozenset(
            int(task_index)
            for task_index, prompt in handle.meta.tasks.items()
            if self._drops_instruction(self._apply_prompt_override(prompt))
        )
        self._blocked_task_indices_by_ds[ds_idx] = blocked_task_indices
        if not blocked_task_indices:
            return keep_mask
        blocked_task_index_array = np.fromiter(blocked_task_indices, dtype=np.int64)

        def apply_episode_block(episode: tuple[int, int, int]) -> None:
            episode_position, episode_start, episode_end = episode
            task_indices = np.asarray(
                handle.hf_dataset.read_episode_columns_uncached(episode_position, ["task_index"])["task_index"],
                dtype=np.int64,
            )
            keep_mask[episode_start:episode_end] &= ~np.isin(task_indices, blocked_task_index_array)

        kept_episodes = [
            (episode_position, int(episode_start), int(episode_end))
            for episode_position, (episode_start, episode_end) in enumerate(self._episode_boundaries[ds_idx])
            if keep_episode_indices is None or episode_position in keep_episode_indices
        ]
        # Episodes write disjoint mask slices and the per-episode `task_index` reads are
        # latency-bound GCS round-trips, so a bounded thread pool overlaps them.
        for _ in lerobot_dataset_gcs_utils.iter_bounded_map(
            apply_episode_block, kept_episodes, max_workers=_TASK_INDEX_READ_THREADS
        ):
            pass
        return keep_mask

    def transition_has_successor(self, ds_idx: int, local_idx: int) -> bool:
        """Return whether the successor starts before the effective episode end."""
        return local_idx + self._transition_rows(ds_idx) < self._effective_episode_end(ds_idx, local_idx)

    def _effective_episode_end(self, ds_idx: int, local_idx: int) -> int:
        """Return the exclusive end of the trainable part of `local_idx`'s episode."""
        return self._terminal_frame_index(ds_idx, local_idx) + 1

    def _transition_end_indices(
        self, ds_idx: int, local_indices: at.Int[np.ndarray, " transitions"]
    ) -> at.Int[np.ndarray, " transitions"]:
        """Return the effective exclusive episode end for each transition."""
        episode_ends = self._episode_boundaries[ds_idx][:, 1]
        episode_positions = np.searchsorted(episode_ends, local_indices, side="right")
        return self._terminal_frames(ds_idx)[episode_positions] + 1

    def _terminal_frame_index(self, ds_idx: int, local_idx: int) -> int:
        """Return the frame carrying the fabricated terminal reward of `local_idx`'s episode."""
        episode_position, _ = self._episode_for_frame(ds_idx, local_idx)
        return int(self._terminal_frames(ds_idx)[episode_position])

    def _should_include_in_trajectory(self, ds_idx: int, local_idx: int) -> bool:
        """Apply the training start-frame filters to trajectory and validation iteration."""
        if local_idx >= self._effective_episode_end(ds_idx, local_idx):
            return False
        if not self._instruction_filter_active:
            return True

        episode_position, episode_start = self._episode_for_frame(ds_idx, local_idx)
        annotated_prompts = self._annotated_prompts[ds_idx]
        if annotated_prompts is not None:
            episode_field_indices = self._episode_field_indices_by_ds[ds_idx]
            assert episode_field_indices is not None
            prompt = annotated_prompts[episode_field_indices[episode_position]]
            return not self._drops_instruction(self._apply_prompt_override(prompt))

        blocked_task_indices = self._blocked_task_indices_by_ds[ds_idx]
        assert blocked_task_indices is not None
        cache = self._trajectory_task_indices_cache
        if cache is None or cache[:2] != (ds_idx, episode_position):
            task_indices = np.asarray(
                self._handles[ds_idx].hf_dataset.read_episode_columns(episode_position, ["task_index"])["task_index"],
                dtype=np.int64,
            )
            cache = (ds_idx, episode_position, task_indices)
            self._trajectory_task_indices_cache = cache
        task_index = int(cache[2][local_idx - episode_start])
        return task_index not in blocked_task_indices

    def _project_joints(
        self,
        joints: at.Float[np.ndarray, "*b 14"],
        calibration: yam_kinematics.YamEefCalibration | None = None,
    ) -> at.Float[np.ndarray, "*b d"]:
        """Project raw YAM joints to the 16D bimanual EEF layout, or return them unchanged without FK.

        Leaves the leading time/episode axis untouched, so it serves both the per-frame window
        (`_extract_state_and_actions`) and whole-episode (`_convert_episode`, norm stats) paths.
        """
        joints = np.asarray(joints, dtype=np.float32)
        if not self._apply_forward_kinematics:
            return joints
        assert self._forward_kinematics is not None
        if calibration is None:
            calibration = self._rig_calibration
        return yam_kinematics.joints_to_bimanual_eef(joints, self._forward_kinematics, calibration)

    def _episode_calibration(self, columns: dict[str, Any]) -> yam_kinematics.YamEefCalibration:
        """Return the rig alignment of the episode that `columns` were read from.

        `columns` holds one frame's values, or a window or whole episode with time leading. With a rig table the
        episode's row gives the whole rig, from its `episode_index` alone, so every row of a window or history is
        calibrated alike; its grasp point is not replaced by the gripper-type label's. Otherwise the mount
        is inferred from the first row's joints and logged ee_pose when calibrating from ee_pose, and is the loader's
        rig (`_rig_calibration`: the class's default rig, or one with the right base `right_base_spacing_m` from the
        left) otherwise. The first rows of the joints and ee_pose must come from the same frame. Per-episode
        gripper types then set the grasp point, which a rig with a custom grasp point rejects rather than overwrites.
        """
        assert self._forward_kinematics is not None
        if self._episode_calibration_table is not None:
            return self._episode_calibration_table.calibration(int(np.asarray(columns["episode_index"]).flat[0]))
        if self._calibrate_mount_from_ee_pose:
            state = np.asarray(columns["observation.state"])
            ee_pose = np.asarray(columns["observation.ee_pose"])
            calibration = yam_kinematics.infer_abc_eef_calibration(
                state if state.ndim == 1 else state[0],
                ee_pose if ee_pose.ndim == 1 else ee_pose[0],
                self._forward_kinematics,
            )
        else:
            calibration = self._rig_calibration
        if self._gripper_type_by_episode is None:
            return calibration
        if not any(
            np.array_equal(calibration.grasp_point_in_flange, grasp_point)
            for grasp_point in yam_kinematics.YAM_GRASP_POINT_IN_FLANGE.values()
        ):
            raise ValueError(
                f"{type(self).__name__} has a custom grasp point {calibration.grasp_point_in_flange.tolist()} that "
                "a per-episode gripper type would replace with a stock gripper's; gripper types do not apply to it."
            )
        episode_index = int(np.asarray(columns["episode_index"]).flat[0])
        gripper_type = self._gripper_type_by_episode[episode_index]
        # The few episodes whose gripper could not be identified (73 of ABC's 130,917) keep the on-axis grasp
        # site ABC logs, since the rolling-fragment plans schedule them alongside every other episode.
        if gripper_type == "unknown":
            gripper_type = "linear"
        return dataclasses.replace(
            calibration, grasp_point_in_flange=yam_kinematics.YAM_GRASP_POINT_IN_FLANGE[gripper_type]
        )

    def eef_calibration(self, ds_idx: int, episode_index: int) -> yam_kinematics.YamEefCalibration | None:
        """The rig alignment this loader projects episode `episode_index` (raw field) of dataset `ds_idx` with.

        None when every episode uses the default rig. A per-episode calibration is inferred the first time any frame
        of the episode is assembled, so this raises KeyError for an episode none of whose frames has been assembled.
        """
        if not self._calibrates_per_episode:
            return None
        key = (ds_idx, episode_index)
        if key not in self._eef_calibration_by_episode:
            raise KeyError(f"No frame of episode {episode_index} has been assembled, so it has no calibration yet")
        return self._eef_calibration_by_episode[key]

    def _calibration_for_frame(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> yam_kinematics.YamEefCalibration | None:
        """Return the frame's per-episode rig alignment, cached per episode, or None to use the default."""
        if not self._calibrates_per_episode:
            return None
        key = (ds_idx, int(np.asarray(lerobot_frame["episode_index"]).flat[0]))
        if key not in self._eef_calibration_by_episode:
            calibration_columns = lerobot_frame
            # The calibration reads the first state row, which is the oldest history row of the window rather
            # than the current frame, the frame the logged ee_pose was read at. The window leads with the state
            # history rows, then the native frames an action history starts the windows early by.
            num_rows_before_current_frame = len(self._state_history_lag_seconds)
            if self._action_history_steps:
                num_rows_before_current_frame += self._num_native_history_frames(self._dataset_fps[ds_idx])
            if self._calibrate_mount_from_ee_pose and num_rows_before_current_frame:
                state = np.asarray(lerobot_frame["observation.state"])
                assert state.ndim == 2
                calibration_columns = {**lerobot_frame, "observation.state": state[num_rows_before_current_frame]}
            self._eef_calibration_by_episode[key] = self._episode_calibration(calibration_columns)
        return self._eef_calibration_by_episode[key]

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        # FK-project then window: state over `_state_window_offsets`, action over the fetched
        # action window; `_transition_from_projected_windows` slices the current/next chunks.
        calibration = self._calibration_for_frame(lerobot_frame, ds_idx)
        joint_state = np.asarray(lerobot_frame["observation.state"], dtype=np.float32)
        joint_action = np.asarray(lerobot_frame["action"], dtype=np.float32)
        state = self._project_joints(joint_state, calibration)
        if not self._joint_space_actions:
            action = self._project_joints(joint_action, calibration)
            return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)
        joint_transition = self._transition_from_projected_windows(joint_state, joint_action, ds_idx=ds_idx)
        return self._transition_from_projected_windows(state, joint_action, ds_idx=ds_idx)._replace(
            chunk_delta_reference=joint_transition.current_state
        )

    @property
    def norm_stats_state_mapping(self) -> state_action_spaces.ActionSpaceMapping | None:
        return self._action_chunk_mapping if self._joint_space_actions else self._unified_state_mapping

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        # Norm-stats fast path: same FK projection as `_extract_state_and_actions`, on whole episodes. With joint-space
        # actions the state is the chunk-delta reference, the raw joints.
        if self._joint_space_actions:
            return super()._convert_episode(raw_episode, ds_idx)
        del ds_idx
        calibration = self._episode_calibration(raw_episode) if self._calibrates_per_episode else None
        return (
            self._project_joints(raw_episode["observation.state"], calibration),
            self._project_joints(raw_episode["action"], calibration),
        )
