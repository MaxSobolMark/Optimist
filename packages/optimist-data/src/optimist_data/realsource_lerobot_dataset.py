"""LeRobot-format loader for RealSource World (Realman RS-02).

The datasets are the ones `scripts/convert_realsource_to_lerobot.py` writes: one LeRobot v2.1 dataset per task,
`<root>/RealSource_<task>/`, at 30 fps, with cameras `cam_high_rgb`, `cam_left_wrist_rgb`, `cam_right_wrist_rgb`.
`observation.state` holds the robot's 71 readings and `action` the teleoperation leader's 17 commands (indices below).

The loader projects the joints into the 16D layout of the unified mappings, per arm `[grasp-point position (3),
gripper-axes quaternion xyzw (4), gripper open fraction (1)]`, through the arm models
(`robot_models.ARM_SPECS["realsource_rm75_{left,right}"]`, see "Gripper poses from robot models" in
`unified_state_action_spaces`). Both arms are placed in one frame fixed to the lift platform, with the robot base's
axes (+x forward, +y left, +z up), by their mounts in the RS-02 description (`ARM_BASES`). The per-episode camera
calibrations do not confirm that placement, so the data config reports it as an estimate. The grippers are open
fractions already (1 = open, checked in wrist-camera frames).

Only the wrist cameras may move. Every start whose read window (state, actions, action history and every image-view
offset) sees the head camera move is dropped, on two signals:
  - the measured lift height, which carries the head camera up and down;
  - the head camera's own image motion (`observation.head_camera_path`, measured by the converter from the head video
    with the arms masked out), for what nothing records: the head's pan and tilt and the wheeled base. A window where
    the image path moves more than `MAX_HEAD_CAMERA_PATH_RANGE_PX`, or where the motion could not be measured, is
    dropped.

Episodes and rows that cannot be trusted are left out as well:
  - episodes the release labels failed (`overall_valid` not "VALID", or a success rating of 1);
  - episodes with a joint reading or leader joint command that jumps more than `MAX_JOINT_STEP_RAD` between two rows
    after their stale first rows: no arm moves that fast, and forward kinematics would turn the glitch into a large
    false pose change;
  - the stale first rows of an episode: some recordings hold an old reading for their first 1-4 rows before the arm's
    pose arrives (a jump within the first `STALE_START_ROWS` rows), and no window may read them.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import io
import json
import logging
import os
from typing import Any, Literal

from etils import epath
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.robot_models as robot_models
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.lerobot_dataset_gcs_utils import iter_bounded_map
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

CAMERA_KEYS: tuple[str, str, str] = ("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb")
DATASET_PREFIX = "RealSource_"

# Indices into `observation.state` (71) and `action` (17): seven arm joints then the gripper, left arm first.
LEFT_JOINTS, LEFT_GRIPPER = slice(0, 7), 7
RIGHT_JOINTS, RIGHT_GRIPPER = slice(8, 15), 15
STATE_LIFT = 16

# Each arm's mount in the shared frame, from the RS-02 description: the mount's pose on the lift platform
# (`{l,r}_base_joint`), turned by the platform's +90 degree yaw on the robot base (`platform_base_joint`).
_PLATFORM_TO_SHARED = Rotation.from_euler("z", np.pi / 2).as_matrix()
_MOUNTS_ON_PLATFORM = {
    "left": ((0.06217, -0.1103, -0.0060296), (0.0, -0.7854, -3.1416)),
    "right": ((-0.06217, -0.1103, -0.0060296), (0.0, 0.7854, -3.1416)),
}
ARM_BASES: dict[str, at.Float[np.ndarray, "4 4"]] = {
    side: robot_models.base_transform(
        _PLATFORM_TO_SHARED @ np.array(xyz), _PLATFORM_TO_SHARED @ Rotation.from_euler("xyz", rpy).as_matrix()
    )
    for side, (xyz, rpy) in _MOUNTS_ON_PLATFORM.items()
}

# How far each corner of the head image has moved since the episode's first frame, per row: (x, y) of the top-left,
# top-right, bottom-left and bottom-right corners in full-resolution pixels (NaN where the converter could not tell).
HEAD_CAMERA_PATH_COLUMN = "observation.head_camera_path"
# A start is dropped when any corner coordinate's range over its window exceeds this.
MAX_HEAD_CAMERA_PATH_RANGE_PX = 16.0

# A joint reading that moves more than this between two rows (33 ms) is a glitch, not motion.
MAX_JOINT_STEP_RAD = 0.3
# A jump this early in an episode marks stale first rows rather than a glitch.
STALE_START_ROWS = 5

# A start is dropped when the measured lift's range over its window exceeds this, in the lift reading's units. The
# release does not state them; 0.5 is under 1 cm whether they are cm or mm.
MAX_LIFT_RANGE = 0.5


# The cameras of one recording unit, as the rig table names them: three serials joined by this separator.
CAMERA_UNIT_SEPARATOR = "/"


@dataclasses.dataclass(frozen=True)
class CameraUnitScan:
    """The episodes of one dataset that a rig table lists, by `episode_index`, and those of an excluded unit."""

    scanned_episodes: frozenset[int]
    excluded_episodes: frozenset[int]


def read_camera_unit_scans(table_path: str, camera_serials: Sequence[str]) -> dict[str, CameraUnitScan]:
    """Read the rig table at `table_path` (local or `gs://`) into one `CameraUnitScan` per dataset.

    The table has one row per episode with the columns `dataset`, `episode_index` and `unit`, where `unit` joins the
    serials of the recording unit's cameras. An episode is excluded when its unit holds any of `camera_serials`; a
    serial no unit holds raises, since the exclusion would silently do nothing.
    """
    if not camera_serials:
        raise ValueError("Excluding episodes by camera serial needs at least one serial.")
    table = pd.read_parquet(
        io.BytesIO(epath.Path(os.path.expanduser(table_path)).read_bytes()),
        columns=["dataset", "episode_index", "unit"],
    )
    if table.duplicated(["dataset", "episode_index"]).any():
        raise ValueError(f"The rig table {table_path} has several rows for one episode.")
    if table["unit"].isna().any():
        raise ValueError(f"The rig table {table_path} has episodes without a unit.")
    serials_of_unit = table["unit"].map(lambda unit: frozenset(str(unit).split(CAMERA_UNIT_SEPARATOR)))
    excluded_serials = frozenset(camera_serials)
    unmatched_serials = sorted(excluded_serials - frozenset().union(*serials_of_unit))
    if unmatched_serials:
        raise ValueError(f"No unit of the rig table {table_path} holds the camera serials {unmatched_serials}.")
    excluded = serials_of_unit.map(lambda serials: bool(serials & excluded_serials))
    table = table.assign(excluded=excluded.to_numpy())
    return {
        str(dataset): CameraUnitScan(
            scanned_episodes=frozenset(int(episode) for episode in rows["episode_index"]),
            excluded_episodes=frozenset(int(episode) for episode in rows.loc[rows["excluded"], "episode_index"]),
        )
        for dataset, rows in table.groupby("dataset")
    }


def _camera_unit_excluded_positions(
    dataset_name: str, native_episode_indices: Sequence[int], unit_scans: Mapping[str, CameraUnitScan]
) -> frozenset[int]:
    """Positions (ranks in the sorted `native_episode_indices`) of the episodes the scan excludes in `dataset_name`.

    Raises unless the scan covers the dataset and each of its episodes, and every excluded episode is in the dataset:
    an episode the table never listed could still belong to an excluded unit.
    """
    scan = unit_scans.get(dataset_name)
    if scan is None:
        raise ValueError(f"The rig table has no rows for RealSource dataset {dataset_name!r}; it must cover every one.")
    unlisted_episodes = sorted(set(native_episode_indices) - scan.scanned_episodes)
    if unlisted_episodes:
        raise ValueError(
            f"The rig table lists none of {len(unlisted_episodes)} episodes of RealSource dataset {dataset_name!r}, "
            f"from episode_index {unlisted_episodes[:10]}."
        )
    absent_episodes = sorted(scan.excluded_episodes - set(native_episode_indices))
    if absent_episodes:
        raise ValueError(
            f"The rig table excludes episodes of RealSource dataset {dataset_name!r} that the dataset lacks: "
            f"episode_index {absent_episodes[:10]}."
        )
    return lerobot_rl_dataset.excluded_episode_positions(native_episode_indices, scan.excluded_episodes)


def discover_realsource_specs(
    root: str,
    *,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
    unit_scans: Mapping[str, CameraUnitScan] | None = None,
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """One spec per converted dataset under `root`; weights are normalized to sum to 1.

    `unit_scans` (`read_camera_unit_scans`) leaves the episodes of the excluded units out of every split, after the
    split is drawn so the other episodes keep their side of it, and raises unless it covers every dataset and episode
    that discovery finds. A dataset left without episodes is dropped.
    """
    expanded_root = epath.Path(os.path.expanduser(root))
    if not expanded_root.is_dir():
        raise FileNotFoundError(f"RealSource World root does not exist: {expanded_root}")
    specs = []
    for child in sorted(expanded_root.iterdir(), key=lambda path: path.name):
        if not child.name.startswith(DATASET_PREFIX):
            continue
        if not (child / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"{child} has no meta/info.json")
        excluded_positions: frozenset[int] = frozenset()
        if unit_scans is not None:
            native_episode_indices = lerobot_rl_dataset.read_sorted_episode_indices(str(child))
            excluded_positions = _camera_unit_excluded_positions(child.name, native_episode_indices, unit_scans)
        keep_indices = None
        if split != "all" or excluded_positions:
            num_episodes = lerobot_rl_dataset.read_num_episodes(str(child))
            if num_episodes is None:
                raise FileNotFoundError(f"{child} has no episode metadata")
            keep_indices = tuple(
                index
                for index in lerobot_rl_dataset.split_episode_indices(num_episodes, split)
                if index not in excluded_positions
            )
            if not keep_indices:
                continue
        specs.append(
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name=f"realsource/{child.name}",
                repo_id=child.name,
                weight=weight,
                root=str(child),
                keep_episode_indices=keep_indices,
            )
        )
    if not specs:
        raise FileNotFoundError(f"no RealSource World datasets under {expanded_root}")
    return lerobot_rl_dataset.normalize_spec_weights(specs)


@functools.cache
def arm_model(side: str) -> robot_models.ArmModel:
    return robot_models.ArmModel(robot_models.ARM_SPECS[f"realsource_rm75_{side}"])


def gripper_pose(
    joints: at.Float[np.ndarray, "rows 7"], side: str
) -> tuple[at.Float[np.ndarray, "rows 3"], at.Float[np.ndarray, "rows 4"]]:
    """One arm's grasp-point positions in the shared frame and gripper-axes quaternions (xyzw)."""
    arm, base = arm_model(side), ARM_BASES[side]
    poses = [arm.grasp_pose(row) for row in joints]
    positions = np.array([position for position, _ in poses]) @ base[:3, :3].T + base[:3, 3]
    axes = base[:3, :3] @ np.array([gripper_axes for _, gripper_axes in poses])
    return positions, Rotation.from_matrix(axes).as_quat()


def project_to_unified_16d(native: at.Float[np.ndarray, "*b values"]) -> at.Float[np.ndarray, "*b 16"]:
    """71-value states or 17-value actions as unified gripper poses (left arm, then right)."""
    native = np.asarray(native, dtype=np.float64)
    leading_shape = native.shape[:-1]
    flat = native.reshape(int(np.prod(leading_shape, dtype=np.int64)), native.shape[-1])
    blocks = []
    for side, joints, gripper in (("left", LEFT_JOINTS, LEFT_GRIPPER), ("right", RIGHT_JOINTS, RIGHT_GRIPPER)):
        position, quaternion = gripper_pose(flat[:, joints], side)
        blocks += [position, quaternion, np.clip(flat[:, gripper], 0.0, 1.0)[:, None]]
    return np.concatenate(blocks, axis=1).astype(np.float32).reshape(*leading_shape, 16)


def lift_still_start_mask(
    lift: at.Float[np.ndarray, " frames"], window: tuple[int, int]
) -> at.Bool[np.ndarray, " frames"]:
    """False for every frame whose window `[frame + window[0], frame + window[1]]` sees the lift move."""
    lookback, lookahead = max(0, -window[0]), max(0, window[1])
    return lerobot_rl_dataset.window_range(lift, lookback_frames=lookback, lookahead_frames=lookahead) <= MAX_LIFT_RANGE


def head_camera_still_start_mask(
    path: at.Float[np.ndarray, "frames coordinates"], window: tuple[int, int]
) -> at.Bool[np.ndarray, " frames"]:
    """False for every frame whose window sees the head image move, or holds a frame whose motion is unmeasured."""
    lookback, lookahead = max(0, -window[0]), max(0, window[1])
    keep = np.ones(len(path), dtype=bool)
    for axis in range(path.shape[1]):
        ranges = lerobot_rl_dataset.window_range(path[:, axis], lookback_frames=lookback, lookahead_frames=lookahead)
        # A NaN anywhere in a window makes its range NaN, which fails the comparison: unmeasured motion drops the
        # window.
        keep &= ranges <= MAX_HEAD_CAMERA_PATH_RANGE_PX
    return keep


def first_trusted_row(joints: at.Float[np.ndarray, "frames joints"]) -> int:
    """The row after the last jump within the first `STALE_START_ROWS` rows (0 when the episode starts clean)."""
    steps = np.abs(np.diff(joints[:STALE_START_ROWS], axis=0)).max(axis=1)
    jumps = np.flatnonzero(steps > MAX_JOINT_STEP_RAD)
    return int(jumps[-1]) + 1 if len(jumps) else 0


def trusted_rows_start_mask(num_frames: int, first_row: int, window: tuple[int, int]) -> at.Bool[np.ndarray, " frames"]:
    """False for every start that reads a row before `first_row`: its own row or any of
    `[frame + window[0], frame + window[1]]`.

    A window reaching before the episode reads row 0 again, which is stale only when `first_row` is past it.
    """
    keep = np.ones(num_frames, dtype=bool)
    if first_row > 0:
        keep[: first_row + max(0, -window[0])] = False
    return keep


def has_joint_glitch(joints: at.Float[np.ndarray, "frames joints"], first_row: int) -> bool:
    """Whether any joint reading jumps more than `MAX_JOINT_STEP_RAD` between two rows from `first_row` on."""
    return bool((np.abs(np.diff(joints[first_row:], axis=0)) > MAX_JOINT_STEP_RAD).any())


def is_labelled_failure(episode: dict) -> bool:
    """Whether the release's annotation marks the episode invalid or rates it 1 of 5.

    Unannotated episodes pass; an annotation whose quality assessment lacks `overall_valid` counts as invalid.
    """
    quality = episode.get("quality_assessments")
    invalid = quality is not None and quality.get("overall_valid") != "VALID"
    return invalid or episode.get("success_rating") == 1


def _arm_joint_columns(values: at.Float[np.ndarray, "frames values"]) -> at.Float[np.ndarray, "frames 14"]:
    return np.concatenate([values[:, LEFT_JOINTS], values[:, RIGHT_JOINTS]], axis=1)


class RealSourceLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """RealSource World loader: unified gripper poses from the joints, without labelled failures, glitching episodes or
    stale first rows, and no training example while the head camera moves."""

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
        target_image_size: tuple[int, int] | None = None,
        camera_crop: image_view_config.CameraCropConfig | None = None,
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
        verify_composite_paths: bool = True,
        preselected_start_frames_by_dataset: dict[int, tuple[int, ...]] | None = None,
        shared_array_directory: str | None = None,
        shared_array_minimum_free_bytes: int = 0,
        latent_prompt_frame_offsets: Sequence[Sequence[float]] | None = None,
        state_history_lag_seconds: Sequence[float] = (),
        state_history_lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = "exact",
        state_history_row_order: lerobot_rl_dataset.StateHistoryRowOrder = "most_recent_first",
    ):
        logging.info("RealSourceLeRobotDataset: rl_mode=%s, num_datasets=%d", rl_mode, len(datasets))
        for spec in datasets:
            if not spec.repo_id.startswith(DATASET_PREFIX):
                raise ValueError(f"{spec.repo_id} is not a RealSource World dataset name")
        super().__init__(
            datasets=datasets,
            action_chunk_size=action_chunk_size,
            video_conditioning_action_horizon=video_conditioning_action_horizon,
            rl_mode=rl_mode,
            discount=discount,
            reward_scale=reward_scale,
            reward_bias=reward_bias,
            image_obs_keys=CAMERA_KEYS,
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
        del features
        return () if self._rl_mode else ("observation.state",)

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        del ds_idx
        state = project_to_unified_16d(np.asarray(raw_episode["observation.state"]))
        action = project_to_unified_16d(np.asarray(raw_episode["action"]))
        return state, action

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        state = project_to_unified_16d(np.asarray(lerobot_frame["observation.state"]))
        action = project_to_unified_16d(np.asarray(lerobot_frame["action"]))
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"]:
        """Drop starts whose read window sees the head camera move (lift or image motion) or reads a stale first row,
        and every start of episodes labelled failed, with a joint glitch, or whose instruction the instruction filters
        drop."""
        window = self._read_window(handle, ds_idx)
        if spec.root is None:
            raise ValueError(f"{spec.repo_id}: RealSource World datasets are read from a root")
        episodes_text = (epath.Path(os.path.expanduser(spec.root)) / "meta" / "episodes.jsonl").read_text()
        episodes = {
            (episode := json.loads(line))["episode_index"]: episode
            for line in episodes_text.splitlines()
            if line.strip()
        }
        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        keep = np.zeros(len(handle.hf_dataset), dtype=bool)
        candidates = []
        for index, (start, end) in enumerate(self._episode_boundaries[ds_idx]):
            length = int(end - start)
            if index not in episodes or episodes[index]["length"] != length:
                raise ValueError(f"{spec.repo_id} episode {index}: {length} frames, metadata {episodes.get(index)}")
            if keep_episode_indices is not None and index not in keep_episode_indices:
                continue
            (task,) = episodes[index]["tasks"]
            if self._drops_instruction(task) or is_labelled_failure(episodes[index]):
                continue
            candidates.append((index, int(start), int(end)))

        def read_episode(candidate: tuple[int, int, int]) -> tuple[tuple[int, int, int], dict[str, np.ndarray]]:
            column_names = ["observation.state", "action", HEAD_CAMERA_PATH_COLUMN]
            return candidate, handle.hf_dataset.read_episode_columns_uncached(candidate[0], column_names)

        # One parquet per episode: read them concurrently, or a bucket root takes an hour.
        for (_, start, end), columns in iter_bounded_map(read_episode, candidates, max_workers=32, window=128):
            state = np.asarray(columns["observation.state"], dtype=np.float64)
            action = np.asarray(columns["action"], dtype=np.float64)
            joints = np.concatenate([_arm_joint_columns(state), _arm_joint_columns(action)], axis=1)
            first_row = first_trusted_row(joints)
            # A glitching episode keeps no start: `keep` starts all False.
            if has_joint_glitch(joints, first_row):
                continue
            lift_still = lift_still_start_mask(state[:, STATE_LIFT], window)
            head_path = np.asarray(columns[HEAD_CAMERA_PATH_COLUMN], dtype=np.float64)
            episode_keep = lift_still & head_camera_still_start_mask(head_path, window)
            keep[start:end] = episode_keep & trusted_rows_start_mask(end - start, first_row, window)
        logging.info(
            "RealSource World '%s': keeping %d/%d start frames (window %s)",
            spec.name,
            int(keep.sum()),
            len(keep),
            window,
        )
        return keep
