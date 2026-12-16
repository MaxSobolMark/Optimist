"""LeRobot-format loader for RoboMIND 2.0 (AgileX, AgileX mobile and Franka).

The datasets are the ones `scripts/convert_robomind2_to_lerobot.py` writes: one LeRobot v2.1 dataset per task (per
task and rate for Franka) under `<root>/<setup>/`, with `observation.state` (the robot) and `action` (the
teleoperation leader) holding each arm's joints in radians and its gripper, `gripper_open_scale_{state,action}`
holding the two grippers again, and cameras `cam_high_rgb`, `cam_left_wrist_rgb`, `cam_right_wrist_rgb`.

The loader projects the joints into the 16D layout of the unified mappings, per arm `[grasp-point position (3),
gripper-axes quaternion xyzw (4), gripper open fraction (1)]`, through the arm models (see "Gripper poses from robot
models" in `unified_state_action_spaces`):
  - AgileX: `agilex_aloha_kinematics`, the model RoboCOIN's AgileX uses, in its `footprint` frame.
  - Franka: `robot_models.ARM_SPECS["robomind_franka"]`, each arm placed by `FRANKA_ARM_BASES`. The data records no
    placement; the 1.0 m spacing was read off the overhead camera, so the data config reports an estimated placement
    and training refuses models that compare the two arms' positions unless the data config declares the placement
    accepted (`franka_arm_placement="audited"`), which does not move either arm.

Every sample's window runs from the oldest to the newest frame it reads (state, actions, action history and every
image-view offset, whether the pixels come from per-camera videos or composites). The loader drops every start whose
window touches frames that cannot be trusted:
  - Recording gaps: moments where every camera and the arm readings froze while the recorder kept writing (the
    converter records them per episode as `camera_stalls`).
  - AgileX's first and last second. Its timestamps are whole seconds, and the converter spreads the rows of the partly
    recorded first and last seconds over a full second each, which slows their motion by up to ~4x.
  - Camera motion. Only the wrist cameras may move: on AgileX mobile, every window in which the base drives or turns
    is dropped, with the base thresholds AgiBot World's `CameraMotionFilter` is configured with
    (`BASE_MOTION_THRESHOLDS`). The head cameras of fixed-base AgileX and Franka are fixed to the rig.
  - Instructions dropped by `skip_subtask_instructions` / `keep_subtask_instructions` (exact match on the episode's
    task).
"""

from collections.abc import Sequence
import dataclasses
import functools
import json
import logging
import os
from typing import Any, Literal

from etils import epath
import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.agilex_aloha_kinematics as agilex_kinematics
import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.robot_models as robot_models
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.agibot_world_lerobot_dataset as agibot_world
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

CAMERA_KEYS: tuple[str, str, str] = ("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb")
SETUPS: tuple[str, ...] = ("agilex", "agilex_mobile", "franka")

# Gripper readings at fully closed and fully open: the 1st and 99th percentiles over the converted sample, the open
# ends checked in wrist-camera frames. The robot and the leader share units on both platforms.
AGILEX_GRIPPER_RANGE: tuple[float, float] = (0.0, 0.065)
FRANKA_GRIPPER_RANGE: tuple[float, float] = (1.0, 0.0)
# Each Franka arm's base in the shared frame (+x forward, +y left, +z up), estimated from the overhead camera.
FRANKA_ARM_BASES: dict[str, tuple[float, float, float]] = {"left": (0.0, 0.5, 0.0), "right": (0.0, -0.5, 0.0)}

# AgileX setups whose partial first and last seconds the loader never samples, and how long each is.
WHOLE_SECOND_TIMESTAMP_SETUPS: tuple[str, ...] = ("agilex", "agilex_mobile")
UNTIMED_EDGE_SECONDS: float = 1.0

# The mobile base's measured pose (x, y, z in m, then an xyzw quaternion) and velocity (linear xyz in m/s, then angular
# xyz in rad/s), per row, in the converted AgileX mobile datasets.
BASE_POSE_COLUMN = "observation.base_pose"
BASE_VELOCITY_COLUMN = "observation.base_velocity"


@dataclasses.dataclass(frozen=True)
class BaseMotionThresholds:
    """Base motion that drops a window: measured velocity, or the measured pose's range over the window."""

    linear_velocity: float  # m/s, any axis
    angular_velocity: float  # rad/s, any axis
    position_range: float  # m, the largest per-axis range of the base position
    yaw_range: float  # rad


# AgiBot World's `CameraMotionFilter` base thresholds, so both datasets drop the same base motion.
BASE_MOTION_THRESHOLDS = BaseMotionThresholds(
    linear_velocity=0.005, angular_velocity=0.01, position_range=0.02, yaw_range=0.01
)


def setup_of(repo_id: str) -> str:
    """The setup a converted dataset belongs to, from its name (`RoboMIND2_<Robot>_<task>`)."""
    if not repo_id.startswith("RoboMIND2_"):
        raise ValueError(f"{repo_id} is not a RoboMIND 2.0 dataset name")
    robot = repo_id.split("_")[1]
    setups = {"AgileX": "agilex", "AgileXMobile": "agilex_mobile", "Franka": "franka"}
    if robot not in setups:
        raise ValueError(f"{repo_id} is not a RoboMIND 2.0 dataset name")
    return setups[robot]


def discover_robomind2_specs(
    root: str,
    *,
    setups: Sequence[str] = SETUPS,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """One spec per converted dataset under `<root>/<setup>/`; weights are normalized to sum to 1.

    Skips entries without `meta/info.json` (the setup's `manifest.jsonl`) and datasets with no episodes in `split`.
    """
    expanded_root = epath.Path(os.path.expanduser(root))
    specs = []
    for setup in setups:
        if setup not in SETUPS:
            raise ValueError(f"unknown RoboMIND 2.0 setup {setup!r}; expected one of {SETUPS}")
        setup_dir = expanded_root / setup
        if not setup_dir.is_dir():
            raise FileNotFoundError(f"RoboMIND 2.0 setup directory does not exist: {setup_dir}")
        for child in sorted(setup_dir.iterdir(), key=lambda path: path.name):
            name = child.name
            dataset_dir = str(child)
            if not (child / "meta" / "info.json").is_file():
                continue
            keep_indices = None
            if split != "all":
                num_episodes = lerobot_rl_dataset.read_num_episodes(dataset_dir)
                if num_episodes is None:
                    raise FileNotFoundError(f"{dataset_dir} has no episode metadata")
                keep_indices = tuple(lerobot_rl_dataset.split_episode_indices(num_episodes, split))
                if not keep_indices:
                    continue
            specs.append(
                lerobot_rl_dataset.LeRobotDatasetSpec(
                    name=f"robomind2/{setup}/{name}",
                    repo_id=name,
                    weight=weight,
                    root=dataset_dir,
                    keep_episode_indices=keep_indices,
                )
            )
    if not specs:
        raise FileNotFoundError(f"no RoboMIND 2.0 datasets under {expanded_root} for setups {list(setups)}")
    return lerobot_rl_dataset.normalize_spec_weights(specs)


def _open_fraction(
    reading: at.Float[np.ndarray, "*b"], closed_and_open: tuple[float, float]
) -> at.Float[np.ndarray, "*b"]:
    closed, opened = closed_and_open
    return np.clip((reading - closed) / (opened - closed), 0.0, 1.0)


@functools.cache
def _franka_arm() -> robot_models.ArmModel:
    return robot_models.ArmModel(robot_models.ARM_SPECS["robomind_franka"])


def _franka_gripper_pose(
    joints: at.Float[np.ndarray, "n 7"], side: str
) -> tuple[at.Float[np.ndarray, "n 3"], at.Float[np.ndarray, "n 4"]]:
    """One arm's grasp-point positions in the shared frame and gripper-axes quaternions (xyzw)."""
    arm = _franka_arm()
    poses = [arm.grasp_pose(row) for row in joints]
    positions = np.array([position for position, _ in poses]) + np.array(FRANKA_ARM_BASES[side])
    quaternions = Rotation.from_matrix(np.array([axes for _, axes in poses])).as_quat()
    return positions, quaternions


def project_to_unified_16d(native: at.Float[np.ndarray, "*b d"], setup: str) -> at.Float[np.ndarray, "*b 16"]:
    """Project native `[left joints, left gripper, right joints, right gripper]` readings (joints in rad) through the
    setup's arm models to, per arm, the grasp-point position, gripper-axes quaternion (xyzw) and gripper open
    fraction, as float32."""
    native = np.asarray(native, dtype=np.float64)
    num_joints = native.shape[-1] // 2 - 1
    leading_shape = native.shape[:-1]
    flat = native.reshape(int(np.prod(leading_shape, dtype=np.int64)), native.shape[-1])
    blocks = []
    sides: tuple[tuple[agilex_kinematics.Arm, int], ...] = (("left", 0), ("right", num_joints + 1))
    for side, offset in sides:
        joints, gripper = flat[:, offset : offset + num_joints], flat[:, offset + num_joints]
        if setup == "franka":
            position, quaternion = _franka_gripper_pose(joints, side)
            opening = _open_fraction(gripper, FRANKA_GRIPPER_RANGE)
        else:
            position, quaternion = agilex_kinematics.gripper_pose(joints, side)
            opening = _open_fraction(gripper, AGILEX_GRIPPER_RANGE)
        blocks += [position, quaternion, opening[:, None]]
    return np.concatenate(blocks, axis=1).astype(np.float32).reshape(*leading_shape, 16)


def gap_start_mask(
    episode_lengths: Sequence[int], gaps: Sequence[Sequence[tuple[int, int]]], window: tuple[int, int]
) -> at.Bool[np.ndarray, " frames"]:
    """False for every frame whose window `[frame + window[0], frame + window[1]]` overlaps a gap of its episode.

    `gaps[e]` are episode `e`'s `[start, end)` frame ranges; `window` holds the oldest and newest frame offsets a sample
    reads. The result covers the episodes back to back, in order.
    """
    masks = []
    for length, spans in zip(episode_lengths, gaps, strict=True):
        keep = np.ones(length, dtype=bool)
        for start, end in spans:
            keep[max(0, start - window[1]) : max(0, end - window[0])] = False
        masks.append(keep)
    return np.concatenate(masks) if masks else np.zeros(0, dtype=bool)


def base_motion_start_mask(
    base_pose: at.Float[np.ndarray, "frames 7"],
    base_velocity: at.Float[np.ndarray, "frames 6"],
    window: tuple[int, int],
    thresholds: BaseMotionThresholds = BASE_MOTION_THRESHOLDS,
) -> at.Bool[np.ndarray, " frames"]:
    """False for every frame whose window `[frame + window[0], frame + window[1]]` sees the base move.

    The base moves where its measured velocity crosses a threshold on any axis, or where the measured position or yaw
    ranges over the window cross theirs. A stream that holds one value for the whole episode is stale (about a third of
    the recordings hold a constant, often non-zero, velocity while the pose shows the base standing or driving) and is
    not read; with both streams stale nothing tells whether the camera moved, so the whole episode is dropped.
    """
    velocity_stale = bool((base_velocity == base_velocity[0]).all())
    pose_stale = bool((base_pose == base_pose[0]).all())
    if velocity_stale and pose_stale:
        return np.zeros(len(base_pose), dtype=bool)
    lookback, lookahead = max(0, -window[0]), max(0, window[1])
    keep = np.ones(len(base_pose), dtype=bool)
    if not velocity_stale:
        moving = (np.abs(base_velocity[:, :3]).max(axis=1) > thresholds.linear_velocity) | (
            np.abs(base_velocity[:, 3:]).max(axis=1) > thresholds.angular_velocity
        )
        # Edge padding clamps the windows at the episode's ends.
        padded = np.pad(moving, (lookback, lookahead), mode="edge")
        keep &= ~np.lib.stride_tricks.sliding_window_view(padded, lookback + lookahead + 1).any(axis=1)
    keep &= (
        agibot_world.widest_joint_range(base_pose[:, :3], lookback_frames=lookback, lookahead_frames=lookahead)
        <= thresholds.position_range
    )
    keep &= (
        lerobot_rl_dataset.window_range(
            agibot_world.base_yaw(base_pose[:, 3:]), lookback_frames=lookback, lookahead_frames=lookahead
        )
        <= thresholds.yaw_range
    )
    return keep


class RoboMind2LeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """RoboMIND 2.0 loader: unified gripper poses from the joints, and no training example over untrusted frames."""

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
        logging.info("RoboMind2LeRobotDataset: rl_mode=%s, num_datasets=%d", rl_mode, len(datasets))
        self._setups = [setup_of(spec.repo_id) for spec in datasets]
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

    def _convert_episode(
        self, raw_episode: dict, ds_idx: int
    ) -> tuple[at.Float[np.ndarray, "frames 16"], at.Float[np.ndarray, "frames 16"]]:
        setup = self._setups[ds_idx]
        state = project_to_unified_16d(np.asarray(raw_episode["observation.state"]), setup)
        action = project_to_unified_16d(np.asarray(raw_episode["action"]), setup)
        return state, action

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        setup = self._setups[ds_idx]
        state = project_to_unified_16d(np.asarray(lerobot_frame["observation.state"]), setup)
        action = project_to_unified_16d(np.asarray(lerobot_frame["action"]), setup)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"]:
        """Drop starts whose read window touches a recording gap, an untimed edge second or base motion, and starts
        of episodes whose instruction the instruction filters drop."""
        if spec.root is None:
            raise ValueError(f"{spec.repo_id}: RoboMIND 2.0 datasets are read from a root")
        setup = self._setups[ds_idx]
        fps = self._dataset_fps[ds_idx]
        window = self._read_window(handle, ds_idx)
        episodes_text = (epath.Path(os.path.expanduser(spec.root)) / "meta" / "episodes.jsonl").read_text()
        episode_records = [json.loads(line) for line in episodes_text.splitlines() if line.strip()]
        episodes = {episode["episode_index"]: episode for episode in episode_records}
        keep_episode_indices = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
        edge_frames = round(UNTIMED_EDGE_SECONDS * fps) if setup in WHOLE_SECOND_TIMESTAMP_SETUPS else 0
        keep = np.ones(len(handle.hf_dataset), dtype=bool)
        for index, (start, end) in enumerate(self._episode_boundaries[ds_idx]):
            length = int(end - start)
            if index not in episodes or episodes[index]["length"] != length:
                raise ValueError(f"{spec.repo_id} episode {index}: {length} frames, metadata {episodes.get(index)}")
            # The base class drops the episodes outside `keep_episode_indices`.
            if keep_episode_indices is not None and index not in keep_episode_indices:
                continue
            (task,) = episodes[index]["tasks"]
            if self._drops_instruction(task):
                keep[start:end] = False
                continue
            spans = [tuple(span) for camera_spans in episodes[index]["camera_stalls"].values() for span in camera_spans]
            if edge_frames:
                spans += [(0, edge_frames), (length - edge_frames, length)]
            episode_keep = gap_start_mask([length], [spans], window)
            if setup == "agilex_mobile":
                columns = handle.hf_dataset.read_episode_columns(index, [BASE_POSE_COLUMN, BASE_VELOCITY_COLUMN])
                episode_keep &= base_motion_start_mask(
                    np.asarray(columns[BASE_POSE_COLUMN], dtype=np.float64),
                    np.asarray(columns[BASE_VELOCITY_COLUMN], dtype=np.float64),
                    window,
                )
            keep[start:end] = episode_keep
        logging.info(
            "RoboMIND 2.0 '%s': keeping %d/%d start frames (window %s)", spec.name, int(keep.sum()), len(keep), window
        )
        return keep
