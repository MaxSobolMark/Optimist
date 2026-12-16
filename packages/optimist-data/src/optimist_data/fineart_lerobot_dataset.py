"""LeRobot-format loader for FineART (Trossen Stationary AI).

The dataset is the one `scripts/convert_fineart_to_lerobot.py` writes: one LeRobot v2.1 dataset, `<root>/FineART/`, at
30 fps, with cameras `cam_high` (the bird's-eye view), `cam_left_wrist` and `cam_right_wrist`. `observation.state`
holds per arm the WidowX AI's six joints (radians) and the finger opening (metres, 0 closed to 0.04 open), left arm
first. The release records no teleoperation commands: `action` is the next row's measured state. Under
`achieved_actions` that changes nothing; a group trained on the commanded action (`commanded_action_groups`, e.g. the
grippers) reads the next measured state, so FineART's gripper "commands" carry none of the lead a real command has.

The loader projects the joints into the 16D layout of the unified mappings, per arm `[grasp-point position (3),
gripper-axes quaternion xyzw (4), gripper open fraction (1)]`, through the arm model
(`robot_models.ARM_SPECS["trossen_wxai"]`, see "Gripper poses from robot models" in `unified_state_action_spaces`).
The arms face each other across the table from its left and right edges (the bird's-eye camera, which looks straight
down, shows them so). By default they are placed by Menagerie's two-arm Stationary AI scene (`ARM_BASES`), 0.82 m
apart, which the data does not confirm and Trossen's own Stationary AI description contradicts, so the data config
reports that placement as an estimate. With `arm_placement="audited"` the right arm sits where that description puts
it (`AUDITED_RIGHT_BASE_IN_LEFT_BASE_M`, `AUDITED_ARM_BASES`), 0.915 m from the left one.

The rig is stationary: no base, torso, lift or head moves the bird's-eye camera, so no window is dropped for camera
motion. Episodes whose joint readings jump more than `MAX_JOINT_STEP_RAD` between two rows are left out: no arm moves
that fast, and forward kinematics would turn the glitch into a large false pose change. The cameras' first frame is
black in nearly every episode, so no start reads an image before the episode's `first_clear_frame`. Of the recordings
the release holds under several episode numbers, only the first copy is kept, and none whose copies carry different
task titles (`duplicate_of`, `duplicate_titles_disagree`).
"""

from collections.abc import Sequence
import functools
import json
import logging
import os
from typing import Any, Literal

from etils import epath
import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.robot_models as robot_models
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.lerobot_dataset_gcs_utils import iter_bounded_map
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

CAMERA_KEYS: tuple[str, str, str] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
DATASET_NAME = "FineART"

# Indices into `observation.state` and `action` (14): six arm joints then the finger opening, left arm first.
LEFT_JOINTS, LEFT_FINGER = slice(0, 6), 6
RIGHT_JOINTS, RIGHT_FINGER = slice(7, 13), 13
# The finger opening of a fully open gripper (m): the column's 99th percentile over the release, and the opening at
# which the wrist cameras show the fingers fully apart.
FINGER_OPEN_M = 0.04

# Each arm's base in the shared frame (+z up). Menagerie's two-arm scene (`trossen_wxai/wxai_follower_biarm.xml`) puts
# the left arm's base at (-0.41, -0.019, 0) facing +x and the right arm's at (0.41, -0.019, 0) facing -x. Shared-frame
# coordinates are the scene's rotated by -90 degrees about z (shared +x is the scene's +y), which puts the left arm (on
# the bird's-eye image's left) at +y and has the arms face each other along y.
_SCENE_TO_SHARED = Rotation.from_euler("z", -np.pi / 2).as_matrix()
_SCENE_BASES = {"left": ((-0.41, -0.019, 0.0), 0.0), "right": ((0.41, -0.019, 0.0), np.pi)}

# The right base in the left base's frame (+x from the left arm toward the right one, +y to the left arm's left, +z up)
# that Trossen's own Stationary AI description gives (TrossenRobotics/trossen_arm_description,
# `urdf/stationary_ai.urdf.xacro`). FineART is recorded on that kit (the FineART paper's "Trossen Stationary AI";
# `robot_type` "trossen_stationary_ai" in its info.json). The description mounts the follower arms at
# y = +-0.4575 m (`follower_left_mount_joint`, `follower_right_mount_joint`), with the same x and height and yaws of
# -90 and +90 degrees: the bases are 0.915 m apart with no lateral or vertical offset, facing each other.
AUDITED_RIGHT_BASE_IN_LEFT_BASE_M: tuple[float, float, float] = (0.915, 0.0, 0.0)


def _shared_frame_bases(
    scene_bases: dict[str, tuple[tuple[float, float, float], float]],
) -> dict[str, at.Float[np.ndarray, "4 4"]]:
    """Each arm's base transform in the shared frame, from its position and yaw in Menagerie's scene frame."""
    return {
        side: robot_models.base_transform(
            _SCENE_TO_SHARED @ np.array(xyz), _SCENE_TO_SHARED @ Rotation.from_euler("z", yaw).as_matrix()
        )
        for side, (xyz, yaw) in scene_bases.items()
    }


def _audited_scene_bases() -> dict[str, tuple[tuple[float, float, float], float]]:
    """Menagerie's scene with the right arm moved to the audited offset from the left one, which stays in place."""
    left_position, left_yaw = _SCENE_BASES["left"]
    offset_in_scene = Rotation.from_euler("z", left_yaw).as_matrix() @ np.array(AUDITED_RIGHT_BASE_IN_LEFT_BASE_M)
    right_position = tuple(float(value) for value in np.array(left_position) + offset_in_scene)
    return {"left": _SCENE_BASES["left"], "right": (right_position, left_yaw + np.pi)}


ARM_BASES: dict[str, at.Float[np.ndarray, "4 4"]] = _shared_frame_bases(_SCENE_BASES)
AUDITED_ARM_BASES: dict[str, at.Float[np.ndarray, "4 4"]] = _shared_frame_bases(_audited_scene_bases())


def arm_bases(arm_placement: lerobot_rl_dataset.ArmPlacement) -> dict[str, at.Float[np.ndarray, "4 4"]]:
    """Each arm's base transform in the shared frame under `arm_placement`."""
    if arm_placement == "estimated":
        return ARM_BASES
    if arm_placement == "audited":
        return AUDITED_ARM_BASES
    raise ValueError(f"unknown arm placement {arm_placement!r}; expected 'estimated' or 'audited'")


# A joint reading that moves more than this between two rows (33 ms) is a glitch, not motion.
MAX_JOINT_STEP_RAD = 0.3


def discover_fineart_specs(
    root: str, *, split: Literal["train", "val", "all"] = "all", weight: float = 1.0
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """The converted dataset under `root`, as one spec with its split's episodes."""
    dataset = epath.Path(os.path.expanduser(root)) / DATASET_NAME
    if not (dataset / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"no FineART dataset at {dataset}")
    keep_indices = None
    if split != "all":
        num_episodes = lerobot_rl_dataset.read_num_episodes(str(dataset))
        if num_episodes is None:
            raise FileNotFoundError(f"{dataset} has no episode metadata")
        keep_indices = tuple(lerobot_rl_dataset.split_episode_indices(num_episodes, split))
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name=f"fineart/{DATASET_NAME}",
        repo_id=DATASET_NAME,
        weight=weight,
        root=str(dataset),
        keep_episode_indices=keep_indices,
    )
    return lerobot_rl_dataset.normalize_spec_weights([spec])


@functools.cache
def arm_model() -> robot_models.ArmModel:
    return robot_models.ArmModel(robot_models.ARM_SPECS["trossen_wxai"])


def gripper_pose(
    joints: at.Float[np.ndarray, "rows 6"], side: str, arm_placement: lerobot_rl_dataset.ArmPlacement = "estimated"
) -> tuple[at.Float[np.ndarray, "rows 3"], at.Float[np.ndarray, "rows 4"]]:
    """One arm's grasp-point positions in the shared frame and gripper-axes quaternions (xyzw)."""
    arm, base = arm_model(), arm_bases(arm_placement)[side]
    poses = [arm.grasp_pose(row) for row in joints]
    positions = np.array([position for position, _ in poses]) @ base[:3, :3].T + base[:3, 3]
    axes = base[:3, :3] @ np.array([gripper_axes for _, gripper_axes in poses])
    return positions, Rotation.from_matrix(axes).as_quat()


def project_to_unified_16d(
    native: at.Float[np.ndarray, "*b 14"], arm_placement: lerobot_rl_dataset.ArmPlacement = "estimated"
) -> at.Float[np.ndarray, "*b 16"]:
    """States or actions as unified gripper poses (left arm, then right), with the arms placed as `arm_placement`."""
    native = np.asarray(native, dtype=np.float64)
    leading_shape = native.shape[:-1]
    flat = native.reshape(int(np.prod(leading_shape, dtype=np.int64)), native.shape[-1])
    blocks = []
    for side, joints, finger in (("left", LEFT_JOINTS, LEFT_FINGER), ("right", RIGHT_JOINTS, RIGHT_FINGER)):
        position, quaternion = gripper_pose(flat[:, joints], side, arm_placement)
        blocks += [position, quaternion, np.clip(flat[:, finger] / FINGER_OPEN_M, 0.0, 1.0)[:, None]]
    return np.concatenate(blocks, axis=1).astype(np.float32).reshape(*leading_shape, 16)


def clear_image_start_mask(
    num_frames: int, first_clear_frame: int, image_lookback_frames: int
) -> at.Bool[np.ndarray, " frames"]:
    """False for every start whose images (reaching `image_lookback_frames` back) show a frame before the first clear
    one; windows are clamped to the episode, so a start that reaches past its beginning reads frame 0."""
    keep = np.ones(num_frames, dtype=bool)
    if first_clear_frame:
        keep[: first_clear_frame + image_lookback_frames] = False
    return keep


def is_dropped_duplicate(episode: dict, index: int) -> bool:
    """Whether an episode repeats an earlier episode's recording, or is a recording whose copies' titles disagree."""
    copy_of = episode["duplicate_of"]
    return episode["duplicate_titles_disagree"] or (copy_of is not None and copy_of != index)


def has_joint_glitch(state: at.Float[np.ndarray, "frames 14"]) -> bool:
    """Whether any arm joint reading jumps more than `MAX_JOINT_STEP_RAD` between two rows."""
    joints = np.concatenate([state[:, LEFT_JOINTS], state[:, RIGHT_JOINTS]], axis=1)
    return bool((np.abs(np.diff(joints, axis=0)) > MAX_JOINT_STEP_RAD).any())


class FineArtLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """FineART loader: unified gripper poses from the joints, without glitching or repeated episodes, or starts whose
    images read blank opening frames."""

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
        unscored_action_groups: tuple[str, ...] = (),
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
        arm_placement: lerobot_rl_dataset.ArmPlacement = "estimated",
    ):
        logging.info(
            "FineArtLeRobotDataset: rl_mode=%s, num_datasets=%d, arm_placement=%s",
            rl_mode,
            len(datasets),
            arm_placement,
        )
        for spec in datasets:
            if spec.repo_id != DATASET_NAME:
                raise ValueError(f"{spec.repo_id} is not the FineART dataset")
        # Rejects an unknown placement before any episode is projected.
        arm_bases(arm_placement)
        self._arm_placement = arm_placement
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
            unscored_action_groups=unscored_action_groups,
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
        state = project_to_unified_16d(np.asarray(raw_episode["observation.state"]), self._arm_placement)
        action = project_to_unified_16d(np.asarray(raw_episode["action"]), self._arm_placement)
        return state, action

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        state = project_to_unified_16d(np.asarray(lerobot_frame["observation.state"]), self._arm_placement)
        action = project_to_unified_16d(np.asarray(lerobot_frame["action"]), self._arm_placement)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    def _image_lookback_frames(self, ds_idx: int) -> int:
        """How many frames before a start its image views reach (0 when they read only the current frame).

        Image-view offsets count even when this instance does not decode images, so a loader built without images
        keeps exactly the start frames of the same loader with images.
        """
        fps = self._dataset_fps[ds_idx]
        offsets = self._image_view_offsets(fps) if self._image_views else [0.0]
        return max(0, -int(np.floor(min(offsets) * fps)))

    def _filter_global_index(
        self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int
    ) -> at.Bool[np.ndarray, " frames"]:
        """Drop every start of episodes with a joint glitch, of repeated recordings (`is_dropped_duplicate`) or whose
        instruction the instruction filters drop, and every start whose images read the blank frames an episode opens
        with."""
        if spec.root is None:
            raise ValueError(f"{spec.repo_id}: FineART is read from a root")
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
            if self._drops_instruction(task) or is_dropped_duplicate(episodes[index], index):
                continue
            candidates.append((index, int(start), int(end), int(episodes[index]["first_clear_frame"])))

        def read(candidate: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], dict[str, np.ndarray]]:
            return candidate, handle.hf_dataset.read_episode_columns_uncached(candidate[0], ["observation.state"])

        lookback = self._image_lookback_frames(ds_idx)
        # One parquet per episode: read them concurrently, or a bucket root takes an hour.
        for (_, start, end, first_clear), columns in iter_bounded_map(read, candidates, max_workers=32, window=128):
            if not has_joint_glitch(np.asarray(columns["observation.state"], dtype=np.float64)):
                keep[start:end] = clear_image_start_mask(end - start, first_clear, lookback)
        logging.info("FineART '%s': keeping %d/%d start frames", spec.name, int(keep.sum()), len(keep))
        return keep
