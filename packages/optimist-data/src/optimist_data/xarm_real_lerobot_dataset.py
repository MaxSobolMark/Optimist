"""LeRobot-format loader for the bimanual xarm_real datasets.

Each xarm_real dataset is a LeRobot v2.1 directory whose ``observation.state`` and ``action``
are single fixed-layout 20D columns, per arm ``[pos_xyz(3), rot6d(6), gripper(1)]``:

    [0:3]    left_pos_xyz
    [3:9]    left_rot6d        (first two columns of the rotation matrix: r00,r10,r20,r01,r11,r21)
    [9:10]   left_gripper
    [10:13]  right_pos_xyz
    [13:19]  right_rot6d
    [19:20]  right_gripper

The loader rebuilds a quaternion from each arm's 6D rotation (``rot6d_to_quat_xyzw_np``) and
projects into the 16D source layout the unified bimanual mappings consume:

    [left_pos(3), left_quat(4), left_grip(1), right_pos(3), right_quat(4), right_grip(1)]

The unified-space mapping itself (``XARM_REAL_STATE_TO_BIMANUAL_EEF_16D`` /
``XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D``) is applied downstream by the base assembler, so this class
is responsible only for the native projection. xarm_real has no reward column, so every
demonstration is treated as a successful reach: ``_precompute_mc_returns`` synthesizes a +1
terminal reward per episode (MC-discounted backward). Cameras ``base`` / ``left_wrist`` / ``right_wrist``
map to the positional slots ``cam_0`` / ``cam_1`` / ``cam_2`` in native order.
"""

from collections.abc import Sequence
import logging
import os
from typing import Any, Literal

from etils import epath
import numpy as np

import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# Native camera column suffixes, in the positional order that becomes cam_0 / cam_1 / cam_2.
XARM_REAL_CAMERA_KEYS: tuple[str, str, str] = ("base", "left_wrist", "right_wrist")

# Native 20D per-arm slicing: [pos(3), rot6d(6), gripper(1)] for left then right.
_LEFT_POS = slice(0, 3)
_LEFT_ROT6D = slice(3, 9)
_LEFT_GRIP = slice(9, 10)
_RIGHT_POS = slice(10, 13)
_RIGHT_ROT6D = slice(13, 19)
_RIGHT_GRIP = slice(19, 20)


def discover_xarm_real_specs(
    root: str,
    *,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
    only_names: Sequence[str] | None = None,
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """Build specs from an xarm_real LeRobot tree.

    ``root`` (a local path or ``gs://`` URL) may be a single dataset directory (it directly contains
    ``meta/info.json``) or a parent directory holding several such datasets. Each leaf becomes one
    ``LeRobotDatasetSpec``; weights are normalized to sum to 1.0.

    Args:
        root: A dataset directory, or a parent of dataset directories.
        split: ``"train"`` / ``"val"`` carve out a deterministic per-leaf holdout; ``"all"`` keeps
            every episode (use for norm-stats).
        weight: Per-spec mixing weight; the total is normalized to 1.0 across kept leaves.
        only_names: Optional whitelist of leaf directory names.
    """
    expanded_root = epath.Path(os.path.expanduser(root))
    if not expanded_root.is_dir():
        raise FileNotFoundError(f"xarm_real root does not exist: {expanded_root}")

    if (expanded_root / "meta" / "info.json").is_file():
        leaf_dirs = [expanded_root]
    else:
        leaf_dirs = [
            child
            for child in sorted(expanded_root.iterdir(), key=lambda path: path.name)
            if (child / "meta" / "info.json").is_file()
        ]

    name_filter = set(only_names) if only_names is not None else None
    specs: list[lerobot_rl_dataset.LeRobotDatasetSpec] = []
    for leaf_dir in leaf_dirs:
        name = leaf_dir.name
        if name_filter is not None and name not in name_filter:
            continue

        if split == "all":
            keep_indices: tuple[int, ...] | None = None
        else:
            num_episodes = lerobot_rl_dataset.read_num_episodes(str(leaf_dir))
            if num_episodes is None:
                raise FileNotFoundError(f"discover_xarm_real_specs: {name} has no meta/episodes.jsonl or info.json.")
            indices = lerobot_rl_dataset.split_episode_indices(num_episodes, split)
            if not indices:
                continue
            keep_indices = tuple(indices)

        specs.append(
            lerobot_rl_dataset.LeRobotDatasetSpec(
                name=f"xarm_real/{name}",
                repo_id=name,
                weight=weight,
                root=str(leaf_dir),
                keep_episode_indices=keep_indices,
            )
        )

    return lerobot_rl_dataset.normalize_spec_weights(specs)


class XarmRealLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """xarm_real bimanual LeRobot loader.

    The native projection (20D rot6d → 16D quaternion layout) lives in
    ``_project_native_20d_to_16d`` and is shared by the bulk (`_convert_episode`) and per-frame
    (`_extract_state_and_actions`) paths so norm-stats and training see identical state.
    """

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
        camera_keys: Sequence[str] = XARM_REAL_CAMERA_KEYS,
        start_stride: int = 1,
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
        logging.info(
            "XarmRealLeRobotDataset: rl_mode=%s, num_datasets=%d, camera_keys=%s",
            rl_mode,
            len(datasets),
            list(camera_keys),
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

    @staticmethod
    def _project_native_20d_to_16d(state_or_action: np.ndarray) -> np.ndarray:
        """Project a native 20D state/action block `[..., 20]` into the 16D quaternion layout.

        Output `[..., 16]`: `[left_pos(3), left_quat(4), left_grip(1), right_pos(3),
        right_quat(4), right_grip(1)]`.
        """
        left_quat = state_action_spaces.rot6d_to_quat_xyzw_np(state_or_action[..., _LEFT_ROT6D])
        right_quat = state_action_spaces.rot6d_to_quat_xyzw_np(state_or_action[..., _RIGHT_ROT6D])
        return np.concatenate(
            [
                state_or_action[..., _LEFT_POS],
                left_quat,
                state_or_action[..., _LEFT_GRIP],
                state_or_action[..., _RIGHT_POS],
                right_quat,
                state_or_action[..., _RIGHT_GRIP],
            ],
            axis=-1,
        )

    def _extra_parquet_row_columns(self, features: frozenset[str]) -> Sequence[str]:
        # Surface `observation.state` as a current-frame parquet column when the base does not window
        # it through delta_timestamps (see `_state_window_offsets`); the row column is redundant but
        # harmless when a window is also requested.
        del features
        return () if self._rl_mode else ("observation.state",)

    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        del ds_idx
        raw_state = np.asarray(raw_episode["observation.state"], dtype=np.float32)
        raw_action = np.asarray(raw_episode["action"], dtype=np.float32)
        return self._project_native_20d_to_16d(raw_state), self._project_native_20d_to_16d(raw_action)

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        state = self._project_native_20d_to_16d(np.asarray(lerobot_frame["observation.state"], dtype=np.float32))
        action = self._project_native_20d_to_16d(np.asarray(lerobot_frame["action"], dtype=np.float32))
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)
