"""Tiny state-history trees and a loader over them, shared by the RL dataset tests and the model tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from optimist_core import unified_state_action_spaces as unified_spaces
from optimist_data import lerobot_rl_dataset
from optimist_data import molmo_yam_lerobot_dataset

HISTORY_NATIVE_FPS = 30
HISTORY_CHUNK = 5


def write_history_tree(
    root: Path,
    episode_lengths: tuple[int, ...],
    *,
    native_fps: int = HISTORY_NATIVE_FPS,
    episode_indices: tuple[int, ...] | None = None,
    joint_amplitude: float = 0.02,
    hold_until_frame: int | None = None,
) -> None:
    """Write a v2.1 YAM tree without videos. Each episode ends on its final recorded frame."""
    meta = root / "meta"
    chunk = root / "data" / "chunk-000"
    meta.mkdir(parents=True, exist_ok=True)
    chunk.mkdir(parents=True, exist_ok=True)
    if episode_indices is None:
        episode_indices = tuple(range(len(episode_lengths)))
    joints = {"dtype": "float32", "shape": [14], "names": [f"joint_{i}" for i in range(14)]}
    index = {"dtype": "int64", "shape": [1], "names": None}
    info = {
        "codebase_version": "v2.1",
        "robot_type": "yam",
        "total_episodes": len(episode_lengths),
        "total_frames": sum(episode_lengths),
        "total_tasks": 1,
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": native_fps,
        "splits": {"train": f"0:{len(episode_lengths)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": joints,
            "action": joints,
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": index,
            "episode_index": index,
            "index": index,
            "task_index": index,
        },
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "move"}) + "\n")
    episodes = []
    start = 0
    for episode, states in zip(episode_indices, history_tree_joints(episode_lengths, joint_amplitude), strict=True):
        length = len(states)
        episodes.append({"episode_index": episode, "tasks": ["move"], "length": length})
        if hold_until_frame is not None:
            states[:hold_until_frame] = states[hold_until_frame]
        table = pa.table(
            {
                "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), 14)),
                "action": pa.array((states + 0.001).tolist(), type=pa.list_(pa.float32(), 14)),
                "timestamp": (np.arange(length) / native_fps).astype(np.float32),
                "frame_index": np.arange(length, dtype=np.int64),
                "episode_index": np.full(length, episode, dtype=np.int64),
                "index": np.arange(start, start + length, dtype=np.int64),
                "task_index": np.zeros(length, dtype=np.int64),
            }
        )
        pq.write_table(table, chunk / f"episode_{episode:06d}.parquet")
        start += length
    (meta / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in episodes))
    pd.DataFrame(
        {"num_frames": episode_lengths, "terminal_frame": np.asarray(episode_lengths) - 1},
        index=pd.Index(episode_indices, name="episode_index"),
    ).to_parquet(meta / molmo_yam_lerobot_dataset.EPISODE_TERMINAL_FRAMES_FILE)


def open_history_tree(
    root,
    *,
    lags=(),
    action_chunk_size=HISTORY_CHUNK,
    rl_mode=True,
    keep_episode_indices=None,
    dataset_class=molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset,
    **kwargs,
):
    """A loader of `dataset_class` over a tree of `write_history_tree`, reading the state `lags` before each frame."""
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="history", repo_id="history", weight=1.0, root=str(root), keep_episode_indices=keep_episode_indices
    )
    return dataset_class(
        [spec],
        action_chunk_size=action_chunk_size,
        rl_mode=rl_mode,
        include_images=False,
        terminal_offset_seconds=0.0,
        state_history_lag_seconds=lags,
        **kwargs,
    )


def open_projected_history_tree(
    root: Path, *, action_fps: float | None = 30.0, **kwargs
) -> molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset:
    """Project the recorded YAM joints into the common 16D state and 20D action spaces."""
    return open_history_tree(
        root,
        action_fps=action_fps,
        apply_forward_kinematics=True,
        unified_state_mapping=unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
        unified_action_space_mapping=unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
        **kwargs,
    )


def history_tree_joints(episode_lengths: tuple[int, ...], joint_amplitude: float = 0.02) -> list[np.ndarray]:
    """The joints `write_history_tree` stores for each episode, from the formula of its writer: the sine of the
    dataset-wide frame index, 0.05 rad per frame, shifted by one radian per joint."""
    joints = []
    first_frame = 0
    for length in episode_lengths:
        frame_ids = np.arange(first_frame, first_frame + length)
        joints.append(joint_amplitude * np.sin(frame_ids[:, None] * 0.05 + np.arange(14)[None, :]).astype(np.float32))
        first_frame += length
    return joints
