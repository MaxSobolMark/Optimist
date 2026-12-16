"""Builders of tiny AgiBot-Beta dataset trees and exclusion tables, shared by the tests that discover them."""

import json
import pathlib

import pandas as pd


def write_beta_task(
    root: pathlib.Path, task_id: str, episode_indices: list[int], *, data_file_indices: list[int] | None = None
) -> None:
    """A v3 task dir with episode metadata only; episode `i` has `100 + i` frames."""
    episodes_dir = root / task_id / "meta" / "episodes" / "chunk-000"
    episodes_dir.mkdir(parents=True)
    (root / task_id / "meta" / "info.json").write_text(json.dumps({"total_episodes": len(episode_indices)}))
    metadata = pd.DataFrame(
        {
            "episode_index": episode_indices,
            "length": [100 + episode_index for episode_index in episode_indices],
            "data/chunk_index": [0] * len(episode_indices),
            "data/file_index": data_file_indices if data_file_indices is not None else [0] * len(episode_indices),
        }
    )
    metadata.to_parquet(episodes_dir / "file-000.parquet")


def write_exclusion_table(path: pathlib.Path, rows: list[tuple]) -> None:
    pd.DataFrame(rows, columns=["task_dir", "episode_index", "data_file_index", "num_frames"]).to_parquet(path)
