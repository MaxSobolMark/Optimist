"""Reading the WorldEngine inter-arm geometry audit's per-episode table.

WorldEngine loads through the molmo_yam loader. When its arms are placed from the audited spacing, the episodes whose
geometry the audit cannot place (those recorded on another robot, and the sessions whose joint zero offsets make
forward kinematics unreliable) are left out of every dataset spec; this module reads the table that says which.
"""

from collections.abc import Sequence
import dataclasses
import io
from typing import Literal

from etils import epath
import numpy as np

import optimist_data.lerobot_rl_dataset as _lerobot_rl_dataset

# The audit's table of every WorldEngine episode, by the numbering of the dataset it is read with: the YAM-only
# `WorldEngine` dataset (`v1`) or the superset `WorldEngine_v2` that also holds episodes of other robots (`v2`).
ArmGeometryTableVersion = Literal["v1", "v2"]
_TABLE_EPISODE_COLUMNS: dict[str, str] = {"v1": "v1_episode_index", "v2": "v2_episode_index"}
# The columns that tell an episode's geometry is unknown: the recorded robot type, and whether the episode's session
# shows a joint zero offset that makes forward kinematics wrong by up to about 7 cm per arm.
_TABLE_ROBOT_TYPE_COLUMN = "source_robot_type"
_TABLE_OFFSET_SUSPECT_COLUMN = "rest_offset_suspect"
_YAM_ROBOT_TYPE = "yam"


def read_unknown_geometry_episodes(
    table_path: str, table_version: ArmGeometryTableVersion, native_episode_indices: Sequence[int]
) -> frozenset[int]:
    """The episodes (native `episode_index`) among `native_episode_indices` that the audit cannot place.

    Those are the episodes whose recorded robot is not a YAM and the sessions flagged for a joint zero offset. The
    table must cover every one of `native_episode_indices`: an episode it does not list has no known geometry, which
    is not the same as a known one.
    """
    # Imported here because configs are imported by processes that never resolve their datasets.
    import pandas as pd

    key_column = _TABLE_EPISODE_COLUMNS[table_version]
    columns = [key_column, _TABLE_ROBOT_TYPE_COLUMN, _TABLE_OFFSET_SUSPECT_COLUMN]
    table = pd.read_parquet(io.BytesIO(epath.Path(table_path).read_bytes()), columns=columns)
    table = table[table[key_column].notna()]
    if table[_TABLE_OFFSET_SUSPECT_COLUMN].isna().any() or table[_TABLE_ROBOT_TYPE_COLUMN].isna().any():
        raise ValueError(f"{table_path} has rows without a robot type or an offset flag.")
    episode_indices = table[key_column].to_numpy().astype(np.int64).tolist()
    if len(set(episode_indices)) != len(episode_indices):
        raise ValueError(f"{table_path} lists an episode more than once in {key_column}.")
    is_other_robot = table[_TABLE_ROBOT_TYPE_COLUMN].ne(_YAM_ROBOT_TYPE)
    has_joint_offset = table[_TABLE_OFFSET_SUSPECT_COLUMN].astype(bool)
    unknown_by_episode = dict(zip(episode_indices, (is_other_robot | has_joint_offset).tolist(), strict=True))
    if unlisted := sorted(set(native_episode_indices) - unknown_by_episode.keys()):
        raise ValueError(
            f"{table_path} does not cover {len(unlisted)} of the dataset's {len(native_episode_indices)} episodes "
            f"through {key_column} (first: {unlisted[:5]}); is it the table of the other WorldEngine dataset?"
        )
    return frozenset(index for index in native_episode_indices if unknown_by_episode[index])


def without_unknown_geometry_episodes(
    spec: _lerobot_rl_dataset.LeRobotDatasetSpec, table_path: str, table_version: ArmGeometryTableVersion
) -> _lerobot_rl_dataset.LeRobotDatasetSpec:
    """`spec` restricted to the episodes (of its split) whose geometry the audit table can place."""
    if spec.root is None:
        raise ValueError(f"{spec.repo_id}: leaving out unknown-geometry episodes needs the dataset's root.")
    native_episode_indices = _lerobot_rl_dataset.read_sorted_episode_indices(spec.root)
    unknown_geometry = read_unknown_geometry_episodes(table_path, table_version, native_episode_indices)
    candidate_ranks = (
        range(len(native_episode_indices)) if spec.keep_episode_indices is None else spec.keep_episode_indices
    )
    kept_ranks = tuple(rank for rank in candidate_ranks if native_episode_indices[rank] not in unknown_geometry)
    if not kept_ranks:
        raise ValueError(f"No episode of {spec.root} remains once those with unknown geometry are left out.")
    return dataclasses.replace(spec, keep_episode_indices=kept_ranks)
