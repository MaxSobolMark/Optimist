"""Check the historical MolmoAct2 YAM terminal frames against local LeRobot v3 metadata."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

_TERMINALS_SHA256 = "ab432b124ecd9539564d71c4e0fc21148fab0e26e2417d0aef671d272d18018e"


def verify(root: Path) -> dict[str, int | str]:
    """Check the complete dataset before splitting or filtering it for training."""
    meta = root.expanduser() / "meta"
    path = meta / "episode_terminal_frames.parquet"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _TERMINALS_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected {_TERMINALS_SHA256}, got {digest}.")

    # The loader reads episode IDs from the pandas index stored in the Parquet metadata.
    table = pd.read_parquet(io.BytesIO(raw))
    if table.index.name != "episode_index" or not table.index.equals(pd.RangeIndex(len(table))):
        raise ValueError("Expected an episode_index covering the full dataset in order.")
    lengths = table["num_frames"]
    terminals = table["terminal_frame"]
    invalid = (lengths <= 0) | (terminals < -1) | (terminals >= lengths)
    if invalid.any():
        raise ValueError(f"Out-of-range terminal or invalid frame count for episode {invalid.idxmax()}.")

    info = json.loads((meta / "info.json").read_text())
    if info.get("codebase_version") != "v3.0" or info.get("fps") != 30:
        raise ValueError("Expected a LeRobot v3.0 MolmoAct2 YAM dataset at 30 fps.")
    frames = int(lengths.sum())
    if info.get("total_episodes") != len(table) or info.get("total_frames") != frames:
        raise ValueError(f"Expected {len(table)} episodes and {frames} frames in {meta / 'info.json'}.")

    ends = lengths.cumsum()
    remaining = lengths.to_dict()
    for shard in sorted((meta / "episodes").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(shard) as source:
            rows = source.read(columns=["episode_index", "length", "dataset_from_index", "dataset_to_index"])
        for row in rows.to_pylist():
            episode = row.get("episode_index")
            if type(episode) is not int or episode not in remaining:
                raise ValueError(f"Unknown or duplicate episode_index {episode} in {shard}.")
            length = row.get("length")
            expected = remaining.pop(episode)
            if type(length) is not int or length != expected:
                raise ValueError(f"Episode {episode} has length {length} in {shard}, expected {expected}.")
            end = ends[episode]
            if row.get("dataset_from_index") != end - length or row.get("dataset_to_index") != end:
                raise ValueError(f"Incorrect dataset row range for episode {episode} in {shard}.")
    if remaining:
        raise ValueError(f"Missing {len(remaining)} episodes under {meta / 'episodes'}, including {min(remaining)}.")
    return {
        "episodes": len(table),
        "frames": frames,
        "excluded_episodes": int((terminals == -1).sum()),
        "sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local dataset directory containing meta/")
    args = parser.parse_args()
    try:
        result = verify(args.root)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
