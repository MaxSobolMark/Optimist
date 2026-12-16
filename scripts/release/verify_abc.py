"""Read-only audit of a local or GCS ABC-130k conversion against its original episode index."""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from typing import BinaryIO

from scripts import convert_abc_to_lerobot_tpu_stream as _abc


def _reader(root: str) -> Callable[[str], BinaryIO]:
    if root.startswith("gs://"):
        from google.cloud import storage

        bucket_name, _, prefix = root.removeprefix("gs://").strip("/").partition("/")
        bucket = storage.Client().bucket(bucket_name)

        def remote(path: str) -> BinaryIO:
            return bucket.blob(f"{prefix}/{path}" if prefix else path).open("rb", chunk_size=65536)

        return remote
    directory = Path(root).expanduser()
    return lambda path: (directory / path).open("rb")


def verify(root: str, *, check_sidecars: bool = False, check_parquet: bool = False) -> dict[str, int]:
    """Check all present episodes. Missing source IDs are counted separately from malformed metadata."""
    read = _reader(root)
    with read("meta/episode_index.json") as source:
        index = json.load(source)
    task_ids = _abc.validate_episode_index(index)
    with read("meta/info.json") as source:
        info = json.load(source)
    with read("meta/tasks.jsonl") as tasks, read("meta/episodes.jsonl") as episodes:
        rows = _abc.validate_published_rows(index, task_ids, info, tasks, episodes)

    for i, (length, text) in rows.items():
        ep = index[i]
        task_id = task_ids[ep["task"]]
        if check_sidecars:
            with read(f"meta/episode_sidecars/episode_{i:06d}.json") as source:
                sidecar = json.load(source)
            _abc.validate_sidecar(ep, task_id, sidecar)
            if (sidecar["length"], sidecar["task"]) != (length, text):
                raise ValueError(f"sidecar disagrees with published episode {i}")
        if check_parquet:
            chunk = i // info["chunks_size"]
            with read(f"data/chunk-{chunk:03d}/episode_{i:06d}.parquet") as source:
                _abc.validate_parquet(source, {"episode_index": i, "task_index": task_id, "length": length})
    return {
        "episodes": len(rows),
        "source_ids_absent": len(index) - len(rows),
        "tasks": info["total_tasks"],
        "frames": info["total_frames"],
        "sidecars_checked": len(rows) if check_sidecars else 0,
        "parquets_checked": len(rows) if check_parquet else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="ABC dataset directory containing meta/, or gs://bucket/prefix")
    parser.add_argument("--check-sidecars", action="store_true", help="Check each episode's identity, task and length.")
    parser.add_argument("--check-parquet", action="store_true", help="Read every Parquet schema and row index column.")
    args = parser.parse_args()
    result = verify(args.root, check_sidecars=args.check_sidecars, check_parquet=args.check_parquet)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
