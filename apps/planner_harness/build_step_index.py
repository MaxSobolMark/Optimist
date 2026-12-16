"""Build the planner's FLORA step index (flora.sqlite) from the FLORA v2 step-table shards.

Each shard is one dataset's `<dataset>.npz` with its steps as UTF-8 bytes plus offsets (`step_texts_utf8`,
`step_texts_offsets`) and its episode captions (`captions`). Every distinct step and caption goes into one FTS5 table
with its dataset and frequency; exact duplicates within a dataset share a row.

    python -m apps.planner_harness.build_step_index SHARD_DIR OUT_DIR
"""

import argparse
import collections
import itertools
import json
import os
import pathlib
import sqlite3
import tempfile

import numpy as np


def build(shard_dir: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    shards = sorted(shard_dir.glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"No step-table shards (*.npz) in {shard_dir}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        path = pathlib.Path(work) / "flora.sqlite"
        db = sqlite3.connect(path)
        db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(text, dataset UNINDEXED, kind UNINDEXED, n UNINDEXED, "
            "tokenize='porter unicode61')"
        )
        stats = {}
        for shard in shards:
            with np.load(shard, allow_pickle=False) as data:
                if str(data["dataset"]) != shard.stem or int(data["format_version"]) != 1:
                    raise ValueError(f"{shard} is not a format-1 step table of dataset {shard.stem}.")
                blob = data["step_texts_utf8"].tobytes()
                offsets = data["step_texts_offsets"].tolist()
                if offsets[0] != 0 or offsets[-1] != len(blob):
                    raise ValueError(f"{shard}: step offsets do not cover the text blob.")
                steps = collections.Counter(blob[a:b] for a, b in itertools.pairwise(offsets))
                db.executemany(
                    "INSERT INTO docs VALUES(?,?,?,?)", ((s.decode(), shard.stem, "step", n) for s, n in steps.items())
                )
                captions = collections.Counter(str(s) for s in data["captions"])
                db.executemany(
                    "INSERT INTO docs VALUES(?,?,?,?)", ((s, shard.stem, "caption", n) for s, n in captions.items())
                )
                stats[shard.stem] = {"steps": len(offsets) - 1, "unique_steps": len(steps), "captions": len(captions)}
                print(shard.stem, stats[shard.stem], flush=True)
        db.execute("INSERT INTO docs(docs) VALUES('optimize')")
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO metadata VALUES('manifest', ?)", (json.dumps(stats),))
        db.commit()
        db.close()
        os.replace(path, out_dir / "flora.sqlite")
    return out_dir / "flora.sqlite"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shard_dir", type=pathlib.Path)
    parser.add_argument("out_dir", type=pathlib.Path)
    args = parser.parse_args()
    print(f"Wrote {build(args.shard_dir, args.out_dir)}")


if __name__ == "__main__":
    main()
