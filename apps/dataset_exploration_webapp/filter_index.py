"""Materialize a training-eligible-only view of an audited episode index."""

import argparse
import json
import pathlib
import sqlite3
import zlib

import numpy as np

from apps.dataset_exploration_webapp.index import connect
from apps.dataset_exploration_webapp.index import intervals
from apps.dataset_exploration_webapp.index import store_episode

VISIBILITY = "training-eligible-only"


def filter_episode(payload: dict) -> dict | None:
    """Restrict an episode payload to its eligible frames and allowed lanes, renumbering frames contiguously.

    Returns None when no frame is eligible. Lane values, when present, are subsampled to the kept frames. The result
    records the unfiltered frame count as `source_frames` and the eligible [start, end) runs, in unfiltered frames, as
    `source_intervals`.
    """
    if payload["eligible"] == 0:
        return None
    eligible = np.zeros(payload["frames"], dtype=bool)
    for start, end in payload["eligible_intervals"]:
        eligible[start:end] = True
    if int(eligible.sum()) != payload["eligible"]:
        raise ValueError("Eligible intervals disagree with the episode sample count")
    kept = np.flatnonzero(eligible)
    offsets = np.concatenate(([0], np.cumsum(eligible)))
    covered = np.zeros(len(kept), dtype=bool)
    lanes = []
    for lane in payload["lanes"]:
        if not lane["allowed"]:
            continue
        present = np.zeros(payload["frames"], dtype=bool)
        for segment in lane["segments"]:
            present[segment["start"] : segment["end"]] = True
        spans = intervals(present & eligible)
        if spans:
            covered |= present[kept]
            lanes.append(
                {
                    "prompt": lane["prompt"],
                    "allowed": True,
                    "segments": [
                        {"start": int(offsets[start]), "end": int(offsets[end]), "eligible": end - start}
                        for start, end in spans
                    ],
                    "values": None if lane["values"] is None else [lane["values"][i] for i in kept],
                }
            )
    if not covered.all():
        raise ValueError("An eligible training frame has no allowed annotation")
    return {
        **payload,
        "source_frames": payload["frames"],
        "source_intervals": payload["eligible_intervals"],
        "frames": len(kept),
        "eligible_intervals": [(0, len(kept))],
        "lanes": lanes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--database", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.database.exists():
        raise ValueError("Use a new output database path")
    with sqlite3.connect(f"file:{args.source}?mode=ro", uri=True) as source, connect(args.database) as target:
        if source.execute("SELECT COUNT(*) FROM sources WHERE status!='complete'").fetchone()[0]:
            raise ValueError("The source index must be complete")
        if source.execute("SELECT value FROM metadata WHERE key='visibility'").fetchone():
            raise ValueError("The source must be the original, unprojected index")
        target.executemany("INSERT INTO metadata VALUES (?,?)", source.execute("SELECT * FROM metadata"))
        target.executemany(
            "INSERT INTO sources VALUES (?,?,'running',NULL)", source.execute("SELECT dataset,name FROM sources")
        )
        target.executemany("INSERT INTO catalog VALUES (?,?,?,?,?,?)", source.execute("SELECT * FROM catalog"))
        target.executemany(
            "INSERT INTO source_totals VALUES (?,?,?,?,?,?)", source.execute("SELECT * FROM source_totals")
        )
        target.commit()
        for rank, (kind, name, blob) in enumerate(
            source.execute("SELECT dataset,source,payload FROM episodes ORDER BY id"), start=1
        ):
            payload = filter_episode(json.loads(zlib.decompress(blob)))
            if payload is not None:
                store_episode(target, kind, name, payload)
            if rank % 1000 == 0:
                target.commit()
                print(f"FILTERED {rank} source episodes", flush=True)
        target.commit()
        for kind, count in source.execute("SELECT dataset,SUM(eligible) FROM episodes GROUP BY dataset"):
            actual = target.execute("SELECT COALESCE(SUM(frames),0) FROM episodes WHERE dataset=?", (kind,)).fetchone()[
                0
            ]
            if actual != count:
                raise ValueError(f"{kind}: retained frame count differs from training eligibility")
        if target.execute("SELECT COUNT(*) FROM segments WHERE allowed!=1 OR eligible!=end-start").fetchone()[0]:
            raise ValueError("Filtered index contains excluded segment frames")
        target.execute("DELETE FROM sources WHERE (dataset,name) NOT IN (SELECT dataset,source FROM episodes)")
        target.execute("UPDATE sources SET status='complete'")
        target.execute("INSERT INTO metadata VALUES ('visibility',?)", (VISIBILITY,))
        target.commit()
        if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Filtered index failed integrity check")
        if target.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
            raise ValueError("Filtered index checkpoint is busy")
        print(
            target.execute("SELECT dataset,COUNT(*),SUM(frames) FROM episodes GROUP BY dataset").fetchall(), flush=True
        )
        print("VERIFIED: only eligible frames, allowed annotations, and nonempty episodes remain", flush=True)


if __name__ == "__main__":
    main()
