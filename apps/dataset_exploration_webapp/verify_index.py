"""Verify source/episode completeness and compare sampled training frames with the index.

Each sampled frame's training prompt must be an active indexed annotation and, when the index holds
MC targets, the sample's target must equal the indexed value.
"""

import argparse
import dataclasses
import gc
import json
import pathlib
import sqlite3
import zlib

from etils import epath
import numpy as np

from apps.dataset_exploration_webapp.index import add_config_arguments
from apps.dataset_exploration_webapp.index import dataset_kinds
from apps.dataset_exploration_webapp.index import load_config


def main() -> None:
    from optimist_data import lerobot_loader as _lerobot_loader
    from optimist_data.lerobot_rl_dataset import read_sorted_episode_indices

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=pathlib.Path, required=True)
    parser.add_argument("--report", type=pathlib.Path, required=True)
    add_config_arguments(parser)
    parser.add_argument("--datasets", nargs="+", help="Dataset kinds to verify; all of the config's by default.")
    args = parser.parse_args()
    config = load_config(args.config)
    kinds = dataset_kinds(config.data)
    selected = kinds if args.datasets is None else tuple(args.datasets)
    if set(selected) - set(kinds):
        raise ValueError(f"{args.config} has no datasets {sorted(set(selected) - set(kinds))}")
    resolved = config.data.create(config.assets_dirs, config.model, load_norm_stats=False)
    report = []
    with sqlite3.connect(f"file:{args.database}?mode=ro", uri=True) as connection:
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        for kind, data_config in zip(kinds, resolved.lerobot_sub_data_configs, strict=True):
            if kind not in selected:
                continue
            source_rows = connection.execute("SELECT name,status FROM sources WHERE dataset=?", (kind,)).fetchall()
            expected_names = {spec.name for spec in data_config.lerobot_datasets}
            if not expected_names or {row[0] for row in source_rows} != expected_names:
                raise ValueError(f"{kind}: source census differs from the resolved training configuration")
            if any(row[1] != "complete" for row in source_rows):
                raise ValueError(f"{kind}: not all sources are complete")
            for spec in data_config.lerobot_datasets:
                field_ids = read_sorted_episode_indices(spec.root)
                positions = range(len(field_ids)) if spec.keep_episode_indices is None else spec.keep_episode_indices
                if data_config.max_num_demos is not None:
                    positions = [position for position in positions if position < data_config.max_num_demos]
                expected_ids = {int(field_ids[position]) for position in positions}
                actual_ids = {
                    row[0]
                    for row in connection.execute(
                        "SELECT episode FROM episodes WHERE dataset=? AND source=?", (kind, spec.name)
                    )
                }
                if actual_ids != expected_ids:
                    raise ValueError(f"{kind}/{spec.name}: episode census mismatch")
            sample = connection.execute(
                "SELECT source,episode,payload FROM episodes WHERE dataset=? AND eligible>0 ORDER BY id LIMIT 1",
                (kind,),
            ).fetchone()
            if sample is None:
                raise ValueError(f"{kind}: no eligible training samples")
            spec = next(spec for spec in data_config.lerobot_datasets if spec.name == sample[0])
            single = dataclasses.replace(data_config, lerobot_datasets=(dataclasses.replace(spec, weight=1.0),))
            dataset = _lerobot_loader.create_lerobot_rl_dataset(
                single, config.model.action_horizon, include_images=False
            )
            field_ids = read_sorted_episode_indices(spec.root)
            position = list(field_ids).index(sample[1])
            start, end = map(int, dataset.episode_boundaries[0][position])
            frame_indices = dataset.global_index[:, 1]
            low, high = np.searchsorted(frame_indices, np.asarray([start, end], dtype=frame_indices.dtype))
            selected = frame_indices[low:high]
            payload = json.loads(zlib.decompress(sample[2]))
            checks = []
            for offset in sorted({0, len(selected) // 2, len(selected) - 1}):
                frame_index = int(selected[offset])
                training_sample = dataset.assemble_frame_at(0, frame_index, trajectory_mode=True)
                prompt = str(training_sample["prompt"])
                lane = next(lane for lane in payload["lanes"] if lane["prompt"] == prompt)
                local_frame = frame_index - start
                if not any(segment["start"] <= local_frame < segment["end"] for segment in lane["segments"]):
                    raise ValueError(f"{kind}: training prompt {prompt!r} is inactive at frame {local_frame}")
                check = {"frame": local_frame, "prompt": prompt}
                if lane["values"] is not None:
                    check["mc_return"] = lane["values"][local_frame]
                    np.testing.assert_allclose(check["mc_return"], training_sample["mc_return"], rtol=1e-6, atol=1e-7)
                checks.append(check)
            videos = [
                {"label": video["label"], "available": epath.Path(video["path"]).is_file()}
                for video in payload["videos"]
            ]
            if not videos or not any(video["available"] for video in videos):
                raise ValueError(f"{kind}: sampled episode has no available video")
            counts = connection.execute(
                "SELECT COUNT(*),SUM(frames),SUM(eligible) FROM episodes WHERE dataset=?", (kind,)
            ).fetchone()
            report.append(
                {
                    "dataset": kind,
                    "sources": len(expected_names),
                    "episodes": counts[0],
                    "frames": counts[1],
                    "eligible": counts[2],
                    "sample_episode": sample[1],
                    "training_sample_checks": checks,
                    "sample_videos": videos,
                }
            )
            print(json.dumps(report[-1]), flush=True)
            del dataset
            gc.collect()
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "VERIFIED: source/episode IDs and training-sample prompts (and MC targets, where indexed) match for "
        + ", ".join(selected),
        flush=True,
    )


if __name__ == "__main__":
    main()
