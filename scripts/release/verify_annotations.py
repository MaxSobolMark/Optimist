"""Check a Flora annotation package against one converted LeRobot repository without reading the videos."""

import argparse
from collections.abc import Iterator
import hashlib
import io
import json
from pathlib import Path

import etils.epath as epath
import numpy as np
import pyarrow.parquet as pq

from optimist_core import prompt_style as _prompt_style
from optimist_data import argus_step_tables as _tables


def _episodes(meta: epath.Path) -> Iterator[dict]:
    """Read the columns used by the Flora builder, retaining duplicate rows so we can reject them."""
    lines = meta / "episodes.jsonl"
    if lines.exists():
        with lines.open("r") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)
        return
    shards = sorted((meta / "episodes").glob("chunk-*/file-*.parquet"))
    if not shards:
        raise ValueError(f"No LeRobot episode metadata in {meta}")
    for shard in shards:
        # epath's GCS file object does not implement PyArrow's random-access interface.
        with pq.ParquetFile(io.BytesIO(shard.read_bytes())) as table:
            columns = ["episode_index", "length"]
            if "tasks" in table.schema_arrow.names:
                columns.append("tasks")
            yield from table.read(columns=columns).to_pylist()


def _check_files(package: Path, dataset: str, *, require_goals: bool) -> bool:
    """Check only the selected files, so users can download a subset with the original manifest."""
    checksums = {}
    for line in (package / "SHA256SUMS").read_text().splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not name or name in checksums:
            raise ValueError("Malformed or duplicate entry in SHA256SUMS")
        checksums[name] = digest
    steps, goals = f"steps/{dataset}.npz", f"goals/{dataset}.npz"
    has_goals = goals in checksums
    if not has_goals and (require_goals or (package / goals).exists()):
        raise ValueError(f"Missing checksum for {goals} in SHA256SUMS")
    for name in [steps, goals] if has_goals else [steps]:
        if name not in checksums:
            raise ValueError(f"Missing checksum for {name} in SHA256SUMS")
        with (package / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksums[name]:
                raise ValueError(f"SHA-256 mismatch for {name}")
    return has_goals


def _verify_goals(table: _tables.StepTable, goals: _tables.StepGoals, digest: str) -> None:
    if goals.dataset != table.dataset or goals.num_steps != table.num_steps or goals.step_table_digest != digest:
        raise ValueError("The goals do not match the step table dataset, step count or digest")
    if not np.isfinite(goals.step_relabel_probability).all():
        raise ValueError("Non-finite relabel probability")
    for i in np.flatnonzero(np.diff(goals.step_goal_offsets)):
        original = _prompt_style.now_next_prompt(table.step_texts[i].strip(), None)
        start, end = goals.step_goal_offsets[i : i + 2]
        for goal in goals.goal_texts[start:end]:
            if _prompt_style.now_next_prompt(goal.strip(), None) == original:
                raise ValueError(f"Alternative goal renders the original prompt at step {i}")


def verify(package: Path, dataset: str, repo_id: str, root: str, *, require_goals: bool = False) -> dict:
    """Require every labelled episode of repo_id. Converted episodes without labels are counted separately."""
    if dataset not in _tables.DATASET_NAMES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    has_goals = _check_files(package, dataset, require_goals=require_goals)
    table = _tables.StepTable.load(str(package / "steps" / f"{dataset}.npz"))
    if table.dataset != dataset or table.repo_ids.count(repo_id) != 1:
        raise ValueError(f"Expected exactly one repository {repo_id!r} in the {dataset} table")
    rows = np.flatnonzero(table.episode_repo_index == table.repo_ids.index(repo_id))
    labelled = {int(table.episode_index[row]): row for row in rows}
    if not labelled or len(labelled) != len(rows):
        raise ValueError(f"Missing or duplicate labelled episode IDs for {repo_id}")
    digest = table.digest()
    goal_count = None
    if has_goals:
        goals = _tables.StepGoals.load(str(package / "goals" / f"{dataset}.npz"))
        _verify_goals(table, goals, digest)
        goal_count = len(goals.goal_texts)

    meta = epath.Path(root) / "meta"
    info = json.loads((meta / "info.json").read_text())
    if "repo_id" in info and info["repo_id"] != repo_id:
        raise ValueError(f"Converted repository ID differs from {repo_id!r}")
    # The step files store the declared frame rate at float32 precision, even for non-integral rates.
    fps = np.float32(info["fps"])
    if not np.isfinite(fps) or fps <= 0 or not np.all(table.episode_fps[rows] == fps):
        raise ValueError(f"Declared fps for {repo_id} differs from the step table or is invalid")
    seen = set()
    for episode in _episodes(meta):
        index = episode["episode_index"]
        if not isinstance(index, int) or index < 0 or index in seen:
            raise ValueError(f"Invalid or duplicate episode index {index} in {repo_id}")
        seen.add(index)
        if index in labelled:
            row = labelled[index]
            if episode["length"] != table.episode_num_frames[row]:
                raise ValueError(f"Frame count differs for {repo_id} episode {index}")
            # Match build_flora_step_tables.repository_episodes, including repositories without task strings.
            caption = episode["tasks"][0].partition(" | ")[0] if episode.get("tasks") else ""
            if caption != table.captions[table.episode_caption_index[row]]:
                raise ValueError(f"Episode caption differs for {repo_id} episode {index}")
    if missing := labelled.keys() - seen:
        raise ValueError(f"{repo_id} lacks {len(missing)} labelled episodes, including {min(missing)}")
    return {
        "dataset": dataset,
        "repo_id": repo_id,
        "matched_episodes": len(labelled),
        "unlabelled_episodes": len(seen) - len(labelled),
        "declared_fps": float(fps),
        "step_table_digest": digest,
        "dataset_goals": goal_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Local directory containing SHA256SUMS, steps/ and any goals/")
    parser.add_argument("dataset", choices=_tables.DATASET_NAMES)
    parser.add_argument("repo_id", help="Exact repository ID used by the training loader")
    parser.add_argument("root", help="Converted repository containing meta/ (local path or gs:// URI)")
    parser.add_argument("--require-goals", action="store_true", help="Require a paired goal table for IQL")
    print(json.dumps(verify(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
