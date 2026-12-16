"""Compare real-format annotation files against sparse LeRobot v2 and v3 metadata."""

import dataclasses
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from optimist_data import argus_step_tables as _tables
from scripts.release import verify_annotations as _verify


def _manifest(package):
    (package / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(package)}\n"
            for path in sorted(package.glob("*/*.npz"))
        )
    )


def _write_rows(package, rows):
    (package / "meta/episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def package(tmp_path):
    for directory in ("steps", "goals", "meta"):
        (tmp_path / directory).mkdir()
    table = _tables.StepTable(
        dataset="fineart",
        repo_ids=("other", "chosen"),
        episode_repo_index=np.array([0, 1, 1]),
        episode_index=np.array([7, 7, 2]),
        episode_num_frames=np.array([90, 80, 80]),
        episode_fps=np.array([15.0, 29.97, 29.97]),
        episode_caption_index=np.array([0, 1, 2]),
        captions=("Different task", "Fold", ""),
        step_episode_row=np.arange(3),
        step_start_frame=np.zeros(3, dtype=int),
        step_end_frame=np.full(3, 20),
        step_texts=("Open the door", "Fold the towel", "Place the plate"),
    )
    table.save(str(tmp_path / "steps/fineart.npz"))
    goals = _tables.StepGoals(
        dataset="fineart",
        step_table_digest=table.digest(),
        kinds=("object",),
        step_goal_offsets=np.array([0, 0, 1, 1]),
        step_relabel_probability=np.array([0, 0.5, 0]),
        goal_kind_index=np.array([0]),
        goal_texts=("Fold the shirt",),
    )
    goals.save(str(tmp_path / "goals/fineart.npz"))
    _manifest(tmp_path)
    (tmp_path / "meta/info.json").write_text(json.dumps({"fps": 29.97}))
    _write_rows(
        tmp_path,
        [
            {"episode_index": 2, "length": 80, "tasks": []},
            {"episode_index": 4, "length": 10, "tasks": ["Exclude"]},
            {"episode_index": 7, "length": 80, "tasks": ["Fold | Initial position"]},
        ],
    )
    return tmp_path


def _verify_repo(package, **kwargs):
    return _verify.verify(package, "fineart", "chosen", str(package), **kwargs)


def test_selects_exact_repository_and_sparse_ids_and_reports_extra_episodes(package):
    result = _verify_repo(package, require_goals=True)
    assert result["matched_episodes"] == 2
    assert result["unlabelled_episodes"] == 1
    assert result["dataset_goals"] == 1
    with pytest.raises(ValueError, match="repository"):
        _verify.verify(package, "fineart", "unknown", str(package))


def test_v3_parquet_across_shards_without_tasks_or_goals(package):
    (package / "meta/episodes.jsonl").unlink()
    (package / "goals/fineart.npz").unlink()
    directory = package / "meta/episodes/chunk-000"
    directory.mkdir(parents=True)
    pq.write_table(pa.table({"episode_index": [2], "length": [80]}), directory / "file-001.parquet")
    pq.write_table(
        pa.table({"episode_index": [7], "length": [80], "tasks": [["Fold"]]}), directory / "file-002.parquet"
    )
    with pytest.raises(FileNotFoundError):
        _verify_repo(package)
    _manifest(package)
    result = _verify_repo(package)
    assert result["matched_episodes"] == 2
    assert result["dataset_goals"] is None
    with pytest.raises(ValueError, match="goals/fineart"):
        _verify_repo(package, require_goals=True)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("episode_index", 2, "duplicate"),
        ("episode_index", 3, "lacks 1 labelled"),
        ("length", 79, "Frame count"),
        ("tasks", ["Different task"], "Episode caption"),
    ],
)
def test_rejects_wrong_identity_or_length_even_when_row_count_matches(package, field, value, message):
    rows = [json.loads(line) for line in (package / "meta/episodes.jsonl").read_text().splitlines()]
    rows[2][field] = value
    _write_rows(package, rows)
    with pytest.raises(ValueError, match=message):
        _verify_repo(package)


def test_checks_clock_separately_from_digest(package):
    path = package / "steps/fineart.npz"
    table = _tables.StepTable.load(str(path))
    changed = dataclasses.replace(table, episode_fps=np.array([15.0, 30.0, 29.97]))
    assert table.digest() == changed.digest()
    changed.save(str(path))
    with pytest.raises(ValueError, match="SHA-256"):
        _verify_repo(package)
    _manifest(package)
    with pytest.raises(ValueError, match="fps"):
        _verify_repo(package)


def test_goal_table_cannot_be_swapped_or_prompt_equivalent_even_with_valid_checksums(package):
    path = package / "goals/fineart.npz"
    goals = _tables.StepGoals.load(str(path))
    dataclasses.replace(goals, step_table_digest="other").save(str(path))
    _manifest(package)
    with pytest.raises(ValueError, match="digest"):
        _verify_repo(package)
    dataclasses.replace(goals, goal_texts=("Fold the towel.",)).save(str(path))
    _manifest(package)
    with pytest.raises(ValueError, match="renders the original prompt"):
        _verify_repo(package)
