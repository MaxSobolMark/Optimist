"""ABC metadata, sidecar and physical row checks against a sparse local copy."""

import json

import numpy as np
import pytest

from scripts import convert_abc_to_lerobot_tpu_stream as _abc
from scripts.release import verify_abc as _verify


def _write_lines(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def root(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    index = [
        {"episode_index": i, "uuid": str(i), "split": "train", "task": folder}
        for i, folder in enumerate(("alpha", "bravo", "charlie"))
    ]
    (meta / "episode_index.json").write_text(json.dumps(index))
    info = {"total_episodes": 2, "total_frames": 4, "total_tasks": 2, "chunks_size": 1000}
    (meta / "info.json").write_text(json.dumps(info))
    _write_lines(meta / "tasks.jsonl", {"task_index": 2, "task": "Close"}, {"task_index": 0, "task": "Zip"})
    _write_lines(
        meta / "episodes.jsonl",
        {"episode_index": 0, "length": 2, "tasks": ["Zip"]},
        {"episode_index": 2, "length": 2, "tasks": ["Close"]},
    )
    return tmp_path


def test_sparse_ids_follow_folders_and_not_task_row_or_instruction_order(root):
    result = _verify.verify(str(root))
    assert result["episodes"] == 2
    assert result["source_ids_absent"] == 1
    _write_lines(root / "meta/tasks.jsonl", {"task_index": 0, "task": "Close"}, {"task_index": 2, "task": "Zip"})
    with pytest.raises(ValueError, match="folder-derived task index"):
        _verify.verify(str(root))


@pytest.mark.parametrize("second", [0, 3])
def test_duplicate_or_unknown_episode_is_not_a_valid_sparse_copy(root, second):
    _write_lines(
        root / "meta/episodes.jsonl",
        {"episode_index": 0, "length": 2, "tasks": ["Zip"]},
        {"episode_index": second, "length": 2, "tasks": ["Zip"]},
    )
    with pytest.raises(ValueError, match="disagrees with selection"):
        _verify.verify(str(root))


def test_sidecar_check_compares_source_identity_and_published_text(root):
    sidecars = root / "meta/episode_sidecars"
    sidecars.mkdir()
    for i, text in [(0, "Zip"), (2, "Close")]:
        row = {"episode_index": i, "uuid": str(i), "split": "train", "task_index": i, "task": text, "length": 2}
        (sidecars / f"episode_{i:06d}.json").write_text(json.dumps(row))
    assert _verify.verify(str(root), check_sidecars=True)["sidecars_checked"] == 2
    path = sidecars / "episode_000002.json"
    path.write_text(json.dumps(row | {"uuid": "wrong"}))
    with pytest.raises(ValueError, match="episode index"):
        _verify.verify(str(root), check_sidecars=True)
    path.write_text(json.dumps(row | {"task": "Zip"}))
    with pytest.raises(ValueError, match="published episode"):
        _verify.verify(str(root), check_sidecars=True)


def test_physical_check_detects_task_id_drift_even_when_manifests_agree(root):
    pytest.importorskip("pyarrow.parquet")
    chunk = root / "data/chunk-000"
    chunk.mkdir(parents=True)
    arrays = {"timestamps": np.asarray([0, 1], dtype=np.float32)}
    for key in ("state", "action", "velocity", "torque", "ee_pose_state", "ee_pose_action"):
        arrays[key] = np.zeros((2, 32 if "pose" in key else 14), dtype=np.float32)
    for i in (0, 2):
        _abc.write_parquet(arrays, i, i, chunk / f"episode_{i:06d}.parquet")
    assert _verify.verify(str(root), check_parquet=True)["parquets_checked"] == 2
    _abc.write_parquet(arrays, 2, 0, chunk / "episode_000002.parquet")
    with pytest.raises(ValueError, match="invalid parquet task_index"):
        _verify.verify(str(root), check_parquet=True)
