import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from scripts.release import verify_molmo_yam as _verify


def _write_terminals(root: Path, monkeypatch: pytest.MonkeyPatch, last_terminal: int = 4) -> None:
    path = root / "meta/episode_terminal_frames.parquet"
    pd.DataFrame(
        {"terminal_frame": [0, -1, last_terminal], "num_frames": [4, 3, 5]},
        index=pd.RangeIndex(3, name="episode_index"),
    ).to_parquet(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(_verify, "_TERMINALS_SHA256", digest)


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shard_dir = tmp_path / "meta/episodes/chunk-000"
    shard_dir.mkdir(parents=True)
    info = {"codebase_version": "v3.0", "fps": 30, "total_episodes": 3, "total_frames": 12}
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    episodes = pd.DataFrame(
        {
            "episode_index": [0, 1, 2],
            "length": [4, 3, 5],
            "dataset_from_index": [0, 4, 7],
            "dataset_to_index": [4, 7, 12],
        }
    )
    episodes.iloc[[2, 0]].to_parquet(shard_dir / "file-000.parquet", index=False)
    episodes.iloc[[1]].to_parquet(shard_dir / "file-001.parquet", index=False)
    _write_terminals(tmp_path, monkeypatch)
    return tmp_path


def test_cli_joins_shards_by_episode_id(dataset, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["verify_molmo_yam", str(dataset)])
    _verify.main()
    assert json.loads(capsys.readouterr().out) == {
        "episodes": 3,
        "frames": 12,
        "excluded_episodes": 1,
        "sha256": _verify._TERMINALS_SHA256,
    }


def test_rejects_corrupt_terminal_file_before_parsing(dataset):
    (dataset / "meta/episode_terminal_frames.parquet").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _verify.verify(dataset)


@pytest.mark.parametrize("terminal", [-2, 5])
def test_rejects_out_of_range_terminal(dataset, monkeypatch, terminal):
    _write_terminals(dataset, monkeypatch, terminal)
    with pytest.raises(ValueError, match="episode 2"):
        _verify.verify(dataset)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("episode_index", 2, "duplicate episode_index"),
        ("episode_index", 3, "Unknown"),
        ("length", 4, "Episode 1 has length"),
        ("dataset_from_index", 3, "row range"),
        ("dataset_to_index", 8, "row range"),
    ],
)
def test_rejects_mismatched_episode_metadata(dataset, column, value, message):
    path = dataset / "meta/episodes/chunk-000/file-001.parquet"
    rows = pd.read_parquet(path)
    rows[column] = value
    rows.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=message):
        _verify.verify(dataset)


def test_requires_full_episode_coverage_even_for_excluded_episodes(dataset):
    (dataset / "meta/episodes/chunk-000/file-001.parquet").unlink()
    with pytest.raises(ValueError, match="including 1"):
        _verify.verify(dataset)
