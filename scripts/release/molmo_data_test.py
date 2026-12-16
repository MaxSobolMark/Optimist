"""Exercise the pinned YAM preparation path with packed LeRobot v3 shards, offline."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import lerobot.common.datasets.lerobot_dataset as _lerobot
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from optimist_data import lerobot_dataset_gcs_utils as _video
from scripts.release import molmo_data as _data


def _parquet(columns):
    stream = io.BytesIO()
    pq.write_table(pa.table(columns), stream)
    return stream.getvalue()


@pytest.fixture
def upstream(monkeypatch):
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_episodes": 3,
        "total_frames": 9,
        "features": {key: {"dtype": "video", "shape": [360, 640, 3]} for key in _data._CAMERAS},
        "data_path": "data/{chunk_index}/{file_index}.parquet",
        "video_path": "videos/{video_key}/{chunk_index}/{file_index}.mp4",
    }
    episodes = {
        "episode_index": [0, 1, 2],
        "length": [3, 4, 2],
        "dataset_from_index": [0, 3, 7],
        "dataset_to_index": [3, 7, 9],
        "data/chunk_index": [0, 0, 1],
        "data/file_index": [0, 0, 0],
    }
    data = {
        "episode_index": [0, 0, 0, 1, 1, 1, 1],
        "frame_index": [0, 1, 2, 0, 1, 2, 3],
        "timestamp": [0, 1 / 30, 2 / 30, 0, 1 / 30, 2 / 30, 3 / 30],
        "task_index": [0] * 7,
    }
    files = {
        "meta/info.json": json.dumps(info).encode(),
        "meta/stats.json": b"{}",
        "meta/tasks.parquet": _parquet({"task_index": [0], "task": ["Pick"]}),
        "meta/tasks_annotated.parquet": b"unchanged",
        "data/0/0.parquet": _parquet(data),
    }
    for key in _data._CAMERAS:
        prefix = f"videos/{key}"
        split = key == "observation.images.top"
        episodes[f"{prefix}/chunk_index"] = [0, 0, 1]
        episodes[f"{prefix}/file_index"] = [0, int(split), 0]
        episodes[f"{prefix}/from_timestamp"] = [0, 0 if split else 3 / 30, 0]
        files[f"{prefix}/0/0.mp4"] = b"av1"
        if split:
            files[f"{prefix}/0/1.mp4"] = b"av1"
    files["meta/episodes/chunk-000/file-000.parquet"] = _parquet(episodes)
    reads, probes = [], []

    def listing(repo, *, path_in_repo, revision, repo_type, token):
        assert repo == "allenai/MolmoAct2-BimanualYAM-Dataset"
        assert revision == "e9f21ae15074330839f2ac25ed4b49d76dfa1f9c"
        assert repo_type == "dataset"
        for name, body in files.items():
            if str(Path(name).parent) == path_in_repo:
                git_id = hashlib.sha1(f"blob {len(body)}\0".encode() + body, usedforsecurity=False).hexdigest()
                lfs = {"oid": hashlib.sha256(body).hexdigest(), "size": len(body), "pointerSize": 133}
                yield _data.RepoFile(path=name, oid=git_id, size=len(body), lfs=None if name.endswith(".json") else lfs)

    def download(url, *, timeout):
        prefix = f"https://huggingface.co/datasets/{_data._REPO}/resolve/{_data._REVISION}/"
        assert url.startswith(prefix)
        name = url.removeprefix(prefix)
        reads.append(name)
        return io.BytesIO(files[name])

    def decoder(path, *, decode_resize_hw):
        def decode(*, indices):
            assert Path(path).read_bytes() == b"av1"
            probes.append((Path(path).parts[-3:], indices))
            return SimpleNamespace(
                data=torch.zeros((len(indices), 3, *decode_resize_hw), dtype=torch.uint8),
                pts_seconds=torch.tensor(indices, dtype=torch.float64) / 30,
            )

        return SimpleNamespace(metadata=SimpleNamespace(average_fps=30), get_frames_at=decode)

    monkeypatch.setattr(_data, "list_repo_tree", listing)
    monkeypatch.setattr(_data.urllib.request, "urlopen", download)
    monkeypatch.setattr(_lerobot, "get_safe_default_codec", lambda: "torchcodec")
    monkeypatch.setattr(_video, "get_video_decoder", decoder)
    return files, reads, probes


def test_preserves_index_and_routes_each_camera_independently(upstream, tmp_path):
    files, reads, probes = upstream
    result = _data.prepare(tmp_path, 2)
    assert result["frames"] == 7
    assert result["bytes"] == sum(map(len, files.values()))
    assert sorted(reads) == sorted(files)
    assert (("observation.images.top", "0", "1.mp4"), [2, 3]) in probes
    assert (("observation.images.left", "0", "0.mp4"), [5, 6]) in probes
    for name, body in files.items():
        assert (tmp_path / "molmo_yam" / name).read_bytes() == body
    reads.clear()
    assert _data.prepare(tmp_path, 2) == result
    assert not reads


def test_budget_and_dry_run_never_fetch_payload(upstream, tmp_path, monkeypatch):
    files, reads, probes = upstream
    plan = _data.prepare(tmp_path, 2, dry_run=True)
    assert plan["bytes"] == sum(map(len, files.values()))
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(_data, "_MAX_BYTES", plan["bytes"] - 1)
    with pytest.raises(ValueError, match="exceeds"):
        _data.prepare(tmp_path, 2)
    assert set(reads) == _data._META
    assert not probes


def test_rejects_missing_shard_before_payload(upstream, tmp_path):
    files, reads, _ = upstream
    del files["videos/observation.images.top/0/1.mp4"]
    with pytest.raises(ValueError, match="Missing pinned"):
        _data.prepare(tmp_path, 2)
    assert set(reads) == _data._META


def test_rejects_existing_conflict_without_overwrite(upstream, tmp_path):
    path = tmp_path / "molmo_yam/videos/observation.images.left/0/0.mp4"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        _data.prepare(tmp_path, 2)
    assert path.read_bytes() == b"bad"


def test_partial_transfer_never_published(tmp_path, monkeypatch):
    monkeypatch.setattr(_data.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"ab"))
    entry = _data.RepoFile(path="clip.mp4", size=3, oid="unused")
    with pytest.raises(ValueError, match="Expected 3 bytes"):
        _data._fetch(tmp_path.resolve(), entry)
    assert not list(tmp_path.iterdir())
