"""Offline installation checks with native manifest, LeRobot metadata and Flora table formats."""

import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import huggingface_hub
from huggingface_hub.hf_api import RepoFile
import numpy as np
import pandas as pd
import pytest

from optimist_data import argus_step_tables as _tables
from scripts.release import ltx_assets
from scripts.release import model_package
from scripts.release import model_package_test
from scripts.release import molmo_data
from scripts.release import molmo_inputs as _inputs
from scripts.release import verify_molmo_yam


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    source = tmp_path / "hub"
    source.mkdir()
    requests = []

    def download(*, repo_id, revision, filename, local_dir, **kwargs):
        if repo_id == "CMU-AIRe/Optimist-Molmo-YAM":
            assert revision == _inputs._LABELS_REVISION
            assert kwargs == {"repo_type": "dataset", "token": False}
        else:
            assert repo_id == "CMU-AIRe/Optimist"
            assert revision == _inputs._MODEL_REVISION
            assert filename in {"manifest.json", *_inputs._LICENSES} or filename.startswith("policy/99999/")
        requests.append(filename)
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((source / filename).read_bytes())
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", lambda *a, **kw: pytest.fail("unexpected model access"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    return source, requests


def test_data_only_installs_paired_labels_and_rechecks_full_metadata(tmp_path, hub, monkeypatch, capsys):
    source, requests = hub
    root = tmp_path / "run"
    meta = root / "molmo_yam/meta"
    shards = meta / "episodes/chunk-000"
    shards.mkdir(parents=True)
    info = {"fps": 30, "codebase_version": "v3.0", "total_episodes": 2, "total_frames": 60}
    (meta / "info.json").write_text(json.dumps(info))
    rows = pd.DataFrame(
        {"episode_index": [0, 1], "length": [30, 30], "dataset_from_index": [0, 30], "dataset_to_index": [30, 60]}
    )
    rows.to_parquet(shards / "file-000.parquet", index=False)
    monkeypatch.setattr(molmo_data, "prepare", lambda directory, episodes: {"episodes": episodes})
    (source / "README.md").write_text("Synthetic")
    terminals = source / "episode_terminal_frames.parquet"
    pd.DataFrame(
        {"terminal_frame": [29, -1], "num_frames": [30, 30]}, index=pd.RangeIndex(2, name="episode_index")
    ).to_parquet(terminals)
    monkeypatch.setattr(verify_molmo_yam, "_TERMINALS_SHA256", _sha(terminals))
    table = _tables.StepTable(
        dataset="molmo_yam",
        repo_ids=("molmo_yam",),
        episode_repo_index=np.array([0]),
        episode_index=np.array([0]),
        episode_num_frames=np.array([30]),
        episode_fps=np.array([30.0]),
        episode_caption_index=np.array([0]),
        captions=("",),
        step_episode_row=np.array([0]),
        step_start_frame=np.array([0]),
        step_end_frame=np.array([20]),
        step_texts=("Lift the cloth.",),
    )
    goals = _tables.StepGoals(
        dataset="molmo_yam",
        step_table_digest=table.digest(),
        kinds=("object",),
        step_goal_offsets=np.array([0, 1]),
        step_relabel_probability=np.array([0.5]),
        goal_kind_index=np.array([0]),
        goal_texts=("Lift the cup.",),
    )
    for directory, obj in (("steps", table), ("goals", goals)):
        (source / directory).mkdir()
        obj.save(str(source / directory / "molmo_yam.npz"))
    manifest = source / "SHA256SUMS"
    manifest.write_text("".join(f"{_sha(p)}  {p.relative_to(source)}\n" for p in source.rglob("*") if p.is_file()))
    monkeypatch.setattr(_inputs, "_LABELS_SHA256", _sha(manifest))
    monkeypatch.setattr(sys, "argv", ["molmo_inputs", "--root", str(root), "--episodes", "1", "--data-only"])
    _inputs.main()
    result = json.loads(capsys.readouterr().out)
    assert result["data"]["episodes"] == 1
    assert result["labels"]["matched_episodes"] == 1
    assert result["labels"]["dataset_goals"] == 1
    assert result["terminals"]["excluded_episodes"] == 1
    assert not (root / "model").exists()
    requests.clear()
    _inputs.main()
    assert not requests
    rows["tasks"] = [["Wrong task"], [""]]
    rows.to_parquet(shards / "file-000.parquet", index=False)
    with pytest.raises(ValueError, match="caption differs"):
        _inputs.main()
    (meta / terminals.name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _inputs.main()
    assert (root / "labels" / terminals.name).read_bytes() == terminals.read_bytes()
    assert (meta / terminals.name).read_bytes() == b"changed"


@pytest.fixture
def manifest(tmp_path, hub, monkeypatch):
    source, _ = hub
    policy = model_package_test._step(tmp_path / "99999")
    model_package_test._metadata(policy, "backbone", "pdd_heads")
    negative = tmp_path / "uncond_ltx_negative.npy"
    np.save(negative, np.ones((1, 3, 2), dtype=np.float32))
    np.save(negative.with_suffix(".mask.npy"), np.array([True, True, False]))
    package = tmp_path / "package"
    manifest = model_package.pack(
        model="Optimist",
        policy=policy,
        value=model_package_test._step(tmp_path / "19999"),
        negative=negative,
        output=package,
    )
    for file in package.iterdir():
        file.rename(source / file.name)
    monkeypatch.setattr(_inputs, "_MANIFEST_SHA256", _sha(source / "manifest.json"))
    return manifest


def test_models_only_selects_the_policy_and_keeps_ltx_dependencies_under_root(tmp_path, hub, manifest, monkeypatch):
    source, requests = hub
    root = tmp_path / "run"
    licenses = []
    for name in _inputs._LICENSES:
        content = name.encode()
        (source / name).write_bytes(content)
        oid = hashlib.sha1(f"blob {len(content)}\0".encode() + content, usedforsecurity=False).hexdigest()
        licenses.append(RepoFile(path=name, size=len(content), oid=oid))

    def metadata(repo, *, paths, revision):
        assert repo == "CMU-AIRe/Optimist"
        assert revision == _inputs._MODEL_REVISION
        assert set(paths) == {entry.path for entry in licenses}
        return licenses

    def convert(cache, snapshot, *, cache_dir):
        assert snapshot is None
        assert Path(cache_dir).is_relative_to(root)
        assets = cache / "ltx-pinned"
        assets.mkdir(parents=True, exist_ok=True)
        return assets

    monkeypatch.setattr(huggingface_hub, "get_paths_info", metadata)
    monkeypatch.setattr(ltx_assets, "prepare_ltx", convert)
    monkeypatch.setattr(molmo_data, "prepare", lambda *a, **kw: pytest.fail("unexpected data access"))
    monkeypatch.setattr(sys, "argv", ["molmo_inputs", "--root", str(root), "--models-only"])
    _inputs.main()
    policy_files = {name for name in manifest.files if name.startswith("policy/")}
    assert set(requests) == {"manifest.json", *_inputs._LICENSES, *policy_files}
    assert not (root / "model/value").exists()
    assert (root / "ltx").resolve(strict=True) == root / "ltx-cache/ltx-pinned"
    requests.clear()
    _inputs.main()
    assert not requests
    (root / "ltx").unlink()
    (root / "ltx").symlink_to(tmp_path)
    with pytest.raises(ValueError, match=r"Expected .* to point"):
        _inputs.main()
    shard = root / "model" / next(name for name in policy_files if "/d/" in name)
    shard.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _inputs.main()
    assert shard.read_bytes() == b"wrong"


def test_bad_download_does_not_publish_or_follow_an_existing_symlink(tmp_path, hub):
    source, _ = hub
    root = tmp_path / "labels"
    (source / "SHA256SUMS").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _inputs._install(
            root,
            "SHA256SUMS",
            "0" * 64,
            repo_id="CMU-AIRe/Optimist-Molmo-YAM",
            repo_type="dataset",
            revision=_inputs._LABELS_REVISION,
            token=False,
        )
    assert not (root / "SHA256SUMS").exists()
    (root / "steps").symlink_to(source)
    with pytest.raises(ValueError, match="without symlinks"):
        _inputs._install(root, "steps/new", "0" * 64)
    assert not (source / "new").exists()


_ASSETS = "gs://staging/example/assets"
_PARAMS = "example/assets/policy/99999/params/"
_COMMIT = _PARAMS + "commit_success.txt"


@pytest.fixture
def staged(hub, manifest, monkeypatch):
    from google.cloud import storage

    source, _ = hub
    objects = {
        "example/assets/" + name: (n, (source / name).read_bytes())
        for n, name in enumerate(["manifest.json", *manifest.files], start=1)
        if name == "manifest.json" or name.startswith("policy/")
    }
    reads = []

    class Blob:
        def __init__(self, name, generation=None):
            self.name = name
            self.generation = generation

        def download_as_bytes(self, *, if_generation_match, raw_download):
            generation, payload = objects[self.name]
            assert self.generation == generation == if_generation_match
            assert raw_download
            return payload

        def open(self, mode, *, chunk_size, **kwargs):
            assert mode == "rb"
            reads.append(self.name)
            return io.BytesIO(self.download_as_bytes(**kwargs))

        def upload_from_string(self, content, *, content_type, if_generation_match):
            assert self.name == _COMMIT
            assert if_generation_match == 0
            assert self.name not in objects
            self.generation = 500
            objects[self.name] = (self.generation, content)

    def listing(*, prefix):
        assert prefix == "example/assets/"
        return [SimpleNamespace(name=name, generation=gen, size=len(data)) for name, (gen, data) in objects.items()]

    bucket = SimpleNamespace(list_blobs=listing, blob=Blob)
    monkeypatch.setattr(storage, "Client", lambda: SimpleNamespace(bucket=lambda name: bucket))
    monkeypatch.setattr(sys, "argv", ["molmo_inputs", "--finalize-model", _ASSETS + "/"])
    return objects, reads, bucket


def test_gcs_commit_rechecks_all_parameters_even_with_a_marker(staged, capsys):
    objects, reads, _ = staged
    params = {name for name in objects if name.startswith(_PARAMS)}
    for first in (True, False):
        reads.clear()
        _inputs.main()
        report = json.loads(capsys.readouterr().out)
        assert report["created"] is first
        assert report["verified_bytes"] == sum(len(objects[name][1]) for name in params)
        assert set(reads) == params
        assert objects[_COMMIT][1] == f"Checkpoint commit was successful to {_ASSETS}/policy/99999/params".encode()
    objects[_PARAMS + "_METADATA"] = (600, b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _inputs.main()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("example/assets/manifest.json", "SHA-256 mismatch"),
        (_PARAMS + "manifest.ocdbt", "SHA-256 mismatch"),
        (_PARAMS + "extra", "inventory differs"),
        (_COMMIT, "Unexpected completion marker"),
    ],
)
def test_gcs_never_replaces_conflicting_objects(staged, name, expected):
    objects, _, _ = staged
    objects[name] = (700, b"untrusted")
    before = objects.copy()
    with pytest.raises(ValueError, match=expected):
        _inputs.main()
    assert objects == before


def test_gcs_rejects_missing_parameter_and_generation_changes_before_commit(staged):
    objects, reads, bucket = staged
    name = _PARAMS + "manifest.ocdbt"
    generation, data = objects.pop(name)
    with pytest.raises(ValueError, match="inventory differs"):
        _inputs.main()
    assert not reads
    objects[name] = (generation, data)
    original = bucket.list_blobs

    def relist(*, prefix):
        if reads:
            objects[name] = (generation + 1, data)
        return original(prefix=prefix)

    bucket.list_blobs = relist
    with pytest.raises(ValueError, match="changed during verification"):
        _inputs.main()
    assert _COMMIT not in objects
