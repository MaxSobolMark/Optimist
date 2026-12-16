import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.release import model_package as _package

_SHARD = "params/ocdbt.process_0/d/" + "b" * 32


def _metadata(path: Path, *components: str) -> None:
    tree = {
        component: {"key_metadata": [{"key": key} for key in ("params", "critic", "params", component)]}
        for component in components
    }
    (path / "params").mkdir(parents=True, exist_ok=True)
    (path / "params/_METADATA").write_text(
        json.dumps({"tree_metadata": tree, "use_ocdbt": True, "custom_metadata": "private"})
    )


def _step(path: Path) -> Path:
    def write(relative: str, body: bytes | dict):
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body if isinstance(body, bytes) else json.dumps(body).encode())

    write(
        "_CHECKPOINT_METADATA",
        {
            "item_handlers": {"params": _package._HANDLER, "train_state": "private.training.Handler"},
            "custom_metadata": {"queue": "private"},
            "commit_timestamp_nsecs": 500,
        },
    )
    write("assets/joint/norm_stats.json", {"norm_stats": {"state": {"mean": [1.0]}}})
    _metadata(path, "backbone")
    write("params/manifest.ocdbt", b"index")
    write("params/d/" + "a" * 32, b"merged")
    write("params/ocdbt.process_0/manifest.ocdbt", b"index")
    write(_SHARD, b"weights")
    if path.name == "99999":
        write(
            "assets/expert_proprio_stats.json",
            {
                "norm_stats_path": "gs://private/stats",
                "catalog_id": "private",
                "mean": [0.123],
            },
        )
    else:
        _metadata(path, "backbone", "value_function")
        write("params/array_metadatas/process_0", {"array_metadatas": []})
        write("params/_sharding", {"key": "sharding"})
        for marker in ("commit_success.txt", "params/commit_success.txt", "assets/commit_success.txt"):
            write(marker, b"committed to gs://private/step")
    write("assets/pose_convention.json", {"gripper_pose_convention": "robot_models"})
    write("assets/token_position_convention.json", {"token_position_convention": "pose_times_in_state_cell"})
    for forbidden in ("train_state/manifest.ocdbt", "assets/attestation.json", "params/notes.txt", "events.json"):
        write(forbidden, b"private")
    return path


@pytest.fixture
def inputs(tmp_path: Path) -> dict:
    negative = tmp_path / "uncond_ltx_negative.npy"
    np.save(negative, np.ones((1, 3, 2), dtype=np.float32))
    np.save(negative.with_suffix(".mask.npy"), np.array([True, True, False]))
    return {
        "model": "Optimist-Base",
        "policy": _step(tmp_path / "99999"),
        "negative": negative,
        "output": tmp_path / "package",
    }


@pytest.mark.parametrize("name", ["pose_convention.json", "token_position_convention.json"])
def test_incompatible_or_missing_scorer_marker_prevents_packaging(inputs, tmp_path, name):
    _metadata(inputs["policy"], "backbone", "pdd_heads")
    value = _step(tmp_path / "19999")
    options = {**inputs, "model": "Optimist", "value": value}
    marker = value / "assets" / name
    marker.write_text('{"unexpected": "legacy"}')
    with pytest.raises(ValueError, match="Incompatible convention"):
        _package.pack(**options)
    marker.unlink()
    with pytest.raises(ValueError, match=name):
        _package.pack(**options)
    assert not inputs["output"].exists()


def test_policy_from_the_wrong_family_is_rejected(inputs, tmp_path):
    with pytest.raises(ValueError, match="pdd_heads"):
        _package.pack(**{**inputs, "model": "Optimist", "value": _step(tmp_path / "19999")})
    assert not inputs["output"].exists()


def test_only_inference_assets_are_published(inputs, tmp_path):
    _metadata(inputs["policy"], "backbone", "pdd_heads")
    value = _step(tmp_path / "19999")
    root = inputs["output"]
    manifest = _package.pack(**{**inputs, "model": "Optimist", "value": value})
    assert manifest == _package.verify_package(root)
    assert manifest.model == "Optimist"
    assert manifest.files["policy/99999/" + _SHARD] == hashlib.sha256(b"weights").hexdigest()
    assert "value/19999/params/array_metadatas/process_0" in manifest.files
    assert "value/19999/params/_sharding" in manifest.files
    assert "value/19999/assets/commit_success.txt" in manifest.files
    assert all(b"private" not in path.read_bytes() for path in root.rglob("*") if path.is_file())
    assert b"private" in (value / "commit_success.txt").read_bytes()
    stats = json.loads((root / "policy/99999/assets/expert_proprio_stats.json").read_text())
    assert stats["mean"] == [0.123]
    assert stats["norm_stats_path"] == "assets/joint/norm_stats.json"
    assert "train_state" not in (root / "value/19999/_CHECKPOINT_METADATA").read_text()
    with pytest.raises(FileExistsError):
        _package.pack(**inputs)
    assert _package.verify_package(root) == manifest


def test_base_package_and_hub_snapshot_integrity(inputs, tmp_path):
    root = inputs["output"]
    manifest = _package.pack(**inputs)
    assert not (root / "value").exists()
    repo = tmp_path / "models--example--model"
    snapshot = repo / "snapshots" / ("a" * 40)
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    documents = ("LICENSE", "NOTICE", "LTX-AUP.pdf", "README.md", "figure.png")
    for name in documents:
        (root / name).write_bytes(name.encode())
    assert _package.verify_package(root) == manifest
    assert json.loads((root / "config.json").read_bytes()) == {"type": "optimist"}
    for name in ("manifest.json", "config.json", *manifest.files, *documents):
        data = (root / name).read_bytes()
        blob = blobs / hashlib.sha256(data).hexdigest()
        blob.write_bytes(data)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(blob)
    (snapshot / ".gitattributes").write_text("*.npy filter=lfs")
    assert _package.verify_package(snapshot) == manifest
    shard = snapshot / "policy/99999" / _SHARD
    blob = shard.resolve()
    shared = tmp_path / "blobs" / "ab" / ("ab" * 32)
    shared.parent.mkdir(parents=True)
    blob.rename(shared)
    blob.symlink_to(shared)
    assert _package.verify_package(snapshot) == manifest
    shard.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _package.verify_package(snapshot)


@pytest.mark.parametrize("bad_link", ["direct", "wrong_prefix", "outside", "directory", "wrong_length"])
def test_rejects_noncanonical_shared_blob_links(tmp_path, bad_link):
    repo = tmp_path / "models--example--model"
    snapshot = repo / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    blob = repo / "blobs" / ("b" * 64)
    blob.parent.mkdir()
    shared = tmp_path / ("other" if bad_link == "outside" else "blobs")
    target = (
        shared / ("de" if bad_link == "wrong_prefix" else "ab") / ("ab" * (31 if bad_link == "wrong_length" else 32))
    )
    target.parent.mkdir(parents=True)
    if bad_link == "directory":
        target.mkdir()
    else:
        target.write_bytes(b"outside package")
    blob.symlink_to(target)
    (snapshot / "manifest.json").symlink_to(target if bad_link == "direct" else blob)
    with pytest.raises(ValueError, match=r"Unexpected symlink|Not a regular file"):
        _package.verify_package(snapshot)


@pytest.mark.parametrize(
    "text", ['{"type": "other"}', '{"type": "optimist", "device": "cpu"}', '{"type":"other","type":"optimist"}', "{"]
)
def test_legacy_package_accepts_only_the_optimist_policy_selector(inputs, text):
    root = inputs["output"]
    manifest = _package.pack(**inputs)
    config = root / "config.json"
    config.unlink()
    assert _package.verify_package(root) == manifest
    config.write_text(text)
    with pytest.raises(ValueError, match=r"config\.json|Duplicate JSON key|Expecting property name"):
        _package.verify_package(root)


@pytest.mark.parametrize("extra", ["unexpected", "LICENSE.bak", "policy/99999/NOTICE", "docs/LTX-AUP.pdf"])
def test_supplemental_document_names_are_exact_and_root_only(inputs, extra):
    _package.pack(**inputs)
    root = inputs["output"]
    path = root / extra
    path.parent.mkdir(exist_ok=True)
    path.write_text("private")
    with pytest.raises(ValueError, match="do not match"):
        _package.verify_package(root)


@pytest.mark.parametrize(
    "invalid_name", ["../escape", "/absolute", "LICENSE", "policy/99999/train_state/data", "policy/99999/params/*"]
)
def test_reject_unsafe_inventory_before_download(inputs, invalid_name):
    _package.pack(**inputs)
    path = inputs["output"] / "manifest.json"
    data = json.loads(path.read_text())
    data["files"][invalid_name] = "a" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unexpected"):
        _package.read_manifest(path)


def test_reject_incomplete_or_wrong_model_before_copy(inputs, tmp_path):
    with pytest.raises(ValueError, match="requires"):
        _package.pack(**{**inputs, "model": "Optimist"})
    with pytest.raises(ValueError, match="excludes"):
        _package.pack(**inputs, value=_step(tmp_path / "19999"))
    (inputs["policy"] / _SHARD).unlink()
    with pytest.raises(ValueError, match="Incomplete OCDBT"):
        _package.pack(**inputs)
    assert not inputs["output"].exists()


def test_reject_linked_input_and_bad_mask(inputs):
    shard = inputs["policy"] / _SHARD
    shard.unlink()
    shard.symlink_to(inputs["negative"])
    with pytest.raises(ValueError, match="symlink"):
        _package.pack(**inputs)
    shard.unlink()
    shard.write_bytes(b"weights")
    np.save(inputs["negative"].with_suffix(".mask.npy"), np.ones(4))
    with pytest.raises(ValueError, match="mask"):
        _package.pack(**inputs)
    assert not inputs["output"].exists()


def test_corruption_during_copy_is_not_published(inputs, monkeypatch, tmp_path):
    verify = _package.verify_package

    def corrupt(root: Path):
        (root / "policy/99999" / _SHARD).write_bytes(b"truncated")
        return verify(root)

    monkeypatch.setattr(_package, "verify_package", corrupt)
    before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _package.pack(**inputs)
    assert set(tmp_path.iterdir()) == before
