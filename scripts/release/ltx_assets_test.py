"""Exercise the serving asset layout with tiny local tensors and no network access."""

import hashlib
import json
from pathlib import Path

import huggingface_hub
import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from scripts import convert_ltx25_backbone as _converter
from scripts.release import ltx_assets as _assets


@pytest.fixture
def snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = tmp_path / "snapshot"
    for name in (*_converter._VAE_FILES, *_assets._ENCODER_FILES):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
    (source / "connectors/config.json").write_text('{"video_hidden_dim":2}')
    (source / "text_encoder/config.json").write_text('{"text_config":{"hidden_size":2,"num_hidden_layers":1}}')
    (source / "text_encoder/model.safetensors").write_bytes(b"unrelated weights")
    (source / "vae/diffusion_pytorch_model.safetensors.index.json").write_bytes(b"stale index")
    save_file(
        {
            "video_text_proj_in.weight": torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
            "video_text_proj_in.bias": torch.tensor([1.25, -2.5], dtype=torch.bfloat16),
        },
        source / _assets._CONNECTOR,
    )

    def digest(name: str) -> str:
        return hashlib.sha256((source / name).read_bytes()).hexdigest()

    monkeypatch.setattr(_converter, "_VAE_FILES", {name: digest(name) for name in _converter._VAE_FILES})
    monkeypatch.setattr(_assets, "_ENCODER_FILES", {name: digest(name) for name in _assets._ENCODER_FILES})
    monkeypatch.setattr(_assets, "_CONNECTOR_SHA256", digest(_assets._CONNECTOR))

    def convert(inputs, output, revision, *, vae_only):
        assert vae_only
        assert revision == _converter._REVISION
        assert not (inputs / "vae/diffusion_pytorch_model.safetensors.index.json").exists()
        (output / "vae_params").mkdir(parents=True)
        (output / "vae_params/parameters").write_bytes(b"weights")
        (output / "metadata.json").write_text(json.dumps({"source": {"revision": revision}}))

    monkeypatch.setattr(_assets, "_convert", convert)
    return source


@pytest.mark.parametrize("offline", [True, False])
def test_serving_cache_selects_pinned_files_and_reuses_projection(tmp_path, snapshot, monkeypatch, offline):
    requests = []

    def download(repo, filename, revision):
        assert not offline
        assert (repo, revision) == (_converter._REPOSITORY, _converter._REVISION)
        requests.append(filename)
        return str(snapshot / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    cache = tmp_path / "cache"
    root = _assets.prepare_ltx(cache, snapshot if offline else None)
    expected = {*_converter._VAE_FILES, *_assets._ENCODER_FILES, _assets._CONNECTOR}
    assert sorted(requests) == ([] if offline else sorted(expected))
    encoder = root / "ltx25_text_encoder"
    assert not (encoder / "text_encoder/model.safetensors").exists()
    for name in _assets._ENCODER_FILES:
        assert (encoder / name).samefile(snapshot / name)
    with np.load(root / "text_projection.npz") as projection:
        assert projection["kernel"].dtype == projection["bias"].dtype == np.float32
        np.testing.assert_array_equal(projection["kernel"], [[0, 4], [1, 5], [2, 6], [3, 7]])
        np.testing.assert_array_equal(projection["bias"], [1.25, -2.5])
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: pytest.fail("download on cache hit"))
    monkeypatch.setattr(_assets, "_convert", lambda *a, **kw: pytest.fail("conversion on cache hit"))
    assert _assets.prepare_ltx(cache, None) == root


@pytest.mark.parametrize("name", [_assets._CONNECTOR, "tokenizer/tokenizer.json", "vae/config.json"])
def test_rejects_wrong_snapshot_and_retries_in_same_cache(tmp_path, snapshot, name):
    path = snapshot / name
    original = path.read_bytes()
    path.write_bytes(b"wrong revision")
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _assets.prepare_ltx(cache, snapshot)
    path.write_bytes(original)
    root = _assets.prepare_ltx(cache, snapshot)
    assert (root / "ltx25_backbone/metadata.json").is_file()


def test_broken_links_and_changed_vae_are_rejected_without_overwriting(tmp_path, snapshot):
    cache = tmp_path / "cache"
    root = _assets.prepare_ltx(cache, snapshot)
    tokenizer = snapshot / "tokenizer/tokenizer.json"
    tokenizer.unlink()
    with pytest.raises(FileNotFoundError, match=r"tokenizer\.json"):
        _assets.prepare_ltx(cache, None)
    tokenizer.write_bytes(b"{}")
    params = root / "ltx25_backbone/vae_params/parameters"
    params.write_bytes(b"changed")
    with pytest.raises(ValueError, match="modified"):
        _assets.prepare_ltx(cache, snapshot)
    assert params.read_bytes() == b"changed"


def test_failed_conversion_never_exposes_partial_outputs(tmp_path, snapshot, monkeypatch):
    cache = tmp_path / "cache"

    def interrupted(inputs, output, revision, *, vae_only):
        output.mkdir()
        (output / "partial").write_bytes(b"incomplete")
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(_assets, "_convert", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            _assets.prepare_ltx(cache, snapshot)
    root = _assets.prepare_ltx(cache, snapshot)
    assert not (root / "ltx25_backbone/partial").exists()
    assert (root / "ltx25_backbone/vae_params/parameters").read_bytes() == b"weights"
