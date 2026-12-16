"""Behavioral tests for the selective, pinned LTX download."""

import hashlib
import json
from pathlib import Path
import sys

import huggingface_hub
import numpy as np
import pytest

from scripts import convert_ltx25_backbone as _converter


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path / "source"
    digests = {}
    for name in _converter._VAE_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "vae/diffusion_pytorch_model.safetensors.index.json").write_text("stale")
    monkeypatch.setattr(_converter, "_VAE_FILES", digests)
    monkeypatch.chdir(tmp_path)
    return root


@pytest.mark.parametrize("offline", [True, False])
def test_vae_only_builds_the_serving_assets(snapshot, monkeypatch, offline):
    import maxdiffusion.models.ltx2.ltx2_utils as loaders

    original = loaders.hf_hub_download
    requests = []

    def download(repo, filename, revision):
        assert not offline
        assert repo == _converter._REPOSITORY
        assert revision == _converter._REVISION
        requests.append(filename)
        return str(snapshot / filename)

    def convert(root, vae_config):
        assert vae_config == {}
        assert not (root / "vae/diffusion_pytorch_model.safetensors.index.json").exists()
        weights = loaders.hf_hub_download("local", subfolder="vae", filename="diffusion_pytorch_model.safetensors")
        assert Path(weights).samefile(snapshot / "vae/diffusion_pytorch_model.safetensors")
        return {"latents_mean": np.array([0.0]), "latents_std": np.array([1.0])}

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(_converter, "_backbone_kwargs", lambda *_: {})
    monkeypatch.setattr(_converter, "_convert_vae", convert)
    args = ["convert", "--vae-only"]
    if offline:
        args.extend(["--checkpoint-dir", str(snapshot)])
    monkeypatch.setattr(sys, "argv", args)
    _converter.main()
    assert loaders.hf_hub_download is original
    assert requests == ([] if offline else list(_converter._VAE_FILES))
    out = Path("checkpoints/ltx_serve/ltx25_backbone")
    assert {p.name for p in out.iterdir()} == {"metadata.json", "vae_params"}
    assert json.loads((out / "metadata.json").read_text())["vae_config"]["latents_std"] == [1.0]
    with pytest.raises(SystemExit):
        _converter.main()


def test_bad_local_weights_fail_before_output(snapshot, monkeypatch):
    (snapshot / "vae/diffusion_pytorch_model.safetensors").write_bytes(b"corrupt")
    monkeypatch.setattr(sys, "argv", ["vae", "--vae-only", "--checkpoint-dir", str(snapshot), "--output-dir", "out"])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _converter.main()
    assert not Path("out").exists()


@pytest.mark.parametrize("options", [[], ["--vae-only", "--revision", "main"]])
def test_ambiguous_or_unpinned_source_is_rejected(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["convert", *options])
    with pytest.raises(SystemExit) as caught:
        _converter.main()
    assert caught.value.code == 2
