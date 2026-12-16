"""Prepare local LTX inference assets for the pinned Diffusers revision."""

import hashlib
import json
from pathlib import Path
import tempfile

from filelock import FileLock
import huggingface_hub
import numpy as np
from safetensors import safe_open

from scripts.convert_ltx25_backbone import _REPOSITORY
from scripts.convert_ltx25_backbone import _REVISION
from scripts.convert_ltx25_backbone import _convert
from scripts.convert_ltx25_backbone import _prepare_vae_files

# Both tensors of the video projection are in the first shard. The other connector weights
# and the diffusion transformer are already part of a finalized Optimist policy.
_CONNECTOR = "connectors/diffusion_pytorch_model-00001-of-00002.safetensors"
_CONNECTOR_SHA256 = "c5bf0768831b67def0322423f3dae012ac3a4528268f6e7c12555e7e918904fa"
_ENCODER_FILES = {
    "tokenizer/tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "text_encoder/config.json": "39c1f22c524988e91b2fee08226279a664e76a9e844a3795929aed0366bf7302",
    "text_encoder/model.safetensors.index.json": "4f17e017d5f0059a68ab38ee17f31d06e890aa6c87434fe635262b3a21459be7",
    "text_encoder/model-00001-of-00005.safetensors": "8d296b3a429b9656177ea977b121fd5fdc75f0e1691d762313db15a82ab64381",
    "text_encoder/model-00002-of-00005.safetensors": "8b76326b2a1d477901aba51e22b86647955a2697be8ddf5f5f0c7a5ff70f44ba",
    "text_encoder/model-00003-of-00005.safetensors": "7fab265ccfac3d0b245d996346b4cf9995163417adb34f1e838f2b6df6793122",
    "text_encoder/model-00004-of-00005.safetensors": "cfb34499d755cb0fdd72179a320e3097f37887c94beb1257ba469bf59734b468",
    "text_encoder/model-00005-of-00005.safetensors": "cab56a1e843ecec4eb132706ad1ba9ec8cca9baa9adb34c0943b026c18b7bb59",
}


def _source(snapshot: Path | None, name: str, **hub_options: str | bool | None) -> Path:
    if snapshot is not None:
        return (snapshot / name).resolve(strict=True)
    return Path(huggingface_hub.hf_hub_download(_REPOSITORY, filename=name, revision=_REVISION, **hub_options)).resolve(
        strict=True
    )


def _digest(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing LTX file or broken cache link: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_encoder(encoder: Path) -> None:
    for name, expected in _ENCODER_FILES.items():
        if _digest(encoder / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {name} at {_REVISION}")


def _write_projection(shard: Path, root: Path, connector_config: Path) -> None:
    if _digest(shard) != _CONNECTOR_SHA256:
        raise ValueError(f"SHA-256 mismatch for {_CONNECTOR} at {_REVISION}")
    config = json.loads((root / "ltx25_text_encoder/text_encoder/config.json").read_text())
    text = config.get("text_config", config)
    width = text["hidden_size"] * (text["num_hidden_layers"] + 1)
    output = json.loads(connector_config.read_text())["video_hidden_dim"]
    # Match load_connector_weights and the full converter: torch [out, in] -> Flax [in, out].
    with safe_open(shard, framework="pt", device="cpu") as tensors:
        weight = tensors.get_tensor("video_text_proj_in.weight")
        bias = tensors.get_tensor("video_text_proj_in.bias")
        if weight.shape != (output, width) or bias.shape != (output,):
            raise ValueError(f"Unexpected LTX projection shapes: weight={weight.shape}, bias={bias.shape}")
        np.savez(root / "text_projection.npz", kernel=weight.float().numpy().T, bias=bias.float().numpy())


def _converted_digests(root: Path) -> dict[str, str]:
    backbone = root / "ltx25_backbone"
    params = [p for p in (backbone / "vae_params").rglob("*") if p.is_file()]
    if not params:
        raise ValueError(f"Missing converted VAE parameters under {backbone}")
    metadata = backbone / "metadata.json"
    if json.loads(metadata.read_text())["source"]["revision"] != _REVISION:
        raise ValueError(f"Wrong LTX revision in {metadata}")
    files = [root / "text_projection.npz", metadata, *params]
    return {str(path.relative_to(root)): _digest(path) for path in files}


def prepare_ltx(cache: Path, snapshot: Path | None, **hub_options: str | bool | None) -> Path:
    """Prepare the pinned VAE, projection and Gemma inputs on CPU.

    The encoder links point into the supplied snapshot or Hugging Face cache. Keep those
    files in place. Use a fresh cache directory if a published entry is damaged.
    """
    cache.mkdir(parents=True, exist_ok=True)
    target = cache.resolve() / f"ltx-{_REVISION}"
    with FileLock(f"{target}.lock"):
        if target.is_symlink():
            raise ValueError(f"Refusing a symlink as the LTX cache root: {target}")
        if target.exists():
            manifest = target / "converted.json"
            if not manifest.is_file() or json.loads(manifest.read_text()) != _converted_digests(target):
                raise ValueError(f"Incomplete or modified LTX cache at {target}. Use a fresh cache directory.")
            _verify_encoder(target / "ltx25_text_encoder")
            return target

        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            verified = Path(tmp) / "inputs"
            root = Path(tmp) / "assets"
            _prepare_vae_files(snapshot, verified, **hub_options)
            encoder = root / "ltx25_text_encoder"
            for name in _ENCODER_FILES:
                link = encoder / name
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(_source(snapshot, name, **hub_options))
            _verify_encoder(encoder)
            _write_projection(_source(snapshot, _CONNECTOR, **hub_options), root, verified / "connectors/config.json")
            _convert(verified, root / "ltx25_backbone", _REVISION, vae_only=True)
            (root / "converted.json").write_text(json.dumps(_converted_digests(root), sort_keys=True))
            root.rename(target)
    return target
