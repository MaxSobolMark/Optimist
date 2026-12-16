"""Build a local inference package from finalized Orbax steps and verify its SHA-256 inventory.

The manifest detects corruption. Obtain it from a trusted revision, since it does not authenticate itself.
"""

import argparse
from collections.abc import Iterator
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

# These optional root documents travel with the model but aren't hashed by the inference manifest.
SUPPLEMENTAL_FILES = ("LICENSE", "NOTICE", "LTX-AUP.pdf", "README.md", "figure.png", "config.json")
LEROBOT_CONFIG = {"type": "optimist"}
LEROBOT_CONFIG_BYTES = (json.dumps(LEROBOT_CONFIG) + "\n").encode()

_POLICY = "policy/99999"
_VALUE = "value/19999"
_MODELS = {"Optimist": (_POLICY, _VALUE), "Optimist-Base": (_POLICY,)}
_NEGATIVE = "uncond_ltx_negative.npy"
_MASK = "uncond_ltx_negative.mask.npy"
_HANDLER = "orbax.checkpoint._src.handlers.pytree_checkpoint_handler.PyTreeCheckpointHandler"
_CONVENTIONS = {
    "assets/pose_convention.json": {"gripper_pose_convention": "robot_models"},
    "assets/token_position_convention.json": {"token_position_convention": "pose_times_in_state_cell"},
}
_MARKERS = {"commit_success.txt", "assets/commit_success.txt", "params/commit_success.txt"}
_PARAM = re.compile(
    r"params/(?:_METADATA|_sharding|array_metadatas/process_[0-9]+|"
    r"(?:ocdbt\.process_[0-9]+/)?(?:manifest\.ocdbt|d/[0-9a-f]{32}))"
)


@dataclasses.dataclass(frozen=True)
class Manifest:
    model: str
    files: dict[str, str]
    version: int = 1


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _required(step: str) -> set[str]:
    required = {"_CHECKPOINT_METADATA", "assets/joint/norm_stats.json", "params/_METADATA", "params/manifest.ocdbt"}
    required.update(_CONVENTIONS)
    if step == _POLICY:
        required.add("assets/expert_proprio_stats.json")
    return required


def _check_layout(model: str, files: set[str]) -> None:
    if model not in _MODELS:
        raise ValueError(f"Unknown model: {model}")
    missing = {_NEGATIVE, _MASK} - files
    unexpected = files - {_NEGATIVE, _MASK}
    for step in _MODELS[model]:
        names = {name.removeprefix(step + "/") for name in files if name.startswith(step + "/")}
        missing.update(f"{step}/{name}" for name in _required(step) - names)
        for name in names:
            if name in _required(step) or name in _MARKERS or _PARAM.fullmatch(name):
                unexpected.remove(f"{step}/{name}")
        # Both the merged OCDBT index and every process index must have their data files.
        manifests = {name.removesuffix("/manifest.ocdbt") for name in names if name.endswith("/manifest.ocdbt")}
        shards = {name.split("/d/")[0] for name in names if "/d/" in name}
        if len(manifests) < 2 or manifests != shards:
            raise ValueError(f"Incomplete OCDBT layout in {step}")
    if missing or unexpected:
        raise ValueError(f"Invalid package inventory. Missing {sorted(missing)}, unexpected {sorted(unexpected)}")


def read_manifest(path: Path) -> Manifest:
    """Validate the inventory, including all relative paths, before using it to select files to download."""
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(data, dict) or set(data) != {"version", "model", "files"}:
        raise ValueError("Invalid model manifest")
    if type(data["version"]) is not int or data["version"] != 1 or not isinstance(data["model"], str):
        raise ValueError("Unsupported model manifest")
    files = data["files"]
    if not isinstance(files, dict) or not all(
        isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) for digest in files.values()
    ):
        raise ValueError("Expected SHA-256 checksums in the model manifest")
    _check_layout(data["model"], set(files))
    return Manifest(data["model"], files)


def _files(root: Path, blobs: Path | None = None) -> Iterator[Path]:
    """Walk regular files without following directory symlinks. Allow Hub snapshots' links to cached blobs."""
    for path in root.iterdir():
        if path.is_symlink():
            # A Hub snapshot points to its own repository's blob. Xet may store the bytes
            # in a shared, hash-sharded cache one level above the repository cache.
            blob = Path(os.path.abspath(path.parent / path.readlink()))
            if blobs is None or blob.parent != blobs or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", blob.name):
                raise ValueError(f"Unexpected symlink: {path}")
            target = path.resolve(strict=True)
            if target != blob:
                shared = blobs.parent.parent / "blobs" / target.name[:2] / target.name
                if (
                    not blobs.parent.name.startswith("models--")
                    or not blob.is_symlink()
                    or len(blob.name) != 64
                    or not re.fullmatch(r"[0-9a-f]{64}", target.name)
                    or target != shared
                    or blob.resolve(strict=True) != shared
                ):
                    raise ValueError(f"Unexpected symlink: {path}")
            if not target.is_file():
                raise ValueError(f"Not a regular file: {path}")
        elif path.is_dir():
            yield from _files(path, blobs)
            continue
        elif not path.is_file():
            raise ValueError(f"Not a regular file: {path}")
        yield path


def _validate_steps(model: str, steps: dict[str, Path]) -> None:
    for role, step in steps.items():
        for name, convention in _CONVENTIONS.items():
            path = step / name
            if json.loads(path.read_bytes(), object_pairs_hook=_unique) != convention:
                raise ValueError(f"Incompatible convention in {path}. Expected {convention}")

        # Base and distilled policies have the same step number and almost identical trees.
        # Check the named components before copying or hashing tens of gigabytes.
        metadata = json.loads((step / "params/_METADATA").read_bytes(), object_pairs_hook=_unique)
        components = set()
        for entry in metadata["tree_metadata"].values():
            keys = [item["key"] for item in entry["key_metadata"]]
            if len(keys) < 4 or keys[:3] != ["params", "critic", "params"]:
                raise ValueError(f"Unexpected parameter path in {step}: {keys}")
            components.add(keys[3])
        expected = {"backbone"}
        if role == _VALUE:
            expected.add("value_function")
        elif model == "Optimist":
            expected.add("pdd_heads")
        if components != expected:
            raise ValueError(
                f"Wrong components for {model} {role}: expected {sorted(expected)}, got {sorted(components)}"
            )


def verify_package(root: Path) -> Manifest:
    """Check the package layout and hash each manifest entry. Model restoration is a separate check."""
    root = root.resolve(strict=True)
    blobs = root.parent.parent / "blobs" if root.parent.name == "snapshots" else None
    actual = {p.relative_to(root).as_posix() for p in _files(root, blobs)}
    config = root / "config.json"
    if config.exists() and (
        not config.is_file() or json.loads(config.read_bytes(), object_pairs_hook=_unique) != LEROBOT_CONFIG
    ):
        raise ValueError("Invalid LeRobot config.json")
    manifest = read_manifest(root / "manifest.json")
    if actual - {"manifest.json", ".gitattributes", *SUPPLEMENTAL_FILES} != set(manifest.files):
        raise ValueError("Package files do not match the manifest")
    _validate_steps(manifest.model, {role: root / role for role in _MODELS[manifest.model]})
    for name, expected in manifest.files.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
    return manifest


def _public_metadata(path: Path) -> bytes:
    """Remove training-only provenance while preserving the exact numeric inputs used by serving."""
    if path.name == "commit_success.txt":
        # Orbax tests existence only. The source marker's message contains an absolute storage URI.
        return b"Checkpoint commit was successful\n"
    doc = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(doc, dict) or not doc:
        raise ValueError(f"Invalid checkpoint metadata: {path}")
    if path.name == "_CHECKPOINT_METADATA":
        if doc.get("item_handlers", {}).get("params") != _HANDLER or not doc.get("commit_timestamp_nsecs"):
            raise ValueError(f"Expected a committed Orbax params step at {path.parent}")
        doc = {"item_handlers": {"params": _HANDLER}, "commit_timestamp_nsecs": int(doc["commit_timestamp_nsecs"])}
    elif path.name == "_METADATA":
        if not doc.get("tree_metadata") or not doc.get("use_ocdbt"):
            raise ValueError(f"Missing Orbax parameter tree in {path}")
        fields = {
            "tree_metadata",
            "use_ocdbt",
            "use_zarr3",
            "store_array_data_equal_to_fill_value",
            "value_metadata_tree",
        }
        doc = {key: value for key, value in doc.items() if key in fields}
    elif path.name == "expert_proprio_stats.json":
        if not doc.get("norm_stats_path") or not doc.get("catalog_id"):
            raise ValueError(f"Missing statistics provenance in {path}")
        fields = {
            "version",
            "layout",
            "state_dim",
            "lag_seconds",
            "feature_dim",
            "current_dim",
            "lag_dim",
            "row_order",
            "padded_lags",
            "valid_counts",
            "q01",
            "q99",
            "mean",
            "std",
            "samples_per_source",
        }
        doc = {key: value for key, value in doc.items() if key in fields}
        doc.update(catalog_id="redacted", norm_stats_path="assets/joint/norm_stats.json")
    elif path.name == "norm_stats.json":
        doc = {"norm_stats": doc["norm_stats"]}
    elif path.name == "pose_convention.json":
        doc = {"gripper_pose_convention": doc["gripper_pose_convention"]}
    elif path.name == "token_position_convention.json":
        doc = {"token_position_convention": doc["token_position_convention"]}
    encoded = json.dumps(doc, allow_nan=False)
    if re.search(r'://|"/|~/|[A-Za-z]:\\\\', encoded):
        raise ValueError(f"Private path in checkpoint metadata: {path.name}")
    return encoded.encode()


def _sources(step: str, source: Path) -> dict[str, Path]:
    if source.name != step.split("/")[1] or source.is_symlink():
        raise ValueError(f"Expected the {step} step directory, got {source}")
    if any((source / name).is_symlink() for name in ("params", "assets", "assets/joint")):
        raise ValueError(f"Unexpected linked checkpoint directory: {source}")
    paths = {source / name for name in _required(step)}
    paths.update(source / name for name in _MARKERS if (source / name).exists())
    paths.update(p for p in _files(source / "params") if _PARAM.fullmatch(p.relative_to(source).as_posix()))
    return {f"{step}/{path.relative_to(source).as_posix()}": path for path in paths}


def _validate_negative(negative: Path, mask: Path) -> None:
    embedding = np.load(negative, allow_pickle=False)
    valid = np.load(mask, allow_pickle=False)
    if embedding.ndim == 3 and embedding.shape[0] == 1:
        embedding = embedding[0]
    if embedding.ndim != 2 or not embedding.size or not np.isfinite(embedding).all():
        raise ValueError("Invalid negative prompt embedding")
    if valid.size != embedding.shape[0] or not np.isin(valid, (0, 1)).all() or not valid.any():
        raise ValueError("Invalid negative prompt mask")


def pack(*, model: str, policy: Path, negative: Path, output: Path, value: Path | None = None) -> Manifest:
    """Copy only inference files and verify the staged bytes before publishing a new directory."""
    if model not in _MODELS or (value is not None) != (model == "Optimist"):
        raise ValueError("Optimist requires --value and Optimist-Base excludes it")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    sources = {_NEGATIVE: negative, _MASK: negative.with_suffix(".mask.npy"), **_sources(_POLICY, policy)}
    if value is not None:
        sources.update(_sources(_VALUE, value))
    _check_layout(model, set(sources))
    for path in sources.values():
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Expected a nonempty regular input file: {path}")
    _validate_steps(model, {_POLICY: policy} if value is None else {_POLICY: policy, _VALUE: value})
    _validate_negative(negative, sources[_MASK])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "package"
        files = {}
        for name, path in sorted(sources.items()):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with target.open("xb") as destination:
                if "/d/" in name or name.endswith((".ocdbt", ".npy")):
                    with path.open("rb") as stream:
                        while chunk := stream.read(8 * 1024**2):
                            destination.write(chunk)
                            digest.update(chunk)
                else:
                    data = _public_metadata(path)
                    destination.write(data)
                    digest.update(data)
            files[name] = digest.hexdigest()
        manifest = Manifest(model, files)
        (root / "manifest.json").write_text(json.dumps(dataclasses.asdict(manifest), indent=2, sort_keys=True) + "\n")
        (root / "config.json").write_bytes(LEROBOT_CONFIG_BYTES)
        verify_package(root)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        root.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=_MODELS, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--value", type=Path)
    parser.add_argument("--negative", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    pack(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
