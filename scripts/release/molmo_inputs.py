"""Prepare the Molmo YAM training example on CPU, reusing verified files without replacing them.

Use --data-only for the anonymous dataset and labels. For --models-only, obtain access to
CMU-AIRe/Optimist and Lightricks/LTX-2.5-Diffusers and sign in with hf auth login if required.
Keep the whole directory on shared storage. The model subset supplies training weights only.
"""

import argparse
import concurrent.futures
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlsplit

import huggingface_hub
from huggingface_hub.hf_api import RepoFile

from scripts.release import model_package as _model_package
from scripts.release import verify_annotations as _annotations
from scripts.release import verify_molmo_yam as _terminals

_LABELS_REVISION = "acb1d5a05051aab3a27577d49bb012e341071736"
_LABELS_SHA256 = "8b007e195dbddfe0b365aa9bd3d252e9d9694d0ed5fbf933aaf3182bb8b247b4"
_MODEL_REVISION = "6670ff0ff292b6f6ed653d32a97a7099605aa971"
_MANIFEST_SHA256 = "c01f76f6ef2ff03def814d6f00dadd22dea52763931181889271d746d33bd9f1"
_TERMINAL_FILE = "episode_terminal_frames.parquet"
_LICENSES = ("LICENSE", "NOTICE", "LTX-AUP.pdf")


def _check(path: Path, expected: str | RepoFile) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    if isinstance(expected, RepoFile):
        from scripts.release.molmo_data import _verify as _verify_hub_file

        _verify_hub_file(path, expected)
        return
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def _install(
    directory: Path, name: str, expected: str | RepoFile, *, copy_from: Path | None = None, **hub_options
) -> Path:
    path = directory / name
    if not path.is_relative_to(directory) or path.resolve() != path:
        raise ValueError(f"Expected a local path without symlinks under {directory}: {path}")
    if path.exists():
        _check(path, expected)
        return path

    # Stage one file on the same filesystem. A competing writer cannot replace a verified file.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        if copy_from is None:
            staged = Path(huggingface_hub.hf_hub_download(filename=name, local_dir=tmp, **hub_options))
        else:
            staged = shutil.copyfile(copy_from, Path(tmp) / "copy")
        _check(staged, expected)
        os.link(staged, path)
    return path


def _check_inventory(directory: Path, names: set[str]) -> None:
    for path in directory.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and path.relative_to(directory).as_posix() not in names):
            raise ValueError(f"Unexpected file or symlink: {path}")


def _prepare_data(root: Path, episodes: int) -> dict:
    from scripts.release import molmo_data

    data = molmo_data.prepare(root, episodes)
    dataset = root / "molmo_yam"
    # The generic annotation checker prefers v2 JSONL if present. This dataset must use the verified v3 shards.
    legacy = dataset / "meta/episodes.jsonl"
    if legacy.exists() or legacy.is_symlink():
        raise ValueError(f"Unexpected episode metadata: {legacy}")
    labels = root / "labels"
    fetch = functools.partial(
        _install,
        labels,
        repo_id="CMU-AIRe/Optimist-Molmo-YAM",
        repo_type="dataset",
        revision=_LABELS_REVISION,
        token=False,
    )
    manifest = fetch("SHA256SUMS", _LABELS_SHA256)
    checksums = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        checksums[name] = digest
    if set(checksums) != {"README.md", _TERMINAL_FILE, "steps/molmo_yam.npz", "goals/molmo_yam.npz"}:
        raise ValueError("Unexpected Molmo YAM label inventory")
    _check_inventory(labels, {"SHA256SUMS", *checksums})
    for name, digest in checksums.items():
        fetch(name, digest)
    _install(dataset / "meta", _TERMINAL_FILE, checksums[_TERMINAL_FILE], copy_from=labels / _TERMINAL_FILE)
    terminals = _terminals.verify(dataset)
    labels_report = _annotations.verify(labels, "molmo_yam", "molmo_yam", str(dataset), require_goals=True)
    return {"data": data, "terminals": terminals, "labels": labels_report}


def _prepare_models(root: Path) -> dict:
    from scripts.release import ltx_assets

    model = root / "model"
    repo = "CMU-AIRe/Optimist"
    fetch = functools.partial(_install, model, repo_id=repo, revision=_MODEL_REVISION)
    manifest = _model_package.read_manifest(fetch("manifest.json", _MANIFEST_SHA256))
    if manifest.model != "Optimist":
        raise ValueError("Expected the Optimist model manifest")
    files = {name: digest for name, digest in manifest.files.items() if name.startswith("policy/99999/")}
    _check_inventory(model, {"manifest.json", *_LICENSES, *files})
    # The model manifest covers checkpoints only. Verify license documents against the same Hub commit.
    entries = huggingface_hub.get_paths_info(repo, paths=list(_LICENSES), revision=_MODEL_REVISION)
    licenses = {entry.path: entry for entry in entries if isinstance(entry, RepoFile)}
    if set(licenses) != set(_LICENSES):
        raise ValueError("Missing model license documents")
    for name, entry in licenses.items():
        fetch(name, entry)
    for name, digest in files.items():
        fetch(name, digest)

    cache = root / "ltx-cache"
    hub = cache / "hub"
    if hub.resolve() != hub:
        raise ValueError(f"Expected a local LTX cache without symlinks: {hub}")
    assets = ltx_assets.prepare_ltx(cache, None, cache_dir=str(hub))
    link = root / "ltx"
    target = assets.relative_to(root)
    if link.is_symlink() or link.exists():
        if not link.is_symlink() or link.readlink() != target:
            raise ValueError(f"Expected {link} to point to {target}")
    else:
        link.symlink_to(target, target_is_directory=True)
    return {"policy_files": len(files), "model_revision": _MODEL_REVISION, "ltx": str(link)}


def finalize_model(uri: str) -> dict:
    """Verify the staged Optimist parameters before making them visible to Orbax on GCS."""
    from google.cloud import storage

    uri = uri.removesuffix("/")
    parsed = urlsplit(uri)
    if (
        parsed.scheme != "gs"
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or any(part in ("", ".", "..") for part in parsed.path.split("/")[1:])
        or not parsed.path
    ):
        raise ValueError("Expected gs://YOUR-BUCKET/PREFIX containing manifest.json and policy/99999/params/")
    bucket = storage.Client().bucket(parsed.netloc)
    root = parsed.path[1:] + "/"
    params = "policy/99999/params"
    marker = f"{params}/commit_success.txt"
    completion = f"Checkpoint commit was successful to {uri}/{params}".encode()

    def inventory() -> dict[str, tuple[int, int]]:
        objects = {}
        for blob in bucket.list_blobs(prefix=root):
            name = blob.name.removeprefix(root)
            if name == "manifest.json" or name.startswith(params + "/"):
                if name in objects or blob.generation is None or blob.size is None:
                    raise ValueError(f"Ambiguous GCS object: {blob.name}")
                objects[name] = (blob.generation, blob.size)
        return objects

    def read_small(name: str, objects: dict[str, tuple[int, int]]) -> bytes:
        if name not in objects or objects[name][1] > 2**20:
            raise ValueError(f"Missing or oversized {uri}/{name}")
        generation = objects[name][0]
        blob = bucket.blob(root + name, generation=generation)
        return blob.download_as_bytes(if_generation_match=generation, raw_download=True)

    before = inventory()
    raw = read_small("manifest.json", before)
    if hashlib.sha256(raw).hexdigest() != _MANIFEST_SHA256:
        raise ValueError(f"SHA-256 mismatch for {uri}/manifest.json")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "manifest.json"
        path.write_bytes(raw)
        manifest = _model_package.read_manifest(path)
    files = {name: sha for name, sha in manifest.files.items() if name.startswith(params + "/")}
    if manifest.model != "Optimist" or not files or marker in files:
        raise ValueError("Expected the pinned Optimist policy without an Orbax completion marker")
    actual = before.keys() - {"manifest.json", marker}
    if actual != files.keys():
        raise ValueError(f"Parameter inventory differs at {uri}: {sorted(actual ^ files.keys())[:5]}")
    if marker in before and read_small(marker, before) != completion:
        raise ValueError(f"Unexpected completion marker at {uri}/{marker}")

    def verify(name: str) -> None:
        generation, size = before[name]
        blob = bucket.blob(root + name, generation=generation)
        digest = hashlib.sha256()
        remaining = size
        block = 8 * 1024**2
        with blob.open("rb", chunk_size=block, if_generation_match=generation, raw_download=True) as stream:
            while remaining:
                chunk = stream.read(min(remaining, block))
                if not chunk:
                    raise ValueError(f"Incomplete read for {uri}/{name}")
                digest.update(chunk)
                remaining -= len(chunk)
        if digest.hexdigest() != files[name]:
            raise ValueError(f"SHA-256 mismatch for {uri}/{name}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify, files))
    if inventory() != before:
        raise ValueError("GCS objects changed during verification. Stop concurrent writes and recheck.")
    created = marker not in before
    if created:
        target = bucket.blob(root + marker)
        target.upload_from_string(completion, content_type="text/plain", if_generation_match=0)
        before[marker] = (target.generation, len(completion))
    after = inventory()
    if after != before or read_small(marker, after) != completion:
        raise ValueError("GCS objects changed during finalization. Do not use this prefix.")
    return {
        "marker": f"{uri}/{marker}",
        "created": created,
        "verified_files": len(files),
        "verified_bytes": sum(before[name][1] for name in files),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--root", type=Path, help="Local shared training directory")
    target.add_argument(
        "--finalize-model", metavar="gs://YOUR-BUCKET/PREFIX", help="Verify staged policy and commit for Orbax"
    )
    parser.add_argument("--episodes", type=int, help="Original episode prefix, 1 to 1024 (default 512)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-only", action="store_true", help="Only fetch and verify public data and labels")
    mode.add_argument("--models-only", action="store_true", help="Only prepare the Optimist policy and LTX assets")
    args = parser.parse_args()
    if args.finalize_model is not None:
        if args.data_only or args.models_only or args.episodes is not None:
            parser.error("--finalize-model runs separately from local preparation")
        print(json.dumps(finalize_model(args.finalize_model), sort_keys=True))
        return
    root = args.root.expanduser().absolute()
    if ":/" in str(args.root) or root.resolve() != root:
        parser.error("--root must be a local directory without symlinks")
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report: dict = {"root": str(root)}
    if not args.models_only:
        report.update(_prepare_data(root, 512 if args.episodes is None else args.episodes))
    if not args.data_only:
        report.update(_prepare_models(root))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
