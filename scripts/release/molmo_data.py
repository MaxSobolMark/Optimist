"""Fetch a prefix of the pinned MolmoAct2 YAM dataset with its original LeRobot v3 indexing.

Only upstream files are installed. Add episode terminals and Flora labels separately.
Reruns verify and reuse finished files. Use the same episode limit in the training recipe:
shared shards may also contain later episodes, and meta/ always describes the full dataset.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

from huggingface_hub import list_repo_tree
from huggingface_hub.hf_api import RepoFile
import numpy as np

from optimist_data.lerobot_training_dataset import FastLeRobotDataset

_REPO = "allenai/MolmoAct2-BimanualYAM-Dataset"
_REVISION = "e9f21ae15074330839f2ac25ed4b49d76dfa1f9c"
_CAMERAS = ("observation.images.top", "observation.images.left", "observation.images.right")
_MAX_BYTES = 120_000_000_000
_META = {
    "meta/info.json",
    "meta/stats.json",
    "meta/tasks.parquet",
    "meta/tasks_annotated.parquet",
    "meta/episodes/chunk-000/file-000.parquet",
}


def _inventory(paths: set[str]) -> dict[str, RepoFile]:
    """Only accept requested file names. Hub tree listings can span multiple pages."""
    found = {}
    for directory in sorted({str(Path(name).parent) for name in paths}):
        for entry in list_repo_tree(
            _REPO, path_in_repo=directory, revision=_REVISION, repo_type="dataset", token=False
        ):
            if isinstance(entry, RepoFile) and entry.path in paths:
                found[entry.path] = entry
    if missing := paths - found.keys():
        raise ValueError(f"Missing pinned dataset file: {min(missing)}")
    return found


def _verify(path: Path, entry: RepoFile) -> None:
    if path.stat().st_size != entry.size:
        raise ValueError(f"Expected {entry.size} bytes for {entry.path}")
    # The two small JSON files are ordinary Git blobs. LFS provides SHA-256 for the payload itself.
    if entry.lfs:
        digest = hashlib.sha256()
        expected = entry.lfs.sha256
    else:
        digest = hashlib.sha1(f"blob {entry.size}\0".encode(), usedforsecurity=False)
        expected = entry.blob_id
    with path.open("rb") as source:
        if hashlib.file_digest(source, lambda: digest).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {entry.path}")


def _fetch(root: Path, entry: RepoFile) -> None:
    path = root / entry.path
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Expected a local path without symlinks under the dataset root: {path}")
    if path.exists():
        _verify(path, entry)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{_REPO}/resolve/{_REVISION}/{entry.path}"
    # Avoid a second dataset-sized Hub cache. Publish only complete, verified files without replacing anything.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        with urllib.request.urlopen(url, timeout=120) as source:
            while block := source.read(2**20):
                if tmp.tell() + len(block) > entry.size:
                    raise ValueError(f"Download exceeded the advertised size for {entry.path}")
                tmp.write(block)
        tmp.flush()
        _verify(Path(tmp.name), entry)
        os.link(tmp.name, path)


def _files(dataset: FastLeRobotDataset, episode: int) -> list[str]:
    meta = dataset.meta
    return [
        str(meta.get_data_file_path(episode)),
        *(str(meta.get_video_file_path(episode, camera)) for camera in _CAMERAS),
    ]


def _install(root: Path, episodes: int, *, dry_run: bool) -> dict:
    metadata = _inventory(_META)
    total = sum(entry.size for entry in metadata.values())
    if total > _MAX_BYTES:
        raise ValueError("Metadata exceeds download limit")
    for entry in metadata.values():
        _fetch(root, entry)
    if any(str(p.relative_to(root)) not in _META for p in (root / "meta/episodes").glob("chunk-*/file-*.parquet")):
        raise ValueError(f"Unexpected episode metadata under {root}")

    dataset = FastLeRobotDataset(
        "molmo_yam",
        root=root,
        delta_timestamps={key: [0.0, 1 / 30] for key in _CAMERAS},
        decode_resize_hw=(180, 320),
    )
    meta = dataset.meta
    if (
        meta.fps != 30
        or set(meta.video_keys) != set(_CAMERAS)
        or list(meta.episodes) != list(range(meta.info["total_episodes"]))
    ):
        raise ValueError("Expected all original Molmo YAM episodes with three 30 Hz cameras")
    paths = [_files(dataset, episode) for episode in range(episodes)]
    payload = _inventory({name for files in paths for name in files})
    total += sum(entry.size for entry in payload.values())
    if total > _MAX_BYTES:
        raise ValueError(f"Subset exceeds 120 GB ({total} bytes). Reduce --episodes.")
    receipt = {
        "revision": _REVISION,
        "episodes": episodes,
        "frames": sum(meta.episodes[i]["length"] for i in range(episodes)),
        "files": len(metadata) + len(payload),
        "bytes": total,
        "dry_run": dry_run,
    }
    if dry_run:
        return receipt

    needed = sum(entry.size for entry in payload.values() if not (root / entry.path).exists())
    if needed > shutil.disk_usage(root).free:
        raise OSError(f"Need {needed} more bytes of free space under {root}")
    if dataset.video_backend != "torchcodec":
        raise RuntimeError("Install TorchCodec with AV1-capable FFmpeg for v3 episode offsets")
    print(f"Verifying {total} bytes under {root} ({needed} bytes to download)", file=sys.stderr, flush=True)
    seen = set()
    probes = 0
    for episode, files in enumerate(paths):
        new_video = any(name not in seen for name in files[1:])
        for name in files:
            if name not in seen:
                _fetch(root, payload[name])
                seen.add(name)

        rows = dataset.hf_dataset.read_episode_columns(episode, ["episode_index", "frame_index"])
        expected = np.arange(meta.episodes[episode]["length"])
        if not np.all(rows["episode_index"] == episode) or not np.array_equal(rows["frame_index"], expected):
            raise ValueError(f"Unexpected row identity or frame order in episode {episode}")

        # Exercise the real loader's shared-file offsets, AV1 seeks, resize and PTS checks before continuing.
        if new_video or episode == episodes - 1:
            sample = dataset[meta.episodes[episode]["dataset_to_index"] - 2]
            if any(sample[key].shape != (2, 3, 180, 320) for key in _CAMERAS):
                raise ValueError(f"Unexpected camera frames for episode {episode}")
            probes += 1
    return {**receipt, "video_probes": probes}


def prepare(root: Path, episodes: int = 512, *, dry_run: bool = False) -> dict:
    """Install complete shards covering original IDs [0, episodes). Dry runs only fetch temporary metadata."""
    if not 1 <= episodes <= 1024:
        raise ValueError("Choose --episodes between 1 and 1024")
    if ":/" in str(root):
        raise ValueError("--root must be a local directory")
    if dry_run:
        with tempfile.TemporaryDirectory() as scratch:
            return _install(Path(scratch).resolve(), episodes, dry_run=True)
    return _install(root.expanduser().resolve() / "molmo_yam", episodes, dry_run=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local directory to contain molmo_yam/")
    parser.add_argument("--episodes", type=int, default=512, help="Prefix length from 1 to 1024 (default 512)")
    parser.add_argument("--dry-run", action="store_true", help="Fetch only temporary metadata and report sizes")
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.episodes, dry_run=args.dry_run), sort_keys=True))


if __name__ == "__main__":
    main()
