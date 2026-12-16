"""Transfer AgiBotWorld2026 tarballs into an isolated GCS prefix.

Run one writer per leaf. A loader can discover a leaf as soon as meta/info.json
appears. Publish it last, after checking the stored payload against the extracted
archive. Reuse only matching files and never overwrite or delete a remote object.
"""

import argparse
import base64
import dataclasses
import functools
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time

from google.cloud import storage
import google_crc32c
from huggingface_hub import HfApi
from huggingface_hub import hf_hub_download
from huggingface_hub.hf_api import RepoFile

REPO = "agibot-world/AgiBotWorld2026"
_INFO = "meta/info.json"
_SOURCE_SHA = "optimist-source-sha256"
_INVENTORY_SHA = "optimist-inventory-sha256"
type Inventory = dict[str, tuple[int, str]]


@dataclasses.dataclass(frozen=True)
class Tarball:
    path: str
    sha256: str | None


@functools.cache
def _get_storage_client() -> storage.Client:
    """Build one lazy storage client per reusable multiprocessing worker."""
    return storage.Client()


def list_tarballs(subtree: str) -> list[Tarball]:
    entries = HfApi().list_repo_tree(REPO, path_in_repo=subtree, recursive=True, repo_type="dataset")
    found = [
        Tarball(entry.path, entry.lfs.sha256 if entry.lfs else None)
        for entry in entries
        if isinstance(entry, RepoFile) and entry.path.endswith(".tar.gz")
    ]
    if not found or len({item.path for item in found}) != len(found):
        raise ValueError(f"Empty or duplicate tarball listing under {subtree!r}")
    return sorted(found, key=lambda item: item.path)


def _is_hf_429(exc: Exception) -> bool:
    """True iff `exc` is a HuggingFace HTTP error with status 429. Matched on name
    rather than imported class so a hf_hub version bump doesn't silently disable
    the retry path."""
    if type(exc).__name__ != "HfHubHTTPError":
        return False
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) == 429


def _download_with_retry(tarball_rel: str, worker_scratch: Path) -> str:
    """Wrap `hf_hub_download` with exponential backoff on 429. The schedule
    60s/120s/240s/480s gives ~15 min total wait, which is enough for HF's
    short-window throttles without hopelessly stalling a worker. The final
    `None` is a sentinel: 'this is the last attempt, propagate any error'."""
    for backoff_s in (60, 120, 240, 480, None):
        try:
            return hf_hub_download(
                repo_id=REPO,
                repo_type="dataset",
                filename=tarball_rel,
                cache_dir=str(worker_scratch / "hf_cache"),
            )
        except Exception as e:
            if backoff_s is None or not _is_hf_429(e):
                raise
            time.sleep(backoff_s)
    raise AssertionError("unreachable: loop always returns or raises")


def _rsync_with_retry(upload_src: Path, gcs_dest: str) -> None:
    """Wrap `gcloud storage rsync` with retry on non-zero exit. Most upload
    failures we've seen are transient 5xx / socket resets mid-stream; rsync is
    itself idempotent so re-invoking only re-sends what didn't land."""
    command = ["gcloud", "storage", "rsync", "-r", "--no-clobber", str(upload_src) + "/", gcs_dest]
    backoff = [30, 90, 180]
    last_stderr = ""
    for attempt in range(len(backoff) + 1):
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return
        last_stderr = result.stderr or ""
        if attempt < len(backoff):
            time.sleep(backoff[attempt])
    raise subprocess.CalledProcessError(
        returncode=1,
        cmd=command,
        stderr=last_stderr,
    )


def _inventory_sha(files: Inventory) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _remote_inventory(bucket: storage.Bucket, prefix: str) -> tuple[Inventory, dict[str, str]]:
    files = {}
    metadata = {}
    for blob in bucket.list_blobs(prefix=prefix, fields="nextPageToken,items(name,size,crc32c,metadata)"):
        name = blob.name.removeprefix(prefix)
        if blob.size is None or not blob.crc32c or name in files:
            raise ValueError(f"Missing or ambiguous GCS checksums for {blob.name}")
        files[name] = (blob.size, blob.crc32c)
        if name == _INFO:
            metadata = blob.metadata or {}
    return files, metadata


def _extract(archive: Path, root: Path) -> tuple[Path, Inventory]:
    members = set()

    def regular_files(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo:
        if not (member.isdir() or member.isfile()):
            raise ValueError(f"Unsupported archive entry: {member.name}")
        path = Path(member.name)
        if path.is_absolute() or ".." in path.parts or path in members:
            raise ValueError(f"Unsafe or duplicate archive path: {member.name}")
        if member.isfile():
            members.add(path)
        return tarfile.data_filter(member, destination)

    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(root, filter=regular_files)
    # Tarballs can wrap the LeRobot tree in an extra data/ directory.
    source = root / "data" if (root / "data" / _INFO).is_file() else root
    if not (source / _INFO).is_file() or not isinstance(json.loads((source / _INFO).read_bytes()), dict):
        raise ValueError(f"Missing or invalid {_INFO}")
    files = {}
    for member in members:
        path = root / member
        name = path.relative_to(source).as_posix()
        _validate_path(name)
        checksum = google_crc32c.Checksum()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(8 << 20), b""):
                checksum.update(block)
        files[name] = (path.stat().st_size, base64.b64encode(checksum.digest()).decode())
    if not any(name.startswith("data/") and name.endswith(".parquet") and size for name, (size, _) in files.items()):
        raise ValueError("Archive contains no LeRobot data parquet")
    return source, files


def _publish(item: Tarball, scratch: Path, destination: str, *, dry_run: bool, revalidate_legacy: bool) -> str:
    bucket_name, prefix = destination.removeprefix("gs://").split("/", 1)
    bucket = _get_storage_client().bucket(bucket_name)
    existing, metadata = _remote_inventory(bucket, prefix)
    if _INFO in existing:
        if _SOURCE_SHA in metadata or _INVENTORY_SHA in metadata:
            if metadata.get(_INVENTORY_SHA) != _inventory_sha(existing) or not metadata.get(_SOURCE_SHA):
                raise ValueError(f"Published inventory changed at {destination}")
            if item.sha256:
                if metadata[_SOURCE_SHA] != item.sha256:
                    raise ValueError(f"Source archive changed at {destination}")
                return "skipped"
        if not revalidate_legacy:
            raise ValueError(
                f"Unverified {_INFO} at {destination}. Use --revalidate-legacy for a full source comparison."
            )

    archive = Path(_download_with_retry(item.path, scratch))
    with archive.open("rb") as file:
        source_sha = hashlib.file_digest(file, "sha256").hexdigest()
    if item.sha256 and item.sha256 != source_sha:
        raise ValueError(f"Source archive checksum mismatch for {item.path}")
    source, expected = _extract(archive, scratch / "extracted")
    if _INFO in existing:
        if existing != expected:
            raise ValueError(f"Legacy leaf incomplete or changed at {destination}. Use a fresh prefix.")
        return "skipped"
    for name, signature in existing.items():
        if expected.get(name) != signature:
            raise ValueError(f"Unexpected or mismatched object at {destination}{name}. Use a fresh prefix.")
    if dry_run:
        return "would-resume" if existing else "would-upload"

    # Physically separate the discovery marker from rsync, including all retries.
    marker = (source / _INFO).rename(scratch / "info.json")
    _rsync_with_retry(source, destination)
    payload, _ = _remote_inventory(bucket, prefix)
    if payload != {name: signature for name, signature in expected.items() if name != _INFO}:
        raise ValueError(f"Incomplete or changed transfer at {destination}. Refusing to publish {_INFO}.")
    blob = bucket.blob(prefix + _INFO)
    expected_hash = _inventory_sha(expected)
    blob.metadata = {_SOURCE_SHA: source_sha, _INVENTORY_SHA: expected_hash}
    blob.upload_from_filename(str(marker), content_type="application/json", if_generation_match=0, checksum="crc32c")
    published, receipt = _remote_inventory(bucket, prefix)
    if published != expected or receipt.get(_SOURCE_SHA) != source_sha or receipt.get(_INVENTORY_SHA) != expected_hash:
        raise ValueError(f"Publication verification failed at {destination}")
    return "resumed" if existing else "done"


def transfer_one(
    item: Tarball, scratch_root: str, gcs_prefix: str, *, dry_run: bool = False, revalidate_legacy: bool = False
) -> dict:
    """Use private scratch even when two input paths have the same flattened name."""
    start = time.monotonic()
    result = {"tarball": item.path}
    try:
        _validate_path(item.path.removesuffix(".tar.gz"))
        destination = f"{gcs_prefix.rstrip('/')}/{item.path.removesuffix('.tar.gz')}/"
        with tempfile.TemporaryDirectory(dir=scratch_root, prefix="agibot-") as tmp:
            result["status"] = _publish(
                item, Path(tmp), destination, dry_run=dry_run, revalidate_legacy=revalidate_legacy
            )
    except subprocess.CalledProcessError as e:
        result.update(status="failed", error=f"subprocess failed: {e.stderr[-2000:] if e.stderr else e}")
    except Exception as e:
        result.update(status="failed", error=f"{type(e).__name__}: {e}")
    result["elapsed_s"] = time.monotonic() - start
    return result


def _validate_path(path: str) -> None:
    # The SDK and gcloud must interpret every destination as the same literal prefix.
    if any(part in {"", ".", ".."} for part in path.split("/")) or re.search(r"[?#*\[\]\\\r\n]", path):
        raise ValueError(f"Invalid literal GCS path: {path!r}")


def preflight_gcs(gcs_prefix: str) -> None:
    """Fail fast if `gcloud` isn't authenticated for the destination bucket."""
    bucket = gcs_prefix.split("/", 3)[2]
    result = subprocess.run(
        ["gcloud", "storage", "ls", f"gs://{bucket}/"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        sys.exit(f"gcloud preflight failed for gs://{bucket}/:\n{result.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subtree",
        default="ImitationLearning",
        help="HF dataset subtree to mirror (e.g. ImitationLearning, RichInteraction)",
    )
    parser.add_argument("--gcs-prefix", required=True, help="Destination under gs://<bucket>/<prefix>.")
    parser.add_argument("--scratch-root", required=True, help="Local directory for downloads and extraction.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Check source and destination without GCS writes. May download tarballs."
    )
    parser.add_argument(
        "--revalidate-legacy",
        action="store_true",
        help="Download the original archive to verify existing leaves without a verifiable receipt. Never repair a published leaf.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N tarballs (smoke-testing)")
    parser.add_argument(
        "--shard-id",
        type=int,
        default=0,
        help="This job's shard index in [0, num_shards). Each job processes "
        "tarballs where index %% num_shards == shard_id.",
    )
    parser.add_argument(
        "--num-shards", type=int, default=1, help="Total number of shards (independent sbatch jobs cooperating)."
    )
    args = parser.parse_args()
    if not re.fullmatch(r"gs://[^/\s]+(?:/.*)?", args.gcs_prefix):
        parser.error("--gcs-prefix must start with gs://<bucket>")
    if not args.scratch_root.strip():
        parser.error("--scratch-root must name a local directory")
    if not 0 <= args.shard_id < args.num_shards or args.workers <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Check shard index, number of shards, workers and limit")
    _validate_path(args.gcs_prefix.removeprefix("gs://").rstrip("/"))

    preflight_gcs(args.gcs_prefix)
    Path(args.scratch_root).mkdir(parents=True, exist_ok=True)

    all_tarballs = list_tarballs(args.subtree)
    print(f"Found {len(all_tarballs)} tarballs under '{args.subtree}/'.", flush=True)
    tarballs = [t for i, t in enumerate(all_tarballs) if i % args.num_shards == args.shard_id]
    print(f"Shard {args.shard_id}/{args.num_shards}: handling {len(tarballs)} tarballs.", flush=True)
    if args.limit:
        tarballs = tarballs[: args.limit]
        print(f"--limit set: processing first {len(tarballs)} only.", flush=True)

    n_done = n_skipped = n_planned = n_failed = 0
    start = time.time()
    worker = functools.partial(
        transfer_one,
        scratch_root=args.scratch_root,
        gcs_prefix=args.gcs_prefix,
        dry_run=args.dry_run,
        revalidate_legacy=args.revalidate_legacy,
    )

    with mp.Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(worker, tarballs), 1):
            status = result["status"]
            if status in {"done", "resumed"}:
                n_done += 1
            elif status in {"would-upload", "would-resume"}:
                n_planned += 1
            elif status == "skipped":
                n_skipped += 1
            else:
                n_failed += 1
            total_elapsed = time.time() - start
            eta_h = (len(tarballs) - i) * total_elapsed / i / 3600
            tag = f"[{i:3d}/{len(tarballs)}] {status:7s} {result['elapsed_s']:>7.1f}s"
            stats = f"done={n_done} skipped={n_skipped} planned={n_planned} failed={n_failed}"
            timing = f"total={total_elapsed / 3600:.1f}h ETA={eta_h:.1f}h"
            line = f"{tag}  {stats}  {timing}  {result['tarball']}"
            if status == "failed":
                line += f"\n        error: {result.get('error', '?')}"
            print(line, flush=True)

    elapsed_h = (time.time() - start) / 3600
    print(
        f"\nFinished: {n_done} done, {n_skipped} skipped, {n_planned} planned, {n_failed} failed in {elapsed_h:.1f}h",
        flush=True,
    )
    if n_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
