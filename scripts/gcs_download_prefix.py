# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Parallel download of every object under a GCS prefix to a local directory.

Uses the google-cloud-storage Python client without requiring gcloud or gsutil.
Run on a host that can access both the bucket and the destination filesystem.

Downloads are resumable: an object whose local file already exists with the same
byte size is skipped, so a requeued job continues where it left off without
re-incurring egress.
"""

import argparse
import concurrent.futures
import os
import pathlib
import threading

from google.cloud import storage


def _relative_path(blob: storage.Blob, prefix: str, dest_task_prefix: str) -> str:
    """Object path relative to `prefix`, with `dest_task_prefix` prepended to the first segment.

    The first path segment is the per-task directory; `dest_task_prefix` renames it on write
    (e.g. "agibot_beta_" turns the 3cam dataset's `task_327/...` into `agibot_beta_task_327/...`
    so it merges into the composite tree, whose task dirs carry that prefix).
    """
    assert blob.name is not None
    relative_path = blob.name[len(prefix) :].lstrip("/")
    if dest_task_prefix and relative_path:
        first_segment, _, rest = relative_path.partition("/")
        relative_path = f"{dest_task_prefix}{first_segment}/{rest}" if rest else f"{dest_task_prefix}{first_segment}"
    return relative_path


def _download_one(blob: storage.Blob, prefix: str, dest_root: pathlib.Path, dest_task_prefix: str) -> int:
    """Download a single blob, preserving its path relative to the prefix. Returns bytes written (0 if skipped)."""
    # Zero-byte placeholder "directory" objects (name ends with "/") carry no data.
    # Buckets populated for the former gcsfuse mount carry one such marker per directory,
    # including nested ones; writing it as a file collides with the directory another
    # worker creates for the objects underneath it.
    assert blob.name is not None
    if blob.name.endswith("/"):
        return 0
    relative_path = _relative_path(blob, prefix, dest_task_prefix)
    if not relative_path:
        return 0
    local_path = dest_root / relative_path
    if local_path.exists() and local_path.stat().st_size == blob.size:
        return 0
    local_path.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temp sibling then atomically rename, so an interrupted job never
    # leaves a half-written file that the size-check would later treat as complete.
    temp_path = local_path.with_suffix(local_path.suffix + ".partial")
    blob.download_to_filename(str(temp_path))
    os.replace(temp_path, local_path)
    return blob.size or 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--prefix", required=True, help="Object name prefix (e.g. 'lerobot/MyDataset/').")
    parser.add_argument("--dest", required=True, help="Local destination root.")
    parser.add_argument("--project", default="YOUR-PROJECT")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--keep-segments",
        default=None,
        help="Comma-separated set of allowed second path segments (the per-task subdir, e.g. 'meta,data'); "
        "objects whose subdir is not listed are skipped. Default: download everything.",
    )
    parser.add_argument(
        "--dest-task-prefix",
        default="",
        help="String prepended to the first path segment (per-task dir) on write, to rename it (e.g. 'agibot_beta_').",
    )
    args = parser.parse_args()
    keep_segments = set(args.keep_segments.split(",")) if args.keep_segments else None

    dest_root = pathlib.Path(args.dest)
    dest_root.mkdir(parents=True, exist_ok=True)

    client = storage.Client(project=args.project)
    bucket = client.bucket(args.bucket)
    blobs = list(client.list_blobs(bucket, prefix=args.prefix))
    if keep_segments is not None:
        # Segment index 1 is the per-task subdir category (meta / data / videos / ...).
        def _subdir_segment(blob: storage.Blob) -> str | None:
            assert blob.name is not None
            segments = blob.name[len(args.prefix) :].lstrip("/").split("/")
            return segments[1] if len(segments) > 1 else None

        blobs = [blob for blob in blobs if _subdir_segment(blob) in keep_segments]
    total_objects = len(blobs)
    total_bytes = sum(blob.size or 0 for blob in blobs)
    print(
        f"found {total_objects} objects, {total_bytes / 1e9:.1f} GB under gs://{args.bucket}/{args.prefix}", flush=True
    )

    downloaded_objects = 0
    downloaded_bytes = 0
    progress_lock = threading.Lock()

    def _run(blob: storage.Blob) -> int:
        nonlocal downloaded_objects, downloaded_bytes
        written = _download_one(blob, args.prefix, dest_root, args.dest_task_prefix)
        with progress_lock:
            downloaded_objects += 1
            downloaded_bytes += written
            if downloaded_objects % 500 == 0 or downloaded_objects == total_objects:
                print(
                    f"  {downloaded_objects}/{total_objects} objects, {downloaded_bytes / 1e9:.1f} GB fetched",
                    flush=True,
                )
        return written

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for _ in executor.map(_run, blobs):
            pass

    # Validate against the expected object set (not a dest rglob): the destination may be a tree
    # this run only partially populates (e.g. meta/data merged into an existing composite tree).
    # Placeholder "directory" objects are not written, so exclude them from the expectation.
    missing = [
        blob.name
        for blob in blobs
        if not blob.name.endswith("/")
        and not (dest_root / _relative_path(blob, args.prefix, args.dest_task_prefix)).exists()
    ]
    print(
        f"DONE: {total_objects - len(missing)}/{total_objects} expected objects present under {dest_root}", flush=True
    )
    if missing:
        raise SystemExit(f"{len(missing)} expected objects missing locally, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
