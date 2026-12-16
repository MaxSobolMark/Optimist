"""Encode composite (3-camera FastWAM-layout) mp4s, or re-encode per-camera mp4s, for any LeRobot dataset tree.

For each episode in a dataset, reads the three source camera mp4s (top, bottom-left,
bottom-right per the dataset's resolved layout), composes them into one mp4 with the
same "fastwam" layout `lerobot_composite_video.compose_image_view` produces at training
time, writes it with `+faststart` so the moov atom sits at the file head, and uploads to GCS.

The source tree may be a local directory or a `gs://<bucket>/<prefix>` root. For a
`gs://` root the episode metadata is read straight from GCS and each episode's three
camera mp4s are downloaded into that episode's scratch dir right before encoding, so
local disk stays bounded to `--upload-workers` episodes at a time.

Works for both flat and nested dataset trees. Discovery (`--all-datasets`, local roots
only) walks down up to `--max-discovery-depth` levels looking for `meta/info.json`:

    RoboCOIN (depth 1):
        <root>/<dataset>/{meta,videos,data}/
    AgiBot (depth 3):
        <root>/<env>/<task>/<range>/{meta,videos,data}/

Per-episode pipeline:

    <dataset_root>/<rel>/videos/chunk-NNN/
        observation.images.<cam_top>/episode_NNNNNN.mp4
        observation.images.<cam_bl>/episode_NNNNNN.mp4
        observation.images.<cam_br>/episode_NNNNNN.mp4
                                                          │
                                                          ▼
    /tmp/encode_composite_videos/<run>/episode_NNNNNN/episode_NNNNNN.mp4
        (gs:// sources are first downloaded next to it; ffmpeg compose+faststart)
                                                          │
                                                          ▼
    gs://<bucket>/<gcs_prefix>/<rel>/videos/chunk-NNN/composite_<H>x<W>/episode_NNNNNN.mp4

`--mode per_camera` instead re-encodes each video file of the resolved camera triple on its own at
its training decode height and its camera's display aspect ratio, with square pixels, keeping every
packet timestamp, for both v2.1 (one file per episode) and v3.0 (packed) trees. Each output lands at
`gs://<bucket>/<gcs_prefix>/<dataset>/<path within the dataset>`; only `videos/` is written, so
`meta/` and `data/` must be copied next to it separately.

The work can be split across several hosts with `--num-episode-shards N` and
`--episode-shard-index i` (or `auto`, which reads the TPU host index from the GCE
metadata server and adds `--shard-index-offset`): host `i` encodes every episode whose
index satisfies `episode % N == i` in composite mode, or every video file whose
dataset-relative path satisfies `crc32(path) % N == i` in per-camera mode.

Set DEST_BUCKET to a bucket name you control. For GCS inputs, set SOURCE_BUCKET too.

Usage:
    # Encode one dataset (RoboCOIN — depth 1):
    uv run scripts/encode_composite_videos.py --dataset coffee-2 --bucket "$DEST_BUCKET"

    # Encode one AgiBot leaf (depth 3 path) from a local checkout:
    uv run scripts/encode_composite_videos.py \\
        --dataset CommercialSpaces/task_3400/313498_314085 \\
        --dataset-root /data/lerobot/ImitationLearning \\
        --bucket "$DEST_BUCKET" --gcs-prefix lerobot/ImitationLearning_composite

    # Discover and encode every dataset under a local root:
    uv run scripts/encode_composite_videos.py --all-datasets \\
        --dataset-root /data/lerobot/ImitationLearning --bucket "$DEST_BUCKET"

    # Read the sources straight from GCS, one shard per host of a 16-host pod:
    uv run scripts/encode_composite_videos.py --dataset coffee-2 \\
        --dataset-root "gs://$SOURCE_BUCKET/lerobot/RoboCOIN" \\
        --bucket "$DEST_BUCKET" --gcs-prefix lerobot/RoboCOIN_composite \\
        --num-episode-shards 16 --episode-shard-index auto

    # Re-encode each camera at its training decode height, splitting the files across two pods
    # of 64 and 8 hosts (pass offset 64 on the second):
    uv run scripts/encode_composite_videos.py --mode per_camera --crf 22 \\
        --dataset-root "gs://$SOURCE_BUCKET/lerobot" --dataset abc_130k \\
        --bucket "$DEST_BUCKET" --gcs-prefix lerobot \\
        --num-episode-shards 72 --episode-shard-index auto --shard-index-offset 0

    # Force a specific camera triple (bypass the heuristic resolver):
    uv run scripts/encode_composite_videos.py --dataset "$DATASET" --bucket "$DEST_BUCKET" \\
        --camera-override head_color,hand_left_color,hand_right_color

Idempotent: episodes (composite) or camera files (per-camera) whose GCS output already exists are
skipped (cheap probe via `bucket.blob(path).exists()`). Delete the GCS object to force re-encode.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import logging
from pathlib import Path
from pathlib import PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Literal
import urllib.request
import zlib

if TYPE_CHECKING:
    from etils import epath
    from google.cloud import storage

import tyro

# Defer storage and camera-layout imports so the ffmpeg helpers work in standalone conversion environments.

logger = logging.getLogger(__name__)


DEFAULT_DATASET_ROOT = "/data/hf_cache/datasets/robocoin_lerobot/RoboCOIN"
DEFAULT_GCS_PREFIX = "lerobot/RoboCOIN_composite"
DEFAULT_TMP_ROOT = "/tmp/encode_composite_videos"
DEFAULT_MAX_DISCOVERY_DEPTH = 5
GCS_URI_PREFIX = "gs://"
GCE_WORKER_NUMBER_URL = "http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number"


@dataclasses.dataclass(frozen=True)
class Args:
    bucket: str
    """GCS destination bucket name without gs:// or a path."""

    # ----- dataset selection -----
    dataset: str | None = None
    """Single dataset, given as a relative path under `--dataset-root` (e.g.
    `CommercialSpaces/task_3400/313498_314085` for AgiBot, or just `coffee-2`
    for RoboCOIN). Mutually exclusive with `--all-datasets` and `--datasets-file`."""
    all_datasets: bool = False
    """Recursively encode every dataset under `--dataset-root` whose camera
    layout resolves (logs a warning for each skipped dataset).
    Only supported for local roots."""
    datasets_file: str | None = None
    """File (local or `gs://`) listing one dataset per line, relative to `--dataset-root`. Mutually
    exclusive with `--dataset` and `--all-datasets`. In `per_camera` mode a line may add a
    `top,bottom-left,bottom-right` camera triple after a space, overriding `--camera-override` for
    that dataset (e.g. `abc_130k top,left,right`)."""
    dataset_root: str = DEFAULT_DATASET_ROOT
    """Root containing dataset directories: a local path or a `gs://<bucket>/<prefix>`
    URI. Local discovery walks down until it finds `<dir>/meta/info.json`, so both
    flat (RoboCOIN) and nested (AgiBot `<paradigm>/<env>/<task>/<range>`) trees work."""
    max_discovery_depth: int = DEFAULT_MAX_DISCOVERY_DEPTH
    """Cap on recursive walk depth during `--all-datasets` discovery."""
    camera_override: str | None = None
    """Comma-separated `top,bottom-left,bottom-right` camera names that bypass
    the heuristic resolver. Useful when a dataset uses naming the heuristic
    can't match (e.g. `head_color,hand_left_color,hand_right_color`)."""

    # ----- episode sharding across hosts -----
    num_episode_shards: int = 1
    """Number of hosts splitting the work. In composite mode episode `ep` belongs to shard
    `ep % num_episode_shards`; in `per_camera` mode a video file belongs to shard
    `crc32(<path within its dataset>) % num_episode_shards`."""
    episode_shard_index: str = "0"
    """Which shard this process encodes: an integer in `[0, num_episode_shards)`,
    or `auto` for the TPU host index from the GCE metadata server plus `--shard-index-offset`."""
    shard_index_offset: int = 0
    """Added to the host index that `--episode-shard-index auto` reads, so several pods can split one
    job: pod `k` passes the total host count of the pods before it."""

    # ----- composite layout -----
    composite_height: int = 320
    composite_width: int = 384
    """Output height x width in pixels. Top tile is `(W, H/2)`, bottom tiles are `(W/2, H/2)` each.
    Composite mode only."""

    # ----- encoder -----
    encoder: str = "x264"
    """`x264` (libx264, CPU; CRF mode) or `nvenc` (h264_nvenc, GPU; CQ mode). `per_camera` mode always
    uses x264."""
    crf: int = 23
    """Constant-rate-factor / CQ value. Lower = higher quality + bigger files."""
    preset: str = "medium"
    """ffmpeg preset. For x264: ultrafast..placebo. For nvenc: p1..p7."""

    # ----- GCS / IO -----
    gcs_prefix: str = DEFAULT_GCS_PREFIX
    tmp_root: str = DEFAULT_TMP_ROOT
    """Parent of a unique scratch directory for each run. Only that directory is removed."""
    upload_workers: int = 16
    """Thread-pool size for the encode + upload pipeline: within one dataset in composite mode,
    across all datasets in `per_camera` mode."""
    log_every: int = 50

    # ----- per-camera re-encode -----
    mode: Literal["composite", "per_camera"] = "composite"
    """`composite` tiles the three cameras into one mp4 per episode. `per_camera` re-encodes each
    video file of the resolved camera triple on its own (the top camera at `top_camera_height`, the
    wrists at `wrist_camera_height`, each at its camera's display aspect ratio) and uploads it to
    `gs://<bucket>/<gcs_prefix>/<dataset>/<its path within the dataset>`, next to a
    `videos/per_camera_video_encoding.json` recording the settings. It writes only videos, handles both
    one-file-per-episode (v2.1) and packed (v3.0) trees, keeps every packet timestamp, and requires a
    `gs://` `--dataset-root`."""
    top_camera_height: int = 384
    """Height of the re-encoded top camera: the height of `CameraCropConfig.min_box_shape` for a 192x256
    tile at minimum crop scale 0.5, so for a camera at least as wide as 4:3 no top crop window of scale 0.5
    or more is upsampled. Its width follows the camera's display aspect ratio with square pixels, so the
    whole field of view is kept."""
    wrist_camera_height: int = 226
    """Height of the re-encoded wrist cameras, for minimum crop scale 0.85; stored like the top camera."""
    keyframe_interval: int = 30
    """Frames between keyframes of a per-camera re-encode, so a sparse frame read decodes at most this many."""

    # ----- safety / debug -----
    dry_run: bool = False
    """Resolve cameras and list episodes (composite) or camera files (`per_camera`), but write
    nothing to GCS."""
    overwrite: bool = False
    """Re-encode + re-upload even if the GCS object exists. Shard 0 of a `per_camera` run always
    rewrites `per_camera_video_encoding.json`."""


# =============================================================================
# Source location (local directory or GCS prefix)
# =============================================================================


@dataclasses.dataclass(frozen=True)
class GcsSourceDataset:
    """One dataset's source tree in GCS: `gs://<bucket.name>/<dataset_prefix>/`."""

    bucket: storage.Bucket
    dataset_prefix: str

    def blob_for(self, relative_path: PurePosixPath) -> storage.Blob:
        return self.bucket.blob(f"{self.dataset_prefix}/{relative_path}")


def _split_gcs_uri(uri: str) -> tuple[str, str]:
    """Split `gs://<bucket>/<prefix>` into `(bucket, prefix)`; the prefix has no surrounding slashes."""
    if not uri.startswith(GCS_URI_PREFIX):
        raise ValueError(f"Expected a gs:// URI, got {uri!r}")
    bucket_name, _, prefix = uri[len(GCS_URI_PREFIX) :].partition("/")
    if not bucket_name:
        raise ValueError(f"gs:// URI has no bucket name: {uri!r}")
    return bucket_name, prefix.strip("/")


# =============================================================================
# Episode discovery
# =============================================================================


def _read_episode_lengths(dataset_dir: epath.Path) -> dict[int, int]:
    """Return {episode_index: length} from `meta/episodes.jsonl`."""
    episode_lengths: dict[int, int] = {}
    for raw_line in (dataset_dir / "meta" / "episodes.jsonl").read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        record = json.loads(line)
        episode_lengths[int(record["episode_index"])] = int(record["length"])
    if not episode_lengths:
        raise ValueError(f"No episodes listed in {dataset_dir / 'meta' / 'episodes.jsonl'}")
    return episode_lengths


def _video_relative_path(cam: str, episode_index: int, chunks_size: int) -> PurePosixPath:
    # Mirror `LeRobotDatasetMetadata.get_video_file_path`: episodes are stored
    # in `chunk-{ep // chunks_size:03d}` subdirs (default `chunks_size=1000`).
    # Datasets larger than `chunks_size` have multiple chunk dirs.
    chunk_idx = episode_index // chunks_size
    return (
        PurePosixPath("videos")
        / f"chunk-{chunk_idx:03d}"
        / f"observation.images.{cam}"
        / f"episode_{episode_index:06d}.mp4"
    )


# =============================================================================
# ffmpeg composition
# =============================================================================


def _build_filter_graph(height: int, width: int, tile_layout: Literal["fastwam", "row"] = "fastwam") -> str:
    """ffmpeg filter graph composing inputs `0:v`, `1:v`, `2:v` into one `height` x `width` frame `[out]`.

    Mirrors `lerobot_composite_video.compose_image_view` for the same `ImageViewConfig.tile_layout`:

    "fastwam":
        top      → cam[0] resized to (W, H/2)
        bot-left → cam[1] resized to (W/2, H/2)
        bot-right→ cam[2] resized to (W/2, H/2)
    Then bottom tiles `hstack` and top/bottom `vstack`.

    "row": all three cameras resized to (W/3, H) and `hstack`ed in input order.

    The layout must match the consuming view's `tile_layout`: a composite tiled one way and split
    the other decodes without error into wrong camera tiles.
    """
    scaled_tiles = ""
    for index in range(3):
        tile_width, tile_height = _tile_size(height, width, index, tile_layout)
        scaled_tiles += f"[{index}:v]scale={tile_width}:{tile_height}:flags=bilinear[t{index}];"
    if tile_layout == "row":
        return scaled_tiles + "[t0][t1][t2]hstack=inputs=3[out]"
    return scaled_tiles + "[t1][t2]hstack=inputs=2[bot];[t0][bot]vstack=inputs=2[out]"


def _tile_size(
    height: int, width: int, camera_index: int, tile_layout: Literal["fastwam", "row"] = "fastwam"
) -> tuple[int, int]:
    """`(width, height)` in pixels of input `camera_index`'s tile in `_build_filter_graph`'s composite.

    Lets a caller pre-scale each camera to its tile before composing, which makes the graph's own
    scale a no-op.
    """
    if tile_layout == "row":
        return width // 3, height
    if camera_index == 0:
        return width, height // 2
    return width // 2, height // 2


def _encoder_args(encoder: str, crf: int, preset: str) -> list[str]:
    if encoder == "x264":
        # Cap libx264 to a single thread. These encoders run one ffmpeg per ThreadPool worker, so
        # parallelism already comes from the pool. Letting each ffmpeg auto-thread to the node's full
        # core count oversubscribes shared SLURM nodes (pool_size x core_count threads), and ffmpeg's
        # internal sync then futex-deadlocks on the last few files.
        return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", "1"]
    if encoder == "nvenc":
        # NVENC has no CRF mode; CQ is the analogue. `-rc vbr` lets the
        # encoder adapt bitrate to hit the CQ target.
        nvenc_preset = preset if preset.startswith("p") else "p4"
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            nvenc_preset,
            "-rc",
            "vbr",
            "-cq",
            str(crf),
            "-pix_fmt",
            "yuv420p",
        ]
    raise ValueError(f"Unknown encoder: {encoder!r} (expected 'x264' or 'nvenc')")


def _encode_one_episode(
    top_path: Path,
    bl_path: Path,
    br_path: Path,
    out_path: Path,
    *,
    height: int,
    width: int,
    encoder: str,
    crf: int,
    preset: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filter_complex = _build_filter_graph(height, width)
    # Cap every ffmpeg thread source to 1 — the decoder before each -i, the filter graph
    # (-filter_complex_threads), and the encoder (-threads in _encoder_args) are independent
    # sources. The decoders alone spawn dozens of threads, so capping only the encoder/filter is
    # not enough (see _encoder_args for why uncapped threading deadlocks on shared nodes).
    input_args: list[str] = []
    for source_path in (top_path, bl_path, br_path):
        input_args += ["-threads", "1", "-i", str(source_path)]
    cmd: list[str] = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-filter_complex_threads",
        "1",
        *input_args,
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        *_encoder_args(encoder, crf, preset),
        "-an",
        # `+faststart` rewrites the moov atom to the file head after the encode completes, so a
        # reader fetches the box with its very first byte range instead of seeking to the tail.
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (rc={result.returncode}) for {out_path.name}:\ncmd={' '.join(cmd)}\nstderr={result.stderr}"
        )


# =============================================================================
# Per-dataset driver
# =============================================================================


def _gcs_object_name(
    prefix: str,
    dataset: str,
    height: int,
    width: int,
    episode_index: int,
    chunks_size: int,
) -> str:
    chunk_idx = episode_index // chunks_size
    return (
        f"{prefix.rstrip('/')}/{dataset}/videos/chunk-{chunk_idx:03d}/"
        f"composite_{height}x{width}/episode_{episode_index:06d}.mp4"
    )


def _encode_and_upload_episode(
    *,
    episode_index: int,
    source: Path | GcsSourceDataset,
    layout: tuple[str, str, str],
    tmp_dir: Path,
    bucket_obj: storage.Bucket,
    object_name: str,
    height: int,
    width: int,
    encoder: str,
    crf: int,
    preset: str,
    overwrite: bool,
    chunks_size: int,
) -> tuple[int, str]:
    """Encode + upload one episode. Returns (episode_index, status).

    `source` is the dataset directory for a local root, or the GCS prefix for a
    `gs://` root; in the latter case the three camera mp4s are downloaded into
    this episode's scratch dir first and removed together with the output.
    """
    blob = bucket_obj.blob(object_name)
    if not overwrite and blob.exists():
        return episode_index, "skip-exists"

    episode_name = f"episode_{episode_index:06d}"
    episode_tmp_dir = tmp_dir / episode_name
    relative_paths = [_video_relative_path(cam, episode_index, chunks_size) for cam in layout]
    source_blobs: list[storage.Blob] = []
    if isinstance(source, GcsSourceDataset):
        source_blobs = [source.blob_for(relative_path) for relative_path in relative_paths]
        for source_blob, relative_path in zip(source_blobs, relative_paths, strict=True):
            if not source_blob.exists():
                logger.error(
                    "Missing camera input gs://%s/%s/%s", source.bucket.name, source.dataset_prefix, relative_path
                )
                return episode_index, "error-missing-source"
        source_paths = [episode_tmp_dir / f"{relative_path.parent.name}.mp4" for relative_path in relative_paths]
    else:
        source_paths = [source / relative_path for relative_path in relative_paths]
        for path in source_paths:
            if not path.is_file():
                logger.error("Missing camera input %s", path)
                return episode_index, "error-missing-source"

    out_path = episode_tmp_dir / f"{episode_name}.mp4"
    try:
        episode_tmp_dir.mkdir(parents=True, exist_ok=True)
        if source_blobs:
            for source_blob, source_path in zip(source_blobs, source_paths, strict=True):
                source_blob.download_to_filename(str(source_path))
        top_path, bl_path, br_path = source_paths
        _encode_one_episode(
            top_path,
            bl_path,
            br_path,
            out_path,
            height=height,
            width=width,
            encoder=encoder,
            crf=crf,
            preset=preset,
        )
        blob.upload_from_filename(str(out_path), content_type="video/mp4")
        return episode_index, "ok"
    finally:
        shutil.rmtree(episode_tmp_dir, ignore_errors=True)


def _parse_camera_override(value: str | None) -> tuple[str, str, str] | None:
    """Parse a `--camera-override top,bl,br` string into a 3-tuple."""
    if value is None:
        return None
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 3 or any(not p for p in parts):
        raise ValueError(f"--camera-override must be exactly three comma-separated names, got {value!r}")
    return parts[0], parts[1], parts[2]


def encode_dataset(
    args: Args,
    dataset: str,
    bucket_obj: storage.Bucket,
    *,
    source_bucket: storage.Bucket | None,
    episode_shard_index: int,
) -> dict[str, int]:
    """Encode this shard's episodes of `dataset`. Returns a status histogram.

    `source_bucket` is the bucket named by a `gs://` `--dataset-root`, or None
    for a local root.
    """
    from etils import epath

    from optimist_data import camera_layout

    dataset_dir = epath.Path(args.dataset_root) / dataset
    if not (dataset_dir / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Dataset directory not found (no meta/info.json): {dataset_dir}")
    source: Path | GcsSourceDataset
    if source_bucket is None:
        source = Path(args.dataset_root) / dataset
    else:
        _, root_prefix = _split_gcs_uri(args.dataset_root)
        source = GcsSourceDataset(bucket=source_bucket, dataset_prefix=f"{root_prefix}/{dataset}".strip("/"))

    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    layout = camera_layout.resolve_camera_layout_from_features(
        info.get("features", {}),
        camera_override=_parse_camera_override(args.camera_override),
    )
    if layout is None:
        if not args.all_datasets:
            raise ValueError(f"[{dataset}] no resolvable camera triple in {dataset_dir / 'meta' / 'info.json'}")
        logger.warning("[%s] no resolvable camera triple — skipping dataset", dataset)
        return {"skip-no-layout": 1}

    chunks_size = int(info.get("chunks_size", 1000))
    episode_lengths = _read_episode_lengths(dataset_dir)
    episode_indices = [ep for ep in sorted(episode_lengths) if ep % args.num_episode_shards == episode_shard_index]
    logger.info(
        "[%s] layout=%s episodes=%d (shard %d/%d of %d total) chunks_size=%d composite=%dx%d encoder=%s source=%s",
        dataset,
        layout,
        len(episode_indices),
        episode_shard_index,
        args.num_episode_shards,
        len(episode_lengths),
        chunks_size,
        args.composite_height,
        args.composite_width,
        args.encoder,
        dataset_dir,
    )
    if args.dry_run:
        return {"dry-run": len(episode_indices)}

    Path(args.tmp_root).mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    last_log = time.time()
    completed = 0
    with tempfile.TemporaryDirectory(dir=args.tmp_root) as run_dir:
        tmp_dir = Path(run_dir)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.upload_workers) as executor:
            futures = [
                executor.submit(
                    _encode_and_upload_episode,
                    episode_index=ep,
                    source=source,
                    layout=layout,
                    tmp_dir=tmp_dir,
                    bucket_obj=bucket_obj,
                    object_name=_gcs_object_name(
                        args.gcs_prefix,
                        dataset,
                        args.composite_height,
                        args.composite_width,
                        ep,
                        chunks_size,
                    ),
                    height=args.composite_height,
                    width=args.composite_width,
                    encoder=args.encoder,
                    crf=args.crf,
                    preset=args.preset,
                    overwrite=args.overwrite,
                    chunks_size=chunks_size,
                )
                for ep in episode_indices
            ]
            for future in concurrent.futures.as_completed(futures):
                _, status = future.result()
                counts[status] = counts.get(status, 0) + 1
                completed += 1
                if completed % args.log_every == 0 and time.time() - last_log > 5:
                    elapsed = time.time() - last_log
                    rate = args.log_every / elapsed
                    logger.info(
                        "[%s] %d/%d (%.1f ep/s) status=%s",
                        dataset,
                        completed,
                        len(episode_indices),
                        rate,
                        dict(sorted(counts.items())),
                    )
                    last_log = time.time()

    return counts


# =============================================================================
# Per-camera re-encode
# =============================================================================


def _display_aspect_shape(height: int, display_shape: tuple[float, float]) -> tuple[int, int]:
    """(height, width) at `height` with the aspect ratio of `display_shape` (height, width), the width rounded to
    an even number as 4:2:0 video requires."""
    display_height, display_width = display_shape
    return height, 2 * round(height * display_width / display_height / 2)


def _video_display_shape(path: Path) -> tuple[float, float]:
    """(height, width) of the video at `path` as displayed: its stored height, and its stored width times its
    sample aspect ratio."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,sample_aspect_ratio",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    (stream,) = json.loads(result.stdout)["streams"]
    sample_aspect_ratio = stream.get("sample_aspect_ratio", "1:1")
    numerator, _, denominator = sample_aspect_ratio.partition(":")
    # FFmpeg reports an unknown sample aspect ratio as 0:1 or N/A; both mean square pixels.
    if not numerator.isdigit() or not denominator.isdigit() or int(numerator) == 0 or int(denominator) == 0:
        pixel_aspect_ratio = 1.0
    else:
        pixel_aspect_ratio = int(numerator) / int(denominator)
    return float(stream["height"]), float(stream["width"]) * pixel_aspect_ratio


def _per_camera_encode_command(
    source_path: Path,
    out_path: Path,
    *,
    shape: tuple[int, int],
    crf: int,
    preset: str,
    keyframe_interval: int,
) -> list[str]:
    """ffmpeg command re-encoding one camera video at `shape` with square pixels, frame for frame.

    The scale uses the same bilinear filter as the training loader's decode-time resize (torchcodec's
    `Resize`, swscale bilinear). `setsar=1` marks the pixels square, so a `shape` at the camera's display
    aspect ratio is also how the video displays. `-vsync passthrough` keeps every source timestamp, which
    packed v3.0 files need: the loader finds an episode's frames by its `from_timestamp` within the file.
    """
    height, width = shape
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "1",
        "-i",
        str(source_path),
        "-vf",
        f"scale={width}:{height}:flags=bilinear,setsar=1",
        "-filter_threads",
        "1",
        "-vsync",
        "passthrough",
        *_encoder_args("x264", crf, preset),
        "-g",
        str(keyframe_interval),
        "-keyint_min",
        str(keyframe_interval),
        "-sc_threshold",
        "0",
        "-an",
        "-movflags",
        "+faststart",
        str(out_path),
    ]


def _packet_timestamps(path: Path) -> list[float]:
    """Sorted presentation timestamps (seconds) of every video packet in `path`."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(float(line.split(",")[0]) for line in result.stdout.split())


@dataclasses.dataclass(frozen=True)
class _CameraVideo:
    """One source camera video of a per-camera re-encode and where its output goes."""

    source: GcsSourceDataset
    relative_path: PurePosixPath
    """Path of the video within its source dataset."""
    height: int
    """Height to re-encode at; the width follows the camera's display aspect ratio."""
    display_shape: tuple[float, float] | None
    """The camera's (height, width) as displayed, for videos that do not record it; None reads it from the
    source video."""
    object_name: str
    """Destination object in `--bucket`."""


def _camera_video_paths(source: GcsSourceDataset, cameras: tuple[str, str, str]) -> list[tuple[str, PurePosixPath]]:
    """(camera, path relative to the dataset) of every mp4 of `cameras` under the dataset's `videos/`.

    Matches the camera directory anywhere in the path, which covers both the v2.1 layout
    (`videos/chunk-NNN/observation.images.<cam>/episode_NNNNNN.mp4`) and the v3.0 one
    (`videos/observation.images.<cam>/chunk-NNN/file-NNN.mp4`). Paths come in GCS listing order,
    which is lexicographic.
    """
    camera_by_directory = {f"observation.images.{camera}": camera for camera in cameras}
    dataset_prefix = f"{source.dataset_prefix}/"
    paths = []
    for blob in source.bucket.list_blobs(prefix=f"{dataset_prefix}videos/"):
        if not blob.name.endswith(".mp4"):
            continue
        relative_path = PurePosixPath(blob.name[len(dataset_prefix) :])
        path_cameras = {camera_by_directory[part] for part in relative_path.parts if part in camera_by_directory}
        if len(path_cameras) > 1:
            raise ValueError(f"{blob.name} lies under the directories of several cameras: {sorted(path_cameras)}")
        if path_cameras:
            (camera,) = path_cameras
            paths.append((camera, relative_path))
    required = set(cameras)
    missing = required.difference(camera for camera, _ in paths)
    if missing:
        raise FileNotFoundError(f"{source.dataset_prefix}: no source videos for cameras {sorted(missing)}")
    # A v2.1 episode has a file for every camera. Packed v3.0 file boundaries can differ by camera.
    episode_cameras: dict[str, set[str]] = {}
    for camera, path in paths:
        if path.name.startswith("episode_"):
            episode_cameras.setdefault(path.name, set()).add(camera)
    for episode, present in episode_cameras.items():
        missing = required - present
        if missing:
            raise FileNotFoundError(f"{source.dataset_prefix}/{episode}: missing camera videos {sorted(missing)}")
    return paths


def _reencode_and_upload_camera_video(
    video: _CameraVideo, *, tmp_dir: Path, bucket_obj: storage.Bucket, args: Args
) -> str:
    """Re-encode one camera video and upload it; return its status.

    The output is uploaded only if it has as many packets as the source and every sorted packet
    timestamp is within 1 us of the source's. Failures (ffmpeg error, timestamp mismatch, any
    exception) are returned as `error-*` statuses rather than raised, so one bad file does not stop a
    pod-wide job; `main` exits non-zero when any file fails.
    """
    from google.cloud.storage.retry import DEFAULT_RETRY

    blob = bucket_obj.blob(video.object_name)
    if not args.overwrite and blob.exists():
        return "skip-exists"
    work_dir = Path(tempfile.mkdtemp(dir=tmp_dir))
    source_path = work_dir / "source.mp4"
    out_path = work_dir / video.relative_path.name
    try:
        # Packed v3.0 camera files reach ~500 MB, past the client's default 120 s retry deadline.
        video.source.blob_for(video.relative_path).download_to_filename(
            str(source_path), timeout=600, retry=DEFAULT_RETRY.with_deadline(1800)
        )
        display_shape = video.display_shape if video.display_shape is not None else _video_display_shape(source_path)
        command = _per_camera_encode_command(
            source_path,
            out_path,
            shape=_display_aspect_shape(video.height, display_shape),
            crf=args.crf,
            preset=args.preset,
            keyframe_interval=args.keyframe_interval,
        )
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            logger.error("ffmpeg failed (rc=%d) for %s: %s", result.returncode, video.relative_path, result.stderr)
            return "error-ffmpeg"
        source_timestamps = _packet_timestamps(source_path)
        output_timestamps = _packet_timestamps(out_path)
        timestamps_match = len(source_timestamps) == len(output_timestamps) and all(
            abs(source_timestamp - output_timestamp) <= 1e-6
            for source_timestamp, output_timestamp in zip(source_timestamps, output_timestamps, strict=True)
        )
        if not timestamps_match:
            logger.error(
                "timestamps differ for %s: %d source frames, %d output frames",
                video.relative_path,
                len(source_timestamps),
                len(output_timestamps),
            )
            return "error-timestamps"
        blob.upload_from_filename(
            str(out_path), content_type="video/mp4", timeout=600, retry=DEFAULT_RETRY.with_deadline(1800)
        )
        return "ok"
    except Exception:
        logger.exception("re-encode failed for %s", video.relative_path)
        return "error-exception"
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _plan_dataset_per_camera(
    args: Args,
    dataset_line: str,
    bucket_obj: storage.Bucket,
    *,
    source_bucket: storage.Bucket,
    shard_index: int,
) -> list[_CameraVideo]:
    """This shard's camera videos of the dataset named by `dataset_line`.

    `dataset_line` is `<dataset>` or `<dataset> <top>,<bottom-left>,<bottom-right>`, the camera triple
    overriding `--camera-override`; a dataset whose camera triple does not resolve raises ValueError.
    Files are assigned to shards by a hash of their path, so every host lists the dataset on its own.
    A dataset with `meta/camera_intrinsics.jsonl` (ABC) takes each episode's camera display shapes from it,
    since its videos were stored at one size whatever aspect ratio their cameras recorded at; every other
    dataset's videos record their own. Shard 0 also writes `videos/per_camera_video_encoding.json` next to
    the outputs, recording the encode settings. It stays out of `meta/`, whose objects fingerprint a
    dataset's cached shard eligibility.
    """
    from etils import epath

    from optimist_data import camera_layout

    dataset, _, line_camera_override = dataset_line.partition(" ")
    dataset_dir = epath.Path(args.dataset_root) / dataset
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    layout = camera_layout.resolve_camera_layout_from_features(
        info.get("features", {}),
        camera_override=_parse_camera_override(line_camera_override.strip() or args.camera_override),
    )
    if layout is None:
        raise ValueError(f"[{dataset}] no resolvable camera triple in {dataset_dir / 'meta' / 'info.json'}")
    _, root_prefix = _split_gcs_uri(args.dataset_root)
    source = GcsSourceDataset(bucket=source_bucket, dataset_prefix=f"{root_prefix}/{dataset}".strip("/"))
    height_by_camera = dict(
        zip(layout, (args.top_camera_height, args.wrist_camera_height, args.wrist_camera_height), strict=True)
    )
    episode_display_shapes = None
    if (dataset_dir / "meta" / "camera_intrinsics.jsonl").exists():
        from optimist_data import abc_lerobot_dataset

        episode_display_shapes = abc_lerobot_dataset.read_camera_display_shapes(str(dataset_dir))

    def display_shape(camera: str, relative_path: PurePosixPath) -> tuple[float, float] | None:
        if episode_display_shapes is None:
            return None
        episode_match = re.fullmatch(r"episode_(\d+)\.mp4", relative_path.name)
        if episode_match is None:
            raise ValueError(f"[{dataset}] {relative_path} is not a per-episode video, so its calibration is unknown.")
        return episode_display_shapes.shape(f"observation.images.{camera}", int(episode_match.group(1)))

    # Validate the full listing before sharding or writing the encoding settings.
    paths = _camera_video_paths(source, layout)
    output_prefix = f"{args.gcs_prefix.rstrip('/')}/{dataset}"
    if shard_index == 0 and not args.dry_run:
        encoding = {
            "source": f"{args.dataset_root.rstrip('/')}/{dataset}",
            "camera_heights": height_by_camera,
            "width": "display aspect ratio of each camera, square pixels",
            "display_shapes": "meta/camera_intrinsics.jsonl" if episode_display_shapes is not None else "video header",
            "codec": "libx264",
            "crf": args.crf,
            "preset": args.preset,
            "keyframe_interval": args.keyframe_interval,
            "scale_flags": "bilinear",
        }
        bucket_obj.blob(f"{output_prefix}/videos/per_camera_video_encoding.json").upload_from_string(
            json.dumps(encoding, indent=2), content_type="application/json"
        )
    return [
        _CameraVideo(
            source=source,
            relative_path=relative_path,
            height=height_by_camera[camera],
            display_shape=display_shape(camera, relative_path),
            object_name=f"{output_prefix}/{relative_path}",
        )
        for camera, relative_path in paths
        if zlib.crc32(str(relative_path).encode()) % args.num_episode_shards == shard_index
    ]


def _encode_datasets_per_camera(
    args: Args,
    dataset_lines: list[str],
    bucket_obj: storage.Bucket,
    *,
    source_bucket: storage.Bucket,
    shard_index: int,
) -> dict[str, int]:
    """Re-encode this shard's camera videos of every dataset in one pool. Returns a status histogram.

    `dataset_lines` are `--datasets-file` lines (see `_plan_dataset_per_camera`). One pool across
    datasets keeps every encoder busy: a shard holds only a few files of each small dataset (one
    AgiBot-Beta `<task>_sNN` dataset, one RoboCOIN repo), so a pool per dataset would idle on its tail.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as planner:
        videos_per_dataset = planner.map(
            lambda dataset_line: _plan_dataset_per_camera(
                args, dataset_line, bucket_obj, source_bucket=source_bucket, shard_index=shard_index
            ),
            dataset_lines,
        )
        videos = [video for dataset_videos in videos_per_dataset for video in dataset_videos]
    logger.info("Shard %d: %d camera videos across %d datasets", shard_index, len(videos), len(dataset_lines))
    if args.dry_run:
        return {"dry-run": len(videos)}

    Path(args.tmp_root).mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    start = time.time()
    with tempfile.TemporaryDirectory(dir=args.tmp_root) as run_dir:
        tmp_dir = Path(run_dir)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.upload_workers) as executor:
            futures = [
                executor.submit(
                    _reencode_and_upload_camera_video, video, tmp_dir=tmp_dir, bucket_obj=bucket_obj, args=args
                )
                for video in videos
            ]
            for completed, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                status = future.result()
                counts[status] = counts.get(status, 0) + 1
                if completed % args.log_every == 0 or completed == len(futures):
                    logger.info(
                        "%d/%d in %.0fs status=%s",
                        completed,
                        len(futures),
                        time.time() - start,
                        dict(sorted(counts.items())),
                    )
    return counts


# =============================================================================
# CLI
# =============================================================================


def _discover_datasets(dataset_root: str, max_depth: int = DEFAULT_MAX_DISCOVERY_DEPTH) -> list[str]:
    """Walk `dataset_root` up to `max_depth` levels deep and return every
    subdirectory (as a path relative to `dataset_root`) that directly contains
    `meta/info.json`. Stops descending into a subtree once a dataset is found
    there — datasets don't nest inside other datasets.

    This handles both flat RoboCOIN layouts (depth 1) and nested AgiBot
    layouts (depth 3: `<env>/<task>/<range>`). Local roots only."""
    if dataset_root.startswith(GCS_URI_PREFIX):
        raise ValueError(f"--all-datasets discovery only supports local roots, got {dataset_root!r}; pass --dataset")
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    out: list[str] = []

    def walk(current: Path, depth: int) -> None:
        if (current / "meta" / "info.json").is_file():
            out.append(str(current.relative_to(root)))
            return
        if depth >= max_depth:
            return
        for child in sorted(current.iterdir()):
            if child.is_dir():
                walk(child, depth + 1)

    walk(root, 0)
    return out


def _gce_worker_index() -> int:
    """TPU host index of this VM, from the `agent-worker-number` GCE metadata attribute."""
    request = urllib.request.Request(GCE_WORKER_NUMBER_URL, headers={"Metadata-Flavor": "Google"})
    return int(urllib.request.urlopen(request, timeout=10).read().decode().strip())


def _resolve_episode_shard_index(args: Args) -> int:
    if args.num_episode_shards < 1:
        raise ValueError(f"--num-episode-shards must be >= 1, got {args.num_episode_shards}")
    if args.episode_shard_index == "auto":
        shard_index = args.shard_index_offset + _gce_worker_index()
    else:
        try:
            shard_index = int(args.episode_shard_index)
        except ValueError as e:
            raise ValueError(
                f"--episode-shard-index must be an integer or 'auto', got {args.episode_shard_index!r}"
            ) from e
    if not 0 <= shard_index < args.num_episode_shards:
        raise ValueError(
            f"--episode-shard-index {shard_index} is outside [0, {args.num_episode_shards}) "
            f"(from --episode-shard-index {args.episode_shard_index!r})"
        )
    return shard_index


def _encode_datasets_composite(
    args: Args,
    datasets: list[str],
    bucket_obj: storage.Bucket,
    *,
    source_bucket: storage.Bucket | None,
    episode_shard_index: int,
) -> dict[str, int]:
    """Encode each dataset's composites in turn; a failing dataset is logged and counted, not raised."""
    overall: dict[str, int] = {}
    for dataset in datasets:
        ds_start = time.time()
        try:
            counts = encode_dataset(
                args,
                dataset,
                bucket_obj,
                source_bucket=source_bucket,
                episode_shard_index=episode_shard_index,
            )
        except Exception:
            logger.exception("[%s] failed", dataset)
            overall["dataset-error"] = overall.get("dataset-error", 0) + 1
            continue
        for status, count in counts.items():
            overall[status] = overall.get(status, 0) + count
        logger.info(
            "[%s] DONE in %.1fs status=%s",
            dataset,
            time.time() - ds_start,
            dict(sorted(counts.items())),
        )
    return overall


def main(args: Args) -> int:
    if not args.bucket.strip() or "/" in args.bucket:
        raise SystemExit("--bucket must be a destination bucket name without gs:// or a path")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    num_selections = (args.dataset is not None) + args.all_datasets + (args.datasets_file is not None)
    if num_selections != 1:
        raise SystemExit("Provide exactly one of --dataset <name>, --all-datasets or --datasets-file <path>")
    if args.mode == "per_camera" and not args.dataset_root.startswith(GCS_URI_PREFIX):
        raise SystemExit(f"--mode per_camera needs a gs:// --dataset-root, got {args.dataset_root!r}")

    episode_shard_index = _resolve_episode_shard_index(args)
    logger.info("Episode shard %d of %d", episode_shard_index, args.num_episode_shards)

    if args.dataset is not None:
        datasets = [args.dataset]
    elif args.datasets_file is not None:
        from etils import epath

        datasets = [line.strip() for line in epath.Path(args.datasets_file).read_text().splitlines() if line.strip()]
        if not datasets:
            raise SystemExit(f"No datasets listed in {args.datasets_file}")
        logger.info("Read %d datasets from %s", len(datasets), args.datasets_file)
    else:
        datasets = _discover_datasets(args.dataset_root, args.max_discovery_depth)
        logger.info("Discovered %d datasets under %s", len(datasets), args.dataset_root)

    from google.cloud import storage

    client = storage.Client()
    bucket_obj = client.bucket(args.bucket)
    source_bucket: storage.Bucket | None = None
    if args.dataset_root.startswith(GCS_URI_PREFIX):
        source_bucket_name, _ = _split_gcs_uri(args.dataset_root)
        source_bucket = client.bucket(source_bucket_name)

    overall_start = time.time()
    if args.mode == "per_camera":
        assert source_bucket is not None
        overall = _encode_datasets_per_camera(
            args, datasets, bucket_obj, source_bucket=source_bucket, shard_index=episode_shard_index
        )
    else:
        overall = _encode_datasets_composite(
            args, datasets, bucket_obj, source_bucket=source_bucket, episode_shard_index=episode_shard_index
        )

    logger.info(
        "ALL DONE in %.1fs status=%s",
        time.time() - overall_start,
        dict(sorted(overall.items())),
    )
    num_errors = sum(
        count for status, count in overall.items() if status.endswith("error") or status.startswith("error")
    )
    return 0 if num_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main(tyro.cli(Args)))
