# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Encode v3.0 LeRobot composite (3-camera FastWAM-layout) mp4s.

LeRobot v3.0 packs many episodes per shared `file-NNN.mp4`. This composites the three source
camera streams of each `(chunk, file)` into one composite shared mp4 with the same FastWAM layout
`_compose_image_view` produces at training time (top = cam[0], bottom-left = cam[1],
bottom-right = cam[2]). The composite preserves the source frame timeline, so each episode's
`from_timestamp` (in `meta/episodes`) stays valid and the loader's v3 composite read path locates
`<videos>/composite_<H>x<W>/chunk-NNN/file-FFF.mp4` by the episode's first-camera (chunk, file).

Per (chunk, file):
    <task>/videos/observation.images.<cam>/chunk-NNN/file-FFF.mp4   (x3 cameras)
        -> <output_root>/<repo_id>/videos/composite_<H>x<W>/chunk-NNN/file-FFF.mp4

where `repo_id = <repo_id_prefix><task_dir_name>` matches `discover_agibot_beta_specs`, so the
training config's `composite_video_root=<output_root>` resolves the composites.

Pure CPU (ffmpeg) — runs anywhere the source files are reachable, e.g. on a TPU host against a
regional gcsfuse mount, to avoid cross-region egress of the full-resolution 3-camera streams.
Idempotent: skips a `(chunk, file)` whose composite output already exists.

Usage::

    # One task:
    uv run scripts/encode_composite_videos_v3.py \
        --input-root /gcs/YOUR-EU-DATA/lerobot/AgiBotWorld-Beta-lerobot-3cam/task_373 \
        --output-root /gcs/YOUR-EU-DATA/lerobot/AgiBotWorld-Beta-lerobot-3cam-composite

    # Every task_* under a root:
    uv run scripts/encode_composite_videos_v3.py --all-tasks \
        --input-root /gcs/YOUR-EU-DATA/lerobot/AgiBotWorld-Beta-lerobot-3cam \
        --output-root /gcs/YOUR-EU-DATA/lerobot/AgiBotWorld-Beta-lerobot-3cam-composite
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import logging
import os
from pathlib import Path
import shutil
import subprocess

# Same-directory import (scripts/ is on sys.path[0] under `uv run scripts/...`); reuses the
# canonical FastWAM filter graph + encoder args so both encoders stay in lock-step.
from encode_composite_videos import _build_filter_graph
from encode_composite_videos import _encoder_args
from encode_composite_videos import _tile_size
import tyro

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Args:
    input_root: str
    output_root: str
    # Camera short names in FastWAM order: (top-full, bottom-left, bottom-right).
    cameras: tuple[str, str, str] = ("head", "hand_left", "hand_right")
    height: int = 448
    width: int = 544
    # Must match the consuming `ImageViewConfig.tile_layout`. "row" stacks all three cameras side by
    # side as equal full-height tiles, so every camera keeps one aspect; "fastwam" is the original
    # top-full / two-below layout. The output directory is named by geometry alone, so do not write
    # two layouts at one geometry into the same root.
    tile_layout: str = "fastwam"
    encoder: str = "x264"
    crf: int = 23
    preset: str = "medium"
    num_workers: int = 8
    # repo_id = `<repo_id_prefix><task_dir_name>` — must match `discover_agibot_beta_specs`.
    repo_id_prefix: str = "agibot_beta_"
    # When True, `input_root` holds `task_*` dirs; composite each. Else `input_root` is one task.
    all_tasks: bool = False
    # Task-level sharding for multi-host fan-out: with `--all-tasks`, this host processes only
    # tasks whose discovery-order index mod `num_shards == shard`. On a TPU pod, pass each host's
    # worker index as `--shard` and the host count as `--num-shards` (idempotent skip makes any
    # overlap harmless).
    num_shards: int = 1
    shard: int = 0


def _read_episodes(task_dir: Path, cameras: tuple[str, str, str]) -> list[dict]:
    """Read meta/episodes parquet(s) into per-episode dicts of each camera's (chunk, file, ts).

    Each camera rolls its videos over into chunk files independently (by size), so the three
    cameras do NOT share `(chunk, file)` boundaries. The episode metadata records, per camera,
    which file an episode lives in and its `[from_timestamp, to_timestamp]` within that file —
    which is what lets us locate every camera's frames for a given episode.
    """
    import pyarrow.parquet as pq

    wanted = {"episode_index"}
    for cam in cameras:
        for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
            wanted.add(f"videos/observation.images.{cam}/{suffix}")

    episodes: list[dict] = []
    meta_dir = task_dir / "meta" / "episodes"
    parquet_files = sorted(meta_dir.glob("chunk-*/file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no episode metadata under {meta_dir}")
    for pf in parquet_files:
        table = pq.read_table(pf, columns=[c for c in wanted if c in pq.read_schema(pf).names])
        cols = {name: table.column(name).to_pylist() for name in table.column_names}
        episodes.extend({name: cols[name][i] for name in cols} for i in range(table.num_rows))
    episodes.sort(key=lambda e: e["episode_index"])
    return episodes


def _run_ffmpeg(cmd: list[str], what: str) -> None:
    """Run an ffmpeg command, raising with captured stderr on a non-zero exit."""
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (rc={result.returncode}) {what}:\n{result.stderr}")


def _composite_head_file(
    task_dir: Path,
    out_videos_dir: Path,
    head_chunk: int,
    head_file: int,
    episodes: list[dict],
    args: Args,
) -> str:
    """Composite all episodes packed into the top camera's (head_chunk, head_file).

    The output file mirrors the top camera's file timeline (episodes in order, same durations),
    so the loader's `from_timestamp` for the top camera still locates each episode. Each episode
    is composited from its own per-camera segments (which may live in different camera files),
    then the per-episode segments are concatenated.
    """
    out_path = (
        out_videos_dir
        / f"composite_{args.height}x{args.width}"
        / f"chunk-{head_chunk:03d}"
        / f"file-{head_file:03d}.mp4"
    )
    if out_path.exists():
        return f"skip {out_path.name} (exists)"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / f".tmp_{head_chunk:03d}_{head_file:03d}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir()
    graph = _build_filter_graph(args.height, args.width, args.tile_layout)

    try:
        segment_paths: list[Path] = []
        for n, episode in enumerate(episodes):
            # Two-stage decode to avoid the AV1 deadlock. Feeding three concurrent AV1 decoders into
            # one filter_complex (the single-stage approach) wedges ffmpeg in an internal
            # frame-threading deadlock on long episodes — one decoder blocks handing off a frame while
            # the filter waits on a different input — independent of thread count. So stage 1 decodes
            # each camera's seeked AV1 slice to its own H.264 intermediate (a single-stream decode per
            # process, with no cross-decoder backpressure), and stage 2 composites the H.264
            # intermediates. The crf-12 intermediate is visually lossless and well below the
            # crf-{args.crf} final, so it adds no meaningful quality loss.
            intermediate_paths: list[Path] = []
            for cam_index, cam in enumerate(args.cameras):
                chunk_idx = episode[f"videos/observation.images.{cam}/chunk_index"]
                file_idx = episode[f"videos/observation.images.{cam}/file_index"]
                from_ts = episode[f"videos/observation.images.{cam}/from_timestamp"]
                to_ts = episode[f"videos/observation.images.{cam}/to_timestamp"]
                cam_file = (
                    task_dir
                    / "videos"
                    / f"observation.images.{cam}"
                    / f"chunk-{chunk_idx:03d}"
                    / f"file-{file_idx:03d}.mp4"
                )
                if not cam_file.is_file():
                    raise FileNotFoundError(f"missing source camera file: {cam_file}")
                intermediate = tmp_dir / f"seg_{n:05d}_{cam}.mp4"
                # Stage 1: accurate input seek to this episode's slice within the camera's own file.
                # The three cameras are frame-synchronized per episode, so the slices have matching
                # frame counts and stack cleanly in stage 2.
                _run_ffmpeg(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-nostdin",
                        "-threads",
                        "1",
                        "-ss",
                        f"{from_ts:.6f}",
                        "-t",
                        f"{to_ts - from_ts:.6f}",
                        "-i",
                        str(cam_file),
                        # Resize here rather than in stage 2: the intermediate only ever feeds this
                        # camera's tile, so decoding and re-encoding it at source resolution costs
                        # roughly an order of magnitude more pixels than the composite keeps.
                        "-vf",
                        "scale={}:{}:flags=bilinear".format(
                            *_tile_size(args.height, args.width, cam_index, args.tile_layout)
                        ),
                        "-c:v",
                        "libx264",
                        "-crf",
                        "12",
                        "-preset",
                        "veryfast",
                        "-pix_fmt",
                        "yuv420p",
                        "-threads",
                        "1",
                        "-an",
                        str(intermediate),
                    ],
                    f"stage-1 decoding {cam} slice for {out_path.name} segment {n}",
                )
                intermediate_paths.append(intermediate)

            # Stage 2: composite the (non-AV1) intermediates through the shared scale+stack graph.
            segment_path = tmp_dir / f"seg_{n:05d}.mp4"
            composite_cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-nostdin",
                "-filter_complex_threads",
                "1",
            ]
            for intermediate in intermediate_paths:
                composite_cmd += ["-threads", "1", "-i", str(intermediate)]
            composite_cmd += [
                "-filter_complex",
                graph,
                "-map",
                "[out]",
                *_encoder_args(args.encoder, args.crf, args.preset),
                "-an",
                str(segment_path),
            ]
            _run_ffmpeg(composite_cmd, f"stage-2 compositing {out_path.name} segment {n}")
            segment_paths.append(segment_path)
            # Free this episode's intermediates immediately; only the composited segment is kept.
            for intermediate in intermediate_paths:
                intermediate.unlink(missing_ok=True)

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text("".join(f"file '{p.name}'\n" for p in segment_paths))
        tmp_out = tmp_dir / "out.mp4"
        concat_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        _run_ffmpeg(concat_cmd, f"concatenating segments for {out_path.name}")
        os.replace(tmp_out, out_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return f"wrote {out_path.name} ({len(episodes)} eps)"


def _encode_task(task_dir: Path, args: Args) -> None:
    repo_id = f"{args.repo_id_prefix}{task_dir.name}"
    out_videos_dir = Path(os.path.expanduser(args.output_root)) / repo_id / "videos"
    episodes = _read_episodes(task_dir, args.cameras)
    if not episodes:
        logger.warning("No episodes found for %s", task_dir)
        return

    # Group episodes by the top camera's (chunk, file): the composite output mirrors the top
    # camera's file layout so the loader resolves it by the top camera's (chunk, file).
    top_cam = args.cameras[0]
    head_chunk_key = f"videos/observation.images.{top_cam}/chunk_index"
    head_file_key = f"videos/observation.images.{top_cam}/file_index"
    groups: dict[tuple[int, int], list[dict]] = {}
    for episode in episodes:
        groups.setdefault((episode[head_chunk_key], episode[head_file_key]), []).append(episode)

    logger.info(
        "Compositing %s: %d episodes in %d top-camera files -> %s",
        task_dir.name,
        len(episodes),
        len(groups),
        out_videos_dir,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        futures = [
            pool.submit(_composite_head_file, task_dir, out_videos_dir, head_chunk, head_file, group, args)
            for (head_chunk, head_file), group in sorted(groups.items())
        ]
        for done, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            fut.result()  # propagate any ffmpeg / missing-file error
            if done % 5 == 0 or done == len(groups):
                logger.info("  %s: %d/%d top-camera files", task_dir.name, done, len(groups))


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    input_root = Path(os.path.expanduser(args.input_root))
    if args.all_tasks:
        task_dirs = sorted(d for d in input_root.glob("task_*") if (d / "meta" / "info.json").is_file())
        if not task_dirs:
            raise FileNotFoundError(f"No task_* dirs with meta/info.json under {input_root}")
        sharded = [d for i, d in enumerate(task_dirs) if i % args.num_shards == args.shard]
        logger.info(
            "Found %d task dirs under %s; shard %d/%d handles %d",
            len(task_dirs),
            input_root,
            args.shard,
            args.num_shards,
            len(sharded),
        )
        for task_dir in sharded:
            _encode_task(task_dir, args)
    else:
        _encode_task(input_root, args)
    logger.info("Done.")


if __name__ == "__main__":
    main(tyro.cli(Args))


# Public aliases for the cross-script API. The streaming compositors drive this module's episode
# grouping and slicing against sources they stage themselves, rather than a mounted filesystem.
read_episodes = _read_episodes
composite_head_file = _composite_head_file
