# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""End-to-end AgiBot-Beta -> LeRobot v3.0 composite pipeline for a single task, on a TPU host.

Designed for the TPU's fast HF download (~1 GB/s) but small local disk: it processes one
observation tarball at a time so peak disk stays ~one tarball (~48 GB) rather than a whole
task's extracted observations (~110-310 GB). Per task:

  1. Download task_info JSON; resolve the task's episode ids.
  2. Stream the proprio_stats tarball(s) whose episode-id range covers this task's shard and extract
     only this task's ``<task_id>/<eid>/proprio_stats.h5`` entries on the fly, never storing the
     whole (~48 GB) shared tar.
  3. For each observation tarball (in episode order): download to /dev/shm, extract the three
     keeper ``*_color.mp4`` per episode, delete the tarball, convert those episodes (append to
     the LeRobot dataset with the parallel-camera encode), then delete the extracted obs.
  4. Finalize -> v3.0 per-camera chunked mp4s.
  5. Composite the 3 cameras into the FastWAM-layout shared mp4s.
  6. Upload composites + meta + data (NOT the per-camera mp4s) to GCS.
  7. Clean up.

Run inside the conversion venv with PYTHONPATH including any4lerobot/agibot2lerobot and scripts/.
"""

import argparse
from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

# Share camera selection and encoding with the standalone converter.
from convert_agibot_beta import KEEP_CAMERAS
from convert_agibot_beta import REPO_ID
from convert_agibot_beta import _tar_member_is_keeper
from convert_agibot_beta import list_observation_tars
from convert_agibot_beta import patch_converter_to_keep_three_cameras
from convert_agibot_beta import patch_parallel_camera_encode
import httpx
from huggingface_hub import HfApi
from huggingface_hub import get_hf_file_metadata
from huggingface_hub import hf_hub_download
from huggingface_hub import hf_hub_url

logger = logging.getLogger(__name__)

# Keep extracted h5s on the boot disk and observation scratch in RAM. Every run has a private
# directory. The shared GCS proprio cache remains the fast path after a restart.
CACHE_ROOT = Path("/var/tmp")

OBS_DOWNLOAD_ATTEMPTS = 15

CHUNK_UPLOAD_ATTEMPTS = 5
STAGE_COPY_ATTEMPTS = 4

# Converted and reference episodes are matched by length and this column's first-frame value.
FINGERPRINT_STATE_COLUMN = "observation.states.joint.position"

# Each converted shard's camera files are staged under chunk indices offset by this much.
STAGED_CHUNK_STRIDE = 1000

# Streamed tarballs reconnect when a connection's throughput over this window falls below this rate.
THROUGHPUT_WINDOW_SECONDS = 5.0
MIN_STREAM_BYTES_PER_SECOND = 40e6

# Observation tarballs are fetched as this many concurrent ranges of this size.
RANGE_CHUNK_BYTES = 128 * 1024 * 1024
RANGE_WORKERS = 8
RANGE_ATTEMPTS = 10


def _proprio_tarballs_for_episodes(episode_ids: list[int]) -> list[str]:
    """Return the proprio_stats tarball paths whose episode-id range covers any task episode."""
    api = HfApi()
    proprio_tars = [
        e.path
        for e in api.list_repo_tree(REPO_ID, repo_type="dataset", path_in_repo="proprio_stats", recursive=False)
        if e.path.endswith(".tar")
    ]
    needed = []
    ep_set = set(episode_ids)
    for tar in proprio_tars:
        stem = Path(tar).stem  # e.g. "648533-713949"
        start_str, _, end_str = stem.partition("-")
        start, end = int(start_str), int(end_str)
        if any(start <= eid <= end for eid in ep_set):
            needed.append(tar)
    return needed


class _ResumableHttpReader:
    """Forward-only, resumable file-like over an HTTP resource for streaming-tar extraction.

    The HF/xet CDN drops the connection every few GB when serving the ~48 GB proprio tars, so a plain
    stream never completes (the failure surfaces as ``httpx.RemoteProtocolError`` or a premature EOF).
    This reader wraps the HF *resolve* URL, which 302-redirects to a freshly signed CDN URL on every
    request (so it never expires mid-transfer), and on any transport error reopens with a ``Range``
    header at the current byte offset and continues. The bytes delivered are therefore monotonic,
    letting ``tarfile`` in streaming ("r|") mode read the whole logical file across many physical
    connections without ever buffering it to disk.
    """

    def __init__(self, resolve_url: str, headers: dict[str, str], total_size: int, max_consecutive_failures: int = 30):
        self._url = resolve_url
        self._headers = dict(headers)
        self._total_size = total_size
        self._max_consecutive_failures = max_consecutive_failures
        self._client = httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, read=120.0))
        self._pos = 0  # bytes received from the network so far (== the next Range start)
        self._buf = bytearray()
        self._response = None
        self._iter = None
        self._window_start = time.monotonic()
        self._window_bytes = 0

    def _close_response(self) -> None:
        if self._response is not None:
            self._response.close()
            self._response = None
            self._iter = None

    def _open(self) -> None:
        self._close_response()
        headers = dict(self._headers)
        headers["Range"] = f"bytes={self._pos}-"
        request = self._client.build_request("GET", self._url, headers=headers)
        self._response = self._client.send(request, stream=True)
        self._response.raise_for_status()
        # A resume must come back as 206; a 200 would restart the body from byte 0 and silently corrupt
        # the stream, so fail loudly instead.
        if self._pos > 0 and self._response.status_code != 206:
            raise RuntimeError(f"expected 206 resuming at byte {self._pos}, got {self._response.status_code}")
        self._iter = self._response.iter_bytes()
        self._window_start = time.monotonic()
        self._window_bytes = 0

    def _pull_chunk(self) -> bool:
        """Append one network chunk to the buffer, reconnecting on drops. Return False at true EOF."""
        failures = 0
        while True:
            try:
                if self._iter is None:
                    self._open()
                chunk = next(self._iter)
                self._buf.extend(chunk)
                self._pos += len(chunk)
                self._reopen_if_throttled(len(chunk))
                return True
            except StopIteration:
                if self._pos >= self._total_size:
                    return False
                reason = "premature EOF"
            except (httpx.HTTPError, OSError) as err:
                reason = type(err).__name__
            self._close_response()
            failures += 1
            if failures > self._max_consecutive_failures:
                raise RuntimeError(
                    f"proprio stream stalled at byte {self._pos}/{self._total_size} after {failures} reconnects"
                )
            logger.warning(
                "proprio stream drop at %d/%d (%s); reconnect #%d", self._pos, self._total_size, reason, failures
            )
            time.sleep(min(2 + failures * 2, 30))

    def _reopen_if_throttled(self, received: int) -> None:
        """Reconnect at the current offset when this connection's throughput collapses.

        The CDN serves a fresh connection at ~120 MB/s but throttles it to a few MB/s within a
        minute or two, without ever dropping it, so a long transfer on one connection runs ~30x
        slow. A new ranged request is served at full speed again.
        """
        self._window_bytes += received
        elapsed = time.monotonic() - self._window_start
        if elapsed < THROUGHPUT_WINDOW_SECONDS:
            return
        if self._window_bytes / elapsed < MIN_STREAM_BYTES_PER_SECOND:
            logger.info(
                "stream throttled to %.1f MB/s at %d/%d; reconnecting",
                self._window_bytes / elapsed / 1e6,
                self._pos,
                self._total_size,
            )
            self._close_response()
        self._window_start = time.monotonic()
        self._window_bytes = 0

    def read(self, size: int = -1) -> bytes:
        while size < 0 or len(self._buf) < size:
            if not self._pull_chunk():
                break
        if size < 0:
            data, self._buf = bytes(self._buf), bytearray()
            return data
        data = bytes(self._buf[:size])
        del self._buf[:size]
        return data

    def close(self) -> None:
        self._close_response()
        self._client.close()


class _ParallelRangeReader:
    """File-like sequential reader over a large HF file, fetched as concurrent byte ranges.

    One CDN connection tops out at a few tens of MB/s and is throttled further as it ages, so a
    single stream cannot keep a host busy. This fetches fixed-size ranges on a small thread pool and
    hands them back strictly in order, which keeps ``tarfile``'s streaming mode working unchanged.
    The HF resolve URL is resolved once to its signed CDN location and re-resolved only when that
    expires, so the range requests do not count against the account's resolver rate limit.
    """

    def __init__(
        self,
        resolve_url: str,
        headers: dict[str, str],
        total_size: int,
        chunk_bytes: int = RANGE_CHUNK_BYTES,
        num_workers: int = RANGE_WORKERS,
    ):
        import concurrent.futures
        import threading

        self._resolve_url = resolve_url
        self._headers = dict(headers)
        self._total_size = total_size
        self._chunk_bytes = chunk_bytes
        self._num_chunks = -(-total_size // chunk_bytes)
        self._client = httpx.Client(timeout=httpx.Timeout(60.0, read=60.0))
        self._resolve_lock = threading.Lock()
        self._cdn_url = self._resolve()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=num_workers)
        self._pending: dict[int, concurrent.futures.Future] = {}
        self._next_to_submit = 0
        self._next_to_read = 0
        self._buf = b""
        self._buf_offset = 0
        self._lookahead = 2 * num_workers
        self._fill_queue()

    def _resolve(self) -> str:
        response = self._client.get(self._resolve_url, headers=self._headers, follow_redirects=False)
        if response.status_code not in (301, 302, 307, 308):
            response.raise_for_status()
            return self._resolve_url
        return response.headers["location"]

    def _fetch(self, index: int) -> bytes:
        start = index * self._chunk_bytes
        end = min(start + self._chunk_bytes, self._total_size) - 1
        cdn_url = self._cdn_url
        for attempt in range(RANGE_ATTEMPTS):
            try:
                response = self._client.get(cdn_url, headers={"Range": f"bytes={start}-{end}"})
                if response.status_code in (401, 403):
                    with self._resolve_lock:
                        if self._cdn_url == cdn_url:
                            self._cdn_url = self._resolve()
                        cdn_url = self._cdn_url
                    continue
                response.raise_for_status()
                data = response.content
                if response.status_code != 206 or len(data) != end - start + 1:
                    raise httpx.HTTPError(f"range {start}-{end}: status {response.status_code}, {len(data)} bytes")
                return data
            except (httpx.HTTPError, OSError) as error:
                logger.warning("range %d-%d attempt %d failed: %s", start, end, attempt + 1, error)
                time.sleep(min(2 + 2 * attempt, 30))
        raise RuntimeError(f"range {start}-{end} of {self._resolve_url} failed {RANGE_ATTEMPTS} times")

    def _fill_queue(self) -> None:
        while self._next_to_submit < self._num_chunks and len(self._pending) < self._lookahead:
            self._pending[self._next_to_submit] = self._pool.submit(self._fetch, self._next_to_submit)
            self._next_to_submit += 1

    def read(self, size: int = -1) -> bytes:
        parts = []
        wanted = self._total_size if size < 0 else size
        while wanted > 0:
            if self._buf_offset >= len(self._buf):
                if self._next_to_read >= self._num_chunks:
                    break
                self._buf = self._pending.pop(self._next_to_read).result()
                self._buf_offset = 0
                self._next_to_read += 1
                self._fill_queue()
            piece = self._buf[self._buf_offset : self._buf_offset + wanted]
            self._buf_offset += len(piece)
            wanted -= len(piece)
            parts.append(piece)
        return b"".join(parts)

    def close(self) -> None:
        for future in self._pending.values():
            future.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._client.close()


def _stream_extract_observations(tar_repo_path: str, dest_root: Path) -> None:
    """Stream one observation tarball and extract only its keeper files into ``dest_root/<eid>/``.

    Same selection and path handling as ``convert_agibot_beta.download_and_extract``, but read over
    concurrent byte ranges instead of ``hf_hub_download``: the Xet download client stalls
    indefinitely on these tarballs when many hosts pull at once, and streaming never lands the
    ~48 GB blob on disk.
    """
    token = os.environ.get("HF_TOKEN")
    url = hf_hub_url(REPO_ID, tar_repo_path, repo_type="dataset")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    reader = _ParallelRangeReader(url, headers, get_hf_file_metadata(url, token=token).size)
    try:
        with tarfile.open(fileobj=reader, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or not _tar_member_is_keeper(member.name):
                    continue
                parts = member.name.split("/")
                eid_index = next((index for index, part in enumerate(parts) if part.isdigit()), None)
                if eid_index is None:
                    continue
                member.name = "/".join(parts[eid_index:])
                archive.extract(member, path=dest_root, set_attrs=False, filter="data")
    finally:
        reader.close()


def _stream_extract_tar_members(tar_repo_path: str, task_id_int: int, needed_eids: set[int], dst: Path) -> set[int]:
    """Stream one proprio tar and extract the h5 for exactly the ``needed_eids`` (this shard's episodes).

    Members are named ``<task_id>/<eid>/proprio_stats.h5``. Matching on the task prefix alone is WRONG
    for a shard: a range tar holds MANY of a task's episodes, not just the shard's, so we must filter on
    the exact episode id. Episodes appear in arbitrary eid order within the task's block, so we early-stop
    only once every needed id has been extracted (the last one can be anywhere in the block). Returns the
    set of episode ids actually extracted (a subset of ``needed_eids``; streams to the end if some are
    absent from the tar).
    """
    token = os.environ.get("HF_TOKEN")
    url = hf_hub_url(REPO_ID, tar_repo_path, repo_type="dataset")
    meta = get_hf_file_metadata(url, token=token)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    reader = _ResumableHttpReader(url, headers, meta.size)
    prefix = f"{task_id_int}/"
    extracted: set[int] = set()
    try:
        with tarfile.open(fileobj=reader, mode="r|") as tf:
            for member in tf:
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                parts = member.name.split("/")
                if len(parts) != 3 or not parts[1].isdigit() or parts[2] != "proprio_stats.h5":
                    continue
                eid = int(parts[1])
                if eid in needed_eids and eid not in extracted:
                    tf.extract(member, dst, filter="data")
                    extracted.add(eid)
                    if extracted == needed_eids:
                        break
    finally:
        reader.close()
    return extracted


PROPRIO_GCS_ROOT = os.environ.get("BETA_PROPRIO_GCS_ROOT", "gs://YOUR-EU-DATA/agibot_beta_proprio")


def _fetch_proprio(task_id_int: int, episode_ids: list[int], src_path: Path, proprio_root: Path) -> None:
    """Read this run's h5s from the GCS cache, streaming any misses from the shared HF tarballs."""
    task_dir = proprio_root / str(task_id_int)
    needed_eids = set(episode_ids)

    def cached_eids() -> set[int]:
        return {int(p.parent.name) for p in task_dir.glob("*/proprio_stats.h5") if p.stat().st_size}

    task_dir.mkdir(parents=True)
    copy = subprocess.run(
        ["gcloud", "storage", "cp", "-r", f"{PROPRIO_GCS_ROOT}/{task_id_int}/*", str(task_dir)],
        check=False,
        capture_output=True,
    )
    if copy.returncode:
        # A failed transfer can leave truncated files with valid-looking names.
        logger.warning("proprio cache download failed, falling back to the source tarballs")
        shutil.rmtree(task_dir)
    missing = needed_eids - cached_eids()
    if not missing:
        logger.info("proprio: cache hit (%d h5s) for task %d; skipping stream", len(needed_eids), task_id_int)
    else:
        tars = _proprio_tarballs_for_episodes(sorted(missing))
        # Each episode id falls in exactly one tar's (disjoint, contiguous) range; stream each covering
        # tar only for the ids it holds that are still missing.
        for tar in tars:
            eid_range = _tar_eid_range(tar)
            assert eid_range is not None
            lo, hi = eid_range
            needed_this_tar = {eid for eid in missing if lo <= eid <= hi}
            if not needed_this_tar:
                continue
            logger.info(
                "proprio: streaming %s for %d needed members (task %d)",
                Path(tar).name,
                len(needed_this_tar),
                task_id_int,
            )
            found = _stream_extract_tar_members(tar, task_id_int, needed_this_tar, proprio_root)
            logger.info("proprio: extracted %d/%d from %s", len(found), len(needed_this_tar), Path(tar).name)

    # Fail loudly if any of the shard's episodes still lack an h5 (never convert with holes).
    still_missing = needed_eids - cached_eids()
    if still_missing:
        raise RuntimeError(
            f"proprio: {len(still_missing)} of task {task_id_int}'s episodes have no proprio_stats.h5 "
            f"(e.g. {sorted(still_missing)[:5]})"
        )
    (src_path / "proprio_stats").symlink_to(proprio_root)
    logger.info("proprio: %d episodes have proprio_stats (task %d)", len(needed_eids), task_id_int)


def _tar_eid_range(tar: str) -> tuple[int, int] | None:
    """Parse a `<start>-<end>` episode-id range from an observation tarball name, or None."""
    stem = Path(tar).stem
    start_str, _, end_str = stem.partition("-")
    if start_str.isdigit() and end_str.isdigit():
        return int(start_str), int(end_str)
    return None


def _first_unreadable_video(videos: dict[str, Path]) -> Path | None:
    """Return the first keeper video ffmpeg cannot open, or ``None`` if all decode.

    A few AgiBot-Beta source clips are corrupt upstream in the HF tars (ffprobe/ffmpeg reject them
    with ``Invalid data found when processing input`` at open). ``save_episode`` re-encodes the
    source videos only after it has already written the episode's tasks + data parquet, so letting
    the decode fail there aborts the whole task with a half-written episode. Probing each episode's
    videos before any write catches these errors before the first partial write.
    """
    for path in videos.values():
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0 or "video" not in probe.stdout:
            return path
    return None


def _convert_incremental(
    task_id: str,
    task_id_int: int,
    src_path: Path,
    out_root: Path,
    task_info_list: list[dict],
    selected: list[int],
    gcs_tmp_videos: str | None = None,
) -> Path:
    """Download obs tarballs one at a time, converting episodes incrementally; return the task dir.

    The selected episodes are re-indexed locally in tarball order. A failed save can leave
    half-written parquet or video files, so any error invalidates this entire attempt.
    """
    # Imports come from the conversion venv (lerobot) + any4lerobot lib on PYTHONPATH.
    from agibot_h5 import AgiBotDataset
    from agibot_utils.agibot_utils import load_local_dataset
    from agibot_utils.config import AgiBotWorld_TASK_TYPE
    from agibot_utils.lerobot_utils import generate_features_from_config

    gripper_cfg = AgiBotWorld_TASK_TYPE["gripper"]["task_config"]
    task_instruction = f"{task_info_list[0]['task_name']} | {task_info_list[0]['init_scene_text']}"
    task_info = {e["episode_id"]: e for e in task_info_list}

    in_range_eids = set(selected)
    range_lo, range_hi = selected[0], selected[-1]

    features = generate_features_from_config(gripper_cfg)
    features.pop("observation.images.head_depth")

    local_dir = (out_root / "agibotworld" / task_id).resolve()
    if local_dir.exists():
        raise FileExistsError(local_dir)
    # Parallelize the two CPU-heavy per-episode phases across the TPU host's ~112 cores while
    # keeping the (serial, order-dependent) dataset bookkeeping untouched, so output is unchanged:
    #   - image_writer_*: write the decoded PNG frames asynchronously across processes/threads
    #     (the PNGs are identical regardless of which worker writes them) instead of synchronously
    #     in add_frame, which was the dominant serial cost.
    #   - encoder_threads: give each per-camera ffmpeg encode more threads (3 cameras already run
    #     concurrently via patch_parallel_camera_encode).
    dataset = AgiBotDataset.create(
        repo_id=task_id,
        root=local_dir,
        fps=30,
        robot_type="a2d",
        features=features,
        image_writer_processes=8,
        image_writer_threads=4,
        encoder_threads=8,
    )
    # Roll video files at a small size (default is 200 MB). Each per-episode append re-muxes the whole
    # current file, so a large file makes that concat grow with the episode count (measured ~13 s/ep at
    # the plateau vs ~1 s/ep here). Smaller files bound the concat; the video CONTENT is identical —
    # episodes are just packed into more, smaller files, which the loader reads by timestamp.
    dataset.meta.info["video_files_size_in_mb"] = 50

    obs_root = src_path / "observations" / str(task_id_int)
    obs_root.mkdir(parents=True, exist_ok=True)
    tars = sorted(list_observation_tars(task_id_int), key=lambda p: Path(p).name)
    if not tars:
        raise RuntimeError(f"no observation tarballs for task {task_id_int}")
    # Skip tarballs whose episode-id range lies entirely outside this shard (avoids downloading
    # ~48 GB blobs we'd convert nothing from). Tarballs with an unparseable name are kept.
    tars = [t for t in tars if (r := _tar_eid_range(t)) is None or (r[0] <= range_hi and r[1] >= range_lo)]

    converted: dict[int, int] = {}
    video_frames: dict[str, int] = {}
    for tar in tars:
        logger.info("obs: fetching %s", Path(tar).name)
        for attempt in range(OBS_DOWNLOAD_ATTEMPTS):
            try:
                _stream_extract_observations(tar, dest_root=obs_root)
                break
            except (OSError, ConnectionError, httpx.HTTPError) as err:
                if attempt == OBS_DOWNLOAD_ATTEMPTS - 1:
                    raise
                logger.warning("obs download attempt %d failed (%s); retrying", attempt + 1, err)
                # A failed range read may leave a partial camera beside a complete one.
                shutil.rmtree(obs_root)
                obs_root.mkdir()

        for eid in sorted(int(p.name) for p in obs_root.iterdir() if p.is_dir()):
            if eid not in in_range_eids:
                continue
            if eid in converted:
                raise RuntimeError(f"{task_id}: duplicate observation for episode {eid}")
            _, frames, videos = load_local_dataset(
                eid, src_path=str(src_path), task_id=task_id_int, save_depth=False, AgiBotWorld_CONFIG=gripper_cfg
            )
            expected_keys = {f"observation.images.{camera}" for camera in KEEP_CAMERAS}
            if not frames or videos.keys() != expected_keys or not all(v.is_file() for v in videos.values()):
                raise RuntimeError(f"{task_id}: episode {eid} missing frames or cameras")
            unreadable = _first_unreadable_video(videos)
            if unreadable is not None:
                raise RuntimeError(f"{task_id}: episode {eid} unreadable source video {unreadable}")
            for frame in frames:
                frame["task"] = task_instruction
                dataset.add_frame(frame)
            dataset.save_episode(videos=videos, action_config=task_info[eid]["label_info"]["action_config"])
            converted[eid] = len(frames)
            if len(converted) % 25 == 0:
                logger.info("converted %d episodes so far (%s)", len(converted), task_id)
        shutil.rmtree(obs_root)
        if converted.keys() == in_range_eids:
            break
        obs_root.mkdir()
        if gcs_tmp_videos is not None:
            _stream_completed_video_chunks(local_dir, gcs_tmp_videos, video_frames, final=False)

    missing = in_range_eids - converted.keys()
    if missing:
        raise RuntimeError(f"{task_id}: missing {len(missing)} selected episodes, including {sorted(missing)[:5]}")
    dataset.finalize()
    expected_videos = _validate_dataset(local_dir, list(converted.values()))
    _stream_completed_video_chunks(local_dir, gcs_tmp_videos, video_frames, final=True)
    if video_frames != expected_videos:
        raise RuntimeError(f"{task_id}: camera chunks or frame counts disagree with the episode metadata")
    if gcs_tmp_videos is not None:
        _verify_objects(gcs_tmp_videos, set(expected_videos))
    logger.info("converted %d episodes for %s", len(converted), task_id)
    return local_dir


def _stream_completed_video_chunks(
    task_dir: Path, gcs_tmp_videos: str | None, video_frames: dict[str, int], *, final: bool
) -> None:
    """Check each closed camera chunk once before releasing local storage. Leave open chunks for later."""
    vroot = task_dir / "videos"
    closed = []
    for cam_dir in sorted(vroot.glob("observation.images.*")):
        files = sorted(cam_dir.glob("chunk-*/file-*.mp4"))
        for path in files if final else files[:-1]:
            name = path.relative_to(vroot).as_posix()
            if name in video_frames:
                raise RuntimeError(f"Already closed camera chunk was rewritten: {name}")
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_packets",
                    "-show_entries",
                    "stream=nb_read_packets",
                    "-of",
                    "csv=p=0",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            video_frames[name] = int(probe.stdout)
            closed.append(path)
    if gcs_tmp_videos is None or not closed:
        return
    # One parallel, incremental rsync of all currently-present chunks. rsync never deletes GCS-side
    # objects, so chunks removed locally on a previous pass stay uploaded; it only pushes new/grown
    # files. Far faster than per-file cp on large tasks (thousands of chunks).
    # The latest chunk per camera is still being appended while this runs, which occasionally makes
    # the rsync fail on a file that changed under it; a later pass re-uploads it either way.
    for attempt in range(CHUNK_UPLOAD_ATTEMPTS):
        result = subprocess.run(
            ["gcloud", "storage", "rsync", "-r", "--checksums-only", str(vroot), gcs_tmp_videos], check=False
        )
        if result.returncode == 0:
            break
        logger.warning("chunk upload attempt %d/%d failed; retrying", attempt + 1, CHUNK_UPLOAD_ATTEMPTS)
        time.sleep(10)
    else:
        raise RuntimeError(f"uploading {vroot} to {gcs_tmp_videos} failed {CHUNK_UPLOAD_ATTEMPTS} times")
    for path in closed:
        path.unlink()


def _live_object_names(prefix: str) -> set[str]:
    """Use the uploader's gcloud identity. A successful empty objects listing returns JSON []."""
    pattern = prefix + ("**" if prefix.endswith("/") else "*")
    result = subprocess.run(
        ["gcloud", "storage", "objects", "list", pattern, "--format=json(name,noncurrent_time)"],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = json.loads(result.stdout)
    object_prefix = prefix.removeprefix("gs://").split("/", 1)[1]
    if not isinstance(rows, list) or any(not row["name"].startswith(object_prefix) for row in rows):
        raise ValueError(f"Unexpected object listing for {prefix}")
    return {row["name"] for row in rows if not row.get("noncurrent_time")}


def _cleanup_gcs_prefix(gcs_prefix: str) -> None:
    """Allow an empty directory, but don't mix a failed attempt's stale chunks into the next upload."""
    if _live_object_names(f"{gcs_prefix}/"):
        subprocess.run(["gcloud", "storage", "rm", "-r", f"{gcs_prefix}/"], check=True)


def _reference_repos(reference_root: str, task_id: str) -> list[str]:
    """The training-tree repos built from this HF task: `agibot_beta_<task>` or its `_pNN` shards."""
    listing = subprocess.run(
        ["gcloud", "storage", "ls", f"{reference_root}/"], check=True, capture_output=True, text=True
    ).stdout.split()
    names = [path.rstrip("/").rsplit("/", 1)[-1] for path in listing]
    pattern = re.compile(rf"^agibot_beta_{re.escape(task_id)}(_p\d+)?$")
    repos = sorted(name for name in names if pattern.match(name))
    if not repos:
        raise FileNotFoundError(f"no reference repo for {task_id} under {reference_root}")
    return repos


def _episode_lengths(task_dir: Path) -> dict[int, int]:
    import pyarrow.parquet as pq

    lengths: dict[int, int] = {}
    for parquet_file in sorted((task_dir / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(parquet_file, columns=["episode_index", "length"])
        for episode, length in zip(table["episode_index"].to_pylist(), table["length"].to_pylist(), strict=True):
            if episode in lengths or length <= 0:
                raise RuntimeError(f"{task_dir}: duplicate episode or invalid length at episode {episode}")
            lengths[episode] = length
    if not lengths:
        raise RuntimeError(f"{task_dir}: no episode metadata")
    return lengths


def _validate_dataset(task_dir: Path, expected_lengths: list[int] | None = None) -> dict[str, int]:
    """Check finalized LeRobot v3 metadata, every data row and the expected per-camera timeline."""
    from encode_composite_videos_v3 import read_episodes
    import numpy as np
    import pyarrow.parquet as pq

    info = json.loads((task_dir / "meta" / "info.json").read_text())
    lengths = _episode_lengths(task_dir)
    if lengths.keys() != set(range(info["total_episodes"])) or sum(lengths.values()) != info["total_frames"]:
        raise RuntimeError(f"{task_dir}: episode metadata disagrees with info.json")
    if expected_lengths is not None and lengths != dict(enumerate(expected_lengths)):
        raise RuntimeError(f"{task_dir}: saved episode lengths disagree with the selected input")

    # A row count alone cannot detect duplicate rows substituting for missing frames. Bound
    # memory to one parquet batch, including when an episode crosses a file boundary.
    starts = np.cumsum([0, *(lengths[i] for i in range(len(lengths)))])
    offset = 0
    for path in sorted((task_dir / "data").glob("chunk-*/file-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["episode_index", "frame_index"]):
            rows = np.arange(offset, offset + batch.num_rows)
            episodes = np.searchsorted(starts, rows, side="right") - 1
            if not np.array_equal(batch["episode_index"], episodes) or not np.array_equal(
                batch["frame_index"], rows - starts[episodes]
            ):
                raise RuntimeError(f"{path}: unexpected episode or frame indices in batch starting at {offset}")
            offset += batch.num_rows
    if offset != info["total_frames"]:
        raise RuntimeError(f"{task_dir}: expected {info['total_frames']} data rows, found {offset}")

    expected: dict[str, int] = {}
    for episode in read_episodes(task_dir, KEEP_CAMERAS):
        length = lengths[episode["episode_index"]]
        for camera in KEEP_CAMERAS:
            name = f"observation.images.{camera}"
            prefix = f"videos/{name}"
            chunk, file = episode[f"{prefix}/chunk_index"], episode[f"{prefix}/file_index"]
            path = f"{name}/chunk-{chunk:03d}/file-{file:03d}.mp4"
            start = round(episode[f"{prefix}/from_timestamp"] * info["fps"])
            end = round(episode[f"{prefix}/to_timestamp"] * info["fps"])
            if start != expected.get(path, 0) or end != start + length:
                raise RuntimeError(f"{task_dir}: broken episode timeline in {path}")
            expected[path] = end
    return expected


def _first_frame_states(dataset_dir: Path) -> dict[int, tuple[float, ...]]:
    """Each episode's first-frame joint positions, rounded, as a content fingerprint."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    states: dict[int, tuple[float, ...]] = {}
    for parquet_file in sorted((dataset_dir / "data").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(parquet_file, columns=["episode_index", "frame_index", FINGERPRINT_STATE_COLUMN])
        first_frames = table.filter(pc.equal(table.column("frame_index"), 0))
        for episode_index, state in zip(
            first_frames.column("episode_index").to_pylist(),
            first_frames.column(FINGERPRINT_STATE_COLUMN).to_pylist(),
            strict=True,
        ):
            states[episode_index] = tuple(round(value, 6) for value in state)
    return states


def _composite_against_reference(
    task_id: str,
    sources: list[tuple[Path, str]],
    scratch_dir: Path,
    composite_out_root: Path,
    reference_root: str,
    num_workers: int,
    height: int,
    width: int,
    tile_layout: str,
    only_repos: frozenset[str] = frozenset(),
    published_repos: frozenset[str] = frozenset(),
) -> list[str]:
    """Composite onto the head-camera file timeline of the repos training actually reads.

    The loader locates an episode in a composite by the head camera's `(chunk, file, from_timestamp)`
    in the *training* repo's metadata, and v3 rolls camera files over by encoded size, so a fresh
    conversion need not reproduce the original file boundaries. Laying the output out by the
    reference metadata instead makes alignment independent of that, and also covers a task that
    training reads as several `_pNN` shard repos. Episodes are matched by length and initial joint state,
    breaking ties in reference order. The reference head timeline must be contiguous so that the
    concatenated segments land exactly at its `from_timestamp`s.

    ``sources`` lists the converted datasets in episode order as ``(local dir holding meta/, gs://
    prefix holding its per-camera videos/)``: one for a task converted whole, several for a task
    converted as contiguous episode shards. Each output file downloads only the camera files its
    episodes reference into RAM scratch and drops them after, so local disk stays bounded for any
    task size without mounting the bucket. Shards reuse chunk/file names, so each source's files
    are staged under its own chunk-index range.

    ``only_repos`` restricts the output to the requested repos minus ``published_repos``. Only
    the whole-task run requires that no converted episode is left over.

    Returns the reference repo names whose composites were written under ``composite_out_root``.
    """
    import concurrent.futures

    from encode_composite_videos_v3 import Args as CompositeArgs
    from encode_composite_videos_v3 import composite_head_file
    from encode_composite_videos_v3 import read_episodes

    cameras = KEEP_CAMERAS
    head = cameras[0]
    fps = json.loads((sources[0][0] / "meta" / "info.json").read_text())["fps"]
    converted_by_fingerprint: dict[tuple, list[dict]] = {}
    for source_index, (source_dir, _) in enumerate(sources):
        source_lengths = _episode_lengths(source_dir)
        source_states = _first_frame_states(source_dir)
        for record in read_episodes(source_dir, cameras):
            record["_length"] = source_lengths[record["episode_index"]]
            record["_source"] = source_index
            fingerprint = (record["_length"], source_states[record["episode_index"]])
            converted_by_fingerprint.setdefault(fingerprint, []).append(record)

    # Episodes are matched by content, not position: the converter walks observation tarballs in
    # name order and sorts episode ids only within each, and a task's tarballs overlap in id range,
    # so a shard of contiguous ids comes out in a different global order than a whole-task run.
    # Episode length plus the first frame's joint state identifies an episode exactly; both come
    # from the same proprio h5, so matched values are bit-identical. The upstream data does repeat
    # a few recordings under two episode ids (identical trajectories, adjacent ids), and both trees
    # carry the repeat, so equal fingerprints pair up in order of appearance.
    all_repos = _reference_repos(reference_root, task_id)
    repos = all_repos
    if only_repos:
        if not only_repos <= set(all_repos):
            raise ValueError(f"{task_id}: unknown reference repos {sorted(only_repos - set(all_repos))}")
        repos = [repo for repo in all_repos if repo in only_repos and repo not in published_repos]
    # A retry or a separately assigned repo must consume the same occurrence of a repeated fingerprint
    # as a complete merge. Only duplicates require reading earlier repos' metadata. Never stage their videos.
    match_repos = repos
    if only_repos and repos and any(len(records) > 1 for records in converted_by_fingerprint.values()):
        match_repos = all_repos[: all_repos.index(repos[-1]) + 1]
    matched: list[tuple[str, dict, dict]] = []
    for repo in match_repos:
        local = scratch_dir / "reference_meta" / repo
        for sub in ("meta/episodes", "data"):
            (local / sub).mkdir(parents=True, exist_ok=True)
            _gcs_sync(f"{reference_root}/{repo}/{sub}", str(local / sub))
        reference_lengths = _episode_lengths(local)
        reference_states = _first_frame_states(local)
        for record in read_episodes(local, cameras):
            record["length"] = reference_lengths[record["episode_index"]]
            fingerprint = (record["length"], reference_states[record["episode_index"]])
            candidates = converted_by_fingerprint.get(fingerprint)
            source_record = candidates.pop(0) if candidates else None
            if source_record is None:
                raise RuntimeError(
                    f"{task_id}: reference {repo} episode {record['episode_index']} "
                    f"({record['length']} frames) has no converted episode with the same content"
                )
            if repo in repos:
                matched.append((repo, record, source_record))
        if repo not in repos:
            # Release metadata fetched solely to disambiguate duplicates before staging the next repo.
            shutil.rmtree(local)
    unmatched = sum(len(candidates) for candidates in converted_by_fingerprint.values())
    if unmatched and not only_repos:
        raise RuntimeError(f"{task_id}: {unmatched} converted episodes match no reference episode")

    groups: dict[tuple[str, int, int], list[tuple[dict, dict]]] = {}
    for repo, reference_record, source_record in matched:
        key = (
            repo,
            reference_record[f"videos/observation.images.{head}/chunk_index"],
            reference_record[f"videos/observation.images.{head}/file_index"],
        )
        groups.setdefault(key, []).append((reference_record, source_record))
    for (repo, chunk, file_index), members in groups.items():
        expected_start = 0
        for reference_record, _ in sorted(
            members, key=lambda pair: pair[0][f"videos/observation.images.{head}/from_timestamp"]
        ):
            start = round(reference_record[f"videos/observation.images.{head}/from_timestamp"] * fps)
            if start != expected_start:
                raise RuntimeError(
                    f"{repo} head chunk-{chunk:03d}/file-{file_index:03d}: episode "
                    f"{reference_record['episode_index']} starts at frame {start}, expected {expected_start}"
                )
            expected_start += reference_record["length"]

    composite_args = CompositeArgs(
        input_root=str(scratch_dir),
        output_root=str(composite_out_root),
        num_workers=num_workers,
        height=height,
        width=width,
        tile_layout=tile_layout,
    )
    logger.info("compositing %s onto %d reference head files across %s", task_id, len(groups), repos)

    def build(repo: str, chunk: int, file_index: int, members: list[tuple[dict, dict]]) -> None:
        ordered = [
            source
            for _, source in sorted(
                members, key=lambda pair: pair[0][f"videos/observation.images.{head}/from_timestamp"]
            )
        ]
        staged_records = []
        needed: dict[str, str] = {}
        for record in ordered:
            staged_record = dict(record)
            source_videos_gcs = sources[record["_source"]][1]
            for camera in cameras:
                chunk_key = f"videos/observation.images.{camera}/chunk_index"
                file_key = f"videos/observation.images.{camera}/file_index"
                remote = f"observation.images.{camera}/chunk-{record[chunk_key]:03d}/file-{record[file_key]:03d}.mp4"
                staged_record[chunk_key] = record["_source"] * STAGED_CHUNK_STRIDE + record[chunk_key]
                local = (
                    f"observation.images.{camera}/chunk-{staged_record[chunk_key]:03d}/file-{record[file_key]:03d}.mp4"
                )
                needed[local] = f"{source_videos_gcs}/{remote}"
            staged_records.append(staged_record)
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix=f"composite_{task_id}_") as scratch:
            staged = Path(scratch)
            for local, remote in sorted(needed.items()):
                (staged / "videos" / local).parent.mkdir(parents=True, exist_ok=True)
                # Dozens of concurrent copies per host occasionally fail transiently.
                for attempt in range(STAGE_COPY_ATTEMPTS):
                    copy = subprocess.run(
                        ["gcloud", "storage", "cp", remote, str(staged / "videos" / local)],
                        capture_output=True,
                        check=False,
                    )
                    if copy.returncode == 0:
                        break
                    time.sleep(5 * (attempt + 1))
                else:
                    raise RuntimeError(f"staging {remote} failed {STAGE_COPY_ATTEMPTS} times: {copy.stderr[-500:]!r}")
            composite_head_file(
                staged, composite_out_root / repo / "videos", chunk, file_index, staged_records, composite_args
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = [
            pool.submit(build, repo, chunk, file_index, members)
            for (repo, chunk, file_index), members in sorted(groups.items())
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    for (repo, chunk, file_index), members in sorted(groups.items()):
        output = (
            composite_out_root
            / repo
            / "videos"
            / f"composite_{height}x{width}"
            / f"chunk-{chunk:03d}"
            / f"file-{file_index:03d}.mp4"
        )
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=nb_read_packets,width,height",
                "-of",
                "json",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        stream = json.loads(probe.stdout)["streams"][0]
        expected_frames = sum(reference["length"] for reference, _ in members)
        if (int(stream["nb_read_packets"]), stream["width"], stream["height"]) != (expected_frames, width, height):
            raise RuntimeError(
                f"{output}: {stream} but the reference timeline needs {expected_frames} frames at {width}x{height}"
            )
    return repos


def _gcs_sync(src: str, dst: str) -> None:
    subprocess.run(["gcloud", "storage", "rsync", "-r", "--checksums-only", src, dst], check=True)


def _verify_objects(destination: str, expected: set[str]) -> None:
    """Fail closed on incomplete uploads and on stray files from a failed earlier attempt."""
    prefix = destination.removeprefix("gs://").split("/", 1)[1] + "/"
    actual = {name.removeprefix(prefix) for name in _live_object_names(f"{destination}/")}
    if not expected or expected != actual:
        raise RuntimeError(
            f"{destination}: expected {len(expected)} files, missing {sorted(expected - actual)[:5]}, "
            f"unexpected {sorted(actual - expected)[:5]}"
        )


def _publish_tree(directory: Path, destination: str, *, reuse: bool = False) -> None:
    expected = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
    if not expected:
        raise RuntimeError(f"{directory}: no files to publish")
    if not reuse:
        _gcs_sync(str(directory), destination)
    _verify_objects(destination, expected)


def _object_exists(uri: str) -> bool:
    """Only a successful listing can establish absence. Even a missing bucket must abort the run."""
    return uri.removeprefix("gs://").split("/", 1)[1] in _live_object_names(uri)


def _is_published(root: str, unit: str) -> bool:
    return _object_exists(f"{root}/_published/{unit}")


def _require_undiscoverable(root: str, unit: str) -> None:
    info = f"{root}/{unit}/meta/info.json"
    if _object_exists(info):
        raise RuntimeError(f"Refusing to modify a discoverable dataset at {info}; inspect before retrying")


def _publish_dataset(task_dir: Path, root: str, unit: str) -> None:
    # Readers discover a dataset by info.json alone. Keep that file completely outside the
    # recursive upload until both payload trees are verified, even if the process is killed.
    _require_undiscoverable(root, unit)
    destination = f"{root}/{unit}"
    _publish_tree(task_dir / "data", f"{destination}/data")
    meta = task_dir / "meta"
    with tempfile.TemporaryDirectory(dir=task_dir) as scratch:
        payload = Path(scratch) / "meta"
        shutil.copytree(meta, payload)
        (payload / "info.json").unlink()
        _publish_tree(payload, f"{destination}/meta")
    info = f"{destination}/meta/info.json"
    subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0", str(meta / "info.json"), info], check=True)
    if not _object_exists(info):
        raise RuntimeError(f"Missing discovery file after upload: {info}")
    _publish_marker(root, unit)


def _publish_marker(root: str, unit: str) -> None:
    """Record that ``unit`` (a whole task, one shard, or a merged task) finished and is published."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as marker:
        marker.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        marker.flush()
        subprocess.run(["gcloud", "storage", "cp", marker.name, f"{root}/_published/{unit}"], check=True)


def _publish_composites(
    args: argparse.Namespace, directory: Path, repos: list[str], *, mark_individually: bool
) -> None:
    # Whole-task runs must still match every reference episode before reusing a partial merge's outputs.
    for repo in repos:
        marker = f"{args.task_id}.{repo}"
        published = _is_published(args.gcs_3cam_root, marker)
        _publish_tree(directory / repo / "videos", f"{args.gcs_composite_root}/{repo}/videos", reuse=published)
        if mark_individually and not published:
            _publish_marker(args.gcs_3cam_root, marker)


def _gcs_root(value: str) -> str:
    if not re.fullmatch(r"gs://[^/\s]+(?:/.*)?", value) or any(char in value for char in "*?[]#"):
        raise argparse.ArgumentTypeError("expected a literal gs://<bucket>/<prefix>")
    return value.rstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, help="e.g. task_362")
    parser.add_argument(
        "--work-dir", default=None, help="empty scratch root (default private directory under /dev/shm)"
    )
    parser.add_argument(
        "--gcs-3cam-root",
        type=_gcs_root,
        required=True,
        help="meta + data uploaded under <root>/<task_id>/",
    )
    parser.add_argument(
        "--gcs-composite-root",
        type=_gcs_root,
        help="composite videos uploaded under <root>/agibot_beta_<task_id>/",
    )
    parser.add_argument(
        "--gcs-stream-tmp-root",
        type=_gcs_root,
        required=True,
        help="temp GCS prefix the 3-camera videos are streamed to during conversion and read back by "
        "the composite from gs://; deleted per task unless --keep-camera-videos. Keeps /dev/shm bounded "
        "regardless of task size.",
    )
    parser.add_argument("--num-encode-workers", type=int, default=16)
    # Composite geometry and tiling. These must match the consuming `ImageViewConfig`; the output
    # directory is named by geometry alone, so two layouts must not share one geometry.
    parser.add_argument("--composite-height", type=int, default=448)
    parser.add_argument("--composite-width", type=int, default=544)
    parser.add_argument("--tile-layout", default="fastwam", choices=("fastwam", "row"))
    parser.add_argument(
        "--layout-reference-root",
        default=None,
        type=_gcs_root,
        help="training-tree root (e.g. the repack-v1 Beta root) whose head-camera file timeline the "
        "composites must follow; published under each matching agibot_beta_<task>[_pNN] repo name",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="positive cap selects a local-only smoke conversion (requires --keep-local, no GCS writes)",
    )
    # Episode-id shard: convert only sorted positions [start-idx, end-idx) and publish under
    # <task><repo-suffix>, so a task can be split across hosts (each shard a standalone _partK repo).
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=None)
    parser.add_argument("--repo-suffix", default="", help="e.g. _part0; appended to the published task id")
    parser.add_argument("--keep-local", action="store_true", help="don't delete work dir (debug)")
    parser.add_argument(
        "--keep-camera-videos",
        action="store_true",
        help="keep the streamed per-camera videos instead of deleting them after compositing; point "
        "--gcs-stream-tmp-root at --gcs-3cam-root to keep them in LeRobot layout beside meta/ and data/",
    )
    parser.add_argument(
        "--shard-only",
        action="store_true",
        help="convert episode positions [--start-idx, --end-idx) and publish them as <task><repo-suffix> "
        "(meta, data and per-camera videos) without compositing; a later --merge-shards run composites",
    )
    parser.add_argument(
        "--merge-shards",
        type=int,
        default=0,
        help="skip conversion and composite a task from this many shards published by --shard-only as "
        "<task>_s00, <task>_s01, ... in episode order",
    )
    parser.add_argument(
        "--merge-repos",
        default="",
        help="with --merge-shards, composite only these comma-separated reference repos and publish a "
        "<task>.<repo> marker for each, so a task's repos can be split across hosts",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="empty directory for the accumulating lerobot + composite output, separate from --work-dir. "
        "Use a dedicated directory on a large disk (e.g. NFS) to convert giants the RAM-disk can't hold.",
    )
    parser.add_argument(
        "--allow-giant",
        action="store_true",
        help="convert even if the episode count exceeds the /dev/shm safety cap; pair with "
        "--output-dir on a large disk.",
    )
    args = parser.parse_args()
    if args.max_episodes < 0 or args.start_idx < 0 or args.merge_shards < 0:
        parser.error("episode limits, start positions and shard counts cannot be negative")
    if args.max_episodes and (args.merge_shards or not args.keep_local):
        parser.error("--max-episodes requires --keep-local and cannot be used with --merge-shards")
    if (
        not args.shard_only
        and not args.max_episodes
        and (args.start_idx or args.end_idx is not None or args.repo_suffix)
    ):
        parser.error("episode ranges and repo suffixes require --shard-only or a local smoke conversion")
    if (
        not args.max_episodes
        and not args.merge_shards
        and not args.keep_camera_videos
        and args.gcs_stream_tmp_root == args.gcs_3cam_root
    ):
        parser.error("Use a separate temporary root or pass --keep-camera-videos to preserve dataset videos")
    if args.shard_only and args.merge_shards:
        parser.error("--shard-only and --merge-shards cannot be combined")
    if args.gcs_composite_root is None and not args.shard_only and not args.max_episodes:
        parser.error("--gcs-composite-root is required unless --shard-only")
    if args.layout_reference_root is None and not args.shard_only and not args.max_episodes:
        # Compositing stages each camera file from gs:// against the training tree's head timeline;
        # the earlier per-task path read the streamed videos back through a gcsfuse mount, which the
        # pods no longer allow.
        parser.error("--layout-reference-root is required unless --shard-only")
    if args.shard_only and not (args.keep_camera_videos and args.repo_suffix):
        parser.error(
            "--shard-only publishes the shard's videos for a later merge: pass --keep-camera-videos and --repo-suffix"
        )

    if not re.fullmatch(r"task_\d+(?:_[A-Za-z0-9]+)*", args.task_id) or not re.fullmatch(
        r"(?:_[A-Za-z0-9][A-Za-z0-9_-]*)?", args.repo_suffix
    ):
        parser.error("expected a task such as task_362 and a literal repo suffix without path separators")

    only_repos = frozenset(args.merge_repos.split(",")) if args.merge_repos else frozenset()
    if only_repos and (
        not args.merge_shards
        or any(not re.fullmatch(rf"agibot_beta_{re.escape(args.task_id)}(?:_p\d+)?", repo) for repo in only_repos)
    ):
        parser.error("--merge-repos requires --merge-shards and a comma-separated list of this task's repos")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    unit = args.task_id + args.repo_suffix
    if not args.max_episodes and _is_published(args.gcs_3cam_root, unit):
        logger.info("%s is already published; nothing to do", unit)
        return
    if not args.max_episodes:
        _require_undiscoverable(args.gcs_3cam_root, unit)
    published_repos = frozenset(
        repo for repo in only_repos if _is_published(args.gcs_3cam_root, f"{args.task_id}.{repo}")
    )
    if only_repos and published_repos == only_repos:
        logger.info("Every requested repo is already published; nothing to do")
        return

    for path in (args.work_dir, args.output_dir):
        if path is not None:
            root = Path(path).absolute()
            if ".." in root.parts or any(part.is_symlink() for part in (root, *root.parents)):
                parser.error(f"Custom scratch directory cannot traverse symlinks or '..': {root}")
            if not path or (root.exists() and (not root.is_dir() or any(root.iterdir()))):
                parser.error(f"Custom scratch directory must be absent or empty: {root}")
    if args.work_dir and args.output_dir:
        work, output = Path(args.work_dir).resolve(), Path(args.output_dir).resolve()
        if work.is_relative_to(output) or output.is_relative_to(work):
            parser.error("--work-dir and --output-dir must not overlap")

    with ExitStack() as cleanup:
        # Own only exclusively created children. Never sweep another run's scratch based on
        # a PID scan, a task name or a directory's age. Custom parent directories stay intact.
        def own(path: Path) -> Path:
            if not args.keep_local:
                cleanup.callback(shutil.rmtree, path)
            return path

        if args.work_dir:
            work = Path(args.work_dir)
        else:
            work = own(Path(tempfile.mkdtemp(prefix=f"agibot_{unit}_", dir=Path("/dev/shm"))))
        out_base = Path(args.output_dir) if args.output_dir else work
        src = work / "src"
        out = out_base / "lerobot_out"
        composites = out_base / "composite_out"
        for directory in (src, out, composites):
            directory.mkdir(parents=True)
            own(directory)
        logger.info("scratch: %s, outputs: %s", src, out_base)
        if args.merge_shards:
            _merge(args, src, composites, only_repos, published_repos)
        else:
            cache = own(Path(tempfile.mkdtemp(prefix=f"agibot_{unit}_", dir=CACHE_ROOT)))
            _convert(args, unit, src, out, composites, cache)


def _merge(
    args: argparse.Namespace,
    scratch: Path,
    composites: Path,
    only_repos: frozenset[str],
    published_repos: frozenset[str],
) -> None:
    sources = []
    for shard_index in range(args.merge_shards):
        shard = f"{args.task_id}_s{shard_index:02d}"
        if not _is_published(args.gcs_3cam_root, shard):
            raise RuntimeError(f"Cannot merge unpublished shard {shard}")
        shard_dir = scratch / shard
        for sub in ("meta", "data"):
            (shard_dir / sub).mkdir(parents=True)
            _gcs_sync(f"{args.gcs_3cam_root}/{shard}/{sub}", str(shard_dir / sub))
        videos = f"{args.gcs_stream_tmp_root}/{shard}/videos"
        _verify_objects(videos, set(_validate_dataset(shard_dir)))
        sources.append((shard_dir, videos))
    reference_repos = _composite_against_reference(
        args.task_id,
        sources,
        scratch,
        composites,
        args.layout_reference_root,
        args.num_encode_workers,
        args.composite_height,
        args.composite_width,
        args.tile_layout,
        only_repos=only_repos,
        published_repos=published_repos,
    )
    _publish_composites(args, composites, reference_repos, mark_individually=bool(only_repos))
    if not only_repos:
        _publish_marker(args.gcs_3cam_root, args.task_id)
    logger.info("DONE merge %s from %d shards", args.task_id, args.merge_shards)


def _convert(args: argparse.Namespace, unit: str, src: Path, out: Path, composites: Path, cache: Path) -> None:
    from agibot_utils.agibot_utils import get_task_info

    task_id_int = int(args.task_id.removeprefix("task_").split("_")[0])
    json_local = hf_hub_download(
        REPO_ID, f"task_info/{args.task_id}.json", repo_type="dataset", cache_dir=str(cache / "hf")
    )
    task_json = src / "task_info" / f"{args.task_id}.json"
    task_json.parent.mkdir()
    shutil.copy(json_local, task_json)
    task_info = get_task_info(task_json)
    episode_ids = sorted(e["episode_id"] for e in task_info)
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError(f"{args.task_id}: duplicate episode ids in task_info")
    end = len(episode_ids) if args.end_idx is None else args.end_idx
    if not 0 <= args.start_idx < end <= len(episode_ids):
        raise ValueError(f"{args.task_id}: invalid range [{args.start_idx}, {end}) for {len(episode_ids)} episodes")
    selected = episode_ids[args.start_idx : end]
    videos = None
    if args.max_episodes:
        selected = selected[: args.max_episodes]
    else:
        # Metadata download can take time. Recheck the marker immediately before removing
        # earlier chunks. Concurrent writers still need the driver's exclusive claim.
        if _is_published(args.gcs_3cam_root, unit):
            logger.info("%s was published during startup; preserving its videos", unit)
            return
        _require_undiscoverable(args.gcs_3cam_root, unit)
        if args.gcs_stream_tmp_root != args.gcs_3cam_root:
            _require_undiscoverable(args.gcs_stream_tmp_root, unit)
        videos = f"{args.gcs_stream_tmp_root}/{unit}/videos"
        _cleanup_gcs_prefix(videos)

    _fetch_proprio(task_id_int, selected, src, cache / "proprio")
    patch_converter_to_keep_three_cameras()
    patch_parallel_camera_encode()
    task_dir = _convert_incremental(args.task_id, task_id_int, src, out, task_info, selected, gcs_tmp_videos=videos)
    if videos is None:
        logger.info("Local smoke conversion complete at %s; nothing published", task_dir)
        return
    if not args.shard_only:
        reference_repos = _composite_against_reference(
            args.task_id,
            [(task_dir, videos)],
            src,
            composites,
            args.layout_reference_root,
            args.num_encode_workers,
            args.composite_height,
            args.composite_width,
            args.tile_layout,
        )
        _publish_composites(args, composites, reference_repos, mark_individually=False)
    _publish_dataset(task_dir, args.gcs_3cam_root, unit)
    if not args.keep_camera_videos:
        _require_undiscoverable(args.gcs_stream_tmp_root, unit)
        _cleanup_gcs_prefix(videos)
    logger.info("DONE %s", unit)


if __name__ == "__main__":
    main()
