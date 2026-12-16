"""Per-task driver: convert one AgiBotWorld-Beta task to LeRobot v3.0 (3-camera variant).

For a single task_id (e.g. ``task_327``), this script:

  1. Lists ``observations/<task_id>/*.tar`` on the HF repo.
  2. For each tarball: downloads to a per-task scratch dir, selectively
     extracts only the three keeper camera mp4s (``head_color.mp4``,
     ``hand_left_color.mp4``, ``hand_right_color.mp4``), deletes the tarball.
  3. Patches ``any4lerobot/agibot2lerobot``'s in-memory image config so the
     converter only emits three video streams (and only reads three mp4s per
     episode), then invokes its ``save_as_lerobot_dataset`` directly on the
     task.
  4. Moves the produced lerobot v3.0 task dir into the final destination,
     deletes the per-task scratch.

Pre-requisites (Phase 0 sbatch handles these):
  - ``<prep_root>/task_info/task_*.json`` downloaded from HF.
  - ``<prep_root>/proprio_stats/<task_id_int>/<episode_id>/proprio_stats.h5``
    pre-extracted from all proprio_stats tarballs.
  - any4lerobot checked out, with ``agibot2lerobot/`` on ``PYTHONPATH``.
  - HF_TOKEN set (Beta repo is gated).
"""

import argparse
import contextlib
from pathlib import Path
import shutil
import sys
import tarfile

from huggingface_hub import HfApi
from huggingface_hub import hf_hub_download

REPO_ID = "agibot-world/AgiBotWorld-Beta"
KEEP_CAMERAS = ("head", "hand_left", "hand_right")
KEEP_VIDEO_FILES = frozenset(f"{cam}_color.mp4" for cam in KEEP_CAMERAS)


def list_observation_tars(task_id_int: int) -> list[str]:
    """Return all observation tarballs for one task as repo-relative paths."""
    api = HfApi()
    return [
        entry.path
        for entry in api.list_repo_tree(
            REPO_ID,
            repo_type="dataset",
            path_in_repo=f"observations/{task_id_int}",
            recursive=False,
            expand=False,
        )
        if entry.path.endswith(".tar")
    ]


def _tar_member_is_keeper(name: str) -> bool:
    """Tarball members we want to keep on disk for downstream conversion."""
    # Per-episode layout inside the tar:
    #   <episode_id>/videos/<cam>_color.mp4
    #   <episode_id>/task_info.json  (rarely; mostly tasks live in the global task_info/)
    leaf = name.rsplit("/", 1)[-1]
    return leaf in KEEP_VIDEO_FILES or leaf.endswith(".json")


def download_and_extract(tar_repo_path: str, dest_root: Path, hf_cache_dir: Path) -> None:
    """Download one observation tarball and extract only keeper files into ``dest_root``.

    Strips any leading path components above the episode_id (the first all-digit
    segment), so the result lands at ``dest_root/<episode_id>/...`` regardless of
    whether the tar was packed as ``<eid>/...`` or ``observations/<task_id>/<eid>/...``.
    """
    local_tar = Path(
        hf_hub_download(
            REPO_ID,
            tar_repo_path,
            repo_type="dataset",
            cache_dir=str(hf_cache_dir),
        )
    )
    try:
        with tarfile.open(local_tar) as tf:
            for m in tf.getmembers():
                if not m.isfile() or not _tar_member_is_keeper(m.name):
                    continue
                parts = m.name.split("/")
                eid_idx = next((i for i, p in enumerate(parts) if p.isdigit()), None)
                if eid_idx is None:
                    continue
                m.name = "/".join(parts[eid_idx:])
                tf.extract(m, path=dest_root, set_attrs=False)
    finally:
        # Resolve the cache symlink to the underlying blob and unlink both so we
        # actually reclaim disk; hf_hub_download stores files via symlink-to-blob.
        real = local_tar.resolve()
        with contextlib.suppress(FileNotFoundError):
            real.unlink()
        local_tar.unlink(missing_ok=True)


def patch_converter_to_keep_three_cameras() -> None:
    """Mutate the upstream image config in-place so the converter only sees 3 cams.

    ``head_depth`` is preserved here because the converter unconditionally
    ``.pop()``s it from the features dict when ``save_depth=False`` (and would
    KeyError if absent). The converter's own logic then skips depth in both the
    frames dict and the videos dict, so leaving head_depth in the config has no
    downstream cost.
    """
    from agibot_utils import config as cfg

    images_cfg = cfg.AgiBotWorld_BETA_GRIPPER_CONFIG["images"]
    keep = {*KEEP_CAMERAS, "head_depth"}
    drop = [k for k in list(images_cfg) if k not in keep]
    for k in drop:
        images_cfg.pop(k)


def patch_parallel_camera_encode() -> None:
    """Encode an episode's camera videos concurrently instead of one at a time.

    The converter's per-episode work is dominated by writing each camera's video into the
    dataset's chunked layout (a stream-copy remux/concat per camera). Those camera
    operations are independent — each touches only its own ``videos/<camera>/...`` files —
    so they can run concurrently. The lone shared write is ``info.json`` during the very
    first episode (``episode_index == 0``), which is kept serial.
    """
    from concurrent.futures import ThreadPoolExecutor

    from agibot_h5 import AgiBotDatasetWriter
    from agibot_utils.lerobot_utils import compute_episode_stats
    from lerobot.datasets.feature_utils import validate_episode_buffer
    import numpy as np

    # Mirrors the converter's call, `writer.save_episode(videos, action_config, episode_data,
    # parallel_encoding)`, which passes all four positionally.
    def save_episode(self, videos, action_config, episode_data, parallel_encoding):
        episode_buffer = episode_data if episode_data is not None else self.episode_buffer
        validate_episode_buffer(episode_buffer, self._meta.total_episodes, self._meta.features)

        episode_length = episode_buffer.pop("size")
        tasks = episode_buffer.pop("task")
        episode_tasks = list(set(tasks))
        episode_index = episode_buffer["episode_index"]

        episode_buffer["index"] = np.arange(self._meta.total_frames, self._meta.total_frames + episode_length)
        episode_buffer["episode_index"] = np.full((episode_length,), episode_index)
        self._meta.save_episode_tasks(episode_tasks)
        episode_buffer["task_index"] = np.array([self._meta.get_task_index(task) for task in tasks])

        for key, ft in self._meta.features.items():
            if key in ["index", "episode_index", "task_index"] or ft["dtype"] == "video":
                continue
            episode_buffer[key] = np.stack(episode_buffer[key]).squeeze()
        for key in self._meta.video_keys:
            episode_buffer[key] = str(videos[key])

        ep_stats = compute_episode_stats(episode_buffer, self._meta.features)
        ep_metadata = self._save_episode_data(episode_buffer)

        # Block until the async image writer has flushed every queued PNG frame for this episode.
        # The video encode below reads those PNGs from disk; without this wait, an async image
        # writer (image_writer_processes/threads > 0) lets the encode race ahead and silently drop
        # frames (producing short, misaligned per-camera videos). The native save_episode does this;
        # this override must too. Harmless when the writer is synchronous.
        self._wait_image_writer()

        self.current_videos = videos
        video_keys = list(self._meta.video_keys)
        if video_keys:
            # Episode 0 writes the shared info.json per camera, so it must stay serial. Every
            # later episode touches only per-camera video files and can encode concurrently.
            can_parallelize = parallel_encoding and episode_index != 0 and len(video_keys) > 1
            if can_parallelize:
                with ThreadPoolExecutor(max_workers=len(video_keys)) as executor:
                    per_camera_metadata = executor.map(
                        lambda video_key: self._save_episode_video(video_key, episode_index), video_keys
                    )
                for metadata in per_camera_metadata:
                    ep_metadata.update(metadata)
            else:
                for video_key in video_keys:
                    ep_metadata.update(self._save_episode_video(video_key, episode_index))

        ep_metadata.update({"action_config": action_config})
        self._meta.save_episode(episode_index, episode_length, episode_tasks, ep_stats, ep_metadata)

        if not episode_data:
            self.clear_episode_buffer(delete_images=len(self._meta.image_keys) > 0)

    AgiBotDatasetWriter.save_episode = save_episode


def run_converter(
    src_path: Path,
    output_path: Path,
    task_id: str,
) -> None:
    """Invoke any4lerobot's per-task converter in-process (no ray, no subprocess)."""
    from agibot_h5 import save_as_lerobot_dataset
    from agibot_utils.config import AgiBotWorld_TASK_TYPE

    gripper_cfg = AgiBotWorld_TASK_TYPE["gripper"]["task_config"]

    json_file = src_path / "task_info" / f"{task_id}.json"
    local_dir = (output_path / "agibotworld" / task_id).resolve()
    save_as_lerobot_dataset(gripper_cfg, (json_file, local_dir), save_depth=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, help="e.g. task_327")
    parser.add_argument(
        "--prep-root",
        type=Path,
        required=True,
        help="Dir with pre-prepared task_info/ and proprio_stats/.",
    )
    parser.add_argument(
        "--scratch-root",
        type=Path,
        required=True,
        help="Per-task scratch root. The task gets <scratch_root>/<task_id>/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Final destination. The task gets <output_root>/<task_id>/.",
    )
    parser.add_argument(
        "--obs-persist-root",
        type=Path,
        required=True,
        help=(
            "Root for extracted observations that survive across attempts. The task gets "
            "<obs_persist_root>/<task_id>/ plus a sibling <task_id>.done/ of per-tarball "
            "markers. Lets a task that hits the 24h wall mid-download resume on resubmit "
            "instead of re-fetching every tarball from scratch."
        ),
    )
    parser.add_argument(
        "--keep-scratch",
        action="store_true",
        help="Don't delete the task scratch on success (for debugging).",
    )
    args = parser.parse_args()

    if not args.task_id.startswith("task_"):
        raise ValueError(f"--task-id must look like 'task_327', got {args.task_id!r}")
    task_id_int = int(args.task_id.removeprefix("task_"))

    final_dest = args.output_root / args.task_id
    if (final_dest / "meta" / "info.json").exists():
        print(f"[{args.task_id}] already converted at {final_dest}, skipping.")
        return

    task_scratch = args.scratch_root / args.task_id
    if task_scratch.exists():
        shutil.rmtree(task_scratch)
    task_scratch.mkdir(parents=True)

    # Extracted observations live outside task_scratch so they survive a 24h-wall kill;
    # the converter reads them through a symlink from the (ephemeral) src tree.
    obs_root = args.obs_persist_root / args.task_id
    done_dir = args.obs_persist_root / f"{args.task_id}.done"
    obs_root.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)

    src_path = task_scratch / "src"
    src_path.mkdir()
    # The converter expects a single root with task_info/, observations/, proprio_stats/.
    # Symlink to the pre-prepared dirs to avoid copying ~270 GB per task.
    (src_path / "task_info").symlink_to(args.prep_root / "task_info")
    (src_path / "proprio_stats").symlink_to(args.prep_root / "proprio_stats")
    (src_path / "observations").mkdir()
    (src_path / "observations" / str(task_id_int)).symlink_to(obs_root)

    hf_cache_dir = task_scratch / "_hf_cache"
    hf_cache_dir.mkdir()

    tars = list_observation_tars(task_id_int)
    if not tars:
        raise RuntimeError(f"[{args.task_id}] no observation tarballs found at observations/{task_id_int}/")
    already = sum(1 for tar in tars if (done_dir / Path(tar).name).exists())
    print(f"[{args.task_id}] {len(tars)} observation tarball(s); {already} already extracted.", flush=True)
    # Serial: HF rate-limits per-node, not per-stream, so concurrent downloads
    # split the same pipe with no aggregate speedup (verified by smoke test on
    # task_363: 4 parallel tarballs each took ~5.8h vs ~2.5h serial total).
    for tar in tars:
        marker = done_dir / Path(tar).name
        if marker.exists():
            print(f"[{args.task_id}] skip (already extracted) {tar}", flush=True)
            continue
        print(f"[{args.task_id}] fetching {tar}", flush=True)
        # The high-performance xet path occasionally races on blob/symlink creation;
        # a couple of retries turns that into a blip instead of a wasted 24h attempt.
        for attempt in range(3):
            try:
                download_and_extract(tar, dest_root=obs_root, hf_cache_dir=hf_cache_dir)
                break
            except (OSError, ConnectionError) as err:
                if attempt == 2:
                    raise
                print(f"[{args.task_id}] download attempt {attempt + 1} failed ({err}); retrying.", flush=True)
        marker.touch()
    shutil.rmtree(hf_cache_dir, ignore_errors=True)

    patch_converter_to_keep_three_cameras()
    patch_parallel_camera_encode()

    converter_out = task_scratch / "lerobot_out"
    run_converter(src_path=src_path, output_path=converter_out, task_id=args.task_id)

    produced = converter_out / "agibotworld" / args.task_id
    if not (produced / "meta" / "info.json").exists():
        raise RuntimeError(
            f"[{args.task_id}] converter ran but produced no meta/info.json at {produced}; "
            "check upstream skip list and stderr above."
        )
    final_dest.parent.mkdir(parents=True, exist_ok=True)
    if final_dest.exists():
        shutil.rmtree(final_dest)
    shutil.move(str(produced), str(final_dest))
    print(f"[{args.task_id}] moved to {final_dest}")

    if not args.keep_scratch:
        shutil.rmtree(task_scratch, ignore_errors=True)
        # The task is done and moved; the persisted extracts + markers are now dead weight.
        shutil.rmtree(obs_root, ignore_errors=True)
        shutil.rmtree(done_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
