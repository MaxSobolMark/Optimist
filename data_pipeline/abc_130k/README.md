# ABC-130k

**Source:** [`XDOF/ABC-130k`](https://huggingface.co/datasets/XDOF/ABC-130k)
(gated). The June 2026 copy used the default branch without pinning a revision. The licence was not
recorded. Each episode has one `episode.mcap` under `data/{train,val}/<task>/episode_<uuid>/`
(about 21 TB in all). The December 2026 listing omits 217 episodes from the original index.

**Result:** `lerobot/per_camera_true_aspect/abc_130k`, which the training mix reads: 130,917 episodes
(4,131 h at 30 fps), LeRobot v2.1, with `top`, `left` and `right` videos at their true aspect ratio and the wrist videos
rebuilt on 2026-11-19 so their frames match the rows by recording time. Three sidecars sit outside the dataset:
`abc_130k_episode_timing/episode_timing.jsonl`,
`abc_130k_episode_exclusions/camera_sync.json` and
`abc_130k_gripper_types/labels.json`.

## Steps

### 1. Convert

Request access on the dataset page, then [sign in](../README.md#download-a-dataset). To try one episode
locally (23 MB), set `RAW` to a local directory and run from the repository root with FFmpeg and `ffprobe` on your path.

    EPISODE=data/val/erase_the_whiteboard/episode_5fdf8848-c238-4f75-897b-a8521bb4406f/episode.mcap
    uvx --from huggingface_hub hf download XDOF/ABC-130k "$EPISODE" --repo-type dataset \
        --revision d4c79f5aecb902f3157e6139661cb1b0b2a36689 --local-dir "${RAW:?}"
    python scripts/convert_abc_to_lerobot_tpu_stream.py --local-mcap "$RAW/$EPISODE"

This writes the parquet file and four videos to `abc_local_out/`. The revision above pins only this example.

The committed `scripts/convert_abc_to_lerobot_tpu_stream.py` streams each episode's MCAP into memory, extracts the
cameras, aligns the 14 joint values and actions to the top camera's frames, writes the per-episode parquet and meta
sidecar, uploads them, and assembles `meta/` with `--finalize`. Hosts split the episodes by `episode_index %
NUM_SHARDS`. `episode_index` is the episode's position in the sorted repository listing `(split, task, uuid)`, and that
listing is cached in `meta/episode_index.json`.

**To reuse the training labels, obtain the original `meta/episode_index.json` before rebuilding.**
Deleting an episode shifts every later index in a fresh listing. The step tables, mistake windows,
exclusions and gripper labels all use the original indices.

The original index has 130,920 entries. Preserve their indices, leave out tasks added since the
conversion and apply the `camera_sync.json` exclusions for the 217 deleted episodes when sampling.
The training copy contains 130,917 episodes. Three were missing at conversion time.

#### Running the release converter

For the full conversion, export `HF_TOKEN`, `ABC_BUCKET` (your bucket name without `gs://`) and
`ABC_DST_PREFIX` (a fresh prefix, default `lerobot/abc_130k`). Export `ABC_EMIT_PER_CAMERA=1` for step 2.

Both video layouts keep the first N top-camera rows, where N is the shortest
camera stream. For each row the converter takes the nearest wrist frames by MCAP log time, choosing the earlier
frame on ties. It stops before uploading an episode if either wrist misses any row by more than 100 ms. Investigate
the source and explicitly exclude any unusable episode on every shard and during finalization. Changed wrist
selections need an extra lossless encode in scratch. Reduce worker count if space is limited. Existing videos are
reused on retry, so never resume an index-aligned conversion into the same prefix.

To preserve the original IDs, put the index at `$ABC_DST_PREFIX/meta/episode_index.json` in your bucket.
For each known missing episode, pass `--exclude-episode-index N` to every worker and the finalizer.
Keep the same exclusions across retries. This leaves gaps in IDs. Read `episodes.jsonl` for the actual episode
set. The 258 sampling exclusions below do not identify the three missing outputs. Recover those IDs by
comparing the original index and episode manifest.

On one host, run `WORKER_INDEX=0 NUM_SHARDS=1 python scripts/convert_abc_to_lerobot_tpu_stream.py`
with the exclusions above. After it succeeds, run the same command with `--finalize`.

Finish all worker shards and any camera backfills before running `--finalize` once with every video output you
want to declare enabled. For example, set both `ABC_EMIT_COMPOSITE=1` and `ABC_EMIT_PER_CAMERA=1` to publish both.
A failed episode makes the worker exit unsuccessfully. Retry that shard before finalizing. Finalization checks
the exact sidecar set, episode identities, folder-derived task IDs, nonblank and consistent instructions,
the Parquet column names and types, all four row index columns, and the presence of nonempty enabled videos.
It does not scan every vector for width or values, decode videos, rebuild the wrist alignment below, or
correct the historical mixed frame rates.

The historical worker assigned task IDs by sorted folder name. The old finalizer independently sorted
instruction text to write `tasks.jsonl`. When these orders differ, looking up a Parquet task ID in that
file can return the wrong prompt. Before reusing historical outputs, join each Parquet task ID to `tasks.jsonl`
and compare its text with the matching episode sidecar. The current converter preserves the worker ID and
rejects conflicting labels. If every episode for a folder is excluded, its task ID stays unused. Use the
explicit IDs in `tasks.jsonl` rather than row positions. This change does not repair stored datasets.

The finalizer creates `meta/info.json` last. An interrupted publication can be resumed with identical inputs.
All uploads are create-only. Workers reject `OVERWRITE=1`. After publication, a worker may only add missing
videos for the same selection, after verifying the retained episode and task mapping. This does not change the
advertised cameras. Changed metadata requires a fresh prefix. Avoid concurrent writes during finalization.

#### Checking a copy before use

Run these read-only checks from the repository root. `ABC_ROOT` is the dataset directory containing `meta/`,
either a local path or a GCS URI with read access.

    python -m scripts.release.verify_abc "$ABC_ROOT"
    python -m scripts.release.verify_abc "$ABC_ROOT" --check-sidecars --check-parquet

The first command checks the original source index, episode manifest and task mapping. It counts absent
source IDs separately because a copy may omit unavailable episodes. Compare that count with the intended
exclusions. The second command also reads each present sidecar and the Parquet schema and row indices
for every episode. On a large remote copy this can take hours. It requires PyArrow. GCS reads require
the Google Cloud Storage Python client. Neither command verifies the source MCAP contents.

After correcting a copy, invalidate dataset metadata caches and rebuild any cached prompts, embeddings or
latent bundles derived from the old mapping before resuming production.

### 2. True-aspect re-encode (2026-11)

The per-camera videos were re-encoded at their true aspect ratio into `per_camera_true_aspect/abc_130k`, and `meta/`
and `data/` copied beside them; see [per-camera re-encode](../per_camera_reencode/README.md).

### 3. Episode timing

Set `TIMING_PATH` to a file outside the dataset root.

    python scripts/compute_abc_episode_timing.py --root "${ABC_ROOT:?}" --output-path "${TIMING_PATH:?}"

### 4. Wrist-camera exclusions

The wrist videos were rebuilt by matching camera frames to row timestamps. The training copy's
`camera_sync.json` excludes 258 episodes. In 41 a wrist frame was more than 100 ms from its row.
The other 217 had been deleted from Hugging Face.

### 5. Gripper types

ABC stations carry linear, crank or flexible-tip grippers. The per-episode labels (`linear`, `crank` or
`unknown`) combine calibration, visual inspection of the wrist cameras and gripper torque, which only
crank grippers log. Obtain `labels.json` and `camera_sync.json` separately for the original episode index.
