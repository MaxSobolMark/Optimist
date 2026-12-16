# AgiBot World Beta

**Source:** [`agibot-world/AgiBotWorld-Beta`](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta)
(gated). The conversion read the default branch in September 2026. The revision and licence were
not recorded.

**Result:** `lerobot/per_camera_true_aspect/AgiBotWorld-Beta-lerobot-3cam-row`, which the training
mix reads: 157,474 episodes in 188 tasks, each task's `meta/` and `data/` with its `top_head`, `hand_left` and
`hand_right` videos re-encoded per camera.

## Steps

### 1. Converter environment

Request access on the dataset page and set `HF_TOKEN` in the environment. Use a separate Python 3.12
environment with `lerobot==0.5.1`, `datatrove`, `ray`, `tyro`, `h5py` and `httpx`. Set `ANY4LEROBOT` to a
checkout of [`any4lerobot` at `2ef2370`](https://github.com/Tavish9/any4lerobot/tree/2ef2370d66f307a52884acc878fba5eb081f7334).
The pipeline also uses FFmpeg and the Google Cloud CLI.

### 2. Proprioception

Each episode's `proprio_stats.h5` is in a shared tarball of about 48 GB. The converter first checks
`<task id>/<episode id>/proprio_stats.h5` under `BETA_PROPRIO_GCS_ROOT`, then streams missing files from
Hugging Face. Extracting the tarballs there once saves reading them again for each task.

### 3. Convert

The committed `scripts/agibot_beta_tpu_pipeline.py` converts one task (or one episode range of it) to LeRobot v3.0
with `scripts/convert_agibot_beta.py`. The training copy kept the per-camera videos beside `meta/` and `data/`
under `lerobot/AgiBotWorld-Beta-lerobot-3cam-row/<task>/`. Its composites used
`--tile-layout row --composite-height 192 --composite-width 768`.

Of the 188 tasks, 57 were converted whole and 131 in 432 shards of up to 400 episodes each.
`--merge-shards` publishes the task's composite videos and completion marker. The per-camera
LeRobot datasets remain in separate `_sNN` directories.

To try one episode of task 604, set `BUCKET` to your [storage root](../README.md#where-the-data-goes)
including `gs://` and `WORK_DIR` to an empty local directory. Run from the repository root.

    export PYTHONPATH="${ANY4LEROBOT:?}/agibot2lerobot:$PWD/scripts"
    export BETA_PROPRIO_GCS_ROOT="${BUCKET:?}/agibot_beta_proprio"
    python scripts/agibot_beta_tpu_pipeline.py --task-id task_604 --max-episodes 1 --keep-local \
        --work-dir "${WORK_DIR:?}" --gcs-3cam-root "$BUCKET/lerobot/AgiBotWorld-Beta-lerobot-3cam-row" \
        --gcs-stream-tmp-root "$BUCKET/agibot_beta_tmp"

This reads the source archives and keeps the per-camera videos under `$WORK_DIR/lerobot_out/`.
Both GCS arguments are required even for this local run, which skips compositing and uploads.

Use one writer per unit through publication. Each shard needs a dedicated suffix such as `_s00` and a nonempty
range of sorted episode positions. Whole-task publication requires the full input. A merge requires a marker
for every input shard. To keep the per-camera videos, set both GCS roots to the dataset root and pass
`--keep-camera-videos`. Whole tasks and merges also require `--gcs-composite-root` and the earlier
training copy's head-camera timeline (`--layout-reference-root`).

The loader discovers each leaf as soon as `meta/info.json` exists. The converter uploads and verifies the
remaining payload first, then creates `meta/info.json`, then writes the `_published/` marker. An
interruption between those last steps leaves a discoverable but unmarked leaf. The converter refuses to
replace its files or remove its videos. Inspect existing content and publication state before retrying.

The converter now stops on missing, corrupt or failed episodes. A failed save may already have written some
rows. Retry the entire unit after investigating the input or writer failure. A retry starts in a fresh directory,
checks the marker again before replacing unpublished video chunks, and verifies the files it published.
If stale extra files prevent publication, inspect that destination before retrying. The script does not sweep
shared scratch. After a killed process, verify ownership before removing its abandoned directories. Custom
scratch parents must be empty, so use a fresh directory for each attempt.

### 4. Per-camera re-encode

The videos were re-encoded per camera (top 384x512, wrists 226x302, x264 CRF 22) in the October 2026 pass, into
`lerobot/per_camera_reencoded/AgiBotWorld-Beta-lerobot-3cam-row`, and the whole tree was later
copied unchanged into `per_camera_true_aspect/` (its cameras are already 4:3, so the true-aspect pass left it alone);
see [per-camera re-encode](../per_camera_reencode/README.md).

## Gaps

- The 2026 conversion skipped upstream episodes that failed to decode. The list was not saved. A fresh
  conversion stops at such a hole and cannot automatically reproduce the historical subset.
- No revision was pinned for the source; `any4lerobot` and lerobot are pinned as above.
