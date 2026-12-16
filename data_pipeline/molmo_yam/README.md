# MolmoAct2 Bimanual YAM

For new runs, follow the [Molmo YAM example](../../docs/release/molmo.md). It uses the original AV1
videos and [published labels](https://huggingface.co/datasets/CMU-AIRe/Optimist-Molmo-YAM) directly.
The historical re-encoding procedure below is optional.

**Source:** [`allenai/MolmoAct2-BimanualYAM-Dataset`](https://huggingface.co/datasets/allenai/MolmoAct2-BimanualYAM-Dataset)
at revision `e9f21ae15074330839f2ac25ed4b49d76dfa1f9c` (Apache-2.0, not gated). One LeRobot v3.0 dataset
of about 2.35 TB, with 32,246 episodes at 30 fps, three AV1 cameras (`top`, `left`, `right`) and a flat
14D joint state and action. The release includes per-frame instructions in `meta/tasks_annotated.parquet`.

**Result:** `lerobot/per_camera_true_aspect/molmo_yam/`. The training copy retains `meta/` and `data/`, adds
[`meta/episode_terminal_frames.parquet`](../../docs/release/assets.md#molmo-yam-terminal-frames)
and uses three cameras re-encoded at their original aspect ratios. The terminal-frame table is separate
from the original videos. The [published table](https://huggingface.co/datasets/CMU-AIRe/Optimist-Molmo-YAM)
matches the pinned dataset revision. The original generator is unavailable for new recordings.

## Steps

### 1. Download

Set `MOLMO_ROOT` to a local directory. Add `--dry-run` to check the size first.

    uvx --from huggingface_hub hf download allenai/MolmoAct2-BimanualYAM-Dataset --repo-type dataset \
        --revision e9f21ae15074330839f2ac25ed4b49d76dfa1f9c --local-dir "${MOLMO_ROOT:?}" \
        --include "meta/*" --include "data/*" --include "videos/*"

Expect 3,576 data files and 5,860 videos. Keep the original episode indices and lengths.

### 2. Episode ends

The original recordings can continue after task completion. The training table estimates the final
object release and arm retraction from joint state. [Install and verify the table](../../docs/release/assets.md#molmo-yam-terminal-frames)
before filtering the data. If you don't have it, leave Molmo YAM out of the training mix.

The pandas index is `episode_index`. Each row contains integer `num_frames` and `terminal_frame`.
The latter is a zero-based, inclusive frame within that episode. Later frames are ineligible as clip starts.
A value of `-1` excludes the entire episode. Keep these rows so that the table still covers the full dataset.

### 3. Per-camera re-encode

The [encoder](../per_camera_reencode/README.md) reads from Google Cloud Storage. Set `BUCKET` to your bucket
name without `gs://`. Run from the repository root with `gcloud`, FFmpeg and `ffprobe` on your path.
Set up Google Application Default Credentials and use fresh source and destination prefixes.
Check that all 5,860 videos reached `$SRC/videos` before starting the encoder.
The wrist cameras are named `left` and `right`, so give the camera order explicitly.

    (
        set -eu
        SRC="gs://${BUCKET:?}/lerobot/molmo_yam"
        DEST="gs://$BUCKET/lerobot/per_camera_true_aspect/molmo_yam"
        gcloud storage cp "${MOLMO_ROOT:?}/meta/info.json" "$SRC/meta/info.json"
        gcloud storage rsync --recursive "$MOLMO_ROOT/videos" "$SRC/videos"
        python scripts/encode_composite_videos.py --mode per_camera --crf 22 \
            --dataset-root "gs://$BUCKET/lerobot" --dataset molmo_yam --camera-override top,left,right \
            --bucket "$BUCKET" --gcs-prefix lerobot/per_camera_true_aspect
        gcloud storage rsync --recursive "$MOLMO_ROOT/data" "$DEST/data"
        gcloud storage rsync --recursive "$MOLMO_ROOT/meta" "$DEST/meta"
    )

Before training, verify that the destination contains all 5,860 videos, 3,576 data files and the terminal-frame table.
