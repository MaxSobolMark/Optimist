# RealSource World

**Source:** [`RealmanRobot/RealSource-World`](https://huggingface.co/datasets/RealmanRobot/RealSource-World)
(gated, CC BY-NC-SA 4.0), revision `7b9a1667ba69032404f5299eba0837be68da16c7`, all 41 task folders.
Two RM75 arms on a lift, LeRobot v2.1. All three cameras (head and both wrists) record 1280x720 H.264
video at 30 fps. The converter copies the videos byte for byte and corrects `video.codec` in
`meta/info.json` from `av1` to `h264`.

**Result:** `lerobot/realsource`, 26,670 episodes in 41 `RealSource_*` datasets (698.6 GB), with
`_conversion/plan.json` and `manifest.jsonl`. The converter also stores a per-row head-camera path measured from the
head video (`observation.head_camera_path`), since the head's pan/tilt joints and the wheeled base are not recorded,
and fixes two tasks whose parquet and video files are offset by a constant number of files. Nine task titles are
rewritten in the converter (`INSTRUCTION_REWRITES`).

The [converter](../../scripts/convert_realsource_to_lerobot.py) does every step after the raw copy (`plan`,
`convert`, `measure-head-motion`, `finalize`).

The action recipes also need the separate `rs_rig_table_r2c.parquet` to identify each episode's
recording unit. The converter does not generate this table.

## Steps

### 1. Raw copy (700 GB, 107,116 files)

Accept the terms on the dataset page, then sign in with `uvx --from huggingface_hub hf auth login`.
Set `SOURCE_ROOT` to an empty local directory. The command below downloads all 41 task folders and `RS-02/`.
To try one task first (15 episodes, 345 MB), replace `--include "*/*"` with `--include "Making_steamed_potatoes/*"`.

    uvx --from huggingface_hub hf download RealmanRobot/RealSource-World --repo-type dataset \
        --revision 7b9a1667ba69032404f5299eba0837be68da16c7 --local-dir "${SOURCE_ROOT:?}" --include "*/*"

The original copy was checked by size. Checking the LFS SHA-256 digests on one shard found five truncated
files, which were replaced.

### 2. Convert

Set `OUTPUT_ROOT` to a fresh local directory. Run from the repository root in the Optimist environment on one host.

    export WORKER_INDEX=0
    python scripts/convert_realsource_to_lerobot.py plan --source-root "${SOURCE_ROOT:?}" --output-root "${OUTPUT_ROOT:?}"
    python scripts/convert_realsource_to_lerobot.py convert --output-root "$OUTPUT_ROOT" --num-shards 1
    python scripts/convert_realsource_to_lerobot.py measure-head-motion --output-root "$OUTPUT_ROOT" --num-shards 1
    python scripts/convert_realsource_to_lerobot.py finalize --output-root "$OUTPUT_ROOT"

`measure-head-motion` uses the [RS-02 arm models](../../docs/release/assets.md#robot-geometry-for-offline-data-loading).
`finalize` checks that every episode was measured before writing the dataset metadata and manifest.

### 3. Copy to Google Cloud Storage (optional)

Set `BUCKET` to your [storage root](../README.md#where-the-data-goes), including `gs://`.
For a trial run, use a separate prefix.

    gcloud storage rsync --recursive "${OUTPUT_ROOT:?}" "${BUCKET:?}/lerobot/realsource"
