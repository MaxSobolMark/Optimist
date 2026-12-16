# DROID (single arm, from Cosmos3-DROID)

**Sources:**

- [`nvidia/Cosmos3-DROID`](https://huggingface.co/datasets/nvidia/Cosmos3-DROID), revision
  `5c11a20accb11497270a5247a7f1e66ad04c956c`, the success split only (57.6k episodes, 346 h,
  640x360 AV1 at 15 fps, LeRobot v3.0).
- DROID's raw release 1.0.1 (`gs://gresearch/robotics/droid_raw/1.0.1/`, public). Each success episode's
  `trajectory.h5` and `metadata_*.json` supply the control-step times and calibrations (115 GB, 119,371 objects).
- [`KarlP/droid`](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837),
  revision `bcb840c3b496533e0adf548a54b51f2f00057837`. The calibrations and `keep_ranges_1_0_1.json`
  are in the model repository.

**Result:** `lerobot/droid_single/`, LeRobot v3.0 with Cosmos3-DROID's data files and videos
(nothing re-encoded) and two cameras: `head`, per episode whichever exterior camera shows the
gripper more (always exterior camera 1 for the CLVR and RAD labs, whose calibrations are wrong), and `wrist`. Its
`meta/` adds `row_step_times_s.npy` (recorded step times; the robot logged 13.9-14.3 Hz while Cosmos stamps 15 fps),
`row_flags.npy` (pauses over 0.25 s, non-increasing camera times, unplaceable episodes, head camera moving; the file
before the head-motion bit is kept as `row_flags_v1.npy`), `head_choice.parquet` (each episode's camera scores and
pick), `control_rate_bin_hz` in `meta/episodes/`, `excluded_episodes.json` and `keep_ranges.parquet`.

The [loader](../../packages/optimist-data/src/optimist_data/droid_lerobot_dataset.py) needs the converted copy.
The scripts that selected the head camera and built the extra metadata are not included.

## Download

Set `RAW` to a local directory. Add `--dry-run` to check the selection first (628 GB for the success split).

    uvx --from huggingface_hub hf download nvidia/Cosmos3-DROID --repo-type dataset \
        --revision 5c11a20accb11497270a5247a7f1e66ad04c956c --local-dir "${RAW:?}/cosmos" \
        --include "success/*"
    uvx --from huggingface_hub hf download KarlP/droid --repo-type model \
        --revision bcb840c3b496533e0adf548a54b51f2f00057837 --local-dir "${RAW:?}/calibration" \
        --include "*.json"

## Matching the episodes

Use `episode_id` in `$RAW/cosmos/success/meta/episodes/` as the path under the public raw release.
For example, this downloads the timing and metadata for episode 0.

    EPISODE_ID=AUTOLab/success/2023-07-07/Fri_Jul__7_09:42:23_2023
    SRC="gs://gresearch/robotics/droid_raw/1.0.1/$EPISODE_ID"
    mkdir -p "${RAW:?}/1.0.1/$EPISODE_ID"
    gcloud storage cp "$SRC/trajectory.h5" "$SRC/metadata_*.json" "$RAW/1.0.1/$EPISODE_ID/"

Match `episode_id` against the values in `$RAW/calibration/episode_id_to_path.json` to get the calibration key.
The training copy aligned 57,604 of 57,639 success episodes to their raw files.
The head camera was chosen by projecting the grasp point (0.145 m along
the flange's +z) through the calibration. Only the metadata and choice of camera changed.

Bit 3 of `row_flags.npy` records head-camera motion, with hysteresis between 1.5 px and 0.7 px.
Check the lengths of the timing and flag arrays against the rows.

## Idle trimming

Write one row per success episode to `meta/keep_ranges.parquet`. Match `episode_id` to the episode
directory in the `trajectory.h5` path in `keep_ranges_1_0_1.json`. Use rows relative to the episode start.

- `episode_index` is the Cosmos episode index.
- `keep_first_row` is the start of the first interval.
- `keep_end_row` is the end of the last interval, exclusive.

Keep the gaps between intervals. For example, episode 9 has `[[29, 45], [62, 539]]` and keeps starts
in `[29, 539)`. If the entry is missing or the list is empty, use `[0, length)`. The loader applies
the episode exclusions and row flags separately.
