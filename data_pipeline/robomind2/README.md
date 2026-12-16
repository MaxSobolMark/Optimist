# RoboMIND 2.0

**Source:** the `X-Humanoid/RoboMIND2.0-*` datasets on ModelScope (HDF5 per episode), read at branch `master`
on 2026-11-01 without pinning a revision. Only the setups with a head camera and both wrist cameras
are used: AgileX, AgileX mobile and the six-camera Franka tasks. ARX and ARX mobile are left out (their timestamps are
whole seconds, so timing cannot be recovered), and so is UR5e (about 7 fps).

- [RoboMIND2.0-Agilex](https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0-Agilex)
- [RoboMIND2.0-Agilex-mobile](https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0-Agilex-mobile)
- RoboMIND2.0-Franka parts [1](https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0-Franka-Part-1), [2](https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0-Franka-Part-2), [3](https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0-Franka-Part-3), [4](https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0-Franka-Part-4), [5](https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0-Franka-Part-5)

**Result:** `lerobot/robomind2_v2/<setup>/`, LeRobot v2.1: 26,510 episodes, 217 h, 244 GB, with
each setup's `manifest.jsonl` recording every source episode and why any was left out. 277 episodes with a single-row
joint glitch and 41 duplicate recordings are excluded at finalize. AgileX mobile episodes carry
`observation.base_pose` / `observation.base_velocity`. An earlier build, `lerobot/robomind2`, is superseded.

The [converter](../../scripts/convert_robomind2_to_lerobot.py) stages individual episodes with `convert`
and writes the LeRobot datasets with `finalize` for each setup.

## Check camera timing before training

Some Franka recordings near 30 fps show possible disagreement between camera motion and arm state.
The converter pairs images and state from the same source row. A matching row count does not establish
capture-time alignment. Compare gripper events against images and inspect original capture times where
available. Motion correlation alone is ambiguous for static views, repeated motions and occlusion.
The reader does not apply a global camera shift. The gripper command delay is a separate adjustment.
If you exclude recordings, regenerate the dataset manifests, eligibility, catalogs and plans.

## Conversion

To try one [AgileX episode](https://modelscope.cn/api/v1/datasets/X-Humanoid/RoboMIND2.0-Agilex/repo?Revision=master&FilePath=data/agilex/write_number_1_on_whiteboard/success_episodes/0416_175057/data/trajectory.hdf5)
(105 MB), set `WORK` to an empty local directory and `BUCKET` to your bucket name without `gs://`.
Run from the repository root on Linux with `curl`, `gsutil` and Google Application Default Credentials.
Use fresh staging and output paths. The converter waits for 40 GiB plus twice the file size on disk
and 30 GiB plus three times the file size in memory.

    EPISODE=data/agilex/write_number_1_on_whiteboard/success_episodes/0416_175057/data/trajectory.hdf5
    printf '0\tRoboMIND2.0-Agilex\t%s\t104878195\n' "$EPISODE" > "${WORK:?}/manifest.tsv"

    export WORKER_INDEX=0
    STAGING="gs://${BUCKET:?}/staging/robomind2"
    python scripts/convert_robomind2_to_lerobot.py convert --manifest "$WORK/manifest.tsv" \
        --raw-root "gs://$BUCKET/robomind2_raw" --staging-root "$STAGING" --work-dir "$WORK" \
        --num-shards 1 --num-workers 1
    python scripts/convert_robomind2_to_lerobot.py finalize --setup agilex --manifest "$WORK/manifest.tsv" \
        --staging-root "$STAGING" --output-root "gs://$BUCKET/lerobot/robomind2_v2"

For this episode, expect one kept entry in `agilex/manifest.jsonl`, 150 rows at 30 fps
and three H.264 videos with 150 frames each.

For the full copy, list each `trajectory.hdf5` in the seven repositories above. The manifest has
one tab-separated row per file and no header. Its fields are host index (ignored), repository name
without `X-Humanoid/`, path within the repository and size in bytes. The converter sorts by repository
and path and downloads files absent from `--raw-root` directly from ModelScope.

The converter skips episodes with missing or frozen cameras, stalls over 0.5 s or fewer than 24 new
AgileX head-camera images per second. The 15 fps minimum for Franka applies to the recording rate.

Check the `convert` summary for `FAILED` entries and rerun until each episode has an `episode.json`
or a `skipped.json` with the reason. Run `finalize` once per `--setup` (`agilex`, `agilex_mobile` and
`franka`) with the same manifest, staging root and output root. It writes `<setup>/manifest.jsonl`.

To load just the example, set `discover_root` to `lerobot/robomind2_v2/` under your storage root,
`setups=("agilex",)` and `discover_split="all"`. The training split reserves the only episode for validation.

The original `--exclude` file mapped staging keys to reasons for exclusion. It is unavailable.
Recover the exclusions from the converted `manifest.jsonl` files before reusing episode indices.
Only older mobile conversions need `--base-pose-backfill`. The current converter keeps the base readings.
