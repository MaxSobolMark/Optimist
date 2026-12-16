# OpenNeoData UMI (two-hand)

**Source:** [`NeoteAIEmbodied/OpenNeoData`](https://huggingface.co/datasets/NeoteAIEmbodied/OpenNeoData)
at revision `d20bfaaa600c6b3dea314662641bd57d5ac67eac` (gated), part `umi/`. The 78,944 episodes
cover 1,909 h and 156 tasks with two hand-held grippers, LeRobot v3.0 at 30 fps. Each hand has one
640x480 fisheye wrist view and two tactile views. Check the dataset card for terms before reuse.

**Result:** `lerobot/openneodata_umi/`, both wrist views plus `data/` and `meta/` (1,648 GB, every
LFS file SHA-256 checked; tactile views not copied), with two changes to `meta/`:

- `meta/episodes` with corrected data pointers (516 episodes; the release's originals are kept in
  `meta/episodes_release/`, and the loader refuses a copy without that folder);
- `meta/frozen_camera_episodes.json`: 3,353 episodes in which a wrist camera shows fewer than 15 new frames per second
  while its hand moves; the loader leaves them out.

The dataset is used for video training only: each hand's pose is zeroed at its own start, so there is no shared frame
or gravity direction, and the loader hands out NaN poses with only the gripper openings.

## Download

Request access on the dataset page, then [sign in](../README.md#download-a-dataset). Set `ROOT` to an empty
local directory. The download puts the two wrist views, `data/` and `meta/` under `$ROOT/umi/`.

    uvx --from huggingface_hub hf download NeoteAIEmbodied/OpenNeoData --repo-type dataset \
        --revision d20bfaaa600c6b3dea314662641bd57d5ac67eac --local-dir "${ROOT:?}" \
        --include "umi/*" --exclude "*_tactile/*"

## Preparing the metadata

Check the size and SHA-256 of each LFS file. Use `$ROOT/umi/` as `lerobot/openneodata_umi/`.
The [loader](../../packages/optimist-data/src/optimist_data/openneodata_umi_lerobot_dataset.py) requires
both corrections below. The scripts that made them are outside this release.

1. **Data pointers.** The release lists the first episode of each data file under the previous file.
   Rebuild `data/chunk_index` and `data/file_index` from the files' `episode_index` columns and verify
   that every episode is present. Keep the original metadata under `meta/episodes_release/`. The lengths,
   row spans and video routing stay unchanged.
2. **Frozen cameras.** A still scene can repeat frames even when the camera works. Measure each wrist
   camera's rate of new frames only while the corresponding hand moves. Record episodes below the 15 fps
   threshold in `meta/frozen_camera_episodes.json` as `{"rule": "...", "episodes": [...]}`.
