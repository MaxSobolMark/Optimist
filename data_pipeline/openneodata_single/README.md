# OpenNeoData single-arm (UR5e and Flexiv Rizon 4s)

**Source:** [`NeoteAIEmbodied/OpenNeoData`](https://huggingface.co/datasets/NeoteAIEmbodied/OpenNeoData) (gated),
revision `d20bfaaa600c6b3dea314662641bd57d5ac67eac`, parts `ur/` (692 h, 32,987 episodes) and `flexiv/`
(412 h, 20,851 episodes). Each has one arm with a custom tactile gripper, LeRobot v3.0, 30 fps, a fixed
third-person camera and a wrist camera. The single-arm ARX-5 part is left out (its arms are guided by hand).

**Result:** `lerobot/openneodata_single/{ur,flexiv}/`: `third_view`, `left_wrist_view`, `data/` and
`meta/` as released (tactile views not copied; 724 GB with the parts below, sizes and LFS SHA-256s checked), plus these
files in each robot's `meta/`:

| File | What it is |
| --- | --- |
| `episodes/` (corrected), `episodes_release/` | data pointers fixed (132 UR, 84 Flexiv); originals kept |
| `row_flags.npy`, `row_flags_rule.json` | per row: bit 0 third-person camera moved (dropped), bit 1 motion not measurable (kept); the rule |
| `gripper_command_episodes.json`, `gripper_command_measurements.parquet` | episodes whose gripper action is a real command; the per-episode measurements |
| `task_rewrites.json` | release task texts rewritten in the mix's instruction style |
| `excluded_episodes.json` | episodes left out |

## Steps

### 1. Copy the two datasets

The download supplies the source videos, data and metadata. The [loader](../../packages/optimist-data/src/optimist_data/openneodata_single_lerobot_dataset.py)
also needs the corrections and labels above. The scripts that made them are outside this release.

Request access on the dataset page, then sign in with `uvx --from huggingface_hub hf auth login`.
Set `ROOT` to a local directory for the two robot folders.

    uvx --from huggingface_hub hf download NeoteAIEmbodied/OpenNeoData --repo-type dataset \
        --revision d20bfaaa600c6b3dea314662641bd57d5ac67eac --local-dir "${ROOT:?}" \
        --include "ur/*" --include "flexiv/*" --exclude "*_tactile/*"

### 2. Fix the data pointers

As in the release's other parts, `meta/episodes` lists the first episode of every data file under the previous file.
Rewrite the pointers from the data files' own `episode_index` columns, keep the originals in
`meta/episodes_release/`, and check every episode against the file its pointer names.

### 3. Third-person camera motion (`row_flags.npy`)

For each episode, take the background (median of 61 frames) with the arm and moved objects masked out,
then measure the frame-to-frame shift of the background alone. Check row alignment against the dataset
before writing `meta/row_flags.npy`. The camera-motion decoder used `-fps_mode`, which needs FFmpeg 5.1 or newer.

### 4. Gripper commands

Some episodes store the next measured opening instead of a command, and one UR5e task stores the command in other
units. `gripper_command_episodes.json` lists the episodes with a real command.
The loader masks the gripper action of the others.

### 5. Task rewrites

Each task text was checked against frames from the start, middle and end of two example episodes per robot.
The resulting `task_rewrites.json` files cover 86 UR5e and 72 Flexiv texts.

### 6. Excluded episodes

The episode-quality scan shared with [DROID](../droid_single/README.md) measures each camera's new frames
per second while the arm moves. Episodes whose wrist camera stays under 15 are dropped.
