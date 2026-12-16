# RoboCOIN

**Source:** the `RoboCOIN/<repo>` datasets on [Hugging Face](https://huggingface.co/RoboCOIN), downloaded with
the project's own CLI (`robocoin-download` from the `robocoin` package on PyPI) in April 2026.
Neither the dataset revisions nor the package version were recorded. The release is already in LeRobot format.

**Result:** `lerobot/per_camera_true_aspect/RoboCOIN`, which the training mix reads: each repo's
`meta/` and `data/` with its videos re-encoded at their true aspect ratio. Repos and episodes are filtered when the
loader reads them (see `exclude_repos`, `UNUSABLE_REPOS` and `FROZEN_CAMERA_EPISODES` in
[`robocoin_lerobot_dataset.py`](../../packages/optimist-data/src/optimist_data/robocoin_lerobot_dataset.py)).

## Preparing the copy

To try one ungated task (50 episodes, 161 MB), set `RAW` to a local directory. Use the
[training directory name](#example-repositories) when a repository has been renamed.
For gated repositories, request access on the dataset page and run `uvx --from huggingface_hub hf auth login`.

    REPO=Agilex_Cobot_Magic_close_drawer_bottom
    uvx --from huggingface_hub hf download "RoboCOIN/$REPO" --repo-type dataset \
        --revision 6708c0045f2b6678f9c6e4389e34059666f3462b --local-dir "${RAW:?}/$REPO" \
        --include "meta/*" --include "data/*" --include "videos/*"

The [per-camera encoder](../per_camera_reencode/README.md) reads from Google Cloud Storage.
Set `BUCKET` to your bucket name without `gs://`. Use a fresh destination, with `gcloud` and
Application Default Credentials configured for the same account. Run from the repository root
with FFmpeg (`libx264`) and `ffprobe` on your path.

    (
        set -eu
        SRC="gs://${BUCKET:?}/lerobot/RoboCOIN/${REPO:?}"
        DEST="gs://$BUCKET/lerobot/per_camera_true_aspect/RoboCOIN/$REPO"
        for part in videos meta; do
            gcloud storage rsync --recursive "${RAW:?}/$REPO/$part" "$SRC/$part"
        done
        python scripts/encode_composite_videos.py --mode per_camera --crf 22 \
            --dataset-root "gs://$BUCKET/lerobot/RoboCOIN" --dataset "$REPO" \
            --bucket "$BUCKET" --gcs-prefix lerobot/per_camera_true_aspect/RoboCOIN --upload-workers 3
        for part in data meta; do
            gcloud storage rsync --recursive "$RAW/$REPO/$part" "$DEST/$part"
        done
    )

Verify that the destination contains 150 videos and 50 Parquet files before training. To train on the AgileX tasks, set
`include_agilex_cobot_magic_repos=True` in the RoboCOIN config and
[build the loader cache](../../docs/release/assets.md#robocoin-loader-cache) for your split.
The action recipes also require `agilex_r2_robocoin_episodes_r2c.parquet` before building the cache.
This separate table flags episodes with corrupt joint readings.

## Training subset

Of the 364 repositories listed, 331 were downloaded. The training copy has videos for 146 of them.
52 had 4:3 cameras, 24 had 16:9 cameras and 70 were `Agilex_Cobot_Magic_*` repositories added later.
Checks on all 13,700 episodes of those 70 repositories determined the camera delays, swapped wrists,
frozen cameras and unusable repositories in the loader.

The other 185 have only `meta/` and `data/`. Of these, 175 are outside `ALLOWED_ROBOT_TYPES` and seven
are in `UNUSABLE_REPOS`. `Cobot_Magic_cut_banana` and `Split_aloha_plate_storage` are validation-only
(`VAL_ONLY_REPOS`). The training configs exclude `Cobot_Magic_pour_water_a`.

## Example repositories

| Training directory | Hugging Face source | Example revision |
| --- | --- | --- |
| `Cobot_Magic_make_hamburger` | [Cobot_Magic_make_hamburger](https://huggingface.co/datasets/RoboCOIN/Cobot_Magic_make_hamburger) | `d98ee3a420da6704971312b55abd2afb52cb7edb` |
| `Split_aloha_stir_coffee` | [Agilex_Cobot_Magic_stir_coffee](https://huggingface.co/datasets/RoboCOIN/Agilex_Cobot_Magic_stir_coffee) | `f0c047faeb383ec601fabe4eedd0a30fc1458fd6` |
| `Agilex_Cobot_Magic_close_drawer_bottom` | [Agilex_Cobot_Magic_close_drawer_bottom](https://huggingface.co/datasets/RoboCOIN/Agilex_Cobot_Magic_close_drawer_bottom) | `6708c0045f2b6678f9c6e4389e34059666f3462b` |
