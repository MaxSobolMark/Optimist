# AgiBot World 2026

**Source:** [`agibot-world/AgiBotWorld2026`](https://huggingface.co/datasets/agibot-world/AgiBotWorld2026)
at revision `95b159a10305a0385f369aba5d4b16242526d17b` (CC BY-NC-SA 4.0, not gated).
The release is already in LeRobot format. The training copy of ImitationLearning and RichInteraction
omitted the `observation.images.head_depth` videos (97 GB) and added three-camera rows under
`videos/chunk-NNN/composite_192x768/`. Every other file is byte-identical to the release.

**Result:** `lerobot/<part>/<env>/task_<id>/<range>/`. Set `discover_root` to `lerobot/` in the
[AgiBot World config](../../packages/optimist-data/src/optimist_data/data_configs/agibot.py).
The video mix reads ImitationLearning and RichInteraction.
The L1 action experts also read PhysicalReasoning and ReinforcementLearning.

## Steps

### 1. ImitationLearning and RichInteraction

The [transfer script](../../scripts/transfer_agibot_to_gcs.py) downloads each tarball, strips its outer `data/` folder and
uses `gcloud storage rsync --no-clobber` for the payload. It compares every object's name, size and CRC32C
with the extracted files before creating `meta/info.json`, which makes the leaf visible to the loader.
It records the archive SHA-256 and inventory digest as metadata on that final object.

Set `BUCKET` to your bucket name without `gs://` and `SCRATCH` to a local working directory.
Use the same account for `gcloud` and Application Default Credentials. The script reads the default
branch. Check the revision first, then try one validation episode (326 MB) from the repository root.

    GCS_PREFIX="gs://${BUCKET:?}/lerobot"
    REVISION=95b159a10305a0385f369aba5d4b16242526d17b
    python -c 'from huggingface_hub import HfApi; print(HfApi().dataset_info("agibot-world/AgiBotWorld2026").sha)'

If the printed revision matches `$REVISION`, the third archive of task 4439 is `458713_458713.tar.gz`.

    python scripts/transfer_agibot_to_gcs.py --subtree RichInteraction/CommercialSpaces/task_4439 \
        --scratch-root "${SCRATCH:?}" --gcs-prefix "${GCS_PREFIX:?}" --workers 1 --shard-id 2 --num-shards 3

To copy both parts (235 archives, 7.28 TB), run

    for part in ImitationLearning RichInteraction; do
        python scripts/transfer_agibot_to_gcs.py --subtree "$part" \
            --scratch-root "${SCRATCH:?}" --gcs-prefix "${GCS_PREFIX:?}"
    done

Give each leaf one writer. The script preserves the original videos. The loader can read the three
cameras directly. Keep any postprocessing in a separate copy.
Add `--dry-run` to check destinations without writing to GCS. This can still download and extract tarballs.
A rerun resumes a partial transfer only if all existing objects match and `meta/info.json` is absent.
A published leaf can be skipped without downloading when its inventory and the listed source SHA-256
match the recorded digests. An older marker without a receipt or a source without a listed SHA-256
requires `--revalidate-legacy` to download the archive and compare every file. This leaves the old marker
unchanged. Mismatches, including unexpected objects, stop that leaf without overwriting it. For a damaged
or modified published leaf, use a fresh prefix. Keep readers away from suspect legacy copies.

### 2. PhysicalReasoning and ReinforcementLearning

PhysicalReasoning keeps `data/`, `meta/` and the `top_head`, `hand_left` and `hand_right` videos (98 task
leaves, 8,272 episodes, 482 GB). Set `RAW` to a local directory. The source has an extra `lerobot/`
between the upload name and the task. Copy the task folders directly under each upload.

    PART='PhysicalReasoning/opensourcev4-*/lerobot/task_*/*'
    uvx --from huggingface_hub hf download agibot-world/AgiBotWorld2026 --repo-type dataset \
        --revision "${REVISION:?}" --local-dir "${RAW:?}" \
        --include "$PART/data/*" --include "$PART/meta/*" \
        --include "$PART/videos/*/observation.images.top_head/*" \
        --include "$PART/videos/*/observation.images.hand_left/*" \
        --include "$PART/videos/*/observation.images.hand_right/*"
    for upload in opensourcev4-20261001 opensourcev4-20261003; do
        gcloud storage rsync --recursive "$RAW/PhysicalReasoning/$upload/lerobot" \
            "${GCS_PREFIX:?}/PhysicalReasoning/$upload"
    done

[ReinforcementLearning](https://huggingface.co/datasets/agibot-world/AgiBotWorld2026/tree/95b159a10305a0385f369aba5d4b16242526d17b/ReinforcementLearning)
has 99 tarballs (4.2 TB). The training copy keeps 10,293 episodes (399 GB) across all 99 archives.
Strip the outer `data/` directory of each archive. Keep the episode parquet files under `data/`,
`meta/{info.json,episodes.jsonl,episodes_stats.jsonl,tasks.jsonl}` and the same three camera streams
as PhysicalReasoning.

The [loader](../../packages/optimist-data/src/optimist_data/agibot_world_lerobot_dataset.py) expects
`ReinforcementLearning/<env>/task_<id>/<trajectory type>__<range>/`. Use `Untyped` for archives
filed directly under a task. The transfer script preserves the source paths, so prepare this layout
separately. The [action recipes](../../src/optimist/training/config/configs/ltx.py) read only
`ExpertDemonstration` (42 archives) and `Untyped` (36 archives).
