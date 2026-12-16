# PhysicalAI Human-1M (vendor d0d4 workbench subset)

**Source:** [`nvidia/PhysicalAI-Human-1M-100K`](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K)
(CC BY 4.0, not gated). The LeRobot v3.0 files are in the Hugging Face bucket
[`nvidia/human-1m-100k-oss`](https://huggingface.co/buckets/nvidia/human-1m-100k-oss) under
`release-staging/oss_100k_v1/vendors/<vendor>/<batch>/v0/shard_XX/`. The bucket has no revisions.
The training copy dates from 2026-11-10. People wearing a head camera do tasks at a bench.
The recordings include 21 keypoints per hand and the head-camera pose.

The training copy used 11 batches from vendor `d0d4…` with a head camera and two wrist cameras.
It kept the left head image (`main`, 1280x720), both wrists (640x480), `data/` and `meta/`.
The step table used 232,632 episodes with at least two timed steps (4,903 h). The bucket has since
changed. Rebuild the table from the same copy you train on.

**Result:** `lerobot/human_1m_d0d4/<batch>/<shard>/`, 120 shards (8.065 TB), used for video training only.

## Copy the subset

Set `ROOT` to a local `human_1m_d0d4/` directory. The two release metadata files are at the
[bucket root](https://huggingface.co/buckets/nvidia/human-1m-100k-oss/tree/release-staging/oss_100k_v1).
The loader reads `meta/tasks.parquet` in each shard, so also copy the task table there.
To preview the download, add `--dry-run` to `hf buckets sync` and skip the inner `cp` loop.

```bash
(
    set -e
    bucket=hf://buckets/nvidia/human-1m-100k-oss/release-staging/oss_100k_v1
    vendor=vendor_d0d4ed553c3357ed4c5a25627fec32df
    mkdir -p "${ROOT:?}/release_meta"
    for file in batches.json cluster_names.parquet; do
        uvx --from huggingface_hub hf buckets cp "$bucket/$file" "$ROOT/release_meta/$file"
    done

    batches=(
        batch_056f1336f4ddd77513e0332a660cd0fe
        batch_25153c2aa2c79f9a597770680c2ba254
        batch_309e1503c28f4f0e9bf2f9b7ba8c49dc
        batch_3e838ad7b17afe80a478caa8c5566c6e
        batch_569bf25b7185b3077de3a90acdf15ddb
        batch_5e6ecaf892019828fc23cb99adaa4201
        batch_a0e525c80fc34eaf874123d2c40d0b96
        batch_a21b48165c548d8a455e0eedf80858b9
        batch_cb085129798db34657a80c06af123aa1
        batch_cd8edae201535641211ce15edcf04f4f
        batch_ed9884c30cdbe989b9024b627b0d9d80
    )
    for batch in "${batches[@]}"; do
        uvx --from huggingface_hub hf buckets sync "$bucket/vendors/$vendor/$batch/v0" "$ROOT/$batch" \
            --include "shard_*/data/*" --include "shard_*/meta/*" \
            --include "shard_*/videos/observation.images.main/*" \
            --include "shard_*/videos/observation.images.wrist_left/*" \
            --include "shard_*/videos/observation.images.wrist_right/*"
        for shard in "$ROOT/$batch"/shard_*; do
            cp "$shard/meta/chunk_000/tasks.parquet" "$shard/meta/tasks.parquet"
        done
    done
)
```

## Step table

From the repository root, set `TABLES` to the directory for `human_1m.npz` and run

    mkdir -p "${TABLES:?}"
    python scripts/build_human_1m_step_table.py --root "${ROOT:?}" --output-dir "$TABLES"

The [builder](../../scripts/build_human_1m_step_table.py) drops idle segments and episodes with
fewer than two remaining steps. Check [step boundaries](../argus_step_tables/README.md#clock-corrections)
against the frame timestamps before training.
