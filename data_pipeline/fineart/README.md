# FineART

**Source:** [`lerobot/FineART`](https://huggingface.co/datasets/lerobot/FineART)
at revision `135d9b0377a629058541c37ad1503fd4c2597848` (CC BY 4.0, not gated). Two WidowX AI arms face
each other. The source uses LeRobot v3.0.

**Result:** `lerobot/fineart/FineART`, LeRobot v2.1 with one parquet file per episode, 38,117 of the
release's 40,543 episodes (1,506 h). The plan step drops 1,938 episodes whose cameras drift by more than one frame,
487 whose rows and videos run at 90 Hz, and one blank episode. 34,366 videos are re-encoded (CRF 15) only to cut one
trailing frame. 78 of the 151 task titles are rewritten in the converter (`INSTRUCTION_REWRITES`). Duplicated
recordings and episodes with joint glitches are dropped by the loader, not here.

The committed converter `scripts/convert_fineart_to_lerobot.py` does every step after the raw copy (`measure`, `plan`,
`convert`, `finalize`).

## Steps

Set `SOURCE_ROOT` to a local directory. Download everything except `cam_low` (121,851 files, 1,567 GB).
Add `--dry-run` to check the selection first.

    uvx --from huggingface_hub hf download lerobot/FineART --repo-type dataset \
        --revision 135d9b0377a629058541c37ad1503fd4c2597848 --local-dir "${SOURCE_ROOT:?}" \
        --exclude "videos/observation.images.cam_low/*"

Set `OUTPUT_ROOT` to a fresh `lerobot/fineart/` directory. The converter writes `FineART/` under it.
Run all four steps on one host from the repository root, with FFmpeg (`libx264`) on your path.

```bash
export WORKER_INDEX=0
python scripts/convert_fineart_to_lerobot.py measure --source-root "${SOURCE_ROOT:?}" --output-root "${OUTPUT_ROOT:?}" --num-shards 1
python scripts/convert_fineart_to_lerobot.py plan --source-root "$SOURCE_ROOT" --output-root "$OUTPUT_ROOT"
python scripts/convert_fineart_to_lerobot.py convert --output-root "$OUTPUT_ROOT" --num-shards 1
python scripts/convert_fineart_to_lerobot.py finalize --output-root "$OUTPUT_ROOT"
```
