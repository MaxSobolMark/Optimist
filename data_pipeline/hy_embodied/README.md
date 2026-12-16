# Hy-Embodied-0.5 VLA data

**Source:** [`tencent/Hy-Embodied-0.5-VLA-Data`](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data)
at revision `80cb414b241823a9a276fe3bb67831cd088cb1c5` (CC BY 4.0). The 22 Lance tables contain
two-handed teleoperation with a fixed top-down head camera, two wrist cameras and per-frame Chinese
task labels. The converter streams the tables from the Hub.

**Result:** `lerobot/hy_embodied/table_NNN/` (22 datasets), LeRobot v2.1 with per-camera H.264
240x424 (CRF 18), `observation.repeated_frame` / `unreadable_frame` flags, English `meta/tasks.jsonl` and the Chinese
originals in `meta/tasks_source.jsonl`: 250,135 episodes, 233.47M frames, 2,161.7 h. `manifest.jsonl` sits at the root;
169 release episodes have metadata but no rows and are recorded there.

The committed converter `scripts/convert_hy_embodied_to_lerobot.py` does every step (`plan`, `slots`, `convert`,
`finalize`).

## Steps

Set `OUT` to a fresh output root. The converter streams the Lance tables with `pylance==14.0.2` and
checks that the default branch still matches the pinned revision.

For `finalize`, set `TRANSLATIONS` to a JSON file mapping each of the 993 Chinese labels in
[`table_000/meta/tasks.parquet`](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data/blob/80cb414b241823a9a276fe3bb67831cd088cb1c5/table_000/meta/tasks.parquet)
to one English prompt. To match the training prompts exactly, you need the original
`_conversion/translations_v1.json`, which is separate from the Hub release.

On one machine, run in the project environment

```bash
uv run --no-sync --with pylance==14.0.2 python scripts/convert_hy_embodied_to_lerobot.py plan --output-root "${OUT:?}"
uv run --no-sync --with pylance==14.0.2 python scripts/convert_hy_embodied_to_lerobot.py slots --output-root "$OUT"
uv run --no-sync --with pylance==14.0.2 python scripts/convert_hy_embodied_to_lerobot.py convert --output-root "$OUT" --machine-index 0 --num-machines 1
uv run --no-sync --with pylance==14.0.2 python scripts/convert_hy_embodied_to_lerobot.py finalize --output-root "$OUT" --translations "${TRANSLATIONS:?}"
```
