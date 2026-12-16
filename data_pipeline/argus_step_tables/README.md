# Argus step tables, arm labels and camera timing

The [Argus labels](../labelling/argus/README.md) supply the dense motor steps for several datasets.
To reproduce a table you need the original annotations, metadata for the episodes the loader reads
and the mapping between them. The release excludes the raw answers and finished tables.

## Join the answers to the episodes

The [Argus builder](../../scripts/build_argus_step_tables.py) joins `argus:sol61:dense` rows to the
training episodes and writes one table per dataset plus a `manifest.json` of join statistics. It covers
AgiBot World Beta, AgiBot World 2026, MolmoAct2-BimanualYAM and ABC-130k. Supply the loader-side
metadata with `--ours-dir` and keep the episode maps for the arm pass.

For ABC-130k, put the Parquet files under
`$STAGE/abc130k/*/*/<repo>/meta/loong/annotations/*/` and the matching `episodes.jsonl`,
`episode_index.json` and `meta/info.json` under `$META/abc/`. Set `OUT` to a local output
directory. The builder expects the full set of labels. It stops if the number of labelled
episodes differs from 130,621 by more than 1%.

    python scripts/build_argus_step_tables.py --datasets abc --argus-stage-dir "${STAGE:?}" \
        --ours-dir "${META:?}" --meta-cache-dir "${OUT:?}/maps" --output-dirs "$OUT/steps"

[RoboMIND 2.0](../../scripts/build_robomind2_argus_step_table.py) and
[Human-1M](../../scripts/build_human_1m_step_table.py) have separate builders.
RoboCOIN's table came from its own subtask annotations.

## Arm labels

The [arm pass](arm_pass/build_step_arms.py) rebuilds each episode's steps from the raw timeline, where
each row names its arm. If the rebuilt steps reproduce the table exactly, it takes the arm of each step.
Otherwise it aligns step texts in order, leaving unmatched steps without an arm. The loader adds the
arm prefix when it reads the table (`StepTable.with_arm_prefixes`).

For ABC, set `RAW` to the directory containing the original `episode_<stem>.json` answers.

    python data_pipeline/argus_step_tables/arm_pass/build_step_arms.py --dataset abc \
        --table "$OUT/steps/abc.npz" --raw-dirs "${RAW:?}" --episodes-json "$OUT/maps/abc_episodes.json" \
        --out "$OUT/arms/abc.npz" --manifest "$OUT/arms/abc.json"

Check the arm manifest for unmatched steps. For ABC and AgiBot World Beta, supply the episode maps
that connect the labelled recordings to the episodes the loader reads.

## Clock corrections

The first tables put time `t` at frame `round(t * 30)`. ABC recordings can drop frames or drift from
30 or 60 fps. Human-1M's step times follow the per-frame `timestamp` column. In both cases the original
rule could put a step on the wrong frame.

For ABC, the corrected tables place each step and its arm on the frame containing its timestamp.
For Human-1M, the same correction applied only to episodes whose steps the old rule reproduced exactly.
Only `abc.npz` and `human_1m.npz` changed. The original retiming scripts are unavailable.
Check the boundaries against recorded frames when rebuilding the tables.
