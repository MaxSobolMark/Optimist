# Argus labels

Argus labels describe each episode as a play-by-play: dense motor steps ("reach for the cup with the right arm", ...)
as `[start, end)` frame ranges, plus mistakes, recoveries and failed key events with times. They cover AgiBot World
Beta, AgiBot World 2026, ABC-130k, MolmoAct2 YAM, RealOmin, RoboMIND 2.0 and DROID. The teacher,
distillation and action recipes use these tables to build Now/Next prompts for a clip. The IQL scorer
uses Flora for its step labels.

## Generate or supply annotations

Use the [Argus annotation code](https://github.com/Pantheon-Industries-Inc/argus) to label your episodes.
If GitHub returns 404, check that your account has access or ask the Argus maintainers. If you already
have compatible outputs, proceed directly to the table builders. Optimist does not bundle the full annotations.

Keep these outputs together for each dataset.

- Dense level-1 steps in Parquet with source `argus:sol61:dense`, episode identifiers and frame ranges.
  The [step table builder](../../../scripts/build_argus_step_tables.py) documents the staging layout and
  matching episode metadata for each supported pool.
- Raw per-episode Sol JSON responses for [arm attribution](../../argus_step_tables/arm_pass/build_step_arms.py).
  Preserve the episode maps emitted by the builder for ABC and AgiBot Beta.

Check a sample of labels against the training video timestamps before training. Review missing responses,
unknown arms and approximate matches in the arm attribution manifest.

## Build training tables

The main builders live in `scripts/`. The [table preparation notes](../../argus_step_tables/README.md) document further
processing.

- `build_argus_step_tables.py` keys the play-by-play steps of AgiBot World Beta, AgiBot World 2026, ABC-130k and
  MolmoAct2 YAM to the episodes the training loaders read. This means matching episodes across trees and fixing the
  clock where the released episode is a prefix or a rescaling of the one Argus saw. It writes one step table per
  dataset. Arm attribution and the ABC and Human-1M clock corrections are separate steps.
- `build_robomind2_argus_step_table.py` does the same for RoboMIND 2.0. RealOmin was labelled too, but the conversion
  it was trained on is not public, so it is left out of the release.
- `build_argus_step_vocabulary.py` builds the step vocabulary asset (verb lexicon and few-shot episodes) that the
  planner uses, from the arm-annotated tables.
