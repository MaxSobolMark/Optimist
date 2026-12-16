> Historical procedure. This archive omits the original lab jobs and their private inputs.

# Relabelled Flora steps

The IQL scorer learns to evaluate a clip under alternative instructions. Each relabelled goal
describes an outcome the clip should **not** achieve from the start of the step until three seconds
after its end. The original campaign checked this assumption on a sample of held-out episodes.

## Using the prepared tables

Point `data.flora_step_tables_dir` at `steps/` and `data.flora_step_goals_dir` at `goals/` from the
same annotation package. [Verify each pair](../../README.md#verify-prepared-flora-annotations)
before training. The [Flora guide](../flora/README.md#use-prepared-tables) explains which inputs
are available for Molmo YAM. The historical totals below include datasets omitted from the release.

The release removes 13 FineART `wrong_bin` goals that rendered the same prompt as the successful
step. Each affected step retains at least one alternative and its original relabelling probability.
The check only detects identical rendered text. Other wording can still describe the same task.

## Rebuild goal tables

The [goal table builder](../../../scripts/build_flora_goal_tables.py) converts reviewed goals into
training tables. Generating and auditing candidate goals is a separate process. The builder needs
the following inputs.

- `--step-tables-dir` with one matching `<dataset>.npz` per dataset.
- `--relabels-dir` with compressed `<dataset>.jsonl.gz` goal rows, task groups in `audit/index.json`
  and approved pairs of group and goal kind in `audit/recommended_cells.json`. Each goal row must
  match its repository, episode, frame range and step text. The original rows also recorded the
  dataset, step index, kind, goal, group, setting, strictness and source tables.
- `--datasets` with the selected names and `--out-dir` for the resulting tables and `summary.json`.

**Check coverage before training.** If a dataset lacks a goal export, the builder writes a table
with no goals. Eight of the nine inspected historical robot tables contained alternatives. AgiBot
World had 322,878 steps and no alternatives, so its samples retained their original instructions.
Check the goal counts and relabelling probabilities for each rebuilt table. The builder reports
`rows_excluded_identical_prompt` and computes probabilities using only steps with distinct goals.

## How the original goals were selected

1. The team grouped episodes by repeated task within each dataset. A total of 1,057 groups covered
   80% of steps across 499 shards. The training loader supplied frames for review clips.
2. Claude Opus watched sample episodes and identified swaps that made sense in each scene. Goals
   could change the `object`, `destination`, `colour` or bin (`wrong_bin`), describe a pick or place
   involving another object in the `scene`, or use a `task` seen in more than ten episodes.
3. Each group's rules replaced earlier per-step parsing. The team tried 36 settings that varied
   object families, how far before and after a step to check for success, and how to treat similar
   objects that could make a goal ambiguous.
4. Opus checked the candidate goals on held-out episodes. For each group and goal kind, the team
   selected the setting with the widest coverage and no achieved goal among at least 20 audited
   goals on five screening episodes, then checked three further episodes.
5. The final filter removed ABC scene and task goals and two group and kind pairs without check
   examples. This left 660 pairs and 3,207,304 goals across 1,058,180 steps, or 13% of robot steps.

Before filtering, 286 of 12,542 goals on the check episodes were judged true (2.3% overall,
7.1% for ABC and 0.4–3.2% elsewhere). A fit to the check counts estimated a rate of 0.7–0.8%
after filtering. The team did not directly measure the filtered rate.

The release excludes the review runners, pilot scripts, per-shard files and individual verdicts.
It also excludes the private TRI LBM groups, goals and audit episodes.
