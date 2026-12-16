"""Build the relabelled-goal tables (`argus_step_tables.StepGoals`) that value training reads, one per Flora step table.

The relabelling run wrote one row per goal (`<dataset>.jsonl.gz`: repo_id, episode, start_frame, end_frame,
step_text, kind, goal, group), the tasks it relabelled (`audit/index.json`: group, dataset, repo_id, caption) and the
(group, kind) cells that passed its audit (`audit/recommended_cells.json`). A group is one task: the episodes of one
repository that share an episode caption. This script keeps the goals of the passing cells, ties each to its step row
in the step table (by repository, episode, frames and text; any mismatch is an error), and sets each step's relabel
probability so that every task with goals has the same share of relabelled samples:

    probability = min(max_probability, target_share / share of the task's frames inside steps with goals)

where a task's frames are those up to each episode's last step end, the frames value training samples. A dataset
without a `<dataset>.jsonl.gz` gets a table with no goals.

Usage:
    uv run scripts/build_flora_goal_tables.py --relabels-dir gs://.../relabels/flora_groups_v1 \
        --step-tables-dir gs://.../step_tables/flora_v2 --out-dir gs://.../step_goals/NAME \
        --datasets abc agibot_beta ...
"""

import collections
from collections.abc import Iterable, Mapping
import dataclasses
import gzip
import io
import json
import re
from typing import Any

import etils.epath as epath
import numpy as np
import tyro

from optimist_core import prompt_style as _prompt_style
from optimist_data import argus_step_tables

# The relabelling run's goal templates put "the" before object names that already begin with it ("Pick up the the
# cup"); the goals are stored with the article once.
_DOUBLED_ARTICLE = re.compile(r"\b(the) the\b", re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class Args:
    relabels_dir: str
    """The relabelling run's output: `<dataset>.jsonl.gz`, `audit/index.json` and `audit/recommended_cells.json`."""
    step_tables_dir: str
    """Directory of the Flora step tables the goals are written for."""
    out_dir: str
    """Where `<dataset>.npz` and `summary.json` are written."""
    datasets: tuple[str, ...]
    target_share: float = 0.20
    """Share of each task's samples that get a relabelled goal."""
    max_probability: float = 0.5
    """Cap on a step's relabel probability, so every step is still seen with its own text."""


def build_step_goals(
    table: argus_step_tables.StepTable,
    relabel_rows: Iterable[Mapping[str, Any]],
    *,
    passing_cells: set[tuple[str, str]],
    group_of_task: Mapping[tuple[str, str], str],
    target_share: float,
    max_probability: float,
) -> tuple[argus_step_tables.StepGoals, dict[str, Any]]:
    """The goals of `table`'s steps from `relabel_rows` in `passing_cells`, and a summary of them.

    `group_of_task` maps a task, `(repo_id, episode caption)`, to its relabelling group. A relabel row must name a
    step of the table, with the table's text, in an episode of its group's task.
    """
    episode_row_of = {
        (table.repo_ids[repo], int(episode)): row
        for row, (repo, episode) in enumerate(
            zip(table.episode_repo_index.tolist(), table.episode_index.tolist(), strict=True)
        )
    }
    step_row_of = {
        (int(episode_row), int(start), int(end)): step_row
        for step_row, (episode_row, start, end) in enumerate(
            zip(
                table.step_episode_row.tolist(),
                table.step_start_frame.tolist(),
                table.step_end_frame.tolist(),
                strict=True,
            )
        )
    }

    def task_of(episode_row: int) -> tuple[str, str]:
        return (
            table.repo_ids[table.episode_repo_index[episode_row]],
            table.captions[table.episode_caption_index[episode_row]],
        )

    goals_of_step: dict[int, set[tuple[str, str]]] = collections.defaultdict(set)
    group_of_step: dict[int, str] = {}
    num_rows = num_passing_rows = num_identical_prompts = 0
    for row in relabel_rows:
        num_rows += 1
        if (row["group"], row["kind"]) not in passing_cells:
            continue
        num_passing_rows += 1
        episode = (row["repo_id"], int(row["episode"]))
        if episode not in episode_row_of:
            raise ValueError(f"{table.dataset}: the step table has no episode {episode}.")
        episode_row = episode_row_of[episode]
        step = (episode_row, int(row["start_frame"]), int(row["end_frame"]))
        if step not in step_row_of:
            raise ValueError(f"{table.dataset} {episode}: the step table has no step over frames {step[1:]}.")
        step_row = step_row_of[step]
        if table.step_texts[step_row].strip() != row["step_text"].strip():
            raise ValueError(
                f"{table.dataset} {episode} step at frame {step[1]}: the table says "
                f"{table.step_texts[step_row]!r}, the relabel row {row['step_text']!r}."
            )
        if group_of_task.get(task_of(episode_row)) != row["group"]:
            raise ValueError(f"{table.dataset}: a relabel row of group {row['group']} lies in {task_of(episode_row)}.")
        goal = _DOUBLED_ARTICLE.sub(r"\1", row["goal"].strip())
        # IQL shows only the current step. A relabel with the same prompt would withhold its success reward.
        original_prompt = _prompt_style.now_next_prompt(table.step_texts[step_row].strip(), None)
        if _prompt_style.now_next_prompt(goal, None) == original_prompt:
            num_identical_prompts += 1
            continue
        goals_of_step[step_row].add((row["kind"], goal))
        group_of_step[step_row] = row["group"]

    goal_frames: dict[str, int] = collections.Counter()
    step_frames = (table.step_end_frame - table.step_start_frame).astype(np.int64)
    for step_row, group in group_of_step.items():
        goal_frames[group] += int(step_frames[step_row])
    target_frames: dict[str, int] = collections.Counter()
    all_target_frames = 0
    for episode_row, (first_step, end_step) in enumerate(table.episode_step_slices().tolist()):
        if first_step == end_step:
            continue
        episode_target_frames = int(table.step_end_frame[first_step:end_step].max())
        all_target_frames += episode_target_frames
        group = group_of_task.get(task_of(episode_row))
        if group is not None:
            target_frames[group] += episode_target_frames
    probability_of_group = {
        group: min(max_probability, target_share * target_frames[group] / frames)
        for group, frames in goal_frames.items()
    }

    kinds = tuple(sorted({kind for goals in goals_of_step.values() for kind, _ in goals}))
    goals_per_step = np.zeros(table.num_steps, dtype=np.int64)
    probability = np.zeros(table.num_steps, dtype=np.float32)
    goal_kind_index: list[int] = []
    goal_texts: list[str] = []
    for step_row in sorted(goals_of_step):
        goals = sorted(goals_of_step[step_row])
        goals_per_step[step_row] = len(goals)
        probability[step_row] = probability_of_group[group_of_step[step_row]]
        goal_kind_index.extend(kinds.index(kind) for kind, _ in goals)
        goal_texts.extend(text for _, text in goals)
    step_goals = argus_step_tables.StepGoals(
        dataset=table.dataset,
        step_table_digest=table.digest(),
        kinds=kinds,
        step_goal_offsets=np.concatenate([[0], np.cumsum(goals_per_step)]),
        step_relabel_probability=probability,
        goal_kind_index=np.asarray(goal_kind_index, dtype=np.int8),
        goal_texts=tuple(goal_texts),
    )

    task_shares = sorted(
        goal_frames[group] * probability_of_group[group] / target_frames[group] for group in goal_frames
    )
    relabelled_frames = sum(goal_frames[group] * probability_of_group[group] for group in goal_frames)
    summary = {
        "dataset": table.dataset,
        "steps": table.num_steps,
        "relabel_rows": num_rows,
        "rows_in_passing_cells": num_passing_rows,
        "rows_excluded_identical_prompt": num_identical_prompts,
        "goals": len(goal_texts),
        "steps_with_goals": len(goals_of_step),
        "tasks_with_goals": len(goal_frames),
        "tasks_below_target_share": sum(share < target_share - 1e-6 for share in task_shares),
        "median_task_share": float(np.median(task_shares)) if task_shares else 0.0,
        "min_task_share": float(task_shares[0]) if task_shares else 0.0,
        "expected_relabelled_share_of_dataset": relabelled_frames / max(all_target_frames, 1),
        "goals_by_kind": {kind: goal_kind_index.count(index) for index, kind in enumerate(kinds)},
    }
    return step_goals, summary


def main(args: Args) -> None:
    relabels_dir = args.relabels_dir.rstrip("/")
    out_dir = args.out_dir.rstrip("/")
    passing_cells = {
        (group, kind)
        for group, kind in json.loads(epath.Path(f"{relabels_dir}/audit/recommended_cells.json").read_text())
    }
    groups = json.loads(epath.Path(f"{relabels_dir}/audit/index.json").read_text())
    summaries = []
    for dataset in args.datasets:
        table = argus_step_tables.StepTable.load(f"{args.step_tables_dir.rstrip('/')}/{dataset}.npz")
        relabels_path = epath.Path(f"{relabels_dir}/{dataset}.jsonl.gz")
        relabel_rows: list[dict[str, Any]] = []
        if relabels_path.exists():
            with gzip.open(io.BytesIO(relabels_path.read_bytes()), "rt") as lines:
                relabel_rows = [json.loads(line) for line in lines]
        step_goals, summary = build_step_goals(
            table,
            relabel_rows,
            passing_cells=passing_cells,
            group_of_task={
                (group["repo_id"], group["caption"]): group["group"] for group in groups if group["dataset"] == dataset
            },
            target_share=args.target_share,
            max_probability=args.max_probability,
        )
        step_goals.save(f"{out_dir}/{dataset}.npz")
        print(json.dumps(summary), flush=True)
        summaries.append(summary)
    epath.Path(f"{out_dir}/summary.json").write_text(
        json.dumps(
            {
                "target_share": args.target_share,
                "max_probability": args.max_probability,
                "step_tables_dir": args.step_tables_dir,
                "relabels_dir": args.relabels_dir,
                "datasets": summaries,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
