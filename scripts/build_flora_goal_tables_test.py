import numpy as np
import pytest

from optimist_data import argus_step_tables

from . import build_flora_goal_tables


def _table() -> argus_step_tables.StepTable:
    # Task "Fold the towel" is repo/a's two episodes; "Put the cup away" is repo/b's one.
    return argus_step_tables.StepTable(
        dataset="molmo_yam",
        repo_ids=("repo/a", "repo/b"),
        episode_repo_index=np.array([0, 0, 1]),
        episode_index=np.array([0, 1, 0]),
        episode_num_frames=np.array([100, 100, 60]),
        episode_fps=np.array([30.0, 30.0, 30.0]),
        episode_caption_index=np.array([0, 0, 1]),
        captions=("Fold the towel", "Put the cup away"),
        step_episode_row=np.array([0, 0, 1, 2]),
        step_start_frame=np.array([0, 20, 0, 0]),
        step_end_frame=np.array([20, 100, 100, 50]),
        step_texts=("Pick up the towel", "Fold the towel", "Fold the towel", "Grasp the cup"),
    )


def _row(episode: int, start: int, end: int, step_text: str, kind: str, goal: str, **overrides) -> dict:
    return {
        "repo_id": "repo/a",
        "episode": episode,
        "start_frame": start,
        "end_frame": end,
        "step_text": step_text,
        "kind": kind,
        "goal": goal,
        "group": "towel",
        **overrides,
    }


_GROUP_OF_TASK = {("repo/a", "Fold the towel"): "towel", ("repo/b", "Put the cup away"): "cup"}


def _build(rows, **overrides):
    kwargs = {
        "passing_cells": {("towel", "object"), ("towel", "scene")},
        "group_of_task": _GROUP_OF_TASK,
        "target_share": 0.2,
        "max_probability": 0.5,
        **overrides,
    }
    return build_flora_goal_tables.build_step_goals(_table(), rows, **kwargs)


def test_goals_of_passing_cells_land_on_their_steps_with_the_tasks_probability():
    rows = [
        _row(0, 20, 100, "Fold the towel", "object", "Fold the shirt"),
        _row(0, 20, 100, "Fold the towel", "scene", "Pick up the bowl"),
        _row(0, 20, 100, "Fold the towel", "scene", "Pick up the bowl"),
        # Its cell did not pass the audit.
        _row(0, 0, 20, "Pick up the towel", "task", "Open the drawer"),
    ]
    goals, summary = _build(rows)

    np.testing.assert_array_equal(goals.step_goal_offsets, [0, 0, 2, 2, 2])
    assert goals.kinds == ("object", "scene")
    assert goals.goal_texts == ("Fold the shirt", "Pick up the bowl")
    np.testing.assert_array_equal(goals.goal_kind_index, [0, 1])
    assert goals.step_table_digest == _table().digest()
    # The task has 200 sampled frames, 80 of them inside the step with goals: 0.2 / (80 / 200) = 0.5.
    np.testing.assert_allclose(goals.step_relabel_probability, [0.0, 0.5, 0.0, 0.0])
    assert summary["rows_in_passing_cells"] == 3
    assert summary["goals"] == 2
    assert summary["tasks_with_goals"] == 1
    assert summary["tasks_below_target_share"] == 0
    # 80 frames at probability 0.5 of the dataset's 250 sampled frames.
    assert summary["expected_relabelled_share_of_dataset"] == pytest.approx(40 / 250)


def test_a_task_whose_goals_cover_most_frames_gets_a_lower_probability_and_a_sparse_one_is_capped():
    dense = [
        _row(1, 0, 100, "Fold the towel", "object", "Fold the shirt"),
        _row(0, 20, 100, "Fold the towel", "object", "x"),
    ]
    goals, _ = _build(dense)
    # 180 of 200 frames are inside steps with goals.
    np.testing.assert_allclose(goals.step_relabel_probability, [0.0, 0.2 * 200 / 180, 0.2 * 200 / 180, 0.0])

    sparse = [_row(0, 0, 20, "Pick up the towel", "object", "Pick up the shirt")]
    goals, summary = _build(sparse)
    # 20 of 200 frames would need probability 2; the cap leaves the task at 5% of its samples.
    np.testing.assert_allclose(goals.step_relabel_probability, [0.5, 0.0, 0.0, 0.0])
    assert summary["tasks_below_target_share"] == 1
    assert summary["min_task_share"] == pytest.approx(0.05)


def test_relabel_with_the_same_rendered_prompt_cannot_suppress_success() -> None:
    rows = [
        _row(0, 0, 20, "Pick up the towel", "scene", "Pick up the towel"),
        _row(0, 20, 100, "Fold the towel", "object", " Fold the the towel. "),
        _row(0, 20, 100, "Fold the towel", "scene", "Fold the shirt"),
    ]
    goals, summary = _build(rows)

    assert goals.goal_texts == ("Fold the shirt",)
    assert goals.kinds == ("scene",)
    np.testing.assert_array_equal(goals.step_goal_offsets, [0, 0, 1, 1, 1])
    # Only the 80 frames with a distinct goal count toward the task's relabelling probability.
    np.testing.assert_allclose(goals.step_relabel_probability, [0.0, 0.5, 0.0, 0.0])
    assert summary["rows_in_passing_cells"] == 3
    assert summary["rows_excluded_identical_prompt"] == 2
    assert summary["steps_with_goals"] == 1


def test_only_identical_goals_leaves_the_task_unmodified() -> None:
    goals, summary = _build([_row(0, 20, 100, "Fold the towel", "object", "Fold the towel.")])

    assert goals.goal_texts == ()
    np.testing.assert_array_equal(goals.step_relabel_probability, np.zeros(4))
    assert summary["tasks_with_goals"] == 0
    assert summary["expected_relabelled_share_of_dataset"] == 0.0


def test_a_dataset_without_relabel_rows_gets_no_goals():
    goals, summary = _build([])
    assert goals.goal_texts == ()
    np.testing.assert_array_equal(goals.step_goal_offsets, np.zeros(5))
    assert summary["expected_relabelled_share_of_dataset"] == 0.0


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (_row(7, 0, 20, "Pick up the towel", "object", "x"), "no episode"),
        (_row(0, 0, 30, "Pick up the towel", "object", "x"), "no step over frames"),
        (_row(0, 0, 20, "Pick up the cloth", "object", "x"), "the table says"),
        (_row(0, 0, 50, "Grasp the cup", "object", "x", repo_id="repo/b"), "lies in"),
    ],
)
def test_a_relabel_row_that_does_not_match_the_table_is_an_error(row, message):
    with pytest.raises(ValueError, match=message):
        _build([row])


def test_goals_keep_one_article_where_the_template_doubled_it():
    rows = [
        _row(0, 20, 100, "Fold the towel", "scene", "Pick up the the cup with the left hand"),
        _row(0, 20, 100, "Fold the towel", "scene", "Put The the bowl on the theatre poster"),
    ]
    goals, _ = _build(rows)
    assert goals.goal_texts == ("Pick up the cup with the left hand", "Put The bowl on the theatre poster")
