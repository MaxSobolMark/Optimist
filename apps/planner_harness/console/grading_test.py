import pathlib

import pytest

from apps.planner_harness.console import grading

SHIRT = [{"name": "grasped the shirt", "progress": 0.25}, {"name": "first fold", "progress": 0.5},
         {"name": "folded neatly", "progress": 1}]  # fmt: skip


def test_a_rubric_reads_back_as_its_stages_in_order():
    stages = grading.parse_stages(SHIRT)
    assert [stage.name for stage in stages] == ["grasped the shirt", "first fold", "folded neatly"]
    assert [stage.progress for stage in stages] == [0.25, 0.5, 1.0]
    assert grading.stages_json(stages) == [{**stage, "progress": float(stage["progress"])} for stage in SHIRT]


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        ({"name": "x"}, "list of stages"),
        ([{"name": " ", "progress": 0.5}], "has no name"),
        ([{"name": "grasp", "progress": None}], "needs a progress"),
        ([{"name": "grasp", "progress": 0}], "not above 0"),
        ([{"name": "grasp", "progress": 1.5}], "at most 1"),
        ([{"name": "grasp", "progress": 0.5}, {"name": "lift", "progress": 0.5}], "above the previous stage"),
        ([{"name": "grasp", "progress": 0.5}, {"name": "grasp", "progress": 1}], "same name"),
    ],
)
def test_a_rubric_that_cannot_grade_is_refused(stages, message):
    with pytest.raises(ValueError, match=message):
        grading.parse_stages(stages)


def test_the_store_keeps_rubrics_by_task_and_no_stages_removes_one(tmp_path: pathlib.Path):
    store = grading.RubricStore(tmp_path / "home" / "rubrics.json")
    assert store.get("Fold the shirt.") is None
    store.put("  Fold the   shirt.", grading.parse_stages(SHIRT))
    assert store.get("Fold the shirt. ") == grading.parse_stages(SHIRT)
    assert list(store.all()) == ["Fold the shirt."]
    store.put("Fold the shirt.", ())
    assert store.all() == {}
    with pytest.raises(ValueError, match="Set a task"):
        store.put("", grading.parse_stages(SHIRT))


def test_a_grade_records_the_stage_reached_its_progress_and_the_rubric():
    stages = grading.parse_stages(SHIRT)
    grade = grading.grade_record(task="Fold the shirt.", stages=stages, stage=1, outcome="failure", settings={})
    assert (grade["stage_name"], grade["progress"], grade["outcome"]) == ("first fold", 0.5, "failure")
    assert grade["rubric"] == grading.stages_json(stages)
    none_reached = grading.grade_record(
        task="Fold the shirt.", stages=stages, stage=None, outcome="failure", settings={}
    )
    assert (none_reached["stage_name"], none_reached["progress"]) == (None, 0.0)
    with pytest.raises(ValueError, match="not one of the rubric's 3 stages"):
        grading.grade_record(task="Fold the shirt.", stages=stages, stage=3, outcome="success", settings={})
    with pytest.raises(ValueError, match="outcome is one of"):
        grading.grade_record(task="Fold the shirt.", stages=stages, stage=0, outcome="maybe", settings={})
    with pytest.raises(ValueError, match="no rubric"):
        grading.grade_record(task="Fold the shirt.", stages=(), stage=None, outcome="success", settings={})


def test_the_summary_averages_progress_per_task_and_settings():
    stages = grading.parse_stages(SHIRT)
    bon = {"planner": "claude-opus", "effort": "low", "rig": "server pdd, best of 4 by value"}
    one = {"planner": "claude-opus", "effort": "low", "rig": "server pdd, one candidate"}

    def graded(stage, outcome, settings):
        grade = grading.grade_record(task="Fold.", stages=stages, stage=stage, outcome=outcome, settings=settings)
        return {"grade": grade}

    episodes = [graded(2, "success", bon), graded(0, "failure", bon), graded(None, "unlabelled", one), {"grade": None}]
    summary = {row["settings"]: row for row in grading.summarize(episodes)}
    assert summary["claude-opus (low) · server pdd, best of 4 by value"] == {
        "task": "Fold.", "settings": "claude-opus (low) · server pdd, best of 4 by value", "graded": 2,
        "mean_progress": 0.625, "successes": 1, "labelled": 2,
    }  # fmt: skip
    assert summary["claude-opus (low) · server pdd, one candidate"]["labelled"] == 0
    assert grading.settings_label(None) == "settings not recorded"
