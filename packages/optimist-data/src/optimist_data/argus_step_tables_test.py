import dataclasses

import numpy as np
import pytest

from optimist_data import argus_step_tables


def _table() -> argus_step_tables.StepTable:
    return argus_step_tables.StepTable(
        dataset="molmo_yam",
        repo_ids=("repo/a", "repo/b"),
        episode_repo_index=np.array([0, 1, 1]),
        episode_index=np.array([0, 0, 7]),
        episode_num_frames=np.array([300, 120, 90]),
        episode_fps=np.array([30.0, 30.0, 30.0]),
        episode_caption_index=np.array([0, 1, 1]),
        captions=("Fold the towel", "Put the cup away"),
        step_episode_row=np.array([0, 0, 2]),
        step_start_frame=np.array([0, 100, 10]),
        step_end_frame=np.array([100, 300, 90]),
        step_texts=("Reach for the towel; lift it", "Fold the towel in half.", "Grasp the cup"),
    )


def test_step_table_survives_a_save_and_load_round_trip(tmp_path):
    table = _table()
    path = str(tmp_path / "molmo_yam.npz")
    table.save(path)
    loaded = argus_step_tables.StepTable.load(path)
    assert loaded.repo_ids == table.repo_ids
    assert loaded.captions == table.captions
    assert loaded.step_texts == table.step_texts
    np.testing.assert_array_equal(loaded.step_end_frame, table.step_end_frame)
    np.testing.assert_array_equal(loaded.episode_step_slices(), [[0, 2], [0, 0], [2, 3]])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("step_end_frame", np.array([100, 301, 90]), "ends after"),
        ("step_start_frame", np.array([0, 50, 10]), "non-overlapping"),
        ("step_episode_row", np.array([2, 0, 0]), "grouped by episode"),
        ("dataset", "not_a_dataset", "Unknown step table dataset"),
    ],
)
def test_step_table_rejects_out_of_order_or_out_of_range_steps_and_unknown_datasets(field, value, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(_table(), **{field: value})


def test_episode_step_prompts_cover_the_loaded_labelled_episodes():
    # Loader dataset 0 is repo/a (episode 0); dataset 1 is repo/b (episodes 0 and 7, at ranks 0 and 1).
    steps = argus_step_tables.episode_step_prompts(
        _table(),
        repo_ids=["repo/a", "repo/b"],
        sorted_episode_indices=[np.array([0]), np.array([0, 7])],
        episode_boundaries=[np.array([[0, 300]]), np.array([[0, 120], [120, 210]])],
        episode_positions=[np.array([0, 0]), np.array([0, 1])],
    )
    assert steps.episode_prompts(0, 0, np.array([0, 99, 100, 299])) == [
        "Reach for the towel; lift it",
        "Reach for the towel; lift it",
        "Fold the towel in half.",
        "Fold the towel in half.",
    ]
    assert steps.episode_prompts(1, 1, np.array([0, 9, 10, 89])) == ["", "", "Grasp the cup", "Grasp the cup"]
    assert steps.episode_prompts(1, 0, np.array([0])) is None


def test_episode_step_prompts_accept_numpy_int32_indices():
    # The loader unpacks `(ds_idx, local_idx)` from an int32 global index, so lookups arrive as numpy int32.
    steps = argus_step_tables.episode_step_prompts(
        _table(),
        repo_ids=["repo/a", "repo/b"],
        sorted_episode_indices=[np.array([0]), np.array([0, 7])],
        episode_boundaries=[np.array([[0, 300]]), np.array([[0, 120], [120, 210]])],
        episode_positions=[np.array([0, 0]), np.array([0, 1])],
        episode_captions=True,
    )
    ds_idx = np.int32(1)
    # Dataset 1's position 1 (episode 7) is labelled and its position 0 (episode 0) is not, while dataset 0's position 0
    # is: a wrapped key would alias the two.
    assert steps.episode_prompts(ds_idx, np.int32(1), np.array([10])) == ["Grasp the cup"]
    assert steps.episode_caption(ds_idx, np.int32(1)) == "Put the cup away"
    assert steps.episode_prompts(ds_idx, np.int32(0), np.array([0])) is None
    assert steps.episode_caption(ds_idx, np.int32(0)) is None


def test_episode_step_prompts_reject_episodes_whose_length_disagrees():
    with pytest.raises(ValueError, match="repo/b episode 7 with 80 frames"):
        argus_step_tables.episode_step_prompts(
            _table(),
            repo_ids=["repo/b"],
            sorted_episode_indices=[np.array([0, 7])],
            episode_boundaries=[np.array([[0, 120], [120, 200]])],
            episode_positions=[np.array([1])],
        )


def test_arm_prefixes_lead_each_step_with_its_arm_unless_the_text_already_names_its_arms():
    assert argus_step_tables.arm_prefixed_text("grasp blanket corner", "right") == "right arm: grasp blanket corner"
    assert argus_step_tables.arm_prefixed_text("retreat to rest", "both") == "both arms: retreat to rest"
    two_arms = "left arm: hold bag open (tote bag); right arm: grasp jar (jar)"
    assert argus_step_tables.arm_prefixed_text(two_arms, "both") == two_arms
    assert argus_step_tables.arm_prefixed_text("pause", "") == "pause"


def test_step_arms_survive_a_save_and_load_and_prefix_the_steps(tmp_path):
    table = dataclasses.replace(_table(), step_arms=("left", "both", "right"))
    path = str(tmp_path / "abc.npz")
    table.save(path)

    loaded = argus_step_tables.StepTable.load(path)

    assert loaded.step_arms == ("left", "both", "right")
    assert loaded.with_arm_prefixes().step_texts == tuple(
        argus_step_tables.arm_prefixed_text(text, arm)
        for text, arm in zip(table.step_texts, ("left", "both", "right"), strict=True)
    )


def test_prefixing_a_table_without_step_arms_or_with_unknown_arms_fails():
    with pytest.raises(ValueError, match="no step_arms"):
        _table().with_arm_prefixes()
    with pytest.raises(ValueError, match="unknown arms"):
        dataclasses.replace(_table(), step_arms=("left", "middle", "right"))


def test_episode_step_prompts_pack_the_episode_captions_on_request():
    kwargs = {
        "repo_ids": ["repo/a", "repo/b"],
        "sorted_episode_indices": [np.array([0]), np.array([0, 7])],
        "episode_boundaries": [np.array([[0, 300]]), np.array([[0, 120], [120, 210]])],
        "episode_positions": [np.array([0]), np.array([0, 1])],
    }
    table = _table()

    with_captions = argus_step_tables.episode_step_prompts(table, episode_captions=True, **kwargs)
    without_captions = argus_step_tables.episode_step_prompts(table, **kwargs)

    # Table rows 0 and 2 label repo/a episode 0 (dataset 0, position 0) and repo/b episode 7 (dataset 1, position 1).
    assert with_captions.episode_caption(0, 0) == table.captions[table.episode_caption_index[0]]
    assert with_captions.episode_caption(1, 1) == table.captions[table.episode_caption_index[2]]
    assert with_captions.episode_caption(1, 0) is None
    assert not without_captions.has_episode_captions
    with pytest.raises(ValueError, match="without episode captions"):
        without_captions.episode_caption(0, 0)


def _goals(table: argus_step_tables.StepTable) -> argus_step_tables.StepGoals:
    # Step 0 has two goals, step 1 none, step 2 one.
    return argus_step_tables.StepGoals(
        dataset=table.dataset,
        step_table_digest=table.digest(),
        kinds=("object", "scene"),
        step_goal_offsets=np.array([0, 2, 2, 3]),
        step_relabel_probability=np.array([0.5, 0.0, 0.25], dtype=np.float32),
        goal_kind_index=np.array([0, 1, 1]),
        goal_texts=("Reach for the sponge; lift it", "Pick up the bowl", " Grasp the plate "),
    )


def test_step_goals_survive_a_save_and_load_round_trip(tmp_path):
    goals = _goals(_table())
    path = str(tmp_path / "molmo_yam.npz")
    goals.save(path)
    loaded = argus_step_tables.StepGoals.load(path)
    assert loaded.step_table_digest == goals.step_table_digest
    assert loaded.kinds == goals.kinds
    assert loaded.goal_texts == goals.goal_texts
    np.testing.assert_array_equal(loaded.step_goal_offsets, goals.step_goal_offsets)
    np.testing.assert_array_equal(loaded.step_relabel_probability, goals.step_relabel_probability)
    np.testing.assert_array_equal(loaded.goal_kind_index, goals.goal_kind_index)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("step_goal_offsets", np.array([0, 2, 1, 3]), "non-decreasing"),
        ("step_goal_offsets", np.array([0, 2, 2, 2]), "run from 0"),
        ("goal_kind_index", np.array([0, 2, 1]), "out of range"),
        ("step_relabel_probability", np.array([0.5, 0.1, 0.25], dtype=np.float32), "without goals"),
        ("step_relabel_probability", np.array([1.5, 0.0, 0.25], dtype=np.float32), r"\[0, 1\]"),
        ("goal_texts", ("a", " ", "c"), "non-empty"),
        ("kinds", tuple(f"kind {index}" for index in range(129)), "int8"),
    ],
)
def test_step_goals_reject_inconsistent_rows(field, value, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(_goals(_table()), **{field: value})


def test_table_digest_changes_with_step_frames_and_texts():
    table = _table()
    assert table.digest() == _table().digest()
    assert dataclasses.replace(table, step_end_frame=np.array([99, 300, 90])).digest() != table.digest()
    retexted = dataclasses.replace(table, step_texts=("Reach for the towel", *table.step_texts[1:]))
    assert retexted.digest() != table.digest()


def test_episode_step_prompts_pack_the_goals_of_the_loaded_steps():
    table = _table()
    # Only repo/b is loaded, so the packed steps are the table's step row 2 alone.
    steps = argus_step_tables.episode_step_prompts(
        table,
        repo_ids=["repo/b"],
        sorted_episode_indices=[np.array([0, 7])],
        episode_boundaries=[np.array([[0, 120], [120, 210]])],
        episode_positions=[np.array([1])],
        step_goals=_goals(table),
    )
    assert steps.has_relabelled_goals
    assert steps.now_and_next_steps(0, 1, 5, usable=lambda text: True) == ("Grasp the cup", None)
    now_row, next_row = steps.now_and_next_step_rows(0, 1, 5, usable=lambda text: True)
    assert next_row is None
    assert steps.relabelled_goals(now_row) == [("scene", "Grasp the plate")]
    assert steps.step_relabel_probability[now_row] == pytest.approx(0.25)
    assert steps.now_and_next_step_rows(0, 1, 90, usable=lambda text: True) == (None, None)
    assert steps.now_and_next_step_rows(0, 0, 0, usable=lambda text: True) is None


def test_episode_step_prompts_rebuild_goal_offsets_across_steps_without_goals():
    table = _table()
    # repo/a's episode holds the table's step rows 0 (two goals) and 1 (none).
    steps = argus_step_tables.episode_step_prompts(
        table,
        repo_ids=["repo/a"],
        sorted_episode_indices=[np.array([0])],
        episode_boundaries=[np.array([[0, 300]])],
        episode_positions=[np.array([0])],
        step_goals=_goals(table),
    )
    assert steps.relabelled_goals(0) == [("object", "Reach for the sponge; lift it"), ("scene", "Pick up the bowl")]
    assert steps.relabelled_goals(1) == []
    np.testing.assert_allclose(steps.step_relabel_probability, [0.5, 0.0])


def test_episode_step_prompts_reject_goals_written_for_another_table():
    table = _table()
    other = dataclasses.replace(table, step_texts=("Reach for the towel", *table.step_texts[1:]))
    with pytest.raises(ValueError, match="another step table"):
        argus_step_tables.episode_step_prompts(
            table,
            repo_ids=["repo/a"],
            sorted_episode_indices=[np.array([0])],
            episode_boundaries=[np.array([[0, 300]])],
            episode_positions=[np.array([0])],
            step_goals=_goals(other),
        )


def test_relabelled_goals_need_packed_goals():
    steps = argus_step_tables.episode_step_prompts(
        _table(),
        repo_ids=["repo/a"],
        sorted_episode_indices=[np.array([0])],
        episode_boundaries=[np.array([[0, 300]])],
        episode_positions=[np.array([0])],
    )
    assert not steps.has_relabelled_goals
    with pytest.raises(ValueError, match="without relabelled goals"):
        steps.relabelled_goals(0)
