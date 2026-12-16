import json
import pathlib

import numpy as np
import pytest

import optimist_data.argus_step_tables as argus_step_tables

from . import build_robomind2_argus_step_table as builder

_COLUMNS = ["start_s", "end_s", "arm", "action", "object", "destination", "spatial_relation", "contribution"]


def _answer(rows: list[tuple]) -> dict:
    return {
        "timeline_columns": _COLUMNS,
        "timeline": [[start, end, arm, action, obj, None, None, "advancing"] for start, end, arm, action, obj in rows],
    }


def _request(num_frames: int, fps: float) -> dict:
    return {"timesteps": [0.0, 1.0, (num_frames - 1) / fps]}


def _row(start_s: float, end_s: float, arm: str, text: str) -> builder.TimelineRow:
    return builder.TimelineRow(start_s, end_s, arm, text)


def test_row_text_appends_the_object_unless_the_action_names_it_and_caps_the_length():
    assert builder.row_text("grasp  the cup", "blue cup") == "grasp the cup (blue cup)"
    assert builder.row_text("grasp the Blue Cup", "blue cup") == "grasp the Blue Cup"
    assert builder.row_text("grasp the cups", "cup") == "grasp the cups (cup)"
    assert builder.row_text("hold position", None) == "hold position"
    long_text = builder.row_text("move " * 50, "red block")
    assert len(long_text) == builder.MAX_TEXT_CHARACTERS
    assert long_text.endswith(" (red block)")


def test_flattening_names_the_arms_in_the_text_only_where_both_do_different_things():
    rows = [
        _row(0.0, 2.0, "both", "lift arms"),
        _row(2.0, 4.0, "left", "grasp cup (cup)"),
        _row(3.0, 5.0, "right", "wait"),
        _row(6.0, 7.0, "right", "release"),
    ]
    assert builder.flattened_pieces(rows) == [
        (0.0, 2.0, "lift arms", "both"),
        (2.0, 3.0, "grasp cup (cup)", "left"),
        (3.0, 4.0, "left arm: grasp cup (cup); right arm: wait", "both"),
        (4.0, 5.0, "wait", "right"),
        (6.0, 7.0, "release", "right"),
    ]


def test_overlapping_rows_of_one_arm_keep_the_latest_starting_row():
    rows = [_row(0.0, 4.0, "left", "reach"), _row(1.0, 2.0, "left", "adjust")]
    assert builder.flattened_pieces(rows) == [
        (0.0, 1.0, "reach", "left"),
        (1.0, 2.0, "adjust", "left"),
        (2.0, 4.0, "reach", "left"),
    ]


def test_frames_round_half_up_and_a_boundary_on_the_last_frame_reaches_the_episode_end():
    assert builder.to_frame(0.25, fps=2.0, num_frames=100) == 1
    assert builder.to_frame(-1.0, fps=10.0, num_frames=100) == 0
    assert builder.to_frame(9.75, fps=10.0, num_frames=100) == 98
    assert builder.to_frame(9.9, fps=10.0, num_frames=100) == 100
    assert builder.to_frame(50.0, fps=10.0, num_frames=100) == 100


def test_steps_drop_pieces_shorter_than_a_frame_and_merge_touching_steps_of_equal_text_and_arm():
    rows = [
        _row(0.0, 1.0, "left", "reach"),
        _row(1.0, 1.01, "left", "blink"),
        _row(1.01, 2.0, "left", "reach"),
        _row(2.0, 3.0, "both", "reach"),
        _row(3.0, 4.0, "right", "lift"),
    ]
    assert builder.steps_in_frames(rows, fps=30.0, num_frames=200) == [
        (0, 60, "reach", "left"),
        (60, 90, "reach", "both"),
        (90, 120, "lift", "right"),
    ]


def test_timeline_rows_skip_rows_without_a_duration_and_refuse_rows_without_an_arm():
    rows, num_skipped = builder.timeline_rows(
        _answer([(0.0, 1.0, "left", "reach", "cup"), (1.0, 1.0, "left", "stop", None), (1.0, None, "left", "x", None)])
    )
    assert rows == [_row(0.0, 1.0, "left", "reach (cup)")]
    assert num_skipped == 2
    with pytest.raises(ValueError, match="names no arm"):
        builder.timeline_rows(_answer([(0.0, 1.0, None, "reach", None)]))


def _episode(repo_id: str, index: int, num_frames: int, fps: float = 30.0) -> builder.TrainingEpisode:
    return builder.TrainingEpisode("agilex", repo_id, index, num_frames, fps, "stack the cups")


def test_build_table_keys_episodes_by_training_repo_and_index():
    episodes = {
        "agilex__RoboMIND2_AgileX_b__episode_000003": _episode("RoboMIND2_AgileX_b", 3, 90),
        "agilex__RoboMIND2_AgileX_a__episode_000000": _episode("RoboMIND2_AgileX_a", 0, 60),
        "agilex__RoboMIND2_AgileX_a__episode_000001": _episode("RoboMIND2_AgileX_a", 1, 60),
    }
    units = {
        "agilex__RoboMIND2_AgileX_b__episode_000003": (
            _answer([(0.0, 1.0, "left", "reach", "cup"), (1.0, 3.0, "both", "lift", "cup")]),
            _request(90, 30.0),
        ),
        "agilex__RoboMIND2_AgileX_a__episode_000000": (
            _answer([(0.5, 2.0, "right", "push", "box")]),
            _request(60, 30.0),
        ),
        "agilex__RoboMIND2_AgileX_a__episode_000001": (_answer([(1.0, 1.0, "right", "push", None)]), _request(60, 30)),
    }
    table, counts = builder.build_table(units, episodes)
    assert counts["units_without_steps"] == ["agilex__RoboMIND2_AgileX_a__episode_000001"]
    assert table.dataset == "robomind2"
    assert table.repo_ids == ("RoboMIND2_AgileX_a", "RoboMIND2_AgileX_b")
    np.testing.assert_array_equal(table.episode_repo_index, [0, 1])
    np.testing.assert_array_equal(table.episode_index, [0, 3])
    np.testing.assert_array_equal(table.step_start_frame, [15, 0, 30])
    np.testing.assert_array_equal(table.step_end_frame, [60, 30, 90])
    assert table.step_texts == ("push (box)", "reach (cup)", "lift (cup)")


def test_build_table_refuses_units_without_a_training_episode_or_of_another_length():
    episodes = {"agilex__RoboMIND2_AgileX_a__episode_000000": _episode("RoboMIND2_AgileX_a", 0, 60)}
    answer = _answer([(0.0, 1.0, "left", "reach", None)])
    with pytest.raises(ValueError, match="name no training episode"):
        builder.build_table({"agilex__RoboMIND2_AgileX_a__episode_000001": (answer, _request(60, 30.0))}, episodes)
    with pytest.raises(ValueError, match="differ in length"):
        builder.build_table({"agilex__RoboMIND2_AgileX_a__episode_000000": (answer, _request(63, 30.0))}, episodes)


def _write_dataset(root: pathlib.Path, setup: str, repo_id: str, fps: float, episodes: list[dict]) -> None:
    meta = root / setup / repo_id / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": fps}))
    (meta / "episodes.jsonl").write_text("".join(json.dumps(episode) + "\n" for episode in episodes))


def test_main_writes_a_loadable_table_and_manifest(tmp_path, monkeypatch):
    root = tmp_path / "robomind2_v2"
    episode = {"episode_index": 0, "tasks": ["stack the cups"], "length": 45, "fps": 15.0}
    _write_dataset(root, "franka", "RoboMIND2_Franka_stack_15.0fps", 15.0, [episode])
    for setup in ("agilex", "agilex_mobile"):
        (root / setup).mkdir()
    unit_dir = tmp_path / "answers" / "franka__RoboMIND2_Franka_stack_15.0fps__episode_000000"
    unit_dir.mkdir(parents=True)
    (unit_dir / "answer.json").write_text(json.dumps(_answer([(0.0, 3.0, "both", "stack", "cups")])))
    (unit_dir / "meta.json").write_text(json.dumps(_request(45, 15.0)))
    (tmp_path / "answers" / "_tasks").mkdir()
    output_dir = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "builder",
            "--answers-dir",
            str(tmp_path / "answers"),
            "--output-dir",
            str(output_dir),
            "--robomind2-root",
            str(root),
        ],
    )
    builder.main()
    table = argus_step_tables.StepTable.load(str(output_dir / "robomind2.npz"))
    assert table.step_texts == ("stack (cups)",)
    np.testing.assert_array_equal(table.step_end_frame, [45])
    manifest = json.loads((output_dir / "robomind2_manifest.json").read_text())
    assert manifest["models"] == {builder.UNRECORDED_MODEL: 1}
    assert manifest["episodes_per_setup"]["franka"] == {"training": 1, "labelled": 1}


def test_training_episodes_refuse_an_episode_at_another_fps(tmp_path):
    episode = {"episode_index": 0, "tasks": ["stack the cups"], "length": 45, "fps": 29.9}
    _write_dataset(tmp_path, "agilex", "RoboMIND2_AgileX_stack", 30.0, [episode])
    for setup in ("agilex_mobile", "franka"):
        (tmp_path / setup).mkdir()
    with pytest.raises(ValueError, match=r"runs at 29\.9 fps"):
        builder.training_episodes(str(tmp_path))
