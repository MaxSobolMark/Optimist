import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts import build_robocoin_step_table as build


def test_label_runs_are_maximal_over_any_slot():
    annotation = np.array([[1, 9], [1, 9], [9, 1], [9, 9], [1, 9]])
    assert build.label_runs(annotation, 1) == [(0, 3), (4, 5)]
    assert build.label_runs(annotation, 7) == []


def test_overlapping_labels_merge_into_one_step_naming_both():
    steps, merged = build.merge_overlapping([(0, 10, "left arm grabs"), (5, 20, "right arm holds"), (25, 30, "place")])
    assert steps == [(0, 20, "left arm grabs; right arm holds"), (25, 30, "place")]
    assert merged == 1


def test_episode_steps_skip_null_and_marker_labels():
    annotation = np.array([[0, 3], [0, 3], [2, 3], [2, 1], [3, 3]])
    texts = {0: "grab", 1: "Abnormal", 2: "place", 3: "null"}
    result = build.episode_steps(annotation, texts, frozenset({"Abnormal"}), episode_index=4, caption="Task | pose")
    assert result.starts == (0, 2)
    assert result.ends == (2, 4)
    assert result.texts == ("grab", "place")
    assert result.num_skipped_labels == 1
    assert result.caption == "Task"


def test_assemble_table_orders_episodes_and_steps():
    results = [
        build.EpisodeSteps(1, 50, "b", (0, 20), (20, 50), ("x", "y"), 0, 0),
        build.EpisodeSteps(0, 40, "a", (5,), (40,), ("z",), 0, 0),
    ]
    table = build.assemble_table({"repo": (results, 30.0)})
    np.testing.assert_array_equal(table.episode_index, [0, 1])
    np.testing.assert_array_equal(table.step_episode_row, [0, 1, 1])
    assert table.step_texts == ("z", "x", "y")
    assert table.captions == ("a", "b")


def test_build_from_local_parquet_writes_table_and_manifest(tmp_path, monkeypatch):
    root = tmp_path / "input"
    repo = root / "robot"
    (repo / "meta").mkdir(parents=True)
    (repo / "annotations").mkdir()
    (repo / "meta/info.json").write_text(json.dumps({"fps": 10, "data_path": "episode_{episode_index}.parquet"}))
    episode = {"episode_index": 0, "length": 3, "tasks": ["Move"]}
    (repo / "meta/episodes.jsonl").write_text(json.dumps(episode))
    label = {"subtask_index": 0, "subtask": "Lift"}
    (repo / "annotations/subtask_annotations.jsonl").write_text(json.dumps(label))
    pq.write_table(pa.table({"subtask_annotation": [[0], [0], [0]]}), repo / "episode_0.parquet")
    output = tmp_path / "tables"
    monkeypatch.setattr(sys, "argv", ["build", "--root", str(root), "--output-dirs", str(output)])
    build.main()
    table = build.argus_step_tables.StepTable.load(str(output / "robocoin.npz"))
    assert table.step_texts == ("Lift",)
    assert table.step_end_frame.tolist() == [3]
    manifest = json.loads((output / "robocoin_manifest.json").read_text())
    assert manifest["tables"] == [table.summary()]
    assert manifest["repos"]["robot"]["steps"] == 1
