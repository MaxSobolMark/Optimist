import json

import numpy as np
import pandas as pd

import optimist_data.argus_step_tables as argus_step_tables

from . import build_human_1m_step_table as builder


def _write_shard(
    root, *, lengths: dict[int, int], steps: list[tuple[int, float, float, str]], task_of_episode: dict[int, int]
):
    meta = root / "meta"
    (meta / "chunk_000").mkdir(parents=True)
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 30}))
    pd.DataFrame(
        {
            "subtask": [text for _, _, _, text in steps],
            "subtask_index": list(range(len(steps))),
            "episode_index": [episode for episode, _, _, _ in steps],
            "timestamp_start": [start for _, start, _, _ in steps],
            "timestamp_end": [end for _, _, end, _ in steps],
        }
    ).to_parquet(meta / "chunk_000" / "subtasks.parquet")
    tasks = {"The person packs a box.": 0, "The person sorts pens.": 1}
    pd.DataFrame({"task_index": list(tasks.values())}, index=pd.Index(list(tasks), name="task")).to_parquet(
        meta / "chunk_000" / "tasks.parquet"
    )
    pd.DataFrame({"episode_index": list(lengths), "length": list(lengths.values())}).to_parquet(
        meta / "episodes" / "chunk-000" / "file-000.parquet"
    )
    rows = [(episode, task_of_episode[episode]) for episode, length in lengths.items() for _ in range(length)]
    pd.DataFrame(rows, columns=["episode_index", "task_index"]).to_parquet(
        root / "data" / "chunk-000" / "file-000.parquet"
    )


def test_steps_become_frame_ranges_inside_the_episode_without_overlap():
    steps = [(1.0, 2.0, "second"), (0.0, 1.02, " first "), (2.0, 9.0, "third"), (9.0, 9.0, "empty"), (3.0, 3.5, "  ")]
    frames = builder.steps_in_frames(steps, fps=30.0, num_frames=100)
    # The first step ends at frame 31, so the second starts there instead of at frame 30; the third stops at the
    # episode's last frame; a step without a frame or without text is dropped.
    assert frames == ((0, 31, "first"), (31, 60, "second"), (60, 100, "third"))


def test_table_keeps_only_episodes_with_timed_steps_and_names_them_by_shard(tmp_path):
    _write_shard(
        tmp_path,
        lengths={0: 90, 1: 60, 2: 120},
        steps=[
            (0, 0.0, 1.0, "Pick up the tape with the right hand."),
            (0, 1.0, 3.0, "Seal the box with both hands."),
            (1, 0.0, 2.0, "The person sorts pens."),
            (2, 0.0, 2.0, "Pick up a pen with the left hand."),
            (2, 2.0, 2.5, "[idle]"),
            (2, 2.5, 4.0, "Place the pen in the tray with the left hand."),
        ],
        task_of_episode={0: 0, 1: 1, 2: 1},
    )
    episodes = builder.shard_episodes(str(tmp_path), "batch_ab__shard_00")
    table = builder.build_table(episodes)

    assert table.dataset == "human_1m"
    assert table.repo_ids == ("batch_ab__shard_00",)
    np.testing.assert_array_equal(table.episode_index, [0, 2])
    np.testing.assert_array_equal(table.episode_num_frames, [90, 120])
    assert [table.captions[index] for index in table.episode_caption_index] == [
        "The person packs a box.",
        "The person sorts pens.",
    ]
    np.testing.assert_array_equal(table.step_episode_row, [0, 0, 1, 1])
    np.testing.assert_array_equal(table.step_start_frame, [0, 30, 0, 75])
    np.testing.assert_array_equal(table.step_end_frame, [30, 90, 60, 120])
    assert table.step_texts[1] == "Seal the box with both hands."

    path = str(tmp_path / "human_1m.npz")
    table.save(path)
    loaded = argus_step_tables.StepTable.load(path)
    assert loaded.step_texts == table.step_texts
    np.testing.assert_array_equal(loaded.step_end_frame, table.step_end_frame)
