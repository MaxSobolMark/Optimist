import json
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import optimist_data.argus_step_tables as argus_step_tables
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

from . import build_flora_step_tables as builder


def _label(episode: str, duration_s: float, segments: list[tuple[float, float, str]], **source) -> dict:
    return {
        "episode": episode,
        "duration_s": duration_s,
        "source": source,
        "segments": [
            {"start_s": start, "end_s": end, "caption": text, "status": "complete"} for start, end, text in segments
        ],
    }


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _write_v21_dataset(root: pathlib.Path, episodes: list[dict], fps: float = 30.0) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": fps}))
    _write_jsonl(root / "meta" / "episodes.jsonl", episodes)


def test_steps_are_rounded_to_frames_ordered_non_overlapping_and_clamped_to_the_episode():
    segments = [
        {"start_s": 1.0, "end_s": 2.5, "caption": " lift the cup "},
        {"start_s": 0.0, "end_s": 1.2, "caption": "reach for the cup"},
        {"start_s": 2.5, "end_s": 2.51, "caption": "a step shorter than a frame"},
        {"start_s": 2.5, "end_s": 4.0, "caption": "   "},
        {"start_s": 3.0, "end_s": 10.0, "caption": "put the cup down"},
    ]
    steps = builder.steps_in_frames(segments, fps=30.0, num_frames=200)
    assert steps == [(0, 36, "reach for the cup"), (36, 75, "lift the cup"), (90, 200, "put the cup down")]


def test_build_table_keys_episodes_by_training_repo_and_index_and_converts_seconds_to_frames():
    training_episodes = {
        "fineart__ep000002": builder.TrainingEpisode("FineART", 2, 90, 30.0, "Set the table"),
        "fineart__ep000000": builder.TrainingEpisode("FineART", 0, 60, 30.0, "Fold the towel"),
    }
    labels = [
        _label("fineart__ep000002", 3.0, [(0.0, 1.0, "pick up the plate"), (1.0, 3.0, "place the plate")]),
        _label("fineart__ep000000", 2.0, [(0.5, 2.0, "fold the towel in half")]),
    ]
    table = builder.build_table("fineart", labels, training_episodes)
    assert table.repo_ids == ("FineART",)
    np.testing.assert_array_equal(table.episode_index, [0, 2])
    np.testing.assert_array_equal(table.episode_num_frames, [60, 90])
    assert [table.captions[i] for i in table.episode_caption_index] == ["Fold the towel", "Set the table"]
    np.testing.assert_array_equal(table.step_start_frame, [15, 0, 30])
    np.testing.assert_array_equal(table.step_end_frame, [60, 30, 90])
    assert table.step_texts == ("fold the towel in half", "pick up the plate", "place the plate")


def test_build_table_refuses_labels_whose_length_differs_from_the_training_episode():
    training_episodes = {"worldengine__ep000000": builder.TrainingEpisode("worldengine", 0, 300, 30.0, "Assemble")}
    labels = [_label("worldengine__ep000000", 9.0, [(0.0, 9.0, "assemble the robot")])]
    with pytest.raises(ValueError, match="differ in length"):
        builder.build_table("worldengine", labels, training_episodes)


def test_build_table_refuses_labels_that_name_no_training_episode():
    with pytest.raises(ValueError, match="name no training episode"):
        builder.build_table("worldengine", [_label("worldengine__ep000007", 1.0, [(0.0, 1.0, "wave")])], {})


def test_realsource_labels_name_the_converted_dataset_of_their_task_folder(tmp_path):
    _write_v21_dataset(
        tmp_path / "RealSource_Collect_the_mail",
        [
            {
                "episode_index": 0,
                "length": 30,
                "tasks": ["Collect the mail"],
                "source": {"task_folder": "Home/Collect_the_mail"},
            },
            {
                "episode_index": 1,
                "length": 45,
                "tasks": ["Collect the mail"],
                "source": {"task_folder": "Home/Collect_the_mail"},
            },
        ],
    )
    (tmp_path / "unrelated").mkdir()
    episodes = builder.realsource_episodes(str(tmp_path), [])
    assert episodes["realsource__Home@Collect_the_mail__ep000001"] == builder.TrainingEpisode(
        "RealSource_Collect_the_mail", 1, 45, 30.0, "Collect the mail"
    )
    assert len(episodes) == 2


def test_agibot_labels_name_the_repo_of_their_leaf(tmp_path):
    leaf = "ReinforcementLearning/Home/task_12228/ExpertDemonstration__6161765_12491575"
    _write_v21_dataset(
        tmp_path / leaf, [{"episode_index": 190, "length": 1325, "tasks": ["Tidy the room | Initial position"]}]
    )
    labels = [_label(f"agibot2026__{leaf.replace('/', '__')}__ep000190", 44.17, [], source_leaf=leaf)]
    episodes = builder.agibot_episodes(str(tmp_path), labels)
    assert episodes == {
        labels[0]["episode"]: builder.TrainingEpisode(
            "agibot_ReinforcementLearning_Home_task_12228_ExpertDemonstration__6161765_12491575",
            190,
            1325,
            30.0,
            "Tidy the room",
        )
    }


def test_fineart_episodes_refuse_converted_episodes_that_skip_rows(tmp_path):
    _write_v21_dataset(
        tmp_path, [{"episode_index": 0, "length": 30, "tasks": ["Sort"], "source": {"rows_per_frame": 3}}]
    )
    with pytest.raises(ValueError, match="keeps every 3th row"):
        builder.fineart_episodes(str(tmp_path), [])


def test_main_writes_loadable_tables(tmp_path, monkeypatch):
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    for label in (
        _label("fineart__ep000000", 1.0, [(0.0, 1.0, "pick up the cup")]),
        _label("realsource__Wipe__ep000000", 2.0, [(0.0, 2.0, "wipe the table")]),
        _label("worldengine__ep000000", 1.0, [(0.0, 1.0, "grasp the block")]),
        _label(
            "agibot2026__PhysicalReasoning__up__task_1__01__ep000000",
            1.0,
            [(0.0, 1.0, "open the box")],
            source_leaf="PhysicalReasoning/up/task_1/01",
        ),
    ):
        (labels_dir / f"{label['episode']}.json").write_text(json.dumps(label))
    _write_v21_dataset(
        tmp_path / "FineART", [{"episode_index": 0, "length": 30, "tasks": ["Cups"], "source": {"rows_per_frame": 1}}]
    )
    _write_v21_dataset(
        tmp_path / "realsource" / "RealSource_Wipe",
        [{"episode_index": 0, "length": 60, "tasks": ["Wipe"], "source": {"task_folder": "Wipe"}}],
    )
    _write_v21_dataset(
        tmp_path / "agibot" / "PhysicalReasoning" / "up" / "task_1" / "01",
        [{"episode_index": 0, "length": 30, "tasks": ["Open"]}],
    )
    worldengine_root = tmp_path / "worldengine"
    (worldengine_root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (worldengine_root / "meta" / "info.json").write_text(json.dumps({"fps": 30.0}))
    pq.write_table(
        pa.table({"episode_index": [0], "length": [30], "tasks": [["Blocks"]]}),
        worldengine_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    output_dir = tmp_path / "tables"
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_flora_step_tables.py",
            "--labels-dir",
            str(labels_dir),
            "--output-dir",
            str(output_dir),
            "--fineart-root",
            str(tmp_path / "FineART"),
            "--realsource-root",
            str(tmp_path / "realsource"),
            "--worldengine-root",
            str(worldengine_root),
            "--agibot-root",
            str(tmp_path / "agibot"),
        ],
    )
    builder.main()
    datasets = {
        name: argus_step_tables.StepTable.load(str(output_dir / f"{name}.npz")).dataset
        for name in ("fineart", "realsource", "worldengine", "agibot_world_2026")
    }
    assert datasets == {
        "fineart": "fineart",
        "realsource": "realsource",
        "worldengine": "worldengine",
        "agibot_world_2026": "agibot_world",
    }


def _merged_label(
    episode: str,
    duration_s: float,
    segments: list[tuple[float, float, str]],
    time_base: str = "video_seconds",
    **fields,
) -> dict:
    """An exported label whose one chunk spans the episode."""
    return {
        "episode": episode,
        "time_base": time_base,
        "duration_s": duration_s,
        "episode_fields": fields,
        "chunks": [
            {"chunk": 0, "core_start_s": 0.0, "core_end_s": duration_s, "segments": [list(seg) for seg in segments]}
        ],
    }


def _spec(root: pathlib.Path, repo_id: str) -> lerobot_rl_dataset.LeRobotDatasetSpec:
    return lerobot_rl_dataset.LeRobotDatasetSpec(name=repo_id, repo_id=repo_id, weight=1.0, root=str(root))


def test_merged_labels_land_on_the_repository_their_fields_name(tmp_path):
    for table in ("table_000", "table_001"):
        _write_v21_dataset(tmp_path / table, [{"episode_index": 3, "length": 31, "tasks": ["stack cups"]}], fps=10.0)
    labels = [
        # Hy-Embodied's labelled video starts at the episode's second frame.
        _merged_label(
            "hy_embodied__table_001__ep000003",
            3.0,
            [(0.0, 1.0, "grasp cup"), (1.0, 3.0, "place cup")],
            table="table_001",
            training_episode_index=3,
            first_frame=1,
        ),
    ]
    specs = [_spec(tmp_path / "table_000", "table_000"), _spec(tmp_path / "table_001", "table_001")]

    table = builder.build_merged_label_table("hy_embodied", labels, specs)

    assert table.repo_ids == ("table_001",)
    assert table.episode_index.tolist() == [3]
    assert table.step_start_frame.tolist() == [1, 11]
    assert table.step_end_frame.tolist() == [11, 31]
    assert table.step_texts == ("grasp cup", "place cup")


def test_merged_labels_refuse_episodes_of_another_length_or_without_a_repository(tmp_path):
    _write_v21_dataset(tmp_path / "molmo_yam", [{"episode_index": 0, "length": 30, "tasks": ["spell"]}])
    specs = [_spec(tmp_path / "molmo_yam", "molmo_yam")]

    def build(duration_s: float, episode_index: int) -> argus_step_tables.StepTable:
        label = _merged_label(
            f"molmo_yam__ep{episode_index:06d}",
            duration_s,
            [(0.0, duration_s, "reach")],
            training_episode_index=episode_index,
        )
        return builder.build_merged_label_table("molmo_yam", [label], specs)

    assert build(1.0, 0).num_episodes == 1
    with pytest.raises(ValueError, match="1 differ in length"):
        build(2.0, 0)
    with pytest.raises(ValueError, match="1 labels name no training episode"):
        build(1.0, 7)
    with pytest.raises(ValueError, match="2 training repositories match root suffix None"):
        builder.build_merged_label_table(
            "molmo_yam",
            [_merged_label("molmo_yam__ep000000", 1.0, [(0.0, 1.0, "reach")], training_episode_index=0)],
            [*specs, _spec(tmp_path / "other", "other")],
        )


def test_captions_that_are_not_short_instructions_are_dropped():
    assert builder.usable_caption("Pick up the red block with the left hand.")
    assert not builder.usable_caption("19.466666667, 19.633333333, 19.800000000, 19.966666667")
    assert not builder.usable_caption("腾" * 40)
    assert not builder.usable_caption("place the cup " * 30)
    assert not builder.usable_caption("")


def test_an_empty_caption_leaves_its_time_to_the_segment_it_overlaps():
    label = _merged_label("molmo_yam__ep000000", 1.0, [(0.0, 1.0, "reach"), (0.5, 1.0, " ")], training_episode_index=0)

    assert builder.stitched_segments(label) == [(0.0, 1.0, "reach")]


def test_merged_labels_drop_unusable_captions_as_gaps(tmp_path):
    _write_v21_dataset(tmp_path / "molmo_yam", [{"episode_index": 0, "length": 30, "tasks": ["spell"]}])
    label = _merged_label(
        "molmo_yam__ep000000",
        1.0,
        [(0.0, 0.5, "reach"), (0.5, 1.0, "0.5, 0.6, 0.7, 0.8")],
        training_episode_index=0,
    )

    table = builder.build_merged_label_table("molmo_yam", [label], [_spec(tmp_path / "molmo_yam", "molmo_yam")])

    assert table.step_texts == ("reach",)
    assert table.step_end_frame.tolist() == [15]


def test_stitching_keeps_every_time_flora_captions_with_the_latest_started_segment():
    label = {
        "chunks": [
            {
                "chunk": 0,
                "core_start_s": 0.0,
                "core_end_s": 10.0,
                "segments": [
                    [0.0, 6.0, "put the block down"],
                    [2.0, 4.0, "put the cube down"],
                    [4.0, 5.0, "1.0, 1.1, 1.2, 1.3"],
                    [8.0, 12.0, "lift"],
                ],
            },
            {"chunk": 1, "core_start_s": 10.0, "core_end_s": 20.0, "segments": [[9.0, 15.0, "lift the bowl"]]},
        ]
    }

    # The containing segment keeps the time around the one it contains, and the unusable caption leaves its time
    # to the segment under it; each chunk's segments count only inside its core.
    assert builder.stitched_segments(label) == [
        (0.0, 2.0, "put the block down"),
        (2.0, 4.0, "put the cube down"),
        (4.0, 6.0, "put the block down"),
        (8.0, 10.0, "lift"),
        (10.0, 15.0, "lift the bowl"),
    ]


def test_camera_clock_labels_land_on_the_rows_recorded_at_their_times():
    # Six rows recorded 1/60 s apart, read as one episode of a 30 fps dataset.
    episode = builder.TrainingEpisode("abc_130k", 5, 6, 30.0, "task")
    row_seconds = np.arange(6) / 60.0
    label = _merged_label(
        "abc__ep000005", 0.1, [(0.0, 0.05, "reach"), (0.05, 0.1, "grasp")], time_base="real_seconds (top-camera log)"
    )

    assert builder.merged_label_steps(label, episode, 0, row_seconds) == [(0, 3, "reach"), (3, 6, "grasp")]
