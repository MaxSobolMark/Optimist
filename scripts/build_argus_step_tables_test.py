import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_pipeline.argus_step_tables.arm_pass import build_step_arms as arms
from scripts import build_argus_step_tables as build


def test_caption_cuts_at_first_separator():
    assert build.caption_from_task("Open the drawer | Initial position: left arm up | more") == "Open the drawer"
    assert build.caption_from_task("  pack the bag  ") == "pack the bag"
    with pytest.raises(ValueError, match="empty caption"):
        build.caption_from_task(" | only a description")


@pytest.mark.parametrize(
    ("ours", "theirs", "expected"),
    [
        (1000, 1000, build.ABC_CLOCK_SAME),
        (970, 1000, build.ABC_CLOCK_SAME),
        (1030, 1000, build.ABC_CLOCK_SAME),
        (900, 1000, build.ABC_CLOCK_PREFIX),
        (2000, 1000, build.ABC_CLOCK_RESCALED),
    ],
)
def test_classify_abc_clock(ours, theirs, expected):
    assert build.classify_abc_clock(ours, theirs) == expected


def test_remap_abc_frames_per_clock_case():
    frames = np.array([0, 450, 1000, 0, 450, 1000, 0, 450, 1000])
    cases = np.array([build.ABC_CLOCK_SAME] * 3 + [build.ABC_CLOCK_PREFIX] * 3 + [build.ABC_CLOCK_RESCALED] * 3)
    ours = np.array([1000] * 3 + [600] * 3 + [1999] * 3)
    theirs = np.full(9, 1000)
    remapped = build.remap_abc_frames(frames, cases, ours, theirs)
    np.testing.assert_array_equal(remapped, [0, 450, 1000, 0, 450, 1000, 0, 900, 1999])
    with pytest.raises(ValueError, match="Unknown ABC clock"):
        build.remap_abc_frames(frames[:1], np.array(["bogus"]), ours[:1], theirs[:1])


def test_normalize_steps_keeps_exclusive_ends_of_contiguous_steps():
    _, starts, ends, _, counts = build.normalize_steps(
        np.array([0, 0, 0]), np.array([0, 45, 90]), np.array([45, 90, 100]), np.array(["a", "b", "c"]), np.array([100])
    )
    np.testing.assert_array_equal(starts, [0, 45, 90])
    np.testing.assert_array_equal(ends, [45, 90, 100])
    assert counts.clipped_at_episode_end == counts.trimmed_overlaps == counts.reordered_episodes == 0


def test_normalize_steps_clips_a_prefix_episode():
    rows, starts, ends, _, counts = build.normalize_steps(
        np.array([0, 0, 0, 1]),
        np.array([0, 50, 80, 0]),
        np.array([50, 80, 120, 10]),
        np.array(["a", "b", "c", "d"]),
        np.array([60, 10]),
    )
    np.testing.assert_array_equal(rows, [0, 0, 1])
    np.testing.assert_array_equal(starts, [0, 50, 0])
    np.testing.assert_array_equal(ends, [50, 60, 10])
    assert counts.clipped_at_episode_end == 1
    assert counts.dropped_past_episode_end == 1


def test_normalize_steps_sorts_and_resolves_overlaps():
    rows, starts, ends, texts, counts = build.normalize_steps(
        np.array([1, 0, 0, 0, 0]),
        np.array([5, 40, 0, 30, 35]),
        np.array([9, 60, 31, 50, 45]),
        np.array(["e", "c", "a", "b", " "]),
        np.array([100, 100]),
    )
    np.testing.assert_array_equal(rows, [0, 0, 0, 1])
    np.testing.assert_array_equal(starts, [0, 31, 50, 5])
    np.testing.assert_array_equal(ends, [31, 50, 60, 9])
    assert list(texts) == ["a", "b", "c", "e"]
    assert counts.reordered_episodes == 1
    assert counts.trimmed_overlaps == 2
    assert counts.dropped_empty_text == 1


def test_normalize_steps_drops_a_step_inside_an_earlier_one():
    _, starts, ends, _, counts = build.normalize_steps(
        np.array([0, 0, 0]), np.array([0, 10, 50]), np.array([60, 20, 70]), np.array(["a", "b", "c"]), np.array([80])
    )
    np.testing.assert_array_equal(starts, [0, 60])
    np.testing.assert_array_equal(ends, [60, 70])
    assert counts.dropped_overlaps == 1
    assert counts.trimmed_overlaps == 1


def _abc_inputs():
    episodes = pd.DataFrame(
        {
            "repo_id": "abc_130k",
            "episode_index": [0, 1, 2, 3],
            "num_frames": [100, 60, 200, 50],
            "fps": 30.0,
            "task": ["pack the bag", "fold the shirt", "wipe the table", "unlabelled"],
            "uuid": ["u-same", "u-prefix", "u-60hz", "u-none"],
        }
    )
    rows = pd.DataFrame(
        {
            "repo": "abc130k_t000",
            "episode_index": [7, 8, 9, 10],
            "stem": ["u-same", "u-prefix", "u-60hz", "u-theirs-only"],
            "their_num_frames": [100, 100, 100, 40],
            "has_steps": True,
        }
    )
    steps = pd.DataFrame(
        {
            "row": [0, 0, 1, 1, 1, 2, 2, 3],
            "start": [0, 50, 0, 40, 70, 0, 50, 0],
            "end": [50, 100, 40, 70, 100, 50, 100, 40],
            "text": ["a", "b", "c", "d", "e", "f", "g", "h"],
        }
    )
    return episodes, rows, steps


def test_join_abc_applies_the_three_clock_cases():
    episodes, rows, steps = _abc_inputs()
    joined, stats, _ = build.join_abc(episodes, rows, steps)
    assert stats["clock_case_episodes"] == {
        build.ABC_CLOCK_SAME: 1,
        build.ABC_CLOCK_PREFIX: 1,
        build.ABC_CLOCK_RESCALED: 1,
    }
    assert stats["argus_labelled_rows_without_our_episode"] == 1
    table, table_stats = build.build_step_table("abc", episodes, joined)
    bounds = table.episode_step_slices()
    np.testing.assert_array_equal(bounds[:, 1] - bounds[:, 0], [2, 2, 2, 0])
    second = slice(*bounds[1])
    np.testing.assert_array_equal(table.step_start_frame[second], [0, 40])
    np.testing.assert_array_equal(table.step_end_frame[second], [40, 60])
    third = slice(*bounds[2])
    np.testing.assert_array_equal(table.step_start_frame[third], [0, 100])
    np.testing.assert_array_equal(table.step_end_frame[third], [100, 200])
    assert table_stats["normalization"]["dropped_past_episode_end"] == 1
    assert table_stats["normalization"]["clipped_at_episode_end"] == 1


def test_build_step_table_uses_cut_captions_and_rejects_unknown_episodes():
    episodes = pd.DataFrame(
        {
            "repo_id": ["agibot_beta_task_1_s01", "agibot_beta_task_1_s00"],
            "episode_index": [0, 0],
            "num_frames": [90, 90],
            "fps": 30.0,
            "task": ["Hang the clothes. | Initial position: A", "Hang the clothes. | Initial position: B"],
        }
    )
    steps = pd.DataFrame(
        {
            "repo_id": ["agibot_beta_task_1_s01", "agibot_beta_task_1_s01"],
            "episode_index": [0, 0],
            "start_frame": [0, 45],
            "end_frame": [45, 90],
            "text": ["reach", "reach"],
        }
    )
    table, stats = build.build_step_table("agibot_beta", episodes, steps)
    assert table.repo_ids == ("agibot_beta_task_1_s00", "agibot_beta_task_1_s01")
    assert table.captions == ("Hang the clothes.",)
    np.testing.assert_array_equal(table.step_episode_row, [1, 1])
    assert stats["consecutive_duplicate_texts"] == 1
    with pytest.raises(ValueError, match="lacks"):
        build.build_step_table("agibot_beta", episodes, steps.assign(episode_index=[3, 3]))


def test_match_agibot_beta_episodes_by_signature():
    repack = pd.DataFrame(
        {
            "repo": [
                "agibot_beta_task_1_p00",
                "agibot_beta_task_1_p00",
                "agibot_beta_task_1_p01",
                "agibot_beta_task_1_p01",
            ],
            "base_task": "task_1",
            "episode_index": [0, 1, 0, 1],
            "num_frames": [100, 200, 300, 300],
            "task": "t",
            "signature": ["a", "b", "c", "c"],
        }
    )
    row_tree = pd.DataFrame(
        {
            "repo_id": [
                "agibot_beta_task_1_s00",
                "agibot_beta_task_1_s01",
                "agibot_beta_task_1_s01",
                "agibot_beta_task_1_s01",
            ],
            "base_task": "task_1",
            "episode_index": [0, 0, 1, 2],
            "num_frames": [200, 100, 300, 300],
            "task": "t",
            "signature": ["b", "a", "c", "c"],
        }
    )
    mapping, stats = build.match_agibot_beta_episodes(repack, row_tree)
    assert mapping.to_numpy().tolist() == [
        ["agibot_beta_task_1_p00", 0, "agibot_beta_task_1_s01", 0],
        ["agibot_beta_task_1_p00", 1, "agibot_beta_task_1_s00", 0],
    ]
    assert stats["ambiguous_signature_repack_episodes"] == 2


def test_build_writes_all_supported_tables_and_manifest(tmp_path, monkeypatch):
    episodes = pd.DataFrame([{"repo_id": "robot", "episode_index": 0, "num_frames": 20, "fps": 10, "task": "Place"}])
    steps = pd.DataFrame([{"repo_id": "robot", "episode_index": 0, "start_frame": 4, "end_frame": 14, "text": "Lift"}])
    for dataset, (pool, _) in build.ARGUS_POOLS.items():
        monkeypatch.setitem(build.ARGUS_POOLS, dataset, (pool, 1))
    monkeypatch.setattr(
        build, "build_dataset", lambda dataset, args: (*build.build_step_table(dataset, episodes, steps), None)
    )
    output = tmp_path / "tables"
    build.main(build.Args("labels", "metadata", "cache", (str(output),)))
    manifest = json.loads((output / "manifest.json").read_text())
    assert {item["dataset"] for item in manifest["tables"]} == set(build.ARGUS_POOLS)
    for item in manifest["tables"]:
        table = build.argus_step_tables.StepTable.load(str(output / (item["dataset"] + ".npz")))
        assert table.step_texts == ("Lift",)
        assert item["num_labelled_episodes"] == 1
        assert item["labelled_hours"] == pytest.approx(1 / 3600)


def _write_v3_metadata(root, episodes):
    path = root / "meta" / "episodes" / "chunk-000"
    path.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(episodes), path / "file-000.parquet")
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 10, "total_episodes": len(episodes)}))


def _write_argus_pool(root, repo, index):
    path = root / "run" / "part" / repo / "meta" / "loong" / "annotations" / "chunk-000"
    path.mkdir(parents=True)
    annotations = [
        {"source": "task_string", "level": 0, "given": True, "start": 0, "end": 20, "text": "Place"},
        {"source": "argus:sol61:dense", "level": 1, "given": False, "start": 0, "end": 10, "text": "Lift"},
    ]
    row = {"episode_index": index, "stem": "abc-uuid", "annotations": annotations}
    pq.write_table(pa.Table.from_pylist([row]), path / "file-000.parquet")


def test_local_argus_metadata_to_arm_prefixed_training_tables(tmp_path, monkeypatch):
    def no_cloud():
        pytest.fail("Local metadata must not consult a cloud dataset")

    monkeypatch.setattr(build, "_gcs_filesystem", no_cloud)
    metadata = tmp_path / "ours"
    labels = tmp_path / "pools"
    tables = tmp_path / "tables"
    cache = tmp_path / "cache"
    episode = {"episode_index": 0, "length": 20, "tasks": ["Place"]}
    beta = {**episode, "action_config": [{"start_frame": 0, "end_frame": 20, "action_text": "move"}]}
    _write_v3_metadata(metadata / "agibot_beta_row" / "task_9_s00", [beta])
    repack = "agibot_beta_task_9_p01"
    _write_v3_metadata(metadata / "agibot_beta_repack" / repack, [{**beta, "length": 19}, {**beta, "episode_index": 1}])
    _write_v3_metadata(metadata / "molmo", [episode])
    pq.write_table(pa.Table.from_pylist([episode]), metadata / "molmo" / "episodes.parquet")
    world = metadata / "il" / "ImitationLearning" / "shop" / "task" / "session" / "meta"
    world.mkdir(parents=True)
    (world / "info.json").write_text('{"fps":10,"total_episodes":1}')
    (world / "episodes.jsonl").write_text(json.dumps(episode) + "\n")
    abc = metadata / "abc"
    (abc / "meta").mkdir(parents=True)
    (abc / "meta" / "info.json").write_text('{"fps":10,"total_episodes":1}')
    (abc / "episodes.jsonl").write_text(json.dumps(episode) + "\n")
    (abc / "episode_index.json").write_text('[{"episode_index":0,"uuid":"abc-uuid"}]')

    # The Beta raw stem uses the labelled repack's index, never the training shard's index.
    world_repo = "agibot26_ImitationLearning_shop_task_session"
    cases = {
        "agibot_beta": (repack, 1, f"{repack}_000001", "agibot_beta_task_9_s00"),
        "agibot_world": (world_repo, 0, f"{world_repo}_000000", "agibot_ImitationLearning_shop_task_session"),
        "molmo_yam": ("molmo_yam_v3", 0, "000000", "molmo_yam"),
        "abc": ("abc130k_t000", 7, "abc-uuid", "abc_130k"),
    }
    for dataset, (repo, index, _, _) in cases.items():
        pool, _ = build.ARGUS_POOLS[dataset]
        monkeypatch.setitem(build.ARGUS_POOLS, dataset, (pool, 1))
        _write_argus_pool(labels / pool, repo, index)

    args = build.Args(str(labels), str(metadata), str(cache), (str(tables),))
    build.main(args)
    for dataset, (_, _, stem, training_repo) in cases.items():
        table_path = tables / f"{dataset}.npz"
        original = build.argus_step_tables.StepTable.load(str(table_path))
        assert original.repo_ids == (training_repo,)
        assert original.episode_index.tolist() == [0]
        assert original.step_texts == ("Lift",)
        raw = tmp_path / "raw" / dataset
        raw.mkdir(parents=True)
        timeline = [{"start_s": 0, "end_s": 1, "action": "Lift", "arm": "left"}]
        (raw / f"episode_{stem}.json").write_text(json.dumps({"labels": {"timeline": timeline}}))
        out = tmp_path / "arms" / f"{dataset}.npz"
        manifest = out.with_suffix(".json")
        command = [
            "build_step_arms.py",
            "--dataset",
            dataset,
            "--table",
            str(table_path),
            "--raw-dirs",
            str(raw),
            "--out",
            str(out),
            "--manifest",
            str(manifest),
        ]
        if dataset in {"abc", "agibot_beta"}:
            mapping = cache / f"{dataset}_episodes.json"
            assert json.loads(mapping.read_text()) == {f"{training_repo}/0": stem}
            command.extend(["--episodes-json", str(mapping)])
        monkeypatch.setattr(sys, "argv", command)
        arms.main()
        result = build.argus_step_tables.StepTable.load(str(out))
        assert result.digest() == original.digest()
        assert result.with_arm_prefixes().step_texts == ("left arm: Lift",)
        assert json.loads(manifest.read_text())["episodes"] == {"exact": 1}

    # Reusing scratch cannot hide mismatched metadata with the previous run's cache.
    (world / "info.json").write_text('{"fps":10,"total_episodes":2}')
    with pytest.raises(ValueError, match=r"info\.json says 2"):
        build.build_dataset("agibot_world", args)


def test_argus_split_training_metadata_still_checks_cached_molmo_lengths(tmp_path):
    (tmp_path / "molmo").mkdir()
    episode = {"episode_index": 0, "length": 20, "tasks": ["Place"]}
    pq.write_table(pa.Table.from_pylist([episode]), tmp_path / "molmo" / "episodes.parquet")
    training = tmp_path / "training"
    _write_v3_metadata(training, [{**episode, "length": 18}])
    _write_argus_pool(tmp_path / "pools" / "molmo", "molmo_yam_v3", 0)
    args = build.Args(str(tmp_path / "pools"), str(tmp_path), "cache", ("out",), molmo_yam_root=str(training))
    with pytest.raises(ValueError, match="disagrees"):
        build.build_dataset("molmo_yam", args)


@pytest.mark.parametrize("scenario", ["wrong_dataset", "wrong_mapping", "empty_answers"])
def test_arm_pass_refuses_unusable_inputs_without_writing_a_table(tmp_path, monkeypatch, scenario):
    episodes, rows, steps = _abc_inputs()
    joined, _, _ = build.join_abc(episodes, rows, steps)
    table, _ = build.build_step_table("abc", episodes, joined)
    source = tmp_path / "source.npz"
    output = tmp_path / "output.npz"
    mapping = tmp_path / "map.json"
    table.save(str(source))
    mapping.write_text(
        json.dumps({} if scenario == "wrong_mapping" else {f"abc_130k/{i}": f"uuid-{i}" for i in range(4)})
    )
    command = [
        "build_step_arms.py",
        "--dataset",
        "agibot_beta" if scenario == "wrong_dataset" else "abc",
        "--table",
        str(source),
        "--episodes-json",
        str(mapping),
        "--raw-dirs",
        str(tmp_path),
        "--out",
        str(output),
        "--manifest",
        str(tmp_path / "manifest.json"),
    ]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(ValueError, match=r"Expected a|Missing raw episode mapping|No arm labels matched"):
        arms.main()
    assert not output.exists()


def test_arm_pass_prefers_exact_reconstruction_and_keeps_unmatched_steps_unknown(tmp_path):
    files = []
    for arm, end in (("right", 0.8), ("left", 1.0)):
        path = tmp_path / f"{arm}.json"
        timeline = [{"start_s": 0, "end_s": end, "action": "Lift", "arm": arm}]
        path.write_text(json.dumps({"labels": {"timeline": timeline}}))
        files.append(path)
    steps = [(0, 10, "Lift")]
    assert arms.arms_for_episode(steps, files, 10, 20, 1.0) == (["left"], "exact")
    steps.append((10, 20, "Place"))
    assert arms.arms_for_episode(steps, files, 10, 20, 1.0) == (["right", ""], "partial")
