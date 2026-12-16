"""Behavioral checks for index construction, filtering, the census, config localization and server helpers."""

import dataclasses
import json
import subprocess
import threading
from types import SimpleNamespace
import urllib.request
import zlib

import numpy as np
import pytest

from apps.dataset_exploration_webapp.filter_index import filter_episode
from apps.dataset_exploration_webapp.index import INTEGRATED_DATASETS
from apps.dataset_exploration_webapp.index import PromptVariants
from apps.dataset_exploration_webapp.index import annotation_lanes
from apps.dataset_exploration_webapp.index import connect
from apps.dataset_exploration_webapp.index import dataset_kinds
from apps.dataset_exploration_webapp.index import intervals
from apps.dataset_exploration_webapp.index import localize_config
from apps.dataset_exploration_webapp.index import merge_shards
from apps.dataset_exploration_webapp.index import store_episode
from apps.dataset_exploration_webapp.index import with_integrated_datasets
from apps.dataset_exploration_webapp.server import ArgusSteps
from apps.dataset_exploration_webapp.server import DatasetSubtasks
from apps.dataset_exploration_webapp.server import Server
from apps.dataset_exploration_webapp.server import SubtaskSource
from apps.dataset_exploration_webapp.server import displayed_spans
from apps.dataset_exploration_webapp.server import fineart_subtask_runs
from apps.dataset_exploration_webapp.server import realsource_subtask_runs
from apps.dataset_exploration_webapp.server import source_frame
from apps.dataset_exploration_webapp.server import summary
from apps.dataset_exploration_webapp.server import video_filter
from apps.dataset_exploration_webapp.server import worldengine_subtask_source


def test_filtered_projection_removes_excluded_labels_frames_and_splits_gaps(tmp_path):
    payload = {
        "episode": 1,
        "frames": 6,
        "eligible": 3,
        "fps": 30,
        "eligible_intervals": [(1, 3), (5, 6)],
        "lanes": [
            {
                "prompt": "pick",
                "allowed": True,
                "segments": [{"start": 0, "end": 6}],
                "values": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            },
            {"prompt": "blocked", "allowed": False, "segments": [{"start": 0, "end": 6}], "values": [1.0] * 6},
            {
                "prompt": "only excluded frames",
                "allowed": True,
                "segments": [{"start": 0, "end": 1}, {"start": 3, "end": 5}],
                "values": [1, None, None, 1, 1, None],
            },
        ],
        "tasks": ["pick things"],
        "videos": [],
    }
    result = filter_episode(payload)
    assert result["source_intervals"] == [(1, 3), (5, 6)]
    assert result["frames"] == result["eligible"] == 3
    assert len(result["lanes"]) == 1
    assert result["lanes"][0]["values"] == [0.2, 0.3, 0.6]
    assert result["lanes"][0]["segments"] == [
        {"start": 0, "end": 2, "eligible": 2},
        {"start": 2, "end": 3, "eligible": 1},
    ]
    with connect(tmp_path / "filtered.sqlite") as connection:
        store_episode(connection, "test", "source", result)
        rows = summary(connection, "test")
    assert len(rows) == 1
    assert rows[0]["eligible"] == 3
    assert rows[0]["frames"] == {"min": 1, "max": 2, "median": 1.5, "mean": 1.5}
    assert result["tasks"] == ["pick things"]
    assert filter_episode({**payload, "eligible": 0, "eligible_intervals": []}) is None


def test_lanes_without_value_targets_project_by_segments():
    labels = np.array([["a"], ["a"], ["b"], [None]], dtype=object)
    lanes = annotation_lanes(labels, None, np.array([True, False, True, True]), frozenset())
    assert [lane["values"] for lane in lanes] == [None, None]
    assert lanes[0]["segments"] == [{"start": 0, "end": 2, "eligible": 1}]
    payload = {
        "frames": 4,
        "eligible": 2,
        "eligible_intervals": [(0, 1), (2, 3)],
        "lanes": lanes,
        "tasks": [],
        "videos": [],
    }
    result = filter_episode(payload)
    assert [(lane["prompt"], lane["segments"], lane["values"]) for lane in result["lanes"]] == [
        ("a", [{"start": 0, "end": 1, "eligible": 1}], None),
        ("b", [{"start": 1, "end": 2, "eligible": 1}], None),
    ]


def test_filtered_projection_rejects_unannotated_training_frames():
    with pytest.raises(ValueError, match="no allowed annotation"):
        filter_episode({"frames": 1, "eligible": 1, "eligible_intervals": [(0, 1)], "lanes": []})


def test_server_rejects_unfiltered_index(tmp_path):
    database = tmp_path / "unfiltered.sqlite"
    connect(database).close()
    with pytest.raises(ValueError, match="training-eligible-only"):
        Server(("127.0.0.1", 0), database, tmp_path / "videos")


@pytest.mark.parametrize(
    ("offset", "spans", "expected"),
    [(0, [(1, 3), (5, 6)], [1, 2, 5]), (2 / 30, [(0, 1), (2, 3)], [2, 4])],
)
def test_video_filter_selects_exact_frames_and_compacts_timestamps(tmp_path, offset, spans, expected):
    source = tmp_path / "source.mkv"
    frames = np.repeat(np.arange(6, dtype=np.uint8)[:, None, None] * 30, 16, axis=1)
    frames = np.repeat(frames, 16, axis=2)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "gray",
            "-video_size",
            "16x16",
            "-framerate",
            "30",
            "-i",
            "pipe:0",
            "-c:v",
            "ffv1",
            str(source),
        ],
        input=frames.tobytes(),
        check=True,
    )
    output = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(offset),
            "-t",
            str(6 / 30 - offset),
            "-i",
            str(source),
            "-vf",
            video_filter({"source_intervals": spans, "fps": 30}),
            "-r",
            "30",
            "-fps_mode",
            "cfr",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    actual = np.frombuffer(output.stdout, dtype=np.uint8).reshape(len(expected), 16, 16)
    np.testing.assert_array_equal(actual, frames[expected])


def test_slot_changes_preserve_overlapping_subtask_and_target():
    labels = np.array([["a", None], ["a", "b"], ["b", "a"], [None, "b"]], dtype=object)
    values = np.array([[0.1, 0], [0.2, 0.5], [0.6, 0.3], [0, 0.7]])
    lanes = annotation_lanes(labels, values, np.array([True, False, True, True]), frozenset({"b"}))
    assert lanes[0]["segments"] == [{"start": 0, "end": 3, "eligible": 2}]
    assert lanes[0]["values"] == [0.1, 0.2, 0.3, None]
    assert lanes[1]["values"] == [None, 0.5, 0.6, 0.7]
    assert lanes[1]["segments"] == [{"start": 1, "end": 4, "eligible": 0}]


def test_duplicate_prompt_with_distinct_targets_fails():
    with pytest.raises(ValueError, match="inconsistent MC"):
        annotation_lanes(np.array([["a", "a"]]), np.array([[0.3, 0.4]]), np.array([True]), frozenset())


def test_gaps_do_not_join_segments():
    assert intervals(np.array([True, True, False, True])) == [(0, 2), (3, 4)]
    assert intervals(np.array([], dtype=bool)) == []


def test_census_does_not_merge_episode_boundaries_and_uses_native_fps(tmp_path):
    connection = connect(tmp_path / "index.sqlite")
    for episode_id, frames, fps in [(3, 30, 30), (9, 60, 20)]:
        lanes = annotation_lanes(
            np.full((frames, 1), "same"), np.ones((frames, 1)), np.ones(frames, dtype=bool), frozenset()
        )
        payload = {
            "episode": episode_id,
            "frames": frames,
            "fps": fps,
            "eligible": frames,
            "lanes": lanes,
            "tasks": ["shared task"],
        }
        store_episode(connection, "test", "source", payload)
    result = summary(connection, "test")[0]
    assert result["segments"] == result["episodes"] == 2
    assert result["eligible"] == 90
    assert result["seconds"] == {"min": 1, "max": 3, "mean": 2, "median": 2}
    assert result["frames"]["median"] == 45
    encoded = connection.execute("SELECT payload FROM episodes WHERE episode=3").fetchone()[0]
    assert json.loads(zlib.decompress(encoded))["lanes"][0]["values"] == [1] * 30


def test_census_by_task_attributes_every_segment_to_the_episode_task(tmp_path):
    connection = connect(tmp_path / "index.sqlite")
    for episode_id, prompts, tasks in [
        (1, ["pick", "pick", "place"], ["pick then place"]),
        (2, ["place", "place", "place"], ["pick then place"]),
        (3, ["stack", "stack", "stack"], ["stack"]),
    ]:
        lanes = annotation_lanes(
            np.array(prompts, dtype=object)[:, None], np.ones((3, 1)), np.ones(3, dtype=bool), frozenset()
        )
        payload = {"episode": episode_id, "frames": 3, "fps": 30, "eligible": 3, "lanes": lanes, "tasks": tasks}
        store_episode(connection, "test", "source", payload)
    by_prompt = {row["label"]: row for row in summary(connection, "test")}
    assert by_prompt["place"]["episodes"] == 2
    assert by_prompt["place"]["eligible"] == 4
    by_task = {row["label"]: row for row in summary(connection, "test", group="task")}
    assert set(by_task) == {"pick then place", "stack"}
    assert by_task["pick then place"]["episodes"] == 2
    assert by_task["pick then place"]["segments"] == 3
    assert by_task["pick then place"]["eligible"] == 6
    assert by_task["stack"]["eligible"] == 3
    with pytest.raises(ValueError, match="Unknown grouping"):
        summary(connection, "test", group="episode")


def test_loader_reports_episode_tasks_in_first_appearance_order():
    from optimist_data.lerobot_rl_dataset import BaseLeRobotRlDataset

    dataset = object.__new__(BaseLeRobotRlDataset)
    dataset._handles = [
        SimpleNamespace(
            hf_dataset=SimpleNamespace(
                read_episode_columns=lambda position, columns: {"task_index": np.array([2, 2, 0, 2, 0])}
            ),
            meta=SimpleNamespace(tasks={0: "pick", 2: "place"}),
        )
    ]
    assert dataset.inspect_episode_tasks(0, 0) == ("place", "pick")


def _agibot_dataset_for_inspection(dataset_class, mc_returns):
    """A loader instance carrying only the state `inspect_episode_annotations` reads."""
    dataset = object.__new__(dataset_class)
    dataset._episode_boundaries = [np.array([[0, 4]])]
    dataset._prompt_per_frame_by_ds = [np.array(["pick", "pick", "place", "place"], dtype=object)]
    dataset._mc_returns = [mc_returns]
    dataset._datasets = [SimpleNamespace(has_composites=lambda: False)]
    dataset._handles = [SimpleNamespace(meta=SimpleNamespace(camera_keys=[]))]
    dataset._skip_subtask_instructions = frozenset()
    dataset._image_views = ()
    dataset._default_camera_layout = lambda spec: ()
    return dataset


@pytest.mark.parametrize("dataset_name", ["AgiBotBetaLeRobotDataset", "AgiBotWorldLeRobotDataset"])
def test_agibot_loader_inspection_reports_mc_only_with_a_value_target(dataset_name):
    from optimist_data import agibot_beta_lerobot_dataset
    from optimist_data import agibot_world_lerobot_dataset

    dataset_class = {
        "AgiBotBetaLeRobotDataset": agibot_beta_lerobot_dataset.AgiBotBetaLeRobotDataset,
        "AgiBotWorldLeRobotDataset": agibot_world_lerobot_dataset.AgiBotWorldLeRobotDataset,
    }[dataset_name]

    # MC targets survive a language change within the episode.
    mc_returns = np.array([0.7, 0.8, 0.9, 1.0], dtype=np.float32)
    dataset = _agibot_dataset_for_inspection(dataset_class, mc_returns)
    dataset._rl_mode = True
    labels, values, _, _ = dataset.inspect_episode_annotations(0, 0, 17)
    assert labels[:, 0].tolist() == ["pick", "pick", "place", "place"]
    np.testing.assert_array_equal(values[:, 0], mc_returns)

    # Without MC returns there is no value target outside RL mode, and RL mode refuses.
    dataset = _agibot_dataset_for_inspection(dataset_class, None)
    dataset._rl_mode = False
    assert dataset.inspect_episode_annotations(0, 0, 17)[1] is None
    dataset._rl_mode = True
    with pytest.raises(ValueError, match="Monte Carlo returns"):
        dataset.inspect_episode_annotations(0, 0, 17)


def test_robocoin_loader_inspection_exposes_every_active_slot():
    from optimist_data.robocoin_lerobot_dataset import RoboCOINLeRobotDataset

    dataset = object.__new__(RoboCOINLeRobotDataset)
    dataset._episode_boundaries = [np.array([[0, 2]])]
    dataset._subtask_annotation_by_ds = [np.array([[0, 1, 2, 2, 2], [1, 2, 2, 2, 2]])]
    dataset._subtask_index_to_text_by_ds = [{0: "pick", 1: "place", 2: "null"}]
    dataset._first_null_index_by_ds = [np.array([2, 1])]
    dataset._steps_to_subtask_end_by_ds = [np.array([[0, 1, 0, 0, 0], [0, 0, 0, 0, 0]])]
    dataset._discount = 0.9
    dataset._reward_scale = 2.0
    dataset._reward_bias = -0.1
    dataset._rl_mode = True
    dataset._datasets = [SimpleNamespace(has_composites=lambda: False)]
    dataset._handles = [SimpleNamespace(meta=SimpleNamespace(camera_keys=[]))]
    dataset._skip_subtask_instructions = frozenset({"pick"})
    dataset._image_views = ()
    dataset._default_camera_layout = lambda spec: ()
    labels, values, blocked, _ = dataset.inspect_episode_annotations(0, 0, 41)
    assert labels.tolist() == [["pick", "place", None, None, None], ["place", None, None, None, None]]
    np.testing.assert_allclose(values[0, :2], [1.9, -0.1 + 0.9 * 1.9], rtol=1e-6)
    assert blocked == frozenset({"pick"})
    dataset._rl_mode = False
    assert dataset.inspect_episode_annotations(0, 0, 41)[1] is None


def test_video_sources_survive_metadata_only_loader_camera_filter():
    from optimist_data.lerobot_rl_dataset import BaseLeRobotRlDataset

    dataset = object.__new__(BaseLeRobotRlDataset)
    dataset._episode_boundaries = [np.array([[0, 2]])]
    dataset._mc_returns = [np.array([0.9, 1.0], dtype=np.float32)]
    dataset._skip_subtask_instructions = frozenset()
    dataset._image_views = ()
    dataset._image_obs_keys = ("top",)
    dataset._datasets = [SimpleNamespace(root="/dataset", has_composites=lambda: False)]
    dataset._handles = [
        SimpleNamespace(
            hf_dataset=SimpleNamespace(read_episode_columns=lambda position, columns: {"task_index": np.array([0, 0])}),
            meta=SimpleNamespace(
                camera_keys=[],
                tasks={0: "pick"},
                get_video_file_path=lambda episode, camera: f"videos/{camera}/{episode}.mp4",
                video_from_timestamp=lambda episode, camera: 12.5,
            ),
        )
    ]
    _, _, _, videos = dataset.inspect_episode_annotations(0, 0, 17)
    assert videos == [{"label": "top", "path": "/dataset/videos/observation.images.top/17.mp4", "offset": 12.5}]


def test_http_empty_instruction_filter_is_not_dropped(tmp_path):
    path = tmp_path / "index.sqlite"
    with connect(path) as connection:
        connection.execute("INSERT INTO metadata VALUES ('visibility','training-eligible-only')")
        for episode_id, prompt in enumerate(("", "pick")):
            lanes = annotation_lanes(np.array([[prompt]]), np.ones((1, 1)), np.ones(1, dtype=bool), frozenset())
            store_episode(
                connection,
                "test",
                "source",
                {
                    "episode": episode_id,
                    "frames": 1,
                    "fps": 30,
                    "eligible": 1,
                    "lanes": lanes,
                    "tasks": [f"task {episode_id}"],
                    "videos": [],
                },
            )
    server = Server(("127.0.0.1", 0), path, tmp_path / "videos")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{server.server_port}/api/episodes?dataset=test&prompt="
        ) as response:
            result = json.load(response)
        assert result["total"] == 1
        assert result["episodes"][0]["episode"] == 0
        with urllib.request.urlopen(
            f"http://127.0.0.1:{server.server_port}/api/episodes?dataset=test&task=task+1"
        ) as response:
            result = json.load(response)
        assert [item["episode"] for item in result["episodes"]] == [1]
        with urllib.request.urlopen(
            f"http://127.0.0.1:{server.server_port}/api/summary?dataset=test&group=task"
        ) as response:
            result = json.load(response)
        assert sorted(row["label"] for row in result) == ["task 0", "task 1"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_source_frame_skips_filtered_gaps():
    payload = {"frames": 4, "source_intervals": [(2, 4), (7, 9)]}
    assert [source_frame(payload, frame) for frame in range(4)] == [2, 3, 7, 8]
    with pytest.raises(ValueError, match="past the episode"):
        source_frame(payload, 4)


def test_default_index_resolves_its_sources_without_a_retired_trainer(monkeypatch):
    from apps.dataset_exploration_webapp import index
    from optimist.training import utils as _training_utils

    monkeypatch.setattr(_training_utils, "is_running_on_gcp", lambda: True)
    monkeypatch.setattr(_training_utils, "get_current_gcp_region", lambda: "europe-west4")
    monkeypatch.setattr(_training_utils, "get_bucket_location", lambda bucket: ("europe-west4", "region"))
    config = index.load_config(index.DEFAULT_CONFIG)
    provenance = index.config_provenance(index.DEFAULT_CONFIG, config)
    assert set(provenance["datasets"]) == set(index.DATASET_NAMES)
    assert config.data.resolved_datasets_path is None
    assert all(sub.prompt_variants_path is None for sub in config.data.sub_datasets)
    (abc,) = [sub.factory for sub in config.data.sub_datasets if sub.factory.assets.asset_id == "abc_130k"]
    assert abc.exclude_mistimed_episodes
    assert not abc.ee_pose_only


def test_localize_config_keeps_the_training_locations():
    @dataclasses.dataclass(frozen=True)
    class Factory:
        discover_root: str
        composite_video_root: str | None
        text_embeddings_dir: str | None = "gs://bucket/text"

    @dataclasses.dataclass(frozen=True)
    class Sub:
        factory: Factory
        prompt_variants_path: str | None = None

    @dataclasses.dataclass(frozen=True)
    class Assets:
        assets_dir: str | None = "gs://bucket/assets"

    @dataclasses.dataclass(frozen=True)
    class Data:
        sub_datasets: tuple[Sub, ...]
        assets: Assets = Assets()

    @dataclasses.dataclass(frozen=True)
    class Backbone:
        backbone_kwargs_path: str = ""
        vae_params_path: str = ""
        uncond_text_embeddings_path: str | None = None

    @dataclasses.dataclass(frozen=True)
    class Model:
        backbone: Backbone = Backbone()
        cfg_dropout_prob: float = 0.0

    @dataclasses.dataclass(frozen=True)
    class Config:
        data: Data
        model: Model = Model()

    factories = [Factory(f"gs://bucket/{index}", f"gs://bucket/composites/{index}") for index in range(5)]
    config = Config(Data(tuple(Sub(factory) for factory in factories)))

    kept = localize_config(config)
    assert [sub.factory for sub in kept.data.sub_datasets] == [
        dataclasses.replace(factory, text_embeddings_dir=None) for factory in factories
    ]


def test_integrated_datasets_join_the_mix_once_with_the_mix_settings():
    from optimist_core.image_view_config import ImageViewConfig
    from optimist_data.agibot_world_lerobot_dataset import AGIBOT_NEW_PARADIGMS
    from optimist_data.data_config import AssetsConfig
    from optimist_data.data_configs.agibot import AgiBotWorldLeRobotDataConfig
    from optimist_data.data_configs.fineart import FineArtLeRobotDataConfig
    from optimist_data.data_configs.joint import JointLeRobotSubSpec
    from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig

    view = ImageViewConfig("observation_video", ("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb"), 192, 768)
    robomind = JointLeRobotSubSpec(
        factory=RoboMind2LeRobotDataConfig(
            assets=AssetsConfig(asset_id="robomind2"),
            discover_root="gs://bucket/lerobot/robomind2_v2",
            discover_split="train",
            text_embeddings_dir="gs://bucket/robomind_text",
            image_views=(view,),
        )
    )
    agibot = JointLeRobotSubSpec(
        factory=AgiBotWorldLeRobotDataConfig(
            assets=AssetsConfig(asset_id="agibot_world"), discover_root="gs://bucket/lerobot", image_views=(view,)
        ),
        prompt_variants_path="gs://bucket/prompt_variants.json",
    )

    @dataclasses.dataclass(frozen=True)
    class Data:
        sub_datasets: tuple[JointLeRobotSubSpec, ...]

    data = with_integrated_datasets(Data((robomind, agibot)))

    assert dataset_kinds(data) == ("robomind2", "agibot_world", *INTEGRATED_DATASETS)
    fineart = data.sub_datasets[2].factory
    assert isinstance(fineart, FineArtLeRobotDataConfig)
    assert (fineart.repo_id, fineart.setups, fineart.discover_split) == ("fineart", (), "train")
    assert fineart.discover_root.endswith("/lerobot/fineart")
    assert fineart.text_embeddings_dir is None
    assert fineart.image_views[0].camera_layout == ("cam_high", "cam_left_wrist", "cam_right_wrist")
    new_agibot = data.sub_datasets[4]
    assert new_agibot.factory.paradigms == AGIBOT_NEW_PARADIGMS
    assert new_agibot.prompt_variants_path is None
    assert new_agibot.factory.discover_root == agibot.factory.discover_root
    assert dataset_kinds(with_integrated_datasets(data)) == dataset_kinds(data)


def _provenance(config="p", **specs):
    sub_datasets = {"robocoin": "robocoin-spec", "fineart": "fineart-spec", "abc_130k": "abc-spec", **specs}
    return {
        "config": config,
        "datasets": list(sub_datasets),
        "action_horizon": 90,
        "mix": "m",
        "sub_datasets": sub_datasets,
    }


def _shard(path, provenance, sources, episode_shard=None, episode=3):
    if isinstance(provenance, str):
        provenance = _provenance(provenance)
    with connect(path) as connection:
        connection.execute("INSERT INTO metadata VALUES ('provenance', ?)", (json.dumps(provenance),))
        if episode_shard is not None:
            connection.execute("INSERT INTO metadata VALUES ('episode_shard', ?)", (json.dumps(episode_shard),))
        for kind, name in sources:
            connection.execute("INSERT INTO sources VALUES (?,?,'complete',NULL)", (kind, name))
            payload = {"episode": episode, "frames": 2, "fps": 30.0, "eligible": 1, "lanes": [], "tasks": [kind]}
            store_episode(connection, kind, name, payload)
        connection.commit()


def test_merged_shards_hold_every_episode_once(tmp_path):
    _shard(tmp_path / "a.sqlite", "p", [("robocoin", "one")])
    _shard(tmp_path / "b.sqlite", "p", [("fineart", "FineART"), ("robocoin", "two")])
    merge_shards(tmp_path / "merged.sqlite", [tmp_path / "a.sqlite", tmp_path / "b.sqlite"])
    with connect(tmp_path / "merged.sqlite") as connection:
        assert sorted(connection.execute("SELECT dataset,source FROM episodes")) == [
            ("fineart", "FineART"),
            ("robocoin", "one"),
            ("robocoin", "two"),
        ]
        assert connection.execute("SELECT COUNT(DISTINCT id) FROM episodes").fetchone()[0] == 3
        merged = json.loads(connection.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
    assert merged["sub_datasets"] == {"robocoin": "robocoin-spec", "fineart": "fineart-spec"}


def test_shards_merge_when_they_differ_only_in_datasets_they_do_not_hold(tmp_path):
    _shard(tmp_path / "a.sqlite", _provenance(), [("robocoin", "one")])
    _shard(tmp_path / "abc.sqlite", _provenance(abc_130k="new-abc-spec"), [("abc_130k", "abc_130k")])
    merge_shards(tmp_path / "merged.sqlite", [tmp_path / "a.sqlite", tmp_path / "abc.sqlite"])
    with connect(tmp_path / "merged.sqlite") as connection:
        merged = json.loads(connection.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
    assert merged["sub_datasets"] == {"robocoin": "robocoin-spec", "abc_130k": "new-abc-spec"}
    _shard(tmp_path / "old_abc.sqlite", _provenance(), [("abc_130k", "abc_130k")], episode_shard=[0, 2])
    _shard(
        tmp_path / "new_abc.sqlite",
        _provenance(abc_130k="new-abc-spec"),
        [("abc_130k", "abc_130k")],
        episode_shard=[1, 2],
        episode=4,
    )
    with pytest.raises(ValueError, match="different sub-dataset specs"):
        merge_shards(tmp_path / "m.sqlite", [tmp_path / "old_abc.sqlite", tmp_path / "new_abc.sqlite"])


def test_merging_rejects_other_configs_and_repeated_sources(tmp_path):
    _shard(tmp_path / "a.sqlite", "p", [("robocoin", "one")])
    _shard(tmp_path / "other.sqlite", "q", [("robocoin", "two")])
    _shard(tmp_path / "again.sqlite", "p", [("robocoin", "one")], episode=4)
    with pytest.raises(ValueError, match="different configuration"):
        merge_shards(tmp_path / "m1.sqlite", [tmp_path / "a.sqlite", tmp_path / "other.sqlite"])
    with pytest.raises(ValueError, match="one copy of each episode shard"):
        merge_shards(tmp_path / "m2.sqlite", [tmp_path / "a.sqlite", tmp_path / "again.sqlite"])
    _shard(tmp_path / "half.sqlite", "p", [("abc_130k", "abc_130k")], episode_shard=[0, 2])
    with pytest.raises(ValueError, match="one copy of each episode shard"):
        merge_shards(tmp_path / "m3.sqlite", [tmp_path / "half.sqlite"])


def test_episode_shards_of_one_source_merge_into_it(tmp_path):
    for index in range(2):
        _shard(tmp_path / f"{index}.sqlite", "p", [("abc_130k", "abc_130k")], episode_shard=[index, 2], episode=index)
    merge_shards(tmp_path / "merged.sqlite", [tmp_path / "0.sqlite", tmp_path / "1.sqlite"])
    with connect(tmp_path / "merged.sqlite") as connection:
        assert sorted(connection.execute("SELECT episode FROM episodes")) == [(0,), (1,)]
        assert connection.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 1


def test_displayed_spans_drop_and_renumber_filtered_frames():
    payload = {"source_intervals": [(2, 5), (8, 10)]}
    assert displayed_spans(payload, 0, 3) == [(0, 1)]
    assert displayed_spans(payload, 4, 9) == [(2, 3), (3, 4)]
    assert displayed_spans(payload, 5, 8) == []


def test_argus_steps_follow_the_training_frames_and_reject_other_lengths():
    from optimist_data.argus_step_tables import StepTable

    table = StepTable(
        dataset="abc",
        repo_ids=("abc_130k",),
        episode_repo_index=np.array([0, 0]),
        episode_index=np.array([7, 9]),
        episode_num_frames=np.array([10, 4]),
        episode_fps=np.array([30.0, 30.0]),
        episode_caption_index=np.array([0, 0]),
        captions=("task",),
        step_episode_row=np.array([0, 0, 1]),
        step_start_frame=np.array([0, 6, 0]),
        step_end_frame=np.array([4, 10, 2]),
        step_texts=(" reach for the cup ", "lift it", "wave"),
    )
    argus = ArgusSteps.__new__(ArgusSteps)
    argus.ready, argus.error = threading.Event(), None
    argus.ready.set()
    argus.table_names = {"abc_130k": "abc", "robocoin": None}
    rows = {("abc_130k", 7): 0, ("abc_130k", 9): 1}
    argus.tables = {"abc_130k": (table, rows, table.episode_step_slices())}
    episode = {"repo_id": "abc_130k", "episode": 7, "source_frames": 10, "source_intervals": [(2, 8)]}
    assert argus.episode_steps("abc_130k", episode) == {
        "status": "labelled",
        "table": "abc",
        "steps": [{"start": 0, "end": 2, "text": "reach for the cup"}, {"start": 4, "end": 6, "text": "lift it"}],
    }
    assert argus.episode_steps("abc_130k", {**episode, "episode": 9})["status"] == "length_mismatch"
    assert argus.episode_steps("abc_130k", {**episode, "episode": 8})["status"] == "unlabelled"
    assert argus.episode_steps("robocoin", episode) == {"status": "no_table"}


def _write_meta(root, episodes, info=None):
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "episodes.jsonl").write_text("".join(json.dumps(episode) + "\n" for episode in episodes))
    if info is not None:
        (root / "meta" / "info.json").write_text(json.dumps(info))


def test_fineart_subtasks_run_until_the_next_one_starts(tmp_path):
    subtasks = [{"start_s": 1.0, "text": " fold the towel "}, {"start_s": 2.5, "text": "Return to Home Position"}]
    _write_meta(tmp_path, [{"episode_index": 3, "length": 120, "subtasks": subtasks}], info={"fps": 30})
    assert fineart_subtask_runs(str(tmp_path)) == {
        3: [(30, 75, "fold the towel"), (75, 120, "Return to Home Position")]
    }


def test_realsource_steps_keep_their_frames_and_gaps(tmp_path):
    steps = [{"step_name": "Pick up the cup", "start_frame": 10, "end_frame": 40}]
    _write_meta(tmp_path, [{"episode_index": 0, "task_steps": steps}, {"episode_index": 1, "task_steps": []}])
    assert realsource_subtask_runs(str(tmp_path)) == {0: [(10, 40, "Pick up the cup")], 1: []}


def test_worldengine_labels_move_to_the_training_copy_by_source_episode(tmp_path):
    import pandas as pd

    training, labelled = tmp_path / "training", tmp_path / "labelled"
    for root in (training, labelled):
        (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    sources = {"source_task": ["hang", "hang", "fold"], "source_episode_index": [0, 1, 0]}
    pd.DataFrame({"episode_index": [0, 1, 2], **sources}).to_parquet(training / "meta" / "episode_sources.parquet")
    pd.DataFrame(
        {
            "episode_index": [5, 6, 7, 8],
            "source_task": ["fold", "hang", "hang", "new"],
            "source_episode_index": [0, 1, 0, 0],
        }
    ).to_parquet(labelled / "meta" / "episode_sources.parquet")
    pd.DataFrame({"episode_index": [5, 6, 7, 8], "tasks": [["t"]] * 4, "length": [50, 60, 70, 80]}).to_parquet(
        labelled / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )
    pd.DataFrame(
        {
            "episode_index": [7, 7, 6, 8],
            "from_frame": [0, 10, 0, 0],
            "to_frame": [10, 70, 60, 80],
            "subtask": ["", "Hang the ring.", "Hang the necklace.", "Not in training."],
        }
    ).to_parquet(labelled / "meta" / "episode_subtasks.parquet")
    source = worldengine_subtask_source(str(training), str(labelled))
    assert source.runs == {0: [(10, 70, "Hang the ring.")], 1: [(0, 60, "Hang the necklace.")]}
    assert source.labelled_lengths == {0: 70, 1: 60, 2: 50}


def test_dataset_subtasks_follow_the_training_frames_and_reject_other_lengths():
    subtasks = DatasetSubtasks.__new__(DatasetSubtasks)
    subtasks.ready, subtasks.error = threading.Event(), None
    subtasks.ready.set()
    subtasks.sources = {
        "gs://bucket/fineart": SubtaskSource({7: [(0, 4, "reach"), (6, 10, "lift")]}),
        "gs://bucket/worldengine": SubtaskSource({7: [(0, 10, "hang")]}, labelled_lengths={7: 12}),
    }
    episode = {
        "episode": 7,
        "source_frames": 10,
        "source_intervals": [(2, 8)],
        "videos": [{"path": "gs://bucket/fineart/videos/chunk-000/top/episode_000007.mp4"}],
    }
    assert subtasks.episode_subtasks("fineart", episode) == {
        "status": "labelled",
        "steps": [{"start": 0, "end": 2, "text": "reach"}, {"start": 4, "end": 6, "text": "lift"}],
    }
    assert subtasks.episode_subtasks("fineart", {**episode, "episode": 8}) == {"status": "unlabelled"}
    assert subtasks.episode_subtasks("fineart", {**episode, "source_frames": 9})["status"] == "length_mismatch"
    worldengine = {**episode, "videos": [{"path": "gs://bucket/worldengine/videos/top/chunk-000/file-000.mp4"}]}
    assert subtasks.episode_subtasks("worldengine", worldengine) == {
        "status": "length_mismatch",
        "labelled_frames": 12,
    }
    assert subtasks.episode_subtasks("agibot_beta", episode) == {"status": "in_prompts"}
    assert subtasks.episode_subtasks("molmo_yam", episode) == {"status": "none"}


def test_prompt_variants_report_rewrites_missing_prompts_and_unrewritten_datasets(tmp_path):
    path = tmp_path / "prompt_variants.json"
    path.write_text(json.dumps({"Pick up the cube.": ["Pick up the cube.", "Grab the cube."]}))
    variants = PromptVariants(str(path), frozenset({"robocoin"}), "sample")
    assert variants.describe("pick up the cube", ["robocoin"]) == {
        "status": "rewritten",
        "mode": "sample",
        "variants": ["Pick up the cube.", "Grab the cube."],
    }
    assert variants.describe("pour water", ["robocoin", "abc"]) == {"status": "missing"}
    assert variants.describe("pour water", ["abc"]) == {"status": "as_is"}
