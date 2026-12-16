import pathlib

import numpy as np
import pyarrow.parquet as pq
import pytest

from optimist_core import gcs_download
from optimist_data import data_config as _data_config
from optimist_data import joint_lerobot_dataset
from optimist_data import lerobot_loader
from optimist_data import lerobot_rl_dataset
from optimist_data import lerobot_rl_dataset_testing as loader_testing
from optimist_data import robomind2_lerobot_dataset
from optimist_data.rolling_fragments import cache as rolling_fragment_cache
from optimist_data.rolling_fragments import loader as rolling_fragment_loader
from optimist_data.rolling_fragments import materializer as rolling_fragment_materializer
from optimist_data.rolling_fragments import parquet as rolling_fragment_parquet
from optimist_data.rolling_fragments import plan as rolling_fragment_plan


class _ReadyPoolLeaseSource:
    def __init__(self, ready_pool):
        self._ready_pool = ready_pool

    def issue(self):
        return self._ready_pool.sample()

    def acknowledge(self, lease_ids):
        self._ready_pool.acknowledge_partitioned(lease_ids)


class _StubLeafDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    """A LeRobot leaf dataset reduced to the index fields `TransitionIndex` reads."""

    def __init__(self, global_index: list[list[int]], *, num_dataset_specs: int):
        self._global_index = np.asarray(global_index, dtype=np.int64)
        self._datasets = [
            lerobot_rl_dataset.LeRobotDatasetSpec(str(i), "org/repo", 1.0) for i in range(num_dataset_specs)
        ]


def _observation_source() -> rolling_fragment_plan.ObservationFrameSource:
    return rolling_fragment_plan.ObservationFrameSource(
        view_key="observation_video",
        video_object=gcs_download.GcsObjectRef("bucket", "video.mp4", 1, 1),
        parquet_object=gcs_download.GcsObjectRef("bucket", "data.parquet", 1, 1),
        episode_field_index=0,
        from_timestamp=0.0,
        episode_length=None,
    )


def test_transition_index_resolves_sample_positions_through_joint_offsets():
    first_sub_dataset = _StubLeafDataset([[0, frame] for frame in range(7)], num_dataset_specs=1)
    second_sub_dataset = _StubLeafDataset([[0, 5], [0, 10], [1, 2], [1, 9]], num_dataset_specs=2)
    index = rolling_fragment_loader.TransitionIndex(
        joint_lerobot_dataset.JointLeRobotDataset([first_sub_dataset, second_sub_dataset], [1.0, 1.0])
    )

    assert index.resolve((0, 0), 3) == 3
    assert index.resolve((1, 0), 10) == 8
    assert index.resolve((1, 1), 2) == 9
    with pytest.raises(KeyError, match="not sampleable"):
        index.resolve((1, 0), 6)


@pytest.mark.parametrize("copies", [1, 3])
def test_rolling_loader_keeps_catalog_source_ids_after_an_empty_sub_is_dropped(monkeypatch, tmp_path, copies):
    class Leaf(lerobot_rl_dataset.BaseLeRobotRlDataset):
        def __init__(self, *, datasets, preselected_start_frames_by_dataset, **kwargs):
            del kwargs
            self._datasets = list(datasets)
            frames = preselected_start_frames_by_dataset[0]
            self._global_index = np.zeros((len(frames), 2), dtype=np.int32)
            self._global_index[:, 1] = frames

        def __getitem__(self, index):
            return {"source": np.int32(self._datasets[0].name), "frame": self._global_index[index, 1]}

    class Leases:
        def __init__(self):
            self.issued = 0
            self.released = []

        def issue(self):
            self.issued += 1
            return rolling_fragment_cache.IssuedTransition(f"lease-{self.issued}", "fragment", (1, 0), "repo1", 0, 7)

        def acknowledge(self, lease_ids):
            self.released.extend(lease_ids)

    monkeypatch.setattr(robomind2_lerobot_dataset, "RoboMind2LeRobotDataset", Leaf)
    subs = tuple(
        _data_config.DataConfig(
            repo_id=f"repo{i}",
            lerobot_dataset_class="robomind2",
            lerobot_datasets=(lerobot_rl_dataset.LeRobotDatasetSpec(str(i), f"repo{i}", 1.0),),
        )
        for i in range(3)
    )
    config = _data_config.DataConfig(
        lerobot_dataset_class="joint", lerobot_sub_data_configs=subs, lerobot_sub_weights=(1.0, 1.0, 1.0)
    )
    # Both surviving subs contain frame 7. Renumbering them silently resolves (1, 0) to repo2.
    leases = Leases()
    sampling = rolling_fragment_loader.RollingFragmentSamplingSpec(
        lease_source=leases,
        num_samples=copies,
        fragment_cache_root=str(tmp_path),
        eligible_start_frames_by_source={(0, 0): (), (1, 0): (7,), (2, 0): (7,)},
    )
    loader = lerobot_loader.create_lerobot_rl_data_loader(
        config,
        action_horizon=1,
        batch_size=copies,
        num_batches=1,
        skip_norm_stats=True,
        rolling_fragment_sampling=sampling,
    )
    try:
        (batch,) = list(loader)
        assert batch["source"].tolist() == [1] * copies
        assert batch["frame"].tolist() == [7] * copies
    finally:
        loader.close()
    assert leases.released == [f"lease-{i + 1}" for i in range(copies)]


def test_transition_index_keeps_nested_source_paths_and_empty_spec_slots():
    first = _StubLeafDataset([[0, 1], [0, 3]], num_dataset_specs=1)
    second = _StubLeafDataset([[1, 7]], num_dataset_specs=2)
    nested = joint_lerobot_dataset.JointLeRobotDataset([second], [1.0])
    dataset = joint_lerobot_dataset.JointLeRobotDataset([first, nested], [1.0, 1.0])
    starts = {(0, 0): (1, 3), (1, 0): (), (2, 0, 0): (), (2, 1, 0): (), (2, 1, 1): (7,)}
    index = rolling_fragment_loader.TransitionIndex(dataset, eligible_start_frames_by_source=starts)

    assert index.resolve((2, 1, 1), 7, repo_id="org/repo") == 2
    with pytest.raises(ValueError, match="lease names"):
        index.resolve((2, 1, 1), 7, repo_id="org/other")
    with pytest.raises(KeyError, match="not sampleable"):
        index.resolve((2, 1, 0), 7)


@pytest.mark.parametrize(
    ("starts", "error"),
    [
        ({(0, 0): ()}, "active children"),
        ({(0, 0): (7,), (1, 0): (7,)}, "active children"),
        ({(0, 0): (8,)}, "dataset frames disagree"),
        ({(0, 0): (7,), (0, 1): (8,)}, "No dataset leaf"),
        ({(0, 0): (), (0, 0, 0): (7,)}, "nested below a dataset spec"),
    ],
)
def test_transition_index_rejects_inconsistent_host_plans(starts, error):
    dataset = joint_lerobot_dataset.JointLeRobotDataset([_StubLeafDataset([[0, 7]], num_dataset_specs=1)], [1.0])
    with pytest.raises(ValueError, match=error):
        rolling_fragment_loader.TransitionIndex(dataset, eligible_start_frames_by_source=starts)


def test_leased_dataset_activates_fragment_and_attaches_lease_metadata(tmp_path):
    class _Dataset:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return {"fragment": rolling_fragment_loader.active_transition(), "value": np.int64(index)}

    dataset = rolling_fragment_loader.LeasedDataset(
        _Dataset(),
        fragment_cache_root=str(tmp_path),
    )
    sample = dataset[
        rolling_fragment_loader.LeasedDatasetIndex(
            dataset_index=0,
            lease_id="lease",
            fragment_id="fragment",
            start_frame=7,
        )
    ]

    assert sample == {
        "fragment": rolling_fragment_loader.ActiveTransition(pathlib.Path(tmp_path), "fragment", 7),
        "value": 0,
        "_fragment_id": "fragment",
        "_fragment_lease_id": "lease",
    }
    assert rolling_fragment_loader.active_transition() is None


def test_ready_fragment_provider_routes_raw_prediction_video_to_retained_payload(tmp_path):
    fragment_id = "fragment"
    retained_video = tmp_path / "fragments" / "ready" / fragment_id / "payloads" / "bucket" / "video.mp4"
    retained_video.parent.mkdir(parents=True)
    retained_video.write_bytes(b"video")
    provider = rolling_fragment_loader._ReadyFragmentAssetProvider(
        rolling_fragment_loader.ActiveTransition(tmp_path, fragment_id, 7)
    )

    for source_path in ("gs://bucket/video.mp4", "/gcs/bucket/video.mp4"):
        assert provider.resolve_path(source_path) == str(retained_video)


def test_torch_loader_acknowledges_only_after_batch_consumption():
    source = rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="org/repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    observation_source = _observation_source()
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 1, 2, 3)}},
        {(0,): (0,)},
        observation_by_source_episode={(0,): {0: observation_source}},
        payload_objects_by_source_episode={
            (0,): {0: (observation_source.video_object, observation_source.parquet_object)}
        },
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=0).hosts[0]
    ready_pool = rolling_fragment_cache.ReadyPoolSampler(catalog, plan, seed=0)
    ready_pool.mark_next_fragment_ready(plan.fragment_ids[0])
    transition_index = rolling_fragment_loader.TransitionIndex(
        _StubLeafDataset([[0, frame] for frame in range(4)], num_dataset_specs=1)
    )
    sampler = rolling_fragment_loader.FragmentSampler(
        _ReadyPoolLeaseSource(ready_pool),
        transition_index,
        num_samples=4,
    )

    class _Dataset:
        def __len__(self):
            return 4

        def __getitem__(self, index):
            return {"value": np.int64(index)}

    loader = lerobot_loader.TorchDataLoader(
        rolling_fragment_loader.LeasedDataset(_Dataset()),
        local_batch_size=2,
        sampler=sampler,
        num_workers=0,
    )
    iterator = iter(loader)

    next(iterator)
    assert ready_pool.metrics().outstanding_leases == 2
    loader.acknowledge_consumed_batch()
    assert ready_pool.metrics().outstanding_leases == 0
    next(iterator)
    assert ready_pool.metrics().outstanding_leases == 2
    iterator.close()
    assert ready_pool.metrics().outstanding_leases == 0


def test_parse_gcs_path_returns_none_for_local_path():
    assert rolling_fragment_loader._parse_gcs_path("/home/user/data/video.mp4") is None


def test_parse_gcs_path_parses_gs_and_gcs_mount_paths():
    expected = ("bucket", pathlib.PurePosixPath("dir/obj"))
    assert rolling_fragment_loader._parse_gcs_path("gs://bucket/dir/obj") == expected
    assert rolling_fragment_loader._parse_gcs_path("/gcs/bucket/dir/obj") == expected


def test_parse_gcs_path_rejects_parent_traversal():
    with pytest.raises(ValueError, match="Unsafe GCS object path"):
        rolling_fragment_loader._parse_gcs_path("gs://bucket/../obj")


def test_staged_parquet_serves_the_state_history_before_a_fragments_first_start(tmp_path):
    """The staged per-episode parquet is the whole file, so history before a fragment's first start is present."""
    tree = tmp_path / "tree"
    loader_testing.write_history_tree(tree, (240,), native_fps=60)
    lags = (0.5, 1.0, 1.5)
    lag_frames = (30, 60, 90)
    first_start = 120
    assert first_start / 60 > max(lags)
    reference = loader_testing.open_projected_history_tree(tree)
    direct = loader_testing.open_projected_history_tree(tree, lags=lags)
    staged = loader_testing.open_projected_history_tree(tree, lags=lags)

    source_path = tree / "data" / "chunk-000" / "episode_000000.parquet"
    bucket = f"staged-{tmp_path.name}"
    cache_root = tmp_path / "fragment_cache"
    staged_path = cache_root / "fragments" / "ready" / "fragment" / "payloads" / bucket / "episode_000000.parquet"
    rolling_fragment_materializer.project_parquet_file(
        source_path,
        staged_path,
        rolling_fragment_parquet.rolling_fragment_parquet_columns(
            "molmo_yam", pq.ParquetFile(source_path).schema_arrow.names
        ),
        max_output_bytes=rolling_fragment_materializer.parquet_projection_size_limit(source_path.stat().st_size),
    )
    staged._handles[0].hf_dataset.files = [f"gs://{bucket}/episode_000000.parquet"]

    with rolling_fragment_loader.activate(cache_root, "fragment", first_start):
        staged_sample = staged.assemble_frame_at(0, first_start)
    direct_sample = direct.assemble_frame_at(0, first_start)

    expected_history = np.stack(
        [reference.assemble_frame_at(0, first_start - frames)["observation"]["state"] for frames in lag_frames]
    )
    np.testing.assert_allclose(staged_sample["observation"]["state_history"], expected_history, rtol=1e-5, atol=1e-6)
    assert staged_sample.keys() == direct_sample.keys()
    for key, value in direct_sample.items():
        if key in ("observation", "next_observation"):
            for state_key, state_value in value.items():
                np.testing.assert_array_equal(staged_sample[key][state_key], state_value, err_msg=f"{key}/{state_key}")
        else:
            np.testing.assert_array_equal(staged_sample[key], value, err_msg=key)
