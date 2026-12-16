import dataclasses
import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from optimist_core import gcs_download
from optimist_core import image_view_config
from optimist_data import lerobot_training_dataset as _training_dataset
from optimist_data.rolling_fragments import inventory as rolling_fragment_inventory
from optimist_data.rolling_fragments import mix as _rolling_fragment_mix
from optimist_data.rolling_fragments import plan as rolling_fragment_plan


def _object(object_name: str) -> gcs_download.GcsObjectRef:
    return gcs_download.GcsObjectRef(bucket="bucket", object_name=object_name, generation=1, size_bytes=10)


def _resolved_source():
    view = SimpleNamespace(
        output_key="observation",
        offsets=(0.0,),
        composite_height=8,
        composite_width=12,
        camera_layout=("top", "left", "right"),
    )
    return SimpleNamespace(
        source_id=(0,),
        spec=SimpleNamespace(
            repo_id="org/repo",
            root="gs://bucket/root",
            composite_videos_dir="gs://bucket/composites",
            row_rate_hz=None,
        ),
        data_config=SimpleNamespace(
            lerobot_dataset_class="molmo_yam",
            max_num_demos=None,
            rl_mode=True,
            lerobot_extra_parquet_columns=(),
        ),
        image_views=(view,),
    )


@pytest.mark.parametrize(
    ("first_repository_transitions", "expected_empty"),
    [
        # An empty resolved repository is allowed while its top-level dataset still has transitions.
        (10, ()),
        (0, (0,)),
    ],
)
def test_empty_top_level_sources_are_reported(first_repository_transitions, expected_empty):
    source_ids = ((0, 0), (0, 1), (1, 0))
    transition_counts = {
        (0, 0): first_repository_transitions,
        (0, 1): 0,
        (1, 0): 5,
    }

    assert rolling_fragment_inventory._empty_top_level_sources(source_ids, transition_counts) == expected_empty


def test_fragment_source_contract_owns_exact_parquet_projection(monkeypatch):
    source = _resolved_source()
    source.data_config.lerobot_extra_parquet_columns = ("observation.ee_pose",)
    source.image_views = (SimpleNamespace(output_key="prediction_video", offsets=(0.0,)),)

    class Metadata:
        def __init__(self, *_args, **_kwargs):
            self.info = {
                "features": {
                    "action": {},
                    "episode_index": {},
                    "frame_index": {},
                    "observation.ee_pose": {},
                    "observation.state": {},
                    "timestamp": {},
                }
            }

    monkeypatch.setattr(_training_dataset, "FastLeRobotDatasetMetadata", Metadata)

    contract = rolling_fragment_inventory.fragment_source_contract(source, source_fingerprint="0" * 64)

    assert contract.parquet_columns == (
        "action",
        "episode_index",
        "frame_index",
        "observation.ee_pose",
        "observation.state",
        "timestamp",
    )


@pytest.mark.parametrize("is_v3", [False, True])
def test_observation_frame_sources_pin_loader_equivalent_routes(monkeypatch, is_v3):
    source = _resolved_source()
    episode_field_index = 42 if is_v3 else 7
    record = {"length": 10}
    if is_v3:
        record.update(
            {
                "videos/observation.images.top/chunk_index": 3,
                "videos/observation.images.top/file_index": 4,
                "videos/observation.images.top/from_timestamp": 1.25,
            }
        )

    class Metadata:
        def __init__(self, *_args, **_kwargs):
            self.episodes = {episode_field_index: record}
            self.info = {
                "fps": 8.0,
                "features": {
                    "action": {},
                    "episode_index": {},
                    "frame_index": {},
                    "index": {},
                    "observation.state": {},
                    "task": {},
                    "task_index": {},
                    "timestamp": {},
                },
            }
            self.is_v3 = is_v3
            self.chunks_size = 1000

        def get_data_file_path(self, _episode_field_index):
            if is_v3:
                return pathlib.Path("data/chunk-001/file-002.parquet")
            return pathlib.Path("data/chunk-000/episode_000007.parquet")

    monkeypatch.setattr(_training_dataset, "FastLeRobotDatasetMetadata", Metadata)
    parquet_name = "root/data/chunk-001/file-002.parquet" if is_v3 else "root/data/chunk-000/episode_000007.parquet"
    video_name = (
        "composites/composite_8x12/chunk-003/file-004.mp4"
        if is_v3
        else "composites/chunk-000/composite_8x12/episode_000007.mp4"
    )
    parquet_object = _object(parquet_name)
    video_object = _object(video_name)

    routes = rolling_fragment_inventory.observation_frame_sources(source, {0: (parquet_object, video_object)})

    assert routes[0] == rolling_fragment_inventory.rolling_fragment_plan.ObservationFrameSource(
        view_key="observation",
        video_object=video_object,
        parquet_object=parquet_object,
        episode_field_index=episode_field_index,
        from_timestamp=1.25 if is_v3 else 0.0,
        episode_length=10 if is_v3 else None,
    )


def _per_camera_source_and_metadata(monkeypatch, *, is_v3: bool):
    source = _resolved_source()
    source.spec.composite_videos_dir = None
    file_index_by_camera = {"top": 4, "left": 5, "right": 6}

    class Metadata:
        def __init__(self, *_args, **_kwargs):
            self.episodes = {7: {"length": 10}}
            self.info = {"fps": 8.0}
            self.is_v3 = is_v3
            self.chunks_size = 1000

        def get_data_file_path(self, _episode_field_index):
            return pathlib.Path("data/chunk-000/episode_000007.parquet")

        def get_video_file_path(self, _episode_field_index, video_key):
            if is_v3:
                camera = video_key.removeprefix("observation.images.")
                return pathlib.Path(f"videos/{video_key}/chunk-000/file-{file_index_by_camera[camera]:03d}.mp4")
            return pathlib.Path(f"videos/chunk-000/{video_key}/episode_000007.mp4")

        def video_from_timestamp(self, _episode_field_index, video_key):
            return {"observation.images.top": 1.5}.get(video_key, 2.0) if is_v3 else 0.0

    monkeypatch.setattr(_training_dataset, "FastLeRobotDatasetMetadata", Metadata)
    return source


@pytest.mark.parametrize("is_v3", [False, True])
def test_observation_route_pins_every_camera_of_a_per_camera_source(monkeypatch, is_v3):
    source = _per_camera_source_and_metadata(monkeypatch, is_v3=is_v3)
    parquet_object = _object("root/data/chunk-000/episode_000007.parquet")
    camera_objects = tuple(
        _object(
            f"root/videos/observation.images.{camera}/chunk-000/file-{file_index:03d}.mp4"
            if is_v3
            else f"root/videos/chunk-000/observation.images.{camera}/episode_000007.mp4"
        )
        for camera, file_index in (("top", 4), ("left", 5), ("right", 6))
    )

    routes = rolling_fragment_inventory.observation_frame_sources(
        source,
        {0: (parquet_object, *reversed(camera_objects))},
    )

    assert routes[0].video_objects == camera_objects
    assert routes[0].parquet_object == parquet_object
    assert routes[0].video_from_timestamps == ((1.5, 2.0, 2.0) if is_v3 else (0.0, 0.0, 0.0))
    assert routes[0].episode_length == (10 if is_v3 else None)


def _history_view_source_and_metadata(monkeypatch):
    source = _resolved_source()
    source.image_views = (
        SimpleNamespace(
            output_key="observation",
            offsets=(-0.25, -0.125, 0.0),
            composite_height=8,
            composite_width=12,
            camera_layout=("top", "left", "right"),
        ),
    )

    class Metadata:
        def __init__(self, *_args, **_kwargs):
            self.episodes = {7: {"length": 10}}
            self.info = {"fps": 8.0}
            self.is_v3 = False
            self.chunks_size = 1000

        def get_data_file_path(self, _episode_field_index):
            return pathlib.Path("data/chunk-000/episode_000007.parquet")

    monkeypatch.setattr(_training_dataset, "FastLeRobotDatasetMetadata", Metadata)
    return source


def test_observation_route_accepts_a_history_window(monkeypatch):
    """Fragments stage the composite whole and decode the view's own offsets from it."""
    source = _history_view_source_and_metadata(monkeypatch)
    parquet_object = _object("root/data/chunk-000/episode_000007.parquet")
    video_object = _object("composites/chunk-000/composite_8x12/episode_000007.mp4")

    routes = rolling_fragment_inventory.observation_frame_sources(
        source,
        {0: (parquet_object, video_object)},
    )

    assert routes[0].video_object == video_object
    assert routes[0].parquet_object == parquet_object


def test_catalog_rejects_invalid_frame_contract_before_inventory(monkeypatch):
    invalid_data = SimpleNamespace(image_views=(), rl_mode=True)
    monkeypatch.setattr(
        rolling_fragment_inventory.dataset_shard_inventory,
        "resolve_sources",
        lambda _config: pytest.fail("Invalid config must fail before source inventory."),
    )

    with pytest.raises(ValueError, match="exactly the observation_video and prediction_video"):
        rolling_fragment_inventory.build_catalog(SimpleNamespace(factory=invalid_data))


def test_catalog_source_fingerprints_are_freshly_validated(monkeypatch):
    source = SimpleNamespace(
        source_id=(0,),
        spec=SimpleNamespace(repo_id="org/repo", root="/dataset"),
    )
    fragment_source = rolling_fragment_inventory.rolling_fragment_plan.FragmentSource(
        source_id=(0,),
        repo_id="org/repo",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )
    parquet_object = gcs_download.GcsObjectRef(bucket="bucket", object_name="data.parquet", generation=1, size_bytes=10)
    video_object = gcs_download.GcsObjectRef(bucket="bucket", object_name="video.mp4", generation=1, size_bytes=10)
    observation_source = rolling_fragment_inventory.rolling_fragment_plan.ObservationFrameSource(
        view_key="observation",
        video_object=video_object,
        parquet_object=parquet_object,
        episode_field_index=0,
        from_timestamp=0.0,
        episode_length=None,
    )
    catalog = rolling_fragment_inventory.rolling_fragment_plan.build_fragment_catalog(
        (fragment_source,),
        {(0,): {0: (0,)}},
        {(0,): (0,)},
        observation_by_source_episode={(0,): {0: observation_source}},
        payload_objects_by_source_episode={(0,): {0: (parquet_object, video_object)}},
    )
    monkeypatch.setattr(
        rolling_fragment_inventory.dataset_shard_inventory,
        "resolve_sources",
        lambda _config: (source,),
    )
    monkeypatch.setattr(
        rolling_fragment_inventory.dataset_shard_inventory,
        "eligibility_source_fingerprint",
        lambda _client, _source: "0" * 64,
    )
    monkeypatch.setattr(
        rolling_fragment_inventory.gcs_download,
        "pooled_storage_client",
        lambda _workers: pytest.fail("Local fingerprint validation must not create a GCS client."),
    )

    rolling_fragment_inventory.validate_catalog_source_fingerprints(object(), catalog, workers=1)
    monkeypatch.setattr(
        rolling_fragment_inventory.dataset_shard_inventory,
        "eligibility_source_fingerprint",
        lambda _client, _source: "1" * 64,
    )
    with pytest.raises(ValueError, match="do not match"):
        rolling_fragment_inventory.validate_catalog_source_fingerprints(object(), catalog, workers=1)


def test_episodes_missing_a_per_camera_video_lose_their_starts():
    view = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("top", "left", "right"),
        composite_height=192,
        composite_width=768,
        offsets=(0.0,),
    )
    source = SimpleNamespace(
        image_views=(view,),
        data_config=SimpleNamespace(lerobot_dataset_class="abc"),
        spec=SimpleNamespace(repo_id="abc", root="gs://bucket/abc"),
    )

    def cameras(episode: int, names: tuple[str, ...]) -> list[gcs_download.GcsObjectRef]:
        return [_object(f"abc/videos/chunk-000/observation.images.{name}/episode_{episode:06d}.mp4") for name in names]

    starts = {0: np.array([1, 2]), 1: np.array([3]), 2: np.array([], dtype=np.int64)}
    payload_by_episode = {0: cameras(0, ("top", "left", "right")), 1: cameras(1, ("left", "right")), 2: []}

    kept = rolling_fragment_inventory._without_episodes_missing_camera_videos(source, starts, payload_by_episode)

    assert kept[0].tolist() == [1, 2]
    assert kept[1].tolist() == []
    assert kept[2].tolist() == []


def _upsampling_source_inputs(source_id, repo_id, starts_by_episode, episode_ranges, source_name=None):
    return rolling_fragment_inventory._SourceCatalogInputs(
        fragment_source=SimpleNamespace(source_id=source_id, repo_id=repo_id),
        source_name=repo_id if source_name is None else source_name,
        starts_by_episode={
            episode_position: np.asarray(starts, dtype=np.uint64)
            for episode_position, starts in starts_by_episode.items()
        },
        episode_starts=tuple(start for start, _ in episode_ranges),
        episode_lengths=tuple(stop - start for start, stop in episode_ranges),
        payload_objects_by_episode={},
        observations_by_episode={},
    )


def _write_upsampling_windows(tmp_path, windows):
    path = tmp_path / "windows.json"
    path.write_text(json.dumps({"version": 1, "windows": windows}))
    return _rolling_fragment_mix.RollingFragmentUpsampling(windows_path=str(path), num_extra_copies=4)


def _window(repo_id, episode_position, episode_length, first_start, last_start):
    return {
        "repo_id": repo_id,
        "episode_position": episode_position,
        "episode_length": episode_length,
        "first_start": first_start,
        "last_start": last_start,
    }


def test_upsampled_starts_union_windows_and_keep_only_eligible_starts(tmp_path):
    sources = (
        _upsampling_source_inputs((0, 0), "a", {0: range(100), 1: range(100, 150, 10)}, ((0, 100), (100, 150))),
        _upsampling_source_inputs((1, 0), "b", {0: range(40)}, ((0, 40),)),
    )
    upsampling = _write_upsampling_windows(
        tmp_path,
        [
            _window("a", 0, 100, 10, 20),
            _window("a", 0, 100, 15, 25),
            _window("a", 1, 50, 5, 35),
            _window("b", 0, 40, 0, 0),
        ],
    )

    upsampled = rolling_fragment_inventory._upsampled_starts(upsampling, sources)

    assert set(upsampled) == {(0, 0), (1, 0)}
    np.testing.assert_array_equal(upsampled[(0, 0)][0], np.arange(10, 26))
    np.testing.assert_array_equal(upsampled[(0, 0)][1], [110, 120, 130])
    np.testing.assert_array_equal(upsampled[(1, 0)][0], [0])


@pytest.mark.parametrize(
    ("window", "message"),
    [
        (_window("a", 0, 99, 10, 20), "episode length"),
        (_window("missing", 0, 100, 10, 20), "matches 0 catalog sources"),
        (_window("a", 2, 100, 10, 20), "outside"),
        (_window("a", 0, 100, 20, 10), "inside its episode"),
    ],
)
def test_upsampled_starts_reject_windows_off_the_live_episode_table(tmp_path, window, message):
    sources = (_upsampling_source_inputs((0, 0), "a", {0: range(100)}, ((0, 100),)),)
    with pytest.raises(ValueError, match=message):
        rolling_fragment_inventory._upsampled_starts(_write_upsampling_windows(tmp_path, [window]), sources)


def test_upsampled_starts_address_sources_sharing_a_repo_by_source_name(tmp_path):
    sources = (
        _upsampling_source_inputs((0, 0), "abc", {0: range(100)}, ((0, 100),), source_name="abc_30hz"),
        _upsampling_source_inputs((0, 1), "abc", {0: range(200)}, ((0, 200),), source_name="abc_60hz"),
    )
    upsampling = _write_upsampling_windows(
        tmp_path,
        [
            _window("abc", 0, 100, 10, 12) | {"source_name": "abc_30hz"},
            _window("abc", 0, 200, 150, 151) | {"source_name": "abc_60hz"},
        ],
    )

    upsampled = rolling_fragment_inventory._upsampled_starts(upsampling, sources)

    np.testing.assert_array_equal(upsampled[(0, 0)][0], [10, 11, 12])
    np.testing.assert_array_equal(upsampled[(0, 1)][0], [150, 151])


@pytest.mark.parametrize(
    ("window", "message"),
    [
        (_window("abc", 0, 100, 10, 12), "matches 2 catalog sources"),
        (_window("abc", 0, 100, 10, 12) | {"source_name": "abc_15hz"}, "matches 0 catalog sources"),
        (_window("abc", 0, 100, 10, 12) | {"source": "abc_30hz"}, "must have the keys"),
    ],
)
def test_upsampled_starts_reject_windows_that_do_not_name_one_of_the_sources_sharing_a_repo(tmp_path, window, message):
    sources = (
        _upsampling_source_inputs((0, 0), "abc", {0: range(100)}, ((0, 100),), source_name="abc_30hz"),
        _upsampling_source_inputs((0, 1), "abc", {0: range(100)}, ((0, 100),), source_name="abc_60hz"),
    )
    with pytest.raises(ValueError, match=message):
        rolling_fragment_inventory._upsampled_starts(_write_upsampling_windows(tmp_path, [window]), sources)


def test_upsampled_starts_reject_windows_that_select_nothing(tmp_path):
    sources = (_upsampling_source_inputs((0, 0), "a", {0: range(50, 100)}, ((0, 100),)),)
    with pytest.raises(ValueError, match="select no eligible starts"):
        rolling_fragment_inventory._upsampled_starts(
            _write_upsampling_windows(tmp_path, [_window("a", 0, 100, 0, 10)]), sources
        )


# =============================================================================
# Catalog extension
# =============================================================================


class _FakeStorageClient:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _source_inputs(source_id, *, num_episodes=8, columns=("action", "frame_index", "timestamp")):
    """Three starts in each of `num_episodes` episodes of 100 frames: one fragment per episode."""
    repo_id = f"org/repo_{source_id[0]}_{source_id[1]}"
    fragment_source = rolling_fragment_plan.FragmentSource(
        source_id=source_id,
        repo_id=repo_id,
        source_fingerprint="0" * 64,
        parquet_columns=columns,
    )
    payloads, observations = {}, {}
    for position in range(num_episodes):
        parquet, video = _object(f"{repo_id}/{position}.parquet"), _object(f"{repo_id}/{position}.mp4")
        payloads[position] = (parquet, video)
        observations[position] = rolling_fragment_plan.ObservationFrameSource(
            view_key="observation_video",
            video_object=video,
            parquet_object=parquet,
            episode_field_index=position,
            from_timestamp=0.0,
            episode_length=None,
        )
    return rolling_fragment_inventory._SourceCatalogInputs(
        fragment_source=fragment_source,
        source_name=repo_id,
        starts_by_episode={
            position: np.arange(100 * position, 100 * position + 30, 10, dtype=np.uint64)
            for position in range(num_episodes)
        },
        episode_starts=tuple(100 * position for position in range(num_episodes)),
        episode_lengths=(100,) * num_episodes,
        payload_objects_by_episode=payloads,
        observations_by_episode=observations,
    )


def _catalog_of(*prepared_sources):
    return rolling_fragment_inventory._fragment_catalog_from_prepared_sources(
        list(prepared_sources),
        max_transitions_per_fragment=512,
        max_gap_frames=50,
        upsampling=None,
        dataset_balance=None,
    )


def _mix(**fields):
    views = tuple(SimpleNamespace(output_key=key, offsets=(0.0,)) for key in ("observation_video", "prediction_video"))
    return SimpleNamespace(
        name="test",
        factory=SimpleNamespace(image_views=views),
        upsampling=None,
        dataset_balance=None,
        action_horizon=4,
        **fields,
    )


@dataclasses.dataclass
class _ExtensionWorld:
    """Stands in for the live data: what the config resolves to and what each source currently looks like."""

    inputs: dict
    fingerprints: dict
    contracts: dict
    resolved_ids: list
    client: _FakeStorageClient


@pytest.fixture
def world(monkeypatch):
    """Three top-level sub-datasets of one source each, with the object-store reads replaced."""
    inputs = {source_id: _source_inputs(source_id) for source_id in ((0, 0), (1, 0), (2, 0))}
    state = _ExtensionWorld(
        inputs=inputs,
        fingerprints={source_id: value.fragment_source.source_fingerprint for source_id, value in inputs.items()},
        contracts={source_id: value.fragment_source for source_id, value in inputs.items()},
        resolved_ids=list(inputs),
        client=_FakeStorageClient(),
    )

    def resolve_sources(_config):
        return tuple(
            SimpleNamespace(
                source_id=source_id,
                spec=SimpleNamespace(repo_id=f"org/repo_{source_id[0]}_{source_id[1]}", root="/dataset"),
            )
            for source_id in state.resolved_ids
        )

    monkeypatch.setattr(rolling_fragment_inventory.dataset_shard_inventory, "resolve_sources", resolve_sources)
    monkeypatch.setattr(
        rolling_fragment_inventory.dataset_shard_inventory,
        "eligibility_source_fingerprint",
        lambda _client, source: state.fingerprints[source.source_id],
    )
    monkeypatch.setattr(
        rolling_fragment_inventory,
        "fragment_source_contract",
        lambda source, *, source_fingerprint: state.contracts[source.source_id],
    )
    monkeypatch.setattr(
        rolling_fragment_inventory,
        "_source_catalog_inputs",
        lambda source, *, client, action_horizon: state.inputs[source.source_id],
    )
    monkeypatch.setattr(rolling_fragment_inventory.gcs_download, "pooled_storage_client", lambda _workers: state.client)
    return state


def _extend(world, base, *, added=(2,), **kwargs):
    return rolling_fragment_inventory.extend_catalog(
        _mix(),
        base,
        added_top_level_indexes=added,
        client=kwargs.pop("client", world.client),
        workers=2,
        **kwargs,
    )


def test_building_a_catalog_prepares_every_source_and_rejects_an_empty_top_level_sub_dataset(world):
    config = _mix()

    built = rolling_fragment_inventory.build_catalog(config, client=world.client, workers=2)

    assert built == _catalog_of(*world.inputs.values())
    emptied = dataclasses.replace(
        world.inputs[(1, 0)], starts_by_episode={position: np.array([], dtype=np.uint64) for position in range(8)}
    )
    world.inputs[(1, 0)] = emptied
    with pytest.raises(ValueError, match=r"zero eligible transitions.*\(1,\)"):
        rolling_fragment_inventory.build_catalog(config, client=world.client, workers=2)


def test_an_extended_catalog_keeps_every_base_fragment_and_equals_a_rebuild_of_the_whole_config(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])

    extended = _extend(world, base)

    assert extended == _catalog_of(*world.inputs.values())
    extended_fragments = rolling_fragment_plan.fragment_by_id(extended)
    assert all(extended_fragments[fragment.fragment_id] == fragment for fragment in base.fragments)
    assert extended.catalog_id != base.catalog_id
    added_transitions = sum(len(starts) for starts in world.inputs[(2, 0)].starts_by_episode.values())
    assert extended.total_transitions == base.total_transitions + added_transitions
    base_starts = rolling_fragment_plan.start_frames_by_source(base)
    extended_starts = rolling_fragment_plan.start_frames_by_source(extended)
    assert {source_id: extended_starts[source_id] for source_id in base_starts} == base_starts
    assert not world.client.closed


def test_a_client_the_extension_creates_is_closed_even_when_the_extension_fails(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    world.fingerprints[(0, 0)] = "1" * 64

    with pytest.raises(ValueError, match="do not match"):
        rolling_fragment_inventory.extend_catalog(_mix(), base, added_top_level_indexes=(2,), workers=2)

    assert world.client.closed


def test_an_extended_catalog_supports_a_twenty_host_plan_and_its_runtime_bundles(world, tmp_path):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    extended = _extend(world, base)

    plan = rolling_fragment_plan.build_epoch_plan(extended, num_hosts=20, seed=0, epoch=0)
    rolling_fragment_plan.validate_epoch_plan_for_catalog(extended, plan)
    bundles = rolling_fragment_plan.build_host_runtime_bundles(extended, plan)
    for bundle in bundles:
        rolling_fragment_plan.validate_host_runtime_bundle(bundle)

    assert len(bundles) == 20
    assert sum(bundle.local_total_transitions for bundle in bundles) == extended.total_transitions
    rolling_fragment_plan.write_catalog(extended, tmp_path / "catalog.json")
    assert rolling_fragment_plan.load_catalog(tmp_path / "catalog.json") == extended


def test_a_live_projection_with_fewer_columns_than_the_catalog_staged_is_accepted(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    world.contracts[(0, 0)] = dataclasses.replace(world.contracts[(0, 0)], parquet_columns=("action", "timestamp"))

    assert _extend(world, base) == _catalog_of(*world.inputs.values())


def test_extension_reports_every_difference_of_the_live_base_sources_at_once(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    world.contracts[(0, 0)] = dataclasses.replace(world.contracts[(0, 0)], repo_id="org/moved")
    world.contracts[(1, 0)] = dataclasses.replace(
        world.contracts[(1, 0)], parquet_columns=("action", "extra", "frame_index", "timestamp")
    )

    with pytest.raises(ValueError, match="differ") as error:
        _extend(world, base)

    message = str(error.value)
    assert "(0, 0) repo_id: catalog='org/repo_0_0', live='org/moved'" in message
    assert "(1, 0) parquet columns the catalog did not stage: ['extra']" in message


def test_a_base_sources_repo_and_fingerprint_are_what_must_not_change():
    catalog_source = _source_inputs((0, 0)).fragment_source
    live = dataclasses.replace(catalog_source, repo_id="org/moved", source_fingerprint="1" * 64)

    differences = rolling_fragment_inventory._base_catalog_source_differences(live, catalog_source)

    assert len(differences) == 2
    assert any("repo_id" in difference for difference in differences)
    assert any("source_fingerprint" in difference for difference in differences)
    assert not rolling_fragment_inventory._base_catalog_source_differences(catalog_source, catalog_source)


def test_extension_rejects_base_sources_whose_objects_changed(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    world.fingerprints[(1, 0)] = "1" * 64

    with pytest.raises(ValueError, match="do not match live sources"):
        _extend(world, base)


@pytest.mark.parametrize(
    ("resolved_ids", "message"),
    [
        ([(0, 0), (1, 0), (1, 1), (2, 0)], r"unknown=\[\(1, 1\)\]"),
        ([(0, 0), (2, 0)], r"missing=\[\(1, 0\)\]"),
    ],
)
def test_extension_requires_the_config_to_resolve_exactly_the_base_sources_besides_the_added_ones(
    world, resolved_ids, message
):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    world.resolved_ids = resolved_ids

    with pytest.raises(ValueError, match=message):
        _extend(world, base)


def test_extension_rejects_added_sub_datasets_that_are_in_the_catalog_or_resolve_no_sources(world):
    whole = _catalog_of(*world.inputs.values())
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])

    with pytest.raises(ValueError, match=r"\[2\] are already in the base catalog"):
        _extend(world, whole)
    with pytest.raises(ValueError, match=r"\[3\] resolve no sources"):
        _extend(world, base, added=(3,))


@pytest.mark.parametrize("added", [(), (2, 2), (-1,)])
def test_extension_rejects_malformed_added_indexes(world, added):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])

    with pytest.raises(ValueError, match="added_top_level_indexes"):
        _extend(world, base, added=added)


def test_extension_rejects_an_added_sub_dataset_without_transitions(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    world.inputs[(2, 0)] = dataclasses.replace(
        world.inputs[(2, 0)], starts_by_episode={position: np.array([], dtype=np.uint64) for position in range(8)}
    )

    with pytest.raises(ValueError, match=r"zero eligible transitions.*\(2,\)"):
        _extend(world, base)


def test_extension_rejects_a_base_catalog_of_another_version(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])

    with pytest.raises(ValueError, match="Base catalog has version"):
        _extend(world, dataclasses.replace(base, version=base.version - 1))


def test_extension_rejects_a_config_that_upsamples_starts(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    config = _mix()
    config.upsampling = _rolling_fragment_mix.RollingFragmentUpsampling(windows_path="windows.json", num_extra_copies=1)

    with pytest.raises(ValueError, match="upsample"):
        rolling_fragment_inventory.extend_catalog(
            config, base, added_top_level_indexes=(2,), client=world.client, workers=2
        )


def test_extension_rejects_a_config_that_balances_sub_datasets(world):
    base = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    config = _mix()
    config.dataset_balance = _rolling_fragment_mix.RollingFragmentDatasetBalance(exponent=0.5)

    with pytest.raises(ValueError, match="balances sub-datasets"):
        rolling_fragment_inventory.extend_catalog(
            config, base, added_top_level_indexes=(2,), client=world.client, workers=2
        )


def test_extension_rejects_an_invalid_frame_contract_before_inventory(monkeypatch):
    invalid_config = SimpleNamespace(factory=SimpleNamespace(image_views=()))
    monkeypatch.setattr(
        rolling_fragment_inventory.dataset_shard_inventory,
        "resolve_sources",
        lambda _config: pytest.fail("Invalid config must fail before source inventory."),
    )

    with pytest.raises(ValueError, match="Rolling fragments require exactly the observation_video"):
        rolling_fragment_inventory.extend_catalog(invalid_config, object(), added_top_level_indexes=(2,))


# -----------------------------------------------------------------------------
# Fingerprint validation of a subset of the sub-datasets
# -----------------------------------------------------------------------------


def test_fingerprint_validation_can_be_restricted_to_the_sub_datasets_a_catalog_covers(world):
    catalog = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    config = _mix()

    with pytest.raises(ValueError, match="source mismatch"):
        rolling_fragment_inventory.validate_catalog_source_fingerprints(config, catalog, client=world.client, workers=1)
    rolling_fragment_inventory.validate_catalog_source_fingerprints(
        config, catalog, client=world.client, workers=1, top_level_indexes=(0, 1)
    )
    # A mismatch in a sub-dataset outside the restriction is not looked at; inside it, it is found.
    world.fingerprints[(1, 0)] = "1" * 64
    rolling_fragment_inventory.validate_catalog_source_fingerprints(
        config, catalog, client=world.client, workers=1, top_level_indexes={0}
    )
    with pytest.raises(ValueError, match="do not match"):
        rolling_fragment_inventory.validate_catalog_source_fingerprints(
            config, catalog, client=world.client, workers=1, top_level_indexes={0, 1}
        )


def test_restricted_fingerprint_validation_opens_no_client_for_sources_it_does_not_check(world, monkeypatch):
    catalog = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])
    resolve_sources = rolling_fragment_inventory.dataset_shard_inventory.resolve_sources

    def with_a_remote_added_source(config):
        sources = list(resolve_sources(config))
        sources[-1].spec.root = "gs://bucket/added"
        return tuple(sources)

    monkeypatch.setattr(
        rolling_fragment_inventory.dataset_shard_inventory, "resolve_sources", with_a_remote_added_source
    )
    monkeypatch.setattr(
        rolling_fragment_inventory.gcs_download,
        "pooled_storage_client",
        lambda _workers: pytest.fail("Only the restricted, local sources are checked, so no client is needed."),
    )

    rolling_fragment_inventory.validate_catalog_source_fingerprints(
        _mix(), catalog, workers=1, top_level_indexes=(0, 1)
    )


@pytest.mark.parametrize("top_level_indexes", [(), (5,), (0, 5)])
def test_restricted_fingerprint_validation_rejects_indexes_the_catalog_does_not_cover(world, top_level_indexes):
    catalog = _catalog_of(world.inputs[(0, 0)], world.inputs[(1, 0)])

    with pytest.raises(ValueError, match="non-empty set of the catalog's sub-datasets"):
        rolling_fragment_inventory.validate_catalog_source_fingerprints(
            _mix(), catalog, client=world.client, workers=1, top_level_indexes=top_level_indexes
        )


def test_upsampled_starts_by_copy_index_give_overlapping_window_sets_their_largest_copy_count(tmp_path):
    sources = (_upsampling_source_inputs((0, 0), "a", {0: range(100)}, ((0, 100),)),)
    recovery_dir = tmp_path / "recovery"
    gripper_dir = tmp_path / "gripper"
    recovery_dir.mkdir()
    gripper_dir.mkdir()
    recovery = dataclasses.replace(
        _write_upsampling_windows(recovery_dir, [_window("a", 0, 100, 10, 19)]), num_extra_copies=4
    )
    gripper = dataclasses.replace(
        _write_upsampling_windows(gripper_dir, [_window("a", 0, 100, 15, 29)]), num_extra_copies=2
    )

    by_copy_index = rolling_fragment_inventory._upsampled_starts_by_copy_index((recovery, gripper), sources)

    assert len(by_copy_index) == 4
    for copy_index in (1, 2):
        np.testing.assert_array_equal(by_copy_index[copy_index - 1][(0, 0)][0], np.arange(10, 30))
    for copy_index in (3, 4):
        np.testing.assert_array_equal(by_copy_index[copy_index - 1][(0, 0)][0], np.arange(10, 20))


def test_upsampled_starts_by_copy_index_repeat_a_single_window_set_for_each_copy(tmp_path):
    sources = (_upsampling_source_inputs((0, 0), "a", {0: range(100)}, ((0, 100),)),)
    upsampling = _write_upsampling_windows(tmp_path, [_window("a", 0, 100, 10, 20)])

    by_copy_index = rolling_fragment_inventory._upsampled_starts_by_copy_index(upsampling, sources)

    single = rolling_fragment_inventory._upsampled_starts(upsampling, sources)
    assert len(by_copy_index) == upsampling.num_extra_copies
    for starts_by_source in by_copy_index:
        np.testing.assert_array_equal(starts_by_source[(0, 0)][0], single[(0, 0)][0])


def test_upsampled_starts_by_copy_index_reject_an_empty_or_repeated_window_set(tmp_path):
    sources = (_upsampling_source_inputs((0, 0), "a", {0: range(100)}, ((0, 100),)),)
    upsampling = _write_upsampling_windows(tmp_path, [_window("a", 0, 100, 10, 20)])
    with pytest.raises(ValueError, match="at least one"):
        rolling_fragment_inventory._upsampled_starts_by_copy_index((), sources)
    with pytest.raises(ValueError, match="distinct windows files"):
        rolling_fragment_inventory._upsampled_starts_by_copy_index((upsampling, upsampling), sources)


def test_dataset_balance_gives_each_sub_dataset_a_share_proportional_to_its_starts_to_the_exponent():
    sources = (
        _upsampling_source_inputs((0, 0), "big_a", {0: range(60_000)}, ((0, 60_000),)),
        _upsampling_source_inputs((0, 1), "big_b", {0: range(30_000)}, ((0, 30_000),)),
        _upsampling_source_inputs((1, 0), "small", {0: range(10_000)}, ((0, 10_000),)),
    )
    balance = _rolling_fragment_mix.RollingFragmentDatasetBalance(exponent=0.5)

    balanced = rolling_fragment_inventory._dataset_balanced_sources(balance, sources)

    kept = {inputs.fragment_source.repo_id: len(inputs.starts_by_episode[0]) for inputs in balanced}
    assert kept["small"] == 10_000
    big_share = (kept["big_a"] + kept["big_b"]) / sum(kept.values())
    assert big_share == pytest.approx(3.0 / (3.0 + 1.0), abs=0.01)
    assert kept["big_a"] / kept["big_b"] == pytest.approx(2.0, rel=0.05)
    for inputs, original in zip(balanced, sources, strict=True):
        assert np.all(np.isin(inputs.starts_by_episode[0], original.starts_by_episode[0]))
        assert np.all(np.diff(inputs.starts_by_episode[0].astype(np.int64)) > 0)


def test_dataset_balance_multiplies_each_sub_dataset_share_by_its_weight():
    sources = (
        _upsampling_source_inputs((0, 0), "full", {0: range(40_000)}, ((0, 40_000),)),
        _upsampling_source_inputs((1, 0), "halved", {0: range(40_000)}, ((0, 40_000),)),
        _upsampling_source_inputs((2, 0), "small", {0: range(10_000)}, ((0, 10_000),)),
    )
    balance = _rolling_fragment_mix.RollingFragmentDatasetBalance(exponent=0.5, sub_dataset_weights=(1.0, 0.5, 1.0))

    balanced = rolling_fragment_inventory._dataset_balanced_sources(balance, sources)

    kept = {inputs.fragment_source.repo_id: len(inputs.starts_by_episode[0]) for inputs in balanced}
    assert kept["small"] == 10_000
    assert kept["full"] / kept["small"] == pytest.approx(2.0, rel=0.05)
    assert kept["halved"] / kept["full"] == pytest.approx(0.5, rel=0.05)


def test_dataset_balance_rejects_weights_that_do_not_match_the_sub_datasets():
    sources = (
        _upsampling_source_inputs((0, 0), "a", {0: range(100)}, ((0, 100),)),
        _upsampling_source_inputs((1, 0), "b", {0: range(100)}, ((0, 100),)),
    )
    with pytest.raises(ValueError, match="3 sub-dataset weights"):
        rolling_fragment_inventory._dataset_balanced_sources(
            _rolling_fragment_mix.RollingFragmentDatasetBalance(exponent=0.5, sub_dataset_weights=(1.0, 0.5, 1.0)),
            sources,
        )
    with pytest.raises(ValueError, match="must be positive"):
        _rolling_fragment_mix.RollingFragmentDatasetBalance(exponent=0.5, sub_dataset_weights=(1.0, 0.0))


def test_dataset_balance_keeps_the_same_starts_on_a_rebuild_and_every_start_at_exponent_one():
    sources = (
        _upsampling_source_inputs((0, 0), "a", {0: range(5_000), 1: range(5_000, 5_100)}, ((0, 5_000), (5_000, 5_100))),
        _upsampling_source_inputs((1, 0), "b", {0: range(400)}, ((0, 400),)),
    )
    half = _rolling_fragment_mix.RollingFragmentDatasetBalance(exponent=0.5, seed=3)

    first = rolling_fragment_inventory._dataset_balanced_sources(half, sources)
    second = rolling_fragment_inventory._dataset_balanced_sources(half, sources)
    unchanged = rolling_fragment_inventory._dataset_balanced_sources(
        _rolling_fragment_mix.RollingFragmentDatasetBalance(exponent=1.0), sources
    )

    for a, b in zip(first, second, strict=True):
        for episode_position in a.starts_by_episode:
            np.testing.assert_array_equal(a.starts_by_episode[episode_position], b.starts_by_episode[episode_position])
    for inputs, original in zip(unchanged, sources, strict=True):
        for episode_position, starts in original.starts_by_episode.items():
            np.testing.assert_array_equal(inputs.starts_by_episode[episode_position], starts)


def test_dataset_balance_rejects_exponents_outside_zero_to_one():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _rolling_fragment_mix.RollingFragmentDatasetBalance(exponent=1.5)
