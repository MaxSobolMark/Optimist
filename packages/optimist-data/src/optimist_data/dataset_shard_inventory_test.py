import json
from types import SimpleNamespace

import pytest

from optimist_core import gcs_download
from optimist_core import image_view_config
from optimist_data import dataset_shard_inventory
from optimist_data import dataset_shard_plan
from optimist_data import lerobot_training_dataset as _training_dataset


def _object(name: str) -> gcs_download.GcsObjectRef:
    return gcs_download.GcsObjectRef("bucket", name, 1, generation=7)


def test_v2_routing_maps_native_field_indices_to_positions():
    routed = dataset_shard_inventory._route_v2_objects(
        (
            _object("repo/data/episode_000010.parquet"),
            _object("repo/data/episode_000030.parquet"),
        ),
        (10, 20, 30),
        description="data",
    )

    assert [item.required_episode_positions for item in routed] == [(0,), (2,)]


def test_v2_eligibility_uses_retained_rank_but_unfiltered_uses_position():
    retained = (2, 7)

    unfiltered = dataset_shard_inventory._ownership_groups_v2(retained, eligibility_applied=False)
    filtered = dataset_shard_inventory._ownership_groups_v2(retained, eligibility_applied=True)

    assert [group.assignment_index for group in unfiltered] == [2, 7]
    assert [group.assignment_index for group in filtered] == [0, 1]


def test_v3_ownership_groups_keep_packed_files_together():
    groups = dataset_shard_inventory._ownership_groups_v3(
        (0, 1, 2, 3),
        {0: (0, 0), 1: (0, 0), 2: (0, 1), 3: (0, 1)},
    )

    assert groups[0].episode_positions == (0, 1)
    assert groups[1].episode_positions == (2, 3)


def test_robocoin_composite_routing_uses_feature_resolved_camera_layout(tmp_path):
    info_path = tmp_path / "meta" / "info.json"
    info_path.parent.mkdir()
    feature_cameras = ("overhead_rgb", "left_endpoint_rgb", "right_endpoint_rgb")
    info_path.write_text(
        json.dumps({"features": {f"observation.images.{camera}": {"dtype": "video"} for camera in feature_cameras}})
    )
    view = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("configured_top", "configured_left", "configured_right"),
        composite_height=448,
        composite_width=544,
        offsets=(0.0,),
    )
    source = dataset_shard_inventory.ResolvedDatasetSource(
        source_id=(0,),
        data_config=SimpleNamespace(lerobot_dataset_class="robocoin"),
        spec=SimpleNamespace(repo_id="org/robocoin", root=str(tmp_path)),
        image_views=(view,),
    )

    assert dataset_shard_inventory._composite_camera_by_variant(source) == {"composite_448x544": "overhead_rgb"}


def test_v2_composite_listing_keeps_only_active_geometry(monkeypatch):
    view = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("top", "left", "right"),
        composite_height=448,
        composite_width=544,
        offsets=(0.0,),
    )
    source = dataset_shard_inventory.ResolvedDatasetSource(
        source_id=(0,),
        data_config=SimpleNamespace(lerobot_dataset_class="base"),
        spec=SimpleNamespace(
            repo_id="org/repo",
            root="gs://bucket/dataset",
            composite_videos_dir="gs://bucket/composites",
        ),
        image_views=(view,),
    )
    listed = (
        _object("composites/chunk-000/composite_448x544/episode_000000.mp4"),
        _object("composites/chunk-000/composite_224x272/episode_000000.mp4"),
    )
    monkeypatch.setattr(dataset_shard_inventory, "_list_objects", lambda *_args, **_kwargs: listed)

    assert dataset_shard_inventory._list_video_objects(object(), source, is_v3=False) == (listed[0],)


def test_positional_episode_ranges_match_loader_cumulative_lengths_and_max_demos(monkeypatch):
    metadata = SimpleNamespace(episodes={10: {"length": 3}, 30: {"length": 5}, 40: {"length": 2}})
    monkeypatch.setattr(_training_dataset, "FastLeRobotDatasetMetadata", lambda *_args, **_kwargs: metadata)
    source = SimpleNamespace(
        spec=SimpleNamespace(repo_id="org/repo", root="/dataset"),
        data_config=SimpleNamespace(max_num_demos=2),
    )

    assert dataset_shard_inventory.positional_episode_frame_ranges(source) == ((0, 3), (3, 8))


def test_packed_objects_are_routed_to_every_episode_in_file():
    routed = dataset_shard_inventory._route_packed_objects(
        (_object("repo/data/chunk-000/file-000.parquet"),),
        {0: (0, 0), 1: (0, 0)},
        description="data",
    )

    assert routed[0].required_episode_positions == (0, 1)


def test_packed_data_subset_needs_only_selected_files_but_keeps_every_route(tmp_path, monkeypatch):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "total_episodes": 3}))
    source = dataset_shard_inventory.ResolvedDatasetSource(
        source_id=(0, 0),
        data_config=SimpleNamespace(),
        spec=SimpleNamespace(repo_id="repo", root=str(tmp_path), keep_episode_indices=(1,), composite_videos_dir=None),
        image_views=(),
    )
    shard = _object("repo/data/chunk-000/file-000.parquet")
    monkeypatch.setattr(
        dataset_shard_inventory, "_list_objects", lambda client, root, prefix: (shard,) if prefix == "data" else ()
    )
    monkeypatch.setattr(
        dataset_shard_inventory, "read_v3_episode_file_keys", lambda root, kind: {0: (0, 0), 1: (0, 0), 2: (0, 1)}
    )
    inventory = dataset_shard_inventory.inventory_source(object(), source, action_horizon=90, apply_eligibility=False)
    assert inventory.ownership_groups[0].episode_positions == (1,)
    assert inventory.episode_objects[0].required_episode_positions == (0, 1)


@pytest.mark.parametrize("composite", [False, True])
def test_packed_video_subset_checks_missing_files_per_camera(monkeypatch, composite):
    directory = "composite_448x544" if composite else "observation.images.top"
    objects = (_object(f"repo/videos/{directory}/chunk-000/file-003.mp4"),)
    source = dataset_shard_inventory.ResolvedDatasetSource(
        source_id=(0, 0),
        data_config=SimpleNamespace(),
        spec=SimpleNamespace(
            repo_id="repo",
            root="gs://bucket/repo",
            keep_episode_indices=(1,),
            composite_videos_dir="gs://bucket/repo/videos" if composite else None,
        ),
        image_views=(),
    )
    monkeypatch.setattr(dataset_shard_inventory, "_composite_camera_by_variant", lambda source: {directory: "top"})
    monkeypatch.setattr(
        dataset_shard_inventory, "read_v3_episode_file_keys", lambda root, kind, video_camera: {0: (0, 2), 1: (0, 3)}
    )
    (route,) = dataset_shard_inventory._route_v3_videos(source, objects)
    assert route.required_episode_positions == (1,)
    source.spec.keep_episode_indices = (0, 1)
    with pytest.raises(FileNotFoundError, match="missing objects"):
        dataset_shard_inventory._route_v3_videos(source, objects)


@pytest.mark.parametrize("selection", [None, (1,)])
def test_packed_selection_still_requires_missing_objects(selection):
    with pytest.raises(FileNotFoundError, match="missing objects"):
        dataset_shard_inventory._route_packed_objects(
            (_object("repo/data/chunk-000/file-000.parquet"),),
            {0: (0, 0), 1: (0, 1)},
            description="data",
            keep_episode_indices=selection,
        )


@pytest.mark.parametrize("position", [-1, 3, True])
def test_packed_selection_rejects_invalid_positions(position):
    with pytest.raises(ValueError, match="requested episode position"):
        dataset_shard_inventory._route_packed_objects(
            (), {0: (0, 0), 1: (0, 0)}, description="data", keep_episode_indices=(position,)
        )


def test_packed_subset_still_rejects_unroutable_listed_objects():
    with pytest.raises(ValueError, match="has no episode routing"):
        dataset_shard_inventory._route_packed_objects(
            (_object("repo/data/chunk-000/file-002.parquet"),),
            {0: (0, 0), 1: (0, 1)},
            description="data",
            keep_episode_indices=(0,),
        )


class _FakeClient:
    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


def _empty_inventory() -> dataset_shard_plan.DatasetShardInventory:
    return dataset_shard_plan.DatasetShardInventory(
        source_id=(0,),
        repo_id="repo",
        num_episodes=0,
        ownership_groups=(),
        resident_objects=(),
        episode_objects=(),
        source_fingerprint="0" * 64,
    )


def test_build_inventory_closes_owned_client_and_forwards_eligibility(monkeypatch):
    client = _FakeClient()
    source = object()
    calls = []
    monkeypatch.setattr(dataset_shard_inventory, "resolve_sources", lambda _: (source,))
    monkeypatch.setattr(dataset_shard_inventory.gcs_download, "pooled_storage_client", lambda _: client)

    def inventory_source(client_arg, source_arg, **kwargs):
        calls.append((client_arg, source_arg, kwargs))
        return _empty_inventory()

    monkeypatch.setattr(dataset_shard_inventory, "inventory_source", inventory_source)

    result = dataset_shard_inventory.build_object_inventory(
        object(),
        action_horizon=8,
        workers=1,
        apply_eligibility=False,
    )

    assert result == (_empty_inventory(),)
    assert calls[0][0:2] == (client, source)
    assert calls[0][2]["apply_eligibility"] is False
    assert calls[0][2]["action_horizon"] == 8
    assert client.close_calls == 1


def test_build_inventory_does_not_close_supplied_client(monkeypatch):
    client = _FakeClient()
    monkeypatch.setattr(dataset_shard_inventory, "resolve_sources", lambda _: ())

    assert dataset_shard_inventory.build_object_inventory(object(), action_horizon=8, client=client, workers=1) == ()
    assert client.close_calls == 0


def test_build_inventory_closes_owned_client_after_failure(monkeypatch):
    client = _FakeClient()
    monkeypatch.setattr(dataset_shard_inventory, "resolve_sources", lambda _: (object(),))
    monkeypatch.setattr(dataset_shard_inventory.gcs_download, "pooled_storage_client", lambda _: client)

    def fail_inventory(*_args, **_kwargs):
        raise RuntimeError("inventory failed")

    monkeypatch.setattr(dataset_shard_inventory, "inventory_source", fail_inventory)

    with pytest.raises(RuntimeError, match="inventory failed"):
        dataset_shard_inventory.build_object_inventory(object(), action_horizon=8, workers=1)

    assert client.close_calls == 1


def test_eligibility_source_fingerprint_tracks_exact_source_generations(monkeypatch):
    data_generation = 1

    def list_objects(_client, root, suffix=""):
        prefix = f"{root.strip('/')}/{suffix.strip('/')}".rstrip("/")
        generation = data_generation if suffix == "data" else 1
        return (gcs_download.GcsObjectRef("bucket", f"{prefix}/object", 10, generation),)

    monkeypatch.setattr(dataset_shard_inventory, "_list_objects", list_objects)
    source = SimpleNamespace(spec=SimpleNamespace(repo_id="org/repo", root="gs://bucket/dataset"))

    first = dataset_shard_inventory.eligibility_source_fingerprint(object(), source)
    data_generation = 2
    second = dataset_shard_inventory.eligibility_source_fingerprint(object(), source)

    assert first != second


def test_local_eligibility_source_fingerprint_hashes_source_contents(tmp_path):
    source_root = tmp_path / "dataset"
    (source_root / "meta").mkdir(parents=True)
    (source_root / "data").mkdir()
    (source_root / "meta" / "info.json").write_text("metadata-a")
    data_path = source_root / "data" / "episode.parquet"
    data_path.write_bytes(b"data-a")
    source = SimpleNamespace(spec=SimpleNamespace(repo_id="org/repo", root=str(source_root)))

    first = dataset_shard_inventory.eligibility_source_fingerprint(object(), source)
    data_path.write_bytes(b"data-b")
    second = dataset_shard_inventory.eligibility_source_fingerprint(object(), source)

    assert first != second


def test_v2_per_camera_listing_finds_cameras_nested_in_chunks(monkeypatch):
    view = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("top", "left", "right"),
        composite_height=192,
        composite_width=768,
        offsets=(0.0,),
    )
    source = dataset_shard_inventory.ResolvedDatasetSource(
        source_id=(0,),
        data_config=SimpleNamespace(lerobot_dataset_class="base"),
        spec=SimpleNamespace(repo_id="org/repo", root="gs://bucket/dataset", composite_videos_dir=None),
        image_views=(view,),
    )
    camera_objects = tuple(
        _object(f"dataset/videos/chunk-000/observation.images.{camera}/episode_000000.mp4")
        for camera in ("top", "left", "right")
    )
    listed = (
        *camera_objects,
        _object("dataset/videos/chunk-000/composite_192x768/episode_000000.mp4"),
        _object("dataset/videos/chunk-000/observation.images.depth/episode_000000.mp4"),
    )
    monkeypatch.setattr(dataset_shard_inventory, "_list_objects", lambda *_args, **_kwargs: listed)

    assert set(dataset_shard_inventory._list_video_objects(object(), source, is_v3=False)) == set(camera_objects)

    monkeypatch.setattr(dataset_shard_inventory, "_list_objects", lambda *_args, **_kwargs: camera_objects[:2])
    with pytest.raises(FileNotFoundError, match="right"):
        dataset_shard_inventory._list_video_objects(object(), source, is_v3=False)


def test_v3_per_camera_listing_asks_for_no_videos_of_an_absent_camera(monkeypatch):
    view = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=(image_view_config.ABSENT_CAMERA, "left", "right"),
        composite_height=192,
        composite_width=768,
        offsets=(0.0,),
    )
    source = dataset_shard_inventory.ResolvedDatasetSource(
        source_id=(0,),
        data_config=SimpleNamespace(lerobot_dataset_class="base"),
        spec=SimpleNamespace(repo_id="org/repo", root="gs://bucket/dataset", composite_videos_dir=None),
        image_views=(view,),
    )
    objects_by_prefix = {
        f"videos/observation.images.{camera}": (
            _object(f"dataset/videos/observation.images.{camera}/chunk-000/file-000.mp4"),
        )
        for camera in ("left", "right")
    }
    monkeypatch.setattr(
        dataset_shard_inventory, "_list_objects", lambda _client, _root, prefix: objects_by_prefix[prefix]
    )

    assert set(dataset_shard_inventory._list_video_objects(object(), source, is_v3=True)) == {
        object_ref for objects in objects_by_prefix.values() for object_ref in objects
    }


def test_packed_v3_videos_that_no_metadata_episode_points_to_are_dropped():
    read = _object("repo/videos/observation.images.head/chunk-000/file-000.mp4")
    unread = _object("repo/videos/observation.images.head/chunk-000/file-001.mp4")

    kept = dataset_shard_inventory._packed_videos_of_metadata_episodes((read, unread), {0: (0, 0), 1: (0, 0)})

    assert kept == (read,)


def test_raw_v2_videos_of_episodes_absent_from_metadata_are_dropped():
    known = _object("repo/videos/chunk-000/observation.images.top/episode_000010.mp4")
    unknown = _object("repo/videos/chunk-000/observation.images.top/episode_000060.mp4")

    assert dataset_shard_inventory._videos_of_metadata_episodes((known, unknown), (10, 20)) == (known,)
