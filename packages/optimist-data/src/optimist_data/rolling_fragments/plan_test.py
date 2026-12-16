import dataclasses
import hashlib
import json
import pickle

import numpy as np
import pytest

from optimist_core import gcs_download
from optimist_data.rolling_fragments import plan as rolling_fragment_plan

_BUILD_FRAGMENT_CATALOG = rolling_fragment_plan.build_fragment_catalog


def _object(name: str) -> gcs_download.GcsObjectRef:
    return gcs_download.GcsObjectRef(bucket="bucket", object_name=name, generation=1, size_bytes=100)


@pytest.fixture(autouse=True)
def _supply_materialization_contract(monkeypatch):
    def build_fragment_catalog(sources, starts_by_source_episode, episode_starts_by_source, **kwargs):
        payload_objects = kwargs.get("payload_objects_by_source_episode")
        if payload_objects is None:
            payload_objects = {
                source.source_id: {
                    episode_position: (
                        _object(f"{source.repo_id}/data/{episode_position}.parquet"),
                        _object(f"{source.repo_id}/video/{episode_position}.mp4"),
                    )
                    for episode_position in starts_by_source_episode[source.source_id]
                }
                for source in sources
            }
            kwargs["payload_objects_by_source_episode"] = payload_objects
        kwargs.setdefault(
            "observation_by_source_episode",
            {
                source.source_id: {
                    episode_position: rolling_fragment_plan.ObservationFrameSource(
                        view_key="observation",
                        video_object=payload_objects[source.source_id][episode_position][1],
                        parquet_object=payload_objects[source.source_id][episode_position][0],
                        episode_field_index=episode_position,
                        from_timestamp=0.0,
                        episode_length=None,
                    )
                    for episode_position in starts_by_source_episode[source.source_id]
                }
                for source in sources
            },
        )
        return _BUILD_FRAGMENT_CATALOG(sources, starts_by_source_episode, episode_starts_by_source, **kwargs)

    monkeypatch.setattr(rolling_fragment_plan, "build_fragment_catalog", build_fragment_catalog)


def _source(source_id=(0,)):
    return rolling_fragment_plan.FragmentSource(
        source_id=source_id,
        repo_id=f"org/repo_{source_id[0]}",
        source_fingerprint="0" * 64,
        parquet_columns=("action", "episode_index", "frame_index", "timestamp"),
    )


def test_fragment_catalog_exactly_covers_starts_and_splits_gaps():
    source = _source()
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 5, 10, 100, 105), 1: ()}},
        {(0,): (0, 200)},
        max_transitions_per_fragment=3,
        max_gap_frames=20,
    )

    assert [fragment.start_frames for fragment in catalog.fragments] == [(0, 5, 10), (100, 105)]
    assert catalog.total_transitions == 5


def test_fragment_catalog_accepts_compact_uint64_eligibility_views():
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: np.asarray((0, 5, 10), dtype=np.uint64)}},
        {(0,): (0,)},
    )

    assert catalog.fragments[0].start_frames == (0, 5, 10)
    assert all(type(start) is int for start in catalog.fragments[0].start_frames)


def test_fragment_catalog_rejects_duplicate_episode_starts():
    source = _source()
    with pytest.raises(ValueError, match="strictly increasing"):
        rolling_fragment_plan.build_fragment_catalog(
            (source,),
            {(0,): {0: (0,), 1: (0,)}},
            {(0,): (0, 0)},
        )


def test_fragment_catalog_rejects_duplicate_transition_starts_within_episode():
    with pytest.raises(ValueError, match="sorted and unique"):
        rolling_fragment_plan.build_fragment_catalog(
            (_source(),),
            {(0,): {0: (0, 1, 1, 2)}},
            {(0,): (0,)},
        )


def test_fragment_catalog_rejects_a_start_routed_to_the_wrong_episode():
    with pytest.raises(ValueError, match="next episode start"):
        rolling_fragment_plan.build_fragment_catalog(
            (_source(),),
            {(0,): {0: (0, 10), 1: ()}},
            {(0,): (0, 10)},
        )


def test_catalog_validation_rejects_transition_repeated_across_fragments():
    source = _source()
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (source,),
        {(0,): {0: (0, 5, 100, 105)}},
        {(0,): (0,)},
        max_gap_frames=20,
    )
    first, second = catalog.fragments
    changed_starts = (5, *second.start_frames)
    changed_second = dataclasses.replace(second, start_frames=changed_starts)
    changed_second = dataclasses.replace(
        changed_second,
        fragment_id=rolling_fragment_plan.fragment_identity(
            source=source,
            episode_position=changed_second.episode_position,
            episode_start_frame=changed_second.episode_start_frame,
            start_frames=changed_second.start_frames,
            payload_objects=changed_second.payload_objects,
            observation_source=changed_second.observation_source,
        ),
    )
    changed_fragments = (first, changed_second)
    changed_catalog = dataclasses.replace(
        catalog,
        fragments=changed_fragments,
        total_transitions=sum(fragment.num_transitions for fragment in changed_fragments),
        catalog_id=rolling_fragment_plan._catalog_content_hash(catalog.sources, changed_fragments),
    )

    with pytest.raises(ValueError, match="repeats transitions"):
        rolling_fragment_plan._validate_catalog(changed_catalog, verify_content_hash=True)


def test_fragment_schema_rejects_non_integer_numeric_fields():
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: (0,)}},
        {(0,): (0,)},
    )

    with pytest.raises(ValueError, match="integers"):
        dataclasses.replace(catalog.fragments[0], start_frames=(0.0,))


def test_fragment_source_requires_exact_string_and_sha256_fields():
    with pytest.raises(ValueError, match="repo_id"):
        dataclasses.replace(_source(), repo_id=7)
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        dataclasses.replace(_source(), source_fingerprint="ABC")


def test_catalog_and_plan_reject_numeric_string_fields():
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: (0,)}},
        {(0,): (0,)},
    )
    with pytest.raises(ValueError, match="Fragment ID"):
        dataclasses.replace(catalog.fragments[0], fragment_id=7)
    with pytest.raises(ValueError, match="repo_id"):
        dataclasses.replace(catalog.fragments[0], repo_id=7)
    with pytest.raises(ValueError, match="catalog ID"):
        rolling_fragment_plan._validate_catalog(
            dataclasses.replace(catalog, catalog_id=7),
            verify_content_hash=True,
        )

    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=0)
    with pytest.raises(ValueError, match="epoch-plan ID"):
        rolling_fragment_plan._validate_epoch_plan(dataclasses.replace(plan, plan_id=7))
    with pytest.raises(ValueError, match="catalog ID"):
        rolling_fragment_plan._validate_epoch_plan(dataclasses.replace(plan, catalog_id=7))
    invalid_host = dataclasses.replace(plan.hosts[0], fragment_ids=(7,))
    with pytest.raises(ValueError, match="invalid fragment IDs"):
        rolling_fragment_plan._validate_epoch_plan(dataclasses.replace(plan, hosts=(invalid_host,)))


def test_epoch_plan_rejects_empty_catalog():
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: ()}},
        {(0,): (0,)},
    )

    with pytest.raises(ValueError, match="no fragments"):
        rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=0, epoch=0)


def test_catalog_rejects_pre_observation_source_schema(tmp_path):
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: (0,)}},
        {(0,): (0,)},
    )
    with pytest.raises(ValueError, match="Unsupported fragment catalog version 4"):
        rolling_fragment_plan._validate_catalog(dataclasses.replace(catalog, version=4), verify_content_hash=True)

    # The loader rejects the old version before parsing the rest of the payload.
    path = tmp_path / "catalog.json"
    path.write_text('{"version":4}')
    with pytest.raises(ValueError, match="Unsupported fragment catalog version 4"):
        rolling_fragment_plan.load_catalog(path)


def test_observation_source_requires_pinned_payload_objects():
    parquet = _object("data.parquet")
    video = _object("video.mp4")
    observation = rolling_fragment_plan.ObservationFrameSource(
        view_key="observation",
        video_object=video,
        parquet_object=parquet,
        episode_field_index=0,
        from_timestamp=0.0,
        episode_length=None,
    )

    with pytest.raises(ValueError, match="include the observation video"):
        _BUILD_FRAGMENT_CATALOG(
            (_source(),),
            {(0,): {0: (0,)}},
            {(0,): (0,)},
            observation_by_source_episode={(0,): {0: observation}},
            payload_objects_by_source_episode={(0,): {0: (parquet,)}},
        )


def _per_camera_observation(
    parquet: gcs_download.GcsObjectRef, cameras: tuple[gcs_download.GcsObjectRef, ...]
) -> rolling_fragment_plan.ObservationFrameSource:
    return rolling_fragment_plan.ObservationFrameSource(
        view_key="observation_video",
        video_object=cameras[0],
        parquet_object=parquet,
        episode_field_index=0,
        from_timestamp=0.0,
        episode_length=None,
        additional_camera_video_objects=cameras[1:],
        additional_camera_from_timestamps=tuple(float(camera) for camera in range(1, len(cameras))),
    )


def _per_camera_catalog(source: rolling_fragment_plan.FragmentSource) -> rolling_fragment_plan.FragmentCatalog:
    parquet = _object("data.parquet")
    cameras = tuple(_object(f"videos/observation.images.{camera}/episode_0.mp4") for camera in ("top", "left", "right"))
    return _BUILD_FRAGMENT_CATALOG(
        (source,),
        {(0,): {0: (0, 5)}},
        {(0,): (0,)},
        observation_by_source_episode={(0,): {0: _per_camera_observation(parquet, cameras)}},
        payload_objects_by_source_episode={(0,): {0: (parquet, *cameras)}},
    )


def test_per_camera_observation_source_locates_the_episode_in_every_camera_video():
    cameras = tuple(_object(f"videos/observation.images.{camera}/file-000.mp4") for camera in ("top", "left", "right"))
    observation = _per_camera_observation(_object("data.parquet"), cameras)

    assert observation.video_from_timestamps == (0.0, 1.0, 2.0)
    with pytest.raises(ValueError, match="must be rebuilt"):
        dataclasses.replace(observation, additional_camera_from_timestamps=())
    with pytest.raises(ValueError, match="non-negative"):
        dataclasses.replace(observation, additional_camera_from_timestamps=(1.0, -2.0))


def test_per_camera_start_times_survive_a_catalog_round_trip(tmp_path):
    catalog = _per_camera_catalog(_source())
    path = tmp_path / "catalog.json"
    rolling_fragment_plan.write_catalog(catalog, path)
    # Without the binary cache the catalog is parsed from its JSON.
    rolling_fragment_plan._binary_cache_path(path).unlink()

    restored = rolling_fragment_plan.load_catalog(path)

    assert restored.fragments[0].observation_source.video_from_timestamps == (0.0, 1.0, 2.0)
    assert restored == catalog


def test_observation_sources_pickled_before_per_camera_support_load_as_composites():
    observation = _per_camera_observation(_object("data.parquet"), (_object("composite.mp4"),))
    legacy_state = {
        key: value for key, value in observation.__dict__.items() if key != "additional_camera_video_objects"
    }
    legacy = object.__new__(rolling_fragment_plan.ObservationFrameSource)
    legacy.__dict__.update(legacy_state)

    restored = pickle.loads(pickle.dumps(legacy))

    assert restored.video_objects == (_object("composite.mp4"),)
    assert restored == observation


def test_fragment_source_requires_canonical_parquet_columns():
    with pytest.raises(ValueError, match="non-empty, sorted, and unique"):
        dataclasses.replace(_source(), parquet_columns=())
    with pytest.raises(ValueError, match="non-empty, sorted, and unique"):
        dataclasses.replace(_source(), parquet_columns=("timestamp", "action"))
    with pytest.raises(ValueError, match="non-empty, sorted, and unique"):
        dataclasses.replace(_source(), parquet_columns=("action", "action"))


def test_observation_source_rejects_boolean_timestamps():
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: (0,)}},
        {(0,): (0,)},
    )
    observation = catalog.fragments[0].observation_source

    with pytest.raises(ValueError, match="from_timestamp must be finite"):
        dataclasses.replace(observation, from_timestamp=True)


def test_start_frames_by_source_recovers_exact_catalog_eligibility():
    sources = (_source((0,)), _source((1,)))
    catalog = rolling_fragment_plan.build_fragment_catalog(
        sources,
        {
            (0,): {0: (0, 5, 10)},
            (1,): {0: (), 1: (100, 105)},
        },
        {(0,): (0,), (1,): (0, 100)},
        max_transitions_per_fragment=2,
    )

    assert rolling_fragment_plan.start_frames_by_source(catalog) == {
        (0,): (0, 5, 10),
        (1,): (100, 105),
    }


def _upsampled_catalog(*, num_extra_copies=2):
    return rolling_fragment_plan.build_fragment_catalog(
        (_source((0,)), _source((1,))),
        {(0,): {0: tuple(range(0, 100, 5)), 1: tuple(range(100, 150, 5))}, (1,): {0: tuple(range(0, 50, 5))}},
        {(0,): (0, 100), (1,): (0,)},
        max_transitions_per_fragment=4,
        extra_copy_starts_by_source_episode={(0,): {0: np.asarray([20, 25, 30, 35, 40]), 1: np.asarray([145])}},
        num_extra_copies=num_extra_copies,
    )


def test_upsampled_starts_get_extra_fragment_copies_and_leave_base_fragments_unchanged():
    upsampled = _upsampled_catalog()
    plain = rolling_fragment_plan.build_fragment_catalog(
        (_source((0,)), _source((1,))),
        {(0,): {0: tuple(range(0, 100, 5)), 1: tuple(range(100, 150, 5))}, (1,): {0: tuple(range(0, 50, 5))}},
        {(0,): (0, 100), (1,): (0,)},
        max_transitions_per_fragment=4,
    )

    base = tuple(fragment for fragment in upsampled.fragments if fragment.copy_index == 0)
    assert base == plain.fragments
    copies = [fragment for fragment in upsampled.fragments if fragment.copy_index]
    for copy_index in (1, 2):
        copy_starts = [
            (fragment.episode_position, fragment.start_frames)
            for fragment in copies
            if fragment.copy_index == copy_index
        ]
        assert copy_starts == [(0, (20, 25, 30, 35)), (0, (40,)), (1, (145,))]
    assert len({fragment.fragment_id for fragment in upsampled.fragments}) == len(upsampled.fragments)
    assert upsampled.total_transitions == plain.total_transitions + 2 * 6
    assert rolling_fragment_plan.start_frames_by_source(upsampled) == rolling_fragment_plan.start_frames_by_source(
        plain
    )


def test_upsampled_catalog_round_trips_and_plans_every_copy(tmp_path):
    catalog = _upsampled_catalog()
    path = tmp_path / "catalog.json"
    rolling_fragment_plan.write_catalog(catalog, path)
    assert rolling_fragment_plan.load_catalog(path) == catalog
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=3, seed=1, epoch=0)
    assigned = sorted(fragment_id for host in plan.hosts for fragment_id in host.fragment_ids)
    assert assigned == sorted(fragment.fragment_id for fragment in catalog.fragments)
    assert sum(host.num_transitions for host in plan.hosts) == catalog.total_transitions


def test_upsampling_by_copy_index_matches_the_single_set_form_when_every_copy_is_the_same():
    single = _upsampled_catalog(num_extra_copies=2)
    copy_starts = {(0,): {0: np.asarray([20, 25, 30, 35, 40]), 1: np.asarray([145])}}
    by_copy_index = rolling_fragment_plan.build_fragment_catalog(
        (_source((0,)), _source((1,))),
        {(0,): {0: tuple(range(0, 100, 5)), 1: tuple(range(100, 150, 5))}, (1,): {0: tuple(range(0, 50, 5))}},
        {(0,): (0, 100), (1,): (0,)},
        max_transitions_per_fragment=4,
        extra_copy_starts_by_copy_index=[copy_starts, copy_starts],
    )

    assert by_copy_index == single


def test_upsampling_by_copy_index_draws_each_start_as_often_as_its_copy_indices_say():
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: tuple(range(0, 100, 5))}},
        {(0,): (0,)},
        max_transitions_per_fragment=4,
        extra_copy_starts_by_copy_index=[{(0,): {0: (20, 25, 30)}}, {(0,): {0: (25,)}}, {(0,): {}}],
    )

    starts_by_copy_index: dict[int, list[int]] = {}
    for fragment in catalog.fragments:
        starts_by_copy_index.setdefault(fragment.copy_index, []).extend(fragment.start_frames)
    assert sorted(starts_by_copy_index) == [0, 1, 2]
    assert sorted(starts_by_copy_index[1]) == [20, 25, 30]
    assert starts_by_copy_index[2] == [25]
    assert catalog.total_transitions == 20 + 3 + 1


def test_upsampling_by_copy_index_rejects_the_single_set_form_alongside_it():
    with pytest.raises(ValueError, match="either"):
        rolling_fragment_plan.build_fragment_catalog(
            (_source(),),
            {(0,): {0: (0, 5)}},
            {(0,): (0,)},
            extra_copy_starts_by_source_episode={(0,): {0: (5,)}},
            num_extra_copies=1,
            extra_copy_starts_by_copy_index=[{(0,): {0: (5,)}}],
        )


def test_upsampling_rejects_starts_that_are_not_eligible():
    with pytest.raises(ValueError, match="not eligible"):
        rolling_fragment_plan.build_fragment_catalog(
            (_source(),),
            {(0,): {0: (0, 5, 10)}},
            {(0,): (0,)},
            extra_copy_starts_by_source_episode={(0,): {0: (5, 15)}},
            num_extra_copies=1,
        )


def test_upsampling_requires_starts_and_copies_together():
    with pytest.raises(ValueError, match="together"):
        rolling_fragment_plan.build_fragment_catalog(
            (_source(),), {(0,): {0: (0, 5)}}, {(0,): (0,)}, extra_copy_starts_by_source_episode={(0,): {0: (5,)}}
        )


def test_catalog_validation_rejects_a_start_repeated_within_one_copy():
    catalog = _upsampled_catalog(num_extra_copies=1)
    copy = next(fragment for fragment in catalog.fragments if fragment.copy_index == 1)
    repeated_starts = copy.start_frames[1:2]
    repeated = dataclasses.replace(
        copy,
        start_frames=repeated_starts,
        fragment_id=rolling_fragment_plan.fragment_identity(
            source=catalog.sources[0],
            episode_position=copy.episode_position,
            episode_start_frame=copy.episode_start_frame,
            start_frames=repeated_starts,
            payload_objects=copy.payload_objects,
            observation_source=copy.observation_source,
            copy_index=1,
        ),
    )
    with pytest.raises(ValueError, match="repeats transitions"):
        rolling_fragment_plan.create_fragment_catalog(catalog.sources, (*catalog.fragments, repeated))


def test_epoch_plan_is_deterministic_and_exact():
    sources = (_source((0,)), _source((1,)))
    starts = {
        (0,): {0: tuple(range(0, 100, 5))},
        (1,): {0: tuple(range(0, 200, 5))},
    }
    episode_starts = {(0,): (0,), (1,): (0,)}
    catalog = rolling_fragment_plan.build_fragment_catalog(
        sources,
        starts,
        episode_starts,
        max_transitions_per_fragment=4,
    )

    first = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=4, seed=7, epoch=3)
    second = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=4, seed=7, epoch=3)
    changed = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=4, seed=7, epoch=4)

    assert first == second
    assert first.plan_id != changed.plan_id
    assigned = [fragment_id for host in first.hosts for fragment_id in host.fragment_ids]
    assert sorted(assigned) == sorted(fragment.fragment_id for fragment in catalog.fragments)
    assert sum(host.num_transitions for host in first.hosts) == catalog.total_transitions
    assert max(host.num_transitions for host in first.hosts) - min(host.num_transitions for host in first.hosts) <= 4


def test_catalog_identity_covers_empty_source_contracts():
    first_sources = (_source((0,)), _source((1,)))
    starts = {(0,): {0: (0,)}, (1,): {0: ()}}
    episode_starts = {(0,): (0,), (1,): (0,)}
    first = rolling_fragment_plan.build_fragment_catalog(first_sources, starts, episode_starts)
    changed_sources = (
        first_sources[0],
        dataclasses.replace(first_sources[1], parquet_columns=("action", "episode_index", "frame_index")),
    )
    changed = rolling_fragment_plan.build_fragment_catalog(changed_sources, starts, episode_starts)
    changed_fingerprint_sources = (
        first_sources[0],
        dataclasses.replace(first_sources[1], source_fingerprint="1" * 64),
    )
    changed_fingerprint = rolling_fragment_plan.build_fragment_catalog(
        changed_fingerprint_sources, starts, episode_starts
    )

    assert first.catalog_id != changed.catalog_id
    assert first.catalog_id != changed_fingerprint.catalog_id
    assert rolling_fragment_plan.source_by_id(first)[(1,)] == first_sources[1]


def test_synchronized_host_length_rounds_down_to_whole_real_batches():
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source((0,)),),
        {(0,): {0: tuple(range(0, 125, 5))}},
        {(0,): (0,)},
        max_transitions_per_fragment=6,
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=3, seed=1, epoch=0)
    samples = rolling_fragment_plan.samples_per_host(plan, local_batch_size=4)
    minimum_transitions = min(host.num_transitions for host in plan.hosts)

    assert samples % 4 == 0
    assert samples <= minimum_transitions
    assert minimum_transitions - samples < 4
    assert rolling_fragment_plan.steps_per_epoch(plan, local_batch_size=4) == samples // 4


def test_host_runtime_bundles_prejoin_only_assigned_fragments_and_round_trip(tmp_path):
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source((0,)), _source((1,))),
        {
            (0,): {0: tuple(range(0, 100, 5))},
            (1,): {0: tuple(range(0, 200, 5))},
        },
        {(0,): (0,), (1,): (0,)},
        max_transitions_per_fragment=4,
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=4, seed=7, epoch=3)
    build_progress = []
    bundles = rolling_fragment_plan.build_host_runtime_bundles(
        catalog,
        plan,
        progress_callback=lambda completed, total: build_progress.append((completed, total)),
    )

    assert len(bundles) == 4
    assert build_progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert sum(len(bundle.fragments) for bundle in bundles) == len(catalog.fragments)
    for process_index, bundle in enumerate(bundles):
        assert bundle.process_index == process_index
        assert bundle.catalog_id == catalog.catalog_id
        assert bundle.plan_id == plan.plan_id
        assert bundle.catalog_total_transitions == catalog.total_transitions
        assert bundle.host_plan == plan.hosts[process_index]
        assert bundle.runtime_catalog().total_transitions == plan.hosts[process_index].num_transitions
        assert tuple(fragment.fragment_id for fragment in bundle.fragments) == plan.hosts[process_index].fragment_ids

    directory = tmp_path / "host-runtime"
    write_progress = []
    written_bundles = rolling_fragment_plan.write_host_runtime_bundles(
        bundles,
        directory,
        progress_callback=lambda completed, total: write_progress.append((completed, total)),
    )
    assert write_progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert [written.path for written in written_bundles] == [
        directory / f"process-{process_index:05d}.pickle" for process_index in range(4)
    ]
    assert [written.size_bytes for written in written_bundles] == [
        len(written.path.read_bytes()) for written in written_bundles
    ]
    assert [
        rolling_fragment_plan.load_host_runtime_bundle(directory, process_index=process_index)
        for process_index in range(4)
    ] == list(bundles)


def test_host_runtime_bundle_load_rejects_corrupt_payload(tmp_path):
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: (0, 5, 10)}},
        {(0,): (0,)},
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0)
    directory = tmp_path / "host-runtime"
    rolling_fragment_plan.write_host_runtime_bundles(
        rolling_fragment_plan.build_host_runtime_bundles(catalog, plan),
        directory,
    )
    path = directory / "process-00000.pickle"
    path.write_bytes(path.read_bytes()[:-1])

    with pytest.raises(ValueError, match="checksum mismatch"):
        rolling_fragment_plan.load_host_runtime_bundle(directory, process_index=0)


def test_catalog_and_epoch_plan_load_from_binary_cache(tmp_path, monkeypatch):
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: (0, 5, 10)}},
        {(0,): (0,)},
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0)
    catalog_path = tmp_path / "catalog.json"
    plan_path = tmp_path / "plan.json"
    rolling_fragment_plan.write_catalog(catalog, catalog_path)
    rolling_fragment_plan.write_epoch_plan(plan, plan_path)
    monkeypatch.setattr(
        rolling_fragment_plan,
        "_load_under_binary_cache_lock",
        lambda *_args, **_kwargs: pytest.fail("current binary caches should load without the population lock"),
    )
    monkeypatch.setattr(
        rolling_fragment_plan.json,
        "loads",
        lambda _payload: pytest.fail("JSON should not be parsed when the binary cache is current"),
    )

    assert rolling_fragment_plan.load_catalog(catalog_path) == catalog
    assert rolling_fragment_plan.load_epoch_plan(plan_path) == plan


def test_catalog_load_rebuilds_binary_cache_with_stale_python_paths(tmp_path, monkeypatch):
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: (0, 5, 10)}},
        {(0,): (0,)},
    )
    catalog_path = tmp_path / "catalog.json"
    rolling_fragment_plan.write_catalog(catalog, catalog_path)
    real_load = rolling_fragment_plan.pickle.load
    calls = 0

    def load_with_stale_path(file):
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise ModuleNotFoundError("optimist.training.rolling_fragment_plan")
        return real_load(file)

    monkeypatch.setattr(rolling_fragment_plan.pickle, "load", load_with_stale_path)

    assert rolling_fragment_plan.load_catalog(catalog_path) == catalog
    assert rolling_fragment_plan.load_catalog(catalog_path) == catalog


def test_catalog_aware_epoch_validation_rejects_tampered_host_totals():
    catalog = rolling_fragment_plan.build_fragment_catalog(
        (_source(),),
        {(0,): {0: (0, 5, 10)}},
        {(0,): (0,)},
    )
    plan = rolling_fragment_plan.build_epoch_plan(catalog, num_hosts=1, seed=1, epoch=0)
    tampered_host = dataclasses.replace(plan.hosts[0], num_transitions=plan.hosts[0].num_transitions - 1)
    payload = {
        "version": plan.version,
        "catalog_id": plan.catalog_id,
        "epoch": plan.epoch,
        "seed": plan.seed,
        "hosts": [dataclasses.asdict(tampered_host)],
    }
    tampered = dataclasses.replace(
        plan,
        hosts=(tampered_host,),
        plan_id=rolling_fragment_plan._content_hash(payload),
    )

    with pytest.raises(ValueError, match="totals do not match"):
        rolling_fragment_plan.validate_epoch_plan_for_catalog(catalog, tampered)


def _sequential_start_groups(starts, *, max_transitions, max_gap_frames):
    """The one-start-at-a-time grouping that `_fragment_start_groups` vectorizes."""
    groups, current_group, previous_start = [], [], None
    for start in map(int, starts):
        if current_group and (len(current_group) == max_transitions or start - previous_start > max_gap_frames):
            groups.append(tuple(current_group))
            current_group = []
        current_group.append(start)
        previous_start = start
    if current_group:
        groups.append(tuple(current_group))
    return tuple(groups)


@pytest.mark.parametrize("max_transitions", [1, 7, 256])
@pytest.mark.parametrize("max_gap_frames", [1, 50])
def test_start_groups_match_sequential_grouping(max_transitions, max_gap_frames):
    steps = np.random.default_rng(0).choice([1, 5, 10, 51, 400], size=3_000, p=[0.4, 0.3, 0.2, 0.05, 0.05])
    starts = np.cumsum(steps).astype(np.uint64)
    expected = _sequential_start_groups(starts, max_transitions=max_transitions, max_gap_frames=max_gap_frames)

    for given in (starts, starts.tolist()):
        groups = rolling_fragment_plan._fragment_start_groups(
            given, max_transitions=max_transitions, max_gap_frames=max_gap_frames
        )
        assert groups == expected
        assert {type(start) for group in groups for start in group} == {int}


@pytest.mark.parametrize(
    ("starts", "message"),
    [
        ((5, 5), "sorted and unique"),
        ((7, 3), "sorted and unique"),
        (np.array([7, 3], dtype=np.uint64), "sorted and unique"),
        ((-1, 3), "non-negative integers"),
        (np.array([-1, 3]), "non-negative integers"),
        ((True, 3), "non-negative integers"),
        ((1.0, 2.0), "non-negative integers"),
        (np.array([0.5, 1.5]), "non-negative integers"),
    ],
)
def test_start_groups_reject_invalid_starts(starts, message):
    with pytest.raises(ValueError, match=message):
        rolling_fragment_plan._fragment_start_groups(starts, max_transitions=4, max_gap_frames=50)


def _asdict_object_payload(object_ref):
    return dataclasses.asdict(object_ref)


def _asdict_observation_payload(source):
    payload = {
        "view_key": source.view_key,
        "video_object": _asdict_object_payload(source.video_object),
        "parquet_object": _asdict_object_payload(source.parquet_object),
        "episode_field_index": source.episode_field_index,
        "from_timestamp": source.from_timestamp,
        "episode_length": source.episode_length,
    }
    if source.additional_camera_video_objects:
        payload["additional_camera_video_objects"] = [
            _asdict_object_payload(object_ref) for object_ref in source.additional_camera_video_objects
        ]
        payload["additional_camera_from_timestamps"] = list(source.additional_camera_from_timestamps)
    return payload


def _asdict_source_payload(source):
    return {
        **dataclasses.asdict(source),
        "source_id": list(source.source_id),
        "parquet_columns": list(source.parquet_columns),
    }


def _asdict_fragment_payload(fragment):
    fields = dataclasses.asdict(fragment)
    if not fields["copy_index"]:
        del fields["copy_index"]
    return {
        **fields,
        "source_id": list(fragment.source_id),
        "payload_objects": [_asdict_object_payload(object_ref) for object_ref in fragment.payload_objects],
        "observation_source": _asdict_observation_payload(fragment.observation_source),
    }


def _reference_json(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _reference_hash(payload):
    return hashlib.sha256(_reference_json(payload).encode()).hexdigest()


def _mixed_catalog():
    """Composite and per-camera sources, each with episodes split into several fragments."""
    composite_source, per_camera_source = _source((0,)), _source((1,))
    payload_objects = {
        source_id: {
            episode: (
                _object(f"{source_id[0]}/data/{episode}.parquet"),
                *(_object(f"{source_id[0]}/videos/{camera}/{episode}.mp4") for camera in ("top", "left", "right")),
            )
            for episode in (0, 1)
        }
        for source_id in ((0,), (1,))
    }
    observations = {
        (0,): {
            episode: rolling_fragment_plan.ObservationFrameSource(
                view_key="observation_video",
                video_object=objects[1],
                parquet_object=objects[0],
                episode_field_index=episode,
                from_timestamp=0.5 * episode,
                episode_length=100,
            )
            for episode, objects in payload_objects[(0,)].items()
        },
        (1,): {
            episode: _per_camera_observation(objects[0], objects[1:])
            for episode, objects in payload_objects[(1,)].items()
        },
    }
    return _BUILD_FRAGMENT_CATALOG(
        (composite_source, per_camera_source),
        {(0,): {0: tuple(range(0, 40, 5)), 1: tuple(range(100, 125, 5))}, (1,): {0: (0, 1, 2, 90), 1: (200, 201)}},
        {(0,): (0, 100), (1,): (0, 200)},
        observation_by_source_episode=observations,
        payload_objects_by_source_episode=payload_objects,
        max_transitions_per_fragment=3,
    )


def test_catalog_identities_match_the_dataclass_serialization():
    catalog = _mixed_catalog()
    sources = rolling_fragment_plan.source_by_id(catalog)
    assert len(catalog.fragments) > len({(f.source_id, f.episode_position) for f in catalog.fragments})

    for fragment in catalog.fragments:
        identity_payload = {
            "version": catalog.version,
            "source": _asdict_source_payload(sources[fragment.source_id]),
            "episode_position": fragment.episode_position,
            "episode_start_frame": fragment.episode_start_frame,
            "start_frames": list(fragment.start_frames),
            "payload_objects": [_asdict_object_payload(object_ref) for object_ref in fragment.payload_objects],
            "observation_source": _asdict_observation_payload(fragment.observation_source),
        }
        assert fragment.fragment_id == _reference_hash(identity_payload)
    assert catalog.catalog_id == _reference_hash(
        {
            "version": catalog.version,
            "sources": [_asdict_source_payload(source) for source in catalog.sources],
            "fragments": [_asdict_fragment_payload(fragment) for fragment in catalog.fragments],
        }
    )


def test_written_catalog_matches_the_dataclass_serialization(tmp_path):
    catalog = _mixed_catalog()
    path = tmp_path / "catalog.json"
    rolling_fragment_plan.write_catalog(catalog, path)

    assert path.read_text() == _reference_json(
        {
            "catalog_id": catalog.catalog_id,
            "total_transitions": catalog.total_transitions,
            "sources": [_asdict_source_payload(source) for source in catalog.sources],
            "version": catalog.version,
            "fragments": [_asdict_fragment_payload(fragment) for fragment in catalog.fragments],
        }
    )
    assert rolling_fragment_plan.load_catalog(path) == catalog


def test_atomic_writer_publishes_nothing_when_the_write_fails(tmp_path):
    def interrupted_write():
        with rolling_fragment_plan._atomic_writer(tmp_path / "artifact.json") as file:
            file.write(b"partial")
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        interrupted_write()

    assert list(tmp_path.iterdir()) == []


# =============================================================================
# Composing a catalog from catalogs of disjoint sources
# =============================================================================


def _catalog_over(*source_indexes, num_episodes=8):
    """The catalog of sources `(i,)`, each with `num_episodes` episodes of 100 frames and one fragment per episode."""
    sources = tuple(_source((index,)) for index in source_indexes)
    starts = {
        (index,): {position: tuple(range(100 * position, 100 * position + 20, 5)) for position in range(num_episodes)}
        for index in source_indexes
    }
    episode_starts = {(index,): tuple(100 * position for position in range(num_episodes)) for index in source_indexes}
    return rolling_fragment_plan.build_fragment_catalog(sources, starts, episode_starts, max_transitions_per_fragment=4)


def _composed(base, added):
    return rolling_fragment_plan.create_fragment_catalog(
        sorted((*base.sources, *added.sources), key=lambda source: source.source_id),
        (*base.fragments, *added.fragments),
    )


@pytest.mark.parametrize(("base_sources", "added_source"), [((0, 1), 2), ((1, 2), 0)])
def test_composing_catalogs_of_disjoint_sources_equals_building_them_at_once(base_sources, added_source):
    base = _catalog_over(*base_sources)
    added = _catalog_over(added_source)

    composed = _composed(base, added)

    assert composed == _catalog_over(0, 1, 2)
    assert composed.catalog_id != base.catalog_id
    composed_fragments = rolling_fragment_plan.fragment_by_id(composed)
    assert all(composed_fragments[fragment.fragment_id] == fragment for fragment in base.fragments)
    assert composed.total_transitions == base.total_transitions + added.total_transitions


def test_a_composed_catalog_plans_twenty_hosts_and_round_trips_through_its_file(tmp_path):
    composed = _composed(_catalog_over(0, 1), _catalog_over(2))

    plan = rolling_fragment_plan.build_epoch_plan(composed, num_hosts=20, seed=0, epoch=0)
    rolling_fragment_plan.validate_epoch_plan_for_catalog(composed, plan)
    bundles = rolling_fragment_plan.build_host_runtime_bundles(composed, plan)
    for bundle in bundles:
        rolling_fragment_plan.validate_host_runtime_bundle(bundle)
    rolling_fragment_plan.write_catalog(composed, tmp_path / "catalog.json")

    assert sum(bundle.local_total_transitions for bundle in bundles) == composed.total_transitions
    assert rolling_fragment_plan.load_catalog(tmp_path / "catalog.json") == composed


def test_composing_catalogs_that_share_a_source_is_rejected():
    base = _catalog_over(0, 1)

    with pytest.raises(ValueError, match="repeats a source ID"):
        _composed(base, _catalog_over(1))
