import importlib.util
import pathlib
import sys
import types

import numpy as np
import pytest

_SCRIPT_PATH = pathlib.Path(__file__).with_name("compute_shard_eligibility.py")
_SPEC = importlib.util.spec_from_file_location("_compute_shard_eligibility", _SCRIPT_PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _patch_source_fingerprinting(monkeypatch):
    def fingerprint(client, source):
        assert client is None
        return "a" * 64

    monkeypatch.setattr(
        _MODULE._dataset_shard_inventory,
        "eligibility_source_fingerprint",
        fingerprint,
    )


def test_per_episode_starts_include_episodes_without_retained_frames():
    dataset = types.SimpleNamespace(
        global_index=np.array([[0, 0], [1, 4], [0, 2], [0, 6], [0, 9]], dtype=np.int64),
        episode_boundaries=[np.array([[0, 3], [3, 6], [6, 10]], dtype=np.int64)],
    )

    starts = _MODULE._per_episode_starts_from_global_index(dataset, 0)

    np.testing.assert_array_equal(starts[0], [0, 2])
    np.testing.assert_array_equal(starts[1], [])
    np.testing.assert_array_equal(starts[2], [6, 9])
    assert starts[0].base is starts[2].base


def test_per_episode_starts_reject_unsorted_global_frames():
    dataset = types.SimpleNamespace(
        global_index=np.array([[0, 2], [0, 0]], dtype=np.int64),
        episode_boundaries=[np.array([[0, 3]], dtype=np.int64)],
    )

    with pytest.raises(ValueError, match="must be sorted"):
        _MODULE._per_episode_starts_from_global_index(dataset, 0)


@pytest.mark.parametrize("frame_index", [-1, 10])
def test_per_episode_starts_reject_frames_outside_episode_boundaries(frame_index):
    dataset = types.SimpleNamespace(
        global_index=np.array([[0, frame_index]], dtype=np.int64),
        episode_boundaries=[np.array([[0, 10]], dtype=np.int64)],
    )

    with pytest.raises(ValueError, match="outside its episode boundaries"):
        _MODULE._per_episode_starts_from_global_index(dataset, 0)


def test_repo_sharding_preserves_original_repeated_repo_source_id(monkeypatch, tmp_path):
    specs = tuple(
        _MODULE._lerobot_rl_dataset.LeRobotDatasetSpec(
            name=f"repo_{spec_index}",
            repo_id="org/repeated",
            weight=0.5,
            root=f"gs://bucket/repo_{spec_index}",
            keep_episode_indices=(spec_index,),
        )
        for spec_index in range(2)
    )
    data_config = _MODULE._config.DataConfig(
        lerobot_dataset_class="robocoin",
        lerobot_datasets=specs,
    )
    train_config = types.SimpleNamespace(
        data=types.SimpleNamespace(create=lambda *args, **kwargs: data_config),
        assets_dirs=(),
        model=types.SimpleNamespace(action_horizon=1),
        policy=None,
    )
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: train_config)
    _patch_source_fingerprinting(monkeypatch)

    def create_dataset(load_config, *args, **kwargs):
        assert tuple(spec.root for spec in load_config.lerobot_datasets) == ("gs://bucket/repo_1",)
        return types.SimpleNamespace(
            dataset_specs=load_config.lerobot_datasets,
            global_index=np.array([[0, 0]], dtype=np.int64),
            episode_boundaries=[np.array([[0, 1]], dtype=np.int64)],
        )

    monkeypatch.setattr(_MODULE._lerobot_loader, "create_lerobot_rl_dataset", create_dataset)
    written = []
    monkeypatch.setattr(
        _MODULE._shard_eligibility,
        "write_sidecar",
        lambda root, source_id, repo_id, starts, ranges, *, source_fingerprint: written.append(
            (source_id, repo_id, starts, ranges, source_fingerprint)
        ),
    )

    _MODULE.main(
        "config",
        prefix=str(tmp_path),
        repo_shard_index=1,
        num_repo_shards=2,
    )

    assert len(written) == 1
    source_id, repo_id, starts, ranges, source_fingerprint = written[0]
    assert source_id == (1,)
    assert repo_id == "org/repeated"
    np.testing.assert_array_equal(starts[0], [0])
    assert ranges == ((0, 1),)
    assert source_fingerprint == "a" * 64


def test_repeated_repo_occurrence_reordering_is_rejected(monkeypatch, tmp_path):
    specs = tuple(
        _MODULE._lerobot_rl_dataset.LeRobotDatasetSpec(
            name=f"repo_{spec_index}",
            repo_id="org/repeated",
            weight=0.5,
            root=f"gs://bucket/repo_{spec_index}",
            keep_episode_indices=(spec_index,),
        )
        for spec_index in range(2)
    )
    data_config = _MODULE._config.DataConfig(
        lerobot_dataset_class="robocoin",
        lerobot_datasets=specs,
    )
    train_config = types.SimpleNamespace(
        data=types.SimpleNamespace(create=lambda *args, **kwargs: data_config),
        assets_dirs=(),
        model=types.SimpleNamespace(action_horizon=1),
        policy=None,
    )
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: train_config)
    _patch_source_fingerprinting(monkeypatch)
    monkeypatch.setattr(
        _MODULE._lerobot_loader,
        "create_lerobot_rl_dataset",
        lambda *args, **kwargs: types.SimpleNamespace(
            dataset_specs=list(reversed(specs)),
            global_index=np.array([[0, 0], [1, 0]], dtype=np.int64),
            episode_boundaries=[np.array([[0, 1]], dtype=np.int64)] * 2,
        ),
    )

    with pytest.raises(ValueError, match="occurrence identity"):
        _MODULE.main("config", prefix=str(tmp_path))


def test_joint_config_writes_full_source_paths(monkeypatch, tmp_path):
    sub_configs = tuple(
        _MODULE._config.DataConfig(
            lerobot_dataset_class="robocoin",
            lerobot_datasets=(
                _MODULE._lerobot_rl_dataset.LeRobotDatasetSpec(
                    name=f"repo_{sub_index}",
                    repo_id="org/repeated",
                    weight=1.0,
                    root=f"gs://bucket/repo_{sub_index}",
                ),
            ),
        )
        for sub_index in range(2)
    )
    data_config = _MODULE._config.DataConfig(
        lerobot_dataset_class="joint",
        lerobot_sub_data_configs=sub_configs,
    )
    train_config = types.SimpleNamespace(
        data=types.SimpleNamespace(create=lambda *args, **kwargs: data_config),
        assets_dirs=(),
        model=types.SimpleNamespace(action_horizon=1),
        policy=None,
    )
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: train_config)
    _patch_source_fingerprinting(monkeypatch)

    def create_dataset(load_config, *args, **kwargs):
        return types.SimpleNamespace(
            dataset_specs=load_config.lerobot_datasets,
            global_index=np.array([[0, 0]], dtype=np.int64),
            episode_boundaries=[np.array([[0, 1]], dtype=np.int64)],
        )

    monkeypatch.setattr(_MODULE._lerobot_loader, "create_lerobot_rl_dataset", create_dataset)
    source_ids = []
    monkeypatch.setattr(
        _MODULE._shard_eligibility,
        "write_sidecar",
        lambda root, source_id, repo_id, starts, ranges, *, source_fingerprint: source_ids.append(source_id),
    )

    _MODULE.main("config", prefix=str(tmp_path))

    assert source_ids == [(0, 0), (1, 0)]


def _joint_train_config(num_sub_configs: int):
    sub_configs = tuple(
        _MODULE._config.DataConfig(
            lerobot_dataset_class="robocoin",
            lerobot_datasets=(
                _MODULE._lerobot_rl_dataset.LeRobotDatasetSpec(
                    name=f"repo_{sub_index}",
                    repo_id=f"org/repo_{sub_index}",
                    weight=1.0,
                    root=f"gs://bucket/repo_{sub_index}",
                ),
            ),
        )
        for sub_index in range(num_sub_configs)
    )
    data_config = _MODULE._config.DataConfig(lerobot_dataset_class="joint", lerobot_sub_data_configs=sub_configs)
    return types.SimpleNamespace(
        data=types.SimpleNamespace(create=lambda *args, **kwargs: data_config),
        assets_dirs=(),
        model=types.SimpleNamespace(action_horizon=1),
        policy=None,
    )


def test_only_sub_config_indexes_restricts_the_joint_run(monkeypatch, tmp_path):
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: _joint_train_config(3))
    _patch_source_fingerprinting(monkeypatch)

    def create_dataset(load_config, *args, **kwargs):
        return types.SimpleNamespace(
            dataset_specs=load_config.lerobot_datasets,
            global_index=np.array([[0, 0]], dtype=np.int64),
            episode_boundaries=[np.array([[0, 1]], dtype=np.int64)],
        )

    monkeypatch.setattr(_MODULE._lerobot_loader, "create_lerobot_rl_dataset", create_dataset)
    source_ids = []
    monkeypatch.setattr(
        _MODULE._shard_eligibility,
        "write_sidecar",
        lambda root, source_id, repo_id, starts, ranges, *, source_fingerprint: source_ids.append(source_id),
    )

    _MODULE.main("config", prefix=str(tmp_path), only_sub_config_indexes=(2, 0))

    # Selected sub-configs run in config order, not in the order the flag names them.
    assert source_ids == [(0, 0), (2, 0)]


def test_only_sub_config_indexes_rejects_unknown_indexes(monkeypatch, tmp_path):
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: _joint_train_config(2))
    _patch_source_fingerprinting(monkeypatch)

    with pytest.raises(ValueError, match="not among sub-config indexes"):
        _MODULE.main("config", prefix=str(tmp_path), only_sub_config_indexes=(5,))


def test_skip_existing_avoids_dataset_construction_when_sidecar_is_valid(monkeypatch, tmp_path):
    spec = _MODULE._lerobot_rl_dataset.LeRobotDatasetSpec(
        name="repo",
        repo_id="org/repo",
        weight=1.0,
        root="gs://bucket/repo",
    )
    data_config = _MODULE._config.DataConfig(
        lerobot_dataset_class="robocoin",
        lerobot_datasets=(spec,),
    )
    train_config = types.SimpleNamespace(
        data=types.SimpleNamespace(create=lambda *args, **kwargs: data_config),
        assets_dirs=(),
        model=types.SimpleNamespace(action_horizon=1),
        policy=None,
    )
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: train_config)
    _patch_source_fingerprinting(monkeypatch)
    monkeypatch.setattr(
        _MODULE._dataset_shard_inventory,
        "positional_episode_frame_ranges",
        lambda source: ((0, 1),),
    )
    read_calls = []
    monkeypatch.setattr(
        _MODULE._shard_eligibility,
        "read_sampleable_frame_indices",
        lambda data_config, source_id, repo_id, ranges, **kwargs: read_calls.append(
            (source_id, repo_id, ranges, kwargs["source_fingerprint"])
        ),
    )
    monkeypatch.setattr(
        _MODULE._lerobot_loader,
        "create_lerobot_rl_dataset",
        lambda *args, **kwargs: pytest.fail("valid sidecar should skip dataset construction"),
    )

    _MODULE.main("config", prefix=str(tmp_path), skip_existing=True)

    assert read_calls == [((0,), "org/repo", ((0, 1),), "a" * 64)]


def test_skip_existing_rebuilds_selected_group_when_one_sidecar_is_missing(monkeypatch, tmp_path):
    specs = tuple(
        _MODULE._lerobot_rl_dataset.LeRobotDatasetSpec(
            name=f"repo_{index}",
            repo_id=f"org/repo_{index}",
            weight=0.5,
            root=f"gs://bucket/repo_{index}",
        )
        for index in range(2)
    )
    data_config = _MODULE._config.DataConfig(
        lerobot_dataset_class="robocoin",
        lerobot_datasets=specs,
    )
    train_config = types.SimpleNamespace(
        data=types.SimpleNamespace(create=lambda *args, **kwargs: data_config),
        assets_dirs=(),
        model=types.SimpleNamespace(action_horizon=1),
        policy=None,
    )
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: train_config)
    _patch_source_fingerprinting(monkeypatch)
    monkeypatch.setattr(
        _MODULE._dataset_shard_inventory,
        "positional_episode_frame_ranges",
        lambda source: ((0, 1),),
    )
    read_source_ids = []

    def read_sidecar(data_config, source_id, repo_id, ranges, **kwargs):
        read_source_ids.append(source_id)
        if source_id == (1,):
            raise FileNotFoundError("missing")

    monkeypatch.setattr(_MODULE._shard_eligibility, "read_sampleable_frame_indices", read_sidecar)
    monkeypatch.setattr(
        _MODULE._lerobot_loader,
        "create_lerobot_rl_dataset",
        lambda load_config, *args, **kwargs: types.SimpleNamespace(
            dataset_specs=load_config.lerobot_datasets,
            global_index=np.array([[0, 0], [1, 0]], dtype=np.int64),
            episode_boundaries=[np.array([[0, 1]], dtype=np.int64)] * 2,
        ),
    )
    written_source_ids = []
    monkeypatch.setattr(
        _MODULE._shard_eligibility,
        "write_sidecar",
        lambda root, source_id, repo_id, starts, ranges, *, source_fingerprint: written_source_ids.append(source_id),
    )

    _MODULE.main("config", prefix=str(tmp_path), skip_existing=True)

    assert read_source_ids == [(0,), (1,)]
    assert written_source_ids == [(0,), (1,)]


def _single_repo_train_config(keep_episode_indices=None):
    data_config = _MODULE._config.DataConfig(
        lerobot_dataset_class="robocoin",
        lerobot_datasets=(
            _MODULE._lerobot_rl_dataset.LeRobotDatasetSpec(
                name="repo",
                repo_id="org/repo",
                weight=1.0,
                root="gs://bucket/repo",
                keep_episode_indices=keep_episode_indices,
            ),
        ),
    )
    return types.SimpleNamespace(
        data=types.SimpleNamespace(create=lambda *args, **kwargs: data_config),
        assets_dirs=(),
        model=types.SimpleNamespace(action_horizon=1),
        policy=None,
    )


_FOUR_EPISODE_RANGES = ((0, 3), (3, 6), (6, 9), (9, 12))


def _fake_dataset_from_kept_episodes(load_config, *args, **kwargs):
    """Fake loader whose retained starts are the first frame of each kept episode."""
    (spec,) = load_config.lerobot_datasets
    kept = range(len(_FOUR_EPISODE_RANGES)) if spec.keep_episode_indices is None else spec.keep_episode_indices
    return types.SimpleNamespace(
        dataset_specs=load_config.lerobot_datasets,
        global_index=np.array([[0, _FOUR_EPISODE_RANGES[position][0]] for position in sorted(kept)], dtype=np.int64),
        episode_boundaries=[np.array(_FOUR_EPISODE_RANGES, dtype=np.int64)],
    )


def test_episode_shards_write_partials_and_merge_into_one_sidecar(monkeypatch, tmp_path):
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: _single_repo_train_config((0, 1, 3)))
    _patch_source_fingerprinting(monkeypatch)
    monkeypatch.setattr(
        _MODULE._dataset_shard_inventory, "positional_episode_frame_ranges", lambda source: _FOUR_EPISODE_RANGES
    )
    constructed_keeps = []

    def create_dataset(load_config, *args, **kwargs):
        constructed_keeps.append(load_config.lerobot_datasets[0].keep_episode_indices)
        return _fake_dataset_from_kept_episodes(load_config)

    monkeypatch.setattr(_MODULE._lerobot_loader, "create_lerobot_rl_dataset", create_dataset)

    for episode_shard_index in range(2):
        _MODULE.main("config", prefix=str(tmp_path), episode_shard_index=episode_shard_index, num_episode_shards=2)
    assert constructed_keeps == [(0, 3), (1,)]

    def fail_construction(*args, **kwargs):
        raise AssertionError("the merge pass must not construct a dataset")

    monkeypatch.setattr(_MODULE._lerobot_loader, "create_lerobot_rl_dataset", fail_construction)
    _MODULE.main("config", prefix=str(tmp_path), num_episode_shards=2, merge_episode_shards=True)

    data_config = _single_repo_train_config((0, 1, 3)).data.create()
    starts = _MODULE._shard_eligibility.read_sampleable_frame_indices(
        data_config,
        (0,),
        "org/repo",
        _FOUR_EPISODE_RANGES,
        action_horizon=1,
        source_fingerprint="a" * 64,
        prefix=str(tmp_path),
    )
    assert {position: frame_indices.tolist() for position, frame_indices in starts.items()} == {
        0: [0],
        1: [3],
        2: [],
        3: [9],
    }


def test_merge_without_episode_shards_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(_MODULE._config, "get_config", lambda _: _single_repo_train_config())
    with pytest.raises(ValueError, match="merge-episode-shards requires"):
        _MODULE.main("config", prefix=str(tmp_path), merge_episode_shards=True)
