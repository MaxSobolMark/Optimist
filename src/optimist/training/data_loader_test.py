import atexit
import dataclasses
import functools
import hashlib
import importlib
import operator
import pathlib
import shutil
import types
from typing import Any
from unittest import mock

from etils import epath
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from optimist.training import config as _config
from optimist.training import data_loader as _data_loader
import optimist.video_prediction.joint.config as _joint_config
from optimist_core import agilex_aloha_kinematics
from optimist_core import image_view_config
from optimist_core import normalize as _normalize
from optimist_core import unified_state_action_spaces
from optimist_core import yam_kinematics
import optimist_core.transforms as _transforms
from optimist_data import fineart_lerobot_dataset
from optimist_data import joint_lerobot_dataset
from optimist_data import latent_queue as _latent_queue
from optimist_data import lerobot_loader as _lerobot_loader
from optimist_data import lerobot_rl_dataset
from optimist_data import robocoin_lerobot_dataset
from optimist_data import xarm_real_lerobot_dataset as _xarm_real_lerobot_dataset
from optimist_data.data_configs import worldengine as worldengine_data_config
from optimist_data.data_configs.abc import AbcLeRobotDataConfig
from optimist_data.data_configs.fineart import FineArtLeRobotDataConfig
from optimist_data.data_configs.molmo_yam import MolmoYamLeRobotDataConfig
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
from optimist_data.data_configs.worldengine import WorldEngineLeRobotDataConfig


@dataclasses.dataclass
class _CachedDatasetStub:
    persistent_path: str | None = None

    def set_persistent_shared_array_path(self, path: str) -> None:
        self.persistent_path = path


class _ArrayWritingCachedDatasetStub(_CachedDatasetStub):
    """Writes a shared-array file where the real datasets move their per-frame arrays."""

    def set_persistent_shared_array_path(self, path: str) -> None:
        super().set_persistent_shared_array_path(path)
        pathlib.Path(path).write_bytes(b"per-frame arrays")


@dataclasses.dataclass(frozen=True)
class _RollingDataPathConfig:
    rolling_fragment_catalog_path: str
    rolling_fragment_epoch_plan_path: str
    rolling_fragment_cache_root: str
    batch_size: int
    model: object
    data: object
    rolling_fragment_cache_high_bytes: int
    rolling_fragment_mandatory_free_bytes: int
    rolling_fragment_reset_on_resume_step: int | None = None
    checkpoint_dir: object | None = None
    rolling_fragment_low_transitions: int = 1
    rolling_fragment_target_transitions: int = 2
    rolling_fragment_emergency_transitions: int = 0
    rolling_fragment_seed: int = 0
    rolling_fragment_video_cache_bytes: int | None = 0
    rolling_fragment_video_backing_cache_root: str | None = None
    rolling_fragment_video_backing_cache_bytes: int | None = 0
    rolling_fragment_video_backing_cache_minimum_free_bytes: int = 0
    data_loader_dataset_cache_directory: str | None = None
    rolling_fragment_startup_timeout_seconds: float = 1.0
    num_train_steps: int = 1
    rolling_fragment_require_full_epoch: bool = True
    rolling_fragment_repeat_epochs: bool = False
    latent_queue: object | None = None


def test_stream_lerobot_norm_stats_uses_independent_video_horizon():
    from scripts import compute_norm_stats

    class _Dataset:
        def iter_episodes_for_norm_stats(self):
            yield (
                np.arange(10, dtype=np.float32).reshape(5, 2),
                np.arange(10, 20, dtype=np.float32).reshape(5, 2),
            )

    [batch] = compute_norm_stats.stream_lerobot_norm_stats_batches(
        _Dataset(),
        action_chunk_size=2,
        model_action_dim=2,
        model_state_dim=2,
        video_conditioning_action_horizon=4,
    )

    assert batch["actions"].shape == (4, 2, 2)
    assert batch["video_conditioning_actions"].shape == (2, 4, 2)
    np.testing.assert_array_equal(batch["video_conditioning_actions"][0], np.arange(10, 18).reshape(4, 2))
    np.testing.assert_array_equal(batch["video_conditioning_actions"][1], np.arange(12, 20).reshape(4, 2))
    np.testing.assert_array_equal(batch["video_conditioning_state"], np.arange(4).reshape(2, 2))


def test_the_floor_report_lists_dimensions_below_the_quantile_scale_floor_per_statistic_and_step():
    from scripts import compute_norm_stats

    stats = {
        "state": _normalize.NormStats(
            mean=np.zeros(3), std=np.ones(3), q01=np.zeros(3), q99=np.array([0.001, 4.0, 0.0019])
        ),
        "actions_chunk_delta": _normalize.NormStats(
            mean=np.zeros((2, 2)),
            std=np.ones((2, 2)),
            q01=np.zeros((2, 2)),
            q99=np.array([[0.0, 1.0], [1.0, 0.0]]),
        ),
    }
    clear = {"state": _normalize.NormStats(mean=np.zeros(2), std=np.ones(2), q01=-np.ones(2), q99=np.ones(2))}

    report = compute_norm_stats.scale_floor_report(stats)

    assert "state: dims [0, 2]" in report
    assert "actions_chunk_delta step 0: dims [0]" in report
    assert "actions_chunk_delta step 1: dims [1]" in report
    assert compute_norm_stats.scale_floor_report(clear).splitlines()[1:] == ["  none"]


def test_persistent_lerobot_dataset_cache_builds_once_and_reloads_descriptor(tmp_path, monkeypatch):
    builds = []

    def build():
        builds.append(True)
        return _CachedDatasetStub()

    monkeypatch.setattr(_lerobot_loader, "_lerobot_shared_array_leaves", lambda dataset: (dataset,))
    cache_key = "a" * 64

    built = _lerobot_loader._load_or_build_lerobot_dataset_cache(tmp_path, cache_key=cache_key, build=build)
    loaded = _lerobot_loader._load_or_build_lerobot_dataset_cache(
        tmp_path,
        cache_key=cache_key,
        build=lambda: pytest.fail("A complete persistent dataset cache must bypass construction."),
    )

    assert builds == [True]
    assert loaded == built
    assert loaded.persistent_path == str(
        tmp_path / f"v{_lerobot_loader._LEROBOT_DATASET_CACHE_VERSION}-{cache_key}" / "arrays-000.bin"
    )


def test_persistent_lerobot_dataset_cache_restores_a_recreated_host_from_its_mirror(tmp_path, monkeypatch):
    monkeypatch.setattr(_lerobot_loader, "_lerobot_shared_array_leaves", lambda dataset: (dataset,))
    cache_directory = tmp_path / "host_cache"
    mirror_directory = epath.Path(tmp_path / "mirror")
    cache_key = "b" * 64
    entry_name = f"v{_lerobot_loader._LEROBOT_DATASET_CACHE_VERSION}-{cache_key}"

    built = _lerobot_loader._load_or_build_lerobot_dataset_cache(
        cache_directory, cache_key=cache_key, build=_ArrayWritingCachedDatasetStub, mirror_directory=mirror_directory
    )
    assert sorted(path.name for path in (mirror_directory / entry_name).iterdir()) == [
        "arrays-000.bin",
        "dataset.pickle",
    ]

    shutil.rmtree(cache_directory)
    restored = _lerobot_loader._load_or_build_lerobot_dataset_cache(
        cache_directory,
        cache_key=cache_key,
        build=lambda: pytest.fail("A mirrored entry must bypass construction on a recreated host."),
        mirror_directory=mirror_directory,
    )

    assert restored.persistent_path == built.persistent_path
    assert pathlib.Path(restored.persistent_path).read_bytes() == b"per-frame arrays"
    assert sorted(path.name for path in (cache_directory / entry_name).iterdir() if path.name != "build.lock") == [
        "arrays-000.bin",
        "dataset.pickle",
    ]


def test_persistent_lerobot_dataset_cache_builds_over_a_mirror_entry_without_descriptor(tmp_path, monkeypatch):
    monkeypatch.setattr(_lerobot_loader, "_lerobot_shared_array_leaves", lambda dataset: (dataset,))
    mirror_directory = epath.Path(tmp_path / "mirror")
    cache_key = "c" * 64
    mirror_entry = mirror_directory / f"v{_lerobot_loader._LEROBOT_DATASET_CACHE_VERSION}-{cache_key}"
    mirror_entry.mkdir(parents=True)
    (mirror_entry / "arrays-000.bin").write_bytes(b"interrupted upload")
    builds = []

    def build():
        builds.append(True)
        return _ArrayWritingCachedDatasetStub()

    _lerobot_loader._load_or_build_lerobot_dataset_cache(
        tmp_path / "host_cache", cache_key=cache_key, build=build, mirror_directory=mirror_directory
    )

    assert builds == [True]
    assert (mirror_entry / "arrays-000.bin").read_bytes() == b"per-frame arrays"
    assert (mirror_entry / "dataset.pickle").exists()


def test_dataset_cache_key_skips_fields_marked_out_of_the_key():
    @dataclasses.dataclass(frozen=True)
    class Factory:
        repo_id: str
        transform_only: str = dataclasses.field(default="base", metadata={"dataset_cache_key": False})

    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    assert canonical(Factory("a")) == canonical(Factory("a", transform_only="wrist"))
    assert canonical(Factory("a")) != canonical(Factory("b"))


def test_rolling_fragment_dataset_cache_key_binds_host_plan_and_data_config():
    class Lookup:
        def __init__(self, table):
            self.table = table

    config = types.SimpleNamespace(
        name="config",
        model=types.SimpleNamespace(expert_state_history_contract=None),
        data=types.SimpleNamespace(start_stride=5, lookup=Lookup({"b": 2, "a": 1}), datasets=("a", "b")),
    )
    equivalent_config = types.SimpleNamespace(
        name="config",
        model=types.SimpleNamespace(expert_state_history_contract=None),
        data=types.SimpleNamespace(start_stride=5, lookup=Lookup({"a": 1, "b": 2}), datasets=["a", "b"]),
    )

    assert repr(config.data.lookup) != repr(equivalent_config.data.lookup)

    key = _cache_key(
        equivalent_config,
        catalog_id="catalog-a",
        plan_id="plan-a",
        process_index=4,
        action_horizon=30,
    )

    assert len(key) == 64
    assert key == _cache_key(
        config,
        catalog_id="catalog-a",
        plan_id="plan-a",
        process_index=4,
        action_horizon=30,
    )
    assert key != _cache_key(
        types.SimpleNamespace(
            name="config",
            model=types.SimpleNamespace(expert_state_history_contract=None),
            data=types.SimpleNamespace(start_stride=10),
        ),
        catalog_id="catalog-a",
        plan_id="plan-a",
        process_index=4,
        action_horizon=30,
    )


def test_xarm_transition_carries_the_video_conditioning_window():
    """The window is sliced from the same projected action series the policy chunk comes from."""
    dataset = _xarm_real_lerobot_dataset.XarmRealLeRobotDataset.__new__(
        _xarm_real_lerobot_dataset.XarmRealLeRobotDataset
    )
    dataset._action_chunk_size = 2
    dataset._video_conditioning_action_horizon = 6
    dataset._rl_mode = True
    dataset._achieved_actions = False
    native_actions = np.arange(8 * 20, dtype=np.float32).reshape(8, 20)
    native_states = np.arange(2 * 20, dtype=np.float32).reshape(2, 20)

    transition = dataset._extract_state_and_actions(
        {"observation.state": native_states, "action": native_actions}, ds_idx=0
    )

    projected = _xarm_real_lerobot_dataset.XarmRealLeRobotDataset._project_native_20d_to_16d(native_actions)
    assert transition.video_conditioning_actions.shape == (6, 16)
    np.testing.assert_array_equal(transition.video_conditioning_actions, projected[:6])
    np.testing.assert_array_equal(transition.current_actions, projected[:2])


class _IndexDataset(torch.utils.data.Dataset):
    """Samples that hold their index as a scalar and as a two-element vector."""

    def __init__(self, num_samples: int) -> None:
        self._num_samples = num_samples

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return {"index": np.asarray(index, dtype=np.float32), "pair": np.full((2,), index, dtype=np.float32)}


def test_torch_data_loader():
    dataset = _IndexDataset(16)

    loader = _lerobot_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    loader = _lerobot_loader.TorchDataLoader(_PickleCountingDataset(), local_batch_size=4)
    data_iter = iter(loader)

    batches = [next(data_iter)["value"].tolist() for _ in range(5)]

    first_epoch_batches = [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert batches == [*first_epoch_batches, *first_epoch_batches, first_epoch_batches[0]]


def test_rolling_fragment_loader_builds_the_transition_index_before_worker_wrapping(monkeypatch):
    events = []
    create_kwargs = {}

    class _BaseDataset:
        def __len__(self):
            return 10

    base_dataset = _BaseDataset()
    transformed_dataset = object()
    leased_dataset = object()
    fragment_sampler = object()

    def create_dataset(*_args, **kwargs):
        create_kwargs.update(kwargs)
        events.append("create dataset")
        return base_dataset

    monkeypatch.setattr(_lerobot_loader, "create_lerobot_rl_dataset", create_dataset)
    monkeypatch.setattr(
        _lerobot_loader,
        "transform_dataset",
        lambda *_args, **_kwargs: events.append("transform dataset") or transformed_dataset,
    )
    monkeypatch.setattr(
        _lerobot_loader.rolling_fragment_loader,
        "TransitionIndex",
        lambda dataset, *, eligible_start_frames_by_source: (
            events.append(("build transition index", dataset, eligible_start_frames_by_source)) or "transition index"
        ),
    )
    monkeypatch.setattr(
        _lerobot_loader.rolling_fragment_loader,
        "LeasedDataset",
        lambda dataset, **_kwargs: events.append(("wrap leased dataset", dataset)) or leased_dataset,
    )
    monkeypatch.setattr(
        _lerobot_loader.rolling_fragment_loader,
        "FragmentSampler",
        lambda *_args, **_kwargs: events.append("construct fragment sampler") or fragment_sampler,
    )

    class _TorchDataLoader:
        dataset_size = 10

        def __init__(self, dataset, **kwargs):
            events.append(("construct torch loader", dataset, kwargs["sampler"]))

    monkeypatch.setattr(_lerobot_loader, "TorchDataLoader", _TorchDataLoader)
    sampling = _lerobot_loader.rolling_fragment_loader.RollingFragmentSamplingSpec(
        lease_source=object(),
        num_samples=4,
        fragment_cache_root="/tmp/cache",
        eligible_start_frames_by_source={(0,): (11, 12)},
    )

    loader = _lerobot_loader.create_lerobot_rl_data_loader(
        _config.DataConfig(lerobot_dataset_class="robocoin", lerobot_datasets=()),
        action_horizon=1,
        batch_size=2,
        rolling_fragment_sampling=sampling,
    )

    assert create_kwargs["verify_composite_paths"] is False
    assert create_kwargs["preselected_start_frames_by_source"] == {(0,): (11, 12)}
    assert events == [
        "create dataset",
        "transform dataset",
        ("build transition index", base_dataset, sampling.eligible_start_frames_by_source),
        ("wrap leased dataset", transformed_dataset),
        "construct fragment sampler",
        ("construct torch loader", leased_dataset, fragment_sampler),
    ]
    assert loader.dataset_size == 4


def test_worker_processes_exit_without_interpreter_finalization(tmp_path):
    """Workers skip interpreter finalization, which aborts a worker whose result-queue feeder thread is
    still pickling tensors, while keeping the exit code of the worker's target."""
    finalization_marker = tmp_path / "finalized"
    worker = _lerobot_loader.WORKER_SPAWN_CONTEXT.Process(
        target=functools.partial(atexit.register, finalization_marker.write_text, "finalized")
    )
    worker.start()
    worker.join(timeout=60)
    assert worker.exitcode == 0
    assert not finalization_marker.exists()

    failing_worker = _lerobot_loader.WORKER_SPAWN_CONTEXT.Process(target=functools.partial(operator.truediv, 1, 0))
    failing_worker.start()
    failing_worker.join(timeout=60)
    assert failing_worker.exitcode == 1


class _PickleCountingDataset(torch.utils.data.Dataset):
    """Counts, in the process that pickles it, how many times the dataset is pickled."""

    num_pickles = 0

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return {"value": np.asarray(index, dtype=np.float32)}

    def __getstate__(self) -> dict:
        type(self).num_pickles += 1
        return self.__dict__.copy()


class _TensorHoldingDataset(_PickleCountingDataset):
    """Holds a torch tensor, whose spawn pickle is bound to the one worker being launched."""

    num_pickles = 0

    def __init__(self, padding_bytes: int = 0) -> None:
        self._values = torch.arange(8, dtype=torch.float32)
        self._padding = torch.zeros(padding_bytes, dtype=torch.uint8)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return {"value": self._values[index].numpy()}


@pytest.mark.parametrize(
    ("padding_bytes", "expected_num_pickles"),
    [(0, 1), (_lerobot_loader._MAX_STORAGE_BYTES_COPIED_PER_WORKER + 1, 1 + 2)],
)
def test_spawned_workers_copy_small_tensors_and_share_large_ones(padding_bytes, expected_num_pickles):
    _TensorHoldingDataset.num_pickles = 0
    loader = _lerobot_loader.TorchDataLoader(
        _TensorHoldingDataset(padding_bytes), local_batch_size=2, num_batches=4, num_workers=2
    )
    batches = list(loader)

    workers = tuple(loader._data_loader._iterator._workers)
    assert all(worker.is_alive() for worker in workers)

    loader.close()

    assert loader._data_loader._iterator is None
    assert all(not worker.is_alive() for worker in workers)
    assert [worker.exitcode for worker in workers] == [0] * len(workers)
    assert _TensorHoldingDataset.num_pickles == expected_num_pickles
    assert sorted(float(value) for batch in batches for value in batch["value"]) == [float(index) for index in range(8)]


def test_torch_data_loader_reports_process_local_dataset_size(monkeypatch):
    monkeypatch.setattr(_data_loader.jax, "process_count", lambda: 4)
    monkeypatch.setattr(_data_loader.jax, "process_index", lambda: 1)
    loader = _lerobot_loader.TorchDataLoader(_IndexDataset(10), local_batch_size=2)

    assert loader.dataset_size == 2


def test_torch_data_loader_close_stops_workers_when_lease_release_fails():
    events = []

    class _Iterator:
        def _shutdown_workers(self):
            events.append("workers stopped")

    def fail_lease_release():
        raise RuntimeError("lease release failed")

    loader = _lerobot_loader.TorchDataLoader.__new__(_lerobot_loader.TorchDataLoader)
    loader._data_loader = types.SimpleNamespace(_iterator=_Iterator())
    loader.acknowledge_consumed_batch = fail_lease_release

    with pytest.raises(RuntimeError, match="lease release failed"):
        loader.close()

    assert events == ["workers stopped"]
    assert loader._data_loader._iterator is None


def test_worker_init_limits_cpu_affinity(monkeypatch):
    monkeypatch.setenv("OPTIMIST_DATALOADER_WORKER_CPU_COUNT", "4")
    monkeypatch.setenv("OPTIMIST_DATALOADER_SHARING_STRATEGY", "file_system")
    monkeypatch.setattr(_data_loader.os, "sched_getaffinity", lambda _: set(range(16)), raising=False)
    assigned_affinities = []
    monkeypatch.setattr(
        _data_loader.os, "sched_setaffinity", lambda _, cpus: assigned_affinities.append(cpus), raising=False
    )
    sharing_strategies = []
    monkeypatch.setattr(torch.multiprocessing, "set_sharing_strategy", sharing_strategies.append)
    monkeypatch.setattr(_lerobot_loader._multiprocessing_resource_tracker, "getfd", lambda: 123)
    inheritable_calls = []
    monkeypatch.setattr(
        _data_loader.os, "set_inheritable", lambda fd, inheritable: inheritable_calls.append((fd, inheritable))
    )

    decoder_thread_counts = []
    monkeypatch.setattr(
        _lerobot_loader.lerobot_dataset_gcs_utils, "set_video_decoder_threads", decoder_thread_counts.append
    )

    _lerobot_loader._worker_init_fn(worker_id=2)

    assert assigned_affinities == [{8, 9, 10, 11}]
    assert decoder_thread_counts == [4]
    assert sharing_strategies == ["file_system"]
    assert inheritable_calls == [(123, False)]


_WORKER_ALLOCATOR_VARIABLES = ("LD_PRELOAD", "MALLOC_ARENA_MAX", "MALLOC_TRIM_THRESHOLD_", "MALLOC_MMAP_THRESHOLD_")
# Every variable `configure_worker_environment` may write, so a test leaves none of them behind for later tests.
_WORKER_ENVIRONMENT_VARIABLES = (
    "JAX_PLATFORMS",
    "OPTIMIST_DATALOADER_WORKER_CPU_COUNT",
    "OPTIMIST_DATALOADER_SHARING_STRATEGY",
    *_WORKER_ALLOCATOR_VARIABLES,
)


def _unset_environment_variables(monkeypatch, variables: tuple[str, ...]) -> None:
    for variable in variables:
        # `delenv` records nothing for an unset variable, so `setenv` first makes monkeypatch restore the
        # original state after `configure_worker_environment` writes to `os.environ`.
        monkeypatch.setenv(variable, "")
        monkeypatch.delenv(variable)


def test_configure_worker_environment_only_changes_spawned_worker_settings(monkeypatch):
    _unset_environment_variables(monkeypatch, _WORKER_ENVIRONMENT_VARIABLES)

    _lerobot_loader.configure_worker_environment(num_workers=0, tpu_run=True)
    assert "JAX_PLATFORMS" not in _data_loader.os.environ

    _lerobot_loader.configure_worker_environment(num_workers=2, tpu_run=True)
    assert _data_loader.os.environ["JAX_PLATFORMS"] == "cpu"
    assert _data_loader.os.environ["OPTIMIST_DATALOADER_WORKER_CPU_COUNT"] == "4"
    assert _data_loader.os.environ["OPTIMIST_DATALOADER_SHARING_STRATEGY"] == "file_system"


def test_tpu_workers_get_glibc_malloc_tuned_to_return_large_batch_buffers(monkeypatch):
    _unset_environment_variables(monkeypatch, _WORKER_ENVIRONMENT_VARIABLES)
    monkeypatch.setenv("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4")

    _lerobot_loader.configure_worker_environment(num_workers=2, tpu_run=True)

    assert "LD_PRELOAD" not in _data_loader.os.environ
    assert _data_loader.os.environ["MALLOC_ARENA_MAX"] == "4"
    assert _data_loader.os.environ["MALLOC_TRIM_THRESHOLD_"] == str(1024**2)
    assert _data_loader.os.environ["MALLOC_MMAP_THRESHOLD_"] == str(1024**2)


@pytest.mark.parametrize(
    ("ld_preload", "expected_ld_preload"),
    [
        ("/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4", None),
        ("/opt/libfirst.so /usr/lib/libtcmalloc.so.4:/opt/libsecond.so", "/opt/libfirst.so:/opt/libsecond.so"),
        ("/opt/libjemalloc.so.2", "/opt/libjemalloc.so.2"),
        ("/opt/tcmalloc_build/libfirst.so", "/opt/tcmalloc_build/libfirst.so"),
    ],
)
def test_tpu_workers_lose_only_the_tcmalloc_libraries_from_ld_preload(monkeypatch, ld_preload, expected_ld_preload):
    _unset_environment_variables(monkeypatch, _WORKER_ENVIRONMENT_VARIABLES)
    monkeypatch.setenv("LD_PRELOAD", ld_preload)

    _lerobot_loader.configure_worker_environment(num_workers=2, tpu_run=True)

    assert _data_loader.os.environ.get("LD_PRELOAD") == expected_ld_preload


def test_a_launcher_can_override_the_worker_malloc_settings(monkeypatch):
    _unset_environment_variables(monkeypatch, _WORKER_ENVIRONMENT_VARIABLES)
    monkeypatch.setenv("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4")
    monkeypatch.setenv("MALLOC_ARENA_MAX", "16")
    monkeypatch.setenv("MALLOC_MMAP_THRESHOLD_", "4194304")

    _lerobot_loader.configure_worker_environment(num_workers=2, tpu_run=True)

    assert _data_loader.os.environ["MALLOC_ARENA_MAX"] == "16"
    assert _data_loader.os.environ["MALLOC_MMAP_THRESHOLD_"] == "4194304"
    assert _data_loader.os.environ["MALLOC_TRIM_THRESHOLD_"] == str(1024**2)


@pytest.mark.parametrize("tpu_run", [False, True])
def test_the_allocator_is_left_alone_when_no_workers_are_spawned(monkeypatch, tpu_run):
    _unset_environment_variables(monkeypatch, _WORKER_ENVIRONMENT_VARIABLES)
    tcmalloc_preload = "/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4"
    monkeypatch.setenv("LD_PRELOAD", tcmalloc_preload)

    _lerobot_loader.configure_worker_environment(num_workers=0, tpu_run=tpu_run)

    assert _data_loader.os.environ["LD_PRELOAD"] == tcmalloc_preload
    assert all(variable not in _data_loader.os.environ for variable in _WORKER_ALLOCATOR_VARIABLES[1:])


@pytest.mark.parametrize("ld_preload", [None, "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"])
def test_the_allocator_is_left_alone_without_a_preloaded_tcmalloc(monkeypatch, ld_preload):
    _unset_environment_variables(monkeypatch, _WORKER_ENVIRONMENT_VARIABLES)
    if ld_preload is not None:
        monkeypatch.setenv("LD_PRELOAD", ld_preload)

    _lerobot_loader.configure_worker_environment(num_workers=2, tpu_run=False)

    assert _data_loader.os.environ.get("LD_PRELOAD") == ld_preload
    assert all(variable not in _data_loader.os.environ for variable in _WORKER_ALLOCATOR_VARIABLES[1:])


def test_single_host_workers_also_drop_a_preloaded_tcmalloc(monkeypatch):
    _unset_environment_variables(monkeypatch, _WORKER_ENVIRONMENT_VARIABLES)
    monkeypatch.setenv("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4")

    _lerobot_loader.configure_worker_environment(num_workers=2, tpu_run=False)

    assert "LD_PRELOAD" not in _data_loader.os.environ
    assert all(variable in _data_loader.os.environ for variable in _WORKER_ALLOCATOR_VARIABLES[1:])
    assert "OPTIMIST_DATALOADER_WORKER_CPU_COUNT" not in _data_loader.os.environ


@pytest.mark.parametrize("process_index", [0, 1])
def test_load_rolling_fragment_artifacts_validates_live_sources_only_on_process_zero(monkeypatch, process_index):
    catalog = object()
    epoch_plan = object()
    events = []
    config = types.SimpleNamespace(
        rolling_fragment_catalog_path="catalog.json",
        rolling_fragment_epoch_plan_path="epoch.json",
        rolling_fragment_host_runtime_directory=None,
    )
    monkeypatch.setattr(
        _data_loader.rolling_fragment_plan,
        "load_catalog",
        lambda path: events.append(("catalog loaded", str(path))) or catalog,
    )
    monkeypatch.setattr(
        _data_loader.rolling_fragment_plan,
        "load_epoch_plan",
        lambda path: events.append(("epoch loaded", str(path))) or epoch_plan,
    )
    # The stand-in config resolves no data: its mix is the config itself.
    monkeypatch.setattr(_data_loader, "dataset_mix", lambda received_config: received_config)
    monkeypatch.setattr(
        _data_loader.rolling_fragment_inventory,
        "validate_catalog_source_fingerprints",
        lambda received_config, received_catalog: events.append(
            ("sources validated", received_config, received_catalog)
        ),
    )
    monkeypatch.setattr(_data_loader.jax, "process_index", lambda: process_index)

    def run_coordinated(stage, local_operation, *, timeout_ms):
        events.append(("coordinated", stage, timeout_ms))
        return local_operation()

    monkeypatch.setattr(_data_loader._host_coordination, "run_coordinated", run_coordinated)

    result = _data_loader._load_and_validate_rolling_fragment_artifacts(config, plan_host_index=process_index)

    assert result == (catalog, epoch_plan)
    expected_events = [
        ("catalog loaded", "catalog.json"),
        ("epoch loaded", "epoch.json"),
        (
            "coordinated",
            "rolling-fragment catalog source validation",
            _data_loader._ROLLING_SOURCE_VALIDATION_TIMEOUT_MS,
        ),
    ]
    if process_index == 0:
        expected_events.append(("sources validated", config, catalog))
    assert events == expected_events


def test_load_rolling_fragment_artifacts_uses_process_runtime_bundle(monkeypatch):
    runtime_catalog = object()
    bundle = types.SimpleNamespace(runtime_catalog=lambda: runtime_catalog)
    events = []
    config = types.SimpleNamespace(
        rolling_fragment_catalog_path="catalog.json",
        rolling_fragment_epoch_plan_path="epoch.json",
        rolling_fragment_host_runtime_directory="host-runtime",
    )
    monkeypatch.setattr(_data_loader.jax, "process_index", lambda: 3)
    monkeypatch.setattr(
        _data_loader.rolling_fragment_plan,
        "load_host_runtime_bundle",
        lambda path, *, process_index: events.append(("bundle loaded", str(path), process_index)) or bundle,
    )
    monkeypatch.setattr(
        _data_loader.rolling_fragment_plan,
        "load_catalog",
        lambda _path: pytest.fail("The full catalog must not be loaded when a host runtime bundle is configured."),
    )
    monkeypatch.setattr(
        _data_loader.rolling_fragment_plan,
        "load_epoch_plan",
        lambda _path: pytest.fail("The full epoch plan must not be loaded when a host runtime bundle is configured."),
    )
    monkeypatch.setattr(
        _data_loader._host_coordination,
        "run_coordinated",
        lambda stage, operation, *, timeout_ms: events.append(("coordinated", stage, timeout_ms)) or operation(),
    )
    monkeypatch.setattr(
        _data_loader.rolling_fragment_inventory,
        "validate_catalog_source_fingerprints",
        lambda *_args: pytest.fail("Only process zero validates source fingerprints."),
    )

    result = _data_loader._load_and_validate_rolling_fragment_artifacts(config, plan_host_index=5)

    assert result == (runtime_catalog, bundle)
    assert events == [
        ("bundle loaded", "host-runtime", 5),
        (
            "coordinated",
            "rolling-fragment catalog source validation",
            _data_loader._ROLLING_SOURCE_VALIDATION_TIMEOUT_MS,
        ),
    ]


def test_rolling_fragment_concurrent_allocation_reserve_covers_loader_producers():
    class ModelConfig:
        raw_video_input_dtype = None

        def inputs_spec(self, *, batch_size=1):
            return {
                "video": jax.ShapeDtypeStruct((batch_size, 3, 17, 4, 5), jnp.bfloat16),
                "actions": jax.ShapeDtypeStruct((batch_size, 12, 7), jnp.float32),
            }

    config = types.SimpleNamespace(
        model=ModelConfig(),
        data=types.SimpleNamespace(image_views=()),
        num_workers=2,
        prefetch_factor=3,
        dataloader_worker_batch_size=None,
    )
    batch_bytes = 4 * 3 * 17 * 4 * 5 * 2 + 4 * 12 * 7 * 4

    assert (
        _data_loader._rolling_fragment_concurrent_allocation_reserve_bytes(config, local_batch_size=4)
        == batch_bytes * 2 * 7
    )


def test_rolling_fragment_concurrent_allocation_reserve_counts_worker_batches():
    class ModelConfig:
        raw_video_input_dtype = None

        def inputs_spec(self, *, batch_size=1):
            return {"values": jax.ShapeDtypeStruct((batch_size, 5), jnp.float32)}

    config = types.SimpleNamespace(
        model=ModelConfig(),
        data=types.SimpleNamespace(image_views=()),
        num_workers=3,
        prefetch_factor=2,
        dataloader_worker_batch_size=2,
    )
    worker_batch_bytes = 2 * (2 * 5 * 4)

    # Each worker holds `prefetch_factor` worker batches; the consumer holds the two it concatenates.
    assert _data_loader._rolling_fragment_concurrent_allocation_reserve_bytes(
        config, local_batch_size=4
    ) == worker_batch_bytes * (3 * 2 + 2)


class _LeasedIndexDataset(torch.utils.data.Dataset):
    def __len__(self) -> int:
        return 10

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"value": np.asarray(index, dtype=np.float32), "_fragment_lease_id": np.asarray(f"lease-{index}")}


class _AcknowledgingSampler(torch.utils.data.Sampler):
    def __init__(self) -> None:
        self.acknowledged: list[tuple[str, ...]] = []

    def __iter__(self):
        return iter(range(10))

    def __len__(self) -> int:
        return 10

    def acknowledge(self, lease_ids) -> None:
        self.acknowledged.append(tuple(lease_ids))


def test_worker_batches_concatenate_and_release_their_leases_together():
    sampler = _AcknowledgingSampler()
    loader = _lerobot_loader.TorchDataLoader(
        _LeasedIndexDataset(),
        local_batch_size=4,
        sampler=sampler,
        num_batches=2,
        worker_batch_size=2,
    )

    batches = []
    for batch in loader:
        batches.append(batch["value"].tolist())
        assert len(sampler.acknowledged) == len(batches) - 1
        loader.acknowledge_consumed_batch()
    loader.close()

    assert batches == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert sampler.acknowledged == [
        ("lease-0", "lease-1", "lease-2", "lease-3"),
        ("lease-4", "lease-5", "lease-6", "lease-7"),
    ]


def test_worker_batches_release_the_leases_of_a_partial_batch_at_the_epoch_end():
    sampler = _AcknowledgingSampler()
    loader = _lerobot_loader.TorchDataLoader(
        _LeasedIndexDataset(),
        local_batch_size=4,
        sampler=sampler,
        num_batches=3,
        worker_batch_size=2,
    )

    batches = [batch["value"].tolist() for batch in loader]
    loader.close()

    # Ten samples make five worker batches: two full batches, then the fifth worker batch alone ends the epoch.
    assert batches[:2] == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert ("lease-8", "lease-9") in sampler.acknowledged


@pytest.mark.parametrize(("local_batch_size", "worker_batch_size"), [(4, 3), (4, 0), (None, 2)])
def test_worker_batch_size_must_divide_the_local_batch(local_batch_size, worker_batch_size):
    with pytest.raises(ValueError, match="worker_batch_size"):
        _lerobot_loader.TorchDataLoader(
            _LeasedIndexDataset(),
            local_batch_size=local_batch_size,
            worker_batch_size=worker_batch_size,
        )


def test_rolling_fragment_concurrent_allocation_reserve_covers_main_process_without_workers():
    class ModelConfig:
        raw_video_input_dtype = None

        def inputs_spec(self, *, batch_size=1):
            return {"values": jax.ShapeDtypeStruct((batch_size, 5), jnp.float32)}

    config = types.SimpleNamespace(
        model=ModelConfig(),
        data=types.SimpleNamespace(image_views=()),
        num_workers=0,
        prefetch_factor=8,
        dataloader_worker_batch_size=None,
    )

    assert (
        _data_loader._rolling_fragment_concurrent_allocation_reserve_bytes(config, local_batch_size=4) == 2 * 4 * 5 * 4
    )


def test_rolling_fragment_concurrent_allocation_reserve_counts_image_views_once_and_adds_successor_views():
    class ModelConfig:
        # The joint model casts raw video to its backbone's VAE activation dtype.
        raw_video_input_dtype = "bfloat16"

        def inputs_spec(self, *, batch_size=1):
            return {
                "observation_video": jax.ShapeDtypeStruct((batch_size, 3, 2, 8, 24), jnp.bfloat16),
                "prediction_video": jax.ShapeDtypeStruct((batch_size, 3, 5, 8, 24), jnp.bfloat16),
                "actions": jax.ShapeDtypeStruct((batch_size, 12, 7), jnp.float32),
            }

    def view(output_key, num_frames):
        return image_view_config.ImageViewConfig(
            output_key=output_key,
            camera_layout=("cam0", "cam1", "cam2"),
            composite_height=8,
            composite_width=24,
            offsets=tuple(0.1 * index for index in range(num_frames)),
            normalize_to="minus_one_one",
        )

    image_views = (view("observation_video", 2), view("prediction_video", 5), view("next_observation_video", 5))
    config = types.SimpleNamespace(
        model=ModelConfig(),
        data=types.SimpleNamespace(image_views=image_views),
        num_workers=2,
        dataloader_worker_batch_size=None,
        prefetch_factor=3,
    )
    video_bytes = 4 * 3 * (2 + 5) * 8 * 24 * 2
    successor_view_bytes = 4 * 3 * 5 * 8 * 24 * 2
    action_bytes = 4 * 12 * 7 * 4

    assert _data_loader._rolling_fragment_concurrent_allocation_reserve_bytes(config, local_batch_size=4) == (
        video_bytes + successor_view_bytes + 2 * action_bytes
    ) * (2 * 3 + 1)


def _queue_training_config(root):
    queue = _latent_queue.LatentQueueConfig(
        root=str(root), num_consumer_hosts=1, steps_per_bundle=3, min_poll_seconds=0.01, max_poll_seconds=0.05
    )
    return types.SimpleNamespace(
        latent_queue=queue,
        data=types.SimpleNamespace(create=lambda assets, model: None),
        assets_dirs=(),
        model=types.SimpleNamespace(expert_state_history_contract=None),
        video_latent_encoding_fingerprint="test-fingerprint",
        batch_size=1,
        resume=True,
        recover_initial=False,
        save_interval=2,
    )


def test_training_queue_restores_inside_a_bundle_and_heldout_stays_repeatable(tmp_path):
    config = _queue_training_config(tmp_path / "train")
    config.heldout_loss_queue = _queue_training_config(tmp_path / "heldout").latent_queue
    config.heldout_loss_num_batches = 2
    for queue in [config.latent_queue, config.heldout_loss_queue]:
        _latent_queue.LatentBundleWriter(queue, "test").write(
            {"sample": np.arange(3, dtype=np.int32)},
            {"encoding_fingerprint": config.video_latent_encoding_fingerprint, "samples_per_step": 1, "num_steps": 3},
        )
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    loader, _ = _data_loader.create_data_loader_for_training(config, sharding=sharding, resume_step=None)
    try:
        batches = iter(loader)
        assert next(batches)["sample"].item() == 0
        loader.acknowledge_consumed_batch()
        assert next(batches)["sample"].item() == 1
        cursor = loader.checkpoint_cursor()
        loader.acknowledge_consumed_batch()
    finally:
        loader.close()

    restarted, _ = _data_loader.create_data_loader_for_training(
        config, sharding=sharding, resume_step=0, resume_cursor=cursor
    )
    try:
        assert next(iter(restarted))["sample"].item() == 1
    finally:
        restarted.close()

    for _ in range(2):
        heldout = _data_loader.read_heldout_latent_batches(config, sharding=sharding)
        assert [batch["sample"].item() for batch in heldout] == [0, 1]


def test_only_explicit_initial_recovery_replays_claims_before_the_first_save(tmp_path, monkeypatch):
    config = _queue_training_config(tmp_path)
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    writer = _latent_queue.LatentBundleWriter(config.latent_queue, "test")
    metadata = {"encoding_fingerprint": config.video_latent_encoding_fingerprint, "samples_per_step": 1, "num_steps": 2}
    first = writer.write({"sample": np.arange(2)}, metadata)
    writer.write({"sample": np.arange(2, 4)}, metadata)
    loader, _ = _data_loader.create_data_loader_for_training(config, sharding=sharding, resume_step=None)
    try:
        batches = iter(loader)
        for value in range(3):
            assert next(batches)["sample"].item() == value
            loader.acknowledge_consumed_batch()
    finally:
        loader.close()
    with pytest.raises(RuntimeError, match="Existing latent queue"):
        _data_loader.create_data_loader_for_training(config, sharding=sharding, resume_step=None)

    config.resume = False
    config.recover_initial = True
    storage = _latent_queue.open_storage(config.latent_queue)
    storage.write(first, b"")
    with monkeypatch.context() as patch:
        patch.setattr(
            _data_loader._host_coordination,
            "allgather_text",
            lambda local, **kwargs: (local, '["ValueError", "Missing peer journal"]'),
        )
        with pytest.raises(RuntimeError, match="process 1: ValueError: Missing peer journal"):
            _data_loader.create_data_loader_for_training(config, sharding=sharding, resume_step=None)
    assert storage.list_names("host-") == [first]

    writer.write({"sample": np.arange(4, 6)}, metadata)
    recovered, _ = _data_loader.create_data_loader_for_training(config, sharding=sharding, resume_step=None)
    try:
        batches = iter(recovered)
        for value in range(6):
            assert next(batches)["sample"].item() == value
            recovered.acknowledge_consumed_batch()
        recovered.commit_checkpoint(recovered.checkpoint_cursor())
        assert not storage.list_names("payload-")
    finally:
        recovered.close()


def test_legacy_checkpoint_requires_a_fresh_queue_and_reports_the_missing_cursor(tmp_path, caplog):
    config = _queue_training_config(tmp_path / "train")
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    loader, _ = _data_loader.create_data_loader_for_training(config, sharding=sharding, resume_step=7)
    loader.close()
    assert "no latent queue cursor" in caplog.text
    with pytest.raises(RuntimeError, match="fresh queue"):
        _data_loader.create_data_loader_for_training(config, sharding=sharding, resume_step=7)


def test_create_data_loader_for_training_delegates_ordinary_data_path(monkeypatch):
    config = types.SimpleNamespace(rolling_fragment_catalog_path=None, latent_queue=None)
    expected_loader = object()
    expected_sharding = object()
    calls = []
    monkeypatch.setattr(
        _data_loader,
        "create_data_loader",
        lambda received_config, **kwargs: calls.append((received_config, kwargs)) or expected_loader,
    )

    result = _data_loader.create_data_loader_for_training(
        config,
        sharding=expected_sharding,
        resume_step=None,
    )

    assert result == (expected_loader, None)
    assert len(calls) == 1
    received_config, kwargs = calls[0]
    assert received_config is config
    assert kwargs["shuffle"] is True
    assert kwargs["sharding"] is expected_sharding


def test_create_data_loader_for_training_validates_length_before_starting_resources(tmp_path, monkeypatch):
    config = _RollingDataPathConfig(
        rolling_fragment_catalog_path="catalog.json",
        rolling_fragment_epoch_plan_path="plan.json",
        rolling_fragment_cache_root=str(tmp_path),
        batch_size=4,
        model=types.SimpleNamespace(action_horizon=12),
        data=object(),
        rolling_fragment_cache_high_bytes=1,
        rolling_fragment_mandatory_free_bytes=0,
    )
    catalog = types.SimpleNamespace(catalog_id="catalog")
    rolling_plan = types.SimpleNamespace(hosts=(object(),), epoch=0, plan_id="plan")
    events = []

    class Coordinator:
        def start(self, **_kwargs):
            events.append("coordinator started")

        def sampling_spec(self):
            return object()

        def validate_training_length(self, **_kwargs):
            raise RuntimeError("invalid training length")

        def wait_until_ready(self, **_kwargs):
            pytest.fail("Training-length validation must precede the readiness wait.")

        def close(self):
            events.append("coordinator closed")

    loader = types.SimpleNamespace(close=lambda: events.append("loader closed"))
    monkeypatch.setattr(_data_loader.jax, "process_count", lambda: 1)
    monkeypatch.setattr(_data_loader.jax, "process_index", lambda: 0)
    monkeypatch.setattr(
        _data_loader,
        "_load_and_validate_rolling_fragment_artifacts",
        lambda _config, *, plan_host_index: (catalog, rolling_plan),
    )
    monkeypatch.setattr(
        _data_loader._host_coordination,
        "run_coordinated",
        lambda _stage, operation, *, timeout_ms: operation(),
    )
    monkeypatch.setattr(
        _data_loader,
        "_rolling_fragment_concurrent_allocation_reserve_bytes",
        lambda *_args, **_kwargs: 0,
    )
    monkeypatch.setattr(
        _data_loader.rolling_fragment_coordinator,
        "RollingFragmentPlanCoordinator",
        lambda **_kwargs: Coordinator(),
    )
    monkeypatch.setattr(_data_loader, "create_data_loader", lambda *_args, **_kwargs: loader)

    with pytest.raises(RuntimeError, match="invalid training length"):
        _data_loader.create_data_loader_for_training(
            config,
            sharding=object(),
            resume_step=None,
        )

    assert events == ["coordinator closed"]


def test_create_data_loader_for_training_validates_only_the_steps_after_a_sampler_reset(tmp_path, monkeypatch):
    config = _RollingDataPathConfig(
        rolling_fragment_catalog_path="catalog.json",
        rolling_fragment_epoch_plan_path="plan.json",
        rolling_fragment_cache_root=str(tmp_path),
        batch_size=4,
        model=types.SimpleNamespace(action_horizon=12),
        data=object(),
        rolling_fragment_cache_high_bytes=1,
        rolling_fragment_mandatory_free_bytes=0,
        rolling_fragment_reset_on_resume_step=99,
        num_train_steps=200,
        rolling_fragment_require_full_epoch=False,
    )
    catalog = types.SimpleNamespace(catalog_id="catalog")
    rolling_plan = types.SimpleNamespace(hosts=(object(),), epoch=1, plan_id="plan")
    validated_lengths = []
    coordinator_kwargs = {}

    class Coordinator:
        def start(self, **_kwargs):
            pass

        def sampling_spec(self):
            return object()

        def validate_training_length(self, **kwargs):
            validated_lengths.append(kwargs)

        def wait_until_ready(self, **_kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(_data_loader.jax, "process_count", lambda: 1)
    monkeypatch.setattr(_data_loader.jax, "process_index", lambda: 0)
    monkeypatch.setattr(
        _data_loader,
        "_load_and_validate_rolling_fragment_artifacts",
        lambda _config, *, plan_host_index: (catalog, rolling_plan),
    )
    monkeypatch.setattr(
        _data_loader._host_coordination,
        "run_coordinated",
        lambda _stage, operation, *, timeout_ms: operation(),
    )
    monkeypatch.setattr(
        _data_loader,
        "_rolling_fragment_concurrent_allocation_reserve_bytes",
        lambda *_args, **_kwargs: 0,
    )

    def make_coordinator(**kwargs):
        coordinator_kwargs.update(kwargs)
        return Coordinator()

    monkeypatch.setattr(_data_loader.rolling_fragment_coordinator, "RollingFragmentPlanCoordinator", make_coordinator)
    monkeypatch.setattr(_data_loader, "create_data_loader", lambda *_args, **_kwargs: object())

    _data_loader.create_data_loader_for_training(config, sharding=object(), resume_step=99)

    assert coordinator_kwargs["resume_step"] is None
    assert validated_lengths == [{"num_train_steps": 100, "require_full_epoch": False, "repeat_epochs": False}]


def test_create_data_loader_rejects_data_without_a_lerobot_dataset():
    config = types.SimpleNamespace(
        name="test_fake_data", data=_config.FakeDataConfig(), assets_dirs=pathlib.Path("/tmp"), model=None
    )

    with pytest.raises(ValueError, match="has no LeRobot dataset to train on"):
        _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=1)


def test_validation_dataset_reports_the_requested_trajectory_cap(monkeypatch):
    """Startup logging reads `len()` of the validation iterable; the cap is the only count known
    before iteration, since the split may hold fewer trajectories."""
    source = types.SimpleNamespace(iter_trajectories=lambda *args, **kwargs: iter(()))
    monkeypatch.setattr(_lerobot_loader, "create_lerobot_rl_dataset", lambda *args, **kwargs: source)

    dataset = _lerobot_loader.create_validation_dataset(
        _config.DataConfig(repo_id="fake", lerobot_dataset_class="robocoin"), action_horizon=4, num_val_trajectories=5
    )

    assert dataset is not None
    assert len(dataset) == 5


def _fake_create_validation_dataset(calls: list[dict[str, object]]):
    """Stand-in for `create_validation_dataset` that records the kwargs each call
    received and returns a distinct sentinel, so tests can assert on both how many
    times `build_validation_datasets` tried to build a dataset and what it asked for,
    without exercising the real LeRobot dataset construction machinery."""

    def _impl(
        data_config: _config.DataConfig,
        action_horizon: int,
        num_val_trajectories: int,
        *,
        max_starts_per_trajectory: int | None = None,
        include_images: bool = True,
        trajectory_decode_stride: _lerobot_loader.TrajectoryDecodeStride | None = None,
    ) -> object:
        del data_config, action_horizon, num_val_trajectories
        calls.append(
            {
                "max_starts_per_trajectory": max_starts_per_trajectory,
                "include_images": include_images,
                "trajectory_decode_stride": trajectory_decode_stride,
            }
        )
        return object()

    return _impl


def test_build_validation_datasets_dataset_t0_value_only_decodes_images(monkeypatch):
    """`mode="value_only"` builds only the value dataset, and for a dataset_t0 model that dataset
    decodes images by default, since every value forward reads `observation_video`."""
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(_lerobot_loader, "create_validation_dataset", _fake_create_validation_dataset(calls))

    result = _lerobot_loader.build_validation_datasets(
        _config.DataConfig(),
        action_horizon=10,
        num_trajectories=3,
        mode="value_only",
        expert_video_conditioning="dataset_t0",
    )

    assert result.value is not None
    assert result.video_samples is None
    assert len(calls) == 1
    assert calls[0]["include_images"] is True


def test_build_validation_datasets_dataset_t0_raises_without_images(monkeypatch):
    """A caller that explicitly disables image decode leaves no coherent forward for a
    dataset_t0 value model to run; this must raise at build time, not fail deep inside
    `_compute_value` at the first validation boundary. Checked for both modes that
    request value validation."""
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(_lerobot_loader, "create_validation_dataset", _fake_create_validation_dataset(calls))

    for mode in ("value_only", "value_and_video"):
        with pytest.raises(ValueError, match="dataset_t0"):
            _lerobot_loader.build_validation_datasets(
                _config.DataConfig(),
                action_horizon=10,
                num_trajectories=3,
                mode=mode,
                include_images=False,
                expert_video_conditioning="dataset_t0",
            )

    assert calls == []


def _prediction_video_image_view() -> image_view_config.ImageViewConfig:
    return image_view_config.ImageViewConfig(
        output_key="prediction_video",
        camera_layout=("cam_a", "cam_b", "cam_c"),
        composite_height=4,
        composite_width=4,
        offsets=(0.0,),
    )


def _observation_video_image_view() -> image_view_config.ImageViewConfig:
    return image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("cam_a", "cam_b", "cam_c"),
        composite_height=4,
        composite_width=4,
        offsets=(0.0,),
    )


def test_build_validation_datasets_builds_video_samples_from_the_prediction_video_view(monkeypatch):
    """A `prediction_video` image view supplies the ground-truth frames the video-samples dataset needs."""
    data_config = _config.DataConfig(image_views=(_observation_video_image_view(), _prediction_video_image_view()))
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(_lerobot_loader, "create_validation_dataset", _fake_create_validation_dataset(calls))

    result = _lerobot_loader.build_validation_datasets(
        data_config,
        action_horizon=10,
        num_trajectories=3,
        mode="value_and_video",
        expert_video_conditioning="dataset_t0",
    )

    assert result.value is not None
    assert result.video_samples is not None
    assert len(calls) == 2
    assert calls[0]["include_images"] is True
    assert calls[1]["include_images"] is True


def test_build_validation_datasets_disabled_mode_never_builds_or_raises():
    """`mode="disabled"` (or num_trajectories=0) must short-circuit before either guard
    runs, even for an otherwise-incoherent dataset_t0 + include_images=False request with no
    ground-truth view — the guards only govern modes that actually request validation."""
    result = _lerobot_loader.build_validation_datasets(
        _config.DataConfig(),
        action_horizon=10,
        num_trajectories=3,
        mode="disabled",
        include_images=False,
        expert_video_conditioning="dataset_t0",
    )
    assert result.value is None
    assert result.video_samples is None


def test_build_validation_datasets_raises_without_include_images_for_joint_model_without_dataset_t0(monkeypatch):
    """Mirrors the dataset_t0 raise above for a non-dataset_t0 joint model: a caller that
    explicitly disables image decode leaves no coherent value forward to run, and this must
    raise at build time rather than fail deep inside `compute_value`."""
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(_lerobot_loader, "create_validation_dataset", _fake_create_validation_dataset(calls))

    with pytest.raises(ValueError, match="observation_video"):
        _lerobot_loader.build_validation_datasets(
            _config.DataConfig(image_views=(_observation_video_image_view(),)),
            action_horizon=10,
            num_trajectories=3,
            mode="value_only",
            include_images=False,
        )

    assert calls == []


def test_build_validation_datasets_raises_without_video_ground_truth(monkeypatch):
    """A config requesting video validation without a `prediction_video` image view has no ground truth —
    `mode="value_and_video"` and `mode="video_only"` must both raise at build time, naming the view.
    `mode="video_only"` never runs the value branch, so the raise must fire before any dataset
    construction there; `mode="value_and_video"` does run the (unaffected, non-joint) value
    branch first, so only the video-branch call is skipped."""
    for mode in ("value_and_video", "video_only"):
        calls: list[dict[str, object]] = []
        monkeypatch.setattr(_lerobot_loader, "create_validation_dataset", _fake_create_validation_dataset(calls))
        with pytest.raises(ValueError, match=r"'prediction_video' image view"):
            _lerobot_loader.build_validation_datasets(
                _config.DataConfig(),
                action_horizon=10,
                num_trajectories=3,
                mode=mode,
            )
        expected_calls = 1 if mode == "value_and_video" else 0
        assert len(calls) == expected_calls


def test_epoch_handoff_drains_iterator_and_workers_before_rebuilding(monkeypatch):
    events = []
    config = types.SimpleNamespace(rolling_fragment_repeat_epochs=True)
    coordinator = types.SimpleNamespace(epoch_complete=True, epoch=2, close=lambda: events.append("coordinator"))
    loader = types.SimpleNamespace(close=lambda: events.append("workers"))
    iterator = types.SimpleNamespace(close=lambda: events.append("iterator"))

    def create(next_config, **kwargs):
        assert next_config is config
        assert kwargs["resume_step"] is None
        assert kwargs["rolling_epoch"] == 3
        events.append("next epoch")
        return "next loader", "next coordinator"

    monkeypatch.setattr(_data_loader, "create_data_loader_for_training", create)
    result = _data_loader.advance_rolling_fragment_epoch(
        config,
        sharding=None,
        data_iterator=iterator,
        data_loader=loader,
        coordinator=coordinator,
    )
    assert events == ["iterator", "workers", "coordinator", "next epoch"]
    assert result == ("next loader", "next coordinator")
    coordinator.epoch_complete = False
    with pytest.raises(ValueError, match="acknowledged"):
        _data_loader.advance_rolling_fragment_epoch(
            config,
            sharding=None,
            data_iterator=iterator,
            data_loader=loader,
            coordinator=coordinator,
        )
    assert len(events) == 4


def test_a_latent_producer_keeps_its_plan_hosts_and_skips_the_training_length_check_at_an_epoch_handoff(monkeypatch):
    config = types.SimpleNamespace(rolling_fragment_repeat_epochs=True)
    coordinator = types.SimpleNamespace(epoch_complete=True, epoch=0, close=lambda: None)
    closable = types.SimpleNamespace(close=lambda: None)
    calls = []
    monkeypatch.setattr(
        _data_loader,
        "create_data_loader_for_training",
        lambda next_config, **kwargs: calls.append(kwargs) or (closable, coordinator),
    )
    for offset in (None, 8):
        _data_loader.advance_rolling_fragment_epoch(
            config,
            sharding=None,
            data_iterator=closable,
            data_loader=closable,
            coordinator=coordinator,
            latent_producer_plan_host_offset=offset,
        )
    assert [(call["latent_producer_plan_host_offset"], call["validate_training_length"]) for call in calls] == [
        (None, True),
        (8, False),
    ]


@pytest.mark.parametrize("without_replacement", [False, True])
def test_lerobot_rl_loader_with_joint_sampler_never_yields_a_partial_batch(monkeypatch, without_replacement):
    local_batch_size = 8
    num_samples = 4 * local_batch_size + 5

    class _JointStub:
        _sub_lengths = (num_samples,)
        _sub_offsets = (0,)
        _sub_weights_normalized = (1.0,)

        def __len__(self):
            return num_samples

        def __getitem__(self, index):
            return {"actions": np.full((3,), index, dtype=np.float32)}

        make_sampler = joint_lerobot_dataset.JointLeRobotDataset.make_sampler

    monkeypatch.setattr(_lerobot_loader, "create_lerobot_rl_dataset", lambda *_args, **_kwargs: _JointStub())
    monkeypatch.setattr(_lerobot_loader, "transform_dataset", lambda dataset, *_args, **_kwargs: dataset)

    loader = _lerobot_loader.create_lerobot_rl_data_loader(
        _config.DataConfig(rl_mode=True),
        action_horizon=3,
        batch_size=local_batch_size,
        shuffle=True,
        num_batches=10,
        joint_sampler_without_replacement=without_replacement,
    )
    batches = list(loader)

    assert len(batches) == 10
    assert all(batch["actions"].shape[0] == local_batch_size for batch in batches)


def test_the_robocoin_dispatch_forwards_the_right_base_placement():
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path="gs://bucket/table.parquet")
    data_config = _config.DataConfig(
        lerobot_dataset_class="robocoin", lerobot_datasets=(), robocoin_right_base_placement=placement
    )

    with mock.patch.object(robocoin_lerobot_dataset, "RoboCOINLeRobotDataset", autospec=True) as dataset_class:
        _lerobot_loader.create_lerobot_rl_dataset(
            data_config,
            action_horizon=30,
            include_images=False,
            verify_composite_paths=False,
        )

    assert dataset_class.call_args.kwargs["right_base_placement"] is placement


# =============================================================================
# Dataset cache keys: the state-history field and contract
# =============================================================================


def _cache_key_field_names(canonical_dataclass: tuple) -> list[str]:
    return [name for name, _ in canonical_dataclass[3]]


def test_a_field_marked_omit_if_default_enters_the_cache_key_only_when_set():
    @dataclasses.dataclass(frozen=True)
    class Factory:
        repo_id: str
        lags: tuple[float, ...] = dataclasses.field(default=(), metadata={"dataset_cache_key": "omit_if_default"})

    canonical = _lerobot_loader._canonical_dataset_cache_key_value

    assert _cache_key_field_names(canonical(Factory("a"))) == ["repo_id"]
    assert _cache_key_field_names(canonical(Factory("a", lags=(0.1,)))) == ["repo_id", "lags"]
    assert canonical(Factory("a", lags=())) == canonical(Factory("a"))
    assert canonical(Factory("a", lags=(0.1,))) != canonical(Factory("a", lags=(0.2,)))


def test_omit_if_default_without_a_plain_default_raises():
    @dataclasses.dataclass(frozen=True)
    class Factory:
        lags: tuple[float, ...] = dataclasses.field(
            default_factory=tuple, metadata={"dataset_cache_key": "omit_if_default"}
        )

    with pytest.raises(TypeError, match=r"Factory\.lags"):
        _lerobot_loader._canonical_dataset_cache_key_value(Factory())


def test_an_unknown_cache_key_marker_raises():
    @dataclasses.dataclass(frozen=True)
    class Factory:
        value: int = dataclasses.field(default=0, metadata={"dataset_cache_key": "sometimes"})

    with pytest.raises(ValueError, match="sometimes"):
        _lerobot_loader._canonical_dataset_cache_key_value(Factory())


def test_robocoin_without_a_right_base_placement_keeps_its_dataset_cache_key():
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path="gs://bucket/table.parquet")
    plain_factory = RoboCoinLeRobotDataConfig(discover_root="gs://bucket/robocoin")
    placed_factory = dataclasses.replace(plain_factory, right_base_placement=placement)
    plain_data_config = _config.DataConfig(lerobot_dataset_class="robocoin")
    placed_data_config = dataclasses.replace(plain_data_config, robocoin_right_base_placement=placement)

    assert "right_base_placement" not in repr(canonical(plain_factory))
    assert "right_base_placement" not in repr(canonical(plain_data_config))
    assert canonical(plain_factory) != canonical(placed_factory)
    assert canonical(plain_data_config) != canonical(placed_data_config)
    assert "sdk_cohort" in repr(canonical(placed_data_config))


_LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE = (0.935, 0.008, 0.0)
_LEGACY_TROSSEN_GRASP_POINT = (0.148, 0.0, 0.0)
_LEGACY_AGILEX_GRASP_POINT = (0.0, 0.0, 0.1317)


def test_fineart_enters_its_applied_arm_geometry_in_the_dataset_cache_key_only_when_it_is_not_the_legacy_one(
    monkeypatch,
):
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    estimated = FineArtLeRobotDataConfig(discover_root="/data/fineart")
    audited = dataclasses.replace(estimated, arm_placement="audited")

    def cache_key(factory, right_base_in_left_base: tuple, grasp_point_in_link6: tuple) -> object:
        monkeypatch.setattr(fineart_lerobot_dataset, "AUDITED_RIGHT_BASE_IN_LEFT_BASE_M", right_base_in_left_base)
        monkeypatch.setattr(unified_state_action_spaces, "TROSSEN_WXAI_GRASP_POINT_IN_LINK6", grasp_point_in_link6)
        return canonical(factory)

    legacy_audited_key = cache_key(audited, _LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, _LEGACY_TROSSEN_GRASP_POINT)
    legacy_estimated_key = cache_key(estimated, _LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, _LEGACY_TROSSEN_GRASP_POINT)

    assert "applied_arm_geometry" not in repr(legacy_audited_key)
    assert "applied_arm_geometry" not in repr(legacy_estimated_key)
    assert cache_key(audited, (0.915, 0.0, 0.0), _LEGACY_TROSSEN_GRASP_POINT) != legacy_audited_key
    assert cache_key(audited, _LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, (0.156062, 0.0, 0.0)) != legacy_audited_key
    assert cache_key(estimated, (0.915, 0.0, 0.0), _LEGACY_TROSSEN_GRASP_POINT) == legacy_estimated_key
    assert cache_key(estimated, _LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, (0.156062, 0.0, 0.0)) != legacy_estimated_key


def test_the_agilex_grasp_point_enters_the_dataset_cache_key_of_the_loaders_that_project_through_it(monkeypatch):
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    robocoin = RoboCoinLeRobotDataConfig(discover_root="gs://bucket/robocoin")
    robomind2_with_agilex = RoboMind2LeRobotDataConfig(discover_root="/data/robomind2", setups=("agilex", "franka"))
    robomind2_franka_only = RoboMind2LeRobotDataConfig(discover_root="/data/robomind2", setups=("franka",))

    def cache_key(factory, grasp_point_in_link6: tuple) -> object:
        monkeypatch.setattr(agilex_aloha_kinematics, "GRASP_POINT_IN_LINK6", np.array(grasp_point_in_link6))
        return canonical(factory)

    for factory in (robocoin, robomind2_with_agilex):
        legacy_key = cache_key(factory, _LEGACY_AGILEX_GRASP_POINT)
        assert "applied_arm_geometry" not in repr(legacy_key)
        assert cache_key(factory, (0.0, 0.0, 0.13503)) != legacy_key
    assert cache_key(robomind2_franka_only, (0.0, 0.0, 0.13503)) == cache_key(
        robomind2_franka_only, _LEGACY_AGILEX_GRASP_POINT
    )


def test_the_applied_arm_geometry_reaches_the_cache_key_of_a_joint_config_through_its_sub_dataset_factories(
    monkeypatch,
):
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    sub_spec = _config.JointLeRobotSubSpec(factory=RoboCoinLeRobotDataConfig(discover_root="gs://bucket/robocoin"))
    joint = _config.JointLeRobotDataConfig(repo_id="joint", sub_datasets=(sub_spec,))

    monkeypatch.setattr(agilex_aloha_kinematics, "GRASP_POINT_IN_LINK6", np.array(_LEGACY_AGILEX_GRASP_POINT))
    legacy_key = canonical(joint)
    monkeypatch.setattr(agilex_aloha_kinematics, "GRASP_POINT_IN_LINK6", np.array((0.0, 0.0, 0.13503)))

    assert "applied_arm_geometry" not in repr(legacy_key)
    assert canonical(joint) != legacy_key


def test_the_molmo_yam_default_rig_enters_the_dataset_cache_key_only_when_it_is_not_the_legacy_one(monkeypatch):
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    projected = MolmoYamLeRobotDataConfig(discover_root="gs://bucket/molmo_yam", apply_forward_kinematics=True)
    unprojected = MolmoYamLeRobotDataConfig(discover_root="gs://bucket/molmo_yam")
    worldengine = WorldEngineLeRobotDataConfig(discover_root="gs://bucket/worldengine", apply_forward_kinematics=True)

    def cache_key(factory, right_base_y: float) -> object:
        rig = dataclasses.replace(
            yam_kinematics.MOLMO_YAM_EEF_CALIBRATION, right_base_position=np.array([0.0, right_base_y, 0.0])
        )
        monkeypatch.setattr(yam_kinematics, "MOLMO_YAM_EEF_CALIBRATION", rig)
        return canonical(factory)

    legacy_key = cache_key(projected, -0.505)

    assert "applied_arm_geometry" not in repr(legacy_key)
    assert cache_key(projected, -0.50) != legacy_key
    assert "molmo_yam_default_right_base_m" in repr(cache_key(projected, -0.50))
    for factory in (unprojected, worldengine):
        assert cache_key(factory, -0.50) == cache_key(factory, -0.505)


def test_the_worldengine_audited_spacing_enters_the_dataset_cache_key_only_when_it_is_not_the_legacy_one(monkeypatch):
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    estimated = WorldEngineLeRobotDataConfig(discover_root="gs://bucket/worldengine", apply_forward_kinematics=True)
    audited = dataclasses.replace(
        estimated, arm_placement="audited", arm_geometry_table_path="gs://bucket/worldengine_table.parquet"
    )

    def cache_key(factory, audited_spacing_m: float) -> object:
        monkeypatch.setattr(worldengine_data_config, "AUDITED_RIGHT_BASE_SPACING_M", audited_spacing_m)
        return canonical(factory)

    legacy_key = cache_key(audited, 0.80)

    assert "applied_arm_geometry" not in repr(legacy_key)
    assert cache_key(audited, 0.77) != legacy_key
    assert "worldengine_audited_right_base_spacing_m" in repr(cache_key(audited, 0.77))
    assert cache_key(estimated, 0.77) == cache_key(estimated, 0.80)


def test_a_factory_embedding_a_data_config_hashes_as_if_the_history_field_did_not_exist():
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    legacy = _config.FakeDataConfig(base_config=_config.DataConfig())
    with_history = _config.FakeDataConfig(base_config=_config.DataConfig(state_history_lag_seconds=(0.1,)))

    assert "state_history_lag_seconds" not in repr(canonical(legacy))
    assert "state_history_lag_seconds" in repr(canonical(with_history))
    assert canonical(legacy) != canonical(with_history)


@pytest.mark.parametrize(
    ("field_name", "set_value"),
    [
        ("action_history_steps", 2),
        ("state_history_lag_rounding", "nearest_frame"),
        ("hifi_umi_gripper_axes", "toward_wrist_camera"),
        ("argus_step_table_path", "/argus/step_tables/abc.npz"),
        ("flora_step_table_path", "/flora/step_tables/abc.npz"),
        ("flora_step_probability", 0.8),
        ("flora_step_returns", True),
        ("now_next_prompts", True),
        ("now_next_step_rule", "covering_step_only"),
        ("agibot_beta_drop_frames_without_future_terminal_label", False),
        ("molmo_yam_episode_calibration_table_path", "/tables/abc_rig_table.parquet"),
        ("molmo_yam_episode_calibration_table_statuses", ("VERIFIED_CAMERA",)),
    ],
)
def test_fields_added_to_the_data_config_enter_the_cache_key_only_when_set(field_name, set_value):
    canonical = _lerobot_loader._canonical_dataset_cache_key_value

    assert field_name not in repr(canonical(_config.DataConfig()))
    assert field_name in repr(canonical(dataclasses.replace(_config.DataConfig(), **{field_name: set_value})))


def test_the_abc_subtask_annotated_episodes_option_enters_a_joint_cache_key_only_when_set():
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="leaf", repo_id="leaf", weight=1.0, root="/data/leaf")

    def joint_factory(**abc_fields) -> _config.JointLeRobotDataConfig:
        abc = AbcLeRobotDataConfig(datasets=(spec,), **abc_fields)
        sub_spec = _config.JointLeRobotSubSpec(factory=abc)
        return _config.JointLeRobotDataConfig(repo_id="joint", sub_datasets=(sub_spec,))

    assert "subtask_annotated_episodes_only" not in repr(canonical(joint_factory()))
    assert canonical(joint_factory(subtask_annotated_episodes_only=False)) == canonical(joint_factory())
    assert "subtask_annotated_episodes_only" in repr(canonical(joint_factory(subtask_annotated_episodes_only=True)))


def test_the_abc_rig_table_enters_a_joint_cache_key_only_when_set():
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="leaf", repo_id="leaf", weight=1.0, root="/data/leaf")

    def joint_factory(**abc_fields) -> _config.JointLeRobotDataConfig:
        abc = AbcLeRobotDataConfig(datasets=(spec,), **abc_fields)
        sub_spec = _config.JointLeRobotSubSpec(factory=abc)
        return _config.JointLeRobotDataConfig(repo_id="joint", sub_datasets=(sub_spec,))

    default_key = repr(canonical(joint_factory()))
    rig_table_key = repr(
        canonical(
            joint_factory(
                apply_forward_kinematics=True,
                rig_table_path="/tables/abc_rig_table.parquet",
                rig_table_statuses=("VERIFIED_CAMERA",),
            )
        )
    )

    assert "rig_table" not in default_key
    assert "rig_table_path" in rig_table_key
    assert "rig_table_statuses" in rig_table_key


def test_the_tile_aspect_crop_keeps_its_cache_key_and_the_frame_aspect_crop_adds_its_geometry():
    canonical = _lerobot_loader._canonical_dataset_cache_key_value

    assert "geometry" not in repr(canonical(image_view_config.CameraCropConfig()))
    assert "geometry" in repr(canonical(image_view_config.CameraCropConfig(geometry="frame_aspect")))


def _legacy_dataset_cache_key(config, *, catalog_id: str, plan_id: str, process_index: int, action_horizon: int) -> str:
    """The key as it was computed before configs could carry a state-history contract."""
    payload = (
        _lerobot_loader._LEROBOT_DATASET_CACHE_VERSION,
        config.name,
        catalog_id,
        plan_id,
        process_index,
        action_horizon,
        _lerobot_loader._canonical_dataset_cache_key_value(config.data),
    )
    return hashlib.sha256(repr(payload).encode()).hexdigest()


def _cache_key(config, **kwargs) -> str:
    """The dataset cache key of a stand-in training config's run."""
    return _lerobot_loader.build_lerobot_dataset_cache_key(
        config.name, config.data, config.model.expert_state_history_contract, **kwargs
    )


def _cache_key_for_model(model, data) -> str:
    return _cache_key(
        types.SimpleNamespace(name="config", model=model, data=data),
        catalog_id="catalog",
        plan_id="plan",
        process_index=3,
        action_horizon=30,
    )


def test_a_config_without_a_state_history_contract_keeps_its_dataset_cache_key():
    data = _config.FakeDataConfig(base_config=_config.DataConfig())
    legacy_key = _legacy_dataset_cache_key(
        types.SimpleNamespace(name="config", data=data),
        catalog_id="catalog",
        plan_id="plan",
        process_index=3,
        action_horizon=30,
    )
    no_contract = mock.Mock(spec=_joint_config.JointVideoModelConfig, expert_state_history_contract=None)

    assert _cache_key_for_model(no_contract, data) == legacy_key


def test_the_dataset_cache_key_binds_the_state_history_contract():
    data = _config.FakeDataConfig(base_config=_config.DataConfig())
    contract = _joint_config.StateHistoryLayout("legacy_by_lag", (0.1, 0.2)).data_contract()

    def key(contract_of_model) -> str:
        model = mock.Mock(spec=_joint_config.JointVideoModelConfig, expert_state_history_contract=contract_of_model)
        return _cache_key_for_model(model, data)

    assert key(contract) != key(None)
    assert key(dict(contract)) == key(contract)
    assert key({**contract, "lag_seconds": [0.1, 0.3]}) != key(contract)
    assert key({**contract, "row_order": "oldest_first"}) != key(contract)
    assert key({**contract, "is_pad_key": "other_mask"}) != key(contract)


# =============================================================================
# The normalization stage shared with the statistics tools
# =============================================================================


@dataclasses.dataclass(frozen=True)
class _TraceTransform(_transforms.DataTransformFn):
    label: str

    def __call__(self, data):
        return {**data, "trace": [*data.get("trace", []), self.label]}


def _data_config_with_state_statistics(**fields) -> _config.DataConfig:
    return _config.DataConfig(
        repo_id="repo",
        asset_id="asset",
        norm_stats={"state": _normalize.NormStats(mean=np.full(4, 1.0), std=np.full(4, 2.0))},
        repack_transforms=_transforms.Group(inputs=[_TraceTransform("repack")]),
        data_transforms=_transforms.Group(inputs=[_TraceTransform("data")]),
        model_transforms=_transforms.Group(inputs=[_TraceTransform("model")]),
        skip_norm_mask={"state": (3,)},
        clip_normalized_bounds={"state": (-1.0, 1.0)},
        **fields,
    )


def _apply_all(transforms_to_apply, data):
    for transform in transforms_to_apply:
        data = transform(data)
    return data


def test_the_input_pipeline_normalizes_and_clips_exactly_as_the_shared_stage_does():
    data_config = _data_config_with_state_statistics()
    pipeline = _lerobot_loader._input_transforms(data_config, skip_norm_stats=False)
    stage = _lerobot_loader.normalize_and_clip_transforms(data_config, norm_stats=data_config.norm_stats)
    sample = {"state": np.array([[9.0, -4.0, 1.5, 7.0], [1.0, 1.0, 1.0, 1.0]]), "state_history": np.full((2, 4), 6.0)}

    assert [type(transform) for transform in pipeline] == [
        _TraceTransform,
        _TraceTransform,
        _transforms.Normalize,
        _transforms.Clip,
        _TraceTransform,
    ]
    assert [type(transform) for transform in stage] == [_transforms.Normalize, _transforms.Clip]
    from_pipeline = _apply_all(pipeline[2:4], dict(sample))
    from_stage = _apply_all(stage, dict(sample))
    for key in ("state", "state_history"):
        np.testing.assert_array_equal(from_pipeline[key], from_stage[key])
    assert np.abs(from_stage["state"]).max() == 1.0
    assert from_stage["state"][0, 3] == pytest.approx(1.0)


def test_the_shared_stage_clips_only_when_the_data_config_has_bounds():
    data_config = dataclasses.replace(_data_config_with_state_statistics(), clip_normalized_bounds=None)

    stage = _lerobot_loader.normalize_and_clip_transforms(data_config, norm_stats=data_config.norm_stats)
    pipeline = _lerobot_loader._input_transforms(data_config, skip_norm_stats=False)

    assert [type(transform) for transform in stage] == [_transforms.Normalize]
    assert [type(transform) for transform in pipeline] == [
        _TraceTransform,
        _TraceTransform,
        _transforms.Normalize,
        _TraceTransform,
    ]


def test_the_input_pipeline_keeps_its_missing_statistics_checks():
    without_statistics = dataclasses.replace(_data_config_with_state_statistics(), norm_stats=None)
    sample = {"state": np.array([5.0, 5.0, 5.0, 5.0])}

    with pytest.raises(ValueError, match="Normalization stats not found"):
        _lerobot_loader._input_transforms(without_statistics, skip_norm_stats=False)
    for tolerant_config, skip_norm_stats in (
        (without_statistics, True),
        (dataclasses.replace(without_statistics, repo_id="fake"), False),
    ):
        (_, _, normalize, *_) = _lerobot_loader._input_transforms(tolerant_config, skip_norm_stats=skip_norm_stats)
        assert isinstance(normalize, _transforms.Normalize)
        np.testing.assert_array_equal(normalize(dict(sample))["state"], sample["state"])


@pytest.mark.parametrize(
    ("lerobot_dataset_class", "module_name", "class_name", "config_overrides", "forwarded_arguments"),
    [
        (
            "fineart",
            "optimist_data.fineart_lerobot_dataset",
            "FineArtLeRobotDataset",
            {"fineart_arm_placement": "audited"},
            {"arm_placement": "audited"},
        ),
        (
            "molmo_yam",
            "optimist_data.molmo_yam_lerobot_dataset",
            "MolmoYamLeRobotDataset",
            {"molmo_yam_right_base_spacing_m": 0.782},
            {"right_base_spacing_m": 0.782},
        ),
        (
            "hifi_umi",
            "optimist_data.hifi_umi_lerobot_dataset",
            "HifiUmiLeRobotDataset",
            {"hifi_umi_gripper_axes": "toward_wrist_camera"},
            {"gripper_axes": "toward_wrist_camera"},
        ),
    ],
)
def test_lerobot_rl_dataset_dispatch_forwards_the_geometry_selection_to_the_loader(
    lerobot_dataset_class: str,
    module_name: str,
    class_name: str,
    config_overrides: dict[str, Any],
    forwarded_arguments: dict[str, Any],
):
    module = importlib.import_module(module_name)
    data_config = _config.DataConfig(
        lerobot_dataset_class=lerobot_dataset_class, lerobot_datasets=(), **config_overrides
    )
    with mock.patch.object(module, class_name, autospec=True) as dataset_class:
        _lerobot_loader.create_lerobot_rl_dataset(
            data_config,
            action_horizon=30,
            include_images=False,
            verify_composite_paths=False,
        )
    dataset_class.assert_called_once()
    for argument, value in forwarded_arguments.items():
        assert dataset_class.call_args.kwargs[argument] == value


def test_the_per_dataset_delay_and_row_rate_enter_a_joint_cache_key_only_when_set():
    canonical = _lerobot_loader._canonical_dataset_cache_key_value

    def joint_factory(**spec_fields) -> _config.JointLeRobotDataConfig:
        spec = lerobot_rl_dataset.LeRobotDatasetSpec(
            name="leaf", repo_id="leaf", weight=1.0, root="/data/leaf", **spec_fields
        )
        sub_spec = _config.JointLeRobotSubSpec(factory=AbcLeRobotDataConfig(datasets=(spec,)))
        return _config.JointLeRobotDataConfig(repo_id="joint", sub_datasets=(sub_spec,))

    plain_key = repr(canonical(joint_factory()))

    assert "commanded_action_delay_s" not in plain_key
    assert "row_rate_hz" not in plain_key
    assert "commanded_action_delay_s" in repr(canonical(joint_factory(commanded_action_delay_s=0.0)))
    assert "row_rate_hz" in repr(canonical(joint_factory(row_rate_hz=60.0)))


def test_the_joint_options_added_with_flora_step_prompts_enter_a_cache_key_only_when_set():
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="leaf", repo_id="leaf", weight=1.0, root="/data/leaf")
    sub_specs = (_config.JointLeRobotSubSpec(factory=AbcLeRobotDataConfig(datasets=(spec,))),)

    def joint_key(**fields) -> str:
        return repr(canonical(_config.JointLeRobotDataConfig(repo_id="joint", sub_datasets=sub_specs, **fields)))

    plain_key = joint_key()
    # The Flora table directory, its tables and their draw probability are only valid set together.
    set_fields = (
        {"flora_step_tables_dir": "/flora", "flora_step_tables": frozenset({"fineart"}), "flora_step_probability": 0.8},
        {"now_next_prompts": True},
        {"now_next_prompts": True, "now_next_step_rule": "covering_step_only"},
        {"resolved_datasets_path": "/plans/resolved-datasets.json"},
        {"commanded_action_delays": "measured"},
        {"argus_step_tables": frozenset({"abc"})},
    )

    for fields in set_fields:
        for field_name in fields:
            assert f"'{field_name}'" not in plain_key
            assert f"'{field_name}'" in joint_key(**fields), field_name
    assert joint_key(commanded_action_delays="built_in") == plain_key


def test_reading_abc_without_its_timing_sidecar_stays_out_of_the_cache_key():
    canonical = _lerobot_loader._canonical_dataset_cache_key_value
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="leaf", repo_id="leaf", weight=1.0, root="/data/leaf")

    def abc_key(**abc_fields) -> object:
        return canonical(AbcLeRobotDataConfig(datasets=(spec,), **abc_fields))

    assert abc_key(reads_without_episode_timing=True) == abc_key()
    assert "read_double_rate_episodes" not in repr(abc_key())
    assert "read_double_rate_episodes" in repr(abc_key(read_double_rate_episodes=True))
    assert "episode_exclusions_path" not in repr(abc_key())
    assert "episode_exclusions_path" in repr(abc_key(episode_exclusions_path="/exclusions.json"))
