"""Joint dataset sampling on restart and cache identity for rolling producers."""

import itertools
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from optimist.training import config as _config
from optimist.training import data_loader as _data_loader
from optimist_data import joint_lerobot_dataset as _joint
from optimist_data import lerobot_loader as _loader


@pytest.fixture(params=[False, True], ids=["weighted", "permutation"])
def without_replacement(request):
    return request.param


@pytest.fixture
def read_batches(monkeypatch, without_replacement):
    # Two hosts, four rows per local batch. Of 19 rows, the last three form one worker
    # microbatch and one partial microbatch. Neither contributes to the next epoch.
    rows = [{"row": i} for i in range(19)]
    dataset = _joint.JointLeRobotDataset([rows[:7], rows[7:]], [3, 1])
    monkeypatch.setattr(_loader, "create_lerobot_rl_dataset", lambda *a, **kw: dataset)
    monkeypatch.setattr(_loader, "transform_dataset", lambda base, *a, **kw: base)
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(jax, "make_array_from_process_local_data", lambda _, values: values)
    config = SimpleNamespace(
        latent_queue=None,
        rolling_fragment_catalog_path=None,
        data=SimpleNamespace(create=lambda *_: SimpleNamespace(lerobot_dataset_class="joint")),
        model=SimpleNamespace(action_horizon=1),
        assets_dirs=(),
        seed=123,
        batch_size=8,
        num_workers=0,
        prefetch_factor=2,
        dataloader_worker_batch_size=2,
        joint_sampler_without_replacement=without_replacement,
        data_loader_shared_array_directory=None,
        data_loader_shared_array_minimum_free_bytes=0,
        data_loader_dataset_cache_directory=None,
        data_loader_dataset_cache_mirror=None,
    )

    def read(rank: int, count: int, *, resume_step: int | None = None) -> list[tuple[int, ...]]:
        monkeypatch.setattr(jax, "process_index", lambda: rank)
        loader, _ = _data_loader.create_data_loader_for_training(config, sharding=object(), resume_step=resume_step)
        try:
            assert loader.dataset_size == len(rows)
            batches = [tuple(batch["row"].tolist()) for batch in itertools.islice(loader, count)]
            assert loader.dataset_size == len(rows)
            return batches
        finally:
            loader.close()

    return read


@pytest.mark.parametrize("rank", [0, 1])
def test_first_pass_keeps_original_rank_stream(read_batches, without_replacement, rank):
    draws = np.asarray(read_batches(rank, 4)).ravel()
    original = np.random.default_rng(123 + rank)
    if without_replacement:
        np.testing.assert_array_equal(draws, original.permutation(19)[:16])
    else:
        # Check source IDs independently of the local draws. The first source has 7 rows and 3/4 weight.
        np.testing.assert_array_equal(draws < 7, original.random(16) < 0.75)


def test_passes_are_repeatable_and_do_not_replay_other_ranks(read_batches):
    epochs = set()
    for rank in range(2):
        stream = read_batches(rank, 12)
        assert stream == read_batches(rank, 12)
        epochs.update(itertools.batched(stream, 4))
    assert len(epochs) == 6


@pytest.mark.parametrize("resume_step", [0, 3, 5, 7])
def test_restart_resumes_after_last_consumed_batch_on_each_rank(read_batches, resume_step):
    for rank in range(2):
        uninterrupted = read_batches(rank, 12)
        next_batch = resume_step + 1
        assert read_batches(rank, 12 - next_batch, resume_step=resume_step) == uninterrupted[next_batch:]


def test_resumed_sampler_length_is_the_remaining_draws_then_a_full_epoch(without_replacement):
    dataset = _joint.JointLeRobotDataset([list(range(7)), list(range(12))], [3, 1])
    sampler = dataset.make_sampler(num_samples=19, seed=91, without_replacement=without_replacement)
    # Four complete batches per epoch. Resume midway through the second epoch.
    sampler.resume_after_batches(6, local_batch_size=4)
    assert len(sampler) == len(list(sampler)) == 11
    assert len(sampler) == len(list(sampler)) == 19


def test_rolling_recipes_have_stable_host_specific_reader_cache_keys():
    def key(config, host: int) -> str:
        return _loader.build_lerobot_dataset_cache_key(
            config.name,
            config.data,
            config.model.expert_state_history_contract,
            catalog_id="catalog",
            plan_id="plan",
            process_index=host,
            action_horizon=config.model.action_horizon,
        )

    recipes = [
        config
        for config in _config._CONFIGS
        if config.rolling_fragment_catalog_path is not None and config.data_loader_dataset_cache_directory is not None
    ]
    assert recipes
    for config in recipes:
        host_zero = key(config, 0)
        assert host_zero == key(config, 0)
        assert host_zero != key(config, 1)
