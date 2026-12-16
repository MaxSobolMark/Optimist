"""Tests for `compute_expert_proprio_stats`: which samples feed the statistics, how they are read, what is written."""

from collections.abc import Mapping, Sequence
import dataclasses
import json
import pathlib
import pickle
import types
from typing import Any
from unittest import mock

import jax
import numpy as np
import pytest
import torch

from optimist.training import config as _config
from optimist.training.config.configs import maxdiffusion_mot_config_available
from optimist.video_prediction.joint import model_testing
from optimist.video_prediction.joint import umi_proprio as _umi_proprio
import optimist.video_prediction.joint.config as _joint_config
from optimist_core import gcs_download
from optimist_core import normalize as _normalize
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as _spaces
from optimist_data import dataset_shard_inventory
from optimist_data import lerobot_composite_video
from optimist_data import lerobot_loader as _lerobot_loader
from optimist_data import lerobot_rl_dataset
from optimist_data import lerobot_rl_dataset_testing as loader_testing
from optimist_data import lerobot_shared_array
from optimist_data import molmo_yam_lerobot_dataset
from optimist_data.data_configs.molmo_yam import MolmoYamLeRobotDataConfig
from optimist_data.rolling_fragments import plan as rolling_fragment_plan

# =============================================================================
# Expert-proprio statistics: which samples, how they are read, what is written
# =============================================================================

_EPISODE_FRAMES = 1000


@pytest.fixture
def proprio_stats():
    from scripts import compute_expert_proprio_stats as module

    return module


def _apply_all(transforms_to_apply, data):
    for transform in transforms_to_apply:
        data = transform(data)
    return data


def _object(name: str) -> gcs_download.GcsObjectRef:
    return gcs_download.GcsObjectRef(bucket="bucket", object_name=name, generation=1, size_bytes=10)


def _synthetic_catalog(
    starts_by_source: Mapping[tuple[int, ...], Sequence[Sequence[int]]],
    *,
    upsampled: Mapping[tuple[int, ...], Mapping[int, Sequence[int]]] | None = None,
    max_transitions_per_fragment: int = 512,
) -> rolling_fragment_plan.FragmentCatalog:
    """A raw-online catalog whose source `s` has the episode-local starts `starts_by_source[s][p]` in episode `p`.

    Episode `p` begins at frame `p * _EPISODE_FRAMES`. `upsampled` gives the local starts to copy once more.
    """
    sources = []
    starts: dict = {}
    episode_starts: dict = {}
    observations: dict = {}
    payloads: dict = {}
    extra_copy_starts: dict = {}
    for source_id, episodes in starts_by_source.items():
        name = "_".join(map(str, source_id))
        sources.append(
            rolling_fragment_plan.FragmentSource(
                source_id=source_id,
                repo_id=f"org/repo_{name}",
                source_fingerprint="0" * 64,
                parquet_columns=("action", "timestamp"),
            )
        )
        episode_starts[source_id] = tuple(position * _EPISODE_FRAMES for position in range(len(episodes)))
        starts[source_id] = {
            position: tuple(position * _EPISODE_FRAMES + local for local in local_starts)
            for position, local_starts in enumerate(episodes)
        }
        observations[source_id] = {}
        payloads[source_id] = {}
        for position, local_starts in enumerate(episodes):
            if not local_starts:
                continue
            parquet, video = _object(f"{name}/{position}.parquet"), _object(f"{name}/{position}.mp4")
            payloads[source_id][position] = (parquet, video)
            observations[source_id][position] = rolling_fragment_plan.ObservationFrameSource(
                view_key="observation_video",
                video_object=video,
                parquet_object=parquet,
                episode_field_index=position,
                from_timestamp=0.0,
                episode_length=None,
            )
        if upsampled is not None and source_id in upsampled:
            extra_copy_starts[source_id] = {
                position: tuple(position * _EPISODE_FRAMES + local for local in local_starts)
                for position, local_starts in upsampled[source_id].items()
            }
    return rolling_fragment_plan.build_fragment_catalog(
        sources,
        starts,
        episode_starts,
        observation_by_source_episode=observations,
        payload_objects_by_source_episode=payloads,
        max_transitions_per_fragment=max_transitions_per_fragment,
        extra_copy_starts_by_source_episode=extra_copy_starts if upsampled is not None else None,
        num_extra_copies=0 if upsampled is None else 1,
    )


def test_selection_stays_inside_each_prefix_and_never_replaces_filtered_episodes(proprio_stats):
    # Episodes 0 and 1 of the first source have no eligible starts; the prefix of 3 must not reach for episode 3 or 4.
    catalog = _synthetic_catalog({(0, 0): [[], [], [0, 10], [0, 10], [0, 10]], (1, 0): [[0], [0], [0]]})

    selection = proprio_stats.select_expert_proprio_stats(
        catalog, [(0, 0), (1, 0)], prefix_by_sub={0: 3, 1: None}, episodes_per_sub=10
    )

    assert selection.episode_positions == {(0, 0): (2,), (1, 0): (0, 1, 2)}
    assert selection.start_frames == {(0, 0): (2000, 2010), (1, 0): (0, 1000, 2000)}


def test_selection_takes_a_sub_datasets_sources_round_robin_until_its_cap(proprio_stats):
    catalog = _synthetic_catalog(
        {
            (0, 0): [[0], [0], [0]],
            (0, 1): [[0]],
            (0, 2): [[0], [0], [0]],
            (1, 0): [[0], [0], [0]],
        }
    )
    source_ids = [(0, 0), (0, 1), (0, 2), (1, 0)]

    five = proprio_stats.select_expert_proprio_stats(
        catalog, source_ids, prefix_by_sub={0: None, 1: None}, episodes_per_sub=5
    )
    four = proprio_stats.select_expert_proprio_stats(
        catalog, source_ids, prefix_by_sub={0: None, 1: None}, episodes_per_sub=4
    )

    # Each round gives every live source one episode; the exhausted (0, 1) drops out after the first.
    assert five.episode_positions[(0, 0)] == (0, 1)
    assert five.episode_positions[(0, 1)] == (0,)
    assert five.episode_positions[(0, 2)] == (0, 1)
    assert four.episode_positions[(0, 0)] == (0, 1)
    assert four.episode_positions[(0, 1)] == (0,)
    assert four.episode_positions[(0, 2)] == (0,)
    # The cap applies to each sub-dataset on its own.
    assert five.episode_positions[(1, 0)] == (0, 1, 2)
    assert four.episode_positions[(1, 0)] == (0, 1, 2)


def test_selection_returns_every_start_of_a_chosen_episode_and_leaves_unreached_sources_empty(proprio_stats):
    catalog = _synthetic_catalog(
        {(0, 0): [list(range(0, 60, 10))], (0, 1): [[0, 10]], (0, 2): [[0, 10]]}, max_transitions_per_fragment=2
    )

    starts = proprio_stats.select_expert_proprio_stats(
        catalog, [(0, 0), (0, 1), (0, 2)], prefix_by_sub={0: None}, episodes_per_sub=2
    ).start_frames

    assert len([fragment for fragment in catalog.fragments if fragment.source_id == (0, 0)]) == 3
    assert starts == {(0, 0): (0, 10, 20, 30, 40, 50), (0, 1): (0, 10), (0, 2): ()}


def test_selection_ignores_upsampled_copies(proprio_stats):
    plain = _synthetic_catalog({(0, 0): [[0, 10, 20], [0, 10]]})
    upsampled = _synthetic_catalog({(0, 0): [[0, 10, 20], [0, 10]]}, upsampled={(0, 0): {0: [10, 20], 1: [0]}})

    selections = [
        proprio_stats.select_expert_proprio_stats(catalog, [(0, 0)], prefix_by_sub={0: None}, episodes_per_sub=2)
        for catalog in (plain, upsampled)
    ]

    assert max(fragment.copy_index for fragment in upsampled.fragments) == 1
    assert selections[0] == selections[1]
    assert selections[1].start_frames[(0, 0)] == (0, 10, 20, 1000, 1010)


def test_selection_requires_the_catalog_and_the_config_to_hold_the_same_sources(proprio_stats):
    catalog = _synthetic_catalog({(0, 0): [[0]], (1, 0): [[0]]})

    with pytest.raises(ValueError, match=r"missing=\[\(2, 0\)\]"):
        proprio_stats.select_expert_proprio_stats(
            catalog, [(0, 0), (1, 0), (2, 0)], prefix_by_sub={0: None, 1: None, 2: None}, episodes_per_sub=1
        )
    with pytest.raises(ValueError, match=r"unknown=\[\(1, 0\)\]"):
        proprio_stats.select_expert_proprio_stats(catalog, [(0, 0)], prefix_by_sub={0: None}, episodes_per_sub=1)


def test_selection_rejects_invalid_arguments(proprio_stats):
    catalog = _synthetic_catalog({(0, 0): [[0]], (1, 0): [[], []]})

    with pytest.raises(ValueError, match="no entry for sub-datasets"):
        proprio_stats.select_expert_proprio_stats(
            catalog, [(0, 0), (1, 0)], prefix_by_sub={0: None}, episodes_per_sub=1
        )
    with pytest.raises(ValueError, match="episodes_per_sub must be positive"):
        proprio_stats.select_expert_proprio_stats(
            catalog, [(0, 0), (1, 0)], prefix_by_sub={0: None, 1: None}, episodes_per_sub=0
        )
    with pytest.raises(ValueError, match=r"Sub-dataset 1 has no episode"):
        proprio_stats.select_expert_proprio_stats(
            catalog, [(0, 0), (1, 0)], prefix_by_sub={0: None, 1: None}, episodes_per_sub=1
        )


def test_a_prefix_that_holds_no_episode_with_starts_is_rejected(proprio_stats):
    catalog = _synthetic_catalog({(0, 0): [[], [0], [0]]})

    with pytest.raises(ValueError, match="no episode with starts within its prefix"):
        proprio_stats.select_expert_proprio_stats(catalog, [(0, 0)], prefix_by_sub={0: 1}, episodes_per_sub=5)


# -----------------------------------------------------------------------------
# The statistics pass over a stand-in dataset
# -----------------------------------------------------------------------------


class _StubRlDataset:
    """Serves a fixed list of loader frames, in place of the joint LeRobot dataset."""

    def __init__(self, frames: list[dict]) -> None:
        self._frames = frames

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, index: int) -> dict:
        return self._frames[index]


def _umi_model(
    *,
    scaling_path: str = "/unused/expert_proprio_stats.json",
    lags: tuple[float, ...] = (0.1, 0.2),
    variant: _joint_config.StateHistoryVariant = "chronological",
):
    state_history = _joint_config.StateHistorySpec(
        lag_seconds=lags, scaling_path=scaling_path, encoder_hidden_dim=8, variant=variant
    )
    return mock.Mock(
        spec=_joint_config.JointVideoModelConfig,
        expert_history=_joint_config.ExpertHistoryConfig(state=state_history),
    )


def _random_unified_states(rng: np.random.Generator, *leading: int) -> np.ndarray:
    """Unified 16D states with positions of about a meter, unit quaternions and grippers in [0, 1]."""
    states = np.zeros((*leading, 16), dtype=np.float32)
    states[..., 0:6] = rng.normal(scale=1.0, size=(*leading, 6))
    for quaternion_slice in (slice(6, 10), slice(10, 14)):
        quaternions = rng.normal(size=(*leading, 4))
        states[..., quaternion_slice] = quaternions / np.linalg.norm(quaternions, axis=-1, keepdims=True)
    states[..., 14:16] = rng.uniform(size=(*leading, 2))
    return states


@pytest.fixture
def stats_config_registry(monkeypatch, proprio_stats):
    """The `get_config` the script sees: a dict the test fills, which fails on any name it was not told about."""
    registry: dict = {}
    monkeypatch.setattr(proprio_stats._config, "get_config", lambda name: registry[name])
    return registry


@dataclasses.dataclass(frozen=True)
class _StatsRunSetup:
    config_name: str
    statistics_path: pathlib.Path
    assets_dir: pathlib.Path
    catalog: rolling_fragment_plan.FragmentCatalog
    data_config: _config.DataConfig
    frames: list[dict]
    dataset_calls: list[dict]


def _set_up_stats_run(
    tmp_path: pathlib.Path,
    monkeypatch,
    proprio_stats,
    registry: dict,
    *,
    with_state_statistics: bool = True,
    extra_frames: int = 0,
    variant: _joint_config.StateHistoryVariant = "chronological",
) -> _StatsRunSetup:
    """A UMI config over two sub-datasets' worth of synthetic catalog, with a stub dataset in place of the loader."""
    lags = (0.1, 0.2)
    statistics_path = tmp_path / "scaling" / "expert_proprio_stats.json"
    assets_dir = tmp_path / "norm_stats"
    state_statistics = _normalize.NormStats(mean=np.zeros(16), std=np.ones(16), q01=-np.ones(16), q99=np.ones(16))
    data_config = _config.DataConfig(
        repo_id="joint",
        asset_id="joint",
        norm_stats={"state": state_statistics} if with_state_statistics else None,
        skip_norm_mask={"state": tuple(range(16))},
        clip_normalized_bounds={"state": (-5.0, 5.0)},
        lerobot_dataset_class="joint",
        lerobot_sub_data_configs=(
            _config.DataConfig(lerobot_dataset_class="robocoin"),
            _config.DataConfig(lerobot_dataset_class="molmo_yam"),
        ),
    )
    model = _umi_model(scaling_path=str(statistics_path), lags=lags, variant=variant)
    model.action_horizon = 7
    registry["umi"] = types.SimpleNamespace(
        name="umi",
        model=model,
        assets_dirs=tmp_path / "assets",
        data=types.SimpleNamespace(
            assets=_config.AssetsConfig(assets_dir=str(assets_dir), asset_id="joint"),
            create=lambda assets_dirs, model_config, load_norm_stats=True: data_config,
        ),
    )
    registry["umi_compute_norm_stats"] = types.SimpleNamespace(
        name="umi_compute_norm_stats",
        data=types.SimpleNamespace(
            sub_datasets=(
                types.SimpleNamespace(factory=types.SimpleNamespace(max_num_demos=None)),
                types.SimpleNamespace(factory=types.SimpleNamespace(max_num_demos=3)),
            ),
            sub_max_episodes_for_norm_stats=2,
        ),
    )
    # Sub-dataset 0 has three sources, of which the cap of two episodes reaches two; sub-dataset 1 has one source
    # whose prefix of three admits its first two episodes under the cap.
    catalog = _synthetic_catalog(
        {
            (0, 0): [[0, 10, 20], [0, 10]],
            (0, 1): [[0, 10]],
            (0, 2): [[0, 10]],
            (1, 0): [[0, 10], [0, 10], [0, 10]],
        }
    )
    monkeypatch.setattr(proprio_stats._rolling_fragment_plan, "load_catalog", lambda path: catalog)
    # The stand-in configs resolve no data: their mix is the config itself, which the stubbed source listing reads.
    monkeypatch.setattr(proprio_stats._data_loader, "dataset_mix", lambda config: config)
    monkeypatch.setattr(
        proprio_stats._dataset_shard_inventory,
        "resolve_sources",
        lambda config: [types.SimpleNamespace(source_id=source_id) for source_id in catalog.source_ids],
    )
    rng = np.random.default_rng(0)
    num_frames = 3 + 2 + 0 + 4 + extra_frames
    states = _random_unified_states(rng, num_frames)
    histories = _random_unified_states(rng, num_frames, len(lags))
    # A few history rows reach before their episode's start, and one sample has none real.
    history_is_pad = np.zeros((num_frames, len(lags)), dtype=bool)
    history_is_pad[0, 1] = True
    history_is_pad[3, 0] = True
    history_is_pad[5, :] = True
    frames = [
        {
            "observation": {
                "state": states[index],
                "state_history": histories[index],
                "state_history_is_pad": history_is_pad[index],
            },
            "dataset_id": "stub",
        }
        for index in range(num_frames)
    ]
    dataset_calls: list[dict] = []

    def create_lerobot_rl_dataset(config, action_horizon, **kwargs):
        dataset_calls.append({"data_config": config, "action_horizon": action_horizon, **kwargs})
        return _StubRlDataset(frames)

    monkeypatch.setattr(_lerobot_loader, "create_lerobot_rl_dataset", create_lerobot_rl_dataset)
    monkeypatch.setattr(proprio_stats, "_DEFAULT_EXPERT_PROPRIO_STATS_NUM_WORKERS", 0)
    monkeypatch.setattr(proprio_stats, "_EXPERT_PROPRIO_STATS_BATCH_SIZE", 4)
    monkeypatch.setattr(proprio_stats, "_STATS_FLUSH_ROWS", 5)
    return _StatsRunSetup(
        config_name="umi",
        statistics_path=statistics_path,
        assets_dir=assets_dir,
        catalog=catalog,
        data_config=data_config,
        frames=frames,
        dataset_calls=dataset_calls,
    )


def test_the_statistics_script_reads_the_selected_samples_and_writes_the_pooled_statistics_once(
    tmp_path, monkeypatch, capsys, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)

    proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    (call,) = setup.dataset_calls
    assert call["action_horizon"] == 7
    assert call["include_images"] is False
    assert call["compute_mc_returns"] is False
    assert call["verify_composite_paths"] is False
    # The cap of two episodes per sub-dataset reaches (0, 0) and (0, 1) of sub-dataset 0 and the first two episodes of
    # sub-dataset 1; the source the cap never reached still needs an entry.
    assert call["preselected_start_frames_by_source"] == {
        (0, 0): (0, 10, 20),
        (0, 1): (0, 10),
        (0, 2): (),
        (1, 0): (0, 10, 1000, 1010),
    }
    robocoin_sub, other_sub = call["data_config"].lerobot_sub_data_configs
    assert robocoin_sub.max_num_demos is None
    assert other_sub.max_num_demos == 2

    layout = _joint_config.StateHistoryLayout("chronological", (0.1, 0.2))
    statistics = _umi_proprio.load_expert_umi_proprio_statistics(str(setup.statistics_path), layout=layout)
    stage = _lerobot_loader.normalize_and_clip_transforms(setup.data_config, norm_stats=setup.data_config.norm_stats)
    samples = {
        key: np.stack([frame["observation"][key] for frame in setup.frames])
        for key in ("state", "state_history", "state_history_is_pad")
    }
    expected_rows = proprio_stats.expert_proprio_feature_rows(samples, stage, layout)
    expected_valid = proprio_stats.expert_proprio_feature_valid(samples, layout)
    expected_counts = expected_valid.sum(axis=0)
    expected_mean = np.where(expected_valid, expected_rows, 0.0).sum(axis=0) / expected_counts
    squared_deviation = np.where(expected_valid, (expected_rows - expected_mean) ** 2, 0.0)
    np.testing.assert_allclose(statistics.mean, expected_mean, atol=1e-4)
    np.testing.assert_allclose(statistics.std, np.sqrt(squared_deviation.sum(axis=0) / expected_counts), atol=1e-3)
    np.testing.assert_array_equal(statistics.valid_counts, expected_counts)
    assert expected_counts.min() < len(setup.frames) == expected_counts.max()
    assert np.all(statistics.q01 <= statistics.q99)
    assert statistics.catalog_id == setup.catalog.catalog_id
    assert statistics.norm_stats_path == str(setup.assets_dir / "joint" / "norm_stats.json")
    payload = json.loads(setup.statistics_path.read_text())
    assert (payload["version"], payload["row_order"], payload["padded_lags"]) == (2, "oldest_first", "excluded")
    assert payload["samples_per_source"] == [
        {"source_id": [0, 0], "num_samples": 3},
        {"source_id": [0, 1], "num_samples": 2},
        {"source_id": [0, 2], "num_samples": 0},
        {"source_id": [1, 0], "num_samples": 4},
    ]
    report = capsys.readouterr().out
    assert "UMI proprio feature groups" in report
    assert "sub-dataset 0: 5 (55.6%)" in report
    assert "sub-dataset 1: 4 (44.4%)" in report

    with pytest.raises(FileExistsError, match="a new freeze needs a new scaling path"):
        proprio_stats.main(setup.config_name, catalog_path="catalog.json")
    assert len(setup.dataset_calls) == 1


def test_the_statistics_script_leaves_out_the_history_rows_before_an_episode_start(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    first = _set_up_stats_run(tmp_path / "first", monkeypatch, proprio_stats, stats_config_registry)
    proprio_stats.main(first.config_name, catalog_path="catalog.json")
    second = _set_up_stats_run(tmp_path / "second", monkeypatch, proprio_stats, stats_config_registry)
    rng = np.random.default_rng(99)
    for frame in second.frames:
        observation = frame["observation"]
        observation["state_history"][observation["state_history_is_pad"]] = _random_unified_states(
            rng, int(observation["state_history_is_pad"].sum())
        )
    assert not np.array_equal(
        first.frames[0]["observation"]["state_history"], second.frames[0]["observation"]["state_history"]
    )

    proprio_stats.main(second.config_name, catalog_path="catalog.json")

    first_payload = json.loads(first.statistics_path.read_text())
    second_payload = json.loads(second.statistics_path.read_text())
    for key in ("q01", "q99", "mean", "std", "valid_counts"):
        assert first_payload[key] == second_payload[key], key


def test_the_statistics_script_names_the_lag_no_sample_reaches_and_the_datasets(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)
    for frame in setup.frames:
        frame["observation"]["state_history_is_pad"][0] = True
    setup.frames[0]["observation"]["state_history_is_pad"][0] = False

    with pytest.raises(ValueError, match=r"history lags.*lag 0\.2 s: stub: 1"):
        proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    assert not setup.statistics_path.exists()


def test_the_statistics_script_writes_the_own_motion_variants_statistics_in_their_own_file_version(
    tmp_path, monkeypatch, capsys, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(
        tmp_path, monkeypatch, proprio_stats, stats_config_registry, variant="chronological_own_motion"
    )

    proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    layout = _joint_config.StateHistoryLayout("chronological_own_motion", (0.1, 0.2))
    statistics = _umi_proprio.load_expert_umi_proprio_statistics(str(setup.statistics_path), layout=layout)
    stage = _lerobot_loader.normalize_and_clip_transforms(setup.data_config, norm_stats=setup.data_config.norm_stats)
    samples = {
        key: np.stack([frame["observation"][key] for frame in setup.frames])
        for key in ("state", "state_history", "state_history_is_pad")
    }
    expected_rows = proprio_stats.expert_proprio_feature_rows(samples, stage, layout)
    expected_valid = proprio_stats.expert_proprio_feature_valid(samples, layout)
    assert expected_rows.shape == expected_valid.shape == (len(setup.frames), 20 + 2 * 20)
    expected_mean = np.where(expected_valid, expected_rows, 0.0).sum(axis=0) / expected_valid.sum(axis=0)
    np.testing.assert_allclose(statistics.mean, expected_mean, atol=1e-4)
    real_rows = (~samples["state_history_is_pad"]).sum(axis=0)
    for row_index in range(layout.num_rows):
        row_columns = slice(layout.row_start(row_index), layout.row_start(row_index) + 20)
        np.testing.assert_array_equal(statistics.valid_counts[row_columns], real_rows[row_index])
    np.testing.assert_array_equal(statistics.valid_counts[-20:], len(setup.frames))
    assert real_rows.max() < len(setup.frames)
    payload = json.loads(setup.statistics_path.read_text())
    assert (payload["version"], payload["layout"]) == (3, "umi_own_motion_chronological_v1")
    assert (payload["current_dim"], payload["lag_dim"], payload["feature_dim"]) == (20, 20, 60)
    assert (payload["row_order"], payload["padded_lags"]) == ("oldest_first", "excluded")
    report = capsys.readouterr().out
    assert "lag2_left_in_current_left" in report
    assert "lag1_right_in_left" not in report


def test_the_statistics_script_counts_each_own_motion_lag_over_its_own_twenty_columns(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(
        tmp_path, monkeypatch, proprio_stats, stats_config_registry, variant="chronological_own_motion"
    )
    for frame in setup.frames:
        frame["observation"]["state_history_is_pad"][:] = False
        frame["observation"]["state_history_is_pad"][1] = True
    setup.frames[0]["observation"]["state_history_is_pad"][1] = False

    with pytest.raises(ValueError, match=r"history lags.*lag 0\.1 s: stub: 1") as raised:
        proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    assert "lag 0.2 s" not in str(raised.value)
    assert not setup.statistics_path.exists()


def test_the_statistics_script_refuses_a_legacy_state_history_before_reading_anything(
    proprio_stats, stats_config_registry, monkeypatch
):
    stats_config_registry["umi"] = types.SimpleNamespace(name="umi", model=_umi_model(variant="legacy_by_lag"))
    monkeypatch.setattr(
        proprio_stats._rolling_fragment_plan,
        "load_catalog",
        lambda path: pytest.fail("The catalog must not be read for a legacy state history."),
    )
    monkeypatch.setattr(
        _lerobot_loader,
        "create_lerobot_rl_dataset",
        lambda *_args, **_kwargs: pytest.fail("No dataset may be built for a legacy state history."),
    )

    with pytest.raises(ValueError, match="legacy_by_lag state history"):
        proprio_stats.main("umi", catalog_path="catalog.json")


def test_the_statistics_script_refuses_data_the_state_clip_would_alter(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)
    setup.frames[2]["observation"]["state"][4] = 6.0

    with pytest.raises(ValueError, match=r"state positions of datasets \['stub'\] reach the clip bound"):
        proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    assert not setup.statistics_path.exists()


def test_the_statistics_script_spawns_its_loader_workers_like_the_training_loaders(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)
    loader_kwargs = _run_stats_script_with_in_process_loader(monkeypatch, proprio_stats, num_workers=2)

    (kwargs,) = loader_kwargs
    assert kwargs["num_workers"] == 2
    assert kwargs["multiprocessing_context"] is _lerobot_loader.WORKER_SPAWN_CONTEXT


def _run_stats_script_with_in_process_loader(monkeypatch, proprio_stats, *, num_workers: int | None) -> list[dict]:
    """Runs the statistics script with the loader's workers replaced by in-process reads, returning the loader's
    keyword arguments. Spawned workers would have to import this module's stand-in dataset."""
    loader_kwargs: list[dict] = []
    torch_data_loader = torch.utils.data.DataLoader

    def in_process_loader(dataset, **kwargs):
        loader_kwargs.append(kwargs)
        return torch_data_loader(dataset, **{**kwargs, "num_workers": 0, "multiprocessing_context": None})

    monkeypatch.setattr(torch.utils.data, "DataLoader", in_process_loader)
    extra_arguments = {} if num_workers is None else {"num_workers": num_workers}
    proprio_stats.main("umi", catalog_path="catalog.json", **extra_arguments)
    return loader_kwargs


def test_the_statistics_script_takes_the_loader_worker_count_from_the_module_default_when_none_is_given(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)
    monkeypatch.setattr(proprio_stats, "_DEFAULT_EXPERT_PROPRIO_STATS_NUM_WORKERS", 3)

    (kwargs,) = _run_stats_script_with_in_process_loader(monkeypatch, proprio_stats, num_workers=None)

    assert kwargs["num_workers"] == 3


def test_the_default_loader_worker_count_stays_below_what_exhausted_a_188_gb_host(proprio_stats):
    assert 0 < proprio_stats._DEFAULT_EXPERT_PROPRIO_STATS_NUM_WORKERS < 32


def test_the_pooled_statistics_do_not_depend_on_the_loader_worker_count(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)
    payloads = []

    for num_workers in (0, 2, 12):
        _run_stats_script_with_in_process_loader(monkeypatch, proprio_stats, num_workers=num_workers)
        payloads.append(setup.statistics_path.read_text())
        setup.statistics_path.unlink()

    assert payloads[0] == payloads[1] == payloads[2]


@pytest.mark.parametrize("num_workers", [-1, -12])
def test_the_statistics_script_rejects_a_negative_loader_worker_count(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry, num_workers
):
    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)

    with pytest.raises(ValueError, match="num_workers must be nonnegative"):
        proprio_stats.main("umi", catalog_path="catalog.json", num_workers=num_workers)

    assert not setup.statistics_path.exists()


class _StubJointRlDataset(_StubRlDataset):
    """Serves fixed loader frames and exposes sub-datasets, in place of a joint LeRobot dataset."""

    def __init__(self, frames: list[dict], sub_datasets: Sequence[Any]) -> None:
        super().__init__(frames)
        self.sub_datasets = tuple(sub_datasets)


class _TerminalFrameRecordingLeaf(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset):
    """A MolmoYAM-class leaf whose terminal-frame cache fills by recording the calls into a shared event list."""

    def __init__(self, events: list, num_datasets: int) -> None:
        self._events = events
        self._episode_boundaries = [np.zeros((0, 2), dtype=np.int64)] * num_datasets

    def _terminal_frames(self, dataset_index: int) -> None:
        self._events.append(("terminal_frames", dataset_index))


def _record_loader_construction(monkeypatch, events: list) -> None:
    torch_data_loader = torch.utils.data.DataLoader

    def recording_loader(dataset, **kwargs):
        events.append("DataLoader")
        return torch_data_loader(dataset, **kwargs)

    monkeypatch.setattr(torch.utils.data, "DataLoader", recording_loader)


def _serve_dataset_from_stats_run(monkeypatch, setup: _StatsRunSetup, make_dataset) -> None:
    monkeypatch.setattr(
        _lerobot_loader,
        "create_lerobot_rl_dataset",
        lambda config, action_horizon, **kwargs: make_dataset(setup.frames),
    )


def test_the_statistics_script_fills_every_leaf_terminal_frame_cache_before_building_its_loader(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)
    events: list = []
    recording_leaf = _TerminalFrameRecordingLeaf(events, num_datasets=2)
    nested_joint = _StubJointRlDataset(setup.frames, [recording_leaf])
    _serve_dataset_from_stats_run(
        monkeypatch, setup, lambda frames: _StubJointRlDataset(frames, [nested_joint, _StubRlDataset(frames)])
    )
    _record_loader_construction(monkeypatch, events)

    proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    assert events == [("terminal_frames", 0), ("terminal_frames", 1), "DataLoader"]
    assert setup.statistics_path.exists()


def _molmo_leaf_with_episode_terminal_frames(
    shared_array_directory: pathlib.Path,
) -> molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset:
    """A leaf over episodes 7 and 9 whose worker handles keep only episode 9, as its pickle compacts them."""
    leaf = object.__new__(molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset)
    leaf._episode_boundaries = [np.array([[0, 100], [100, 300]], dtype=np.int64)]
    leaf._dataset_fps = [30.0]
    leaf._terminal_offset_seconds = 4.0
    leaf._episode_terminal_frames = [{7: (60, 100), 9: (150, 200)}]
    leaf._terminal_frame_by_ds = [None]
    meta = types.SimpleNamespace(is_v3=True, episodes={7: {"length": 100}, 9: {"length": 200}}, video_keys=[])
    hf_dataset = types.SimpleNamespace(files=["episode-7.parquet", "episode-9.parquet"])
    leaf._handles = [types.SimpleNamespace(meta=meta, hf_dataset=hf_dataset)]
    leaf._datasets = [
        lerobot_rl_dataset.LeRobotDatasetSpec(name="molmo", repo_id="test/repo", weight=1.0, keep_episode_indices=(1,))
    ]
    leaf._composite_videos = lerobot_composite_video.CompositeVideoReader(image_views=())
    leaf._shared_arrays = lerobot_shared_array.SharedArrayBacking(directory=str(shared_array_directory))
    leaf._worker_handles = None
    leaf._global_index = np.empty((0, 2), dtype=np.int32)
    leaf._mc_returns = [None]
    return leaf


def _as_a_worker_sees_it(
    leaf: molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset,
) -> molmo_yam_lerobot_dataset.MolmoYamLeRobotDataset:
    """The leaf as a spawned worker unpickles it: its cache as filled so far and only the owned episodes' handles."""
    return pickle.loads(pickle.dumps(leaf))


def test_a_worker_with_compacted_handles_reads_the_terminal_frames_the_statistics_mode_filled(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    unfilled_leaf = _molmo_leaf_with_episode_terminal_frames(tmp_path / "unfilled_shared_arrays")
    with pytest.raises(ValueError, match="lists 200 frames for episode 9, but the dataset has 100"):
        _as_a_worker_sees_it(unfilled_leaf)._terminal_frames(0)

    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry)
    leaf = _molmo_leaf_with_episode_terminal_frames(tmp_path / "filled_shared_arrays")
    _serve_dataset_from_stats_run(monkeypatch, setup, lambda frames: _StubJointRlDataset(frames, [leaf]))
    worker_leaves: list = []
    torch_data_loader = torch.utils.data.DataLoader

    def loader_that_pickles_to_workers(dataset, **kwargs):
        worker_leaves.append(_as_a_worker_sees_it(leaf))
        return torch_data_loader(dataset, **kwargs)

    monkeypatch.setattr(torch.utils.data, "DataLoader", loader_that_pickles_to_workers)

    proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    pickled_state = leaf.__getstate__()
    assert "_terminal_frame_by_ds" in pickled_state
    np.testing.assert_array_equal(pickled_state["_terminal_frame_by_ds"][0], [60, 250])
    (worker_leaf,) = worker_leaves
    np.testing.assert_array_equal(worker_leaf._terminal_frames(0), [60, 250])


def test_the_statistics_script_rejects_a_dataset_that_disagrees_with_the_selected_starts(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry, extra_frames=1)

    with pytest.raises(ValueError, match="selected starts"):
        proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    assert not setup.statistics_path.exists()


def test_the_statistics_script_requires_the_ordinary_state_statistics_and_never_widens_the_discovery_split(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    setup = _set_up_stats_run(tmp_path, monkeypatch, proprio_stats, stats_config_registry, with_state_statistics=False)
    monkeypatch.setattr(
        proprio_stats._config,
        "with_discover_split",
        lambda *_args, **_kwargs: pytest.fail("The statistics script must read the config's own discovery split."),
    )

    with pytest.raises(ValueError, match="no state normalization statistics"):
        proprio_stats.main(setup.config_name, catalog_path="catalog.json")

    assert not setup.dataset_calls


def test_the_statistics_script_requires_a_umi_config(proprio_stats, stats_config_registry):
    stats_config_registry["plain"] = types.SimpleNamespace(name="plain", model=model_testing.joint_model_config())
    stats_config_registry["legacy_joint"] = types.SimpleNamespace(
        name="legacy_joint",
        model=mock.Mock(spec=_joint_config.JointVideoModelConfig, expert_history=_joint_config.ExpertHistoryConfig()),
    )

    for config_name in ("plain", "legacy_joint"):
        with pytest.raises(ValueError, match="does not use UMI proprio"):
            proprio_stats.main(config_name, catalog_path="catalog.json")


def test_existing_statistics_stop_the_mode_before_the_twin_catalog_or_dataset_are_touched(
    tmp_path, monkeypatch, proprio_stats, stats_config_registry
):
    statistics_path = tmp_path / "expert_proprio_stats.json"
    statistics_path.write_text("{}")
    stats_config_registry["umi"] = types.SimpleNamespace(
        name="umi", model=_umi_model(scaling_path=str(statistics_path))
    )
    monkeypatch.setattr(
        proprio_stats._rolling_fragment_plan,
        "load_catalog",
        lambda path: pytest.fail("The catalog must not be read when the statistics already exist."),
    )
    monkeypatch.setattr(
        _lerobot_loader,
        "create_lerobot_rl_dataset",
        lambda *_args, **_kwargs: pytest.fail("No dataset may be built when the statistics already exist."),
    )

    with pytest.raises(FileExistsError):
        proprio_stats.main("umi", catalog_path="catalog.json")

    assert statistics_path.read_text() == "{}"


def test_the_stats_dataset_wrapper_emits_only_the_features_inputs_and_the_dataset_id_on_request(proprio_stats):
    rng = np.random.default_rng(1)
    frames = [
        {
            "observation": {
                "state": _random_unified_states(rng),
                "state_history": _random_unified_states(rng, 2),
                "state_history_is_pad": np.array([False, True]),
                "cam_0": np.zeros((2, 2, 3), np.uint8),
            },
            "actions": np.zeros((3, 20), np.float32),
            "dataset_id": "stub",
        }
    ]

    plain = proprio_stats._ExpertProprioStatsDataset(_StubRlDataset(frames), include_dataset_id=False)
    labelled = proprio_stats._ExpertProprioStatsDataset(_StubRlDataset(frames), include_dataset_id=True)

    assert set(plain[0]) == {"state", "state_history", "state_history_is_pad"}
    assert set(labelled[0]) == {"state", "state_history", "state_history_is_pad", "dataset_id"}
    batch = proprio_stats._stack_samples([labelled[0], labelled[0]])
    assert batch["state"].shape == (2, 16)
    assert batch["state_history"].shape == (2, 2, 16)
    assert batch["state_history_is_pad"].shape == (2, 2)
    assert batch["dataset_id"].tolist() == ["stub", "stub"]


def test_a_missing_state_history_is_an_error(proprio_stats):
    frames = [{"observation": {"state": np.zeros(16, np.float32)}, "dataset_id": "stub"}]

    with pytest.raises(KeyError, match="state_history"):
        proprio_stats._ExpertProprioStatsDataset(_StubRlDataset(frames), include_dataset_id=False)[0]


# -----------------------------------------------------------------------------
# The reservoir and the report
# -----------------------------------------------------------------------------


def test_the_reservoir_keeps_every_row_until_it_is_full_and_then_a_subset_without_repeats(proprio_stats):
    reservoir = proprio_stats._RowReservoir(5, seed=0)

    reservoir.update(np.arange(3, dtype=np.float32)[:, None])
    np.testing.assert_array_equal(reservoir.rows[:, 0], [0, 1, 2])
    reservoir.update(np.arange(3, 40, dtype=np.float32)[:, None])

    kept = reservoir.rows[:, 0]
    assert kept.shape == (5,)
    assert len(set(kept.tolist())) == 5
    assert set(kept.tolist()) <= set(range(40))


def test_the_reservoir_samples_the_stream_uniformly(proprio_stats):
    capacity, stream_length, num_trials = 10, 40, 1500
    inclusion_counts = np.zeros(stream_length)
    for seed in range(num_trials):
        reservoir = proprio_stats._RowReservoir(capacity, seed=seed)
        # Fed in uneven batches, so the draws within a batch must be as fair as those across batches.
        for first, last in ((0, 13), (13, 14), (14, 40)):
            reservoir.update(np.arange(first, last, dtype=np.float32)[:, None])
        inclusion_counts[reservoir.rows[:, 0].astype(int)] += 1

    inclusion_rates = inclusion_counts / num_trials
    assert inclusion_rates.min() > 0.2
    assert inclusion_rates.max() < 0.3
    assert inclusion_rates.mean() == pytest.approx(capacity / stream_length)


def test_the_reservoir_keeps_each_rows_valid_mask_with_it(proprio_stats):
    reservoir = proprio_stats._RowReservoir(4, seed=0)
    rows = np.arange(30, dtype=np.float32)[:, None] * np.ones((1, 2), np.float32)
    valid = np.stack([rows[:, 0] % 2 == 0, rows[:, 0] % 3 == 0], axis=1)

    for first, last in ((0, 3), (3, 4), (4, 30)):
        reservoir.update(rows[first:last], valid[first:last])

    kept_rows = reservoir.rows[:, 0].astype(int)
    assert reservoir.valid.shape == (4, 2)
    np.testing.assert_array_equal(reservoir.valid[:, 0], kept_rows % 2 == 0)
    np.testing.assert_array_equal(reservoir.valid[:, 1], kept_rows % 3 == 0)
    with pytest.raises(ValueError, match="valid must have the shape"):
        reservoir.update(rows[:2], valid[:1])


def test_the_valid_entries_follow_the_layout_and_leave_out_padded_rows(proprio_stats):
    is_pad = np.array([[True, False], [False, False]])

    chronological = proprio_stats.expert_proprio_feature_valid(
        {"state_history_is_pad": is_pad}, _joint_config.StateHistoryLayout("chronological", (0.1, 0.2))
    )
    by_lag = proprio_stats.expert_proprio_feature_valid(
        {"state_history_is_pad": is_pad}, _joint_config.StateHistoryLayout("legacy_by_lag", (0.1, 0.2))
    )

    assert chronological.shape == by_lag.shape == (2, 96)
    assert not chronological[0, :38].any()
    assert chronological[0, 38:].all()
    assert chronological[1].all()
    assert by_lag[0, :20].all()
    assert not by_lag[0, 20:58].any()
    assert by_lag[0, 58:].all()
    with pytest.raises(ValueError, match="state_history_is_pad must have shape"):
        proprio_stats.expert_proprio_feature_valid(
            {"state_history_is_pad": is_pad[:, :1]}, _joint_config.StateHistoryLayout("chronological", (0.1, 0.2))
        )


def test_a_padded_own_motion_lag_leaves_out_its_twenty_columns_and_a_full_history_keeps_every_column(
    proprio_stats,
):
    num_lags = 15
    lag_seconds = tuple(0.1 * (rank + 1) for rank in range(num_lags))
    layout = _joint_config.StateHistoryLayout("chronological_own_motion", lag_seconds)
    is_pad = np.zeros((2, num_lags), dtype=bool)
    is_pad[0, :4] = True

    valid = proprio_stats.expert_proprio_feature_valid({"state_history_is_pad": is_pad}, layout)

    assert valid.shape == (2, num_lags * 20 + 20)
    assert not valid[0, : 4 * 20].any()
    assert valid[0, 4 * 20 :].all()
    assert valid[1].all()
    assert valid[0].sum() == (num_lags - 4) * 20 + 20


def test_the_report_counts_only_the_valid_entries_and_reads_not_available_without_any(proprio_stats):
    layout = _joint_config.StateHistoryLayout("chronological", (0.1, 0.2))
    dimension = layout.feature_dim
    groups = dict(layout.feature_groups())
    statistics = _normalize.NormStats(
        mean=np.zeros(dimension), std=np.ones(dimension), q01=np.full(dimension, -1.0), q99=np.full(dimension, 1.0)
    )
    rows = np.zeros((10, dimension), dtype=np.float32)
    valid = np.ones((10, dimension), dtype=bool)
    rows[:, groups["lag1_gripper"]] = 100.0
    valid[5:, groups["lag1_gripper"]] = False
    rows[:, groups["lag2_gripper"]] = 100.0
    valid[:, groups["lag2_gripper"]] = False

    report = proprio_stats.expert_proprio_statistics_report(
        statistics, rows, valid, layout=layout, start_frames={(0, 0): (1, 2)}
    )

    table = {line.split()[0]: line.split()[1:] for line in report.splitlines() if line.split()[0] in groups}
    assert table["lag1_gripper"][2] == "100.00%"
    assert table["lag2_gripper"][2] == "n/a"
    assert table["gripper"][2] == "0.00%"
    padded_row_garbage = rows.copy()
    padded_row_garbage[5:, groups["lag1_gripper"]] = 0.0
    other_report = proprio_stats.expert_proprio_statistics_report(
        statistics, padded_row_garbage, valid, layout=layout, start_frames={(0, 0): (1, 2)}
    )
    assert other_report.splitlines()[1:] == report.splitlines()[1:]


def test_the_report_flags_floored_and_clipped_groups(proprio_stats):
    layout = _joint_config.StateHistoryLayout("legacy_by_lag", (0.1, 0.2))
    dimension = layout.feature_dim
    groups = dict(layout.feature_groups())
    q01, q99 = np.full(dimension, -1.0), np.full(dimension, 1.0)
    q01[groups["gripper"]] = q99[groups["gripper"]] = 0.5
    rows = np.random.default_rng(0).uniform(-1.0, 1.0, size=(200, dimension)).astype(np.float32)
    rows[:, groups["lag1_gripper"]] = 100.0
    statistics = _normalize.NormStats(mean=np.zeros(dimension), std=np.ones(dimension), q01=q01, q99=q99)

    all_valid = np.ones(rows.shape, dtype=bool)

    report = proprio_stats.expert_proprio_statistics_report(
        statistics, rows, all_valid, layout=layout, start_frames={(0, 0): (1, 2, 3), (1, 0): (4,)}
    )

    table = {line.split()[0]: line.split()[1:] for line in report.splitlines() if line.split()[0] in groups}
    assert set(table) == set(groups)
    assert float(table["gripper"][0]) == pytest.approx(1e-3)
    assert int(table["gripper"][1]) == 2
    assert int(table["right_in_left"][1]) == 0
    assert float(table["right_in_left"][0]) == pytest.approx(1.0)
    assert table["right_in_left"][2] == "0.00%"
    assert table["lag1_gripper"][2] == "100.00%"
    assert "sub-dataset 0: 3 (75.0%)" in report
    assert "sub-dataset 1: 1 (25.0%)" in report


# -----------------------------------------------------------------------------
# Against the real loader and the real producer pipeline
# -----------------------------------------------------------------------------


def _yam_history_factory(tmp_path: pathlib.Path, *, image_views=()) -> MolmoYamLeRobotDataConfig:
    loader_testing.write_history_tree(tmp_path, (60, 64, 50), native_fps=60)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="molmo_yam", repo_id="molmo_yam", root=str(tmp_path), weight=1.0, keep_episode_indices=(0, 1)
    )
    return MolmoYamLeRobotDataConfig(
        assets=_config.AssetsConfig(asset_id="molmo_yam"),
        datasets=(spec,),
        composite_videos=False,
        apply_forward_kinematics=True,
        unified_action_space_mapping=_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
        unified_state_mapping=_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
        image_views=tuple(
            dataclasses.replace(view, camera_layout=molmo_yam_lerobot_dataset.MOLMO_YAM_CAMERA_KEYS)
            for view in image_views
        ),
    )


def test_catalog_episode_positions_address_the_loaders_episodes_and_their_frames(tmp_path):
    data_config = _yam_history_factory(tmp_path).create(
        tmp_path / "assets", model_testing.joint_model_config(), load_norm_stats=False
    )
    data_config = dataclasses.replace(data_config, state_history_lag_seconds=(0.05, 0.1))
    (spec,) = data_config.lerobot_datasets
    source = dataset_shard_inventory.ResolvedDatasetSource(
        source_id=(0,), data_config=data_config, spec=spec, image_views=()
    )
    positional_ranges = dataset_shard_inventory.positional_episode_frame_ranges(source)
    # Early even frames of the two training episodes, as an eligibility sidecar would list them.
    selected = tuple(frame for first, _ in positional_ranges[:2] for frame in range(first, first + 8, 2))

    dataset = _lerobot_loader.create_lerobot_rl_dataset(
        data_config,
        5,
        include_images=False,
        compute_mc_returns=False,
        preselected_start_frames_by_source={(0,): selected},
    )

    assert [tuple(boundary) for boundary in dataset._episode_boundaries[0]] == list(positional_ranges)
    assert len(dataset) == len(selected)
    assert dataset[0]["observation"]["state_history"].shape == (2, 16)
    from scripts import compute_expert_proprio_stats as proprio_stats

    sample = proprio_stats._ExpertProprioStatsDataset(dataset, include_dataset_id=False)[len(selected) - 1]
    assert sample["state"].shape == (16,)
    assert sample["state_history"].shape == (2, 16)


def _complete_loader_sample(
    data_config: _config.DataConfig, *, action_horizon: int, state: np.ndarray, state_history: np.ndarray
) -> dict[str, Any]:
    """A loader frame holding every key the shared repack can read, in the shapes and dtypes the loader delivers.

    Composite views are float32 `[3, frames, height, width]` with one pad flag per frame, no history lag is padding,
    and the grippers' 6D rotations in the action chunks are the identity.
    """
    action_chunk = np.zeros((action_horizon, 20), np.float32)
    action_chunk[:, 6:12] = action_chunk[:, 12:18] = (1, 0, 0, 0, 1, 0)
    sample: dict[str, Any] = {
        "observation": {
            "state": state,
            "state_history": state_history,
            "state_history_is_pad": np.zeros((state_history.shape[0],), dtype=bool),
        },
        "next_observation": {"state": state},
        "actions": action_chunk,
        "next_actions": action_chunk,
        "action_is_pad": np.zeros((action_horizon,), dtype=bool),
        "prompt": "stack the blocks",
        "dataset_id": "molmo_yam",
        "fps": np.float32(30.0),
        "reward": np.float32(0.0),
        "mc_return": np.float32(0.0),
        "termination": np.False_,
        "truncation": np.False_,
        "value_target_valid": np.ones((), dtype=bool),
    }
    for view in data_config.image_views:
        num_frames = len(view.offsets)
        sample[view.output_key] = np.zeros((3, num_frames, view.composite_height, view.composite_width), np.float32)
        sample[f"{view.output_key}_is_pad"] = np.zeros((num_frames,), dtype=bool)
        sample[f"{view.output_key}_camera_present"] = np.ones(len(view.camera_layout), dtype=bool)
    return sample


@pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package")
def test_the_statistics_pass_and_the_producer_pipeline_compute_the_same_features(tmp_path, proprio_stats):
    import optimist.training.config.configs.ltx as _ltx
    from optimist_data.data_configs.joint import JointLeRobotSubSpec

    base = _config._CONFIGS_DICT[_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME]
    yam_sub = JointLeRobotSubSpec(
        factory=_yam_history_factory(tmp_path, image_views=base.data.image_views), start_stride=2
    )
    # Keep the training contract that UMI sees all state dimensions unnormalized. Exercise a nontrivial
    # z-score and clip at the transform boundary below, using a single prompt from the local YAM fixture.
    model = dataclasses.replace(
        base.model,
        num_latent_text_slots=None,
        latent_text_group_size=1,
        latent_text_connector_capacity=None,
        latent_text_video_capacity=None,
        latent_text_history_prompts=True,
    )
    factory = _ltx._joint_data(
        (yam_sub,),
        action_space_spec=base.data.action_space_spec,
        commanded_action_groups=base.data.commanded_action_groups,
        skip_norm_mask=base.data.skip_norm_mask,
    )
    lags = model.expert_history.state.lag_seconds
    data_config = factory.create(base.assets_dirs, model, load_norm_stats=False)
    state_statistics = _normalize.NormStats(
        mean=0.3 * np.arange(16.0), std=np.full(16, 1.2), q01=-np.ones(16), q99=np.ones(16)
    )
    # Normalizing all but the grippers and clipping at 5 exercises both the z-score and the clip: the poses at 6.5 and
    # -7.0 normalize beyond 5.
    data_config = dataclasses.replace(
        data_config, norm_stats={"state": state_statistics}, skip_norm_mask={"state": (14, 15)}
    )

    rng = np.random.default_rng(0)
    state = _random_unified_states(rng)
    state[0:3] = (6.5, -7.0, 0.3)
    history = _random_unified_states(rng, len(lags))
    history[:, 0:3] = state[0:3] + rng.normal(scale=0.3, size=(len(lags), 3))
    (sub_data_config,) = data_config.lerobot_sub_data_configs
    assert sub_data_config.state_history_lag_seconds == lags

    sample = _complete_loader_sample(
        data_config, action_horizon=model.action_horizon, state=state, state_history=history
    )
    sources = jax.tree.leaves(data_config.repack_transforms.inputs[0].structure)
    assert "observation/state_history" in sources
    sample_paths = set(_transforms.flatten_dict(sample))
    assert set(sources) <= sample_paths, f"The sample lacks the repack sources {sorted(set(sources) - sample_paths)}."

    statistics_pass_sample = {
        "state": sample["observation"]["state"][None],
        "state_history": sample["observation"]["state_history"][None],
    }

    producer_output = _apply_all(_lerobot_loader._input_transforms(data_config, skip_norm_stats=False), sample)

    assert np.abs(np.asarray(producer_output["state"])[:14]).max() == 5.0
    stage = _lerobot_loader.normalize_and_clip_transforms(data_config, norm_stats=data_config.norm_stats)
    statistics_pass_input = _apply_all(stage, dict(statistics_pass_sample))
    np.testing.assert_array_equal(statistics_pass_input["state"][0], producer_output["state"])
    np.testing.assert_array_equal(statistics_pass_input["state_history"][0], producer_output["state_history"])
    # Both sides run batched and on the host CPU, as the statistics pass does.
    layout = model.expert_history.state.layout
    with jax.default_device(jax.devices("cpu")[0]):
        from_producer = np.asarray(
            _umi_proprio.flat_expert_umi_proprio_features(
                producer_output["state"][None], producer_output["state_history"][None], layout
            )
        )
    from_statistics_pass = proprio_stats.expert_proprio_feature_rows(statistics_pass_sample, stage, layout)
    np.testing.assert_allclose(from_statistics_pass, from_producer, rtol=1e-5, atol=1e-6)


def _unnormalized_state_stage(clip_bound: float) -> list[_transforms.DataTransformFn]:
    state_statistics = _normalize.NormStats(mean=np.zeros(16), std=np.ones(16), q01=-np.ones(16), q99=np.ones(16))
    return [
        _transforms.Normalize({"state": state_statistics}, skip_dims={"state": tuple(range(16))}),
        _transforms.Clip({"state": (-clip_bound, clip_bound)}),
    ]


def test_the_statistics_refuse_gripper_positions_the_state_clip_would_alter(proprio_stats):
    stage = _unnormalized_state_stage(5.0)
    samples = {
        "state": np.zeros((3, 16), np.float32),
        "state_history": np.zeros((3, 15, 16), np.float32),
        "dataset_id": np.array(["hifi_umi", "robocoin", "hifi_umi"]),
    }
    samples["state"][0, 6:14] = 9.0
    proprio_stats.require_state_positions_inside_clip(samples, stage)

    samples["state_history"][1, 4, 3] = -5.5
    with pytest.raises(ValueError, match=r"state_history positions of datasets \['robocoin'\]"):
        proprio_stats.require_state_positions_inside_clip(samples, stage)

    samples["state_history"][1, 4, 3] = 0.0
    samples["state"][2, 5] = 6.0
    with pytest.raises(ValueError, match=r"state positions of datasets \['hifi_umi'\]"):
        proprio_stats.require_state_positions_inside_clip(samples, stage)
