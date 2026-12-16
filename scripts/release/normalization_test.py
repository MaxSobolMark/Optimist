"""Build ordinary statistics from the released recipes without remote datasets."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from optimist.training import config as _config
from optimist.training.config.configs import ltx as _ltx
from optimist_core import normalize
from optimist_data import lerobot_loader
from optimist_data.lerobot_rl_dataset import LeRobotDatasetSpec
from scripts import compute_norm_stats

pytestmark = pytest.mark.skipif(not _ltx.CONFIGS, reason="LTX recipes require MaxDiffusion")
_TEACHER = _ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME
_VIDEO_ONLY = {"human_1m", "openneodata_umi"}


def _episode(horizon: int) -> tuple[np.ndarray, np.ndarray]:
    # A half-turn about z reverses x motion in the action expert's wrist frame.
    state = np.zeros((horizon + 2, 16), dtype=np.float32)
    state[:, [8, 13]] = 1
    state[:, 0] = np.arange(len(state))
    actions = np.zeros((len(state), 20), dtype=np.float32)
    actions[:, [6, 10]] = -1
    actions[:, [12, 16]] = 1
    actions[:, 0] = state[:, 0] + 1
    actions[:, 18] = np.arange(len(state)) % 2
    return state, actions


@pytest.mark.parametrize(
    ("name", "horizon", "excluded", "direction"),
    [
        (_TEACHER, 30, _VIDEO_ONLY, 1),
        (_ltx.LTX25_DISTILL_NAME, 30, _VIDEO_ONLY, 1),
        (_ltx.LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME, 90, set(), 1),
        (f"{_ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME}_compute_norm_stats", 90, set(), -1),
    ],
)
def test_statistics_use_only_pose_sources_and_keep_the_training_mix(
    monkeypatch, tmp_path, name, horizon, excluded, direction
):
    original = _config._CONFIGS_DICT[name]
    recipe = dataclasses.replace(original, data=dataclasses.replace(original.data, resolved_datasets_path=None))
    before = repr(recipe)
    monkeypatch.setattr(_config, "get_config", {name: recipe}.__getitem__)
    discovered = []

    def resolve(factory):
        discovered.append(factory.repo_id)
        assert factory.discover_split == "all"
        prefixes = next(
            s.prompt_variant_free_dataset_prefixes
            for s in recipe.data.sub_datasets
            if s.factory.repo_id == factory.repo_id
        )
        names = [f"{factory.repo_id}/agilex/demo", *(f"{prefix}demo" for prefix in prefixes)]
        return tuple(LeRobotDatasetSpec(name=n, repo_id=n, weight=1.0) for n in names)

    for sub in recipe.data.sub_datasets:
        monkeypatch.setattr(type(sub.factory), "resolve_datasets", resolve)

    state, actions = _episode(horizon)

    def dataset(data, action_horizon, *, include_images):
        assert action_horizon == horizon
        assert not include_images
        assert data.norm_stats is None
        assert all(sub.static_clip_filter is None for sub in data.lerobot_sub_data_configs)

        def episodes():
            yield state, actions
            if "openneodata_umi" in discovered:
                # Only the gripper openings are known, so this is not a wholly absent arm.
                missing = state.copy()
                missing[:, :14] = np.nan
                yield missing, actions

        return SimpleNamespace(iter_episodes_for_norm_stats=episodes)

    monkeypatch.setattr(lerobot_loader, "create_lerobot_rl_dataset", dataset)
    compute_norm_stats.main(name, output_dir=str(tmp_path))
    sources = [s.factory.repo_id for s in recipe.data.sub_datasets]
    assert excluded <= set(sources)
    assert discovered == [source for source in sources if source not in excluded]
    assert repr(recipe) == before

    stats = normalize.load(tmp_path / "joint")
    windows = np.stack([actions[i : i + horizon] for i in range(3)])
    expected = windows.copy()
    expected[:, :, 0] = direction * (windows[:, :, 0] - state[:3, None, 0])
    expected[:, :, [6, 10]] = 1
    for key, values in (
        ("state", state[:3]),
        ("actions", windows.reshape(3 * horizon, 20)),
        ("actions_chunk_delta", expected),
    ):
        np.testing.assert_allclose(stats[key].mean, values.mean(axis=0, dtype=np.float64))
        np.testing.assert_allclose(stats[key].std, values.std(axis=0, dtype=np.float64), atol=1e-7)
        assert np.isfinite(stats[key].q01).all()
        assert np.isfinite(stats[key].q99).all()


@pytest.mark.parametrize("field", ["state", "actions"])
def test_unexpected_partial_arm_still_fails_before_writing(tmp_path, field):
    data = _config._CONFIGS_DICT[_TEACHER].data
    state, actions = _episode(30)
    batch = {"state": state[:3], "actions": np.stack([actions[i : i + 30] for i in range(3)])}
    batch[field][0, ..., 0] = np.nan
    with pytest.raises(ValueError, match="outside a wholly absent arm"):
        compute_norm_stats.compute_and_save_stats(
            [batch], tmp_path, action_space_spec=data.action_space_spec, state_space_spec=data.state_space_spec
        )
    assert not (tmp_path / "norm_stats.json").exists()


def test_video_statistics_reject_a_pinned_full_mix_or_no_pose_sources():
    data = _config._CONFIGS_DICT[_TEACHER].data
    pinned = dataclasses.replace(data, resolved_datasets_path="training.json")
    with pytest.raises(ValueError, match="resolved_datasets_path=None"):
        compute_norm_stats._statistics_sources(pinned)
    video_only = tuple(sub for sub in data.sub_datasets if sub.factory.repo_id in _VIDEO_ONLY)
    with pytest.raises(ValueError, match="No joint sources with arm poses"):
        compute_norm_stats._statistics_sources(
            dataclasses.replace(data, sub_datasets=video_only, resolved_datasets_path=None)
        )
