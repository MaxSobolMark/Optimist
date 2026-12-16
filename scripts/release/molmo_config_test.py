"""Exercise the public Molmo subset with local metadata and no model, videos or cloud access."""

import json
from pathlib import Path

import pytest

from optimist.training import config_validation as _validation
from optimist.training import utils as _utils
from optimist.training.config import molmo as _molmo
from optimist.training.config import with_discover_split
from optimist.training.config.configs import ltx as _ltx
from optimist_data import lerobot_rl_dataset as _lerobot
from optimist_data.data_configs import joint as _joint

pytestmark = pytest.mark.skipif(not _ltx.CONFIGS, reason="Expert recipes require MaxDiffusion")
_BASE = _ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME
_STATS = f"{_BASE}_compute_norm_stats"
_ACTION = _ltx.LTX25_OWN_MOTION_PDD_NAME
_PRODUCER = f"{_ACTION}_producer"
_VALUE = _ltx.LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTIMIST_MOLMO_ROOT", str(tmp_path))
    for key in ("DATA", "MODEL", "LTX", "QUEUE", "EPISODES"):
        monkeypatch.delenv(f"OPTIMIST_MOLMO_{key}", raising=False)
    meta = tmp_path / "molmo_yam/meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"total_episodes": 32246}))
    return tmp_path


def _configs():
    return {config.name: config for config in _molmo.apply(_ltx.CONFIGS)}


def test_statistics_planning_and_training_share_the_original_training_split(root):
    (root / "action/plan").mkdir(parents=True)
    configs = _configs()
    assert set(configs) == {_BASE, _STATS, _ACTION, _PRODUCER, _VALUE}
    expected = tuple(i for i in _lerobot.split_episode_indices(32246, "train") if i < 512)
    assert 0 < len(expected) < 512
    for name, config in configs.items():
        assert not _utils.iter_gcs_paths(config)
        assert config.rolling_fragment_catalog_path is None
        assert config.data.resolved_datasets_path is None
        # Ordinary statistics ask every source for 'all'. This must still exclude validation episodes.
        factory = with_discover_split(config.data, "all") if name in (_STATS, _VALUE) else config.data
        data = factory.create(config.assets_dirs, config.model, load_norm_stats=False)
        (leaf,) = data.lerobot_sub_data_configs
        (source,) = leaf.lerobot_datasets
        assert source.root == str(root / "molmo_yam")
        assert source.keep_episode_indices == expected
        assert leaf.molmo_yam_apply_forward_kinematics
        assert not leaf.molmo_yam_prompt_overrides
        assert source.composite_videos_dir is None
        assert leaf.flora_step_table_path == str(root / "labels/steps/molmo_yam.npz")
        assert leaf.argus_step_table_path is None
        assert leaf.flora_step_goals_path == (str(root / "labels/goals/molmo_yam.npz") if name == _VALUE else None)
        assert leaf.flora_step_returns == (name == _VALUE)
        assert bool(leaf.state_history_lag_seconds) == (name not in (_STATS, _VALUE))
        assert config.data.sub_datasets[0].prompt_variants_path is None
        assert config.rolling_fragment_dataset_balance.sub_dataset_weights == (1.0,)
        assert config.data.assets.assets_dir == str(root / ("value" if name == _VALUE else "action") / "stats")
    assert configs[_STATS].data.sub_datasets[0].factory.max_num_demos == 50
    assert configs[_ACTION].data.sub_datasets[0].factory.max_num_demos is None
    assert configs[_ACTION].latent_queue == configs[_PRODUCER].latent_queue
    assert configs[_ACTION].latent_queue.root != configs[_VALUE].latent_queue.root
    assert configs[_ACTION].checkpoint_dir != configs[_VALUE].checkpoint_dir
    assert configs[_ACTION].data == configs[_PRODUCER].data
    assert configs[_ACTION].data == configs[_BASE].data
    assert len(next(c for c in _ltx.CONFIGS if c.name == _ACTION).data.sub_datasets) > 1


def test_shared_assets_and_queue_overrides_keep_experts_fresh(root, monkeypatch):
    dataset = root / "shared"
    (root / "molmo_yam").rename(dataset)
    monkeypatch.setenv("OPTIMIST_MOLMO_DATA", str(dataset))
    monkeypatch.setenv("OPTIMIST_MOLMO_EPISODES", "120")
    monkeypatch.setenv("OPTIMIST_MOLMO_QUEUE", "gs://example/fresh-run/")
    monkeypatch.setenv("OPTIMIST_MOLMO_LTX", "gs://example/converted")
    monkeypatch.setenv("OPTIMIST_MOLMO_MODEL", "gs://example/package")
    configs = _configs()
    for name in (_ACTION, _PRODUCER, _VALUE):
        config = configs[name]
        (spec,) = config.data.sub_datasets[0].factory.resolve_datasets()
        assert spec.keep_episode_indices == tuple(i for i in _lerobot.split_episode_indices(32246, "train") if i < 120)
        assert spec.root == str(dataset)
        assert config.weight_loader.video_params_path == "gs://example/package/policy/99999/params"
        assert config.weight_loader.distilled
        assert config.weight_loader.experts_params_path is None
        assert config.data.online_text_encoder.projection_path == "gs://example/converted/text_projection.npz"
        assert config.model.backbone.vae_params_path == "gs://example/converted/ltx25_backbone/vae_params"
        assert config.latent_queue.root == "gs://example/fresh-run/" + ("value" if name == _VALUE else "action")
        assert config.latent_queue.num_consumer_hosts == 64
        assert config.latent_queue.steps_per_bundle == 4


def _publish_plan(directory: Path, config, catalog_id: str, plan_id: str) -> None:
    runtime = directory / f"host-runtime-{plan_id}"
    runtime.mkdir(parents=True)
    files = [{"filename": f"process-{i:05d}.pickle"} for i in range(64)]
    for entry in files:
        (runtime / entry["filename"]).touch()
    (runtime / "manifest.json").write_text(
        json.dumps({"catalog_id": catalog_id, "plan_id": plan_id, "epoch": 0, "num_hosts": 64, "files": files})
    )
    _joint.write_resolved_datasets(config.data, str(directory / f"resolved-datasets-{catalog_id}.json"))
    (directory / f"catalog-{catalog_id}.json").touch()
    (directory / f"epoch-0-{plan_id}.json").touch()


def test_published_plans_bind_history_provenance_and_reject_a_changed_prefix(root, monkeypatch):
    original = _configs()
    _publish_plan(root / "action/plan", original[_PRODUCER], "a" * 64, "b" * 64)
    _publish_plan(root / "value/plan", original[_VALUE], "c" * 64, "d" * 64)
    configs = _configs()
    for name in (_BASE, _ACTION, _PRODUCER):
        config = configs[name]
        provenance = _validation.expert_proprio_provenance(config)
        assert provenance.catalog_id == "a" * 64
        assert provenance.norm_stats_path == str(root / "action/stats/joint/norm_stats.json")
        assert config.model.expert_history.state.scaling_path == str(root / "action/stats/expert_proprio_stats.json")
    assert configs[_STATS].data.resolved_datasets_path is None
    value = configs[_VALUE]
    assert value.rolling_fragment_host_runtime_directory == str(root / "value/plan" / ("host-runtime-" + "d" * 64))
    with_discover_split(value.data, "all").create(value.assets_dirs, value.model, load_norm_stats=False)
    monkeypatch.setenv("OPTIMIST_MOLMO_EPISODES", "120")
    with pytest.raises(ValueError, match="resolved for another"):
        _configs()


def test_partial_or_ambiguous_plan_never_reverts_to_discovery(root):
    original = _configs()
    plan = root / "action/plan"
    plan.mkdir(parents=True)
    (plan / "catalog-extra.json").touch()
    with pytest.raises(ValueError, match="one complete"):
        _configs()
    _publish_plan(plan, original[_PRODUCER], "a" * 64, "b" * 64)
    with pytest.raises(ValueError, match="one complete"):
        _configs()


@pytest.mark.parametrize(
    ("key", "bad"), [("ROOT", "relative"), ("QUEUE", "gs://bucket"), ("EPISODES", "0"), ("EPISODES", "1025")]
)
def test_invalid_workspace_inputs_fail_before_discovery(root, monkeypatch, key, bad):
    monkeypatch.setenv(f"OPTIMIST_MOLMO_{key}", bad)
    with pytest.raises(ValueError, match=f"OPTIMIST_MOLMO_{key}"):
        _configs()
