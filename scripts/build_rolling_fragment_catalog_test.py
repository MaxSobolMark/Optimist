"""Dataset discovery at the catalog-builder boundary."""

import pytest

from optimist.training import config as _config
from optimist.training.config.configs import ltx as _ltx
from optimist.training.config.configs import maxdiffusion_mot_config_available
from scripts import build_rolling_fragment_catalog as _builder


@pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package")
@pytest.mark.parametrize("rediscover", [False, True])
def test_catalog_discovery_is_explicit_and_leaves_the_registered_mix_intact(monkeypatch, tmp_path, rediscover):
    registered = _config._CONFIGS_DICT[_ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME]
    manifest = registered.data.resolved_datasets_path
    assert manifest is not None
    monkeypatch.setattr(_builder._config, "get_config", lambda name: registered)

    class ReachedDiscoveryError(Exception):
        pass

    def capture_mix(config):
        assert config.data.resolved_datasets_path == (None if rediscover else manifest)
        assert config.data.sub_datasets == registered.data.sub_datasets
        raise ReachedDiscoveryError

    monkeypatch.setattr(_builder._data_loader, "dataset_mix", capture_mix)
    with pytest.raises(ReachedDiscoveryError):
        _builder.main(registered.name, str(tmp_path), rediscover_datasets=rediscover)
    assert registered.data.resolved_datasets_path == manifest
