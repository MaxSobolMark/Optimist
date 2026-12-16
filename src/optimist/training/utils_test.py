import dataclasses

import jax
import pytest

import optimist.training.utils as training_utils


@dataclasses.dataclass(frozen=True)
class NestedConfig:
    inner_path: str
    entries: tuple[object, ...]


@dataclasses.dataclass(frozen=True)
class RootConfig:
    regular_field: str
    nested: NestedConfig
    metadata: dict[str, object]


@pytest.fixture(autouse=True)
def clear_caches():
    def _clear():
        training_utils.is_running_on_gcp.cache_clear()
        training_utils.get_current_gcp_region.cache_clear()
        training_utils.get_bucket_location.cache_clear()
        if hasattr(training_utils.get_metadata_access_token, "cached_token"):
            delattr(training_utils.get_metadata_access_token, "cached_token")
        if hasattr(training_utils.get_metadata_access_token, "cached_token_expiry_monotonic"):
            delattr(training_utils.get_metadata_access_token, "cached_token_expiry_monotonic")

    _clear()
    yield
    _clear()


def test_iter_gcs_paths_finds_nested_paths():
    cyclic_dict: dict[str, object] = {"secondary": "gs://bucket-two/path-b"}
    cyclic_dict["self"] = cyclic_dict

    config = RootConfig(
        regular_field="local/path",
        nested=NestedConfig(
            inner_path="gs://bucket-one/path-a",
            entries=("not-a-gcs-uri", {"leaf": "gs://bucket-three/path-c"}),
        ),
        metadata=cyclic_dict,
    )

    found = set(training_utils.iter_gcs_paths(config))
    assert ("config.nested.inner_path", "gs://bucket-one/path-a") in found
    assert ("config.nested.entries[1]['leaf']", "gs://bucket-three/path-c") in found
    assert ("config.metadata['secondary']", "gs://bucket-two/path-b") in found


def test_validate_skips_allowlisted_bucket_without_region_lookup(monkeypatch: pytest.MonkeyPatch):
    config = {"path": "gs://openpi-assets/checkpoints/pi0_base/params"}

    def _raise_if_called():
        raise AssertionError("Region lookup should not be called for allowlisted buckets.")

    monkeypatch.setattr(training_utils, "is_running_on_gcp", lambda: True)
    monkeypatch.setattr(training_utils, "get_current_gcp_region", _raise_if_called)
    training_utils.validate_config_gcs_regions(config)


def test_validate_rejects_non_allowlisted_bucket_off_gcp(monkeypatch: pytest.MonkeyPatch):
    config = {"path": "gs://custom-bucket/path"}

    def _raise_if_called():
        raise AssertionError("Region lookup must not run off-GCP (would read GCS).")

    monkeypatch.setattr(training_utils, "is_running_on_gcp", lambda: False)
    monkeypatch.setattr(training_utils, "get_current_gcp_region", _raise_if_called)

    with pytest.raises(ValueError, match="not on GCP"):
        training_utils.validate_config_gcs_regions(config)


def test_validate_passes_off_gcp_when_only_allowlisted(monkeypatch: pytest.MonkeyPatch):
    config = {"path": "gs://openpi-assets/checkpoints/pi0_base/params", "local": "local/path"}
    monkeypatch.setattr(training_utils, "is_running_on_gcp", lambda: False)
    training_utils.validate_config_gcs_regions(config)


def test_validate_fails_when_bucket_lookup_unavailable(monkeypatch: pytest.MonkeyPatch):
    config = {"path": "gs://custom-bucket/path"}
    monkeypatch.setattr(training_utils, "is_running_on_gcp", lambda: True)
    monkeypatch.setattr(training_utils, "get_current_gcp_region", lambda: "us-central1")

    def _raise_bucket_error(_: str):
        raise ValueError("403 permission denied")

    monkeypatch.setattr(training_utils, "get_bucket_location", _raise_bucket_error)

    with pytest.raises(ValueError, match="could not get metadata for bucket"):
        training_utils.validate_config_gcs_regions(config)


def test_validate_fails_on_region_mismatch(monkeypatch: pytest.MonkeyPatch):
    config = {"path": "gs://custom-bucket/path"}
    monkeypatch.setattr(training_utils, "is_running_on_gcp", lambda: True)
    monkeypatch.setattr(training_utils, "get_current_gcp_region", lambda: "us-central1")
    monkeypatch.setattr(training_utils, "get_bucket_location", lambda _: ("us-east1", "region"))

    with pytest.raises(ValueError, match="GCS region mismatch"):
        training_utils.validate_config_gcs_regions(config)


def test_validate_passes_on_region_match(monkeypatch: pytest.MonkeyPatch):
    config = {"path": "gs://custom-bucket/path"}
    monkeypatch.setattr(training_utils, "is_running_on_gcp", lambda: True)
    monkeypatch.setattr(training_utils, "get_current_gcp_region", lambda: "us-central1")
    monkeypatch.setattr(training_utils, "get_bucket_location", lambda _: ("us-central1", "region"))

    training_utils.validate_config_gcs_regions(config)


def test_is_running_on_gcp_true_when_metadata_reachable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(training_utils, "_read_gce_metadata_value", lambda _: "projects/p/zones/us-central1-b")
    assert training_utils.is_running_on_gcp() is True


def test_is_running_on_gcp_false_when_metadata_unreachable(monkeypatch: pytest.MonkeyPatch):
    def _raise_unreachable(_: str) -> str:
        raise ValueError("Failed request to http://metadata.google.internal/...")

    monkeypatch.setattr(training_utils, "_read_gce_metadata_value", _raise_unreachable)
    assert training_utils.is_running_on_gcp() is False


def test_get_current_gcp_region_uses_cache(monkeypatch: pytest.MonkeyPatch):
    calls = {"count": 0}

    def _fake_metadata_get(_: str) -> str:
        calls["count"] += 1
        return "projects/project-id/zones/us-central2-b"

    monkeypatch.setattr(training_utils, "_read_gce_metadata_value", _fake_metadata_get)
    assert training_utils.get_current_gcp_region() == "us-central2"
    assert training_utils.get_current_gcp_region() == "us-central2"
    assert calls["count"] == 1


def test_get_bucket_location_uses_cache(monkeypatch: pytest.MonkeyPatch):
    calls = {"count": 0}
    monkeypatch.setattr(training_utils, "get_metadata_access_token", lambda: "fake-token")

    def _fake_http_get(url: str, *, headers=None, timeout_seconds: float = 2.0) -> str:
        del headers, timeout_seconds
        assert "storage/v1/b/custom-bucket" in url
        calls["count"] += 1
        return '{"location": "US-CENTRAL1", "locationType": "region"}'

    monkeypatch.setattr(training_utils, "_read_text_from_url", _fake_http_get)

    assert training_utils.get_bucket_location("custom-bucket") == ("us-central1", "region")
    assert training_utils.get_bucket_location("custom-bucket") == ("us-central1", "region")
    assert calls["count"] == 1


@pytest.fixture
def set_compilation_cache_dir():
    previous_dir = jax.config.jax_compilation_cache_dir
    previous_raise = jax.config.jax_raise_persistent_cache_errors
    yield lambda path: jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_compilation_cache_dir", previous_dir)
    jax.config.update("jax_raise_persistent_cache_errors", previous_raise)


def test_require_writable_compilation_cache_accepts_a_writable_cache(set_compilation_cache_dir, tmp_path):
    set_compilation_cache_dir(tmp_path / "cache")

    training_utils.require_writable_compilation_cache()

    assert jax.config.jax_raise_persistent_cache_errors
    assert list((tmp_path / "cache").iterdir()) == []


def test_require_writable_compilation_cache_rejects_a_read_only_cache(set_compilation_cache_dir, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    cache.chmod(0o555)
    set_compilation_cache_dir(cache)

    with pytest.raises(PermissionError, match="not writable"):
        training_utils.require_writable_compilation_cache()
