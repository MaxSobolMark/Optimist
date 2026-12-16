import pathlib

import pytest

from optimist_data import lerobot_asset_provider
from optimist_data.rolling_fragments import loader as rolling_fragment_io


def test_resolve_payload_path_uses_only_active_ready_fragment(tmp_path):
    fragment = tmp_path / "fragments" / "ready" / "fragment"
    payload = fragment / "payloads" / "bucket" / "repo" / "data.parquet"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"payload")

    assert lerobot_asset_provider.resolve_path("gs://bucket/repo/data.parquet") == ("gs://bucket/repo/data.parquet")
    with rolling_fragment_io.activate(pathlib.Path(tmp_path), "fragment", 3):
        assert lerobot_asset_provider.resolve_path("gs://bucket/repo/data.parquet") == str(payload)
        assert lerobot_asset_provider.resolve_path("/gcs/bucket/repo/data.parquet") == str(payload)
        with pytest.raises(FileNotFoundError, match="missing payload"):
            lerobot_asset_provider.resolve_path("gs://bucket/repo/missing.parquet")

    assert rolling_fragment_io.active_transition() is None


def test_payload_routing_keeps_buckets_distinct(tmp_path):
    fragment = tmp_path / "fragments" / "ready" / "fragment"
    first = fragment / "payloads" / "bucket-a" / "same" / "data.parquet"
    second = fragment / "payloads" / "bucket-b" / "same" / "data.parquet"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    with rolling_fragment_io.activate(pathlib.Path(tmp_path), "fragment", 0):
        assert lerobot_asset_provider.resolve_path("gs://bucket-a/same/data.parquet") == str(first)
        assert lerobot_asset_provider.resolve_path("gs://bucket-b/same/data.parquet") == str(second)
