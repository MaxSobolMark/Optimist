"""Tests for gs:// path parsing."""

import pytest

from optimist_data import gcs_mirror


@pytest.mark.parametrize(
    ("path", "expected_bucket", "expected_prefix"),
    [
        ("gs://YOUR-US-DATA/lerobot/RoboCOIN", "YOUR-US-DATA", "lerobot/RoboCOIN"),
        ("gs://YOUR-US-DATA/lerobot/RoboCOIN/", "YOUR-US-DATA", "lerobot/RoboCOIN"),
        ("gs://YOUR-US-DATA", "YOUR-US-DATA", ""),
    ],
)
def test_parse_gs_uri(path, expected_bucket, expected_prefix):
    assert gcs_mirror.parse_gcs_path(path) == (expected_bucket, expected_prefix)


def test_parse_rejects_mount_style_paths():
    with pytest.raises(ValueError, match="Not a gs:// path"):
        gcs_mirror.parse_gcs_path("~/gcs-YOUR-US-DATA/lerobot/RoboCOIN")
