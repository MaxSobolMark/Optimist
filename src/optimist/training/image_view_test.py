"""Tests for ImageViewConfig validation."""

from __future__ import annotations

import pytest

from optimist_core.image_view_config import ImageViewConfig


class TestImageViewConfigValidation:
    def test_rejects_wrong_camera_count(self):
        with pytest.raises(ValueError, match="exactly 3"):
            ImageViewConfig(
                output_key="obs",
                camera_layout=("cam0", "cam1"),
                composite_height=256,
                composite_width=448,
                offsets=(0.0,),
            )

    @pytest.mark.parametrize(
        ("composite_height", "composite_width", "expected_match"),
        [(255, 448, "composite_height must be divisible by 2"), (256, 447, "composite_width must be divisible by 2")],
    )
    def test_rejects_odd_composite_dimensions(self, composite_height, composite_width, expected_match):
        with pytest.raises(ValueError, match=expected_match):
            ImageViewConfig(
                output_key="obs",
                camera_layout=("a", "b", "c"),
                composite_height=composite_height,
                composite_width=composite_width,
                offsets=(0.0,),
            )
