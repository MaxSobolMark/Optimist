import numpy as np
import pytest

import optimist_client.image_tools as image_tools


@pytest.mark.parametrize(
    ("input_shape", "height", "width"),
    [((2, 10, 10, 3), 20, 20), ((3, 30, 30, 3), 15, 15), ((1, 50, 50, 3), 50, 50)],
    ids=["upscale", "downscale", "same_size"],
)
def test_resize_with_pad_keeps_content_when_the_aspect_ratio_matches(input_shape, height, width):
    images = np.full(input_shape, 200, dtype=np.uint8)

    resized_images = image_tools.resize_with_pad(images, height, width)

    assert resized_images.shape == (input_shape[0], height, width, 3)
    assert np.all(resized_images == 200)


def test_resize_with_pad_pads_the_short_side_with_black():
    # 256x320 fits a 60x80 target as 60x75, leaving 5 columns of padding split 2 left / 3 right.
    images = np.full((1, 256, 320, 3), 200, dtype=np.uint8)

    resized_images = image_tools.resize_with_pad(images, 60, 80)

    assert resized_images.shape == (1, 60, 80, 3)
    assert np.all(resized_images[:, :, :2] == 0)
    assert np.all(resized_images[:, :, 2:77] == 200)
    assert np.all(resized_images[:, :, 77:] == 0)


def test_resize_stretch_fills_the_frame_without_padding():
    images = np.full((2, 224, 544, 3), 255, dtype=np.uint8)
    stretched = image_tools.resize_stretch(images, 224, 224)
    assert stretched.shape == (2, 224, 224, 3)
    assert stretched.dtype == np.uint8
    assert np.all(stretched == 255)
    assert np.any(image_tools.resize_with_pad(images, 224, 224) == 0)


def test_resize_stretch_handles_unbatched_images_and_same_size_passthrough():
    assert image_tools.resize_stretch(np.zeros((10, 30, 3), dtype=np.uint8), 8, 8).shape == (8, 8, 3)
    same_size = np.zeros((8, 8, 3), dtype=np.uint8)
    assert image_tools.resize_stretch(same_size, 8, 8) is same_size
