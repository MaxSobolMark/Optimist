import numpy as np
import pytest

from optimist_client import image_codec


def _make_image(height=32, width=48, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _make_smooth_image(height=64, width=64):
    # JPEG is a lossy codec for spatially-correlated photo-like content; pure random noise (as
    # used elsewhere in this file to check shape/tagging behavior) compresses very poorly and
    # is a poor stand-in for a realistic PSNR bound, so this generates a smooth gradient instead.
    y_coords, x_coords = np.meshgrid(np.linspace(0, 255, height), np.linspace(0, 255, width), indexing="ij")
    red = y_coords
    green = x_coords
    blue = (y_coords + x_coords) / 2
    return np.stack([red, green, blue], axis=-1).astype(np.uint8)


class TestEncodeDecodeRoundTrip:
    def test_walks_nested_dicts_and_tags_only_image_leaves(self):
        image = _make_image()
        tree = {
            "observation": {
                "base_0_rgb": image,
                "state": np.zeros((7,), dtype=np.float32),
            },
            "prompt": "pick up the cup",
        }

        encoded = image_codec.encode_jpeg_images(tree)

        assert set(encoded["observation"]["base_0_rgb"].keys()) == {"__jpeg__"}
        assert isinstance(encoded["observation"]["base_0_rgb"]["__jpeg__"], bytes)
        # Non-image leaves pass through unchanged.
        np.testing.assert_array_equal(encoded["observation"]["state"], tree["observation"]["state"])
        assert encoded["prompt"] == "pick up the cup"

    def test_decode_inverts_encode_preserving_shape_and_dtype(self):
        image = _make_image(height=40, width=64)
        tree = {"observation": {"base_0_rgb": image}}

        decoded = image_codec.decode_images(image_codec.encode_jpeg_images(tree, quality=90))
        reconstructed = decoded["observation"]["base_0_rgb"]

        assert reconstructed.dtype == np.uint8
        assert reconstructed.shape == image.shape

    def test_decode_reconstruction_is_close_to_original_at_high_quality(self):
        image = _make_smooth_image(height=64, width=64)
        tree = {"observation": {"base_0_rgb": image}}

        decoded = image_codec.decode_images(image_codec.encode_jpeg_images(tree, quality=95))
        reconstructed = decoded["observation"]["base_0_rgb"]

        mean_squared_error = np.mean((image.astype(np.float64) - reconstructed.astype(np.float64)) ** 2)
        # JPEG is lossy; this is a loose PSNR-style sanity bound (>= ~30dB), not a byte-exact check.
        psnr = float("inf") if mean_squared_error == 0 else 10 * np.log10((255.0**2) / mean_squared_error)
        assert psnr > 30.0


class TestIdentityWhenUntagged:
    def test_decode_is_identity_on_a_tree_with_no_jpeg_tags(self):
        tree = {
            "observation": {"base_0_rgb": _make_image(), "state": np.arange(5, dtype=np.float32)},
            "prompt": "pick up the cup",
        }
        decoded = image_codec.decode_images(tree)
        np.testing.assert_array_equal(decoded["observation"]["base_0_rgb"], tree["observation"]["base_0_rgb"])
        np.testing.assert_array_equal(decoded["observation"]["state"], tree["observation"]["state"])
        assert decoded["prompt"] == tree["prompt"]

    def test_encode_leaves_non_image_arrays_untouched(self):
        tree = {
            "state": np.zeros((4,), dtype=np.float32),
            "mask": np.ones((3,), dtype=bool),
            "grayscale": np.zeros((10, 10), dtype=np.uint8),  # Not HWC-3, so not an "image" here.
        }
        encoded = image_codec.encode_jpeg_images(tree)
        np.testing.assert_array_equal(encoded["state"], tree["state"])
        np.testing.assert_array_equal(encoded["mask"], tree["mask"])
        np.testing.assert_array_equal(encoded["grayscale"], tree["grayscale"])


class TestMalformedTag:
    def test_decode_raises_on_non_image_bytes_under_the_tag(self):
        with pytest.raises(ValueError, match="Malformed"):
            image_codec.decode_images({"__jpeg__": b"not actually a jpeg"})

    def test_decode_raises_on_an_empty_frame_stack(self):
        with pytest.raises(ValueError, match="Malformed"):
            image_codec.decode_images({"__jpeg_frames__": []})


class TestFrameStacks:
    def test_a_stack_round_trips_one_jpeg_per_frame(self):
        stack = np.stack([_make_smooth_image(height=48, width=64)] * 3)
        encoded = image_codec.encode_jpeg_images({"history": stack}, quality=95)

        assert len(encoded["history"]["__jpeg_frames__"]) == 3
        decoded = image_codec.decode_images(encoded)["history"]
        assert decoded.dtype == np.uint8
        assert decoded.shape == stack.shape
        assert np.abs(decoded.astype(np.int16) - stack.astype(np.int16)).mean() < 3

    def test_an_empty_stack_is_sent_raw(self):
        empty = np.zeros((0, 4, 4, 3), np.uint8)
        encoded = image_codec.encode_jpeg_images({"history": empty})

        assert encoded["history"] is empty
        assert image_codec.decode_images(encoded)["history"] is empty


class TestH264:
    def test_a_frame_stack_and_an_image_round_trip_close_to_the_originals(self):
        rng = np.random.default_rng(0)
        base = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        # A slowly changing clip, like a request's history.
        stack = np.stack([np.roll(base, shift, axis=1) for shift in range(5)])
        tree = {"history": stack, "current": stack[-1], "state": np.zeros(3, np.float32)}
        encoded = image_codec.encode_h264_images(tree, crf=12)
        assert set(encoded["history"]) == {"__h264_frames__"}
        assert set(encoded["current"]) == {"__h264__"}
        assert encoded["state"] is tree["state"]
        decoded = image_codec.decode_images(encoded)
        assert decoded["history"].shape == stack.shape
        assert decoded["current"].shape == base.shape
        for original, got in ((stack, decoded["history"]), (stack[-1], decoded["current"])):
            mse = np.mean((got.astype(np.float64) - original.astype(np.float64)) ** 2)
            assert 10 * np.log10(255**2 / mse) > 30

    def test_bytes_that_are_not_h264_are_refused(self):
        with pytest.raises(ValueError, match="__h264_frames__"):
            image_codec.decode_images({"__h264_frames__": b"not a clip"})
