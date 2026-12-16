from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from optimist.video_prediction import dreamzero_augmentation


def test_augmentation_is_temporally_consistent_and_deterministic():
    frame = jnp.linspace(-1.0, 1.0, 3 * 12 * 16, dtype=jnp.float32).reshape(3, 1, 12, 16)
    video = jnp.broadcast_to(frame, (2, 3, 5, 12, 16))

    augmented = dreamzero_augmentation.augment_video_clip(jax.random.key(7), video)
    repeated = dreamzero_augmentation.augment_video_clip(jax.random.key(7), video)

    np.testing.assert_array_equal(augmented, repeated)
    np.testing.assert_allclose(
        augmented[:, :, 1:],
        jnp.broadcast_to(augmented[:, :, :1], augmented[:, :, 1:].shape),
        atol=1e-6,
    )
    assert augmented.shape == video.shape
    assert jnp.min(augmented) >= -1.0
    assert jnp.max(augmented) <= 1.0


def test_augmentation_preserves_bfloat16():
    video = jnp.linspace(-1.0, 1.0, 2 * 3 * 5 * 12 * 16, dtype=jnp.bfloat16).reshape(2, 3, 5, 12, 16)

    augmented = dreamzero_augmentation.augment_video_clip(jax.random.key(7), video)

    assert augmented.dtype == jnp.bfloat16


def test_color_only_augmentation_keeps_every_pixel_in_place():
    left = jnp.broadcast_to(jnp.asarray((0.6, -0.2, 0.1))[:, None, None, None], (3, 4, 12, 8))
    right = jnp.broadcast_to(jnp.asarray((-0.5, 0.4, 0.8))[:, None, None, None], (3, 4, 12, 8))
    video = jnp.concatenate((left, right), axis=-1)[None]

    augmented = dreamzero_augmentation.augment_video_clip(jax.random.key(3), video, crop=False)

    np.testing.assert_allclose(augmented[..., :8], jnp.broadcast_to(augmented[..., :1], augmented[..., :8].shape))
    np.testing.assert_allclose(augmented[..., 8:], jnp.broadcast_to(augmented[..., 8:9], augmented[..., 8:].shape))
    assert not np.allclose(augmented, video)


def test_rgb_hsv_round_trip():
    rgb = jnp.asarray(
        [[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.2, 0.7, 0.4], [0.9, 0.1, 0.3]]],
        dtype=jnp.float32,
    )
    np.testing.assert_allclose(
        dreamzero_augmentation._hsv_to_rgb(dreamzero_augmentation._rgb_to_hsv(rgb)),
        rgb,
        atol=1e-6,
    )
