"""DreamZero-style temporally consistent video augmentation."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from optimist_core import array_typing as at


def _rgb_to_hsv(rgb: at.Float[at.Array, "*pixels 3"]) -> at.Float[at.Array, "*pixels 3"]:
    """Convert normalized RGB values to HSV with every output component in [0, 1]."""
    red, green, blue = jnp.moveaxis(rgb, -1, 0)
    value = jnp.max(rgb, axis=-1)
    minimum = jnp.min(rgb, axis=-1)
    delta = value - minimum
    safe_delta = jnp.where(delta > 0, delta, 1.0)
    saturation = jnp.where(value > 0, delta / value, 0.0)
    red_offset = (value - red) / safe_delta
    green_offset = (value - green) / safe_delta
    blue_offset = (value - blue) / safe_delta
    hue = jnp.where(
        red == value,
        blue_offset - green_offset,
        jnp.where(green == value, 2.0 + red_offset - blue_offset, 4.0 + green_offset - red_offset),
    )
    hue = jnp.where(delta > 0, jnp.mod(hue / 6.0, 1.0), 0.0)
    return jnp.stack((hue, saturation, value), axis=-1)


def _hsv_to_rgb(hsv: at.Float[at.Array, "*pixels 3"]) -> at.Float[at.Array, "*pixels 3"]:
    """Convert normalized HSV values to RGB with every output component in [0, 1]."""
    hue, saturation, value = jnp.moveaxis(hsv, -1, 0)
    hue_sector = jnp.floor(hue * 6.0).astype(jnp.int32)
    fraction = hue * 6.0 - jnp.floor(hue * 6.0)
    p = value * (1.0 - saturation)
    q = value * (1.0 - fraction * saturation)
    t = value * (1.0 - (1.0 - fraction) * saturation)
    sector = jnp.mod(hue_sector, 6)
    red = jnp.select(
        (sector == 0, sector == 1, sector == 2, sector == 3, sector == 4),
        (value, q, p, p, t),
        default=value,
    )
    green = jnp.select(
        (sector == 0, sector == 1, sector == 2, sector == 3, sector == 4),
        (t, value, value, q, p),
        default=p,
    )
    blue = jnp.select(
        (sector == 0, sector == 1, sector == 2, sector == 3, sector == 4),
        (p, p, t, value, value),
        default=q,
    )
    return jnp.stack((red, green, blue), axis=-1)


def augment_video_clip(
    rng: at.KeyArrayLike,
    video: at.Float[at.Array, "b c t h w"],
    *,
    crop: bool = True,
) -> at.Float[at.Array, "b c t h w"]:
    """Apply one DreamZero transform per [-1, 1] RGB clip, preserving shape and dtype.

    Each clip draws its own parameters and applies them to every one of its frames: with ``crop``, a
    random 95% crop resized back to the full frame, then brightness, contrast, saturation and hue
    jitter in a random order. ``crop=False`` keeps only the color jitter, for clips whose cameras
    were already cropped one by one before tiling.
    """
    batch_size, channels, num_frames, height, width = video.shape
    if channels != 3:
        raise ValueError(f"DreamZero video augmentation requires RGB clips, got {channels} channels.")
    crop_height = int(height * 0.95)
    crop_width = int(width * 0.95)

    def augment_one(
        sample_rng: at.KeyArrayLike,
        clip: at.Float[at.Array, "c t h w"],
    ) -> at.Float[at.Array, "c t h w"]:
        crop_rng, brightness_rng, contrast_rng, saturation_rng, hue_rng, order_rng = jax.random.split(sample_rng, 6)
        if crop:
            crop_y_rng, crop_x_rng = jax.random.split(crop_rng)
            crop_y = jax.random.randint(crop_y_rng, (), 0, height - crop_height + 1)
            crop_x = jax.random.randint(crop_x_rng, (), 0, width - crop_width + 1)
            clip = jax.lax.dynamic_slice(clip, (0, 0, crop_y, crop_x), (channels, num_frames, crop_height, crop_width))
            clip = jax.image.resize(clip, (channels, num_frames, height, width), method="linear", antialias=True)
        clip = jnp.clip(clip / 2.0 + 0.5, 0.0, 1.0)

        brightness = jax.random.uniform(brightness_rng, (), dtype=clip.dtype, minval=0.7, maxval=1.3)
        contrast = jax.random.uniform(contrast_rng, (), dtype=clip.dtype, minval=0.6, maxval=1.4)
        saturation = jax.random.uniform(saturation_rng, (), dtype=clip.dtype, minval=0.5, maxval=1.5)
        hue = jax.random.uniform(hue_rng, (), dtype=clip.dtype, minval=-0.08, maxval=0.08)
        operation_order = jax.random.permutation(order_rng, 4)

        def grayscale(image: at.Float[at.Array, "c t h w"]) -> at.Float[at.Array, "1 t h w"]:
            return jnp.sum(
                image * jnp.asarray((0.2989, 0.587, 0.114), dtype=image.dtype)[:, None, None, None],
                axis=0,
                keepdims=True,
            )

        def adjust_brightness(image: at.Float[at.Array, "c t h w"]) -> at.Float[at.Array, "c t h w"]:
            return image * brightness

        def adjust_contrast(image: at.Float[at.Array, "c t h w"]) -> at.Float[at.Array, "c t h w"]:
            frame_mean = jnp.mean(grayscale(image), axis=(2, 3), keepdims=True)
            return (image - frame_mean) * contrast + frame_mean

        def adjust_saturation(image: at.Float[at.Array, "c t h w"]) -> at.Float[at.Array, "c t h w"]:
            luminance = grayscale(image)
            return (image - luminance) * saturation + luminance

        def adjust_hue(image: at.Float[at.Array, "c t h w"]) -> at.Float[at.Array, "c t h w"]:
            channel_last = jnp.moveaxis(image, 0, -1)
            hsv = _rgb_to_hsv(channel_last)
            hsv = hsv.at[..., 0].set(jnp.mod(hsv[..., 0] + hue, 1.0))
            return jnp.moveaxis(_hsv_to_rgb(hsv), -1, 0)

        def apply_operation(
            index: int,
            current: at.Float[at.Array, "c t h w"],
        ) -> at.Float[at.Array, "c t h w"]:
            operation = operation_order[index]
            return jax.lax.switch(
                operation,
                (adjust_brightness, adjust_contrast, adjust_saturation, adjust_hue),
                current,
            )

        clip = jax.lax.fori_loop(0, 4, apply_operation, clip)
        return (jnp.clip(clip, 0.0, 1.0) * 2.0 - 1.0).astype(video.dtype)

    sample_rngs = jax.random.split(rng, batch_size)
    return jax.vmap(augment_one)(sample_rngs, video)
