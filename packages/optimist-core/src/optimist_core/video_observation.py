"""Utilities for constructing video-model policy observations.

Robot clients that run without JAX (the planner harness's rig client and console) import this module, so
`array_typing`, which is JAX-based, is imported only for annotations, which `from __future__ import annotations`
keeps unevaluated. Torch is likewise imported lazily.
"""

from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

import optimist_core.image_view_config as _image_view_config

if TYPE_CHECKING:
    import torch

    from optimist_core import array_typing as at

logger = logging.getLogger(__name__)

# How the three cameras tile a composite; mirrors `image_view_config.ImageViewConfig.tile_layout`.
TileLayout = Literal["fastwam", "row"]


def camera_tile_shapes(
    composite_height: int, composite_width: int, tile_layout: TileLayout
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """(height, width) of each of a composite's three camera tiles, in tile-slot order.

    The slots are named for their "fastwam" positions throughout this module (`top`, `bottom_left`,
    `bottom_right`): "fastwam" gives slot 0 the full-width upper half and slots 1 and 2 the lower
    quadrants, while "row" places the three slots left to right at the full height.
    """
    if composite_height <= 0 or composite_width <= 0:
        raise ValueError("Composite dimensions must be positive.")
    if tile_layout == "row":
        if composite_width % 3:
            raise ValueError("The row layout needs a composite width divisible by three.")
        tile_shape = (composite_height, composite_width // 3)
        return tile_shape, tile_shape, tile_shape
    if tile_layout != "fastwam":
        raise ValueError(f"Unknown tile layout: {tile_layout!r}.")
    if composite_height % 2 or composite_width % 2:
        raise ValueError("Composite dimensions must be even so the camera tiles divide exactly.")
    half_height, half_width = composite_height // 2, composite_width // 2
    return (half_height, composite_width), (half_height, half_width), (half_height, half_width)


def mean_camera_crop_window(
    frame_shape: tuple[int, int],
    tile_shape: tuple[int, int],
    scale: float,
    *,
    bottom_biased: bool,
    geometry: _image_view_config.CropGeometry = "tile_aspect",
) -> tuple[int, int, int, int]:
    """(top, left, height, width) in pixels of a training camera crop window at its mean placement.

    Training (`image_view_config.CameraCropConfig`, drawn by `lerobot_composite_video.sample_camera_crop_windows`)
    places each window at a random position inside the frame; inference uses the window's expected
    position instead. The window has `tile_shape`'s aspect ratio, spans `scale` of the largest box with
    that aspect in the frame, and is centred horizontally. Its vertical position, as a share of the free
    vertical space, is uniform with mean 1/2 for an unbiased slot and `1 - Beta(1, bottom_bias)` with mean
    3/4 for a `bottom_biased` (wrist) slot at the default `CameraCropConfig.bottom_bias` of 3. `frame_shape`
    must have the camera's display aspect ratio, as training decodes it.

    With `geometry="frame_aspect"` (`CameraCropConfig.geometry` of a policy trained before tile-aspect windows)
    the window instead spans `scale` of the frame's height and width and `tile_shape` is unused; `frame_shape`
    is then the camera squeezed to its tile's aspect, as `CameraCropConfig.min_box_shape` sizes it.
    """
    return _image_view_config.crop_window_pixels(
        frame_shape,
        tile_shape,
        scale,
        vertical_position=0.75 if bottom_biased else 0.5,
        horizontal_position=0.5,
        geometry=geometry,
    )


# A camera crop window as fractions of its frame: (left, top, width, height), each in [0, 1]. Fractions survive the
# aspect-breaking resize clients apply before cropping, so one window describes the raw camera frame and the resized
# frame alike.
CropWindow = tuple[float, float, float, float]
# How far a given window's aspect may stray from the one its geometry requires: a window drawn by hand on a scaled-down
# picture is off by a pixel or two.
CROP_WINDOW_ASPECT_TOLERANCE = 0.03


def mean_camera_crop_fractions(
    frame_shape: tuple[int, int],
    tile_shape: tuple[int, int],
    scale: float,
    *,
    bottom_biased: bool,
    geometry: _image_view_config.CropGeometry = "tile_aspect",
) -> CropWindow:
    """`mean_camera_crop_window` as fractions of `frame_shape`: the training window a client crops by default."""
    top, left, height, width = mean_camera_crop_window(
        frame_shape, tile_shape, scale, bottom_biased=bottom_biased, geometry=geometry
    )
    frame_height, frame_width = frame_shape
    return left / frame_width, top / frame_height, width / frame_width, height / frame_height


def crop_window_aspect(
    frame_shape: tuple[int, int], tile_shape: tuple[int, int], geometry: _image_view_config.CropGeometry
) -> float:
    """The width / height ratio, in fractions of `frame_shape`, that a crop window must have under `geometry`.

    A "tile_aspect" window has the tile's aspect in the frame's pixels; a "frame_aspect" window spans the same share
    of the frame's height and width.
    """
    if geometry == "frame_aspect":
        return 1.0
    frame_height, frame_width = frame_shape
    tile_height, tile_width = tile_shape
    return (tile_width / tile_height) * (frame_height / frame_width)


def validate_crop_window(
    window: CropWindow,
    frame_shape: tuple[int, int],
    tile_shape: tuple[int, int],
    geometry: _image_view_config.CropGeometry,
) -> None:
    """Raise ValueError for a window outside its frame or with an aspect other than `crop_window_aspect`'s."""
    if len(window) != 4 or not all(np.isfinite(value) for value in window):
        raise ValueError(f"A crop window is four finite fractions (left, top, width, height), got {window!r}.")
    left, top, width, height = window
    if width <= 0 or height <= 0 or left < 0 or top < 0 or left + width > 1 + 1e-6 or top + height > 1 + 1e-6:
        raise ValueError(f"The crop window {window!r} must lie inside its frame (fractions in [0, 1]).")
    wanted = crop_window_aspect(frame_shape, tile_shape, geometry)
    if abs(width / height / wanted - 1.0) > CROP_WINDOW_ASPECT_TOLERANCE:
        raise ValueError(
            f"The crop window {window!r} has width / height {width / height:.3f} of its frame; the served model's "
            f"{geometry} crops need {wanted:.3f}."
        )


def crop_frame_to_window(
    frame: at.UInt8[np.ndarray, "image_height image_width 3"], window: CropWindow
) -> at.UInt8[np.ndarray, "crop_height crop_width 3"]:
    """The part of `frame` inside `window` (fractions), rounded to whole pixels."""
    frame_height, frame_width = frame.shape[:2]
    left, top, width, height = window
    row, column = round(top * frame_height), round(left * frame_width)
    crop_height = max(1, min(frame_height - row, round(height * frame_height)))
    crop_width = max(1, min(frame_width - column, round(width * frame_width)))
    return frame[row : row + crop_height, column : column + crop_width]


def resize_frame(
    frame: at.UInt8[np.ndarray, "image_height image_width 3"], height: int, width: int
) -> at.UInt8[np.ndarray, "height width 3"]:
    """Reduce a frame to `height`x`width`, the aspect-breaking scale the dataset converters use."""
    if frame.shape[0] == height and frame.shape[1] == width:
        return frame
    if frame.strides[-1] < 0:
        # A channel-reversed view (an RGB view of a BGR camera frame): PIL would first copy it element by element,
        # holding the GIL, which takes longer than the resize. The channels resample independently, so resizing the
        # stored frame and reversing the small result gives the same pixels.
        return np.ascontiguousarray(resize_frame(frame[:, :, ::-1], height, width)[:, :, ::-1])
    from PIL import Image

    return np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR))


def camera_crop_geometry_from_server_metadata(
    metadata: dict[str, Any], *, crops_requested: bool
) -> _image_view_config.CropGeometry | None:
    """The `CameraCropConfig.geometry` the server's model trained its camera crops under, or None for uncropped cameras.

    A client that crops its camera frames must crop as the served model trained, and the geometry is a property of
    the served config (`image_view_config.camera_crop_policy_metadata`), so the client reads it from the server
    rather than assuming it. This refuses crops requested of a server that publishes no geometry and a published
    geometry that is neither of the two known ones. A client that requests no crops against a server that publishes
    a geometry runs uncropped and logs a warning, since the model trained on cropped cameras.
    """
    geometry = metadata.get(_image_view_config.CAMERA_CROP_GEOMETRY_METADATA_KEY)
    if geometry is None:
        if crops_requested:
            raise ValueError(
                "Camera crops were requested, but the server publishes no "
                f"{_image_view_config.CAMERA_CROP_GEOMETRY_METADATA_KEY!r}: the served model was not trained on "
                "cropped cameras, or its serving config does not state the crop geometry it trained under."
            )
        return None
    if geometry not in ("tile_aspect", "frame_aspect"):
        raise ValueError(
            f"The server's {_image_view_config.CAMERA_CROP_GEOMETRY_METADATA_KEY!r} must be 'tile_aspect' or "
            f"'frame_aspect', got {geometry!r}."
        )
    if not crops_requested:
        logger.warning(
            "The served model trained on cropped cameras (%s windows), but no camera crops were requested; running "
            "uncropped, which does not match what it learned. Pass the crop scales it trained with to crop.",
            geometry,
        )
        return None
    return geometry


def compose_policy_camera_tiles(
    top: at.UInt8[np.ndarray, "top_height top_width 3"],
    bottom_left: at.UInt8[np.ndarray, "bottom_left_height bottom_left_width 3"],
    bottom_right: at.UInt8[np.ndarray, "bottom_right_height bottom_right_width 3"],
    *,
    composite_height: int,
    composite_width: int,
    tile_layout: TileLayout = "fastwam",
) -> tuple[
    at.UInt8[np.ndarray, "top_tile_height top_tile_width 3"],
    at.UInt8[np.ndarray, "bottom_left_tile_height bottom_left_tile_width 3"],
    at.UInt8[np.ndarray, "bottom_right_tile_height bottom_right_tile_width 3"],
]:
    """Resize camera frames to the tiles of a composite.

    The tile shapes are the part that matters and the part that is easy to lose. Under "fastwam" the
    top camera fills the full-width upper half while each wrist camera gets a quadrant, so the three
    tiles carry two different aspect ratios, neither of them the camera's. `resize_with_pad`
    letterboxes each one differently on its way to the model's square input, and a frame taken
    straight to that square instead arrives at a different scale and vertical offset than anything
    the model saw. Under "row" the three tiles share one aspect, which still need not be the camera's.
    """
    torch = importlib.import_module("torch")

    def to_tile(
        image: at.UInt8[np.ndarray, "source_height source_width 3"], tile_shape: tuple[int, int]
    ) -> at.UInt8[np.ndarray, "tile_height tile_width 3"]:
        stack = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        if stack.shape[2:] != tile_shape:
            stack = torch.nn.functional.interpolate(stack, size=tile_shape, mode="bilinear", align_corners=False)
        return np.clip(stack[0].permute(1, 2, 0).numpy() * 255.0, 0, 255).astype(np.uint8)

    top_shape, bottom_left_shape, bottom_right_shape = camera_tile_shapes(
        composite_height, composite_width, tile_layout
    )
    return to_tile(top, top_shape), to_tile(bottom_left, bottom_left_shape), to_tile(bottom_right, bottom_right_shape)


def compose_observation_frame_uint8(
    top: at.UInt8[np.ndarray, "top_height top_width 3"],
    bottom_left: at.UInt8[np.ndarray, "bottom_left_height bottom_left_width 3"],
    bottom_right: at.UInt8[np.ndarray, "bottom_right_height bottom_right_width 3"],
    *,
    composite_height: int,
    composite_width: int,
    tile_layout: TileLayout = "fastwam",
) -> at.UInt8[np.ndarray, "composite_height composite_width 3"]:
    """Build a uint8 camera composite for transport before model-input normalization.

    The layout and bilinear resizing match `compose_observation_video`. Quantization truncates
    each resized pixel to uint8, introducing at most 2/255 error after normalization to [-1, 1].
    """
    tiles = compose_policy_camera_tiles(
        top,
        bottom_left,
        bottom_right,
        composite_height=composite_height,
        composite_width=composite_width,
        tile_layout=tile_layout,
    )
    if tile_layout == "row":
        return np.concatenate(tiles, axis=1)
    top_tile, bottom_left_tile, bottom_right_tile = tiles
    return np.concatenate([top_tile, np.concatenate([bottom_left_tile, bottom_right_tile], axis=1)], axis=0)


def observation_video_from_uint8_frames(
    frames: at.UInt8[np.ndarray, "num_frames composite_height composite_width 3"],
) -> at.Float[np.ndarray, "3 num_frames composite_height composite_width"]:
    """Normalize RGB composites to float32 in the model's [-1, 1] range, preserving frame order."""
    if frames.ndim != 4 or frames.shape[3] != 3 or frames.dtype != np.uint8:
        raise ValueError(f"Composite frames must be a TxHxWx3 uint8 stack, got {frames.shape} {frames.dtype}.")
    return np.ascontiguousarray((frames.astype(np.float32) / 255.0 * 2.0 - 1.0).transpose(3, 0, 1, 2))


def compose_observation_video(
    top: at.UInt8[np.ndarray, "top_height top_width 3"],
    bottom_left: at.UInt8[np.ndarray, "bottom_left_height bottom_left_width 3"],
    bottom_right: at.UInt8[np.ndarray, "bottom_right_height bottom_right_width 3"],
    *,
    composite_height: int,
    composite_width: int,
    tile_layout: TileLayout = "fastwam",
) -> at.Float[np.ndarray, "3 1 composite_height composite_width"]:
    """Build the normalized single-frame camera composite used by joint video models.

    Under "fastwam" the top camera occupies the full-width upper half and the other cameras the
    lower-left and lower-right quadrants; under "row" the three sit side by side in argument
    order. The result is channel-first float32 in [-1, 1].
    """
    tile_shapes = camera_tile_shapes(composite_height, composite_width, tile_layout)
    torch = importlib.import_module("torch")

    def to_tile(
        image: at.UInt8[np.ndarray, "source_height source_width 3"], tile_shape: tuple[int, int]
    ) -> at.Float[torch.Tensor, "1 3 tile_height tile_width"]:
        stack = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        if stack.shape[2:] == tile_shape:
            return stack
        return torch.nn.functional.interpolate(stack, size=tile_shape, mode="bilinear", align_corners=False)

    tiles = [
        to_tile(image, tile_shape)
        for image, tile_shape in zip((top, bottom_left, bottom_right), tile_shapes, strict=True)
    ]
    if tile_layout == "row":
        composite = torch.cat(tiles, dim=3)
    else:
        top_tile, bottom_left_tile, bottom_right_tile = tiles
        composite = torch.cat([top_tile, torch.cat([bottom_left_tile, bottom_right_tile], dim=3)], dim=2)
    return (composite * 2.0 - 1.0).permute(1, 0, 2, 3).contiguous().numpy()
