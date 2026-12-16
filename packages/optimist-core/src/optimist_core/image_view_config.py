"""Training-time view configuration for raw-image (pre-VAE) inputs.

`ImageViewConfig` describes how a loader composites camera frames at chosen offsets into one video per
sample, and `CameraCropConfig` the random per-camera crop applied before tiling.
"""

from collections.abc import Sequence
import dataclasses
import math
from typing import Literal

# Which window a `CameraCropConfig` crops: "tile_aspect" windows have their tile's aspect ratio and cameras decode at
# their display aspect; "frame_aspect" windows keep the camera's decoded aspect and cameras decode squeezed to their
# tile's aspect (`CameraCropConfig.geometry`).
CropGeometry = Literal["tile_aspect", "frame_aspect"]

# The `camera_layout` entry of a slot whose dataset records no camera there: its tile is `ABSENT_CAMERA_GRAY` and
# `camera_presence` reports it absent.
ABSENT_CAMERA = "absent"
# Mid-gray in [0, 1] (0 after the [-1, 1] normalization the video encoders take).
ABSENT_CAMERA_GRAY = 0.5


def camera_presence(camera_layout: Sequence[str]) -> tuple[bool, ...]:
    """Whether each slot of `camera_layout` holds a recorded camera."""
    return tuple(camera != ABSENT_CAMERA for camera in camera_layout)


def present_cameras(camera_layout: Sequence[str]) -> tuple[str, ...]:
    """The recorded cameras of `camera_layout`, in tile order."""
    return tuple(camera for camera in camera_layout if camera != ABSENT_CAMERA)


@dataclasses.dataclass(frozen=True)
class ImageViewConfig:
    """Training-time configuration for slicing raw-image (pre-VAE) sequences into composite videos.

    The view reads raw RGB frames from the LeRobot episode at a user-specified list of offsets and
    composites the selected cameras into a single image per timestep. Used by joint video models
    that run the VAE encode inside `compute_loss`.

    The three cameras of `camera_layout` are tiled into each composite frame as `tile_layout` describes.
    """

    output_key: str
    """Key name in the batch dict (e.g., "observation_video" or "prediction_video")."""

    camera_layout: tuple[str, str, str]
    """Image keys in tile order (see `tile_layout` for where each tile sits). A slot may be `ABSENT_CAMERA` for a
    dataset without that camera; at least one slot must name a recorded camera."""

    composite_height: int
    """Pixel height of each composite frame. Must be even for every layout; the "fastwam" layout
    splits it into top and bottom halves."""

    composite_width: int
    """Pixel width of each composite frame. Must be even for every layout; the "fastwam" layout
    splits the bottom half into two equal tiles. The "row" layout additionally requires
    divisibility by 3."""

    offsets: tuple[float, ...] = ()
    """Per-frame offsets **in seconds** relative to the current step. Converted to integer
    raw-frame indices at dataset-apply time using the dataset's source FPS. May be non-uniform
    (e.g. `(0.0, 0.5, 1.0, 2.0, 3.0, 4.0)`). For past-facing obs frames, use negative values.

    May be left empty: the data-config factory fills them from the model config's
    `image_view_offsets` (see `optimist_data.data_config.resolve_image_view_offsets`) before the view reaches a
    `DataConfig`."""

    normalize_to: Literal["unit", "minus_one_one"] = "minus_one_one"
    """Output float range. "minus_one_one" → [-1, 1] (what the video VAE expects).
    "unit" → [0, 1]."""

    tile_layout: Literal["fastwam", "row"] = "fastwam"
    """How the three cameras are arranged in the composite.

    "fastwam": `camera_layout[0]` spans the full width of the top half, and `camera_layout[1]` and
    `camera_layout[2]` fill the bottom-left and bottom-right quadrants. The top tile's aspect ratio
    is always twice the bottom tiles', so the top camera and the two bottom cameras cannot share
    one aspect ratio and are anamorphically squeezed by different factors.

    "row": the three cameras sit side by side, left to right in `camera_layout` order, as equal
    full-height tiles, so every camera gets the same tile aspect, `composite_width / 3 :
    composite_height`; a composite four times as wide as it is tall gives 4:3 tiles. Under a
    `CameraCropConfig` each camera is cropped to its tile's aspect before it is resized; without
    one it is resized to its tile whole, so a camera whose native aspect differs from the tile's is
    squeezed.

    A view that reads precomposed composite videos must name the layout they were encoded with:
    their `composite_<H>x<W>` directory records only the size, so a mismatch splits into wrong
    camera tiles without error."""

    def __post_init__(self) -> None:
        if len(self.camera_layout) != 3:
            raise ValueError(
                f"ImageViewConfig.camera_layout must have exactly 3 entries (in tile order), "
                f"got {len(self.camera_layout)}: {self.camera_layout}"
            )
        if not present_cameras(self.camera_layout):
            raise ValueError(f"ImageViewConfig.camera_layout names no recorded camera: {self.camera_layout}")
        if self.composite_height % 2 != 0:
            raise ValueError(f"ImageViewConfig.composite_height must be divisible by 2, got {self.composite_height}")
        if self.composite_width % 2 != 0:
            raise ValueError(f"ImageViewConfig.composite_width must be divisible by 2, got {self.composite_width}")
        if self.tile_layout == "row" and self.composite_width % 3 != 0:
            raise ValueError(
                f"ImageViewConfig.composite_width must be divisible by 3 for the row layout, got {self.composite_width}"
            )

    @property
    def tile_shapes(self) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        """(height, width) of each camera's tile, in `camera_layout` order."""
        if self.tile_layout == "row":
            row_tile = (self.composite_height, self.composite_width // 3)
            return row_tile, row_tile, row_tile
        half_height, half_width = self.composite_height // 2, self.composite_width // 2
        return (half_height, self.composite_width), (half_height, half_width), (half_height, half_width)


@dataclasses.dataclass(frozen=True)
class CameraCropConfig:
    """Random per-camera crop applied to each camera's frames before they are tiled into a composite.

    Each sample draws one crop window per tile slot, independently across slots, and holds it over
    every frame and every image view of the sample, so motion within a camera stays consistent.
    Under the default `geometry="tile_aspect"` a window has its tile's aspect ratio, so no camera is ever stretched or
    squeezed: it spans `scale` of the largest box with that aspect inside the frame (`crop_window_pixels`), with
    `scale` uniform in that slot's `scale_ranges` entry, and sits at a random position in the space the window leaves
    free. A camera wider than its tile therefore loses a random share of its sides, and one taller than its tile a
    share of its top or bottom. Windows only zoom in: nothing is ever padded.

    Under it, cameras are decoded at their display aspect ratio (`aspect_preserving_decode_shape`), so the window sees
    each camera's true geometry whatever size its video is stored at.

    `geometry="frame_aspect"` is the geometry that policies trained before tile-aspect windows were
    introduced saw, and serving one of them must reproduce it. A window then keeps the aspect ratio of the
    camera's decoded frame: it covers `scale` of the frame's height and of its width, so the camera must have
    been squeezed to its tile's aspect when decoded (to `min_box_shape`), and the window is resized to the tile.
    """

    scale_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = ((0.85, 1.0),) * 3
    """(min, max) window scale per tile slot, in `ImageViewConfig.camera_layout` order. Slot 0 is the
    top (head) camera, slots 1 and 2 the wrists."""

    bottom_biased_slots: tuple[int, ...] = (1, 2)
    """Tile slots (indices into `ImageViewConfig.camera_layout`) whose windows stay near the bottom
    of the frame, where a wrist camera sees its gripper. Every dataset puts its wrists at slots 1 and 2."""

    bottom_bias: float = 3.0
    """How strongly bottom-biased windows hug the bottom edge: the share of the free vertical space
    left below the window is Beta(1, `bottom_bias`)-distributed, so 1 is uniform and larger values
    cut less of the bottom (mean share 1 / (1 + `bottom_bias`))."""

    seed: int = 0
    """Mixed into every draw with the sample's source and frame index and a per-visit draw from the
    loader worker's RNG (see `sample_camera_crop_windows`)."""

    geometry: CropGeometry = dataclasses.field(
        default="tile_aspect", repr=False, metadata={"dataset_cache_key": "omit_if_default"}
    )
    """Window geometry. Left out of `repr` so that a frame-aspect crop keeps the repr, and so the
    `TrainConfig.video_latent_encoding_fingerprint`, it had before tile-aspect windows existed; a tile-aspect
    crop extends the fingerprint explicitly."""

    def __post_init__(self) -> None:
        if len(self.scale_ranges) != 3:
            raise ValueError(
                f"CameraCropConfig.scale_ranges needs one (min, max) per tile slot, got {self.scale_ranges}."
            )
        for slot, (min_scale, max_scale) in enumerate(self.scale_ranges):
            if not 0.0 < min_scale <= max_scale <= 1.0:
                raise ValueError(
                    f"CameraCropConfig requires 0 < min_scale <= max_scale <= 1 in every slot, got "
                    f"[{min_scale}, {max_scale}] for slot {slot}."
                )
        if len(set(self.bottom_biased_slots)) != len(self.bottom_biased_slots) or any(
            slot not in (0, 1, 2) for slot in self.bottom_biased_slots
        ):
            raise ValueError(
                f"CameraCropConfig.bottom_biased_slots must be distinct slots in (0, 1, 2), got "
                f"{self.bottom_biased_slots}."
            )
        if self.bottom_bias < 1.0:
            raise ValueError(f"CameraCropConfig.bottom_bias must be at least 1, got {self.bottom_bias}.")
        if self.geometry not in ("tile_aspect", "frame_aspect"):
            raise ValueError(
                f"CameraCropConfig.geometry must be 'tile_aspect' or 'frame_aspect', got {self.geometry!r}."
            )

    def min_box_shape(self, slot: int, tile_shape: tuple[int, int]) -> tuple[int, int]:
        """Smallest (height, width) that the largest tile-aspect box of `slot`'s decoded camera may have, so that
        its narrowest window still spans `tile_shape` (height, width) pixels and no crop is upsampled to fill
        its tile."""
        return min_box_shape_for_scale(self.scale_ranges[slot][0], tile_shape)

    def mean_vertical_position(self, slot: int) -> float:
        """Expected vertical position (0 at the top edge, 1 at the bottom) of `slot`'s windows."""
        if slot in self.bottom_biased_slots:
            return 1.0 - 1.0 / (1.0 + self.bottom_bias)
        return 0.5


CAMERA_CROP_GEOMETRY_METADATA_KEY = "camera_crop_geometry"


def camera_crop_policy_metadata(camera_crop: CameraCropConfig | None) -> dict[str, CropGeometry]:
    """The `TrainConfig.policy_metadata` entry through which a served model tells its clients how to crop.

    A client crops its camera frames itself, so it must use the geometry of the `camera_crop` the model trained
    under (`video_observation.camera_crop_geometry_from_server_metadata` reads it back). A model trained on uncropped
    cameras publishes nothing.
    """
    if camera_crop is None:
        return {}
    return {CAMERA_CROP_GEOMETRY_METADATA_KEY: camera_crop.geometry}


def min_box_shape_for_scale(scale: float, tile_shape: tuple[int, int]) -> tuple[int, int]:
    """Smallest (height, width) of a frame's largest tile-aspect box whose `scale` window spans `tile_shape`."""
    # The tolerance keeps a quotient that float division lands just above an integer (102 / 0.102 is
    # 1000.0000000000001) from rounding up a whole pixel.
    tile_height, tile_width = tile_shape
    return math.ceil(tile_height / scale - 1e-9), math.ceil(tile_width / scale - 1e-9)


def tile_aspect_box_shape(frame_shape: tuple[float, float], tile_shape: tuple[int, int]) -> tuple[float, float]:
    """(height, width) of the largest box with `tile_shape`'s aspect ratio that fits in a `frame_shape` frame."""
    frame_height, frame_width = frame_shape
    tile_height, tile_width = tile_shape
    box_height = min(frame_height, frame_width * tile_height / tile_width)
    return box_height, box_height * tile_width / tile_height


def crop_window_pixels(
    frame_shape: tuple[int, int],
    tile_shape: tuple[int, int],
    scale: float,
    vertical_position: float,
    horizontal_position: float,
    *,
    geometry: CropGeometry = "tile_aspect",
) -> tuple[int, int, int, int]:
    """(top, left, height, width) in pixels of a crop window.

    `geometry="tile_aspect"`: the window has `tile_shape`'s aspect ratio and spans `scale` of the largest
    tile-aspect box in the frame. `vertical_position` and `horizontal_position` place it within the space it
    leaves free: 0 puts it at the top (left) edge and 1 at the bottom (right) edge. Sizes are rounded to
    whole pixels, so the window's aspect matches the tile's to within a pixel.

    `geometry="frame_aspect"`: the window spans `scale` of the frame's height and of its width, whatever
    `tile_shape` is, and its corner sits `(1 - scale) * position` of the frame's size from the top-left. This
    reproduces the windows that crops drew before tile-aspect windows existed, rounding and clamping included.
    """
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"Camera crop scale must be in (0, 1], got {scale}.")
    if not (0.0 <= vertical_position <= 1.0 and 0.0 <= horizontal_position <= 1.0):
        raise ValueError(
            f"Crop window positions must be in [0, 1], got vertical {vertical_position}, "
            f"horizontal {horizontal_position}."
        )
    frame_height, frame_width = frame_shape
    if geometry == "frame_aspect":
        free_fraction = 1.0 - scale
        crop_height = max(1, round(scale * frame_height))
        crop_width = max(1, round(scale * frame_width))
        top = min(round(free_fraction * vertical_position * frame_height), frame_height - crop_height)
        left = min(round(free_fraction * horizontal_position * frame_width), frame_width - crop_width)
        return top, left, crop_height, crop_width
    if geometry != "tile_aspect":
        raise ValueError(f"Unknown crop geometry {geometry!r}; expected 'tile_aspect' or 'frame_aspect'.")
    box_height, box_width = tile_aspect_box_shape(frame_shape, tile_shape)
    crop_height = min(frame_height, max(1, round(scale * box_height)))
    crop_width = min(frame_width, max(1, round(scale * box_width)))
    top = round(vertical_position * (frame_height - crop_height))
    left = round(horizontal_position * (frame_width - crop_width))
    return top, left, crop_height, crop_width


def aspect_preserving_decode_shape(
    display_shape: tuple[float, float], min_box_shape: tuple[int, int]
) -> tuple[int, int]:
    """Smallest (height, width) with the aspect ratio of `display_shape` whose largest box of `min_box_shape`'s
    aspect spans at least `min_box_shape` pixels.

    `display_shape` is the camera's (height, width) as displayed: its stored height, and its stored width times
    its pixel aspect ratio. A frame decoded at this size has the camera's true geometry.
    """
    display_height, display_width = display_shape
    box_height, _ = tile_aspect_box_shape(display_shape, min_box_shape)
    scale = min_box_shape[0] / box_height
    # As in `min_box_shape_for_scale`, the tolerance keeps floating-point error from rounding up a whole pixel.
    return math.ceil(display_height * scale - 1e-6), math.ceil(display_width * scale - 1e-6)
