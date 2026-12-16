"""Composite image-view assembly and precomposed-video decoding for LeRobot."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import glob
import math
import os
from typing import Any, Protocol
import zlib

import numpy as np
import torch
import torch.nn.functional

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_data.lerobot_asset_provider as lerobot_asset_provider
from optimist_data.lerobot_dataset_gcs_utils import get_video_decoder


class CompositeVideoSpec(Protocol):
    """The dataset-spec fields `CompositeVideoReader` reads (implemented by `LeRobotDatasetSpec`)."""

    name: str
    repo_id: str
    composite_videos_dir: str | None
    row_rate_hz: float | None

    def has_composites(self) -> bool: ...


@dataclasses.dataclass(frozen=True)
class CameraCropWindow:
    """One camera's crop window, independent of frame size; `crop` cuts it out as
    `image_view_config.crop_window_pixels` describes.

    With the default `tile_aspect` geometry the window has its tile's aspect ratio and spans `scale` of the
    largest tile-aspect box in the frame. `vertical_position` and `horizontal_position` place it within the
    space it leaves free, from 0 (top or left edge) to 1 (bottom or right edge).
    """

    vertical_position: float
    horizontal_position: float
    scale: float
    geometry: image_view_config.CropGeometry = "tile_aspect"

    def crop(
        self, stack: at.Float[torch.Tensor, "time 3 height width"], tile_shape: tuple[int, int]
    ) -> at.Float[torch.Tensor, "time 3 crop_height crop_width"]:
        """Slice this window, at the aspect ratio of `tile_shape` (height, width), out of every frame."""
        top, left, crop_height, crop_width = image_view_config.crop_window_pixels(
            tuple(stack.shape[2:]),
            tile_shape,
            self.scale,
            self.vertical_position,
            self.horizontal_position,
            geometry=self.geometry,
        )
        return stack[:, :, top : top + crop_height, left : left + crop_width]


def sample_camera_crop_windows(
    config: image_view_config.CameraCropConfig, source_name: str, row_index: int, visit_seed: int
) -> tuple[CameraCropWindow, CameraCropWindow, CameraCropWindow]:
    """Draw one window per tile slot, independently, for the sample at row `row_index` of dataset `source_name`.

    The draw is seeded by `config.seed`, the source, the row and `visit_seed`. The loader passes a
    fresh `visit_seed` from its worker's RNG on every visit, so a row is cropped differently each
    time it is sampled. Mixing in the sample's identity keeps two samples apart even when their
    visit seeds coincide, as they do across hosts whose loader workers share a seed.
    """
    rng = np.random.default_rng((config.seed, zlib.crc32(source_name.encode()), row_index, visit_seed))
    windows = []
    for slot, (min_scale, max_scale) in enumerate(config.scale_ranges):
        scale = float(rng.uniform(min_scale, max_scale))
        horizontal_position = float(rng.uniform())
        if slot in config.bottom_biased_slots:
            vertical_position = 1.0 - float(rng.beta(1.0, config.bottom_bias))
        else:
            vertical_position = float(rng.uniform())
        windows.append(
            CameraCropWindow(
                vertical_position=vertical_position,
                horizontal_position=horizontal_position,
                scale=scale,
                geometry=config.geometry,
            )
        )
    return tuple(windows)


def mean_camera_crop_windows(
    config: image_view_config.CameraCropConfig,
) -> tuple[CameraCropWindow, CameraCropWindow, CameraCropWindow]:
    """Each slot's window at its expected scale and position, for decodes that must not vary between visits."""
    return tuple(
        CameraCropWindow(
            vertical_position=config.mean_vertical_position(slot),
            horizontal_position=0.5,
            scale=(min_scale + max_scale) / 2,
            geometry=config.geometry,
        )
        for slot, (min_scale, max_scale) in enumerate(config.scale_ranges)
    )


def cropped_camera_min_box_shapes(
    config: image_view_config.CameraCropConfig,
    views_and_camera_layouts: Iterable[tuple[image_view_config.ImageViewConfig, Sequence[str]]],
) -> dict[str, tuple[int, int]]:
    """Smallest (height, width) of each camera's largest tile-aspect box, keyed by `camera_layout` name, so
    that no crop window of `config` is upsampled.

    A camera's box follows its tile and its slot's narrowest window; one shared by several views takes
    the largest size any of them needs. The loader decodes each camera at its own display aspect ratio,
    at the smallest size whose box spans this shape (`image_view_config.aspect_preserving_decode_shape`).
    Under `geometry="frame_aspect"` the shapes are instead the sizes each camera is squeezed to at decode
    (`CameraCropConfig.min_box_shape`).
    """
    min_box_shapes: dict[str, tuple[int, int]] = {}
    for view_config, camera_layout in views_and_camera_layouts:
        for slot, (camera, tile_shape) in enumerate(zip(camera_layout, view_config.tile_shapes, strict=True)):
            if camera == image_view_config.ABSENT_CAMERA:
                continue
            height, width = config.min_box_shape(slot, tile_shape)
            previous_height, previous_width = min_box_shapes.get(camera, (0, 0))
            min_box_shapes[camera] = (max(height, previous_height), max(width, previous_width))
    return min_box_shapes


def compose_image_view(
    camera_stacks: Mapping[str, at.Float[torch.Tensor, "time 3 _camera_height _camera_width"]],
    view_config: image_view_config.ImageViewConfig,
    crop_windows: Sequence[CameraCropWindow] | None = None,
) -> at.Float[np.ndarray, "3 time composite_height composite_width"]:
    """Compose [0, 1]-valued per-camera stacks into one view tiled per its ``tile_layout``.

    ``crop_windows``, one per tile slot in ``camera_layout`` order, crops each camera to its tile's
    aspect ratio before it is resized to its tile. A slot naming ``ABSENT_CAMERA`` gets a tile of
    ``ABSENT_CAMERA_GRAY`` instead.
    """
    num_frames = camera_stacks[image_view_config.present_cameras(view_config.camera_layout)[0]].shape[0]
    stacks: list[at.Float[torch.Tensor, "time 3 _height _width"]] = []
    for slot, (key, tile_shape) in enumerate(zip(view_config.camera_layout, view_config.tile_shapes, strict=True)):
        if key == image_view_config.ABSENT_CAMERA:
            stacks.append(torch.full((num_frames, 3, *tile_shape), image_view_config.ABSENT_CAMERA_GRAY))
            continue
        stack = camera_stacks[key]
        if crop_windows is not None:
            stack = crop_windows[slot].crop(stack, tile_shape)
        stacks.append(stack)

    def resize(
        stack: at.Float[torch.Tensor, "time 3 _height _width"], tile_shape: tuple[int, int]
    ) -> at.Float[torch.Tensor, "time 3 tile_height tile_width"]:
        if stack.shape[2:] == tile_shape:
            return stack
        return torch.nn.functional.interpolate(stack, size=tile_shape, mode="bilinear", align_corners=False)

    tiles = [resize(stack, tile_shape) for stack, tile_shape in zip(stacks, view_config.tile_shapes, strict=True)]
    if view_config.tile_layout == "row":
        composite = torch.cat(tiles, dim=3)
    else:
        top, bottom_left, bottom_right = tiles
        composite = torch.cat([top, torch.cat([bottom_left, bottom_right], dim=3)], dim=2)
    if view_config.normalize_to == "minus_one_one":
        composite = composite * 2.0 - 1.0
    elif view_config.normalize_to != "unit":
        raise ValueError(f"Unknown ImageViewConfig.normalize_to: {view_config.normalize_to}")
    return composite.permute(1, 0, 2, 3).contiguous().to(torch.float32).numpy()


@dataclasses.dataclass(frozen=True)
class CompositeVideoReader:
    """Resolve and decode configured composite views without owning dataset sampling state."""

    image_views: tuple[image_view_config.ImageViewConfig, ...]

    @property
    def views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        return self.image_views

    def verify_available(self, spec: CompositeVideoSpec, *, is_v3: bool) -> None:
        """Fail during construction when no composite chunk exists for a configured view."""
        for view_config in self.views:
            probe_directory = self._directory(spec, view_config, chunk_index=0, is_v3=is_v3)
            candidates = glob.glob(probe_directory.replace("chunk-000", "chunk-*"))
            if not any(os.path.isdir(candidate) for candidate in candidates):
                raise FileNotFoundError(
                    f"No composite dir found for spec '{spec.name}' under any chunk (probe path: "
                    f"{probe_directory}). Composites are required when `composite_videos_dir` is set; "
                    "ensure the required episode files are present locally."
                )

    def query(
        self,
        spec: CompositeVideoSpec,
        handle: Any,
        fps: float,
        chunks_size: int,
        lerobot_frame: Mapping[str, Any],
        camera_layouts: Mapping[str, Sequence[str]],
    ) -> dict[str, Any]:
        """Decode enabled composite views into reserved frame-dict keys."""
        outputs: dict[str, Any] = {}
        for view_config in self.views:
            if not spec.has_composites():
                continue
            if spec.row_rate_hz is not None:
                # Clip offsets become composite frame indices at the video's stamped rate, not at `row_rate_hz`.
                raise ValueError(
                    f"{spec.repo_id}: composite videos cannot be read for a spec with its own row rate "
                    f"({spec.row_rate_hz} Hz); read its per-camera videos instead."
                )

            episode_field_index = int(lerobot_frame["episode_index"])
            episode_frame = int(lerobot_frame["frame_index"])
            merged_offsets = sorted(set(_snap_offsets_to_fps(view_config.offsets, fps)))

            if not all(image_view_config.camera_presence(camera_layouts[view_config.output_key])):
                raise ValueError(
                    f"View {view_config.output_key!r} has an absent camera slot "
                    f"{camera_layouts[view_config.output_key]}; precomposed composites need every camera."
                )
            if handle.meta.is_v3:
                first_camera = camera_layouts[view_config.output_key][0]
                record = handle.meta.episodes[episode_field_index]
                chunk_index = int(record[f"videos/observation.images.{first_camera}/chunk_index"])
                file_index = int(record[f"videos/observation.images.{first_camera}/file_index"])
                from_timestamp = float(record[f"videos/observation.images.{first_camera}/from_timestamp"])
                composite_path = os.path.join(
                    self._directory(spec, view_config, chunk_index=chunk_index, is_v3=True),
                    f"file-{file_index:03d}.mp4",
                )
                episode_length: int | None = int(record["length"])
            else:
                chunk_index = episode_field_index // chunks_size
                composite_path = os.path.join(
                    self._directory(spec, view_config, chunk_index=chunk_index, is_v3=False),
                    f"episode_{episode_field_index:06d}.mp4",
                )
                from_timestamp = 0.0
                episode_length = None

            decoder = self._open_decoder(composite_path, spec)
            average_fps = decoder.metadata.average_fps
            num_frames = decoder.metadata.num_frames
            valid_start = round(from_timestamp * average_fps)
            valid_end = num_frames if episode_length is None else min(valid_start + episode_length, num_frames)
            file_base_frame = valid_start + episode_frame
            raw_indices = [file_base_frame + round(offset * average_fps) for offset in merged_offsets]
            padding_mask = np.asarray(
                [index < valid_start or index >= valid_end for index in raw_indices],
                dtype=bool,
            )
            clamped_indices = [max(valid_start, min(valid_end - 1, index)) for index in raw_indices]
            frames = decoder.get_frames_at(indices=clamped_indices).data.to(torch.float32) / 255.0
            self._store_outputs(outputs, view_config.output_key, frames, merged_offsets, padding_mask)
        return outputs

    def assemble_image_views(
        self,
        lerobot_frame: Mapping[str, Any],
        fps: float,
        image_view_offsets: Sequence[float],
        camera_layouts: Mapping[str, tuple[str, ...]],
        crop_windows: Sequence[CameraCropWindow] | None = None,
    ) -> dict[str, Any]:
        """Assemble the configured views from decoded frame stacks.

        ``crop_windows`` crops each tile slot's camera identically in every view and frame.
        """
        outputs: dict[str, Any] = {}
        for view_config in self.image_views:
            snapped_offsets = _snap_offsets_to_fps(view_config.offsets, fps)
            composite_key = f"_composite.{view_config.output_key}"
            if composite_key in lerobot_frame:
                if crop_windows is not None:
                    raise ValueError(
                        f"View {view_config.output_key!r} was decoded from a precomposed composite, which "
                        "cannot be cropped per camera."
                    )
                self._assemble_precomposed_view(
                    outputs,
                    lerobot_frame,
                    view_config,
                    snapped_offsets,
                )
                continue

            current_indices = [image_view_offsets.index(offset) for offset in snapped_offsets]
            current_index_tensor = torch.as_tensor(current_indices, dtype=torch.long)
            resolved_layout = camera_layouts[view_config.output_key]
            recorded_cameras = image_view_config.present_cameras(resolved_layout)
            current_cameras: dict[str, torch.Tensor] = {}
            for camera in recorded_cameras:
                stack = lerobot_frame[f"observation.images.{camera}"]
                if stack.ndim == 3:
                    stack = stack.unsqueeze(0)
                if stack.ndim != 4 or stack.shape[1] != 3:
                    raise ValueError(f"Camera {camera!r} must be [T, 3, H, W], got {tuple(stack.shape)}")
                current_cameras[camera] = stack.index_select(0, current_index_tensor)

            padding_key = f"observation.images.{recorded_cameras[0]}_is_pad"
            padding = (
                np.asarray(lerobot_frame[padding_key], dtype=bool)
                if padding_key in lerobot_frame
                else np.zeros(len(image_view_offsets), dtype=bool)
            )
            resolved_view = (
                view_config
                if view_config.camera_layout == resolved_layout
                else dataclasses.replace(view_config, camera_layout=resolved_layout)
            )
            outputs[view_config.output_key] = compose_image_view(current_cameras, resolved_view, crop_windows)
            outputs[f"{view_config.output_key}_is_pad"] = padding[current_indices]
            outputs[f"{view_config.output_key}_camera_present"] = np.asarray(
                image_view_config.camera_presence(resolved_layout), dtype=bool
            )
        return outputs

    def _assemble_precomposed_view(
        self,
        outputs: dict[str, Any],
        lerobot_frame: Mapping[str, Any],
        view_config: image_view_config.ImageViewConfig,
        snapped_offsets: Sequence[float],
    ) -> None:
        output_key = view_config.output_key
        composite_stack = lerobot_frame[f"_composite.{output_key}"]
        merged_offsets = lerobot_frame[f"_composite.{output_key}.offsets"]
        padding = np.asarray(lerobot_frame[f"_composite.{output_key}.is_pad"], dtype=bool)
        current_indices = [merged_offsets.index(offset) for offset in snapped_offsets]
        outputs[output_key] = self._normalize_stack(composite_stack, current_indices, view_config)
        outputs[f"{output_key}_is_pad"] = padding[current_indices]
        # Precomposed composites are encoded from every camera of the layout (`query` refuses absent slots).
        outputs[f"{output_key}_camera_present"] = np.ones(len(view_config.camera_layout), dtype=bool)

    @staticmethod
    def _normalize_stack(
        composite_stack: torch.Tensor,
        indices: Sequence[int],
        view_config: image_view_config.ImageViewConfig,
    ) -> np.ndarray:
        stack = composite_stack.index_select(0, torch.as_tensor(indices, dtype=torch.long))
        if view_config.normalize_to == "minus_one_one":
            stack = stack * 2.0 - 1.0
        elif view_config.normalize_to != "unit":
            raise ValueError(f"Unknown ImageViewConfig.normalize_to: {view_config.normalize_to}")
        return stack.permute(1, 0, 2, 3).contiguous().to(torch.float32).numpy()

    def _directory(
        self,
        spec: CompositeVideoSpec,
        view_config: image_view_config.ImageViewConfig,
        *,
        chunk_index: int,
        is_v3: bool,
    ) -> str:
        if spec.composite_videos_dir is None:
            raise ValueError(f"spec '{spec.name}' enables composites but sets no composite_videos_dir.")
        root = os.path.expanduser(spec.composite_videos_dir)
        resolution = f"composite_{view_config.composite_height}x{view_config.composite_width}"
        chunk = f"chunk-{chunk_index:03d}"
        return os.path.join(root, resolution, chunk) if is_v3 else os.path.join(root, chunk, resolution)

    def _open_decoder(self, path: str, spec: CompositeVideoSpec):
        resolved_path = lerobot_asset_provider.resolve_path(path)
        if not os.path.isfile(resolved_path):
            raise FileNotFoundError(
                f"Composite mp4 missing for spec '{spec.name}': {resolved_path}. "
                f"Re-run scripts/encode_composite_videos.py --dataset {spec.repo_id} --bucket <destination-bucket> "
                "to fill the gap, or unset composite_videos_dir on this spec to use the per-camera path."
            )
        return get_video_decoder(resolved_path)

    @staticmethod
    def _store_outputs(
        outputs: dict[str, Any],
        output_key: str,
        frames: torch.Tensor,
        offsets: Sequence[float],
        padding_mask: Sequence[bool],
    ) -> None:
        outputs[f"_composite.{output_key}"] = frames
        outputs[f"_composite.{output_key}.offsets"] = list(offsets)
        outputs[f"_composite.{output_key}.is_pad"] = np.asarray(padding_mask, dtype=bool)


def _snap_offsets_to_fps(offsets: Sequence[float], fps: float) -> list[float]:
    return [math.ceil(offset * fps - 1e-6) / fps for offset in offsets]
