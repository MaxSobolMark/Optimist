import dataclasses

import numpy as np
import pytest
import torch

from optimist_core import image_view_config
from optimist_core import video_observation
from optimist_data import lerobot_composite_video

ROW_LAYOUT = ("head", "left_wrist", "right_wrist")


def _row_view(
    output_key: str = "observation_video", offsets: tuple[float, ...] = (0.0,)
) -> image_view_config.ImageViewConfig:
    return image_view_config.ImageViewConfig(
        output_key=output_key,
        camera_layout=ROW_LAYOUT,
        composite_height=192,
        composite_width=768,
        offsets=offsets,
        tile_layout="row",
    )


def _position_coded_stack(num_frames: int, height: int, width: int) -> torch.Tensor:
    """A [T, 3, H, W] stack whose pixel at (y, x) of frame t holds y * W + x + t * H * W."""
    frame_offsets = torch.arange(num_frames, dtype=torch.float64)[:, None, None, None] * height * width
    positions = torch.arange(height * width, dtype=torch.float64).reshape(1, 1, height, width)
    return (positions + frame_offsets).expand(num_frames, 3, height, width).clone()


def _windows(
    frame_index: int,
    config: image_view_config.CameraCropConfig | None = None,
    source_name: str = "source",
    visit_seed: int = 0,
):
    return lerobot_composite_video.sample_camera_crop_windows(
        config or image_view_config.CameraCropConfig(), source_name, frame_index, visit_seed
    )


def test_crop_windows_are_a_function_of_the_sample_and_its_visit():
    assert _windows(7) == _windows(7)
    assert _windows(7) != _windows(8)
    assert _windows(7) != _windows(7, source_name="other_source")
    assert _windows(7) != _windows(7, image_view_config.CameraCropConfig(seed=1))
    assert _windows(7) != _windows(7, visit_seed=1)


def test_samples_sharing_a_visit_seed_get_unrelated_windows():
    scales = np.array([[window.scale for window in _windows(frame_index, visit_seed=5)] for frame_index in range(2000)])

    np.testing.assert_allclose(scales.mean(axis=0), 0.925, atol=0.005)
    assert len(np.unique(scales[:, 0])) == 2000


def test_crop_windows_are_independent_across_slots():
    config = image_view_config.CameraCropConfig(bottom_biased_slots=())
    scales = np.array([[window.scale for window in _windows(frame_index, config)] for frame_index in range(2000)])

    correlations = np.corrcoef(scales.T)[np.triu_indices(3, k=1)]
    np.testing.assert_allclose(correlations, 0.0, atol=0.1)


def test_crop_windows_stay_inside_the_frame_at_each_slots_scales():
    config = image_view_config.CameraCropConfig(scale_ranges=((0.5, 0.6), (0.7, 0.9), (0.95, 1.0)))
    scales = []
    for frame_index in range(500):
        windows = _windows(frame_index, config)
        for window, (min_scale, max_scale) in zip(windows, config.scale_ranges, strict=True):
            assert min_scale <= window.scale <= max_scale
            assert 0.0 <= window.vertical_position <= 1.0
            assert 0.0 <= window.horizontal_position <= 1.0
        scales.append([window.scale for window in windows])

    np.testing.assert_allclose(np.mean(scales, axis=0), (0.55, 0.8, 0.975), atol=0.01)


@pytest.mark.parametrize("display_shape", [(480, 640), (360, 640), (720, 1280), (528, 640), (400, 640), (368, 640)])
def test_min_box_shapes_let_the_narrowest_window_cover_its_tile_at_any_camera_aspect(display_shape):
    config = image_view_config.CameraCropConfig(scale_ranges=((0.5, 1.0), (0.85, 1.0), (0.85, 1.0)))

    min_box_shapes = lerobot_composite_video.cropped_camera_min_box_shapes(config, [(_row_view(), ROW_LAYOUT)])

    assert min_box_shapes == {"head": (384, 512), "left_wrist": (226, 302), "right_wrist": (226, 302)}
    for (min_scale, _), camera in zip(config.scale_ranges, ROW_LAYOUT, strict=True):
        decode_shape = image_view_config.aspect_preserving_decode_shape(display_shape, min_box_shapes[camera])
        # The camera's display shape scaled to the decode width, to within a pixel of rounding.
        assert abs(decode_shape[0] - display_shape[0] * decode_shape[1] / display_shape[1]) <= 1.0
        narrowest = lerobot_composite_video.CameraCropWindow(
            vertical_position=0.0, horizontal_position=0.0, scale=min_scale
        )
        cropped_shape = narrowest.crop(torch.zeros(1, 3, *decode_shape), (192, 256)).shape[2:]
        assert all(cropped >= tile for cropped, tile in zip(cropped_shape, (192, 256), strict=True))


def test_min_box_shapes_follow_each_slots_tile_and_cover_every_view():
    config = image_view_config.CameraCropConfig(scale_ranges=((0.5, 1.0), (0.8, 1.0), (1.0, 1.0)))
    fastwam_view = image_view_config.ImageViewConfig(
        output_key="observation_video", camera_layout=ROW_LAYOUT, composite_height=448, composite_width=544
    )
    larger_row_view = dataclasses.replace(_row_view("prediction_video"), composite_height=240, composite_width=960)

    min_box_shapes = lerobot_composite_video.cropped_camera_min_box_shapes(
        config, [(fastwam_view, ROW_LAYOUT), (larger_row_view, ROW_LAYOUT)]
    )

    # fastwam tiles: head 224x544, wrists 224x272; row tiles 240x320.
    assert min_box_shapes == {"head": (480, 1088), "left_wrist": (300, 400), "right_wrist": (240, 320)}


def test_bottom_biased_slots_cut_less_of_the_bottom_edge():
    vertical_positions = np.array(
        [[window.vertical_position for window in _windows(frame_index)] for frame_index in range(4000)]
    )
    bottom_share = 1.0 - vertical_positions

    # Beta(1, 3) leaves a mean share of 1/4 below the window; the uniform head camera leaves 1/2.
    np.testing.assert_allclose(bottom_share[:, 0].mean(), 0.5, atol=0.03)
    np.testing.assert_allclose(bottom_share[:, 1:].mean(), 0.25, atol=0.03)


def test_strongly_biased_wrist_crop_keeps_the_bottom_row():
    config = image_view_config.CameraCropConfig(scale_ranges=((0.85, 0.85),) * 3, bottom_bias=1e9)
    stack = _position_coded_stack(num_frames=1, height=480, width=640)
    for frame_index in range(20):
        _, left_wrist, right_wrist = _windows(frame_index, config)
        for window in (left_wrist, right_wrist):
            cropped = window.crop(stack, (192, 256))
            assert cropped.shape[2:] == (408, 544)
            assert cropped[0, 0, -1, 0] // 640 == 479


@pytest.mark.parametrize(
    ("frame_shape", "window_shape"),
    [((360, 640), (360, 480)), ((720, 1280), (720, 960)), ((528, 640), (480, 640)), ((480, 640), (480, 640))],
)
def test_full_scale_window_crops_a_camera_to_its_tile_aspect_without_resizing(frame_shape, window_shape):
    stack = _position_coded_stack(num_frames=1, height=frame_shape[0], width=frame_shape[1])
    frame_height, frame_width = frame_shape

    for vertical_position, horizontal_position in ((0.0, 0.0), (1.0, 1.0)):
        window = lerobot_composite_video.CameraCropWindow(
            vertical_position=vertical_position, horizontal_position=horizontal_position, scale=1.0
        )
        cropped = window.crop(stack, (192, 256))

        assert cropped.shape[2:] == window_shape
        top = round(vertical_position * (frame_height - window_shape[0]))
        left = round(horizontal_position * (frame_width - window_shape[1]))
        # The window is a slice of the frame: its corner pixel is the frame's pixel at (top, left).
        assert cropped[0, 0, 0, 0] == top * frame_width + left


def test_wide_camera_composes_to_its_centre_without_squeezing():
    # Columns of a 16:9 frame coded by their x coordinate; the centred 4:3 window keeps columns 80 to 559.
    width_coded = torch.arange(640, dtype=torch.float32).expand(1, 3, 360, 640) / 640
    stacks = dict.fromkeys(ROW_LAYOUT, width_coded)
    centred = (lerobot_composite_video.CameraCropWindow(vertical_position=0.5, horizontal_position=0.5, scale=1.0),) * 3

    composite = lerobot_composite_video.compose_image_view(stacks, _row_view(), centred)

    head_row = (composite[0, 0, 96, :256] + 1.0) / 2.0 * 640
    np.testing.assert_allclose(head_row[[0, -1]], (80.0, 559.0), atol=1.5)
    np.testing.assert_allclose(np.diff(head_row).mean(), 480 / 256, rtol=0.01)


def test_mean_windows_sit_at_each_slots_expected_scale_and_position():
    config = image_view_config.CameraCropConfig(scale_ranges=((0.65, 0.95), (0.95, 0.95), (0.9, 1.0)))

    windows = lerobot_composite_video.mean_camera_crop_windows(config)

    assert [window.scale for window in windows] == pytest.approx([0.8, 0.95, 0.95])
    assert [window.vertical_position for window in windows] == pytest.approx([0.5, 0.75, 0.75])
    assert [window.horizontal_position for window in windows] == [0.5, 0.5, 0.5]


def test_frame_aspect_window_keeps_the_frames_aspect_and_places_its_corner_in_the_free_space():
    stack = _position_coded_stack(num_frames=1, height=480, width=640)
    window = lerobot_composite_video.CameraCropWindow(
        vertical_position=0.5, horizontal_position=0.25, scale=0.7, geometry="frame_aspect"
    )

    cropped = window.crop(stack, (192, 256))

    # 0.7 of the 480x640 frame, with 0.5 and 0.25 of the free 30% above and left of it.
    assert cropped.shape[2:] == (336, 448)
    assert cropped[0, 0, 0, 0] == 72 * 640 + 48


@pytest.mark.parametrize("geometry", ["tile_aspect", "frame_aspect"])
def test_sampled_and_mean_windows_carry_the_configs_geometry(geometry):
    config = image_view_config.CameraCropConfig(geometry=geometry)

    windows = _windows(3, config) + lerobot_composite_video.mean_camera_crop_windows(config)

    assert {window.geometry for window in windows} == {geometry}


@pytest.mark.parametrize("geometry", ["tile_aspect", "frame_aspect"])
def test_serving_mean_window_is_the_training_mean_window(geometry):
    config = image_view_config.CameraCropConfig(scale_ranges=((0.6, 0.9), (0.9, 1.0), (0.8, 0.9)), geometry=geometry)
    view = _row_view()

    for slot, window in enumerate(lerobot_composite_video.mean_camera_crop_windows(config)):
        frame_shape = (360, 640)
        expected = image_view_config.crop_window_pixels(
            frame_shape,
            view.tile_shapes[slot],
            window.scale,
            window.vertical_position,
            window.horizontal_position,
            geometry=geometry,
        )

        served = video_observation.mean_camera_crop_window(
            frame_shape,
            view.tile_shapes[slot],
            window.scale,
            bottom_biased=slot in config.bottom_biased_slots,
            geometry=geometry,
        )

        assert served == expected


def test_crop_geometry_is_validated_and_kept_out_of_the_config_repr():
    with pytest.raises(ValueError, match="geometry must be"):
        image_view_config.CameraCropConfig(geometry="square")
    frame_aspect = image_view_config.CameraCropConfig(geometry="frame_aspect")

    assert repr(frame_aspect) == repr(image_view_config.CameraCropConfig())
    assert frame_aspect != image_view_config.CameraCropConfig()


def test_crop_window_is_constant_over_time():
    stack = _position_coded_stack(num_frames=5, height=48, width=64)
    window = lerobot_composite_video.CameraCropWindow(vertical_position=0.1, horizontal_position=0.2, scale=0.75)

    cropped = window.crop(stack, (48, 64))

    frame_size = 48 * 64
    first_frame = cropped[0]
    for frame_index in range(1, 5):
        torch.testing.assert_close(cropped[frame_index] - frame_index * frame_size, first_frame)


def test_full_frame_window_leaves_the_composite_unchanged():
    stacks = {camera: torch.rand(2, 3, 120, 160) for camera in ROW_LAYOUT}
    full_frame = lerobot_composite_video.CameraCropWindow(vertical_position=0.0, horizontal_position=0.0, scale=1.0)

    uncropped = lerobot_composite_video.compose_image_view(stacks, _row_view())
    cropped = lerobot_composite_video.compose_image_view(stacks, _row_view(), (full_frame,) * 3)

    np.testing.assert_array_equal(cropped, uncropped)


def test_cropped_row_composite_keeps_tile_seams_at_256_and_512():
    fills = {"head": 0.1, "left_wrist": 0.5, "right_wrist": 0.9}
    stacks = {camera: torch.full((2, 3, 480, 640), fill) for camera, fill in fills.items()}

    composite = lerobot_composite_video.compose_image_view(stacks, _row_view(), _windows(3))

    expected = np.repeat(np.array([0.1, 0.5, 0.9], dtype=np.float32) * 2.0 - 1.0, 256)
    np.testing.assert_allclose(composite[0, 0, 0], expected, atol=1e-6)
    np.testing.assert_allclose(composite, np.broadcast_to(expected, composite.shape), atol=1e-6)


def test_cropped_composite_keeps_shape_dtype_and_range():
    stacks = {camera: torch.rand(4, 3, 226, 302) for camera in ROW_LAYOUT}

    composite = lerobot_composite_video.compose_image_view(stacks, _row_view(), _windows(0))

    assert composite.shape == (3, 4, 192, 768)
    assert composite.dtype == np.float32
    assert composite.min() >= -1.0
    assert composite.max() <= 1.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scale_ranges": ((0.0, 1.0),) * 3}, "0 < min_scale"),
        ({"scale_ranges": ((0.5, 1.0), (0.9, 0.8), (0.9, 1.0))}, "min_scale <= max_scale"),
        ({"scale_ranges": ((0.5, 1.1), (0.9, 1.0), (0.9, 1.0))}, "max_scale <= 1"),
        ({"scale_ranges": ((0.5, 1.0), (0.9, 1.0))}, "one \\(min, max\\) per tile slot"),
        ({"bottom_biased_slots": (1, 1)}, "distinct slots"),
        ({"bottom_biased_slots": (3,)}, "distinct slots"),
        ({"bottom_bias": 0.5}, "at least 1"),
    ],
)
def test_camera_crop_config_rejects_invalid_parameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        image_view_config.CameraCropConfig(**kwargs)


def _reader(views: tuple[image_view_config.ImageViewConfig, ...]) -> lerobot_composite_video.CompositeVideoReader:
    return lerobot_composite_video.CompositeVideoReader(image_views=views)


def test_one_crop_window_per_camera_covers_every_view_and_frame():
    observation_view = _row_view("observation_video", offsets=(0.0,))
    prediction_view = _row_view("prediction_video", offsets=(0.0, 0.5))
    static_scene = {
        f"observation.images.{camera}": torch.rand(1, 3, 240, 320).expand(2, 3, 240, 320) for camera in ROW_LAYOUT
    }
    camera_layouts = {view.output_key: ROW_LAYOUT for view in (observation_view, prediction_view)}

    outputs = _reader((observation_view, prediction_view)).assemble_image_views(
        static_scene, fps=2.0, image_view_offsets=[0.0, 0.5], camera_layouts=camera_layouts, crop_windows=_windows(5)
    )

    observation = outputs["observation_video"]
    prediction = outputs["prediction_video"]
    np.testing.assert_array_equal(prediction[:, 0], observation[:, 0])
    np.testing.assert_array_equal(prediction[:, 1], observation[:, 0])
    uncropped = _reader((observation_view,)).assemble_image_views(
        static_scene, fps=2.0, image_view_offsets=[0.0, 0.5], camera_layouts=camera_layouts
    )
    assert not np.allclose(observation, uncropped["observation_video"])


def test_precomposed_views_cannot_be_cropped():
    view = _row_view()
    frame = {
        "_composite.observation_video": torch.rand(1, 3, 192, 768),
        "_composite.observation_video.offsets": [0.0],
        "_composite.observation_video.is_pad": np.zeros(1, dtype=bool),
    }

    with pytest.raises(ValueError, match="precomposed composite"):
        _reader((view,)).assemble_image_views(
            frame,
            fps=30.0,
            image_view_offsets=[0.0],
            camera_layouts={view.output_key: ROW_LAYOUT},
            crop_windows=_windows(0),
        )


def test_an_absent_camera_is_a_gray_tile_and_reported_absent():
    view = _row_view("prediction_video", offsets=(0.0,))
    layout = (image_view_config.ABSENT_CAMERA, "left_wrist", "right_wrist")
    # The absent camera has no stream at all: reading it would raise a KeyError.
    frame = {f"observation.images.{camera}": torch.rand(1, 3, 240, 320) for camera in layout[1:]}

    outputs = _reader((view,)).assemble_image_views(
        frame, fps=30.0, image_view_offsets=[0.0], camera_layouts={view.output_key: layout}, crop_windows=_windows(2)
    )

    composite = outputs["prediction_video"]
    tile_width = view.composite_width // 3
    gray = 2.0 * image_view_config.ABSENT_CAMERA_GRAY - 1.0
    np.testing.assert_array_equal(composite[:, :, :, :tile_width], gray)
    assert not np.allclose(composite[:, :, :, tile_width:], gray)
    np.testing.assert_array_equal(outputs["prediction_video_camera_present"], [False, True, True])


def test_every_camera_present_is_reported_present():
    view = _row_view("prediction_video", offsets=(0.0,))
    frame = {f"observation.images.{camera}": torch.rand(1, 3, 240, 320) for camera in ROW_LAYOUT}

    outputs = _reader((view,)).assemble_image_views(
        frame, fps=30.0, image_view_offsets=[0.0], camera_layouts={view.output_key: ROW_LAYOUT}
    )

    np.testing.assert_array_equal(outputs["prediction_video_camera_present"], [True, True, True])


def test_a_layout_needs_a_recorded_camera():
    with pytest.raises(ValueError, match="names no recorded camera"):
        dataclasses.replace(_row_view(), camera_layout=(image_view_config.ABSENT_CAMERA,) * 3)
