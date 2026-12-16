"""Tests for the YAM serving transforms."""

import dataclasses
import json
import types

import numpy as np
import pytest

from optimist.policies import yam_policy
from optimist.policies import yam_policy_testing
from optimist.policies.yam_policy_testing import COMPOSITE_HEIGHT
from optimist.policies.yam_policy_testing import COMPOSITE_WIDTH
from optimist.policies.yam_policy_testing import INTERIOR_JOINTS
from optimist.policies.yam_policy_testing import make_inputs
from optimist.policies.yam_policy_testing import poses_of
import optimist.video_prediction.joint.config as _joint_config
from optimist_core import array_typing as at
from optimist_core import transforms
from optimist_core import unified_state_action_spaces as unified_spaces
from optimist_core import video_observation
from optimist_core import yam_inputs
from optimist_core import yam_kinematics
import optimist_core.image_view_config as image_view_config

# The calibration of the evaluation rig, and the gripper poses a MoT request from it carries for the interior pose.
_RIG_CALIBRATION = yam_policy_testing.RIG_EEF_CALIBRATION
_INTERIOR_POSES = poses_of(INTERIOR_JOINTS)

# `yam_teleop`'s configs/env.yaml home_position, the pose `r` returns to by default.
_YAM_HOME_JOINTS = np.array(
    [0.0, 1.134464, 1.396263, -1.570796, 0.0, 0.0, 0.0, 0.0, 1.134464, 1.396263, -1.570796, 0.0, 0.0, 0.0],
    dtype=np.float32,
)

# The home pose with joint index 3 (URDF joint4) moved onto its lower limit, where inverse kinematics can only approach
# from one side.
_JOINT_4_LOWER_LIMIT = yam_kinematics.parse_joint_limits()[3, 0]
_JOINT_4_ON_LOWER_LIMIT_JOINTS = _YAM_HOME_JOINTS.copy()
_JOINT_4_ON_LOWER_LIMIT_JOINTS[[3, 10]] = _JOINT_4_LOWER_LIMIT


@pytest.fixture(scope="module")
def kinematics() -> tuple[yam_kinematics.YamForwardKinematics, yam_kinematics.YamInverseKinematics]:
    forward = yam_kinematics.YamForwardKinematics()
    return forward, yam_kinematics.YamInverseKinematics(forward)


def _make_observation(image_size: int = 64) -> dict:
    """A MoT request: per-camera frames and the gripper poses of the interior pose."""
    rng = np.random.default_rng(0)
    frame = lambda: rng.integers(0, 255, (image_size, image_size, 3), dtype=np.uint8)  # noqa: E731
    return {
        "observation/state": _INTERIOR_POSES.copy(),
        "observation/base_0_rgb": frame(),
        "observation/left_wrist_0_rgb": frame(),
        "observation/right_wrist_0_rgb": frame(),
        "prompt": "lift the bottle with the right arm",
    }


def test_inputs_produce_mot_batch_keys():
    outputs = make_inputs()(_make_observation())

    assert outputs["observation_video"].shape == (3, 1, COMPOSITE_HEIGHT, COMPOSITE_WIDTH)
    assert outputs["observation_video"].dtype == np.float32
    assert outputs["observation_video"].min() >= -1.0
    assert outputs["observation_video"].max() <= 1.0
    assert outputs["state"].shape == (unified_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC.total_dim,)
    # The prompt survives for the downstream text-embedding lookup; the raw camera and state keys
    # do not, since nothing downstream consumes them.
    assert outputs["prompt"] == "lift the bottle with the right arm"
    assert "observation/base_0_rgb" not in outputs
    assert "observation/state" not in outputs


def test_a_joint_request_moves_its_measured_joints_to_the_chunk_delta_reference():
    request = {"observation/joints": INTERIOR_JOINTS.astype(np.float64), "prompt": "fold"}

    outputs = yam_inputs.YamJointChunkReference()(request)

    np.testing.assert_array_equal(outputs[yam_inputs.CHUNK_DELTA_REFERENCE_KEY], INTERIOR_JOINTS.astype(np.float32))
    assert outputs[yam_inputs.CHUNK_DELTA_REFERENCE_KEY].dtype == np.float32
    assert yam_inputs.REQUEST_JOINTS_KEY not in outputs
    assert yam_inputs.REQUEST_JOINTS_KEY in request, "the request itself is left as it was"
    assert outputs["prompt"] == "fold"


@pytest.mark.parametrize(
    ("joints", "match"),
    [(None, "must carry them"), (np.zeros(16), "14D joints"), (np.full(14, np.nan), "non-finite")],
    ids=["missing", "poses", "nan"],
)
def test_a_joint_request_without_usable_measured_joints_is_refused(joints, match):
    request = {} if joints is None else {"observation/joints": joints}
    with pytest.raises(ValueError, match=match):
        yam_inputs.YamJointChunkReference()(request)


def test_inputs_refuse_a_joint_state_and_say_requests_carry_gripper_poses():
    observation = _make_observation()
    observation["observation/state"] = INTERIOR_JOINTS.copy()
    with pytest.raises(ValueError, match="Requests carry gripper poses, not joints"):
        make_inputs()(observation)


def test_inputs_map_the_requests_gripper_poses_to_the_unified_state():
    expected_state = unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(_INTERIOR_POSES)

    outputs = make_inputs()(_make_observation())

    np.testing.assert_array_equal(outputs["state"], expected_state)


def test_inputs_refuse_non_finite_poses():
    observation = _make_observation()
    observation["observation/state"] = np.where(np.arange(16) == 4, np.nan, _INTERIOR_POSES)
    with pytest.raises(ValueError, match="non-finite poses"):
        make_inputs()(observation)


def test_joint_targets_are_solved_through_the_given_calibration(kinematics):
    forward, inverse = kinematics
    unified_chunk = unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(
        yam_kinematics.joints_to_bimanual_eef(INTERIOR_JOINTS[None, :], forward, _RIG_CALIBRATION)
    )

    joint_targets, converged = yam_policy.unified_actions_to_joint_targets(
        unified_chunk,
        INTERIOR_JOINTS,
        action_mapping=unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
        inverse_kinematics=inverse,
        eef_calibration=_RIG_CALIBRATION,
    )

    assert converged.all()
    np.testing.assert_allclose(joint_targets, INTERIOR_JOINTS[None, :], atol=3e-3)


def test_inputs_reject_non_uint8_frames():
    observation = _make_observation()
    observation["observation/base_0_rgb"] = np.zeros((64, 64, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="uint8 RGB frame"):
        make_inputs()(observation)


def test_inputs_reduce_frames_through_the_stored_training_resolution_before_compositing():
    """A live 1920x1080 frame is resampled through molmo_yam's 640x360 stored resolution first.

    Composited straight to a tile, a 1920x1080 frame is downsampled far harder than any training
    composite and aliases where the training pixels do not; reducing through the stored resolution
    first reproduces that history.
    """
    rng = np.random.default_rng(0)
    frame = lambda: rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)  # noqa: E731
    top, left, right = frame(), frame(), frame()
    observation = {
        "observation/state": _INTERIOR_POSES.copy(),
        "observation/base_0_rgb": top,
        "observation/left_wrist_0_rgb": left,
        "observation/right_wrist_0_rgb": right,
        "prompt": "lift the bottle with the right arm",
    }

    outputs = make_inputs()(observation)

    reduced = [yam_inputs.resize_frame(image, *yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE) for image in (top, left, right)]
    assert reduced[0].shape == (360, 640, 3)
    expected = video_observation.compose_observation_video(
        *reduced, composite_height=COMPOSITE_HEIGHT, composite_width=COMPOSITE_WIDTH
    )
    np.testing.assert_allclose(outputs["observation_video"], expected)


def _make_history_stacks(num_frames: int, image_size: int = 64) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    return {
        key: rng.integers(0, 255, (num_frames, image_size, image_size, 3), dtype=np.uint8)
        for key in yam_policy.HISTORY_CAMERA_KEYS.values()
    }


def test_inputs_compose_history_frames_like_the_current_one():
    observation = {**_make_observation(), **_make_history_stacks(num_frames=2)}
    history = {key: observation[key] for key in yam_policy.HISTORY_CAMERA_KEYS.values()}

    outputs = make_inputs()(observation)

    assert outputs["observation_video"].shape == (3, 1, COMPOSITE_HEIGHT, COMPOSITE_WIDTH)
    assert outputs["observation_history_video"].shape == (3, 2, COMPOSITE_HEIGHT, COMPOSITE_WIDTH)
    assert outputs["observation_history_video"].dtype == np.float32
    for index in range(2):
        single_frame = {
            **_make_observation(),
            yam_policy.CAMERA_KEYS["top"]: history[yam_policy.HISTORY_CAMERA_KEYS["top"]][index],
            yam_policy.CAMERA_KEYS["left_wrist"]: history[yam_policy.HISTORY_CAMERA_KEYS["left_wrist"]][index],
            yam_policy.CAMERA_KEYS["right_wrist"]: history[yam_policy.HISTORY_CAMERA_KEYS["right_wrist"]][index],
        }
        expected = make_inputs()(single_frame)["observation_video"][:, 0]
        np.testing.assert_allclose(outputs["observation_history_video"][:, index], expected)
    for key in yam_policy.HISTORY_CAMERA_KEYS.values():
        assert key not in outputs


def test_inputs_without_history_emit_no_history_video():
    outputs = make_inputs()(_make_observation())
    assert "observation_history_video" not in outputs


def test_inputs_reject_history_for_only_some_cameras():
    observation = {**_make_observation(), **_make_history_stacks(num_frames=2)}
    del observation[yam_policy.HISTORY_CAMERA_KEYS["left_wrist"]]
    with pytest.raises(ValueError, match="every camera or none"):
        make_inputs()(observation)


def test_inputs_reject_history_stacks_of_different_lengths():
    observation = {**_make_observation(), **_make_history_stacks(num_frames=2)}
    observation[yam_policy.HISTORY_CAMERA_KEYS["top"]] = observation[yam_policy.HISTORY_CAMERA_KEYS["top"]][:1]
    with pytest.raises(ValueError, match="same number of history frames"):
        make_inputs()(observation)


def test_inputs_reject_history_frames_that_are_not_uint8_stacks():
    observation = {**_make_observation(), **_make_history_stacks(num_frames=2)}
    observation[yam_policy.HISTORY_CAMERA_KEYS["top"]] = np.zeros((2, 64, 64, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="TxHxWx3 uint8"):
        make_inputs()(observation)


def test_build_observation_places_history_under_the_history_keys_after_the_remap():
    rng = np.random.default_rng(2)
    frame = lambda: rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)  # noqa: E731
    stack = lambda: rng.integers(0, 255, (3, 8, 8, 3), dtype=np.uint8)  # noqa: E731
    images = {camera: frame() for camera in yam_policy.CAMERA_KEYS}
    history = {camera: stack() for camera in yam_policy.CAMERA_KEYS}
    remap = yam_policy.parse_camera_remap("top=left_wrist,left_wrist=right_wrist,right_wrist=top")

    observation = yam_policy.build_observation(
        images,
        _INTERIOR_POSES,
        "stack the cups",
        camera_remap=remap,
        history_images_rgb=history,
    )

    np.testing.assert_array_equal(observation[yam_policy.CAMERA_KEYS["top"]], images["left_wrist"])
    np.testing.assert_array_equal(observation[yam_policy.CAMERA_KEYS["left_wrist"]], images["right_wrist"])
    np.testing.assert_array_equal(observation[yam_policy.CAMERA_KEYS["right_wrist"]], images["top"])
    np.testing.assert_array_equal(observation[yam_policy.HISTORY_CAMERA_KEYS["top"]], history["left_wrist"])
    np.testing.assert_array_equal(observation[yam_policy.HISTORY_CAMERA_KEYS["right_wrist"]], history["top"])
    assert observation["prompt"] == "stack the cups"


def test_build_observation_without_history_carries_no_history_keys():
    rng = np.random.default_rng(3)
    images = {camera: rng.integers(0, 255, (8, 8, 3), dtype=np.uint8) for camera in yam_policy.CAMERA_KEYS}
    observation = yam_policy.build_observation(images, _INTERIOR_POSES, "stack the cups")
    assert not any(key in observation for key in yam_policy.HISTORY_CAMERA_KEYS.values())


def test_inputs_native_frame_size_skips_the_reduction():
    inputs = yam_inputs.YamMotInputs(
        composite_height=COMPOSITE_HEIGHT,
        composite_width=COMPOSITE_WIDTH,
        state_mapping=unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
        source_frame_size=None,
    )
    observation = _make_observation()
    top = observation["observation/base_0_rgb"]
    left = observation["observation/left_wrist_0_rgb"]
    right = observation["observation/right_wrist_0_rgb"]

    outputs = inputs(observation)

    expected = video_observation.compose_observation_video(
        top, left, right, composite_height=COMPOSITE_HEIGHT, composite_width=COMPOSITE_WIDTH
    )
    np.testing.assert_allclose(outputs["observation_video"], expected)


_ROW_COMPOSITE_HEIGHT = 192
_ROW_COMPOSITE_WIDTH = 768


def _make_row_inputs() -> yam_inputs.YamMotInputs:
    return yam_inputs.YamMotInputs(
        composite_height=_ROW_COMPOSITE_HEIGHT,
        composite_width=_ROW_COMPOSITE_WIDTH,
        state_mapping=unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
        source_frame_size=None,
        tile_layout="row",
    )


def test_row_layout_matches_the_loader_composite():
    """A row-layout request is tiled exactly as the loader tiles a row-layout training view."""
    import torch

    from optimist_data.lerobot_composite_video import compose_image_view

    observation = _make_observation()
    view = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=("top", "left", "right"),
        composite_height=_ROW_COMPOSITE_HEIGHT,
        composite_width=_ROW_COMPOSITE_WIDTH,
        offsets=(0.0,),
        normalize_to="minus_one_one",
        tile_layout="row",
    )
    camera_stacks = {
        name: torch.from_numpy(observation[key]).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        for name, key in (
            ("top", "observation/base_0_rgb"),
            ("left", "observation/left_wrist_0_rgb"),
            ("right", "observation/right_wrist_0_rgb"),
        )
    }

    outputs = _make_row_inputs()(observation)

    np.testing.assert_allclose(outputs["observation_video"], compose_image_view(camera_stacks, view))


def test_row_layout_composited_request_matches_server_side_compositing():
    images, history = _live_frames(np.random.default_rng(7), num_history_frames=2)
    inputs = _make_row_inputs()

    per_camera = inputs(yam_policy.build_observation(images, _INTERIOR_POSES.copy(), "p", history_images_rgb=history))
    composited = inputs(
        yam_policy.build_composited_observation(
            images,
            _INTERIOR_POSES.copy(),
            "p",
            composite_size=(_ROW_COMPOSITE_HEIGHT, _ROW_COMPOSITE_WIDTH),
            source_frame_size=None,
            tile_layout="row",
            history_images_rgb=history,
        )
    )

    for key in ("observation_video", "observation_history_video"):
        np.testing.assert_allclose(composited[key], per_camera[key], atol=2.0 / 255.0 + 1e-6)


def test_row_layout_rejects_a_width_that_does_not_split_in_three():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="divisible by three"):
        video_observation.compose_observation_video(
            image, image, image, composite_height=192, composite_width=766, tile_layout="row"
        )


def _live_frames(
    rng: np.random.Generator, num_history_frames: int
) -> tuple[
    dict[str, at.UInt8[np.ndarray, "1080 1920 3"]],
    dict[str, at.UInt8[np.ndarray, "num_history_frames 1080 1920 3"]],
]:
    def frame() -> at.UInt8[np.ndarray, "1080 1920 3"]:
        return rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)

    images = {camera: frame() for camera in yam_policy.CAMERA_KEYS}
    history = {camera: np.stack([frame() for _ in range(num_history_frames)]) for camera in yam_policy.CAMERA_KEYS}
    return images, history


def test_composited_request_matches_server_side_compositing_up_to_uint8_quantization():
    """Uint8 transport truncation introduces at most 2/255 error in the normalized [-1, 1] video."""
    images, history = _live_frames(np.random.default_rng(2), num_history_frames=2)
    inputs = make_inputs()

    per_camera = inputs(yam_policy.build_observation(images, _INTERIOR_POSES.copy(), "p", history_images_rgb=history))
    composited = inputs(
        yam_policy.build_composited_observation(images, _INTERIOR_POSES.copy(), "p", history_images_rgb=history)
    )

    for key in ("observation_video", "observation_history_video"):
        assert composited[key].shape == per_camera[key].shape
        assert composited[key].dtype == np.float32
        np.testing.assert_allclose(composited[key], per_camera[key], atol=2.0 / 255.0 + 1e-6)
    assert np.abs(composited["observation_video"] - per_camera["observation_video"]).max() > 0
    np.testing.assert_array_equal(composited["state"], per_camera["state"])
    assert yam_policy.COMPOSITE_KEY not in composited
    assert yam_policy.HISTORY_COMPOSITE_KEY not in composited


def test_composited_request_reduces_image_payload_by_more_than_half():
    images, history = _live_frames(np.random.default_rng(3), num_history_frames=8)
    reduced = {
        camera: yam_inputs.resize_frame(image, *yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE)
        for camera, image in images.items()
    }
    reduced_history = {
        camera: np.stack([yam_inputs.resize_frame(frame, *yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE) for frame in stack])
        for camera, stack in history.items()
    }

    def payload_bytes(observation: dict) -> int:
        return sum(value.nbytes for value in observation.values() if isinstance(value, np.ndarray))

    per_camera = payload_bytes(
        yam_policy.build_observation(
            reduced,
            _INTERIOR_POSES.copy(),
            "p",
            history_images_rgb=reduced_history,
        )
    )
    composited = payload_bytes(
        yam_policy.build_composited_observation(
            reduced,
            _INTERIOR_POSES.copy(),
            "p",
            history_images_rgb=reduced_history,
        )
    )
    assert composited == 9 * COMPOSITE_HEIGHT * COMPOSITE_WIDTH * 3 + _INTERIOR_POSES.nbytes
    assert composited < per_camera / 2.5


def _small_frames(
    rng: np.random.Generator, num_history_frames: int
) -> tuple[
    dict[str, at.UInt8[np.ndarray, "64 64 3"]],
    dict[str, at.UInt8[np.ndarray, "num_history_frames 64 64 3"]],
]:
    """Small camera frames, for the request-validation tests that never look at the pixels."""
    images = {camera: rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for camera in yam_policy.CAMERA_KEYS}
    history = {
        camera: rng.integers(0, 255, (num_history_frames, 64, 64, 3), dtype=np.uint8)
        for camera in yam_policy.CAMERA_KEYS
    }
    return images, history


def test_composited_request_rejects_the_wrong_composite_size():
    images, _ = _small_frames(np.random.default_rng(4), num_history_frames=1)
    observation = yam_policy.build_composited_observation(
        images,
        _INTERIOR_POSES.copy(),
        "p",
        composite_size=(COMPOSITE_HEIGHT // 2, COMPOSITE_WIDTH // 2),
    )
    with pytest.raises(ValueError, match="uint8 frame of shape"):
        make_inputs()(observation)


def test_request_cannot_mix_composites_and_camera_frames():
    images, _ = _small_frames(np.random.default_rng(5), num_history_frames=1)
    observation = yam_policy.build_composited_observation(images, _INTERIOR_POSES.copy(), "p")
    observation[yam_policy.CAMERA_KEYS["top"]] = images["top"]
    with pytest.raises(ValueError, match="either composites or per-camera frames"):
        make_inputs()(observation)


def test_history_composites_need_a_current_composite():
    images, history = _small_frames(np.random.default_rng(6), num_history_frames=1)
    observation = yam_policy.build_composited_observation(
        images, _INTERIOR_POSES.copy(), "p", history_images_rgb=history
    )
    observation.pop(yam_policy.COMPOSITE_KEY)
    observation.update({yam_policy.CAMERA_KEYS[camera]: image for camera, image in images.items()})
    with pytest.raises(ValueError, match="requires"):
        make_inputs()(observation)


# =============================================================================
# Camera crops
# =============================================================================


def test_a_cropped_request_needs_its_geometry_and_a_geometry_needs_crop_scales():
    images, _ = _small_frames(np.random.default_rng(7), num_history_frames=1)
    with pytest.raises(ValueError, match="go together"):
        yam_policy.build_composited_observation(
            images,
            _INTERIOR_POSES.copy(),
            "p",
            camera_crop_scales=(0.8, 0.95, 0.95),
        )
    with pytest.raises(ValueError, match="go together"):
        yam_policy.build_composited_observation(
            images,
            _INTERIOR_POSES.copy(),
            "p",
            camera_crop_geometry="frame_aspect",
        )


def test_the_crop_geometry_decides_the_aspect_of_the_window_a_frame_is_cropped_to():
    frame = np.random.default_rng(8).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    square_tile = (48, 48)

    frame_aspect = yam_policy.crop_camera_frame(frame, square_tile, 0.5, bottom_biased=False, geometry="frame_aspect")
    np.testing.assert_array_equal(frame_aspect, frame[24:72, 32:96])

    tile_aspect = yam_policy.crop_camera_frame(frame, square_tile, 0.5, bottom_biased=False, geometry="tile_aspect")
    assert tile_aspect.shape[:2] == (48, 48)


@pytest.mark.parametrize("geometry", ["tile_aspect", "frame_aspect"])
def test_a_cropped_composite_tiles_the_cropped_frames(geometry):
    images, _ = _small_frames(np.random.default_rng(9), num_history_frames=1)
    scales = (0.8, 0.9, 0.9)
    observation = yam_policy.build_composited_observation(
        images,
        _INTERIOR_POSES.copy(),
        "p",
        composite_size=(COMPOSITE_HEIGHT, COMPOSITE_WIDTH),
        source_frame_size=None,
        camera_crop_scales=scales,
        camera_crop_geometry=geometry,
    )
    top_tile, left_tile, right_tile = video_observation.camera_tile_shapes(COMPOSITE_HEIGHT, COMPOSITE_WIDTH, "fastwam")
    expected = video_observation.compose_observation_frame_uint8(
        yam_policy.crop_camera_frame(images["top"], top_tile, scales[0], bottom_biased=False, geometry=geometry),
        yam_policy.crop_camera_frame(images["left_wrist"], left_tile, scales[1], bottom_biased=True, geometry=geometry),
        yam_policy.crop_camera_frame(
            images["right_wrist"], right_tile, scales[2], bottom_biased=True, geometry=geometry
        ),
        composite_height=COMPOSITE_HEIGHT,
        composite_width=COMPOSITE_WIDTH,
        tile_layout="fastwam",
    )
    np.testing.assert_array_equal(observation[yam_policy.COMPOSITE_KEY], expected)


def _crop_request(images, **crops):
    return yam_policy.build_composited_observation(
        images, poses_of(INTERIOR_JOINTS), "p", composite_size=(COMPOSITE_HEIGHT, COMPOSITE_WIDTH),
        source_frame_size=None, camera_crop_geometry="tile_aspect", **crops,
    )[yam_policy.COMPOSITE_KEY]  # fmt: skip


def test_crop_windows_at_the_training_windows_crop_as_the_training_scales_do():
    images, _ = _small_frames(np.random.default_rng(10), num_history_frames=1)
    scales = (0.8, 0.9, 0.9)
    tiles = video_observation.camera_tile_shapes(COMPOSITE_HEIGHT, COMPOSITE_WIDTH, "fastwam")
    windows = {
        role: video_observation.mean_camera_crop_fractions(
            images[role].shape[:2], tile, scale, bottom_biased=role != "top", geometry="tile_aspect"
        )
        for role, tile, scale in zip(("top", "left_wrist", "right_wrist"), tiles, scales, strict=True)
    }
    np.testing.assert_array_equal(
        _crop_request(images, camera_crop_windows=windows), _crop_request(images, camera_crop_scales=scales)
    )


def test_a_crop_window_must_keep_the_tiles_shape_and_stay_in_its_frame():
    images, _ = _small_frames(np.random.default_rng(11), num_history_frames=1)
    tiles = video_observation.camera_tile_shapes(COMPOSITE_HEIGHT, COMPOSITE_WIDTH, "fastwam")
    windows = {}
    for role, tile in zip(("top", "left_wrist", "right_wrist"), tiles, strict=True):
        aspect = video_observation.crop_window_aspect(images[role].shape[:2], tile, "tile_aspect")
        windows[role] = (0.1, 0.1, 0.5 * aspect, 0.5) if aspect <= 1.0 else (0.1, 0.1, 0.5, 0.5 / aspect)
    _crop_request(images, camera_crop_windows=windows)
    left, top, width, height = windows["top"]
    with pytest.raises(ValueError, match="width / height"):
        _crop_request(images, camera_crop_windows={**windows, "top": (left, top, width * 1.2, height)})
    with pytest.raises(ValueError, match="inside its frame"):
        _crop_request(images, camera_crop_windows={**windows, "top": (0.9, top, width, height)})
    with pytest.raises(ValueError, match="not both"):
        _crop_request(images, camera_crop_windows=windows, camera_crop_scales=(0.8, 0.9, 0.9))


# =============================================================================
# UMI state history
# =============================================================================

_STATE_HISTORY_LAGS = (0.1, 0.2, 0.3)
_STATE_HISTORY_IS_PAD = np.asarray([False, True, True])


def _state_history_poses() -> at.Float[np.ndarray, "3 16"]:
    """The gripper poses of three past joint vectors, each a small step from the interior pose, so every row maps
    differently."""
    return poses_of(np.stack([INTERIOR_JOINTS + 0.02 * (row + 1) for row in range(len(_STATE_HISTORY_LAGS))]))


def _make_state_history_inputs(lags=_STATE_HISTORY_LAGS) -> yam_inputs.YamMotInputs:
    return dataclasses.replace(make_inputs(), state_history_lag_seconds=lags)


def _with_state_history(
    observation: dict, history=None, lags=_STATE_HISTORY_LAGS, is_pad=_STATE_HISTORY_IS_PAD
) -> dict:
    """`observation` with a gripper-pose history at `lags`, and the mask of its padded lags unless `is_pad` is None."""
    with_history = {
        **observation,
        yam_inputs.STATE_HISTORY_KEY: _state_history_poses() if history is None else history,
        yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY: np.asarray(lags, dtype=np.float64),
    }
    if is_pad is not None:
        with_history[yam_inputs.STATE_HISTORY_IS_PAD_KEY] = is_pad
    return with_history


@pytest.mark.parametrize("composited", [False, True])
def test_each_history_row_is_mapped_like_the_current_state(composited):
    inputs = _make_state_history_inputs()
    history = _state_history_poses()
    images, _ = _small_frames(np.random.default_rng(7), num_history_frames=1)
    build = yam_policy.build_composited_observation if composited else yam_policy.build_observation
    observation = build(
        images,
        _INTERIOR_POSES.copy(),
        "p",
        state_history_poses=history,
        state_history_lag_seconds=_STATE_HISTORY_LAGS,
        state_history_is_pad=_STATE_HISTORY_IS_PAD,
    )

    outputs = inputs(observation)

    assert outputs["state_history"].shape == (len(_STATE_HISTORY_LAGS), 16)
    assert outputs["state_history"].dtype == np.float32
    for row, pose in enumerate(history):
        as_current = inputs(
            build(
                images,
                pose.copy(),
                "p",
                state_history_poses=history,
                state_history_lag_seconds=_STATE_HISTORY_LAGS,
                state_history_is_pad=_STATE_HISTORY_IS_PAD,
            )
        )
        np.testing.assert_allclose(outputs["state_history"][row], as_current["state"], atol=1e-6)
    assert not np.allclose(outputs["state_history"][0], outputs["state_history"][1])
    assert yam_inputs.STATE_HISTORY_KEY not in outputs
    assert yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY not in outputs


def test_a_model_that_reads_a_state_history_refuses_a_request_without_one():
    with pytest.raises(ValueError, match="must carry"):
        _make_state_history_inputs()(_make_observation())
    observation = _with_state_history(_make_observation())
    observation.pop(yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY)
    with pytest.raises(ValueError, match="must carry"):
        _make_state_history_inputs()(observation)


@pytest.mark.parametrize(
    ("history", "match"),
    [
        (_state_history_poses()[:2], "must hold gripper poses of shape"),
        (_INTERIOR_POSES.copy(), "must hold gripper poses of shape"),
        (np.repeat(INTERIOR_JOINTS[None], 3, axis=0), "must hold gripper poses of shape"),
        (np.where(np.arange(16) == 3, np.nan, _state_history_poses()), "non-finite"),
    ],
)
def test_a_misshaped_or_non_finite_state_history_is_refused(history, match):
    with pytest.raises(ValueError, match=match):
        _make_state_history_inputs()(_with_state_history(_make_observation(), history=history))


@pytest.mark.parametrize("lags", [(0.1, 0.2, 0.4), (0.1, 0.2)])
def test_a_state_history_taken_at_other_lags_is_refused(lags):
    with pytest.raises(ValueError, match="was taken at lags"):
        _make_state_history_inputs()(_with_state_history(_make_observation(), lags=lags))


def test_a_model_that_reads_no_state_history_refuses_one():
    with pytest.raises(ValueError, match="reads no state history"):
        make_inputs()(_with_state_history(_make_observation()))


def test_the_state_history_and_its_lags_are_sent_together_or_not_at_all():
    images, _ = _small_frames(np.random.default_rng(8), num_history_frames=1)
    for build in (yam_policy.build_observation, yam_policy.build_composited_observation):
        observation = build(
            images,
            _INTERIOR_POSES.copy(),
            "p",
            state_history_poses=_state_history_poses(),
            state_history_lag_seconds=_STATE_HISTORY_LAGS,
            state_history_is_pad=_STATE_HISTORY_IS_PAD,
        )
        assert observation[yam_inputs.STATE_HISTORY_KEY].dtype == np.float32
        np.testing.assert_array_equal(observation[yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY], _STATE_HISTORY_LAGS)
        assert yam_inputs.STATE_HISTORY_KEY not in build(images, _INTERIOR_POSES.copy(), "p")
        with pytest.raises(ValueError, match="given together"):
            build(
                images,
                _INTERIOR_POSES.copy(),
                "p",
                state_history_poses=_state_history_poses(),
            )
        with pytest.raises(ValueError, match="given together"):
            build(
                images,
                _INTERIOR_POSES.copy(),
                "p",
                state_history_lag_seconds=_STATE_HISTORY_LAGS,
            )


@pytest.mark.parametrize("composited", [False, True])
def test_the_pad_mask_travels_from_the_clients_request_to_the_models_inputs(composited):
    images, _ = _small_frames(np.random.default_rng(7), num_history_frames=1)
    build = yam_policy.build_composited_observation if composited else yam_policy.build_observation
    observation = build(
        images,
        _INTERIOR_POSES.copy(),
        "p",
        state_history_poses=_state_history_poses(),
        state_history_lag_seconds=_STATE_HISTORY_LAGS,
        state_history_is_pad=_STATE_HISTORY_IS_PAD,
    )

    outputs = _make_state_history_inputs()(observation)

    assert outputs["state_history_is_pad"].dtype == np.bool_
    np.testing.assert_array_equal(outputs["state_history_is_pad"], _STATE_HISTORY_IS_PAD)
    assert outputs["state_history"].shape == (len(_STATE_HISTORY_LAGS), 16)
    assert yam_inputs.STATE_HISTORY_IS_PAD_KEY not in outputs


def test_a_model_that_reads_a_state_history_refuses_a_request_without_its_pad_mask():
    with pytest.raises(ValueError, match="must carry its pad mask"):
        _make_state_history_inputs()(_with_state_history(_make_observation(), is_pad=None))


@pytest.mark.parametrize(
    "is_pad",
    [np.asarray([False, True]), np.zeros((3, 1), dtype=np.bool_), np.asarray([0, 1, 1]), np.asarray([0.0, 1.0, 1.0])],
)
def test_a_misshaped_or_non_bool_pad_mask_is_refused(is_pad):
    with pytest.raises(ValueError, match="must be a bool array of shape"):
        _make_state_history_inputs()(_with_state_history(_make_observation(), is_pad=is_pad))


def test_a_model_that_reads_no_state_history_refuses_a_pad_mask():
    with pytest.raises(ValueError, match="reads no state history"):
        make_inputs()({**_make_observation(), yam_inputs.STATE_HISTORY_IS_PAD_KEY: _STATE_HISTORY_IS_PAD})


def test_a_pad_mask_is_of_a_state_history():
    images, _ = _small_frames(np.random.default_rng(8), num_history_frames=1)
    with pytest.raises(ValueError, match="needs a state history"):
        yam_policy.build_composited_observation(
            images,
            _INTERIOR_POSES.copy(),
            "p",
            state_history_is_pad=_STATE_HISTORY_IS_PAD,
        )


@pytest.mark.parametrize("composited", [False, True])
def test_a_state_history_is_not_built_into_a_request_without_its_pad_mask(composited):
    images, _ = _small_frames(np.random.default_rng(8), num_history_frames=1)
    build = yam_policy.build_composited_observation if composited else yam_policy.build_observation

    with pytest.raises(ValueError, match="needs state_history_is_pad"):
        build(
            images,
            _INTERIOR_POSES.copy(),
            "p",
            state_history_poses=_state_history_poses(),
            state_history_lag_seconds=_STATE_HISTORY_LAGS,
        )


def test_joint_targets_round_trip_through_unified_space(kinematics):
    """joints -> 20D unified -> joints must return the pose the robot is actually in."""
    forward, inverse = kinematics
    eef_state = yam_kinematics.joints_to_bimanual_eef(INTERIOR_JOINTS, forward, _RIG_CALIBRATION)
    unified_action = unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(eef_state)

    # A chunk that simply holds the current pose decodes back to the current joints.
    unified_actions = np.stack([unified_action] * 4)
    joints, converged = yam_policy.unified_actions_to_joint_targets(
        unified_actions,
        INTERIOR_JOINTS,
        action_mapping=unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
        inverse_kinematics=inverse,
        eef_calibration=_RIG_CALIBRATION,
    )

    assert converged.all()
    assert joints.shape == (4, 14)
    np.testing.assert_allclose(joints, np.stack([INTERIOR_JOINTS] * 4), atol=2e-3)


def test_joint_targets_reject_bad_shapes(kinematics):
    _, inverse = kinematics
    kwargs = {
        "action_mapping": unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
        "inverse_kinematics": inverse,
    }
    with pytest.raises(ValueError, match="unified actions"):
        yam_policy.unified_actions_to_joint_targets(
            np.zeros((4, 16)), INTERIOR_JOINTS, **kwargs, eef_calibration=_RIG_CALIBRATION
        )
    with pytest.raises(ValueError, match="seed joint vector"):
        yam_policy.unified_actions_to_joint_targets(
            np.zeros((4, 20)), np.zeros(16), **kwargs, eef_calibration=_RIG_CALIBRATION
        )


def test_true_action_chunk_survives_encode_then_decode(kinematics):
    """The training encode and the serving decode must compose to the identity.

    This is the decode path's own correctness check, with no model in it: a chunk of real joint
    actions is projected and chunk-delta encoded exactly as the data loader does, then pushed back
    through the transforms serving applies to a model's output. Whatever comes out must be the joint
    actions we started with. It separates "the policy predicted badly" from "we decoded it wrongly",
    which look identical from the robot's side.
    """
    forward, inverse = kinematics
    state_joints = INTERIOR_JOINTS
    # A short, smooth trajectory away from the starting pose, well inside the joint limits.
    action_joints = np.stack([state_joints + step * np.full(14, 0.01, dtype=np.float32) for step in range(6)]).astype(
        np.float32
    )

    # Training side: forward kinematics, unified mapping, then chunk-wise deltas against the state.
    state_unified = unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(
        yam_kinematics.joints_to_bimanual_eef(state_joints, forward, _RIG_CALIBRATION)
    )
    actions_unified = unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(
        yam_kinematics.joints_to_bimanual_eef(action_joints, forward, _RIG_CALIBRATION)
    )
    encoded = transforms.ChunkWiseDeltaActions(
        action_space=unified_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC,
        state_space=unified_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC,
    )({"state": state_unified, "actions": actions_unified})

    # Serving side. Normalize/Unnormalize are omitted deliberately: they are exact inverses of each
    # other under one set of statistics, so including them would only test numpy.
    decoded = transforms.InverseChunkWiseDeltaActions(
        action_space=unified_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC,
        state_space=unified_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC,
    )({"state": state_unified, "actions": encoded["actions"]})
    joint_targets, converged = yam_policy.unified_actions_to_joint_targets(
        decoded["actions"],
        state_joints,
        action_mapping=unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
        inverse_kinematics=inverse,
        eef_calibration=_RIG_CALIBRATION,
    )

    assert converged.all()
    np.testing.assert_allclose(joint_targets, action_joints, atol=3e-3)


def test_a_pose_on_a_joint_limit_is_refused_as_a_rollout_start():
    reason = yam_policy.check_reset_pose_has_solver_room(
        _JOINT_4_ON_LOWER_LIMIT_JOINTS, yam_kinematics.parse_joint_limits()
    )
    assert reason is not None
    # The reason names a joint by its index in the arm's joint vector, and URDF joint4 sits at index 3.
    assert "joint 3" in reason


def test_home_pose_has_room_to_move_within_joint_4s_limit():
    assert yam_policy.check_reset_pose_has_solver_room(_YAM_HOME_JOINTS, yam_kinematics.parse_joint_limits()) is None


def test_interior_pose_is_accepted_as_a_rollout_start():
    assert yam_policy.check_reset_pose_has_solver_room(INTERIOR_JOINTS, yam_kinematics.parse_joint_limits()) is None


def _chunk_bending_the_limited_joint(seed_joints, forward, horizon=8, step=-0.01):
    """A chunk asking both arms to bend joint index 3 (URDF joint4) steadily in the negative direction."""
    joints = np.repeat(np.asarray(seed_joints)[None, :], horizon, axis=0).astype(np.float32)
    bend = (step * np.arange(1, horizon + 1)).astype(np.float32)
    joints[:, 3] += bend
    joints[:, 10] += bend
    return np.stack(
        [
            unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(
                yam_kinematics.joints_to_bimanual_eef(pose, forward, _RIG_CALIBRATION)
            )
            for pose in joints
        ]
    )


def test_a_reset_pose_on_a_joint_limit_cannot_move_in_one_direction(kinematics):
    """Why the rollout client refuses to start from a pose on a joint limit.

    The chunk bends joint index 3 (URDF joint4) by a small negative amount. From an interior pose that is
    an ordinary motion. From a pose where that joint already sits on its lower limit, the same motion is off
    the end of the joint's range: no solver reaches it, because the arm cannot go there at all.
    """
    forward, inverse = kinematics
    solved = {}
    for label, seed in (("interior", INTERIOR_JOINTS), ("on_limit", _JOINT_4_ON_LOWER_LIMIT_JOINTS)):
        _, converged = yam_policy.unified_actions_to_joint_targets(
            _chunk_bending_the_limited_joint(seed, forward),
            seed,
            action_mapping=unified_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
            inverse_kinematics=inverse,
            eef_calibration=_RIG_CALIBRATION,
        )
        solved[label] = converged

    assert solved["interior"].all()
    assert not solved["on_limit"].all()


# =============================================================================
# Time-indexed plan sampling
# =============================================================================
# `sample_plan` replaces one-entry-per-control-tick commanding: the control loop samples a plan on
# a continuous wall clock instead, so its own rate no longer determines playback speed.


def _ramp_plan(num_steps: int = 5, step: float = 0.04) -> np.ndarray:
    return np.cumsum(np.full((num_steps, 14), step, dtype=np.float32), axis=0)


def test_plan_duration_s_matches_the_last_entrys_offset():
    assert yam_policy.plan_duration_s(5, action_rate_hz=10.0) == pytest.approx(0.4)
    assert yam_policy.plan_duration_s(1, action_rate_hz=10.0) == 0.0
    assert yam_policy.plan_duration_s(0, action_rate_hz=10.0) == 0.0


def test_sample_plan_at_time_zero_returns_the_first_entry():
    plan = _ramp_plan()
    np.testing.assert_allclose(yam_policy.sample_plan(plan, 0.0, action_rate_hz=10.0), plan[0])


def test_sample_plan_interpolates_between_the_bracketing_entries():
    plan = _ramp_plan(num_steps=5, step=0.04)
    # At 10 Hz, entry i sits at t = i / 10; t=0.13s is 3/10 of the way from entry 1 to entry 2.
    sampled = yam_policy.sample_plan(plan, 0.13, action_rate_hz=10.0)
    expected = 0.7 * plan[1] + 0.3 * plan[2]
    np.testing.assert_allclose(sampled, expected, rtol=0, atol=1e-6)


def test_sample_plan_clamps_to_the_last_entry_once_exhausted():
    plan = _ramp_plan()
    duration = yam_policy.plan_duration_s(len(plan), action_rate_hz=10.0)
    np.testing.assert_allclose(yam_policy.sample_plan(plan, duration, action_rate_hz=10.0), plan[-1])
    np.testing.assert_allclose(yam_policy.sample_plan(plan, duration + 5.0, action_rate_hz=10.0), plan[-1])


def test_sample_plan_handles_a_single_entry_plan():
    plan = _ramp_plan(num_steps=1)
    np.testing.assert_allclose(yam_policy.sample_plan(plan, 0.0, action_rate_hz=10.0), plan[0])
    np.testing.assert_allclose(yam_policy.sample_plan(plan, 10.0, action_rate_hz=10.0), plan[0])


def test_sample_plan_rejects_an_empty_plan():
    with pytest.raises(ValueError, match="empty plan"):
        yam_policy.sample_plan(np.zeros((0, 14)), 0.0, action_rate_hz=10.0)


# =============================================================================
# Camera remap
# =============================================================================
# `camera_node` names cameras by USB enumeration order, and the rig's three cameras share identical
# USB serials, so a re-enumeration silently swaps which broker name is which physical camera.
# `parse_camera_remap`/`apply_camera_remap` compensate for that without touching camera.yaml.


def _make_camera_frames(image_size: int = 8) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        camera: rng.integers(0, 255, (image_size, image_size, 3), dtype=np.uint8) for camera in yam_policy.CAMERA_KEYS
    }


def test_parse_camera_remap_none_and_empty_are_identity():
    identity = {"top": "top", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
    assert yam_policy.parse_camera_remap(None) == identity
    assert yam_policy.parse_camera_remap("") == identity


def test_parse_camera_remap_parses_a_rotation():
    remap = yam_policy.parse_camera_remap("top=left_wrist,left_wrist=right_wrist,right_wrist=top")
    assert remap == {"top": "left_wrist", "left_wrist": "right_wrist", "right_wrist": "top"}


def test_parse_camera_remap_rejects_a_malformed_entry():
    with pytest.raises(ValueError, match="ROLE=NAME"):
        yam_policy.parse_camera_remap("top-left_wrist")


def test_parse_camera_remap_rejects_an_unknown_role():
    with pytest.raises(ValueError, match="roles must be exactly"):
        yam_policy.parse_camera_remap("top=left_wrist,left_wrist=right_wrist,front=top")


def test_parse_camera_remap_rejects_a_duplicated_name():
    with pytest.raises(ValueError, match="names must be exactly"):
        yam_policy.parse_camera_remap("top=left_wrist,left_wrist=left_wrist,right_wrist=top")


def test_parse_camera_remap_rejects_a_missing_role():
    with pytest.raises(ValueError, match="roles must be exactly"):
        yam_policy.parse_camera_remap("top=left_wrist,left_wrist=right_wrist")


def test_apply_camera_remap_rotates_frames_onto_physical_roles():
    frames = _make_camera_frames()
    remap = yam_policy.parse_camera_remap("top=left_wrist,left_wrist=right_wrist,right_wrist=top")

    remapped = yam_policy.apply_camera_remap(frames, remap)

    np.testing.assert_array_equal(remapped["top"], frames["left_wrist"])
    np.testing.assert_array_equal(remapped["left_wrist"], frames["right_wrist"])
    np.testing.assert_array_equal(remapped["right_wrist"], frames["top"])


def test_apply_camera_remap_rejects_a_missing_broker_frame():
    frames = _make_camera_frames()
    del frames["left_wrist"]
    with pytest.raises(ValueError, match="needs broker frames"):
        yam_policy.apply_camera_remap(frames, yam_policy.parse_camera_remap(None))


def test_build_observation_default_is_identity():
    frames = _make_camera_frames()
    observation = yam_policy.build_observation(frames, _INTERIOR_POSES, "lift the bottle")
    for camera, key in yam_policy.CAMERA_KEYS.items():
        np.testing.assert_array_equal(observation[key], frames[camera])
    np.testing.assert_array_equal(observation["observation/state"], _INTERIOR_POSES)
    assert observation["prompt"] == "lift the bottle"


# =============================================================================
# The expert history contract and the request envelope that enforces it
# =============================================================================

_COMMANDED_GROUPS = ("left_gripper", "right_gripper")
_HISTORY_MODELS = {
    "no_history": {},
    "action_only": {"action_steps": 4},
    "by_lag_state_only": {"state_variant": "legacy_by_lag"},
    "chronological_state_only": {"state_variant": "chronological"},
    "both_by_lag": {"action_steps": 4, "state_variant": "legacy_by_lag"},
    "both_chronological": {"action_steps": 4, "state_variant": "chronological"},
}


def _history_model(
    *, action_steps: int = 0, state_variant: str | None = None, action_steps_per_second: float = 30.0
) -> types.SimpleNamespace:
    """What the serving contract reads of a joint model config: its history spec and its action rate."""
    action = _joint_config.ActionHistorySpec(steps=action_steps, frame="base") if action_steps else None
    state = (
        None
        if state_variant is None
        else _joint_config.StateHistorySpec(
            lag_seconds=_STATE_HISTORY_LAGS, scaling_path="stats.npz", encoder_hidden_dim=8, variant=state_variant
        )
    )
    return types.SimpleNamespace(
        expert_history=_joint_config.ExpertHistoryConfig(action=action, state=state),
        backbone=types.SimpleNamespace(action_steps_per_second=action_steps_per_second),
    )


def _history_contract(model) -> dict:
    return yam_inputs.expert_history_serving_contract(model, commanded_action_groups=_COMMANDED_GROUPS)


def _history_request(model, *, version=yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION) -> dict:
    """A request carrying the placeholder history `model` reads, built by the helpers every request builder shares."""
    request = {"observation/state": yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE.copy(), "prompt": "p"}
    yam_policy.add_placeholder_expert_history(request, model)
    request.pop(yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY, None)
    if version is not None:
        request[yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY] = version
    return request


def test_a_model_that_reads_no_history_publishes_a_contract_without_segments():
    assert _history_contract(_history_model()) == {"version": 2, "segments": []}


def test_the_action_segment_states_the_step_the_rows_are_built_at():
    (segment,) = _history_contract(_history_model(action_steps=46, action_steps_per_second=25.0))["segments"]

    assert segment == {
        "kind": "action",
        "steps": 46,
        "step_seconds": 1.0 / 25.0,
        "row_order": "oldest_first",
        "rows": [yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY, yam_inputs.ACTION_HISTORY_COMMANDED_POSES_KEY],
        "commanded_action_groups": list(_COMMANDED_GROUPS),
        "echo_key": yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY,
        "is_pad_key": yam_inputs.ACTION_HISTORY_IS_PAD_KEY,
    }


@pytest.mark.parametrize(
    ("variant", "row_seconds", "row_order", "sampler"),
    [
        ("legacy_by_lag", [0.1, 0.2, 0.3], "most_recent_first", "legacy_linear_interpolation"),
        ("chronological", [0.3, 0.2, 0.1], "oldest_first", "nearest"),
    ],
)
def test_the_state_segment_lists_the_lags_in_row_order_with_the_sampler_of_its_variant(
    variant, row_seconds, row_order, sampler
):
    (segment,) = _history_contract(_history_model(state_variant=variant))["segments"]

    assert segment == {
        "kind": "state",
        "row_seconds_before_now": row_seconds,
        "row_order": row_order,
        "sampler": sampler,
        "rows": [yam_inputs.STATE_HISTORY_KEY],
        "echo_key": yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY,
        "is_pad_key": yam_inputs.STATE_HISTORY_IS_PAD_KEY,
    }


def test_a_model_that_reads_both_kinds_publishes_the_action_segment_first():
    contract = _history_contract(_history_model(action_steps=4, state_variant="chronological"))

    assert [segment["kind"] for segment in contract["segments"]] == ["action", "state"]


@pytest.mark.parametrize("served", list(_HISTORY_MODELS))
def test_the_contract_is_made_of_values_that_cross_the_wire_unchanged(served):
    contract = _history_contract(_history_model(**_HISTORY_MODELS[served]))

    assert json.loads(json.dumps(contract)) == contract


@pytest.mark.parametrize("served", list(_HISTORY_MODELS))
def test_a_request_with_the_contract_version_is_accepted_and_loses_only_the_envelope_keys(served):
    model = _history_model(**_HISTORY_MODELS[served])
    request = _history_request(model)

    outputs = yam_inputs.ValidateHistoryRequest(_history_contract(model))(request)

    assert set(request) - set(outputs) <= {
        yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY,
        yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY,
    }
    assert yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY not in outputs
    assert yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY in request
    assert all(outputs[key] is request[key] for key in outputs)


@pytest.mark.parametrize("served", [served for served in _HISTORY_MODELS if served != "no_history"])
def test_a_model_that_reads_a_history_refuses_a_request_without_the_version(served):
    model = _history_model(**_HISTORY_MODELS[served])
    request = _history_request(model, version=None)

    with pytest.raises(ValueError, match="must carry 'observation/expert_history_contract_version'=2"):
        yam_inputs.ValidateHistoryRequest(_history_contract(model))(request)


def test_a_model_that_reads_no_history_accepts_a_request_without_the_version():
    model = _history_model(**_HISTORY_MODELS["no_history"])
    request = _history_request(model, version=None)

    outputs = yam_inputs.ValidateHistoryRequest(_history_contract(model))(request)

    assert outputs.keys() == request.keys()
    assert all(outputs[key] is request[key] for key in outputs)


@pytest.mark.parametrize("version", [0, 1, 3, "2", 2.0, True])
@pytest.mark.parametrize("served", list(_HISTORY_MODELS))
def test_a_request_with_another_version_is_refused_unless_the_model_reads_no_history(served, version):
    model = _history_model(**_HISTORY_MODELS[served])
    request = _history_request(model, version=version)
    validate = yam_inputs.ValidateHistoryRequest(_history_contract(model))

    if served != "no_history":
        with pytest.raises(ValueError, match="contract version"):
            validate(request)
        return
    assert yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY not in validate(request)


@pytest.mark.parametrize("served", list(_HISTORY_MODELS))
def test_a_null_version_is_refused_as_a_wrong_version(served):
    model = _history_model(**_HISTORY_MODELS[served])
    request = {**_history_request(model, version=None), yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY: None}
    validate = yam_inputs.ValidateHistoryRequest(_history_contract(model))

    if served == "no_history":
        assert yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY not in validate(request)
        return
    with pytest.raises(ValueError, match="contract version None"):
        validate(request)


def test_the_rows_of_another_embodiments_state_history_are_checked_at_its_own_width():
    model = _history_model(state_variant="chronological")
    request = _history_request(model)
    num_rows = len(_STATE_HISTORY_LAGS)
    other_row_width = yam_inputs.BIMANUAL_EEF_POSE_DIM + 2
    validate = yam_inputs.ValidateHistoryRequest(_history_contract(model), row_width=other_row_width)

    with pytest.raises(ValueError, match=rf"must be float rows of shape \(3, {other_row_width}\)"):
        validate(request)
    outputs = validate({**request, yam_inputs.STATE_HISTORY_KEY: np.zeros((num_rows, other_row_width), np.float32)})
    assert outputs[yam_inputs.STATE_HISTORY_KEY].shape == (num_rows, other_row_width)


def test_a_version_that_arrives_as_a_numpy_integer_is_accepted():
    model = _history_model(action_steps=4)
    request = _history_request(model, version=np.int64(2))

    outputs = yam_inputs.ValidateHistoryRequest(_history_contract(model))(request)

    assert yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY not in outputs


def _both_kinds_request() -> dict:
    return _history_request(_history_model(**_HISTORY_MODELS["both_chronological"]))


def _without(key: str):
    return lambda request: request.pop(key)


def _replaced(key: str, value):
    return lambda request: request.update({key: value})


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        (_without(yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY), "must carry 'observation/action_history/step_seconds'"),
        (_replaced(yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY, 1.0 / 25.0), r"steps are 0\.04 s apart, not .* 0\.0333"),
        (_replaced(yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY, np.full(2, 1.0 / 30.0)), "finite number of seconds"),
        (_replaced(yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY, "0.0333"), "finite number of seconds"),
        (_replaced(yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY, float("nan")), "finite number of seconds"),
        (_replaced(yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY, np.float32("inf")), "finite number of seconds"),
        (_replaced(yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY, complex(1.0 / 30.0, 0.0)), "finite number of seconds"),
        (_replaced(yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY, np.True_), "finite number of seconds"),
        (_without(yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY), "must carry 'observation/action_history/reached"),
        (_replaced(yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY, np.zeros((3, 16), np.float32)), r"shape \(4, 16\)"),
        (_replaced(yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY, np.zeros((4, 14), np.float32)), r"shape \(4, 16\)"),
        (_replaced(yam_inputs.ACTION_HISTORY_COMMANDED_POSES_KEY, np.zeros((4, 16), np.int32)), "must be float rows"),
        (_replaced(yam_inputs.ACTION_HISTORY_COMMANDED_POSES_KEY, np.full((4, 16), np.nan, np.float32)), "non-finite"),
        (_without(yam_inputs.ACTION_HISTORY_IS_PAD_KEY), "must carry 'observation/action_history/is_pad'"),
        (_replaced(yam_inputs.ACTION_HISTORY_IS_PAD_KEY, np.zeros(4, np.int32)), "4 booleans"),
        (_replaced(yam_inputs.ACTION_HISTORY_IS_PAD_KEY, np.zeros(3, np.bool_)), "4 booleans"),
        (_without(yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY), "must carry 'observation/state_history_lag_seconds'"),
        (_replaced(yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY, np.asarray([0.1, 0.2, 0.3])), "not the served model's"),
        (_replaced(yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY, np.asarray([0.3, 0.2])), "not the served model's"),
        (_without(yam_inputs.STATE_HISTORY_KEY), "must carry 'observation/state_history'"),
        (_replaced(yam_inputs.STATE_HISTORY_KEY, np.zeros((3, 14), np.float32)), r"shape \(3, 16\)"),
        (_replaced(yam_inputs.STATE_HISTORY_KEY, np.full((3, 16), np.inf, np.float32)), "non-finite"),
        (_without(yam_inputs.STATE_HISTORY_IS_PAD_KEY), "must carry 'observation/state_history_is_pad'"),
        (_replaced(yam_inputs.STATE_HISTORY_IS_PAD_KEY, np.zeros(3, np.float32)), "3 booleans"),
    ],
)
def test_a_request_whose_history_does_not_match_the_contract_is_refused(damage, match):
    model = _history_model(**_HISTORY_MODELS["both_chronological"])
    request = _both_kinds_request()
    damage(request)

    with pytest.raises(ValueError, match=match):
        yam_inputs.ValidateHistoryRequest(_history_contract(model))(request)


def test_the_state_echo_is_matched_in_row_order_to_a_nanosecond():
    model = _history_model(**_HISTORY_MODELS["chronological_state_only"])
    validate = yam_inputs.ValidateHistoryRequest(_history_contract(model))
    request = _history_request(model)
    request[yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY] = np.asarray([0.3, 0.2, 0.1]) + 5e-10

    validate(request)

    request[yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY] = np.asarray([0.3, 0.2, 0.1]) + 5e-9
    with pytest.raises(ValueError, match="not the served model's"):
        validate(request)


@pytest.mark.parametrize(
    ("served", "stray_key", "kind"),
    [
        ("by_lag_state_only", yam_inputs.ACTION_HISTORY_IS_PAD_KEY, "action"),
        ("by_lag_state_only", yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY, "action"),
        ("chronological_state_only", yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY, "action"),
        ("action_only", yam_inputs.STATE_HISTORY_KEY, "state"),
        ("action_only", yam_inputs.STATE_HISTORY_IS_PAD_KEY, "state"),
    ],
)
def test_a_versioned_request_may_not_carry_the_history_of_a_kind_the_model_does_not_read(served, stray_key, kind):
    model = _history_model(**_HISTORY_MODELS[served])
    request = {**_history_request(model), stray_key: np.zeros(1)}

    with pytest.raises(ValueError, match=rf"reads no {kind} history"):
        yam_inputs.ValidateHistoryRequest(_history_contract(model))(request)


@pytest.mark.parametrize("served", list(_HISTORY_MODELS))
def test_the_placeholder_history_a_server_builds_for_its_own_requests_is_what_its_envelope_accepts(served):
    model = _history_model(**_HISTORY_MODELS[served])
    request = {"observation/state": yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE.copy(), "prompt": "p"}

    yam_policy.add_placeholder_expert_history(request, model)

    history_keys = {key for key in request if "history" in key}
    assert bool(history_keys) == (served != "no_history")
    assert (yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY in request) == (served != "no_history")
    outputs = yam_inputs.ValidateHistoryRequest(_history_contract(model))(request)
    assert yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY not in outputs


def test_the_placeholder_history_is_what_the_state_and_action_helpers_build_from_placeholder_rows():
    model = _history_model(**_HISTORY_MODELS["both_by_lag"])
    from_model = _history_request(model)
    from_helpers = {"observation/state": yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE.copy(), "prompt": "p"}
    state_rows = np.tile(yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE, (3, 1))
    action_rows = np.tile(yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE, (4, 1))
    yam_policy.add_state_history(from_helpers, state_rows, _STATE_HISTORY_LAGS, np.zeros(3, np.bool_))
    yam_policy.add_action_history(from_helpers, action_rows, action_rows, np.zeros(4, np.bool_), 1.0 / 30.0)

    assert from_model.keys() == from_helpers.keys()
    for key, value in from_model.items():
        np.testing.assert_array_equal(from_helpers[key], value, err_msg=key)
        assert np.asarray(from_helpers[key]).dtype == np.asarray(value).dtype, key


# =============================================================================
# The expert-history contract a server publishes, as the client parses it
# =============================================================================


@pytest.mark.parametrize("state_inputs", [None, ["joints"], "bimanual_eef"])
def test_a_client_refuses_a_server_that_does_not_read_gripper_poses(state_inputs):
    metadata = {} if state_inputs is None else {yam_policy.STATE_INPUTS_METADATA_KEY: state_inputs}
    with pytest.raises(ValueError, match="gripper poses"):
        yam_policy.check_server_reads_gripper_poses(metadata)


def test_a_client_accepts_a_server_that_reads_gripper_poses():
    yam_policy.check_server_reads_gripper_poses({yam_policy.STATE_INPUTS_METADATA_KEY: ["bimanual_eef"]})


def test_the_request_builders_refuse_joint_rows():
    images, _ = _small_frames(np.random.default_rng(10), num_history_frames=1)
    with pytest.raises(ValueError, match="gripper poses of shape"):
        yam_policy.build_composited_observation(images, INTERIOR_JOINTS.copy(), "p")
    joint_rows = np.repeat(INTERIOR_JOINTS[None], 4, axis=0)
    with pytest.raises(ValueError, match="gripper poses of shape"):
        yam_policy.add_action_history({}, joint_rows, joint_rows, np.zeros(4, np.bool_), 1.0 / 30.0)


def test_resizing_a_channel_reversed_view_gives_the_pixels_of_its_copy():
    bgr = np.random.default_rng(0).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    rgb_view = bgr[:, :, ::-1]
    reduced = yam_inputs.resize_frame(rgb_view, *yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE)
    np.testing.assert_array_equal(
        reduced, yam_inputs.resize_frame(np.ascontiguousarray(rgb_view), *yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE)
    )
    assert reduced.flags.c_contiguous
