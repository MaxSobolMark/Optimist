"""Tests for the RoboMIND 2.0 converter on synthetic episodes whose frames encode their own capture index.

Every camera frame is an image whose eight vertical bands spell its capture index in binary, and the robot's first
joint holds the capture index of the head frame the recorder saw on that row, in steps of `_JOINT_STEP` rad (small
enough to read as normal arm motion). A converted row is aligned when the two agree, and a converted video is aligned
when its k-th frame spells the k-th row's index.
"""

import io
import pathlib

import av
import h5py
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import pytest

from . import convert_robomind2_to_lerobot as convert

_BANDS = 8
_START_SECOND = 1_700_000_000
_JOINT_STEP = 0.01


def _frame(index: int) -> bytes:
    """A 64x48 JPEG whose eight vertical bands are the bits of `index % 256`, most significant first."""
    image = np.zeros((48, 64, 3), np.uint8)
    for bit in range(_BANDS):
        if ((index % 256) >> (_BANDS - 1 - bit)) & 1:
            image[:, bit * 8 : (bit + 1) * 8] = 255
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _decode(image: np.ndarray) -> int:
    bits = [int(image[:, bit * 8 + 2 : bit * 8 + 6].mean() > 127) for bit in range(_BANDS)]
    return int("".join(map(str, bits)), 2)


def _write_episode(
    path: pathlib.Path,
    *,
    setup: convert.Setup,
    rows_per_second: list[int],
    rows_per_frame: int = 1,
    head_captures: np.ndarray | None = None,
    state_lag_rows: int = 0,
    frozen_camera: str | None = None,
    drop_camera: str | None = None,
    slow_camera: str | None = None,
    third_joint: float = -0.5,
    gripper: float = 0.05,
    second_offsets: list[int] | None = None,
    glitch: tuple[int, int, float] | None = None,
    base_x: np.ndarray | None = None,
) -> np.ndarray:
    """Write a synthetic RoboMIND 2.0 episode; returns the head capture index of every row.

    `slow_camera` shows each capture for twice as many rows, `second_offsets` replaces each second's timestamp,
    `glitch=(start, end, value)` sets the robot's left second joint on rows [start, end), and `base_x` drives a mobile
    base along x.
    """
    seconds = range(len(rows_per_second)) if second_offsets is None else second_offsets
    timestamps = np.concatenate(
        [np.full(count, _START_SECOND + second) for second, count in zip(seconds, rows_per_second, strict=True)]
    )
    num_rows = len(timestamps)
    captures = np.arange(num_rows) // rows_per_frame if head_captures is None else head_captures
    seen_by_state = np.concatenate([np.full(state_lag_rows, captures[0]), captures[: num_rows - state_lag_rows]])
    with h5py.File(path, "w") as episode:
        episode.create_dataset("camera_observations/timestamp", data=timestamps.astype(np.int64))
        images = episode.create_group("camera_observations/color_images")
        jpeg = h5py.vlen_dtype(np.dtype("uint8"))
        for camera in setup.cameras:
            if camera == drop_camera:
                continue
            frames = images.create_dataset(camera, (num_rows,), dtype=jpeg)
            camera_captures = captures // 2 if camera == slow_camera else captures
            for row in range(num_rows):
                frames[row] = np.frombuffer(
                    _frame(0 if camera == frozen_camera else int(camera_captures[row])), np.uint8
                )
        for side_group in ("puppet", "master"):
            for side in ("left", "right"):
                # Franka episodes carry an extra trailing joint column, which the converter must drop.
                num_source_joint_columns = setup.num_arm_joints + (1 if setup.name == "franka" else 0)
                joints = np.zeros((num_rows, num_source_joint_columns))
                joints[:, 0] = seen_by_state * _JOINT_STEP
                joints[:, 2] = third_joint
                if glitch is not None and side_group == "puppet" and side == "left":
                    joints[glitch[0] : glitch[1], 1] = glitch[2]
                episode.create_dataset(f"{side_group}/arm_{side}_position_align/data", data=joints.astype(np.float32))
                episode.create_dataset(
                    f"{side_group}/end_effector_{side}_position_align/data", data=np.full(num_rows, gripper, np.float32)
                )
        if setup.mobile_base:
            pose = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (num_rows, 1))
            pose[:, 0] = np.zeros(num_rows) if base_x is None else base_x
            episode.create_dataset("puppet/chassis_pose_align/data", data=pose.astype(np.float32))
            episode.create_dataset("puppet/chassis_twist_align/data", data=np.zeros((num_rows, 6), np.float32))
        episode.create_group("metadata").attrs["language_instruction"] = "stack the cups"
    return captures


def _misaligned_rows(episode: convert.Episode) -> int:
    """Kept rows whose recorded state saw a different head frame than the one stored with the row."""
    stored = [
        _decode(np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")))
        for jpeg in episode.frames[convert.CAMERA_KEYS[0]]
    ]
    return int(np.sum(np.asarray(stored) != _captures(episode) % 256))


def _captures(episode: convert.Episode) -> np.ndarray:
    """The head capture index each kept row's robot state saw."""
    return np.round(episode.state[:, 0] / _JOINT_STEP).astype(int)


AGILEX = convert.SETUPS["agilex"]
AGILEX_MOBILE = convert.SETUPS["agilex_mobile"]
FRANKA = convert.SETUPS["franka"]


def test_agilex_runs_on_the_recorder_clock_aligned_with_its_state(tmp_path):
    _write_episode(tmp_path / "e.hdf5", setup=AGILEX, rows_per_second=[90] * 6, rows_per_frame=3)

    episode = convert.read_episode(tmp_path / "e.hdf5", AGILEX)

    stored = _captures(episode)
    assert episode.fps == 30.0
    assert _misaligned_rows(episode) == 0
    np.testing.assert_array_equal(np.diff(stored), 1)  # A steady camera: every capture once, in order.
    assert len(stored) == pytest.approx(6 * 30, abs=1)
    assert episode.camera_stalls == {key: [] for key in convert.CAMERA_KEYS}


def test_a_planted_one_row_lag_is_caught(tmp_path):
    _write_episode(tmp_path / "e.hdf5", setup=FRANKA, rows_per_second=[16] * 6, state_lag_rows=1)

    assert _misaligned_rows(convert.read_episode(tmp_path / "e.hdf5", FRANKA)) > 0


def test_recorder_jitter_keeps_time_and_records_no_stall(tmp_path):
    # A 30 fps camera seen by a 58 Hz recorder: each frame shows up on the first recorder row after its capture.
    rows = 58 * 6
    captures = np.floor(np.arange(rows) / 58 * 30 + 0.37).astype(int)
    _write_episode(tmp_path / "e.hdf5", setup=AGILEX, rows_per_second=[58] * 6, head_captures=captures)

    episode = convert.read_episode(tmp_path / "e.hdf5", AGILEX)

    stored = _captures(episode)
    assert _misaligned_rows(episode) == 0
    assert len(stored) == pytest.approx(6 * 30, abs=1)
    assert set(np.diff(stored).tolist()) <= {0, 1, 2}  # Off by at most one recorder tick, never a jump in time.
    assert all(spans == [] for spans in episode.camera_stalls.values())


def test_a_short_camera_stall_holds_the_image_and_is_recorded(tmp_path):
    rows = 90 * 6
    captures = np.arange(rows) // 3
    captures[150:165] = 49  # No new image for 15 rows (1/6 s), then the camera catches up.
    _write_episode(tmp_path / "e.hdf5", setup=AGILEX, rows_per_second=[90] * 6, head_captures=captures)

    episode = convert.read_episode(tmp_path / "e.hdf5", AGILEX)

    stored = _captures(episode)
    assert _misaligned_rows(episode) == 0
    assert len(stored) == pytest.approx(6 * 30, abs=1)  # Time is kept: the stall shows as a held image.
    assert stored[51:54].tolist() == [49, 49, 49]
    ((start, end),) = episode.camera_stalls[convert.CAMERA_KEYS[0]]
    assert 50 <= start <= 52
    assert 53 <= end <= 55


def test_a_long_camera_stall_is_skipped(tmp_path):
    rows = 90 * 6
    captures = np.arange(rows) // 3
    captures[150:210] = 49  # No new image for 2/3 s.
    _write_episode(tmp_path / "e.hdf5", setup=AGILEX, rows_per_second=[90] * 6, head_captures=captures)

    with pytest.raises(convert.SkippedEpisodeError, match="stalls for"):
        convert.read_episode(tmp_path / "e.hdf5", AGILEX)


def test_franka_keeps_every_row_at_its_measured_rate(tmp_path):
    _write_episode(tmp_path / "e.hdf5", setup=FRANKA, rows_per_second=[15, 16] * 5)

    episode = convert.read_episode(tmp_path / "e.hdf5", FRANKA)

    assert episode.fps == pytest.approx(15.5)
    assert len(episode.state) == 155
    assert _misaligned_rows(episode) == 0


@pytest.mark.parametrize(
    ("setup", "kwargs", "reason"),
    [
        (AGILEX, {"rows_per_second": [90, 30, 90, 90, 30, 90], "rows_per_frame": 3}, "rows per second jump"),
        (FRANKA, {"rows_per_second": [14] * 6}, "under 15"),
        (FRANKA, {"rows_per_second": [16] * 6, "frozen_camera": "camera_wrist_right"}, "frozen"),
        (FRANKA, {"rows_per_second": [16] * 6, "drop_camera": "camera_wrist_left"}, "missing cameras"),
        (AGILEX, {"rows_per_second": [90] * 6, "rows_per_frame": 3, "third_joint": 1.2}, "earlier arm"),
        (AGILEX, {"rows_per_second": [90] * 6, "rows_per_frame": 3, "gripper": 2.5}, "earlier arm"),
        (AGILEX, {"rows_per_second": [90] * 6, "rows_per_frame": 6}, "new images per second"),
        (FRANKA, {"rows_per_second": [16] * 5, "second_offsets": [0, 1, 3, 4, 5]}, "skip or go back"),
        (AGILEX, {"rows_per_second": [90] * 6, "rows_per_frame": 3, "glitch": (200, 203, 1.5)}, "spike"),
        (AGILEX, {"rows_per_second": [90] * 6, "rows_per_frame": 3, "glitch": (200, 203, 300.0)}, "joint reading"),
    ],
    ids=[
        "bursty",
        "slow",
        "frozen",
        "no_wrist",
        "earlier_arm_joint",
        "earlier_arm_gripper",
        "camera_15fps",
        "missing_second",
        "joint_spike",
        "joint_out_of_range",
    ],
)
def test_unusable_episodes_are_skipped_with_their_reason(tmp_path, setup, kwargs, reason):
    _write_episode(tmp_path / "e.hdf5", setup=setup, **kwargs)

    with pytest.raises(convert.SkippedEpisodeError, match=reason):
        convert.read_episode(tmp_path / "e.hdf5", setup)


def test_a_slow_but_not_frozen_wrist_camera_is_kept(tmp_path):
    _write_episode(tmp_path / "e.hdf5", setup=FRANKA, rows_per_second=[16] * 6, slow_camera="camera_wrist_left")

    convert.read_episode(tmp_path / "e.hdf5", FRANKA)


def test_a_joint_jump_is_skipped_unless_it_follows_a_camera_stall():
    joints = np.zeros((60, 2))
    joints[30:, 0] = 0.8
    stalls_elsewhere = {"cam_high_rgb": [(5, 8)]}
    stall_before_the_jump = {"cam_high_rgb": [(24, 30)]}

    assert "jump" in convert.joint_reading_glitch(joints, stalls_elsewhere, None)
    assert convert.joint_reading_glitch(joints, stall_before_the_jump, None) is None


def test_mobile_base_pose_is_kept_on_the_output_rows(tmp_path):
    base_x = np.linspace(0.0, 1.0, 90 * 6)
    _write_episode(tmp_path / "e.hdf5", setup=AGILEX_MOBILE, rows_per_second=[90] * 6, rows_per_frame=3, base_x=base_x)

    episode = convert.read_episode(tmp_path / "e.hdf5", AGILEX_MOBILE)

    assert episode.base_pose is not None
    assert episode.base_velocity is not None
    np.testing.assert_allclose(episode.base_pose[:, 0], base_x[episode.source_rows], atol=1e-6)
    assert episode.base_velocity.shape == (len(episode.state), 6)


def test_converted_videos_hold_one_frame_per_row_in_order(tmp_path):
    _write_episode(tmp_path / "e.hdf5", setup=AGILEX, rows_per_second=[90] * 4, rows_per_frame=3)

    sidecar = convert.convert_episode(tmp_path / "e.hdf5", AGILEX, tmp_path / "out")

    state = np.stack(
        pq.read_table(tmp_path / "out" / "episode.parquet")["observation.state"].to_numpy(zero_copy_only=False)
    )
    assert len(state) == sidecar["length"]
    for key in convert.CAMERA_KEYS:
        with av.open(str(tmp_path / "out" / f"{key}.mp4")) as container:
            stream = container.streams.video[0]
            assert float(stream.average_rate) == pytest.approx(30.0)
            decoded = [_decode(frame.to_ndarray(format="rgb24")) for frame in container.decode(stream)]
        assert decoded == list(np.round(state[:, 0] / _JOINT_STEP).astype(int) % 256)
