import dataclasses
import json
import pathlib
import types

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.data_configs.droid_single as droid_single
import optimist_data.droid_lerobot_dataset as droid


def test_flange_poses_become_grasp_points_gripper_axes_and_open_fractions():
    euler = np.array([0.4, -0.3, 1.2])
    position = np.array([0.5, 0.1, 0.2])
    pose = np.concatenate([position, euler])[None]

    out = droid.flange_poses_to_single_arm(pose, np.array([[0.25]]))[0]

    base_from_flange = Rotation.from_euler("xyz", euler).as_matrix()
    expected_point = position + base_from_flange @ np.asarray(state_action_spaces.DROID_GRASP_POINT_IN_FLANGE)
    np.testing.assert_allclose(out[:3], expected_point, atol=1e-6)
    expected_axes = base_from_flange @ np.asarray(state_action_spaces.DROID_GRIPPER_AXES_IN_FLANGE)
    np.testing.assert_allclose(Rotation.from_quat(out[3:7]).as_matrix(), expected_axes, atol=1e-6)
    np.testing.assert_allclose(out[7], 0.75, atol=1e-6)
    # The copy stores the gripper position as a scalar per row.
    np.testing.assert_array_equal(droid.flange_poses_to_single_arm(pose, np.array([0.25]))[0], out)


def test_batched_flange_conversion_preserves_each_trajectory_and_frame():
    poses = np.arange(36, dtype=np.float64).reshape(2, 3, 6) / 20
    openings = np.arange(6, dtype=np.float64).reshape(2, 3) / 10
    expected = np.stack([droid.flange_poses_to_single_arm(poses[i], openings[i]) for i in range(2)])
    np.testing.assert_allclose(droid.flange_poses_to_single_arm(poses, openings), expected, atol=1e-6)


def test_gripper_axes_are_right_handed_with_approach_along_flange_z():
    axes = np.asarray(state_action_spaces.DROID_GRIPPER_AXES_IN_FLANGE)
    np.testing.assert_allclose(axes @ axes.T, np.eye(3))
    assert np.isclose(np.linalg.det(axes), 1.0)
    np.testing.assert_array_equal(axes[:, 0], [0.0, 0.0, 1.0])


def _write_trimming(meta: pathlib.Path, excluded=None, keep_ranges=None) -> None:
    """The copy's excluded-episode list and keep ranges (`keep_ranges`: episode index -> (first row, end row))."""
    droid._keep_ranges.cache_clear()
    (meta / droid.EXCLUDED_EPISODES_FILE).write_text(json.dumps({"rule": "test", "episodes": excluded or {}}))
    keep_ranges = keep_ranges or {}
    pd.DataFrame(
        {
            "episode_index": list(keep_ranges),
            "keep_first_row": [first for first, _ in keep_ranges.values()],
            "keep_end_row": [end for _, end in keep_ranges.values()],
        },
        dtype=np.int64,
    ).to_parquet(meta / droid.KEEP_RANGES_FILE)


def _write_copy(
    root: pathlib.Path, flags: np.ndarray, rate_bins: list[float], starts: list[int], excluded=None, keep_ranges=None
) -> None:
    meta = root / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    np.save(meta / droid.ROW_STEP_TIMES_FILE, np.arange(len(flags), dtype=np.float64) / 14.2)
    np.save(meta / droid.ROW_FLAGS_FILE, flags)
    _write_trimming(meta, excluded, keep_ranges)
    pd.DataFrame(
        {"episode_index": range(len(starts)), "dataset_from_index": starts, droid.RATE_BIN_COLUMN: rate_bins}
    ).to_parquet(meta / "episodes" / "chunk-000" / "file-000.parquet")


def test_discovery_splits_placed_episodes_by_rate_bin(tmp_path):
    droid._row_arrays.cache_clear()
    flags = np.zeros(40, dtype=np.uint8)
    flags[20:30] = 0b100
    _write_copy(tmp_path, flags, rate_bins=[14.1, 14.2, 14.2, 14.1], starts=[0, 10, 20, 30])

    specs = droid.discover_droid_specs(str(tmp_path))

    by_rate = {spec.row_rate_hz: spec.keep_episode_indices for spec in specs}
    assert by_rate == {14.1: (0, 3), 14.2: (1,)}
    assert all(spec.root == str(tmp_path) for spec in specs)


def test_start_frames_whose_window_spans_a_flagged_row_are_dropped(tmp_path):
    droid._row_arrays.cache_clear()
    flags = np.zeros(30, dtype=np.uint8)
    flags[12] = 0b001
    _write_copy(tmp_path, flags, rate_bins=[14.2], starts=[0])
    # Built without `__init__`, which would open the dataset; the window spans rows -1 .. +4 around each start.
    loader = object.__new__(droid.DroidLeRobotDataset)
    loader._dataset_fps = [1.0]
    loader._action_window_offsets = lambda fps: [-1.0, 0.0, 1.0, 2.0]
    loader._state_window_offsets = lambda fps: [-1.0, 0.0, 1.0, 2.0, 3.0]
    loader._image_view_offsets = lambda fps: [0.0, 4.0]
    spec = types.SimpleNamespace(name="droid_14.2hz", root=str(tmp_path))
    handle = types.SimpleNamespace(hf_dataset=np.zeros(30), episode_data_index={"from": [0], "to": [30]})

    keep = loader._filter_global_index(handle, spec, 0)

    # Row 12's flag marks the step from row 11; windows [s - 1, s + 4] contain both rows for s in 8..12.
    assert np.flatnonzero(~keep).tolist() == [8, 9, 10, 11, 12]


def test_flagged_rows_of_the_next_episode_do_not_drop_starts_whose_window_clamps_before_them(tmp_path):
    droid._row_arrays.cache_clear()
    flags = np.zeros(30, dtype=np.uint8)
    flags[20:30] = 0b100
    _write_copy(tmp_path, flags, rate_bins=[14.2, 14.2], starts=[0, 20])
    loader = object.__new__(droid.DroidLeRobotDataset)
    loader._dataset_fps = [1.0]
    loader._action_window_offsets = lambda fps: [0.0, 1.0, 2.0]
    loader._state_window_offsets = lambda fps: []
    loader._image_view_offsets = lambda fps: [-1.0, 0.0]
    spec = types.SimpleNamespace(name="droid_14.2hz", root=str(tmp_path))
    handle = types.SimpleNamespace(hf_dataset=np.zeros(30), episode_data_index={"from": [0, 20], "to": [20, 30]})

    keep = loader._filter_global_index(handle, spec, 0)

    # The first episode's last starts read rows clamped to row 19, so the unplaced episode after it drops none of
    # them; every start of the unplaced episode spans one of its own flagged rows.
    assert np.flatnonzero(~keep).tolist() == list(range(20, 30))


# =============================================================================
# Timing through the loader, on a synthetic copy with uneven row times
# =============================================================================
# Rows are stamped at 15 fps but recorded at ~14.2 Hz with uneven steps and one recording pause. Every video frame
# encodes its row's recorded time, the flange moves linearly and turns at a steady rate about the base z axis (which
# linear interpolation and slerp reproduce exactly), and the gripper closes at a known time.

_STAMPED_FPS = 15
_RATE_HZ = 14.2
_EPISODE_LENGTHS = (64, 70)
_PAUSE_ROW = 40  # in the second episode, the row after a 0.4 s recording pause
_FRAME_HEIGHT, _FRAME_WIDTH = 32, 96
_TIME_UNIT_S = 0.002
_GRIPPER_CLOSE_S = 2.0
_COMMAND_LEAD_S = 0.1
_ACTION_FPS = 30.0
_CHUNK_STEPS = 30
_HISTORY_STEPS = 6
_VIEW_OFFSETS = tuple(index * 3 / 32 for index in range(-8, 17))


def _episode_row_times(length: int, *, pause: bool) -> np.ndarray:
    steps = (1.0 + 0.2 * np.sin(1.7 * np.arange(1, length))) / _RATE_HZ
    if pause:
        steps[_PAUSE_ROW - 1] = 0.4
    return np.concatenate([[0.0], np.cumsum(steps)])


def _flange(times: np.ndarray) -> np.ndarray:
    """Flange position and extrinsic "xyz" Euler angles: pointing down, moving linearly, turning about base z."""
    times = np.asarray(times, dtype=np.float64)
    return np.stack(
        [0.4 + 0.1 * times, -0.05 * times, 0.3 + 0.02 * times, np.full_like(times, np.pi), 0 * times, 0.3 * times],
        axis=-1,
    )


def _gripper(times: np.ndarray) -> np.ndarray:
    """Robotiq position (1 closed)."""
    return (np.asarray(times) >= _GRIPPER_CLOSE_S).astype(np.float64)


def _time_digits(time_s: float) -> list[int]:
    units = round(time_s / _TIME_UNIT_S)
    assert 0 <= units < 16**3
    return [(units // 16**place) % 16 for place in (2, 1, 0)]


def _write_video(path: pathlib.Path, frame_times: np.ndarray) -> None:
    """Gray frames in three vertical stripes, each a base-16 digit of the frame's time, lossless H.264."""
    import fractions

    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fractions.Fraction(_STAMPED_FPS, 1))
    stream.width, stream.height, stream.pix_fmt = _FRAME_WIDTH, _FRAME_HEIGHT, "yuv420p"
    stream.time_base = stream.codec_context.time_base = fractions.Fraction(1, _STAMPED_FPS)
    stream.options = {"crf": "0", "preset": "medium"}
    stream.gop_size = 4
    stripe_width = _FRAME_WIDTH // 3
    for index, time_s in enumerate(frame_times):
        gray = np.zeros((_FRAME_HEIGHT, _FRAME_WIDTH, 3), dtype=np.uint8)
        for place, digit in enumerate(_time_digits(time_s)):
            gray[:, place * stripe_width : (place + 1) * stripe_width] = 8 + 16 * digit
        frame = av.VideoFrame.from_ndarray(gray, format="rgb24")
        frame.pts = index
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _write_synthetic_copy(root: pathlib.Path, *, video_shift_rows: int = 0) -> np.ndarray:
    """A two-episode `droid_single`-shaped LeRobot v3.0 copy; returns every row's recorded time. With
    `video_shift_rows`, each video frame shows the recorded time of the row that many rows later (clamped)."""
    row_times = [_episode_row_times(length, pause=index == 1) for index, length in enumerate(_EPISODE_LENGTHS)]
    starts = np.concatenate([[0], np.cumsum(_EPISODE_LENGTHS)[:-1]])
    all_times = np.concatenate(row_times)
    flags = np.zeros(len(all_times), dtype=np.uint8)
    flags[starts[1] + _PAUSE_ROW] = 0b001
    frame_times = np.concatenate(
        [times[np.minimum(np.arange(len(times)) + video_shift_rows, len(times) - 1)] for times in row_times]
    )
    cameras = ("head", "wrist")
    rows = []
    for episode, (start, times) in enumerate(zip(starts, row_times, strict=True)):
        for frame_index, time_s in enumerate(times):
            rows.append(
                {
                    "observation.state.cartesian_position": _flange(time_s).astype(np.float32),
                    "observation.state.gripper_position": np.float32(_gripper(time_s)),
                    "action.cartesian_position": _flange(time_s + _COMMAND_LEAD_S).astype(np.float32),
                    "action.gripper_position": np.float32(_gripper(time_s + _COMMAND_LEAD_S)),
                    "timestamp": np.float32(frame_index / _STAMPED_FPS),
                    "frame_index": frame_index,
                    "episode_index": episode,
                    "index": int(start) + frame_index,
                    "task_index": 0,
                }
            )
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    for camera in cameras:
        _write_video(root / "videos" / f"observation.images.{camera}" / "chunk-000" / "file-000.mp4", frame_times)
    meta = root / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    episodes = {
        "episode_index": range(len(_EPISODE_LENGTHS)),
        "length": _EPISODE_LENGTHS,
        "dataset_from_index": starts,
        "dataset_to_index": starts + np.asarray(_EPISODE_LENGTHS),
        "data/chunk_index": [0, 0],
        "data/file_index": [0, 0],
        droid.RATE_BIN_COLUMN: [_RATE_HZ] * len(_EPISODE_LENGTHS),
    }
    for camera in cameras:
        episodes[f"videos/observation.images.{camera}/chunk_index"] = [0, 0]
        episodes[f"videos/observation.images.{camera}/file_index"] = [0, 0]
        episodes[f"videos/observation.images.{camera}/from_timestamp"] = starts / _STAMPED_FPS
    pd.DataFrame(episodes).to_parquet(meta / "episodes" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"task_index": [0]}, index=pd.Index(["pick up the cube"], name="task")).to_parquet(
        meta / "tasks.parquet"
    )
    np.save(meta / droid.ROW_STEP_TIMES_FILE, all_times)
    np.save(meta / droid.ROW_FLAGS_FILE, flags)
    _write_trimming(meta)
    video_info = {
        "dtype": "video",
        "shape": [_FRAME_HEIGHT, _FRAME_WIDTH, 3],
        "names": ["height", "width", "channels"],
        "info": {"video.height": _FRAME_HEIGHT, "video.width": _FRAME_WIDTH, "video.fps": _STAMPED_FPS},
    }
    features = {
        **{f"observation.images.{camera}": video_info for camera in cameras},
        "observation.state.cartesian_position": {"dtype": "float32", "shape": [6], "names": None},
        "observation.state.gripper_position": {"dtype": "float32", "shape": [1], "names": None},
        "action.cartesian_position": {"dtype": "float32", "shape": [6], "names": None},
        "action.gripper_position": {"dtype": "float32", "shape": [1], "names": None},
        **{
            name: {"dtype": dtype, "shape": [1], "names": None}
            for name, dtype in (
                ("timestamp", "float32"),
                ("frame_index", "int64"),
                ("episode_index", "int64"),
                ("index", "int64"),
                ("task_index", "int64"),
            )
        },
    }
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "robot_type": "panda",
                "total_episodes": len(_EPISODE_LENGTHS),
                "total_frames": len(all_times),
                "total_tasks": 1,
                "chunks_size": 1000,
                "fps": _STAMPED_FPS,
                "splits": {"train": f"0:{len(_EPISODE_LENGTHS)}"},
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": features,
            }
        )
    )
    return all_times


def _synthetic_loader(root: pathlib.Path, *, row_rate_hz: float | None = None) -> droid.DroidLeRobotDataset:
    droid._row_arrays.cache_clear()
    specs = droid.discover_droid_specs(str(root))
    if row_rate_hz is not None:
        specs = tuple(dataclasses.replace(spec, row_rate_hz=row_rate_hz) for spec in specs)
    view = image_view_config.ImageViewConfig(
        output_key="observation_video",
        camera_layout=droid_single.CAMERA_LAYOUT,
        composite_height=_FRAME_HEIGHT,
        composite_width=3 * _FRAME_WIDTH,
        offsets=_VIEW_OFFSETS,
        normalize_to="unit",
        tile_layout="row",
    )
    return droid.DroidLeRobotDataset(
        specs,
        action_chunk_size=_CHUNK_STEPS,
        image_views=(view,),
        unified_action_space_mapping=state_action_spaces.SINGLE_ARM_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D,
        unified_state_mapping=state_action_spaces.SINGLE_ARM_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D,
        achieved_actions=True,
        commanded_action_groups=("right_gripper",),
        action_history_steps=_HISTORY_STEPS,
        action_fps=_ACTION_FPS,
        compute_mc_returns=False,
    )


def _decoded_times(video: np.ndarray, tile: int) -> np.ndarray:
    """The recorded time each frame of one composite tile shows; `video` is [3, frames, height, width] in [0, 1]."""
    stripe_width = _FRAME_WIDTH // 3
    centers = [tile * _FRAME_WIDTH + place * stripe_width + stripe_width // 2 for place in range(3)]
    gray = video[0][:, _FRAME_HEIGHT // 2, centers] * 255.0
    digits = np.clip(np.round((gray - 8.0) / 16.0), 0, 15)
    return (digits @ np.array([16.0**2, 16.0, 1.0])) * _TIME_UNIT_S


def _timing_errors(loader: droid.DroidLeRobotDataset, row_times: np.ndarray) -> dict[str, float]:
    """The largest error of each kind over every sample: the current frame and state against their row, each video
    frame against the row the copy's rate names and against its target time, and each achieved arm step and commanded
    gripper step against the trajectory."""
    episode_starts = np.concatenate([[0], np.cumsum(_EPISODE_LENGTHS)[:-1]])
    errors = dict.fromkeys(
        ("current_frame", "current_state", "video_row", "video_target", "arm_step", "gripper_step"), 0.0
    )
    for sample_index in range(len(loader)):
        ds_idx, row = (int(value) for value in loader.global_index[sample_index])
        frame = loader.assemble_frame_at(ds_idx, row, trajectory_mode=True)
        episode = int(np.searchsorted(episode_starts, row, side="right") - 1)
        start = episode_starts[episode]
        episode_times = row_times[start : start + _EPISODE_LENGTHS[episode]]
        now = row_times[row] - row_times[start]

        frame_times = _decoded_times(frame["observation_video"], tile=2)
        target_times = np.clip(now + np.asarray(_VIEW_OFFSETS), 0.0, episode_times[-1] - episode_times[0])
        current = _VIEW_OFFSETS.index(0.0)
        errors["current_frame"] = max(errors["current_frame"], abs(frame_times[current] - now))
        errors["video_target"] = max(errors["video_target"], float(np.max(np.abs(frame_times - target_times))))
        # The loader snaps each offset up to whole rows at the copy's rate (`_snap_offsets_to_fps`); the gather clamps
        # rows to the episode.
        grid_rows = row + np.ceil(np.asarray(_VIEW_OFFSETS) * _RATE_HZ - 1e-6).astype(int)
        grid_rows = np.clip(grid_rows, start, start + _EPISODE_LENGTHS[episode] - 1)
        errors["video_row"] = max(
            errors["video_row"], float(np.max(np.abs(frame_times - (row_times[grid_rows] - row_times[start]))))
        )
        np.testing.assert_array_equal(frame_times, _decoded_times(frame["observation_video"], tile=0))

        state = frame["observation"]["state"]
        expected_state = droid.flange_poses_to_single_arm(_flange(now)[None], _gripper(now)[None])[0]
        errors["current_state"] = max(errors["current_state"], float(np.max(np.abs(state[3:6] - expected_state[:3]))))

        # Achieved arm step j is the grasp point reached at step j + 1; the commanded gripper of step j is the last
        # recorded command at or before it. Steps past the episode's last row repeat it.
        step_times = np.minimum(now + (np.arange(_CHUNK_STEPS) + 1) / _ACTION_FPS, episode_times[-1] - episode_times[0])
        expected_arm = droid.flange_poses_to_single_arm(_flange(step_times), _gripper(step_times)[:, None])
        errors["arm_step"] = max(
            errors["arm_step"], float(np.max(np.abs(frame["actions"][:, 3:6] - expected_arm[:, :3])))
        )
        command_times = now + np.arange(_CHUNK_STEPS) / _ACTION_FPS
        relative_times = episode_times - episode_times[0]
        last_rows = np.searchsorted(relative_times, command_times + 1e-9, side="right") - 1
        expected_open = 1.0 - _gripper(relative_times[last_rows] + _COMMAND_LEAD_S)
        errors["gripper_step"] = max(
            errors["gripper_step"], float(np.max(np.abs(frame["actions"][:, 19] - expected_open)))
        )
    return errors


@pytest.fixture(scope="module")
def synthetic_copy(tmp_path_factory) -> tuple[pathlib.Path, np.ndarray]:
    root = tmp_path_factory.mktemp("droid_single")
    return root, _write_synthetic_copy(root)


def test_samples_start_on_real_rows_and_frames_and_steps_land_on_their_times(synthetic_copy):
    root, row_times = synthetic_copy
    loader = _synthetic_loader(root)

    errors = _timing_errors(loader, row_times)

    assert errors["current_frame"] < _TIME_UNIT_S
    assert errors["current_state"] < 1e-5
    assert errors["video_row"] < _TIME_UNIT_S
    # Snapping up to whole rows makes a frame up to one row period late, and the rows' unevenness adds to that.
    assert errors["video_target"] < 1.5 / _RATE_HZ
    assert errors["arm_step"] < 1e-5
    assert errors["gripper_step"] == 0.0


def test_no_start_spans_the_recording_pause(synthetic_copy):
    root, _ = synthetic_copy
    loader = _synthetic_loader(root)

    pause_row = _EPISODE_LENGTHS[0] + _PAUSE_ROW
    starts = loader.global_index[:, 1]
    first_offset = min(_VIEW_OFFSETS[0], -(_HISTORY_STEPS + 1) / _ACTION_FPS)
    last_offset = max(_VIEW_OFFSETS[-1], (_CHUNK_STEPS + 1) / _ACTION_FPS)
    window_first_rows = starts + np.ceil(first_offset * _RATE_HZ - 1e-6)
    window_last_rows = starts + np.ceil(last_offset * _RATE_HZ - 1e-6)
    assert not np.any((window_first_rows < pause_row) & (pause_row <= window_last_rows))
    assert len(starts) > 0


def test_a_video_shifted_by_one_row_fails_the_timing_check(tmp_path):
    row_times = _write_synthetic_copy(tmp_path, video_shift_rows=1)

    errors = _timing_errors(_synthetic_loader(tmp_path), row_times)

    assert errors["current_frame"] > 0.5 / _RATE_HZ


def test_reading_the_rows_at_their_stamped_rate_fails_the_timing_check(synthetic_copy):
    root, row_times = synthetic_copy

    errors = _timing_errors(_synthetic_loader(root, row_rate_hz=_STAMPED_FPS), row_times)

    assert errors["video_row"] > 0.5 / _RATE_HZ


def test_discovery_leaves_out_excluded_episodes(tmp_path):
    droid._row_arrays.cache_clear()
    _write_copy(tmp_path, np.zeros(30, dtype=np.uint8), [14.2] * 3, [0, 10, 20], excluded={"1": "short"})

    (spec,) = droid.discover_droid_specs(str(tmp_path))

    assert spec.keep_episode_indices == (0, 2)


def test_start_frames_outside_the_keep_range_are_dropped(tmp_path):
    droid._row_arrays.cache_clear()
    _write_copy(tmp_path, np.zeros(30, dtype=np.uint8), [14.2] * 3, [0, 10, 20], keep_ranges={0: (2, 8), 2: (5, 5)})
    loader = object.__new__(droid.DroidLeRobotDataset)
    loader._dataset_fps = [1.0]
    loader._action_window_offsets = lambda fps: [0.0]
    loader._state_window_offsets = lambda fps: [0.0]
    loader._image_view_offsets = lambda fps: [0.0]
    spec = types.SimpleNamespace(name="droid_14.2hz", root=str(tmp_path))
    handle = types.SimpleNamespace(
        hf_dataset=np.zeros(30), episode_data_index={"from": np.array([0, 10, 20]), "to": np.array([10, 20, 30])}
    )

    keep = loader._filter_global_index(handle, spec, 0)

    # Episode 0 keeps rows 2..7, episode 1 has no range and keeps all, episode 2's empty range drops it.
    assert np.flatnonzero(keep).tolist() == [2, 3, 4, 5, 6, 7, *range(10, 20)]


def test_instruction_variants_leave_out_no_action_and_fragments():
    task = "Put the cup in the sink | No action | Pu | move the cup into the sink"

    assert droid.usable_instructions(task) == ["Put the cup in the sink", "move the cup into the sink"]
    assert droid.usable_instructions("No action | No action | No action") == []


def test_a_sample_draws_one_variant_and_keeps_it_for_every_latent():
    loader = object.__new__(droid.DroidLeRobotDataset)
    frame = {"task": "Put the cup in the sink | move the cup into the sink | place the cup inside the sink"}

    first = loader._resolve_prompt(frame, 0)

    assert first in droid.usable_instructions(frame["task"])
    assert all(loader._resolve_prompt(frame, 0) == first for _ in range(5))
    assert loader._resolve_prompt({"task": ""}, 0) == ""


def test_trajectory_mode_pins_every_sample_to_the_first_variant(monkeypatch):
    monkeypatch.setattr(
        droid.lerobot_rl_dataset.BaseLeRobotRlDataset,
        "_assemble_frame",
        lambda self, lerobot_frame, ds_idx, local_idx, *, trajectory_mode=False: {
            "prompt": self._resolve_prompt(lerobot_frame, ds_idx)
        },
    )
    loader = object.__new__(droid.DroidLeRobotDataset)
    task = "No action | move the cup into the sink | place the cup inside the sink"

    prompts = {loader._assemble_frame({"task": task}, 0, 0, trajectory_mode=True)["prompt"] for _ in range(20)}

    assert prompts == {"move the cup into the sink"}
