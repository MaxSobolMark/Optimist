"""Tests for the WorldEngine converter's data-file routing, frame selection, subtask runs and video re-encoding.

The re-encoding fixture is a 60 fps lossless H.264 video whose frame `g` is a solid gray of value `4 * g`, so every
kept frame identifies its source frame through its brightness even after the lossy x264 re-encode.
"""

import io
import pathlib

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from . import convert_worldengine_to_lerobot as convert

_HEIGHT, _WIDTH = 32, 48
_GRAY_STEP = 4


def _frames_table(commander_states: list[str]) -> pa.Table:
    return pa.table(
        {
            "frame_index": np.arange(len(commander_states), dtype=np.int64),
            "observation.commander_state": commander_states,
        }
    )


def _write_gray_ramp_video(path, num_frames: int) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=convert.SOURCE_FPS, options={"qp": "0"})
        stream.width, stream.height, stream.pix_fmt = _WIDTH, _HEIGHT, "yuv420p"
        stream.codec_context.gop_size = 10
        for frame_index in range(num_frames):
            gray = np.full((_HEIGHT, _WIDTH, 3), _GRAY_STEP * frame_index, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(gray, format="rgb24")
            frame.pts = frame_index
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def _decoded_grays_and_times(path) -> tuple[np.ndarray, np.ndarray]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        time_base = stream.time_base
        frames = list(container.decode(stream))
    grays = np.array([frame.to_ndarray(format="gray").mean() for frame in frames])
    times = np.array([float(frame.pts * time_base) for frame in frames])
    return grays, times


def test_the_reset_tail_is_dropped_and_the_demonstration_is_halved():
    frames = _frames_table(["RECORD"] * 7 + ["RESTORE"] * 3)
    kept, num_demonstration_frames = convert._kept_source_frames(frames, "task", 0)
    np.testing.assert_array_equal(kept, [0, 2, 4, 6])
    assert num_demonstration_frames == 7


def test_a_teleop_episode_without_a_reset_keeps_every_second_frame():
    kept, num_demonstration_frames = convert._kept_source_frames(_frames_table(["teleop"] * 6), "task", 0)
    np.testing.assert_array_equal(kept, [0, 2, 4])
    assert num_demonstration_frames == 6


def test_a_reset_inside_the_demonstration_raises():
    with pytest.raises(ValueError, match="contiguous tail"):
        convert._kept_source_frames(_frames_table(["RECORD", "RESTORE", "RECORD", "RESTORE"]), "task", 0)


def test_an_unknown_commander_state_raises():
    with pytest.raises(ValueError, match="unknown commander states"):
        convert._kept_source_frames(_frames_table(["RECORD", "PAUSE"]), "task", 0)


@pytest.mark.parametrize("episode_start_frame", [0, 20])
def test_reencoding_keeps_exactly_the_selected_source_frames_at_30_fps(tmp_path, episode_start_frame):
    # A packed source file holds earlier episodes before this one, which starts at `episode_start_frame`.
    num_episode_frames = 30
    source = tmp_path / "source.mp4"
    _write_gray_ramp_video(source, episode_start_frame + num_episode_frames + 6)
    kept = np.arange(0, 25, convert.FRAME_STRIDE)
    output = tmp_path / "out" / "camera.mp4"

    convert._reencode_camera(source, episode_start_frame / convert.SOURCE_FPS, num_episode_frames, kept, output)

    grays, times = _decoded_grays_and_times(output)
    np.testing.assert_allclose(grays, _GRAY_STEP * (episode_start_frame + kept), atol=1.5)
    np.testing.assert_allclose(times, np.arange(len(kept)) / convert.TARGET_FPS, atol=1e-6)


def test_reencoding_raises_when_the_source_video_is_short(tmp_path):
    source = tmp_path / "source.mp4"
    _write_gray_ramp_video(source, 10)
    with pytest.raises(ValueError, match="wrote 5 frames, expected 6"):
        convert._reencode_camera(source, 0.0, 12, np.arange(0, 12, 2), tmp_path / "camera.mp4")


def _data_file(episode_lengths: dict[int, int]) -> bytes:
    episode_index = np.concatenate([np.full(length, episode) for episode, length in episode_lengths.items()])
    buffer = io.BytesIO()
    pq.write_table(pa.table({"episode_index": episode_index.astype(np.int64)}), buffer)
    return buffer.getvalue()


def _source_task(root: pathlib.Path, files: dict[int, dict[int, int]]) -> convert.Source:
    """A local release holding one task, `task`, whose data files hold the given {episode: length} each."""
    chunk = root / "task" / "data" / "chunk-000"
    chunk.mkdir(parents=True)
    for file, lengths in files.items():
        (chunk / f"file-{file:03d}.parquet").write_bytes(_data_file(lengths))
    (root / "README.md").write_text("not a task")
    return convert.Source.open(str(root))


def _episode_table(lengths: list[int], file_indices: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "episode_index": np.arange(len(lengths)),
            "length": lengths,
            "data/chunk_index": 0,
            "data/file_index": file_indices,
        }
    )


def test_data_files_are_located_from_their_footers_not_from_the_episode_table(tmp_path):
    source = _source_task(tmp_path, {0: {0: 5, 1: 3}, 1: {2: 4}, 2: {3: 6}})
    episodes = _episode_table([5, 3, 4, 6], file_indices=[48, 49, 50, 51])

    located = convert._locate_data_files(source, "task", episodes)

    np.testing.assert_array_equal(located["data/file_index"], [0, 0, 1, 2])
    np.testing.assert_array_equal(located["data/chunk_index"], [0, 0, 0, 0])


def test_an_episode_in_no_data_file_raises(tmp_path):
    source = _source_task(tmp_path, {0: {0: 5}, 1: {1: 3}})
    with pytest.raises(ValueError, match="in no data file"):
        convert._locate_data_files(source, "task", _episode_table([5, 3, 4], file_indices=[0, 1, 2]))


def test_a_data_file_whose_rows_disagree_with_the_episode_lengths_raises(tmp_path):
    source = _source_task(tmp_path, {0: {0: 5}, 1: {1: 3}})
    with pytest.raises(ValueError, match="3 rows, its episodes' lengths sum to 4"):
        convert._locate_data_files(source, "task", _episode_table([5, 4], file_indices=[0, 1]))


def test_the_source_lists_task_directories_and_reads_file_tails(tmp_path):
    source = _source_task(tmp_path, {0: {0: 5}})
    assert source.list_tasks() == ["task"]
    assert source.list_files("task/data", ".parquet") == ["task/data/chunk-000/file-000.parquet"]
    data = (tmp_path / "task/data/chunk-000/file-000.parquet").read_bytes()
    assert source.read_tail("task/data/chunk-000/file-000.parquet", 8) == data[-8:]
    assert source.read_tail("task/data/chunk-000/file-000.parquet", len(data) + 100) == data


def test_subtask_runs_tile_the_kept_frames():
    subtasks = ["", "grasp", "grasp", "grasp", "place", "place", ""]
    runs = convert._subtask_runs(subtasks, np.array([0, 2, 4, 6]))
    assert runs == [[0, 1, ""], [1, 2, "grasp"], [2, 3, "place"], [3, 4, ""]]


def test_a_null_subtask_raises():
    with pytest.raises(ValueError, match="null subtask"):
        convert._subtask_runs(["grasp", None], np.array([0, 1]))
