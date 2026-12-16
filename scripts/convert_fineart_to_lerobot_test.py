"""Tests for the FineART converter on a synthetic release: row rates, video length and timing checks, blank opening
frames, duplicate recordings, restarts and renumbering."""

import argparse
from fractions import Fraction
import io
import json
import pathlib

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from . import convert_fineart_to_lerobot as converter

_SIDE = 64


def _video(frame_values: list[int], *, rate: int = converter.FPS, pixel_aspect: Fraction | None = None) -> bytes:
    """An H.264 video at `rate` fps whose frame k is a flat gray image of brightness `frame_values[k]`."""
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width = stream.height = _SIDE
        stream.pix_fmt = "yuv420p"
        if pixel_aspect is not None:
            stream.codec_context.sample_aspect_ratio = pixel_aspect
        stream.options = {"crf": "0", "g": "1"}
        for value in frame_values:
            frame = av.VideoFrame.from_ndarray(np.full((_SIDE, _SIDE, 3), value, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def _frame_values(data: bytes) -> list[int]:
    with av.open(io.BytesIO(data)) as container:
        return [int(np.round(frame.to_ndarray(format="gray").mean())) for frame in container.decode(video=0)]


def _write_release(root: pathlib.Path, episodes: list[dict]) -> None:
    """A two-episode-per-file v3.0 release; each episode dict gives `rate`, `rows`, `video_frames` and `task`, and
    optionally `video_rate`, `pixel_aspect`, `recording` (episodes with the same one hold the same joint readings) and
    `commanded` (an action that is not the next state).

    Row r of an episode is recorded at r / rate seconds; state[:, 0] holds that time and state[:, 1] the recording.
    Video frame k is a flat gray image of brightness `video_frames[k]`.
    """
    meta_rows, data_tables = [], {}
    offset = 0
    for index, episode in enumerate(episodes):
        rows = episode["rows"]
        times = np.arange(rows) / episode["rate"]
        state = np.zeros((rows, 14), dtype=np.float32)
        state[:, 0] = times
        state[:, 7] = 2 * times
        state[:, 1] = episode.get("recording", index)
        action = np.concatenate([state[1:], state[-1:]])
        if episode.get("commanded"):
            action = action + 0.01
        file_index = index // 2
        language = [
            {
                "role": "assistant",
                "content": "Pick up the cup",
                "style": "subtask",
                "timestamp": 0.5,
                "camera": None,
                "tool_calls": None,
            }
        ]
        table = pa.table(
            {
                "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state.ravel()), 14),
                "action": pa.FixedSizeListArray.from_arrays(pa.array(action.ravel()), 14),
                "language_persistent": pa.array([language] * rows),
                "language_events": pa.array([[]] * rows, type=pa.list_(pa.string())),
                "timestamp": pa.array(times.astype(np.float32)),
                "frame_index": pa.array(np.arange(rows, dtype=np.int64)),
                "episode_index": pa.array(np.full(rows, index, dtype=np.int64)),
                "index": pa.array(offset + np.arange(rows, dtype=np.int64)),
                "task_index": pa.array(np.zeros(rows, dtype=np.int64)),
            }
        )
        data_tables.setdefault(file_index, []).append(table)
        record = {
            "episode_index": index,
            "tasks": [episode["task"]],
            "length": rows,
            "data/chunk_index": 0,
            "data/file_index": file_index,
            **{
                f"stats/observation.state/{name}": getattr(np, name)(state, axis=0).tolist()
                for name in ("min", "max", "mean", "std")
            },
        }
        for key in converter.CAMERA_KEYS:
            video = root / "videos" / f"observation.images.{key}" / "chunk-000" / f"file-{index:03d}.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(
                _video(
                    episode["video_frames"],
                    rate=episode.get("video_rate", converter.FPS),
                    pixel_aspect=episode.get("pixel_aspect"),
                )
            )
            record.update(
                {
                    f"videos/observation.images.{key}/chunk_index": 0,
                    f"videos/observation.images.{key}/file_index": index,
                    f"videos/observation.images.{key}/from_timestamp": 0.0,
                }
            )
        meta_rows.append(record)
        offset += rows
    for file_index, tables in data_tables.items():
        path = root / "data" / "chunk-000" / f"file-{file_index:03d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(tables), path)
    meta = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    meta.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(meta_rows), meta)


def _brightness(frame_index: int) -> int:
    return 10 + 3 * frame_index


def _run(tmp_path: pathlib.Path, episodes: list[dict], monkeypatch) -> pathlib.Path:
    source, output = tmp_path / "source", tmp_path / "output"
    _write_release(source, episodes)
    monkeypatch.setenv("WORKER_INDEX", "0")
    common = {"source_root": str(source), "output_root": str(output)}
    converter.measure(_args(**common, num_shards=1, num_workers=2))
    converter.plan(_args(**common))
    converter.convert(_args(output_root=str(output), num_shards=1, num_workers=2))
    converter.finalize(_args(output_root=str(output)))
    return output


def _args(**values) -> argparse.Namespace:
    return argparse.Namespace(**values)


def _episodes_meta(output: pathlib.Path) -> list[dict]:
    lines = (output / converter.DATASET_NAME / "meta" / "episodes.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_row_stride_reads_the_grid():
    assert converter.row_stride(np.arange(100) / 30) == 1
    assert converter.row_stride(np.arange(300) / 90) == 3
    assert converter.row_stride(np.arange(100) / 50) is None


def test_ninety_hz_rows_keep_the_row_recorded_with_each_frame(tmp_path, monkeypatch):
    frames = 20
    output = _run(
        tmp_path,
        [
            {
                "rate": 30,
                "rows": frames,
                "video_frames": [_brightness(k) for k in range(frames)],
                "task": "Fold towels",
            },
            {
                "rate": 90,
                "rows": 3 * frames - 2,
                "video_frames": [_brightness(k) for k in range(frames)],
                "task": "Fold towels",
            },
        ],
        monkeypatch,
    )
    for position in range(2):
        table = pq.read_table(
            output / converter.DATASET_NAME / "data" / "chunk-000" / f"episode_{position:06d}.parquet"
        )
        state = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False))
        action = np.stack(table.column("action").to_numpy(zero_copy_only=False))
        assert len(state) == frames
        # Row k is the reading taken with video frame k, at k / 30 s.
        np.testing.assert_allclose(state[:, 0], np.arange(frames) / 30, atol=1e-6)
        np.testing.assert_allclose(table.column("timestamp").to_numpy(), np.arange(frames) / 30, atol=1e-6)
        np.testing.assert_array_equal(action[:-1], state[1:])
        for key in converter.CAMERA_KEYS:
            video = output / converter.DATASET_NAME / "videos" / "chunk-000" / f"observation.images.{key}"
            values = _frame_values((video / f"episode_{position:06d}.mp4").read_bytes())
            # Frames are 3 levels apart and YUV rounding moves a level by at most 1.
            np.testing.assert_allclose(values, [_brightness(k) for k in range(frames)], atol=1)
    meta = _episodes_meta(output)
    assert [episode["source"]["rows_per_frame"] for episode in meta] == [1, 3]
    assert meta[0]["subtasks"] == [{"start_s": 0.5, "text": "Pick up the cup"}]


def _manifest(output: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]


def _converted_frames(output: pathlib.Path, position: int, key: str) -> bytes:
    video = output / converter.DATASET_NAME / "videos" / "chunk-000" / f"observation.images.{key}"
    return (video / f"episode_{position:06d}.mp4").read_bytes()


def test_one_trailing_frame_is_cut_and_the_pixel_aspect_kept(tmp_path, monkeypatch):
    frames = 12
    output = _run(
        tmp_path,
        [
            {
                "rate": 30,
                "rows": frames,
                "video_frames": [_brightness(k) for k in range(frames + 1)],
                "pixel_aspect": Fraction(3, 4),
                "task": "Stack cups",
            }
        ],
        monkeypatch,
    )
    (episode,) = _episodes_meta(output)
    assert episode["source"]["video_actions"] == dict.fromkeys(converter.CAMERA_KEYS, "rewrite")
    for key in converter.CAMERA_KEYS:
        data = _converted_frames(output, 0, key)
        np.testing.assert_allclose(_frame_values(data), [_brightness(k) for k in range(frames)], atol=1)
        header = converter.video_header(data)
        assert header["pixel_aspect"] == "3/4"
        assert header["frame_step_s"] == pytest.approx(1 / 30, abs=1e-6)


def test_a_drifting_or_short_video_skips_its_episode(tmp_path, monkeypatch):
    frames = 12
    output = _run(
        tmp_path,
        [
            {"rate": 30, "rows": frames, "video_frames": [_brightness(k) for k in range(frames)], "task": "Stack cups"},
            {
                "rate": 30,
                "rows": frames,
                "video_frames": [_brightness(k) for k in range(frames + 2)],
                "task": "Stack cups",
            },
            {
                "rate": 30,
                "rows": frames,
                "video_frames": [_brightness(k) for k in range(frames - 1)],
                "task": "Stack cups",
            },
        ],
        monkeypatch,
    )
    manifest = _manifest(output)
    assert [entry["kept"] for entry in manifest] == [True, False, False]
    assert "clock drift" in manifest[1]["reason"]
    assert f"{frames - 1} frames for {frames} rows" in manifest[2]["reason"]
    assert _episodes_meta(output)[0]["source"]["video_actions"] == dict.fromkeys(converter.CAMERA_KEYS, "copy")


def test_frames_stamped_at_ninety_fps_are_restamped(tmp_path, monkeypatch):
    frames = 15
    output = _run(
        tmp_path,
        [
            {
                "rate": 30,
                "rows": frames,
                "video_frames": [_brightness(k) for k in range(frames)],
                "video_rate": 90,
                "task": "Coil cords",
            }
        ],
        monkeypatch,
    )
    for key in converter.CAMERA_KEYS:
        data = _converted_frames(output, 0, key)
        assert converter.video_header(data)["frame_step_s"] == pytest.approx(1 / 30, abs=1e-6)
        np.testing.assert_allclose(_frame_values(data), [_brightness(k) for k in range(frames)], atol=1)


def test_a_video_with_one_frame_per_ninety_hz_row_is_skipped(tmp_path, monkeypatch):
    rows = 30
    output = _run(
        tmp_path,
        [
            {"rate": 30, "rows": 10, "video_frames": [_brightness(k) for k in range(10)], "task": "Wrap mug"},
            {"rate": 90, "rows": rows, "video_frames": [_brightness(k) for k in range(rows)], "task": "Wrap mug"},
        ],
        monkeypatch,
    )
    manifest = _manifest(output)
    assert [entry["kept"] for entry in manifest] == [True, False]
    assert "one frame per 90 Hz row" in manifest[1]["reason"]


def test_timestamps_off_both_grids_are_skipped(tmp_path, monkeypatch):
    output = _run(
        tmp_path,
        [
            {"rate": 30, "rows": 10, "video_frames": [_brightness(k) for k in range(10)], "task": "Coil cords"},
            {"rate": 50, "rows": 10, "video_frames": [_brightness(k) for k in range(10)], "task": "Coil cords"},
        ],
        monkeypatch,
    )
    manifest = _manifest(output)
    assert [entry["kept"] for entry in manifest] == [True, False]
    assert "grid" in manifest[1]["reason"]


def test_plan_refuses_an_unmeasured_data_file(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "output"
    _write_release(
        source,
        [{"rate": 30, "rows": 5, "video_frames": [_brightness(k) for k in range(5)], "task": "Sort caps"}] * 3,
    )
    monkeypatch.setenv("WORKER_INDEX", "0")
    # Two shards, only the first measured: the second data file is missing.
    converter.measure(_args(source_root=str(source), output_root=str(output), num_shards=2, num_workers=1))
    with pytest.raises(RuntimeError, match="was not measured"):
        converter.plan(_args(source_root=str(source), output_root=str(output)))


def test_finalize_refuses_a_partial_conversion(tmp_path, monkeypatch):
    output = _run(
        tmp_path,
        [{"rate": 30, "rows": 5, "video_frames": [_brightness(k) for k in range(5)], "task": "Sort caps"}] * 2,
        monkeypatch,
    )
    (output / "_conversion" / "episodes" / "episode_000001.json").unlink()
    with pytest.raises(RuntimeError, match="not converted"):
        converter.finalize(_args(output_root=str(output)))


def test_blank_first_frames_are_recorded_and_too_many_skip_the_episode(tmp_path, monkeypatch):
    frames = 30
    blank_limit = converter.MAX_LEADING_BLANK_FRAMES
    output = _run(
        tmp_path,
        [
            {"rate": 30, "rows": frames, "video_frames": [0] + [_brightness(k) for k in range(1, frames)], "task": "A"},
            {
                "rate": 30,
                "rows": frames,
                "video_frames": [0] * (blank_limit + 1) + [_brightness(k) for k in range(blank_limit + 1, frames)],
                "task": "A",
            },
        ],
        monkeypatch,
    )
    assert [episode["first_clear_frame"] for episode in _episodes_meta(output)] == [1]
    assert "blank frames at the start" in _manifest(output)[1]["reason"]


def test_copies_of_a_recording_point_at_the_first_and_flag_disagreeing_titles(tmp_path, monkeypatch):
    frames = [_brightness(k) for k in range(8)]
    output = _run(
        tmp_path,
        [
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Fold towel", "recording": 0},
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Fold towel", "recording": 1},
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Fold towel", "recording": 0},
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Fold towel", "recording": 3},
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Sort clothes", "recording": 3},
        ],
        monkeypatch,
    )
    meta = _episodes_meta(output)
    assert [episode["duplicate_of"] for episode in meta] == [None, None, 0, 3, 3]
    assert [episode["duplicate_titles_disagree"] for episode in meta] == [False, False, False, True, True]


def test_an_action_that_is_not_the_next_state_skips_its_episode(tmp_path, monkeypatch):
    frames = [_brightness(k) for k in range(8)]
    output = _run(
        tmp_path,
        [
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Fold towel"},
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Fold towel", "commanded": True},
        ],
        monkeypatch,
    )
    assert "action is not the next row's state" in _manifest(output)[1]["reason"]


def _state_column(output: pathlib.Path, position: int) -> np.ndarray:
    path = output / converter.DATASET_NAME / "data" / "chunk-000" / f"episode_{position:06d}.parquet"
    return np.stack(pq.read_table(path).column("observation.state").to_numpy(zero_copy_only=False))


def test_a_restart_under_a_new_plan_rewrites_episodes_the_old_plan_wrote(tmp_path, monkeypatch):
    frames = [_brightness(k) for k in range(8)]
    output = _run(
        tmp_path,
        [
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Fold towel", "recording": 5},
            {"rate": 30, "rows": 8, "video_frames": frames, "task": "Fold towel", "recording": 6},
        ],
        monkeypatch,
    )
    plan_path = output / "_conversion" / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan["episodes"] = plan["episodes"][::-1]
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(RuntimeError, match="written for another plan or source"):
        converter.finalize(_args(output_root=str(output)))
    converter.convert(_args(output_root=str(output), num_shards=1, num_workers=1))
    converter.finalize(_args(output_root=str(output)))
    # The positions now hold the sources in reverse; joint 1 reads each source's recording number.
    np.testing.assert_allclose(_state_column(output, 0)[:, 1], 6.0)
    np.testing.assert_allclose(_state_column(output, 1)[:, 1], 5.0)


def test_every_converted_episode_shows_its_own_source_video_after_renumbering(tmp_path, monkeypatch):
    frames = 10
    # Each source video encodes its episode (base brightness) and frame (step); source 1 drifts and is skipped, so
    # source 2 becomes episode 1 and must keep its own video and rows.
    sources = [
        {
            "rate": 30,
            "rows": frames,
            "video_frames": [base + 3 * k for k in range(frames + extra)],
            "task": "Sort caps",
            "recording": base,
        }
        for base, extra in ((20, 0), (90, 2), (160, 1))
    ]
    output = _run(tmp_path, sources, monkeypatch)
    assert [entry["kept"] for entry in _manifest(output)] == [True, False, True]
    for position, base in ((0, 20), (1, 160)):
        np.testing.assert_allclose(_state_column(output, position)[:, 1], base)
        for key in converter.CAMERA_KEYS:
            values = _frame_values(_converted_frames(output, position, key))
            np.testing.assert_allclose(values, [base + 3 * k for k in range(frames)], atol=1)
