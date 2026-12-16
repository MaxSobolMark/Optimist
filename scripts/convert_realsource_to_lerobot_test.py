import argparse
import concurrent.futures
import io
import json
import pathlib

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from . import convert_realsource_to_lerobot as convert_realsource

_SIZE = 32


def _write_video(path: pathlib.Path, recording: int, frames: int) -> None:
    """Frame i is a flat image whose top half encodes the recording and bottom half the frame index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=convert_realsource.FPS)
        stream.width = stream.height = _SIZE
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0"}
        for index in range(frames):
            image = np.zeros((_SIZE, _SIZE, 3), dtype=np.uint8)
            image[: _SIZE // 2] = 20 * recording + 10
            image[_SIZE // 2 :] = 4 * index
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _decode(path: pathlib.Path) -> list[tuple[int, int]]:
    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    return [(round((f[: _SIZE // 2].mean() - 10) / 20), round(f[_SIZE // 2 :].mean() / 4)) for f in frames]


def _write_parquet(path: pathlib.Path, recording: int, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = np.zeros((rows, 71), dtype=np.float32)
    state[:, 0] = recording
    state[:, 1] = np.arange(rows)
    table = pa.table(
        {
            "observation.state": pa.array(list(state), type=pa.list_(pa.float32())),
            "action": pa.array(list(np.zeros((rows, 17), dtype=np.float32)), type=pa.list_(pa.float32())),
            "timestamp": pa.array(np.arange(rows) / convert_realsource.FPS, type=pa.float32()),
            "frame_index": pa.array(np.arange(rows, dtype=np.int64)),
            "episode_index": pa.array(np.full(rows, 99, dtype=np.int64)),
            "index": pa.array(np.arange(rows, dtype=np.int64)),
            "task_index": pa.array(np.zeros(rows, dtype=np.int64)),
        }
    )
    pq.write_table(table, path)


def _write_task(
    root: pathlib.Path,
    folder: str,
    *,
    lengths: list[int],
    data_numbers: list[int],
    data_recordings: list[int],
    missing_videos: tuple[int, ...] = (),
    video_extra_frames: dict[int, int] | None = None,
) -> None:
    """A task folder whose index episode k (recording k, `lengths[k]` rows) has its videos under number k and its data
    file under `data_numbers[k]`, holding recording `data_recordings[k]`."""
    task = root / folder
    (task / "meta").mkdir(parents=True)
    features = {"observation.state": {"dtype": "float32", "shape": [71]}, "action": {"dtype": "float32", "shape": [17]}}
    (task / "meta" / "info.json").write_text(json.dumps({"fps": 30, "features": features}))
    index_lines, annotations, calibration = [], [], {}
    for k, length in enumerate(lengths):
        videos = {
            f"observation.images.{camera}": f"videos/chunk-000/observation.images.{camera}/episode_{k:06d}.mp4"
            for camera in convert_realsource.SOURCE_CAMERAS
        }
        index_lines.append(json.dumps({"episode_index": k, "length": length, "tasks": [folder], "videos": videos}))
        annotations.append(
            json.dumps(
                {
                    "episode_index": k,
                    "total_frames": length,
                    "success_rating": 5,
                    "quality_assessments": {},
                    "task_steps": [{"step_name": f"step {k}"}],
                }
            )
        )
        calibration[f"episode_{k:06d}"] = {"camera": k}
        if k not in missing_videos:
            for video in videos.values():
                _write_video(task / video, k, length + (video_extra_frames or {}).get(k, 0))
        rows = lengths[data_recordings[k]]
        _write_parquet(task / f"data/chunk-000/episode_{data_numbers[k]:06d}.parquet", data_recordings[k], rows)
    (task / "meta" / "episodes.jsonl").write_text("\n".join(index_lines) + "\n")
    (task / "meta" / "sub_tasks.jsonl").write_text("\n".join(annotations) + "\n")
    (task / "meta" / "camera.json").write_text(json.dumps(calibration))


def _run(source: pathlib.Path, output: pathlib.Path, monkeypatch) -> None:
    monkeypatch.setenv("WORKER_INDEX", "0")
    # The arm mask needs the RS-02 model (a gated download); these synthetic episodes have no arms in view.
    monkeypatch.setattr(convert_realsource, "arm_mask", lambda state_row, calibration, shape: np.zeros(shape, np.uint8))
    # The head-motion pool forks, and a forked child can deadlock when the test process already runs JAX's threads.
    # Threads are safe here: the stubbed arm mask holds no MuJoCo state for them to share.
    monkeypatch.setattr(
        convert_realsource.concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor
    )
    convert_realsource.plan(argparse.Namespace(source_root=str(source), output_root=str(output)))
    convert_realsource.convert(argparse.Namespace(output_root=str(output), num_shards=1, num_workers=2))
    convert_realsource.measure_head_motion(argparse.Namespace(output_root=str(output), num_shards=1, num_workers=1))
    convert_realsource.finalize(argparse.Namespace(output_root=str(output)))


def test_episodes_pair_with_the_data_file_at_their_position_across_a_numbering_gap(tmp_path, monkeypatch):
    # Data files skip number 1, so index episode k's data file is number k + 1 from episode 1 on.
    _write_task(tmp_path / "src", "Toys", lengths=[5, 7, 6], data_numbers=[0, 2, 3], data_recordings=[0, 1, 2])
    _run(tmp_path / "src", tmp_path / "out", monkeypatch)

    dataset = tmp_path / "out" / "RealSource_Toys"
    for position, length in enumerate([5, 7, 6]):
        state = np.stack(
            pq.read_table(dataset / f"data/chunk-000/episode_{position:06d}.parquet")["observation.state"].to_numpy(
                zero_copy_only=False
            )
        )
        assert state[:, 0].tolist() == [position] * length
        for key in convert_realsource.CAMERA_KEYS:
            video = dataset / f"videos/chunk-000/observation.images.{key}/episode_{position:06d}.mp4"
            assert _decode(video) == [(position, row) for row in range(length)]
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()]
    assert [episode["source"]["data_file"] for episode in episodes] == [
        f"data/chunk-000/episode_{number:06d}.parquet" for number in (0, 2, 3)
    ]
    assert [episode["task_steps"][0]["step_name"] for episode in episodes] == ["step 0", "step 1", "step 2"]
    info = json.loads((dataset / "meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"]) == (3, 18)


def test_an_episode_without_a_video_is_skipped_and_the_rest_renumbered(tmp_path, monkeypatch):
    _write_task(
        tmp_path / "src",
        "Mail",
        lengths=[5, 7, 6],
        data_numbers=[0, 1, 2],
        data_recordings=[0, 1, 2],
        missing_videos=(1,),
    )
    _run(tmp_path / "src", tmp_path / "out", monkeypatch)

    dataset = tmp_path / "out" / "RealSource_Mail"
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()]
    assert [(episode["episode_index"], episode["source"]["index"]) for episode in episodes] == [(0, 0), (1, 2)]
    assert episodes[1]["camera_calibration"] == {"camera": 2}
    assert _decode(dataset / "videos/chunk-000/observation.images.cam_high_rgb/episode_000001.mp4")[0] == (2, 0)
    manifest = [json.loads(line) for line in (tmp_path / "out/manifest.jsonl").read_text().splitlines()]
    assert [entry["reason"] for entry in manifest if not entry["kept"]] == [
        "no video file ['videos/chunk-000/observation.images.head_camera/episode_000001.mp4', "
        "'videos/chunk-000/observation.images.left_hand_camera/episode_000001.mp4', "
        "'videos/chunk-000/observation.images.right_hand_camera/episode_000001.mp4']"
    ]


def test_a_data_file_of_another_recording_is_refused(tmp_path, monkeypatch):
    # Pairing by number here would give episode 1 the data of recording 2, whose length differs.
    _write_task(tmp_path / "src", "Swapped", lengths=[5, 7, 6], data_numbers=[0, 1, 2], data_recordings=[0, 2, 1])
    with pytest.raises(ValueError, match="rows, the index says"):
        _run(tmp_path / "src", tmp_path / "out", monkeypatch)


def test_a_video_one_frame_longer_than_its_data_is_refused(tmp_path, monkeypatch):
    _write_task(
        tmp_path / "src",
        "Shifted",
        lengths=[5, 7],
        data_numbers=[0, 1],
        data_recordings=[0, 1],
        video_extra_frames={1: 1},
    )
    with pytest.raises(ValueError, match="has 8 frames for 7 rows"):
        _run(tmp_path / "src", tmp_path / "out", monkeypatch)


def test_finalize_refuses_while_a_planned_episode_is_unconverted(tmp_path, monkeypatch):
    _write_task(tmp_path / "src", "Partial", lengths=[5, 7], data_numbers=[0, 1], data_recordings=[0, 1])
    monkeypatch.setenv("WORKER_INDEX", "0")
    output = tmp_path / "out"
    convert_realsource.plan(argparse.Namespace(source_root=str(tmp_path / "src"), output_root=str(output)))
    convert_realsource.convert(argparse.Namespace(output_root=str(output), num_shards=2, num_workers=1))
    with pytest.raises(RuntimeError, match="1 planned episodes were not converted"):
        convert_realsource.finalize(argparse.Namespace(output_root=str(output)))


def test_nested_task_folders_take_their_inner_name(tmp_path):
    _write_task(tmp_path / "src", "Long_Term/Fold_clothes", lengths=[5], data_numbers=[0], data_recordings=[0])
    _write_task(tmp_path / "src", "Cups", lengths=[5], data_numbers=[0], data_recordings=[0])
    folders = convert_realsource.task_folders(convert_realsource.epath.Path(tmp_path / "src"))
    assert folders == ["Cups", "Long_Term/Fold_clothes"]
    assert [convert_realsource.dataset_name(folder) for folder in folders] == [
        "RealSource_Cups",
        "RealSource_Fold_clothes",
    ]


def _textured_video(frames: int, motion_per_frame, *, moving_patch: bool = False) -> bytes:
    """A 640x360 random texture warped by `motion_per_frame(index)` (a [3, 3] affine matrix) at every frame; with
    `moving_patch`, a separate texture slides across the right half of the image while the background stays put."""
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280)).astype(np.uint8), (7, 7), 2.0)
    patch = cv2.GaussianBlur(rng.integers(0, 255, (360, 900)).astype(np.uint8), (7, 7), 2.0)
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=convert_realsource.FPS)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.options = {"crf": "10"}
        for index in range(frames):
            matrix = np.float32(motion_per_frame(index)) @ np.float32([[1, 0, 320], [0, 1, 180], [0, 0, 1]])
            image = cv2.warpAffine(texture, matrix[:2], (640, 360), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            if moving_patch:
                image[:, 320:] = patch[:, 4 * index : 4 * index + 320]
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.stack([image] * 3, axis=-1), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def _translation(x_per_frame: float):
    return lambda index: [[1, 0, -x_per_frame * index], [0, 1, 0], [0, 0, 1]]


def _rotation_about_center(degrees_per_frame: float):
    def matrix(index):
        to_center = np.array([[1, 0, 320], [0, 1, 180], [0, 0, 1]])
        angle = np.radians(degrees_per_frame * index)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        return (to_center @ rotation @ np.linalg.inv(to_center)).tolist()

    return matrix


def _corner_range(path: np.ndarray) -> float:
    return float((np.nanmax(path, axis=0) - np.nanmin(path, axis=0)).max())


def test_head_camera_path_follows_translation_of_the_whole_image():
    path = convert_realsource.head_camera_path(_textured_video(31, _translation(2.0)), 31)
    assert path.shape == (31, 8)
    # Content moving 2 pixels right per frame has moved 60 pixels by frame 30; the path is in the video's own pixels.
    np.testing.assert_allclose(path[30, 0::2], 60.0, atol=3.0)
    np.testing.assert_allclose(path[30, 1::2], 0.0, atol=1.5)


def test_head_camera_path_adds_up_motion_too_slow_to_see_between_two_measurements():
    # 0.15 px per frame is 0.225 scaled pixels between measurements, under the still threshold at every step.
    path = convert_realsource.head_camera_path(_textured_video(181, _translation(0.15)), 181)
    assert _corner_range(path) > 20.0


def test_head_camera_path_sees_rotation_about_the_image_center():
    path = convert_realsource.head_camera_path(_textured_video(181, _rotation_about_center(0.025)), 181)
    assert _corner_range(path) > 16.0


def test_head_camera_path_stays_put_when_only_an_object_moves():
    still = convert_realsource.head_camera_path(_textured_video(121, _translation(0.0), moving_patch=True), 121)
    assert _corner_range(still) < 2.0


def test_reconverting_an_episode_invalidates_its_head_camera_motion(tmp_path, monkeypatch):
    _write_task(tmp_path / "src", "Cups", lengths=[5, 7], data_numbers=[0, 1], data_recordings=[0, 1])
    output = tmp_path / "out"
    _run(tmp_path / "src", output, monkeypatch)
    convert_realsource.convert(argparse.Namespace(output_root=str(output), num_shards=1, num_workers=1))
    with pytest.raises(RuntimeError, match="lack the head-camera motion"):
        convert_realsource.finalize(argparse.Namespace(output_root=str(output)))
