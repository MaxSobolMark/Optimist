import io
import json
import pathlib

from etils import epath
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import pytest

from . import convert_hy_embodied_to_lerobot as convert

TABLE = "table_000"


def _frame_value(camera: int, index: int) -> int:
    """A brightness that differs a lot between neighbouring frames, so a shifted video is easy to tell."""
    return 20 + (index * 37 + camera * 61) % 200


def _jpeg(value: int) -> bytes:
    frame = np.full((convert.HEIGHT, convert.WIDTH, 3), value, dtype=np.uint8)
    frame[: convert.HEIGHT // 2, : convert.WIDTH // 2] = 255 - value
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _source(source_episode_index: int, rows: int, *, truncate: tuple[int, int] | None = None) -> convert.SourceEpisode:
    images = {}
    for camera, column in enumerate(convert.CAMERAS):
        images[column] = [_jpeg(_frame_value(camera, index)) for index in range(rows)]
    if truncate is not None:
        camera, index = truncate
        column = list(convert.CAMERAS)[camera]
        images[column][index] = images[column][index][: len(images[column][index]) // 3]
    state = np.tile(np.arange(16, dtype=np.float32), (rows, 1)) + np.arange(rows, dtype=np.float32)[:, None]
    return convert.SourceEpisode(
        scalars={
            "episode_index": np.full(rows, source_episode_index, dtype=np.int32),
            "frame_index": np.arange(rows, dtype=np.int32),
            "timestamp": (np.arange(rows) / convert.FPS).astype(np.float32),
            "task_index": np.array([992] + [303] * (rows - 1), dtype=np.int32),
            "observation_state": state,
            "action": state[:, [7, 15]],
        },
        images=images,
    )


def _decoded_values(path: pathlib.Path) -> list[float]:
    import av

    with av.open(str(path)) as container:
        return [float(frame.to_ndarray(format="rgb24")[-1, -1].mean()) for frame in container.decode(video=0)]


def test_each_video_frame_shows_its_own_row_and_the_rows_keep_the_release_values(tmp_path):
    rows = 24
    episode = {"position": 3, "source_episode_index": 41, "row_start": 0, "length": rows}
    source = _source(41, rows)
    assert convert.convert_episode(epath.Path(tmp_path), TABLE, episode, lambda _: source, frame_offset=100)
    for camera, key in enumerate(convert.CAMERAS.values()):
        video = tmp_path / TABLE / "videos" / "chunk-000" / f"observation.images.{key}" / "episode_000003.mp4"
        values = _decoded_values(video)
        assert len(values) == rows
        np.testing.assert_allclose(values, [_frame_value(camera, index) for index in range(rows)], atol=4)
    data = pq.read_table(tmp_path / TABLE / "data" / "chunk-000" / "episode_000003.parquet").to_pydict()
    np.testing.assert_array_equal(np.array(data["observation.state"]), source.scalars["observation_state"])
    assert data["episode_index"] == [3] * rows
    assert data["index"] == list(range(100, 100 + rows))
    assert data["task_index"] == [992] + [303] * (rows - 1)
    sidecar = json.loads((tmp_path / "_conversion" / "episodes" / TABLE / "episode_000003.json").read_text())
    assert sidecar["source_episode_index"] == 41
    assert sidecar["task_indices"] == [303, 992]


def test_a_converted_episode_is_not_converted_again(tmp_path):
    episode = {"position": 0, "source_episode_index": 5, "row_start": 0, "length": 8}
    assert convert.convert_episode(epath.Path(tmp_path), TABLE, episode, lambda _: _source(5, 8), frame_offset=0)

    def fail(_):
        raise AssertionError("fetched again")

    assert not convert.convert_episode(epath.Path(tmp_path), TABLE, episode, fail, frame_offset=0)


def test_an_unreadable_jpeg_shows_the_previous_frame_and_is_marked(tmp_path):
    rows = 12
    episode = {"position": 0, "source_episode_index": 7, "row_start": 0, "length": rows}
    convert.convert_episode(
        epath.Path(tmp_path), TABLE, episode, lambda _: _source(7, rows, truncate=(1, 5)), frame_offset=0
    )
    data = pq.read_table(tmp_path / TABLE / "data" / "chunk-000" / "episode_000000.parquet").to_pydict()
    unreadable = np.array(data["observation.unreadable_frame"])
    assert unreadable[:, 1].tolist() == [index == 5 for index in range(rows)]
    assert not unreadable[:, [0, 2]].any()
    video = tmp_path / TABLE / "videos" / "chunk-000" / "observation.images.cam_left_wrist" / "episode_000000.mp4"
    values = _decoded_values(video)
    assert abs(values[5] - _frame_value(1, 4)) < 4


def test_a_byte_identical_frame_is_marked_repeated(tmp_path):
    rows = 10
    source = _source(9, rows)
    column = next(iter(convert.CAMERAS))
    source.images[column][6] = source.images[column][5]
    episode = {"position": 0, "source_episode_index": 9, "row_start": 0, "length": rows}
    convert.convert_episode(epath.Path(tmp_path), TABLE, episode, lambda _: source, frame_offset=0)
    data = pq.read_table(tmp_path / TABLE / "data" / "chunk-000" / "episode_000000.parquet").to_pydict()
    repeated = np.array(data["observation.repeated_frame"])
    assert repeated[:, 0].tolist() == [index == 6 for index in range(rows)]


def test_rows_of_another_episode_fail(tmp_path):
    episode = {"position": 0, "source_episode_index": 7, "row_start": 0, "length": 8}
    with pytest.raises(RuntimeError, match="rows of episodes"):
        convert.convert_episode(epath.Path(tmp_path), TABLE, episode, lambda _: _source(8, 8), frame_offset=0)


@pytest.mark.parametrize(
    ("brightness_step", "message"),
    [
        # Neighbouring frames far apart: every shifted frame is far from its source frame.
        (37, "from its source frame"),
        # Neighbouring frames closer than the per-frame tolerance: only the shifted comparison catches it.
        (3, "shifted by -1 frames"),
    ],
)
def test_a_one_frame_shift_in_an_encoded_video_fails_the_check(tmp_path, brightness_step, message):
    rows = 20
    images = [_jpeg(20 + brightness_step * index % 200) for index in range(rows)]
    _, _, _, thumbnails = convert.encode_camera(images, str(tmp_path), "reference")
    shifted = images[1:] + images[-1:]
    video, _, _, _ = convert.encode_camera(shifted, str(tmp_path), "shifted")
    with pytest.raises(RuntimeError, match=message):
        convert.check_video(video, thumbnails, "shifted")


def test_a_lost_frame_fails_the_check(tmp_path):
    rows = 20
    images = [_jpeg(_frame_value(0, index)) for index in range(rows)]
    _, _, _, thumbnails = convert.encode_camera(images, str(tmp_path), "reference")
    video, _, _, _ = convert.encode_camera(images[:5] + images[6:], str(tmp_path), "lost")
    with pytest.raises(RuntimeError, match="19 frames for 20 rows"):
        convert.check_video(video, thumbnails, "lost")


def test_the_plan_numbers_episodes_by_row_order_and_skips_episodes_without_rows():
    episode_index = np.array([2, 2, 2, 5, 5, 9])
    frame_index = np.array([0, 1, 2, 0, 1, 0])
    episodes, skipped = convert.plan_episodes(episode_index, frame_index, {2: 3, 3: 4, 5: 2, 9: 1})
    assert [(e["position"], e["source_episode_index"], e["row_start"], e["length"]) for e in episodes] == [
        (0, 2, 0, 3),
        (1, 5, 3, 2),
        (2, 9, 5, 1),
    ]
    assert [(s["source_episode_index"], s["length"]) for s in skipped] == [(3, 4)]


@pytest.mark.parametrize(
    ("episode_index", "frame_index", "lengths", "message"),
    [
        (np.array([1, 1, 2, 1]), np.array([0, 1, 0, 2]), {1: 3, 2: 1}, "not contiguous"),
        (np.array([1, 1]), np.array([0, 2]), {1: 2}, "does not run"),
        (np.array([1, 1]), np.array([0, 1]), {1: 3}, "metadata 3"),
    ],
)
def test_the_plan_refuses_rows_it_cannot_place(episode_index, frame_index, lengths, message):
    with pytest.raises(ValueError, match=message):
        convert.plan_episodes(episode_index, frame_index, lengths)


def test_finalize_refuses_while_a_planned_episode_is_unconverted(tmp_path):
    root = epath.Path(tmp_path)
    episodes = [{"position": p, "source_episode_index": p, "row_start": 4 * p, "length": 4} for p in range(2)]
    plan_dir = root / "_conversion" / "plan"
    plan_dir.mkdir(parents=True)
    (plan_dir / f"{TABLE}.json").write_text(json.dumps({"table": TABLE, "episodes": episodes, "skipped": []}))
    convert.convert_episode(root, TABLE, episodes[0], lambda _: _source(0, 4), frame_offset=0)
    with pytest.raises(RuntimeError, match="1 planned episodes were not converted"):
        convert.finalize_table(root, TABLE, {303: "a", 992: "b"}, {303: "甲", 992: "乙"})
    convert.convert_episode(root, TABLE, episodes[1], lambda _: _source(1, 4), frame_offset=4)
    lines = convert.finalize_table(root, TABLE, {303: "a", 992: "b"}, {303: "甲", 992: "乙"})
    assert len(lines) == 2
    info = json.loads((root / TABLE / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 8
    tasks = [json.loads(line) for line in (root / TABLE / "meta" / "tasks.jsonl").read_text().splitlines()]
    source_tasks = [
        json.loads(line) for line in (root / TABLE / "meta" / "tasks_source.jsonl").read_text().splitlines()
    ]
    assert tasks == [{"task_index": 303, "task": "a"}, {"task_index": 992, "task": "b"}]
    assert source_tasks == [{"task_index": 303, "task": "甲"}, {"task_index": 992, "task": "乙"}]


def test_finalize_refuses_prompts_that_do_not_cover_every_label(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        convert.finalize_table(epath.Path(tmp_path), TABLE, {303: "a"}, {303: "甲", 992: "乙"})


def _episodes(lengths: list[int]) -> list[dict]:
    return [{"position": position, "length": length} for position, length in enumerate(lengths)]


def test_slots_cover_every_episode_once_and_stop_at_the_row_cap():
    rng = np.random.default_rng(0)
    episodes = {
        "table_000": _episodes(rng.integers(100, 1500, 95).tolist()),
        "table_001": _episodes([9000, 300, 300]),
    }
    all_slots = convert.slots(episodes)
    covered = [(table, p) for table, start, end in all_slots for p in range(start, end)]
    assert covered == [("table_000", p) for p in range(95)] + [("table_001", p) for p in range(3)]
    for table, start, end in all_slots:
        rows = [episode["length"] for episode in episodes[table][start:end]]
        # A slot closes on the episode that reaches the cap, so all but its last episode stay under it.
        assert sum(rows[:-1]) < convert.ROWS_PER_SLOT
    assert ("table_001", 0, 1) in all_slots


def test_machine_shares_are_balanced_cover_every_slot_once_and_start_with_the_longest():
    rng = np.random.default_rng(1)
    episodes = {"table_000": _episodes(rng.integers(100, 3000, 400).tolist())}
    all_slots = convert.slots(episodes)
    shares = convert.machine_slots(episodes, 4)
    assert sorted(index for share in shares for index in share) == list(range(len(all_slots)))
    loads = [sum(convert.slot_rows(episodes, all_slots[i]) for i in share) for share in shares]
    assert max(loads) - min(loads) <= max(convert.slot_rows(episodes, slot) for slot in all_slots)
    for share in shares:
        rows = [convert.slot_rows(episodes, all_slots[i]) for i in share]
        assert rows == sorted(rows, reverse=True)


def test_each_machine_reads_one_table():
    episodes = {"table_000": _episodes([500] * 30), "table_001": _episodes([700] * 20)}
    all_slots = convert.slots(episodes)
    shares = convert.machine_slots(episodes, 4)
    assert [{all_slots[i][0] for i in share} for share in shares] == [
        {"table_000"},
        {"table_000"},
        {"table_001"},
        {"table_001"},
    ]
    with pytest.raises(ValueError, match="do not split evenly"):
        convert.machine_slots(episodes, 3)


def test_fewer_machines_than_tables_take_whole_tables():
    episodes = {f"table_{t:03d}": _episodes([600] * 10) for t in range(4)}
    all_slots = convert.slots(episodes)
    shares = convert.machine_slots(episodes, 2)
    assert [sorted({all_slots[i][0] for i in share}) for share in shares] == [
        ["table_000", "table_001"],
        ["table_002", "table_003"],
    ]
