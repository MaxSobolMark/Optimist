"""Exercise the ABC worker and publication boundary with synthetic inputs."""

import functools
import io
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import convert_abc_to_lerobot_tpu_stream as _abc


class _Blob:
    def __init__(self, bucket, name):
        self.bucket = bucket
        self.name = name

    @property
    def size(self):
        return len(self.bucket.objects[self.name])

    def exists(self):
        return self.name in self.bucket.objects

    def download_as_bytes(self):
        return self.bucket.objects[self.name]

    def open(self, mode, **kwargs):
        assert mode == "rb"
        return io.BytesIO(self.download_as_bytes())

    def upload_from_string(self, text, *, if_generation_match, **kwargs):
        assert if_generation_match == 0
        assert not self.exists()
        if self.name == self.bucket.fail_at:
            raise OSError("interrupted upload")
        self.bucket.objects[self.name] = text.encode()

    def upload_from_filename(self, name, *, if_generation_match, **kwargs):
        assert if_generation_match == 0
        assert not self.exists()
        self.bucket.objects[self.name] = Path(name).read_bytes()


class _Bucket:
    def __init__(self):
        self.objects = {}
        self.fail_at = None

    def blob(self, name):
        return _Blob(self, name)

    def list_blobs(self, *, prefix, **kwargs):
        return [self.blob(name) for name in reversed(self.objects) if name.startswith(prefix)]


_META = "abc/meta/"
_INDEX = [
    {"episode_index": i, "split": "train", "task": folder, "uuid": str(i), "mcap_path": str(i)}
    for i, folder in enumerate(("a", "a", "b", "c"))
]


@pytest.fixture
def bucket(monkeypatch, tmp_path):
    monkeypatch.setattr(_abc, "DST_PREFIX", "abc")
    monkeypatch.setattr(_abc, "SHM_ROOT", tmp_path)
    monkeypatch.setattr(_abc, "EMIT_COMPOSITE", True)
    monkeypatch.setattr(_abc, "EMIT_PER_CAMERA", False)
    monkeypatch.setattr(_abc, "OVERWRITE", False)
    monkeypatch.setattr(_abc, "NUM_SHARDS", 1)
    monkeypatch.setattr(_abc, "NUM_WORKERS", 1)
    monkeypatch.setenv("WORKER_INDEX", "0")
    monkeypatch.delenv("LIMIT", raising=False)
    monkeypatch.delenv("SHARD_OFFSET", raising=False)
    store = _Bucket()
    store.objects[_META + "episode_index.json"] = json.dumps(_INDEX).encode()
    return store


def _stage(bucket, i, **updates):
    paths = _abc._gcs_paths(i)
    row = {
        "episode_index": i,
        "split": "train",
        "uuid": str(i),
        "task": ("Zip", "Zip", "Open", "Close")[i],
        "task_index": (0, 0, 1, 2)[i],
        "length": 2,
        "stats": {},
    }
    row.update(updates)
    bucket.objects[paths["sidecar"]] = json.dumps(row).encode()
    bucket.objects[paths["video"]] = b"video"


def _proprio():
    arrays = {"timestamps": np.array([0, 1], dtype=np.float32)}
    for name in ("state", "action", "ee_pose_state", "ee_pose_action", "velocity", "torque"):
        arrays[name] = np.zeros((2, 32 if "pose" in name else 14), dtype=np.float32)
    return arrays


def _write_parquet(bucket, tmp_path, i, **updates):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / f"{i}.parquet"
    _abc.write_parquet(_proprio(), i, (0, 0, 1, 2)[i], path)
    if updates:
        table = pq.read_table(path)
        for name, values in updates.items():
            if values is None:
                table = table.drop([name])
            else:
                table = table.set_column(table.schema.get_field_index(name), name, pa.array(values))
        pq.write_table(table, path)
    bucket.objects[_abc._gcs_paths(i)["parquet"]] = path.read_bytes()


@pytest.mark.parametrize("mode", ["worker", "local"])
def test_failed_conversion_leaves_other_scratch_untouched(bucket, tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    previous = tmp_path / ("ep_000000" if mode == "worker" else "abc_local_out/work")
    previous.mkdir(parents=True)
    preserved = previous / "other-run"
    preserved.write_text("in progress")
    source = tmp_path / "input.mcap"
    source.write_bytes(b"source")
    monkeypatch.setattr(_abc, "_hf_download_bytes", lambda _: source.read_bytes())
    monkeypatch.setattr(_abc, "parse_episode_mcap", lambda _: {})
    work_dirs = []

    def fail_wrap(_, work):
        work_dirs.append(work)
        (work / "partial").write_bytes(b"partial")
        raise RuntimeError("decode interrupted")

    monkeypatch.setattr(_abc, "wrap_cameras", fail_wrap)
    run = (
        functools.partial(_abc.process_episode, bucket, _INDEX[0], 0, published=None)
        if mode == "worker"
        else functools.partial(_abc._local_convert, source)
    )
    with pytest.raises(RuntimeError, match="decode interrupted"):
        run()
    assert preserved.read_text() == "in progress"
    assert not work_dirs[0].exists()


def test_worker_finishes_other_episodes_then_fails_with_original_task_ids(bucket, monkeypatch):
    calls = []

    def convert(_, ep, task_index, *, published):
        calls.append((ep["episode_index"], task_index))
        if ep["episode_index"] == 0:
            raise ValueError("bad MCAP")
        return "ok"

    monkeypatch.setattr(_abc, "process_episode", convert)
    with pytest.raises(RuntimeError, match="1 episodes failed"):
        _abc._run_worker(bucket, frozenset({2}))
    assert calls == [(0, 0), (1, 0), (3, 2)]


def test_missing_or_extra_sidecars_block_publication(bucket):
    _stage(bucket, 0)
    with pytest.raises(ValueError, match="3 missing"):
        _abc.finalize(bucket)
    with pytest.raises(ValueError, match="1 unexpected"):
        _abc.finalize(bucket, frozenset({0, 1, 2}))
    with pytest.raises(ValueError, match="unknown excluded"):
        _abc.finalize(bucket, frozenset({4}))
    assert _META + "info.json" not in bucket.objects


@pytest.mark.parametrize(
    "update",
    [
        {"episode_index": 0},
        {"uuid": "0"},
        {"split": "val"},
        {"task_index": 1},
        {"task_index": False},
        {"task": "  "},
        {"length": 0},
        {"task": "Other instruction"},
    ],
)
def test_bad_sidecar_prevents_any_publication(bucket, update, monkeypatch):
    _stage(bucket, 0)
    _stage(bucket, 1, **update)
    monkeypatch.setattr(_abc, "_validate_parquet", lambda *_: None)
    before = bucket.objects.copy()
    with pytest.raises(ValueError, match=r"sidecar|blank task|conflicting instructions"):
        _abc.finalize(bucket, frozenset({2, 3}))
    assert bucket.objects == before


def test_distinct_task_ids_cannot_share_an_instruction(bucket, monkeypatch):
    _stage(bucket, 0)
    _stage(bucket, 3, task="Zip")
    monkeypatch.setattr(_abc, "_validate_parquet", lambda *_: None)
    with pytest.raises(ValueError, match="duplicate instruction"):
        _abc.finalize(bucket, frozenset({1, 2}))


def test_all_advertised_cameras_required(bucket, monkeypatch):
    _stage(bucket, 0)
    monkeypatch.setattr(_abc, "EMIT_PER_CAMERA", True)
    with pytest.raises(ValueError, match="missing or empty video"):
        _abc.finalize(bucket, frozenset({1, 2, 3}))


@pytest.mark.parametrize(
    "updates",
    [
        {"episode_index": [0, 1]},
        {"task_index": [0, 2]},
        {"frame_index": [0, 0]},
        {"index": [1, 0]},
        {"task_index": [0, None]},
        {"observation.state": None},
        {"action": None},
        {"observation.ee_pose": None},
        {"observation.torque": [[0.0], [0.0]]},
        {"timestamp": [0.0, 1.0]},
    ],
)
def test_parquet_disagreement_blocks_publication(bucket, tmp_path, updates):
    _stage(bucket, 0)
    _write_parquet(bucket, tmp_path, 0, **updates)
    with pytest.raises(ValueError, match="invalid parquet"):
        _abc.finalize(bucket, frozenset({1, 2, 3}))
    assert _META + "info.json" not in bucket.objects


def test_publication_retry_preserves_sparse_indices_and_worker_order(bucket, tmp_path):
    for i in (0, 3):
        _stage(bucket, i)
        _write_parquet(bucket, tmp_path, i)
    excluded = frozenset({1, 2})
    bucket.fail_at = _META + "tasks.jsonl"
    with pytest.raises(OSError, match="interrupted upload"):
        _abc.finalize(bucket, excluded)
    assert _META + "episodes.jsonl" in bucket.objects
    assert _META + "info.json" not in bucket.objects
    bucket.fail_at = None
    _abc.finalize(bucket, excluded)
    _abc.finalize(bucket, excluded)
    tasks = [json.loads(line) for line in bucket.objects[_META + "tasks.jsonl"].splitlines()]
    assert tasks == [{"task_index": 0, "task": "Zip"}, {"task_index": 2, "task": "Close"}]
    assert [json.loads(line)["episode_index"] for line in bucket.objects[_META + "episodes.jsonl"].splitlines()] == [
        0,
        3,
    ]
    assert json.loads(bucket.objects[_META + "info.json"])["total_frames"] == 4
    _stage(bucket, 3, task="Revised")
    with pytest.raises(ValueError, match="different metadata"):
        _abc.finalize(bucket, excluded)


def test_repair_requires_identical_surviving_half(bucket, monkeypatch):
    pytest.importorskip("pyarrow.parquet")
    paths = _abc._gcs_paths(0)
    bucket.objects[paths["video"]] = b"video"
    monkeypatch.setattr(_abc, "_hf_download_bytes", lambda _: b"mcap")
    monkeypatch.setattr(_abc, "parse_episode_mcap", lambda _: {"instruction": "Zip", "calibration": {}})
    monkeypatch.setattr(_abc, "wrap_cameras", lambda *_: ([], 2))
    monkeypatch.setattr(_abc, "build_per_camera", lambda *_: {})
    arrays = _proprio()
    monkeypatch.setattr(_abc, "assemble_proprio", lambda *_: arrays)
    _abc.process_episode(bucket, _INDEX[0], 0, published=None)
    sidecar = bucket.objects.pop(paths["sidecar"])
    arrays["state"][0, 0] = 1
    with pytest.raises(ValueError, match="existing parquet differs"):
        _abc.process_episode(bucket, _INDEX[0], 0, published=None)
    assert paths["sidecar"] not in bucket.objects
    arrays["state"][0, 0] = 0
    _abc.process_episode(bucket, _INDEX[0], 0, published=None)
    assert bucket.objects[paths["sidecar"]] == sidecar
    del bucket.objects[paths["parquet"]]
    arrays["action"][0, 0] = 2
    with pytest.raises(ValueError, match="existing sidecar differs"):
        _abc.process_episode(bucket, _INDEX[0], 0, published=None)
    assert paths["parquet"] not in bucket.objects


def test_missing_required_proprio_is_not_silently_zero_filled():
    parsed = {"top_topic": "top", "cameras": {"top": [(0, b"frame")]}, "positions": {_abc.ARM_STATE["left"]: []}}
    with pytest.raises(ValueError, match="no position samples"):
        _abc.assemble_proprio(parsed, 1)


def test_overwrite_cannot_replace_existing_artifacts(bucket, monkeypatch):
    _stage(bucket, 0)
    before = bucket.objects.copy()
    monkeypatch.setattr(_abc, "OVERWRITE", True)
    with pytest.raises(ValueError, match="OVERWRITE"):
        _abc._run_worker(bucket, frozenset({1, 2, 3}))
    assert bucket.objects == before


def test_published_video_backfill_respects_exclusions_and_verifies_retained_rows(bucket, tmp_path, monkeypatch):
    _stage(bucket, 0)
    _write_parquet(bucket, tmp_path, 0)
    paths = _abc._gcs_paths(0)
    excluded = frozenset({1, 2, 3})
    _abc.finalize(bucket, excluded)
    del bucket.objects[paths["video"]]
    before = bucket.objects.copy()
    monkeypatch.setattr(_abc, "_hf_download_bytes", lambda _: b"mcap")
    monkeypatch.setattr(_abc, "parse_episode_mcap", lambda _: {"instruction": "Zip"})
    monkeypatch.setattr(_abc, "wrap_cameras", lambda *_: ([], 2))
    monkeypatch.setattr(_abc, "build_per_camera", lambda *_: {})

    def composite(_, length, work):
        path = work / "clip.mp4"
        path.write_bytes(b"video")
        return path, length

    monkeypatch.setattr(_abc, "build_composite", composite)
    with pytest.raises(ValueError, match="selection differs"):
        _abc._run_worker(bucket, frozenset({2, 3}))
    with pytest.raises(ValueError, match="disagrees with selection"):
        _abc._run_worker(bucket, frozenset({0, 2, 3}))
    assert bucket.objects == before
    for name in ("parquet", "sidecar"):
        del bucket.objects[paths[name]]
        with pytest.raises(RuntimeError, match="episodes failed"):
            _abc._run_worker(bucket, excluded)
        assert paths[name] not in bucket.objects
        bucket.objects[paths[name]] = before[paths[name]]
    _write_parquet(bucket, tmp_path, 0, task_index=[1, 1])
    with pytest.raises(RuntimeError, match="episodes failed"):
        _abc._run_worker(bucket, excluded)
    assert paths["video"] not in bucket.objects
    bucket.objects[paths["parquet"]] = before[paths["parquet"]]
    _abc._run_worker(bucket, excluded)
    assert bucket.objects == before | {paths["video"]: b"video"}


def test_camera_timing_rejects_stalled_wrist_before_any_upload(bucket, monkeypatch):
    before = bucket.objects.copy()
    cameras = {
        "top": [(0, b""), (200_000_001, b"")],
        _abc.LEFT_WRIST_TOPIC: [(0, b""), (100_000_000, b"")],
        _abc.RIGHT_WRIST_TOPIC: [(0, b""), (200_000_001, b"")],
    }
    monkeypatch.setattr(_abc, "_hf_download_bytes", lambda _: b"")
    monkeypatch.setattr(_abc, "parse_episode_mcap", lambda _: {"top_topic": "top", "cameras": cameras})
    with pytest.raises(ValueError, match=r"left-wrist-camera exceeds 100 ms at row 1"):
        _abc.process_episode(bucket, _INDEX[0], 0, published=None)
    assert bucket.objects == before


def test_wrist_alignment_at_limit_and_nearest_tie(tmp_path, monkeypatch):
    cameras = {
        "top": [(0, b""), (100_000_000, b"")],
        _abc.LEFT_WRIST_TOPIC: [(0, b""), (200_000_000, b"")],
        _abc.RIGHT_WRIST_TOPIC: [(0, b""), (100_000_000, b"")],
    }
    selected = []
    monkeypatch.setattr(_abc, "_wrap_stream", lambda *_: None)

    def align(path, indices, count):
        selected.append((path.name, indices.tolist(), count))
        return path

    monkeypatch.setattr(_abc, "_align_wrist", align)
    _abc.wrap_cameras({"top_topic": "top", "cameras": cameras, "cam_format": {}}, tmp_path)
    assert selected == [("cam1.mp4", [0, 0], 2)]


def _wrist_timing_fixture(times_ms, levels):
    import av

    with io.BytesIO() as buf, av.open(buf, "w", format="h264") as container:
        stream = container.add_stream("libx264", rate=30, options={"preset": "ultrafast", "crf": "0"})
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        packets = []
        for level in levels:
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), level, dtype=np.uint8), format="rgb24")
            packets.extend(stream.encode(frame))
        packets.extend(stream.encode())
        return [(time_ms * 1_000_000, bytes(packet)) for time_ms, packet in zip(times_ms, packets, strict=True)]


def test_video_layouts_match_top_camera_times_even_with_equal_frame_counts(tmp_path):
    import av

    cameras = {
        "top": _wrist_timing_fixture([0, 33, 66, 99], [60, 80, 100, 120]),
        _abc.LEFT_WRIST_TOPIC: _wrist_timing_fixture([0, 12, 35, 100], [30, 70, 150, 220]),
        _abc.RIGHT_WRIST_TOPIC: _wrist_timing_fixture([0, 36, 51, 65, 101], [220, 170, 145, 100, 30]),
    }
    wrapped, length = _abc.wrap_cameras({"top_topic": "top", "cameras": cameras, "cam_format": {}}, tmp_path)
    assert length == 4
    video, _ = _abc.build_composite(wrapped, length, tmp_path)
    separate = _abc.build_per_camera(wrapped, length, tmp_path, _abc.CAMERA_KEYS)

    def intensities(path, y, x):
        with av.open(str(path)) as reader:
            return [int(frame.to_ndarray(format="rgb24")[y, x, 0]) for frame in reader.decode(video=0)]

    for name, expected, y, x in (
        ("top", [60, 80, 100, 120], 100, 200),
        ("left", [30, 150, 150, 220], 330, 140),
        ("right", [220, 170, 100, 30], 330, 400),
    ):
        np.testing.assert_allclose(intensities(separate[name], 0, 0), expected, atol=6)
        np.testing.assert_allclose(intensities(video, y, x), expected, atol=6)
