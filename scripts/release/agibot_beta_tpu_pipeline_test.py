"""Offline publication and recovery tests for the AgiBot conversion driver."""

import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    # The standalone conversion driver imports its sibling converter by name.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    driver = importlib.import_module("scripts.agibot_beta_tpu_pipeline")
    monkeypatch.setattr(driver, "logging", SimpleNamespace(basicConfig=lambda **kwargs: None, INFO=20))
    monkeypatch.setattr(
        driver, "subprocess", SimpleNamespace(run=Mock(side_effect=AssertionError("unexpected command")))
    )
    monkeypatch.setattr(driver, "Path", lambda name: tmp_path / "shm" if name == "/dev/shm" else Path(name))
    (tmp_path / "shm").mkdir()
    monkeypatch.setattr(driver, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agibot_beta_tpu_pipeline.py",
            "--task-id",
            "task_12",
            "--shard-only",
            "--repo-suffix",
            "_s00",
            "--keep-camera-videos",
            "--gcs-3cam-root",
            "gs://bucket/data",
            "--gcs-stream-tmp-root",
            "gs://bucket/data",
            "--work-dir",
            str(tmp_path / "work"),
        ],
    )
    metadata = tmp_path / "task_12.json"
    metadata.write_text("[]")
    monkeypatch.setattr(driver, "hf_hub_download", lambda *args, **kwargs: str(metadata))
    monkeypatch.setitem(
        sys.modules, "agibot_utils.agibot_utils", SimpleNamespace(get_task_info=lambda path: [{"episode_id": 12}])
    )
    monkeypatch.setattr(driver, "_fetch_proprio", Mock(side_effect=AssertionError("unexpected download")))
    return driver


_MARKER = "data/_published/task_12_s00"
_INFO = "data/task_12_s00/meta/info.json"
_VIDEO = "data/task_12_s00/videos/observation.images.head/chunk-000/file-000.mp4"
_FIRST = "agibot_beta_task_12_p00"
_SECOND = "agibot_beta_task_12_p01"


class _Storage:
    def __init__(self):
        self.objects = set()
        self.noncurrent = set()
        self.transfers = []
        self.fail_destination = None
        self.drop = None

    def run(self, command, *, check, **kwargs):
        assert command[:2] == ["gcloud", "storage"]
        if command[2:4] == ["objects", "list"]:
            assert command[4].startswith("gs://bucket/")
            prefix = command[4].removeprefix("gs://bucket/").rstrip("*")
            rows = [{"name": name} for name in self.objects if name.startswith(prefix)]
            rows.extend(
                {"name": name, "noncurrent_time": "2026-01-01T00:00:00Z"}
                for name in self.noncurrent
                if name.startswith(prefix)
            )
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(rows))
        self.transfers.append((command[2], command[-1]))
        result = subprocess.CompletedProcess(command, int(command[-1] == self.fail_destination))
        if check:
            result.check_returncode()
        if command[2] == "rsync" and command[-1].startswith("gs://"):
            directory = Path(command[-2])
            prefix = command[-1].removeprefix("gs://bucket/")
            for path in directory.rglob("*"):
                if path.is_file() and path.name != self.drop:
                    self.objects.add(f"{prefix}/{path.relative_to(directory)}")
        if command[2] == "rm":
            prefix = command[-1].removeprefix("gs://bucket/")
            self.objects = {name for name in self.objects if not name.startswith(prefix)}
        if command[2] == "cp":
            destination = command[-1].removeprefix("gs://bucket/")
            if destination.endswith("/meta/info.json"):
                assert "--if-generation-match=0" in command
                assert destination not in self.objects
            if Path(destination).name != self.drop:
                self.objects.add(destination)
        return result


@pytest.fixture
def storage(pipeline):
    stub = _Storage()
    pipeline.subprocess.run.side_effect = stub.run
    return stub


@pytest.fixture
def converted(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "_fetch_proprio", lambda *args: None)
    monkeypatch.setattr(pipeline, "patch_converter_to_keep_three_cameras", lambda: None)
    monkeypatch.setattr(pipeline, "patch_parallel_camera_encode", lambda: None)
    task = tmp_path / "task"
    for sub in ("meta", "data"):
        (task / sub).mkdir(parents=True)
        (task / sub / f"{sub}.parquet").write_bytes(b"payload")
    (task / "meta" / "info.json").write_text("{}")
    monkeypatch.setattr(pipeline, "_convert_incremental", lambda *args, **kwargs: task)


@pytest.mark.parametrize(
    ("status", "response", "error"),
    [
        (1, "[]", subprocess.CalledProcessError),
        (0, "", ValueError),
        (0, "{}", ValueError),
        (0, '[{"name":"outside/the/prefix"}]', ValueError),
    ],
)
def test_uncertain_publication_status_never_starts_cleanup(pipeline, tmp_path, status, response, error):
    def unreadable(command, *, check, **kwargs):
        assert command[2:4] == ["objects", "list"]
        result = subprocess.CompletedProcess(command, status, stdout=response, stderr="forbidden")
        if check:
            result.check_returncode()
        return result

    pipeline.subprocess.run.side_effect = unreadable
    work = tmp_path / "work"
    work.mkdir()
    previous = work / "previous"
    previous.write_text("keep")
    with pytest.raises(error):
        pipeline.main()
    assert previous.read_text() == "keep"


@pytest.mark.parametrize("published_during_startup", [False, True])
def test_published_shard_is_preserved_even_if_the_marker_appears_during_startup(
    pipeline, storage, monkeypatch, *, published_during_startup
):
    storage.objects.add(_VIDEO)
    if published_during_startup:
        download = pipeline.hf_hub_download

        def download_and_publish(*args, **kwargs):
            storage.objects.add(_MARKER)
            return download(*args, **kwargs)

        monkeypatch.setattr(pipeline, "hf_hub_download", download_and_publish)
    else:
        storage.objects.add(_MARKER)
    pipeline.main()
    assert not storage.transfers
    pipeline._fetch_proprio.assert_not_called()


def test_a_different_marker_is_not_a_match_and_failed_cleanup_aborts_before_conversion(pipeline, storage):
    storage.objects.update([_MARKER + "1", _VIDEO])
    storage.noncurrent.add(_MARKER)
    storage.fail_destination = "gs://bucket/data/task_12_s00/videos/"
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.main()
    assert storage.transfers == [("rm", storage.fail_destination)]
    pipeline._fetch_proprio.assert_not_called()


@pytest.mark.usefixtures("converted")
def test_a_partial_shard_upload_never_publishes_a_marker(pipeline, storage):
    storage.fail_destination = "gs://bucket/data/task_12_s00/meta"
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.main()
    assert _INFO not in storage.objects
    assert storage.transfers == [
        ("rsync", "gs://bucket/data/task_12_s00/data"),
        ("rsync", "gs://bucket/data/task_12_s00/meta"),
    ]


@pytest.mark.parametrize("mode", ["partial_merge", "full_merge", "whole_task"])
@pytest.mark.usefixtures("converted")
def test_published_composites_survive_partial_and_full_retries(pipeline, storage, monkeypatch, mode):
    sys.argv.remove("--shard-only")
    sys.argv.remove("--repo-suffix")
    sys.argv.remove("_s00")
    sys.argv.extend(
        ["--gcs-composite-root", "gs://bucket/composites", "--layout-reference-root", "gs://bucket/reference"]
    )
    if mode != "whole_task":
        sys.argv.extend(["--merge-shards", "1"])
        storage.objects.update({_MARKER, _VIDEO})
        monkeypatch.setattr(pipeline, "_validate_dataset", lambda root: {_VIDEO.split("/videos/")[1]: 5})
    if mode == "partial_merge":
        sys.argv.extend(["--merge-repos", f"{_FIRST},{_SECOND}"])
    storage.objects.update({f"data/_published/task_12.{_FIRST}", f"composites/{_FIRST}/videos/render.mp4"})

    def composite(*args, only_repos=frozenset(), published_repos=frozenset()):
        for repo in (_SECOND,) if mode == "partial_merge" else (_FIRST, _SECOND):
            videos = args[3] / repo / "videos"
            videos.mkdir(parents=True)
            (videos / "render.mp4").write_bytes(b"video")
        if mode == "partial_merge":
            assert only_repos == {_FIRST, _SECOND}
            assert published_repos == {_FIRST}
            return [_SECOND]
        # Full runs must still perform exhaustive episode coverage checks.
        assert not only_repos
        return [_FIRST, _SECOND]

    monkeypatch.setattr(pipeline, "_composite_against_reference", composite)
    pipeline.main()
    uploads = [(operation, url) for operation, url in storage.transfers if url.startswith("gs://")]
    expected = [("rsync", f"gs://bucket/composites/{_SECOND}/videos")]
    if mode == "whole_task":
        expected.extend([("rsync", f"gs://bucket/data/task_12/{sub}") for sub in ("data", "meta")])
        expected.append(("cp", "gs://bucket/data/task_12/meta/info.json"))
    marker = f"task_12.{_SECOND}" if mode == "partial_merge" else "task_12"
    assert uploads == [*expected, ("cp", f"gs://bucket/data/_published/{marker}")]


@pytest.mark.parametrize(("option", "value"), [("--gcs-stream-tmp-root", "gs://bucket/*"), ("--repo-suffix", "_s*")])
def test_video_cleanup_never_accepts_a_wildcard(pipeline, option, value):
    sys.argv[sys.argv.index(option) + 1] = value
    with pytest.raises(SystemExit, match="2"):
        pipeline.main()
    pipeline.subprocess.run.assert_not_called()


def test_already_published_partial_merge_does_not_touch_scratch_or_transfer_data(pipeline, storage, tmp_path):
    sys.argv.remove("--shard-only")
    sys.argv.remove("--repo-suffix")
    sys.argv.remove("_s00")
    sys.argv.extend(
        [
            "--gcs-composite-root",
            "gs://bucket/composites",
            "--layout-reference-root",
            "gs://bucket/reference",
            "--merge-shards",
            "1",
            "--merge-repos",
            f"{_FIRST},{_SECOND}",
        ]
    )
    storage.objects.update(f"data/_published/task_12.{name}" for name in (_FIRST, _SECOND))
    pipeline.main()
    assert not storage.transfers
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("scenario", ["unique", "repeated", "retry"])
def test_partial_selection_keeps_the_full_merges_episode_identity(pipeline, monkeypatch, tmp_path, scenario):
    # The source and the references number their episodes independently. A repeated fingerprint
    # straddles two reference repos and the second must still take the second source recording.
    source = tmp_path / "source"
    (source / "meta").mkdir(parents=True)
    (source / "meta" / "info.json").write_text('{"fps": 30}')
    indices = {"source": [9, 97], _FIRST: [4], _SECOND: [2]}
    unique = scenario == "unique"
    inspected = []
    rendered = []

    def states(root):
        return {i: (float(unique and i in (2, 97)),) for i in indices[root.name]}

    def read_episodes(root, cameras):
        records = []
        for index in indices[root.name]:
            record = {"episode_index": index}
            for camera in cameras:
                key = f"videos/observation.images.{camera}"
                record[f"{key}/chunk_index"] = 0
                record[f"{key}/file_index"] = index
                record[f"{key}/from_timestamp"] = 0.0
            records.append(record)
        return records

    def render(staged, output, chunk, file_index, records, args):
        rendered.append((output.parent.name, file_index, [r["episode_index"] for r in records]))

    def run(command, **kwargs):
        if command[0] == "ffprobe":
            stream = {"nb_read_packets": "5", "width": 16, "height": 8}
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps({"streams": [stream]}))
        assert command[:3] == ["gcloud", "storage", "cp"]
        assert command[3].endswith("/file-097.mp4")
        return subprocess.CompletedProcess(command, 0)

    encoder = SimpleNamespace(Args=SimpleNamespace, read_episodes=read_episodes, composite_head_file=render)
    monkeypatch.setitem(sys.modules, "encode_composite_videos_v3", encoder)
    monkeypatch.setattr(pipeline, "_reference_repos", lambda *args: [_FIRST, _SECOND, "later"])
    monkeypatch.setattr(pipeline, "_episode_lengths", lambda root: dict.fromkeys(indices[root.name], 5))
    monkeypatch.setattr(pipeline, "_first_frame_states", states)
    monkeypatch.setattr(pipeline, "_gcs_sync", lambda src, dst: inspected.append(src))
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    temporary_directory = pipeline.tempfile.TemporaryDirectory
    monkeypatch.setattr(pipeline.tempfile, "TemporaryDirectory", lambda **kwargs: temporary_directory(dir=tmp_path))
    requested = frozenset({_FIRST, _SECOND}) if scenario == "retry" else frozenset({_SECOND})
    published = frozenset({_FIRST}) if scenario == "retry" else frozenset()
    outputs = pipeline._composite_against_reference(
        "task_12",
        [(source, "gs://bucket/cameras")],
        tmp_path,
        tmp_path / "outputs",
        "gs://bucket/reference",
        1,
        8,
        16,
        "row",
        only_repos=requested,
        published_repos=published,
    )
    assert outputs == [_SECOND]
    assert rendered == [(_SECOND, 2, [97])]
    expected = [_SECOND] if unique else [_FIRST, _SECOND]
    assert inspected == [
        f"gs://bucket/reference/{name}/{sub}" for name in expected for sub in ("meta/episodes", "data")
    ]


@pytest.mark.parametrize("option", ["--work-dir", "--output-dir"])
def test_custom_scratch_must_be_empty_before_any_cleanup(pipeline, storage, tmp_path, option):
    previous = tmp_path / "previous"
    previous.mkdir()
    (previous / "keep").write_text("existing output")
    sys.argv.extend([option, str(previous)])
    with pytest.raises(SystemExit, match="2"):
        pipeline.main()
    assert (previous / "keep").read_text() == "existing output"
    assert not (tmp_path / "work").exists()
    assert not storage.transfers


@pytest.mark.parametrize("layout", ["same", "parent", "child", "symlink", "symlink_parent", "traversal"])
def test_custom_roots_refuse_overlap_and_links_before_creating_work(pipeline, storage, tmp_path, layout):
    work = tmp_path / "work"
    out = tmp_path / "out"
    if layout == "same":
        out = work
    elif layout == "parent":
        sys.argv.extend(["--work-dir", str(out / "nested")])
    elif layout == "child":
        out = work / "nested"
    elif layout == "traversal":
        out = out / ".." / "existing"
    else:
        target = tmp_path / "target"
        target.mkdir()
        out.symlink_to(target, target_is_directory=True)
        if layout == "symlink_parent":
            out = out / "nested"
    sys.argv.extend(["--output-dir", str(out)])
    with pytest.raises(SystemExit, match="2"):
        pipeline.main()
    assert not work.exists()
    assert not storage.transfers


@pytest.mark.usefixtures("converted")
def test_keep_local_preserves_custom_locations(pipeline, storage, monkeypatch, tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    sys.argv.extend(["--keep-local", "--output-dir", str(out)])

    def convert(task_id, task_number, source, root, *args, **kwargs):
        target = root / task_id
        target.mkdir(parents=True)
        for sub in ("data", "meta"):
            (target / sub).mkdir()
            (target / sub / "file.parquet").write_bytes(b"content")
        (target / "meta" / "info.json").write_text("{}")
        return target

    monkeypatch.setattr(pipeline, "_convert_incremental", convert)
    pipeline.main()
    assert (out / "lerobot_out" / "task_12" / "data").is_dir()
    assert (tmp_path / "work" / "src" / "task_info" / "task_12.json").exists()
    assert storage.transfers[-1] == ("cp", f"gs://bucket/{_MARKER}")


@pytest.mark.parametrize("mode", ["capped", "unsuffixed_range", "negative_merge", "bad_suffix"])
def test_invalid_modes_do_not_touch_remote_objects(pipeline, mode):
    if mode == "capped":
        sys.argv.extend(["--max-episodes", "1"])
    elif mode == "unsuffixed_range":
        sys.argv.remove("--shard-only")
        sys.argv.remove("--repo-suffix")
        sys.argv.remove("_s00")
        sys.argv.extend(
            [
                "--end-idx",
                "2",
                "--layout-reference-root",
                "gs://bucket/ref",
                "--gcs-composite-root",
                "gs://bucket/composites",
            ]
        )
    elif mode == "negative_merge":
        sys.argv.extend(["--merge-shards", "-2"])
    else:
        sys.argv.extend(["--repo-suffix", "3"])  # Would alias task_123.
    with pytest.raises(SystemExit, match="2"):
        pipeline.main()
    pipeline.subprocess.run.assert_not_called()


@pytest.mark.parametrize("ids", [[], [2, 2], [2]])
def test_empty_duplicate_or_truncated_range_rejected_before_cleanup(pipeline, storage, ids):
    storage.objects.add(_VIDEO)
    sys.argv.extend(["--end-idx", "2"])
    sys.modules["agibot_utils.agibot_utils"].get_task_info = lambda path: [{"episode_id": eid} for eid in ids]
    with pytest.raises(ValueError, match=r"duplicate episode|invalid range"):
        pipeline.main()
    assert not storage.transfers
    pipeline._fetch_proprio.assert_not_called()


@pytest.mark.usefixtures("converted")
def test_capped_smoke_run_keeps_selected_local_output_and_never_publishes(pipeline, storage, monkeypatch):
    sys.argv.extend(["--max-episodes", "1", "--keep-local", "--start-idx", "1"])
    sys.modules["agibot_utils.agibot_utils"].get_task_info = lambda path: [{"episode_id": eid} for eid in (8, 1, 3)]
    storage.objects.add(_VIDEO)

    def convert(task_id, number, src, out, task_info, selected, *, gcs_tmp_videos):
        assert selected == [3]
        assert gcs_tmp_videos is None
        return out

    mock = Mock(side_effect=convert)
    monkeypatch.setattr(pipeline, "_convert_incremental", mock)
    pipeline.main()
    mock.assert_called_once()
    pipeline.subprocess.run.assert_not_called()


@pytest.mark.usefixtures("converted")
def test_default_scratch_does_not_delete_failed_or_concurrent_attempts(pipeline, storage, tmp_path):
    del sys.argv[-2:]
    for name in ("agibot_task_12_s00", "agibot_other", "composite_other", "agibot_hf_cache", "agibot_proprio_cache"):
        folder = tmp_path / "shm" / name
        folder.mkdir()
        (folder / "data").write_text(name)
    before = set((tmp_path / "shm").iterdir())
    pipeline.main()
    assert set((tmp_path / "shm").iterdir()) == before
    for folder in before:
        assert (folder / "data").read_text() == folder.name
    assert _MARKER in storage.objects


@pytest.mark.usefixtures("converted")
@pytest.mark.parametrize("kind", ["dropped", "stale"])
def test_shard_upload_checks_live_object_set_even_if_rsync_succeeds(pipeline, storage, kind):
    if kind == "dropped":
        storage.drop = "meta.parquet"
    else:
        storage.objects.add("data/task_12_s00/data/extra.parquet")
    with pytest.raises(RuntimeError, match=r"missing .*unexpected"):
        pipeline.main()
    assert _MARKER not in storage.objects
    assert _INFO not in storage.objects


def test_merge_cannot_use_unpublished_shard_even_when_files_exist(pipeline, storage):
    sys.argv.remove("--shard-only")
    sys.argv.remove("--repo-suffix")
    sys.argv.remove("_s00")
    sys.argv.extend(
        [
            "--merge-shards",
            "1",
            "--layout-reference-root",
            "gs://bucket/ref",
            "--gcs-composite-root",
            "gs://bucket/composites",
        ]
    )
    storage.objects.update({_VIDEO, "data/task_12_s00/meta/info.json"})
    with pytest.raises(RuntimeError, match="unpublished shard"):
        pipeline.main()
    assert not storage.transfers


@pytest.mark.parametrize(
    ("defect", "failure"),
    [
        ("complete", None),
        ("partial_save", "failed after parquet write"),
        ("missing_episode", "missing 1 selected episodes"),
        ("missing_camera", "missing frames or cameras"),
        ("corrupt", "unreadable source video"),
        ("truncated", "expected 4 data rows"),
        ("duplicate_row", "unexpected episode or frame"),
        ("duplicate_episode", "duplicate episode"),
        ("wrong_lengths", "saved episode lengths"),
        ("short_video", "camera chunks or frame counts"),
        ("lost_chunk", "missing .*unexpected"),
    ],
)
def test_conversion_requires_complete_input_and_output(pipeline, storage, tmp_path, monkeypatch, defect, failure):
    """Exercise main through real parquet validation and publication with a fake external writer."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    cameras = ("head", "hand_left", "hand_right")
    keys = [f"observation.images.{cam}" for cam in cameras]
    info = [
        {"episode_id": eid, "task_name": "task", "init_scene_text": "scene", "label_info": {"action_config": {}}}
        for eid in (12, 15)
    ]
    dataset = Mock()
    dataset.meta.info = {}
    task = tmp_path / "work" / "lerobot_out" / "agibotworld" / "task_12"
    data = task / "data" / "chunk-000"
    meta = task / "meta" / "episodes" / "chunk-000"

    def extract(tar, dest_root):
        (dest_root / "12").mkdir()
        if defect != "missing_episode":
            (dest_root / "15").mkdir()

    def load(eid, **kwargs):
        videos = dict.fromkeys(keys, tmp_path / "task_12.json")
        if eid == 15 and defect == "missing_camera":
            del videos[keys[-1]]
        return None, [{}, {}], videos

    def save(**kwargs):
        data.mkdir(parents=True, exist_ok=True)
        index = dataset.save_episode.call_count - 1
        rows = [0, 1]
        if index == 1 and defect == "truncated":
            rows = [0]
        if index == 1 and defect == "duplicate_row":
            rows = [0, 0]
        pq.write_table(
            pa.table({"episode_index": [index] * len(rows), "frame_index": rows}), data / f"file-{index:03d}.parquet"
        )
        if index == 1 and defect == "partial_save":
            raise RuntimeError("failed after parquet write")

    def finalize():
        meta.mkdir(parents=True)
        (task / "meta" / "info.json").write_text(json.dumps({"fps": 30, "total_episodes": 2, "total_frames": 4}))
        metadata = {
            "episode_index": [0, 0] if defect == "duplicate_episode" else [0, 1],
            "length": [1, 3] if defect == "wrong_lengths" else [2, 2],
        }
        for key in keys:
            folder = task / "videos" / key / "chunk-000"
            folder.mkdir(parents=True)
            (folder / "file-000.mp4").write_bytes(b"chunk")
            metadata[f"videos/{key}/chunk_index"] = [0, 0]
            metadata[f"videos/{key}/file_index"] = [0, 0]
            metadata[f"videos/{key}/from_timestamp"] = [0.0, 2 / 30]
            metadata[f"videos/{key}/to_timestamp"] = [2 / 30, 4 / 30]
        pq.write_table(pa.table(metadata), meta / "file-000.parquet")

    def run(command, **kwargs):
        if command[0] == "ffprobe":
            if "-count_packets" in command:
                count = 3 if defect == "short_video" else 4
                return subprocess.CompletedProcess(command, 0, stdout=str(count))
            bad = defect == "corrupt" and dataset.save_episode.call_count == 1
            return subprocess.CompletedProcess(command, int(bad), stdout="video")
        return storage.run(command, **kwargs)

    if defect == "lost_chunk":
        storage.drop = "file-000.mp4"
    pipeline.subprocess.run.side_effect = run
    dataset.save_episode.side_effect = save
    dataset.finalize.side_effect = finalize
    monkeypatch.setattr(pipeline, "_fetch_proprio", lambda *args: None)
    monkeypatch.setattr(pipeline, "patch_converter_to_keep_three_cameras", lambda: None)
    monkeypatch.setattr(pipeline, "patch_parallel_camera_encode", lambda: None)
    monkeypatch.setattr(pipeline, "_stream_extract_observations", extract)
    monkeypatch.setattr(pipeline, "list_observation_tars", lambda task: ["12-15.tar"])
    monkeypatch.setitem(
        sys.modules, "agibot_h5", SimpleNamespace(AgiBotDataset=SimpleNamespace(create=lambda **kwargs: dataset))
    )
    monkeypatch.setitem(
        sys.modules,
        "agibot_utils.agibot_utils",
        SimpleNamespace(get_task_info=lambda path: info, load_local_dataset=load),
    )
    monkeypatch.setitem(
        sys.modules, "agibot_utils.config", SimpleNamespace(AgiBotWorld_TASK_TYPE={"gripper": {"task_config": {}}})
    )
    monkeypatch.setitem(
        sys.modules,
        "agibot_utils.lerobot_utils",
        SimpleNamespace(generate_features_from_config=lambda cfg: {"observation.images.head_depth": {}}),
    )

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            pipeline.main()
        assert _MARKER not in storage.objects
        if defect == "partial_save":
            dataset.finalize.assert_not_called()
    else:
        pipeline.main()
        assert _MARKER in storage.objects
        assert _VIDEO in storage.objects
        assert dataset.add_frame.call_count == 4
    assert not any((tmp_path / "work").iterdir())


@pytest.mark.usefixtures("converted")
def test_interrupted_marker_publish_leaves_a_complete_protected_leaf(pipeline, storage):
    storage.fail_destination = f"gs://bucket/{_MARKER}"
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.main()
    assert storage.transfers[-2:] == [("cp", f"gs://bucket/{_INFO}"), ("cp", storage.fail_destination)]
    assert _MARKER not in storage.objects
    assert {_INFO, "data/task_12_s00/meta/meta.parquet", "data/task_12_s00/data/data.parquet"} <= storage.objects
    storage.fail_destination = None
    storage.objects.add(_VIDEO)
    storage.transfers.clear()
    with pytest.raises(RuntimeError, match="discoverable dataset"):
        pipeline.main()
    assert _VIDEO in storage.objects
    assert not storage.transfers


@pytest.mark.usefixtures("converted")
def test_missing_discovery_upload_never_gets_a_marker(pipeline, storage):
    storage.drop = "info.json"
    with pytest.raises(RuntimeError, match="Missing discovery file"):
        pipeline.main()
    assert _INFO not in storage.objects
    assert _MARKER not in storage.objects


@pytest.mark.parametrize("mode", ["shard", "whole", "merge", "separate_stream"])
def test_unmarked_legacy_leaf_is_protected_before_cleanup_or_merge(pipeline, storage, mode):
    info, video = _INFO, _VIDEO
    if mode in {"whole", "merge"}:
        sys.argv.remove("--shard-only")
        sys.argv.remove("--repo-suffix")
        sys.argv.remove("_s00")
        sys.argv.extend(
            ["--layout-reference-root", "gs://bucket/ref", "--gcs-composite-root", "gs://bucket/composites"]
        )
        info, video = info.replace("_s00", ""), video.replace("_s00", "")
        if mode == "merge":
            sys.argv.extend(["--merge-shards", "1"])
    elif mode == "separate_stream":
        sys.argv.extend(["--gcs-stream-tmp-root", "gs://bucket/stream"])
        info, video = info.replace("data/", "stream/"), video.replace("data/", "stream/")
    storage.objects.update({info, video})
    with pytest.raises(RuntimeError, match="discoverable dataset"):
        pipeline.main()
    assert storage.objects == {info, video}
    assert not storage.transfers
    pipeline._fetch_proprio.assert_not_called()


def test_info_appearing_during_startup_blocks_video_deletion(pipeline, storage, monkeypatch):
    storage.objects.add(_VIDEO)
    download = pipeline.hf_hub_download

    def finish_existing_upload(*args, **kwargs):
        storage.objects.add(_INFO)
        return download(*args, **kwargs)

    monkeypatch.setattr(pipeline, "hf_hub_download", finish_existing_upload)
    with pytest.raises(RuntimeError, match="discoverable dataset"):
        pipeline.main()
    assert not storage.transfers
    assert _VIDEO in storage.objects


def test_temporary_camera_cleanup_cannot_target_the_published_leaf(pipeline):
    sys.argv.remove("--shard-only")
    sys.argv.remove("--repo-suffix")
    sys.argv.remove("_s00")
    sys.argv.remove("--keep-camera-videos")
    sys.argv.extend(["--layout-reference-root", "gs://bucket/ref", "--gcs-composite-root", "gs://bucket/composites"])
    with pytest.raises(SystemExit, match="2"):
        pipeline.main()
    pipeline.subprocess.run.assert_not_called()
