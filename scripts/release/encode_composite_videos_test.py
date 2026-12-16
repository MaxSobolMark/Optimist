"""Exercise converter selection, input validation and scratch ownership without GCS or ffmpeg."""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from etils import epath
from google.cloud import storage
import pytest

from scripts import encode_composite_videos as _encoder

_CAMERAS = ("head", "hand_left", "hand_right")
_DATASET = "example"


@pytest.fixture
def conversion(tmp_path, monkeypatch):
    root = tmp_path / "source"
    meta = root / _DATASET / "meta"
    meta.mkdir(parents=True)
    features = {f"observation.images.{name}": {"dtype": "video"} for name in _CAMERAS}
    (meta / "info.json").write_text(json.dumps({"features": features}))
    (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 3, "length": 2}))
    for name in _CAMERAS:
        path = root / _DATASET / _encoder._video_relative_path(name, 3, 1000)
        path.parent.mkdir(parents=True)
        path.write_text(name)

    scratch = tmp_path / "scratch"
    sentinel = scratch / _DATASET / "episode_000003" / "keep"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("unrelated")

    output = mock.Mock()
    output.blob.return_value.exists.return_value = False
    source = mock.Mock()
    source.name = "source"
    source.list_blobs.side_effect = lambda prefix: [
        SimpleNamespace(name=path.relative_to(root).as_posix()) for path in (root / prefix).rglob("*.mp4")
    ]

    def interrupted_download(path, **kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("download interrupted")

    source.blob.side_effect = lambda name: SimpleNamespace(
        exists=(root / name).is_file, download_to_filename=interrupted_download
    )
    client = mock.Mock()
    client.bucket.side_effect = {"destination": output, "source": source}.__getitem__
    monkeypatch.setattr(storage, "Client", lambda: client)
    monkeypatch.setattr(epath, "Path", lambda path: root if path == "gs://source" else Path(path))
    args = _encoder.Args(
        bucket="destination", dataset=_DATASET, dataset_root=str(root), tmp_root=str(scratch), upload_workers=1
    )
    return args, root, output, sentinel


def test_unresolved_layout_fails_explicit_selection_but_discovery_skips(conversion, tmp_path):
    args, root, output, _ = conversion
    (root / _DATASET / "meta" / "info.json").write_text('{"features": {}}')
    listing = tmp_path / "datasets.txt"
    listing.write_text(_DATASET)
    assert _encoder.main(args) == 1
    assert _encoder.main(dataclasses.replace(args, dataset=None, datasets_file=str(listing))) == 1
    assert _encoder.main(dataclasses.replace(args, dataset=None, all_datasets=True)) == 0
    output.blob.assert_not_called()


def test_empty_explicit_inputs_fail_but_empty_shard_succeeds(conversion, tmp_path):
    args, root, output, _ = conversion
    assert _encoder.main(dataclasses.replace(args, num_episode_shards=2)) == 0
    (root / _DATASET / "meta" / "episodes.jsonl").write_text("")
    assert _encoder.main(args) == 1
    listing = tmp_path / "empty.txt"
    listing.write_text("  \n")
    with pytest.raises(SystemExit, match="No datasets"):
        _encoder.main(dataclasses.replace(args, dataset=None, datasets_file=str(listing)))
    output.blob.assert_not_called()


@pytest.mark.parametrize("remote", [False, True])
def test_missing_camera_is_an_error_only_when_encoding_is_needed(conversion, remote, caplog):
    args, root, output, sentinel = conversion
    (root / _DATASET / _encoder._video_relative_path("hand_left", 3, 1000)).unlink()
    if remote:
        args = dataclasses.replace(args, dataset_root="gs://source")
    assert _encoder.main(args) == 1
    assert "observation.images.hand_left/episode_000003.mp4" in caplog.text
    output.blob.return_value.exists.return_value = True
    assert _encoder.main(args) == 0
    assert _encoder.main(dataclasses.replace(args, overwrite=True)) == 1
    output.blob.return_value.upload_from_filename.assert_not_called()
    assert sentinel.read_text() == "unrelated"


@pytest.mark.parametrize("fail", [False, True])
def test_local_composite_preserves_scratch_and_cleans_partial_output(conversion, monkeypatch, fail):
    args, _, output, sentinel = conversion
    encoded = []

    def encode(top, left, right, out, **kwargs):
        out.write_text(",".join(path.read_text() for path in (top, left, right)))
        encoded.append(out)
        if fail:
            raise RuntimeError("encoder interrupted")

    monkeypatch.setattr(_encoder, "_encode_one_episode", encode)
    assert _encoder.main(args) == int(fail)
    assert len(encoded) == 1
    assert not encoded[0].parent.exists()
    assert sentinel.read_text() == "unrelated"
    assert output.blob.return_value.upload_from_filename.call_count == int(not fail)


@pytest.mark.parametrize("extra_episode", [False, True])
def test_per_camera_incomplete_listing_fails_before_sharding_or_publication(conversion, extra_episode):
    args, root, output, _ = conversion
    args = dataclasses.replace(args, dataset_root="gs://source", mode="per_camera", num_episode_shards=16)
    if extra_episode:
        (root / _DATASET / _encoder._video_relative_path("head", 4, 1000)).touch()
    else:
        (root / _DATASET / _encoder._video_relative_path("hand_right", 3, 1000)).unlink()
    with pytest.raises(FileNotFoundError, match="hand_right"):
        _encoder.main(args)
    output.blob.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_per_camera_preserves_scratch_and_accepts_independent_packing(conversion, caplog, fail):
    args, root, output, sentinel = conversion
    args = dataclasses.replace(args, dataset_root="gs://source", mode="per_camera")
    for number, camera in enumerate(_CAMERAS):
        path = root / _DATASET / "videos" / f"observation.images.{camera}" / "chunk-000" / f"file-{number:03d}.mp4"
        path.parent.mkdir(parents=True)
        (root / _DATASET / _encoder._video_relative_path(camera, 3, 1000)).rename(path)
    output.blob.return_value.exists.return_value = not fail
    assert _encoder.main(args) == int(fail)
    assert output.blob.return_value.exists.call_count == 3
    if fail:
        assert "download interrupted" in caplog.text
    assert sentinel.read_text() == "unrelated"
    assert list(Path(args.tmp_root).iterdir()) == [sentinel.parents[1]]
