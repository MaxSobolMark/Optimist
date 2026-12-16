"""Exercise the AgiBot transfer against local archives and an in-memory object store."""

import base64
import hashlib
import io
from pathlib import Path
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import google_crc32c
import pytest

from scripts import transfer_agibot_to_gcs as _transfer

_INFO = "meta/info.json"
_TABLE = "data/chunk-000/episode_000000.parquet"
_VIDEO = "videos/chunk-000/camera/episode_000000.mp4"
_FILES = {_INFO: b'{"total_episodes":1}', _TABLE: b"rows", _VIDEO: b"clip"}
_NAME = "ImitationLearning/Indoor/task_1/1_2.tar.gz"
_PREFIX = "lerobot/ImitationLearning/Indoor/task_1/1_2/"


def _tar(path, files, *, wrapped=True):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            entry = tarfile.TarInfo(("data/" if wrapped else "") + name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return _transfer.Tarball(_NAME, hashlib.sha256(path.read_bytes()).hexdigest())


class Bucket:
    def __init__(self):
        self.files = {}
        self.metadata = {}
        self.payloads = []
        self.on_sync = None
        self.marker_calls = 0

    def list_blobs(self, *, prefix, fields):
        assert prefix == _PREFIX
        for name, data in self.files.items():
            crc = base64.b64encode(google_crc32c.value(data).to_bytes(4, "big")).decode()
            yield SimpleNamespace(name=prefix + name, size=len(data), crc32c=crc, metadata=self.metadata.get(name))

    def rsync(self, command, **kwargs):
        assert command[:3] == ["gcloud", "storage", "rsync"]
        assert command[-1] == "gs://bucket/" + _PREFIX
        root = Path(command[-2])
        files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        self.payloads.append(files)
        if self.on_sync:
            return self.on_sync(files)
        for key, value in files.items():
            if "--no-clobber" in command:
                self.files.setdefault(key, value)
            else:
                self.files[key] = value
        return SimpleNamespace(returncode=0)

    def blob(self, name):
        assert name == _PREFIX + _INFO
        marker = SimpleNamespace()

        def upload(path, *, if_generation_match, content_type, checksum):
            self.marker_calls += 1
            assert if_generation_match == 0
            assert self.files == {_TABLE: b"rows", _VIDEO: b"clip"}
            self.files[_INFO] = Path(path).read_bytes()
            self.metadata[_INFO] = marker.metadata

        marker.upload_from_filename = upload
        return marker


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    path = tmp_path / "archive.tar.gz"
    bucket = Bucket()
    client = SimpleNamespace(bucket=lambda name: bucket)
    monkeypatch.setattr(_transfer, "_get_storage_client", lambda: client)
    download = Mock(return_value=str(path))
    monkeypatch.setattr(_transfer, "hf_hub_download", download)
    # Patch the module binding only. Other tests and pytest use subprocess and time.
    monkeypatch.setattr(
        _transfer,
        "subprocess",
        SimpleNamespace(run=bucket.rsync, CalledProcessError=_transfer.subprocess.CalledProcessError),
    )
    monkeypatch.setattr(_transfer, "time", SimpleNamespace(sleep=lambda _: None, monotonic=_transfer.time.monotonic))

    def run(**kwargs):
        return _transfer.transfer_one(bucket.item, str(tmp_path), "gs://bucket/lerobot/", **kwargs)

    bucket.item = _tar(path, _FILES)
    bucket.download = download
    bucket.run = run
    return bucket


def test_marker_last_and_fast_resume_verifies_all_objects(transfer, tmp_path):
    unrelated = tmp_path / _NAME.removesuffix(".tar.gz").replace("/", "_")
    unrelated.mkdir()
    (unrelated / "precious").write_text("untouched")
    assert transfer.run()["status"] == "done"
    assert transfer.files == _FILES
    assert transfer.payloads == [{_TABLE: b"rows", _VIDEO: b"clip"}]
    assert (unrelated / "precious").read_text() == "untouched"
    assert transfer.run()["status"] == "skipped"
    transfer.files[_VIDEO] = b"oops"
    assert "inventory changed" in transfer.run()["error"]
    del transfer.files[_VIDEO]
    assert transfer.run()["status"] == "failed"
    assert transfer.download.call_count == transfer.marker_calls == len(transfer.payloads) == 1


def test_failed_bulk_transfer_never_exposes_info_and_resumes(transfer):
    def partial(files):
        transfer.files[_TABLE] = files[_TABLE]
        return SimpleNamespace(returncode=1, stderr="interrupted")

    transfer.on_sync = partial
    assert "interrupted" in transfer.run()["error"]
    assert transfer.files == {_TABLE: b"rows"}
    assert transfer.marker_calls == 0
    assert all(_INFO not in payload for payload in transfer.payloads)
    transfer.on_sync = None
    assert transfer.run()["status"] == "resumed"
    assert transfer.files == _FILES


@pytest.mark.parametrize("replacement", [None, b"oops"])
def test_successful_rsync_exit_does_not_replace_verification(transfer, replacement):
    def incomplete(files):
        transfer.files[_TABLE] = files[_TABLE]
        if replacement:
            transfer.files[_VIDEO] = replacement
        return SimpleNamespace(returncode=0)

    transfer.on_sync = incomplete
    assert "Refusing to publish" in transfer.run()["error"]
    assert transfer.marker_calls == 0


@pytest.mark.parametrize("partial", [{_VIDEO: b"oops"}, {"unexpected": b"data"}])
def test_conflicting_partial_is_not_repaired(transfer, partial):
    transfer.files.update(partial)
    assert "mismatched object" in transfer.run()["error"]
    assert transfer.files == partial
    assert not transfer.payloads


def test_legacy_marker_requires_opt_in_and_matching_complete_leaf(transfer):
    transfer.files[_INFO] = _FILES[_INFO]
    assert "--revalidate-legacy" in transfer.run()["error"]
    transfer.download.assert_not_called()
    assert "incomplete" in transfer.run(revalidate_legacy=True)["error"]
    transfer.files.update(_FILES)
    assert transfer.run(revalidate_legacy=True)["status"] == "skipped"
    assert not transfer.payloads
    assert not transfer.metadata
    assert transfer.marker_calls == 0


def test_dry_run_checks_without_publishing(transfer, tmp_path):
    transfer.item = _tar(tmp_path / "archive.tar.gz", _FILES, wrapped=False)
    assert transfer.run(dry_run=True)["status"] == "would-upload"
    transfer.files[_TABLE] = b"rows"
    assert transfer.run(dry_run=True)["status"] == "would-resume"
    assert transfer.files == {_TABLE: b"rows"}
    assert not transfer.payloads
    assert transfer.marker_calls == 0


def test_source_changed_before_or_after_publication(transfer):
    original = transfer.item
    changed = _transfer.Tarball(_NAME, "0" * 64)
    transfer.item = changed
    assert "checksum mismatch" in transfer.run()["error"]
    assert not transfer.files
    transfer.item = original
    assert transfer.run()["status"] == "done"
    transfer.item = changed
    assert "Source archive changed" in transfer.run()["error"]
    assert transfer.files == _FILES
    assert transfer.marker_calls == 1


def test_failed_listing_does_not_mean_empty(transfer, monkeypatch):
    monkeypatch.setattr(transfer, "list_blobs", Mock(side_effect=PermissionError("listing denied")))
    assert "listing denied" in transfer.run()["error"]
    transfer.download.assert_not_called()
    assert not transfer.payloads


def test_racing_object_is_protected(transfer, monkeypatch):
    original = _transfer._rsync_with_retry

    def race(source, destination):
        transfer.files[_TABLE] = b"mine"
        original(source, destination)

    monkeypatch.setattr(_transfer, "_rsync_with_retry", race)
    assert "Refusing to publish" in transfer.run()["error"]
    assert transfer.files[_TABLE] == b"mine"
    assert transfer.marker_calls == 0


def test_untrusted_archive_cannot_escape_scratch(transfer, tmp_path):
    transfer.item = _tar(tmp_path / "archive.tar.gz", {**_FILES, "../../unexpected": b"data"}, wrapped=False)
    assert "Unsafe" in transfer.run()["error"]
    assert not (tmp_path / "unexpected").exists()
    assert not transfer.files
