import pathlib

import pytest

import optimist_core.download as download


@pytest.fixture(scope="session", autouse=True)
def set_optimist_data_home(tmp_path_factory):
    temp_dir = tmp_path_factory.mktemp("optimist_data")
    with pytest.MonkeyPatch().context() as mp:
        mp.setenv("OPTIMIST_DATA_HOME", str(temp_dir))
        yield


def test_download_local(tmp_path: pathlib.Path):
    local_path = tmp_path / "local"
    local_path.touch()

    result = download.maybe_download(str(local_path))
    assert result == local_path

    with pytest.raises(FileNotFoundError):
        download.maybe_download("bogus")


@pytest.mark.manual
def test_download_gs_dir():
    remote_path = "gs://openpi-assets/testdata/random"

    local_path = download.maybe_download(remote_path)
    assert local_path.exists()

    new_local_path = download.maybe_download(remote_path)
    assert new_local_path == local_path


@pytest.mark.manual
def test_download_gs():
    remote_path = "gs://openpi-assets/testdata/random/random_512kb.bin"

    local_path = download.maybe_download(remote_path)
    assert local_path.exists()

    new_local_path = download.maybe_download(remote_path)
    assert new_local_path == local_path


@pytest.mark.manual
def test_download_fsspec():
    remote_path = "gs://big_vision/paligemma_tokenizer.model"

    local_path = download.maybe_download(remote_path, gs={"token": "anon"})
    assert local_path.exists()

    new_local_path = download.maybe_download(remote_path, gs={"token": "anon"})
    assert new_local_path == local_path


def test_download_fsspec_propagates_worker_failure(monkeypatch, tmp_path):
    class FailingFilesystem:
        def info(self, _url):
            return {"type": "file", "size": 1, "name": "file"}

        def get(self, _url, _local_path, *, recursive):
            assert not recursive
            raise RuntimeError("transfer failed")

    monkeypatch.setattr(download.fsspec.core, "url_to_fs", lambda _url, **_kwargs: (FailingFilesystem(), None))

    with pytest.raises(RuntimeError, match="transfer failed"):
        download._download_fsspec("memory://file", tmp_path / "file")


def test_download_survives_the_previous_holder_unlinking_the_lock(monkeypatch, tmp_path):
    """maybe_download completes when the previous holder's release already unlinked the lock path it acquires."""
    source = tmp_path / "source.bin"
    source.write_bytes(b"payload")

    class LockUnlinkedByPreviousHolder:
        def __init__(self, lock_path, mode):
            del mode
            self._lock_path = pathlib.Path(lock_path)

        def __enter__(self):
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            self._lock_path.touch()
            self._lock_path.unlink()
            return self

        def __exit__(self, *exc_info):
            return False

    class FakeRemoteFilesystem:
        def info(self, _url):
            return {"type": "file", "size": source.stat().st_size, "name": "source.bin"}

        def get(self, _url, local_path, *, recursive):
            assert not recursive
            pathlib.Path(local_path).write_bytes(source.read_bytes())

    monkeypatch.setattr(download.filelock, "FileLock", LockUnlinkedByPreviousHolder)
    monkeypatch.setattr(download.fsspec.core, "url_to_fs", lambda _url, **_kwargs: (FakeRemoteFilesystem(), None))

    local_path = download.maybe_download("memory://bucket/unlinked_lock/source.bin")

    assert local_path.read_bytes() == b"payload"
