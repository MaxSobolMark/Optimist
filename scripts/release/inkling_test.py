"""Exercise the local checker and policy lifecycle without a GPU or remote services."""

import contextlib
import io
import os
from pathlib import Path
import signal
import socket
import sys

import pytest

from scripts.release import inkling as _inkling


@pytest.mark.parametrize("failed", ["checker", "policy"])
def test_one_device_and_no_orphan_on_failure(monkeypatch, tmp_path: Path, failed: str):
    calls = []
    stopped = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-example")
    monkeypatch.setenv("HF_TOKEN", "test-only")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(_inkling.huggingface_hub, "snapshot_download", lambda *args, **kwargs: "local-model")
    monkeypatch.setattr(_inkling, "_PORT", 0)

    @contextlib.contextmanager
    def server(command, env):
        role = "policy" if command[0] == "policy" else "checker"
        calls.append((role, env))
        try:
            yield type("Process", (), {"poll": lambda self: 7 if role == failed else None})()
        finally:
            stopped.append(role)

    monkeypatch.setattr(_inkling, "_server", server)
    monkeypatch.setattr(_inkling, "_wait_ready", lambda checker: None)
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(RuntimeError, match=("Inkling" if failed == "checker" else "Optimist") + " exited"):
        _inkling.serve(["policy"], cache_dir=tmp_path, port=0)
    assert [name for name, _ in calls] == ["checker", "policy"]
    assert stopped == ["policy", "checker"]
    assert all(env["CUDA_VISIBLE_DEVICES"] == "GPU-example" for _, env in calls)
    assert "HF_TOKEN" not in calls[0][1]
    assert calls[1][1]["JAX_PLATFORMS"] == "cuda"
    assert signal.getsignal(signal.SIGTERM) == previous


def test_checker_rejects_an_unrelated_model(monkeypatch):
    class Local:
        def open(self, url, timeout):
            return io.BytesIO(b'{"data":[{"id":"unrelated"}]}')

    monkeypatch.setattr(_inkling.urllib.request, "build_opener", lambda *args: Local())
    with pytest.raises(RuntimeError, match="Unexpected model"):
        _inkling._wait_ready(type("Process", (), {"poll": lambda self: None})())


def test_checker_fails_before_starting_policy(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        _inkling.huggingface_hub, "snapshot_download", lambda *args, **kwargs: pytest.fail("unexpected Hub download")
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        monkeypatch.setattr(_inkling, "_PORT", sock.getsockname()[1])
        with pytest.raises(RuntimeError, match="Cannot start local services"):
            _inkling.serve(["policy"], cache_dir=tmp_path, port=0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="one GPU"):
        _inkling.serve(["policy"], cache_dir=tmp_path, port=0)


def test_failed_checker_is_reaped():
    with _inkling._server([sys.executable, "-c", "raise SystemExit(8)"], dict(os.environ)) as child:
        child.wait(timeout=5)
        with pytest.raises(RuntimeError, match="Inkling exited with status 8"):
            _inkling._wait_ready(child)
    assert child.returncode == 8


def test_normal_shutdown_stops_owned_server():
    with _inkling._server([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ)) as child:
        assert child.poll() is None
    assert child.returncode == -signal.SIGTERM
