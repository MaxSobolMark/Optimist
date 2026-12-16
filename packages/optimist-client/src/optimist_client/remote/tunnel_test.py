import os
import signal
import socket
import stat
import subprocess
import time

import pytest

from optimist_client.remote import hosts
from optimist_client.remote import tunnel

_BINDING_STUB = """#!/usr/bin/env python3
import socket
import sys
import time

argv = sys.argv[1:]
sockets = []
index = 0
while index < len(argv):
    if argv[index] == "-L":
        local_port = int(argv[index + 1].split(":")[0])
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", local_port))
        listener.listen(1)
        sockets.append(listener)
        index += 2
    elif argv[index] in ("-p", "-o", "-i"):
        index += 2
    else:
        index += 1

while True:
    time.sleep(0.1)
"""

_FAILING_STUB = """#!/bin/sh
echo "Permission denied (publickey)." >&2
exit 255
"""

_NEVER_READY_STUB = """#!/bin/sh
exec sleep 60
"""


class _Interrupted(BaseException):
    """Stands in for a KeyboardInterrupt, which pytest itself would act on."""


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        return server_socket.getsockname()[1]


def _write_stub(tmp_path, name, body):
    stub_path = tmp_path / name
    stub_path.write_text(body)
    stub_path.chmod(stub_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return str(stub_path)


class TestForwardArgv:
    def test_forward_spec_is_local_bind_remote(self):
        forward = tunnel.TunnelForward(local_port=9000, remote_port=8000)
        assert tunnel._forward_argv(forward) == ["-L", "9000:127.0.0.1:8000"]

    def test_forward_spec_honors_custom_remote_bind(self):
        forward = tunnel.TunnelForward(local_port=9000, remote_port=8000, remote_bind="0.0.0.0")
        assert tunnel._forward_argv(forward) == ["-L", "9000:0.0.0.0:8000"]


class TestSshTunnelOpen:
    def test_open_returns_once_local_port_is_bound(self, tmp_path):
        stub = _write_stub(tmp_path, "binding_stub.py", _BINDING_STUB)
        local_port = _find_free_port()
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)
        forward = tunnel.TunnelForward(local_port=local_port, remote_port=9000)
        ssh_tunnel = tunnel.SshTunnel(host, [forward])

        try:
            ssh_tunnel.open(ready_timeout_s=10.0)
            with socket.create_connection(("127.0.0.1", local_port), timeout=2.0):
                pass
        finally:
            ssh_tunnel.close()

    def test_open_raises_and_includes_stderr_on_immediate_failure(self, tmp_path):
        stub = _write_stub(tmp_path, "failing_stub.sh", _FAILING_STUB)
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)
        forward = tunnel.TunnelForward(local_port=_find_free_port(), remote_port=9000)
        ssh_tunnel = tunnel.SshTunnel(host, [forward])

        with pytest.raises(RuntimeError, match="Permission denied"):
            ssh_tunnel.open(ready_timeout_s=10.0)

    def test_an_interrupt_while_waiting_for_the_forwards_closes_the_ssh_process(self, tmp_path, monkeypatch):
        stub = _write_stub(tmp_path, "never_ready_stub.sh", _NEVER_READY_STUB)
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)
        forward = tunnel.TunnelForward(local_port=_find_free_port(), remote_port=9000)
        ssh_tunnel = tunnel.SshTunnel(host, [forward])
        spawned_processes = []
        real_popen = subprocess.Popen

        def recording_popen(*args, **kwargs):
            spawned_processes.append(real_popen(*args, **kwargs))
            return spawned_processes[-1]

        def interrupted_probe(port, timeout_s):
            raise _Interrupted

        monkeypatch.setattr(tunnel.subprocess, "Popen", recording_popen)
        monkeypatch.setattr(tunnel._health, "probe_tcp", interrupted_probe)

        try:
            with pytest.raises(_Interrupted):
                ssh_tunnel.open(ready_timeout_s=10.0)
            assert [process.poll() is not None for process in spawned_processes] == [True]
            assert ssh_tunnel.poll() is None
        finally:
            for process in spawned_processes:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    def test_open_twice_raises(self, tmp_path):
        stub = _write_stub(tmp_path, "binding_stub.py", _BINDING_STUB)
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)
        forward = tunnel.TunnelForward(local_port=_find_free_port(), remote_port=9000)
        ssh_tunnel = tunnel.SshTunnel(host, [forward])
        try:
            ssh_tunnel.open(ready_timeout_s=10.0)
            with pytest.raises(RuntimeError, match="already open"):
                ssh_tunnel.open(ready_timeout_s=10.0)
        finally:
            ssh_tunnel.close()


class TestSshTunnelCheck:
    def test_check_raises_after_process_is_killed(self, tmp_path):
        stub = _write_stub(tmp_path, "binding_stub.py", _BINDING_STUB)
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)
        forward = tunnel.TunnelForward(local_port=_find_free_port(), remote_port=9000)
        ssh_tunnel = tunnel.SshTunnel(host, [forward])
        ssh_tunnel.open(ready_timeout_s=10.0)

        # Reach into the process handle to kill the tunnel's ssh process out from under it,
        # simulating a dropped connection the tunnel did not initiate closing itself.
        os.kill(ssh_tunnel._process.pid, signal.SIGKILL)
        deadline = time.monotonic() + 5.0
        while ssh_tunnel._process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)

        with pytest.raises(RuntimeError, match="died"):
            ssh_tunnel.check()

    def test_check_before_open_raises(self, tmp_path):
        stub = _write_stub(tmp_path, "binding_stub.py", _BINDING_STUB)
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)
        ssh_tunnel = tunnel.SshTunnel(host, [])
        with pytest.raises(RuntimeError, match="has not been opened"):
            ssh_tunnel.check()


class TestSshTunnelContextManager:
    def test_enter_exit_opens_and_closes(self, tmp_path):
        stub = _write_stub(tmp_path, "binding_stub.py", _BINDING_STUB)
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)
        forward = tunnel.TunnelForward(local_port=_find_free_port(), remote_port=9000)

        with tunnel.SshTunnel(host, [forward]) as opened_tunnel:
            opened_tunnel.check()
        with pytest.raises(RuntimeError, match="has not been opened"):
            opened_tunnel.check()
