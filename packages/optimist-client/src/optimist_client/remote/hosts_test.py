import os
import stat

import pytest

from optimist_client.remote import hosts


def _write_stub(tmp_path, script_body):
    stub_path = tmp_path / "ssh_stub.sh"
    stub_path.write_text("#!/bin/sh\n" + script_body)
    stub_path.chmod(stub_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return str(stub_path)


class TestBuildSshArgv:
    def test_defaults(self):
        host = hosts.SshHost(address="user@example.com")
        argv = hosts.build_ssh_argv(host)
        assert argv == [
            "ssh",
            "-p",
            "22",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "user@example.com",
        ]

    def test_identity_file_and_ssh_options_order(self):
        host = hosts.SshHost(
            address="user@example.com",
            port=2222,
            identity_file="/home/user/.ssh/id_ed25519",
            ssh_options=("StrictHostKeyChecking=no", "ServerAliveInterval=30"),
        )
        argv = hosts.build_ssh_argv(host)
        assert argv == [
            "ssh",
            "-p",
            "2222",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-i",
            "/home/user/.ssh/id_ed25519",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ServerAliveInterval=30",
            "user@example.com",
        ]

    def test_extra_args_precede_destination(self):
        host = hosts.SshHost(address="user@example.com")
        argv = hosts.build_ssh_argv(host, extra_args=["-N", "-L", "9000:127.0.0.1:9000"])
        assert argv[-4:] == ["-N", "-L", "9000:127.0.0.1:9000", "user@example.com"]

    def test_remote_command_is_a_single_trailing_argv_entry(self):
        # A command containing spaces and quotes must survive as exactly one argv element, since
        # the caller (process.py) is responsible for quoting the fragments that compose it.
        host = hosts.SshHost(address="user@example.com")
        weird_command = """cd '/tmp/some dir' && echo "hi there" && exit 0"""
        argv = hosts.build_ssh_argv(host, remote_command=weird_command)
        assert argv[-1] == weird_command
        assert len(argv) == 9  # base 8 + the single remote_command entry.


class TestRunSsh:
    def test_raises_remote_command_error_on_nonzero_exit(self, tmp_path):
        stub = _write_stub(tmp_path, 'echo "boom" >&2\nexit 7\n')
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)

        with pytest.raises(hosts.RemoteCommandError) as exc_info:
            hosts.run_ssh(host, "irrelevant")

        error = exc_info.value
        assert error.returncode == 7
        assert "boom" in error.stderr
        assert error.argv[0] == stub

    def test_returns_completed_process_on_success(self, tmp_path):
        stub = _write_stub(tmp_path, 'echo "ok"\nexit 0\n')
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)

        result = hosts.run_ssh(host, "irrelevant")

        assert result.returncode == 0
        assert result.stdout.strip() == "ok"

    def test_stub_executable_is_actually_used(self, tmp_path):
        # Sanity check that SshHost.ssh_executable really is the test seam: an executable at a
        # made-up path must fail with FileNotFoundError-ish behavior, not silently fall back to
        # a real `ssh` on PATH.
        missing = str(tmp_path / "does_not_exist.sh")
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=missing)
        with pytest.raises(OSError):
            hosts.run_ssh(host, "irrelevant")


def test_write_stub_helper_is_executable(tmp_path):
    stub = _write_stub(tmp_path, "exit 0\n")
    assert os.access(stub, os.X_OK)
